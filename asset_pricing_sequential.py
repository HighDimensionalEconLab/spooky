from __future__ import annotations

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import optax
import pandas as pd
from flax import nnx, struct
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

from utilities import OptimizerSettings, SequentialMLP


# Configuration dataclasses (OptimizerSettings is shared from utilities.py)
@struct.dataclass
class StructuralParameters:
    beta: jax.Array
    y_0: jax.Array
    g: jax.Array
    c: jax.Array
    H: jax.Array


@dataclass
class DataSettings:
    train_t_min: int = 0
    train_t_max: int = 29
    train_t_step: int = 1
    train_t_extra_points: list[int] | None = None
    train_t_values: list[int] | None = None
    test_T: int = 29
    test_tvc_T: int = 200


# Helpers: training grid construction and the stopping criterion
def make_train_t_grid(data_set, dtype):
    if data_set.train_t_values is not None:
        vals = list(data_set.train_t_values)
    else:
        vals = list(
            range(
                int(data_set.train_t_min),
                int(data_set.train_t_max) + 1,
                int(data_set.train_t_step),
            )
        )
        if data_set.train_t_extra_points:
            vals.extend(int(v) for v in data_set.train_t_extra_points)
    vals = sorted(set(int(v) for v in vals))
    return jnp.asarray(vals, dtype=dtype)


def stop_reason(train_loss, diverged, elapsed, opt_set):
    if train_loss < opt_set.train_loss_threshold:
        return "early_stopping_met"
    if diverged:
        return "loss_divergence"
    if elapsed > opt_set.max_train_time:
        return "max_time_reached"
    return None


# Economic model functions (used by the solver below)
# deterministic payoffs
def y(t, sp):
    t = jnp.asarray(t)
    y_bar = -sp.c / sp.g
    return jax.lax.cond(
        jnp.abs(sp.g) < 1e-12,
        lambda _: sp.y_0 + sp.c * t,
        lambda _: y_bar + (1.0 + sp.g) ** t * (sp.y_0 - y_bar),
        None,
    )


# y(t) + beta * p(t+1) - p(t)
def euler_residual(p, data, sp):
    return data["y"] + sp.beta * jax.vmap(p)(data["t"] + 1.0) - jax.vmap(p)(data["t"])


def snapshot(data, p, sp, step=None):
    p_t = jax.vmap(p)(data["t"])
    p_next = jax.vmap(p)(data["t"] + 1.0)
    residual = data["y"] + sp.beta * p_next - p_t
    p_bubble = p_t - data["p_f"]
    p_rel_error = p_bubble / jnp.maximum(jnp.abs(data["p_f"]), 1e-12)
    cols = jax.device_get(
        {
            "y": data["y"],
            "p_t": p_t,
            "p_next": p_next,
            "p_f": data["p_f"],
            "p_bubble": p_bubble,
            "p_rel_error": p_rel_error,
            "p_abs_rel_error": jnp.abs(p_rel_error),
            "euler_residual": residual,
        }
    )
    df = pd.DataFrame({"t": np.asarray(data["t"], dtype=int), **cols})
    if step is not None:
        df.insert(0, "step", step)
    return df


def asset_pricing_sequential(
    y_0: float = 0.08,
    seed: int = 0,
    beta: float = 0.9,
    g: float = -0.1,
    c: float = 0.01,
    mlp_width: int = 32,
    mlp_depth: int = 3,
    hidden_activation: str = "tanh",
    last_activation: str = "softplus",
    hidden_bias: bool = True,
    last_bias: bool = True,
    output_rescaling: str = "none",  # "none" | "exponential" | "linear"
    use_float64: bool = True,
    matmul_highest: bool = True,
    data_set: DataSettings = DataSettings(),
    # Driver-specific optimizer defaults: the shared OptimizerSettings has no field
    # defaults, so every default lives here and partial overrides merge over it.
    opt_set: OptimizerSettings = OptimizerSettings(
        max_epochs=50,
        max_train_time=15.0,
        train_steps_per_epoch=5,
        train_loss_threshold=1e-12,
        num_attempts=3,
        optimizer="gram-lm",  # "gram-lm" | "adam" | "lbfgs"
        init_damping=1e-5,
        damping_decrease=0.35,
        damping_increase=8.0,
        geodesic_acceleration=True,
        geodesic_acceptance_ratio=0.8,
        lr=1e-3,
        decay_rate=0.99,
        decay_steps=100,
        adam_b1=0.9,
        adam_b2=0.999,
        lbfgs_memory_size=100,
        lbfgs_linesearch_steps=20,
    ),
    verbose: bool = True,
    record_snapshots: bool = False,
    measure_compilation: bool = True,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")
    dtype = jnp.float64 if use_float64 else jnp.float32

    # Closed form: p_t = (I - beta A)^-1 G x_t
    beta_a = jnp.asarray(beta, dtype=dtype)
    A = jnp.array([[1.0, 0.0], [c, 1.0 + g]], dtype=dtype)
    G = jnp.array([0.0, 1.0], dtype=dtype)
    H = jnp.linalg.solve((jnp.eye(2, dtype=dtype) - beta_a * A).T, G)

    # Build the structural parameters (sp) and the training/test grids
    sp = StructuralParameters(
        beta=beta_a,
        y_0=jnp.asarray(y_0, dtype=dtype),
        g=jnp.asarray(g, dtype=dtype),
        c=jnp.asarray(c, dtype=dtype),
        H=H,
    )
    t_train = make_train_t_grid(data_set, dtype)
    y_train = y(t_train, sp)
    train_data = {
        "t": t_train,
        "y": y_train,
        "p_f": sp.H[0] + sp.H[1] * y_train,
    }
    t_test = jnp.arange(0, int(data_set.test_T) + 1, dtype=dtype)
    y_test = y(t_test, sp)
    test_data = {"t": t_test, "y": y_test, "p_f": sp.H[0] + sp.H[1] * y_test}
    rngs = nnx.Rngs(seed)

    # Build a fresh approximation with a new random init.
    def make_function_approximation(rngs):
        return SequentialMLP(
            width=mlp_width,
            depth=mlp_depth,
            hidden_activation=hidden_activation,
            last_activation=last_activation,
            hidden_bias=hidden_bias,
            last_bias=last_bias,
            output_rescaling=output_rescaling,
            dtype=dtype,
            rngs=rngs,
        )

    # The LM has a different iteration interface than the optax optimizers
    if opt_set.optimizer != "gram-lm":
        if opt_set.optimizer == "lbfgs":
            tx = optax.lbfgs(
                memory_size=opt_set.lbfgs_memory_size,
                linesearch=optax.scale_by_zoom_linesearch(
                    max_linesearch_steps=opt_set.lbfgs_linesearch_steps
                ),
            )
        else:  # adam
            schedule = optax.exponential_decay(
                init_value=opt_set.lr,
                transition_steps=opt_set.decay_steps,
                decay_rate=opt_set.decay_rate,
                staircase=True,
            )
            tx = optax.adam(schedule, b1=opt_set.adam_b1, b2=opt_set.adam_b2)

        graphdef, _ = nnx.split(make_function_approximation(nnx.Rngs(0)), nnx.Param)

        @nnx.jit
        def train_step(p, optimizer):
            def loss_fn(m):
                return jnp.mean(euler_residual(m, train_data, sp) ** 2)

            # Line-search value_fn over the trainable weights theta (merged back into
            # the approximation); harmlessly ignored by optimizers without a line search.
            def loss_theta(theta):
                return loss_fn(nnx.merge(graphdef, theta))

            loss, grads = nnx.value_and_grad(loss_fn)(p)
            optimizer.update(p, grads, grad=grads, value=loss, value_fn=loss_theta)
            return loss

        compile_time = np.nan
        if measure_compilation:
            # Warmup only triggers/times JIT compilation; Rngs(0) since the random
            # draw is discarded.
            warm_p = make_function_approximation(nnx.Rngs(0))
            warm_opt = nnx.Optimizer(warm_p, tx, wrt=nnx.Param)
            compile_start = time.perf_counter()
            jax.block_until_ready(train_step(warm_p, warm_opt))
            compile_time = time.perf_counter() - compile_start

        # Solve with up to opt_set.num_attempts random draws of the initial conditions.
        accepted = False
        for attempt in range(1, opt_set.num_attempts + 1):
            p = make_function_approximation(rngs)
            optimizer = nnx.Optimizer(p, tx, wrt=nnx.Param)
            # Optionally create snapshots at every step for later analysis.
            snapshots = [snapshot(test_data, p, sp, 0)] if record_snapshots else []

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            train_loss = np.nan
            step_idx = 0
            # An "epoch" here is just a block of train steps between stopping checks
            for epoch in range(opt_set.max_epochs):
                for _ in range(opt_set.train_steps_per_epoch):
                    loss = train_step(p, optimizer)
                    step_idx += 1
                    if record_snapshots:
                        snapshots.append(snapshot(test_data, p, sp, step_idx))
                train_loss = float(loss)
                if verbose:
                    print(
                        f"attempt {attempt}, epoch {epoch}: train_loss={train_loss:.3e}"
                    )
                reason = stop_reason(
                    train_loss,
                    not np.isfinite(train_loss),
                    time.perf_counter() - start_time,
                    opt_set,
                )
                if reason:
                    stopping_reason = reason
                    break
            train_time = time.perf_counter() - start_time
            accepted = stopping_reason == "early_stopping_met"
            if accepted:
                break

    else:  # gram-lm
        # Fix the graphdef for the hypothesis class so the trainable weights theta
        # are all differentiable.
        graphdef, _ = nnx.split(make_function_approximation(nnx.Rngs(0)), nnx.Param)

        def residual_fn(theta, data):
            p = nnx.merge(graphdef, theta)
            r = euler_residual(p, data, sp)
            return r / jnp.sqrt(r.size)

        solver = UnderdeterminedLevenbergMarquardt(
            residual_fn,
            jac="vjp",
            linear_solver="cholesky",
            init_damping=opt_set.init_damping,
            damping_decrease=opt_set.damping_decrease,
            damping_increase=opt_set.damping_increase,
            geodesic_acceleration=opt_set.geodesic_acceleration,
            geodesic_acceptance_ratio=opt_set.geodesic_acceptance_ratio,
        )

        # solver.update takes a single step forward over the trainable weights theta
        @jax.jit
        def train_step(theta, lm_state):
            return solver.update(theta, lm_state, train_data)

        compile_time = np.nan
        if measure_compilation:
            # Warmup only triggers/times JIT compilation; Rngs(0) since the random
            # draw is discarded.
            _, warm_theta = nnx.split(
                make_function_approximation(nnx.Rngs(0)), nnx.Param
            )
            compile_start = time.perf_counter()
            jax.block_until_ready(train_step(warm_theta, solver.init(dtype)))
            compile_time = time.perf_counter() - compile_start

        accepted = False
        for attempt in range(1, opt_set.num_attempts + 1):
            p = make_function_approximation(rngs)
            # Get the initial trainable weights theta of the approximation
            _, theta = nnx.split(p, nnx.Param)
            lm_state = solver.init(dtype)
            snapshots = [snapshot(test_data, p, sp, 0)] if record_snapshots else []

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            train_loss = np.nan
            step_idx = 0
            for epoch in range(opt_set.max_epochs):
                for _ in range(opt_set.train_steps_per_epoch):
                    # Step returns updated weights theta, LM solver state, and step info
                    theta, lm_state, info = train_step(theta, lm_state)
                    step_idx += 1
                    if record_snapshots:
                        snapshots.append(
                            snapshot(
                                test_data, nnx.merge(graphdef, theta), sp, step_idx
                            )
                        )
                train_loss = float(info.loss)
                if not np.isfinite(train_loss):
                    train_loss = float(info.loss_old)
                if verbose:
                    print(
                        f"attempt {attempt}, epoch {epoch}: train_loss={train_loss:.3e} "
                        f"damping={float(lm_state.damping):.1e}"
                    )
                reason = stop_reason(
                    train_loss,
                    not np.isfinite(float(info.loss_candidate)),
                    time.perf_counter() - start_time,
                    opt_set,
                )
                if reason:
                    stopping_reason = reason
                    break
            train_time = time.perf_counter() - start_time
            p = nnx.merge(graphdef, theta)
            accepted = stopping_reason == "early_stopping_met"
            if accepted:
                break

    # Apply the solution to both its training and test points.
    train_df = snapshot(train_data, p, sp)
    test_df = snapshot(test_data, p, sp)

    test_loss = float((test_df["euler_residual"] ** 2).mean())
    test_euler_mean_abs = float(test_df["euler_residual"].abs().mean())
    test_abs_relative_price_error = float(test_df["p_abs_rel_error"].mean())
    bubble_mse = float((test_df["p_bubble"] ** 2).mean())

    train_T = int(np.asarray(t_train)[-1])
    interp = test_df[test_df["t"] <= train_T]
    interpolation_euler_mean_abs = float(interp["euler_residual"].abs().mean())
    interpolation_abs_relative_price_error = float(interp["p_abs_rel_error"].mean())
    interpolation_bubble_mse = float((interp["p_bubble"] ** 2).mean())

    # Transversality (TVC) residual at a long horizon
    test_tvc_T = jnp.asarray(data_set.test_tvc_T, dtype=dtype)
    transversality_residual = float(jnp.abs(sp.beta**test_tvc_T * p(test_tvc_T)))

    results = {
        "y_0": y_0,
        "beta": beta,
        "g": g,
        "c": c,
        "seed": seed,
        "optimizer": opt_set.optimizer,
        "train_loss": train_loss,
        "test_loss": test_loss,
        "test_euler_mean_abs": test_euler_mean_abs,
        "test_abs_relative_price_error": test_abs_relative_price_error,
        "interpolation_euler_mean_abs": interpolation_euler_mean_abs,
        "interpolation_abs_relative_price_error": interpolation_abs_relative_price_error,
        "interpolation_bubble_mse": interpolation_bubble_mse,
        "bubble_mse": bubble_mse,
        "transversality_residual": transversality_residual,
        "epochs": epoch + 1,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "train_time": train_time,
        "train_time_success": train_time if accepted else np.nan,
        "compile_time": compile_time,
        "total_params": int(ravel_pytree(nnx.state(p, nnx.Param))[0].size),
        "solution_accepted": bool(accepted),
        "train_T": train_T,
        "num_train_t": int(t_train.shape[0]),
        "test_T": int(data_set.test_T),
        "test_tvc_T": int(data_set.test_tvc_T),
        "H_0": float(jax.device_get(sp.H[0])),
        "H_1": float(jax.device_get(sp.H[1])),
    }

    # Extract learned rescaling if appropriate
    if output_rescaling == "exponential":
        w = float(p.rescale_weight.value)
        results["rescale_weight"] = w
        results["learned_g"] = float(np.expm1(w))
        if abs(g) > 1e-12:
            results["rescale_rel_error"] = float((w - np.log1p(g)) / np.log1p(g))
    elif output_rescaling == "linear":
        results["rescale_bias"] = float(p.rescale_bias.value)

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    snapshots_df = pd.concat(snapshots, ignore_index=True) if snapshots else None
    return results, {
        "model": p,
        "train_df": train_df,
        "test_df": test_df,
        "snapshots": snapshots_df,
    }


if __name__ == "__main__":
    jsonargparse.CLI(asset_pricing_sequential)
