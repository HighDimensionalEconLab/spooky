from __future__ import annotations

import functools
import time
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import optax
import pandas as pd
from flax import nnx, struct
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

from utilities import OptimizerSettings, SequentialMLP, SequentialMLPSettings


@struct.dataclass
class StructuralParameters:
    beta: jax.Array
    y_0: jax.Array
    g: jax.Array
    c: jax.Array
    H: jax.Array

    # Build by casting every field to `dtype` (generic; reusable across these classes).
    @classmethod
    def create(cls, dtype, **kwargs):
        return cls(**{k: jnp.asarray(v, dtype=dtype) for k, v in kwargs.items()})


@dataclass
class DataSettings:
    train_t_min: int = 0
    train_t_max: int = 29
    train_t_step: int = 1
    train_t_extra_points: list[int] | None = None
    train_t_values: list[int] | None = None
    test_T: int = 29
    test_tvc_T: int = 200


# Stopping / training-loop criteria (override via stop_set).
@dataclass(frozen=True)
class StoppingCriteria:
    max_epochs: int = 50
    max_train_time: float = 15.0
    train_steps_per_epoch: int = 5
    train_loss_threshold: float = 1e-12
    num_attempts: int = 3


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


def stop_reason(train_loss, diverged, elapsed, stop_set):
    if train_loss < stop_set.train_loss_threshold:
        return "early_stopping_met"
    if diverged:
        return "loss_divergence"
    if elapsed > stop_set.max_train_time:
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


# Euler: y(t) + beta * p(t+1) - p(t). `p` is the learned price-path function p(t);
# vmapped over a batch of simulated states (axis 0), with p and sp broadcast (in_axes=None).
# Each state row is [t, y, p_f]; only t/y are read here (p_f is a snapshot diagnostic, col 2).
@functools.partial(jax.vmap, in_axes=(0, None, None))
def euler_residual(state, p, sp):
    t, y_t = state[0], state[1]
    return y_t + sp.beta * p(t + 1.0) - p(t)


# residual = Euler / sqrt(size). Unlike growth there is no initial-condition term: the price
# has no pinned p(0) (it is forward-looking); the no-bubble selection is checked post hoc via
# the transversality residual below, not imposed here.
def residual_fn(p, states, sp):
    r = euler_residual(states, p, sp)
    return r / jnp.sqrt(r.size)


# Snapshot of the learned path on a simulated states array (cols [t, y, p_f]): the NN
# price, its bubble/relative error vs the fundamental p_f, and the Euler residual, as a
# DataFrame.
def snapshot(states, p, sp, step=None):
    t = states[:, 0]
    y_t = states[:, 1]
    p_f = states[:, 2]
    p_t = jax.vmap(p)(t)
    p_next = jax.vmap(p)(t + 1.0)
    p_bubble = p_t - p_f
    p_rel_error = p_bubble / jnp.maximum(jnp.abs(p_f), 1e-12)
    cols = jax.device_get(
        {
            "y": y_t,
            "p_t": p_t,
            "p_next": p_next,
            "p_f": p_f,
            "p_bubble": p_bubble,
            "p_rel_error": p_rel_error,
            "p_abs_rel_error": jnp.abs(p_rel_error),
            "euler_residual": euler_residual(states, p, sp),
        }
    )
    df = pd.DataFrame({"t": np.asarray(t, dtype=int), **cols})
    if step is not None:
        df.insert(0, "step", step)
    return df


def asset_pricing_sequential(
    y_0: float = 0.08,
    seed: int = 0,
    beta: float = 0.9,
    g: float = -0.1,
    c: float = 0.01,
    use_float64: bool = True,
    matmul_highest: bool = True,
    data_set: DataSettings = DataSettings(),
    # Prominent MLP fields pinned inline so a default change won't silently shift them.
    hc_set: SequentialMLPSettings = SequentialMLPSettings(
        mlp_width=32,
        mlp_depth=3,
        hidden_activation="tanh",
        last_activation="softplus",
    ),
    opt_set: OptimizerSettings = OptimizerSettings(),
    stop_set: StoppingCriteria = StoppingCriteria(),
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
    sp = StructuralParameters.create(dtype, beta=beta, y_0=y_0, g=g, c=c, H=H)

    # Simulate the model onto a grid: each state row is [t, y, p_f]. euler_residual/residual_fn
    # read t/y (cols 0-1); snapshot also reads the fundamental price p_f (col 2).
    def simulate(t_grid):
        y_t = y(t_grid, sp)
        p_f = sp.H[0] + sp.H[1] * y_t
        return jnp.stack([t_grid, y_t, p_f], axis=1)

    t_train = make_train_t_grid(data_set, dtype)
    train_states = simulate(t_train)
    test_states = simulate(jnp.arange(0, int(data_set.test_T) + 1, dtype=dtype))
    rngs = nnx.Rngs(seed)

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

        graphdef, _ = nnx.split(
            SequentialMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0)), nnx.Param
        )

        @nnx.jit
        def train_step(p, optimizer):
            def loss_fn(m):
                return jnp.sum(residual_fn(m, train_states, sp) ** 2)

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
            warm_p = SequentialMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0))
            warm_opt = nnx.Optimizer(warm_p, tx, wrt=nnx.Param)
            compile_start = time.perf_counter()
            jax.block_until_ready(train_step(warm_p, warm_opt))
            compile_time = time.perf_counter() - compile_start

        # Solve with up to stop_set.num_attempts random draws of the initial conditions.
        accepted = False
        for attempt in range(1, stop_set.num_attempts + 1):
            p = SequentialMLP(hc_set, dtype=dtype, rngs=rngs)
            optimizer = nnx.Optimizer(p, tx, wrt=nnx.Param)
            # Optionally create snapshots at every step for later analysis.
            snapshots = [snapshot(test_states, p, sp, 0)] if record_snapshots else []

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            train_loss = np.nan
            step_idx = 0
            # An "epoch" here is just a block of train steps between stopping checks
            for epoch in range(stop_set.max_epochs):
                for _ in range(stop_set.train_steps_per_epoch):
                    loss = train_step(p, optimizer)
                    step_idx += 1
                    if record_snapshots:
                        snapshots.append(snapshot(test_states, p, sp, step_idx))
                train_loss = float(loss)
                if verbose:
                    print(
                        f"attempt {attempt}, epoch {epoch}: train_loss={train_loss:.3e}"
                    )
                reason = stop_reason(
                    train_loss,
                    not np.isfinite(train_loss),
                    time.perf_counter() - start_time,
                    stop_set,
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
        graphdef, _ = nnx.split(
            SequentialMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0)), nnx.Param
        )

        def lm_residual(theta, states):
            return residual_fn(nnx.merge(graphdef, theta), states, sp)

        solver = UnderdeterminedLevenbergMarquardt(
            lm_residual,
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
            return solver.update(theta, lm_state, train_states)

        compile_time = np.nan
        if measure_compilation:
            # Warmup only triggers/times JIT compilation; Rngs(0) since the random
            # draw is discarded.
            _, warm_theta = nnx.split(
                SequentialMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0)), nnx.Param
            )
            compile_start = time.perf_counter()
            jax.block_until_ready(train_step(warm_theta, solver.init(dtype)))
            compile_time = time.perf_counter() - compile_start

        accepted = False
        for attempt in range(1, stop_set.num_attempts + 1):
            p = SequentialMLP(hc_set, dtype=dtype, rngs=rngs)
            # Get the initial trainable weights theta of the approximation
            _, theta = nnx.split(p, nnx.Param)
            lm_state = solver.init(dtype)
            snapshots = [snapshot(test_states, p, sp, 0)] if record_snapshots else []

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            train_loss = np.nan
            step_idx = 0
            for epoch in range(stop_set.max_epochs):
                for _ in range(stop_set.train_steps_per_epoch):
                    # Step returns updated weights theta, LM solver state, and step info
                    theta, lm_state, info = train_step(theta, lm_state)
                    step_idx += 1
                    if record_snapshots:
                        snapshots.append(
                            snapshot(
                                test_states, nnx.merge(graphdef, theta), sp, step_idx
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
                    stop_set,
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
    train_df = snapshot(train_states, p, sp)
    test_df = snapshot(test_states, p, sp)

    test_loss = float((test_df["euler_residual"] ** 2).mean())
    test_euler_mean_abs = float(test_df["euler_residual"].abs().mean())
    test_mean_abs_price_rel_error = float(test_df["p_abs_rel_error"].mean())
    bubble_mse = float((test_df["p_bubble"] ** 2).mean())

    train_T = int(np.asarray(t_train)[-1])
    interp = test_df[test_df["t"] <= train_T]
    interpolation_euler_mean_abs = float(interp["euler_residual"].abs().mean())
    interpolation_mean_abs_price_rel_error = float(interp["p_abs_rel_error"].mean())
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
        "test_mean_abs_price_rel_error": test_mean_abs_price_rel_error,
        "interpolation_euler_mean_abs": interpolation_euler_mean_abs,
        "interpolation_mean_abs_price_rel_error": interpolation_mean_abs_price_rel_error,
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
    if hc_set.output_rescaling == "exponential":
        w = float(p.rescale_weight.value)
        results["rescale_weight"] = w
        results["learned_g"] = float(np.expm1(w))
        if abs(g) > 1e-12:
            results["rescale_rel_error"] = float((w - np.log1p(g)) / np.log1p(g))
    elif hc_set.output_rescaling == "linear":
        results["rescale_bias"] = float(p.rescale_bias.value)

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    snapshots_df = pd.concat(snapshots, ignore_index=True) if snapshots else None
    hyperparameters = {
        "hc_set": asdict(hc_set),
        "data_set": asdict(data_set),
        "stop_set": asdict(stop_set),
        "initial_conditions": {"y_0": y_0},
    }
    return results, {
        "model": p,
        "train_df": train_df,
        "test_df": test_df,
        "snapshots": snapshots_df,
        "hyperparameters": hyperparameters,
    }


if __name__ == "__main__":
    jsonargparse.CLI(asset_pricing_sequential)
