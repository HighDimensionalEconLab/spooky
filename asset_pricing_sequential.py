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

# Deterministic sequence-space asset-pricing solver. The network maps t -> p_t
# directly. The "data" are the fixed integer pricing-equation times with their
# dividends y_t and the closed-form fundamental price p_f (p_f is carried only for
# diagnostics, never used in training), held as plain {"t", "y", "p_f"} dicts.
# There are no minibatches and no regenerated data; an epoch is just an
# early-stopping check after train_steps_per_epoch full-residual optimizer
# updates. The hypothesis class is configurable so the upstream FlexibleSequential
# experiments (activation, bias, output rescaling) are reachable by flags.

ACTIVATIONS = {
    "tanh": jnp.tanh,
    "silu": nnx.silu,
    "gelu": nnx.gelu,
    "relu": nnx.relu,
    "softplus": jax.nn.softplus,
    "identity": nnx.identity,
}


@struct.dataclass
class Params:
    beta: jax.Array
    y_0: jax.Array
    g: jax.Array
    c: jax.Array
    H: jax.Array


def y(t, p):
    # dividends y_t: y_0 + c t for g=0, else y_bar + (1+g)^t (y_0 - y_bar) with
    # y_bar = -c/g (the cond's unused branch may be inf at g=0; it is discarded).
    t = jnp.asarray(t)
    return jax.lax.cond(
        jnp.abs(p.g) < 1e-12,
        lambda _: p.y_0 + p.c * t,
        lambda _: -p.c / p.g + (1.0 + p.g) ** t * (p.y_0 - -p.c / p.g),
        None,
    )


def euler_residual(model, data, beta):
    return (
        data["y"] + beta * jax.vmap(model)(data["t"] + 1.0) - jax.vmap(model)(data["t"])
    )


def snapshot(data, model, p, step=None):
    # Price p_t over the data plus diagnostics (bubble, relative error, Euler
    # residual). Used for the final train/test frames (step=None) and, with step
    # set, for one training-step snapshot.
    p_t = jax.vmap(model)(data["t"])
    p_next = jax.vmap(model)(data["t"] + 1.0)
    residual = data["y"] + p.beta * p_next - p_t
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


def stop_reason(train_loss, diverged, elapsed, opt_set):
    if train_loss < opt_set.train_loss_threshold:
        return "early_stopping_met"
    if diverged:
        return "loss_divergence"
    if elapsed > opt_set.max_train_time:
        return "max_time_reached"
    return None


class SequentialPriceMLP(nnx.Module):
    def __init__(
        self,
        *,
        width,
        depth,
        hidden_activation,
        last_activation,
        hidden_bias,
        last_bias,
        output_rescaling,
        dtype,
        rngs: nnx.Rngs,
    ):
        self.hidden_activation = ACTIVATIONS[hidden_activation]
        self.last_activation = ACTIVATIONS[last_activation]
        self.output_rescaling = output_rescaling
        self.layers = nnx.List(
            [
                nnx.Linear(
                    1,
                    width,
                    use_bias=hidden_bias,
                    dtype=dtype,
                    param_dtype=dtype,
                    rngs=rngs,
                )
            ]
        )
        for _ in range(depth - 1):
            self.layers.append(
                nnx.Linear(
                    width,
                    width,
                    use_bias=hidden_bias,
                    dtype=dtype,
                    param_dtype=dtype,
                    rngs=rngs,
                )
            )
        self.head = nnx.Linear(
            width,
            1,
            use_bias=last_bias,
            kernel_init=nnx.initializers.normal(1e-4),
            bias_init=nnx.initializers.zeros_init(),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )
        if output_rescaling == "exponential":
            self.rescale_weight = nnx.Param(jnp.zeros((), dtype=dtype))
        elif output_rescaling == "linear":
            self.rescale_bias = nnx.Param(jnp.ones((), dtype=dtype))

    def __call__(self, t):
        h = jnp.atleast_1d(t)
        for lyr in self.layers:
            h = self.hidden_activation(lyr(h))
        out = self.last_activation(self.head(h)[0])
        if self.output_rescaling == "exponential":
            out = jnp.exp(self.rescale_weight.value * t) * out
        elif self.output_rescaling == "linear":
            out = t * out + self.rescale_bias.value
        return out


@dataclass
class DataSettings:
    train_t_min: int = 0
    train_t_max: int = 29
    train_t_step: int = 1
    train_t_extra_points: list[int] | None = None
    train_t_values: list[int] | None = None
    test_T: int = 29
    test_tvc_T: int = 200


@dataclass
class OptimizerSettings:
    max_epochs: int = 50
    max_train_time: float = 15.0
    train_steps_per_epoch: int = 5
    train_loss_threshold: float = 1e-12
    num_attempts: int = 3
    init_damping: float = 1e-5
    damping_decrease: float = 0.35
    damping_increase: float = 8.0
    geodesic_acceleration: bool = True
    geodesic_acceptance_ratio: float = 0.8
    optimizer: str = "gram-lm"  # "gram-lm" | "adam" | "lbfgs"
    lr: float = 1e-3
    decay_rate: float = 0.99
    decay_steps: int = 100
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    lbfgs_memory_size: int = 100
    lbfgs_linesearch_steps: int = 20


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
    opt_set: OptimizerSettings = OptimizerSettings(),
    verbose: bool = True,
    record_snapshots: bool = False,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")

    dtype = jnp.float64 if use_float64 else jnp.float32
    beta_a = jnp.asarray(beta, dtype=dtype)
    A = jnp.array([[1.0, 0.0], [c, 1.0 + g]], dtype=dtype)
    G = jnp.array([0.0, 1.0], dtype=dtype)
    H = jnp.linalg.solve((jnp.eye(2, dtype=dtype) - beta_a * A).T, G)
    p = Params(
        beta=beta_a,
        y_0=jnp.asarray(y_0, dtype=dtype),
        g=jnp.asarray(g, dtype=dtype),
        c=jnp.asarray(c, dtype=dtype),
        H=H,
    )
    t_train = make_train_t_grid(data_set, dtype)
    y_train = y(t_train, p)
    train_data = {"t": t_train, "y": y_train, "p_f": p.H[0] + p.H[1] * y_train}
    t_test = jnp.arange(0, int(data_set.test_T) + 1, dtype=dtype)
    y_test = y(t_test, p)
    test_data = {"t": t_test, "y": y_test, "p_f": p.H[0] + p.H[1] * y_test}
    rngs = nnx.Rngs(seed)

    def make_model(rngs):
        return SequentialPriceMLP(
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

    # Static graph structure (architecture is identical across attempts). The
    # Levenberg-Marquardt solver optimizes a flat parameter pytree, so it needs
    # this to rebuild a model via nnx.merge(graphdef, params).
    graphdef = nnx.split(make_model(nnx.Rngs(0)), nnx.Param)[0]
    accepted = False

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
        is_lbfgs = opt_set.optimizer == "lbfgs"

        @nnx.jit
        def train_step(model, optimizer):
            def loss_fn(m):
                return jnp.mean(euler_residual(m, train_data, p.beta) ** 2)

            if is_lbfgs:
                # LBFGS line search re-evaluates the loss at trial params, so it
                # needs a value_fn over the parameter state, not the live model.
                gdef = nnx.graphdef(model)

                def loss_state(state):
                    return loss_fn(nnx.merge(gdef, state))

                loss, grads = nnx.value_and_grad(loss_fn)(model)
                optimizer.update(
                    model, grads, grad=grads, value=loss, value_fn=loss_state
                )
            else:
                loss, grads = nnx.value_and_grad(loss_fn)(model)
                optimizer.update(model, grads)
            return loss

        warm_model = make_model(nnx.Rngs(seed))
        warm_opt = nnx.Optimizer(warm_model, tx, wrt=nnx.Param)
        compile_start = time.perf_counter()
        jax.block_until_ready(train_step(warm_model, warm_opt))
        compile_time = time.perf_counter() - compile_start

        for attempt in range(1, opt_set.num_attempts + 1):
            model = make_model(rngs)
            optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
            snapshots = [snapshot(test_data, model, p, 0)] if record_snapshots else []

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            train_loss = np.nan
            step_idx = 0
            epoch = -1
            for epoch in range(opt_set.max_epochs):
                for _ in range(opt_set.train_steps_per_epoch):
                    loss = train_step(model, optimizer)
                    step_idx += 1
                    if record_snapshots:
                        snapshots.append(snapshot(test_data, model, p, step_idx))
                train_loss = float(loss)
                if verbose:
                    print(
                        f"attempt {attempt}, epoch {epoch}: train_mse={train_loss:.3e}"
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

    else:

        def residual_fn(params, data):
            r = euler_residual(nnx.merge(graphdef, params), data, p.beta)
            return r / jnp.sqrt(r.size)  # sum of squares == mean squared residual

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

        @jax.jit
        def train_step(params, lm_state):
            return solver.update(params, lm_state, train_data)

        warm_params = nnx.split(make_model(nnx.Rngs(seed)), nnx.Param)[1]
        compile_start = time.perf_counter()
        jax.block_until_ready(train_step(warm_params, solver.init(dtype)))
        compile_time = time.perf_counter() - compile_start

        for attempt in range(1, opt_set.num_attempts + 1):
            model = make_model(rngs)
            _, params = nnx.split(model, nnx.Param)
            lm_state = solver.init(dtype)
            snapshots = [snapshot(test_data, model, p, 0)] if record_snapshots else []

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            train_loss = np.nan
            step_idx = 0
            epoch = -1
            for epoch in range(opt_set.max_epochs):
                for _ in range(opt_set.train_steps_per_epoch):
                    params, lm_state, info = train_step(params, lm_state)
                    step_idx += 1
                    if record_snapshots:
                        snapshots.append(
                            snapshot(
                                test_data, nnx.merge(graphdef, params), p, step_idx
                            )
                        )
                train_loss = float(info.loss)
                if not np.isfinite(train_loss):
                    train_loss = float(info.loss_old)
                if verbose:
                    print(
                        f"attempt {attempt}, epoch {epoch}: train_ssq={train_loss:.3e} "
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
            model = nnx.merge(graphdef, params)
            accepted = stopping_reason == "early_stopping_met"
            if accepted:
                break

    train_df = snapshot(train_data, model, p)
    test_df = snapshot(test_data, model, p)

    test_loss = float((test_df["euler_residual"] ** 2).mean())
    test_euler_mean_abs = float(test_df["euler_residual"].abs().mean())
    test_abs_relative_price_error = float(test_df["p_abs_rel_error"].mean())
    bubble_mse = float((test_df["p_bubble"] ** 2).mean())

    # Interpolation region: the contiguous test points up to the training horizon
    # (training starts at t=0), i.e. no extrapolation beyond the data.
    train_T = int(np.asarray(t_train)[-1])
    interp = test_df[test_df["t"] <= train_T]
    interpolation_euler_mean_abs = float(interp["euler_residual"].abs().mean())
    interpolation_abs_relative_price_error = float(interp["p_abs_rel_error"].mean())
    interpolation_bubble_mse = float((interp["p_bubble"] ** 2).mean())

    T = jnp.asarray(data_set.test_tvc_T, dtype=dtype)
    transversality_residual = float(jnp.abs(p.beta**T * model(T)))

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
        "total_params": int(ravel_pytree(nnx.state(model, nnx.Param))[0].size),
        "solution_accepted": bool(accepted),
        "train_T": train_T,
        "num_train_t": int(t_train.shape[0]),
        "test_T": int(data_set.test_T),
        "test_tvc_T": int(data_set.test_tvc_T),
        "H_0": float(jax.device_get(p.H[0])),
        "H_1": float(jax.device_get(p.H[1])),
    }
    if output_rescaling == "exponential":
        # exp(w t) rescaling learns w ~ log(1+g); report the implied growth and
        # its relative error vs the true g (for the learned-g histogram/figures).
        w = float(model.rescale_weight.value)
        results["rescale_weight"] = w
        results["learned_g"] = float(np.expm1(w))
        if abs(g) > 1e-12:
            results["rescale_rel_error"] = float((w - np.log1p(g)) / np.log1p(g))
    elif output_rescaling == "linear":
        results["rescale_bias"] = float(model.rescale_bias.value)

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    snapshots_df = pd.concat(snapshots, ignore_index=True) if snapshots else None
    return results, {
        "model": model,
        "train_df": train_df,
        "test_df": test_df,
        "snapshots": snapshots_df,
    }


if __name__ == "__main__":
    jsonargparse.CLI(asset_pricing_sequential)
