from __future__ import annotations

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import optax
import pandas as pd
from flax import nnx
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

# Deterministic sequence-space asset-pricing solver. The neural network maps
# t -> p_t directly and the fixed data are integer pricing-equation times. There
# are no batches, no regenerated data, and an epoch is only an early-stopping
# check after train_steps_per_epoch full-residual optimizer updates.


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Params:
    beta: jax.Array
    y_0: jax.Array
    g: jax.Array
    c: jax.Array
    H: jax.Array


def tree_to_scalars(tree):
    return jax.tree.map(lambda x: x.item(), tree)


def make_params(beta, y_0, g, c, dtype):
    if abs(1.0 - beta) < 1e-12:
        raise ValueError("beta must not be 1")
    if abs(1.0 - beta * (1.0 + g)) < 1e-12:
        raise ValueError("beta * (1 + g) must not be 1")

    beta_a = jnp.asarray(beta, dtype=dtype)
    g_a = jnp.asarray(g, dtype=dtype)
    c_a = jnp.asarray(c, dtype=dtype)
    A = jnp.array([[1.0, 0.0], [c, 1.0 + g]], dtype=dtype)
    G = jnp.array([0.0, 1.0], dtype=dtype)
    H = jnp.linalg.solve((jnp.eye(2, dtype=dtype) - beta_a * A).T, G)
    return Params(
        beta=beta_a,
        y_0=jnp.asarray(y_0, dtype=dtype),
        g=g_a,
        c=c_a,
        H=H,
    )


def y_at(t, p):
    t = jnp.asarray(t)

    def zero_growth(_):
        return p.y_0 + p.c * t

    def nonzero_growth(_):
        y_bar = -p.c / p.g
        return y_bar + (1.0 + p.g) ** t * (p.y_0 - y_bar)

    return jax.lax.cond(jnp.abs(p.g) < 1e-12, zero_growth, nonzero_growth, None)


def fundamental_price_at_t(t, p):
    y_t = y_at(t, p)
    return p.H[0] + p.H[1] * y_t


def fundamental_prices_at_times(t_grid, p):
    return jax.vmap(lambda t: fundamental_price_at_t(t, p))(t_grid)


def pricing_residual_at_t(t, model, p):
    y_t = y_at(t, p)
    return y_t + p.beta * model(t + 1.0) - model(t)


def pricing_residuals_at_times(t_grid, model, p):
    return jax.vmap(lambda t: pricing_residual_at_t(t, model, p))(t_grid)


def tvc_residual_at_time(T, model, p, price_scale):
    t = jnp.asarray(T)
    return jnp.abs((p.beta**t) * model(t) / price_scale)


def summary_sequence(label, t_grid, model, p):
    p_t = jax.vmap(model)(t_grid)
    p_next = jax.vmap(model)(t_grid + 1.0)
    p_f = fundamental_prices_at_times(t_grid, p)
    y = y_at(t_grid, p)
    residual = pricing_residuals_at_times(t_grid, model, p)
    p_bubble = p_t - p_f
    p_rel_error = p_bubble / jnp.maximum(jnp.abs(p_f), 1e-12)
    arrays = jax.device_get(
        {
            "y": y,
            "p_t": p_t,
            "p_next": p_next,
            "p_f_t": p_f,
            "p_bubble": p_bubble,
            "p_rel_error": p_rel_error,
            "p_abs_rel_error": jnp.abs(p_rel_error),
            "euler_residual": residual,
        }
    )
    n_T = arrays["p_t"].shape[0]
    return pd.DataFrame(
        {
            "label": label,
            "trajectory": np.zeros(n_T, dtype=int),
            "t": np.asarray(t_grid, dtype=int),
            **{name: arr.reshape(-1) for name, arr in arrays.items()},
        }
    )


class SequentialPriceMLP(nnx.Module):
    def __init__(
        self,
        *,
        width,
        depth,
        price_scale,
        t_center,
        t_scale,
        dtype,
        rngs: nnx.Rngs,
    ):
        self.price_scale = price_scale
        self.t_center = t_center
        self.t_scale = t_scale
        self.layers = nnx.List(
            [nnx.Linear(1, width, dtype=dtype, param_dtype=dtype, rngs=rngs)]
        )
        for _ in range(depth - 1):
            self.layers.append(
                nnx.Linear(width, width, dtype=dtype, param_dtype=dtype, rngs=rngs)
            )
        self.head = nnx.Linear(
            width,
            1,
            kernel_init=nnx.initializers.normal(1e-4),
            bias_init=nnx.initializers.zeros_init(),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, t):
        h = jnp.atleast_1d((t - self.t_center) / self.t_scale)
        for lyr in self.layers:
            h = nnx.silu(lyr(h))
        raw = self.head(h)[0]
        return self.price_scale * jax.nn.softplus(raw)


@dataclass
class DataSettings:
    train_t_min: int = 0
    train_t_max: int = 29
    train_t_step: int = 1
    train_t_extra_points: list[int] | None = None
    train_t_values: list[int] | None = None
    val_T: int | None = None
    val_tvc_T: int = 200
    test_T: int = 29
    test_tvc_T: int = 200


@dataclass
class OptimizerSettings:
    max_epochs: int = 50
    max_train_time: float = 15.0
    train_steps_per_epoch: int = 5
    val_loss_threshold: float = 1e-9
    val_tvc_threshold: float = 1e-6
    num_attempts: int = 3
    init_damping: float = 1e-5
    damping_decrease: float = 0.35
    damping_increase: float = 8.0
    geodesic_acceleration: bool = False
    geodesic_acceptance_ratio: float = 0.8
    test_euler_mean_abs_threshold: float = 1e-4
    transversality_residual_threshold: float = 1e-6
    optimizer: str = "gram-lm"  # "gram-lm" | "adam"
    lr: float = 1e-3
    decay_rate: float = 0.99
    decay_steps: int = 100
    adam_b1: float = 0.9
    adam_b2: float = 0.999


def make_train_t_grid(data_set, dtype):
    if data_set.train_t_values is not None:
        vals = list(data_set.train_t_values)
    else:
        if data_set.train_t_step <= 0:
            raise ValueError("data_set.train_t_step must be positive")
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
    if not vals:
        raise ValueError("training time grid is empty")
    if vals[0] < 0:
        raise ValueError("training time grid must be nonnegative")
    return jnp.asarray(vals, dtype=dtype)


def contiguous_t_grid(T, dtype):
    if T < 0:
        raise ValueError("time horizon must be nonnegative")
    return jnp.arange(0, int(T) + 1, dtype=dtype)


def asset_pricing_sequential(
    y_0: float = 0.08,
    seed: int = 0,
    beta: float = 0.9,
    g: float = -0.1,
    c: float = 0.01,
    price_scale: float | None = None,
    mlp_width: int = 32,
    mlp_depth: int = 3,
    use_float64: bool = True,
    matmul_highest: bool = True,
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = OptimizerSettings(),
    verbose: bool = True,
    record_trajectories: bool = False,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")

    dtype = jnp.float64 if use_float64 else jnp.float32
    p = make_params(beta, y_0, g, c, dtype)
    train_t = make_train_t_grid(data_set, dtype)
    train_t_max = int(jax.device_get(jnp.max(train_t)))
    val_T = train_t_max if data_set.val_T is None else int(data_set.val_T)
    val_t = contiguous_t_grid(val_T, dtype)
    test_t = contiguous_t_grid(data_set.test_T, dtype)
    max_scale_T = max(
        int(train_t_max),
        int(val_T),
        int(data_set.test_T),
        int(data_set.val_tvc_T),
        int(data_set.test_tvc_T),
    )
    scale_t = contiguous_t_grid(max_scale_T, dtype)
    if price_scale is None:
        p_f_scale = np.asarray(jax.device_get(fundamental_prices_at_times(scale_t, p)))
        price_scale = max(1.0, float(np.max(np.abs(p_f_scale))))

    t_center = 0.5 * float(max(train_t_max, data_set.test_T))
    t_scale = max(float(max(train_t_max, data_set.test_T)), 1.0)
    rngs = nnx.Rngs(seed)

    def make_model(rngs):
        return SequentialPriceMLP(
            width=mlp_width,
            depth=mlp_depth,
            price_scale=price_scale,
            t_center=t_center,
            t_scale=t_scale,
            dtype=dtype,
            rngs=rngs,
        )

    graphdef = nnx.split(make_model(nnx.Rngs(0)), nnx.Param)[0]
    max_epochs = opt_set.max_epochs
    train_steps_per_epoch = opt_set.train_steps_per_epoch
    val_loss_threshold = opt_set.val_loss_threshold
    if opt_set.optimizer == "adam":
        if max_epochs == OptimizerSettings.max_epochs:
            max_epochs = 10
        if train_steps_per_epoch == OptimizerSettings.train_steps_per_epoch:
            train_steps_per_epoch = 2000
        if val_loss_threshold == OptimizerSettings.val_loss_threshold:
            val_loss_threshold = 1e-8

    def residual_fn(params, batch):
        m = nnx.merge(graphdef, params)
        residual = pricing_residuals_at_times(batch, m, p) / price_scale
        return residual / jnp.sqrt(residual.size)

    if opt_set.optimizer not in ("gram-lm", "adam"):
        raise ValueError("opt_set.optimizer must be 'gram-lm' or 'adam'")

    def euler_metrics(t_grid, m):
        return tree_to_scalars(euler_metrics_jit(t_grid, m))

    @jax.jit
    def euler_metrics_jit(t_grid, m):
        r = pricing_residuals_at_times(t_grid, m, p)
        return {"euler_mse": jnp.mean(r**2), "euler_mean_abs": jnp.mean(jnp.abs(r))}

    @jax.jit
    def tvc_residual_jit(T, m):
        return tvc_residual_at_time(T, m, p, price_scale)

    def tvc_residual(T, m):
        return tvc_residual_jit(jnp.asarray(T, dtype=dtype), m).item()

    def record_frame(frames, attempt, epoch, step, params):
        m_r = nnx.merge(graphdef, params)
        df = summary_sequence("frame", test_t, m_r, p)
        df.insert(0, "frame", len(frames))
        df.insert(1, "attempt", attempt)
        df.insert(2, "epoch", epoch)
        df.insert(3, "step", step)
        frames.append(df.drop(columns="label"))

    if opt_set.optimizer == "adam":
        schedule = optax.exponential_decay(
            init_value=opt_set.lr,
            transition_steps=opt_set.decay_steps,
            decay_rate=opt_set.decay_rate,
            staircase=True,
        )
        tx = optax.adam(schedule, b1=opt_set.adam_b1, b2=opt_set.adam_b2)

        @jax.jit
        def adam_train_step(params, opt_state, batch):
            def loss_fn(params):
                r = residual_fn(params, batch)
                return jnp.sum(r**2)

            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = tx.update(grads, opt_state)
            return optax.apply_updates(params, updates), opt_state, loss

        frames = []
        accepted = False
        for attempt in range(1, opt_set.num_attempts + 1):
            model = make_model(rngs)
            _, params = nnx.split(model, nnx.Param)
            opt_state = tx.init(params)
            epoch0_df = summary_sequence("epoch0", train_t, model, p)

            compile_start = time.perf_counter()
            warm_params, warm_opt_state, warm_loss = adam_train_step(
                params, opt_state, train_t
            )
            warm_model = nnx.merge(graphdef, warm_params)
            warmup = (
                warm_params,
                warm_opt_state,
                float(warm_loss),
                euler_metrics(val_t, warm_model),
                tvc_residual(data_set.val_tvc_T, warm_model),
            )
            jax.block_until_ready(warmup)
            compile_time = time.perf_counter() - compile_start

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            val_metrics = {"euler_mse": np.nan, "euler_mean_abs": np.nan}
            val_tvc = train_loss = np.nan
            epoch = -1
            for epoch in range(max_epochs):
                for step in range(train_steps_per_epoch):
                    if record_trajectories:
                        record_frame(frames, attempt, epoch, step, params)
                    params, opt_state, loss = adam_train_step(
                        params, opt_state, train_t
                    )
                train_loss = float(loss)

                model = nnx.merge(graphdef, params)
                val_metrics = euler_metrics(val_t, model)
                val_tvc = tvc_residual(data_set.val_tvc_T, model)
                if verbose:
                    print(
                        f"attempt {attempt}, epoch {epoch}: "
                        f"train_mse={train_loss:.3e} "
                        f"val={val_metrics['euler_mse']:.3e} "
                        f"val_tvc={val_tvc:.1e}"
                    )
                if (
                    val_metrics["euler_mse"] < val_loss_threshold
                    and val_tvc < opt_set.val_tvc_threshold
                ):
                    stopping_reason = "early_stopping_met"
                    break
                diverged = not np.isfinite(train_loss)
                diverged = diverged or not (
                    np.isfinite(val_metrics["euler_mse"]) and np.isfinite(val_tvc)
                )
                if diverged:
                    stopping_reason = "loss_divergence"
                    break
                if time.perf_counter() - start_time > opt_set.max_train_time:
                    stopping_reason = "max_time_reached"
                    break
            train_time = time.perf_counter() - start_time
            model = nnx.merge(graphdef, params)
            final_train_df = summary_sequence("final_train", train_t, model, p)

            if record_trajectories:
                record_frame(frames, attempt, epoch + 1, 0, params)

            test_df = summary_sequence("test", test_t, model, p)
            test_metrics = euler_metrics(test_t, model)
            transversality_residual = tvc_residual(data_set.test_tvc_T, model)
            accepted = (
                test_metrics["euler_mean_abs"]
                < opt_set.test_euler_mean_abs_threshold
                and transversality_residual
                < opt_set.transversality_residual_threshold
            )
            if accepted:
                break

    else:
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
        def train_step(params, lm_state, batch):
            return solver.update(params, lm_state, batch)

        frames = []
        accepted = False
        for attempt in range(1, opt_set.num_attempts + 1):
            model = make_model(rngs)
            _, params = nnx.split(model, nnx.Param)
            lm_state = solver.init()
            epoch0_df = summary_sequence("epoch0", train_t, model, p)

            compile_start = time.perf_counter()
            warm_params, warm_lm_state, warm_info = train_step(params, lm_state, train_t)
            warm_model = nnx.merge(graphdef, warm_params)
            warmup = (
                warm_params,
                warm_lm_state,
                float(warm_info.loss),
                float(warm_info.loss_candidate),
                euler_metrics(val_t, warm_model),
                tvc_residual(data_set.val_tvc_T, warm_model),
            )
            jax.block_until_ready(warmup)
            compile_time = time.perf_counter() - compile_start

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            val_metrics = {"euler_mse": np.nan, "euler_mean_abs": np.nan}
            val_tvc = train_loss = np.nan
            epoch = -1
            for epoch in range(max_epochs):
                for step in range(train_steps_per_epoch):
                    if record_trajectories:
                        record_frame(frames, attempt, epoch, step, params)
                    params, lm_state, info = train_step(params, lm_state, train_t)
                train_loss = float(info.loss)
                if not np.isfinite(train_loss):
                    train_loss = float(info.loss_old)

                model = nnx.merge(graphdef, params)
                val_metrics = euler_metrics(val_t, model)
                val_tvc = tvc_residual(data_set.val_tvc_T, model)
                if verbose:
                    print(
                        f"attempt {attempt}, epoch {epoch}: train_ssq={train_loss:.3e} "
                        f"val={val_metrics['euler_mse']:.3e} val_tvc={val_tvc:.1e} "
                        f"damping={float(lm_state.damping):.1e}"
                    )
                if (
                    val_metrics["euler_mse"] < val_loss_threshold
                    and val_tvc < opt_set.val_tvc_threshold
                ):
                    stopping_reason = "early_stopping_met"
                    break
                diverged = not np.isfinite(float(info.loss_candidate))
                diverged = diverged or not (
                    np.isfinite(val_metrics["euler_mse"]) and np.isfinite(val_tvc)
                )
                if diverged:
                    stopping_reason = "loss_divergence"
                    break
                if time.perf_counter() - start_time > opt_set.max_train_time:
                    stopping_reason = "max_time_reached"
                    break
            train_time = time.perf_counter() - start_time
            model = nnx.merge(graphdef, params)
            final_train_df = summary_sequence("final_train", train_t, model, p)

            if record_trajectories:
                record_frame(frames, attempt, epoch + 1, 0, params)

            test_df = summary_sequence("test", test_t, model, p)
            test_metrics = euler_metrics(test_t, model)
            transversality_residual = tvc_residual(data_set.test_tvc_T, model)
            accepted = (
                test_metrics["euler_mean_abs"] < opt_set.test_euler_mean_abs_threshold
                and transversality_residual < opt_set.transversality_residual_threshold
            )
            if accepted:
                break

    p_test = test_df["p_t"].to_numpy()
    p_f_test = test_df["p_f_t"].to_numpy()
    p_rel_error = test_df["p_rel_error"].to_numpy()
    test_abs_relative_price_error = float(np.mean(np.abs(p_rel_error)))
    bubble_mse = float(np.mean((p_test - p_f_test) ** 2))
    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None
    df_summary = pd.concat(
        [epoch0_df, final_train_df, test_df], ignore_index=True
    )

    results = {
        "y_0": y_0,
        "beta": beta,
        "g": g,
        "c": c,
        "seed": seed,
        "optimizer": opt_set.optimizer,
        "train_loss": train_loss,
        "val_loss": val_metrics["euler_mse"],
        "val_tvc": val_tvc,
        "test_loss": test_metrics["euler_mse"],
        "test_euler_mean_abs": test_metrics["euler_mean_abs"],
        "test_abs_relative_price_error": test_abs_relative_price_error,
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
        "train_t_min": int(np.asarray(train_t)[0]),
        "train_t_max": int(np.asarray(train_t)[-1]),
        "num_train_t": int(train_t.shape[0]),
        "val_T": int(val_T),
        "test_T": int(data_set.test_T),
        "val_tvc_T": int(data_set.val_tvc_T),
        "test_tvc_T": int(data_set.test_tvc_T),
        "price_scale": price_scale,
        "H_0": float(jax.device_get(p.H[0])),
        "H_1": float(jax.device_get(p.H[1])),
    }

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    return results, {
        "model": model,
        "trajectories": df_trajectories,
        "summary_trajectories": df_summary,
        "train_t": np.asarray(train_t, dtype=int),
    }


if __name__ == "__main__":
    jsonargparse.CLI(asset_pricing_sequential)
