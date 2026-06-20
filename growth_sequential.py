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

# Deterministic sequence-space optimal-growth solver. The model is the same
# deterministic RBC growth block as growth_recursive.py, but the neural network is
# a direct map from time t to capital k_t rather than a recursive policy
# k'(z_t, k_t). The fixed data are the integer Euler times used in the residual:
# there are no batches, no regenerated data, and an epoch is only a convenient
# early-stopping check after train_steps_per_epoch LM updates.


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Params:
    alpha: jax.Array
    beta: jax.Array
    delta: jax.Array
    g: jax.Array
    sigma: jax.Array
    a: jax.Array
    b1: jax.Array
    b2: jax.Array
    k_thr: jax.Array


def tree_to_scalars(tree):
    return jax.tree.map(lambda x: x.item(), tree)


def production(z, k, p):
    kappa = k / z
    base = kappa**p.alpha
    return z * p.a * jnp.maximum(base, p.b1 * base - p.b2)


def f_k(z, k, p):
    kappa = k / z
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.k_thr, p.b1 * base, base)


def z_at(t, z_0, p):
    return z_0 * (1.0 + p.g) ** t


def consumption(z, k, k_next, p):
    return jnp.maximum(production(z, k, p) + (1.0 - p.delta) * k - k_next, 1e-12)


def fhat(kappa, p):
    base = kappa**p.alpha
    return p.a * jnp.maximum(base, p.b1 * base - p.b2)


def fhat_k(kappa, p):
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.k_thr, p.b1 * base, base)


def c_tilde(kappa, kappa_next, p):
    return jnp.maximum(
        fhat(kappa, p) + (1.0 - p.delta) * kappa - (1.0 + p.g) * kappa_next,
        1e-12,
    )


def euler_detrended(kappa, kappa_next, kappa_next2, p):
    c_t = c_tilde(kappa, kappa_next, p)
    c_next = c_tilde(kappa_next, kappa_next2, p)
    return p.sigma * jnp.log((1.0 + p.g) * c_next / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + fhat_k(kappa_next, p))
    )


def euler_residual_at_t(t, model, p, z_0):
    k_t = model(t)
    k_tp1 = model(t + 1.0)
    k_tp2 = model(t + 2.0)
    z_t = z_at(t, z_0, p)
    z_tp1 = z_at(t + 1.0, z_0, p)
    c_t = consumption(z_t, k_t, k_tp1, p)
    c_tp1 = consumption(z_tp1, k_tp1, k_tp2, p)
    return p.sigma * jnp.log(c_tp1 / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + f_k(z_tp1, k_tp1, p))
    )


def euler_residuals_at_times(t_grid, model, p, z_0):
    return jax.vmap(lambda t: euler_residual_at_t(t, model, p, z_0))(t_grid)


def tvc_residual_at_time(T, model, p, z_0, k_scale):
    t = jnp.asarray(T)
    z_t = z_at(t, z_0, p)
    z_tp1 = z_at(t + 1.0, z_0, p)
    k_t = model(t)
    k_tp1 = model(t + 1.0)
    c_t = consumption(z_t, k_t, k_tp1, p)
    c_tilde_t = jnp.maximum(c_t / z_t, 1e-12)
    kappa_tp1 = k_tp1 / z_tp1
    discount = (p.beta * (1.0 + p.g) ** (1.0 - p.sigma)) ** t
    return jnp.abs(discount * c_tilde_t ** (-p.sigma) * kappa_tp1 / k_scale)


def summary_sequence(label, t_grid, model, p, z_0):
    k = jax.vmap(model)(t_grid)
    k_next = jax.vmap(model)(t_grid + 1.0)
    z = z_at(t_grid, z_0, p)
    arrays = jax.device_get(
        {
            "z": z,
            "k": k,
            "k_next": k_next,
            "c": consumption(z, k, k_next, p),
            "mpk": f_k(z, k, p),
            "euler_residual": euler_residuals_at_times(t_grid, model, p, z_0),
        }
    )
    n_T = arrays["k"].shape[0]
    return pd.DataFrame(
        {
            "label": label,
            "trajectory": np.zeros(n_T, dtype=int),
            "t": np.asarray(t_grid, dtype=int),
            **{name: arr.reshape(-1) for name, arr in arrays.items()},
        }
    )


class SequentialPolicyMLP(nnx.Module):
    def __init__(
        self,
        *,
        width,
        depth,
        k_scale,
        t_center,
        t_scale,
        z_0,
        g,
        kappa_anchor,
        anchor_scale,
        steady_state_anchor,
        dtype,
        rngs: nnx.Rngs,
    ):
        self.k_scale = k_scale
        self.t_center = t_center
        self.t_scale = t_scale
        self.z_0 = z_0
        self.g = g
        self.kappa_anchor = kappa_anchor
        self.anchor_scale = anchor_scale
        self.steady_state_anchor = steady_state_anchor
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
        z_t = self.z_0 * (1.0 + self.g) ** t
        kappa_free = self.k_scale * jax.nn.softplus(raw)
        if not self.steady_state_anchor:
            return z_t * kappa_free
        t_pos = jnp.maximum(t, 0.0)
        anchor_weight = t_pos / (t_pos + self.anchor_scale)
        kappa = (1.0 - anchor_weight) * kappa_free + anchor_weight * self.kappa_anchor
        return z_t * kappa


@dataclass
class DataSettings:
    train_t_min: int = 0
    train_t_max: int = 29
    train_t_step: int = 1
    train_t_extra_points: list[int] | None = None
    train_t_values: list[int] | None = None
    val_T: int | None = None
    val_tvc_T: int = 200
    test_T: int = 50
    test_tvc_T: int = 200
    baseline_T: int = 220


@dataclass
class OptimizerSettings:
    max_epochs: int = 50
    max_train_time: float = 15.0
    train_steps_per_epoch: int = 16
    val_loss_threshold: float = 1e-9
    val_tvc_threshold: float = 1e-6
    num_attempts: int = 3
    k0_penalty: float = 1.0
    init_damping: float = 1e-5
    damping_decrease: float = 0.35
    damping_increase: float = 8.0
    geodesic_acceleration: bool = False
    geodesic_acceptance_ratio: float = 0.8
    test_euler_mean_abs_threshold: float = 1e-4
    transversality_residual_threshold: float = 1e-6
    # Adam path (optimizer="adam"); all ignored by the gram-LM solver. The
    # sequence-space data are fixed t grids, so Adam uses the full residual vector
    # every step rather than minibatches or regenerated trajectories.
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


def solve_least_squares(residual, x0, *, max_iter=400, tol=1e-22, init_damping=1e-3):
    solver = UnderdeterminedLevenbergMarquardt(
        residual, jac="vjp", linear_solver="cholesky", init_damping=init_damping
    )

    @jax.jit
    def step(x, state):
        return solver.update(x, state, None)

    x = x0
    state = solver.init()
    loss = float("inf")
    for _ in range(max_iter):
        x, state, info = step(x, state)
        loss = float(info.loss)
        if loss < tol:
            break
    return x, loss


def solve_shooting_baseline(kappa_0, kappa_ss, p, N):
    def residual(interior, _batch):
        path = jnp.concatenate([jnp.array([kappa_0]), interior, jnp.array([kappa_ss])])
        return jax.vmap(
            lambda i: euler_detrended(path[i], path[i + 1], path[i + 2], p)
        )(jnp.arange(N - 1))

    interior0 = jnp.linspace(kappa_0, kappa_ss, N + 1)[1:-1]
    interior, loss = solve_least_squares(residual, interior0)
    path = jnp.concatenate([jnp.array([kappa_0]), interior, jnp.array([kappa_ss])])
    return np.asarray(path), loss


def baseline_summary(kappa_path, z_0, g, p, max_t):
    t = np.arange(int(max_t) + 1)
    z = z_0 * (1.0 + g) ** t
    kappa = np.asarray(kappa_path[: int(max_t) + 1])
    kappa_next = np.asarray(kappa_path[1 : int(max_t) + 2])
    kappa_next2 = np.asarray(kappa_path[2 : int(max_t) + 3])
    k = z * kappa
    k_next = (1.0 + g) * z * kappa_next
    c = z * np.asarray(c_tilde(kappa, kappa_next, p))
    euler = np.asarray(euler_detrended(kappa, kappa_next, kappa_next2, p))
    return pd.DataFrame(
        {
            "label": "baseline",
            "trajectory": 0,
            "t": t,
            "z": z,
            "k": k,
            "k_next": k_next,
            "c": c,
            "mpk": np.asarray(fhat_k(kappa, p)),
            "euler_residual": euler,
        }
    )


def growth_sequential(
    k_0: float = 0.4,
    z_0: float = 1.0,
    seed: int = 0,
    beta: float = 0.9,
    alpha: float = 1.0 / 3.0,
    delta: float = 0.1,
    g: float = 0.0,
    sigma: float = 1.0,
    a: float | None = None,
    b_1: float | None = None,
    b_2: float | None = None,
    k_scale: float | None = None,
    steady_state_anchor: bool = True,
    anchor_scale: float | None = None,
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

    butterfly = not (a is None or b_1 is None or b_2 is None)
    if butterfly:
        a_v, b1_v, b2_v = float(a), float(b_1), float(b_2)
        k_thr = (b2_v / (b1_v - 1.0)) ** (1.0 / alpha)
    else:
        a_v, b1_v, b2_v, k_thr = 1.0, 1.0, 0.0, float("inf")

    p = Params(
        alpha=jnp.asarray(alpha),
        beta=jnp.asarray(beta),
        delta=jnp.asarray(delta),
        g=jnp.asarray(g),
        sigma=jnp.asarray(sigma),
        a=jnp.asarray(a_v),
        b1=jnp.asarray(b1_v),
        b2=jnp.asarray(b2_v),
        k_thr=jnp.asarray(k_thr),
    )

    growth_wedge = (1.0 + g) ** sigma / beta - (1.0 - delta)
    mpk_ss = growth_wedge

    def kappa_star(branch_factor):
        return (growth_wedge / (alpha * branch_factor)) ** (1.0 / (alpha - 1.0))

    if butterfly:
        k_ss_low = kappa_star(a_v)
        k_ss_high = kappa_star(a_v * b1_v)
        kappa_ss = k_ss_low if (k_0 / z_0) < k_thr else k_ss_high
        c_ss_low = float(fhat(k_ss_low, p) - (delta + g) * k_ss_low)
        c_ss_high = float(fhat(k_ss_high, p) - (delta + g) * k_ss_high)
    else:
        k_ss = kappa_star(a_v)
        kappa_ss = k_ss
        c_ss = float(fhat(k_ss, p) - (delta + g) * k_ss)

    k_scale = max(k_0 / z_0, float(kappa_ss)) if k_scale is None else k_scale
    dtype = jnp.float64 if use_float64 else jnp.float32

    train_t = make_train_t_grid(data_set, dtype)
    train_t_max = int(jax.device_get(jnp.max(train_t)))
    val_T = train_t_max if data_set.val_T is None else int(data_set.val_T)
    val_t = contiguous_t_grid(val_T, dtype)
    test_t = contiguous_t_grid(data_set.test_T, dtype)
    t_center = 0.5 * float(max(train_t_max, data_set.test_T))
    t_scale = max(float(max(train_t_max, data_set.test_T)), 1.0)
    anchor_scale = 10.0 if anchor_scale is None else anchor_scale

    rngs = nnx.Rngs(seed)

    def make_model(rngs):
        return SequentialPolicyMLP(
            width=mlp_width,
            depth=mlp_depth,
            k_scale=k_scale,
            t_center=t_center,
            t_scale=t_scale,
            z_0=z_0,
            g=g,
            kappa_anchor=float(kappa_ss),
            anchor_scale=anchor_scale,
            steady_state_anchor=steady_state_anchor,
            dtype=dtype,
            rngs=rngs,
        )

    graphdef = nnx.split(make_model(nnx.Rngs(0)), nnx.Param)[0]
    max_epochs = opt_set.max_epochs
    train_steps_per_epoch = opt_set.train_steps_per_epoch
    val_loss_threshold = opt_set.val_loss_threshold
    if opt_set.optimizer == "adam":
        # Make the opt-in Adam path usable from jsonargparse with only
        # --opt_set.optimizer=adam. These overrides only apply when the shared LM
        # defaults were left untouched.
        if max_epochs == OptimizerSettings.max_epochs:
            max_epochs = 10
        if train_steps_per_epoch == OptimizerSettings.train_steps_per_epoch:
            train_steps_per_epoch = 2000
        if val_loss_threshold == OptimizerSettings.val_loss_threshold:
            val_loss_threshold = 1e-8

    def residual_fn(params, batch):
        m = nnx.merge(graphdef, params)
        euler = euler_residuals_at_times(batch, m, p, z_0)
        k0 = (m(jnp.asarray(0.0, dtype=dtype)) - k_0) / k_scale
        resid = jnp.concatenate(
            [euler, jnp.sqrt(opt_set.k0_penalty) * jnp.atleast_1d(k0)]
        )
        return resid / jnp.sqrt(resid.size)

    if opt_set.optimizer not in ("gram-lm", "adam"):
        raise ValueError("opt_set.optimizer must be 'gram-lm' or 'adam'")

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

        @jax.jit
        def euler_metrics_jit(t_grid, m):
            r = euler_residuals_at_times(t_grid, m, p, z_0)
            return {
                "euler_mse": jnp.mean(r**2),
                "euler_mean_abs": jnp.mean(jnp.abs(r)),
            }

        def euler_metrics(t_grid, m):
            return tree_to_scalars(euler_metrics_jit(t_grid, m))

        @jax.jit
        def tvc_residual_jit(T, m):
            return tvc_residual_at_time(T, m, p, z_0, k_scale)

        def tvc_residual(T, m):
            return tvc_residual_jit(jnp.asarray(T, dtype=dtype), m).item()

        frames = []

        def record_frame(attempt, epoch, step, params):
            m_r = nnx.merge(graphdef, params)
            df = summary_sequence("frame", test_t, m_r, p, z_0)
            df.insert(0, "frame", len(frames))
            df.insert(1, "attempt", attempt)
            df.insert(2, "epoch", epoch)
            df.insert(3, "step", step)
            frames.append(df.drop(columns="label"))

        accepted = False
        for attempt in range(1, opt_set.num_attempts + 1):
            model = make_model(rngs)
            _, params = nnx.split(model, nnx.Param)
            opt_state = tx.init(params)
            epoch0_df = summary_sequence("epoch0", train_t, model, p, z_0)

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
                        record_frame(attempt, epoch, step, params)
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
            final_train_df = summary_sequence("final_train", train_t, model, p, z_0)

            if record_trajectories:
                record_frame(attempt, epoch + 1, 0, params)

            test_df = summary_sequence("test", test_t, model, p, z_0)
            test_metrics = euler_metrics(test_t, model)
            transversality_residual = tvc_residual(data_set.test_tvc_T, model)
            accepted = (
                test_metrics["euler_mean_abs"]
                < opt_set.test_euler_mean_abs_threshold
                and transversality_residual
                < opt_set.transversality_residual_threshold
            )

            baseline_N = max(
                int(data_set.baseline_T),
                int(data_set.test_T) + 2,
                int(data_set.test_tvc_T) + 2,
                int(data_set.val_tvc_T) + 2,
            )
            kappa_path, baseline_loss = solve_shooting_baseline(
                k_0 / z_0, float(kappa_ss), p, baseline_N
            )
            base_df = baseline_summary(kappa_path, z_0, g, p, data_set.test_T)

            k_nn = test_df["k"].to_numpy()
            c_nn = test_df["c"].to_numpy()
            k_base = base_df["k"].to_numpy()
            c_base = base_df["c"].to_numpy()
            test_abs_relative_policy_error = float(
                np.mean(np.abs(k_nn - k_base) / np.maximum(np.abs(k_base), 1e-12))
            )
            test_abs_relative_consumption_error = float(
                np.mean(np.abs(c_nn - c_base) / np.maximum(np.abs(c_base), 1e-12))
            )

            if accepted:
                break

        results = {
            "k_0": k_0,
            "z_0": z_0,
            "mpk_ss": mpk_ss,
            "seed": seed,
            "optimizer": opt_set.optimizer,
            "train_loss": train_loss,
            "val_loss": val_metrics["euler_mse"],
            "val_tvc": val_tvc,
            "test_loss": test_metrics["euler_mse"],
            "test_euler_mean_abs": test_metrics["euler_mean_abs"],
            "test_abs_relative_policy_error": test_abs_relative_policy_error,
            "test_abs_relative_consumption_error": test_abs_relative_consumption_error,
            "baseline_loss": baseline_loss,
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
        }
        if butterfly:
            results["k_ss_low"] = k_ss_low
            results["k_ss_high"] = k_ss_high
            results["c_ss_low"] = c_ss_low
            results["c_ss_high"] = c_ss_high
        else:
            results["k_ss"] = k_ss
            results["c_ss"] = c_ss

        df_trajectories = pd.concat(frames, ignore_index=True) if frames else None
        df_summary = pd.concat(
            [epoch0_df, final_train_df, test_df, base_df], ignore_index=True
        )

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

    @jax.jit
    def euler_metrics_jit(t_grid, m):
        r = euler_residuals_at_times(t_grid, m, p, z_0)
        return {"euler_mse": jnp.mean(r**2), "euler_mean_abs": jnp.mean(jnp.abs(r))}

    def euler_metrics(t_grid, m):
        return tree_to_scalars(euler_metrics_jit(t_grid, m))

    @jax.jit
    def tvc_residual_jit(T, m):
        return tvc_residual_at_time(T, m, p, z_0, k_scale)

    def tvc_residual(T, m):
        return tvc_residual_jit(jnp.asarray(T, dtype=dtype), m).item()

    frames = []

    def record_frame(attempt, epoch, step, params):
        m_r = nnx.merge(graphdef, params)
        df = summary_sequence("frame", test_t, m_r, p, z_0)
        df.insert(0, "frame", len(frames))
        df.insert(1, "attempt", attempt)
        df.insert(2, "epoch", epoch)
        df.insert(3, "step", step)
        frames.append(df.drop(columns="label"))

    accepted = False
    for attempt in range(1, opt_set.num_attempts + 1):
        model = make_model(rngs)
        _, params = nnx.split(model, nnx.Param)
        lm_state = solver.init()
        epoch0_df = summary_sequence("epoch0", train_t, model, p, z_0)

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
                    record_frame(attempt, epoch, step, params)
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
        final_train_df = summary_sequence("final_train", train_t, model, p, z_0)

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, params)

        test_df = summary_sequence("test", test_t, model, p, z_0)
        test_metrics = euler_metrics(test_t, model)
        transversality_residual = tvc_residual(data_set.test_tvc_T, model)
        accepted = (
            test_metrics["euler_mean_abs"] < opt_set.test_euler_mean_abs_threshold
            and transversality_residual < opt_set.transversality_residual_threshold
        )

        baseline_N = max(
            int(data_set.baseline_T),
            int(data_set.test_T) + 2,
            int(data_set.test_tvc_T) + 2,
            int(data_set.val_tvc_T) + 2,
        )
        kappa_path, baseline_loss = solve_shooting_baseline(
            k_0 / z_0, float(kappa_ss), p, baseline_N
        )
        base_df = baseline_summary(kappa_path, z_0, g, p, data_set.test_T)

        k_nn = test_df["k"].to_numpy()
        c_nn = test_df["c"].to_numpy()
        k_base = base_df["k"].to_numpy()
        c_base = base_df["c"].to_numpy()
        test_abs_relative_policy_error = float(
            np.mean(np.abs(k_nn - k_base) / np.maximum(np.abs(k_base), 1e-12))
        )
        test_abs_relative_consumption_error = float(
            np.mean(np.abs(c_nn - c_base) / np.maximum(np.abs(c_base), 1e-12))
        )

        if accepted:
            break

    results = {
        "k_0": k_0,
        "z_0": z_0,
        "mpk_ss": mpk_ss,
        "seed": seed,
        "optimizer": opt_set.optimizer,
        "train_loss": train_loss,
        "val_loss": val_metrics["euler_mse"],
        "val_tvc": val_tvc,
        "test_loss": test_metrics["euler_mse"],
        "test_euler_mean_abs": test_metrics["euler_mean_abs"],
        "test_abs_relative_policy_error": test_abs_relative_policy_error,
        "test_abs_relative_consumption_error": test_abs_relative_consumption_error,
        "baseline_loss": baseline_loss,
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
    }
    if butterfly:
        results["k_ss_low"] = k_ss_low
        results["k_ss_high"] = k_ss_high
        results["c_ss_low"] = c_ss_low
        results["c_ss_high"] = c_ss_high
    else:
        results["k_ss"] = k_ss
        results["c_ss"] = c_ss

    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None
    df_summary = pd.concat(
        [epoch0_df, final_train_df, test_df, base_df], ignore_index=True
    )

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
    jsonargparse.CLI(growth_sequential)
