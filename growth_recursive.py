from __future__ import annotations

import functools
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import pandas as pd
from flax import nnx, struct
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

from utilities import OptimizerSettings

# Deterministic recursive neoclassical-growth solver.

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
    alpha: jax.Array
    beta: jax.Array
    delta: jax.Array
    g: jax.Array
    sigma: jax.Array
    a: jax.Array
    b1: jax.Array
    b2: jax.Array
    k_thr: jax.Array


def production(z, k, p):
    kappa = k / z
    base = kappa**p.alpha
    return z * p.a * jnp.maximum(base, p.b1 * base - p.b2)


def mpk(z, k, p):  # marginal product of capital, f'(k)
    kappa = k / z
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.k_thr, p.b1 * base, base)


def consumption(z, k, k_next, p):
    # Budget identity, clamped strictly positive.
    return jnp.maximum(production(z, k, p) + (1.0 - p.delta) * k - k_next, 1e-12)


def euler_residual(state, model, p):
    z, k = state[0], state[1]
    k_next = model(state)
    c_t = consumption(z, k, k_next, p)
    z_next = (1.0 + p.g) * z
    state_next = jnp.array([z_next, k_next])
    k_next2 = model(state_next)
    c_next = consumption(z_next, k_next, k_next2, p)
    return p.sigma * jnp.log(c_next / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + mpk(z_next, k_next, p))
    )


def simulate(state0s, T, model, p):
    # state0s (n, 2) -> trajectories (n, T, 2) and terminal states (n, 2).
    def one_trajectory(state0):
        def step(state, _):
            k_next = model(state)
            z_next = (1.0 + p.g) * state[0]
            return jnp.array([z_next, k_next]), state

        state_T, traj = jax.lax.scan(step, state0, None, length=T)
        return traj, state_T

    return jax.vmap(one_trajectory)(state0s)


def euler_residuals_on_rollout(state0s, T, model, p):
    traj, _ = simulate(state0s, T, model, p)
    flat = traj.reshape(-1, 2)
    return jax.vmap(lambda s: euler_residual(s, model, p))(flat)


def rollout_df(state0s, T, model, p):
    traj, _ = simulate(state0s, T, model, p)
    k_next = jax.vmap(jax.vmap(model))(traj)
    z = traj[..., 0]
    k = traj[..., 1]
    arrays = jax.device_get(
        {
            "z": z,
            "k": k,
            "k_next": k_next,
            "c": consumption(z, k, k_next, p),
            "mpk": mpk(z, k, p),
        }
    )
    n_traj, n_T = arrays["k"].shape
    return pd.DataFrame(
        {
            "trajectory": np.repeat(np.arange(n_traj), n_T),
            "t": np.tile(np.arange(n_T), n_traj),
            **{name: arr.reshape(-1) for name, arr in arrays.items()},
        }
    )


class PolicyMLP(nnx.Module):
    # Homothetic policy net state [z, k] -> next-period capital k'(z, k).
    def __init__(
        self,
        *,
        width,
        depth,
        k_scale,
        kappa_center,
        kappa_scale,
        hidden_activation,
        dtype,
        rngs: nnx.Rngs,
    ):
        self.k_scale = k_scale
        self.kappa_center = kappa_center
        self.kappa_scale = kappa_scale
        self.hidden_activation = ACTIVATIONS[hidden_activation]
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

    def __call__(self, state):
        z, k = state[0], state[1]
        kappa = k / z
        h = jnp.atleast_1d((kappa - self.kappa_center) / self.kappa_scale)
        for lyr in self.layers:
            h = self.hidden_activation(lyr(h))
        raw = self.head(h)[0]
        return z * self.k_scale * jax.nn.softplus(raw)


@dataclass
class DataSettings:
    train_T: int = 40
    train_tvc_T: int = 200
    num_train_trajectories: int = 1
    num_train_tvc_trajectories: int = 0
    num_val_trajectories: int = 0  # 0 => train-as-val (no separate validation)
    test_T: int = 50
    num_test_trajectories: int = 1
    settle_T: int = 400
    redraw_ic: bool = False
    k0_min: float = 0.4
    k0_max: float = 2.5
    z0_min: float = 1.0
    z0_max: float = 1.0
    num_train_draws: int = 16
    baseline_k_min: float = 0.4
    baseline_k_max: float = 25.0
    baseline_grid_size: int = 128
    baseline_T: int = 200
    policy_grid_size: int = 100


# Model-specific stopping / acceptance criteria (defaults baked in, like DataSettings; override
# via the `stop_set` argument). The LM optimizer knobs live in utilities.OptimizerSettings
# (the `opt_set` argument); the TVC penalty weight is the top-level `tvc_penalty` argument.
@dataclass(frozen=True)
class StoppingCriteria:
    max_epochs: int = 50
    max_train_time: float = 15.0
    train_steps_per_epoch: int = 16
    num_attempts: int = 3
    val_loss_threshold: float = 1e-9
    val_tvc_threshold: float = 1e-6
    test_euler_mean_abs_threshold: float = 1e-4
    transversality_residual_threshold: float = 1e-6


# Detrended (kappa = k/z) economics and baselines.
def fhat(kappa, p):
    base = kappa**p.alpha
    return p.a * jnp.maximum(base, p.b1 * base - p.b2)


def fhat_k(kappa, p):
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.k_thr, p.b1 * base, base)


def c_tilde(kappa, kappa_next, p):
    return jnp.maximum(
        fhat(kappa, p) + (1.0 - p.delta) * kappa - (1.0 + p.g) * kappa_next, 1e-12
    )


def euler_detrended(kappa, kappa_next, kappa_next2, p):
    c_t = c_tilde(kappa, kappa_next, p)
    c_next = c_tilde(kappa_next, kappa_next2, p)
    return p.sigma * jnp.log((1.0 + p.g) * c_next / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + fhat_k(kappa_next, p))
    )


def solve_least_squares(residual, x0, *, max_iter=400, tol=1e-22, init_damping=1e-3):
    solver = UnderdeterminedLevenbergMarquardt(
        residual, jac="vjp", linear_solver="cholesky", init_damping=init_damping
    )

    @jax.jit
    def step(x, state):
        return solver.update(x, state, None)

    x = x0
    state = solver.init(x.dtype)
    loss = float("inf")
    for _ in range(max_iter):
        x, state, info = step(x, state)
        loss = float(info.loss)
        if loss < tol:
            break
    return x, loss


def make_params(alpha, beta, delta, g, sigma, a, b1, b2, k_thr, dtype):
    return Params(
        alpha=jnp.asarray(alpha, dtype=dtype),
        beta=jnp.asarray(beta, dtype=dtype),
        delta=jnp.asarray(delta, dtype=dtype),
        g=jnp.asarray(g, dtype=dtype),
        sigma=jnp.asarray(sigma, dtype=dtype),
        a=jnp.asarray(a, dtype=dtype),
        b1=jnp.asarray(b1, dtype=dtype),
        b2=jnp.asarray(b2, dtype=dtype),
        k_thr=jnp.asarray(k_thr, dtype=dtype),
    )


@functools.lru_cache(maxsize=None)
def shooting_baseline(econ, kappa_0, kappa_ss, N, use_float64):
    # Shooting two-point BVP for the detrended path kappa_0..kappa_N, terminal
    # anchored at kappa_ss; unknowns are the interior nodes.
    dtype = jnp.float64 if use_float64 else jnp.float32
    p = make_params(*econ, dtype)

    def residual(interior, _batch):
        path = jnp.concatenate(
            [
                jnp.array([kappa_0], dtype=dtype),
                interior,
                jnp.array([kappa_ss], dtype=dtype),
            ]
        )
        return jax.vmap(
            lambda i: euler_detrended(path[i], path[i + 1], path[i + 2], p)
        )(jnp.arange(N - 1))

    interior0 = jnp.linspace(kappa_0, kappa_ss, N + 1, dtype=dtype)[1:-1]
    interior, loss = solve_least_squares(residual, interior0)
    path = jnp.concatenate(
        [
            jnp.array([kappa_0], dtype=dtype),
            interior,
            jnp.array([kappa_ss], dtype=dtype),
        ]
    )
    return np.asarray(path), loss


@functools.lru_cache(maxsize=None)
def collocation_baseline(econ, kappa_min, kappa_max, grid_size, use_float64):
    # 1-D detrended Euler collocation for the homothetic policy phi(kappa) = kappa'.
    dtype = jnp.float64 if use_float64 else jnp.float32
    p = make_params(*econ, dtype)
    nodes = jnp.linspace(kappa_min, kappa_max, grid_size, dtype=dtype)

    def residual(phi_vals, _batch):
        phi_next = jnp.interp(phi_vals, nodes, phi_vals)
        c_t = c_tilde(nodes, phi_vals, p)
        c_next = c_tilde(phi_vals, phi_next, p)
        return p.sigma * jnp.log((1.0 + p.g) * c_next / c_t) - jnp.log(
            p.beta * (1.0 - p.delta + fhat_k(phi_vals, p))
        )

    phi_vals, loss = solve_least_squares(residual, nodes)
    return np.asarray(nodes), np.asarray(phi_vals), loss


def path_summary(kappa_path, z_0, g, p):
    T = len(kappa_path) - 1
    z = z_0 * (1.0 + g) ** np.arange(T)
    kappa = np.asarray(kappa_path[:T])
    kappa_next = np.asarray(kappa_path[1 : T + 1])
    return pd.DataFrame(
        {
            "trajectory": 0,
            "t": np.arange(T),
            "z": z,
            "k": z * kappa,
            "k_next": (1.0 + g) * z * kappa_next,
            "c": z * np.asarray(c_tilde(kappa, kappa_next, p)),
            "mpk": np.asarray(fhat_k(kappa, p)),
        }
    )


def collocation_summary(test_ics_np, nodes, phi_vals, T, g, p):
    rows = []
    for i in range(test_ics_np.shape[0]):
        z_t, k_t = test_ics_np[i, 0], test_ics_np[i, 1]
        for t in range(T):
            kappa = k_t / z_t
            kappa_next = float(np.interp(kappa, nodes, phi_vals))
            z_next = (1.0 + g) * z_t
            k_next = z_next * kappa_next
            rows.append(
                {
                    "trajectory": i,
                    "t": t,
                    "z": z_t,
                    "k": k_t,
                    "k_next": k_next,
                    "c": z_t * float(c_tilde(kappa, kappa_next, p)),
                    "mpk": float(fhat_k(kappa, p)),
                }
            )
            z_t, k_t = z_next, k_next
    return pd.DataFrame(rows)


def stop_reason(val_mse, val_tvc, diverged, elapsed, stop_set):
    if val_mse < stop_set.val_loss_threshold and val_tvc < stop_set.val_tvc_threshold:
        return "early_stopping_met"
    if diverged:
        return "loss_divergence"
    if elapsed > stop_set.max_train_time:
        return "max_time_reached"
    return None


def growth_recursive(
    k_0: float = 0.4,
    z_0: float = 1.0,
    seed: int = 0,
    beta: float = 0.9,
    alpha: float = 1.0 / 3.0,
    delta: float = 0.1,
    g: float = 0.0,
    sigma: float = 1.0,
    # Butterfly (multiple steady state) production: set all three to enable.
    a: float | None = None,
    b_1: float | None = None,
    b_2: float | None = None,
    k_scale: float | None = None,
    mlp_width: int = 16,
    mlp_depth: int = 3,
    hidden_activation: str = "silu",
    use_float64: bool = True,
    matmul_highest: bool = True,
    data_set: DataSettings = DataSettings(),
    # Optimizer settings (shared utilities.OptimizerSettings): this gram-lm-only driver overrides
    # just the LM fields inline with its tuned values and ignores the rest (optimizer/adam/lbfgs);
    # jsonargparse merges partial --opt_set overrides over this instance.
    opt_set: OptimizerSettings = OptimizerSettings(
        init_damping=2.2e-6,
        damping_decrease=0.352,
        damping_increase=9.57,
        geodesic_acceleration=True,
        geodesic_acceptance_ratio=0.897,
    ),
    # Stopping / acceptance criteria (defaults baked into the struct; override via --stop_set).
    stop_set: StoppingCriteria = StoppingCriteria(),
    # Weight on the transversality penalty row in the training residual (used when
    # data_set.num_train_tvc_trajectories > 0, e.g. the butterfly experiments).
    tvc_penalty: float = 4.23,
    verbose: bool = True,
    record_trajectories: bool = False,
    measure_compilation: bool = True,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")

    dtype = jnp.float64 if use_float64 else jnp.float32
    butterfly = not (a is None or b_1 is None or b_2 is None)
    if butterfly:
        a_v, b1_v, b2_v = float(a), float(b_1), float(b_2)
        k_thr = (b2_v / (b1_v - 1.0)) ** (1.0 / alpha)
    else:
        a_v, b1_v, b2_v, k_thr = 1.0, 1.0, 0.0, float("inf")
    econ = (alpha, beta, delta, g, sigma, a_v, b1_v, b2_v, k_thr)
    p = make_params(*econ, dtype)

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
        kappa_center = k_thr
        kappa_scale = max(k_thr, 1.0)
    else:
        k_ss = kappa_star(a_v)
        kappa_ss = k_ss
        c_ss = float(fhat(k_ss, p) - (delta + g) * k_ss)
        kappa_center = kappa_ss
        kappa_scale = kappa_ss

    k_scale = k_0 if k_scale is None else k_scale
    rngs = nnx.Rngs(seed)

    def make_model(rngs):
        return PolicyMLP(
            width=mlp_width,
            depth=mlp_depth,
            k_scale=k_scale,
            kappa_center=kappa_center,
            kappa_scale=kappa_scale,
            hidden_activation=hidden_activation,
            dtype=dtype,
            rngs=rngs,
        )

    graphdef = nnx.split(make_model(nnx.Rngs(0)), nnx.Param)[0]

    ic_rng = np.random.default_rng(seed)
    single_ic = jnp.array([[z_0, k_0]], dtype=dtype)

    def draw_ics(n):
        if not data_set.redraw_ic:
            return jnp.broadcast_to(single_ic, (n, 2))
        k = ic_rng.uniform(data_set.k0_min, data_set.k0_max, n)
        z = ic_rng.uniform(data_set.z0_min, data_set.z0_max, n)
        return jnp.asarray(np.stack([z, k], axis=1), dtype=dtype)

    num_euler_ic = (
        data_set.num_train_draws
        if data_set.redraw_ic
        else data_set.num_train_trajectories
    )
    num_tvc_ic = (
        data_set.num_train_draws
        if data_set.redraw_ic
        else data_set.num_train_tvc_trajectories
    )
    train_T = data_set.train_T
    train_tvc_T = data_set.train_tvc_T

    def residual_fn(params, batch):
        m = nnx.merge(graphdef, params)
        euler_ics, tvc_ics = batch
        euler = euler_residuals_on_rollout(euler_ics, train_T, m, p)
        resid = euler / jnp.sqrt(euler.size)
        if num_tvc_ic == 0:
            return resid
        _, final = simulate(tvc_ics, train_tvc_T, m, p)
        z_T, k_T = final[:, 0], final[:, 1]
        k_Tp1 = jax.vmap(m)(final)
        c_T = consumption(z_T, k_T, k_Tp1, p)
        c_tilde_T = jnp.maximum(c_T / z_T, 1e-12)
        kappa_Tp1 = k_Tp1 / ((1.0 + p.g) * z_T)
        discount = (p.beta * (1.0 + p.g) ** (1.0 - p.sigma)) ** train_tvc_T
        tvc = discount * c_tilde_T ** (-p.sigma) * kappa_Tp1 / k_scale
        return jnp.concatenate([resid, jnp.sqrt(tvc_penalty) * tvc])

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
    def euler_metrics_jit(state0s, m):
        r = euler_residuals_on_rollout(state0s, train_T, m, p)
        return {"euler_mse": jnp.mean(r**2), "euler_mean_abs": jnp.mean(jnp.abs(r))}

    def euler_metrics(state0s, m):
        return jax.tree.map(lambda x: x.item(), euler_metrics_jit(state0s, m))

    @jax.jit
    def tvc_residual_jit(state0s, m):
        _, final = simulate(state0s, train_tvc_T, m, p)
        z_T, k_T = final[:, 0], final[:, 1]
        k_Tp1 = jax.vmap(m)(final)
        c_tilde_T = jnp.maximum(consumption(z_T, k_T, k_Tp1, p) / z_T, 1e-12)
        kappa_Tp1 = k_Tp1 / ((1.0 + p.g) * z_T)
        discount = (p.beta * (1.0 + p.g) ** (1.0 - p.sigma)) ** train_tvc_T
        return jnp.mean(
            jnp.abs(discount * c_tilde_T ** (-p.sigma) * kappa_Tp1 / k_scale)
        )

    def tvc_residual(state0s, m):
        return tvc_residual_jit(state0s, m).item()

    frames = []

    def record_frame(attempt, epoch, step, params, ics):
        df = rollout_df(ics, train_T, nnx.merge(graphdef, params), p)
        df.insert(0, "frame", len(frames))
        df.insert(1, "attempt", attempt)
        df.insert(2, "epoch", epoch)
        df.insert(3, "step", step)
        frames.append(df)

    accepted = False
    compile_time = np.nan
    validate = data_set.num_val_trajectories > 0
    for attempt in range(1, stop_set.num_attempts + 1):
        model = make_model(rngs)
        _, params = nnx.split(model, nnx.Param)
        lm_state = solver.init(dtype)
        batch = (draw_ics(num_euler_ic), draw_ics(num_tvc_ic))

        if measure_compilation:
            # Warm up the jits once to isolate compile time.
            compile_start = time.perf_counter()
            warm_params, warm_lm_state, warm_info = train_step(params, lm_state, batch)
            warm_model = nnx.merge(graphdef, warm_params)
            warm_val_ics = (
                draw_ics(data_set.num_val_trajectories) if validate else batch[0]
            )
            jax.block_until_ready(
                (
                    warm_params,
                    warm_lm_state,
                    float(warm_info.loss),
                    euler_metrics(warm_val_ics, warm_model),
                    tvc_residual(warm_val_ics, warm_model),
                )
            )
            compile_time = time.perf_counter() - compile_start

        start_time = time.perf_counter()
        stopping_reason = "max_epochs"
        val_metrics = {"euler_mse": np.nan, "euler_mean_abs": np.nan}
        val_tvc = train_loss = np.nan
        epoch = -1
        for epoch in range(stop_set.max_epochs):
            for step in range(stop_set.train_steps_per_epoch):
                if record_trajectories:
                    record_frame(attempt, epoch, step, params, batch[0])
                params, lm_state, info = train_step(params, lm_state, batch)
            train_loss = float(info.loss)
            if not np.isfinite(train_loss):
                train_loss = float(info.loss_old)

            model = nnx.merge(graphdef, params)
            check_ics = (
                draw_ics(data_set.num_val_trajectories) if validate else batch[0]
            )
            val_metrics = euler_metrics(check_ics, model)
            val_tvc = tvc_residual(check_ics, model)
            if verbose:
                print(
                    f"attempt {attempt}, epoch {epoch}: train_ssq={train_loss:.3e} "
                    f"val={val_metrics['euler_mse']:.3e} val_tvc={val_tvc:.1e} "
                    f"damping={float(lm_state.damping):.1e}"
                )
            diverged = not np.isfinite(float(info.loss_candidate))
            diverged = diverged or not (
                np.isfinite(val_metrics["euler_mse"]) and np.isfinite(val_tvc)
            )
            reason = stop_reason(
                val_metrics["euler_mse"],
                val_tvc,
                diverged,
                time.perf_counter() - start_time,
                stop_set,
            )
            if reason:
                stopping_reason = reason
                break
            if data_set.redraw_ic:
                batch = (draw_ics(num_euler_ic), draw_ics(num_tvc_ic))
                lm_state = solver.init(dtype)
        train_time = time.perf_counter() - start_time
        model = nnx.merge(graphdef, params)

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, params, batch[0])

        test_ics = draw_ics(data_set.num_test_trajectories)
        test_metrics = euler_metrics(test_ics, model)
        transversality_residual = tvc_residual(test_ics, model)
        accepted = (
            test_metrics["euler_mean_abs"] < stop_set.test_euler_mean_abs_threshold
            and transversality_residual < stop_set.transversality_residual_threshold
        )
        if accepted:
            break

    # NN test rollout and baseline, aligned on (trajectory, t).
    nn_test = rollout_df(test_ics, data_set.test_T, model, p)
    test_ics_np = np.asarray(test_ics)
    if data_set.redraw_ic and not butterfly:
        kappa_min = data_set.baseline_k_min / data_set.z0_max
        kappa_max = data_set.baseline_k_max / data_set.z0_min
        nodes, phi_vals, baseline_loss = collocation_baseline(
            econ,
            float(kappa_min),
            float(kappa_max),
            data_set.baseline_grid_size,
            use_float64,
        )
        base = collocation_summary(test_ics_np, nodes, phi_vals, data_set.test_T, g, p)
    else:
        kappa_path, baseline_loss = shooting_baseline(
            econ, k_0 / z_0, float(kappa_ss), data_set.baseline_T, use_float64
        )
        one = path_summary(kappa_path, z_0, g, p).iloc[: data_set.test_T]
        base = pd.concat(
            [one.assign(trajectory=i) for i in range(test_ics_np.shape[0])],
            ignore_index=True,
        )

    test_df = nn_test.merge(
        base[["trajectory", "t", "k", "k_next", "c", "mpk"]],
        on=["trajectory", "t"],
        suffixes=("", "_bar"),
    )
    test_df["k_rel_error"] = (test_df["k"] - test_df["k_bar"]) / test_df[
        "k_bar"
    ].abs().clip(lower=1e-12)
    test_df["k_abs_rel_error"] = test_df["k_rel_error"].abs()
    test_df["c_rel_error"] = (test_df["c"] - test_df["c_bar"]) / test_df[
        "c_bar"
    ].abs().clip(lower=1e-12)
    test_df["c_abs_rel_error"] = test_df["c_rel_error"].abs()
    test_abs_relative_policy_error = float(test_df["k_abs_rel_error"].mean())

    # Detrended policy function kappa'(kappa): trained net vs the collocation policy,
    # detrended by z' = (1+g) so the 45-degree fixed points are the steady states.
    lo, hi = sorted((k_0 / z_0, float(kappa_ss)))
    margin = 0.05 * (hi - lo) + 1e-6
    kappa_grid = np.linspace(lo - margin, hi + margin, data_set.policy_grid_size)
    states = jnp.asarray(
        np.stack([np.ones_like(kappa_grid), kappa_grid], axis=1), dtype=dtype
    )
    kappa_next_nn = np.asarray(jax.vmap(model)(states)) / (1.0 + g)
    kappa_lo = float(data_set.baseline_k_min)
    kappa_hi = float(data_set.baseline_k_max)
    nodes, phi_vals, _ = collocation_baseline(
        econ, float(kappa_lo), float(kappa_hi), data_set.baseline_grid_size, use_float64
    )
    policy_df = pd.DataFrame(
        {
            "kappa": kappa_grid,
            "kappa_next_nn": kappa_next_nn,
            "kappa_next_bar": np.interp(kappa_grid, nodes, phi_vals),
        }
    )

    results = {
        "k_0": k_0,
        "z_0": z_0,
        "beta": beta,
        "alpha": alpha,
        "delta": delta,
        "g": g,
        "sigma": sigma,
        "mpk_ss": mpk_ss,
        "seed": seed,
        "train_loss": train_loss,
        "val_loss": val_metrics["euler_mse"],
        "val_tvc": val_tvc,
        "test_loss": test_metrics["euler_mse"],
        "test_euler_mean_abs": test_metrics["euler_mean_abs"],
        "test_abs_relative_policy_error": test_abs_relative_policy_error,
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
        "train_T": train_T,
        "test_T": int(data_set.test_T),
        "butterfly": butterfly,
    }
    if butterfly:
        # Forward-iterate the trained policy to settle_T and classify the basin it
        # reaches; tolerance is 5% of the kink.
        _, final = simulate(single_ic, data_set.settle_T, model, p)
        kappa_final = float(final[0, 1] / final[0, 0])
        tol = 0.05 * k_thr
        correct_ss = k_ss_low if (k_0 / z_0) < k_thr else k_ss_high
        other_ss = k_ss_high if (k_0 / z_0) < k_thr else k_ss_low
        basin_correct = abs(kappa_final - correct_ss) < tol
        false_positive = (not basin_correct) and abs(kappa_final - other_ss) < tol
        results.update(
            k_ss_low=k_ss_low,
            k_ss_high=k_ss_high,
            c_ss_low=c_ss_low,
            c_ss_high=c_ss_high,
            k_thr=k_thr,
            kappa_settled=kappa_final,
            basin_correct=bool(basin_correct and accepted),
            false_positive=bool(false_positive and accepted),
            basin_failed=bool(not (basin_correct or false_positive) or not accepted),
        )
    else:
        results["k_ss"] = k_ss
        results["c_ss"] = c_ss

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None
    return results, {
        "model": model,
        "test_df": test_df,
        "policy_df": policy_df,
        "trajectories": df_trajectories,
    }


if __name__ == "__main__":
    jsonargparse.CLI(growth_recursive)
