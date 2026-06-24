from __future__ import annotations

import functools
import math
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
    alpha: jax.Array
    beta: jax.Array
    delta: jax.Array
    g: jax.Array
    sigma: jax.Array
    z_0: jax.Array
    k_0: jax.Array
    a: jax.Array
    b1: jax.Array
    b2: jax.Array
    k_thr: jax.Array


@dataclass
class DataSettings:
    train_t_min: int = 0
    train_t_max: int = 29
    train_t_step: int = 1
    train_t_extra_points: list[int] | None = None
    train_t_values: list[int] | None = None
    test_T: int = 50
    test_tvc_T: int = 200
    baseline_T: int = 220
    # Late-time horizon for reading the settled kappa to classify the butterfly
    # basin. Short on purpose: the policy is k(t), not an iterated map, so a far
    # extrapolation would amplify any learned-growth-rate error exponentially.
    settle_T: int = 50


# The shared OptimizerSettings has no field defaults, so this driver's full set of
# defaults lives here. Importable for callers (e.g. notebooks) that want to override
# a few fields via dataclasses.replace(DEFAULT_OPTIMIZER_SETTINGS, ...).
DEFAULT_OPTIMIZER_SETTINGS = OptimizerSettings(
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
)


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
def make_params(alpha, beta, delta, g, sigma, z_0, k_0, a, b1, b2, k_thr, dtype):
    return StructuralParameters(
        alpha=jnp.asarray(alpha, dtype=dtype),
        beta=jnp.asarray(beta, dtype=dtype),
        delta=jnp.asarray(delta, dtype=dtype),
        g=jnp.asarray(g, dtype=dtype),
        sigma=jnp.asarray(sigma, dtype=dtype),
        z_0=jnp.asarray(z_0, dtype=dtype),
        k_0=jnp.asarray(k_0, dtype=dtype),
        a=jnp.asarray(a, dtype=dtype),
        b1=jnp.asarray(b1, dtype=dtype),
        b2=jnp.asarray(b2, dtype=dtype),
        k_thr=jnp.asarray(k_thr, dtype=dtype),
    )


# Productivity DGP  z_t = z_0 (1+g)^t.  Fills data["z_t"]/["z_tp1"] and the diagnostics; the ML
# solver only ever sees those precomputed values, never g.
def z(t, p):
    return p.z_0 * (1.0 + p.g) ** t


# f(z,k) = z a max(kappa^alpha, b1 kappa^alpha - b2), kappa = k/z
def production(z, k, p):
    kappa = k / z
    base = kappa**p.alpha
    return z * p.a * jnp.maximum(base, p.b1 * base - p.b2)


# f'(k): marginal product of capital, kinked at kappa = k_thr
def mpk(z, k, p):
    kappa = k / z
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.k_thr, p.b1 * base, base)


# c = f(z,k) + (1-delta) k - k'  (floored at 1e-12)
def consumption(z, k, k_next, p):
    return jnp.maximum(production(z, k, p) + (1.0 - p.delta) * k - k_next, 1e-12)


# Euler: sigma log(c'/c) = log(beta (1 - delta + f'(k')))
# `k` is the capital-path function k(t); k_t/k_tp1/k_tp2 are its values.
def euler_residual(k, data, p):
    t = data["t"]
    k_t = jax.vmap(k)(t)
    k_tp1 = jax.vmap(k)(t + 1.0)
    k_tp2 = jax.vmap(k)(t + 2.0)
    c_t = consumption(data["z_t"], k_t, k_tp1, p)
    c_tp1 = consumption(data["z_tp1"], k_tp1, k_tp2, p)
    return p.sigma * jnp.log(c_tp1 / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + mpk(data["z_tp1"], k_tp1, p))
    )


# residual = [Euler ; k(0) - k_0] / sqrt(size)
def training_residual(k, data, p):
    euler = euler_residual(k, data, p)
    ic = k(jnp.asarray(0.0, dtype=euler.dtype)) - p.k_0
    resid = jnp.concatenate([euler, jnp.atleast_1d(ic)])
    return resid / jnp.sqrt(resid.size)


# Natural-log transversality (no-bubble) residual at one (large) horizon t:
#   log( beta^t u'(c_t) k_{t+1} ) = t*log(beta) - sigma*log(c_t) + log(k_{t+1}),   u'(c)=c^{-sigma}.
# The TVC requires this -> -inf; a converged solution sits well below 0 (~ -20 at t=200), while an
# over-accumulation (capital bubble) drives it positive. Computed in logs for numerical stability
# (never forms beta^t or c^{-sigma}); uses c(t)/k(t+1) directly, so g enters only via z_t inside
# consumption().
def log_tvc_residual(t, k, p):
    t = jnp.asarray(t)
    c_t = consumption(z(t, p), k(t), k(t + 1.0), p)
    return t * jnp.log(p.beta) - p.sigma * jnp.log(c_t) + jnp.log(k(t + 1.0))


# Detrended economics (kappa = k/z), for the shooting baseline + the c_bar diagnostic.
def fhat(kappa, p):
    base = kappa**p.alpha
    return p.a * jnp.maximum(base, p.b1 * base - p.b2)


# Detrended resource constraint c~ = fhat(kappa) + (1-delta)kappa - (1+g)kappa'. Used by
# shooting_baseline's euler_det and to build the c_bar diagnostic in benchmark() only.
def c_tilde(kappa, kappa_next, p):
    return jnp.maximum(
        fhat(kappa, p) + (1.0 - p.delta) * kappa - (1.0 + p.g) * kappa_next, 1e-12
    )


@functools.lru_cache(maxsize=None)
def shooting_baseline(
    alpha, beta, delta, g, sigma, a, b1, b2, k_thr, kappa_0, kappa_ss, n, use_float64
):
    dtype = jnp.float64 if use_float64 else jnp.float32
    p = make_params(alpha, beta, delta, g, sigma, 1.0, 1.0, a, b1, b2, k_thr, dtype)

    # Detrended Euler residual (used only here): c_tilde + the marginal product fhat_k inlined.
    def euler_det(kappa, kappa_next, kappa_next2):
        c_t = c_tilde(kappa, kappa_next, p)
        c_next = c_tilde(kappa_next, kappa_next2, p)
        base = p.a * p.alpha * kappa_next ** (p.alpha - 1.0)
        fhat_k_next = jnp.where(kappa_next > p.k_thr, p.b1 * base, base)
        return p.sigma * jnp.log((1.0 + p.g) * c_next / c_t) - jnp.log(
            p.beta * (1.0 - p.delta + fhat_k_next)
        )

    def residual(interior, _batch):
        path = jnp.concatenate(
            [
                jnp.array([kappa_0], dtype=dtype),
                interior,
                jnp.array([kappa_ss], dtype=dtype),
            ]
        )
        return jax.vmap(lambda i: euler_det(path[i], path[i + 1], path[i + 2]))(
            jnp.arange(n - 1)
        )

    solver = UnderdeterminedLevenbergMarquardt(residual, jac="vjp", init_damping=1e-3)

    @jax.jit
    def step(x, state):
        return solver.update(x, state, None)

    x = jnp.linspace(kappa_0, kappa_ss, n + 1, dtype=dtype)[1:-1]
    state = solver.init(dtype)
    loss = float("inf")
    for _ in range(400):
        x, state, info = step(x, state)
        loss = float(info.loss)
        if loss < 1e-22:
            break
    path = jnp.concatenate(
        [jnp.array([kappa_0], dtype=dtype), x, jnp.array([kappa_ss], dtype=dtype)]
    )
    return np.asarray(path), loss


def snapshot(data, k, p, step=None):
    t = data["t"]
    k_t = jax.vmap(k)(t)
    k_tp1 = jax.vmap(k)(t + 1.0)
    c_t = consumption(data["z_t"], k_t, k_tp1, p)
    k_rel_error = (k_t - data["k_bar"]) / jnp.maximum(jnp.abs(data["k_bar"]), 1e-12)
    c_rel_error = (c_t - data["c_bar"]) / jnp.maximum(jnp.abs(data["c_bar"]), 1e-12)
    cols = jax.device_get(
        {
            "z": data["z_t"],
            "k": k_t,
            "c": c_t,
            "k_bar": data["k_bar"],
            "c_bar": data["c_bar"],
            "k_rel_error": k_rel_error,
            "k_abs_rel_error": jnp.abs(k_rel_error),
            "c_rel_error": c_rel_error,
            "c_abs_rel_error": jnp.abs(c_rel_error),
            "euler_residual": euler_residual(k, data, p),
        }
    )
    df = pd.DataFrame({"t": np.asarray(t, dtype=int), **cols})
    if step is not None:
        df.insert(0, "step", step)
    return df


def growth_sequential(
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
    mlp_width: int = 32,
    mlp_depth: int = 3,
    hidden_activation: str = "tanh",
    last_activation: str = "softplus",
    hidden_bias: bool = True,
    last_bias: bool = True,
    output_rescaling: str = "none",  # "none" | "exponential" | "linear"
    use_float64: bool = True,
    matmul_highest: bool = True,
    # Reject (solution_accepted=False) if the log-TVC residual exceeds this (good runs are << 0).
    log_tvc_threshold: float = 1.0,
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = DEFAULT_OPTIMIZER_SETTINGS,
    verbose: bool = True,
    record_snapshots: bool = False,
    measure_compilation: bool = True,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")

    dtype = jnp.float64 if use_float64 else jnp.float32
    # Butterfly (two steady states) is enabled exactly when all of a, b_1, b_2 are given.
    if a is not None and b_1 is not None and b_2 is not None:
        butterfly = True
        a_v, b1_v, b2_v = float(a), float(b_1), float(b_2)
        k_thr = (b2_v / (b1_v - 1.0)) ** (1.0 / alpha)
    else:
        butterfly = False
        a_v, b1_v, b2_v, k_thr = 1.0, 1.0, 0.0, float("inf")
    p = make_params(
        alpha, beta, delta, g, sigma, z_0, k_0, a_v, b1_v, b2_v, k_thr, dtype
    )

    # Steady-state MPK from the Euler eq: beta (1 - delta + f'(k_ss)) = (1+g)^sigma
    mpk_ss = (1.0 + g) ** sigma / beta - (1.0 - delta)

    def kappa_star(branch_factor):
        return (mpk_ss / (alpha * branch_factor)) ** (1.0 / (alpha - 1.0))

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
    baseline_N = max(
        int(data_set.baseline_T), int(data_set.test_T) + 2, int(data_set.test_tvc_T) + 2
    )
    kappa_path, baseline_loss = shooting_baseline(
        float(alpha),
        float(beta),
        float(delta),
        float(g),
        float(sigma),
        a_v,
        b1_v,
        b2_v,
        k_thr,
        k_0 / z_0,
        float(kappa_ss),
        baseline_N,
        use_float64,
    )

    def benchmark(t_grid):
        # Precompute productivity at t and t+1 so the residual reads them from data;
        # k_bar/c_bar are the detrended baseline targets used only for diagnostics.
        idx = np.asarray(t_grid, dtype=int)
        z_t = z(t_grid, p)
        z_tp1 = z(t_grid + 1.0, p)
        kappa = jnp.asarray(kappa_path[idx], dtype=dtype)
        kappa_next = jnp.asarray(kappa_path[idx + 1], dtype=dtype)
        k_bar = z_t * kappa
        c_bar = z_t * c_tilde(kappa, kappa_next, p)
        return {
            "t": t_grid,
            "z_t": z_t,
            "z_tp1": z_tp1,
            "k_bar": k_bar,
            "c_bar": c_bar,
        }

    t_train = make_train_t_grid(data_set, dtype)
    train_data = benchmark(t_train)
    test_data = benchmark(jnp.arange(0, int(data_set.test_T) + 1, dtype=dtype))
    rngs = nnx.Rngs(seed)

    # The head inits near zero, so the untrained output is a flat line at
    # softplus(0) = ln 2; dividing k_0 by ln 2 lifts that flat start up to k_0.
    # The max keeps the standard runs (k_0 <= 0.4) at output_scale = 1.0 (unchanged
    # from a plain softplus head); for the butterfly it starts a high initial
    # condition at k_0, above the kink, so it falls into the correct basin.
    output_scale = max(1.0, k_0 / math.log(2.0))

    # Build a fresh approximation k(t) of the capital path (new random init).
    def make_function_approximation(rngs):
        return SequentialMLP(
            width=mlp_width,
            depth=mlp_depth,
            hidden_activation=hidden_activation,
            last_activation=last_activation,
            hidden_bias=hidden_bias,
            last_bias=last_bias,
            output_rescaling=output_rescaling,
            output_scale=output_scale,
            dtype=dtype,
            rngs=rngs,
        )

    # Fixed graphdef for the hypothesis class so the trainable weights theta are
    # all differentiable; shared by both optimizer interfaces below.
    graphdef, _ = nnx.split(make_function_approximation(nnx.Rngs(0)), nnx.Param)
    accepted = False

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

        @nnx.jit
        def train_step(k, optimizer):
            def loss_fn(m):
                return jnp.sum(training_residual(m, train_data, p) ** 2)

            # Line-search value_fn over the trainable weights theta; harmlessly
            # ignored by optimizers without a line search (e.g. adam).
            def loss_theta(theta):
                return loss_fn(nnx.merge(graphdef, theta))

            loss, grads = nnx.value_and_grad(loss_fn)(k)
            optimizer.update(k, grads, grad=grads, value=loss, value_fn=loss_theta)
            return loss

        compile_time = np.nan
        if measure_compilation:
            # Warmup only triggers/times JIT compilation; Rngs(0) since the random
            # draw is discarded.
            warm_k = make_function_approximation(nnx.Rngs(0))
            warm_opt = nnx.Optimizer(warm_k, tx, wrt=nnx.Param)
            compile_start = time.perf_counter()
            jax.block_until_ready(train_step(warm_k, warm_opt))
            compile_time = time.perf_counter() - compile_start

        for attempt in range(1, opt_set.num_attempts + 1):
            k = make_function_approximation(rngs)
            optimizer = nnx.Optimizer(k, tx, wrt=nnx.Param)
            snapshots = [snapshot(test_data, k, p, 0)] if record_snapshots else []

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            train_loss = np.nan
            step_idx = 0
            for epoch in range(opt_set.max_epochs):
                for _ in range(opt_set.train_steps_per_epoch):
                    loss = train_step(k, optimizer)
                    step_idx += 1
                    if record_snapshots:
                        snapshots.append(snapshot(test_data, k, p, step_idx))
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

        def residual_fn(theta, data):
            return training_residual(nnx.merge(graphdef, theta), data, p)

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

        for attempt in range(1, opt_set.num_attempts + 1):
            k = make_function_approximation(rngs)
            _, theta = nnx.split(k, nnx.Param)
            lm_state = solver.init(dtype)
            snapshots = [snapshot(test_data, k, p, 0)] if record_snapshots else []

            start_time = time.perf_counter()
            stopping_reason = "max_epochs"
            train_loss = np.nan
            step_idx = 0
            for epoch in range(opt_set.max_epochs):
                for _ in range(opt_set.train_steps_per_epoch):
                    theta, lm_state, info = train_step(theta, lm_state)
                    step_idx += 1
                    if record_snapshots:
                        snapshots.append(
                            snapshot(test_data, nnx.merge(graphdef, theta), p, step_idx)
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
            k = nnx.merge(graphdef, theta)
            accepted = stopping_reason == "early_stopping_met"
            if accepted:
                break

    train_df = snapshot(train_data, k, p)
    test_df = snapshot(test_data, k, p)

    test_loss = float((test_df["euler_residual"] ** 2).mean())
    test_euler_mean_abs = float(test_df["euler_residual"].abs().mean())
    test_abs_relative_k_error = float(test_df["k_abs_rel_error"].mean())
    test_abs_relative_c_error = float(test_df["c_abs_rel_error"].mean())

    train_T = int(np.asarray(t_train)[-1])
    interp = test_df[test_df["t"] <= train_T]
    interpolation_euler_mean_abs = float(interp["euler_residual"].abs().mean())
    interpolation_abs_relative_k_error = float(interp["k_abs_rel_error"].mean())
    interpolation_abs_relative_c_error = float(interp["c_abs_rel_error"].mean())

    log_tvc = float(
        log_tvc_residual(jnp.asarray(data_set.test_tvc_T, dtype=dtype), k, p)
    )
    # TVC holds when log(beta^t u'(c) k') -> -inf; reject an over-accumulation (capital bubble),
    # which drives it positive. A collapse goes very negative and is (correctly) not rejected --
    # that is an Euler/feasibility failure, not a transversality one.
    transversality_ok = bool(log_tvc < log_tvc_threshold)
    accepted = accepted and transversality_ok

    results = {
        "k_0": k_0,
        "z_0": z_0,
        "beta": beta,
        "alpha": alpha,
        "delta": delta,
        "g": g,
        "sigma": sigma,
        "seed": seed,
        "optimizer": opt_set.optimizer,
        "train_loss": train_loss,
        "test_loss": test_loss,
        "test_euler_mean_abs": test_euler_mean_abs,
        "test_abs_relative_k_error": test_abs_relative_k_error,
        "test_abs_relative_c_error": test_abs_relative_c_error,
        "interpolation_euler_mean_abs": interpolation_euler_mean_abs,
        "interpolation_abs_relative_k_error": interpolation_abs_relative_k_error,
        "interpolation_abs_relative_c_error": interpolation_abs_relative_c_error,
        "baseline_loss": baseline_loss,
        "log_tvc_residual": log_tvc,
        "transversality_ok": transversality_ok,
        "epochs": epoch + 1,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "train_time": train_time,
        "train_time_success": train_time if accepted else np.nan,
        "compile_time": compile_time,
        "total_params": int(ravel_pytree(nnx.state(k, nnx.Param))[0].size),
        "solution_accepted": bool(accepted),
        "train_T": train_T,
        "num_train_t": int(t_train.shape[0]),
        "test_T": int(data_set.test_T),
        "test_tvc_T": int(data_set.test_tvc_T),
        "mpk_ss": float(mpk_ss),
        "butterfly": butterfly,
    }
    if butterfly:
        # Read the settled kappa off the trained path k(t): average over a short
        # late-time window (the policy is a trajectory, not an iterated map, so a
        # far extrapolation is unreliable), then classify which basin it reached;
        # tolerance is 5% of the kink.
        settle_ts = jnp.arange(
            data_set.settle_T - 4, data_set.settle_T + 1, dtype=dtype
        )
        kappa_settled = float(jnp.mean(jax.vmap(k)(settle_ts) / z(settle_ts, p)))
        tol = 0.05 * k_thr
        correct_ss = k_ss_low if (k_0 / z_0) < k_thr else k_ss_high
        other_ss = k_ss_high if (k_0 / z_0) < k_thr else k_ss_low
        basin_correct = abs(kappa_settled - correct_ss) < tol
        false_positive = (not basin_correct) and abs(kappa_settled - other_ss) < tol
        results.update(
            k_ss_low=k_ss_low,
            k_ss_high=k_ss_high,
            c_ss_low=c_ss_low,
            c_ss_high=c_ss_high,
            k_thr=k_thr,
            kappa_settled=kappa_settled,
            basin_correct=bool(basin_correct and accepted),
            false_positive=bool(false_positive and accepted),
            basin_failed=bool(not (basin_correct or false_positive) or not accepted),
        )
    else:
        results["k_ss"] = float(kappa_ss)
        results["c_ss"] = c_ss
    if output_rescaling == "exponential":
        w = float(k.rescale_weight.value)
        results["rescale_weight"] = w
        results["learned_g"] = float(np.expm1(w))
        if abs(g) > 1e-12:
            results["rescale_rel_error"] = float((w - np.log1p(g)) / np.log1p(g))
    elif output_rescaling == "linear":
        results["rescale_bias"] = float(k.rescale_bias.value)

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    snapshots_df = pd.concat(snapshots, ignore_index=True) if snapshots else None
    return results, {
        "model": k,
        "train_df": train_df,
        "test_df": test_df,
        "snapshots": snapshots_df,
    }


if __name__ == "__main__":
    jsonargparse.CLI(growth_sequential)
