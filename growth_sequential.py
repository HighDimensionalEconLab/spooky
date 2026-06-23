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
    z_0: jax.Array
    k_0: jax.Array
    a: jax.Array
    b1: jax.Array
    b2: jax.Array
    k_thr: jax.Array


def make_params(alpha, beta, delta, g, sigma, z_0, k_0, a, b1, b2, k_thr, dtype):
    return Params(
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


def z_at(t, p):
    return p.z_0 * (1.0 + p.g) ** t


def production(z, k, p):
    kappa = k / z
    base = kappa**p.alpha
    return z * p.a * jnp.maximum(base, p.b1 * base - p.b2)


def mpk(z, k, p):  # marginal product of capital, f'(k)
    kappa = k / z
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.k_thr, p.b1 * base, base)


def consumption(z, k, k_next, p):
    return jnp.maximum(production(z, k, p) + (1.0 - p.delta) * k - k_next, 1e-12)


def euler_residual(model, data, p):
    t = data["t"]
    k_t = jax.vmap(model)(t)
    k_tp1 = jax.vmap(model)(t + 1.0)
    k_tp2 = jax.vmap(model)(t + 2.0)
    z_t = z_at(t, p)
    z_tp1 = z_at(t + 1.0, p)
    c_t = consumption(z_t, k_t, k_tp1, p)
    c_tp1 = consumption(z_tp1, k_tp1, k_tp2, p)
    return p.sigma * jnp.log(c_tp1 / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + mpk(z_tp1, k_tp1, p))
    )


def training_residual(model, data, p, k0_penalty):
    euler = euler_residual(model, data, p)
    ic = model(jnp.asarray(0.0, dtype=euler.dtype)) - p.k_0
    resid = jnp.concatenate([euler, jnp.sqrt(k0_penalty) * jnp.atleast_1d(ic)])
    return resid / jnp.sqrt(resid.size)


def tvc_residual(t, model, p):
    t = jnp.asarray(t)
    z_t = z_at(t, p)
    z_tp1 = z_at(t + 1.0, p)
    c_t = consumption(z_t, model(t), model(t + 1.0), p)
    c_tilde_t = jnp.maximum(c_t / z_t, 1e-12)
    kappa_tp1 = model(t + 1.0) / z_tp1
    discount = (p.beta * (1.0 + p.g) ** (1.0 - p.sigma)) ** t
    return jnp.abs(discount * c_tilde_t ** (-p.sigma) * kappa_tp1)


# Detrended economics, kappa = k/z.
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


@functools.lru_cache(maxsize=None)
def shooting_baseline(
    alpha, beta, delta, g, sigma, a, b1, b2, k_thr, kappa_0, kappa_ss, n, use_float64
):
    dtype = jnp.float64 if use_float64 else jnp.float32
    p = make_params(alpha, beta, delta, g, sigma, 1.0, 1.0, a, b1, b2, k_thr, dtype)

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
        )(jnp.arange(n - 1))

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


def snapshot(data, model, p, step=None):
    t = data["t"]
    k = jax.vmap(model)(t)
    c = consumption(z_at(t, p), k, jax.vmap(model)(t + 1.0), p)
    k_rel_error = (k - data["k_bar"]) / jnp.maximum(jnp.abs(data["k_bar"]), 1e-12)
    c_rel_error = (c - data["c_bar"]) / jnp.maximum(jnp.abs(data["c_bar"]), 1e-12)
    cols = jax.device_get(
        {
            "z": z_at(t, p),
            "k": k,
            "c": c,
            "k_bar": data["k_bar"],
            "c_bar": data["c_bar"],
            "k_rel_error": k_rel_error,
            "k_abs_rel_error": jnp.abs(k_rel_error),
            "c_rel_error": c_rel_error,
            "c_abs_rel_error": jnp.abs(c_rel_error),
            "euler_residual": euler_residual(model, data, p),
        }
    )
    df = pd.DataFrame({"t": np.asarray(t, dtype=int), **cols})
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


class SequentialPolicyMLP(nnx.Module):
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
        output_scale,
        dtype,
        rngs: nnx.Rngs,
    ):
        self.hidden_activation = ACTIVATIONS[hidden_activation]
        self.last_activation = ACTIVATIONS[last_activation]
        self.output_rescaling = output_rescaling
        # Scales the raw output so the near-zero-init path sits at the problem's
        # capital level rather than at last_activation(0).
        self.output_scale = output_scale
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
        raw = self.last_activation(self.head(h)[0])
        # output_scale sets the initial level for the modes that need one; the
        # linear mode anchors its level through rescale_bias instead.
        if self.output_rescaling == "exponential":
            out = jnp.exp(self.rescale_weight.value * t) * self.output_scale * raw
        elif self.output_rescaling == "linear":
            out = t * raw + self.rescale_bias.value
        else:
            out = self.output_scale * raw
        return out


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


@dataclass
class OptimizerSettings:
    max_epochs: int = 50
    max_train_time: float = 15.0
    train_steps_per_epoch: int = 5
    train_loss_threshold: float = 1e-12
    num_attempts: int = 3
    k0_penalty: float = 1.0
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
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = OptimizerSettings(),
    verbose: bool = True,
    record_snapshots: bool = False,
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
    p = make_params(
        alpha, beta, delta, g, sigma, z_0, k_0, a_v, b1_v, b2_v, k_thr, dtype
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
        idx = np.asarray(t_grid, dtype=int)
        z = z_0 * (1.0 + g) ** idx
        kappa = jnp.asarray(kappa_path[idx], dtype=dtype)
        kappa_next = jnp.asarray(kappa_path[idx + 1], dtype=dtype)
        k_bar = jnp.asarray(z, dtype=dtype) * kappa
        c_bar = jnp.asarray(z, dtype=dtype) * c_tilde(kappa, kappa_next, p)
        return {"t": t_grid, "k_bar": k_bar, "c_bar": c_bar}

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

    def make_model(rngs):
        return SequentialPolicyMLP(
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
                return jnp.sum(
                    training_residual(m, train_data, p, opt_set.k0_penalty) ** 2
                )

            if is_lbfgs:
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

        compile_time = np.nan
        if measure_compilation:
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

    else:

        def residual_fn(params, data):
            return training_residual(
                nnx.merge(graphdef, params), data, p, opt_set.k0_penalty
            )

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

        compile_time = np.nan
        if measure_compilation:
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
            model = nnx.merge(graphdef, params)
            accepted = stopping_reason == "early_stopping_met"
            if accepted:
                break

    train_df = snapshot(train_data, model, p)
    test_df = snapshot(test_data, model, p)

    test_loss = float((test_df["euler_residual"] ** 2).mean())
    test_euler_mean_abs = float(test_df["euler_residual"].abs().mean())
    test_abs_relative_k_error = float(test_df["k_abs_rel_error"].mean())
    test_abs_relative_c_error = float(test_df["c_abs_rel_error"].mean())

    train_T = int(np.asarray(t_train)[-1])
    interp = test_df[test_df["t"] <= train_T]
    interpolation_euler_mean_abs = float(interp["euler_residual"].abs().mean())
    interpolation_abs_relative_k_error = float(interp["k_abs_rel_error"].mean())
    interpolation_abs_relative_c_error = float(interp["c_abs_rel_error"].mean())

    transversality_residual = float(
        tvc_residual(jnp.asarray(data_set.test_tvc_T, dtype=dtype), model, p)
    )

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
        kappa_settled = float(jnp.mean(jax.vmap(model)(settle_ts) / z_at(settle_ts, p)))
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
    jsonargparse.CLI(growth_sequential)
