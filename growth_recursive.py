from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import pandas as pd
from flax import nnx, struct
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

from utilities import OptimizerSettings

# Deterministic recursive neoclassical-growth solver: learn a homothetic policy k'(z, k),
# simulate it forward, and (for butterfly production) classify which steady state it settles to.

ACTIVATIONS = {
    "tanh": jnp.tanh,
    "silu": nnx.silu,
    "gelu": nnx.gelu,
    "relu": nnx.relu,
    "softplus": jax.nn.softplus,
    "identity": nnx.identity,
}


@struct.dataclass
class StructuralParameters:
    alpha: jax.Array
    beta: jax.Array
    delta: jax.Array
    g: jax.Array
    sigma: jax.Array
    a: jax.Array
    b1: jax.Array
    b2: jax.Array
    kappa_thr: jax.Array

    # Build by casting every field to `dtype` (generic; reusable across these classes).
    @classmethod
    def create(cls, dtype, **kwargs):
        return cls(**{k: jnp.asarray(v, dtype=dtype) for k, v in kwargs.items()})

    # Hashable by value to key the lru_cache'd shooting_baseline (auto __eq__ stays exact).
    def __hash__(self):
        return hash(tuple(float(getattr(self, f)) for f in self.__dataclass_fields__))


@dataclass
class DataSettings:
    train_T: int = 40
    train_tvc_T: int = 200  # simulation horizon for transversality accept/retry check
    test_T: int = 50
    settle_T: int = 400
    baseline_T: int = 200
    policy_grid_size: int = 100


# Model-specific stopping / acceptance criteria (override via stop_set).
@dataclass(frozen=True)
class StoppingCriteria:
    max_epochs: int = 50
    max_train_time: float = 15.0
    train_steps_per_epoch: int = 16
    num_attempts: int = 3
    train_loss_threshold: float = 1e-9  # accept when the training Euler MSE clears this
    log_tvc_threshold: float = (
        1.0  # reject if the log-TVC exceeds this (a capital bubble)
    )


# Bespoke architecture settings for HomotheticPolicyMLP (override via hc_set), mirroring the
# SequentialMLP / SequentialMLPSettings pattern. Runtime k_scale and kappa_0 are folded in via
# replace() before construction (computed from k_0 / z_0 in the driver).
@dataclass(frozen=True)
class HomotheticPolicyMLPSettings:
    mlp_width: int = 16
    mlp_depth: int = 3
    hidden_activation: str = "silu"
    k_scale: float = 1.0
    kappa_0: float = (
        1.0  # initial detrended capital k_0 / z_0; input normalization reference
    )


# Homothetic-by-construction policy net: state [z, k] -> next-period capital k'(z, k). The input is
# the detrended state kappa = k/z, normalized only by the initial condition kappa_0 = k_0/z_0 (no
# solution-derived centering/scaling); the output is z * k_scale * softplus(head), so k'(z, k) is
# homogeneous of degree one in (z, k).
class HomotheticPolicyMLP(nnx.Module):
    def __init__(self, settings: HomotheticPolicyMLPSettings, *, dtype, rngs: nnx.Rngs):
        self.k_scale = settings.k_scale
        self.kappa_0 = settings.kappa_0
        self.hidden_activation = ACTIVATIONS[settings.hidden_activation]
        self.layers = nnx.List(
            [
                nnx.Linear(
                    1, settings.mlp_width, dtype=dtype, param_dtype=dtype, rngs=rngs
                )
            ]
        )
        for _ in range(settings.mlp_depth - 1):
            self.layers.append(
                nnx.Linear(
                    settings.mlp_width,
                    settings.mlp_width,
                    dtype=dtype,
                    param_dtype=dtype,
                    rngs=rngs,
                )
            )
        self.head = nnx.Linear(
            settings.mlp_width,
            1,
            kernel_init=nnx.initializers.normal(1e-3),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, state):
        z, k = state[0], state[1]
        kappa = k / z
        h = jnp.atleast_1d((kappa - self.kappa_0) / self.kappa_0)
        for lyr in self.layers:
            h = self.hidden_activation(lyr(h))
        raw = self.head(h)[0]
        return z * self.k_scale * jax.nn.softplus(raw)


def stop_reason(train_loss, diverged, elapsed, stop_set):
    if train_loss < stop_set.train_loss_threshold:
        return "early_stopping_met"
    if diverged:
        return "loss_divergence"
    if elapsed > stop_set.max_train_time:
        return "max_time_reached"
    return None


# Economic model functions (used by the solver below)
# f(z,k) = z a max(kappa^alpha, b1 kappa^alpha - b2), kappa = k/z
def production(z, k, p):
    kappa = k / z
    base = kappa**p.alpha
    return z * p.a * jnp.maximum(base, p.b1 * base - p.b2)


# f'(k): marginal product of capital, kinked at kappa = kappa_thr. The kink is intrinsic to the
# model -- it is the discontinuity in the FOC where the kinked production function switches branches,
# not a solution-derived hint -- so it legitimately enters the Euler residual and the net only ever
# feels it through that residual, never as an input.
def mpk(z, k, p):
    kappa = k / z
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.kappa_thr, p.b1 * base, base)


# c = f(z,k) + (1-delta) k - k'  (floored at 1e-12)
def consumption(z, k, k_next, p):
    return jnp.maximum(production(z, k, p) + (1.0 - p.delta) * k - k_next, 1e-12)


# Single-period Euler residual: sigma log(c'/c) - log(beta (1 - delta + f'(k'))).
# `policy` is the learned map state -> next capital; the state is [z, k]. vmapped over a
# batch of states (axis 0); policy and p are broadcast (in_axes=None).
@functools.partial(jax.vmap, in_axes=(0, None, None))
def euler_residual(state, policy, p):
    z, k = state[0], state[1]
    k_next = policy(state)
    c_t = consumption(z, k, k_next, p)
    z_next = (1.0 + p.g) * z
    state_next = jnp.array([z_next, k_next])
    c_next = consumption(z_next, k_next, policy(state_next), p)
    return p.sigma * jnp.log(c_next / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + mpk(z_next, k_next, p))
    )


# Simulate the policy forward, vmapped over the leading axis: state0s (n, 2) ->
# trajectories (n, T, 2) and terminal states (n, 2). policy, p and the horizon T are broadcast.
@functools.partial(jax.vmap, in_axes=(0, None, None, None))
def simulate(state0, T, policy, p):
    def step(state, _):
        k_next = policy(state)
        z_next = (1.0 + p.g) * state[0]
        return jnp.array([z_next, k_next]), state

    state_T, traj = jax.lax.scan(step, state0, None, length=T)
    return traj, state_T


def simulation_df(state0s, T, policy, p):
    traj, _ = simulate(state0s, T, policy, p)
    k_next = jax.vmap(jax.vmap(policy))(traj)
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


# Natural-log transversality (no-bubble) residual at the simulated horizon T, per initial state:
#   log( beta^T u'(c_T) k_{T+1} ) = T*log(beta) - sigma*log(c_T) + log(k_{T+1}),  u'(c) = c^{-sigma}.
# Same math as growth_sequential -- g enters only via z_T inside consumption() -- kept in logs and
# never exponentiated. The TVC requires this -> -inf; a capital bubble drives it positive (rejected).
def log_tvc_residual(state0s, T, policy, p):
    _, final = simulate(state0s, T, policy, p)
    z_T, k_T = final[:, 0], final[:, 1]
    k_Tp1 = jax.vmap(policy)(final)
    c_T = consumption(z_T, k_T, k_Tp1, p)
    return T * jnp.log(p.beta) - p.sigma * jnp.log(c_T) + jnp.log(k_Tp1)


# Detrended economics (kappa = k/z), used by the shooting baseline and its retrended diagnostics.
def fhat(kappa, p):
    base = kappa**p.alpha
    return p.a * jnp.maximum(base, p.b1 * base - p.b2)


def fhat_k(kappa, p):  # detrended marginal product, kinked at kappa = kappa_thr
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.kappa_thr, p.b1 * base, base)


@functools.lru_cache(maxsize=None)
def shooting_baseline(p, kappa_0, kappa_ss, n, use_float64):
    # Detrended kappa-space.
    dtype = jnp.float64 if use_float64 else jnp.float32

    # Detrended resource constraint c~ = fhat(kappa) + (1-delta)kappa - (1+g)kappa'.
    def c_tilde(kappa, kappa_next):
        return jnp.maximum(
            fhat(kappa, p) + (1.0 - p.delta) * kappa - (1.0 + p.g) * kappa_next, 1e-12
        )

    # Detrended Euler residual.
    def euler_det(kappa, kappa_next, kappa_next2):
        c_t = c_tilde(kappa, kappa_next)
        c_next = c_tilde(kappa_next, kappa_next2)
        fhat_k_next = fhat_k(kappa_next, p)
        return p.sigma * jnp.log((1.0 + p.g) * c_next / c_t) - jnp.log(
            p.beta * (1.0 - p.delta + fhat_k_next)
        )

    # Euler rows on the interior nodes; euler_det is elementwise, so slice instead of vmap.
    def residual(interior, _batch):
        path = jnp.concatenate(
            [
                jnp.array([kappa_0], dtype=dtype),
                interior,
                jnp.array([kappa_ss], dtype=dtype),
            ]
        )
        return euler_det(path[:-2], path[1:-1], path[2:])

    solver = UnderdeterminedLevenbergMarquardt(residual, jac="vjp", init_damping=1e-3)

    @jax.jit
    def step(x, state):
        return solver.update(x, state, None)

    x = jnp.linspace(kappa_0, kappa_ss, n + 1, dtype=dtype)[1:-1]
    state = solver.init(dtype)
    for _ in range(400):
        x, state, info = step(x, state)
        loss = float(info.loss)
        if loss < 1e-22:
            break
    path = jnp.concatenate(
        [jnp.array([kappa_0], dtype=dtype), x, jnp.array([kappa_ss], dtype=dtype)]
    )
    return np.asarray(path), loss


def growth_recursive(
    k_0: float | list[float] = 0.4,
    z_0: float = 1.0,
    # Optional held-out test initial capital(s); defaults to the train set (k_0) when None.
    test_k_0: float | list[float] | None = None,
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
    use_float64: bool = True,
    matmul_highest: bool = True,
    data_set: DataSettings = DataSettings(),
    # Prominent MLP fields pinned inline; runtime k_scale and kappa_0 are folded in via replace().
    hc_set: HomotheticPolicyMLPSettings = HomotheticPolicyMLPSettings(
        mlp_width=16,
        mlp_depth=3,
        hidden_activation="silu",
    ),
    # Optimizer settings (shared utilities.OptimizerSettings): this gram-lm-only driver overrides
    # just the LM fields inline and ignores the rest; --opt_set merges partial overrides.
    opt_set: OptimizerSettings = OptimizerSettings(
        init_damping=2.2e-6,
        damping_decrease=0.352,
        damping_increase=9.57,
        geodesic_acceleration=True,
        geodesic_acceptance_ratio=0.897,
    ),
    stop_set: StoppingCriteria = StoppingCriteria(),
    verbose: bool = True,
    record_trajectories: bool = False,
    measure_compilation: bool = True,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")

    dtype = jnp.float64 if use_float64 else jnp.float32
    # Butterfly (two steady states) is enabled exactly when all of a, b_1, b_2 are given.
    butterfly = not (a is None or b_1 is None or b_2 is None)
    if butterfly:
        a_value, b1_value, b2_value = float(a), float(b_1), float(b_2)
        kappa_thr = (b2_value / (b1_value - 1.0)) ** (1.0 / alpha)
    else:
        a_value, b1_value, b2_value, kappa_thr = 1.0, 1.0, 0.0, float("inf")
    p = StructuralParameters.create(
        dtype,
        alpha=alpha,
        beta=beta,
        delta=delta,
        g=g,
        sigma=sigma,
        a=a_value,
        b1=b1_value,
        b2=b2_value,
        kappa_thr=kappa_thr,
    )

    # Steady-state MPK from the Euler eq: beta (1 - delta + f'(kappa_ss)) = (1+g)^sigma
    mpk_ss = (1.0 + g) ** sigma / beta - (1.0 - delta)

    def kappa_star(branch_factor):
        return (mpk_ss / (alpha * branch_factor)) ** (1.0 / (alpha - 1.0))

    # Steady states (and, under butterfly, the kink/basin split) -- EX-POST ONLY. These feed the
    # per-IC shooting-baseline targets, the basin classification, and the results dict; nothing
    # here touches hc_set or the training / acceptance path, so the net carries no notion of the
    # solution or of multiplicity. target_kappa_ss(kappa0) is the steady state an IC starting at
    # kappa0 shoots to (butterfly: the side of the kink it starts on).
    if butterfly:
        kappa_ss_low = kappa_star(a_value)
        kappa_ss_high = kappa_star(a_value * b1_value)
        c_tilde_ss_low = float(fhat(kappa_ss_low, p) - (delta + g) * kappa_ss_low)
        c_tilde_ss_high = float(fhat(kappa_ss_high, p) - (delta + g) * kappa_ss_high)

        def target_kappa_ss(kappa0):
            return kappa_ss_low if kappa0 < kappa_thr else kappa_ss_high
    else:
        kappa_ss = kappa_star(a_value)
        c_tilde_ss = float(fhat(kappa_ss, p) - (delta + g) * kappa_ss)

        def target_kappa_ss(kappa0):
            return kappa_ss

    # Train / test initial conditions: each a (z_0, k_0) state; a scalar k_0 is the single-trajectory
    # case and test_k_0 defaults to the train set. Training and the accept gate use train_ics; the
    # ex-post diagnostics use test_ics.
    k_0s = np.atleast_1d(np.asarray(k_0, dtype=float))
    test_k_0s = (
        k_0s if test_k_0 is None else np.atleast_1d(np.asarray(test_k_0, dtype=float))
    )
    train_ics = jnp.asarray(
        np.stack([np.full_like(k_0s, z_0), k_0s], axis=1), dtype=dtype
    )
    test_ics = jnp.asarray(
        np.stack([np.full_like(test_k_0s, z_0), test_k_0s], axis=1), dtype=dtype
    )

    # Output scaling and input normalization, both from the initial condition only, folded into the
    # hypothesis class; then construct HomotheticPolicyMLP from hc_set (a fresh random init per
    # rngs). The head inits near zero, so the untrained output is the flat line
    # z * k_scale * softplus(0) = z * k_scale * ln 2; dividing the representative k_0 by ln 2 lifts
    # that flat start to k_0 (mirrors growth_sequential's output_scale). The input is normalized to
    # (kappa - kappa_0) / kappa_0 with kappa_0 = k_0_ref / z_0 -- a single rescale from the mean
    # train IC only, so no steady state or kink enters the net.
    k_0_ref = float(np.mean(k_0s))
    k_scale = k_0_ref / math.log(2.0)
    hc_set = replace(hc_set, k_scale=k_scale, kappa_0=k_0_ref / z_0)
    rngs = nnx.Rngs(seed)

    # Fixed graphdef for the hypothesis class so the trainable weights theta are all differentiable.
    graphdef, _ = nnx.split(
        HomotheticPolicyMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0)), nnx.Param
    )

    train_T = data_set.train_T
    train_tvc_T = data_set.train_tvc_T  # transversality accept/retry simulation horizon

    # Training residual: Euler rows on the simulated trajectory, scaled by 1/sqrt(size).
    # The softplus(0) flat init (z*k_scale*softplus(0) = z*k_0) selects the butterfly basin,
    # so no transversality penalty row is needed in training; the log-TVC enters only at the
    # accept/retry gate below.
    def residual_fn(theta, state0s):
        policy = nnx.merge(graphdef, theta)
        traj, _ = simulate(state0s, train_T, policy, p)
        euler = euler_residual(traj.reshape(-1, 2), policy, p)
        return euler / jnp.sqrt(euler.size)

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
    def train_step(theta, lm_state, batch):
        return solver.update(theta, lm_state, batch)

    frames = []

    def record_frame(attempt, epoch, step, theta, ics):
        df = simulation_df(ics, train_T, nnx.merge(graphdef, theta), p)
        df.insert(0, "frame", len(frames))
        df.insert(1, "attempt", attempt)
        df.insert(2, "epoch", epoch)
        df.insert(3, "step", step)
        frames.append(df)

    accepted = False
    compile_time = np.nan
    for attempt in range(1, stop_set.num_attempts + 1):
        policy = HomotheticPolicyMLP(hc_set, dtype=dtype, rngs=rngs)
        _, theta = nnx.split(policy, nnx.Param)
        lm_state = solver.init(dtype)

        if measure_compilation:
            # Warm up train_step once to isolate its compile time (the only jit in the loop).
            compile_start = time.perf_counter()
            warm_theta, warm_lm_state, _ = train_step(theta, lm_state, train_ics)
            jax.block_until_ready((warm_theta, warm_lm_state))
            compile_time = time.perf_counter() - compile_start

        start_time = time.perf_counter()
        stopping_reason = "max_epochs"
        train_loss = np.nan
        for epoch in range(stop_set.max_epochs):
            for step in range(stop_set.train_steps_per_epoch):
                if record_trajectories:
                    record_frame(attempt, epoch, step, theta, train_ics)
                theta, lm_state, info = train_step(theta, lm_state, train_ics)
            train_loss = float(info.loss)
            if not np.isfinite(train_loss):
                train_loss = float(info.loss_old)

            if verbose:
                print(
                    f"attempt {attempt}, epoch {epoch}: train_loss={train_loss:.3e} "
                    f"damping={float(lm_state.damping):.1e}"
                )
            diverged = not np.isfinite(float(info.loss_candidate))
            reason = stop_reason(
                train_loss,
                diverged,
                time.perf_counter() - start_time,
                stop_set,
            )
            if reason:
                stopping_reason = reason
                break
        train_time = time.perf_counter() - start_time
        policy = nnx.merge(graphdef, theta)

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, theta, train_ics)

        # Accept when training converged (Euler) AND the long-horizon transversality holds.
        # The short-horizon training Euler can pass for a bubble path, so the log-TVC simulated
        # out to train_tvc_T is what rejects it and triggers a retry. Unlike the path-fitting
        # growth_sequential (whose Euler residual already sees a bubble, so its TVC is a single
        # post-hoc check), the recursive policy needs the TVC inside the accept loop. Logs only.
        max_log_tvc_residual = float(
            jnp.max(log_tvc_residual(train_ics, train_tvc_T, policy, p))
        )
        transversality_ok = bool(max_log_tvc_residual < stop_set.log_tvc_threshold)
        accepted = stopping_reason == "early_stopping_met" and transversality_ok
        if accepted:
            break

    # Test Euler metrics on the final policy, computed once for reporting (not a gate).
    test_traj, _ = simulate(test_ics, train_T, policy, p)
    test_resid = euler_residual(test_traj.reshape(-1, 2), policy, p)
    test_loss = float(jnp.mean(test_resid**2))
    test_euler_mean_abs = float(jnp.mean(jnp.abs(test_resid)))

    # Simulated NN test trajectories and the per-IC shooting baseline, aligned on (trajectory, t).
    nn_test_df = simulation_df(test_ics, data_set.test_T, policy, p)
    test_kappa_0s = test_k_0s / z_0

    # One shooting baseline per test IC: shoot the detrended path to its target steady state,
    # re-trend onto (z, k), and return its DataFrame (full baseline_T length), loss, and target.
    # The kappa/kappa_next columns feed the detrended-policy plot; the inner merge below trims the
    # (z, k) columns to the test horizon.
    def shooting_baseline_df(i, kappa0):
        target = float(target_kappa_ss(kappa0))
        kappa_path, loss = shooting_baseline(
            p, float(kappa0), target, data_set.baseline_T, use_float64
        )
        kappa = kappa_path[:-1]
        kappa_next = kappa_path[1:]
        z = z_0 * (1.0 + g) ** np.arange(len(kappa))
        k = z * kappa
        k_next = (1.0 + g) * z * kappa_next
        df = pd.DataFrame(
            {
                "trajectory": i,
                "t": np.arange(len(kappa)),
                "kappa": kappa,
                "kappa_next": kappa_next,
                "k": k,
                "k_next": k_next,
                "c": np.asarray(consumption(z, k, k_next, p)),
                "mpk": np.asarray(fhat_k(kappa, p)),
            }
        )
        return df, loss, target

    baseline_dfs, baseline_losses, targets = [], [], []
    for i, kappa0 in enumerate(test_kappa_0s):
        df, loss, target = shooting_baseline_df(i, kappa0)
        baseline_dfs.append(df)
        baseline_losses.append(loss)
        targets.append(target)
    baseline = pd.concat(baseline_dfs, ignore_index=True)
    baseline_loss = float(np.max(baseline_losses))

    # Grid for the detrended-policy plot spans every test IC's (kappa_0, steady state).
    grid_lo = float(min(test_kappa_0s.min(), min(targets)))
    grid_hi = float(max(test_kappa_0s.max(), max(targets)))

    test_df = nn_test_df.merge(
        baseline[["trajectory", "t", "k", "k_next", "c", "mpk"]],
        on=["trajectory", "t"],
        suffixes=("", "_baseline"),
    )
    # Relative error of the learned path vs the shooting baseline, for capital and consumption.
    test_df["k_rel_error"] = (test_df["k"] - test_df["k_baseline"]) / test_df[
        "k_baseline"
    ].abs().clip(lower=1e-12)
    test_df["k_abs_rel_error"] = test_df["k_rel_error"].abs()
    test_df["c_rel_error"] = (test_df["c"] - test_df["c_baseline"]) / test_df[
        "c_baseline"
    ].abs().clip(lower=1e-12)
    test_df["c_abs_rel_error"] = test_df["c_rel_error"].abs()
    test_mean_abs_k_rel_error = float(test_df["k_abs_rel_error"].mean())

    # Detrended policy kappa'(kappa): trained net vs the shooting baseline (consecutive path points
    # trace the optimal policy), detrended by z' = (1+g) so the 45-degree fixed points are the
    # steady states.
    margin = 0.05 * (grid_hi - grid_lo) + 1e-6
    kappa_grid = np.linspace(
        grid_lo - margin, grid_hi + margin, data_set.policy_grid_size
    )
    states = jnp.asarray(
        np.stack([np.ones_like(kappa_grid), kappa_grid], axis=1), dtype=dtype
    )
    kappa_next_nn = np.asarray(jax.vmap(policy)(states)) / (1.0 + g)
    # Interpolate the baseline policy kappa'(kappa) onto the grid (np.interp needs ascending kappa).
    baseline_by_kappa = baseline.sort_values("kappa")
    policy_df = pd.DataFrame(
        {
            "kappa": kappa_grid,
            "kappa_next_nn": kappa_next_nn,
            "kappa_next_baseline": np.interp(
                kappa_grid, baseline_by_kappa["kappa"], baseline_by_kappa["kappa_next"]
            ),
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
        "test_loss": test_loss,
        "test_euler_mean_abs": test_euler_mean_abs,
        "test_mean_abs_k_rel_error": test_mean_abs_k_rel_error,
        "baseline_loss": baseline_loss,
        "max_log_tvc_residual": max_log_tvc_residual,
        "transversality_ok": transversality_ok,
        "epochs": epoch + 1,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "train_time": train_time,
        "train_time_success": train_time if accepted else np.nan,
        "compile_time": compile_time,
        "total_params": int(ravel_pytree(nnx.state(policy, nnx.Param))[0].size),
        "solution_accepted": accepted,
        "train_T": train_T,
        "test_T": data_set.test_T,
        "butterfly": butterfly,
    }
    if butterfly:
        # Forward-iterate the trained policy from each test IC to settle_T and classify the basin
        # it reaches; tolerance is 5% of the kink.
        _, final = simulate(test_ics, data_set.settle_T, policy, p)
        kappa_final = np.asarray(final[:, 1] / final[:, 0])
        tol = 0.05 * kappa_thr
        correct_ss = np.where(test_kappa_0s < kappa_thr, kappa_ss_low, kappa_ss_high)
        other_ss = np.where(test_kappa_0s < kappa_thr, kappa_ss_high, kappa_ss_low)
        per_correct = np.abs(kappa_final - correct_ss) < tol
        per_fp = (~per_correct) & (np.abs(kappa_final - other_ss) < tol)
        per_failed = ~(per_correct | per_fp)
        results.update(
            kappa_ss_low=kappa_ss_low,
            kappa_ss_high=kappa_ss_high,
            c_tilde_ss_low=c_tilde_ss_low,
            c_tilde_ss_high=c_tilde_ss_high,
            kappa_thr=kappa_thr,
        )
        # scalar results, identical to the single-trajectory case
        if test_k_0s.size == 1:
            results.update(
                kappa_settled=float(kappa_final[0]),
                basin_correct=bool(per_correct[0] and accepted),
                false_positive=bool(per_fp[0] and accepted),
                basin_failed=bool(per_failed[0] or not accepted),
            )
        else:  # per-IC outcomes into test_df; aggregate fractions into results
            traj = test_df["trajectory"].to_numpy()
            test_df["k_0"] = test_k_0s[traj]
            test_df["kappa_settled"] = kappa_final[traj]
            test_df["basin_correct"] = per_correct[traj] & accepted
            test_df["false_positive"] = per_fp[traj] & accepted
            results.update(
                frac_basin_correct=float(np.mean(per_correct)) if accepted else 0.0,
                frac_false_positive=float(np.mean(per_fp)) if accepted else 0.0,
                frac_basin_failed=float(np.mean(per_failed)) if accepted else 1.0,
            )
    else:
        results["kappa_ss"] = kappa_ss
        results["c_tilde_ss"] = c_tilde_ss

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    return results, {
        "model": policy,
        "test_df": test_df,
        "policy_df": policy_df,
        "trajectories": pd.concat(frames, ignore_index=True) if frames else None,
    }


if __name__ == "__main__":
    jsonargparse.CLI(growth_recursive)
