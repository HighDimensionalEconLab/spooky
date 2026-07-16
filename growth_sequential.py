from __future__ import annotations

import functools
import math
import time
from dataclasses import asdict, dataclass, replace

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import pandas as pd
from flax import nnx, struct
from jax.flatten_util import ravel_pytree
from nlls_gram import (
    DrawNNXModule,
    LMStatus,
    MultiStart,
    UnderdeterminedLevenbergMarquardt,
)

from growth_baseline import fhat, shooting_baseline_df
from utilities import OptimizerSettings, SequentialMLP, SequentialMLPSettings

# Direct specialization of the current sequential-growth network, retained as a
# reference if this file ever stops using the shared SequentialMLP implementation.
# from utilities import unit_softplus
#
#
# class SequentialGrowthMLP(nnx.Module):
#     def __init__(
#         self,
#         scale,
#         mlp_width,
#         mlp_depth,
#         include_growth=False,
#         *,
#         dtype,
#         rngs: nnx.Rngs,
#     ):
#         self.scale = scale
#         self.include_growth = include_growth
#         if include_growth:
#             self.log_growth = nnx.Param(jnp.zeros((), dtype=dtype))
#         linear = functools.partial(
#             nnx.Linear, dtype=dtype, param_dtype=dtype, rngs=rngs
#         )
#         self.layers = nnx.List(
#             [
#                 linear(1 if i == 0 else mlp_width, mlp_width)
#                 for i in range(mlp_depth)
#             ]
#         )
#         self.head = linear(
#             mlp_width, 1, kernel_init=nnx.initializers.normal(1e-3)
#         )
#
#     def __call__(self, t):
#         h = jnp.atleast_1d(t)
#         for layer in self.layers:
#             h = jnp.tanh(layer(h))
#         raw = self.head(h)[0]
#         out = self.scale * unit_softplus(raw)
#         if self.include_growth:
#             out = jnp.exp(self.log_growth[...] * t) * out
#         return out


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
    train_t_min: int = 0
    train_t_max: int = 29
    train_t_step: int = 1
    train_t_extra_points: list[int] | None = None
    train_t_values: list[int] | None = None
    test_T: int = 50
    baseline_T: int = 220
    # Late-time horizon for the settled-kappa basin readout; short because k(t) is a trajectory,
    # not an iterated map, so far extrapolation amplifies any learned-growth-rate error.
    settle_T: int = 50


# Stopping / training-loop criteria (override via stop_set): solve() checks the
# train-loss tolerance after every LM step, with max_steps bounding each attempt.
@dataclass(frozen=True)
class StoppingCriteria:
    max_steps: int = 250
    train_loss_threshold: float = 5e-13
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


# Economic model functions (used by the solver below)


# Productivity DGP  z_t = z_0 (1+g)^t.  Precomputed into the simulated states, so the ML solver
# only ever sees z_t/z_tp1 values, never g.
def z(t, p):
    return p.z_0 * (1.0 + p.g) ** t


# f(z,k) = z a max(kappa^alpha, b1 kappa^alpha - b2), kappa = k/z
def production(z, k, p):
    kappa = k / z
    base = kappa**p.alpha
    return z * p.a * jnp.maximum(base, p.b1 * base - p.b2)


# f'(k): marginal product of capital, kinked at kappa = kappa_thr
def mpk(z, k, p):
    kappa = k / z
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.kappa_thr, p.b1 * base, base)


# c = f(z,k) + (1-delta) k - k'  (floored at 1e-12)
def consumption(z, k, k_next, p):
    return jnp.maximum(production(z, k, p) + (1.0 - p.delta) * k - k_next, 1e-12)


# Euler: sigma log(c'/c) - log(beta (1 - delta + f'(k'))), vmapped over states (rows
# [t, z_t, z_tp1, k_baseline, c_baseline]; only t/z_t/z_tp1 read here). `k` is the learned path k(t).
@functools.partial(jax.vmap, in_axes=(0, None, None))
def euler_residual(state, k, p):
    t, z_t, z_tp1 = state[0], state[1], state[2]
    k_t = k(t)
    k_tp1 = k(t + 1.0)
    c_t = consumption(z_t, k_t, k_tp1, p)
    c_tp1 = consumption(z_tp1, k_tp1, k(t + 2.0), p)
    return p.sigma * jnp.log(c_tp1 / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + mpk(z_tp1, k_tp1, p))
    )


# Solver-inert residual inputs: the fixed architecture (static), the simulated training
# states, and the initial-condition time as a dtype scalar.
@struct.dataclass
class ResidualArgs:
    graphdef: nnx.GraphDef
    train_states: jax.Array
    t_0: jax.Array


# residual = [Euler ; k(t_0) - k_0] / sqrt(size), pure over (theta, args, p).
def residual_fn(theta, args, p):
    k = nnx.merge(args.graphdef, theta)
    euler = euler_residual(args.train_states, k, p)
    ic = k(args.t_0) - p.k_0
    resid = jnp.concatenate([euler, jnp.atleast_1d(ic)])
    return resid / jnp.sqrt(resid.size)


# Snapshot of the learned path on a simulated states array (cols [t, z_t, z_tp1, k_baseline,
# c_baseline]): NN capital/consumption, their relative errors vs the baseline, and the Euler residual.
def snapshot(states, k, p, step=None):
    t = states[:, 0]
    z_t = states[:, 1]
    k_baseline = states[:, 3]
    c_baseline = states[:, 4]
    k_t = jax.vmap(k)(t)
    k_tp1 = jax.vmap(k)(t + 1.0)
    c_t = consumption(z_t, k_t, k_tp1, p)
    k_rel_error = (k_t - k_baseline) / jnp.maximum(jnp.abs(k_baseline), 1e-12)
    c_rel_error = (c_t - c_baseline) / jnp.maximum(jnp.abs(c_baseline), 1e-12)
    cols = jax.device_get(
        {
            "z": z_t,
            "k": k_t,
            "c": c_t,
            "k_baseline": k_baseline,
            "c_baseline": c_baseline,
            "k_rel_error": k_rel_error,
            "k_abs_rel_error": jnp.abs(k_rel_error),
            "c_rel_error": c_rel_error,
            "c_abs_rel_error": jnp.abs(c_rel_error),
            "euler_residual": euler_residual(states, k, p),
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
    use_float64: bool = True,
    matmul_highest: bool = True,
    data_set: DataSettings = DataSettings(),
    # Prominent MLP fields pinned inline so a default change won't silently shift them.
    hc_set: SequentialMLPSettings = SequentialMLPSettings(
        mlp_width=32,
        mlp_depth=3,
        hidden_activation="tanh",
        last_activation="unit_softplus",
    ),
    opt_set: OptimizerSettings = OptimizerSettings(),
    stop_set: StoppingCriteria = StoppingCriteria(),
    verbose: bool = True,
    record_snapshots: bool = False,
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
        z_0=z_0,
        k_0=k_0,
        a=a_value,
        b1=b1_value,
        b2=b2_value,
        kappa_thr=kappa_thr,
    )

    # Steady-state MPK from the Euler eq: beta (1 - delta + f'(kappa_ss)) = (1+g)^sigma
    mpk_ss = (1.0 + g) ** sigma / beta - (1.0 - delta)

    def kappa_star(branch_factor):
        return (mpk_ss / (alpha * branch_factor)) ** (1.0 / (alpha - 1.0))

    if butterfly:
        kappa_ss_low = kappa_star(a_value)
        kappa_ss_high = kappa_star(a_value * b1_value)
        kappa_ss = kappa_ss_low if (k_0 / z_0) < kappa_thr else kappa_ss_high
        c_tilde_ss_low = float(fhat(kappa_ss_low, p) - (delta + g) * kappa_ss_low)
        c_tilde_ss_high = float(fhat(kappa_ss_high, p) - (delta + g) * kappa_ss_high)
    else:
        kappa_ss = kappa_star(a_value)
        c_tilde_ss = float(fhat(kappa_ss, p) - (delta + g) * kappa_ss)
    baseline_N = max(int(data_set.baseline_T), int(data_set.test_T) + 2)
    # Shooting baseline as a (trajectory, t)-indexed DataFrame (single IC); its re-trended k/c
    # columns, indexed by integer t, are the diagnostic targets folded into the simulated states.
    baseline_df, baseline_loss = shooting_baseline_df(
        [k_0 / z_0], [float(kappa_ss)], z_0, p, baseline_N, use_float64
    )
    # Single-IC baseline_df has rows in t order (ignore_index), so numpy position == t.
    k_baseline_path = baseline_df["k"].to_numpy()
    c_baseline_path = baseline_df["c"].to_numpy()

    # Simulate the DGP onto a grid: each state row is [t, z_t, z_tp1, k_baseline, c_baseline].
    # euler_residual/residual_fn read t/z_t/z_tp1 (cols 0-2); snapshot reads the baselines (cols 3-4).
    def simulate(t_grid):
        idx = np.asarray(t_grid, dtype=int)
        z_t = z(t_grid, p)
        z_tp1 = z(t_grid + 1.0, p)
        k_baseline = jnp.asarray(k_baseline_path[idx], dtype=dtype)
        c_baseline = jnp.asarray(c_baseline_path[idx], dtype=dtype)
        return jnp.stack([t_grid, z_t, z_tp1, k_baseline, c_baseline], axis=1)

    t_train = make_train_t_grid(data_set, dtype)
    train_states = simulate(t_train)
    test_states = simulate(jnp.arange(0, int(data_set.test_T) + 1, dtype=dtype))
    rngs = nnx.Rngs(seed)

    # Keep enough output scale for the model to solve transitions from very small k_0.
    hc_set = replace(hc_set, output_scale=max(k_0, 0.1))

    # Fixed graphdef for the hypothesis class so the trainable weights theta are
    # all differentiable.
    graphdef, _ = nnx.split(
        SequentialMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0)), nnx.Param
    )
    args = ResidualArgs(
        graphdef=graphdef,
        train_states=train_states,
        t_0=jnp.zeros((), dtype=dtype),
    )

    solver = UnderdeterminedLevenbergMarquardt(
        residual_fn,
        linear_solver="cholesky",
        init_damping=opt_set.init_damping,
        damping_decrease=opt_set.damping_decrease,
        damping_increase=opt_set.damping_increase,
        geodesic_acceleration=opt_set.geodesic_acceleration,
        geodesic_acceptance_ratio=opt_set.geodesic_acceptance_ratio,
    )

    # solve() stops when the residual norm sqrt(loss) drops below atol, so the
    # mean-squared train_loss threshold maps exactly onto its square root.
    atol = math.sqrt(stop_set.train_loss_threshold)

    # First-attempt weights; DrawNNXModule re-inits the net for each MultiStart retry
    # (acceptance defaults to the solver's convergence status).
    _, theta_0 = nnx.split(SequentialMLP(hc_set, dtype=dtype, rngs=rngs), nnx.Param)

    start_time = time.perf_counter()
    result = solver.solve(
        theta_0,
        args,
        p=p,
        max_steps=stop_set.max_steps,
        atol=atol,
        save_steps=record_snapshots,
        multi_start=MultiStart(
            key=rngs(),
            num_starts=stop_set.num_attempts,
            draw=DrawNNXModule(SequentialMLP, hc_set, dtype=dtype),
        ),
    )
    jax.block_until_ready(result.x)
    train_time = time.perf_counter() - start_time

    k = nnx.merge(graphdef, result.x)
    steps = int(result.steps)
    train_loss = float(result.info.loss)
    stopping_reason = {
        LMStatus.CONVERGED: "early_stopping_met",
        LMStatus.NONFINITE: "loss_divergence",
    }.get(int(result.status), "max_steps")
    accepted = bool(result.multi_start.accepted)
    attempt = int(result.multi_start.attempt) + 1
    if verbose:
        print(
            f"attempt {attempt}: {stopping_reason} after {steps} steps, "
            f"train_loss={train_loss:.3e} ({train_time:.2f}s)"
        )
    snapshots = []
    if record_snapshots:
        snapshots = [
            snapshot(
                test_states,
                nnx.merge(graphdef, jax.tree.map(lambda buf: buf[s], result.x_history)),
                p,
                step=s,
            )
            for s in range(steps + 1)
        ]

    train_df = snapshot(train_states, k, p)
    test_df = snapshot(test_states, k, p)

    test_loss = float((test_df["euler_residual"] ** 2).mean())
    test_euler_mean_abs = float(test_df["euler_residual"].abs().mean())
    test_mean_abs_k_rel_error = float(test_df["k_abs_rel_error"].mean())
    test_mean_abs_c_rel_error = float(test_df["c_abs_rel_error"].mean())

    train_T = int(np.asarray(t_train)[-1])
    interp = test_df[test_df["t"] <= train_T]
    interpolation_euler_mean_abs = float(interp["euler_residual"].abs().mean())
    interpolation_mean_abs_k_rel_error = float(interp["k_abs_rel_error"].mean())
    interpolation_mean_abs_c_rel_error = float(interp["c_abs_rel_error"].mean())

    results = {
        "k_0": k_0,
        "z_0": z_0,
        "beta": beta,
        "alpha": alpha,
        "delta": delta,
        "g": g,
        "sigma": sigma,
        "seed": seed,
        "train_loss": train_loss,
        "test_loss": test_loss,
        "test_euler_mean_abs": test_euler_mean_abs,
        "test_mean_abs_k_rel_error": test_mean_abs_k_rel_error,
        "test_mean_abs_c_rel_error": test_mean_abs_c_rel_error,
        "interpolation_euler_mean_abs": interpolation_euler_mean_abs,
        "interpolation_mean_abs_k_rel_error": interpolation_mean_abs_k_rel_error,
        "interpolation_mean_abs_c_rel_error": interpolation_mean_abs_c_rel_error,
        "baseline_loss": baseline_loss,
        "steps": steps,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "train_time": train_time,
        "train_time_success": train_time if accepted else np.nan,
        "total_params": int(ravel_pytree(nnx.state(k, nnx.Param))[0].size),
        "solution_accepted": bool(accepted),
        "train_T": train_T,
        "num_train_t": int(t_train.shape[0]),
        "test_T": int(data_set.test_T),
        "mpk_ss": float(mpk_ss),
        "butterfly": butterfly,
    }
    if butterfly:
        # Settled kappa from k(t) averaged over a short late-time window, then classified into a
        # basin (tolerance 5% of the kink); a short window since k(t) is a trajectory, not a map.
        settle_ts = jnp.arange(
            data_set.settle_T - 4, data_set.settle_T + 1, dtype=dtype
        )
        kappa_settled = float(jnp.mean(jax.vmap(k)(settle_ts) / z(settle_ts, p)))
        tol = 0.05 * kappa_thr
        correct_ss = kappa_ss_low if (k_0 / z_0) < kappa_thr else kappa_ss_high
        other_ss = kappa_ss_high if (k_0 / z_0) < kappa_thr else kappa_ss_low
        basin_correct = abs(kappa_settled - correct_ss) < tol
        false_positive = (not basin_correct) and abs(kappa_settled - other_ss) < tol
        results.update(
            kappa_ss_low=kappa_ss_low,
            kappa_ss_high=kappa_ss_high,
            c_tilde_ss_low=c_tilde_ss_low,
            c_tilde_ss_high=c_tilde_ss_high,
            kappa_thr=kappa_thr,
            kappa_settled=kappa_settled,
            basin_correct=bool(basin_correct and accepted),
            false_positive=bool(false_positive and accepted),
            basin_failed=bool(not (basin_correct or false_positive) or not accepted),
        )
    else:
        results["kappa_ss"] = float(kappa_ss)
        results["c_tilde_ss"] = c_tilde_ss
    if hc_set.output_rescaling == "exponential":
        w = float(k.rescale_weight.value)
        results["rescale_weight"] = w
        results["learned_g"] = float(np.expm1(w))
        if abs(g) > 1e-12:
            results["rescale_rel_error"] = float((w - np.log1p(g)) / np.log1p(g))
    elif hc_set.output_rescaling == "linear":
        results["rescale_bias"] = float(k.rescale_bias.value)

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    snapshots_df = pd.concat(snapshots, ignore_index=True) if snapshots else None
    hyperparameters = {
        "hc_set": asdict(hc_set),
        "data_set": asdict(data_set),
        "stop_set": asdict(stop_set),
        "initial_conditions": {"k_0": k_0, "z_0": z_0},
    }
    if butterfly:
        hyperparameters["butterfly"] = {"a": a_value, "b_1": b1_value, "b_2": b2_value}
    return results, {
        "model": k,
        "train_df": train_df,
        "test_df": test_df,
        "snapshots": snapshots_df,
        "hyperparameters": hyperparameters,
    }


if __name__ == "__main__":
    jsonargparse.CLI(growth_sequential)
