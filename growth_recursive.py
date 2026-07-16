from __future__ import annotations

import functools
import math
import time
from dataclasses import asdict, dataclass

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
from utilities import ACTIVATIONS, OptimizerSettings, long_df, unit_softplus

# Deterministic recursive neoclassical-growth solver: learn a homothetic policy k'(z, k),
# simulate it forward, and (for butterfly production) classify which steady state it settles to.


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
    tvc_T: int = 200  # simulation horizon for transversality accept/retry check
    test_T: int = 50
    settle_T: int = 400
    baseline_T: int = 200
    policy_grid_size: int = 100


# Model-specific stopping / acceptance criteria (override via stop_set): solve()
# checks the train-loss tolerance after every LM step, with max_steps bounding each
# attempt.
@dataclass(frozen=True)
class StoppingCriteria:
    max_steps: int = 800
    num_attempts: int = 3
    # accept when the training Euler MSE clears this
    train_loss_threshold: float = 1e-11
    # log-TVC threshold for the transversality_ok diagnostic (a capital bubble
    # drives the log-TVC positive).
    log_tvc_threshold: float = 1.0


# Architecture settings for HomotheticPolicyMLP (override via hc_set).
@dataclass(frozen=True)
class HomotheticPolicyMLPSettings:
    mlp_width: int = 16
    mlp_depth: int = 3
    hidden_activation: str = "silu"


# Homothetic-by-construction policy net: the input log(k/z) is scale-free, while multiplying the
# normalized positive output by z gives k'(lambda z, lambda k) = lambda k'(z, k).
class HomotheticPolicyMLP(nnx.Module):
    def __init__(self, settings: HomotheticPolicyMLPSettings, *, dtype, rngs: nnx.Rngs):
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
        h = jnp.atleast_1d(jnp.log(kappa))
        for lyr in self.layers:
            h = self.hidden_activation(lyr(h))
        raw = self.head(h)[0]
        return z * unit_softplus(raw)


# A general positive policy can retain the homothetic initialization without imposing homotheticity:
#
# class AlmostHomotheticPolicyMLP(nnx.Module):
#     def __init__(self, k_0_ref, z_0_ref, width, depth, *, dtype, rngs):
#         self.k_0_ref, self.z_0_ref = k_0_ref, z_0_ref
#
#         def input_kernel_init(key, shape, dtype):
#             kernel = nnx.initializers.lecun_normal()(key, shape, dtype)
#             return kernel.at[1:, :].set(0.0)  # start independent of the level coordinates
#
#         self.layers = nnx.List([
#             nnx.Linear(
#                 3 if i == 0 else width, width,
#                 kernel_init=input_kernel_init if i == 0 else nnx.initializers.lecun_normal(),
#                 dtype=dtype, param_dtype=dtype, rngs=rngs,
#             )
#             for i in range(depth)
#         ])
#         self.head = nnx.Linear(
#             width, 1, kernel_init=nnx.initializers.normal(1e-3),
#             dtype=dtype, param_dtype=dtype, rngs=rngs,
#         )
#
#     def __call__(self, state):
#         z, k = state
#         h = jnp.stack((
#             jnp.log(k / z),
#             jnp.arcsinh(jnp.log(k / self.k_0_ref)),
#             jnp.arcsinh(jnp.log(z / self.z_0_ref)),
#         ))
#         for layer in self.layers:
#             h = jax.nn.silu(layer(h))
#         return z * unit_softplus(self.head(h)[0])


# Economic model functions (used by the solver below)
# f(z,k) = z a max(kappa^alpha, b1 kappa^alpha - b2), kappa = k/z
def production(z, k, p):
    kappa = k / z
    base = kappa**p.alpha
    return z * p.a * jnp.maximum(base, p.b1 * base - p.b2)


# f'(k): marginal product of capital, kinked at kappa = kappa_thr. The kink is intrinsic to the model
# (the FOC branch switch), so it enters only through the Euler residual, never as a net input.
def mpk(z, k, p):
    kappa = k / z
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.kappa_thr, p.b1 * base, base)


# c = f(z,k) + (1-delta) k - k'  (floored at 1e-12)
def consumption(z, k, k_next, p):
    return jnp.maximum(production(z, k, p) + (1.0 - p.delta) * k - k_next, 1e-12)


# Single-period Euler residual sigma log(c'/c) - log(beta (1 - delta + f'(k'))) at state [z, k],
# vmapped over a batch. Also returns the current-state (k', c) so callers reuse the simulation.
@functools.partial(jax.vmap, in_axes=(0, None, None))
def euler_residual(state, policy, p):
    z, k = state[0], state[1]
    k_next = policy(state)
    c_t = consumption(z, k, k_next, p)
    z_next = (1.0 + p.g) * z
    state_next = jnp.array([z_next, k_next])
    c_next = consumption(z_next, k_next, policy(state_next), p)
    resid = p.sigma * jnp.log(c_next / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + mpk(z_next, k_next, p))
    )
    return resid, k_next, c_t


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


# Named DataFrame columns from an aux (traj, k_next, c); mpk is elementwise in (z, k), and any
# leading axes on traj (e.g. a per-step frame axis) carry through.
def aux_columns(aux, p):
    traj, k_next, c = aux
    z = traj[..., 0]
    k = traj[..., 1]
    *lead, n_traj, T, _ = traj.shape
    shape = (*lead, n_traj, T)
    return {
        "z": z,
        "k": k,
        "k_next": k_next.reshape(shape),
        "c": c.reshape(shape),
        "mpk": mpk(z, k, p),
    }


# Simulate `policy` from state0s over horizon T into one (trajectory, t)-indexed DataFrame.
def simulation_df(state0s, T, policy, p):
    traj, _ = simulate(state0s, T, policy, p)
    _, k_next, c = euler_residual(traj.reshape(-1, 2), policy, p)
    return long_df(aux_columns((traj, k_next, c), p), ("trajectory", "t"))


# Natural-log transversality residual T*log(beta) - sigma*log(c_T) + log(k_{T+1}) at horizon T, per
# initial state. The TVC requires this -> -inf; a capital bubble drives it positive (rejected).
def log_tvc_residual(state0s, T, policy, p):
    _, final = simulate(state0s, T, policy, p)
    z_T, k_T = final[:, 0], final[:, 1]
    k_Tp1 = jax.vmap(policy)(final)
    c_T = consumption(z_T, k_T, k_Tp1, p)
    return T * jnp.log(p.beta) - p.sigma * jnp.log(c_T) + jnp.log(k_Tp1)


# Solver-inert residual inputs: the fixed architecture and simulation horizon (both
# static) and the training initial conditions.
@struct.dataclass
class ResidualArgs:
    graphdef: nnx.GraphDef
    train_T: int = struct.field(pytree_node=False)
    train_ics: jax.Array


# Training residual: Euler rows on the simulated trajectory, scaled by 1/sqrt(size), pure over
# (theta, args, p); the aux carries the simulation (traj, k', c) for the post-solve frames. The
# flat positive initialization supplies a feasible starting policy, so no transversality row is
# needed in training.
def residual_fn(theta, args, p):
    policy = nnx.merge(args.graphdef, theta)
    traj, _ = simulate(args.train_ics, args.train_T, policy, p)
    euler, k_next, c = euler_residual(traj.reshape(-1, 2), policy, p)
    return euler / jnp.sqrt(euler.size), (traj, k_next, c)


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
    # Prominent MLP fields pinned inline.
    hc_set: HomotheticPolicyMLPSettings = HomotheticPolicyMLPSettings(
        mlp_width=32,
        mlp_depth=3,
        hidden_activation="silu",
    ),
    # Shared utilities.OptimizerSettings; this gram-lm-only driver overrides just the LM fields.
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

    # Steady states (and the butterfly kink/basin split) -- EX-POST ONLY: they feed the shooting
    # targets, basin classification, and results, never hc_set or training. target_kappa_ss(kappa0)
    # is the steady state an IC at kappa0 shoots to (butterfly: the side of the kink it starts on).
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

    # Train / test initial conditions, each a (z_0, k_0) state; test_k_0 defaults to the train set.
    # Training and the accept gate use train_ics; the ex-post diagnostics use test_ics.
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

    rngs = nnx.Rngs(seed)

    # Fixed graphdef for the hypothesis class so the trainable weights theta are all differentiable.
    graphdef, _ = nnx.split(
        HomotheticPolicyMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0)), nnx.Param
    )

    train_T = data_set.train_T
    tvc_T = data_set.tvc_T  # transversality accept/retry simulation horizon
    args = ResidualArgs(graphdef=graphdef, train_T=train_T, train_ics=train_ics)

    solver = UnderdeterminedLevenbergMarquardt(
        residual_fn,
        has_aux=True,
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
    _, theta_0 = nnx.split(
        HomotheticPolicyMLP(hc_set, dtype=dtype, rngs=rngs), nnx.Param
    )

    start_time = time.perf_counter()
    result = solver.solve(
        theta_0,
        args,
        p=p,
        max_steps=stop_set.max_steps,
        atol=atol,
        save_steps=record_trajectories,
        multi_start=MultiStart(
            key=rngs(),
            num_starts=stop_set.num_attempts,
            draw=DrawNNXModule(HomotheticPolicyMLP, hc_set, dtype=dtype),
        ),
    )
    jax.block_until_ready(result.x)
    train_time = time.perf_counter() - start_time

    policy = nnx.merge(graphdef, result.x)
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

    frames = []
    if record_trajectories:
        # One frame per saved LM step of the winning attempt (step == frame index);
        # aux_history is row-aligned with the iterates.
        rows = steps + 1
        aux = jax.tree.map(lambda buf: buf[:rows], result.aux_history)
        frames.append(
            long_df(
                aux_columns(aux, p),
                ("frame", "trajectory", "t"),
                scalars={"attempt": attempt, "step": np.arange(rows)},
            )
        )

    # Transversality diagnostic on the trained policy: a capital bubble drives the
    # log-TVC positive.
    max_log_tvc_residual = float(jnp.max(log_tvc_residual(train_ics, tvc_T, policy, p)))
    transversality_ok = bool(max_log_tvc_residual < stop_set.log_tvc_threshold)

    # Test Euler metrics on the final policy, computed once for reporting (not a gate).
    test_traj, _ = simulate(test_ics, train_T, policy, p)
    test_resid = euler_residual(test_traj.reshape(-1, 2), policy, p)[0]
    test_loss = float(jnp.mean(test_resid**2))
    test_euler_mean_abs = float(jnp.mean(jnp.abs(test_resid)))

    # Simulated NN test trajectories and the per-IC shooting baseline, aligned on (trajectory, t).
    nn_test_df = simulation_df(test_ics, data_set.test_T, policy, p)
    test_kappa_0s = test_k_0s / z_0

    # Each test IC shoots to its own target steady state (butterfly: the side of the kink it starts
    # on); growth_baseline re-trends every detrended path into the (trajectory, t)-indexed baseline.
    targets = np.array([float(target_kappa_ss(kappa0)) for kappa0 in test_kappa_0s])
    baseline, baseline_loss = shooting_baseline_df(
        test_kappa_0s, targets, z_0, p, data_set.baseline_T, use_float64
    )

    # Grid for the detrended-policy plot spans every test IC's (kappa_0, steady state).
    grid_lo = float(min(test_kappa_0s.min(), targets.min()))
    grid_hi = float(max(test_kappa_0s.max(), targets.max()))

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

    # Detrended policy kappa'(kappa), trained net vs shooting baseline, detrended by z' = (1+g) so
    # the fixed points lie on the 45-degree line. Ex-post diagnostic only, unused by any figure.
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
        "steps": steps,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "train_time": train_time,
        "train_time_success": train_time if accepted else np.nan,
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
    hyperparameters = {
        "hc_set": asdict(hc_set),
        "data_set": asdict(data_set),
        "stop_set": asdict(stop_set),
        "initial_conditions": {"k_0": k_0, "z_0": z_0, "test_k_0": test_k_0},
    }
    if butterfly:
        hyperparameters["butterfly"] = {"a": a_value, "b_1": b1_value, "b_2": b2_value}
    return results, {
        "model": policy,
        "test_df": test_df,
        "policy_df": policy_df,
        "trajectories": pd.concat(frames, ignore_index=True) if frames else None,
        "hyperparameters": hyperparameters,
    }


if __name__ == "__main__":
    jsonargparse.CLI(growth_recursive)
