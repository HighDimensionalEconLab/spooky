from __future__ import annotations

import functools
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import pandas as pd
from flax import nnx, struct
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

from utilities import ACTIVATIONS, OptimizerSettings

# Simulation-based NLLS solver for the unconstrained (RBC) Mendoza-Villalvazo RED 2020 small open
# economy. The exogenous shocks (TFP A, world gross rate R, import price p) follow the paper's
# 2**3 = 8 discrete states via an 8-state Markov chain (log-deviations eps = (eps_A, eps_R, eps_p)
# of the shock levels from their anchors), so the state is (k, b, eps_A, eps_R, eps_p). A policy
# net maps state -> next period's stocks (k', b'); the allocation is closed form -- Tobin-q from
# k'/k, consumption from the budget at the chosen b', lambda from the GHH FOC -- and the log-form
# bond/capital Euler residuals (expectation over the 8 successor states) on the policy's own
# simulation are the whole training loss. No transversality residual is needed: the near-flat
# head init is the identity map (k' = k, b' = b), which under beta R = 1 is simultaneously the
# zero-drift (annuity) bond plan and the saddle slope db'/db = 1, so the parameterization selects
# the saddle path by construction; the exact discounted transversality conditions are computed
# post hoc and gate early stopping and acceptance. Each training step is a gram-form
# Levenberg-Marquardt update; one epoch is one data lifetime (fixed exogenous trajectories,
# resampled per epoch). With --deterministic=true the chain collapses to the perfect-foresight
# limit (a single zero-shock successor); a post-solve step compares the stochastic solution
# against the MATLAB FiPIT reference grids.

MATLAB_REFERENCE_FILE = str(
    Path(__file__).resolve().parent
    / "mv2020_rbc_reference"
    / "mv2020_rbc_reference.npz"
)

# 8-state Markov chain from Mendoza & Villalvazo, RED 2020 (mainFiPItNew.m
# lines 60-76). TRANSITION_MV2020 is the paper's transition matrix verbatim, in
# the paper's own exo-state ordering. SHOCK_STATES_MV2020 holds the matching
# (eps_A, eps_R, eps_p) log-deviations of the shock levels from the anchors
# A_bar = 6.982, R_bar = 1/0.92, p_bar = 1.028, listed in that SAME ordering, so
# row i of the matrix and row i of the states are the same exo state. The labeling
# is otherwise arbitrary (any relabeling of the 8 states is the same chain);
# only the agreement of the two tables matters. Rows are renormalized inside the
# solver to wash out the paper's rounding.
# fmt: off
TRANSITION_MV2020 = [
    [0.51363285, 0.16145114, 0.07773228, 0.02443373, 0.16145114, 0.03201937, 0.02443373, 0.00484575],
    [0.03201937, 0.64306463, 0.00484575, 0.09732026, 0.16145114, 0.03201937, 0.02443373, 0.00484575],
    [0.07773228, 0.02443373, 0.51363285, 0.16145114, 0.02443373, 0.00484575, 0.16145114, 0.03201937],
    [0.00484575, 0.09732026, 0.03201937, 0.64306463, 0.02443373, 0.00484575, 0.16145114, 0.03201937],
    [0.03201937, 0.16145114, 0.00484575, 0.02443373, 0.64306463, 0.03201937, 0.09732026, 0.00484575],
    [0.03201937, 0.16145114, 0.00484575, 0.02443373, 0.16145114, 0.51363285, 0.02443373, 0.07773228],
    [0.00484575, 0.02443373, 0.03201937, 0.16145114, 0.09732026, 0.00484575, 0.64306463, 0.03201937],
    [0.00484575, 0.02443373, 0.03201937, 0.16145114, 0.02443373, 0.07773228, 0.16145114, 0.51363285],
]
SHOCK_STATES_MV2020 = [
    [-0.01349465642125485, -0.02092370127357437, -0.034181676497342266],
    [0.013314972631864855, -0.02092370127357437, -0.034181676497342266],
    [-0.01349465642125485, -0.02092370127357437, 0.03275124386965736],
    [0.013314972631864855, -0.02092370127357437, 0.03275124386965736],
    [-0.01349465642125485, 0.018245310364143282, -0.034181676497342266],
    [0.013314972631864855, 0.018245310364143282, -0.034181676497342266],
    [-0.01349465642125485, 0.018245310364143282, 0.03275124386965736],
    [0.013314972631864855, 0.018245310364143282, 0.03275124386965736],
]
# fmt: on


def repeat_initial(x, n: int, *, dtype=None):
    x = jnp.asarray(x, dtype=dtype)
    return jnp.broadcast_to(x, (n, *x.shape))


def tree_to_scalars(tree):
    return jax.tree.map(lambda x: x.item(), tree)


@struct.dataclass
class StructuralParameters:
    # Structural scalars plus the discrete exogenous Markov chain. states holds the
    # (eps_A, eps_R, eps_p) log-deviations of the 8 exo states; P is the (renormalized)
    # transition matrix and P_cumsum its row-cumulative for the inverse-CDF sampler.
    sigma: jax.Array
    omega: jax.Array
    beta: jax.Array
    a: jax.Array
    phi: jax.Array
    delta: jax.Array
    alpha: jax.Array
    eta: jax.Array
    gamma: jax.Array
    tau: jax.Array
    A_bar: jax.Array
    p_bar: jax.Array
    R_bar: jax.Array
    states: jax.Array
    P: jax.Array
    P_cumsum: jax.Array

    # Build by casting every field to `dtype`.
    @classmethod
    def create(cls, dtype, **kwargs):
        return cls(**{k: jnp.asarray(v, dtype=dtype) for k, v in kwargs.items()})


@dataclass
class DataSettings:
    train_T: int = 40
    # auxiliary TVC simulation horizon (post-hoc diagnostics only)
    train_tvc_T: int = 200
    num_train_trajectories: int = 4
    # Euler validation simulations (0 = no val/early stop)
    num_val_trajectories: int = 4
    num_val_tvc_trajectories: int = 4
    test_T: int = 50
    num_test_trajectories: int = 50
    s_idx0: int = 0  # initial exo-state index for all sampled exo-state paths


# Model-specific stopping / acceptance criteria (override via stop_set).
@dataclass(frozen=True)
class StoppingCriteria:
    max_epochs: int = 50
    max_train_time: float = 180.0
    train_steps_per_epoch: int = 16
    num_attempts: int = 3
    val_euler_mse_threshold: float = 1e-9  # validation Euler MSE bar for early stopping
    # End-of-attempt acceptance bar on the test Euler mean-abs (else retry with a fresh net init).
    test_euler_mean_abs_threshold: float = 5e-5
    # Raw log-domain bars on the exact discounted TVCs (max-in-log). Off by default:
    # the TVCs are computed and reported as confirmation only. Set
    # reject_tvc_violations = true to also require both log_b_tvc and log_k_tvc below
    # their bar at early stopping and acceptance (reject + retry on violation) -- a
    # post-training filter, never part of the training loss.
    log_b_tvc_threshold: float = -10.0
    log_k_tvc_threshold: float = -10.0
    reject_tvc_violations: bool = False


# Architecture / scale settings for PolicyMLP (override via hc_set). The runtime-derived
# k_scale / b_center / b_scale / exo_scale (from the initial condition only) are folded in
# with replace().
@dataclass(frozen=True)
class PolicyMLPSettings:
    mlp_width: int = 32
    mlp_depth: int = 3
    hidden_activation: str = "silu"
    a: float = 2.75  # capital adjustment cost (folded from the structural a at runtime)
    k_scale: float | None = None  # None -> k_0
    b_center: float | None = None  # None -> b_0
    b_scale: float | None = None  # None -> output y_0 at the IC
    exo_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)  # inverse exo-state sd


# Policy network state (k, b, eps_A, eps_R, eps_p) -> [k', b']. Inputs are rescaled by
# initial-condition scales (k_scale, b_center, b_scale) and the exo sub-state by exo_scale.
# k' is parameterized multiplicatively around k and b' additively around b, so the near-zero
# head init is the identity map k' = k, b' = b at EVERY state -- the zero-drift bond plan at
# the saddle slope db'/db = 1.
class PolicyMLP(nnx.Module):
    def __init__(self, settings: PolicyMLPSettings, *, dtype, rngs: nnx.Rngs):
        self.a = settings.a
        self.k_scale = settings.k_scale
        self.b_center = settings.b_center
        self.b_scale = settings.b_scale
        self.hidden_activation = ACTIVATIONS[settings.hidden_activation]
        # plain tuple so nnx does not track it as state; converted to an array at call time
        self.exo_scale = tuple(float(s) for s in settings.exo_scale)
        self.layers = nnx.List(
            [
                nnx.Linear(
                    5, settings.mlp_width, dtype=dtype, param_dtype=dtype, rngs=rngs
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
            2,
            kernel_init=nnx.initializers.normal(1e-4),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, state):
        # Rescale inputs to ~unit magnitude; the bond input is tanh-squashed to ~2x its scale
        # so an off-manifold simulation can't blow up the net (the b' head uses the raw b).
        k, b = state[0], state[1]
        exo_state = state[2:5]
        k_in = (k - self.k_scale) / self.k_scale
        b_in = 2.0 * jnp.tanh((b - self.b_center) / (2.0 * self.b_scale))
        h = jnp.concatenate(
            [
                jnp.atleast_1d(k_in),
                jnp.atleast_1d(b_in),
                exo_state * jnp.asarray(self.exo_scale),
            ]
        )
        for lyr in self.layers:
            h = self.hidden_activation(lyr(h))
        k_raw, b_raw = self.head(h)
        # k'/k in 1 +- 0.5 tanh/a, i.e. the implied Tobin-q in 1 +- 0.5 tanh, with a floor.
        k_next = k * jnp.maximum(1.0 + 0.5 * jnp.tanh(k_raw) / self.a, 1e-6)
        b_next = b + self.b_scale * b_raw
        return jnp.array([k_next, b_next])


# Quantities consumed downstream of one allocation: x_next = [k', b'], consumption c,
# output y, the gross world rate R at the state, and the (q, lambda) implied by the
# policy's (k', b') through the inverted Tobin-q / budget / GHH-FOC block.
@struct.dataclass
class Allocation:
    x_next: jax.Array
    c: jax.Array
    y: jax.Array
    R: jax.Array
    q: jax.Array
    lam: jax.Array


# Allocation implied by the policy at one state (k, b, eps = state[2:5], the log-deviations of
# the shock levels A, R, p from their anchors). The intratemporal block (imported input v, labor
# L, output y) is policy-free; the policy's (k', b') then pins q (Tobin inverted), investment,
# c (budget inverted), and lambda (GHH FOC inverted) -- never a residual.
def calculate_allocations(state, policy_out, p):
    k, b = state[0], state[1]
    k_next = jnp.maximum(policy_out[0], 1e-10)
    b_next = policy_out[1]
    A = p.A_bar * jnp.exp(state[2])
    R = p.R_bar * jnp.exp(state[3])
    p_t = p.p_bar * jnp.exp(state[4])
    chi = 1.0 + p.phi * (R - 1.0)
    expo = p.omega / (p.omega * (1.0 - p.eta) - p.alpha)
    base = (
        A
        * k**p.gamma
        * p.eta ** ((p.omega - p.alpha) / p.omega)
        * p.alpha ** (p.alpha / p.omega)
        * (1.0 + p.tau) ** (-p.alpha / p.omega)
        * p_t ** (-(p.omega - p.alpha) / p.omega)
        / jnp.maximum(chi, 1e-12)
    )
    # intratemporal FOCs: imported input v, labor L = (alpha p_t v / (eta (1+tau)))^(1/omega)
    v = jnp.maximum(base**expo, 1e-12)
    L = jnp.maximum(
        (p.alpha * p_t * v / (p.eta * (1.0 + p.tau))) ** (1.0 / p.omega),
        1e-12,
    )
    # production: y = A k^gamma L^alpha v^eta
    y = A * k**p.gamma * L**p.alpha * v**p.eta
    # Tobin-q inverted: q = 1 + a (k'/k - 1)
    q = 1.0 + p.a * (k_next / jnp.maximum(k, 1e-12) - 1.0)
    dk = k_next - k
    # investment with adjustment cost: i = dk(1 + a dk/2k) + delta k
    i_tilde = dk * (1.0 + 0.5 * p.a * dk / jnp.maximum(k, 1e-12)) + p.delta * k
    # budget inverted at the chosen b': (1+tau)c = y - p_t v - phi(R-1)((1+tau)L^omega + p_t v)
    # - i + b - b'/R
    c = (
        y
        - p_t * v
        - p.phi * (R - 1.0) * ((1.0 + p.tau) * L**p.omega + p_t * v)
        - i_tilde
        + b
        - b_next / R
    ) / (1.0 + p.tau)
    # GHH FOC inverted: lambda = c_tilde^(-sigma) / (1+tau), c_tilde = c - L^omega/omega. The
    # clamp turns infeasible over-consumption/over-saving into a huge-but-finite lambda, so the
    # log-form Euler residuals blow up smoothly (a barrier, not a NaN).
    c_tilde = jnp.maximum(c - L**p.omega / p.omega, 1e-12)
    lam = c_tilde ** (-p.sigma) / (1.0 + p.tau)
    return Allocation(x_next=jnp.array([k_next, b_next]), c=c, y=y, R=R, q=q, lam=lam)


# Log-form bond and capital Euler residuals at one state; the expectation over the 8 successor exo
# states is the weighted sum against the s_idx row of the transition matrix. vmapped over a batch
# of states and matching exo-state indices (axis 0); policy and p are broadcast (in_axes=None).
@functools.partial(jax.vmap, in_axes=(0, 0, None, None))
def euler_residuals(state, s_idx, policy, p):
    cur = calculate_allocations(state, policy(state), p)
    q, lam = cur.q, cur.lam
    kp = cur.x_next[0]

    # next-period lambda', q', F_k', and adjustment term at one successor exo state
    def lom(eps_n):
        state_n = jnp.concatenate([cur.x_next, eps_n])
        nxt = calculate_allocations(state_n, policy(state_n), p)
        # marginal product of capital F_k' = gamma y'/k'; adjustment term 0.5 a (k'' - k')^2 / k'^2
        Fk_n = p.gamma * nxt.y / jnp.maximum(kp, 1e-12)
        adj_n = 0.5 * p.a * (nxt.x_next[0] - kp) ** 2 / jnp.maximum(kp**2, 1e-12)
        return nxt.lam, nxt.q, Fk_n, adj_n

    lam_n, q_n, Fk_n, adj_n = jax.vmap(lom)(p.states)
    Pi_row = p.P[s_idx]
    lam_safe = jnp.maximum(lam, 1e-12)
    # bond Euler: lambda = beta R E[lambda']
    euler_b = jnp.log(jnp.maximum(p.beta * cur.R * (Pi_row @ lam_n) / lam_safe, 1e-12))
    # capital Euler: lambda q = beta E[lambda' (F_k' - delta + adj' + q')]
    E_k = Pi_row @ (lam_n * (Fk_n - p.delta + adj_n + q_n))
    euler_k = jnp.log(
        jnp.maximum(p.beta * E_k / (lam_safe * jnp.maximum(q, 1e-6)), 1e-12)
    )
    return euler_b, euler_k


# Realized exo-state-index trajectory of the Markov chain: scan forward from the initial states
# s_0 over T steps with pre-drawn uniforms, sampling each step by inverse-CDF on the current
# state's cumulative transition row cum_P[s]. Held fixed as data for the epoch. Returns
# (n_traj, T+1), including s_0 at index 0.
def simulate_markov_chain(s_0, cum_P, T, rngs):
    n_states = cum_P.shape[1]
    u = rngs.uniform((T, s_0.shape[0]))

    def step(s, u_t):  # next exo state = number of crossed cumulative boundaries
        s_next = jnp.minimum(
            (cum_P[s] <= u_t[:, None]).sum(axis=1), n_states - 1
        ).astype(jnp.int32)
        return s_next, s_next

    _, rest = jax.lax.scan(step, s_0, u)
    return jnp.concatenate([s_0[None, :], rest], axis=0).T


# Differentiable simulation: scan over time, vmapped over trajectories. Each step pairs the
# endogenous transition [k', b'] with the precomputed next-period exo state. Both state0 and
# exo_next are batched on axis 0; policy and p are broadcast (in_axes=None). Returns the
# visited trajectories (n_traj, T, 5) and the terminal state (n_traj, 5).
@functools.partial(jax.vmap, in_axes=(0, 0, None, None))
def simulate(state0, exo_next, policy, p):
    def step(state, exo_n):
        cur = calculate_allocations(state, policy(state), p)
        return jnp.concatenate([cur.x_next, exo_n]), state

    state_T, traj = jax.lax.scan(step, state0, exo_next)
    return traj, state_T


# Terminal allocations at a batch of final states (for the TVC diagnostics: lambda_T, q_T,
# k_{T+1} all live in the allocation now).
def final_allocations(final, policy, p):
    return jax.vmap(calculate_allocations, in_axes=(0, 0, None))(
        final, jax.vmap(policy)(final), p
    )


# Bond transversality residual in logs: log(beta^T lambda_T |b_T|) -> -inf on the saddle path.
# Evaluated at the predetermined bond b_T (R-free: the bond Euler already absorbed the gross rate).
def log_b_tvc(T, final, policy, p):
    lam_T = final_allocations(final, policy, p).lam
    return (
        T * jnp.log(p.beta)
        + jnp.log(jnp.maximum(lam_T, 1e-30))
        + jnp.log(jnp.maximum(jnp.abs(final[:, 1]), 1e-30))
    )


# Capital transversality residual in logs: log(beta^T lambda_T q_T |k_{T+1}|) -> -inf on the saddle
# path; k_{T+1} priced at its Tobin-q shadow price q_T. Gated alongside the bond TVC.
def log_k_tvc(T, final, policy, p):
    alloc = final_allocations(final, policy, p)
    return (
        T * jnp.log(p.beta)
        + jnp.log(jnp.maximum(alloc.lam, 1e-30))
        + jnp.log(jnp.maximum(alloc.q, 1e-6))
        + jnp.log(jnp.maximum(jnp.abs(alloc.x_next[:, 0]), 1e-30))
    )


# Simulate `policy` along the exo-state index path; one DataFrame of the visited k/b, realized
# shocks and exo-state index s_idx, allocation (including the derived q/lambda), and per-state
# bond/capital Euler residuals.
def simulation_df(state0s, exo, policy, p):
    traj, _ = simulate(state0s, p.states[exo[:, 1:]], policy, p)
    alloc = jax.vmap(
        jax.vmap(calculate_allocations, in_axes=(0, 0, None)),
        in_axes=(0, 0, None),
    )(traj, jax.vmap(jax.vmap(policy))(traj), p)
    n_traj, T = traj.shape[:2]
    euler_b, euler_k = euler_residuals(
        traj.reshape(-1, 5), exo[:, :-1].reshape(-1), policy, p
    )
    arrays, s_idx_np = jax.device_get(
        (
            {
                "k": traj[..., 0],
                "b": traj[..., 1],
                "z_A": traj[..., 2],
                "z_R": traj[..., 3],
                "z_p": traj[..., 4],
                "q": alloc.q,
                "lam": alloc.lam,
                "c": alloc.c,
                "mpk": p.gamma * alloc.y / traj[..., 0],
                "k_next": alloc.x_next[..., 0],
                "b_next": alloc.x_next[..., 1],
                "euler_b": euler_b.reshape(n_traj, T),
                "euler_k": euler_k.reshape(n_traj, T),
            },
            exo[:, :-1],
        )
    )
    return pd.DataFrame(
        {
            "trajectory": np.repeat(np.arange(n_traj), T),
            "t": np.tile(np.arange(T), n_traj),
            "s_idx": s_idx_np.reshape(-1),
            **{name: arr.reshape(-1) for name, arr in arrays.items()},
        }
    )


# Comparison against the MATLAB FiPIT reference (the single mv2020_rbc_reference.npz
# of bilinearly interpolated q/lambda grids, in Python shock order). Returns both the
# trajectory comparison metrics (policy errors and the ratio of mean |Euler residual|
# of the two policies under the same residual code) and the per-row reference columns
# attached to the saved test trajectory. Each grid state is matched to a Markov-chain
# state by value, so the reference and chain exo-state orderings need not coincide.
# The reference is (q, lambda)-valued; it is lifted to a (k', b')-valued policy through
# the model's closed forms, and our policy's (q, lambda) are read from the allocation.
def matlab_reference(policy, state_0_test, test_exo, test_df, path, p):
    ref = np.load(path)
    k_grid, b_grid = ref["k_grid"], ref["b_grid"]
    ref_states = np.stack(
        [
            np.log(ref["prod_grid"]),
            np.log(ref["intrate_gross_grid"] / p.R_bar),
            np.log(ref["price_grid"] / p.p_bar),
        ],
        axis=1,
    )
    states_np = np.asarray(p.states)
    match = [int(np.argmin(np.sum((ref_states - s) ** 2, axis=1))) for s in states_np]
    if not np.allclose(ref_states[match], states_np, atol=1e-8):
        raise ValueError("reference grid states do not match the Markov chain states")

    q_grid = jnp.asarray(ref["q"])
    lam_grid = jnp.asarray(ref["lambda_grid"])
    kg, bg = jnp.asarray(k_grid), jnp.asarray(b_grid)
    ref_states_j = jnp.asarray(ref_states)

    def interp(grid2d, kk, bb):
        fk = jnp.clip((kk - kg[0]) / (kg[1] - kg[0]), 0.0, len(kg) - 1.001)
        fb = jnp.clip((bb - bg[0]) / (bg[1] - bg[0]), 0.0, len(bg) - 1.001)
        i, j = jnp.floor(fk).astype(int), jnp.floor(fb).astype(int)
        wk, wb = fk - i, fb - j
        return (
            (1 - wk) * (1 - wb) * grid2d[i, j]
            + wk * (1 - wb) * grid2d[i + 1, j]
            + (1 - wk) * wb * grid2d[i, j + 1]
            + wk * wb * grid2d[i + 1, j + 1]
        )

    def ref_qlam(state):
        s = jnp.argmin(jnp.sum((ref_states_j - state[2:5]) ** 2, axis=1))
        return jnp.array(
            [
                interp(q_grid[s], state[0], state[1]),
                interp(lam_grid[s], state[0], state[1]),
            ]
        )

    # The reference lifted to a (k', b')-valued policy: Tobin gives k'; for b', a probe
    # allocation at the same k' and b'_probe = b (roll-over, comfortably inside the
    # feasible region where the c_tilde clamp is inactive) absorbs the whole
    # production/investment side into its composite consumption, and the budget is
    # linear in b' with slope dc_tilde/db' = -1/(R (1+tau)), so
    # b' = b_probe + R (1+tau) (c_tilde_probe - c_tilde_ref).
    def ref_policy(state):
        q, lam_ref = ref_qlam(state)
        k_next = state[0] * (1.0 + (q - 1.0) / p.a)
        b_probe = state[1]
        probe = calculate_allocations(state, jnp.array([k_next, b_probe]), p)
        c_tilde_probe = (probe.lam * (1.0 + p.tau)) ** (-1.0 / p.sigma)
        c_tilde_ref = (lam_ref * (1.0 + p.tau)) ** (-1.0 / p.sigma)
        b_next = b_probe + probe.R * (1.0 + p.tau) * (c_tilde_probe - c_tilde_ref)
        return jnp.array([k_next, b_next])

    def in_grid(kk, bb):
        return (
            (kk >= k_grid[0])
            & (kk <= k_grid[-1])
            & (bb >= b_grid[0])
            & (bb <= b_grid[-1])
        )

    # Trajectory comparison metrics on a fresh stochastic simulation, restricted to the
    # states that fall inside the reference grid.
    traj, _ = simulate(state_0_test, p.states[test_exo[:, 1:]], policy, p)
    flat = np.asarray(traj.reshape(-1, 5))
    s_flat = np.asarray(test_exo[:, :-1].reshape(-1))
    inside = in_grid(flat[:, 0], flat[:, 1])
    coverage = float(inside.mean())
    states, ss = jnp.asarray(flat[inside]), jnp.asarray(s_flat[inside])

    alloc_nn = jax.vmap(calculate_allocations, in_axes=(0, 0, None))(
        states, jax.vmap(policy)(states), p
    )
    qlam_ref = jax.vmap(ref_qlam)(states)
    q_err = np.abs(np.asarray(alloc_nn.q - qlam_ref[:, 0]))  # q ~ 1, abs ~ rel
    lam_err = np.abs(np.asarray((alloc_nn.lam - qlam_ref[:, 1]) / qlam_ref[:, 1]))

    def mean_abs_resid(pol):
        euler_b, euler_k = euler_residuals(states, ss, pol, p)
        return float(jnp.mean(jnp.concatenate([jnp.abs(euler_b), jnp.abs(euler_k)])))

    ours_resid = mean_abs_resid(policy)
    ref_resid = mean_abs_resid(ref_policy)
    results = {
        "matlab_coverage": coverage,
        "matlab_states": int(inside.sum()),
        "matlab_q_abs_mean": float(q_err.mean()),
        "matlab_q_abs_max": float(q_err.max()),
        "matlab_lambda_rel_mean": float(lam_err.mean()),
        "matlab_lambda_rel_max": float(lam_err.max()),
        "matlab_resid_mean_ours": ours_resid,
        "matlab_resid_mean_ref": ref_resid,
        "matlab_ref_ratio": ours_resid / max(ref_resid, 1e-300),
    }

    # Reference policy and its Euler residuals at each saved test row, under the same
    # residual code as our policy; NaN outside the grid.
    kk = np.asarray(test_df["k"], float)
    bb = np.asarray(test_df["b"], float)
    s_idx = np.asarray(test_df["s_idx"]).astype(int)
    col_states = jnp.concatenate(
        [jnp.stack([jnp.asarray(kk), jnp.asarray(bb)], axis=1), p.states[s_idx]], axis=1
    )
    col_qlam = jax.vmap(ref_qlam)(col_states)
    euler_b, euler_k = euler_residuals(col_states, jnp.asarray(s_idx), ref_policy, p)
    inside_col = in_grid(kk, bb)
    columns = {
        "q_matlab": np.where(inside_col, np.asarray(col_qlam[:, 0]), np.nan),
        "lam_matlab": np.where(inside_col, np.asarray(col_qlam[:, 1]), np.nan),
        "euler_b_matlab": np.where(inside_col, np.asarray(euler_b), np.nan),
        "euler_k_matlab": np.where(inside_col, np.asarray(euler_k), np.nan),
    }
    return results, columns


# Per-epoch stop reason: the joint validation early-stop, else divergence or the max-time cap.
# Early-stop needs the Euler MSE and both exact transversality residuals (max-in-log) below their bars.
def stop_reason(val_metrics, diverged, elapsed, validate, stop_set):
    tvc_ok = (
        val_metrics["log_b_tvc"] < stop_set.log_b_tvc_threshold
        and val_metrics["log_k_tvc"] < stop_set.log_k_tvc_threshold
    )
    if (
        validate
        and val_metrics["euler_mse"] < stop_set.val_euler_mse_threshold
        and (tvc_ok or not stop_set.reject_tvc_violations)
    ):
        return "early_stopping_met"
    if diverged:
        return "loss_divergence"
    if elapsed > stop_set.max_train_time:
        return "max_time_reached"
    return None


# Solver-inert residual inputs: the fixed architecture (static), the repeated initial
# states, and the sampled exo-state index paths (resampled at each epoch boundary via
# args.replace(exo=...), which keeps the treedef stable so nothing recompiles).
@struct.dataclass
class ResidualArgs:
    graphdef: nnx.GraphDef
    state_0: jax.Array
    exo: jax.Array


# Euler rows on the policy's own simulation (/sqrt(n)) -- the whole loss, pure over
# (theta, args, p). Saddle-path selection comes from the (k', b') parameterization's
# identity-map inductive bias; the exact transversality conditions are checked post hoc
# by the early-stop/acceptance gates.
def residual_fn(theta, args, p):
    policy = nnx.merge(args.graphdef, theta)
    traj, _ = simulate(args.state_0, p.states[args.exo[:, 1:]], policy, p)
    euler_b, euler_k = euler_residuals(
        traj.reshape(-1, 5), args.exo[:, :-1].reshape(-1), policy, p
    )
    euler = jnp.concatenate([euler_b, euler_k])
    return euler / jnp.sqrt(euler.size)


def mv2020_rbc_discrete(
    k_0: float = 731.0,
    b_0: float = 0.0,
    seed: int = 0,
    # Structural parameters: the MATLAB FiPIT mv2020_rbc reference solve; beta * R_bar = 1.
    sigma: float = 2.0,
    omega: float = 1.8461,
    beta: float = 0.92,
    a: float = 2.75,  # capital adjustment cost
    phi: float = 0.2579,
    delta: float = 0.08800443,
    alpha: float = 0.5924043,
    eta: float = 0.102229,
    gamma: float = 0.3053667,
    tau: float = 0.16861538589,
    A_bar: float = 6.982,
    p_bar: float = 1.028,
    R_bar: float = 1.0 / 0.92,
    # Discrete Markov chain for the exogenous shocks: the transition matrix and the matching
    # (eps_A, eps_R, eps_p) exo-state values, defaulting to the MV2020 paper chain. The two must
    # share an exo-state order; rows are renormalized below.
    transition_matrix: list = TRANSITION_MV2020,
    shock_states: list = SHOCK_STATES_MV2020,
    # If True, drop all uncertainty: a single zero-shock successor with probability 1 (the
    # perfect-foresight limit). Otherwise use the supplied chain above.
    deterministic: bool = False,
    use_float64: bool = True,  # jax x64 flag (one setting per process)
    matmul_highest: bool = False,  # force real float32 matmuls (no-op on CPU)
    hc_set: PolicyMLPSettings = PolicyMLPSettings(),
    data_set: DataSettings = DataSettings(),
    stop_set: StoppingCriteria = StoppingCriteria(),
    # Shared OptimizerSettings; only the gram-LM subset is read.
    opt_set: OptimizerSettings = OptimizerSettings(
        init_damping=3.03e-6,
        damping_decrease=0.218,
        damping_increase=5.61,
        geodesic_acceptance_ratio=0.142,
    ),
    matlab_reference_file: str | None = MATLAB_REFERENCE_FILE,
    verbose: bool = True,
    # If True, record every LM step's training simulation into extras["trajectories"] -- slow.
    record_trajectories: bool = False,
    measure_compilation: bool = True,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")
    # nnx.Linear hardcodes float32 unless given a dtype, so dtype is set on both params and compute.
    dtype = jnp.float64 if use_float64 else jnp.float32
    if deterministic:
        # Perfect foresight: a single zero-shock successor with probability 1.
        states = np.zeros((1, 3))
        transition = np.ones((1, 1))
        exo_scale = np.ones(3)  # the shock input is always zero
        # Every sampled path is the same zero-shock trajectory, so one of each suffices.
        if verbose:
            print("deterministic: setting all number of trajectories to 1")
        data_set = replace(
            data_set,
            num_train_trajectories=1,
            num_val_trajectories=1,
            num_val_tvc_trajectories=1,
            num_test_trajectories=1,
        )
    else:
        states = np.asarray(shock_states)
        transition = np.asarray(transition_matrix)
        transition = transition / transition.sum(axis=1, keepdims=True)
        exo_scale = 1.0 / states.std(axis=0)
    p = StructuralParameters.create(
        dtype,
        sigma=sigma,
        omega=omega,
        beta=beta,
        a=a,
        phi=phi,
        delta=delta,
        alpha=alpha,
        eta=eta,
        gamma=gamma,
        tau=tau,
        A_bar=A_bar,
        p_bar=p_bar,
        R_bar=R_bar,
        states=states,
        P=transition,
        P_cumsum=np.cumsum(transition, axis=1),
    )
    # Fold the runtime input scales into hc_set: k_scale/b_center default to the IC (k_0, b_0),
    # b_scale to output y_0 at the IC, exo_scale to the inverse exo-state sd. IC-only, no SS.
    # Dummy policy output k' = k, b' = 0: output y depends only on k and the shocks.
    y_0 = float(
        calculate_allocations(
            jnp.array([k_0, 0.0, 0.0, 0.0, 0.0]), jnp.array([k_0, 0.0]), p
        ).y
    )
    k_scale = k_0 if hc_set.k_scale is None else hc_set.k_scale
    b_center = b_0 if hc_set.b_center is None else hc_set.b_center
    b_scale = y_0 if hc_set.b_scale is None else hc_set.b_scale
    hc_set = replace(
        hc_set,
        a=a,
        k_scale=k_scale,
        b_center=b_center,
        b_scale=b_scale,
        exo_scale=tuple(float(s) for s in exo_scale),
    )
    # Deterministic steady-state capital (k'=k, shocks at anchors; y is an exact power law in k).
    y1 = float(
        calculate_allocations(
            jnp.array([600.0, 0.0, 0.0, 0.0, 0.0]), jnp.array([600.0, 0.0]), p
        ).y
    )
    y2 = float(
        calculate_allocations(
            jnp.array([900.0, 0.0, 0.0, 0.0, 0.0]), jnp.array([900.0, 0.0]), p
        ).y
    )
    k_elasticity = np.log(y2 / y1) / np.log(900.0 / 600.0)
    k_ss = float(
        ((1.0 / beta - 1.0 + delta) / (gamma * (y1 / 600.0**k_elasticity)))
        ** (1.0 / (k_elasticity - 1.0))
    )
    # SS marginal product of capital: the capital Euler at q=1 gives MPK = 1/beta - 1 + delta.
    mpk_ss = float(1.0 / beta - 1.0 + delta)
    rngs = nnx.Rngs(seed)

    # Initial conditions as fixed arrays (the visited initial state depends only on the IC and the
    # fixed initial exo state s_idx0), built once and repeated per group; the Markov samplers need
    # the per-group integer chain start s_0_<g> = s_idx0.
    x_0 = jnp.array([k_0, b_0])
    state_0_one = jnp.concatenate([x_0, p.states[data_set.s_idx0]])
    state_0_train = repeat_initial(state_0_one, data_set.num_train_trajectories)
    state_0_val = repeat_initial(state_0_one, data_set.num_val_trajectories)
    state_0_val_tvc = repeat_initial(state_0_one, data_set.num_val_tvc_trajectories)
    state_0_test = repeat_initial(state_0_one, data_set.num_test_trajectories)
    s_idx0 = data_set.s_idx0
    s_0_train = repeat_initial(s_idx0, data_set.num_train_trajectories, dtype=jnp.int32)
    s_0_val = repeat_initial(s_idx0, data_set.num_val_trajectories, dtype=jnp.int32)
    s_0_val_tvc = repeat_initial(
        s_idx0, data_set.num_val_tvc_trajectories, dtype=jnp.int32
    )
    s_0_test = repeat_initial(s_idx0, data_set.num_test_trajectories, dtype=jnp.int32)

    # Fixed policy architecture as a graphdef; the trained weights theta live in the Param pytree.
    graphdef, _ = nnx.split(PolicyMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0)), nnx.Param)

    # Gram-form Levenberg-Marquardt: more parameters than rows, so the damped step factors the
    # small n x n dual system; a step is accepted iff the SSQ decreases. One architecture across
    # attempts, so train_step compiles once.
    solver = UnderdeterminedLevenbergMarquardt(
        residual_fn,
        linear_solver="cholesky",
        init_damping=opt_set.init_damping,
        damping_decrease=opt_set.damping_decrease,
        damping_increase=opt_set.damping_increase,
        geodesic_acceleration=opt_set.geodesic_acceleration,
        geodesic_acceptance_ratio=opt_set.geodesic_acceptance_ratio,
    )

    # Validation/test diagnostics: Euler MSE / mean-abs on the (short) Euler simulation, plus the
    # bond/capital transversality (max-in-log) on the (long) TVC simulation. trajectory_metrics
    # returns plain host floats, so callers read scalars directly.
    @jax.jit
    def trajectory_metrics_device(
        euler_state_0, euler_exo, tvc_state_0, tvc_exo, policy, p
    ):
        traj, _ = simulate(euler_state_0, p.states[euler_exo[:, 1:]], policy, p)
        euler_b, euler_k = euler_residuals(
            traj.reshape(-1, 5), euler_exo[:, :-1].reshape(-1), policy, p
        )
        r = jnp.concatenate([euler_b, euler_k])
        T = tvc_exo.shape[1] - 1
        _, final = simulate(tvc_state_0, p.states[tvc_exo[:, 1:]], policy, p)
        # Terminal lambda_T / q_T on the binding TVC path, so the closed forms
        # log_b_tvc = T*log(beta) + log(lambda_T) + log|b_T| and
        # log_k_tvc = T*log(beta) + log(lambda_T) + log(q_T) + log(k_{T+1}) can be reconstructed
        # from the reported scalars (a single terminal state in the deterministic limit).
        lb, lk = log_b_tvc(T, final, policy, p), log_k_tvc(T, final, policy, p)
        alloc_final = final_allocations(final, policy, p)
        return {
            "euler_mse": jnp.mean(r**2),
            "euler_mean_abs": jnp.mean(jnp.abs(r)),
            "log_b_tvc": jnp.max(lb),
            "log_k_tvc": jnp.max(lk),
            "tvc_lam_T": alloc_final.lam[jnp.argmax(lb)],
            "tvc_q_T": alloc_final.q[jnp.argmax(lk)],
        }

    def trajectory_metrics(euler_state_0, euler_exo, tvc_state_0, tvc_exo, policy, p):
        return tree_to_scalars(
            trajectory_metrics_device(
                euler_state_0, euler_exo, tvc_state_0, tvc_exo, policy, p
            )
        )

    # Optional per-step recorder for the training video: one DataFrame frame per LM step.
    frames = []

    def record_frame(attempt, epoch, step, theta, exo):
        df = simulation_df(state_0_train, exo, nnx.merge(graphdef, theta), p)
        df.insert(0, "frame", len(frames))
        df.insert(1, "attempt", attempt)
        df.insert(2, "epoch", epoch)
        df.insert(3, "step", step)
        frames.append(df)

    accepted = False
    compile_time = np.nan
    # With num_val_trajectories == 0 the per-epoch validation and early stopping are skipped:
    # each attempt trains the full max_epochs, then runs the same end-of-attempt acceptance/retry.
    validate = data_set.num_val_trajectories > 0
    for attempt in range(1, stop_set.num_attempts + 1):
        policy = PolicyMLP(hc_set, dtype=dtype, rngs=rngs)
        _, theta = nnx.split(policy, nnx.Param)
        # One training data lifetime: fresh exogenous trajectories for the Euler simulation,
        # resampled at each epoch boundary.
        args = ResidualArgs(
            graphdef=graphdef,
            state_0=state_0_train,
            exo=simulate_markov_chain(s_0_train, p.P_cumsum, data_set.train_T, rngs),
        )

        # Warm up the jitted loop functions so train_time excludes compilation --
        # atol=inf stops the solve at its initial convergence check.
        if measure_compilation:
            compile_start = time.perf_counter()
            warmup = solver.solve(
                theta,
                args,
                p=p,
                max_steps=stop_set.train_steps_per_epoch,
                atol=jnp.inf,
                save_steps=record_trajectories,
            ).x
            if validate:
                warmup_val_exo = simulate_markov_chain(
                    s_0_val, p.P_cumsum, data_set.train_T, rngs
                )
                warmup_val_tvc_exo = simulate_markov_chain(
                    s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                )
                # trajectory_metrics blocks internally (returns host floats), compiling its path.
                trajectory_metrics(
                    state_0_val,
                    warmup_val_exo,
                    state_0_val_tvc,
                    warmup_val_tvc_exo,
                    policy,
                    p,
                )
            jax.block_until_ready(warmup)
            compile_time = time.perf_counter() - compile_start

        # One epoch = train_steps_per_epoch LM steps on a fixed data lifetime; optionally validate
        # for early stopping, then (if not stopping) draw a fresh data lifetime for the next epoch.
        start_time = time.perf_counter()
        stopping_reason = "max_epochs"
        val_metrics = dict.fromkeys(
            [
                "euler_mse",
                "euler_mean_abs",
                "log_b_tvc",
                "log_k_tvc",
                "tvc_lam_T",
                "tvc_q_T",
            ],
            np.nan,
        )
        train_loss = np.nan
        epoch = -1
        for epoch in range(stop_set.max_epochs):
            # One data lifetime: a fixed block of LM steps in a single jitted solve,
            # started from a fresh LM state (the between-lifetime damping reset).
            result = solver.solve(
                theta,
                args,
                p=p,
                max_steps=stop_set.train_steps_per_epoch,
                save_steps=record_trajectories,
            )
            theta, lm_state, info = result.x, result.lm_state, result.info
            if record_trajectories:
                # Rows 0..steps-1 of the history are this lifetime's pre-step
                # iterates; the final iterate is recorded once after the loop.
                for step in range(int(result.steps)):
                    record_frame(
                        attempt,
                        epoch,
                        step,
                        jax.tree.map(lambda buf, s=step: buf[s], result.x_history),
                        args.exo,
                    )
            train_loss = float(info.loss)
            if not np.isfinite(train_loss):
                # Candidate overflowed to nan; report the kept (prior finite) iterate.
                train_loss = float(info.loss_old)

            if validate:
                policy = nnx.merge(graphdef, theta)
                val_exo = simulate_markov_chain(
                    s_0_val, p.P_cumsum, data_set.train_T, rngs
                )
                val_tvc_exo = simulate_markov_chain(
                    s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                )
                val_metrics = trajectory_metrics(
                    state_0_val, val_exo, state_0_val_tvc, val_tvc_exo, policy, p
                )
            if verbose:
                val_str = (
                    f"val={val_metrics['euler_mse']:.3e} "
                    f"log_b_tvc={val_metrics['log_b_tvc']:.1f} "
                    f"log_k_tvc={val_metrics['log_k_tvc']:.1f} "
                    if validate
                    else ""
                )
                print(
                    f"attempt {attempt}, epoch {epoch}: train_ssq={train_loss:.3e} "
                    f"{val_str}damping={float(lm_state.damping):.1e}"
                )
            # Divergence keys on the candidate (not info.loss) so a finite kept iterate is still
            # credited by the post-loop acceptance check; with validation, non-finite val bails too.
            diverged = not np.isfinite(float(info.loss_candidate))
            if validate:
                diverged = diverged or not (
                    np.isfinite(val_metrics["euler_mse"])
                    and np.isfinite(val_metrics["log_b_tvc"])
                )
            reason = stop_reason(
                val_metrics,
                diverged,
                time.perf_counter() - start_time,
                validate,
                stop_set,
            )
            if reason is not None:
                stopping_reason = reason
                break
            args = args.replace(
                exo=simulate_markov_chain(s_0_train, p.P_cumsum, data_set.train_T, rngs)
            )
        train_time = time.perf_counter() - start_time
        policy = nnx.merge(graphdef, theta)

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, theta, args.exo)
        test_exo = simulate_markov_chain(s_0_test, p.P_cumsum, data_set.test_T, rngs)
        test_df = simulation_df(state_0_test, test_exo, policy, p)
        # Euler on fresh test data, bond/capital TVC on a fresh long simulation (reusing the val TVC
        # group size). Accept on the Euler mean-abs and both exact transversality residuals.
        attempt_tvc_exo = simulate_markov_chain(
            s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
        )
        test_metrics = trajectory_metrics(
            state_0_test, test_exo, state_0_val_tvc, attempt_tvc_exo, policy, p
        )
        # Accept on the Euler bar; the TVCs are recorded as confirmation and only
        # filter acceptance (reject + retry) when stop_set.reject_tvc_violations.
        tvc_ok = (
            test_metrics["log_b_tvc"] < stop_set.log_b_tvc_threshold
            and test_metrics["log_k_tvc"] < stop_set.log_k_tvc_threshold
        )
        accepted = test_metrics[
            "euler_mean_abs"
        ] < stop_set.test_euler_mean_abs_threshold and (
            tvc_ok or not stop_set.reject_tvc_violations
        )
        if accepted:
            break

    results = {
        "k_0": k_0,
        "b_0": b_0,
        "k_ss": k_ss,
        "mpk_ss": mpk_ss,
        "seed": seed,
        "train_loss": train_loss,
        "val_euler_mse": val_metrics["euler_mse"],
        # Last-epoch validation exact TVCs (max-in-log); both gate the early-stop.
        "val_log_b_tvc": val_metrics["log_b_tvc"],
        "val_log_k_tvc": val_metrics["log_k_tvc"],
        "test_euler_mse": test_metrics["euler_mse"],
        "test_euler_mean_abs": test_metrics["euler_mean_abs"],
        # Attempt-end exact discounted bond/capital TVCs (max-in-log); both gate acceptance.
        "log_b_tvc": test_metrics["log_b_tvc"],
        "log_k_tvc": test_metrics["log_k_tvc"],
        "epochs": epoch + 1,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "train_time": train_time,
        # Train time of the successful attempt; NaN if not accepted.
        "train_time_success": train_time if accepted else np.nan,
        "compile_time": compile_time,
        "total_params": int(ravel_pytree(nnx.state(policy, nnx.Param))[0].size),
        "solution_accepted": bool(accepted),
    }

    # Deterministic summary statistics on the (single) test trajectory: terminal bond/capital at
    # the test horizon, terminal GHH composite consumption c_tilde = (lam (1+tau))^(-1/sigma), and
    # the variance of c_tilde_t over the test path (consumption smoothing: exactly 0 under beta R = 1).
    if deterministic:
        c_tilde = (test_df["lam"].to_numpy() * (1.0 + tau)) ** (-1.0 / sigma)
        last = test_df.iloc[-1]
        state_T = jnp.concatenate(
            [jnp.array([last["k_next"], last["b_next"]]), p.states[0]]
        )
        lam_T_test = float(calculate_allocations(state_T, policy(state_T), p).lam)
        results.update(
            b_T=float(last["b_next"]),
            k_T=float(last["k_next"]),
            c_tilde_T=(lam_T_test * (1.0 + tau)) ** (-1.0 / sigma),
            c_tilde_var=float(c_tilde.var()),
            # Theoretical annuity gap c_tilde_T(b_0) - c_tilde_T(0). Two deterministic solutions
            # differing only in b_0 share the whole production side, so the bond budget
            # b' = R(b + ... - (1+tau)c) admits a constant bond gap Delta b_t = Delta b_0 iff
            # (1+tau) Delta c = ((R-1)/R) Delta b_0 = (1-beta) Delta b_0 (exact: beta R = 1) --
            # consume the annuity interest on the extra wealth and roll the principal forever.
            c_tilde_annuity_diff=(1.0 - beta) * b_0 / (1.0 + tau),
            # Terminal lambda_T / q_T on the binding TVC path (reconstruct the log-TVC closed
            # forms); deterministic-only, since the stochastic max-in-log TVCs can bind on
            # different paths, leaving no single terminal state to report.
            tvc_lam_T=test_metrics["tvc_lam_T"],
            tvc_q_T=test_metrics["tvc_q_T"],
        )

    # The reference solved the stochastic chain, so the comparison is only meaningful there.
    if matlab_reference_file and not deterministic:
        ref_results, ref_cols = matlab_reference(
            policy, state_0_test, test_exo, test_df, matlab_reference_file, p
        )
        results.update(ref_results)
        test_df = test_df.assign(**ref_cols)

    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    hyperparameters = {
        "parameters": {
            "sigma": sigma,
            "omega": omega,
            "beta": beta,
            "a": a,
            "phi": phi,
            "delta": delta,
            "alpha": alpha,
            "eta": eta,
            "gamma": gamma,
            "tau": tau,
            "A_bar": A_bar,
            "p_bar": p_bar,
            "R_bar": R_bar,
        },
        "hc_set": asdict(hc_set),
        "data_set": asdict(data_set),
        "stop_set": asdict(stop_set),
        "initial_conditions": {"k_0": k_0, "b_0": b_0},
    }
    return results, {
        "model": policy,
        "p": p,
        "test_df": test_df,
        "trajectories": df_trajectories,
        "hyperparameters": hyperparameters,
    }


if __name__ == "__main__":
    # `uv run mv2020_rbc_discrete.py` runs a default solve with the MATLAB comparison on.
    jsonargparse.CLI(mv2020_rbc_discrete)
