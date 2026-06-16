import time
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import optax
import pandas as pd
from flax import nnx
from jax.flatten_util import ravel_pytree
from nlls_gram import GramLevenbergMarquardt

# Self-contained simulation-based NLLS solver for the unconstrained (RBC)
# Mendoza-Villalvazo RED 2020 small open economy. A policy network maps
# (k, b, eps) -> (q, lambda); the allocation is recovered in closed form, the
# log-form bond and capital Euler residuals are enforced at the states of the
# policy's own rollout, and discounted transversality rows on longer auxiliary
# rollouts select the saddle path (beta * R_bar = 1 would leave a continuum of
# steady-state bond levels in the deterministic limit).
# Each training step is a gram-form Levenberg-Marquardt update; one epoch is one
# data lifetime (fixed regime trajectories, resampled at the epoch boundary).
#
# By DEFAULT the solve uses early stopping with a small fixed epoch CAP: it trains
# at most opt_set.max_epochs (12) epochs, stopping sooner once the per-epoch Euler /
# transversality validation clears its thresholds. Good seeds finish early; slower
# seeds are capped at max_epochs (and still pass the end-of-attempt acceptance test,
# with the seed-reinit retry handling divergence/failure). Validation is a primal
# forward pass or two -- negligible next to the per-epoch LM (Jacobian) steps -- so
# leaving it on is nearly free. For a pure fixed budget with no validation, set
#   uv run mv_red_2020_rbc.py --data_set.num_val_trajectories=0
#
# Rough timing: the default float64 solve is ~17 s median on CPU (early-stops in
# ~8-9 epochs, capped at 12). The float32 GPU config below solves in a few seconds.
# Example parameters for Float32:
#   uv run mv_red_2020_rbc.py \
#     --use_float64=false --mlp_width=128 --mlp_depth=4 \
#     --opt_set.max_epochs=1000 \
#     --data_set.num_train_tvc_trajectories=4 --opt_set.train_steps_per_epoch=16 \
#     --opt_set.tvc_penalty=6.12 --opt_set.init_damping=2.08e-5 \
#     --lambda_scale=3.57e-5 \
#     --opt_set.val_loss_threshold=1e-8 --opt_set.val_tvc_threshold=1e-5 \
#     --opt_set.test_euler_mean_abs_threshold=5e-4 \
#     --opt_set.transversality_residual_threshold=1e-5
#
# For the deterministic (perfect-foresight) limit, --deterministic=true makes the
# single rollout the solution, so 1 train + 1 TVC trajectory are enough; it solves
# in ~1 s and works at any IC (set --b_0; verified accepted at
# b_0 in {0, -120, 400}):
#   uv run mv_red_2020_rbc.py \
#     --deterministic=true --b_0=-120 \
#     --data_set.num_train_trajectories=1 --data_set.num_train_tvc_trajectories=1 \
#     --data_set.train_T=30 \
#     --opt_set.tvc_penalty=1.0 --opt_set.init_damping=2.8e-4 \
#     --lambda_scale=3.6e-5

MATLAB_REFERENCE_DIR = str(
    Path(__file__).resolve().parent
    / "mv_red_2020_reference"
    / "param_sets"
    / "mv2020_rbc_default"
)

# 8-regime Markov chain from Mendoza & Villalvazo, RED 2020 (mainFiPItNew.m
# lines 60-76). TRANSITION_MV2020 is the paper's transition matrix verbatim, in
# the paper's own regime ordering. SHOCK_STATES_MV2020 holds the matching
# (eps_A, eps_R, eps_p) log-deviations of the shock levels from the anchors
# A_bar = 6.982, R_bar = 1/0.92, p_bar = 1.028, listed in that SAME ordering, so
# row i of the matrix and row i of the states are the same regime. The labeling
# is otherwise arbitrary (any relabeling of the 8 regimes is the same chain);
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


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Params:
    # Structural scalars and the discrete exogenous chain, every field a jax array so
    # the whole struct is a pytree of leaves (p is never differentiated, so the bare
    # register_dataclass treating all fields as children is correct, and it passes
    # cleanly through jit/vmap). states holds the (eps_A, eps_R, eps_p) regime values;
    # P is the (renormalized) transition matrix and P_cumsum its row-cumulative for
    # the inverse-CDF Markov sampler.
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


# Quantities consumed downstream of one allocation: x_next = [k', b'], consumption c,
# output y, and the gross world rate R at the state. (q/lambda come from the policy;
# A/chi/v/L/i_tilde stay internal to calculate_allocations.)
class Allocation(NamedTuple):
    x_next: jax.Array
    c: jax.Array
    y: jax.Array
    R: jax.Array


# Allocation implied by the policy outputs at one state (k = state[0], b = state[1],
# eps = state[2:5] = (eps_A, eps_R, eps_p), the log-deviations of the shock levels
# A, R, p from their anchors). The intratemporal block (imported input v and labor L
# from their FOCs given the working-capital wedge chi, then output y) feeds the
# intertemporal allocation; k', c, b' are recovered in closed form (exact -- never a
# residual).
def calculate_allocations(state, pol, p):
    k, b = state[0], state[1]
    q, lam = pol[0], pol[1]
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
    # intratemporal FOCs -> imported input v and labor L, then output y
    v = jnp.maximum(base**expo, 1e-12)
    L = jnp.maximum(
        (p.alpha * p_t * v / (p.eta * (1.0 + p.tau))) ** (1.0 / p.omega),
        1e-12,
    )
    y = A * k**p.gamma * L**p.alpha * v**p.eta
    # Tobin-q capital FOC -> k'
    k_next = jnp.maximum(k * (1.0 + (q - 1.0) / p.a), 1e-10)
    dk = k_next - k
    i_tilde = dk * (1.0 + 0.5 * p.a * dk / jnp.maximum(k, 1e-12)) + p.delta * k
    # inverted consumption FOC -> c
    c = (lam * (1.0 + p.tau)) ** (-1.0 / p.sigma) + L**p.omega / p.omega
    # period budget identity -> b'
    b_next = R * (
        y
        - p_t * v
        - p.phi * (R - 1.0) * ((1.0 + p.tau) * L**p.omega + p_t * v)
        - i_tilde
        + b
        - (1.0 + p.tau) * c
    )
    return Allocation(x_next=jnp.array([k_next, b_next]), c=c, y=y, R=R)


# Log-form bond and capital Euler residuals at one state, with expectations
# over the 8 successor regimes taken against the s_idx row of the transition matrix.
def euler_residuals(x, s_idx, policy, p):
    eps = p.states[s_idx]
    state = jnp.concatenate([x, eps])
    pol = policy(state)
    q, lam = pol[0], pol[1]
    cur = calculate_allocations(state, pol, p)
    kp = cur.x_next[0]

    def lom(eps_n):
        state_n = jnp.concatenate([cur.x_next, eps_n])
        pol_n = policy(state_n)
        q_n, lam_n = pol_n[0], pol_n[1]
        nxt = calculate_allocations(state_n, pol_n, p)
        Fk_n = p.gamma * nxt.y / jnp.maximum(kp, 1e-12)
        adj_n = 0.5 * p.a * (nxt.x_next[0] - kp) ** 2 / jnp.maximum(kp**2, 1e-12)
        return lam_n, q_n, Fk_n, adj_n

    lam_n, q_n, Fk_n, adj_n = jax.vmap(lom)(p.states)
    Pi_row = p.P[s_idx]
    lam_safe = jnp.maximum(lam, 1e-12)
    bond = jnp.log(jnp.maximum(p.beta * cur.R * (Pi_row @ lam_n) / lam_safe, 1e-12))
    E_cap = Pi_row @ (lam_n * (Fk_n - p.delta + adj_n + q_n))
    cap = jnp.log(
        jnp.maximum(p.beta * E_cap / (lam_safe * jnp.maximum(q, 1e-6)), 1e-12)
    )
    return bond, cap


# Differentiable rollout: scan over time, vmap over trajectories. The carry is
# the full state (k, b, eps_A, eps_R, eps_p); each step pairs the endogenous
# transition (x' = [k', b'] from calculate_allocations) with the next-period
# exogenous state exo_next (the realized regime's eps embedding -- fixed data, so
# the rollout itself does no exo work). state0s has shape (n_traj, 5); exo_next has
# shape (n_traj, T, 3). Records the visited state before the update and returns
# trajectories (n_traj, T, 5) plus the terminal state (n_traj, 5).
def simulate(state0s, exo_next, policy, p):
    def one_trajectory(state0, exo_next_path):
        def step(state, exo_n):
            pol = policy(state)
            cur = calculate_allocations(state, pol, p)
            return jnp.concatenate([cur.x_next, exo_n]), state

        state_T, traj = jax.lax.scan(step, state0, exo_next_path)
        return traj, state_T

    return jax.vmap(one_trajectory)(state0s, exo_next)


# Realized regime-index trajectory of the Markov chain: scan forward from the
# initial regimes s_0 over T steps with pre-drawn uniforms, sampling each step by
# inverse-CDF on the current regime's cumulative transition row cum_P[s]. Held
# fixed as data for the epoch. Returns (n_traj, T+1), including s_0 at index 0.
def simulate_markov_chain(s_0, cum_P, T, rngs):
    n_states = cum_P.shape[1]
    u = rngs.uniform((T, s_0.shape[0]))

    def step(s, u_t):  # next regime = number of crossed cumulative boundaries
        s_next = jnp.minimum(
            (cum_P[s] <= u_t[:, None]).sum(axis=1), n_states - 1
        ).astype(jnp.int32)
        return s_next, s_next

    _, rest = jax.lax.scan(step, s_0, u)
    return jnp.concatenate([s_0[None, :], rest], axis=0).T


# Policy network state (k, b, eps_A, eps_R, eps_p) -> pol = [q, lambda]. Inputs are
# rescaled by initial-condition scales (no steady-state knowledge; see __call__). q is
# parameterized around 1 (the no-adjustment Tobin's q) and lambda as
# lambda_scale * exp(raw), so with the near-zero head init the untrained policy
# is the flat start (q = 1, lambda = lambda_scale).
# The hidden activation is silu; gelu works as well, but the nature of the NLLS
# solver seems to require smooth nonlinearities, so alternatives such as relu
# typically cannot achieve the generalization targets.
class PolicyMLP(nnx.Module):
    def __init__(
        self,
        *,
        width,
        depth,
        k_scale,
        b_center,
        b_scale,
        lambda_scale,
        exo_scale,
        rngs: nnx.Rngs,
    ):
        self.k_scale = k_scale
        self.b_center = b_center
        self.b_scale = b_scale
        self.lambda_scale = lambda_scale
        # Static tuple (like the other scales) so nnx does not track it as
        # state; converted to an array at call time.
        self.exo_scale = tuple(float(s) for s in exo_scale)
        self.layers = nnx.List([nnx.Linear(5, width, rngs=rngs)])
        for _ in range(depth - 1):
            self.layers.append(nnx.Linear(width, width, rngs=rngs))
        self.head = nnx.Linear(
            width,
            2,
            kernel_init=nnx.initializers.normal(1e-4),
            bias_init=nnx.initializers.zeros_init(),
            rngs=rngs,
        )

    def __call__(self, state):
        # Rescale raw inputs to ~unit magnitude for conditioning (k, b, eps span
        # very different scales). The bond input is tanh-squashed to ~2x its scale
        # so an early-training rollout that pushes b far off the manifold can't
        # blow up the network (the budget dynamics still use the raw b); tanh
        # already recenters about b_center, so no separate centering is needed.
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
            h = nnx.silu(lyr(h))
        q_raw, lam_raw = self.head(h)
        q = jnp.maximum(1.0 + 0.5 * jnp.tanh(q_raw), 1e-6)
        lam = self.lambda_scale * jnp.exp(lam_raw)
        return jnp.array([q, lam])


@dataclass
class DataSettings:
    train_T: int = 40
    train_tvc_T: int = 200  # auxiliary TVC horizon; too long is float32-unstable
    num_train_trajectories: int = 4
    num_train_tvc_trajectories: int = 8  # auxiliary rollouts carrying the TVC rows
    num_val_trajectories: int = 4  # Euler validation rollouts (0 = no val/early stop)
    num_val_tvc_trajectories: int = 4  # transversality rollouts, horizon train_tvc_T
    test_T: int = 50
    num_test_trajectories: int = 50
    s_idx0: int = 0  # initial regime index for all sampled regime paths


@dataclass
class OptimizerSettings:
    # Epoch cap: with validation on (the default) the loop early-stops sooner
    # (~8-9 epochs at the 1e-9 float64 bar) and this bounds the long tail (a few
    # seeds would otherwise grind 20-85 epochs chasing the bar). Set a little above
    # the typical early-stop epoch so good seeds stop on their own; with
    # num_val_trajectories = 0 it is the exact fixed budget.
    max_epochs: int = 12
    max_train_time: float = 180.0
    # One epoch = one data lifetime: train_steps_per_epoch LM steps on fixed
    # data, with all administrative checks at the epoch boundary.
    train_steps_per_epoch: int = 32
    # Joint early stop: both the validation Euler MSE and the validation
    # transversality residual must clear their thresholds (Euler residuals alone
    # cannot rule out an unanchored saddle path). 1e-9 is the float64 accuracy
    # dial, not just a noise gate: it is reliably reached (every seed dips below
    # it) and yields a consistent ~2.5e-5 test Euler / ~1.6x MATLAB-residual
    # ratio. Loosening to the float32-style 2e-8 stops earlier in the descent and
    # measurably degrades both (~5e-5 / ~3.6x) -- so keep it tight for float64.
    val_loss_threshold: float = 1e-9
    val_tvc_threshold: float = 1e-6
    num_attempts: int = 3
    tvc_penalty: float = 2.6  # weight on both discounted TVC rows
    init_damping: float = 1.0e-5
    # End-of-attempt acceptance thresholds on fresh test data (retry with a
    # reseeded model on failure); distinct from the loop-control thresholds above.
    test_euler_mean_abs_threshold: float = 1e-4
    transversality_residual_threshold: float = 1e-6


def mv_red_2020_rbc(
    k_0: float = 731.0,
    b_0: float = 0.0,
    seed: int = 0,
    # Structural parameters: exact values of the MATLAB FiPIT
    # mv2020_rbc_default export (metadata.json); beta * R_bar = 1.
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
    # Discrete Markov chain for the exogenous shocks: the transition matrix and the
    # matching (eps_A, eps_R, eps_p) regime values, defaulting to the MV2020 paper
    # chain. The two must share a regime order; rows are renormalized below.
    transition_matrix: list = TRANSITION_MV2020,
    shock_states: list = SHOCK_STATES_MV2020,
    # If True, drop all uncertainty: a single zero-shock successor with probability
    # 1 (the perfect-foresight limit). Otherwise use the supplied chain above.
    deterministic: bool = False,
    # Input/residual scales, from known initial-condition quantities (not the
    # unknown steady state, so the solve uses no stationarity knowledge). k_scale
    # and b_center default to None and resolve to k_0 and b_0 below; pass a value to
    # override (e.g. k_ss ~770). b_scale is the bond scale y_0 = output at the IC
    # (bonds are net foreign assets in goods units, so measured in initial output);
    # it is a plain argument defaulting to y_0 at the default IC, so pass a matching
    # value if you change k_0 or the structural parameters.
    k_scale: float | None = None,
    b_center: float | None = None,
    b_scale: float = 426.7635577332915,
    lambda_scale: float = 3.1e-5,
    mlp_width: int = 16,
    mlp_depth: int = 3,
    use_float64: bool = True,  # flip jax x64 at entry; one setting per process
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = OptimizerSettings(),
    matlab_reference_dir: str | None = MATLAB_REFERENCE_DIR,
    verbose: bool = True,
    # If True, record every LM step's training rollout into a DataFrame (returned
    # in extras["trajectories"]) -- slow; leave False for HPO/timing.
    record_trajectories: bool = False,
):
    jax.config.update("jax_enable_x64", use_float64)
    # Force full-precision float32 matmuls: on NVIDIA GPUs jax defaults to TF32
    # (19-bit mantissa, ~1e-3 relative), which floors the residuals so the
    # gram-LM step can never reduce SSQ and the damping explodes. Newton-type
    # solvers need the real float32 (no effect on the float64 path).
    jax.config.update("jax_default_matmul_precision", "highest")
    if deterministic:
        # Perfect foresight: a single zero-shock successor with probability 1.
        states = np.zeros((1, 3))
        transition = np.ones((1, 1))
        exo_scale = np.ones(3)  # the shock input is always zero
    else:
        states = np.asarray(shock_states)
        transition = np.asarray(transition_matrix)
        transition = transition / transition.sum(axis=1, keepdims=True)
        exo_scale = 1.0 / states.std(axis=0)
    P = jnp.asarray(transition)
    p = Params(
        sigma=jnp.asarray(sigma),
        omega=jnp.asarray(omega),
        beta=jnp.asarray(beta),
        a=jnp.asarray(a),
        phi=jnp.asarray(phi),
        delta=jnp.asarray(delta),
        alpha=jnp.asarray(alpha),
        eta=jnp.asarray(eta),
        gamma=jnp.asarray(gamma),
        tau=jnp.asarray(tau),
        A_bar=jnp.asarray(A_bar),
        p_bar=jnp.asarray(p_bar),
        R_bar=jnp.asarray(R_bar),
        states=jnp.asarray(states),
        P=P,
        P_cumsum=jnp.cumsum(P, axis=1),
    )
    # k_scale and b_center default to the initial condition (k_0, b_0); b_scale is
    # a passed-in argument (default: y_0 = output at the default IC).
    k_scale = k_0 if k_scale is None else k_scale
    b_center = b_0 if b_center is None else b_center
    rngs = nnx.Rngs(seed)

    # Initial conditions as fixed arrays, set up once here so the hot path never
    # rebuilds them. The visited initial state is constant (it depends only on the IC
    # k_0, b_0 and the fixed initial regime s_idx0), so build state_0 = [k_0, b_0,
    # eps_0] once and broadcast it per group; the Markov samplers still need the
    # per-group integer chain start s_0_<g> = s_idx0.
    x_0 = jnp.array([k_0, b_0])
    state_0_one = jnp.concatenate([x_0, p.states[data_set.s_idx0]])
    state_0_train = jnp.broadcast_to(state_0_one, (data_set.num_train_trajectories, 5))
    state_0_train_tvc = jnp.broadcast_to(
        state_0_one, (data_set.num_train_tvc_trajectories, 5)
    )
    state_0_val = jnp.broadcast_to(state_0_one, (data_set.num_val_trajectories, 5))
    state_0_val_tvc = jnp.broadcast_to(
        state_0_one, (data_set.num_val_tvc_trajectories, 5)
    )
    state_0_test = jnp.broadcast_to(state_0_one, (data_set.num_test_trajectories, 5))
    s_0_train = jnp.full((data_set.num_train_trajectories,), data_set.s_idx0, jnp.int32)
    s_0_train_tvc = jnp.full(
        (data_set.num_train_tvc_trajectories,), data_set.s_idx0, jnp.int32
    )
    s_0_val = jnp.full((data_set.num_val_trajectories,), data_set.s_idx0, jnp.int32)
    s_0_val_tvc = jnp.full(
        (data_set.num_val_tvc_trajectories,), data_set.s_idx0, jnp.int32
    )
    s_0_test = jnp.full((data_set.num_test_trajectories,), data_set.s_idx0, jnp.int32)

    # Euler rows at the states of the policy's own rollout (/sqrt(n)), plus
    # both discounted transversality rows on the auxiliary rollouts: bond
    # b_T / (R_bar^T b_scale) and capital beta^T lambda_T k'_T /
    # (lambda_scale k_scale), each weighted by sqrt(tvc_penalty).
    def residual_fn(m, batch):
        exo, exo_tvc = batch
        # Euler rows at the states of the policy's own rollout, scaled by 1/sqrt(n).
        traj, _ = simulate(state_0_train, p.states[exo[:, 1:]], m, p)
        flat = traj.reshape(-1, 5)
        bond, cap = jax.vmap(euler_residuals, in_axes=(0, 0, None, None))(
            flat[:, :2], exo[:, :-1].reshape(-1), m, p
        )
        resid = jnp.concatenate([bond, cap]) / jnp.sqrt(1.0 * (bond.size + cap.size))
        # Discounted transversality rows on the longer auxiliary rollouts: terminal
        # bond b_T / (R_bar^T b_scale) and capital beta^T lambda_T k'_T /
        # (lambda_scale k_scale), each weighted by sqrt(tvc_penalty).
        T = exo_tvc.shape[1] - 1
        _, final = simulate(state_0_train_tvc, p.states[exo_tvc[:, 1:]], m, p)
        b_row = final[:, 1] / (p.R_bar**T * b_scale)
        pol_T = jax.vmap(m)(final)
        kps = jax.vmap(calculate_allocations, in_axes=(0, 0, None))(
            final, pol_T, p
        ).x_next[:, 0]
        k_row = p.beta**T * pol_T[:, 1] * kps / (lambda_scale * k_scale)
        w = jnp.sqrt(opt_set.tvc_penalty)
        return jnp.concatenate([resid, w * b_row, w * k_row])

    # Gram-form Levenberg-Marquardt on the residual above: with far more
    # parameters than residual rows, the damped step -J'(JJ' + damping I)^{-1} r
    # factors the small n x n dual system instead of the p x p normal equations,
    # and a step is accepted iff the SSQ decreases (damping *0.5 on accept, *4.0
    # on reject -- the package defaults). nlls_gram.GramLevenbergMarquardt is
    # that step behind the optax/nnx init/update protocol; train_step applies it
    # through nnx.Optimizer(model, optax.identity()). One model per attempt
    # shares the architecture, so train_step compiles once across attempts.
    solver = GramLevenbergMarquardt(residual_fn, init_damping=opt_set.init_damping)

    @jax.jit
    def train_step(graphdef, state, lm_state, batch):
        m, opt = nnx.merge(graphdef, state)
        updates, lm_state, info = solver.update(m, lm_state, batch)
        opt.update(m, updates)
        return lm_state, info, nnx.state((m, opt))

    @jax.jit
    def euler_metrics(state_0, exo, m, p):
        traj, _ = simulate(state_0, p.states[exo[:, 1:]], m, p)
        flat = traj.reshape(-1, 5)
        bond, cap = jax.vmap(euler_residuals, in_axes=(0, 0, None, None))(
            flat[:, :2], exo[:, :-1].reshape(-1), m, p
        )
        resid = jnp.concatenate([bond, cap])
        return {
            "euler_mse": jnp.mean(resid**2),
            "euler_mean_abs": jnp.mean(jnp.abs(resid)),
        }

    # Discounted terminal-bond transversality residual on rollouts from the
    # exact IC: mean |b_T| / (R_bar^T b_scale).
    @jax.jit
    def tvc_residual(state_0, exo, m, p):
        T = exo.shape[1] - 1
        _, final = simulate(state_0, p.states[exo[:, 1:]], m, p)
        return jnp.mean(jnp.abs(final[:, 1])) / (p.R_bar**T * b_scale)

    # Optional recorder: simulate the current policy on the train regime trajectory,
    # collect the visited (k, b) states plus the recovered allocation, device_get, and
    # append one DataFrame frame per LM step for plotting.
    frames = []  # one DataFrame per recorded frame, concatenated at the end

    def record_frame(attempt, epoch, step, graphdef, state, exo):
        m_r, _ = nnx.merge(graphdef, state)
        traj, _ = simulate(state_0_train, p.states[exo[:, 1:]], m_r, p)
        pol = jax.vmap(jax.vmap(m_r))(traj)
        alloc = jax.vmap(
            jax.vmap(calculate_allocations, in_axes=(0, 0, None)), in_axes=(0, 0, None)
        )(traj, pol, p)
        arrays, regime_np = jax.device_get(
            (
                {
                    "k": traj[..., 0],
                    "b": traj[..., 1],
                    "q": pol[..., 0],
                    "lam": pol[..., 1],
                    "c": alloc.c,
                    "k_next": alloc.x_next[..., 0],
                    "b_next": alloc.x_next[..., 1],
                },
                exo[:, :-1],
            )
        )
        n_traj, T = arrays["k"].shape
        frames.append(
            pd.DataFrame(
                {
                    "frame": len(frames),
                    "attempt": attempt,
                    "epoch": epoch,
                    "step": step,
                    "trajectory": np.repeat(np.arange(n_traj), T),
                    "t": np.tile(np.arange(T), n_traj),
                    "s_idx": regime_np.reshape(-1),
                    **{name: arr.reshape(-1) for name, arr in arrays.items()},
                }
            )
        )

    accepted = False
    total_train_time = 0.0  # training wall time summed over attempts
    # With num_val_trajectories == 0 the per-epoch Euler/transversality validation
    # and early stopping are skipped: each attempt just resamples shocks and trains
    # the full max_epochs, then runs the same end-of-attempt acceptance/retry.
    validate = data_set.num_val_trajectories > 0
    for attempt in range(1, opt_set.num_attempts + 1):
        model = PolicyMLP(
            width=mlp_width,
            depth=mlp_depth,
            k_scale=k_scale,
            b_center=b_center,
            b_scale=b_scale,
            lambda_scale=lambda_scale,
            exo_scale=exo_scale,
            rngs=rngs,
        )
        optimizer = nnx.Optimizer(model, optax.identity(), wrt=nnx.Param)
        graphdef, state = nnx.split((model, optimizer))
        lm_state = solver.init()
        # One training data lifetime: fresh regime trajectories for the Euler rows and
        # for the longer transversality rollouts (the rollout's exo_next is the eps
        # embedding p.states[regime[:, 1:]]). Resampled at each epoch boundary.
        batch = (
            simulate_markov_chain(s_0_train, p.P_cumsum, data_set.train_T, rngs),
            simulate_markov_chain(
                s_0_train_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
            ),
        )

        # Warm up the jitted loop functions so elapsed_time excludes compilation.
        # Without validation only train_step runs in the loop; euler_metrics /
        # tvc_residual then compile at the acceptance test, outside elapsed_time.
        compile_start = time.time()
        warmup = [train_step(graphdef, state, lm_state, batch)]
        if validate:
            warmup.append(
                euler_metrics(
                    state_0_val,
                    simulate_markov_chain(s_0_val, p.P_cumsum, data_set.train_T, rngs),
                    model,
                    p,
                )
            )
            warmup.append(
                tvc_residual(
                    state_0_val_tvc,
                    simulate_markov_chain(
                        s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                    ),
                    model,
                    p,
                )
            )
        jax.block_until_ready(tuple(warmup))
        compile_time = time.time() - compile_start

        # One epoch = train_steps_per_epoch LM steps on a fixed data lifetime;
        # then, when validating, rebuild the model and test early stopping,
        # otherwise just draw fresh data and reset the damping for the next epoch.
        start_time = time.time()
        stopping_reason = "max_epochs"
        val_metrics = {"euler_mse": float("nan"), "euler_mean_abs": float("nan")}
        val_tvc = train_loss = float("nan")
        epoch = -1
        for epoch in range(opt_set.max_epochs):
            for step in range(opt_set.train_steps_per_epoch):
                if record_trajectories:
                    record_frame(attempt, epoch, step, graphdef, state, batch[0])
                lm_state, info, state = train_step(graphdef, state, lm_state, batch)
            train_loss = float(info.loss)

            if validate:
                model, _ = nnx.merge(graphdef, state)
                val_regime = simulate_markov_chain(
                    s_0_val, p.P_cumsum, data_set.train_T, rngs
                )
                val_tvc_regime = simulate_markov_chain(
                    s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                )
                val_metrics = jax.tree.map(
                    float, euler_metrics(state_0_val, val_regime, model, p)
                )
                val_tvc = float(tvc_residual(state_0_val_tvc, val_tvc_regime, model, p))
            if verbose:
                val_str = (
                    f"val={val_metrics['euler_mse']:.3e} val_tvc={val_tvc:.1e} "
                    if validate
                    else ""
                )
                print(
                    f"attempt {attempt}, epoch {epoch}: train_ssq={train_loss:.3e} "
                    f"{val_str}damping={float(lm_state.damping):.1e}"
                )
            # Divergence guard: a bad init or data draw can blow the rollout up to
            # nan/inf; abort the attempt so the retry restarts from a fresh seed
            # instead of grinding out the remaining epochs on garbage.
            if not np.isfinite(train_loss):
                stopping_reason = "loss_divergence"
                break
            if (
                validate
                and val_metrics["euler_mse"] < opt_set.val_loss_threshold
                and val_tvc < opt_set.val_tvc_threshold
            ):
                stopping_reason = "early_stopping_met"
                break
            if time.time() - start_time > opt_set.max_train_time:
                stopping_reason = "max_time_reached"
                break
            batch = (
                simulate_markov_chain(s_0_train, p.P_cumsum, data_set.train_T, rngs),
                simulate_markov_chain(
                    s_0_train_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                ),
            )
            lm_state = solver.init()
        elapsed_time = time.time() - start_time
        total_train_time += elapsed_time
        model, _ = nnx.merge(graphdef, state)

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, graphdef, state, batch[0])
        test_regime = simulate_markov_chain(s_0_test, p.P_cumsum, data_set.test_T, rngs)
        test_metrics = jax.tree.map(
            float, euler_metrics(state_0_test, test_regime, model, p)
        )
        transversality_residual = float(
            tvc_residual(
                state_0_val_tvc,
                simulate_markov_chain(
                    s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                ),
                model,
                p,
            )
        )
        accepted = (
            test_metrics["euler_mean_abs"] < opt_set.test_euler_mean_abs_threshold
            and transversality_residual < opt_set.transversality_residual_threshold
        )
        if accepted:
            break

    # Success for the HPO objective: accepted, and the run finished on its own terms
    # -- early stop or the max_epochs cap -- rather than being cut off by the
    # max_train_time wall clock (or diverging).
    success = accepted and stopping_reason in ("early_stopping_met", "max_epochs")
    results = {
        "k_0": k_0,
        "b_0": b_0,
        "seed": seed,
        "train_loss": train_loss,
        "val_loss": val_metrics["euler_mse"],
        "val_tvc": val_tvc,
        "test_loss": test_metrics["euler_mse"],
        "test_euler_mean_abs": test_metrics["euler_mean_abs"],
        "transversality_residual": transversality_residual,
        "epochs": epoch + 1,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "elapsed_time": elapsed_time,
        "total_train_time": total_train_time,
        # HPO objective: total training wall time across attempts, NaN unless the
        # run succeeded (accepted and finished on its own terms), so a multi-seed
        # wrapper drops failed seeds from its median instead of flooring them.
        "total_train_time_success": total_train_time if success else float("nan"),
        "compile_time": compile_time,
        "total_params": int(ravel_pytree(nnx.state(model, nnx.Param))[0].size),
        "solution_accepted": bool(accepted),
    }

    # The reference solved the stochastic chain, so the comparison is only
    # meaningful in the stochastic case.
    if matlab_reference_dir and not deterministic:
        # TODO: check parameters of our algorithm match the RED ones
        results.update(
            matlab_comparison(model, state_0_test, test_regime, matlab_reference_dir, p)
        )

    # The per-frame DataFrames were built in record_frame; concatenate them.
    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    return results, {"model": model, "trajectories": df_trajectories}


# Comparison against the MATLAB FiPIT reference at the visited test states:
# policy errors against the bilinearly interpolated reference and the ratio of
# mean |Euler residual| of the two policies under the same residual code.
# Everything reference-specific -- loading, grids, and the export's own regime
# ordering -- is quarantined in this function; each grid state is matched to a
# Markov-chain state by value, so the two orderings need not coincide.
def matlab_comparison(model, state_0_test, test_regime, directory, p):
    directory = Path(directory)
    grids = np.load(directory / "grids.npz")
    vals = np.load(directory / "values.npz")
    k_grid, b_grid = grids["k_grid"], grids["b_grid"]
    ref_states = np.stack(
        [
            np.log(grids["vProdGrid_python_order"]),
            np.log(grids["vIntRateGrid_gross_python_order"] / p.R_bar),
            np.log(grids["vPriceGrid_python_order"] / p.p_bar),
        ],
        axis=1,
    )
    # Match each Markov-chain state to its export grid row by value (the chain and
    # the export need not share a regime order).
    states_np = np.asarray(p.states)
    match = [int(np.argmin(np.sum((ref_states - s) ** 2, axis=1))) for s in states_np]
    if not np.allclose(ref_states[match], states_np, atol=1e-8):
        raise ValueError("export grid states do not match the Markov chain states")
    q_grid = jnp.asarray(vals["q"])
    lam_grid = jnp.asarray(vals["lambda_grid"])
    kg, bg = jnp.asarray(k_grid), jnp.asarray(b_grid)

    traj, _ = simulate(state_0_test, p.states[test_regime[:, 1:]], model, p)
    flat = np.asarray(traj.reshape(-1, 5))
    s_flat = np.asarray(test_regime[:, :-1].reshape(-1))
    inside = (
        (flat[:, 0] >= k_grid[0])
        & (flat[:, 0] <= k_grid[-1])
        & (flat[:, 1] >= b_grid[0])
        & (flat[:, 1] <= b_grid[-1])
    )
    coverage = float(inside.mean())
    flat, s_flat = flat[inside], s_flat[inside]
    states, ss = jnp.asarray(flat), jnp.asarray(s_flat)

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

    ref_states_j = jnp.asarray(ref_states)

    def ref_policy(state):
        ee = state[2:5]
        s = jnp.argmin(jnp.sum((ref_states_j - ee) ** 2, axis=1))
        return jnp.array(
            [
                interp(q_grid[s], state[0], state[1]),
                interp(lam_grid[s], state[0], state[1]),
            ]
        )

    pol_nn = jax.vmap(model)(states)
    pol_ref = jax.vmap(ref_policy)(states)
    q_nn, lam_nn = pol_nn[:, 0], pol_nn[:, 1]
    q_ref, lam_ref = pol_ref[:, 0], pol_ref[:, 1]
    q_err = np.abs(np.asarray(q_nn - q_ref))  # q ~ 1, so absolute ~ relative
    lam_err = np.abs(np.asarray((lam_nn - lam_ref) / lam_ref))

    def mean_abs_resid(policy):
        bond, cap = jax.vmap(euler_residuals, in_axes=(0, 0, None, None))(
            states[:, :2], ss, policy, p
        )
        return float(jnp.mean(jnp.concatenate([jnp.abs(bond), jnp.abs(cap)])))

    ours_resid = mean_abs_resid(model)
    ref_resid = mean_abs_resid(ref_policy)
    return {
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


if __name__ == "__main__":
    # `uv run mv_red_2020_rbc.py` runs a default solve with the MATLAB
    # comparison on.
    jsonargparse.CLI(mv_red_2020_rbc)
