import time
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import optax
import pandas as pd
from flax import nnx, struct
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

# Self-contained simulation-based NLLS solver for the unconstrained (RBC)
# Mendoza-Villalvazo RED 2020 small open economy. A policy network maps
# (k, b, eps) -> (q, lambda); the allocation is recovered in closed form, the
# log-form bond and capital Euler residuals are enforced at the states of the
# policy's own rollout, and discounted transversality rows on longer auxiliary
# rollouts select the saddle path (beta * R_bar = 1 would leave a continuum of
# steady-state bond levels in the deterministic limit).
# Each training step is a gram-form Levenberg-Marquardt update; one epoch is one
# data lifetime (fixed exo-state trajectories, resampled at the epoch boundary).
#
# By default the solve early-stops within a small epoch cap (opt_set.max_epochs):
# it trains until the per-epoch Euler / transversality validation clears its
# thresholds, then stops. Set --data_set.num_val_trajectories=0 for a pure fixed
# budget with no validation.
#
# The defaults are the CPU-float64 HPO winner (median train_time ~15 s on CPU).
# For the best GPU-float32 config instead (median train_time ~2.7 s on an H100):
#   uv run mv_red_2020_rbc.py --use_float64=false --matmul_highest=true \
#     --opt_set.val_loss_threshold=5e-9 --opt_set.test_euler_mean_abs_threshold=1e-4 \
#     --mlp_width=32 --mlp_depth=3 --opt_set.train_steps_per_epoch=16 \
#     --opt_set.init_damping=4.55e-5 --opt_set.damping_decrease=0.428 \
#     --opt_set.damping_increase=2.67 --opt_set.geodesic_acceptance_ratio=0.415 \
#     --opt_set.tvc_penalty=3.11 --lambda_scale=2.33e-5 --data_set.train_T=60 \
#     --data_set.num_train_trajectories=8 --data_set.num_train_tvc_trajectories=4
#
# Set --opt_set.optimizer=adam to train with optax Adam instead of the gram-LM
# solver (a mini-batch functional loop; loss = mean-squared Euler residual + a small
# mini-batched transversality penalty opt_set.tvc_weight that anchors the beta*R_bar=1
# bond unit root the Euler residuals alone cannot pin). It reaches the same LM
# acceptance gates but ~12x slower; the CPU-float64 HPO winner (median train_time
# ~190 s, ~700 epochs; see sweeps/adam_cpu_hpo*.yaml) is:
#   uv run mv_red_2020_rbc.py --opt_set.optimizer=adam --mlp_width=32 --mlp_depth=4 \
#     --opt_set.lr=4.96e-3 --opt_set.tvc_weight=2.33e-3 --opt_set.batch_size=8 \
#     --opt_set.decay_rate=0.876 --opt_set.decay_steps=1000 --lambda_scale=6.44e-5 \
#     --data_set.num_train_trajectories=128 --data_set.num_train_tvc_trajectories=4 \
#     --data_set.train_T=60 --data_set.train_tvc_T=150 \
#     --opt_set.max_epochs=100000 --opt_set.max_train_time=1200
#
# For the deterministic (perfect-foresight) limit, --deterministic=true makes the
# single rollout the solution (1 train + 1 TVC trajectory suffice); it solves in
# ~1 s at any IC (set --b_0; verified accepted at b_0 in {0, -120, 400}).

MATLAB_REFERENCE_DIR = str(
    Path(__file__).resolve().parent
    / "mv_red_2020_reference"
    / "param_sets"
    / "mv2020_rbc_default"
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


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Params:
    # Structural scalars and the discrete exogenous chain, every field a jax array so
    # the whole struct is a pytree of leaves (p is never differentiated, so the bare
    # register_dataclass treating all fields as children is correct, and it passes
    # cleanly through jit/vmap). states holds the (eps_A, eps_R, eps_p) exo-state
    # values; P is the (renormalized) transition matrix and P_cumsum its row-cumulative
    # for the inverse-CDF Markov sampler.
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
# A/chi/v/L/i_tilde stay internal to calculate_allocations.) A flax.struct pytree
# (all fields children) so it flows through vmap/scan/jit with named-field access.
@struct.dataclass
class Allocation:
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
def calculate_allocations(state, policy, p):
    k, b = state[0], state[1]
    q, lam = policy[0], policy[1]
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
# over the 8 successor exo states taken against the s_idx row of the transition
# matrix. state is the full 5-vector [k, b, eps]; s_idx its exo-state index.
def euler_residuals(state, s_idx, policy, p):
    policy_t = policy(state)
    q, lam = policy_t[0], policy_t[1]
    cur = calculate_allocations(state, policy_t, p)
    kp = cur.x_next[0]

    def lom(eps_n):
        state_n = jnp.concatenate([cur.x_next, eps_n])
        policy_tp1 = policy(state_n)
        q_n, lam_n = policy_tp1[0], policy_tp1[1]
        nxt = calculate_allocations(state_n, policy_tp1, p)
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
# exogenous state exo_next (the realized exo state's eps embedding -- fixed data, so
# the rollout itself does no exo work). state0s has shape (n_traj, 5); exo_next has
# shape (n_traj, T, 3). Records the visited state before the update and returns
# trajectories (n_traj, T, 5) plus the terminal state (n_traj, 5).
def simulate(state0s, exo_next, policy, p):
    def one_trajectory(state0, exo_next_path):
        def step(state, exo_n):
            policy_t = policy(state)
            cur = calculate_allocations(state, policy_t, p)
            return jnp.concatenate([cur.x_next, exo_n]), state

        state_T, traj = jax.lax.scan(step, state0, exo_next_path)
        return traj, state_T

    return jax.vmap(one_trajectory)(state0s, exo_next)


# Roll out `model` along the exo-state index path exo and return one labeled
# DataFrame of the visited (k, b), the realized shocks, the policy, and the
# recovered allocation -- the always-on summary used by the figure scripts
# (distinct from the optional per-step training recorder below).
def summary_rollout(label, state_0, exo, model, p):
    traj, _ = simulate(state_0, p.states[exo[:, 1:]], model, p)
    policy = jax.vmap(jax.vmap(model))(traj)
    alloc = jax.vmap(
        jax.vmap(calculate_allocations, in_axes=(0, 0, None)), in_axes=(0, 0, None)
    )(traj, policy, p)
    bond_res, cap_res = jax.vmap(
        jax.vmap(euler_residuals, in_axes=(0, 0, None, None)),
        in_axes=(0, 0, None, None),
    )(traj, exo[:, :-1], model, p)
    arrays, s_idx_np = jax.device_get(
        (
            {
                "k": traj[..., 0],
                "b": traj[..., 1],
                "z_A": traj[..., 2],
                "z_R": traj[..., 3],
                "z_p": traj[..., 4],
                "q": policy[..., 0],
                "lam": policy[..., 1],
                "c": alloc.c,
                "mpk": p.gamma * alloc.y / traj[..., 0],
                "k_next": alloc.x_next[..., 0],
                "b_next": alloc.x_next[..., 1],
                "euler_bond": bond_res,
                "euler_cap": cap_res,
            },
            exo[:, :-1],
        )
    )
    n_traj, T = arrays["k"].shape
    return pd.DataFrame(
        {
            "label": label,
            "trajectory": np.repeat(np.arange(n_traj), T),
            "t": np.tile(np.arange(T), n_traj),
            "s_idx": s_idx_np.reshape(-1),
            **{name: arr.reshape(-1) for name, arr in arrays.items()},
        }
    )


# Flat Euler residual vector over the policy's own rollout: roll out from state_0
# along the exo-state index path exo, then evaluate the bond and capital Euler
# residuals at every visited state. exo has shape (n_traj, T+1) of exo-state
# indices; the visited state is already the full 5-vector, so no reconstruction
# is needed. Returns the concatenated [bond, cap] residuals.
def euler_residuals_on_rollout(state_0, exo, model, p):
    traj, _ = simulate(state_0, p.states[exo[:, 1:]], model, p)
    flat = traj.reshape(-1, 5)
    bond, cap = jax.vmap(euler_residuals, in_axes=(0, 0, None, None))(
        flat, exo[:, :-1].reshape(-1), model, p
    )
    return jnp.concatenate([bond, cap])


# Realized exo-state-index trajectory of the Markov chain: scan forward from the
# initial states s_0 over T steps with pre-drawn uniforms, sampling each step by
# inverse-CDF on the current state's cumulative transition row cum_P[s]. Held
# fixed as data for the epoch. Returns (n_traj, T+1), including s_0 at index 0.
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


# Policy network state (k, b, eps_A, eps_R, eps_p) -> policy = [q, lambda]. Inputs
# are rescaled by initial-condition scales (no steady-state knowledge; see
# __call__). q is parameterized around 1 (the no-adjustment Tobin's q) and lambda
# as lambda_scale * exp(raw), so the near-zero head init gives the flat start
# (q = 1, lambda = lambda_scale). The hidden activation is silu (smooth -- the
# NLLS solver needs smooth nonlinearities, so e.g. relu underperforms).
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
        dtype,
        rngs: nnx.Rngs,
    ):
        self.k_scale = k_scale
        self.b_center = b_center
        self.b_scale = b_scale
        self.lambda_scale = lambda_scale
        # Static tuple (like the other scales) so nnx does not track it as
        # state; converted to an array at call time.
        self.exo_scale = tuple(float(s) for s in exo_scale)
        # dtype is set on BOTH the params and the compute path: nnx.Linear hardcodes
        # float32 for each unless told otherwise (jax's x64 default does not reach it).
        self.layers = nnx.List(
            [nnx.Linear(5, width, dtype=dtype, param_dtype=dtype, rngs=rngs)]
        )
        for _ in range(depth - 1):
            self.layers.append(
                nnx.Linear(width, width, dtype=dtype, param_dtype=dtype, rngs=rngs)
            )
        self.head = nnx.Linear(
            width,
            2,
            kernel_init=nnx.initializers.normal(1e-4),
            bias_init=nnx.initializers.zeros_init(),
            dtype=dtype,
            param_dtype=dtype,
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
    s_idx0: int = 0  # initial exo-state index for all sampled exo-state paths


@dataclass
class OptimizerSettings:
    # Epoch cap: with validation on (the default) the loop early-stops sooner and
    # this just bounds the long tail. Set a little above the typical early-stop
    # epoch so good seeds stop on their own; with num_val_trajectories = 0 it is
    # the exact fixed budget.
    max_epochs: int = 50
    max_train_time: float = 180.0
    # One epoch = one data lifetime: train_steps_per_epoch LM steps on fixed
    # data, with all administrative checks at the epoch boundary.
    train_steps_per_epoch: int = 16
    # Joint early stop: both the validation Euler MSE and the validation
    # transversality residual must clear their thresholds (Euler residuals alone
    # cannot rule out an unanchored saddle path). 1e-9 is the float64 accuracy
    # dial, not just a noise gate -- keep it tight for float64; loosen toward the
    # float32 floor (~2e-8) when running --use_float64=false.
    val_loss_threshold: float = 1e-9
    val_tvc_threshold: float = 1e-6
    num_attempts: int = 3
    tvc_penalty: float = 4.68  # weight on both discounted TVC rows
    init_damping: float = 3.03e-6
    damping_decrease: float = 0.218  # LM: scale damping by this on an accepted step
    damping_increase: float = 5.61  # LM: scale damping by this on a rejected step
    geodesic_acceleration: bool = True  # 2nd-order correction; ~2x per-step cost
    geodesic_acceptance_ratio: float = (
        0.142  # take geodesic step only when accel/velocity <= this
    )
    # End-of-attempt acceptance thresholds on fresh test data (retry with a
    # reseeded model on failure); distinct from the loop-control thresholds above.
    test_euler_mean_abs_threshold: float = 5e-5
    transversality_residual_threshold: float = 1e-6
    # Adam path (optimizer="adam"); all ignored by the gram-lm solver.
    optimizer: str = "gram-lm"  # "gram-lm" | "adam"
    lr: float = 1e-3
    batch_size: int = 4
    decay_rate: float = 0.99
    decay_steps: int = 100
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    # Weight on the transversality MSE in the Adam loss (a random per-batch subset of
    # the TVC trajectories is drawn each step). Small so it nudges the bond onto the
    # saddle path without dominating the Euler fit. Ignored if no TVC trajectories.
    tvc_weight: float = 0.01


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
    # matching (eps_A, eps_R, eps_p) exo-state values, defaulting to the MV2020 paper
    # chain. The two must share an exo-state order; rows are renormalized below.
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
    lambda_scale: float = 1.21e-5,
    mlp_width: int = 16,
    mlp_depth: int = 3,
    use_float64: bool = True,  # flip jax x64 at entry; one setting per process
    # GPU only: force real float32 matmuls. NVIDIA defaults float32 matmuls to
    # TF32 (~1e-3 relative), which floors the residuals so the gram-LM cannot
    # reduce SSQ and the damping explodes. No-op on CPU (already real float32),
    # so it is left off by default and switched on for the GPU sweep.
    matmul_highest: bool = False,
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = OptimizerSettings(),
    matlab_reference_dir: str | None = MATLAB_REFERENCE_DIR,
    verbose: bool = True,
    # If True, record every LM step's training rollout into a DataFrame (returned
    # in extras["trajectories"]) -- slow; leave False for HPO/timing.
    record_trajectories: bool = False,
    measure_compilation: bool = True,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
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
    # Deterministic steady-state capital (q=1, shocks at anchors; y is an exact power law in k)
    unit = jnp.array([1.0, 0.0])
    y1 = float(calculate_allocations(jnp.array([600.0, 0.0, 0.0, 0.0, 0.0]), unit, p).y)
    y2 = float(calculate_allocations(jnp.array([900.0, 0.0, 0.0, 0.0, 0.0]), unit, p).y)
    theta = np.log(y2 / y1) / np.log(900.0 / 600.0)
    k_ss = float(
        ((1.0 / beta - 1.0 + delta) / (gamma * (y1 / 600.0**theta)))
        ** (1.0 / (theta - 1.0))
    )
    # Steady-state marginal product of capital: the capital Euler at q=1 gives
    # MPK = gamma*y/k = 1/beta - 1 + delta (net of depreciation it equals R_bar - 1).
    mpk_ss = float(1.0 / beta - 1.0 + delta)
    # Network precision follows --use_float64. jax's own arrays already do (x64 is
    # global), but nnx.Linear is the exception -- it hardcodes float32 for both params
    # and compute unless given a dtype -- so this is passed to both there.
    dtype = jnp.float64 if use_float64 else jnp.float32
    rngs = nnx.Rngs(seed)

    # Initial conditions as fixed arrays, set up once here so the hot path never
    # rebuilds them. The visited initial state is constant (it depends only on the IC
    # k_0, b_0 and the fixed initial exo state s_idx0), so build state_0 = [k_0, b_0,
    # eps_0] once and repeat it per group; the Markov samplers still need the
    # per-group integer chain start s_0_<g> = s_idx0.
    x_0 = jnp.array([k_0, b_0])
    state_0_one = jnp.concatenate([x_0, p.states[data_set.s_idx0]])
    state_0_train = repeat_initial(state_0_one, data_set.num_train_trajectories)
    state_0_train_tvc = repeat_initial(state_0_one, data_set.num_train_tvc_trajectories)
    state_0_val = repeat_initial(state_0_one, data_set.num_val_trajectories)
    state_0_val_tvc = repeat_initial(state_0_one, data_set.num_val_tvc_trajectories)
    state_0_test = repeat_initial(state_0_one, data_set.num_test_trajectories)
    s_idx0 = data_set.s_idx0
    s_0_train = repeat_initial(s_idx0, data_set.num_train_trajectories, dtype=jnp.int32)
    s_0_train_tvc = repeat_initial(
        s_idx0, data_set.num_train_tvc_trajectories, dtype=jnp.int32
    )
    s_0_val = repeat_initial(s_idx0, data_set.num_val_trajectories, dtype=jnp.int32)
    s_0_val_tvc = repeat_initial(
        s_idx0, data_set.num_val_tvc_trajectories, dtype=jnp.int32
    )
    s_0_test = repeat_initial(s_idx0, data_set.num_test_trajectories, dtype=jnp.int32)

    def make_model(rngs):
        return PolicyMLP(
            width=mlp_width,
            depth=mlp_depth,
            k_scale=k_scale,
            b_center=b_center,
            b_scale=b_scale,
            lambda_scale=lambda_scale,
            exo_scale=exo_scale,
            dtype=dtype,
            rngs=rngs,
        )

    # Fixed policy architecture as a graphdef; the trained values live in the
    # threaded Param pytree. A throwaway rng is used so the solve's rngs stream
    # (and reproducibility) is unchanged.
    graphdef = nnx.split(make_model(nnx.Rngs(0)), nnx.Param)[0]

    if opt_set.optimizer == "adam":
        # Self-contained optax Adam path: mean-squared LM residual (Euler rows, plus
        # the discounted transversality rows when num_train_tvc_trajectories > 0) on
        # mini-batches, with an exponential-decay LR, mirroring the LM solve's
        # attempt/validation/acceptance scaffold so results/extras match. Delete this
        # whole block (and the Adam opt_set fields) to restore the LM-only solver.
        schedule = optax.exponential_decay(
            init_value=opt_set.lr,
            transition_steps=opt_set.decay_steps,
            decay_rate=opt_set.decay_rate,
            staircase=True,
        )
        tx = optax.adam(schedule, b1=opt_set.adam_b1, b2=opt_set.adam_b2)

        @jax.jit
        def adam_train_step(params, opt_state, exo, exo_tvc):
            def loss_fn(params):
                m = nnx.merge(graphdef, params)
                euler = euler_residuals_on_rollout(
                    state_0_train[: exo.shape[0]], exo, m, p
                )
                euler_loss = jnp.mean(euler**2)
                if data_set.num_train_tvc_trajectories == 0:
                    return euler_loss
                # Discounted bond/capital transversality rows on a random per-batch
                # subset of the TVC rollouts (mini-batched), down-weighted by tvc_weight.
                T = exo_tvc.shape[1] - 1
                _, final = simulate(
                    state_0_train_tvc[: exo_tvc.shape[0]],
                    p.states[exo_tvc[:, 1:]],
                    m,
                    p,
                )
                b_row = final[:, 1] / (p.R_bar**T * b_scale)
                policy_T = jax.vmap(m)(final)
                kps = jax.vmap(calculate_allocations, in_axes=(0, 0, None))(
                    final, policy_T, p
                ).x_next[:, 0]
                k_row = p.beta**T * policy_T[:, 1] * kps / (lambda_scale * k_scale)
                tvc_loss = jnp.mean(b_row**2) + jnp.mean(k_row**2)
                return euler_loss + opt_set.tvc_weight * tvc_loss

            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = tx.update(grads, opt_state)
            return optax.apply_updates(params, updates), opt_state, loss

        @jax.jit
        def euler_mse_jit(state_0, exo, m):
            r = euler_residuals_on_rollout(state_0, exo, m, p)
            return {"euler_mse": jnp.mean(r**2), "euler_mean_abs": jnp.mean(jnp.abs(r))}

        @jax.jit
        def tvc_jit(state_0, exo, m):
            T = exo.shape[1] - 1
            _, final = simulate(state_0, p.states[exo[:, 1:]], m, p)
            return jnp.mean(jnp.abs(final[:, 1])) / (p.R_bar**T * b_scale)

        # Shuffle the Euler train trajectories once per epoch and yield batch_size
        # slices (remainder dropped for static shapes). Each batch also draws a random
        # subset of the separately-permuted TVC trajectories, so the transversality
        # anchor is mini-batched too (tvc_bs cycles the permutation when there are
        # fewer TVC trajectories than batches).
        def minibatches(exo, exo_tvc):
            n = exo.shape[0]
            bs = min(opt_set.batch_size, n)
            n_batches = n // bs
            perm = jnp.argsort(rngs.uniform((n,)))
            n_tvc = exo_tvc.shape[0]
            if n_tvc == 0:
                for i in range(n_batches):
                    yield exo[perm[i * bs : (i + 1) * bs]], exo_tvc
                return
            perm_tvc = jnp.argsort(rngs.uniform((n_tvc,)))
            tvc_bs = max(1, n_tvc // n_batches)
            for i in range(n_batches):
                e = exo[perm[i * bs : (i + 1) * bs]]
                t = exo_tvc[perm_tvc[(i * tvc_bs + jnp.arange(tvc_bs)) % n_tvc]]
                yield e, t

        accepted = False
        compile_time = np.nan
        validate = data_set.num_val_trajectories > 0
        for attempt in range(1, opt_set.num_attempts + 1):
            model = make_model(rngs)
            _, params = nnx.split(model, nnx.Param)
            opt_state = tx.init(params)
            train_exo = simulate_markov_chain(
                s_0_train, p.P_cumsum, data_set.train_T, rngs
            )
            train_tvc_exo = simulate_markov_chain(
                s_0_train_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
            )
            epoch0_df = summary_rollout("epoch0", state_0_train, train_exo, model, p)

            if measure_compilation:
                compile_start = time.time()
                warm_e, warm_t = next(minibatches(train_exo, train_tvc_exo))
                warmup = [adam_train_step(params, opt_state, warm_e, warm_t)]
                if validate:
                    warmup.append(
                        euler_mse_jit(
                            state_0_val,
                            simulate_markov_chain(
                                s_0_val, p.P_cumsum, data_set.train_T, rngs
                            ),
                            model,
                        )
                    )
                    warmup.append(
                        tvc_jit(
                            state_0_val_tvc,
                            simulate_markov_chain(
                                s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                            ),
                            model,
                        )
                    )
                jax.block_until_ready(tuple(warmup))
                compile_time = time.time() - compile_start

            start_time = time.time()
            stopping_reason = "max_epochs"
            val_metrics = {"euler_mse": np.nan, "euler_mean_abs": np.nan}
            val_tvc = train_loss = np.nan
            epoch = -1
            for epoch in range(opt_set.max_epochs):
                for exo_mb, exo_tvc_mb in minibatches(train_exo, train_tvc_exo):
                    params, opt_state, loss = adam_train_step(
                        params, opt_state, exo_mb, exo_tvc_mb
                    )
                train_loss = float(loss)

                if validate:
                    model = nnx.merge(graphdef, params)
                    val_exo = simulate_markov_chain(
                        s_0_val, p.P_cumsum, data_set.train_T, rngs
                    )
                    val_tvc_exo = simulate_markov_chain(
                        s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                    )
                    val_metrics = tree_to_scalars(
                        euler_mse_jit(state_0_val, val_exo, model)
                    )
                    val_tvc = tvc_jit(state_0_val_tvc, val_tvc_exo, model).item()
                if verbose:
                    val_str = (
                        f"val={val_metrics['euler_mse']:.3e} val_tvc={val_tvc:.1e} "
                        if validate
                        else ""
                    )
                    print(
                        f"attempt {attempt}, epoch {epoch}: "
                        f"train_mse={train_loss:.3e} {val_str}"
                    )
                # Early-stop once the validation metrics are comfortably under the
                # acceptance gates (a 0.7 safety factor absorbs the val/test gap, so an
                # early stop reliably implies the held-out test acceptance also passes).
                # This makes train_time the true time-to-solve; Adam's accuracy plateaus
                # above the much tighter LM-era val_loss_threshold, so keying on that
                # would force every solve to run to max_train_time and erase the signal.
                stop_factor = 0.7
                if (
                    validate
                    and val_metrics["euler_mean_abs"]
                    < stop_factor * opt_set.test_euler_mean_abs_threshold
                    and val_tvc
                    < stop_factor * opt_set.transversality_residual_threshold
                ):
                    stopping_reason = "early_stopping_met"
                    break
                diverged = not np.isfinite(train_loss)
                if validate:
                    diverged = diverged or not (
                        np.isfinite(val_metrics["euler_mse"]) and np.isfinite(val_tvc)
                    )
                if diverged:
                    stopping_reason = "loss_divergence"
                    break
                if time.time() - start_time > opt_set.max_train_time:
                    stopping_reason = "max_time_reached"
                    break
                train_exo = simulate_markov_chain(
                    s_0_train, p.P_cumsum, data_set.train_T, rngs
                )
                train_tvc_exo = simulate_markov_chain(
                    s_0_train_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                )
            train_time = time.time() - start_time
            model = nnx.merge(graphdef, params)
            final_train_df = summary_rollout(
                "final_train", state_0_train, train_exo, model, p
            )

            test_exo = simulate_markov_chain(
                s_0_test, p.P_cumsum, data_set.test_T, rngs
            )
            test_df = summary_rollout("test", state_0_test, test_exo, model, p)
            test_metrics = tree_to_scalars(euler_mse_jit(state_0_test, test_exo, model))
            transversality_residual = tvc_jit(
                state_0_val_tvc,
                simulate_markov_chain(
                    s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                ),
                model,
            ).item()
            accepted = (
                test_metrics["euler_mean_abs"] < opt_set.test_euler_mean_abs_threshold
                and transversality_residual < opt_set.transversality_residual_threshold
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
            "val_loss": val_metrics["euler_mse"],
            "val_tvc": val_tvc,
            "test_loss": test_metrics["euler_mse"],
            "test_euler_mean_abs": test_metrics["euler_mean_abs"],
            "transversality_residual": transversality_residual,
            "epochs": epoch + 1,
            "attempt": attempt,
            "stopping_reason": stopping_reason,
            "train_time": train_time,
            "train_time_success": train_time if accepted else np.nan,
            "compile_time": compile_time,
            "total_params": int(ravel_pytree(nnx.state(model, nnx.Param))[0].size),
            "solution_accepted": bool(accepted),
        }
        if matlab_reference_dir and not deterministic:
            results.update(
                matlab_comparison(
                    model, state_0_test, test_exo, matlab_reference_dir, p
                )
            )
            q_matlab, lam_matlab = matlab_policy(
                test_df["k"], test_df["b"], test_df["s_idx"], matlab_reference_dir, p
            )
            eb_matlab, ec_matlab = matlab_euler_residuals(
                test_df["k"], test_df["b"], test_df["s_idx"], matlab_reference_dir, p
            )
            test_df = test_df.assign(
                q_matlab=q_matlab,
                lam_matlab=lam_matlab,
                euler_bond_matlab=eb_matlab,
                euler_cap_matlab=ec_matlab,
            )
        df_summary = pd.concat([epoch0_df, final_train_df, test_df], ignore_index=True)
        if verbose:
            print("\nFinal results:")
            for name, value in results.items():
                print(f"  {name}: {value}")
        return results, {
            "model": model,
            "trajectories": None,
            "summary_trajectories": df_summary,
            "test_df": test_df,
        }

    # Euler rows at the states of the policy's own rollout (/sqrt(n)), plus
    # both discounted transversality rows on the auxiliary rollouts: bond
    # b_T / (R_bar^T b_scale) and capital beta^T lambda_T k'_T /
    # (lambda_scale k_scale), each weighted by sqrt(tvc_penalty).
    def residual_fn(params, batch):
        m = nnx.merge(graphdef, params)
        exo, exo_tvc = batch
        # Euler rows at the states of the policy's own rollout, scaled by 1/sqrt(n).
        euler = euler_residuals_on_rollout(state_0_train, exo, m, p)
        resid = euler / jnp.sqrt(euler.size)
        # num_train_tvc_trajectories=0 drops the TVC rows from the loss (Euler-only);
        # the transversality condition is still monitored on the validation (early
        # stop) and test (acceptance) rollouts. NOTE the bond TVC pins the otherwise
        # free net-foreign-asset level (beta*R_bar=1 makes bonds a unit root), so
        # Euler-only is not expected to select the saddle path here.
        if data_set.num_train_tvc_trajectories == 0:
            return resid
        # Discounted transversality rows on the longer auxiliary rollouts: terminal
        # bond b_T / (R_bar^T b_scale) and capital beta^T lambda_T k'_T /
        # (lambda_scale k_scale), each weighted by sqrt(tvc_penalty).
        T = exo_tvc.shape[1] - 1
        _, final = simulate(state_0_train_tvc, p.states[exo_tvc[:, 1:]], m, p)
        b_row = final[:, 1] / (p.R_bar**T * b_scale)
        policy_T = jax.vmap(m)(final)
        kps = jax.vmap(calculate_allocations, in_axes=(0, 0, None))(
            final, policy_T, p
        ).x_next[:, 0]
        k_row = p.beta**T * policy_T[:, 1] * kps / (lambda_scale * k_scale)
        w = jnp.sqrt(opt_set.tvc_penalty)
        return jnp.concatenate([resid, w * b_row, w * k_row])

    # Gram-form Levenberg-Marquardt on the residual above: with far more
    # parameters than residual rows, the damped step -J'(JJ' + damping I)^{-1} r
    # factors the small n x n dual system instead of the p x p normal equations,
    # and a step is accepted iff the SSQ decreases. UnderdeterminedLevenbergMarquardt
    # operates on the flat Param pytree directly (returning updated params); one
    # architecture across attempts, so train_step compiles once. The VJP / Gram-Cholesky
    # path is the default and the only one used here.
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

    # Euler MSE / mean-abs over the policy's own rollout. The jitted core returns
    # device arrays; the wrapper syncs them to host scalars so call sites are plain.
    @jax.jit
    def euler_metrics_jit(state_0, exo, m, p):
        r = euler_residuals_on_rollout(state_0, exo, m, p)
        return {"euler_mse": jnp.mean(r**2), "euler_mean_abs": jnp.mean(jnp.abs(r))}

    def euler_metrics(state_0, exo, m, p):
        return tree_to_scalars(euler_metrics_jit(state_0, exo, m, p))

    # Discounted terminal-bond transversality residual on rollouts from the
    # exact IC: mean |b_T| / (R_bar^T b_scale).
    @jax.jit
    def tvc_residual_jit(state_0, exo, m, p):
        T = exo.shape[1] - 1
        _, final = simulate(state_0, p.states[exo[:, 1:]], m, p)
        return jnp.mean(jnp.abs(final[:, 1])) / (p.R_bar**T * b_scale)

    def tvc_residual(state_0, exo, m, p):
        return tvc_residual_jit(state_0, exo, m, p).item()

    # Optional recorder: simulate the current policy on the train exo-state
    # trajectory, collect the visited (k, b) states plus the recovered allocation,
    # device_get, and append one DataFrame frame per LM step for plotting.
    frames = []  # one DataFrame per recorded frame, concatenated at the end

    def record_frame(attempt, epoch, step, params, exo):
        m_r = nnx.merge(graphdef, params)
        traj, _ = simulate(state_0_train, p.states[exo[:, 1:]], m_r, p)
        policy = jax.vmap(jax.vmap(m_r))(traj)
        alloc = jax.vmap(
            jax.vmap(calculate_allocations, in_axes=(0, 0, None)), in_axes=(0, 0, None)
        )(traj, policy, p)
        arrays, exo_idx_np = jax.device_get(
            (
                {
                    "k": traj[..., 0],
                    "b": traj[..., 1],
                    "z_A": traj[..., 2],
                    "z_R": traj[..., 3],
                    "z_p": traj[..., 4],
                    "q": policy[..., 0],
                    "lam": policy[..., 1],
                    "c": alloc.c,
                    "mpk": p.gamma * alloc.y / traj[..., 0],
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
                    "s_idx": exo_idx_np.reshape(-1),
                    **{name: arr.reshape(-1) for name, arr in arrays.items()},
                }
            )
        )

    accepted = False
    compile_time = np.nan
    # With num_val_trajectories == 0 the per-epoch Euler/transversality validation
    # and early stopping are skipped: each attempt just resamples shocks and trains
    # the full max_epochs, then runs the same end-of-attempt acceptance/retry.
    validate = data_set.num_val_trajectories > 0
    for attempt in range(1, opt_set.num_attempts + 1):
        model = make_model(rngs)
        _, params = nnx.split(model, nnx.Param)
        lm_state = solver.init()
        # One training data lifetime: fresh exo-state trajectories for the Euler rows
        # and for the longer transversality rollouts (the rollout's exo_next is the eps
        # embedding p.states[exo[:, 1:]]). Resampled at each epoch boundary.
        batch = (
            simulate_markov_chain(s_0_train, p.P_cumsum, data_set.train_T, rngs),
            simulate_markov_chain(
                s_0_train_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
            ),
        )
        # Summary rollout of the untrained policy on the first train batch (the
        # survivor is the final attempt's); paired below with the trained ones.
        epoch0_df = summary_rollout("epoch0", state_0_train, batch[0], model, p)

        # Warm up the jitted loop functions so train_time excludes compilation;
        # skipped for ensembles (first real step compiles inline, compile_time NaN).
        if measure_compilation:
            compile_start = time.time()
            warmup = [train_step(params, lm_state, batch)]
            if validate:
                warmup.append(
                    euler_metrics(
                        state_0_val,
                        simulate_markov_chain(
                            s_0_val, p.P_cumsum, data_set.train_T, rngs
                        ),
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
        val_metrics = {"euler_mse": np.nan, "euler_mean_abs": np.nan}
        val_tvc = train_loss = np.nan
        epoch = -1
        for epoch in range(opt_set.max_epochs):
            for step in range(opt_set.train_steps_per_epoch):
                if record_trajectories:
                    record_frame(attempt, epoch, step, params, batch[0])
                params, lm_state, info = train_step(params, lm_state, batch)
            train_loss = float(info.loss)
            if not np.isfinite(train_loss):
                # Candidate overflowed to nan; report the kept (prior finite) iterate.
                train_loss = float(info.loss_old)

            if validate:
                model = nnx.merge(graphdef, params)
                val_exo = simulate_markov_chain(
                    s_0_val, p.P_cumsum, data_set.train_T, rngs
                )
                val_tvc_exo = simulate_markov_chain(
                    s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs
                )
                val_metrics = euler_metrics(state_0_val, val_exo, model, p)
                val_tvc = tvc_residual(state_0_val_tvc, val_tvc_exo, model, p)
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
            if (
                validate
                and val_metrics["euler_mse"] < opt_set.val_loss_threshold
                and val_tvc < opt_set.val_tvc_threshold
            ):
                stopping_reason = "early_stopping_met"
                break
            # Divergence guard: bail the attempt when the candidate step overflows to
            # nan/inf so the retry restarts fresh. Keys on the candidate, not info.loss,
            # so the finite kept iterate still gets credited by the post-loop test/tvc
            # acceptance check.
            diverged = not np.isfinite(float(info.loss_candidate))
            if validate:
                diverged = diverged or not (
                    np.isfinite(val_metrics["euler_mse"]) and np.isfinite(val_tvc)
                )
            if diverged:
                stopping_reason = "loss_divergence"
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
        train_time = time.time() - start_time
        model = nnx.merge(graphdef, params)
        final_train_df = summary_rollout(
            "final_train", state_0_train, batch[0], model, p
        )

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, params, batch[0])
        test_exo = simulate_markov_chain(s_0_test, p.P_cumsum, data_set.test_T, rngs)
        test_df = summary_rollout("test", state_0_test, test_exo, model, p)
        test_metrics = euler_metrics(state_0_test, test_exo, model, p)
        transversality_residual = tvc_residual(
            state_0_val_tvc,
            simulate_markov_chain(s_0_val_tvc, p.P_cumsum, data_set.train_tvc_T, rngs),
            model,
            p,
        )
        accepted = (
            test_metrics["euler_mean_abs"] < opt_set.test_euler_mean_abs_threshold
            and transversality_residual < opt_set.transversality_residual_threshold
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
        "val_loss": val_metrics["euler_mse"],
        "val_tvc": val_tvc,
        "test_loss": test_metrics["euler_mse"],
        "test_euler_mean_abs": test_metrics["euler_mean_abs"],
        "transversality_residual": transversality_residual,
        "epochs": epoch + 1,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "train_time": train_time,
        # HPO objective: per-attempt training time (excludes compile) of the final
        # attempt, reported only when accepted, NaN otherwise, so a multi-seed
        # wrapper drops failed seeds from its median instead of flooring them.
        "train_time_success": train_time if accepted else np.nan,
        "compile_time": compile_time,
        "total_params": int(ravel_pytree(nnx.state(model, nnx.Param))[0].size),
        "solution_accepted": bool(accepted),
    }

    # The reference solved the stochastic chain, so the comparison is only
    # meaningful in the stochastic case.
    if matlab_reference_dir and not deterministic:
        results.update(
            matlab_comparison(model, state_0_test, test_exo, matlab_reference_dir, p)
        )
        q_matlab, lam_matlab = matlab_policy(
            test_df["k"], test_df["b"], test_df["s_idx"], matlab_reference_dir, p
        )
        eb_matlab, ec_matlab = matlab_euler_residuals(
            test_df["k"], test_df["b"], test_df["s_idx"], matlab_reference_dir, p
        )
        test_df = test_df.assign(
            q_matlab=q_matlab,
            lam_matlab=lam_matlab,
            euler_bond_matlab=eb_matlab,
            euler_cap_matlab=ec_matlab,
        )

    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None
    df_summary = pd.concat([epoch0_df, final_train_df, test_df], ignore_index=True)

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    return results, {
        "model": model,
        "trajectories": df_trajectories,
        "summary_trajectories": df_summary,
        "test_df": test_df,
    }


# Bilinearly interpolated MATLAB reference policy (q, lambda) at each (k, b, s_idx),
# NaN outside the grid. Vectorized numpy, for attaching reference columns to a saved
# trajectory; the chain state index s_idx maps to a grid state by value.
def matlab_policy(k_arr, b_arr, s_idx_arr, directory, p):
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
    match = np.array(
        [
            int(np.argmin(np.sum((ref_states - s) ** 2, axis=1)))
            for s in np.asarray(p.states)
        ]
    )
    q_grid, lam_grid = np.asarray(vals["q"]), np.asarray(vals["lambda_grid"])
    kk, bb = np.asarray(k_arr, float), np.asarray(b_arr, float)
    rows = match[np.asarray(s_idx_arr).astype(int)]
    inside = (
        (kk >= k_grid[0]) & (kk <= k_grid[-1]) & (bb >= b_grid[0]) & (bb <= b_grid[-1])
    )
    fk = np.clip((kk - k_grid[0]) / (k_grid[1] - k_grid[0]), 0.0, len(k_grid) - 1.001)
    fb = np.clip((bb - b_grid[0]) / (b_grid[1] - b_grid[0]), 0.0, len(b_grid) - 1.001)
    i, j = np.floor(fk).astype(int), np.floor(fb).astype(int)
    wk, wb = fk - i, fb - j
    n = np.arange(len(kk))

    def interp(grid):
        g = grid[rows]
        return (
            (1 - wk) * (1 - wb) * g[n, i, j]
            + wk * (1 - wb) * g[n, i + 1, j]
            + (1 - wk) * wb * g[n, i, j + 1]
            + wk * wb * g[n, i + 1, j + 1]
        )

    return np.where(inside, interp(q_grid), np.nan), np.where(
        inside, interp(lam_grid), np.nan
    )


# Bond and capital Euler residuals of the MATLAB reference policy itself, evaluated
# at each visited (k, b, s_idx) under the same residual code as our own policy (the
# reference policy is the bilinearly interpolated q/lambda grid, queried at the
# current state and every successor exo node). NaN outside the grid. This lets the
# figures/analysis compare our residuals against the reference's at the same states.
def matlab_euler_residuals(k_arr, b_arr, s_idx_arr, directory, p):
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
    states_np = np.asarray(p.states)
    match = [int(np.argmin(np.sum((ref_states - s) ** 2, axis=1))) for s in states_np]
    if not np.allclose(ref_states[match], states_np, atol=1e-8):
        raise ValueError("export grid states do not match the Markov chain states")
    q_grid = jnp.asarray(vals["q"])
    lam_grid = jnp.asarray(vals["lambda_grid"])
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

    def ref_policy(state):
        ee = state[2:5]
        s = jnp.argmin(jnp.sum((ref_states_j - ee) ** 2, axis=1))
        return jnp.array(
            [
                interp(q_grid[s], state[0], state[1]),
                interp(lam_grid[s], state[0], state[1]),
            ]
        )

    kk, bb = np.asarray(k_arr, float), np.asarray(b_arr, float)
    s_idx = np.asarray(s_idx_arr).astype(int)
    states = jnp.concatenate(
        [jnp.stack([jnp.asarray(kk), jnp.asarray(bb)], axis=1), p.states[s_idx]], axis=1
    )
    bond, cap = jax.vmap(euler_residuals, in_axes=(0, 0, None, None))(
        states, jnp.asarray(s_idx), ref_policy, p
    )
    bond, cap = np.asarray(bond), np.asarray(cap)
    inside = (
        (kk >= k_grid[0]) & (kk <= k_grid[-1]) & (bb >= b_grid[0]) & (bb <= b_grid[-1])
    )
    return np.where(inside, bond, np.nan), np.where(inside, cap, np.nan)


# Comparison against the MATLAB FiPIT reference at the visited test states:
# policy errors against the bilinearly interpolated reference and the ratio of
# mean |Euler residual| of the two policies under the same residual code.
# Everything reference-specific -- loading, grids, and the export's own exo-state
# ordering -- is quarantined in this function; each grid state is matched to a
# Markov-chain state by value, so the two orderings need not coincide.
def matlab_comparison(model, state_0_test, test_exo, directory, p):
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
    # the export need not share an exo-state order).
    states_np = np.asarray(p.states)
    match = [int(np.argmin(np.sum((ref_states - s) ** 2, axis=1))) for s in states_np]
    if not np.allclose(ref_states[match], states_np, atol=1e-8):
        raise ValueError("export grid states do not match the Markov chain states")
    q_grid = jnp.asarray(vals["q"])
    lam_grid = jnp.asarray(vals["lambda_grid"])
    kg, bg = jnp.asarray(k_grid), jnp.asarray(b_grid)

    traj, _ = simulate(state_0_test, p.states[test_exo[:, 1:]], model, p)
    flat = np.asarray(traj.reshape(-1, 5))
    s_flat = np.asarray(test_exo[:, :-1].reshape(-1))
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

    policy_nn = jax.vmap(model)(states)
    policy_ref = jax.vmap(ref_policy)(states)
    q_nn, lam_nn = policy_nn[:, 0], policy_nn[:, 1]
    q_ref, lam_ref = policy_ref[:, 0], policy_ref[:, 1]
    q_err = np.abs(np.asarray(q_nn - q_ref))  # q ~ 1, so absolute ~ relative
    lam_err = np.abs(np.asarray((lam_nn - lam_ref) / lam_ref))

    def mean_abs_resid(policy):
        bond, cap = jax.vmap(euler_residuals, in_axes=(0, 0, None, None))(
            states, ss, policy, p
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
