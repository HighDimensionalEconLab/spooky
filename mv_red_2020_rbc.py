import time
from dataclasses import dataclass
from pathlib import Path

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
# data lifetime (a fixed batch of shocks, resampled at the epoch boundary).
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
#     --data_set.ic_jitter_k_rel=0.016 --data_set.ic_jitter_b_scaled=0.05 \
#     --opt_set.tvc_penalty=6.12 --opt_set.init_damping=2.08e-5 \
#     --lambda_scale=3.57e-5 \
#     --opt_set.val_loss_threshold=1e-8 --opt_set.val_tvc_threshold=1e-5 \
#     --opt_set.test_euler_mean_abs_threshold=5e-4 \
#     --opt_set.transversality_residual_threshold=1e-5
#
# For the deterministic (perfect-foresight) limit, --deterministic=true makes the
# single rollout the solution, so 1 train + 1 TVC trajectory and no jitter are
# enough; it solves in ~1 s and works at any IC (set --b_0; verified accepted at
# b_0 in {0, -120, 400}):
#   uv run mv_red_2020_rbc.py \
#     --deterministic=true --b_0=-120 \
#     --data_set.num_train_trajectories=1 --data_set.num_train_tvc_trajectories=1 \
#     --data_set.ic_jitter_frac=0 --data_set.train_T=30 \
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


# Intratemporal block at (k, eps): imported input v and labor L from their FOCs
# given the working-capital wedge chi, then output y. eps = (eps_A, eps_R, eps_p)
# are the log-deviations of the shock levels (A, R, p) from their anchors.
def static_block(p, k, eps):
    A_t = p["A_bar"] * jnp.exp(eps[0])
    R_t = p["R_bar"] * jnp.exp(eps[1])
    p_t = p["p_bar"] * jnp.exp(eps[2])
    chi = 1.0 + p["phi"] * (R_t - 1.0)
    expo = p["omega"] / (p["omega"] * (1.0 - p["eta"]) - p["alpha"])
    base = (
        A_t
        * k ** p["gamma"]
        * p["eta"] ** ((p["omega"] - p["alpha"]) / p["omega"])
        * p["alpha"] ** (p["alpha"] / p["omega"])
        * (1.0 + p["tau"]) ** (-p["alpha"] / p["omega"])
        * p_t ** (-(p["omega"] - p["alpha"]) / p["omega"])
        / jnp.maximum(chi, 1e-12)
    )
    v = jnp.maximum(base**expo, 1e-12)
    L = jnp.maximum(
        (p["alpha"] * p_t * v / (p["eta"] * (1.0 + p["tau"]))) ** (1.0 / p["omega"]),
        1e-12,
    )
    y = A_t * k ** p["gamma"] * L ** p["alpha"] * v ** p["eta"]
    return {"A": A_t, "R": R_t, "p": p_t, "chi": chi, "v": v, "L": L, "y": y}


# Allocation implied by the policy outputs at one state: k' from the inverted
# adjustment-cost FOC, c from the inverted consumption FOC, b' from the period
# budget identity (exact -- never a residual).
def calculate_allocations(p, k, b, eps, q, lam):
    s = static_block(p, k, eps)
    R_t, p_t, L, v = s["R"], s["p"], s["L"], s["v"]
    k_next = jnp.maximum(k * (1.0 + (q - 1.0) / p["a"]), 1e-10)
    dk = k_next - k
    i_tilde = dk * (1.0 + 0.5 * p["a"] * dk / jnp.maximum(k, 1e-12)) + p["delta"] * k
    c = (lam * (1.0 + p["tau"])) ** (-1.0 / p["sigma"]) + L ** p["omega"] / p["omega"]
    b_next = R_t * (
        s["y"]
        - p_t * v
        - p["phi"] * (R_t - 1.0) * ((1.0 + p["tau"]) * L ** p["omega"] + p_t * v)
        - i_tilde
        + b
        - (1.0 + p["tau"]) * c
    )
    return {
        **s,
        "k_next": k_next,
        "b_next": b_next,
        "c": c,
        "i_tilde": i_tilde,
        "q": q,
        "lam": lam,
    }


# Log-form bond and capital Euler residuals at one state, with expectations
# over the 8 successor regimes taken against the s_idx row of the transition matrix.
def euler_residuals(policy, p, k, b, s_idx):
    states = p["states"]
    eps = states[s_idx]
    q, lam = policy(k, b, eps)
    cur = calculate_allocations(p, k, b, eps, q, lam)
    kp, bp = cur["k_next"], cur["b_next"]

    def lom(eps_n):
        q_n, lam_n = policy(kp, bp, eps_n)
        nxt = calculate_allocations(p, kp, bp, eps_n, q_n, lam_n)
        Fk_n = p["gamma"] * nxt["y"] / jnp.maximum(kp, 1e-12)
        adj_n = 0.5 * p["a"] * (nxt["k_next"] - kp) ** 2 / jnp.maximum(kp**2, 1e-12)
        return lam_n, q_n, Fk_n, adj_n

    lam_n, q_n, Fk_n, adj_n = jax.vmap(lom)(states)
    Pi_row = p["transition"][s_idx]
    lam_safe = jnp.maximum(lam, 1e-12)
    bond = jnp.log(
        jnp.maximum(p["beta"] * cur["R"] * (Pi_row @ lam_n) / lam_safe, 1e-12)
    )
    E_cap = Pi_row @ (lam_n * (Fk_n - p["delta"] + adj_n + q_n))
    cap = jnp.log(
        jnp.maximum(p["beta"] * E_cap / (lam_safe * jnp.maximum(q, 1e-6)), 1e-12)
    )
    return bond, cap


# Differentiable rollout: scan over time, vmap over trajectories with
# per-trajectory initial conditions; states recorded before the update.
# Returns visited states (n_traj, T, 2) and the terminal carry (n_traj, 2).
def simulate(policy, p, k0s, b0s, s_paths):
    eps_paths = p["states"][s_paths]

    def one_trajectory(k0, b0, eps_path):
        def step(carry, eps):
            k, b = carry
            q, lam = policy(k, b, eps)
            cur = calculate_allocations(p, k, b, eps, q, lam)
            return (cur["k_next"], cur["b_next"]), jnp.array([k, b])

        (k_T, b_T), traj = jax.lax.scan(step, (k0, b0), eps_path)
        return traj, jnp.array([k_T, b_T])

    return jax.vmap(one_trajectory)(k0s, b0s, eps_paths)


# Policy network (k, b, eps) -> (q, lambda). Inputs are rescaled by
# initial-condition scales (no steady-state knowledge; see __call__). q is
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
        eps_scale,
        rngs: nnx.Rngs,
    ):
        self.k_scale = k_scale
        self.b_center = b_center
        self.b_scale = b_scale
        self.lambda_scale = lambda_scale
        # Static tuple (like the other scales) so nnx does not track it as
        # state; converted to an array at call time.
        self.eps_scale = tuple(float(s) for s in eps_scale)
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

    def __call__(self, k, b, eps):
        # Rescale raw inputs to ~unit magnitude for conditioning (k, b, eps span
        # very different scales). The bond input is tanh-squashed to ~2x its scale
        # so an early-training rollout that pushes b far off the manifold can't
        # blow up the network (the budget dynamics still use the raw b); tanh
        # already recenters about b_center, so no separate centering is needed.
        k_in = (k - self.k_scale) / self.k_scale
        b_in = 2.0 * jnp.tanh((b - self.b_center) / (2.0 * self.b_scale))
        x = jnp.concatenate(
            [
                jnp.atleast_1d(k_in),
                jnp.atleast_1d(b_in),
                eps * jnp.asarray(self.eps_scale),
            ]
        )
        for lyr in self.layers:
            x = nnx.silu(lyr(x))
        q_raw, lam_raw = self.head(x)
        q = jnp.maximum(1.0 + 0.5 * jnp.tanh(q_raw), 1e-6)
        lam = self.lambda_scale * jnp.exp(lam_raw)
        return q, lam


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
    s_idx0: int = 0  # initial regime index for all sampled shock paths
    # Random initial conditions: this fraction of train trajectories start
    # from jittered (k_0, b_0) rather than the exact solve IC, widening state
    # coverage beyond what shock resampling can reach from one point.
    ic_jitter_frac: float = 0.5
    ic_jitter_k_rel: float = 0.025
    ic_jitter_b_scaled: float = 0.0067  # in units of b_scale


@dataclass
class OptimizerSettings:
    # Epoch cap: with validation on (the default) the loop early-stops sooner
    # (~8-9 epochs at the 1e-9 float64 bar) and this bounds the long tail (a few
    # seeds would otherwise grind 20-85 epochs chasing the bar). Set a little above
    # the typical early-stop epoch so good seeds stop on their own; with
    # num_val_trajectories = 0 it is the exact fixed budget.
    max_epochs: int = 12
    max_train_time: float = 180.0
    # One epoch = one data lifetime: 32 LM steps on a fixed batch, with all
    # administrative checks at the epoch boundary.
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
    # Input/residual scales -- DEFAULT to known initial-condition quantities, not
    # the (unknown) steady state, so the solve uses no stationarity knowledge:
    # k_scale -> k_0, b_center -> b_0, b_scale -> y_0 (output at the IC; bonds are
    # net foreign assets in goods units, so measured in initial output). All None
    # -> resolved from the IC below; pass a value to override (e.g. k_ss ~770).
    k_scale: float | None = None,
    b_center: float | None = None,
    b_scale: float | None = None,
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
        eps_scale = np.ones(3)  # the shock input is always zero
    else:
        states = np.asarray(shock_states)
        transition = np.asarray(transition_matrix)
        transition = transition / transition.sum(axis=1, keepdims=True)
        eps_scale = 1.0 / states.std(axis=0)
    p = {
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
        "states": jnp.asarray(states),
        "transition": jnp.asarray(transition),
    }
    # Resolve input/residual scales from the initial condition (no steady state):
    # k by k_0, b centered at b_0 and scaled by y_0 = output at the IC (anchor
    # shock eps=0; static_block ignores b). Override any by passing it.
    y_0 = float(static_block(p, k_0, jnp.zeros(3))["y"])
    k_scale = k_0 if k_scale is None else k_scale
    b_center = b_0 if b_center is None else b_center
    b_scale = y_0 if b_scale is None else b_scale
    rng = np.random.default_rng(seed)
    n_train = data_set.num_train_trajectories
    cum_Pi = np.cumsum(transition, axis=1)

    # Realized discrete shock paths: held as fixed data during training
    # (gradients flow only through the continuous states).
    def draw_paths(n_traj, T):
        s = np.full(n_traj, data_set.s_idx0, dtype=np.int64)
        path = np.empty((n_traj, T), dtype=np.int64)
        for t in range(T):
            path[:, t] = s
            u = rng.uniform(size=n_traj)
            s = np.array([np.searchsorted(cum_Pi[si], ui) for si, ui in zip(s, u)])
        return jnp.asarray(path)

    def draw_train_batch():
        paths = draw_paths(n_train, data_set.train_T)
        n_jit = int(round(data_set.ic_jitter_frac * n_train))
        k0s = np.full(n_train, k_0)
        b0s = np.full(n_train, b_0)
        if n_jit > 0:
            k0s[-n_jit:] = k_0 * (
                1.0 + data_set.ic_jitter_k_rel * rng.standard_normal(n_jit)
            )
            b0s[-n_jit:] = b_0 + b_scale * data_set.ic_jitter_b_scaled * (
                rng.standard_normal(n_jit)
            )
        tvc_paths = draw_paths(
            data_set.num_train_tvc_trajectories, data_set.train_tvc_T + 1
        )
        return (paths, jnp.asarray(k0s), jnp.asarray(b0s), tvc_paths)

    # Euler rows at the states of the policy's own rollout (/sqrt(n)), plus
    # both discounted transversality rows on the auxiliary rollouts: bond
    # b_T / (R_bar^T b_scale) and capital beta^T lambda_T k'_T /
    # (lambda_scale k_scale), each weighted by sqrt(tvc_penalty).
    def residual_fn(m, batch):
        s_paths, k0s, b0s, tvc_paths = batch
        traj, _ = simulate(m, p, k0s, b0s, s_paths)
        flat = traj.reshape(-1, 2)
        bond, cap = jax.vmap(lambda kk, bb, ss: euler_residuals(m, p, kk, bb, ss))(
            flat[:, 0], flat[:, 1], s_paths.reshape(-1)
        )
        resid = jnp.concatenate([bond, cap]) / jnp.sqrt(1.0 * (bond.size + cap.size))
        T = tvc_paths.shape[1] - 1
        n_tvc = tvc_paths.shape[0]
        _, final = simulate(
            m, p, jnp.full(n_tvc, k_0), jnp.full(n_tvc, b_0), tvc_paths[:, :-1]
        )
        b_row = final[:, 1] / (p["R_bar"] ** T * b_scale)
        eps_T = p["states"][tvc_paths[:, -1]]
        q_T, lam_T = jax.vmap(m)(final[:, 0], final[:, 1], eps_T)
        # k'_T in closed form (identical to calculate_allocations's k_next) -- avoids
        # recomputing the whole allocation just to read one field off it.
        kp_T = jnp.maximum(final[:, 0] * (1.0 + (q_T - 1.0) / p["a"]), 1e-10)
        k_row = p["beta"] ** T * lam_T * kp_T / (lambda_scale * k_scale)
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
    def euler_metrics(m, s_paths):
        n = s_paths.shape[0]
        traj, _ = simulate(m, p, jnp.full(n, k_0), jnp.full(n, b_0), s_paths)
        flat = traj.reshape(-1, 2)
        bond, cap = jax.vmap(lambda kk, bb, ss: euler_residuals(m, p, kk, bb, ss))(
            flat[:, 0], flat[:, 1], s_paths.reshape(-1)
        )
        resid = jnp.concatenate([bond, cap])
        return {
            "euler_mse": jnp.mean(resid**2),
            "euler_mean_abs": jnp.mean(jnp.abs(resid)),
        }

    # Discounted terminal-bond transversality residual on rollouts from the
    # exact IC: mean |b_T| / (R_bar^T b_scale).
    @jax.jit
    def tvc_residual(m, tvc_paths):
        n, T = tvc_paths.shape
        _, final = simulate(m, p, jnp.full(n, k_0), jnp.full(n, b_0), tvc_paths)
        return jnp.mean(jnp.abs(final[:, 1])) / (p["R_bar"] ** T * b_scale)

    # Optional recorder: simulate the current policy on a batch's shock paths and
    # collect the visited (k, b) states plus the recovered allocation, one frame
    # per LM step, assembled into a DataFrame for plotting.
    @jax.jit
    def record_arrays(m, s_paths, k0s, b0s):
        traj, _ = simulate(m, p, k0s, b0s, s_paths)
        k, b = traj[..., 0], traj[..., 1]
        eps = p["states"][s_paths]

        def cell(kk, bb, ee):
            q, lam = m(kk, bb, ee)
            alloc = calculate_allocations(p, kk, bb, ee, q, lam)
            return q, lam, alloc["c"], alloc["k_next"], alloc["b_next"]

        q, lam, c, k_next, b_next = jax.vmap(jax.vmap(cell))(k, b, eps)
        return {
            "k": k,
            "b": b,
            "q": q,
            "lam": lam,
            "c": c,
            "k_next": k_next,
            "b_next": b_next,
        }

    frames = []  # one DataFrame per recorded frame, concatenated at the end

    def record_frame(attempt, epoch, step, graphdef, state, batch):
        m_r, _ = nnx.merge(graphdef, state)
        s_paths, k0s, b0s, _ = batch
        arrays, s_paths_np = jax.device_get(
            (record_arrays(m_r, s_paths, k0s, b0s), s_paths)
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
                    "s_idx": s_paths_np.reshape(-1),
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
            eps_scale=eps_scale,
            rngs=nnx.Rngs(seed + attempt - 1),
        )
        optimizer = nnx.Optimizer(model, optax.identity(), wrt=nnx.Param)
        graphdef, state = nnx.split((model, optimizer))
        lm_state = solver.init()
        batch = draw_train_batch()

        # Warm up the jitted loop functions so elapsed_time excludes compilation.
        # Without validation only train_step runs in the loop; euler_metrics /
        # tvc_residual then compile at the acceptance test, outside elapsed_time.
        compile_start = time.time()
        warmup = [train_step(graphdef, state, lm_state, batch)]
        if validate:
            warmup.append(
                euler_metrics(
                    model, draw_paths(data_set.num_val_trajectories, data_set.train_T)
                )
            )
            warmup.append(
                tvc_residual(
                    model,
                    draw_paths(data_set.num_val_tvc_trajectories, data_set.train_tvc_T),
                )
            )
        jax.block_until_ready(tuple(warmup))
        compile_time = time.time() - compile_start

        # One epoch = train_steps_per_epoch LM steps on a fixed batch; then, when
        # validating, rebuild the model and test early stopping, otherwise just
        # draw fresh data and reset the damping for the next epoch.
        start_time = time.time()
        stopping_reason = "max_epochs"
        val_metrics = {"euler_mse": float("nan"), "euler_mean_abs": float("nan")}
        val_tvc = train_loss = float("nan")
        epoch = -1
        for epoch in range(opt_set.max_epochs):
            for step in range(opt_set.train_steps_per_epoch):
                if record_trajectories:
                    record_frame(attempt, epoch, step, graphdef, state, batch)
                lm_state, info, state = train_step(graphdef, state, lm_state, batch)
            train_loss = float(info.loss)

            if validate:
                model, _ = nnx.merge(graphdef, state)
                val_paths = draw_paths(data_set.num_val_trajectories, data_set.train_T)
                val_tvc_paths = draw_paths(
                    data_set.num_val_tvc_trajectories, data_set.train_tvc_T
                )
                val_metrics = jax.tree.map(float, euler_metrics(model, val_paths))
                val_tvc = float(tvc_residual(model, val_tvc_paths))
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
            # Divergence guard: a bad init/batch can blow the rollout up to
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
            batch = draw_train_batch()
            lm_state = solver.init()
        elapsed_time = time.time() - start_time
        total_train_time += elapsed_time
        model, _ = nnx.merge(graphdef, state)

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, graphdef, state, batch)
        test_paths = draw_paths(data_set.num_test_trajectories, data_set.test_T)
        test_metrics = jax.tree.map(float, euler_metrics(model, test_paths))
        transversality_residual = float(
            tvc_residual(
                model,
                draw_paths(data_set.num_val_tvc_trajectories, data_set.train_tvc_T),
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
            matlab_comparison(model, p, k_0, b_0, test_paths, matlab_reference_dir)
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
def matlab_comparison(model, p, k_0, b_0, test_paths, directory):
    directory = Path(directory)
    grids = np.load(directory / "grids.npz")
    vals = np.load(directory / "values.npz")
    k_grid, b_grid = grids["k_grid"], grids["b_grid"]
    ref_states = np.stack(
        [
            np.log(grids["vProdGrid_python_order"]),
            np.log(grids["vIntRateGrid_gross_python_order"] / p["R_bar"]),
            np.log(grids["vPriceGrid_python_order"] / p["p_bar"]),
        ],
        axis=1,
    )
    # Match each Markov-chain state to its export grid row by value (the chain and
    # the export need not share a regime order).
    states_np = np.asarray(p["states"])
    match = [int(np.argmin(np.sum((ref_states - s) ** 2, axis=1))) for s in states_np]
    if not np.allclose(ref_states[match], states_np, atol=1e-8):
        raise ValueError("export grid states do not match the Markov chain states")
    q_grid = jnp.asarray(vals["q"])
    lam_grid = jnp.asarray(vals["lambda_grid"])
    kg, bg = jnp.asarray(k_grid), jnp.asarray(b_grid)

    n = test_paths.shape[0]
    traj, _ = simulate(model, p, jnp.full(n, k_0), jnp.full(n, b_0), test_paths)
    flat = np.asarray(traj.reshape(-1, 2))
    s_flat = np.asarray(test_paths.reshape(-1))
    inside = (
        (flat[:, 0] >= k_grid[0])
        & (flat[:, 0] <= k_grid[-1])
        & (flat[:, 1] >= b_grid[0])
        & (flat[:, 1] <= b_grid[-1])
    )
    coverage = float(inside.mean())
    flat, s_flat = flat[inside], s_flat[inside]
    ks, bs, ss = jnp.asarray(flat[:, 0]), jnp.asarray(flat[:, 1]), jnp.asarray(s_flat)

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

    def ref_policy(kk, bb, ee):
        s = jnp.argmin(jnp.sum((ref_states_j - ee) ** 2, axis=1))
        return interp(q_grid[s], kk, bb), interp(lam_grid[s], kk, bb)

    eps_flat = p["states"][ss]
    q_nn, lam_nn = jax.vmap(model)(ks, bs, eps_flat)
    q_ref, lam_ref = jax.vmap(ref_policy)(ks, bs, eps_flat)
    q_err = np.abs(np.asarray(q_nn - q_ref))  # q ~ 1, so absolute ~ relative
    lam_err = np.abs(np.asarray((lam_nn - lam_ref) / lam_ref))

    def mean_abs_resid(policy):
        bond, cap = jax.vmap(
            lambda kk, bb, s_idx: euler_residuals(policy, p, kk, bb, s_idx)
        )(ks, bs, ss)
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
