import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import optax
import pandas as pd
from flax import nnx
from jax.flatten_util import ravel_pytree
from nlls_gram import GramLevenbergMarquardt

# Continuous-shock simulation-based NLLS solver for the unconstrained (RBC)
# Mendoza-Villalvazo RED 2020 small open economy. Unlike the paper's 2**3 = 8
# discrete states for the exogenous shocks (TFP A, world gross rate R, import
# price p), this variant uses their native continuous AR(1) processes (in
# log-deviations z = (z_A, z_R, z_p)) with Gaussian quadrature for the Euler
# expectations, so the state is the 5-vector (k, b, z_A, z_R, z_p). A policy net
# maps that state -> (q, lambda); the allocation is recovered in closed form, the
# log-form bond and capital Euler residuals (quadrature expectation over z') are
# enforced on the policy's own rollout, and two discounted transversality rows on
# longer auxiliary rollouts select the saddle path. Each training step is a
# gram-form Levenberg-Marquardt update; one epoch is one data lifetime (a fixed
# batch of shocks, resampled at the epoch boundary).
#
# By DEFAULT the solve uses early stopping with a small fixed epoch CAP: it trains
# at most opt_set.max_epochs (7) epochs, stopping sooner once the per-epoch Euler /
# transversality validation clears its thresholds. Good seeds finish early (~3
# epochs); slower seeds are capped at max_epochs (and still pass the end-of-attempt
# acceptance test, with the seed-reinit retry handling divergence/failure).
# Validation is a primal forward pass or two -- negligible next to the per-epoch LM
# (Jacobian) steps -- so leaving it on is nearly free. For a pure fixed budget with
# no validation, set
#   uv run mv_red_2020_rbc_continuous.py --data_set.num_val_trajectories=0
#
# state = [k, b, z_A, z_R, z_p]; exo_state = z = state[2:5]; shocks are the IID
# innovations eps ~ N(0, Sigma) driving z' = rho ⊙ z + eps. The quadrature nodes
# and the simulator shocks are the same correlated innovations (eps = L u,
# L = cholesky(Sigma)).
#
# Runs in float32 by default (--use_float64=true for high accuracy). On NVIDIA
# GPUs jax defaults float32 matmuls to TF32, which stalls the gram-LM, so the GPU
# path needs --matmul_highest=true (a no-op on CPU). The default quadrature is
# the 19-node degree-5 Stroud rule (--quadrature_rule=stroud), ~2.2x faster than
# the 125-node tensor Gauss-Hermite grid (--quadrature_rule=gausshermite,
# --num_quad_nodes per shock) at matching accuracy for these O(1e-2) shocks.
# Rough timing: the default float32 solve early-stops around 3 epochs (capped at
# 7), ~7 s per attempt / ~9 s median across seeds on CPU (a few seconds on a
# float32 H100 MIG slice).


def shock_cholesky(p):
    # Cholesky of the innovation covariance Sigma = D R D (D = diag(sigma),
    # R the 3x3 correlation matrix), shared by the quadrature node construction
    # and the simulator's correlated shock draws.
    sig = np.array([p["sigma_A"], p["sigma_R"], p["sigma_p"]])
    D = np.diag(sig)
    corr = np.array(
        [
            [1.0, p["corr_AR"], p["corr_Ap"]],
            [p["corr_AR"], 1.0, p["corr_Rp"]],
            [p["corr_Ap"], p["corr_Rp"], 1.0],
        ]
    )
    return np.linalg.cholesky(D @ corr @ D)


# Intratemporal block at state (uses k = state[0] and the exo sub-state z =
# state[2:5], the log-deviations of the shock levels): imported input v and labor
# L from their FOCs given the working-capital wedge chi, then output y.
def static_block(p, state):
    k = state[0]
    A_t = p["A_bar"] * jnp.exp(state[2])
    R_t = p["R_bar"] * jnp.exp(state[3])
    p_t = p["p_bar"] * jnp.exp(state[4])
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
def calculate_allocations(p, state, q, lam):
    k, b = state[0], state[1]
    s = static_block(p, state)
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


# Continuous AR(1) law of motion shared by the simulator and the quadrature
# successor: z' = rho ⊙ z + shock, with shock the correlated Gaussian
# innovation eps ~ N(0, Sigma).
def exo_state_lom_step(p, exo_state, shock):
    rho = jnp.array([p["rho_A"], p["rho_R"], p["rho_p"]])
    return rho * exo_state + shock


# Log-form bond and capital Euler residuals at one state. Each successor exo
# state is z' = rho ⊙ z + node_eps for a Gaussian-quadrature innovation node,
# and the expectation E[.] is the weighted sum Sum_i w_i f(z'_i) over the quad
# nodes (the continuous analogue of a transition-matrix row).
def euler_residuals_continuous(policy, p, state, quad):
    q, lam = policy(state)
    cur = calculate_allocations(p, state, q, lam)
    kp, bp = cur["k_next"], cur["b_next"]
    exo_state = state[2:5]

    def lom(node_eps):
        state_n = jnp.concatenate(
            [jnp.array([kp, bp]), exo_state_lom_step(p, exo_state, node_eps)]
        )
        q_n, lam_n = policy(state_n)
        nxt = calculate_allocations(p, state_n, q_n, lam_n)
        Fk_n = p["gamma"] * nxt["y"] / jnp.maximum(kp, 1e-12)
        adj_n = 0.5 * p["a"] * (nxt["k_next"] - kp) ** 2 / jnp.maximum(kp**2, 1e-12)
        return lam_n, q_n, Fk_n, adj_n

    lam_n, q_n, Fk_n, adj_n = jax.vmap(lom)(quad["nodes"])
    w = quad["weights"]
    lam_safe = jnp.maximum(lam, 1e-12)
    bond = jnp.log(
        jnp.maximum(p["beta"] * cur["R"] * jnp.dot(w, lam_n) / lam_safe, 1e-12)
    )
    E_cap = jnp.dot(w, lam_n * (Fk_n - p["delta"] + adj_n + q_n))
    cap = jnp.log(
        jnp.maximum(p["beta"] * E_cap / (lam_safe * jnp.maximum(q, 1e-6)), 1e-12)
    )
    return bond, cap


# Differentiable rollout: scan over time, vmap over trajectories. The carry is
# the full state (k, b, z_A, z_R, z_p); each step's next_state stacks the
# endogenous transitions (k', b' from calculate_allocations) on the exogenous law
# of motion z' = exo_state_lom_step(z, shock). state0s has shape (n_traj, 5); shocks has
# shape (n_traj, T, 3) and holds the fixed correlated innovations
# (reparameterization trick). Records the visited state before the update and
# returns trajectories (n_traj, T, 5) plus the terminal state (n_traj, 5).
def simulate_continuous(policy, p, state0s, shocks):
    def one_trajectory(state0, shock_path):
        def step(state, shock):
            q, lam = policy(state)
            cur = calculate_allocations(p, state, q, lam)
            next_state = jnp.concatenate(
                [
                    jnp.array([cur["k_next"], cur["b_next"]]),
                    exo_state_lom_step(p, state[2:5], shock),
                ]
            )
            return next_state, state

        state_T, traj = jax.lax.scan(step, state0, shock_path)
        return traj, state_T

    return jax.vmap(one_trajectory)(state0s, shocks)


# Tensor-product Gauss-Hermite cubature over u ~ N(0, I_3): a 1-D rule rescaled
# to N(0,1) (nodes * sqrt(2), weights / sqrt(pi)) taken as a Cartesian product to
# num_quad_nodes**3 nodes with product weights (positive, per-axis exact to
# degree 2*num_quad_nodes-1).
def gausshermite_standard_normal(num_quad_nodes):
    n1, w1 = np.polynomial.hermite.hermgauss(num_quad_nodes)
    n1 = n1 * np.sqrt(2.0)
    w1 = w1 / np.sqrt(np.pi)
    nA, nR, nP = np.meshgrid(n1, n1, n1, indexing="ij")
    u = np.stack([nA.ravel(), nR.ravel(), nP.ravel()], axis=1)
    wA, wR, wP = np.meshgrid(w1, w1, w1, indexing="ij")
    return u, (wA * wR * wP).ravel()


# Degree-5 fully-symmetric Stroud E_3^{r^2} cubature over u ~ N(0, I_3): center +
# 2d axis points (+-r e_j) + 2d(d-1) edge points (+-r e_j +- r e_k), r = sqrt(3),
# = 2*d**2 + 1 = 19 nodes for the d = 3 shocks (fixed -- no node-count knob). All
# weights positive (center 1/3, axis 1/18, edge 1/36; they sum to 1, so Sum|w| =
# 1 and the rule is well-conditioned), and it is exact for every polynomial of
# total degree <= 5 against N(0, I_3) -- ample for the O(1e-2) shocks here.
def stroud5_standard_normal():
    r = np.sqrt(3.0)
    u = [np.zeros(3)]
    w = [1.0 / 3.0]
    for j in range(3):
        for s in (r, -r):
            e = np.zeros(3)
            e[j] = s
            u.append(e)
            w.append(1.0 / 18.0)
    for j in range(3):
        for k in range(j + 1, 3):
            for sj in (r, -r):
                for sk in (r, -r):
                    e = np.zeros(3)
                    e[j], e[k] = sj, sk
                    u.append(e)
                    w.append(1.0 / 36.0)
    return np.array(u), np.array(w)


# Cubature over the AR(1) innovations eps ~ N(0, Sigma): build a standard-normal
# rule on u (Gauss-Hermite tensor product or the 19-node Stroud rule), then
# correlate by eps = L @ u (L = cholesky(Sigma)). Returns the innovation nodes
# (Nq, 3) and weights (Nq,) as jax arrays, so a successor exo state is just
# rho ⊙ z + nodes[i] weighted by weights[i].
def build_quadrature(p, num_quad_nodes, rule="gausshermite"):
    if rule == "stroud":
        u_nodes, weights = stroud5_standard_normal()
    elif rule == "gausshermite":
        u_nodes, weights = gausshermite_standard_normal(num_quad_nodes)
    else:
        raise ValueError(f"unknown quadrature_rule {rule!r}")
    L = shock_cholesky(p)
    eps_nodes = u_nodes @ L.T  # row i = L @ u_nodes[i]; eps ~ N(0, Sigma)
    return {"nodes": jnp.asarray(eps_nodes), "weights": jnp.asarray(weights)}


# Policy network state (k, b, z_A, z_R, z_p) -> (q, lambda). Inputs are rescaled
# by initial-condition scales (k_scale, b_center, b_scale) and the exo sub-state
# by exo_scale (the inverse AR(1) ergodic sd, ~unit variance); see __call__. q is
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
        # Rescale raw inputs to ~unit magnitude for conditioning (k, b, z span
        # very different scales). The bond input is tanh-squashed to ~2x its scale
        # so an early-training rollout that pushes b far off the manifold can't
        # blow up the network (the budget dynamics still use the raw b); tanh
        # already recenters about b_center, so no separate centering is needed.
        k, b = state[0], state[1]
        exo_state = state[2:5]
        k_in = (k - self.k_scale) / self.k_scale
        b_in = 2.0 * jnp.tanh((b - self.b_center) / (2.0 * self.b_scale))
        x = jnp.concatenate(
            [
                jnp.atleast_1d(k_in),
                jnp.atleast_1d(b_in),
                exo_state * jnp.asarray(self.exo_scale),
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
    num_train_tvc_trajectories: int = 16  # auxiliary rollouts carrying the TVC rows
    num_val_trajectories: int = 4  # Euler validation rollouts (0 = no val/early stop)
    num_val_tvc_trajectories: int = 8  # transversality rollouts, horizon train_tvc_T
    test_T: int = 50
    num_test_trajectories: int = 50
    # Random initial conditions: this fraction of train trajectories start
    # from jittered (k_0, b_0) rather than the exact solve IC, widening state
    # coverage beyond what shock resampling can reach from one point. The exo
    # initial condition is never jittered (its scale differs from k, b).
    ic_jitter_frac: float = 0.5
    ic_jitter_k_rel: float = 0.025
    ic_jitter_b_scaled: float = 0.0067  # in units of b_scale


@dataclass
class OptimizerSettings:
    # Epoch cap: with validation on (the default) the loop early-stops sooner
    # (~3 epochs) and this just bounds the worst case -- set a bit above the
    # slowest converging seed (~6) so a slow seed still early-stops cleanly rather
    # than being capped short and missing acceptance. With num_val_trajectories = 0
    # it is the exact fixed budget. Raise it when tightening the early-stop bars.
    max_epochs: int = 7
    max_train_time: float = 300.0
    # One epoch = one data lifetime: 32 LM steps on a fixed batch, with all
    # administrative checks at the epoch boundary.
    train_steps_per_epoch: int = 16
    # Joint early stop: both the validation Euler MSE and the validation
    # transversality residual must clear their thresholds (Euler residuals
    # alone cannot rule out an unanchored saddle path). val_loss_threshold is
    # sized to the float32 default: the Euler MSE descends ~1e-7 -> ~5e-9 in two
    # epochs and then bounces in a ~2-5e-9 float32 floor, so 2e-8 is crossed
    # during genuine descent (not by noise dipping under it). The float64 path
    # reaches ~1e-9, so tighten this to ~1e-9 with --opt_set.val_loss_threshold
    # when running --use_float64=true. val_tvc reaches ~3e-8 in float32, far below
    # 1e-6, so that bar is unchanged.
    val_loss_threshold: float = 2e-8
    val_tvc_threshold: float = 1e-6
    num_attempts: int = 3
    tvc_penalty: float = 2.0  # weight on both discounted TVC rows
    init_damping: float = 5.0e-5
    # End-of-attempt acceptance thresholds on fresh test data (retry with a
    # reseeded model on failure); distinct from the loop-control thresholds above.
    # Sized to the float32 default: a converged float32 run reaches
    # test_euler_mean_abs ~3e-5 and transversality_residual ~4e-8, so 2e-4 / 1e-6
    # leave margin (early-stop reliably implies acceptance) without sitting on the
    # float32 floor.
    test_euler_mean_abs_threshold: float = 2e-4
    transversality_residual_threshold: float = 1e-6


def mv_red_2020_rbc_continuous(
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
    # Continuous AR(1) shock process for (A, R, p) in log-deviations:
    # z' = rho ⊙ z + eps, eps ~ N(0, Sigma), Sigma = D R D. Defaults from
    # model.py SOEParams (Mendoza AER 2010).
    rho_A: float = 0.572,
    rho_R: float = 0.537,
    rho_p: float = 0.737,
    sigma_A: float = 0.0134,
    sigma_R: float = 0.0194,
    sigma_p: float = 0.0345,
    corr_AR: float = -0.67,
    corr_Ap: float = 0.0,
    corr_Rp: float = 0.0,
    # Initial continuous exo state (log-deviations), parallel to k_0 / b_0; the
    # ergodic mean / anchor is the zero vector.
    exo_A_0: float = 0.0,
    exo_R_0: float = 0.0,
    exo_p_0: float = 0.0,
    # Cubature for the Euler-equation expectation over the AR(1) innovations.
    # "stroud" (default): the degree-5 Stroud rule, a fixed 19 positive-weight
    # nodes (num_quad_nodes ignored) -- exact to total degree 5, ample for these
    # O(1e-2) shocks, and ~2.2x faster than the 125-node tensor grid at identical
    # accuracy/robustness. "gausshermite": tensor-product Gauss-Hermite,
    # num_quad_nodes per shock -> num_quad_nodes**3 nodes (5 -> 125; 7 -> 343).
    quadrature_rule: str = "stroud",
    num_quad_nodes: int = 5,
    # If True, drop all uncertainty: the quadrature collapses to a single zero
    # node (weight 1) and the simulator innovations are 0, i.e. the
    # perfect-foresight limit z' = rho * z.
    deterministic: bool = False,
    # Input/residual scales -- DEFAULT to known initial-condition quantities, not
    # the (unknown) steady state, so the solve uses no stationarity knowledge:
    #   k_scale  -> k_0          (capital level at the IC; pass k_ss if theory
    #                             gives it, e.g. ~770 here, to test)
    #   b_center -> b_0          (bonds start at the IC, usually 0)
    #   b_scale  -> y_0          (output at the IC: bonds are net foreign assets
    #                             in goods units, so measure them in initial
    #                             output -- an income scale, not the SS bond level)
    # All None -> resolved from the IC below; pass a value to override.
    k_scale: float | None = None,
    b_center: float | None = None,
    b_scale: float | None = None,
    lambda_scale: float = 1.9e-5,
    mlp_width: int = 16,
    mlp_depth: int = 4,
    use_float64: bool = False,  # flip jax x64 at entry; one setting per process
    # GPU only: force real float32 matmuls. NVIDIA defaults float32 matmuls to
    # TF32 (~1e-3 relative), which floors the residuals so the gram-LM cannot
    # reduce SSQ and the damping explodes. No-op on CPU (already real float32),
    # so it is left off by default and switched on for the GPU sweep.
    matmul_highest: bool = False,
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = OptimizerSettings(),
    verbose: bool = True,
    # If True, record every LM step's training rollout into a DataFrame (returned
    # in extras["trajectories"]) -- slow; leave False for HPO/timing.
    record_trajectories: bool = False,
):
    # wandb-free and wandb_sweep_wrapper.py-compatible: takes a seed argument
    # and returns (results, extras) with scalar metrics first. float32 is the
    # default: the gram-LM still drives the log-form residuals to the float32
    # floor (~1e-8 val MSE) in a couple of epochs, ~5x faster than float64. The
    # acceptance/early-stop thresholds below are sized to that floor.
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")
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
        "rho_A": rho_A,
        "rho_R": rho_R,
        "rho_p": rho_p,
        "sigma_A": sigma_A,
        "sigma_R": sigma_R,
        "sigma_p": sigma_p,
        "corr_AR": corr_AR,
        "corr_Ap": corr_Ap,
        "corr_Rp": corr_Rp,
    }
    # The quadrature over the Gaussian innovations, the initial continuous exo
    # state, and the innovation cholesky (used to correlate the simulator's
    # shock draws so they match the quadrature nodes).
    if deterministic:
        p["quad"] = {"nodes": jnp.zeros((1, 3)), "weights": jnp.ones(1)}
    else:
        p["quad"] = build_quadrature(p, num_quad_nodes, quadrature_rule)
    p["exo_0"] = jnp.array([exo_A_0, exo_R_0, exo_p_0])
    L_shock = shock_cholesky(p)
    # Resolve the input/residual scales from the initial condition (no steady
    # state): k by k_0, b centered at b_0 and scaled by y_0 = output at the IC
    # (static block at (k_0, exo_0); independent of b). Override any by passing it.
    y_0 = float(static_block(p, jnp.array([k_0, b_0, exo_A_0, exo_R_0, exo_p_0]))["y"])
    k_scale = k_0 if k_scale is None else k_scale
    b_center = b_0 if b_center is None else b_center
    b_scale = y_0 if b_scale is None else b_scale
    # Network input scale for the exo sub-state: inverse AR(1) ergodic sd so the
    # exo inputs are ~unit variance over the visited (ergodic) z distribution.
    rho_vec = np.array([rho_A, rho_R, rho_p])
    sigma_vec = np.array([sigma_A, sigma_R, sigma_p])
    exo_scale = np.sqrt(1.0 - rho_vec**2) / sigma_vec

    rng = np.random.default_rng(seed)
    n_train = data_set.num_train_trajectories

    # Fixed correlated innovations eps ~ N(0, Sigma) held as data during a
    # training block (gradients flow only through the continuous states),
    # redrawn between blocks. The same correlation L the quadrature nodes use.
    def draw_shocks(n_traj, T):
        if deterministic:
            return jnp.zeros((n_traj, T, 3))
        u = rng.standard_normal((n_traj, T, 3))
        return jnp.asarray(u @ L_shock.T)

    # Initial states stacked as [k_0, b_0, exo_0] (exo never jittered).
    def fixed_state0s(n):
        return jnp.concatenate(
            [
                jnp.full((n, 1), k_0),
                jnp.full((n, 1), b_0),
                jnp.broadcast_to(p["exo_0"], (n, 3)),
            ],
            axis=1,
        )

    def draw_train_batch():
        shocks = draw_shocks(n_train, data_set.train_T)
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
        state0s = jnp.concatenate(
            [
                jnp.asarray(k0s)[:, None],
                jnp.asarray(b0s)[:, None],
                jnp.broadcast_to(p["exo_0"], (n_train, 3)),
            ],
            axis=1,
        )
        tvc_shocks = draw_shocks(
            data_set.num_train_tvc_trajectories, data_set.train_tvc_T
        )
        return (shocks, state0s, tvc_shocks)

    # Euler rows at the states of the policy's own rollout (/sqrt(n)), plus
    # both discounted transversality rows on the auxiliary rollouts: bond
    # b_T / (R_bar^T b_scale) and capital beta^T lambda_T k'_T /
    # (lambda_scale k_scale), each weighted by sqrt(tvc_penalty).
    def residual_fn(m, batch):
        shocks, state0s, tvc_shocks = batch
        traj, _ = simulate_continuous(m, p, state0s, shocks)
        flat = traj.reshape(-1, 5)
        bond, cap = jax.vmap(
            lambda st: euler_residuals_continuous(m, p, st, p["quad"])
        )(flat)
        resid = jnp.concatenate([bond, cap]) / jnp.sqrt(1.0 * (bond.size + cap.size))
        T = tvc_shocks.shape[1]
        n_tvc = tvc_shocks.shape[0]
        _, final = simulate_continuous(m, p, fixed_state0s(n_tvc), tvc_shocks)
        b_row = final[:, 1] / (p["R_bar"] ** T * b_scale)
        q_T, lam_T = jax.vmap(m)(final)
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
    def euler_metrics(m, shocks):
        n = shocks.shape[0]
        traj, _ = simulate_continuous(m, p, fixed_state0s(n), shocks)
        flat = traj.reshape(-1, 5)
        bond, cap = jax.vmap(
            lambda st: euler_residuals_continuous(m, p, st, p["quad"])
        )(flat)
        resid = jnp.concatenate([bond, cap])
        return {
            "euler_mse": jnp.mean(resid**2),
            "euler_mean_abs": jnp.mean(jnp.abs(resid)),
        }

    # Discounted terminal-bond transversality residual on rollouts from the
    # exact IC: mean |b_T| / (R_bar^T b_scale).
    @jax.jit
    def tvc_residual(m, tvc_shocks):
        n, T = tvc_shocks.shape[0], tvc_shocks.shape[1]
        _, final = simulate_continuous(m, p, fixed_state0s(n), tvc_shocks)
        return jnp.mean(jnp.abs(final[:, 1])) / (p["R_bar"] ** T * b_scale)

    # Optional recorder: simulate the current policy on a batch's shocks and
    # collect the visited states plus the recovered allocation, one frame per
    # LM step, assembled into a DataFrame for plotting.
    @jax.jit
    def record_arrays(m, shocks, state0s):
        traj, _ = simulate_continuous(m, p, state0s, shocks)

        def cell(state):
            q, lam = m(state)
            alloc = calculate_allocations(p, state, q, lam)
            return q, lam, alloc["c"], alloc["k_next"], alloc["b_next"]

        q, lam, c, k_next, b_next = jax.vmap(jax.vmap(cell))(traj)
        return {
            "k": traj[..., 0],
            "b": traj[..., 1],
            "z_A": traj[..., 2],
            "z_R": traj[..., 3],
            "z_p": traj[..., 4],
            "q": q,
            "lam": lam,
            "c": c,
            "k_next": k_next,
            "b_next": b_next,
        }

    frames = []  # one DataFrame per recorded frame, concatenated at the end

    def record_frame(attempt, epoch, step, graphdef, state, batch):
        m_r, _ = nnx.merge(graphdef, state)
        shocks, state0s, _ = batch
        arrays = jax.device_get(record_arrays(m_r, shocks, state0s))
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
                    model, draw_shocks(data_set.num_val_trajectories, data_set.train_T)
                )
            )
            warmup.append(
                tvc_residual(
                    model,
                    draw_shocks(
                        data_set.num_val_tvc_trajectories, data_set.train_tvc_T
                    ),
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
                val_shocks = draw_shocks(
                    data_set.num_val_trajectories, data_set.train_T
                )
                val_tvc_shocks = draw_shocks(
                    data_set.num_val_tvc_trajectories, data_set.train_tvc_T
                )
                val_metrics = jax.tree.map(float, euler_metrics(model, val_shocks))
                val_tvc = float(tvc_residual(model, val_tvc_shocks))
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
            # Divergence guard: a float32 rollout can overflow to nan/inf (and the
            # damping then explodes); bail the attempt so the retry restarts fresh.
            diverged = not np.isfinite(train_loss)
            if validate:
                diverged = diverged or not (
                    np.isfinite(val_metrics["euler_mse"]) and np.isfinite(val_tvc)
                )
            if diverged:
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
        test_metrics = jax.tree.map(
            float,
            euler_metrics(
                model, draw_shocks(data_set.num_test_trajectories, data_set.test_T)
            ),
        )
        transversality_residual = float(
            tvc_residual(
                model,
                draw_shocks(data_set.num_val_tvc_trajectories, data_set.train_tvc_T),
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
        "total_train_time_success": (total_train_time if success else float("nan")),
        "compile_time": compile_time,
        "total_params": int(ravel_pytree(nnx.state(model, nnx.Param))[0].size),
        "solution_accepted": bool(accepted),
    }

    # The per-frame DataFrames were built in record_frame; concatenate them.
    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    return results, {"model": model, "trajectories": df_trajectories}


if __name__ == "__main__":
    # `uv run mv_red_2020_rbc_continuous.py` runs the continuous (AR(1) +
    # quadrature) default solve.
    jsonargparse.CLI(mv_red_2020_rbc_continuous)
