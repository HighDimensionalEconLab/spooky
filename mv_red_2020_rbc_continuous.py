from __future__ import annotations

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

from utilities import ACTIVATIONS, OptimizerSettings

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
# gram-form Levenberg-Marquardt update; one epoch is one data lifetime (fixed
# exogenous trajectories, resampled at the epoch boundary).


def shock_cholesky(sigma_A, sigma_R, sigma_p, corr_AR, corr_Ap, corr_Rp):
    # Cholesky of the innovation covariance Sigma = D R D, shared by the quadrature nodes
    # and the simulator's correlated shock draws.
    D = np.diag(np.array([sigma_A, sigma_R, sigma_p]))
    corr = np.array(
        [
            [1.0, corr_AR, corr_Ap],
            [corr_AR, 1.0, corr_Rp],
            [corr_Ap, corr_Rp, 1.0],
        ]
    )
    return np.linalg.cholesky(D @ corr @ D)


def repeat_initial(x, n: int, *, dtype=None):
    x = jnp.asarray(x, dtype=dtype)
    return jnp.broadcast_to(x, (n, *x.shape))


def tree_to_scalars(tree):
    return jax.tree.map(lambda x: x.item(), tree)


@struct.dataclass
class StructuralParameters:
    # Structural scalars plus the continuous AR(1) shock process; rho is the persistence
    # vector, exo_0 the initial exo state (zero = ergodic mean), quad_nodes/quad_weights the
    # cubature over the innovations eps ~ N(0, Sigma) for the Euler expectation.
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
    rho: jax.Array
    exo_0: jax.Array
    quad_nodes: jax.Array
    quad_weights: jax.Array

    # Build by casting every field to `dtype`.
    @classmethod
    def create(cls, dtype, **kwargs):
        return cls(**{k: jnp.asarray(v, dtype=dtype) for k, v in kwargs.items()})


# Quantities consumed downstream of one allocation: x_next = [k', b'], consumption c,
# output y, and the gross world rate R at the state (q/lambda come from the policy).
@struct.dataclass
class Allocation:
    x_next: jax.Array
    c: jax.Array
    y: jax.Array
    R: jax.Array


# Allocation implied by the policy at one state (k, b, z = state[2:5]). The intratemporal
# block (imported input v, labor L, output y) feeds the closed-form k', c, b' -- never a residual.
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


# Realized exogenous AR(1) trajectory: scan z' = rho⊙z + eps forward from exo_0 with
# pre-drawn correlated innovations (fixed as data for the epoch). Returns (n_traj, T+1, n_exo).
def simulate_exo(exo_0, rho, chol, T, rngs):
    eps = rngs.normal((T,) + exo_0.shape) @ chol.T

    def step(z, eps_t):
        z_next = rho * z + eps_t  # z' = rho⊙z + eps
        return z_next, z_next

    _, rest = jax.lax.scan(step, exo_0, eps)
    return jnp.concatenate([exo_0[None], rest], axis=0).swapaxes(0, 1)


# Log-form bond and capital Euler residuals at one state; the expectation over z' is the
# weighted sum Sum_i w_i f(z'_i) over the quadrature nodes z'_i = rho⊙z + node_eps.
def euler_residuals(state, policy, p):
    policy_t = policy(state)
    q, lam = policy_t[0], policy_t[1]
    cur = calculate_allocations(state, policy_t, p)
    kp = cur.x_next[0]
    exo_state = state[2:5]

    def lom(node_eps):
        state_n = jnp.concatenate([cur.x_next, p.rho * exo_state + node_eps])
        policy_tp1 = policy(state_n)
        q_n, lam_n = policy_tp1[0], policy_tp1[1]
        nxt = calculate_allocations(state_n, policy_tp1, p)
        Fk_n = p.gamma * nxt.y / jnp.maximum(kp, 1e-12)
        adj_n = 0.5 * p.a * (nxt.x_next[0] - kp) ** 2 / jnp.maximum(kp**2, 1e-12)
        return lam_n, q_n, Fk_n, adj_n

    lam_n, q_n, Fk_n, adj_n = jax.vmap(lom)(p.quad_nodes)
    w = p.quad_weights
    lam_safe = jnp.maximum(lam, 1e-12)
    bond = jnp.log(jnp.maximum(p.beta * cur.R * jnp.dot(w, lam_n) / lam_safe, 1e-12))
    E_cap = jnp.dot(w, lam_n * (Fk_n - p.delta + adj_n + q_n))
    cap = jnp.log(
        jnp.maximum(p.beta * E_cap / (lam_safe * jnp.maximum(q, 1e-6)), 1e-12)
    )
    return bond, cap


# Differentiable rollout: scan over time, vmap over trajectories. Each step pairs the
# endogenous transition [k', b'] with the precomputed next-period exo state. Returns the
# visited trajectories (n_traj, T, 5) and the terminal state (n_traj, 5).
def simulate(state0s, exo_next, policy, p):
    def one_trajectory(state0, exo_next_path):
        def step(state, exo_n):
            policy_t = policy(state)
            cur = calculate_allocations(state, policy_t, p)
            return jnp.concatenate([cur.x_next, exo_n]), state

        state_T, traj = jax.lax.scan(step, state0, exo_next_path)
        return traj, state_T

    return jax.vmap(one_trajectory)(state0s, exo_next)


# Roll out `policy` along the exo path and return one labeled DataFrame (visited k/b, shocks z,
# policy, allocation, Euler residuals) -- the always-on summary used by the figure scripts.
def summary_rollout(label, state_0, exo, policy, p):
    traj, _ = simulate(state_0, exo[:, 1:], policy, p)
    policy_out = jax.vmap(jax.vmap(policy))(traj)
    alloc = jax.vmap(
        jax.vmap(calculate_allocations, in_axes=(0, 0, None)), in_axes=(0, 0, None)
    )(traj, policy_out, p)
    bond_res, cap_res = jax.vmap(
        jax.vmap(euler_residuals, in_axes=(0, None, None)),
        in_axes=(0, None, None),
    )(traj, policy, p)
    arrays = jax.device_get(
        {
            "k": traj[..., 0],
            "b": traj[..., 1],
            "z_A": traj[..., 2],
            "z_R": traj[..., 3],
            "z_p": traj[..., 4],
            "q": policy_out[..., 0],
            "lam": policy_out[..., 1],
            "c": alloc.c,
            "mpk": p.gamma * alloc.y / traj[..., 0],
            "k_next": alloc.x_next[..., 0],
            "b_next": alloc.x_next[..., 1],
            "euler_bond": bond_res,
            "euler_cap": cap_res,
        }
    )
    n_traj, T = arrays["k"].shape
    return pd.DataFrame(
        {
            "label": label,
            "trajectory": np.repeat(np.arange(n_traj), T),
            "t": np.tile(np.arange(T), n_traj),
            **{name: arr.reshape(-1) for name, arr in arrays.items()},
        }
    )


# Flat Euler residual vector over the policy's own rollout: roll out from state_0, then
# evaluate the bond and capital Euler residuals at every visited state, concatenated [bond, cap].
def euler_residuals_on_rollout(state_0, exo, policy, p):
    traj, _ = simulate(state_0, exo[:, 1:], policy, p)
    flat = traj.reshape(-1, 5)
    bond, cap = jax.vmap(euler_residuals, in_axes=(0, None, None))(flat, policy, p)
    return jnp.concatenate([bond, cap])


# Discounted transversality training rows from the terminal states only (n_tvc, 5): the bond row
# b_T / (R_bar^T b_scale) normalizes the unit-root net-foreign-asset instability (beta R_bar = 1),
# the capital row beta^T lambda_T k'_T / (lambda_scale k_scale) the discounted capital value. These
# are normalization heuristics (each tames a different instability), not the exact multiplier TVC;
# the interface is end-points only so an exact form could be swapped in without touching callers.
def tvc_train_residuals(T, final, policy, p, b_scale, k_scale):
    b_row = final[:, 1] / (p.R_bar**T * b_scale)
    policy_T = jax.vmap(policy)(final)
    kps = jax.vmap(calculate_allocations, in_axes=(0, 0, None))(
        final, policy_T, p
    ).x_next[:, 0]
    k_row = p.beta**T * policy_T[:, 1] * kps / (policy.lambda_scale * k_scale)
    return b_row, k_row


# Exact discounted transversality residuals in logs from the terminal states only (n_tvc, 5), pure
# multiplier form with no input-normalization scales: the bond TVC beta^T lambda_T |b_{T+1}| -> 0 and
# the capital TVC beta^T lambda_T q_T |k_{T+1}| -> 0 select the saddle path. Kept in logs (each log
# arg floored) so beta^T is never formed and the accept/reject test log_bond < threshold is stable.
def log_tvc_residuals(T, final, policy, p):
    policy_T = jax.vmap(policy)(final)
    q_T, lam_T = policy_T[:, 0], policy_T[:, 1]
    x_next = jax.vmap(calculate_allocations, in_axes=(0, 0, None))(
        final, policy_T, p
    ).x_next
    log_discount = T * jnp.log(p.beta) + jnp.log(jnp.maximum(lam_T, 1e-30))
    log_bond = log_discount + jnp.log(jnp.maximum(jnp.abs(x_next[:, 1]), 1e-30))
    log_cap = (
        log_discount
        + jnp.log(jnp.maximum(q_T, 1e-6))
        + jnp.log(jnp.maximum(jnp.abs(x_next[:, 0]), 1e-30))
    )
    return log_bond, log_cap


# Tensor-product Gauss-Hermite cubature over u ~ N(0, I_3): a 1-D rule rescaled to N(0,1)
# (nodes * sqrt(2), weights / sqrt(pi)) as a Cartesian product to num_quad_nodes**3 nodes.
def gausshermite_standard_normal(num_quad_nodes):
    n1, w1 = np.polynomial.hermite.hermgauss(num_quad_nodes)
    n1 = n1 * np.sqrt(2.0)
    w1 = w1 / np.sqrt(np.pi)
    nA, nR, nP = np.meshgrid(n1, n1, n1, indexing="ij")
    u = np.stack([nA.ravel(), nR.ravel(), nP.ravel()], axis=1)
    wA, wR, wP = np.meshgrid(w1, w1, w1, indexing="ij")
    return u, (wA * wR * wP).ravel()


# Degree-5 fully-symmetric Stroud E_3^{r^2} cubature over u ~ N(0, I_3): 2*d**2 + 1 = 19 nodes
# for d = 3 (center + axis +-r e_j + edge +-r e_j +-r e_k, r = sqrt(3)); all weights positive.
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


# Cubature over the AR(1) innovations eps ~ N(0, Sigma): build a standard-normal rule on u
# (Gauss-Hermite or Stroud), then correlate by eps = L @ u. Returns the nodes (Nq, 3) and weights.
def build_quadrature(num_quad_nodes, rule, chol):
    if rule == "stroud":
        u_nodes, weights = stroud5_standard_normal()
    elif rule == "gausshermite":
        u_nodes, weights = gausshermite_standard_normal(num_quad_nodes)
    else:
        raise ValueError(f"unknown quadrature_rule {rule!r}")
    eps_nodes = u_nodes @ chol.T  # row i = chol @ u_nodes[i]; eps ~ N(0, Sigma)
    return jnp.asarray(eps_nodes), jnp.asarray(weights)


@dataclass
class DataSettings:
    train_T: int = 40
    train_tvc_T: int = 200  # auxiliary TVC horizon; too long is float32-unstable
    num_train_trajectories: int = 8
    num_train_tvc_trajectories: int = 8  # auxiliary rollouts carrying the TVC rows
    num_val_trajectories: int = 4  # Euler validation rollouts (0 = no val/early stop)
    num_val_tvc_trajectories: int = 8
    test_T: int = 50
    num_test_trajectories: int = 50
    tvc_penalty: float = 4.23  # weight on both discounted TVC rows


# Model-specific stopping / acceptance criteria (override via stop_set).
@dataclass(frozen=True)
class StoppingCriteria:
    max_epochs: int = 50
    max_train_time: float = 300.0
    train_steps_per_epoch: int = 16
    num_attempts: int = 3
    # Joint early stop on the validation Euler MSE and the exact bond transversality.
    # val_loss_threshold is sized to the float32 floor; tighten to ~1e-9 with
    # --stop_set.val_loss_threshold under float64.
    val_loss_threshold: float = 2e-8
    # End-of-attempt acceptance threshold on fresh test data (retry with a reseeded net on failure).
    test_euler_mean_abs_threshold: float = 2e-4
    # Raw log-domain bar on the exact discounted bond TVC (max-in-log over trajectories): accept and
    # early-stop both require log_bond < this. Converged solutions sit near -20 (worst ~-17.3),
    # off-saddle iterates near -7, so the bar sits in the gap with O(1) slack (~2.3 above the worst
    # accepted, ~8 below off-saddle). The capital TVC is pinned ~-20 regardless of the solution, so
    # it is reported (log_cap_tvc) but never gated.
    log_bond_tvc_threshold: float = -15.0


# Architecture / scale settings for PolicyMLP (override via hc_set). The runtime-derived
# k_scale / b_center / exo_scale (from the initial condition only) are folded in with replace().
@dataclass(frozen=True)
class PolicyMLPSettings:
    mlp_width: int = 16
    mlp_depth: int = 3
    hidden_activation: str = "silu"
    lambda_scale: float = 1.02e-5
    k_scale: float | None = None  # None -> k_0
    b_center: float | None = None  # None -> b_0
    b_scale: float | None = None  # None -> output y_0 at the IC
    exo_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)  # inverse AR(1) ergodic sd


# Policy network state (k, b, z_A, z_R, z_p) -> [q, lambda]. Inputs are rescaled by
# initial-condition scales (k_scale, b_center, b_scale) and the exo sub-state by exo_scale;
# q is parameterized around 1 and lambda as lambda_scale * exp(raw), so the near-zero head init
# starts flat (q = 1, lambda = lambda_scale).
class PolicyMLP(nnx.Module):
    def __init__(self, settings: PolicyMLPSettings, *, dtype, rngs: nnx.Rngs):
        self.k_scale = settings.k_scale
        self.b_center = settings.b_center
        self.b_scale = settings.b_scale
        self.lambda_scale = settings.lambda_scale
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
            kernel_init=nnx.initializers.normal(1e-3),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, state):
        # Rescale inputs to ~unit magnitude; the bond input is tanh-squashed to ~2x its scale
        # so an off-manifold rollout can't blow up the net (the budget dynamics use the raw b).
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
        q_raw, lam_raw = self.head(h)
        q = jnp.maximum(1.0 + 0.5 * jnp.tanh(q_raw), 1e-6)
        lam = self.lambda_scale * jnp.exp(lam_raw)
        return jnp.array([q, lam])


# Per-epoch stop reason: the joint validation early-stop, else divergence or the max-time cap.
# val_log_bond is the exact bond transversality (max-in-log), compared against the raw log bar.
def stop_reason(val_metrics, val_log_bond, diverged, elapsed, validate, stop_set):
    if (
        validate
        and val_metrics["euler_mse"] < stop_set.val_loss_threshold
        and val_log_bond < stop_set.log_bond_tvc_threshold
    ):
        return "early_stopping_met"
    if diverged:
        return "loss_divergence"
    if elapsed > stop_set.max_train_time:
        return "max_time_reached"
    return None


def mv_red_2020_rbc_continuous(
    k_0: float = 731.0,
    b_0: float = 0.0,
    # Default seed so the float32 default config accepts on the first attempt; other seeds
    # still converge, sometimes via the num_attempts retry.
    seed: int = 6,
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
    # Continuous AR(1) shock process for (A, R, p) in log-deviations: z' = rho⊙z + eps,
    # eps ~ N(0, Sigma = D R D). Defaults from model.py SOEParams (Mendoza AER 2010).
    rho_A: float = 0.572,
    rho_R: float = 0.537,
    rho_p: float = 0.737,
    sigma_A: float = 0.0134,
    sigma_R: float = 0.0194,
    sigma_p: float = 0.0345,
    corr_AR: float = -0.67,
    corr_Ap: float = 0.0,
    corr_Rp: float = 0.0,
    # Initial continuous exo state (log-deviations); the ergodic mean / anchor is the zero vector.
    exo_A_0: float = 0.0,
    exo_R_0: float = 0.0,
    exo_p_0: float = 0.0,
    # Cubature for the Euler expectation. "stroud" (default): the degree-5 19-node rule
    # (num_quad_nodes ignored). "gausshermite": tensor-product, num_quad_nodes**3 nodes.
    quadrature_rule: str = "stroud",
    num_quad_nodes: int = 5,
    use_float64: bool = False,  # flip jax x64 at entry; one setting per process
    # Force real float32 matmuls: NVIDIA defaults float32 to TF32, which floors the residuals so
    # the gram-LM stalls. No-op on CPU, so on by default (defaults are the GPU-float32 HPO winner).
    matmul_highest: bool = True,
    hc_set: PolicyMLPSettings = PolicyMLPSettings(),
    data_set: DataSettings = DataSettings(),
    stop_set: StoppingCriteria = StoppingCriteria(),
    # Shared OptimizerSettings; only the gram-LM subset is read. Defaults are the HPO winner.
    opt_set: OptimizerSettings = OptimizerSettings(
        init_damping=2.2e-6,
        damping_decrease=0.352,
        damping_increase=9.57,
        geodesic_acceptance_ratio=0.897,
    ),
    verbose: bool = True,
    # If True, record every LM step's training rollout into extras["trajectories"] -- slow.
    record_trajectories: bool = False,
    measure_compilation: bool = True,
):
    # float32 is the default: the gram-LM still drives the log-form residuals to the float32
    # floor, several times faster than float64; the acceptance/early-stop thresholds suit that floor.
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")
    # nnx.Linear hardcodes float32 unless given a dtype, so dtype is set on both params and compute.
    dtype = jnp.float64 if use_float64 else jnp.float32
    # Innovation cholesky, shared by the exo simulator and the quadrature nodes.
    L_shock = jnp.asarray(
        shock_cholesky(sigma_A, sigma_R, sigma_p, corr_AR, corr_Ap, corr_Rp)
    )
    quad_nodes, quad_weights = build_quadrature(
        num_quad_nodes, quadrature_rule, L_shock
    )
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
        rho=[rho_A, rho_R, rho_p],
        exo_0=[exo_A_0, exo_R_0, exo_p_0],
        quad_nodes=quad_nodes,
        quad_weights=quad_weights,
    )
    # Fold the runtime input scales into hc_set: k_scale/b_center default to the IC (k_0, b_0),
    # b_scale to output y_0 at the IC, exo_scale to the inverse AR(1) ergodic sd. IC-only, no SS.
    rho_vec = np.array([rho_A, rho_R, rho_p])
    sigma_vec = np.array([sigma_A, sigma_R, sigma_p])
    exo_scale = np.sqrt(1.0 - rho_vec**2) / sigma_vec
    unit = jnp.array([1.0, 0.0])  # q=1; output y is independent of the policy outputs
    y_0 = float(calculate_allocations(jnp.array([k_0, 0.0, 0.0, 0.0, 0.0]), unit, p).y)
    k_scale = k_0 if hc_set.k_scale is None else hc_set.k_scale
    b_center = b_0 if hc_set.b_center is None else hc_set.b_center
    b_scale = y_0 if hc_set.b_scale is None else hc_set.b_scale
    hc_set = replace(
        hc_set,
        k_scale=k_scale,
        b_center=b_center,
        b_scale=b_scale,
        exo_scale=tuple(float(s) for s in exo_scale),
    )
    # Deterministic steady-state capital (q=1, shocks at anchors; y is an exact power law in k).
    y1 = float(calculate_allocations(jnp.array([600.0, 0.0, 0.0, 0.0, 0.0]), unit, p).y)
    y2 = float(calculate_allocations(jnp.array([900.0, 0.0, 0.0, 0.0, 0.0]), unit, p).y)
    k_elasticity = np.log(y2 / y1) / np.log(900.0 / 600.0)
    k_ss = float(
        ((1.0 / beta - 1.0 + delta) / (gamma * (y1 / 600.0**k_elasticity)))
        ** (1.0 / (k_elasticity - 1.0))
    )
    # SS marginal product of capital: the capital Euler at q=1 gives MPK = 1/beta - 1 + delta.
    mpk_ss = float(1.0 / beta - 1.0 + delta)
    rngs = nnx.Rngs(seed)

    # Initial conditions as fixed arrays (the visited initial state depends only on the IC and the
    # fixed exo_0), built once and repeated per group; the exo samplers need the per-group start.
    x_0 = jnp.array([k_0, b_0])
    state_0_one = jnp.concatenate([x_0, p.exo_0])
    state_0_train = repeat_initial(state_0_one, data_set.num_train_trajectories)
    state_0_train_tvc = repeat_initial(state_0_one, data_set.num_train_tvc_trajectories)
    state_0_val = repeat_initial(state_0_one, data_set.num_val_trajectories)
    state_0_val_tvc = repeat_initial(state_0_one, data_set.num_val_tvc_trajectories)
    state_0_test = repeat_initial(state_0_one, data_set.num_test_trajectories)
    exo_0_train = repeat_initial(p.exo_0, data_set.num_train_trajectories)
    exo_0_train_tvc = repeat_initial(p.exo_0, data_set.num_train_tvc_trajectories)
    exo_0_val = repeat_initial(p.exo_0, data_set.num_val_trajectories)
    exo_0_val_tvc = repeat_initial(p.exo_0, data_set.num_val_tvc_trajectories)
    exo_0_test = repeat_initial(p.exo_0, data_set.num_test_trajectories)

    # Fixed policy architecture as a graphdef; the trained weights theta live in the Param pytree.
    graphdef, _ = nnx.split(PolicyMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0)), nnx.Param)

    # Euler rows on the policy's own rollout (/sqrt(n)), plus the two discounted transversality
    # rows on the auxiliary rollouts (bond and capital), each weighted by sqrt(tvc_penalty).
    def residual_fn(theta, batch):
        policy = nnx.merge(graphdef, theta)
        exo, exo_tvc = batch
        euler = euler_residuals_on_rollout(state_0_train, exo, policy, p)
        resid = euler / jnp.sqrt(euler.size)
        # num_train_tvc_trajectories=0 drops the TVC rows (Euler-only). The bond TVC pins the
        # otherwise-free net-foreign-asset level (beta*R_bar=1 makes bonds a unit root), so
        # Euler-only is not expected to select the saddle path here.
        if data_set.num_train_tvc_trajectories == 0:
            return resid
        # Discounted transversality rows on the terminal states only (end-points, not the full
        # trajectory), each weighted by sqrt(tvc_penalty); simulate(...) discards traj here.
        T = exo_tvc.shape[1] - 1
        _, final = simulate(state_0_train_tvc, exo_tvc[:, 1:], policy, p)
        b_row, k_row = tvc_train_residuals(T, final, policy, p, hc_set.b_scale, k_scale)
        w = jnp.sqrt(data_set.tvc_penalty)
        return jnp.concatenate([resid, w * b_row, w * k_row])

    # Gram-form Levenberg-Marquardt: more parameters than rows, so the damped step factors the
    # small n x n dual system; a step is accepted iff the SSQ decreases. One architecture across
    # attempts, so train_step compiles once.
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

    # Euler MSE / mean-abs over the policy's own rollout (device dict; tree_to_scalars at callsites).
    @jax.jit
    def euler_metrics(state_0, exo, policy, p):
        r = euler_residuals_on_rollout(state_0, exo, policy, p)
        return {"euler_mse": jnp.mean(r**2), "euler_mean_abs": jnp.mean(jnp.abs(r))}

    # Exact discounted bond/capital transversality, aggregated max-in-log over the trajectories
    # (device scalars; float() at callsites). End-points only, no input-normalization scales.
    @jax.jit
    def exact_log_tvc(state_0, exo, policy, p):
        T = exo.shape[1] - 1
        _, final = simulate(state_0, exo[:, 1:], policy, p)
        log_bond, log_cap = log_tvc_residuals(T, final, policy, p)
        return jnp.max(log_bond), jnp.max(log_cap)

    # Optional per-step recorder for the training video: one DataFrame frame per LM step.
    frames = []

    def record_frame(attempt, epoch, step, theta, exo):
        policy = nnx.merge(graphdef, theta)
        traj, _ = simulate(state_0_train, exo[:, 1:], policy, p)
        policy_out = jax.vmap(jax.vmap(policy))(traj)
        alloc = jax.vmap(
            jax.vmap(calculate_allocations, in_axes=(0, 0, None)), in_axes=(0, 0, None)
        )(traj, policy_out, p)
        arrays = jax.device_get(
            {
                "k": traj[..., 0],
                "b": traj[..., 1],
                "z_A": traj[..., 2],
                "z_R": traj[..., 3],
                "z_p": traj[..., 4],
                "q": policy_out[..., 0],
                "lam": policy_out[..., 1],
                "c": alloc.c,
                "mpk": p.gamma * alloc.y / traj[..., 0],
                "k_next": alloc.x_next[..., 0],
                "b_next": alloc.x_next[..., 1],
            }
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
                    **{name: arr.reshape(-1) for name, arr in arrays.items()},
                }
            )
        )

    accepted = False
    compile_time = np.nan
    # With num_val_trajectories == 0 the per-epoch validation and early stopping are skipped:
    # each attempt trains the full max_epochs, then runs the same end-of-attempt acceptance/retry.
    validate = data_set.num_val_trajectories > 0
    for attempt in range(1, stop_set.num_attempts + 1):
        policy = PolicyMLP(hc_set, dtype=dtype, rngs=rngs)
        _, theta = nnx.split(policy, nnx.Param)
        lm_state = solver.init(dtype)
        # One training data lifetime: fresh exogenous trajectories for the Euler and TVC
        # rollouts, resampled at each epoch boundary.
        batch = (
            simulate_exo(exo_0_train, p.rho, L_shock, data_set.train_T, rngs),
            simulate_exo(exo_0_train_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs),
        )
        # Summary rollout of the untrained policy on the first train batch (final attempt survives).
        epoch0_df = summary_rollout("epoch0", state_0_train, batch[0], policy, p)

        # Warm up the jitted loop functions so train_time excludes compilation; skipped for
        # ensembles (first real step compiles inline, compile_time NaN).
        if measure_compilation:
            compile_start = time.perf_counter()
            warmup = [train_step(theta, lm_state, batch)]
            if validate:
                warmup_val_exo = simulate_exo(
                    exo_0_val, p.rho, L_shock, data_set.train_T, rngs
                )
                warmup_val_tvc_exo = simulate_exo(
                    exo_0_val_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
                )
                warmup.append(euler_metrics(state_0_val, warmup_val_exo, policy, p))
                warmup.append(
                    exact_log_tvc(state_0_val_tvc, warmup_val_tvc_exo, policy, p)
                )
            jax.block_until_ready(tuple(warmup))
            compile_time = time.perf_counter() - compile_start

        # One epoch = train_steps_per_epoch LM steps on a fixed data lifetime; then, when
        # validating, rebuild the policy and test early stopping, else draw fresh data.
        start_time = time.perf_counter()
        stopping_reason = "max_epochs"
        val_metrics = {"euler_mse": np.nan, "euler_mean_abs": np.nan}
        train_loss = np.nan
        val_log_bond = val_log_cap = np.nan
        epoch = -1
        for epoch in range(stop_set.max_epochs):
            for step in range(stop_set.train_steps_per_epoch):
                if record_trajectories:
                    record_frame(attempt, epoch, step, theta, batch[0])
                theta, lm_state, info = train_step(theta, lm_state, batch)
            train_loss = float(info.loss)
            if not np.isfinite(train_loss):
                # Candidate overflowed to nan; report the kept (prior finite) iterate.
                train_loss = float(info.loss_old)

            if validate:
                policy = nnx.merge(graphdef, theta)
                val_exo = simulate_exo(
                    exo_0_val, p.rho, L_shock, data_set.train_T, rngs
                )
                val_tvc_exo = simulate_exo(
                    exo_0_val_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
                )
                val_metrics = tree_to_scalars(
                    euler_metrics(state_0_val, val_exo, policy, p)
                )
                val_log_bond, val_log_cap = exact_log_tvc(
                    state_0_val_tvc, val_tvc_exo, policy, p
                )
                val_log_bond, val_log_cap = float(val_log_bond), float(val_log_cap)
            if verbose:
                val_str = (
                    f"val={val_metrics['euler_mse']:.3e} "
                    f"log_bond={val_log_bond:.1f} log_cap={val_log_cap:.1f} "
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
                    np.isfinite(val_metrics["euler_mse"]) and np.isfinite(val_log_bond)
                )
            reason = stop_reason(
                val_metrics,
                val_log_bond,
                diverged,
                time.perf_counter() - start_time,
                validate,
                stop_set,
            )
            if reason is not None:
                stopping_reason = reason
                break
            batch = (
                simulate_exo(exo_0_train, p.rho, L_shock, data_set.train_T, rngs),
                simulate_exo(
                    exo_0_train_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
                ),
            )
            # Reset the LM damping between data lifetimes (intentional: growth_recursive
            # instead carries the LM state across epochs).
            lm_state = solver.init(dtype)
        train_time = time.perf_counter() - start_time
        policy = nnx.merge(graphdef, theta)
        final_train_df = summary_rollout(
            "final_train", state_0_train, batch[0], policy, p
        )

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, theta, batch[0])
        test_exo = simulate_exo(exo_0_test, p.rho, L_shock, data_set.test_T, rngs)
        test_df = summary_rollout("test", state_0_test, test_exo, policy, p)
        test_metrics = tree_to_scalars(euler_metrics(state_0_test, test_exo, policy, p))
        # Accept on the exact bond TVC (max-in-log); the capital TVC is reported but never gated.
        attempt_tvc_exo = simulate_exo(
            exo_0_val_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
        )
        attempt_log_bond, attempt_log_cap = exact_log_tvc(
            state_0_val_tvc, attempt_tvc_exo, policy, p
        )
        attempt_log_bond, attempt_log_cap = (
            float(attempt_log_bond),
            float(attempt_log_cap),
        )
        accepted = (
            test_metrics["euler_mean_abs"] < stop_set.test_euler_mean_abs_threshold
            and attempt_log_bond < stop_set.log_bond_tvc_threshold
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
        # Last-epoch validation exact TVCs (max-in-log); val_log_bond gates the early-stop.
        "val_log_bond": val_log_bond,
        "val_log_cap": val_log_cap,
        "test_loss": test_metrics["euler_mse"],
        "test_euler_mean_abs": test_metrics["euler_mean_abs"],
        # Attempt-end exact discounted bond/capital TVCs (max-in-log); log_bond_tvc gates accept.
        "log_bond_tvc": attempt_log_bond,
        "log_cap_tvc": attempt_log_cap,
        "epochs": epoch + 1,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "train_time": train_time,
        # HPO objective: final-attempt training time, reported only when accepted (NaN otherwise)
        # so a multi-seed wrapper drops failed seeds from its median.
        "train_time_success": train_time if accepted else np.nan,
        "compile_time": compile_time,
        "total_params": int(ravel_pytree(nnx.state(policy, nnx.Param))[0].size),
        "solution_accepted": bool(accepted),
    }

    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None
    # Untrained / trained-on-train / trained-on-test summary rollouts of the final attempt.
    df_summary = pd.concat([epoch0_df, final_train_df, test_df], ignore_index=True)

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    return results, {
        "model": policy,
        "trajectories": df_trajectories,
        "summary_trajectories": df_summary,
        "test_df": test_df,
    }


if __name__ == "__main__":
    jsonargparse.CLI(mv_red_2020_rbc_continuous)
