from __future__ import annotations

import functools
import time
from dataclasses import asdict, dataclass, replace

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import pandas as pd
from flax import nnx, struct
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

from utilities import ACTIVATIONS, OptimizerSettings

# Continuous-shock simulation-based NLLS solver for the unconstrained (RBC) Mendoza-Villalvazo
# RED 2020 small open economy. Unlike the paper's 2**3 = 8 discrete exogenous states (TFP A,
# world gross rate R, import price p), this variant uses their native continuous AR(1) processes
# (log-deviations z = (z_A, z_R, z_p)) with Gaussian quadrature for the Euler expectations, so the
# state is (k, b, z_A, z_R, z_p). A policy net maps state -> next period's stocks (k', b'); the
# allocation is closed form -- Tobin-q from k'/k, consumption from the budget at the chosen b',
# lambda from the GHH FOC -- and the log-form bond/capital Euler residuals (quadrature expectation
# over z') on the policy's own simulation are the whole training loss. No transversality residual
# is needed: the near-flat head init is the identity map (k' = k, b' = b), which under
# beta R_bar = 1 is simultaneously the zero-drift (annuity) bond plan and the saddle slope
# db'/db = 1, so the parameterization selects the saddle path by construction; the exact
# discounted transversality conditions are computed post hoc and gate early stopping and
# acceptance. Each training step is a gram-form Levenberg-Marquardt update; one epoch is one data
# lifetime (fixed exogenous trajectories, resampled per epoch).


def repeat_initial(x, n: int, *, dtype=None):
    x = jnp.asarray(x, dtype=dtype)
    return jnp.broadcast_to(x, (n, *x.shape))


def tree_to_scalars(tree):
    return jax.tree.map(lambda x: x.item(), tree)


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


@dataclass
class DataSettings:
    train_T: int = 40
    # auxiliary TVC simulation horizon (post-hoc diagnostics only)
    train_tvc_T: int = 200
    num_train_trajectories: int = 8
    # Euler validation simulations (0 = no val/early stop)
    num_val_trajectories: int = 4
    num_val_tvc_trajectories: int = 8
    test_T: int = 50
    num_test_trajectories: int = 50


# Model-specific stopping / acceptance criteria (override via stop_set).
@dataclass(frozen=True)
class StoppingCriteria:
    max_epochs: int = 50
    max_train_time: float = 300.0
    train_steps_per_epoch: int = 16
    num_attempts: int = 3
    val_euler_mse_threshold: float = 2e-8  # validation Euler MSE bar for early stopping
    # End-of-attempt acceptance bar on the test Euler mean-abs (else retry with a fresh net init).
    test_euler_mean_abs_threshold: float = 2e-4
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
    exo_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)  # inverse AR(1) ergodic sd


# Policy network state (k, b, z_A, z_R, z_p) -> [k', b']. Inputs are rescaled by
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
            kernel_init=nnx.initializers.normal(1e-3),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, state):
        # Rescale inputs to ~unit magnitude; the bond input is tanh-squashed to ~2x its scale
        # so an off-manifold simulation can't blow up the net (the budget dynamics use the raw b).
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


# Allocation implied by the policy at one state (k, b, z = state[2:5]). The intratemporal block
# (imported input v, labor L, output y) is policy-free; the policy's (k', b') then pins q (Tobin
# inverted), investment, c (budget inverted), and lambda (GHH FOC inverted) -- never a residual.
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


# Log-form bond and capital Euler residuals at one state; the expectation over z' is the
# weighted sum Sum_i w_i f(z'_i) over the quadrature nodes z'_i = rho⊙z + node_eps. vmapped
# over a batch of states (axis 0); policy and p are broadcast (in_axes=None).
@functools.partial(jax.vmap, in_axes=(0, None, None))
def euler_residuals(state, policy, p):
    cur = calculate_allocations(state, policy(state), p)
    q, lam = cur.q, cur.lam
    kp = cur.x_next[0]
    exo_state = state[2:5]

    # next-period lambda', q', F_k', and adjustment term at one quadrature innovation
    def lom(node_eps):
        state_n = jnp.concatenate([cur.x_next, p.rho * exo_state + node_eps])
        nxt = calculate_allocations(state_n, policy(state_n), p)
        # marginal product of capital F_k' = gamma y'/k'; adjustment term 0.5 a (k'' - k')^2 / k'^2
        Fk_n = p.gamma * nxt.y / jnp.maximum(kp, 1e-12)
        adj_n = 0.5 * p.a * (nxt.x_next[0] - kp) ** 2 / jnp.maximum(kp**2, 1e-12)
        return nxt.lam, nxt.q, Fk_n, adj_n

    lam_n, q_n, Fk_n, adj_n = jax.vmap(lom)(p.quad_nodes)
    w = p.quad_weights
    lam_safe = jnp.maximum(lam, 1e-12)
    # bond Euler: lambda = beta R E[lambda']
    euler_b = jnp.log(jnp.maximum(p.beta * cur.R * jnp.dot(w, lam_n) / lam_safe, 1e-12))
    # capital Euler: lambda q = beta E[lambda' (F_k' - delta + adj' + q')]
    E_k = jnp.dot(w, lam_n * (Fk_n - p.delta + adj_n + q_n))
    euler_k = jnp.log(
        jnp.maximum(p.beta * E_k / (lam_safe * jnp.maximum(q, 1e-6)), 1e-12)
    )
    return euler_b, euler_k


# Realized exogenous AR(1) trajectory: scan z' = rho⊙z + eps forward from exo_0 with
# pre-drawn correlated innovations (fixed as data for the epoch). Returns (n_traj, T+1, n_exo).
def simulate_exo(exo_0, rho, chol, T, rngs):
    eps = rngs.normal((T,) + exo_0.shape) @ chol.T

    def step(z, eps_t):
        z_next = rho * z + eps_t  # z' = rho⊙z + eps
        return z_next, z_next

    _, rest = jax.lax.scan(step, exo_0, eps)
    return jnp.concatenate([exo_0[None], rest], axis=0).swapaxes(0, 1)


# Differentiable simulation: scan over time, vmapped over trajectories. Each step pairs the
# endogenous transition [k', b'] with the precomputed next-period exo state. Both state0 and
# exo_next are batched on axis 0; policy and p are broadcast (in_axes=None). Returns the
# visited trajectories (n_traj, T, 5) and the terminal state (n_traj, 5).
@functools.partial(jax.vmap, in_axes=(0, 0, None, None))
def simulate(state0, exo_next, policy, p):
    def step(state, exo_n):
        policy_t = policy(state)
        cur = calculate_allocations(state, policy_t, p)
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


# Simulate `policy` along the exo path; one DataFrame of the visited k/b, shocks z, allocation
# (including the derived q/lambda), and per-state bond/capital Euler residuals.
def simulation_df(state0s, exo, policy, p):
    traj, _ = simulate(state0s, exo[:, 1:], policy, p)
    alloc = jax.vmap(
        jax.vmap(calculate_allocations, in_axes=(0, 0, None)),
        in_axes=(0, 0, None),
    )(traj, jax.vmap(jax.vmap(policy))(traj), p)
    n_traj, T = traj.shape[:2]
    euler_b, euler_k = euler_residuals(traj.reshape(-1, 5), policy, p)
    arrays = jax.device_get(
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
        }
    )
    return pd.DataFrame(
        {
            "trajectory": np.repeat(np.arange(n_traj), T),
            "t": np.tile(np.arange(T), n_traj),
            **{name: arr.reshape(-1) for name, arr in arrays.items()},
        }
    )


# Per-epoch stop reason: the validation Euler early-stop, else divergence or the max-time cap.
# The TVC residuals only join the early-stop bar when stop_set.reject_tvc_violations.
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
# states, and the sampled AR(1) exo paths (resampled at each epoch boundary via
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
    traj, _ = simulate(args.state_0, args.exo[:, 1:], policy, p)
    euler_b, euler_k = euler_residuals(traj.reshape(-1, 5), policy, p)
    euler = jnp.concatenate([euler_b, euler_k])
    return euler / jnp.sqrt(euler.size)


def mv2020_rbc_continuous(
    k_0: float = 630.0,
    b_0: float = 0.0,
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
    use_float64: bool = False,  # jax x64 flag (one setting per process)
    matmul_highest: bool = True,  # force real float32 matmuls (no-op on CPU)
    hc_set: PolicyMLPSettings = PolicyMLPSettings(),
    data_set: DataSettings = DataSettings(),
    stop_set: StoppingCriteria = StoppingCriteria(),
    # Shared OptimizerSettings; only the gram-LM subset is read.
    opt_set: OptimizerSettings = OptimizerSettings(
        init_damping=2.2e-6,
        damping_decrease=0.352,
        damping_increase=9.57,
        geodesic_acceptance_ratio=0.897,
    ),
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
    # fixed exo_0), built once and repeated per group; the exo samplers need the per-group start.
    x_0 = jnp.array([k_0, b_0])
    state_0_one = jnp.concatenate([x_0, p.exo_0])
    state_0_train = repeat_initial(state_0_one, data_set.num_train_trajectories)
    state_0_val = repeat_initial(state_0_one, data_set.num_val_trajectories)
    state_0_val_tvc = repeat_initial(state_0_one, data_set.num_val_tvc_trajectories)
    state_0_test = repeat_initial(state_0_one, data_set.num_test_trajectories)
    exo_0_train = repeat_initial(p.exo_0, data_set.num_train_trajectories)
    exo_0_val = repeat_initial(p.exo_0, data_set.num_val_trajectories)
    exo_0_val_tvc = repeat_initial(p.exo_0, data_set.num_val_tvc_trajectories)
    exo_0_test = repeat_initial(p.exo_0, data_set.num_test_trajectories)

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
        traj, _ = simulate(euler_state_0, euler_exo[:, 1:], policy, p)
        euler_b, euler_k = euler_residuals(traj.reshape(-1, 5), policy, p)
        r = jnp.concatenate([euler_b, euler_k])
        T = tvc_exo.shape[1] - 1
        _, final = simulate(tvc_state_0, tvc_exo[:, 1:], policy, p)
        return {
            "euler_mse": jnp.mean(r**2),
            "euler_mean_abs": jnp.mean(jnp.abs(r)),
            "log_b_tvc": jnp.max(log_b_tvc(T, final, policy, p)),
            "log_k_tvc": jnp.max(log_k_tvc(T, final, policy, p)),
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
            exo=simulate_exo(exo_0_train, p.rho, L_shock, data_set.train_T, rngs),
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
                warmup_val_exo = simulate_exo(
                    exo_0_val, p.rho, L_shock, data_set.train_T, rngs
                )
                warmup_val_tvc_exo = simulate_exo(
                    exo_0_val_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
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
            ["euler_mse", "euler_mean_abs", "log_b_tvc", "log_k_tvc"], np.nan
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
                val_exo = simulate_exo(
                    exo_0_val, p.rho, L_shock, data_set.train_T, rngs
                )
                val_tvc_exo = simulate_exo(
                    exo_0_val_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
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
                exo=simulate_exo(exo_0_train, p.rho, L_shock, data_set.train_T, rngs)
            )
        train_time = time.perf_counter() - start_time
        policy = nnx.merge(graphdef, theta)

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, theta, args.exo)
        test_exo = simulate_exo(exo_0_test, p.rho, L_shock, data_set.test_T, rngs)
        test_df = simulation_df(state_0_test, test_exo, policy, p)
        # Euler on fresh test data, bond/capital TVC on a fresh long simulation (reusing the val TVC
        # group size). Accept on the Euler mean-abs and both exact transversality residuals.
        attempt_tvc_exo = simulate_exo(
            exo_0_val_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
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
            "rho_A": rho_A,
            "rho_R": rho_R,
            "rho_p": rho_p,
            "sigma_A": sigma_A,
            "sigma_R": sigma_R,
            "sigma_p": sigma_p,
            "corr_AR": corr_AR,
            "corr_Ap": corr_Ap,
            "corr_Rp": corr_Rp,
        },
        "hc_set": asdict(hc_set),
        "data_set": asdict(data_set),
        "stop_set": asdict(stop_set),
        "initial_conditions": {"k_0": k_0, "b_0": b_0},
    }
    return results, {
        "model": policy,
        "test_df": test_df,
        "trajectories": df_trajectories,
        "hyperparameters": hyperparameters,
    }


if __name__ == "__main__":
    jsonargparse.CLI(mv2020_rbc_continuous)
