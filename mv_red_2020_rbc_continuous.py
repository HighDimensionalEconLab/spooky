import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import pandas as pd
from flax import nnx, struct
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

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
#
# By default the solve early-stops within a small epoch cap (opt_set.max_epochs)
# once the per-epoch Euler / transversality validation clears its thresholds. Set
# --data_set.num_val_trajectories=0 for a pure fixed budget with no validation.
#
# state = [k, b, z_A, z_R, z_p]; exo_state = z = state[2:5]; shocks are the IID
# innovations eps ~ N(0, Sigma) driving z' = rho ⊙ z + eps. The quadrature nodes
# and the simulator shocks are the same correlated innovations (eps = L u,
# L = cholesky(Sigma)).
#
# Runs in float32 by default (--use_float64=true for high accuracy). On NVIDIA
# GPUs jax defaults float32 matmuls to TF32, which stalls the gram-LM, so float32
# needs --matmul_highest (on by default here; a no-op on CPU). The default
# quadrature is the 19-node degree-5 Stroud rule (--quadrature_rule=stroud),
# ~2.2x faster than the 125-node tensor Gauss-Hermite grid
# (--quadrature_rule=gausshermite) at matching accuracy for these O(1e-2) shocks.
#
# The defaults are the GPU-float32 HPO winner (median train_time ~2.3 s on an
# H100). For the best CPU-float64 config instead (median train_time ~20 s on CPU):
#   uv run mv_red_2020_rbc_continuous.py --use_float64=true \
#     --opt_set.val_loss_threshold=1e-9 --opt_set.test_euler_mean_abs_threshold=1e-4 \
#     --mlp_width=16 --mlp_depth=3 --opt_set.train_steps_per_epoch=16 \
#     --opt_set.init_damping=2.43e-6 --opt_set.damping_decrease=0.632 \
#     --opt_set.damping_increase=3.42 --opt_set.geodesic_acceptance_ratio=0.869 \
#     --opt_set.tvc_penalty=4.94 --lambda_scale=4.43e-5 \
#     --data_set.num_train_trajectories=4 --data_set.num_train_tvc_trajectories=4


def shock_cholesky(sigma_A, sigma_R, sigma_p, corr_AR, corr_Ap, corr_Rp):
    # Cholesky of the innovation covariance Sigma = D R D (D = diag(sigma),
    # R the 3x3 correlation matrix), shared by the quadrature node construction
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


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Params:
    # Structural scalars and the continuous AR(1) shock process, every field a jax
    # array so the whole struct is a pytree of leaves (p is never differentiated, so
    # the bare register_dataclass treating all fields as children is correct, and it
    # passes cleanly through jit/vmap). rho is the AR(1) persistence vector, exo_0 the
    # initial exo state (zero = ergodic mean), and quad_nodes/quad_weights the Gaussian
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
# z = state[2:5] = (z_A, z_R, z_p), the log-deviations of the shock levels A, R, p).
# The intratemporal block (imported input v and labor L from their FOCs given the
# working-capital wedge chi, then output y) feeds the intertemporal allocation; k', c,
# b' are recovered in closed form (exact -- never a residual).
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


# Realized exogenous AR(1) state trajectory: scan the law of motion forward from
# exo_0 over T steps with pre-drawn correlated innovations (eps = chol @ u,
# u ~ N(0, I)), held fixed as data for the epoch. The trajectory is exogenous (no
# policy), so the differentiable rollout never re-derives it. Returns
# (n_traj, T+1, n_exo), including the initial exo_0 at index 0.
def simulate_exo(exo_0, rho, chol, T, rngs):
    eps = rngs.normal((T,) + exo_0.shape) @ chol.T

    def step(z, eps_t):
        z_next = rho * z + eps_t  # z' = rho⊙z + eps
        return z_next, z_next

    _, rest = jax.lax.scan(step, exo_0, eps)
    return jnp.concatenate([exo_0[None], rest], axis=0).swapaxes(0, 1)


# Log-form bond and capital Euler residuals at one state. Each successor exo
# state is z' = rho ⊙ z + node_eps for a Gaussian-quadrature innovation node,
# and the expectation E[.] is the weighted sum Sum_i w_i f(z'_i) over the quad
# nodes (the continuous analogue of a transition-matrix row).
def euler_residuals_continuous(state, policy, p):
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


# Differentiable rollout: scan over time, vmap over trajectories. The carry is
# the full state (k, b, z_A, z_R, z_p); each step pairs the endogenous transition
# (x' = [k', b'] from calculate_allocations) with the next-period exogenous state
# exo_next (the precomputed AR(1) path -- fixed data, so the rollout itself does no
# exo work). state0s has shape (n_traj, 5); exo_next has shape (n_traj, T, 3) and
# holds z_1..z_T. Records the visited state before the update and returns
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


# Roll out `model` along the exo z-path exo and return one labeled DataFrame of the
# visited (k, b), the realized shocks z, the policy, and the recovered allocation --
# the always-on summary used by the figure scripts (distinct from the optional
# per-step training recorder below).
def summary_rollout(label, state_0, exo, model, p):
    traj, _ = simulate(state_0, exo[:, 1:], model, p)
    policy = jax.vmap(jax.vmap(model))(traj)
    alloc = jax.vmap(
        jax.vmap(calculate_allocations, in_axes=(0, 0, None)), in_axes=(0, 0, None)
    )(traj, policy, p)
    bond_res, cap_res = jax.vmap(
        jax.vmap(euler_residuals_continuous, in_axes=(0, None, None)),
        in_axes=(0, None, None),
    )(traj, model, p)
    arrays = jax.device_get(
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


# Flat Euler residual vector over the policy's own rollout: roll out from state_0
# along the exo z-path exo, then evaluate the bond and capital Euler residuals at
# every visited state. exo has shape (n_traj, T+1, 3) and holds z_0..z_T; the
# visited state is the full 5-vector. Returns the concatenated [bond, cap] rows.
def euler_residuals_on_rollout(state_0, exo, model, p):
    traj, _ = simulate(state_0, exo[:, 1:], model, p)
    flat = traj.reshape(-1, 5)
    bond, cap = jax.vmap(euler_residuals_continuous, in_axes=(0, None, None))(
        flat, model, p
    )
    return jnp.concatenate([bond, cap])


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
def build_quadrature(num_quad_nodes, rule, chol):
    if rule == "stroud":
        u_nodes, weights = stroud5_standard_normal()
    elif rule == "gausshermite":
        u_nodes, weights = gausshermite_standard_normal(num_quad_nodes)
    else:
        raise ValueError(f"unknown quadrature_rule {rule!r}")
    eps_nodes = u_nodes @ chol.T  # row i = chol @ u_nodes[i]; eps ~ N(0, Sigma)
    return jnp.asarray(eps_nodes), jnp.asarray(weights)


# Policy network state (k, b, z_A, z_R, z_p) -> policy = [q, lambda]. Inputs are
# rescaled by initial-condition scales (k_scale, b_center, b_scale) and the exo
# sub-state by exo_scale (the inverse AR(1) ergodic sd, ~unit variance); see
# __call__. q is parameterized around 1 (the no-adjustment Tobin's q) and lambda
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
        # Rescale raw inputs to ~unit magnitude for conditioning (k, b, z span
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
    num_train_trajectories: int = 8
    num_train_tvc_trajectories: int = 8  # auxiliary rollouts carrying the TVC rows
    num_val_trajectories: int = 4  # Euler validation rollouts (0 = no val/early stop)
    num_val_tvc_trajectories: int = 8  # transversality rollouts, horizon train_tvc_T
    test_T: int = 50
    num_test_trajectories: int = 50


@dataclass
class OptimizerSettings:
    # Epoch cap: with validation on (the default) the loop early-stops sooner and
    # this just bounds the worst case -- set a bit above the slowest converging
    # seed so it still early-stops cleanly rather than being capped short and
    # missing acceptance. With num_val_trajectories = 0 it is the exact fixed
    # budget. Raise it when tightening the early-stop bars.
    max_epochs: int = 50
    max_train_time: float = 300.0
    # One epoch = one data lifetime: train_steps_per_epoch LM steps on fixed
    # data, with all administrative checks at the epoch boundary.
    train_steps_per_epoch: int = 16
    # Joint early stop: both the validation Euler MSE and the validation
    # transversality residual must clear their thresholds (Euler residuals alone
    # cannot rule out an unanchored saddle path). val_loss_threshold is sized to
    # the float32 floor (crossed during genuine descent, not by noise); the float64
    # path reaches ~1e-9, so tighten to ~1e-9 with --opt_set.val_loss_threshold
    # when running --use_float64=true. val_tvc sits far below 1e-6, so that bar is
    # unchanged.
    val_loss_threshold: float = 2e-8
    val_tvc_threshold: float = 1e-6
    num_attempts: int = 3
    tvc_penalty: float = 4.23  # weight on both discounted TVC rows
    init_damping: float = 2.2e-6
    damping_decrease: float = 0.352  # LM: scale damping by this on an accepted step
    damping_increase: float = 9.57  # LM: scale damping by this on a rejected step
    geodesic_acceleration: bool = True  # 2nd-order correction; ~2x per-step cost
    geodesic_acceptance_ratio: float = (
        0.897  # take geodesic step only when accel/velocity <= this
    )
    # End-of-attempt acceptance thresholds on fresh test data (retry with a
    # reseeded model on failure); distinct from the loop-control thresholds above.
    # Sized to the float32 default so early-stop reliably implies acceptance
    # without sitting on the float32 floor.
    test_euler_mean_abs_threshold: float = 2e-4
    transversality_residual_threshold: float = 1e-6


def mv_red_2020_rbc_continuous(
    k_0: float = 731.0,
    b_0: float = 0.0,
    # Default seed picked so the float32 default config accepts on the first attempt
    # via a clean early-stop (deterministic smoke test, euler ~3e-5, well under the bar);
    # other seeds still converge, sometimes via the num_attempts retry.
    seed: int = 6,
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
    # Input/residual scales, from known initial-condition quantities (not the
    # unknown steady state, so the solve uses no stationarity knowledge):
    #   k_scale  -> k_0   (capital level at the IC; None resolves to k_0 below.
    #                      Pass k_ss if theory gives it, e.g. ~770 here, to test)
    #   b_center -> b_0   (bonds start at the IC, usually 0; None resolves to b_0)
    #   b_scale  =  y_0   (output at the IC: bonds are net foreign assets in goods
    #                      units, so measure them in initial output -- an income
    #                      scale, not the SS bond level). A plain argument
    #                      defaulting to y_0 at the default IC; pass a matching
    #                      value if you change k_0 or the structural parameters.
    k_scale: float | None = None,
    b_center: float | None = None,
    b_scale: float = 426.7635577332915,
    lambda_scale: float = 1.02e-5,
    mlp_width: int = 16,
    mlp_depth: int = 3,
    use_float64: bool = False,  # flip jax x64 at entry; one setting per process
    # Force real float32 matmuls. NVIDIA defaults float32 matmuls to TF32
    # (~1e-3 relative), which floors the residuals so the gram-LM cannot reduce
    # SSQ and the damping explodes. No-op on CPU (already real float32), so it is
    # on by default here (the defaults are the GPU-float32 HPO winner).
    matmul_highest: bool = True,
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = OptimizerSettings(),
    verbose: bool = True,
    # If True, record every LM step's training rollout into a DataFrame (returned
    # in extras["trajectories"]) -- slow; leave False for HPO/timing.
    record_trajectories: bool = False,
    measure_compilation: bool = True,
):
    # float32 is the default: the gram-LM still drives the log-form residuals to
    # the float32 floor, several times faster than float64; the acceptance and
    # early-stop thresholds below are sized to that floor.
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")
    # Innovation cholesky, shared by the exo simulator and the quadrature nodes.
    L_shock = jnp.asarray(
        shock_cholesky(sigma_A, sigma_R, sigma_p, corr_AR, corr_Ap, corr_Rp)
    )
    quad_nodes, quad_weights = build_quadrature(
        num_quad_nodes, quadrature_rule, L_shock
    )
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
        rho=jnp.array([rho_A, rho_R, rho_p]),
        exo_0=jnp.array([exo_A_0, exo_R_0, exo_p_0]),
        quad_nodes=quad_nodes,
        quad_weights=quad_weights,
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
    # Network input scale for the exo sub-state: inverse AR(1) ergodic sd so the
    # exo inputs are ~unit variance over the visited (ergodic) z distribution.
    rho_vec = np.array([rho_A, rho_R, rho_p])
    sigma_vec = np.array([sigma_A, sigma_R, sigma_p])
    exo_scale = np.sqrt(1.0 - rho_vec**2) / sigma_vec

    # Network precision follows --use_float64. jax's own arrays already do (x64 is
    # global), but nnx.Linear is the exception -- it hardcodes float32 for both params
    # and compute unless given a dtype -- so this is passed to both there.
    dtype = jnp.float64 if use_float64 else jnp.float32
    rngs = nnx.Rngs(seed)

    # Initial conditions as fixed arrays, set up once here so the hot path never
    # rebuilds them. The visited initial state is constant (it depends only on the IC
    # k_0, b_0 and the fixed initial exo state exo_0), so build state_0 = [k_0, b_0,
    # exo_0] once and repeat it per group; the exo samplers still need the per-group
    # exo start exo_0_<g>.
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
        _, final = simulate(state_0_train_tvc, exo_tvc[:, 1:], m, p)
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
        _, final = simulate(state_0, exo[:, 1:], m, p)
        return jnp.mean(jnp.abs(final[:, 1])) / (p.R_bar**T * b_scale)

    def tvc_residual(state_0, exo, m, p):
        return tvc_residual_jit(state_0, exo, m, p).item()

    # Optional recorder: simulate the current policy on the train exo trajectory,
    # collect the visited states plus the recovered allocation, device_get, and append
    # one DataFrame frame per LM step for plotting.
    frames = []  # one DataFrame per recorded frame, concatenated at the end

    def record_frame(attempt, epoch, step, params, exo):
        m_r = nnx.merge(graphdef, params)
        traj, _ = simulate(state_0_train, exo[:, 1:], m_r, p)
        policy = jax.vmap(jax.vmap(m_r))(traj)
        alloc = jax.vmap(
            jax.vmap(calculate_allocations, in_axes=(0, 0, None)), in_axes=(0, 0, None)
        )(traj, policy, p)
        arrays = jax.device_get(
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
    # With num_val_trajectories == 0 the per-epoch Euler/transversality validation
    # and early stopping are skipped: each attempt just resamples shocks and trains
    # the full max_epochs, then runs the same end-of-attempt acceptance/retry.
    validate = data_set.num_val_trajectories > 0
    for attempt in range(1, opt_set.num_attempts + 1):
        model = make_model(rngs)
        _, params = nnx.split(model, nnx.Param)
        lm_state = solver.init()
        # One training data lifetime: fresh exogenous trajectories for the Euler rows
        # and for the longer transversality rollouts. Resampled at each epoch boundary.
        batch = (
            simulate_exo(exo_0_train, p.rho, L_shock, data_set.train_T, rngs),
            simulate_exo(exo_0_train_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs),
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
                        simulate_exo(exo_0_val, p.rho, L_shock, data_set.train_T, rngs),
                        model,
                        p,
                    )
                )
                warmup.append(
                    tvc_residual(
                        state_0_val_tvc,
                        simulate_exo(
                            exo_0_val_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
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
                val_exo = simulate_exo(
                    exo_0_val, p.rho, L_shock, data_set.train_T, rngs
                )
                val_tvc_exo = simulate_exo(
                    exo_0_val_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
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
                simulate_exo(exo_0_train, p.rho, L_shock, data_set.train_T, rngs),
                simulate_exo(
                    exo_0_train_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs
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
        test_exo = simulate_exo(exo_0_test, p.rho, L_shock, data_set.test_T, rngs)
        test_df = summary_rollout("test", state_0_test, test_exo, model, p)
        test_metrics = euler_metrics(state_0_test, test_exo, model, p)
        transversality_residual = tvc_residual(
            state_0_val_tvc,
            simulate_exo(exo_0_val_tvc, p.rho, L_shock, data_set.train_tvc_T, rngs),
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

    # The per-frame DataFrames were built in record_frame; concatenate them.
    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None
    # Always-on summary rollouts (untrained, trained-on-train, trained-on-test) of
    # the final attempt, one labeled DataFrame for the figure scripts.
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


if __name__ == "__main__":
    # `uv run mv_red_2020_rbc_continuous.py` runs the continuous (AR(1) +
    # quadrature) default solve.
    jsonargparse.CLI(mv_red_2020_rbc_continuous)
