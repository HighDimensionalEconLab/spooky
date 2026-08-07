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
from nlls_gram import (
    LevenbergMarquardt,
    LMAction,
    LMStatus,
    MultiStart,
)

from utilities import ACTIVATIONS, OptimizerSettings, long_df, unit_softplus

# Simulation-based NLLS solver for the Mendoza-Villalvazo RED 2020 small open economy
# with continuous AR(1) shocks; state (k, b, z_A, z_R, z_p). A policy net maps the state
# to next period's stocks (k', b'); the allocation is closed form, and the log-form
# bond/capital Euler residuals on the policy's own simulation are the whole training loss.


def repeat_initial(x, n: int, *, dtype=None):
    x = jnp.asarray(x, dtype=dtype)
    return jnp.broadcast_to(x, (n, *x.shape))


def shock_cholesky(sigma_A, sigma_R, sigma_p, corr_AR, corr_Ap, corr_Rp):
    # Cholesky of the innovation covariance Sigma = D R D
    D = np.diag(np.array([sigma_A, sigma_R, sigma_p]))
    corr = np.array(
        [
            [1.0, corr_AR, corr_Ap],
            [corr_AR, 1.0, corr_Rp],
            [corr_Ap, corr_Rp, 1.0],
        ]
    )
    return np.linalg.cholesky(D @ corr @ D)


# Tensor-product Gauss-Hermite cubature for u ~ N(0, I_3): num_quad_nodes**3 nodes.
def gausshermite_standard_normal(num_quad_nodes):
    n1, w1 = np.polynomial.hermite.hermgauss(num_quad_nodes)
    n1 = n1 * np.sqrt(2.0)
    w1 = w1 / np.sqrt(np.pi)
    nA, nR, nP = np.meshgrid(n1, n1, n1, indexing="ij")
    u = np.stack([nA.ravel(), nR.ravel(), nP.ravel()], axis=1)
    wA, wR, wP = np.meshgrid(w1, w1, w1, indexing="ij")
    return u, (wA * wR * wP).ravel()


# Degree-5 Stroud E_3^{r^2} cubature for u ~ N(0, I_3): 19 nodes, all weights positive.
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


# Cubature over the innovations eps = L u ~ N(0, Sigma); returns nodes (Nq, 3) and weights.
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
    # Structural scalars plus the AR(1) process and the cubature for the Euler expectation.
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
    # horizon for the post-hoc TVC diagnostics
    tvc_T: int = 200
    num_train_trajectories: int = 8
    test_T: int = 50
    num_test_trajectories: int = 50


# Model-specific stopping / acceptance criteria (override via stop_set).
@dataclass(frozen=True)
class StoppingCriteria:
    max_epochs: int = 50
    steps_per_epoch: int = 16
    num_attempts: int = 3
    # Early-stopping bar: train Euler MSE on each freshly resampled data lifetime.
    train_loss_threshold: float = 2e-8
    # End-of-attempt acceptance bar on the test Euler mean-abs (else retry with a fresh net init).
    test_euler_mean_abs_threshold: float = 2e-4


# Architecture / scale settings for PolicyMLP; runtime-derived scales folded in with replace().
@dataclass(frozen=True)
class PolicyMLPSettings:
    mlp_width: int = 16
    mlp_depth: int = 4
    hidden_activation: str = "silu"
    k_ratio_local_slope: float = 1.0  # d(k'/k)/d(raw) at the identity initialization
    k_scale: float | None = None  # None -> k_0
    b_center: float | None = None  # None -> b_0
    b_scale: float | None = None  # None -> output y_0 at the IC
    head_init_scale: float = 1e-3  # sd of the near-zero head kernel init
    exo_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)  # inverse AR(1) ergodic sd


# Policy network state (k, b, z) -> [k', b']. k' is parameterized multiplicatively around
# k and b' additively around b, so the near-zero head init is the identity map k' = k,
# b' = b -- the inductive bias that selects the saddle path.
class PolicyMLP(nnx.Module):
    def __init__(self, settings: PolicyMLPSettings, *, dtype, rngs: nnx.Rngs):
        self.k_scale = settings.k_scale
        self.b_center = settings.b_center
        self.b_scale = settings.b_scale
        self.k_ratio_local_slope = settings.k_ratio_local_slope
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
        # A small head kernel initializes both raw policy changes near zero.
        self.head = nnx.Linear(
            settings.mlp_width,
            2,
            kernel_init=nnx.initializers.normal(settings.head_init_scale),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, state):
        # IC-centered, order-one inputs condition the MLP without steady-state scaling.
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
        # Positive capital supports a unit-anchored ratio, giving k'=k at raw=0.
        k_ratio = unit_softplus(k_raw, self.k_ratio_local_slope)
        k_next = k * k_ratio
        # Signed bonds can cross zero, so b'/b is invalid; use an additive update.
        b_next = b + self.b_scale * b_raw
        return jnp.array([k_next, b_next])


# The allocation implied by the policy's (k', b') at one state.
@struct.dataclass
class Allocation:
    x_next: jax.Array
    c: jax.Array
    y: jax.Array
    R: jax.Array
    q: jax.Array
    lam: jax.Array


# Closed-form allocation at one state: the intratemporal block is policy-free; the
# policy's (k', b') then pins q, investment, c, and lambda by inversion.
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
    # GHH FOC inverted; the clamp turns infeasibility into a huge-but-finite lambda
    # (a barrier, not a NaN).
    c_tilde = jnp.maximum(c - L**p.omega / p.omega, 1e-12)
    lam = c_tilde ** (-p.sigma) / (1.0 + p.tau)
    return Allocation(x_next=jnp.array([k_next, b_next]), c=c, y=y, R=R, q=q, lam=lam)


# Log-form bond/capital Euler residuals (expectations by cubature over z') and the
# allocation at one state; vmapped over a batch of states.
@functools.partial(jax.vmap, in_axes=(0, None, None))
def euler_residuals(state, policy, p):
    cur = calculate_allocations(state, policy(state), p)
    q, lam = cur.q, cur.lam
    kp = cur.x_next[0]
    exo_state = state[2:5]

    # next-period lambda', q', F_k', adjustment term at one quadrature innovation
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
    return euler_b, euler_k, cur


# Sampled exogenous AR(1) trajectories z' = rho*z + eps; returns (n_traj, T+1, n_exo).
@functools.partial(jax.jit, static_argnames=("T",))
def simulate_exo(key, exo_0, rho, chol, T):
    eps = jax.random.normal(key, (T,) + exo_0.shape) @ chol.T

    def step(z, eps_t):
        z_next = rho * z + eps_t
        return z_next, z_next

    _, rest = jax.lax.scan(step, exo_0, eps)
    return jnp.concatenate([exo_0[None], rest], axis=0).swapaxes(0, 1)


# Differentiable simulation of the policy along pre-drawn exo paths; returns the visited
# states (n_traj, T, 5) and the terminal states (n_traj, 5).
@jax.jit
@functools.partial(jax.vmap, in_axes=(0, 0, None, None))
def simulate(state0, exo_next, policy, p):
    def step(state, exo_n):
        policy_t = policy(state)
        cur = calculate_allocations(state, policy_t, p)
        return jnp.concatenate([cur.x_next, exo_n]), state

    state_T, traj = jax.lax.scan(step, state0, exo_next)
    return traj, state_T


# Exact discounted bond/capital transversality residuals in logs at the final states,
# max over the batch; both -> -inf on the saddle path.
def max_log_tvcs(T, final, policy, p):
    alloc = jax.vmap(calculate_allocations, in_axes=(0, 0, None))(
        final, jax.vmap(policy)(final), p
    )
    discounted_lam = T * jnp.log(p.beta) + jnp.log(jnp.maximum(alloc.lam, 1e-30))
    log_b = discounted_lam + jnp.log(jnp.maximum(jnp.abs(alloc.x_next[:, 1]), 1e-30))
    log_k = (
        discounted_lam
        + jnp.log(jnp.maximum(alloc.q, 1e-6))
        + jnp.log(jnp.maximum(jnp.abs(alloc.x_next[:, 0]), 1e-30))
    )
    return jnp.max(log_b), jnp.max(log_k)


# Named DataFrame columns from an aux (traj, alloc, euler_b, euler_k); leading axes
# on traj carry through.
def aux_columns(aux, p):
    traj, alloc, euler_b, euler_k = aux
    *lead, n_traj, T, _ = traj.shape
    alloc = jax.tree.map(
        lambda x: x.reshape(*lead, n_traj, T, *x.shape[len(lead) + 1 :]), alloc
    )
    return {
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
        "euler_b": euler_b.reshape(*lead, n_traj, T),
        "euler_k": euler_k.reshape(*lead, n_traj, T),
    }


# Simulate `policy` along the exo path into one long DataFrame.
def simulation_df(state0s, exo, policy, p):
    traj, _ = simulate(state0s, exo[:, 1:], policy, p)
    euler_b, euler_k, alloc = euler_residuals(traj.reshape(-1, 5), policy, p)
    return long_df(aux_columns((traj, alloc, euler_b, euler_k), p), ("trajectory", "t"))


# jit-friendly arguments for the residual calculations.
@struct.dataclass
class ResidualArgs:
    graphdef: nnx.GraphDef
    state_0: jax.Array
    exo: jax.Array
    key: jax.Array
    epoch: jax.Array
    rho_for_draw: jax.Array
    shock_cholesky_matrix: jax.Array
    train_loss_threshold: jax.Array
    test_euler_threshold: jax.Array
    init_damping: jax.Array
    hc_set: PolicyMLPSettings = struct.field(pytree_node=False)
    steps_per_epoch: int = struct.field(pytree_node=False)
    num_test_trajectories: int = struct.field(pytree_node=False)
    train_T: int = struct.field(pytree_node=False)
    test_T: int = struct.field(pytree_node=False)
    tvc_T: int = struct.field(pytree_node=False)


# Euler rows for a simulation fixing sampled args.exo. Differentiable wrt theta.
def residual_fn(theta, args, p):
    policy = nnx.merge(args.graphdef, theta)
    traj, _ = simulate(args.state_0, args.exo[:, 1:], policy, p)
    euler_b, euler_k, alloc = euler_residuals(traj.reshape(-1, 5), policy, p)
    euler = jnp.concatenate([euler_b, euler_k])
    return euler / jnp.sqrt(euler.size), (traj, alloc, euler_b, euler_k)


# Euler and TVC diagnostics on fresh simulations.
@jax.jit
def trajectory_metrics(state_0, euler_exo, tvc_exo, policy, p):
    traj, _ = simulate(state_0, euler_exo[:, 1:], policy, p)
    euler_b, euler_k, _ = euler_residuals(traj.reshape(-1, 5), policy, p)
    r = jnp.concatenate([euler_b, euler_k])
    T = tvc_exo.shape[1] - 1
    _, final = simulate(state_0, tvc_exo[:, 1:], policy, p)
    log_b, log_k = max_log_tvcs(T, final, policy, p)
    return {
        "euler_mse": jnp.mean(r**2),
        "euler_mean_abs": jnp.mean(jnp.abs(r)),
        "log_b_tvc": log_b,
        "log_k_tvc": log_k,
    }


# Solver-inert callback data is carried by ResidualArgs.
def next_epoch(ctx):
    key, draw = jax.random.split(ctx.args.key)
    fresh = ctx.args.replace(
        exo=simulate_exo(
            draw,
            ctx.args.state_0[:, 2:],
            ctx.args.rho_for_draw,
            ctx.args.shock_cholesky_matrix,
            ctx.args.train_T,
        ),
        key=key,
        epoch=ctx.args.epoch + 1,
    )
    r = residual_fn(ctx.x, fresh, ctx.p)[0]
    stop = jnp.sum(r * r) < ctx.args.train_loss_threshold
    status = jnp.where(stop, LMStatus.CONVERGED, LMStatus.RUNNING)
    return stop, status, fresh, ctx.args.init_damping


def mid_epoch(ctx):
    return (
        jnp.asarray(False),
        jnp.asarray(LMStatus.RUNNING),
        ctx.args,
        ctx.lm_state.damping,
    )


def epoch_callback(ctx):
    stop, status, cb_args, damping = jax.lax.cond(
        ctx.step % ctx.args.steps_per_epoch == 0, next_epoch, mid_epoch, ctx
    )
    return LMAction(
        stop=stop,
        status=status,
        args=cb_args,
        lm_state=replace(ctx.lm_state, damping=damping),
    )


def draw_ic(key, _, args_old):
    hc_key, exo_key, loop_key = jax.random.split(key, 3)
    _, theta = nnx.split(
        PolicyMLP(
            args_old.hc_set,
            dtype=args_old.state_0.dtype,
            rngs=nnx.Rngs(hc_key),
        ),
        nnx.Param,
    )
    return theta, args_old.replace(
        exo=simulate_exo(
            exo_key,
            args_old.state_0[:, 2:],
            args_old.rho_for_draw,
            args_old.shock_cholesky_matrix,
            args_old.train_T,
        ),
        key=loop_key,
        epoch=jnp.asarray(0, dtype=jnp.int32),
    )


def accept_euler(key, result):
    test_key, tvc_key = jax.random.split(key)
    args, p = result.args, result.p
    policy = nnx.merge(args.graphdef, result.x)
    state_0_test = repeat_initial(args.state_0[0], args.num_test_trajectories)
    exo_0_test = repeat_initial(p.exo_0, args.num_test_trajectories)
    test_exo = simulate_exo(
        test_key, exo_0_test, p.rho, args.shock_cholesky_matrix, args.test_T
    )
    tvc_exo = simulate_exo(
        tvc_key, exo_0_test, p.rho, args.shock_cholesky_matrix, args.tvc_T
    )
    metrics = trajectory_metrics(state_0_test, test_exo, tvc_exo, policy, p)
    return metrics["euler_mean_abs"] < args.test_euler_threshold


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
    # AR(1) shock process for (A, R, p) in log-deviations; defaults from Mendoza AER 2010.
    rho_A: float = 0.537,
    rho_R: float = 0.572,
    rho_p: float = 0.737,
    sigma_A: float = 0.0134,
    sigma_R: float = 0.0196,
    sigma_p: float = 0.0335,
    corr_AR: float = -0.67,
    corr_Ap: float = 0.0,
    corr_Rp: float = 0.0,
    # Initial exo state in log-deviations (zero = ergodic mean).
    exo_A_0: float = 0.0,
    exo_R_0: float = 0.0,
    exo_p_0: float = 0.0,
    # Cubature for the Euler expectation; "stroud" ignores num_quad_nodes.
    quadrature_rule: str = "stroud",
    num_quad_nodes: int = 5,
    use_float64: bool = False,
    matmul_highest: bool = True,  # force real float32 matmuls (no-op on CPU)
    hc_set: PolicyMLPSettings = PolicyMLPSettings(),
    data_set: DataSettings = DataSettings(),
    stop_set: StoppingCriteria = StoppingCriteria(),
    opt_set: OptimizerSettings = OptimizerSettings(
        init_damping=2.2e-6,
        damping_decrease=0.352,
        damping_increase=9.57,
        geodesic_acceptance_ratio=0.897,
    ),
    verbose: bool = True,
    # If True, record every LM step's training simulation into extras["trajectories"] -- slow.
    record_trajectories: bool = False,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")
    # nnx.Linear hardcodes float32 unless given a dtype, so dtype is set on both params and compute.
    dtype = jnp.float64 if use_float64 else jnp.float32
    L_shock = jnp.asarray(
        shock_cholesky(sigma_A, sigma_R, sigma_p, corr_AR, corr_Ap, corr_Rp),
        dtype=dtype,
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
    # Fold the IC-derived input/output scales into hc_set.
    rho_vec = np.array([rho_A, rho_R, rho_p])
    sigma_vec = np.array([sigma_A, sigma_R, sigma_p])
    exo_scale = np.sqrt(1.0 - rho_vec**2) / sigma_vec
    # Output y at the IC (independent of the dummy policy output).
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
    # SS MPK from the capital Euler at q = 1.
    mpk_ss = float(1.0 / beta - 1.0 + delta)
    # nnx Rngs for the flax module inits only; one explicit key chain for all data draws.
    rngs = nnx.Rngs(seed)
    sampler_key = rngs()

    # Initial conditions as fixed arrays, repeated for the number of trajectories.
    x_0 = jnp.array([k_0, b_0])
    state_0_one = jnp.concatenate([x_0, p.exo_0])
    state_0_train = repeat_initial(state_0_one, data_set.num_train_trajectories)
    state_0_test = repeat_initial(state_0_one, data_set.num_test_trajectories)
    exo_0_train = repeat_initial(p.exo_0, data_set.num_train_trajectories)
    exo_0_test = repeat_initial(p.exo_0, data_set.num_test_trajectories)

    # Fixed policy architecture as a graphdef later for merge with theta.
    graphdef, _ = nnx.split(PolicyMLP(hc_set, dtype=dtype, rngs=nnx.Rngs(0)), nnx.Param)

    solver = LevenbergMarquardt(
        residual_fn,
        has_aux=True,
        init_damping=opt_set.init_damping,
        damping_decrease=opt_set.damping_decrease,
        damping_increase=opt_set.damping_increase,
        geodesic_acceleration=opt_set.geodesic_acceleration,
        geodesic_acceptance_ratio=opt_set.geodesic_acceptance_ratio,
    )

    # First-attempt weights and args; draw_ic re-inits the net and resamples
    # exo/key/epoch for each MultiStart retry.
    _, theta_0 = nnx.split(PolicyMLP(hc_set, dtype=dtype, rngs=rngs), nnx.Param)
    sampler_key, exo_key, loop_key = jax.random.split(sampler_key, 3)
    args_0 = ResidualArgs(
        graphdef=graphdef,
        state_0=state_0_train,
        exo=simulate_exo(exo_key, exo_0_train, p.rho, L_shock, data_set.train_T),
        key=loop_key,
        epoch=jnp.asarray(0, dtype=jnp.int32),
        rho_for_draw=p.rho,
        shock_cholesky_matrix=L_shock,
        train_loss_threshold=jnp.asarray(stop_set.train_loss_threshold, dtype=dtype),
        test_euler_threshold=jnp.asarray(
            stop_set.test_euler_mean_abs_threshold, dtype=dtype
        ),
        init_damping=jnp.asarray(opt_set.init_damping, dtype=dtype),
        hc_set=hc_set,
        steps_per_epoch=stop_set.steps_per_epoch,
        num_test_trajectories=data_set.num_test_trajectories,
        train_T=data_set.train_T,
        test_T=data_set.test_T,
        tvc_T=data_set.tvc_T,
    )

    start_time = time.perf_counter()
    result = solver.solve(
        theta_0,
        args_0,
        p=p,
        max_steps=stop_set.max_epochs * stop_set.steps_per_epoch,
        callback=epoch_callback,
        save_steps=record_trajectories,
        multi_start=MultiStart(
            key=sampler_key,
            num_starts=stop_set.num_attempts,
            draw=draw_ic,
            accept=accept_euler,
        ),
    )
    jax.block_until_ready(result.x)
    train_time = time.perf_counter() - start_time

    theta, info = result.x, result.info
    train_loss = float(info.loss)
    steps = int(result.steps)
    epochs_run = -(-steps // stop_set.steps_per_epoch)
    stopping_reason = {
        LMStatus.CONVERGED: "early_stopping_met",
        LMStatus.NONFINITE: "loss_divergence",
    }.get(int(result.status), "max_epochs")
    accepted = bool(result.multi_start.accepted)
    attempt = int(result.multi_start.attempt) + 1
    if verbose:
        print(
            f"attempt {attempt}: {stopping_reason} after {epochs_run} epochs "
            f"({steps} steps), train_loss={train_loss:.3e} ({train_time:.2f}s)"
        )
    policy = nnx.merge(graphdef, theta)

    frames = []
    if record_trajectories:
        # One frame per step from the winning attempt's saved histories.
        rows = steps + 1
        epoch = np.asarray(result.args_history.epoch[:rows])
        aux = jax.tree.map(lambda buf: buf[:rows], result.aux_history)
        frames.append(
            long_df(
                aux_columns(aux, p),
                ("frame", "trajectory", "t"),
                scalars={
                    "attempt": attempt,
                    "epoch": epoch,
                    "step": np.arange(rows) - epoch * stop_set.steps_per_epoch,
                },
            )
        )

    # Test/TVC metrics on the trained policy from fresh sampler-key draws.
    sampler_key, test_key, tvc_key = jax.random.split(sampler_key, 3)
    test_exo = simulate_exo(test_key, exo_0_test, p.rho, L_shock, data_set.test_T)
    test_df = simulation_df(state_0_test, test_exo, policy, p)
    tvc_exo = simulate_exo(tvc_key, exo_0_test, p.rho, L_shock, data_set.tvc_T)
    test_metrics = {
        k: v.item()
        for k, v in trajectory_metrics(
            state_0_test, test_exo, tvc_exo, policy, p
        ).items()
    }

    results = {
        "k_0": k_0,
        "b_0": b_0,
        "k_ss": k_ss,
        "mpk_ss": mpk_ss,
        "seed": seed,
        "train_loss": train_loss,
        "test_euler_mse": test_metrics["euler_mse"],
        "test_euler_mean_abs": test_metrics["euler_mean_abs"],
        "log_b_tvc": test_metrics["log_b_tvc"],
        "log_k_tvc": test_metrics["log_k_tvc"],
        "epochs": epochs_run,
        "attempt": attempt,
        "stopping_reason": stopping_reason,
        "train_time": train_time,
        "train_time_success": train_time if accepted else np.nan,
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
        "opt_set": asdict(opt_set),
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
