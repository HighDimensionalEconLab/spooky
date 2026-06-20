import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jsonargparse
import numpy as np
import pandas as pd
from flax import nnx
from jax.flatten_util import ravel_pytree
from nlls_gram import UnderdeterminedLevenbergMarquardt

# Deterministic recursive RBC growth solver, the simulation-based NLLS analogue of
# mv_red_2020_rbc_continuous.py for the deterministic optimal-growth model of the
# transversality paper. The state is x = [z, k] (deterministic TFP level z and
# capital k); a policy net maps that state -> next-period capital k'(z, k), the
# allocation c = f(z,k) + (1-delta) k - k' is recovered in closed form, and the
# log-form capital Euler residual is enforced on the policy's own rollout. For the
# standard concave model the Euler residuals alone select the saddle path, so the
# discounted *detrended* transversality (TVC) row is OFF by default
# (num_train_tvc_trajectories=0) and the condition is only monitored on the
# validation/test rollouts; set it to 1 to add the TVC row back to the loss as an
# inductive bias (e.g. for the butterfly basins). Each training step is a gram-form
# Levenberg-Marquardt update; one epoch is train_steps_per_epoch LM steps.
#
# The only conceptual change versus the stochastic spooky template: randomness
# lives in the INITIAL CONDITIONS, not in shocks. There is no exogenous shock
# process, no quadrature, no bonds, and no open-economy block -- the law of motion
# is deterministic (z' = (1+g) z, k' = NN), so every rollout is a single
# deterministic trajectory from its initial condition.
#
# Two initial-condition modes, toggled by data_set.redraw_ic:
#   Mode A (redraw_ic=False, default): one fixed initial condition (z_0, k_0). ICs
#     are never resampled and the LM damping is carried across epochs (the one
#     fixed problem). Stopping is checked on the train trajectory itself
#     (num_val_trajectories=0). The baseline reference is a shooting / two-point
#     BVP solve of the perfect-foresight path to the known steady state.
#   Mode B (redraw_ic=True): initial conditions are drawn uniformly from
#     [k0_min, k0_max] x [z0_min, z0_max] and resampled (with a solver.init()
#     reset) at each epoch boundary; validation ICs are drawn from the same
#     ranges. The baseline reference is a 1-D detrended Euler collocation solve of
#     the homothetic policy phi(kappa).
#
# Production. Standard:  f = z^{1-alpha} k^alpha,  f_k = alpha z^{1-alpha} k^{alpha-1}
# (homogeneous of degree 1). Butterfly (multiple steady states):
#   f = z^{1-alpha} a max(k^alpha, b1 k^alpha - b2),
# continuous at the kink k_thr = (b2/(b1-1))^{1/alpha}, with f_k multiplied by b1
# above the kink. The standard case is the exact nesting a=1, b1=1, b2=0,
# k_thr=+inf, so a single jnp.where code path covers both.
#
# Runs in float64 by default (the < 0.01% policy bar needs it; float32 floors the
# Euler-MSE at ~2e-8). Pass --use_float64=false for float32/GPU throughput at lower
# accuracy (see the float32 stopping-criteria note on OptimizerSettings). On NVIDIA
# GPUs jax defaults float32 matmuls to TF32, which stalls the gram-LM, so float32
# needs --matmul_highest (on by default; a no-op on CPU).


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Params:
    # Structural scalars, every field a jax array so the whole struct is a pytree
    # of leaves (p is never differentiated). The butterfly knobs a, b1, b2, k_thr
    # are always set: the standard model is the nesting a=1, b1=1, b2=0,
    # k_thr=+inf, so production / f_k need no Python branch.
    alpha: jax.Array
    beta: jax.Array
    delta: jax.Array
    g: jax.Array
    sigma: jax.Array
    a: jax.Array
    b1: jax.Array
    b2: jax.Array
    k_thr: jax.Array


def tree_to_scalars(tree):
    return jax.tree.map(lambda x: x.item(), tree)


# Production f(z, k) = z a max((k/z)^alpha, b1 (k/z)^alpha - b2). The max is a
# no-op for the standard nesting (a=1, b1=1, b2=0), and writing the butterfly in
# detrended capital keeps the kink fixed on a balanced-growth path.
def production(z, k, p):
    kappa = k / z
    base = kappa**p.alpha
    return z * p.a * jnp.maximum(base, p.b1 * base - p.b2)


# Marginal product f_k = a alpha (k/z)^{alpha-1}, times b1 above the detrended
# kink k_thr (k_thr = +inf for the standard model, so the jump never fires).
def f_k(z, k, p):
    kappa = k / z
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.k_thr, p.b1 * base, base)


# Consumption from the budget identity, clamped strictly positive: near the
# butterfly repeller the candidate policy can push c negative and NaN the solver,
# so guard everything that feeds a log or a power.
def consumption(z, k, k_next, p):
    return jnp.maximum(production(z, k, p) + (1.0 - p.delta) * k - k_next, 1e-12)


# Log-form capital Euler residual at one state (z, k):
#   r = sigma log(c_{t+1}/c_t) - log(beta (1 - delta + f_k(z', k'))),
# with k' = NN(z, k), z' = (1+g) z, c_{t+1} the consumption at (z', k'). The log
# form (vs the bare ratio c_{t+1}/c_t - beta(1-delta+f_k)) conditions the gram-LM,
# matching mv_red_2020_rbc_continuous.py.
def euler_residual(state, model, p):
    z, k = state[0], state[1]
    k_next = model(state)
    c_t = consumption(z, k, k_next, p)
    z_next = (1.0 + p.g) * z
    state_next = jnp.array([z_next, k_next])
    k_next2 = model(state_next)
    c_next = consumption(z_next, k_next, k_next2, p)
    return p.sigma * jnp.log(c_next / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + f_k(z_next, k_next, p))
    )


# Differentiable deterministic rollout: scan over time, vmap over initial
# conditions. The carry is the state [z, k]; each step applies the closed-form law
# of motion (z' = (1+g) z, k' = NN(z, k)) and records the visited state before the
# update. state0s has shape (n, 2); returns trajectories (n, T, 2) and the terminal
# states (n, 2). T is a static argument so the scan length never traces.
def simulate(state0s, T, model, p):
    def one_trajectory(state0):
        def step(state, _):
            k_next = model(state)
            z_next = (1.0 + p.g) * state[0]
            return jnp.array([z_next, k_next]), state

        state_T, traj = jax.lax.scan(step, state0, None, length=T)
        return traj, state_T

    return jax.vmap(one_trajectory)(state0s)


# Flat Euler residual vector over the policy's own rollout: roll out from state0s
# for T steps, then evaluate the one-step Euler residual at every visited state.
def euler_residuals_on_rollout(state0s, T, model, p):
    traj, _ = simulate(state0s, T, model, p)
    flat = traj.reshape(-1, 2)
    return jax.vmap(lambda s: euler_residual(s, model, p))(flat)


# Roll out `model` from each initial condition and return one labeled DataFrame of
# the visited (z, k), the policy k', and the recovered allocation -- the always-on
# summary used by the figure scripts.
def summary_rollout(label, state0s, T, model, p):
    traj, _ = simulate(state0s, T, model, p)
    k_next = jax.vmap(jax.vmap(model))(traj)
    z = traj[..., 0]
    k = traj[..., 1]
    arrays = jax.device_get(
        {
            "z": z,
            "k": k,
            "k_next": k_next,
            "c": consumption(z, k, k_next, p),
            "mpk": f_k(z, k, p),
        }
    )
    n_traj, n_T = arrays["k"].shape
    return pd.DataFrame(
        {
            "label": label,
            "trajectory": np.repeat(np.arange(n_traj), n_T),
            "t": np.tile(np.arange(n_T), n_traj),
            **{name: arr.reshape(-1) for name, arr in arrays.items()},
        }
    )


# Policy net state [z, k] -> next-period capital k'(z, k). Homothetic
# parameterization: the hidden MLP sees only the detrended state kappa = k/z
# (normalized about kappa_center / kappa_scale), and the positive head rescales by
# the current z so that k' = z k_scale softplus(raw) is homogeneous of degree 1 in
# (z, k) -- equivalent to the source's RescaleAllInputsbyInput + softplus +
# RescaleOutputsByInput ([1, kappa] -> z phi(kappa)). The near-zero head init gives
# a flat homothetic start (k' ~ z k_scale log 2). silu hidden activation (smooth --
# the NLLS solver needs smooth nonlinearities; relu underperforms). For the
# butterfly model z == 1, so the z-rescale is the identity and kappa = k.
class PolicyMLP(nnx.Module):
    def __init__(
        self,
        *,
        width,
        depth,
        k_scale,
        kappa_center,
        kappa_scale,
        dtype,
        rngs: nnx.Rngs,
    ):
        self.k_scale = k_scale
        self.kappa_center = kappa_center
        self.kappa_scale = kappa_scale
        # dtype is set on BOTH params and compute: nnx.Linear hardcodes float32 for
        # each unless told otherwise (jax's x64 default does not reach it).
        self.layers = nnx.List(
            [nnx.Linear(1, width, dtype=dtype, param_dtype=dtype, rngs=rngs)]
        )
        for _ in range(depth - 1):
            self.layers.append(
                nnx.Linear(width, width, dtype=dtype, param_dtype=dtype, rngs=rngs)
            )
        self.head = nnx.Linear(
            width,
            1,
            kernel_init=nnx.initializers.normal(1e-4),
            bias_init=nnx.initializers.zeros_init(),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )

    def __call__(self, state):
        z, k = state[0], state[1]
        kappa = k / z
        h = jnp.atleast_1d((kappa - self.kappa_center) / self.kappa_scale)
        for lyr in self.layers:
            h = nnx.silu(lyr(h))
        raw = self.head(h)[0]
        # softplus head: positive, and ~linear for large raw, so the policy can at
        # worst grow geometrically (not super-exponentially like exp) on an
        # off-manifold rollout.
        return z * self.k_scale * jax.nn.softplus(raw)


@dataclass
class DataSettings:
    train_T: int = 40  # Euler trajectory horizon (~60 for butterfly near the repeller)
    train_tvc_T: int = (
        200  # TVC monitoring horizon (val/test); too long is f32-unstable
    )
    num_train_trajectories: int = 1  # Mode A: IC copies (deterministic -> keep 1)
    # TVC rows in the TRAINING loss. Default 0: the standard concave-growth saddle
    # path is already selected by the Euler residuals on the policy's own rollout, so
    # the TVC inductive bias is unnecessary and ~15x slower (it adds a 200-step
    # rollout + VJP per step); the transversality condition is still monitored on the
    # validation (early-stop) and test (acceptance) rollouts. Set to 1 to add the TVC
    # row back to the loss -- useful where the bias matters (e.g. butterfly basins).
    num_train_tvc_trajectories: int = 0
    num_val_trajectories: int = 0  # 0 => Mode-A train-as-val (no separate validation)
    test_T: int = 50
    num_test_trajectories: int = 1
    # Mode B (range / multi-IC). redraw_ic=True draws ICs uniformly from
    # [k0_min, k0_max] x [z0_min, z0_max] and resamples them (with a solver.init()
    # reset) at each epoch boundary.
    redraw_ic: bool = False
    k0_min: float = 0.4
    k0_max: float = 2.5
    z0_min: float = 1.0
    z0_max: float = 1.0
    num_train_draws: int = 16
    # Baseline reference solver. Mode A / butterfly -> shooting BVP over baseline_T
    # steps to the known steady state. Mode B / standard -> collocation of phi(kappa)
    # on a grid of baseline_grid_size nodes over [baseline_k_min, baseline_k_max].
    baseline_k_min: float = 0.4
    baseline_k_max: float = 25.0
    baseline_grid_size: int = 128
    baseline_T: int = 200


@dataclass
class OptimizerSettings:
    max_epochs: int = 50
    max_train_time: float = 15.0  # per-attempt wall-clock cap (s)
    train_steps_per_epoch: int = 16
    # Joint early stop: both the Euler MSE and the detrended transversality residual
    # must clear their thresholds (Euler residuals alone cannot rule out an
    # unanchored explosive path). These defaults are sized to the float64 floor.
    #
    # FLOAT32 (--use_float64=false, e.g. for GPU/TF32 throughput) needs looser bars:
    # the float32 Euler-MSE floors around ~1.9e-8 (vs ~1e-10 in float64), so set
    #   --opt_set.val_loss_threshold=3e-8   (a margin above the float32 floor; 1e-9
    #                                         would never trigger -> runs to max_time)
    #   --opt_set.test_euler_mean_abs_threshold=2e-4
    # float32 then early-stops/accepts in ~1 s at a LOWER accuracy: policy error
    # ~1e-4 to ~5e-4 (vs ~5e-5 in float64), and the butterfly is shakier near the
    # kink (can hit loss_divergence yet still recover an accepted iterate). Keep
    # --matmul_highest on (the default) so NVIDIA float32 matmuls are not TF32.
    val_loss_threshold: float = 1e-9  # float64 Euler-MSE floor; policy err << 1e-4
    val_tvc_threshold: float = 1e-6
    num_attempts: int = 3  # butterfly needs >= 3
    tvc_penalty: float = 4.23  # weight on the discounted detrended TVC row
    init_damping: float = 2.2e-6
    damping_decrease: float = 0.352  # LM: scale damping by this on an accepted step
    damping_increase: float = 9.57  # LM: scale damping by this on a rejected step
    geodesic_acceleration: bool = True
    geodesic_acceptance_ratio: float = 0.897
    # End-of-attempt acceptance thresholds (retry with a reseeded model on failure).
    # These gate ONLY on residuals the solver computes itself -- the Euler mean-abs
    # and the transversality residual -- so acceptance never uses knowledge of the
    # true solution (the baseline-referenced policy error is reported as a diagnostic
    # but is NOT an acceptance criterion). val_loss_threshold (the early-stop bar)
    # is what actually drives the precision; this just confirms convergence.
    test_euler_mean_abs_threshold: float = 1e-4
    transversality_residual_threshold: float = 1e-6


# ---------------------------------------------------------------------------
# Baseline reference solvers (detrended). Both return the perfect-foresight
# capital trajectory the trained policy is graded against. They reuse the same
# gram-LM as the training loop: the dual step -J'(JJ' + lambda I)^{-1} r equals the
# primal LM step for any J (push-through identity), so it is exact for these
# square / mildly-overdetermined systems too.
# ---------------------------------------------------------------------------


# Detrended production fhat(kappa) = f(1, kappa) and marginal product
# fhat_k(kappa) = f_k(1, kappa), and detrended consumption
# c_tilde(kappa, kappa') = fhat(kappa) + (1-delta) kappa - (1+g) kappa'.
def fhat(kappa, p):
    base = kappa**p.alpha
    return p.a * jnp.maximum(base, p.b1 * base - p.b2)


def fhat_k(kappa, p):
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.k_thr, p.b1 * base, base)


def c_tilde(kappa, kappa_next, p):
    return jnp.maximum(
        fhat(kappa, p) + (1.0 - p.delta) * kappa - (1.0 + p.g) * kappa_next, 1e-12
    )


# Detrended log-form Euler residual given three consecutive detrended capitals.
def euler_detrended(kappa, kappa_next, kappa_next2, p):
    c_t = c_tilde(kappa, kappa_next, p)
    c_next = c_tilde(kappa_next, kappa_next2, p)
    return p.sigma * jnp.log((1.0 + p.g) * c_next / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + fhat_k(kappa_next, p))
    )


# Run the gram-LM to convergence on a square / overdetermined residual closure.
def solve_least_squares(residual, x0, *, max_iter=400, tol=1e-22, init_damping=1e-3):
    solver = UnderdeterminedLevenbergMarquardt(
        residual, jac="vjp", linear_solver="cholesky", init_damping=init_damping
    )

    @jax.jit
    def step(x, state):
        return solver.update(x, state, None)

    x = x0
    state = solver.init()
    loss = float("inf")
    for _ in range(max_iter):
        x, state, info = step(x, state)
        loss = float(info.loss)
        if loss < tol:
            break
    return x, loss


# Mode A / butterfly: shooting two-point BVP for the detrended perfect-foresight
# path kappa_0, ..., kappa_N with kappa_0 fixed and the terminal anchored at the
# known detrended steady state kappa_ss (the basin is known by hand from k_0 vs the
# kink). Unknowns are the interior kappa_1..kappa_{N-1}; residuals are the detrended
# Euler at t=0..N-2 (square). Returns the detrended path of length N+1.
def solve_shooting_baseline(kappa_0, kappa_ss, p, N):
    def residual(interior, _batch):
        path = jnp.concatenate([jnp.array([kappa_0]), interior, jnp.array([kappa_ss])])
        return jax.vmap(
            lambda i: euler_detrended(path[i], path[i + 1], path[i + 2], p)
        )(jnp.arange(N - 1))

    # Warm start: linear interpolation from kappa_0 to kappa_ss.
    interior0 = jnp.linspace(kappa_0, kappa_ss, N + 1)[1:-1]
    interior, loss = solve_least_squares(residual, interior0)
    path = jnp.concatenate([jnp.array([kappa_0]), interior, jnp.array([kappa_ss])])
    return np.asarray(path), loss


# Mode B / standard: 1-D detrended Euler collocation for the homothetic policy
# phi(kappa) = kappa' at grid nodes on [kappa_min, kappa_max]. Unknowns are the
# nodal values g_i = phi(kappa_i); c_tilde at the off-node continuation phi(phi)
# uses a linear interpolant of the unknowns (jnp.interp). Returns the nodes and the
# converged nodal policy values.
def solve_collocation_baseline(kappa_min, kappa_max, grid_size, p):
    nodes = jnp.linspace(kappa_min, kappa_max, grid_size)

    def residual(g_vals, _batch):
        phi_next = jnp.interp(g_vals, nodes, g_vals)
        c_t = c_tilde(nodes, g_vals, p)
        c_next = c_tilde(g_vals, phi_next, p)
        return p.sigma * jnp.log((1.0 + p.g) * c_next / c_t) - jnp.log(
            p.beta * (1.0 - p.delta + fhat_k(g_vals, p))
        )

    g_vals, loss = solve_least_squares(residual, nodes)  # warm start at the 45 deg line
    return np.asarray(nodes), np.asarray(g_vals), loss


def growth_recursive(
    k_0: float = 0.4,
    z_0: float = 1.0,
    seed: int = 0,
    beta: float = 0.9,
    alpha: float = 1.0 / 3.0,
    delta: float = 0.1,
    g: float = 0.0,
    sigma: float = 1.0,
    # Butterfly (multiple steady state) production: set all three to enable. Standard
    # production is the nesting a=1, b1=1, b2=0 used when any is None.
    a: float | None = None,
    b_1: float | None = None,
    b_2: float | None = None,
    # Output scale for the policy head (k' = z k_scale softplus(raw)); None -> k_0,
    # i.e. the network reads its scale off the initial condition, not the unknown
    # steady state.
    k_scale: float | None = None,
    mlp_width: int = 16,
    mlp_depth: int = 3,
    # float64 by default: the headline metric is a < 0.01% (1e-4) relative policy
    # error, and float32 floors the Euler residual MSE at ~2e-8 (~1.8e-4 policy
    # error). The problem is tiny (< 1 s in float64), so the accuracy is worth it.
    use_float64: bool = True,
    matmul_highest: bool = True,
    data_set: DataSettings = DataSettings(),
    opt_set: OptimizerSettings = OptimizerSettings(),
    verbose: bool = True,
    record_trajectories: bool = False,
):
    jax.config.update("jax_enable_x64", use_float64)
    if matmul_highest:
        jax.config.update("jax_default_matmul_precision", "highest")

    butterfly = not (a is None or b_1 is None or b_2 is None)
    if butterfly:
        a_v, b1_v, b2_v = float(a), float(b_1), float(b_2)
        k_thr = (b2_v / (b1_v - 1.0)) ** (1.0 / alpha)
    else:
        # Standard model as the exact butterfly nesting; the kink never fires.
        a_v, b1_v, b2_v, k_thr = 1.0, 1.0, 0.0, float("inf")

    p = Params(
        alpha=jnp.asarray(alpha),
        beta=jnp.asarray(beta),
        delta=jnp.asarray(delta),
        g=jnp.asarray(g),
        sigma=jnp.asarray(sigma),
        a=jnp.asarray(a_v),
        b1=jnp.asarray(b1_v),
        b2=jnp.asarray(b2_v),
        k_thr=jnp.asarray(k_thr),
    )

    # Steady-state marginal product of capital. At a stationary detrended path the
    # capital Euler beta(1-delta+f_k) = (1+g)^sigma gives MPK_ss = (1+g)^sigma/beta -
    # (1-delta) (= 1/beta - 1 + delta only when g=0 or sigma=1). This is the BGP MPK
    # the f_k trajectory converges to, used as the figure reference line.
    growth_wedge = (1.0 + g) ** sigma / beta - (1.0 - delta)
    mpk_ss = growth_wedge
    # Detrended steady-state capital kappa_ss solves (1+g)^sigma = beta(1-delta+
    # alpha a [b1] kappa^{alpha-1}); for g=0, sigma=1 it is the usual k_ss. The
    # butterfly branch factor (a, and a*b1 above the kink) gives the low/high SS.

    def kappa_star(branch_factor):
        return (growth_wedge / (alpha * branch_factor)) ** (1.0 / (alpha - 1.0))

    if butterfly:
        k_ss_low = kappa_star(a_v)
        k_ss_high = kappa_star(a_v * b1_v)
        # Basin selected by hand from k_0 vs the kink; z_0 = 1 for the butterfly.
        kappa_ss = k_ss_low if (k_0 / z_0) < k_thr else k_ss_high
        c_ss_low = float(fhat(k_ss_low, p) - (delta + g) * k_ss_low)
        c_ss_high = float(fhat(k_ss_high, p) - (delta + g) * k_ss_high)
        kappa_center = k_thr
        kappa_scale = max(k_thr, 1.0)
    else:
        k_ss = kappa_star(a_v)
        kappa_ss = k_ss
        c_ss = float(fhat(k_ss, p) - (delta + g) * k_ss)
        kappa_center = kappa_ss
        kappa_scale = kappa_ss

    k_scale = k_0 if k_scale is None else k_scale
    dtype = jnp.float64 if use_float64 else jnp.float32
    rngs = nnx.Rngs(seed)

    def make_model(rngs):
        return PolicyMLP(
            width=mlp_width,
            depth=mlp_depth,
            k_scale=k_scale,
            kappa_center=kappa_center,
            kappa_scale=kappa_scale,
            dtype=dtype,
            rngs=rngs,
        )

    graphdef = nnx.split(make_model(nnx.Rngs(0)), nnx.Param)[0]

    # Initial-condition draws. Mode A: the one fixed IC, repeated as configured.
    # Mode B: uniform draws from the ranges, with a per-draw numpy rng so the draws
    # are reproducible from `seed` yet independent of the model's nnx rng stream.
    ic_rng = np.random.default_rng(seed)
    single_ic = jnp.array([[z_0, k_0]], dtype=dtype)

    def draw_ics(n):
        if not data_set.redraw_ic:
            return jnp.broadcast_to(single_ic, (n, 2))
        k = ic_rng.uniform(data_set.k0_min, data_set.k0_max, n)
        z = ic_rng.uniform(data_set.z0_min, data_set.z0_max, n)
        return jnp.asarray(np.stack([z, k], axis=1), dtype=dtype)

    n_euler_ic = (
        data_set.num_train_draws
        if data_set.redraw_ic
        else data_set.num_train_trajectories
    )
    n_tvc_ic = (
        data_set.num_train_draws
        if data_set.redraw_ic
        else data_set.num_train_tvc_trajectories
    )

    train_T = data_set.train_T
    train_tvc_T = data_set.train_tvc_T

    # Euler rows on the policy's own rollout (/sqrt(n)), plus one discounted,
    # detrended capital TVC row per IC. The drawn ICs flow through `batch` so the
    # jitted closure never recompiles when they change at a Mode-B epoch boundary.
    # Setting num_train_tvc_trajectories=0 (n_tvc_ic=0) drops the TVC row from the
    # loss entirely -- the policy is then fit to the Euler residuals on the single
    # trajectory alone; the transversality condition is still MONITORED on the
    # validation rollouts (early stop) and the test rollout (acceptance), just not
    # used as an inductive bias.
    def residual_fn(params, batch):
        m = nnx.merge(graphdef, params)
        euler_ics, tvc_ics = batch
        euler = euler_residuals_on_rollout(euler_ics, train_T, m, p)
        resid = euler / jnp.sqrt(euler.size)
        if n_tvc_ic == 0:
            return resid  # Euler-only loss; TVC still checked in validation/test
        # Discounted detrended capital TVC row. The level transversality condition
        # is lim beta^T u'(c_T) k_{T+1} = 0. Under balanced growth u'(c_T) = c_T^{-σ}
        # ~ (1+g)^{-σT} (the MUC decays as consumption grows) while k_{T+1} ~
        # (1+g)^T (capital grows), so the level quantity equals
        #   [beta (1+g)^{1-σ}]^T · (1+g) z_0^{1-σ} · [c_tilde_T^{-σ} kappa_{T+1}].
        # We enforce the fully detrended O(1) factor c_tilde_T^{-σ} kappa_{T+1}
        # (kappa_{T+1} = k_{T+1}/z_{T+1}, c_tilde_T = c_T/z_T; using undetrended
        # k_{T+1} ~ (1+g)^T would break the k_scale norm) discounted by the PROPER
        # net factor [beta (1+g)^{1-σ}]^T -- the MUC-decay-vs-capital-growth rate.
        # For σ=1 or g=0 it reduces to beta^T.
        _, final = simulate(tvc_ics, train_tvc_T, m, p)
        z_T, k_T = final[:, 0], final[:, 1]
        k_Tp1 = jax.vmap(m)(final)
        c_T = consumption(z_T, k_T, k_Tp1, p)
        c_tilde_T = jnp.maximum(c_T / z_T, 1e-12)
        kappa_Tp1 = k_Tp1 / ((1.0 + p.g) * z_T)
        discount = (p.beta * (1.0 + p.g) ** (1.0 - p.sigma)) ** train_tvc_T
        tvc = discount * c_tilde_T ** (-p.sigma) * kappa_Tp1 / k_scale
        w = jnp.sqrt(opt_set.tvc_penalty)
        return jnp.concatenate([resid, w * tvc])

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

    # Euler MSE / mean-abs over a rollout, and the detrended terminal-capital TVC
    # residual mean |beta^T u'(c_tilde_T) kappa_{T+1} / k_scale|.
    @jax.jit
    def euler_metrics_jit(state0s, m):
        r = euler_residuals_on_rollout(state0s, train_T, m, p)
        return {"euler_mse": jnp.mean(r**2), "euler_mean_abs": jnp.mean(jnp.abs(r))}

    def euler_metrics(state0s, m):
        return tree_to_scalars(euler_metrics_jit(state0s, m))

    @jax.jit
    def tvc_residual_jit(state0s, m):
        _, final = simulate(state0s, train_tvc_T, m, p)
        z_T, k_T = final[:, 0], final[:, 1]
        k_Tp1 = jax.vmap(m)(final)
        c_tilde_T = jnp.maximum(consumption(z_T, k_T, k_Tp1, p) / z_T, 1e-12)
        kappa_Tp1 = k_Tp1 / ((1.0 + p.g) * z_T)
        return jnp.mean(
            jnp.abs(p.beta**train_tvc_T * c_tilde_T ** (-p.sigma) * kappa_Tp1 / k_scale)
        )

    def tvc_residual(state0s, m):
        return tvc_residual_jit(state0s, m).item()

    frames = []  # one DataFrame per recorded LM step, concatenated at the end

    def record_frame(attempt, epoch, step, params, ics):
        m_r = nnx.merge(graphdef, params)
        df = summary_rollout("frame", ics, train_T, m_r, p)
        df.insert(0, "frame", len(frames))
        df.insert(1, "attempt", attempt)
        df.insert(2, "epoch", epoch)
        df.insert(3, "step", step)
        frames.append(df.drop(columns="label"))

    accepted = False
    validate = data_set.num_val_trajectories > 0
    for attempt in range(1, opt_set.num_attempts + 1):
        model = make_model(rngs)
        _, params = nnx.split(model, nnx.Param)
        lm_state = solver.init()
        # One training data lifetime: the drawn ICs for the Euler rows and the
        # (longer-horizon) TVC rows. In Mode A these are the fixed IC; in Mode B
        # fresh uniform draws, resampled at each epoch boundary below.
        batch = (draw_ics(n_euler_ic), draw_ics(n_tvc_ic))
        epoch0_df = summary_rollout("epoch0", batch[0], train_T, model, p)

        compile_start = time.time()
        warm_params, warm_lm_state, warm_info = train_step(params, lm_state, batch)
        warm_model = nnx.merge(graphdef, warm_params)
        warmup = [
            warm_params,
            warm_lm_state,
            float(warm_info.loss),
            float(warm_info.loss_candidate),
        ]
        val_ics = (
            draw_ics(data_set.num_val_trajectories) if validate else batch[0]
        )
        warmup.append(euler_metrics(val_ics, warm_model))
        warmup.append(tvc_residual(val_ics, warm_model))
        jax.block_until_ready(tuple(warmup))
        compile_time = time.time() - compile_start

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
                train_loss = float(info.loss_old)

            # Stopping is checked on validation ICs in Mode B, or on the train
            # trajectory itself in Mode A (num_val_trajectories=0 => train-as-val).
            model = nnx.merge(graphdef, params)
            check_ics = (
                draw_ics(data_set.num_val_trajectories) if validate else batch[0]
            )
            val_metrics = euler_metrics(check_ics, model)
            val_tvc = tvc_residual(check_ics, model)
            if verbose:
                print(
                    f"attempt {attempt}, epoch {epoch}: train_ssq={train_loss:.3e} "
                    f"val={val_metrics['euler_mse']:.3e} val_tvc={val_tvc:.1e} "
                    f"damping={float(lm_state.damping):.1e}"
                )
            if (
                val_metrics["euler_mse"] < opt_set.val_loss_threshold
                and val_tvc < opt_set.val_tvc_threshold
            ):
                stopping_reason = "early_stopping_met"
                break
            diverged = not np.isfinite(float(info.loss_candidate))
            diverged = diverged or not (
                np.isfinite(val_metrics["euler_mse"]) and np.isfinite(val_tvc)
            )
            if diverged:
                stopping_reason = "loss_divergence"
                break
            if time.time() - start_time > opt_set.max_train_time:
                stopping_reason = "max_time_reached"
                break
            # Mode B: resample ICs and reset the LM damping for a fresh epoch. Mode A:
            # keep the one fixed problem and the LM's adapted damping across epochs.
            if data_set.redraw_ic:
                batch = (draw_ics(n_euler_ic), draw_ics(n_tvc_ic))
                lm_state = solver.init()
        train_time = time.time() - start_time
        model = nnx.merge(graphdef, params)
        final_train_df = summary_rollout("final_train", batch[0], train_T, model, p)

        if record_trajectories:
            record_frame(attempt, epoch + 1, 0, params, batch[0])

        # End-of-attempt acceptance: gate ONLY on the solver's own residuals (the
        # Euler mean-abs and the transversality residual), pretending we do not know
        # the true solution -- the baseline-referenced policy error below is a
        # reported diagnostic, never an acceptance criterion.
        test_ics = draw_ics(data_set.num_test_trajectories)
        test_df = summary_rollout("test", test_ics, data_set.test_T, model, p)
        test_metrics = euler_metrics(test_ics, model)
        transversality_residual = tvc_residual(test_ics, model)
        accepted = (
            test_metrics["euler_mean_abs"] < opt_set.test_euler_mean_abs_threshold
            and transversality_residual < opt_set.transversality_residual_threshold
        )

        # NN test trajectories (n_test, test_T): capital visited from each test IC.
        nn_traj, _ = simulate(test_ics, data_set.test_T, model, p)
        nn_traj = np.asarray(nn_traj)
        test_ics_np = np.asarray(test_ics)

        # Baseline capital trajectories aligned with the NN ones. The graded path is
        # read out of the same baseline summary frame the figures plot (capital
        # column, row order (trajectory, t)), so the graded and plotted paths can
        # never drift apart.
        if data_set.redraw_ic and not butterfly:
            # Collocation: global homothetic policy phi(kappa), forward-iterated from
            # each test IC.
            kappa_min = data_set.baseline_k_min / data_set.z0_max
            kappa_max = data_set.baseline_k_max / data_set.z0_min
            nodes, g_vals, baseline_loss = solve_collocation_baseline(
                kappa_min, kappa_max, data_set.baseline_grid_size, p
            )
            baseline_summary = collocation_summary(
                test_ics_np, nodes, g_vals, data_set.test_T, g, p
            )
            k_base = (
                baseline_summary["k"]
                .to_numpy()
                .reshape(test_ics_np.shape[0], data_set.test_T)
            )
        else:
            # Shooting: detrended perfect-foresight path to the known steady state.
            # This baseline is single-IC (Mode A, and ALL butterfly), so every test
            # trajectory shares the fixed IC -- broadcast the one solved path to all.
            kappa_path, baseline_loss = solve_shooting_baseline(
                k_0 / z_0, float(kappa_ss), p, data_set.baseline_T
            )
            baseline_summary = path_summary(kappa_path, z_0, g, p)
            k_path = baseline_summary["k"].to_numpy()[: data_set.test_T]
            k_base = np.tile(k_path, (nn_traj.shape[0], 1))

        # Reported diagnostic only (uses the baseline; not part of acceptance).
        k_nn = nn_traj[..., 1]
        test_abs_relative_policy_error = float(
            np.mean(np.abs(k_nn - k_base) / np.abs(k_base))
        )

        if accepted:
            break

    results = {
        "k_0": k_0,
        "z_0": z_0,
        "mpk_ss": mpk_ss,
        "seed": seed,
        "train_loss": train_loss,
        "val_loss": val_metrics["euler_mse"],
        "val_tvc": val_tvc,
        "test_loss": test_metrics["euler_mse"],
        "test_euler_mean_abs": test_metrics["euler_mean_abs"],
        "test_abs_relative_policy_error": test_abs_relative_policy_error,
        "baseline_loss": baseline_loss,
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
    if butterfly:
        results["k_ss_low"] = k_ss_low
        results["k_ss_high"] = k_ss_high
        results["c_ss_low"] = c_ss_low
        results["c_ss_high"] = c_ss_high
    else:
        results["k_ss"] = k_ss
        results["c_ss"] = c_ss

    df_trajectories = pd.concat(frames, ignore_index=True) if frames else None
    df_summary = pd.concat(
        [epoch0_df, final_train_df, test_df, baseline_summary], ignore_index=True
    )

    if verbose:
        print("\nFinal results:")
        for name, value in results.items():
            print(f"  {name}: {value}")
    return results, {
        "model": model,
        "trajectories": df_trajectories,
        "summary_trajectories": df_summary,
    }


# Labeled "baseline" DataFrame from a shooting path (detrended kappa_t, the single
# fixed IC). Columns match summary_rollout.
def path_summary(kappa_path, z_0, g, p):
    T = len(kappa_path) - 1
    z = z_0 * (1.0 + g) ** np.arange(T)
    kappa = np.asarray(kappa_path[:T])
    kappa_next = np.asarray(kappa_path[1 : T + 1])
    k = z * kappa
    k_next = (1.0 + g) * z * kappa_next
    c = z * np.asarray(c_tilde(kappa, kappa_next, p))
    mpk = np.asarray(fhat_k(kappa, p))
    return pd.DataFrame(
        {
            "label": "baseline",
            "trajectory": 0,
            "t": np.arange(T),
            "z": z,
            "k": k,
            "k_next": k_next,
            "c": c,
            "mpk": mpk,
        }
    )


# Labeled "baseline" DataFrame from the collocation policy phi(kappa),
# forward-iterated from each test IC.
def collocation_summary(test_ics_np, nodes, g_vals, T, g, p):
    rows = []
    for i in range(test_ics_np.shape[0]):
        z_t, k_t = test_ics_np[i, 0], test_ics_np[i, 1]
        for t in range(T):
            kappa = k_t / z_t
            kappa_next = float(np.interp(kappa, nodes, g_vals))
            z_next = (1.0 + g) * z_t
            k_next = z_next * kappa_next
            c = z_t * float(c_tilde(kappa, kappa_next, p))
            rows.append(
                {
                    "label": "baseline",
                    "trajectory": i,
                    "t": t,
                    "z": z_t,
                    "k": k_t,
                    "k_next": k_next,
                    "c": c,
                    "mpk": float(fhat_k(kappa, p)),
                }
            )
            z_t, k_t = z_next, k_next
    return pd.DataFrame(rows)


if __name__ == "__main__":
    jsonargparse.CLI(growth_recursive)
