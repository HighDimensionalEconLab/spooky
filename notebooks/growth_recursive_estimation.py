# Bayesian estimation of the recursive growth model with HMC: simulate noisy
# log(y_t), log(c_t) data at a pseudotrue calibration, then sample the posterior of
# (z_0, g, beta, delta, sigma) with blackjax NUTS. The policy is re-solved at every
# parameter draw; the solve -> simulate -> likelihood chain is differentiable end to
# end because the LM solver ships implicit jvp/vjp rules.
# Run with: uv run --with blackjax python notebooks/growth_recursive_estimation.py
import functools
import math
import time

import blackjax
import jax
import jax.numpy as jnp
from flax import nnx, struct
from jax.scipy.special import logit
from jax.scipy.stats import norm
from nlls_gram import MultiStart, UnderdeterminedLevenbergMarquardt

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
# Persistent compilation cache: reuse compiles across re-runs (set before the first compile).
jax.config.update("jax_compilation_cache_dir", ".jax_cache")
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)


# p carries the differentiable inputs (structural parameters + initial condition);
# args carries the solver-inert policy architecture.
@struct.dataclass
class Params:
    alpha: jax.Array
    beta: jax.Array
    delta: jax.Array
    sigma: jax.Array
    g: jax.Array
    z_0: jax.Array
    k_0: jax.Array


@struct.dataclass
class ResidualArgs:
    graphdef: nnx.GraphDef = struct.field(pytree_node=False)


def production(z, k, p):
    return z * (k / z) ** p.alpha


def mpk(z, k, p):  # f'(k)
    return p.alpha * (k / z) ** (p.alpha - 1.0)


# No feasibility clamp: an infeasible trial step gives a NaN residual, which the LM
# solver rejects and the log-density maps to -inf.
def consumption(z, k, k_next, p):
    return production(z, k, p) + (1.0 - p.delta) * k - k_next


# Log-form Euler residual sigma log(c'/c) - log(beta (1 - delta + f'(k'))), vmapped.
@functools.partial(jax.vmap, in_axes=(0, None, None))
def euler_residual(state, policy, p):
    z, k = state[0], state[1]
    k_next = policy(state)
    z_next = (1.0 + p.g) * z
    k_next2 = policy(jnp.array([z_next, k_next]))
    c_t = consumption(z, k, k_next, p)
    c_next = consumption(z_next, k_next, k_next2, p)
    return p.sigma * jnp.log(c_next / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + mpk(z_next, k_next, p))
    )


# Simulate the policy forward from a batch of initial conditions.
@functools.partial(jax.vmap, in_axes=(0, None, None, None))
def simulate(state0, T, policy, p):
    def step(state, _):
        z = state[0]
        return jnp.array([(1.0 + p.g) * z, policy(state)]), state

    state_T, traj = jax.lax.scan(step, state0, None, length=T)
    return traj, state_T


# Homothetic policy k'(z, k) = z * k_scale * softplus(NN((kappa - kappa_0)/kappa_0)).
class HomotheticPolicyMLP(nnx.Module):
    def __init__(self, width, k_scale, kappa_0, *, rngs: nnx.Rngs):
        self.k_scale = k_scale
        self.kappa_0 = kappa_0
        self.l1 = nnx.Linear(1, width, param_dtype=jnp.float64, rngs=rngs)
        self.l2 = nnx.Linear(width, width, param_dtype=jnp.float64, rngs=rngs)
        self.l3 = nnx.Linear(width, width, param_dtype=jnp.float64, rngs=rngs)
        self.head = nnx.Linear(
            width,
            1,
            kernel_init=nnx.initializers.normal(1e-3),
            param_dtype=jnp.float64,
            rngs=rngs,
        )

    def __call__(self, state):
        z, k = state[0], state[1]
        h = jnp.atleast_1d((k / z - self.kappa_0) / self.kappa_0)
        h = jax.nn.silu(self.l1(h))
        h = jax.nn.silu(self.l2(h))
        h = jax.nn.silu(self.l3(h))
        return z * self.k_scale * jax.nn.softplus(self.head(h)[0])


def residual_fn(theta, args, p):
    policy = nnx.merge(args.graphdef, theta)
    state_0 = jnp.array([p.z_0, p.k_0])
    traj, _ = simulate(state_0[None, :], TRAIN_T, policy, p)
    r = euler_residual(traj.reshape(-1, 2), policy, p)
    return r / jnp.sqrt(r.size)


# Observation equation: log y_t and log c_t along the deterministic path for
# t = 0..DATA_T-1, each observed with iid N(0, OBS_SD^2) measurement error;
# z_t itself is never observed.
def log_observables(policy, p):
    traj, _ = simulate(jnp.array([[p.z_0, p.k_0]]), DATA_T + 1, policy, p)
    z, k, k_next = traj[0, :-1, 0], traj[0, :-1, 1], traj[0, 1:, 1]
    return jnp.log(production(z, k, p)), jnp.log(consumption(z, k, k_next, p))


WIDTH = 16  # hidden width of the policy network
SEED = 0
TRAIN_T = 40  # horizon the Euler equation is collocated on
DATA_T = 50  # observed sample length
N_STEPS = 600  # LM cap for the pseudotrue solve
OBS_SD = 0.01  # known measurement-error sd

# Per-draw solve: MultiStart tries the warm start (attempt 0) then re-inits the net for up
# to NUM_ATTEMPTS-1 retries; the first attempt to hit atol wins. SOLVE_STEPS is calibrated
# so near-mode solves converge with headroom (warm-start p90 ~55 steps out to |u - u_true|
# ~0.1, where the tight-trajectory sampler lives) while far proposals fail fast -> the log
# density maps to -inf and NUTS stops the trajectory.
SOLVE_STEPS = 100
SOLVE_ATOL = 1e-8
NUM_ATTEMPTS = 5
# Fixed key: retry inits must be deterministic so the log density is a deterministic
# function of u (HMC requires it).
MULTISTART_KEY = jax.random.key(1)

NUM_WARMUP = 400
NUM_DRAWS = 1000
# Safety valve, not a binding cap: trajectories U-turn by tree depth ~6 (<= 63 leapfrogs,
# mean ~15), so this never truncates in-sample and NUTS picks each trajectory's length.
MAX_DOUBLINGS = 7  # <= 127 leapfrogs per draw

# Pseudotrue calibration; alpha, k_0, and OBS_SD are known to the estimator.
P_TRUE = Params(
    alpha=jnp.asarray(1.0 / 3.0),
    beta=jnp.asarray(0.9),
    delta=jnp.asarray(0.1),
    sigma=jnp.asarray(1.0),
    g=jnp.asarray(0.02),
    z_0=jnp.asarray(1.0),
    k_0=jnp.asarray(0.4),
)

# k_scale / kappa_0 are pure normalization -- the trained policy is invariant to any
# reasonable positive values -- so they stay out of the differentiable p.
K_SCALE = float(P_TRUE.k_0) / math.log(2.0)
KAPPA_0 = float(P_TRUE.k_0 / P_TRUE.z_0)
graphdef, theta_init = nnx.split(
    HomotheticPolicyMLP(WIDTH, K_SCALE, KAPPA_0, rngs=nnx.Rngs(SEED)), nnx.Param
)
args = ResidualArgs(graphdef=graphdef)
solver = UnderdeterminedLevenbergMarquardt(residual_fn)
result = solver.solve(theta_init, args, p=P_TRUE, max_steps=N_STEPS, atol=1e-9)
theta_star_0 = result.x  # fixed warm start for every posterior-draw solve
policy_true = nnx.merge(graphdef, theta_star_0)

traj, _ = simulate(jnp.array([[P_TRUE.z_0, P_TRUE.k_0]]), DATA_T, policy_true, P_TRUE)
euler = euler_residual(traj.reshape(-1, 2), policy_true, P_TRUE)
mpk_ss = (1.0 + P_TRUE.g) ** P_TRUE.sigma / P_TRUE.beta - (1.0 - P_TRUE.delta)
kappa_ss = (mpk_ss / P_TRUE.alpha) ** (1.0 / (P_TRUE.alpha - 1.0))
print(
    f"pseudotrue solve: loss {float(result.info.loss):.3e}"
    f" in {int(result.steps)} steps (status {int(result.status)})"
)
print(f"mean |Euler residual|: {float(jnp.abs(euler).mean()):.3e}")
print(
    f"settled kappa={float(traj[0, -1, 1] / traj[0, -1, 0]):.4f}"
    f"  (closed-form kappa_ss={float(kappa_ss):.4f})"
)

key = jax.random.key(SEED)
y_key, c_key, warmup_key, sample_key = jax.random.split(key, 4)
log_y_true, log_c_true = log_observables(policy_true, P_TRUE)
data_log_y = log_y_true + OBS_SD * jax.random.normal(y_key, (DATA_T,))
data_log_c = log_c_true + OBS_SD * jax.random.normal(c_key, (DATA_T,))


# HMC runs on unconstrained u = [log z_0, log g, logit beta, logit delta, log sigma];
# the priors are independent Gaussians directly on u, so no Jacobian bookkeeping.
def to_params(u):
    return Params(
        alpha=P_TRUE.alpha,
        beta=jax.nn.sigmoid(u[2]),
        delta=jax.nn.sigmoid(u[3]),
        sigma=jnp.exp(u[4]),
        g=jnp.exp(u[1]),
        z_0=jnp.exp(u[0]),
        k_0=P_TRUE.k_0,
    )


# Prior centers are plausible values that are deliberately NOT the pseudotrue.
PRIOR_MEAN_U = jnp.array(
    [jnp.log(1.1), jnp.log(0.015), logit(0.92), logit(0.08), jnp.log(1.5)]
)
PRIOR_SD_U = jnp.array([0.5, 0.5, 1.0, 1.0, 0.5])


# MultiStart retries re-init the policy net from a fresh key. Module scope keeps this hook
# a stable jit static, so the probe / warmup / sampling compilations are shared (no
# recompilation as the sampler iterates).
def draw_ic(key, x_old, args_old):
    _, theta = nnx.split(
        HomotheticPolicyMLP(WIDTH, K_SCALE, KAPPA_0, rngs=nnx.Rngs(key)), nnx.Param
    )
    return theta, args_old


# Each log-density evaluation re-solves the policy at the trial parameters via MultiStart:
# the warm start (attempt 0) plus fresh random inits on retry. A draw where no attempt hits
# atol (or an infeasible path: NaN residuals, negative consumption) maps to -inf: NUTS marks
# the leapfrog step divergent and stops the trajectory -- rejected, not masked.
def logdensity_fn(u):
    p = to_params(u)
    result = solver.solve(
        theta_star_0,
        args,
        p=p,
        max_steps=SOLVE_STEPS,
        atol=SOLVE_ATOL,
        multi_start=MultiStart(
            key=MULTISTART_KEY, num_starts=NUM_ATTEMPTS, draw=draw_ic
        ),
    )
    log_y, log_c = log_observables(nnx.merge(graphdef, result.x), p)
    loglik = (
        norm.logpdf(data_log_y, log_y, OBS_SD).sum()
        + norm.logpdf(data_log_c, log_c, OBS_SD).sum()
    )
    logprior = norm.logpdf(u, PRIOR_MEAN_U, PRIOR_SD_U).sum()
    ld = loglik + logprior
    return jnp.where(result.multi_start.accepted & jnp.isfinite(ld), ld, -jnp.inf)


# The chain initializes at the pseudotrue u (a feasible point where the warm start
# is exact) rather than the dispersed prior mean, so the first NUTS state cannot hit
# the -inf gate; warmup forgets the initialization.
u_init = jnp.array(
    [
        jnp.log(P_TRUE.z_0),
        jnp.log(P_TRUE.g),
        logit(P_TRUE.beta),
        logit(P_TRUE.delta),
        jnp.log(P_TRUE.sigma),
    ]
)
probe = solver.solve(
    theta_star_0,
    args,
    p=to_params(PRIOR_MEAN_U),
    max_steps=SOLVE_STEPS,
    atol=SOLVE_ATOL,
    multi_start=MultiStart(key=MULTISTART_KEY, num_starts=NUM_ATTEMPTS, draw=draw_ic),
)
print(
    f"\nMultiStart solve at the dispersed prior mean:"
    f" accepted={bool(probe.multi_start.accepted)}"
    f" on attempt {int(probe.multi_start.attempt)}"
    f" of {int(probe.multi_start.attempts_run)} run ({int(probe.steps)} steps)"
)

value_and_grad = jax.jit(jax.value_and_grad(logdensity_fn))
t0 = time.perf_counter()
ld_0, grad_0 = jax.block_until_ready(value_and_grad(u_init))
t1 = time.perf_counter()
jax.block_until_ready(value_and_grad(u_init))
t2 = time.perf_counter()
print(f"value+grad: compile+run {t1 - t0:.1f}s, steady state {t2 - t1:.3f}s/eval")
print(f"log density at chain init: {float(ld_0):.2f}")
print(f"gradient finite: {bool(jnp.all(jnp.isfinite(grad_0)))}")

print(f"\nrunning window adaptation ({NUM_WARMUP} steps)...")
warmup = blackjax.window_adaptation(
    blackjax.nuts,
    logdensity_fn,
    is_mass_matrix_diagonal=False,  # dense mass matrix
    target_acceptance_rate=0.8,  # the NUTS standard
    max_num_doublings=MAX_DOUBLINGS,
)
t0 = time.perf_counter()
(state, nuts_params), _ = warmup.run(warmup_key, u_init, num_steps=NUM_WARMUP)
jax.block_until_ready(state.position)
print(f"window adaptation: {time.perf_counter() - t0:.1f}s (includes compile)")
print(f"adapted step size: {float(nuts_params['step_size']):.4f}")
print(
    f"inverse mass matrix shape: {nuts_params['inverse_mass_matrix'].shape} (dense = 2-D)"
)

# nuts_params already carries the max_num_doublings passed to window_adaptation
nuts = blackjax.nuts(logdensity_fn, **nuts_params)


def draw(state, key):
    state, info = nuts.step(key, state)
    return state, (
        state.position,
        info.acceptance_rate,
        info.is_divergent,
        info.num_integration_steps,
    )


print(f"sampling {NUM_DRAWS} draws...")
t0 = time.perf_counter()
_, (positions, acceptance, divergent, leapfrogs) = jax.lax.scan(
    draw, state, jax.random.split(sample_key, NUM_DRAWS)
)
jax.block_until_ready(positions)
dt = time.perf_counter() - t0
print(f"sampling: {dt:.1f}s ({dt / NUM_DRAWS:.2f}s/draw, includes compile)")

posterior = jax.vmap(to_params)(positions)
ess = blackjax.diagnostics.effective_sample_size(
    positions[None], chain_axis=0, sample_axis=1
)
print(
    f"\naverage acceptance: {float(acceptance.mean()):.3f}"
    f"   divergences: {int(divergent.sum())}/{NUM_DRAWS}"
)
# Leapfrogs per draw vs the 2^MAX_DOUBLINGS-1 cap: at the cap the trajectory was truncated
# before its U-turn, so mixing would improve with a larger MAX_DOUBLINGS.
print(
    f"leapfrogs/draw: mean {float(leapfrogs.mean()):.1f} max {int(leapfrogs.max())}"
    f" (cap {2**MAX_DOUBLINGS - 1}); at cap {int((leapfrogs >= 2**MAX_DOUBLINGS - 1).sum())}/{NUM_DRAWS}"
)


# How the internal solve fared across the draws: attempt 0 = the warm start won, >0 = a
# retry rescued it (a warm-start-only solve would have gated those draws to -inf).
def solve_at(u):
    r = solver.solve(
        theta_star_0,
        args,
        p=to_params(u),
        max_steps=SOLVE_STEPS,
        atol=SOLVE_ATOL,
        multi_start=MultiStart(
            key=MULTISTART_KEY, num_starts=NUM_ATTEMPTS, draw=draw_ic
        ),
    )
    return r.multi_start.attempt


attempt = jax.jit(jax.vmap(solve_at))(positions)
print(
    f"internal solve: warm start (attempt 0) won {int((attempt == 0).sum())}/{NUM_DRAWS},"
    f" a retry won {int((attempt > 0).sum())}"
)
# ESS/s uses the sampling wall-clock dt; the NUTS kernel is already compiled from warmup,
# so dt is essentially steady-state (compile is a couple of seconds over the whole scan).
print("posterior mean +/- sd vs pseudotrue (ESS, ESS/s over the sampling phase):")
for i, name in enumerate(("z_0", "g", "beta", "delta", "sigma")):
    draws = getattr(posterior, name)
    print(
        f"  {name:5s} {float(draws.mean()):8.4f} +/- {float(draws.std()):6.4f}"
        f"   pseudotrue {float(getattr(P_TRUE, name)):.4f}"
        f"   ESS {float(ess[i]):5.0f} ({float(ess[i]) / dt:.1f}/s)"
    )
