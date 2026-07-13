# Recursive growth organized like the production drivers: residual_fn(theta, args, p)
# is pure, with p the differentiable inputs (structural parameters + initial condition)
# and args the solver-inert pytrees; solver.solve binds one particular calibration.
import functools
import math

import jax
import jax.numpy as jnp
from flax import nnx
from nlls_gram import MultiStart, UnderdeterminedLevenbergMarquardt

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")


def production(z, k, p):
    return z * (k / z) ** p["alpha"]


def mpk(z, k, p):  # f'(k)
    return p["alpha"] * (k / z) ** (p["alpha"] - 1.0)


# No feasibility clamp: an infeasible trial step gives a NaN residual, which the LM
# rejects; clamping instead can mask universal infeasibility as log(c'/c) = log(1) = 0.
def consumption(z, k, k_next, p):
    return production(z, k, p) + (1.0 - p["delta"]) * k - k_next


# Log-form Euler residual sigma log(c'/c_t) - log(beta (1 - delta + f'(k'))), vmapped.
@functools.partial(jax.vmap, in_axes=(0, None, None))
def euler_residual(state, policy, p):
    z, k = state[0], state[1]
    k_next = policy(state)
    z_next = (1.0 + p["g"]) * z
    k_next2 = policy(jnp.array([z_next, k_next]))
    c_t = consumption(z, k, k_next, p)
    c_next = consumption(z_next, k_next, k_next2, p)
    return p["sigma"] * jnp.log(c_next / c_t) - jnp.log(
        p["beta"] * (1.0 - p["delta"] + mpk(z_next, k_next, p))
    )


# Simulate the policy forward from a batch of initial conditions.
@functools.partial(jax.vmap, in_axes=(0, None, None, None))
def simulate(state0, T, policy, p):
    def step(state, _):
        z = state[0]
        return jnp.array([(1.0 + p["g"]) * z, policy(state)]), state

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


# General policy k'(z, k) = z * kappa_scale * softplus(NN(inputs)) where the inputs are
# the detrended (kappa - kappa_0)/kappa_0 plus the raw (z - z_scale)/z_scale and
# (k - k_scale)/k_scale channels: nothing forces homogeneity -- the net can undo the
# z scaling -- so this is a generic positive policy that merely STARTS near the
# homothetic parameterization.
class GeneralPolicyMLP(nnx.Module):
    def __init__(
        self, width, kappa_scale, kappa_0, z_scale, k_scale, *, rngs: nnx.Rngs
    ):
        self.kappa_scale = kappa_scale
        self.kappa_0 = kappa_0
        self.z_scale = z_scale
        self.k_scale = k_scale
        self.l1 = nnx.Linear(3, width, param_dtype=jnp.float64, rngs=rngs)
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
        h = jnp.array(
            [
                (k / z - self.kappa_0) / self.kappa_0,
                (z - self.z_scale) / self.z_scale,
                (k - self.k_scale) / self.k_scale,
            ]
        )
        h = jax.nn.silu(self.l1(h))
        h = jax.nn.silu(self.l2(h))
        h = jax.nn.silu(self.l3(h))
        return z * self.kappa_scale * jax.nn.softplus(self.head(h)[0])


# Pure over (theta, args, p); the simulation starts from the initial condition in p.
# The scan horizon TRAIN_T must be a static Python int (a compile-time shape), so it
# cannot ride along as an args leaf -- jax would trace it.
def residual_fn(theta, args, p):
    policy = nnx.merge(args["graphdef"], theta)
    state_0 = jnp.array([p["z_0"], p["k_0"]])
    traj, _ = simulate(state_0[None, :], TRAIN_T, policy, p)
    r = euler_residual(traj.reshape(-1, 2), policy, p)
    return r / jnp.sqrt(r.size)


# One particular calibration: the structural parameters and the initial condition --
# the differentiable inputs.
p = {
    "alpha": 1.0 / 3.0,  # capital share
    "beta": 0.9,  # discount factor
    "delta": 0.1,  # depreciation rate
    "sigma": 1.0,  # CRRA curvature (sigma = 1 -> log utility)
    "g": 0.0,  # productivity growth rate
    "z_0": 1.0,  # initial productivity
    "k_0": 0.4,  # initial capital
}

WIDTH = 32  # hidden width of the policy network
SEED = 0
TRAIN_T = 40  # horizon the Euler equation is collocated on
TEST_T = 50  # horizon for evaluation
N_STEPS = 600  # Levenberg-Marquardt iterations

# Detrended steady state: beta (1 - delta + f'(kappa_ss)) = (1+g)^sigma.
mpk_ss = (1.0 + p["g"]) ** p["sigma"] / p["beta"] - (1.0 - p["delta"])
kappa_ss = (mpk_ss / p["alpha"]) ** (1.0 / (p["alpha"] - 1.0))

# k_scale / kappa_0 are pure normalization -- any reasonable positive values give the
# same trained policy -- so they stay out of the differentiable p.
graphdef, theta = nnx.split(
    HomotheticPolicyMLP(
        WIDTH, p["k_0"] / math.log(2.0), p["k_0"] / p["z_0"], rngs=nnx.Rngs(SEED)
    ),
    nnx.Param,
)
args = {"graphdef": graphdef}

solver = UnderdeterminedLevenbergMarquardt(residual_fn)
result = solver.solve(theta, args, p=p, max_steps=N_STEPS)
policy = nnx.merge(graphdef, result.x)

traj, _ = simulate(jnp.array([[p["z_0"], p["k_0"]]]), TEST_T, policy, p)
euler = euler_residual(traj.reshape(-1, 2), policy, p)
kappa_settled = float(traj[0, -1, 1] / traj[0, -1, 0])

print(f"final loss: {float(result.info.loss):.3e}")
print(f"mean |Euler residual|: {float(jnp.abs(euler).mean()):.3e}")
print(f"settled kappa={kappa_settled:.4f}  (closed-form kappa_ss={kappa_ss:.4f})")

# Experiment 1: solve for several initial conditions in ONE vmapped .solve (every lane
# starts from the same theta), simulate each solution in parallel, and watch the spread
# of the capital paths vanish: all initial conditions converge to the same steady state.
K_0S = jnp.linspace(0.2, 0.8, 5)


def solve_k0(k_0):
    return solver.solve(theta, args, p={**p, "k_0": k_0}, max_steps=N_STEPS).x


def simulate_k0(theta_k, k_0):
    policy_k = nnx.merge(graphdef, theta_k)
    traj_k, _ = simulate(jnp.array([[p["z_0"], k_0]]), TEST_T, policy_k, p)
    return traj_k[0, :, 1]


theta_stars = jax.vmap(solve_k0)(K_0S)
k_paths = jax.vmap(simulate_k0)(theta_stars, K_0S)
spread = k_paths.max(axis=0) - k_paths.min(axis=0)
print(f"\nmax - min of k_t across k_0 in [{K_0S[0]}, {K_0S[-1]}]:")
for t in (0, 5, 10, 20, TEST_T - 1):
    print(f"  t={t:2d}: {float(spread[t]):.2e}")

# Experiment 2: comparative statics THROUGH the solver. nn_long_run re-solves at a
# given p, simulates long enough to settle, and reads off the detrended steady-state
# ratios (kappa, c_tilde = c/z, R); closed_form_steady_state computes the same ratios
# analytically -- a pure steady-state calculation, no horizon anywhere. jax.jacobian
# differentiates both wrt every entry of p (the solver ships its own jvp/vjp rules).
LONG_T = 200


def nn_long_run(p):
    z_0, k_0, delta = p["z_0"], p["k_0"], p["delta"]
    theta_star = solver.solve(theta, args, p=p, max_steps=N_STEPS).x
    policy_star = nnx.merge(args["graphdef"], theta_star)
    _, final = simulate(jnp.array([[z_0, k_0]]), LONG_T, policy_star, p)
    z_T, k_T = final[0, 0], final[0, 1]
    c_T = consumption(z_T, k_T, policy_star(final[0]), p)
    R_T = 1.0 - delta + mpk(z_T, k_T, p)
    return {"kappa": k_T / z_T, "c_tilde": c_T / z_T, "R": R_T}


def closed_form_steady_state(p):
    alpha, beta, delta, sigma, g = (
        p["alpha"],
        p["beta"],
        p["delta"],
        p["sigma"],
        p["g"],
    )
    mpk_ss = (1.0 + g) ** sigma / beta - (1.0 - delta)
    kappa = (mpk_ss / alpha) ** (1.0 / (alpha - 1.0))
    c_tilde = kappa**alpha + (1.0 - delta) * kappa - (1.0 + g) * kappa
    return {"kappa": kappa, "c_tilde": c_tilde, "R": 1.0 - delta + mpk_ss}


nn_values, cf_values = nn_long_run(p), closed_form_steady_state(p)
print("\nsteady-state ratios (nn long simulation vs closed form):")
for out in ("kappa", "c_tilde", "R"):
    print(
        f"  {out:7s} nn={float(nn_values[out]):9.4f}   closed-form={float(cf_values[out]):9.4f}"
    )

d_nn, d_cf = jax.jacobian(nn_long_run)(p), jax.jacobian(closed_form_steady_state)(p)
for out in ("kappa", "c_tilde", "R"):
    print(f"d {out} / dp (nn vs closed form):")
    for name in p:
        print(
            f"  {name:6s} nn={float(d_nn[out][name]):9.4f}   closed-form={float(d_cf[out][name]):9.4f}"
        )

# Experiment 3: drop the hard-coded homotheticity. The same solver and residual_fn are
# reused -- only args["graphdef"] changes, since the architecture rides in args. The
# weaker inductive bias makes the occasional seed converge to a worse solve, so MultiStart
# retries fresh initializations; the solve sets no atol, so acceptance is loss-based.
graphdef_general, theta_general = nnx.split(
    GeneralPolicyMLP(
        WIDTH,
        (p["k_0"] / p["z_0"]) / math.log(2.0),
        p["k_0"] / p["z_0"],
        p["z_0"],
        p["k_0"],
        rngs=nnx.Rngs(SEED + 1),
    ),
    nnx.Param,
)


def draw_general(key, x_old, args_old):
    _, theta = nnx.split(
        GeneralPolicyMLP(
            WIDTH,
            (p["k_0"] / p["z_0"]) / math.log(2.0),
            p["k_0"] / p["z_0"],
            p["z_0"],
            p["k_0"],
            rngs=nnx.Rngs(key),
        ),
        nnx.Param,
    )
    return theta, args_old


result_general = solver.solve(
    theta_general,
    {"graphdef": graphdef_general},
    p=p,
    max_steps=N_STEPS,
    multi_start=MultiStart(
        key=jax.random.key(SEED),
        num_starts=5,
        draw=draw_general,
        accept=lambda key, r: r.info.loss < 1e-9,
    ),
)
attempt = int(result_general.multi_start.attempt) + 1
policy_general = nnx.merge(graphdef_general, result_general.x)

traj_general, _ = simulate(jnp.array([[p["z_0"], p["k_0"]]]), TEST_T, policy_general, p)
euler_general = euler_residual(traj_general.reshape(-1, 2), policy_general, p)
kappa_general = float(traj_general[0, -1, 1] / traj_general[0, -1, 0])

print(f"\ngeneral (non-homothetic) policy, accepted on attempt {attempt}:")
print(f"  final loss: {float(result_general.info.loss):.3e}")
print(f"  mean |Euler residual|: {float(jnp.abs(euler_general).mean()):.3e}")
print(f"  settled kappa={kappa_general:.4f}  (closed-form kappa_ss={kappa_ss:.4f})")
