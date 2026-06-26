import functools
import math

import jax
import jax.numpy as jnp
from flax import nnx
from nlls_gram import UnderdeterminedLevenbergMarquardt

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

beta = 0.9  # discount factor
alpha = 1.0 / 3.0  # capital share
delta = 0.1  # depreciation rate
sigma = 1.0  # CRRA curvature (sigma = 1 -> log utility)
g = 0.0  # productivity growth rate
z_0 = 1.0  # initial productivity
k_0 = 0.4  # initial capital

WIDTH = 32  # hidden width of the policy network
SEED = 0
TRAIN_T = 40  # horizon the Euler equation is collocated on
TEST_T = 50  # horizon for evaluation
TVC_T = 200  # long horizon for the transversality accept/retry check
N_STEPS = 600  # Levenberg–Marquardt iterations
N_ATTEMPTS = 3  # fresh re-inits if the transversality gate rejects a bubble


def production(z, k):
    return z * (k / z) ** alpha


def mpk(z, k):  # f'(k)
    return alpha * (k / z) ** (alpha - 1.0)


def consumption(z, k, k_next):
    return jnp.maximum(production(z, k) + (1.0 - delta) * k - k_next, 1e-12)


# Detrended steady state: beta (1 - delta + f'(kappa_ss)) = (1+g)^sigma.
mpk_ss = (1.0 + g) ** sigma / beta - (1.0 - delta)
kappa_ss = (mpk_ss / alpha) ** (1.0 / (alpha - 1.0))


# Homothetic policy k'(z, k) = z * k_scale * softplus(NN((kappa - kappa_0)/kappa_0)).
class PolicyMLP(nnx.Module):
    def __init__(self, k_scale, kappa_0, *, rngs: nnx.Rngs):
        self.k_scale = k_scale
        self.kappa_0 = kappa_0
        self.l1 = nnx.Linear(1, WIDTH, param_dtype=jnp.float64, rngs=rngs)
        self.l2 = nnx.Linear(WIDTH, WIDTH, param_dtype=jnp.float64, rngs=rngs)
        self.l3 = nnx.Linear(WIDTH, WIDTH, param_dtype=jnp.float64, rngs=rngs)
        self.head = nnx.Linear(
            WIDTH,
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


# Single-period Euler residual, vmapped over a batch of states.
@functools.partial(jax.vmap, in_axes=(0, None))
def euler_residual(state, policy):
    z, k = state[0], state[1]
    k_next = policy(state)
    z_next = (1.0 + g) * z
    k_next2 = policy(jnp.array([z_next, k_next]))
    c_t = consumption(z, k, k_next)
    c_next = consumption(z_next, k_next, k_next2)
    return sigma * jnp.log(c_next / c_t) - jnp.log(
        beta * (1.0 - delta + mpk(z_next, k_next))
    )


# Simulate the policy forward, vmapped over a batch of initial conditions.
@functools.partial(jax.vmap, in_axes=(0, None, None))
def simulate(state0, T, policy):
    def step(state, _):
        z = state[0]
        return jnp.array([(1.0 + g) * z, policy(state)]), state

    state_T, traj = jax.lax.scan(step, state0, None, length=T)
    return traj, state_T


# Log transversality (no-bubble) term at the horizon T: -> -inf for a converged solution,
# positive (or nan from a runaway) for a capital bubble.
def log_tvc(state0, T, policy):
    _, final = simulate(state0[None, :], T, policy)
    z_T, k_T = final[0, 0], final[0, 1]
    k_Tp1 = policy(final[0])
    c_T = consumption(z_T, k_T, k_Tp1)
    return float(T * jnp.log(beta) - sigma * jnp.log(c_T) + jnp.log(k_Tp1))


train_ics = jnp.array([[z_0, k_0]])
graphdef, _ = nnx.split(
    PolicyMLP(k_0 / math.log(2.0), k_0 / z_0, rngs=nnx.Rngs(SEED)), nnx.Param
)


def residual_fn(theta, _data):
    policy = nnx.merge(graphdef, theta)
    traj, _ = simulate(train_ics, TRAIN_T, policy)
    r = euler_residual(traj.reshape(-1, 2), policy)
    return r / jnp.sqrt(r.size)


solver = UnderdeterminedLevenbergMarquardt(residual_fn)


@jax.jit
def train_step(theta, lm_state):
    return solver.update(theta, lm_state, None)


# Solve, then check transversality ex post; a low Euler loss can still hide a capital
# bubble, so a flagged run is retried from a fresh initialization.
for attempt in range(N_ATTEMPTS):
    _, theta = nnx.split(
        PolicyMLP(k_0 / math.log(2.0), k_0 / z_0, rngs=nnx.Rngs(SEED + attempt)),
        nnx.Param,
    )
    lm_state = solver.init(jnp.float64)
    for _ in range(N_STEPS):
        theta, lm_state, info = train_step(theta, lm_state)
    policy = nnx.merge(graphdef, theta)
    tvc = log_tvc(jnp.array([z_0, k_0]), TVC_T, policy)
    if float(info.loss) < 1e-9 and math.isfinite(tvc) and tvc < 1.0:
        break

traj, _ = simulate(train_ics, TEST_T, policy)
euler = euler_residual(traj.reshape(-1, 2), policy)
kappa_settled = float(traj[0, -1, 1] / traj[0, -1, 0])

print(f"final loss: {float(info.loss):.3e}   (accepted on attempt {attempt + 1})")
print(f"mean |Euler residual|: {float(jnp.abs(euler).mean()):.3e}")
print(f"log-TVC at t={TVC_T}: {tvc:.3f}   (should be << 0)")
print(f"settled kappa={kappa_settled:.4f}  (closed-form kappa_ss={kappa_ss:.4f})")
