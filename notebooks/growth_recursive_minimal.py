import functools

import jax
import jax.numpy as jnp
from flax import nnx
from nlls_gram import LevenbergMarquardt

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
TVC_T = 200  # long horizon for the transversality diagnostic
N_STEPS = 600  # Levenberg–Marquardt iterations


def production(z, k):
    return z * (k / z) ** alpha


def mpk(z, k):  # f'(k)
    return alpha * (k / z) ** (alpha - 1.0)


# Floored at 1e-12: the log-ratio residual needs a strictly positive argument on
# infeasible trial steps.
def consumption(z, k, k_next):
    return jnp.maximum(production(z, k) + (1.0 - delta) * k - k_next, 1e-12)


# Detrended steady state: beta (1 - delta + f'(kappa_ss)) = (1+g)^sigma.
mpk_ss = (1.0 + g) ** sigma / beta - (1.0 - delta)
kappa_ss = (mpk_ss / alpha) ** (1.0 / (alpha - 1.0))


# Single-period Euler residual, vmapped over a batch of states. The consumption Euler
# u'(c_t) = beta (1 - delta + f'(k')) u'(c'), i.e. in levels
#   c_t^{-sigma} = beta (1 - delta + f'(k')) c'^{-sigma},
# is imposed in log form so the residual is a well-scaled log-ratio that vanishes at the solution:
#   sigma log(c'/c_t) - log(beta (1 - delta + f'(k'))).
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


# Normalized positive transform: U(0) = U'(0) = 1 and U(x) in (0, inf).
def unit_softplus(raw):
    return jax.nn.softplus(2.0 * jnp.log(2.0) * raw) / jnp.log(2.0)


# Homothetic policy k'(z, k) = z * U(NN(log(k/z))).
class PolicyMLP(nnx.Module):
    def __init__(self, *, rngs: nnx.Rngs):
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
        h = jnp.atleast_1d(jnp.log(k / z))
        h = jax.nn.silu(self.l1(h))
        h = jax.nn.silu(self.l2(h))
        h = jax.nn.silu(self.l3(h))
        return z * unit_softplus(self.head(h)[0])


train_ics = jnp.array([[z_0, k_0]])
graphdef, theta = nnx.split(PolicyMLP(rngs=nnx.Rngs(SEED)), nnx.Param)


def residual_fn(theta):
    policy = nnx.merge(graphdef, theta)
    traj, _ = simulate(train_ics, TRAIN_T, policy)
    r = euler_residual(traj.reshape(-1, 2), policy)
    return r / jnp.sqrt(r.size)


solver = LevenbergMarquardt(residual_fn)
result = solver.solve(theta, max_steps=N_STEPS)
policy = nnx.merge(graphdef, result.x)

traj, _ = simulate(train_ics, TEST_T, policy)
euler = euler_residual(traj.reshape(-1, 2), policy)
kappa_settled = float(traj[0, -1, 1] / traj[0, -1, 0])

# Log transversality term at horizon T: T log beta - sigma log c_T + log k_{T+1} -> -inf.
_, final = simulate(train_ics, TVC_T, policy)
z_T, k_T = final[0, 0], final[0, 1]
k_Tp1 = policy(final[0])
log_tvc = (
    TVC_T * jnp.log(beta)
    - sigma * jnp.log(consumption(z_T, k_T, k_Tp1))
    + jnp.log(k_Tp1)
)

print(f"final loss: {float(result.info.loss):.3e}")
print(f"mean |Euler residual|: {float(jnp.abs(euler).mean()):.3e}")
print(f"log-TVC at t={TVC_T}: {float(log_tvc):.3f}   (should be << 0)")
print(f"settled kappa={kappa_settled:.4f}  (closed-form kappa_ss={kappa_ss:.4f})")
