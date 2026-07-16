import functools

import jax
import jax.numpy as jnp
from flax import nnx
from nlls_gram import UnderdeterminedLevenbergMarquardt

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

beta = 0.9  # discount factor
alpha = 1.0 / 3.0  # capital share in f(k) = k^alpha
delta = 0.1  # depreciation rate
sigma = 1.0  # CRRA curvature (sigma = 1 -> log utility)
k_0 = 0.4  # initial capital

WIDTH = 32  # hidden width of the capital network
SEED = 0
TRAIN_T_MAX = 29  # collocate the Euler equation on t = 0, 1, ..., 29
TEST_T = 50  # evaluate (and extrapolate) out to t = 50
N_STEPS = 250  # Levenberg–Marquardt iterations

t_train = jnp.arange(0, TRAIN_T_MAX + 1, dtype=jnp.float64)
t_test = jnp.arange(0, TEST_T + 1, dtype=jnp.float64)


def consumption(k_t, k_next):
    return k_t**alpha + (1.0 - delta) * k_t - k_next


# Closed-form steady-state capital: beta (1 - delta + alpha k_ss^(alpha-1)) = 1.
k_ss = (alpha / (1.0 / beta - (1.0 - delta))) ** (1.0 / (1.0 - alpha))


# Normalized positive transform: U(0) = U'(0) = 1 and U(x) in (0, inf).
def unit_softplus(raw):
    return jax.nn.softplus(2.0 * jnp.log(2.0) * raw) / jnp.log(2.0)


class CapitalMLP(nnx.Module):
    def __init__(self, scale, *, rngs: nnx.Rngs):
        self.scale = scale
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

    def __call__(self, t):
        h = jnp.atleast_1d(t)
        h = jnp.tanh(self.l1(h))
        h = jnp.tanh(self.l2(h))
        h = jnp.tanh(self.l3(h))
        return self.scale * unit_softplus(self.head(h)[0])


k_net = CapitalMLP(k_0, rngs=nnx.Rngs(SEED))
graphdef, theta = nnx.split(k_net, nnx.Param)


# Euler residual at one time t (second order: links k_t, k_{t+1}, k_{t+2}). The consumption
# Euler u'(c_t) = beta (1 - delta + f'(k_{t+1})) u'(c_{t+1}), i.e. in levels
#   c_t^{-sigma} = beta (1 - delta + f'(k_{t+1})) c_{t+1}^{-sigma},
# is imposed in log form so the residual is a well-scaled log-ratio that vanishes at the solution:
#   sigma log(c_{t+1}/c_t) - log(beta (1 - delta + f'(k_{t+1}))).
@functools.partial(jax.vmap, in_axes=(0, None))
def euler_residual(t, k):
    k_t = k(t)
    k_tp1 = k(t + 1.0)
    k_tp2 = k(t + 2.0)
    c_t = consumption(k_t, k_tp1)
    c_tp1 = consumption(k_tp1, k_tp2)
    mpk = alpha * k_tp1 ** (alpha - 1.0)
    return sigma * jnp.log(c_tp1 / c_t) - jnp.log(beta * (1.0 - delta + mpk))


# Stack the Euler rows with the initial-condition residual k(0) - k_0.
def residual_fn(theta):
    k = nnx.merge(graphdef, theta)
    euler = euler_residual(t_train, k)
    ic = k(jnp.asarray(0.0)) - k_0
    r = jnp.concatenate([euler, jnp.atleast_1d(ic)])
    return r / jnp.sqrt(r.size)


solver = UnderdeterminedLevenbergMarquardt(residual_fn)
result = solver.solve(theta, max_steps=N_STEPS)
k = nnx.merge(graphdef, result.x)

k_test = jax.vmap(k)(t_test)
euler_train = euler_residual(t_train, k)
euler_test = euler_residual(t_test, k)

# Log transversality term at t = 200: t log beta - sigma log c_t + log k_{t+1} -> -inf.
T_tvc = jnp.asarray(200.0)
c_tvc = consumption(k(T_tvc), k(T_tvc + 1.0))
log_tvc = T_tvc * jnp.log(beta) - sigma * jnp.log(c_tvc) + jnp.log(k(T_tvc + 1.0))

print(f"final loss: {float(result.info.loss):.3e}")
print(
    f"mean |Euler residual| train: {float(jnp.abs(euler_train).mean()):.3e}"
    f"   test: {float(jnp.abs(euler_test).mean()):.3e}"
)
print(f"log-TVC at t=200: {float(log_tvc):.3f}   (should be << 0)")
print(
    f"settled k at t={TEST_T}: {float(k_test[-1]):.4f}"
    f"   (closed-form k_ss={float(k_ss):.4f})"
)
