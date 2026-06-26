import functools

import jax
import jax.numpy as jnp
from flax import nnx
from nlls_gram import UnderdeterminedLevenbergMarquardt

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

beta = 0.9  # discount factor
y_0 = 0.08  # initial dividend
g = -0.1  # dividend growth rate
c = 0.01  # dividend drift

WIDTH = 32  # hidden width of the price network
SEED = 0
TRAIN_T_MAX = 29  # train on t = 0, 1, ..., 29
TEST_T = 49  # evaluate (and extrapolate) out to t = 49
N_STEPS = 250  # Levenberg–Marquardt iterations

# Closed-form fundamental price p_f(t) = H_0 + H_1 y(t), with (I - beta A)^T H = G.
A = jnp.array([[1.0, 0.0], [c, 1.0 + g]])
G_vec = jnp.array([0.0, 1.0])
H = jnp.linalg.solve((jnp.eye(2) - beta * A).T, G_vec)

y_bar = -c / g
t_train = jnp.arange(0, TRAIN_T_MAX + 1, dtype=jnp.float64)
t_test = jnp.arange(0, TEST_T + 1, dtype=jnp.float64)
y_train = y_bar + (1.0 + g) ** t_train * (y_0 - y_bar)
y_test = y_bar + (1.0 + g) ** t_test * (y_0 - y_bar)


class PriceMLP(nnx.Module):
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

    def __call__(self, t):
        h = jnp.atleast_1d(t)
        h = jnp.tanh(self.l1(h))
        h = jnp.tanh(self.l2(h))
        h = jnp.tanh(self.l3(h))
        return jax.nn.softplus(self.head(h)[0])


p = PriceMLP(rngs=nnx.Rngs(SEED))
graphdef, theta = nnx.split(p, nnx.Param)


@functools.partial(jax.vmap, in_axes=(0, 0, None))
def euler_residual(t, y, p):
    return y + beta * p(t + 1.0) - p(t)


def residual_fn(theta, data):
    t, y = data
    p = nnx.merge(graphdef, theta)
    r = euler_residual(t, y, p)
    return r / jnp.sqrt(r.size)


solver = UnderdeterminedLevenbergMarquardt(residual_fn)
train_data = (t_train, y_train)


@jax.jit
def train_step(theta, lm_state):
    return solver.update(theta, lm_state, train_data)


lm_state = solver.init(jnp.float64)
for step in range(N_STEPS):
    theta, lm_state, info = train_step(theta, lm_state)
p = nnx.merge(graphdef, theta)

p_test = jax.vmap(p)(t_test)
p_f_test = H[0] + H[1] * y_test
euler_test = euler_residual(t_test, y_test, p)
rel_error = jnp.abs(p_test - p_f_test) / jnp.maximum(jnp.abs(p_f_test), 1e-12)

print(f"final loss: {float(info.loss):.3e}")
print(f"mean |Euler residual| test: {float(jnp.abs(euler_test).mean()):.3e}")
print(
    f"max rel error vs fundamental (train): {float(rel_error[: TRAIN_T_MAX + 1].max()):.3e}"
)
print(
    f"transversality |beta^T p(T)| at T=200: {float(jnp.abs(beta**200.0 * p(jnp.asarray(200.0)))):.3e}"
)
