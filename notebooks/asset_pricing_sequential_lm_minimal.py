import functools

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from flax import nnx
from jax.flatten_util import ravel_pytree

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

beta = 0.9
y_0 = 0.08
g = -0.1
c = 0.01

WIDTH = 32
SEED = 0
TRAIN_T_MAX = 29
TEST_T = 49
N_STEPS = 250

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


train_data = (t_train, y_train)


@jax.jit
def train_step(theta, damping):
    theta_flat, unravel = ravel_pytree(theta)

    def residual_flat(th):
        return jnp.ravel(residual_fn(unravel(th), train_data))

    r, pullback = jax.vjp(residual_flat, theta_flat)
    eye_m = jnp.eye(r.size)
    J = jax.vmap(lambda e: pullback(e)[0])(eye_m)
    gram = J @ J.T + damping * eye_m
    delta = -J.T @ jsl.solve(gram, r, assume_a="pos")
    loss_old = jnp.sum(r**2)
    loss_new = jnp.sum(residual_flat(theta_flat + delta) ** 2)
    improved = loss_new < loss_old
    theta_flat = jnp.where(improved, theta_flat + delta, theta_flat)
    damping = damping * jnp.where(improved, 0.5, 4.0)
    return unravel(theta_flat), damping, jnp.minimum(loss_old, loss_new)


damping = jnp.asarray(1e-3)
for step in range(N_STEPS):
    theta, damping, loss = train_step(theta, damping)
p = nnx.merge(graphdef, theta)

p_test = jax.vmap(p)(t_test)
p_f_test = H[0] + H[1] * y_test
euler_test = euler_residual(t_test, y_test, p)
rel_error = jnp.abs(p_test - p_f_test) / jnp.maximum(jnp.abs(p_f_test), 1e-12)

print(f"final loss: {float(loss):.3e}")
print(f"mean |Euler residual| test: {float(jnp.abs(euler_test).mean()):.3e}")
print(
    f"max rel error vs fundamental (train): {float(rel_error[: TRAIN_T_MAX + 1].max()):.3e}"
)
print(
    f"transversality |beta^T p(T)| at T=200: {float(jnp.abs(beta**200.0 * p(jnp.asarray(200.0)))):.3e}"
)
