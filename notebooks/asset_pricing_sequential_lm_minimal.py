import functools

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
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


# The price network is a plain dict of weights (no flax): three tanh hidden layers of
# width WIDTH plus a softplus head, Lecun-normal kernels (stddev 1/sqrt(fan_in)) and
# zero biases.
k1, k2, k3, k4 = jax.random.split(jax.random.key(SEED), 4)
theta = {
    "W_1": jax.random.normal(k1, (WIDTH, 1)),  # fan_in = 1
    "b_1": jnp.zeros(WIDTH),
    "W_2": jax.random.normal(k2, (WIDTH, WIDTH)) / jnp.sqrt(WIDTH),
    "b_2": jnp.zeros(WIDTH),
    "W_3": jax.random.normal(k3, (WIDTH, WIDTH)) / jnp.sqrt(WIDTH),
    "b_3": jnp.zeros(WIDTH),
    "W_head": jax.random.normal(k4, (1, WIDTH)) / jnp.sqrt(WIDTH),
    "b_head": jnp.zeros(1),
}


# The price p_theta(t): a pure function of the weight dict theta.
def price(theta, t):
    h = jnp.atleast_1d(t)
    h = jnp.tanh(theta["W_1"] @ h + theta["b_1"])
    h = jnp.tanh(theta["W_2"] @ h + theta["b_2"])
    h = jnp.tanh(theta["W_3"] @ h + theta["b_3"])
    return jax.nn.softplus(theta["W_head"] @ h + theta["b_head"])[0]


@functools.partial(jax.vmap, in_axes=(None, 0, 0))
def euler_residual(theta, t, y):
    return y + beta * price(theta, t + 1.0) - price(theta, t)


def residual_fn(theta, data):
    t, y = data
    r = euler_residual(theta, t, y)
    return r / jnp.sqrt(r.size)


train_data = (t_train, y_train)


@jax.jit
def train_step(theta, damping):
    theta_flat, unravel = ravel_pytree(theta)

    def residual_flat(th):
        return jnp.ravel(residual_fn(unravel(th), train_data))

    r, pullback = jax.vjp(residual_flat, theta_flat)
    eye_m = jnp.eye(r.size)
    J = jax.vmap(lambda e: pullback(e)[0])(eye_m)  # Jacobian rows from the VJP
    gram = J @ J.T + damping * eye_m  # damped Gram matrix (m x m)
    delta = -J.T @ jsl.solve(gram, r, assume_a="pos")  # Gauss-Newton step in the dual
    loss_old = jnp.sum(r**2)
    loss_new = jnp.sum(residual_flat(theta_flat + delta) ** 2)
    improved = loss_new < loss_old  # accept only if the step lowers the SSQ
    theta_flat = jnp.where(improved, theta_flat + delta, theta_flat)
    # loosen the damping on accept, tighten on reject
    damping = damping * jnp.where(improved, 0.5, 4.0)
    return unravel(theta_flat), damping, jnp.minimum(loss_old, loss_new)


damping = jnp.asarray(1e-3)
for step in range(N_STEPS):
    theta, damping, loss = train_step(theta, damping)

p_test = jax.vmap(price, in_axes=(None, 0))(theta, t_test)
p_f_test = H[0] + H[1] * y_test
euler_test = euler_residual(theta, t_test, y_test)
rel_error = jnp.abs(p_test - p_f_test) / jnp.maximum(jnp.abs(p_f_test), 1e-12)

print(f"final loss: {float(loss):.3e}")
print(f"mean |Euler residual| test: {float(jnp.abs(euler_test).mean()):.3e}")
print(
    f"max rel error vs fundamental (train): {float(rel_error[: TRAIN_T_MAX + 1].max()):.3e}"
)
print(
    f"transversality |beta^T p(T)| at T=200: {float(jnp.abs(beta**200.0 * price(theta, jnp.asarray(200.0)))):.3e}"
)
