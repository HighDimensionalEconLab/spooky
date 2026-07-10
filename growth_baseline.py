from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from flax import struct
from nlls_gram import UnderdeterminedLevenbergMarquardt

# Detrended economics (kappa = k/z) and the shooting-method reference solution, shared across the
# growth solvers. `p` is any structural-parameters object exposing alpha, beta, delta, g, sigma, a,
# b1, b2, kappa_thr (and hashable by value, to key the lru_cache below).


# Detrended production fhat(kappa) = a max(kappa^alpha, b1 kappa^alpha - b2).
def fhat(kappa, p):
    base = kappa**p.alpha
    return p.a * jnp.maximum(base, p.b1 * base - p.b2)


def fhat_k(kappa, p):  # detrended marginal product, kinked at kappa = kappa_thr
    base = p.a * p.alpha * kappa ** (p.alpha - 1.0)
    return jnp.where(kappa > p.kappa_thr, p.b1 * base, base)


# Detrended resource constraint c~ = fhat(kappa) + (1-delta)kappa - (1+g)kappa'.
def c_tilde(kappa, kappa_next, p):
    return jnp.maximum(
        fhat(kappa, p) + (1.0 - p.delta) * kappa - (1.0 + p.g) * kappa_next, 1e-12
    )


# Detrended Euler residual.
def euler_det(kappa, kappa_next, kappa_next2, p):
    c_t = c_tilde(kappa, kappa_next, p)
    c_next = c_tilde(kappa_next, kappa_next2, p)
    fhat_k_next = fhat_k(kappa_next, p)
    return p.sigma * jnp.log((1.0 + p.g) * c_next / c_t) - jnp.log(
        p.beta * (1.0 - p.delta + fhat_k_next)
    )


# Endpoint pins of the two-point problem (each shape (1,), in the solve dtype).
@struct.dataclass
class ShootingArgs:
    kappa_0: jax.Array
    kappa_ss: jax.Array


# Euler rows on the interior nodes; euler_det is elementwise, so slice instead of vmap.
def shooting_residual(interior, args, p):
    path = jnp.concatenate([args.kappa_0, interior, args.kappa_ss])
    return euler_det(path[:-2], path[1:-1], path[2:], p)


shooting_solver = UnderdeterminedLevenbergMarquardt(
    shooting_residual, init_damping=1e-3, geodesic_acceleration=False
)


# One compilation per grid size n, shared across every (p, kappa_0, kappa_ss).
@jax.jit
def shooting_step(x, state, args, p):
    return shooting_solver.update(x, state, args, p=p)


# Shooting-method baseline in detrended kappa-space: solve the deterministic Euler two-point problem
# from kappa_0 to the steady state kappa_ss with an underdetermined LM solver, returning the optimal
# path (n+1 points) and its final residual loss. lru_cached on p, so repeated ICs across seeds reuse
# the solve.
@functools.lru_cache(maxsize=None)
def shooting_baseline(p, kappa_0, kappa_ss, n, use_float64):
    # Detrended kappa-space.
    dtype = jnp.float64 if use_float64 else jnp.float32
    args = ShootingArgs(
        kappa_0=jnp.array([kappa_0], dtype=dtype),
        kappa_ss=jnp.array([kappa_ss], dtype=dtype),
    )
    x = jnp.linspace(kappa_0, kappa_ss, n + 1, dtype=dtype)[1:-1]
    state = shooting_solver.init(x, args, p=p)
    for _ in range(400):
        x, state, info = shooting_step(x, state, args, p)
        loss = float(info.loss)
        if loss < 1e-22:
            break
    path = jnp.concatenate(
        [jnp.array([kappa_0], dtype=dtype), x, jnp.array([kappa_ss], dtype=dtype)]
    )
    return np.asarray(path), loss


# Re-trended shooting baseline over a set of test ICs, as a (trajectory, t)-indexed DataFrame.
# Each IC shoots from its kappa_0 to its target steady state; the detrended path is re-trended onto
# (z, k) with z_t = z_0 (1+g)^t. The full baseline_T path is returned -- its kappa/kappa_next columns
# feed a detrended-policy plot, and the (z, k) columns can be trimmed to a test horizon by the
# caller -- together with the worst-case shooting loss across the ICs.
def shooting_baseline_df(kappa_0s, targets, z_0, p, n, use_float64):
    g = float(p.g)
    pieces, losses = [], []
    for trajectory, (kappa_0, kappa_ss) in enumerate(zip(kappa_0s, targets)):
        kappa_path, loss = shooting_baseline(
            p, float(kappa_0), float(kappa_ss), n, use_float64
        )
        kappa = kappa_path[:-1]
        kappa_next = kappa_path[1:]
        z = z_0 * (1.0 + g) ** np.arange(len(kappa))
        c_tilde_path = c_tilde(kappa, kappa_next, p)
        pieces.append(
            pd.DataFrame(
                {
                    "trajectory": trajectory,
                    "t": np.arange(len(kappa)),
                    "kappa": kappa,
                    "kappa_next": kappa_next,
                    "k": z * kappa,
                    "k_next": (1.0 + g) * z * kappa_next,
                    "c": z * np.asarray(c_tilde_path),
                    "mpk": np.asarray(fhat_k(kappa, p)),
                }
            )
        )
        losses.append(loss)
    return pd.concat(pieces, ignore_index=True), float(np.max(losses))
