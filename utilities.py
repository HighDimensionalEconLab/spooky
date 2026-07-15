from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from flax import nnx

ACTIVATIONS = {
    "tanh": jnp.tanh,
    "silu": nnx.silu,
    "gelu": nnx.gelu,
    "relu": nnx.relu,
    "softplus": jax.nn.softplus,
    "identity": nnx.identity,
}


# Positive output map normalized so f(0) = 1 and f'(0) = local_slope.
def unit_softplus(raw, local_slope=0.5):
    one = jnp.ones((), dtype=raw.dtype)
    bias = jnp.log(jnp.expm1(one))
    scale = jnp.asarray(local_slope, dtype=raw.dtype) / jax.nn.sigmoid(bias)
    return jax.nn.softplus(bias + scale * raw)


# Long-format DataFrame from a dict of same-shaped arrays: one row per element,
# index columns from np.indices (one per index name), one data column per key.
# `scalars` maps column name -> python scalar, or array indexed by the FIRST
# index (e.g. one value per frame), broadcast across that index's rows.
def long_df(tree, index_names, scalars=None):
    named = jax.device_get(dict(tree))
    shape = next(iter(named.values())).shape
    idx = np.indices(shape).reshape(len(index_names), -1)
    data = dict(zip(index_names, idx))
    for name, value in (scalars or {}).items():
        value = np.asarray(value)
        data[name] = (
            value[idx[0]] if value.ndim else np.broadcast_to(value, idx[0].shape)
        )
    data.update({name: arr.reshape(-1) for name, arr in named.items()})
    return pd.DataFrame(data)


# Gram-form Levenberg-Marquardt settings shared across solvers (override via opt_set).
@dataclass(frozen=True)
class OptimizerSettings:
    init_damping: float = 1e-5
    damping_decrease: float = 0.35
    damping_increase: float = 8.0
    geodesic_acceleration: bool = True
    geodesic_acceptance_ratio: float = 0.8


# MLP architecture / output settings for SequentialMLP (override via hc_set).
@dataclass(frozen=True)
class SequentialMLPSettings:
    mlp_width: int = 32
    mlp_depth: int = 3
    hidden_activation: str = "tanh"
    last_activation: str = "softplus"
    hidden_bias: bool = True
    last_bias: bool = True
    output_rescaling: str = "none"  # "none" | "exponential" | "linear"
    output_scale: float = 1.0


# Scalar-in / scalar-out MLP shared by the sequential solvers; built from a SequentialMLPSettings.
class SequentialMLP(nnx.Module):
    def __init__(self, settings: SequentialMLPSettings, *, dtype, rngs: nnx.Rngs):
        self.hidden_activation = ACTIVATIONS[settings.hidden_activation]
        self.last_activation = ACTIVATIONS[settings.last_activation]
        self.output_rescaling = settings.output_rescaling
        # Scales the raw output so the near-zero-init path sits at the problem's natural level.
        self.output_scale = settings.output_scale

        self.layers = nnx.List(
            [
                nnx.Linear(
                    1,
                    settings.mlp_width,
                    use_bias=settings.hidden_bias,
                    dtype=dtype,
                    param_dtype=dtype,
                    rngs=rngs,
                )
            ]
        )
        for _ in range(settings.mlp_depth - 1):
            self.layers.append(
                nnx.Linear(
                    settings.mlp_width,
                    settings.mlp_width,
                    use_bias=settings.hidden_bias,
                    dtype=dtype,
                    param_dtype=dtype,
                    rngs=rngs,
                )
            )
        # Small head kernel so the untrained output starts near last_activation(0) * output_scale.
        self.head = nnx.Linear(
            settings.mlp_width,
            1,
            use_bias=settings.last_bias,
            kernel_init=nnx.initializers.normal(1e-3),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )
        # Add "learnable" parameters for the exponential and linear growth cases.
        if settings.output_rescaling == "exponential":
            self.rescale_weight = nnx.Param(jnp.zeros((), dtype=dtype))
        elif settings.output_rescaling == "linear":
            self.rescale_bias = nnx.Param(jnp.ones((), dtype=dtype))

    def __call__(self, t):
        h = jnp.atleast_1d(t)
        for lyr in self.layers:
            h = self.hidden_activation(lyr(h))
        raw = self.last_activation(self.head(h)[0])

        # Learned exponential/linear rescaling for growth; output_scale sets the initial level.
        if self.output_rescaling == "exponential":
            out = jnp.exp(self.rescale_weight.value * t) * self.output_scale * raw
        elif self.output_rescaling == "linear":
            out = t * raw + self.rescale_bias.value
        else:
            out = self.output_scale * raw
        return out
