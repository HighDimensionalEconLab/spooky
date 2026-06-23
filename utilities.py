from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import nnx

ACTIVATIONS = {
    "tanh": jnp.tanh,
    "silu": nnx.silu,
    "gelu": nnx.gelu,
    "relu": nnx.relu,
    "softplus": jax.nn.softplus,
    "identity": nnx.identity,
}


# Optimizer settings shared by the sequential drivers (gram-lm, adam, lbfgs).
# Intentionally has NO field defaults: each driver supplies its own defaults inline
# via an `OptimizerSettings(...)` instance in its signature, and jsonargparse merges
# partial overrides (CLI dicts or replication option dicts) over that instance.
@dataclass
class OptimizerSettings:
    max_epochs: int
    max_train_time: float
    train_steps_per_epoch: int
    train_loss_threshold: float
    num_attempts: int
    optimizer: str  # "gram-lm" | "adam" | "lbfgs"
    # LM settings
    init_damping: float
    damping_decrease: float
    damping_increase: float
    geodesic_acceleration: bool
    geodesic_acceptance_ratio: float
    # Adam settings
    lr: float
    decay_rate: float
    decay_steps: int
    adam_b1: float
    adam_b2: float
    # L-BFGS settings
    lbfgs_memory_size: int
    lbfgs_linesearch_steps: int


# Flexible sequential approximation shared across the sequential solvers (e.g.,
# asset pricing and growth). Maps a scalar input to a scalar output with a
# configurable architecture, activations, and output rescaling.
class SequentialMLP(nnx.Module):
    def __init__(
        self,
        *,
        width,
        depth,
        hidden_activation,
        last_activation,
        hidden_bias,
        last_bias,
        output_rescaling,
        output_scale=1.0,
        dtype,
        rngs: nnx.Rngs,
    ):
        self.hidden_activation = ACTIVATIONS[hidden_activation]
        self.last_activation = ACTIVATIONS[last_activation]
        self.output_rescaling = output_rescaling
        # Scales the raw output so the near-zero-init path sits at the problem's
        # natural level rather than at last_activation(0). Defaults to 1.0, which
        # leaves the output untouched (e.g., asset pricing).
        self.output_scale = output_scale

        # Setup the linear layers of the approximation, starting with the scalar input.
        self.layers = nnx.List(
            [
                nnx.Linear(
                    1,
                    width,
                    use_bias=hidden_bias,
                    dtype=dtype,
                    param_dtype=dtype,
                    rngs=rngs,
                )
            ]
        )
        for _ in range(depth - 1):
            self.layers.append(
                nnx.Linear(
                    width,
                    width,
                    use_bias=hidden_bias,
                    dtype=dtype,
                    param_dtype=dtype,
                    rngs=rngs,
                )
            )
        # Final layer is often special because you want control over the
        # affine (bias) term and its initialization.
        self.head = nnx.Linear(
            width,
            1,
            use_bias=last_bias,
            kernel_init=nnx.initializers.normal(1e-4),
            bias_init=nnx.initializers.zeros_init(),
            dtype=dtype,
            param_dtype=dtype,
            rngs=rngs,
        )
        # Add "learnable" parameters for the exponential and linear growth cases.
        if output_rescaling == "exponential":
            self.rescale_weight = nnx.Param(jnp.zeros((), dtype=dtype))
        elif output_rescaling == "linear":
            self.rescale_bias = nnx.Param(jnp.ones((), dtype=dtype))

    # Application of the approximation steps
    def __call__(self, t):
        h = jnp.atleast_1d(t)
        for lyr in self.layers:
            # apply linear transformation then nonlinear "activation"
            h = self.hidden_activation(lyr(h))

        # Apply a final nonlinear transformation (e.g., softplus or identity)
        raw = self.last_activation(self.head(h)[0])

        # For learning models with growth, use a "learned" exponential or linear
        # rescaling; output_scale sets the initial level for the modes that need
        # one, while the linear mode anchors its level through rescale_bias.
        if self.output_rescaling == "exponential":
            out = jnp.exp(self.rescale_weight.value * t) * self.output_scale * raw
        elif self.output_rescaling == "linear":
            out = t * raw + self.rescale_bias.value
        else:
            out = self.output_scale * raw
        return out
