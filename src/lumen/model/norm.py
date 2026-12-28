"""RMSNorm layer for LUMEN."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx


class RMSNorm(nnx.Module):
    """Root Mean Square Layer Normalization computing variance in float32."""

    def __init__(self, dim: int, eps: float = 1e-6, *, rngs: nnx.Rngs) -> None:
        del rngs
        if dim <= 0:
            raise ValueError(f"RMSNorm dim must be positive, got {dim}")
        self.dim = dim
        self.eps = eps
        self.scale = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        orig_dtype = x.dtype
        x_f32 = x.astype(jnp.float32)
        variance = jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True)
        normed = x_f32 * jax.lax.rsqrt(variance + self.eps)
        scale = self.scale[...].astype(jnp.float32)
        return (normed * scale).astype(orig_dtype)
