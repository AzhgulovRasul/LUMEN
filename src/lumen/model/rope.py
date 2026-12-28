"""1D/2D Multimodal Rotary Position Embeddings (MRoPE) for LUMEN."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _rotate_pairs(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    x_even = x_f32[..., 0::2]
    x_odd = x_f32[..., 1::2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    out = jnp.stack([rot_even, rot_odd], axis=-1).reshape(x.shape)
    return out.astype(orig_dtype)


def apply_mrope(
    q: jax.Array,
    k: jax.Array,
    pos_ids: jax.Array,
    theta: float = 10000.0,
) -> tuple[jax.Array, jax.Array]:
    """Apply 1D/2D MRoPE to query and key tensors.

    Args:
        q: Query tensor of shape ``(B, T, H_q, D)`` with ``D % 4 == 0``.
        k: Key tensor of shape ``(B, T, H_kv, D)`` with ``D == q.shape[-1]``.
        pos_ids: Integer or float position IDs of shape ``(B, T, 2)``.
            Use ``(t, t)`` for 1D text tokens and ``(row, col)`` for 2D vision patches.
            The first half of ``D`` is rotated by ``pos_ids[..., 0]`` and the second
            half by ``pos_ids[..., 1]``.
        theta: Rotary base frequency.

    Returns:
        Tuple ``(q_rot, k_rot)`` preserving input shapes and dtypes.
    """
    head_dim = q.shape[-1]
    if head_dim % 4 != 0:
        raise ValueError(f"MRoPE requires head_dim divisible by 4, got {head_dim}")
    if k.shape[-1] != head_dim:
        raise ValueError(f"q and k head_dim must match, got {head_dim} vs {k.shape[-1]}")
    if pos_ids.ndim != 3 or pos_ids.shape[-1] != 2:
        raise ValueError(f"pos_ids must have shape (B, T, 2), got {pos_ids.shape}")

    half_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, half_dim, 2, dtype=jnp.float32) / half_dim))

    pos_0 = pos_ids[..., 0].astype(jnp.float32)
    pos_1 = pos_ids[..., 1].astype(jnp.float32)
    angles_0 = pos_0[..., None] * inv_freq
    angles_1 = pos_1[..., None] * inv_freq
    angles = jnp.concatenate([angles_0, angles_1], axis=-1)  # (B, T, half_dim)

    cos = jnp.cos(angles)[:, :, None, :]
    sin = jnp.sin(angles)[:, :, None, :]

    return _rotate_pairs(q, cos, sin), _rotate_pairs(k, cos, sin)
