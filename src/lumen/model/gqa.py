"""Grouped-Query Attention with QK-Norm, 1D/2D MRoPE, and packed-document causal masking."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import LumenConfig
from lumen.model.norm import RMSNorm
from lumen.model.rope import apply_mrope


class GQAAttention(nnx.Module):
    """4:1 (configurable) Grouped-Query Attention with per-head QK-Norm and MRoPE."""

    def __init__(self, cfg: LumenConfig, *, rngs: nnx.Rngs) -> None:
        self.d_model = cfg.d_model
        self.num_heads = cfg.attention.num_heads
        self.num_kv_heads = cfg.attention.num_kv_heads
        self.head_dim = self.d_model // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rope_theta = cfg.attention.rope_theta
        kv_dim = self.num_kv_heads * self.head_dim

        self.q_proj = nnx.Linear(self.d_model, self.d_model, use_bias=False, rngs=rngs)
        self.k_proj = nnx.Linear(self.d_model, kv_dim, use_bias=False, rngs=rngs)
        self.v_proj = nnx.Linear(self.d_model, kv_dim, use_bias=False, rngs=rngs)
        self.o_proj = nnx.Linear(self.d_model, self.d_model, use_bias=False, rngs=rngs)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, rngs=rngs)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        pos_ids: jax.Array,
        doc_ids: jax.Array | None = None,
    ) -> jax.Array:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"Expected x of shape (B, T, {self.d_model}), got {x.shape}")
        b, t, _ = x.shape
        if doc_ids is not None and doc_ids.shape != (b, t):
            raise ValueError(f"Expected doc_ids of shape ({b}, {t}), got {doc_ids.shape}")

        orig_dtype = x.dtype
        q = self.q_proj(x).reshape(b, t, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(b, t, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_mrope(q, k, pos_ids, theta=self.rope_theta)

        if self.num_kv_groups > 1:
            k = jnp.repeat(k, self.num_kv_groups, axis=2)
            v = jnp.repeat(v, self.num_kv_groups, axis=2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = jnp.einsum("bthd,bshd->bhts", q.astype(jnp.float32), k.astype(jnp.float32)) * scale

        idx = jnp.arange(t)
        causal_mask = idx[:, None] >= idx[None, :]
        if doc_ids is not None:
            doc_mask = doc_ids[:, :, None] == doc_ids[:, None, :]
            mask = causal_mask[None, None, :, :] & doc_mask[:, None, :, :]
        else:
            mask = causal_mask[None, None, :, :]

        scores = jnp.where(mask, scores, -jnp.inf)
        attn_weights = jax.nn.softmax(scores, axis=-1)
        out = jnp.einsum("bhts,bshd->bthd", attn_weights, v.astype(jnp.float32))
        out = out.reshape(b, t, self.d_model).astype(orig_dtype)
        return self.o_proj(out).astype(orig_dtype)
