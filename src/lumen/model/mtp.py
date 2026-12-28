"""Multi-Token Prediction (MTP, k=2) head for LUMEN."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import LumenConfig
from lumen.model.gqa import GQAAttention
from lumen.model.moe import SwiGLU
from lumen.model.norm import RMSNorm


class MTPHead(nnx.Module):
    """Single-step lookahead head predicting token ``t+2`` from hidden ``t`` and embed ``t+1``."""

    def __init__(self, cfg: LumenConfig, *, rngs: nnx.Rngs) -> None:
        d = cfg.d_model
        self.d_model = d
        self.hidden_norm = RMSNorm(d, eps=cfg.rms_norm_eps, rngs=rngs)
        self.embed_norm = RMSNorm(d, eps=cfg.rms_norm_eps, rngs=rngs)
        self.proj = nnx.Linear(2 * d, d, use_bias=False, rngs=rngs)
        self.attn_norm = RMSNorm(d, eps=cfg.rms_norm_eps, rngs=rngs)
        self.attn = GQAAttention(cfg, rngs=rngs)
        self.ffn_norm = RMSNorm(d, eps=cfg.rms_norm_eps, rngs=rngs)
        self.ffn = SwiGLU(d, cfg.moe.d_ff_dense, rngs=rngs)

    def __call__(
        self,
        hidden: jax.Array,
        next_token_embeds: jax.Array,
        pos_ids: jax.Array,
        doc_ids: jax.Array | None = None,
    ) -> jax.Array:
        if hidden.ndim != 3 or hidden.shape[-1] != self.d_model:
            raise ValueError(f"Expected hidden of shape (B, T, {self.d_model}), got {hidden.shape}")
        if next_token_embeds.shape != hidden.shape:
            raise ValueError(
                f"Expected next_token_embeds of shape {hidden.shape}, got {next_token_embeds.shape}"
            )

        h = jnp.concatenate(
            [self.hidden_norm(hidden), self.embed_norm(next_token_embeds)],
            axis=-1,
        )
        h = self.proj(h)
        h = h + self.attn(self.attn_norm(h), pos_ids, doc_ids=doc_ids)
        h = h + self.ffn(self.ffn_norm(h))
        return h
