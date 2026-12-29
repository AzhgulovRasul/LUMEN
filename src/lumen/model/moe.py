"""SwiGLU FFN and DeepSeek-V3 aux-loss-free modality-aware MoE for LUMEN."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import LumenConfig


class SwiGLU(nnx.Module):
    """Bias-free SwiGLU feed-forward network (3 * d_model * d_ff parameters)."""

    def __init__(self, d_model: int, d_ff: int, *, rngs: nnx.Rngs) -> None:
        if d_model <= 0:
            raise ValueError(f"SwiGLU d_model must be positive, got {d_model}")
        if d_ff <= 0:
            raise ValueError(f"SwiGLU d_ff must be positive, got {d_ff}")
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_gate = nnx.Linear(d_model, d_ff, use_bias=False, rngs=rngs)
        self.w_up = nnx.Linear(d_model, d_ff, use_bias=False, rngs=rngs)
        self.w_down = nnx.Linear(d_ff, d_model, use_bias=False, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        gate = self.w_gate(x)
        return self.w_down(
            jax.nn.silu(gate.astype(jnp.float32)).astype(gate.dtype) * self.w_up(x)
        )


class MoEOutput(NamedTuple):
    """Outputs from a ModalityAwareMoE forward pass."""

    hidden: jax.Array
    expert_loads: jax.Array
    z_loss: jax.Array


class ModalityAwareMoE(nnx.Module):
    """DeepSeek-V3 aux-loss-free MoE with static XLA-safe text/vision dispatch."""

    def __init__(self, cfg: LumenConfig, *, rngs: nnx.Rngs) -> None:
        d = cfg.d_model
        moe_cfg = cfg.moe
        num_routed = moe_cfg.num_routed_experts
        d_ff_exp = moe_cfg.d_ff_exp

        self.d_model = d
        self.num_routed_experts = num_routed
        self.top_k = moe_cfg.top_k
        self.d_ff_exp = d_ff_exp
        self.z_loss_weight = moe_cfg.z_loss_weight
        self.unified_router = moe_cfg.unified_router

        self.router_text = nnx.Linear(d, num_routed, use_bias=False, rngs=rngs)
        self.router_vision: nnx.Linear | None = (
            None
            if moe_cfg.unified_router
            else nnx.Linear(d, num_routed, use_bias=False, rngs=rngs)
        )

        d_shared_text = moe_cfg.num_shared_text_experts * d_ff_exp
        d_shared_vision = moe_cfg.num_shared_vision_experts * d_ff_exp
        self.shared_text: SwiGLU | None = (
            SwiGLU(d, d_shared_text, rngs=rngs) if d_shared_text > 0 else None
        )
        self.shared_vision: SwiGLU | None = (
            SwiGLU(d, d_shared_vision, rngs=rngs) if d_shared_vision > 0 else None
        )

        init_fn = jax.nn.initializers.lecun_normal(in_axis=-2, out_axis=-1)
        self.w_gate = nnx.Param(init_fn(rngs.params(), (num_routed, d, d_ff_exp), jnp.float32))
        self.w_up = nnx.Param(init_fn(rngs.params(), (num_routed, d, d_ff_exp), jnp.float32))
        self.w_down = nnx.Param(init_fn(rngs.params(), (num_routed, d_ff_exp, d), jnp.float32))

    def __call__(
        self,
        x: jax.Array,
        is_vision: jax.Array,
        router_bias: jax.Array,
    ) -> MoEOutput:
        orig_shape = x.shape
        orig_dtype = x.dtype
        is_vis_mask = is_vision.astype(jnp.bool_)[..., None]

        # Static XLA-safe modality-specific routing
        logits = (
            self.router_text(x)
            if self.router_vision is None
            else jnp.where(is_vis_mask, self.router_vision(x), self.router_text(x))
        )
        logits_f32 = logits.astype(jnp.float32)

        z_loss = jnp.asarray(self.z_loss_weight, dtype=jnp.float32) * jnp.mean(
            jnp.square(jax.scipy.special.logsumexp(logits_f32, axis=-1))
        )

        # Aux-loss-free top-k selection: bias affects only selection, not weights
        scores_raw = jax.nn.sigmoid(logits_f32)
        selection_scores = scores_raw + jax.lax.stop_gradient(router_bias.astype(jnp.float32))
        _, top_k_indices = jax.lax.top_k(selection_scores, self.top_k)

        top_k_weights = jnp.take_along_axis(scores_raw, top_k_indices, axis=-1)
        top_k_weights = top_k_weights / (jnp.sum(top_k_weights, axis=-1, keepdims=True) + 1e-8)

        # Flatten token dimensions for portable batched expert einsum
        x_flat = x.reshape(-1, self.d_model)
        idx_flat = top_k_indices.reshape(-1, self.top_k)
        w_flat = top_k_weights.reshape(-1, self.top_k)

        one_hot = jax.nn.one_hot(idx_flat, self.num_routed_experts, dtype=jnp.float32)
        expert_loads = jnp.mean(one_hot, axis=(0, 1))
        expert_weights = jnp.einsum("nk,nke->ne", w_flat, one_hot).astype(orig_dtype)

        w_gate = self.w_gate[...].astype(orig_dtype)
        w_up = self.w_up[...].astype(orig_dtype)
        w_down = self.w_down[...].astype(orig_dtype)

        gate = jnp.einsum("nd,edf->nef", x_flat, w_gate)
        up = jnp.einsum("nd,edf->nef", x_flat, w_up)
        expert_hidden = jax.nn.silu(gate.astype(jnp.float32)).astype(orig_dtype) * up
        expert_out = jnp.einsum("nef,efd->ned", expert_hidden, w_down)
        routed_out = jnp.einsum("ne,ned->nd", expert_weights, expert_out).reshape(orig_shape)

        # Static XLA-safe modality-specific shared experts
        shared_text_out = (
            self.shared_text(x) if self.shared_text is not None else jnp.zeros_like(x)
        )
        if self.shared_vision is not None:
            shared_out = jnp.where(is_vis_mask, self.shared_vision(x), shared_text_out)
        else:
            shared_out = shared_text_out

        hidden = routed_out + shared_out
        return MoEOutput(hidden=hidden, expert_loads=expert_loads, z_loss=z_loss)


def update_router_biases(
    router_bias: jax.Array,
    expert_loads: jax.Array,
    gamma: float,
) -> jax.Array:
    """Update aux-loss-free router biases based on observed expert load balance."""
    mean_load = jnp.mean(expert_loads, axis=-1, keepdims=True)
    return router_bias + gamma * jnp.sign(mean_load - expert_loads)
