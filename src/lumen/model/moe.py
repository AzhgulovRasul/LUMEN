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

        # Token-drop-free sparse ragged_dot dispatch.
        # For 3D (B, T, D) inputs, vmap per-sequence sort/gather/scatter over the
        # batch axis and call ragged_dot_general with lhs_ragged_dimensions=[1] so
        # XLA SPMD keeps the batch axis sharded across devices without replicating
        # (B*T, D) or broadcasting expert weights across the batch dimension.
        if x.ndim == 3:
            b, t = orig_shape[0], orig_shape[1]
            if b == 0 or t == 0:
                z_loss = jnp.asarray(0.0, dtype=jnp.float32)
                expert_loads = jnp.zeros((self.num_routed_experts,), dtype=jnp.float32)
                routed_out = jnp.zeros(orig_shape, dtype=orig_dtype)
            else:
                def _prepare_one_seq(
                    x_seq: jax.Array,
                    idx_seq: jax.Array,
                    w_seq: jax.Array,
                ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                    idx_flat = idx_seq.reshape(-1)
                    w_flat = w_seq.reshape(-1)
                    token_indices = jnp.repeat(jnp.arange(t, dtype=jnp.int32), self.top_k)

                    order = jnp.argsort(idx_flat)
                    sorted_experts = idx_flat[order]
                    sorted_tokens = token_indices[order]
                    sorted_weights = w_flat[order]

                    group_sizes = jnp.bincount(
                        sorted_experts, length=self.num_routed_experts
                    ).astype(jnp.int32)
                    seq_loads = group_sizes.astype(jnp.float32) / max(t * self.top_k, 1)
                    x_sorted = x_seq[sorted_tokens]
                    return x_sorted, group_sizes, sorted_tokens, sorted_weights, seq_loads

                x_sorted, group_sizes, sorted_tokens, sorted_weights, seq_loads = jax.vmap(
                    _prepare_one_seq, in_axes=(0, 0, 0)
                )(x, top_k_indices, top_k_weights)
                expert_loads = jnp.mean(seq_loads, axis=0)

                w_gate = self.w_gate[...].astype(orig_dtype)
                w_up = self.w_up[...].astype(orig_dtype)
                w_down = self.w_down[...].astype(orig_dtype)

                rdn = jax.lax.RaggedDotDimensionNumbers(
                    dot_dimension_numbers=(((2,), (1,)), ((), ())),
                    lhs_ragged_dimensions=[1],
                    rhs_group_dimensions=[0],
                )
                gate = jax.lax.ragged_dot_general(
                    x_sorted,
                    w_gate,
                    group_sizes,
                    ragged_dot_dimension_numbers=rdn,
                    preferred_element_type=jnp.float32,
                )
                up = jax.lax.ragged_dot_general(
                    x_sorted,
                    w_up,
                    group_sizes,
                    ragged_dot_dimension_numbers=rdn,
                    preferred_element_type=jnp.float32,
                )
                expert_hidden = (jax.nn.silu(gate) * up).astype(orig_dtype)
                out_sorted = jax.lax.ragged_dot_general(
                    expert_hidden,
                    w_down,
                    group_sizes,
                    ragged_dot_dimension_numbers=rdn,
                    preferred_element_type=jnp.float32,
                )

                def _scatter_one_seq(
                    out_seq: jax.Array,
                    tokens_seq: jax.Array,
                    weights_seq: jax.Array,
                ) -> jax.Array:
                    return (
                        jnp.zeros((t, self.d_model), dtype=jnp.float32)
                        .at[tokens_seq]
                        .add(out_seq * weights_seq.astype(jnp.float32)[:, None])
                        .astype(orig_dtype)
                    )

                routed_out = jax.vmap(_scatter_one_seq, in_axes=(0, 0, 0))(
                    out_sorted, sorted_tokens, sorted_weights
                )
        else:
            x_flat = x.reshape(-1, self.d_model)
            n = x_flat.shape[0]
            if n == 0:
                z_loss = jnp.asarray(0.0, dtype=jnp.float32)
                expert_loads = jnp.zeros((self.num_routed_experts,), dtype=jnp.float32)
                routed_out = jnp.zeros(orig_shape, dtype=orig_dtype)
            else:
                idx_flat = top_k_indices.reshape(-1)
                w_flat = top_k_weights.reshape(-1)
                token_indices = jnp.repeat(jnp.arange(n, dtype=jnp.int32), self.top_k)

                order = jnp.argsort(idx_flat)
                sorted_experts = idx_flat[order]
                sorted_tokens = token_indices[order]
                sorted_weights = w_flat[order]

                group_sizes = jnp.bincount(
                    sorted_experts, length=self.num_routed_experts
                ).astype(jnp.int32)
                expert_loads = group_sizes.astype(jnp.float32) / max(n * self.top_k, 1)

                w_gate = self.w_gate[...].astype(orig_dtype)
                w_up = self.w_up[...].astype(orig_dtype)
                w_down = self.w_down[...].astype(orig_dtype)

                x_sorted = x_flat[sorted_tokens]
                gate = jax.lax.ragged_dot(
                    x_sorted, w_gate, group_sizes, preferred_element_type=jnp.float32
                )
                up = jax.lax.ragged_dot(
                    x_sorted, w_up, group_sizes, preferred_element_type=jnp.float32
                )
                expert_hidden = (jax.nn.silu(gate) * up).astype(orig_dtype)
                out_sorted = jax.lax.ragged_dot(
                    expert_hidden, w_down, group_sizes, preferred_element_type=jnp.float32
                )

                routed_out = (
                    jnp.zeros((n, self.d_model), dtype=jnp.float32)
                    .at[sorted_tokens]
                    .add(out_sorted * sorted_weights.astype(jnp.float32)[:, None])
                    .astype(orig_dtype)
                    .reshape(orig_shape)
                )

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
