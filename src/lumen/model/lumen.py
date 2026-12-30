"""Full LUMEN 3:1 hybrid Gated DeltaNet + GQA + Modality-Aware MoE model and loss."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import ComputeDtype, LumenConfig
from lumen.model.deltanet import GatedDeltaNet
from lumen.model.gqa import GQAAttention
from lumen.model.moe import ModalityAwareMoE, SwiGLU
from lumen.model.mtp import MTPHead
from lumen.model.norm import RMSNorm
from lumen.model.vision import NativeVisionStem


def _resolve_jnp_dtype(name: ComputeDtype) -> jnp.dtype:
    if name == "float16":
        return jnp.dtype(jnp.float16)
    if name == "bfloat16":
        return jnp.dtype(jnp.bfloat16)
    return jnp.dtype(jnp.float32)


class LumenBlock(nnx.Module):
    """Single Pre-Norm LUMEN transformer block (DeltaNet/GQA mixer + Dense/MoE FFN)."""

    def __init__(self, cfg: LumenConfig, layer_idx: int, *, rngs: nnx.Rngs) -> None:
        if layer_idx < 0 or layer_idx >= cfg.num_layers:
            raise ValueError(f"layer_idx ({layer_idx}) out of range [0, {cfg.num_layers})")
        self.layer_idx = layer_idx

        if cfg.arch_mode == "hybrid_moe":
            is_gqa = layer_idx > 0 and (layer_idx % cfg.gqa_interval == cfg.gqa_interval - 1)
        else:
            is_gqa = True
        self.is_gqa = is_gqa
        self.mixer: GQAAttention | GatedDeltaNet = (
            GQAAttention(cfg, rngs=rngs) if is_gqa else GatedDeltaNet(cfg, rngs=rngs)
        )

        self.is_moe = layer_idx > 0 and cfg.arch_mode != "dense"
        self.ffn: ModalityAwareMoE | SwiGLU = (
            ModalityAwareMoE(cfg, rngs=rngs)
            if self.is_moe
            else SwiGLU(cfg.d_model, cfg.moe.d_ff_dense, rngs=rngs)
        )

        self.mixer_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, rngs=rngs)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        pos_ids: jax.Array,
        is_vision: jax.Array,
        router_bias: jax.Array | None = None,
        doc_ids: jax.Array | None = None,
    ) -> tuple[jax.Array, jax.Array | None, jax.Array]:
        normed = self.mixer_norm(x)
        if isinstance(self.mixer, GQAAttention):
            mixer_out = self.mixer(normed, pos_ids, doc_ids=doc_ids)
        else:
            mixer_out = self.mixer(normed, doc_ids=doc_ids)
        x = x + mixer_out

        normed = self.ffn_norm(x)
        if isinstance(self.ffn, ModalityAwareMoE):
            bias = (
                router_bias
                if router_bias is not None
                else jnp.zeros((self.ffn.num_routed_experts,), dtype=jnp.float32)
            )
            moe_out = self.ffn(normed, is_vision, bias)
            x = x + moe_out.hidden
            return x, moe_out.expert_loads, moe_out.z_loss

        x = x + self.ffn(normed)
        return x, None, jnp.asarray(0.0, dtype=jnp.float32)


def _remat_block_call(
    block_def: nnx.GraphDef[LumenBlock],
    block_state: nnx.State,
    x_in: jax.Array,
    p_ids: jax.Array,
    vis: jax.Array,
    rb: jax.Array | None,
    d_ids: jax.Array | None,
) -> tuple[jax.Array, jax.Array | None, jax.Array]:
    def _run_block(
        bs: nnx.State,
        x: jax.Array,
        pos: jax.Array,
        is_vis: jax.Array,
        bias_in: jax.Array | None,
        docs: jax.Array | None,
    ) -> tuple[jax.Array, jax.Array | None, jax.Array]:
        return nnx.merge(block_def, bs)(x, pos, is_vis, router_bias=bias_in, doc_ids=docs)

    return jax.checkpoint(_run_block)(block_state, x_in, p_ids, vis, rb, d_ids)


class LumenOutput(NamedTuple):
    """Outputs from a :class:`LumenModel` forward pass."""

    logits: jax.Array
    mtp_logits: jax.Array | None
    expert_loads: jax.Array | None
    z_loss: jax.Array


class LumenModel(nnx.Module):
    """Full LUMEN multimodal hybrid architecture (supports hybrid_moe, dense, gqa_moe)."""

    def __init__(self, cfg: LumenConfig, *, rngs: nnx.Rngs) -> None:
        if cfg.mtp.num_steps not in (1, 2):
            raise ValueError(
                f"LumenModel supports mtp.num_steps in (1, 2), got {cfg.mtp.num_steps}"
            )
        self.cfg = cfg
        self.embed = nnx.Embed(
            num_embeddings=cfg.vocab_size,
            features=cfg.d_model,
            rngs=rngs,
        )
        self.lm_head: nnx.Linear | None = (
            None
            if cfg.tie_embeddings
            else nnx.Linear(cfg.d_model, cfg.vocab_size, use_bias=False, rngs=rngs)
        )
        self.vision_stem = NativeVisionStem(cfg, rngs=rngs)
        self.blocks = nnx.List([LumenBlock(cfg, i, rngs=rngs) for i in range(cfg.num_layers)])
        self.num_moe_layers = sum(1 for block in self.blocks if block.is_moe)
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps, rngs=rngs)
        self.mtp: MTPHead | None = MTPHead(cfg, rngs=rngs) if cfg.mtp.num_steps >= 2 else None

    def _project_logits(self, hidden: jax.Array) -> jax.Array:
        normed = self.final_norm(hidden)
        if self.lm_head is not None:
            return self.lm_head(normed)
        return self.embed.attend(normed)

    def __call__(
        self,
        input_ids: jax.Array,
        pos_ids: jax.Array,
        is_vision: jax.Array,
        router_biases: jax.Array | None = None,
        vision_embeds: jax.Array | None = None,
        doc_ids: jax.Array | None = None,
        images: jax.Array | None = None,
        vision_slot_indices: jax.Array | None = None,
    ) -> LumenOutput:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape (B, T), got {input_ids.shape}")
        b, t = input_ids.shape
        if is_vision.shape != (b, t):
            raise ValueError(f"Expected is_vision of shape ({b}, {t}), got {is_vision.shape}")
        if images is not None and vision_embeds is not None:
            raise ValueError("Cannot pass both images and vision_embeds simultaneously")
        if vision_embeds is not None and vision_embeds.shape != (b, t, self.cfg.d_model):
            raise ValueError(
                f"Expected vision_embeds of shape ({b}, {t}, {self.cfg.d_model}), "
                f"got {vision_embeds.shape}"
            )
        if images is not None:
            if images.ndim != 5 or images.shape[0] != b:
                raise ValueError(
                    f"Expected images of shape ({b}, M, H, W, C), got {images.shape}"
                )
            if vision_slot_indices is None:
                raise ValueError("vision_slot_indices must be provided when images is passed")
            if vision_slot_indices.shape != (b, t):
                raise ValueError(
                    f"Expected vision_slot_indices of shape ({b}, {t}), "
                    f"got {vision_slot_indices.shape}"
                )
        if router_biases is None and self.num_moe_layers > 0:
            router_biases = jnp.zeros(
                (self.num_moe_layers, self.cfg.moe.num_routed_experts),
                dtype=jnp.float32,
            )
        elif router_biases is not None and self.num_moe_layers > 0:
            expected_shape = (self.num_moe_layers, self.cfg.moe.num_routed_experts)
            if router_biases.shape != expected_shape:
                raise ValueError(
                    f"Expected router_biases of shape {expected_shape}, got {router_biases.shape}"
                )

        text_embeds = self.embed(input_ids)
        if images is not None and vision_slot_indices is not None:
            stem_images = (
                images.astype(_resolve_jnp_dtype(self.cfg.compute_dtype))
                if self.cfg.compute_dtype != "float32"
                else images
            )
            encoded_imgs = jax.vmap(self.vision_stem.encode_batch)(stem_images)
            flat_vis = encoded_imgs.reshape(b, -1, self.cfg.d_model)
            safe_indices = jnp.clip(
                vision_slot_indices.astype(jnp.int32), 0, flat_vis.shape[1] - 1
            )
            gathered_vis = jnp.take_along_axis(flat_vis, safe_indices[..., None], axis=1)
            input_embeds = jnp.where(
                is_vision.astype(jnp.bool_)[..., None],
                gathered_vis.astype(text_embeds.dtype),
                text_embeds,
            )
        elif vision_embeds is not None:
            input_embeds = jnp.where(
                is_vision.astype(jnp.bool_)[..., None],
                vision_embeds.astype(text_embeds.dtype),
                text_embeds,
            )
        else:
            input_embeds = text_embeds

        h = input_embeds
        loads_list: list[jax.Array] = []
        total_z_loss = jnp.asarray(0.0, dtype=jnp.float32)
        moe_idx = 0

        for block in self.blocks:
            if block.is_moe and router_biases is not None:
                bias: jax.Array | None = router_biases[moe_idx]
                moe_idx += 1
            else:
                bias = None
            if self.cfg.remat_blocks:
                block_def, block_state = nnx.split(block)
                h, loads, z_loss = _remat_block_call(
                    block_def, block_state, h, pos_ids, is_vision, bias, doc_ids
                )
            else:
                h, loads, z_loss = block(
                    h, pos_ids, is_vision, router_bias=bias, doc_ids=doc_ids
                )
            if loads is not None:
                loads_list.append(loads)
            total_z_loss = total_z_loss + z_loss

        expert_loads = jnp.stack(loads_list, axis=0) if loads_list else None
        logits = self._project_logits(h)

        if self.mtp is not None:
            next_token_embeds = jnp.concatenate(
                [input_embeds[:, 1:, :], jnp.zeros_like(input_embeds[:, :1, :])],
                axis=1,
            )
            if doc_ids is not None:
                same_next_doc = jnp.concatenate(
                    [doc_ids[:, 1:] == doc_ids[:, :-1], jnp.zeros((b, 1), dtype=jnp.bool_)],
                    axis=1,
                )
                next_token_embeds = jnp.where(
                    same_next_doc[..., None],
                    next_token_embeds,
                    jnp.zeros_like(next_token_embeds),
                )
            mtp_hidden = self.mtp(h, next_token_embeds, pos_ids, doc_ids=doc_ids)
            mtp_logits: jax.Array | None = self._project_logits(mtp_hidden)
        else:
            mtp_logits = None

        return LumenOutput(
            logits=logits,
            mtp_logits=mtp_logits,
            expert_loads=expert_loads,
            z_loss=total_z_loss,
        )


def _masked_cross_entropy(
    logits: jax.Array,
    target_ids: jax.Array,
    mask: jax.Array,
) -> jax.Array:
    log_probs = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
    target_log_probs = jnp.take_along_axis(log_probs, target_ids[..., None], axis=-1)[..., 0]
    nll = -target_log_probs
    w = mask.astype(jnp.float32)
    total_w = jnp.sum(w)
    safe_denom = jnp.where(total_w > 0.0, total_w, 1.0)
    return jnp.where(total_w > 0.0, jnp.sum(nll * w) / safe_denom, 0.0)


def compute_lumen_loss(
    output: LumenOutput,
    targets: jax.Array,
    loss_mask: jax.Array,
    cfg: LumenConfig,
    doc_ids: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute masked next-token CE, masked MTP (t+2) CE, and router z-loss."""
    ce_mask = loss_mask[:, 1:].astype(jnp.float32)
    if doc_ids is not None:
        ce_mask = ce_mask * (doc_ids[:, 1:] == doc_ids[:, :-1]).astype(jnp.float32)
    ce_loss = _masked_cross_entropy(output.logits[:, :-1, :], targets[:, 1:], ce_mask)

    if output.mtp_logits is not None:
        mtp_mask = loss_mask[:, 2:].astype(jnp.float32)
        if doc_ids is not None:
            same_doc_2 = (doc_ids[:, 1:-1] == doc_ids[:, :-2]) & (
                doc_ids[:, 2:] == doc_ids[:, :-2]
            )
            mtp_mask = mtp_mask * same_doc_2.astype(jnp.float32)
        mtp_loss = _masked_cross_entropy(
            output.mtp_logits[:, :-2, :],
            targets[:, 2:],
            mtp_mask,
        )
    else:
        mtp_loss = jnp.asarray(0.0, dtype=jnp.float32)

    z_loss = output.z_loss.astype(jnp.float32)
    total_loss = ce_loss + jnp.asarray(cfg.mtp.loss_weight, dtype=jnp.float32) * mtp_loss + z_loss

    metrics: dict[str, jax.Array] = {
        "ce_loss": ce_loss,
        "mtp_loss": mtp_loss,
        "z_loss": z_loss,
        "total_loss": total_loss,
    }
    return total_loss, metrics
