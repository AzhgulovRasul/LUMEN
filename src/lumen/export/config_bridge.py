"""Bidirectional conversion between ``LumenConfig`` and standalone ``LumenHFConfig``."""

from __future__ import annotations

from typing import cast

from lumen.config import (
    ArchitectureMode,
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    VisionConfig,
)
from lumen.export.hf_files.configuration_lumen import LumenHFConfig


def lumen_config_to_hf_config(cfg: LumenConfig) -> LumenHFConfig:
    """Convert a JAX :class:`LumenConfig` into a standalone :class:`LumenHFConfig`."""
    return LumenHFConfig(
        arch_mode=cfg.arch_mode,
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        num_hidden_layers=cfg.num_layers,
        gqa_interval=cfg.gqa_interval,
        tie_word_embeddings=cfg.tie_embeddings,
        rms_norm_eps=cfg.rms_norm_eps,
        max_position_embeddings=cfg.max_seq_len,
        vision_patch_size=cfg.vision.patch_size,
        vision_merge_size=cfg.vision.merge_size,
        vision_max_tokens=cfg.vision.max_tokens,
        vision_in_channels=cfg.vision.in_channels,
        moe_num_routed_experts=cfg.moe.num_routed_experts,
        moe_num_shared_text_experts=cfg.moe.num_shared_text_experts,
        moe_num_shared_vision_experts=cfg.moe.num_shared_vision_experts,
        moe_top_k=cfg.moe.top_k,
        moe_d_ff_exp=cfg.moe.d_ff_exp,
        moe_d_ff_dense=cfg.moe.d_ff_dense,
        moe_z_loss_weight=cfg.moe.z_loss_weight,
        moe_unified_router=cfg.moe.unified_router,
        deltanet_num_heads=cfg.deltanet.num_heads,
        deltanet_chunk_size=cfg.deltanet.chunk_size,
        deltanet_conv_kernel_size=cfg.deltanet.conv_kernel_size,
        attention_num_heads=cfg.attention.num_heads,
        attention_num_kv_heads=cfg.attention.num_kv_heads,
        rope_theta=cfg.attention.rope_theta,
        mtp_num_steps=cfg.mtp.num_steps,
        mtp_loss_weight=cfg.mtp.loss_weight,
    )


def hf_config_to_lumen_config(hf_cfg: LumenHFConfig) -> LumenConfig:
    """Convert a :class:`LumenHFConfig` back into a validated :class:`LumenConfig`."""
    return LumenConfig(
        arch_mode=cast(ArchitectureMode, hf_cfg.arch_mode),
        vocab_size=int(hf_cfg.vocab_size),
        d_model=int(hf_cfg.hidden_size),
        num_layers=int(hf_cfg.num_hidden_layers),
        gqa_interval=int(hf_cfg.gqa_interval),
        tie_embeddings=bool(hf_cfg.tie_word_embeddings),
        rms_norm_eps=float(hf_cfg.rms_norm_eps),
        max_seq_len=int(hf_cfg.max_position_embeddings),
        vision=VisionConfig(
            patch_size=int(hf_cfg.vision_patch_size),
            merge_size=int(hf_cfg.vision_merge_size),
            max_tokens=int(hf_cfg.vision_max_tokens),
            in_channels=int(hf_cfg.vision_in_channels),
        ),
        moe=MoEConfig(
            num_routed_experts=int(hf_cfg.moe_num_routed_experts),
            num_shared_text_experts=int(hf_cfg.moe_num_shared_text_experts),
            num_shared_vision_experts=int(hf_cfg.moe_num_shared_vision_experts),
            top_k=int(hf_cfg.moe_top_k),
            d_ff_exp=int(hf_cfg.moe_d_ff_exp),
            d_ff_dense=int(hf_cfg.moe_d_ff_dense),
            z_loss_weight=float(hf_cfg.moe_z_loss_weight),
            unified_router=bool(hf_cfg.moe_unified_router),
        ),
        deltanet=DeltaNetConfig(
            num_heads=int(hf_cfg.deltanet_num_heads),
            chunk_size=int(hf_cfg.deltanet_chunk_size),
            conv_kernel_size=int(hf_cfg.deltanet_conv_kernel_size),
        ),
        attention=AttentionConfig(
            num_heads=int(hf_cfg.attention_num_heads),
            num_kv_heads=int(hf_cfg.attention_num_kv_heads),
            rope_theta=float(hf_cfg.rope_theta),
        ),
        mtp=MTPConfig(
            num_steps=int(hf_cfg.mtp_num_steps),
            loss_weight=float(hf_cfg.mtp_loss_weight),
        ),
    )
