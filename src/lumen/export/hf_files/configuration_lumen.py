"""Standalone HuggingFace PretrainedConfig for LUMEN models.

This module intentionally has zero imports from the ``lumen`` package so exported
checkpoints load cleanly via ``AutoConfig.from_pretrained(..., trust_remote_code=True)``.
"""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig

_DEFAULT_AUTO_MAP: dict[str, str] = {
    "AutoConfig": "configuration_lumen.LumenHFConfig",
    "AutoModelForCausalLM": "modeling_lumen.LumenForCausalLM",
}


class LumenHFConfig(PretrainedConfig):
    """HuggingFace-compatible configuration for the LUMEN multimodal hybrid MoE architecture."""

    model_type = "lumen"

    def __init__(
        self,
        arch_mode: str = "hybrid_moe",
        vocab_size: int = 65_536,
        hidden_size: int = 512,
        num_hidden_layers: int = 12,
        gqa_interval: int = 4,
        tie_word_embeddings: bool = True,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 8192,
        vision_patch_size: int = 16,
        vision_merge_size: int = 2,
        vision_max_tokens: int = 1024,
        vision_in_channels: int = 3,
        moe_num_routed_experts: int = 16,
        moe_num_shared_text_experts: int = 1,
        moe_num_shared_vision_experts: int = 1,
        moe_top_k: int = 2,
        moe_d_ff_exp: int = 256,
        moe_d_ff_dense: int = 1024,
        moe_z_loss_weight: float = 1e-4,
        moe_unified_router: bool = False,
        deltanet_num_heads: int = 8,
        deltanet_chunk_size: int = 64,
        deltanet_conv_kernel_size: int = 4,
        attention_num_heads: int = 8,
        attention_num_kv_heads: int = 2,
        rope_theta: float = 10000.0,
        mtp_num_steps: int = 2,
        mtp_loss_weight: float = 0.3,
        auto_map: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        self.arch_mode = arch_mode
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.gqa_interval = gqa_interval
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings

        self.vision_patch_size = vision_patch_size
        self.vision_merge_size = vision_merge_size
        self.vision_max_tokens = vision_max_tokens
        self.vision_in_channels = vision_in_channels

        self.moe_num_routed_experts = moe_num_routed_experts
        self.moe_num_shared_text_experts = moe_num_shared_text_experts
        self.moe_num_shared_vision_experts = moe_num_shared_vision_experts
        self.moe_top_k = moe_top_k
        self.moe_d_ff_exp = moe_d_ff_exp
        self.moe_d_ff_dense = moe_d_ff_dense
        self.moe_z_loss_weight = moe_z_loss_weight
        self.moe_unified_router = moe_unified_router

        self.deltanet_num_heads = deltanet_num_heads
        self.deltanet_chunk_size = deltanet_chunk_size
        self.deltanet_conv_kernel_size = deltanet_conv_kernel_size

        self.attention_num_heads = attention_num_heads
        self.attention_num_kv_heads = attention_num_kv_heads
        self.rope_theta = rope_theta

        self.mtp_num_steps = mtp_num_steps
        self.mtp_loss_weight = mtp_loss_weight

        resolved_auto_map = dict(_DEFAULT_AUTO_MAP if auto_map is None else auto_map)
        self.auto_map = resolved_auto_map

        init_kwargs = dict(kwargs)
        init_kwargs["tie_word_embeddings"] = tie_word_embeddings
        super().__init__(**init_kwargs)

    @property
    def d_model(self) -> int:
        """Alias for ``hidden_size`` matching LUMEN's JAX config naming."""
        return self.hidden_size

    @property
    def num_layers(self) -> int:
        """Alias for ``num_hidden_layers`` matching LUMEN's JAX config naming."""
        return self.num_hidden_layers
