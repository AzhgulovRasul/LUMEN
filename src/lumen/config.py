"""Configuration dataclasses, YAML loader, and analytical parameter counter for LUMEN."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, cast

import yaml

ArchitectureMode = Literal["hybrid_moe", "dense", "gqa_moe"]
KernelBackend = Literal["auto", "portable", "pallas"]
ComputeDtype = Literal["float32", "bfloat16", "float16"]

_VALID_MODES: frozenset[str] = frozenset({"hybrid_moe", "dense", "gqa_moe"})
_VALID_KERNEL_BACKENDS: frozenset[str] = frozenset({"auto", "portable", "pallas"})
_VALID_COMPUTE_DTYPES: frozenset[str] = frozenset({"float32", "bfloat16", "float16"})


@dataclass(frozen=True)
class VisionConfig:
    """Configuration for the NaViT Conv2D + pixel-shuffle native vision stem."""

    patch_size: int = 16
    merge_size: int = 2
    max_tokens: int = 1024
    in_channels: int = 3

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.patch_size <= 0:
            raise ValueError(f"vision.patch_size must be positive, got {self.patch_size}")
        if self.merge_size <= 0:
            raise ValueError(f"vision.merge_size must be positive, got {self.merge_size}")
        if self.max_tokens <= 0:
            raise ValueError(f"vision.max_tokens must be positive, got {self.max_tokens}")
        if self.in_channels <= 0:
            raise ValueError(f"vision.in_channels must be positive, got {self.in_channels}")


@dataclass(frozen=True)
class MoEConfig:
    """Configuration for DeepSeek-V3 aux-loss-free modality-aware MoE."""

    num_routed_experts: int = 16
    num_shared_text_experts: int = 1
    num_shared_vision_experts: int = 1
    top_k: int = 2
    d_ff_exp: int = 256
    d_ff_dense: int = 1024
    router_bias_gamma: float = 1e-3
    z_loss_weight: float = 1e-4
    unified_router: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.num_routed_experts <= 0:
            raise ValueError(
                f"moe.num_routed_experts must be positive, got {self.num_routed_experts}"
            )
        if self.num_shared_text_experts < 0:
            raise ValueError(
                "moe.num_shared_text_experts must be non-negative, "
                f"got {self.num_shared_text_experts}"
            )
        if self.num_shared_vision_experts < 0:
            raise ValueError(
                "moe.num_shared_vision_experts must be non-negative, "
                f"got {self.num_shared_vision_experts}"
            )
        if not (1 <= self.top_k <= self.num_routed_experts):
            raise ValueError(
                f"moe.top_k ({self.top_k}) must be in [1, num_routed_experts "
                f"({self.num_routed_experts})]"
            )
        if self.d_ff_exp <= 0:
            raise ValueError(f"moe.d_ff_exp must be positive, got {self.d_ff_exp}")
        if self.d_ff_dense <= 0:
            raise ValueError(f"moe.d_ff_dense must be positive, got {self.d_ff_dense}")
        if self.router_bias_gamma < 0.0:
            raise ValueError(
                f"moe.router_bias_gamma must be non-negative, got {self.router_bias_gamma}"
            )
        if self.z_loss_weight < 0.0:
            raise ValueError(f"moe.z_loss_weight must be non-negative, got {self.z_loss_weight}")


@dataclass(frozen=True)
class DeltaNetConfig:
    """Configuration for the Gated DeltaNet linear sequence mixer."""

    num_heads: int = 8
    chunk_size: int = 64
    conv_kernel_size: int = 4
    kernel_backend: KernelBackend = "auto"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.num_heads <= 0:
            raise ValueError(f"deltanet.num_heads must be positive, got {self.num_heads}")
        if self.chunk_size <= 0:
            raise ValueError(f"deltanet.chunk_size must be positive, got {self.chunk_size}")
        if self.conv_kernel_size <= 0:
            raise ValueError(
                f"deltanet.conv_kernel_size must be positive, got {self.conv_kernel_size}"
            )
        if self.kernel_backend not in _VALID_KERNEL_BACKENDS:
            raise ValueError(
                f"deltanet.kernel_backend must be one of {sorted(_VALID_KERNEL_BACKENDS)}, "
                f"got {self.kernel_backend!r}"
            )


@dataclass(frozen=True)
class AttentionConfig:
    """Configuration for Grouped-Query Attention with QK-Norm and MRoPE."""

    num_heads: int = 8
    num_kv_heads: int = 2
    rope_theta: float = 10000.0
    attention_backend: KernelBackend = "auto"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.num_heads <= 0:
            raise ValueError(f"attention.num_heads must be positive, got {self.num_heads}")
        if self.num_kv_heads <= 0:
            raise ValueError(f"attention.num_kv_heads must be positive, got {self.num_kv_heads}")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"attention.num_heads ({self.num_heads}) must be divisible by "
                f"attention.num_kv_heads ({self.num_kv_heads})"
            )
        if self.rope_theta <= 0.0:
            raise ValueError(f"attention.rope_theta must be positive, got {self.rope_theta}")
        if self.attention_backend not in _VALID_KERNEL_BACKENDS:
            raise ValueError(
                f"attention.attention_backend must be one of {sorted(_VALID_KERNEL_BACKENDS)}, "
                f"got {self.attention_backend!r}"
            )


@dataclass(frozen=True)
class MTPConfig:
    """Configuration for Multi-Token Prediction (k-step lookahead head)."""

    num_steps: int = 2
    loss_weight: float = 0.3

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.num_steps < 1:
            raise ValueError(f"mtp.num_steps must be >= 1, got {self.num_steps}")
        if self.loss_weight < 0.0:
            raise ValueError(f"mtp.loss_weight must be non-negative, got {self.loss_weight}")


@dataclass(frozen=True)
class WSDConfig:
    """Configuration for the Warmup-Stable-Decay learning-rate schedule."""

    warmup_steps: int = 100
    stable_steps: int = 1000
    decay_steps: int = 200
    min_lr_ratio: float = 0.1

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.warmup_steps < 0:
            raise ValueError(f"wsd.warmup_steps must be non-negative, got {self.warmup_steps}")
        if self.stable_steps < 0:
            raise ValueError(f"wsd.stable_steps must be non-negative, got {self.stable_steps}")
        if self.decay_steps < 0:
            raise ValueError(f"wsd.decay_steps must be non-negative, got {self.decay_steps}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"wsd.min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")


@dataclass(frozen=True)
class OptimizerConfig:
    """Configuration for the hybrid Muon + AdamW optimizer with muP scaling."""

    muon_lr: float = 2e-2
    adamw_lr: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    muon_momentum: float = 0.95
    grad_clip_norm: float = 1.0
    base_d_model: int = 512
    use_muon: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.muon_lr <= 0.0:
            raise ValueError(f"optimizer.muon_lr must be positive, got {self.muon_lr}")
        if self.adamw_lr <= 0.0:
            raise ValueError(f"optimizer.adamw_lr must be positive, got {self.adamw_lr}")
        if self.weight_decay < 0.0:
            raise ValueError(
                f"optimizer.weight_decay must be non-negative, got {self.weight_decay}"
            )
        if not (0.0 <= self.beta1 < 1.0):
            raise ValueError(f"optimizer.beta1 must be in [0, 1), got {self.beta1}")
        if not (0.0 <= self.beta2 < 1.0):
            raise ValueError(f"optimizer.beta2 must be in [0, 1), got {self.beta2}")
        if not (0.0 <= self.muon_momentum < 1.0):
            raise ValueError(
                f"optimizer.muon_momentum must be in [0, 1), got {self.muon_momentum}"
            )
        if self.grad_clip_norm <= 0.0:
            raise ValueError(
                f"optimizer.grad_clip_norm must be positive, got {self.grad_clip_norm}"
            )
        if self.base_d_model <= 0:
            raise ValueError(f"optimizer.base_d_model must be positive, got {self.base_d_model}")


@dataclass(frozen=True)
class LumenConfig:
    """Top-level configuration for a LUMEN model and its training recipe."""

    name: str = "lumen"
    arch_mode: ArchitectureMode = "hybrid_moe"
    vocab_size: int = 65_536
    d_model: int = 512
    num_layers: int = 12
    gqa_interval: int = 4
    tie_embeddings: bool = True
    rms_norm_eps: float = 1e-6
    max_seq_len: int = 8192
    compute_dtype: ComputeDtype = "float32"
    remat_blocks: bool = False
    vision: VisionConfig = field(default_factory=VisionConfig)
    moe: MoEConfig = field(default_factory=MoEConfig)
    deltanet: DeltaNetConfig = field(default_factory=DeltaNetConfig)
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    mtp: MTPConfig = field(default_factory=MTPConfig)
    wsd: WSDConfig = field(default_factory=WSDConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.arch_mode not in _VALID_MODES:
            raise ValueError(
                f"arch_mode must be one of {sorted(_VALID_MODES)}, got {self.arch_mode!r}"
            )
        if self.vocab_size <= 0 or self.vocab_size % 128 != 0:
            raise ValueError(
                f"vocab_size must be a positive multiple of 128, got {self.vocab_size}"
            )
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.d_model % self.attention.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"attention.num_heads ({self.attention.num_heads})"
            )
        if self.d_model % self.deltanet.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"deltanet.num_heads ({self.deltanet.num_heads})"
            )
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.arch_mode == "hybrid_moe" and self.num_layers < 4:
            raise ValueError(
                f"num_layers must be >= 4 for hybrid_moe mode, got {self.num_layers}"
            )
        if self.gqa_interval < 1:
            raise ValueError(f"gqa_interval must be >= 1, got {self.gqa_interval}")
        if self.rms_norm_eps <= 0.0:
            raise ValueError(f"rms_norm_eps must be positive, got {self.rms_norm_eps}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")
        if self.compute_dtype not in _VALID_COMPUTE_DTYPES:
            raise ValueError(
                f"compute_dtype must be one of {sorted(_VALID_COMPUTE_DTYPES)}, "
                f"got {self.compute_dtype!r}"
            )


@dataclass(frozen=True)
class ParamReport:
    """Analytical parameter count breakdown for a LUMEN configuration."""

    total: int
    active_total: int
    active_non_emb: int
    embeddings: int
    vision_stem: int
    mtp: int


def _parse_section(cls: type[Any], data: Any, section_name: str) -> Any:
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise TypeError(f"Config section '{section_name}' must be a mapping")
    valid_keys = {f.name for f in fields(cls)}
    unknown = set(data.keys()) - valid_keys
    if unknown:
        raise ValueError(
            f"Unknown keys in config section '{section_name}': {sorted(unknown)}"
        )
    return cls(**data)


def load_config(path: Path) -> LumenConfig:
    """Load and validate a :class:`LumenConfig` from a YAML file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Config file {path} must contain a YAML mapping")

    valid_top_keys = {f.name for f in fields(LumenConfig)}
    unknown = set(raw.keys()) - valid_top_keys
    if unknown:
        raise ValueError(f"Unknown top-level keys in {path}: {sorted(unknown)}")

    section_types: dict[str, type[Any]] = {
        "vision": VisionConfig,
        "moe": MoEConfig,
        "deltanet": DeltaNetConfig,
        "attention": AttentionConfig,
        "mtp": MTPConfig,
        "wsd": WSDConfig,
        "optimizer": OptimizerConfig,
    }
    kwargs: dict[str, Any] = {}
    for key, value in raw.items():
        if key in section_types:
            kwargs[key] = _parse_section(section_types[key], value, key)
        elif key == "arch_mode":
            kwargs[key] = cast(ArchitectureMode, value)
        elif key == "compute_dtype":
            kwargs[key] = cast(ComputeDtype, value)
        else:
            kwargs[key] = value
    return LumenConfig(**kwargs)


def _swiglu_params(d_model: int, d_ff: int) -> int:
    return 3 * d_model * d_ff


def _gqa_params(cfg: LumenConfig) -> int:
    d = cfg.d_model
    head_dim = d // cfg.attention.num_heads
    kv_dim = cfg.attention.num_kv_heads * head_dim
    q_proj = d * d
    k_proj = d * kv_dim
    v_proj = d * kv_dim
    o_proj = d * d
    qk_norm = 2 * head_dim
    return q_proj + k_proj + v_proj + o_proj + qk_norm


def _deltanet_params(cfg: LumenConfig) -> int:
    d = cfg.d_model
    qkvgo_proj = 5 * d * d
    depthwise_conv = 3 * d * cfg.deltanet.conv_kernel_size
    gate_proj = 2 * d * cfg.deltanet.num_heads
    out_norm = d
    return qkvgo_proj + depthwise_conv + gate_proj + out_norm


def _vision_stem_params(cfg: LumenConfig) -> int:
    d = cfg.d_model
    d_mid = d // 4
    conv1 = 4 * 4 * cfg.vision.in_channels * d_mid
    conv2 = 4 * 4 * d_mid * d
    merge_sq = cfg.vision.merge_size * cfg.vision.merge_size
    merger_proj = merge_sq * d * d
    norm = d
    return conv1 + conv2 + merger_proj + norm


def _mtp_params(cfg: LumenConfig) -> int:
    num_mtp_blocks = max(0, cfg.mtp.num_steps - 1)
    if num_mtp_blocks == 0:
        return 0
    d = cfg.d_model
    per_block = (
        2 * d  # input RMSNorms for hidden and next_token_embeds
        + 2 * d * d  # concat projection (2*d -> d)
        + _gqa_params(cfg)
        + _swiglu_params(d, cfg.moe.d_ff_dense)
        + 2 * d  # block RMSNorms
    )
    return num_mtp_blocks * per_block


def count_parameters(cfg: LumenConfig) -> ParamReport:
    """Analytically count total and active parameters assuming ``use_bias=False``."""
    d = cfg.d_model
    emb = cfg.vocab_size * d if cfg.tie_embeddings else 2 * cfg.vocab_size * d
    vision_stem = _vision_stem_params(cfg)
    mtp = _mtp_params(cfg)

    gqa = _gqa_params(cfg)
    deltanet = _deltanet_params(cfg)
    dense_ffn = _swiglu_params(d, cfg.moe.d_ff_dense)

    n_routed = cfg.moe.num_routed_experts
    n_total_exp = (
        n_routed + cfg.moe.num_shared_text_experts + cfg.moe.num_shared_vision_experts
    )
    n_routers = 1 if cfg.moe.unified_router else 2
    n_active_shared = max(
        cfg.moe.num_shared_text_experts, cfg.moe.num_shared_vision_experts
    )
    moe_total = n_total_exp * _swiglu_params(d, cfg.moe.d_ff_exp) + n_routers * d * n_routed
    moe_active = (
        (cfg.moe.top_k + n_active_shared) * _swiglu_params(d, cfg.moe.d_ff_exp) + d * n_routed
    )

    backbone_total = 0
    backbone_active = 0

    for layer_idx in range(cfg.num_layers):
        if cfg.arch_mode == "hybrid_moe":
            is_gqa = layer_idx > 0 and (layer_idx % cfg.gqa_interval == cfg.gqa_interval - 1)
            mixer = gqa if is_gqa else deltanet
        else:
            mixer = gqa

        if layer_idx == 0 or cfg.arch_mode == "dense":
            ffn_total = dense_ffn
            ffn_active = dense_ffn
        else:
            ffn_total = moe_total
            ffn_active = moe_active

        norms = 2 * d
        backbone_total += mixer + ffn_total + norms
        backbone_active += mixer + ffn_active + norms

    final_norm = d
    backbone_total += final_norm
    backbone_active += final_norm

    total = emb + vision_stem + backbone_total + mtp
    active_non_emb = backbone_active
    active_total = emb + active_non_emb

    return ParamReport(
        total=total,
        active_total=active_total,
        active_non_emb=active_non_emb,
        embeddings=emb,
        vision_stem=vision_stem,
        mtp=mtp,
    )
