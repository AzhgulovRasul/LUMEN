"""Analytical training FLOP accounting for LUMEN architectures."""

from __future__ import annotations

from dataclasses import dataclass

from lumen.config import LumenConfig, count_parameters


@dataclass(frozen=True)
class FlopBreakdown:
    """Per-token training (forward + backward, ``6N``) FLOP breakdown."""

    params_flops_per_token: float
    attention_flops_per_token: float
    deltanet_flops_per_token: float
    mtp_flops_per_token: float
    total_flops_per_token: float


def estimate_flops_per_token(cfg: LumenConfig, seq_len: int) -> FlopBreakdown:
    """Estimate forward+backward training FLOPs per token for ``cfg`` at ``seq_len``."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")

    report = count_parameters(cfg)
    if cfg.arch_mode == "hybrid_moe":
        n_gqa = sum(
            1
            for i in range(cfg.num_layers)
            if i > 0 and (i % cfg.gqa_interval == cfg.gqa_interval - 1)
        )
        n_deltanet = cfg.num_layers - n_gqa
    else:
        n_gqa = cfg.num_layers
        n_deltanet = 0

    params_flops = 6.0 * report.active_non_emb
    attention_flops = 6.0 * n_gqa * cfg.d_model * seq_len
    deltanet_flops = 6.0 * n_deltanet * cfg.d_model * cfg.deltanet.chunk_size
    n_mtp_blocks = max(0, cfg.mtp.num_steps - 1)
    mtp_flops = 6.0 * report.mtp + 6.0 * n_mtp_blocks * cfg.d_model * seq_len
    total_flops = params_flops + attention_flops + deltanet_flops + mtp_flops

    return FlopBreakdown(
        params_flops_per_token=params_flops,
        attention_flops_per_token=attention_flops,
        deltanet_flops_per_token=deltanet_flops,
        mtp_flops_per_token=mtp_flops,
        total_flops_per_token=total_flops,
    )


def estimate_step_flops(cfg: LumenConfig, batch_size: int, seq_len: int) -> float:
    """Estimate total training FLOPs for a single step of shape ``(batch_size, seq_len)``."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    return estimate_flops_per_token(cfg, seq_len).total_flops_per_token * batch_size * seq_len
