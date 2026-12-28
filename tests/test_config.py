"""Tests for LUMEN configuration dataclasses, YAML loading, and parameter counting."""

from __future__ import annotations

from pathlib import Path

import pytest

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    count_parameters,
    load_config,
)


def test_scaling_ladder_parameter_budgets() -> None:
    expected = {
        "configs/rung0_145m.yaml": (145e6, 28e6),
        "configs/rung1_525m.yaml": (525e6, 150e6),
        "configs/rung2_1_26b.yaml": (1.26e9, 285e6),
        "configs/rung3_4b.yaml": (4.04e9, 0.93e9),
    }
    for path, (exp_total, exp_active_non_emb) in expected.items():
        cfg = load_config(Path(path))
        report = count_parameters(cfg)
        assert 0.90 * exp_total <= report.total <= 1.10 * exp_total, (
            f"{path}: total={report.total:,} outside ±10% of {exp_total:,.0f}"
        )
        assert 0.85 * exp_active_non_emb <= report.active_non_emb <= 1.15 * exp_active_non_emb, (
            f"{path}: active_non_emb={report.active_non_emb:,} outside ±15% of "
            f"{exp_active_non_emb:,.0f}"
        )


def test_baselines_load_and_validate() -> None:
    dense_cfg = load_config(Path("configs/baseline_rung0_dense.yaml"))
    gqa_moe_cfg = load_config(Path("configs/baseline_rung0_gqa_moe.yaml"))
    assert dense_cfg.arch_mode == "dense"
    assert gqa_moe_cfg.arch_mode == "gqa_moe"
    assert count_parameters(dense_cfg).total > 0
    assert count_parameters(gqa_moe_cfg).total > 0


def test_validation_rejects_bad_vocab_and_gqa() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        LumenConfig(vocab_size=65000)
    with pytest.raises(ValueError, match="num_kv_heads"):
        LumenConfig(attention=AttentionConfig(num_heads=8, num_kv_heads=3))


def test_validation_rejects_other_invalid_configs() -> None:
    with pytest.raises(ValueError, match="d_model"):
        LumenConfig(d_model=510, attention=AttentionConfig(num_heads=8, num_kv_heads=2))
    with pytest.raises(ValueError, match="num_layers"):
        LumenConfig(arch_mode="hybrid_moe", num_layers=3)
    with pytest.raises(ValueError, match="top_k"):
        LumenConfig(moe=MoEConfig(num_routed_experts=4, top_k=5))
    with pytest.raises(ValueError, match="gqa_interval"):
        LumenConfig(gqa_interval=0)
    with pytest.raises(ValueError, match="num_steps"):
        LumenConfig(mtp=MTPConfig(num_steps=0))
    with pytest.raises(ValueError, match="chunk_size"):
        LumenConfig(deltanet=DeltaNetConfig(chunk_size=0))


def test_param_report_tied_vs_untied_and_components() -> None:
    tied_cfg = LumenConfig(d_model=512, num_layers=12, tie_embeddings=True)
    untied_cfg = LumenConfig(d_model=512, num_layers=12, tie_embeddings=False)
    r_tied = count_parameters(tied_cfg)
    r_untied = count_parameters(untied_cfg)
    assert r_tied.embeddings == tied_cfg.vocab_size * tied_cfg.d_model
    assert r_untied.embeddings == 2 * untied_cfg.vocab_size * untied_cfg.d_model
    assert r_untied.total - r_tied.total == tied_cfg.vocab_size * tied_cfg.d_model
    assert r_tied.active_total == r_tied.active_non_emb + r_tied.embeddings
    assert r_tied.vision_stem > 0
    assert r_tied.mtp > 0
    assert r_tied.active_total <= r_tied.total


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")
