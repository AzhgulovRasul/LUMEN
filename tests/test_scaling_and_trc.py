"""Tests for Milestone 4 scaling-law fitting, Rung 3 forecasting, and TRC proposal generation."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from lumen.analysis.ablations import AblationSuiteReport, GateDecision, save_ablation_report
from lumen.analysis.flops import estimate_flops_per_token
from lumen.analysis.scaling import (
    TPU_V5E_BF16_FLOPS_PER_S,
    TPU_V6E_BF16_FLOPS_PER_S,
    Rung3Forecast,
    ScalingLawFit,
    ScalingPoint,
    extract_scaling_point_from_jsonl,
    fit_scaling_law,
    forecast_rung3,
    predict_val_loss,
)
from lumen.analysis.trc_proposal import TRCProposalInputs, build_trc_proposal
from lumen.config import count_parameters, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def _hoffmann_loss(n_params: float, tokens: float) -> float:
    return 1.69 + 406.4 * (float(n_params) ** -0.34) + 410.7 * (float(tokens) ** -0.28)


def _synthetic_hoffmann_points(bpb_per_nat: float = 0.36) -> list[ScalingPoint]:
    specs = [
        ("rung0_a", 145_000_000, 60_000_000, 1_000_000_000),
        ("rung0_b", 145_000_000, 60_000_000, 4_000_000_000),
        ("rung0_c", 145_000_000, 60_000_000, 12_000_000_000),
        ("rung1_a", 525_000_000, 180_000_000, 4_000_000_000),
        ("rung1_b", 525_000_000, 180_000_000, 16_000_000_000),
        ("rung1_c", 525_000_000, 180_000_000, 40_000_000_000),
        ("rung2_a", 1_260_000_000, 420_000_000, 15_000_000_000),
        ("rung2_b", 1_260_000_000, 420_000_000, 60_000_000_000),
    ]
    points: list[ScalingPoint] = []
    for rung, total_p, active_p, tokens in specs:
        loss = _hoffmann_loss(active_p, tokens)
        points.append(
            ScalingPoint(
                rung=rung,
                total_params=total_p,
                active_non_emb_params=active_p,
                tokens=tokens,
                flops=6.0 * active_p * tokens,
                val_loss=loss,
                val_bpb=loss * bpb_per_nat,
                is_annealed=True,
            )
        )
    return points


def _sample_ablation_report() -> AblationSuiteReport:
    decisions = (
        GateDecision(
            gate_id="gate1",
            name="Dense vs Aux-Loss-Free MoE",
            status="KEEP",
            common_flops=1.5e18,
            baseline_bpb=0.9200,
            candidate_bpb=0.8950,
            bpb_gain=0.0250,
            wall_clock_speedup=1.08,
            extra_checks={"overlap_ratio": 1.0},
            rationale="Kept: bpb_gain=0.02500 >= 0.00500.",
        ),
        GateDecision(
            gate_id="gate2",
            name="AdamW vs Muon+AdamW",
            status="KEEP",
            common_flops=1.5e18,
            baseline_bpb=0.9050,
            candidate_bpb=0.8920,
            bpb_gain=0.0130,
            wall_clock_speedup=1.02,
            extra_checks={"overlap_ratio": 1.0},
            rationale="Kept: bpb_gain=0.01300 >= 0.00500.",
        ),
    )
    return AblationSuiteReport(
        decisions=decisions,
        summary_counts={"KEEP": 2, "KILL": 0, "INCONCLUSIVE": 0},
    )


def test_hoffmann_nd_recovery_and_rung3_forecast() -> None:
    points = _synthetic_hoffmann_points(bpb_per_nat=0.36)
    fit = fit_scaling_law(points)

    assert isinstance(fit, ScalingLawFit)
    assert fit.model_type == "chinchilla_nd"
    assert fit.converged is True
    assert fit.r2 > 0.99
    assert fit.rmse < 1e-2
    assert math.isclose(fit.mean_bpb_per_nat, 0.36, rel_tol=1e-6)
    for key in ("E", "A", "alpha", "B", "beta"):
        assert key in fit.params
        assert math.isfinite(fit.params[key])
    assert fit.params["E"] >= 0.0
    assert fit.params["alpha"] > 0.0
    assert fit.params["beta"] > 0.0

    rung3_cfg = load_config(CONFIGS_DIR / "rung3_4b.yaml")
    active_non_emb = count_parameters(rung3_cfg).active_non_emb
    budgets = (2_000_000_000_000, 5_000_000_000_000)
    forecasts = forecast_rung3(fit, rung3_cfg, seq_len=8192, token_budgets=budgets)

    assert len(forecasts) == 2
    flops_per_tok = estimate_flops_per_token(rung3_cfg, 8192).total_flops_per_token
    for forecast, target_tokens in zip(forecasts, budgets, strict=True):
        assert isinstance(forecast, Rung3Forecast)
        assert forecast.target_tokens == target_tokens
        expected_flops = flops_per_tok * target_tokens
        assert math.isclose(forecast.total_flops, expected_flops, rel_tol=1e-9)

        true_loss = _hoffmann_loss(active_non_emb, target_tokens)
        rel_err = abs(forecast.predicted_val_loss - true_loss) / true_loss
        assert rel_err < 0.02, f"Rung 3 forecast error {rel_err:.4%} >= 2%"
        assert math.isclose(
            forecast.predicted_val_bpb,
            forecast.predicted_val_loss * fit.mean_bpb_per_nat,
            rel_tol=1e-9,
        )
        assert math.isclose(
            forecast.tpu_v5e_chip_hours_mfu30,
            expected_flops / (TPU_V5E_BF16_FLOPS_PER_S * 0.30 * 3600.0),
            rel_tol=1e-9,
        )
        assert math.isclose(
            forecast.tpu_v5e_chip_hours_mfu40,
            expected_flops / (TPU_V5E_BF16_FLOPS_PER_S * 0.40 * 3600.0),
            rel_tol=1e-9,
        )
        assert math.isclose(
            forecast.tpu_v6e_chip_hours_mfu35,
            expected_flops / (TPU_V6E_BF16_FLOPS_PER_S * 0.35 * 3600.0),
            rel_tol=1e-9,
        )


def test_three_point_compute_power_law_fallback() -> None:
    points = [
        ScalingPoint(
            rung="rung0",
            total_params=145_000_000,
            active_non_emb_params=60_000_000,
            tokens=2_000_000_000,
            flops=7.2e17,
            val_loss=1.65 + 25.0 * (7.2e17 ** -0.08),
            val_bpb=(1.65 + 25.0 * (7.2e17 ** -0.08)) * 0.35,
        ),
        ScalingPoint(
            rung="rung1",
            total_params=525_000_000,
            active_non_emb_params=180_000_000,
            tokens=10_000_000_000,
            flops=1.08e19,
            val_loss=1.65 + 25.0 * (1.08e19 ** -0.08),
            val_bpb=(1.65 + 25.0 * (1.08e19 ** -0.08)) * 0.35,
        ),
        ScalingPoint(
            rung="rung2",
            total_params=1_260_000_000,
            active_non_emb_params=420_000_000,
            tokens=40_000_000_000,
            flops=1.008e20,
            val_loss=1.65 + 25.0 * (1.008e20 ** -0.08),
            val_bpb=(1.65 + 25.0 * (1.008e20 ** -0.08)) * 0.35,
        ),
    ]
    fit = fit_scaling_law(points)
    assert fit.model_type == "compute_power_law"
    assert fit.converged is True
    assert len(fit.warnings) >= 1
    for key in ("E", "K", "gamma"):
        assert key in fit.params
        assert math.isfinite(fit.params[key])
    assert fit.params["E"] >= 0.0
    assert fit.params["K"] > 0.0
    assert fit.params["gamma"] > 0.0

    rung3_cfg = load_config(CONFIGS_DIR / "rung3_4b.yaml")
    forecasts = forecast_rung3(fit, rung3_cfg, bpb_per_nat=None)
    assert len(forecasts) == 2
    for forecast in forecasts:
        assert math.isfinite(forecast.predicted_val_loss)
        assert math.isfinite(forecast.predicted_val_bpb)
        assert math.isclose(
            forecast.predicted_val_bpb,
            forecast.predicted_val_loss * fit.mean_bpb_per_nat,
            rel_tol=1e-9,
        )


def test_collinear_five_points_fall_back_to_compute_power_law() -> None:
    # D = 20 * N for all 5 points => log(N) and log(D) are collinear (rank 1).
    points: list[ScalingPoint] = []
    for idx, active_p in enumerate(
        (50_000_000, 100_000_000, 200_000_000, 400_000_000, 800_000_000)
    ):
        tokens = 20 * active_p
        flops = 6.0 * active_p * tokens
        loss = 1.65 + 22.0 * (flops ** -0.075)
        points.append(
            ScalingPoint(
                rung=f"c{idx}",
                total_params=active_p * 2,
                active_non_emb_params=active_p,
                tokens=tokens,
                flops=flops,
                val_loss=loss,
                val_bpb=loss * 0.35,
            )
        )
    fit = fit_scaling_law(points)
    assert fit.model_type == "compute_power_law"
    assert fit.converged is True
    assert len(fit.warnings) >= 1


def test_fit_scaling_law_invalid_inputs_raise() -> None:
    valid = _synthetic_hoffmann_points()[:3]

    with pytest.raises(ValueError, match="3"):
        fit_scaling_law(valid[:2])

    neg_loss = [
        ScalingPoint(
            rung="bad",
            total_params=145_000_000,
            active_non_emb_params=60_000_000,
            tokens=1_000_000_000,
            flops=3.6e17,
            val_loss=-1.0,
            val_bpb=0.8,
        ),
        *valid[1:],
    ]
    with pytest.raises(ValueError, match="val_loss"):
        fit_scaling_law(neg_loss)

    nan_loss = [
        ScalingPoint(
            rung="nan",
            total_params=145_000_000,
            active_non_emb_params=60_000_000,
            tokens=1_000_000_000,
            flops=3.6e17,
            val_loss=float("nan"),
            val_bpb=0.8,
        ),
        *valid[1:],
    ]
    with pytest.raises(ValueError, match="val_loss"):
        fit_scaling_law(nan_loss)

    fit = fit_scaling_law(valid)
    with pytest.raises(ValueError):
        predict_val_loss(fit, flops=None)


def test_extract_scaling_point_from_jsonl(tmp_path: Path) -> None:
    cfg = load_config(CONFIGS_DIR / "rung0_145m.yaml")
    metrics = tmp_path / "metrics.jsonl"
    records = [
        {"step": 10, "train_loss": 4.2, "tokens_seen": 100_000, "cumulative_flops": 1.0e14},
        {
            "step": 50,
            "val_loss": 3.10,
            "val_bpb": 1.12,
            "tokens_seen": 500_000,
            "cumulative_flops": 5.0e14,
        },
        {"step": 80, "train_loss": 2.9, "tokens_seen": 800_000, "cumulative_flops": 8.0e14},
        {
            "step": 100,
            "val_loss": 2.85,
            "val_bpb": 1.02,
            "tokens_seen": 1_000_000,
            "cumulative_flops": 1.0e15,
        },
    ]
    metrics.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    point = extract_scaling_point_from_jsonl("rung0", cfg, metrics, seq_len=4096, is_annealed=True)
    param_report = count_parameters(cfg)
    assert point.rung == "rung0"
    assert point.total_params == param_report.total
    assert point.active_non_emb_params == param_report.active_non_emb
    assert point.tokens == 1_000_000
    assert math.isclose(point.flops, 1.0e15, rel_tol=1e-12)
    assert math.isclose(point.val_loss, 2.85, rel_tol=1e-12)
    assert math.isclose(point.val_bpb, 1.02, rel_tol=1e-12)
    assert point.is_annealed is True

    no_eval = tmp_path / "no_eval.jsonl"
    no_eval.write_text(
        json.dumps({"step": 10, "train_loss": 4.2, "tokens_seen": 100_000}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="eval"):
        extract_scaling_point_from_jsonl("rung0", cfg, no_eval, seq_len=4096)

    # Prior tokens and FLOPs (e.g. pre-decay Stage 1/2 compute) are added cleanly.
    point_with_prior = extract_scaling_point_from_jsonl(
        "rung0_decay",
        cfg,
        metrics,
        seq_len=4096,
        is_annealed=True,
        prior_tokens=5_000_000,
        prior_flops=4.5e15,
    )
    assert point_with_prior.tokens == 6_000_000
    assert math.isclose(point_with_prior.flops, 5.5e15, rel_tol=1e-12)

    with pytest.raises(ValueError, match="prior_tokens"):
        extract_scaling_point_from_jsonl(
            "rung0", cfg, metrics, seq_len=4096, prior_tokens=-1
        )
    with pytest.raises(ValueError, match="prior_flops"):
        extract_scaling_point_from_jsonl(
            "rung0", cfg, metrics, seq_len=4096, prior_flops=-1.0
        )
    with pytest.raises(ValueError, match="prior_flops"):
        extract_scaling_point_from_jsonl(
            "rung0", cfg, metrics, seq_len=4096, prior_flops=float("nan")
        )


def test_build_trc_proposal_license_audit_and_sections() -> None:
    rung_configs = {
        "rung0": load_config(CONFIGS_DIR / "rung0_145m.yaml"),
        "rung1": load_config(CONFIGS_DIR / "rung1_525m.yaml"),
        "rung2": load_config(CONFIGS_DIR / "rung2_1_26b.yaml"),
        "rung3": load_config(CONFIGS_DIR / "rung3_4b.yaml"),
    }
    fit = fit_scaling_law(_synthetic_hoffmann_points())
    forecasts = forecast_rung3(fit, rung_configs["rung3"])
    ablation = _sample_ablation_report()

    bad_inputs = TRCProposalInputs(
        project_name="LUMEN-4B",
        applicant_summary="Open-weights native-multimodal hybrid MoE research.",
        rung_configs=rung_configs,
        ablation_report=ablation,
        scaling_fit=fit,
        forecasts=forecasts,
        dataset_licenses=(
            ("FineWeb-Edu", "odc-by"),
            ("Forbidden-Corpus", "cc-by-nc-4.0"),
        ),
    )
    with pytest.raises(ValueError, match="Non-permissive license"):
        build_trc_proposal(bad_inputs)

    good_inputs = TRCProposalInputs(
        project_name="LUMEN-4B",
        applicant_summary="Open-weights native-multimodal hybrid MoE research.",
        rung_configs=rung_configs,
        ablation_report=ablation,
        scaling_fit=fit,
        forecasts=forecasts,
        dataset_licenses=(
            ("FineWeb-Edu", "ODC-By"),
            ("FinePDFs-Permissive", "apache-2.0"),
            ("PixMo-Cap", "CC-BY-4.0"),
        ),
        eval_summary_md="Zero-shot MMLU 58.2%, GSM8K 49.5%, ChartQA 64.1%.",
    )
    md = build_trc_proposal(good_inputs)
    for expected_heading in (
        "Executive Summary",
        "Architecture & Kill Rule Outcomes",
        "Parameter & Active-FLOP Table",
        "Empirical Ablation Results",
        "Scaling Laws & 4.04B Forecast",
        "TPU v5e / v6e Compute Request & Justification",
        "Permissive License Audit",
        "Open-Source Release & Reproducibility Plan",
    ):
        assert expected_heading in md
    assert "LUMEN-4B" in md
    assert "chinchilla_nd" in md
    assert "FineWeb-Edu" in md
    assert "odc-by" in md
    assert "cc-by-4.0" in md
    assert "Zero-shot MMLU 58.2%" in md
    assert "gate1" in md
    assert "rung3" in md


def test_cli_analyze_scaling_and_build_trc_proposal(tmp_path: Path) -> None:
    # Build a points JSON mixing direct points and a metrics JSONL entry.
    pts = _synthetic_hoffmann_points()
    jsonl_path = tmp_path / "rung0_metrics.jsonl"
    jsonl_path.write_text(
        json.dumps(
            {
                "step": 200,
                "val_loss": pts[0].val_loss,
                "val_bpb": pts[0].val_bpb,
                "tokens_seen": pts[0].tokens,
                "cumulative_flops": pts[0].flops,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    points_payload = [
        {
            "rung": "rung0_a",
            "config": str(CONFIGS_DIR / "rung0_145m.yaml"),
            "metrics_jsonl": str(jsonl_path),
            "seq_len": 4096,
            "is_annealed": True,
        },
        *[
            {
                "rung": p.rung,
                "total_params": p.total_params,
                "active_non_emb_params": p.active_non_emb_params,
                "tokens": p.tokens,
                "flops": p.flops,
                "val_loss": p.val_loss,
                "val_bpb": p.val_bpb,
                "is_annealed": p.is_annealed,
            }
            for p in pts[1:]
        ],
    ]
    points_json = tmp_path / "points.json"
    points_json.write_text(json.dumps(points_payload, indent=2), encoding="utf-8")

    scaling_out_json = tmp_path / "scaling_report.json"
    scaling_out_md = tmp_path / "scaling_report.md"

    proc1 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "analyze_scaling.py"),
            "--points-json",
            str(points_json),
            "--rung3-config",
            str(CONFIGS_DIR / "rung3_4b.yaml"),
            "--seq-len",
            "8192",
            "--token-budgets",
            "2000000000000,5000000000000",
            "--output-json",
            str(scaling_out_json),
            "--output-markdown",
            str(scaling_out_md),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc1.returncode == 0
    assert scaling_out_json.exists()
    assert scaling_out_md.exists()

    scaling_data = json.loads(scaling_out_json.read_text(encoding="utf-8"))
    assert scaling_data["fit"]["model_type"] == "chinchilla_nd"
    assert scaling_data["fit"]["converged"] is True
    assert len(scaling_data["forecasts"]) == 2

    ablation_json = tmp_path / "ablation_report.json"
    ablation_md = tmp_path / "ablation_report.md"
    save_ablation_report(_sample_ablation_report(), ablation_json, ablation_md)

    spec_path = tmp_path / "trc_spec.json"
    spec_payload = {
        "project_name": "LUMEN-4B",
        "applicant_summary": "End-to-end open-weights hybrid MoE pretraining.",
        "rung_configs": {
            "rung0": str(CONFIGS_DIR / "rung0_145m.yaml"),
            "rung1": str(CONFIGS_DIR / "rung1_525m.yaml"),
            "rung2": str(CONFIGS_DIR / "rung2_1_26b.yaml"),
            "rung3": str(CONFIGS_DIR / "rung3_4b.yaml"),
        },
        "ablation_report_json": str(ablation_json),
        "scaling_report_json": str(scaling_out_json),
        "dataset_licenses": [
            ["FineWeb-Edu", "odc-by"],
            ["Stack-v2-Permissive", "mit"],
        ],
        "eval_summary_md": "Downstream evals strong across text and vision.",
    }
    spec_path.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

    proposal_out = tmp_path / "trc_proposal.md"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "build_trc_proposal.py"),
            "--spec",
            str(spec_path),
            "--output",
            str(proposal_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc2.returncode == 0
    assert proposal_out.exists()
    proposal_text = proposal_out.read_text(encoding="utf-8")
    assert "LUMEN-4B" in proposal_text
    assert "Permissive License Audit" in proposal_text
    assert "Downstream evals strong across text and vision." in proposal_text


def test_cli_analyze_scaling_accumulates_prior_metrics_jsonl(tmp_path: Path) -> None:
    pts = _synthetic_hoffmann_points()
    # Split pts[0] into Stage 1 (no val_loss) + Stage 2 (no val_loss) + Decay branch (with val_loss)
    s1_toks = pts[0].tokens // 2
    s2_toks = pts[0].tokens // 4
    decay_toks = pts[0].tokens - s1_toks - s2_toks
    s1_flops = pts[0].flops * 0.5
    s2_flops = pts[0].flops * 0.25
    decay_flops = pts[0].flops - s1_flops - s2_flops

    s1_jsonl = tmp_path / "stage1.jsonl"
    s1_jsonl.write_text(
        json.dumps({"step": 100, "tokens_seen": s1_toks, "cumulative_flops": s1_flops}) + "\n",
        encoding="utf-8",
    )
    s2_jsonl = tmp_path / "stage2.jsonl"
    s2_jsonl.write_text(
        json.dumps({"step": 50, "tokens_seen": s2_toks, "cumulative_flops": s2_flops}) + "\n",
        encoding="utf-8",
    )
    decay_jsonl = tmp_path / "decay.jsonl"
    decay_jsonl.write_text(
        json.dumps(
            {
                "step": 20,
                "val_loss": pts[0].val_loss,
                "val_bpb": pts[0].val_bpb,
                "tokens_seen": decay_toks,
                "cumulative_flops": decay_flops,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    points_payload = [
        {
            "rung": "rung0_decay",
            "config": str(CONFIGS_DIR / "rung0_145m.yaml"),
            "metrics_jsonl": str(decay_jsonl),
            "prior_metrics_jsonl": [str(s1_jsonl), str(s2_jsonl)],
            "seq_len": 4096,
            "is_annealed": True,
        },
        *[
            {
                "rung": p.rung,
                "total_params": p.total_params,
                "active_non_emb_params": p.active_non_emb_params,
                "tokens": p.tokens,
                "flops": p.flops,
                "val_loss": p.val_loss,
                "val_bpb": p.val_bpb,
                "is_annealed": p.is_annealed,
            }
            for p in pts[1:]
        ],
    ]
    points_json = tmp_path / "points_decay.json"
    points_json.write_text(json.dumps(points_payload, indent=2), encoding="utf-8")

    out_json = tmp_path / "scaling_decay.json"
    out_md = tmp_path / "scaling_decay.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "analyze_scaling.py"),
            "--points-json",
            str(points_json),
            "--rung3-config",
            str(CONFIGS_DIR / "rung3_4b.yaml"),
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    first_pt = data["points"][0]
    assert first_pt["rung"] == "rung0_decay"
    assert first_pt["tokens"] == pts[0].tokens
    assert math.isclose(first_pt["flops"], pts[0].flops, rel_tol=1e-9)
