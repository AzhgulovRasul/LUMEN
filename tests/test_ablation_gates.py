"""Tests for controlled Rung 0 ablation gate configs, kill-rule engine, and CLI."""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
import yaml

from lumen.analysis.flops import estimate_flops_per_token
from lumen.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
ABLATIONS_DIR = REPO_ROOT / "configs" / "ablations"

EXPECTED_CONFIG_NAMES = (
    "gate1_dense.yaml",
    "gate1_moe.yaml",
    "gate2_adamw.yaml",
    "gate2_muon_adamw.yaml",
    "gate3_pure_gqa.yaml",
    "gate3_hybrid_deltanet.yaml",
    "gate4_no_mtp.yaml",
    "gate4_mtp_k2.yaml",
    "gate5_unified_vision.yaml",
    "gate5_mot_vision.yaml",
)


def _diff_dicts(a: dict[str, Any], b: dict[str, Any], prefix: str = "") -> set[str]:
    diffs: set[str] = set()
    for key in sorted(set(a.keys()) | set(b.keys())):
        path = f"{prefix}.{key}" if prefix else key
        if key not in a or key not in b:
            diffs.add(path)
        elif isinstance(a[key], dict) and isinstance(b[key], dict):
            diffs |= _diff_dicts(a[key], b[key], path)
        elif a[key] != b[key]:
            diffs.add(path)
    return diffs


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )
    return path


def _load_report_cli_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "run_ablation_report.py"
    assert script_path.exists(), f"Missing CLI script: {script_path}"
    spec = importlib.util.spec_from_file_location("run_ablation_report", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_ablation_configs_exist_and_validate() -> None:
    for filename in EXPECTED_CONFIG_NAMES:
        cfg_path = ABLATIONS_DIR / filename
        assert cfg_path.exists(), f"Missing ablation config: {cfg_path}"
        cfg = load_config(cfg_path)
        assert cfg.d_model == 512
        assert cfg.num_layers == 12
        assert cfg.vocab_size == 65536


def test_gate1_dense_vs_moe_flop_matched_within_10_pct() -> None:
    dense_cfg = load_config(ABLATIONS_DIR / "gate1_dense.yaml")
    moe_cfg = load_config(ABLATIONS_DIR / "gate1_moe.yaml")

    assert dense_cfg.arch_mode == "dense"
    assert moe_cfg.arch_mode in {"gqa_moe", "hybrid_moe"}

    dense_flops = estimate_flops_per_token(dense_cfg, 4096).total_flops_per_token
    moe_flops = estimate_flops_per_token(moe_cfg, 4096).total_flops_per_token
    rel_diff = abs(dense_flops - moe_flops) / max(dense_flops, moe_flops)
    assert rel_diff <= 0.10, (
        f"Gate 1 FLOPs mismatch {rel_diff:.4%}: dense={dense_flops:,.0f}, moe={moe_flops:,.0f}"
    )


def test_gates_2_to_5_isolate_single_factors() -> None:
    # Gate 2: differs ONLY in name and optimizer.use_muon
    g2_base = asdict(load_config(ABLATIONS_DIR / "gate2_adamw.yaml"))
    g2_cand = asdict(load_config(ABLATIONS_DIR / "gate2_muon_adamw.yaml"))
    assert _diff_dicts(g2_base, g2_cand) == {"name", "optimizer.use_muon"}
    assert g2_base["optimizer"]["use_muon"] is False
    assert g2_cand["optimizer"]["use_muon"] is True

    # Gate 3: pure GQA vs 3:1 hybrid DeltaNet, max_seq_len >= 32768
    g3_base_cfg = load_config(ABLATIONS_DIR / "gate3_pure_gqa.yaml")
    g3_cand_cfg = load_config(ABLATIONS_DIR / "gate3_hybrid_deltanet.yaml")
    assert g3_base_cfg.arch_mode == "gqa_moe"
    assert g3_cand_cfg.arch_mode == "hybrid_moe"
    assert g3_base_cfg.max_seq_len >= 32768
    assert g3_cand_cfg.max_seq_len >= 32768
    g3_diffs = _diff_dicts(asdict(g3_base_cfg), asdict(g3_cand_cfg))
    assert g3_diffs <= {"name", "arch_mode", "gqa_interval"}

    # Gate 4: differs ONLY in name and mtp
    g4_base = asdict(load_config(ABLATIONS_DIR / "gate4_no_mtp.yaml"))
    g4_cand = asdict(load_config(ABLATIONS_DIR / "gate4_mtp_k2.yaml"))
    assert _diff_dicts(g4_base, g4_cand) == {"name", "mtp.num_steps", "mtp.loss_weight"}
    assert g4_base["mtp"] == {"num_steps": 1, "loss_weight": 0.0}
    assert g4_cand["mtp"] == {"num_steps": 2, "loss_weight": 0.3}

    # Gate 5: differs ONLY in name, moe.unified_router, moe.num_shared_vision_experts
    g5_base = asdict(load_config(ABLATIONS_DIR / "gate5_unified_vision.yaml"))
    g5_cand = asdict(load_config(ABLATIONS_DIR / "gate5_mot_vision.yaml"))
    assert _diff_dicts(g5_base, g5_cand) == {
        "name",
        "moe.unified_router",
        "moe.num_shared_vision_experts",
    }
    assert g5_base["moe"]["unified_router"] is True
    assert g5_base["moe"]["num_shared_vision_experts"] == 0
    assert g5_cand["moe"]["unified_router"] is False
    assert g5_cand["moe"]["num_shared_vision_experts"] == 1


def test_default_abla_gates_and_load_run_series(tmp_path: Path) -> None:
    from lumen.analysis import DEFAULT_ABLA_GATES, load_run_series

    assert len(DEFAULT_ABLA_GATES) == 5
    by_id = {g.gate_id: g for g in DEFAULT_ABLA_GATES}
    assert set(by_id.keys()) == {"gate1", "gate2", "gate3", "gate4", "gate5"}
    assert by_id["gate3"].require_long_context is True
    assert by_id["gate5"].require_text_guard is True
    assert by_id["gate1"].require_long_context is False
    assert by_id["gate1"].require_text_guard is False

    # Out-of-order JSONL, includes records without val_bpb which must be filtered out
    p = _write_jsonl(
        tmp_path / "metrics.jsonl",
        [
            {"step": 1, "cumulative_flops": 1e12, "elapsed_s": 10.0, "total_loss": 4.0},
            {
                "step": 20,
                "cumulative_flops": 2e13,
                "elapsed_s": 200.0,
                "val_bpb": 1.15,
                "val_loss": 3.1,
                "tok_per_s": 1000.0,
            },
            {
                "step": 10,
                "cumulative_flops": 1e13,
                "elapsed_s": 100.0,
                "val_bpb": 1.25,
                "val_loss": 3.4,
                "tok_per_s": 950.0,
            },
        ],
    )
    series = load_run_series(p)
    assert [pt.step for pt in series] == [10, 20]
    assert [pt.cumulative_flops for pt in series] == [1e13, 2e13]
    assert math.isclose(series[0].val_bpb, 1.25)
    assert math.isclose(series[1].val_bpb, 1.15)

    # Non-finite values must raise ValueError
    bad_p = _write_jsonl(
        tmp_path / "bad.jsonl",
        [
            {
                "step": 10,
                "cumulative_flops": 1e13,
                "elapsed_s": 100.0,
                "val_bpb": float("nan"),
                "val_loss": 3.0,
                "tok_per_s": 500.0,
            }
        ],
    )
    with pytest.raises(ValueError):
        load_run_series(bad_p)


def test_evaluate_ablation_gate_keep_kill_and_inconclusive() -> None:
    from lumen.analysis import GateSpec, RunPoint, evaluate_ablation_gate

    spec = GateSpec(
        gate_id="gate1",
        name="Dense vs MoE",
        baseline_name="gate1_dense",
        candidate_name="gate1_moe",
        min_bpb_gain=0.005,
    )
    base = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.50, val_loss=4.0, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.20, val_loss=3.2, tok_per_s=100.0),
    ]
    # Better candidate -> KEEP
    cand_keep = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=5.0, val_bpb=1.48, val_loss=3.9, tok_per_s=200.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=50.0, val_bpb=1.18, val_loss=3.1, tok_per_s=200.0),
    ]
    dec_keep = evaluate_ablation_gate(spec, base, cand_keep)
    assert dec_keep.status == "KEEP"
    assert dec_keep.bpb_gain is not None and math.isclose(dec_keep.bpb_gain, 0.02, abs_tol=1e-9)
    assert dec_keep.wall_clock_speedup is not None and math.isclose(
        dec_keep.wall_clock_speedup, 2.0, abs_tol=1e-9
    )

    # Insufficient gain (0.002 < 0.005) -> KILL
    cand_kill = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.498, val_loss=4.0, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.198, val_loss=3.2, tok_per_s=100.0),
    ]
    dec_kill = evaluate_ablation_gate(spec, base, cand_kill)
    assert dec_kill.status == "KILL"
    assert dec_kill.bpb_gain is not None and math.isclose(dec_kill.bpb_gain, 0.002, abs_tol=1e-9)

    # Only 1 eval point -> INCONCLUSIVE
    dec_one = evaluate_ablation_gate(spec, base[:1], cand_keep)
    assert dec_one.status == "INCONCLUSIVE"
    assert dec_one.bpb_gain is None

    # FLOP overlap < 50% (4e12 / 1e13 = 0.4) -> INCONCLUSIVE
    cand_short = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.40, val_loss=3.8, tok_per_s=100.0),
        RunPoint(step=40, cumulative_flops=4e12, elapsed_s=40.0, val_bpb=1.25, val_loss=3.3, tok_per_s=100.0),
    ]
    dec_overlap = evaluate_ablation_gate(spec, base, cand_short)
    assert dec_overlap.status == "INCONCLUSIVE"
    assert dec_overlap.bpb_gain is None


def test_evaluate_ablation_gate_interpolates_on_log_flops() -> None:
    from lumen.analysis import GateSpec, RunPoint, evaluate_ablation_gate

    spec = GateSpec(
        gate_id="gate2",
        name="AdamW vs Muon+AdamW",
        baseline_name="gate2_adamw",
        candidate_name="gate2_muon_adamw",
        min_bpb_gain=0.005,
    )
    # Linear in log(flops): baseline goes from 1.40 at 1e12 to 1.20 at 1e14 -> 1.30 at 1e13
    base = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.40, val_loss=3.8, tok_per_s=100.0),
        RunPoint(step=1000, cumulative_flops=1e14, elapsed_s=110.0, val_bpb=1.20, val_loss=3.2, tok_per_s=100.0),
    ]
    # Wait: 1e13 / 1e14 < 0.5 overlap; use 1e12..1e14 vs 1e12..8e13 (overlap 0.8)
    cand = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.38, val_loss=3.7, tok_per_s=100.0),
        RunPoint(step=800, cumulative_flops=8e13, elapsed_s=80.0, val_bpb=1.18, val_loss=3.1, tok_per_s=100.0),
    ]
    dec = evaluate_ablation_gate(spec, base, cand)
    assert dec.status == "KEEP"
    assert math.isclose(dec.common_flops, 8e13)
    expected_base_bpb = 1.40 + (1.20 - 1.40) * (
        (math.log(8e13) - math.log(1e12)) / (math.log(1e14) - math.log(1e12))
    )
    assert dec.baseline_bpb is not None
    assert math.isclose(dec.baseline_bpb, expected_base_bpb, abs_tol=1e-9)
    assert dec.candidate_bpb is not None and math.isclose(dec.candidate_bpb, 1.18, abs_tol=1e-9)


def test_gate3_long_context_guard_and_gate5_text_guard() -> None:
    from lumen.analysis import DEFAULT_ABLA_GATES, RunPoint, evaluate_ablation_gate

    by_id = {g.gate_id: g for g in DEFAULT_ABLA_GATES}
    gate3 = by_id["gate3"]
    gate5 = by_id["gate5"]

    base = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.50, val_loss=4.0, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.20, val_loss=3.2, tok_per_s=100.0),
    ]
    cand = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=9.0, val_bpb=1.48, val_loss=3.9, tok_per_s=110.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=90.0, val_bpb=1.18, val_loss=3.1, tok_per_s=110.0),
    ]

    # Gate 3 missing long-context -> INCONCLUSIVE
    g3_missing = evaluate_ablation_gate(gate3, base, cand)
    assert g3_missing.status == "INCONCLUSIVE"
    assert "long-context" in g3_missing.rationale.lower()

    # Gate 3 long-context regression -> KILL
    long_base = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.60, val_loss=4.2, tok_per_s=80.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.30, val_loss=3.4, tok_per_s=80.0),
    ]
    long_bad = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.61, val_loss=4.2, tok_per_s=80.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.32, val_loss=3.5, tok_per_s=80.0),
    ]
    g3_kill = evaluate_ablation_gate(
        gate3,
        base,
        cand,
        baseline_long_points=long_base,
        candidate_long_points=long_bad,
    )
    assert g3_kill.status == "KILL"

    # Gate 5 missing text guard -> INCONCLUSIVE
    g5_missing = evaluate_ablation_gate(gate5, base, cand)
    assert g5_missing.status == "INCONCLUSIVE"
    assert "text" in g5_missing.rationale.lower()

    # Gate 5 text regression > max_text_bpb_regression (0.010 > 0.005) -> KILL
    text_base = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.40, val_loss=3.8, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.10, val_loss=3.0, tok_per_s=100.0),
    ]
    text_bad = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.41, val_loss=3.8, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.11, val_loss=3.05, tok_per_s=100.0),
    ]
    g5_kill = evaluate_ablation_gate(
        gate5,
        base,
        cand,
        baseline_text_points=text_base,
        candidate_text_points=text_bad,
    )
    assert g5_kill.status == "KILL"

    # Gate 5 acceptable text regression (0.003 <= 0.005) -> KEEP
    text_ok = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.403, val_loss=3.8, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.103, val_loss=3.0, tok_per_s=100.0),
    ]
    g5_keep = evaluate_ablation_gate(
        gate5,
        base,
        cand,
        baseline_text_points=text_base,
        candidate_text_points=text_ok,
    )
    assert g5_keep.status == "KEEP"


@pytest.mark.parametrize("registry_ext", [".yaml", ".json"])
def test_cli_run_ablation_report_writes_json_and_markdown(
    tmp_path: Path, registry_ext: str
) -> None:
    cli = _load_report_cli_module()

    def _series_file(name: str, bpb_pair: tuple[float, float]) -> Path:
        return _write_jsonl(
            tmp_path / f"{name}.jsonl",
            [
                {
                    "step": 10,
                    "cumulative_flops": 1e12,
                    "elapsed_s": 10.0,
                    "val_bpb": bpb_pair[0],
                    "val_loss": 3.5,
                    "tok_per_s": 100.0,
                },
                {
                    "step": 100,
                    "cumulative_flops": 1e13,
                    "elapsed_s": 100.0,
                    "val_bpb": bpb_pair[1],
                    "val_loss": 3.0,
                    "tok_per_s": 100.0,
                },
            ],
        )

    registry = {
        "gate1": {
            "baseline": str(_series_file("g1_base", (1.50, 1.20))),
            "candidate": str(_series_file("g1_cand", (1.48, 1.18))),
        },
        "gate2": {
            "baseline": str(_series_file("g2_base", (1.50, 1.20))),
            "candidate": str(_series_file("g2_cand", (1.499, 1.199))),
        },
        "gate3": {
            "baseline": str(_series_file("g3_base", (1.50, 1.20))),
            "candidate": str(_series_file("g3_cand", (1.48, 1.17))),
            "baseline_long": str(_series_file("g3_long_base", (1.60, 1.30))),
            "candidate_long": str(_series_file("g3_long_cand", (1.58, 1.27))),
        },
        "gate5": {
            "baseline": str(_series_file("g5_base", (1.50, 1.20))),
            "candidate": str(_series_file("g5_cand", (1.48, 1.18))),
            "baseline_text": str(_series_file("g5_text_base", (1.40, 1.10))),
            "candidate_text": str(_series_file("g5_text_cand", (1.402, 1.102))),
        },
    }
    registry_path = tmp_path / f"registry{registry_ext}"
    if registry_ext == ".yaml":
        registry_path.write_text(yaml.safe_dump(registry), encoding="utf-8")
    else:
        registry_path.write_text(json.dumps(registry), encoding="utf-8")

    out_json = tmp_path / "out" / "report.json"
    out_md = tmp_path / "out" / "report.md"
    rc = cli.main(
        [
            "--registry",
            str(registry_path),
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    assert out_md.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["summary_counts"] == {"KEEP": 3, "KILL": 1, "INCONCLUSIVE": 1}
    statuses = {d["gate_id"]: d["status"] for d in payload["decisions"]}
    assert statuses == {
        "gate1": "KEEP",
        "gate2": "KILL",
        "gate3": "KEEP",
        "gate4": "INCONCLUSIVE",
        "gate5": "KEEP",
    }

    md = out_md.read_text(encoding="utf-8")
    assert "gate1" in md
    assert "KEEP" in md
    assert "KILL" in md
    assert "INCONCLUSIVE" in md


def test_ablation_edge_cases_dedupe_nonpositive_disjoint_and_zero_elapsed(
    tmp_path: Path,
) -> None:
    from lumen.analysis import GateSpec, RunPoint, evaluate_ablation_gate, load_run_series

    spec = GateSpec(
        gate_id="gate1",
        name="Dense vs MoE",
        baseline_name="gate1_dense",
        candidate_name="gate1_moe",
        min_bpb_gain=0.005,
    )

    # Duplicate cumulative_flops in load_run_series keeps latest (highest step)
    p = _write_jsonl(
        tmp_path / "dupes.jsonl",
        [
            {
                "step": 10,
                "cumulative_flops": 1e12,
                "elapsed_s": 10.0,
                "val_bpb": 1.50,
                "val_loss": 4.0,
                "tok_per_s": 100.0,
            },
            {
                "step": 12,
                "cumulative_flops": 1e12,
                "elapsed_s": 12.0,
                "val_bpb": 1.45,
                "val_loss": 3.8,
                "tok_per_s": 105.0,
            },
            {
                "step": 100,
                "cumulative_flops": 1e13,
                "elapsed_s": 100.0,
                "val_bpb": 1.20,
                "val_loss": 3.2,
                "tok_per_s": 110.0,
            },
        ],
    )
    loaded = load_run_series(p)
    assert [pt.step for pt in loaded] == [12, 100]
    assert math.isclose(loaded[0].val_bpb, 1.45)

    # Duplicate cumulative_flops collapsing to 1 unique point -> INCONCLUSIVE
    dup_one = [
        RunPoint(step=10, cumulative_flops=1e13, elapsed_s=10.0, val_bpb=1.50, val_loss=4.0, tok_per_s=100.0),
        RunPoint(step=12, cumulative_flops=1e13, elapsed_s=12.0, val_bpb=1.40, val_loss=3.8, tok_per_s=100.0),
    ]
    valid_two = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.48, val_loss=3.9, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.18, val_loss=3.1, tok_per_s=100.0),
    ]
    dec_dup_one = evaluate_ablation_gate(spec, dup_one, valid_two)
    assert dec_dup_one.status == "INCONCLUSIVE"
    assert dec_dup_one.bpb_gain is None

    # Duplicate cumulative_flops with >= 2 unique points uses latest step
    base_dup_multi = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.50, val_loss=4.0, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.30, val_loss=3.5, tok_per_s=100.0),
        RunPoint(step=105, cumulative_flops=1e13, elapsed_s=105.0, val_bpb=1.20, val_loss=3.2, tok_per_s=100.0),
    ]
    dec_dup_multi = evaluate_ablation_gate(spec, base_dup_multi, valid_two)
    assert dec_dup_multi.status == "KEEP"
    assert dec_dup_multi.baseline_bpb is not None
    assert math.isclose(dec_dup_multi.baseline_bpb, 1.20, abs_tol=1e-9)

    # Non-positive cumulative_flops -> INCONCLUSIVE
    nonpos = [
        RunPoint(step=0, cumulative_flops=0.0, elapsed_s=0.0, val_bpb=1.50, val_loss=4.0, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=100.0, val_bpb=1.20, val_loss=3.2, tok_per_s=100.0),
    ]
    dec_nonpos = evaluate_ablation_gate(spec, nonpos, valid_two)
    assert dec_nonpos.status == "INCONCLUSIVE"
    assert dec_nonpos.bpb_gain is None

    # Disjoint FLOP ranges -> INCONCLUSIVE
    disjoint_a = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=10.0, val_bpb=1.50, val_loss=4.0, tok_per_s=100.0),
        RunPoint(step=20, cumulative_flops=2e12, elapsed_s=20.0, val_bpb=1.40, val_loss=3.8, tok_per_s=100.0),
    ]
    disjoint_b = [
        RunPoint(step=30, cumulative_flops=3e12, elapsed_s=30.0, val_bpb=1.35, val_loss=3.7, tok_per_s=100.0),
        RunPoint(step=40, cumulative_flops=4e12, elapsed_s=40.0, val_bpb=1.25, val_loss=3.5, tok_per_s=100.0),
    ]
    dec_disjoint = evaluate_ablation_gate(spec, disjoint_a, disjoint_b)
    assert dec_disjoint.status == "INCONCLUSIVE"
    assert dec_disjoint.bpb_gain is None

    # base_elapsed == 0.0 -> wall_clock_speedup is None
    base_zero_elapsed = [
        RunPoint(step=10, cumulative_flops=1e12, elapsed_s=0.0, val_bpb=1.50, val_loss=4.0, tok_per_s=100.0),
        RunPoint(step=100, cumulative_flops=1e13, elapsed_s=0.0, val_bpb=1.20, val_loss=3.2, tok_per_s=100.0),
    ]
    dec_zero_elapsed = evaluate_ablation_gate(spec, base_zero_elapsed, valid_two)
    assert dec_zero_elapsed.status == "KEEP"
    assert dec_zero_elapsed.wall_clock_speedup is None

