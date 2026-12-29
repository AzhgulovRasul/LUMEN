"""Controlled Rung 0 ablation gate definitions, interpolation, and kill-rule engine."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

GateStatus = Literal["KEEP", "KILL", "INCONCLUSIVE"]


@dataclass(frozen=True)
class GateSpec:
    """Specification for a single controlled ablation gate."""

    gate_id: str
    name: str
    baseline_name: str
    candidate_name: str
    min_bpb_gain: float = 0.005
    max_text_bpb_regression: float = 0.005
    min_flop_overlap_ratio: float = 0.5
    require_long_context: bool = False
    require_text_guard: bool = False


DEFAULT_ABLA_GATES: tuple[GateSpec, ...] = (
    GateSpec(
        gate_id="gate1",
        name="Dense vs Aux-Loss-Free MoE",
        baseline_name="gate1_dense",
        candidate_name="gate1_moe",
    ),
    GateSpec(
        gate_id="gate2",
        name="AdamW vs Muon+AdamW",
        baseline_name="gate2_adamw",
        candidate_name="gate2_muon_adamw",
    ),
    GateSpec(
        gate_id="gate3",
        name="Pure GQA vs 3:1 Gated DeltaNet + GQA",
        baseline_name="gate3_pure_gqa",
        candidate_name="gate3_hybrid_deltanet",
        require_long_context=True,
    ),
    GateSpec(
        gate_id="gate4",
        name="Single-Token vs MTP k=2",
        baseline_name="gate4_no_mtp",
        candidate_name="gate4_mtp_k2",
    ),
    GateSpec(
        gate_id="gate5",
        name="Unified Router vs Modality-Aware MoT + Shared Vision Expert",
        baseline_name="gate5_unified_vision",
        candidate_name="gate5_mot_vision",
        require_text_guard=True,
    ),
)


@dataclass(frozen=True)
class RunPoint:
    """A single validation evaluation record along a run's FLOP curve."""

    step: int
    cumulative_flops: float
    elapsed_s: float
    val_bpb: float
    val_loss: float
    tok_per_s: float


@dataclass(frozen=True)
class GateDecision:
    """Evaluation decision for a single ablation gate."""

    gate_id: str
    name: str
    status: GateStatus
    common_flops: float
    baseline_bpb: float | None
    candidate_bpb: float | None
    bpb_gain: float | None
    wall_clock_speedup: float | None
    extra_checks: dict[str, Any]
    rationale: str


@dataclass(frozen=True)
class AblationSuiteReport:
    """Aggregated report across all evaluated ablation gates."""

    decisions: tuple[GateDecision, ...]
    summary_counts: dict[str, int]


def _as_finite_float(value: Any, *, field_name: str, source: Path) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Expected numeric '{field_name}' in {source}, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"Non-finite '{field_name}' in {source}: {value!r}")
    return out


def _as_int(value: Any, *, field_name: str, source: Path) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return int(value)
        raise ValueError(f"Expected integer '{field_name}' in {source}, got {value!r}")
    return value


def _dedupe_and_sort_points(points: Sequence[RunPoint]) -> list[RunPoint]:
    """Sort by ``(cumulative_flops, step)`` and keep the latest record per unique FLOP count."""
    by_flops: dict[float, RunPoint] = {}
    for point in sorted(points, key=lambda p: (p.cumulative_flops, p.step)):
        by_flops[point.cumulative_flops] = point
    return list(by_flops.values())


def load_run_series(metrics_jsonl: Path, *, metric_key: str = "val_bpb") -> list[RunPoint]:
    """Load evaluation points from a metrics JSONL file, sorted by ``cumulative_flops``."""
    points: list[RunPoint] = []
    text = metrics_jsonl.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise TypeError(f"Expected JSON object at {metrics_jsonl}:{line_no}")
        if metric_key not in record or "cumulative_flops" not in record:
            continue
        if record[metric_key] is None or record["cumulative_flops"] is None:
            continue

        flops = _as_finite_float(
            record["cumulative_flops"], field_name="cumulative_flops", source=metrics_jsonl
        )
        val_bpb = _as_finite_float(
            record[metric_key], field_name=metric_key, source=metrics_jsonl
        )
        elapsed_s = (
            _as_finite_float(record["elapsed_s"], field_name="elapsed_s", source=metrics_jsonl)
            if record.get("elapsed_s") is not None
            else 0.0
        )
        val_loss = (
            _as_finite_float(record["val_loss"], field_name="val_loss", source=metrics_jsonl)
            if record.get("val_loss") is not None
            else 0.0
        )
        tok_per_s = (
            _as_finite_float(record["tok_per_s"], field_name="tok_per_s", source=metrics_jsonl)
            if record.get("tok_per_s") is not None
            else 0.0
        )
        step = (
            _as_int(record["step"], field_name="step", source=metrics_jsonl)
            if record.get("step") is not None
            else 0
        )
        points.append(
            RunPoint(
                step=step,
                cumulative_flops=flops,
                elapsed_s=elapsed_s,
                val_bpb=val_bpb,
                val_loss=val_loss,
                tok_per_s=tok_per_s,
            )
        )

    return _dedupe_and_sort_points(points)


def _interpolate_at_log_flops(points: Sequence[RunPoint], target_flops: float) -> tuple[float, float]:
    """Interpolate ``(val_bpb, elapsed_s)`` at ``log(target_flops)``."""
    if target_flops <= 0.0:
        raise ValueError(f"target_flops must be positive, got {target_flops}")
    ordered = _dedupe_and_sort_points(points)
    flops_arr = np.asarray([p.cumulative_flops for p in ordered], dtype=np.float64)
    if np.any(flops_arr <= 0.0):
        raise ValueError("All cumulative_flops values must be positive for log interpolation")
    log_x = np.log(flops_arr)
    target_x = float(np.log(target_flops))
    bpb_arr = np.asarray([p.val_bpb for p in ordered], dtype=np.float64)
    elapsed_arr = np.asarray([p.elapsed_s for p in ordered], dtype=np.float64)
    return float(np.interp(target_x, log_x, bpb_arr)), float(np.interp(target_x, log_x, elapsed_arr))


def _check_series_overlap(
    baseline_points: Sequence[RunPoint],
    candidate_points: Sequence[RunPoint],
    min_overlap_ratio: float,
    label: str,
) -> tuple[list[RunPoint], list[RunPoint], float, float, str | None]:
    base_sorted = _dedupe_and_sort_points(baseline_points)
    cand_sorted = _dedupe_and_sort_points(candidate_points)
    if len(base_sorted) < 2 or len(cand_sorted) < 2:
        return (
            [],
            [],
            0.0,
            0.0,
            (
                f"Insufficient {label} eval points (baseline={len(base_sorted)}, "
                f"candidate={len(cand_sorted)}; need >= 2 unique FLOP points each)."
            ),
        )
    base_min, base_max = base_sorted[0].cumulative_flops, base_sorted[-1].cumulative_flops
    cand_min, cand_max = cand_sorted[0].cumulative_flops, cand_sorted[-1].cumulative_flops
    if base_min <= 0.0 or cand_min <= 0.0:
        return (
            [],
            [],
            0.0,
            0.0,
            f"Non-positive {label} cumulative_flops encountered; cannot interpolate in log-FLOP space.",
        )

    common_flops = min(base_max, cand_max)
    max_flops = max(base_max, cand_max)
    overlap_ratio = common_flops / max_flops if max_flops > 0.0 else 0.0
    min_common = max(base_min, cand_min)

    if common_flops <= 0.0 or min_common > common_flops:
        return (
            [],
            [],
            common_flops,
            overlap_ratio,
            (
                f"No overlapping {label} FLOP range (common_flops={common_flops:.3e}, "
                f"min_common={min_common:.3e})."
            ),
        )
    if overlap_ratio < min_overlap_ratio:
        return (
            [],
            [],
            common_flops,
            overlap_ratio,
            (
                f"Insufficient {label} FLOP overlap ratio {overlap_ratio:.3f} "
                f"< required {min_overlap_ratio:.3f}."
            ),
        )
    return base_sorted, cand_sorted, common_flops, overlap_ratio, None


def _inconclusive(
    spec: GateSpec,
    rationale: str,
    *,
    common_flops: float = 0.0,
    extra_checks: dict[str, Any] | None = None,
) -> GateDecision:
    return GateDecision(
        gate_id=spec.gate_id,
        name=spec.name,
        status="INCONCLUSIVE",
        common_flops=common_flops,
        baseline_bpb=None,
        candidate_bpb=None,
        bpb_gain=None,
        wall_clock_speedup=None,
        extra_checks=dict(extra_checks) if extra_checks is not None else {},
        rationale=rationale,
    )


def evaluate_ablation_gate(
    spec: GateSpec,
    baseline_points: Sequence[RunPoint],
    candidate_points: Sequence[RunPoint],
    *,
    baseline_long_points: Sequence[RunPoint] | None = None,
    candidate_long_points: Sequence[RunPoint] | None = None,
    baseline_text_points: Sequence[RunPoint] | None = None,
    candidate_text_points: Sequence[RunPoint] | None = None,
) -> GateDecision:
    """Evaluate a single ablation gate under the log-FLOP-matched kill rule."""
    base_sorted, cand_sorted, common_flops, overlap_ratio, err = _check_series_overlap(
        baseline_points, candidate_points, spec.min_flop_overlap_ratio, "primary"
    )
    extra_checks: dict[str, Any] = {"overlap_ratio": overlap_ratio}
    if err is not None:
        return _inconclusive(spec, err, common_flops=common_flops, extra_checks=extra_checks)

    long_bpb_gain: float | None = None
    if spec.require_long_context:
        if baseline_long_points is None or candidate_long_points is None:
            return _inconclusive(
                spec,
                "Missing required long-context evaluation series.",
                common_flops=common_flops,
                extra_checks=extra_checks,
            )
        long_base_s, long_cand_s, long_common, long_overlap, long_err = _check_series_overlap(
            baseline_long_points,
            candidate_long_points,
            spec.min_flop_overlap_ratio,
            "long-context",
        )
        extra_checks["long_common_flops"] = long_common
        extra_checks["long_overlap_ratio"] = long_overlap
        if long_err is not None:
            return _inconclusive(
                spec, long_err, common_flops=common_flops, extra_checks=extra_checks
            )
        long_base_bpb, _ = _interpolate_at_log_flops(long_base_s, long_common)
        long_cand_bpb, _ = _interpolate_at_log_flops(long_cand_s, long_common)
        long_bpb_gain = long_base_bpb - long_cand_bpb
        extra_checks["long_baseline_bpb"] = long_base_bpb
        extra_checks["long_candidate_bpb"] = long_cand_bpb
        extra_checks["long_bpb_gain"] = long_bpb_gain

    text_regression: float | None = None
    if spec.require_text_guard:
        if baseline_text_points is None or candidate_text_points is None:
            return _inconclusive(
                spec,
                "Missing required text guard evaluation series.",
                common_flops=common_flops,
                extra_checks=extra_checks,
            )
        text_base_s, text_cand_s, text_common, text_overlap, text_err = _check_series_overlap(
            baseline_text_points,
            candidate_text_points,
            spec.min_flop_overlap_ratio,
            "text guard",
        )
        extra_checks["text_common_flops"] = text_common
        extra_checks["text_overlap_ratio"] = text_overlap
        if text_err is not None:
            return _inconclusive(
                spec, text_err, common_flops=common_flops, extra_checks=extra_checks
            )
        text_base_bpb, _ = _interpolate_at_log_flops(text_base_s, text_common)
        text_cand_bpb, _ = _interpolate_at_log_flops(text_cand_s, text_common)
        text_regression = text_cand_bpb - text_base_bpb
        extra_checks["text_baseline_bpb"] = text_base_bpb
        extra_checks["text_candidate_bpb"] = text_cand_bpb
        extra_checks["text_bpb_regression"] = text_regression

    base_bpb, base_elapsed = _interpolate_at_log_flops(base_sorted, common_flops)
    cand_bpb, cand_elapsed = _interpolate_at_log_flops(cand_sorted, common_flops)
    bpb_gain = base_bpb - cand_bpb
    speedup = (base_elapsed / cand_elapsed) if (base_elapsed > 0.0 and cand_elapsed > 0.0) else None

    kill_reasons: list[str] = []
    if bpb_gain < spec.min_bpb_gain:
        kill_reasons.append(f"bpb_gain={bpb_gain:.5f} < min_bpb_gain={spec.min_bpb_gain:.5f}")
    if spec.require_long_context and long_bpb_gain is not None and long_bpb_gain < 0.0:
        kill_reasons.append(f"long_bpb_gain={long_bpb_gain:.5f} < 0.0 (long-context regression)")
    if (
        spec.require_text_guard
        and text_regression is not None
        and text_regression > spec.max_text_bpb_regression
    ):
        kill_reasons.append(
            f"text_bpb_regression={text_regression:.5f} > "
            f"max_text_bpb_regression={spec.max_text_bpb_regression:.5f}"
        )

    if kill_reasons:
        status: GateStatus = "KILL"
        rationale = f"Killed: {'; '.join(kill_reasons)}."
    else:
        status = "KEEP"
        parts = [f"bpb_gain={bpb_gain:.5f} >= {spec.min_bpb_gain:.5f}"]
        if long_bpb_gain is not None:
            parts.append(f"long_bpb_gain={long_bpb_gain:.5f} >= 0.0")
        if text_regression is not None:
            parts.append(f"text_bpb_regression={text_regression:.5f} <= {spec.max_text_bpb_regression:.5f}")
        rationale = f"Kept: {'; '.join(parts)}."

    return GateDecision(
        gate_id=spec.gate_id,
        name=spec.name,
        status=status,
        common_flops=common_flops,
        baseline_bpb=base_bpb,
        candidate_bpb=cand_bpb,
        bpb_gain=bpb_gain,
        wall_clock_speedup=speedup,
        extra_checks=extra_checks,
        rationale=rationale,
    )


def evaluate_all_gates(
    gate_inputs: Mapping[str, Mapping[str, Path]],
    *,
    gates: Sequence[GateSpec] = DEFAULT_ABLA_GATES,
) -> AblationSuiteReport:
    """Evaluate all configured ablation gates from a registry mapping of JSONL paths."""
    decisions: list[GateDecision] = []
    counts: dict[str, int] = {"KEEP": 0, "KILL": 0, "INCONCLUSIVE": 0}

    for spec in gates:
        entry = gate_inputs.get(spec.gate_id)
        if entry is None or "baseline" not in entry or "candidate" not in entry:
            decision = _inconclusive(
                spec,
                f"Missing baseline/candidate metrics paths for gate '{spec.gate_id}'.",
            )
        else:
            baseline_pts = load_run_series(entry["baseline"])
            candidate_pts = load_run_series(entry["candidate"])
            baseline_long = (
                load_run_series(entry["baseline_long"]) if "baseline_long" in entry else None
            )
            candidate_long = (
                load_run_series(entry["candidate_long"]) if "candidate_long" in entry else None
            )
            baseline_text = (
                load_run_series(entry["baseline_text"]) if "baseline_text" in entry else None
            )
            candidate_text = (
                load_run_series(entry["candidate_text"]) if "candidate_text" in entry else None
            )
            decision = evaluate_ablation_gate(
                spec,
                baseline_pts,
                candidate_pts,
                baseline_long_points=baseline_long,
                candidate_long_points=candidate_long,
                baseline_text_points=baseline_text,
                candidate_text_points=candidate_text,
            )
        decisions.append(decision)
        counts[decision.status] = counts.get(decision.status, 0) + 1

    return AblationSuiteReport(decisions=tuple(decisions), summary_counts=counts)


def _fmt_float(value: float | None, precision: int = 4) -> str:
    return "-" if value is None else f"{value:.{precision}f}"


def render_ablation_markdown(report: AblationSuiteReport) -> str:
    """Render an :class:`AblationSuiteReport` as a Markdown summary table."""
    lines = [
        "# LUMEN Rung 0 Ablation Gate Report",
        "",
        (
            f"**Summary:** KEEP={report.summary_counts.get('KEEP', 0)}, "
            f"KILL={report.summary_counts.get('KILL', 0)}, "
            f"INCONCLUSIVE={report.summary_counts.get('INCONCLUSIVE', 0)}"
        ),
        "",
        "| Gate | Name | Status | Common FLOPs | Base BPB | Cand BPB | BPB Gain | Speedup | Rationale |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for d in report.decisions:
        flops_str = f"{d.common_flops:.3e}" if d.common_flops > 0.0 else "-"
        lines.append(
            f"| {d.gate_id} | {d.name} | {d.status} | {flops_str} | "
            f"{_fmt_float(d.baseline_bpb)} | {_fmt_float(d.candidate_bpb)} | "
            f"{_fmt_float(d.bpb_gain, 5)} | {_fmt_float(d.wall_clock_speedup, 2)} | "
            f"{d.rationale} |"
        )
    return "\n".join(lines) + "\n"


def save_ablation_report(report: AblationSuiteReport, json_path: Path, md_path: Path) -> None:
    """Write an :class:`AblationSuiteReport` to JSON and Markdown files."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "decisions": [asdict(d) for d in report.decisions],
        "summary_counts": dict(report.summary_counts),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_ablation_markdown(report), encoding="utf-8")
