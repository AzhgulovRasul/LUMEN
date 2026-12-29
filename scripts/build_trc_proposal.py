"""CLI entrypoint for building a Google Cloud TRC grant proposal Markdown package."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import yaml

from lumen.analysis.ablations import AblationSuiteReport, GateDecision, GateStatus
from lumen.analysis.scaling import Rung3Forecast, ScalingLawFit, ScalingModelType
from lumen.analysis.trc_proposal import TRCProposalInputs, build_trc_proposal
from lumen.config import LumenConfig, load_config


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        candidate = base_dir / p
        return candidate if candidate.exists() else p
    return p


def _load_ablation_report(path: Path) -> AblationSuiteReport:
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Ablation report {path} must contain a JSON object.")
    raw_decisions = raw.get("decisions")
    if not isinstance(raw_decisions, list):
        raise TypeError(f"Field 'decisions' in {path} must be a list.")

    decisions: list[GateDecision] = []
    for entry in raw_decisions:
        if not isinstance(entry, dict):
            raise TypeError(f"Each decision in {path} must be a JSON object.")
        status_raw = str(entry["status"])
        if status_raw not in ("KEEP", "KILL", "INCONCLUSIVE"):
            raise ValueError(f"Invalid gate status {status_raw!r} in {path}")
        decisions.append(
            GateDecision(
                gate_id=str(entry["gate_id"]),
                name=str(entry["name"]),
                status=cast(GateStatus, status_raw),
                common_flops=float(entry["common_flops"]),
                baseline_bpb=(
                    float(entry["baseline_bpb"]) if entry.get("baseline_bpb") is not None else None
                ),
                candidate_bpb=(
                    float(entry["candidate_bpb"])
                    if entry.get("candidate_bpb") is not None
                    else None
                ),
                bpb_gain=float(entry["bpb_gain"]) if entry.get("bpb_gain") is not None else None,
                wall_clock_speedup=(
                    float(entry["wall_clock_speedup"])
                    if entry.get("wall_clock_speedup") is not None
                    else None
                ),
                extra_checks=dict(entry.get("extra_checks", {})),
                rationale=str(entry["rationale"]),
            )
        )
    summary_counts = {str(k): int(v) for k, v in dict(raw.get("summary_counts", {})).items()}
    return AblationSuiteReport(decisions=tuple(decisions), summary_counts=summary_counts)


def _load_scaling_report(path: Path) -> tuple[ScalingLawFit, list[Rung3Forecast]]:
    raw: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Scaling report {path} must contain a JSON object.")
    fit_raw = raw.get("fit")
    forecasts_raw = raw.get("forecasts")
    if not isinstance(fit_raw, dict) or not isinstance(forecasts_raw, list):
        raise TypeError(f"Scaling report {path} must contain 'fit' object and 'forecasts' list.")

    model_type_raw = str(fit_raw["model_type"])
    if model_type_raw not in ("chinchilla_nd", "compute_power_law"):
        raise ValueError(f"Invalid scaling model_type {model_type_raw!r} in {path}")
    fit = ScalingLawFit(
        model_type=cast(ScalingModelType, model_type_raw),
        params={str(k): float(v) for k, v in dict(fit_raw["params"]).items()},
        r2=float(fit_raw["r2"]),
        rmse=float(fit_raw["rmse"]),
        converged=bool(fit_raw["converged"]),
        mean_bpb_per_nat=float(fit_raw["mean_bpb_per_nat"]),
        warnings=tuple(str(w) for w in fit_raw.get("warnings", [])),
    )

    forecasts: list[Rung3Forecast] = []
    for entry in forecasts_raw:
        if not isinstance(entry, dict):
            raise TypeError(f"Each forecast in {path} must be a JSON object.")
        forecasts.append(
            Rung3Forecast(
                target_tokens=int(entry["target_tokens"]),
                total_flops=float(entry["total_flops"]),
                predicted_val_loss=float(entry["predicted_val_loss"]),
                predicted_val_bpb=float(entry["predicted_val_bpb"]),
                tpu_v5e_chip_hours_mfu30=float(entry["tpu_v5e_chip_hours_mfu30"]),
                tpu_v5e_chip_hours_mfu40=float(entry["tpu_v5e_chip_hours_mfu40"]),
                tpu_v6e_chip_hours_mfu35=float(entry["tpu_v6e_chip_hours_mfu35"]),
            )
        )
    return fit, forecasts


def _load_dataset_licenses(raw: Any, spec_path: Path) -> list[tuple[str, str]]:
    if isinstance(raw, dict):
        return [(str(k), str(v)) for k, v in raw.items()]
    if isinstance(raw, list):
        pairs: list[tuple[str, str]] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise ValueError(
                    f"dataset_licenses[{idx}] in {spec_path} must be a [dataset, license] pair"
                )
            pairs.append((str(item[0]), str(item[1])))
        return pairs
    raise TypeError(f"dataset_licenses in {spec_path} must be a list of pairs or mapping")


def _load_spec(path: Path) -> TRCProposalInputs:
    text = path.read_text(encoding="utf-8")
    raw: Any = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise TypeError(f"TRC proposal spec {path} must contain a JSON/YAML mapping.")

    base_dir = path.parent
    raw_rungs = raw.get("rung_configs")
    if not isinstance(raw_rungs, dict) or not raw_rungs:
        raise ValueError(f"Field 'rung_configs' in {path} must be a non-empty mapping.")
    rung_configs: dict[str, LumenConfig] = {
        str(name): load_config(_resolve_path(str(cfg_p), base_dir))
        for name, cfg_p in raw_rungs.items()
    }

    ablation_path = _resolve_path(str(raw["ablation_report_json"]), base_dir)
    scaling_path = _resolve_path(str(raw["scaling_report_json"]), base_dir)
    ablation_report = _load_ablation_report(ablation_path)
    scaling_fit, forecasts = _load_scaling_report(scaling_path)
    dataset_licenses = _load_dataset_licenses(raw.get("dataset_licenses"), path)

    eval_summary_md = str(raw.get("eval_summary_md", ""))
    if not eval_summary_md and raw.get("eval_summary_md_path"):
        eval_summary_md = _resolve_path(str(raw["eval_summary_md_path"]), base_dir).read_text(
            encoding="utf-8"
        )

    return TRCProposalInputs(
        project_name=str(raw["project_name"]),
        applicant_summary=str(raw["applicant_summary"]),
        rung_configs=rung_configs,
        ablation_report=ablation_report,
        scaling_fit=scaling_fit,
        forecasts=forecasts,
        dataset_licenses=dataset_licenses,
        eval_summary_md=eval_summary_md,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a Google Cloud TRC grant proposal Markdown package for LUMEN."
    )
    parser.add_argument(
        "--spec",
        type=Path,
        required=True,
        help="Path to JSON or YAML TRC proposal specification.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination path for the rendered TRC proposal Markdown.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inputs = _load_spec(args.spec)
    proposal_md = build_trc_proposal(inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(proposal_md, encoding="utf-8")
    print(f"[trc] Wrote proposal ({len(proposal_md)} chars) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
