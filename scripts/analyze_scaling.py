"""CLI entrypoint for fitting LUMEN scaling laws and forecasting Rung 3 (4.04B) compute."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from lumen.analysis.scaling import (
    ScalingPoint,
    extract_scaling_point_from_jsonl,
    fit_scaling_law,
    forecast_rung3,
    render_scaling_markdown,
)
from lumen.config import load_config


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        candidate = base_dir / p
        return candidate if candidate.exists() else p
    return p


def _load_points(path: Path) -> list[ScalingPoint]:
    text = path.read_text(encoding="utf-8")
    raw: Any = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(raw, list):
        raise TypeError(f"Points file {path} must contain a JSON/YAML list of scaling points.")

    base_dir = path.parent
    points: list[ScalingPoint] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise TypeError(f"points[{idx}] in {path} must be a mapping")
        if "metrics_jsonl" in entry:
            cfg_path = _resolve_path(str(entry["config"]), base_dir)
            metrics_path = _resolve_path(str(entry["metrics_jsonl"]), base_dir)
            cfg = load_config(cfg_path)
            point = extract_scaling_point_from_jsonl(
                rung=str(entry["rung"]),
                cfg=cfg,
                metrics_jsonl=metrics_path,
                seq_len=int(entry["seq_len"]),
                is_annealed=bool(entry.get("is_annealed", True)),
            )
            points.append(point)
        else:
            points.append(
                ScalingPoint(
                    rung=str(entry["rung"]),
                    total_params=int(entry["total_params"]),
                    active_non_emb_params=int(entry["active_non_emb_params"]),
                    tokens=int(entry["tokens"]),
                    flops=float(entry["flops"]),
                    val_loss=float(entry["val_loss"]),
                    val_bpb=float(entry["val_bpb"]),
                    is_annealed=bool(entry.get("is_annealed", True)),
                )
            )
    return points


def _parse_token_budgets(raw: str) -> list[int]:
    budgets = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not budgets:
        raise ValueError(f"--token-budgets must specify at least one integer, got {raw!r}")
    return budgets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit LUMEN scaling laws and forecast Rung 3 (4.04B) validation loss & TPU hours."
    )
    parser.add_argument(
        "--points-json",
        type=Path,
        required=True,
        help=(
            "Path to JSON/YAML list of {rung, config, metrics_jsonl, seq_len, is_annealed?} "
            "or direct ScalingPoint dicts."
        ),
    )
    parser.add_argument(
        "--rung3-config",
        type=Path,
        required=True,
        help="Path to Rung 3 LumenConfig YAML file.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=8192,
        help="Sequence length for Rung 3 FLOP accounting (default: 8192).",
    )
    parser.add_argument(
        "--token-budgets",
        type=str,
        default="2000000000000,5000000000000",
        help="Comma-separated target token budgets (default: 2T,5T).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Destination path for JSON scaling report.",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        required=True,
        help="Destination path for Markdown scaling report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    points = _load_points(args.points_json)
    rung3_cfg = load_config(args.rung3_config)
    budgets = _parse_token_budgets(args.token_budgets)

    fit = fit_scaling_law(points)
    forecasts = forecast_rung3(fit, rung3_cfg, seq_len=args.seq_len, token_budgets=budgets)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "points": [asdict(p) for p in points],
        "fit": {
            "model_type": fit.model_type,
            "params": dict(fit.params),
            "r2": fit.r2,
            "rmse": fit.rmse,
            "converged": fit.converged,
            "mean_bpb_per_nat": fit.mean_bpb_per_nat,
            "warnings": list(fit.warnings),
        },
        "forecasts": [asdict(f) for f in forecasts],
    }
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    args.output_markdown.write_text(
        render_scaling_markdown(points, fit, forecasts), encoding="utf-8"
    )
    print(
        f"[scaling] model={fit.model_type} converged={fit.converged} "
        f"r2={fit.r2:.6f} rmse={fit.rmse:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
