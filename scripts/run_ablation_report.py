"""CLI entrypoint for evaluating Rung 0 ablation gates and writing JSON/Markdown reports."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from lumen.analysis.ablations import evaluate_all_gates, save_ablation_report

_ALLOWED_SERIES_KEYS = frozenset(
    {
        "baseline",
        "candidate",
        "baseline_long",
        "candidate_long",
        "baseline_text",
        "candidate_text",
    }
)


def _load_registry(path: Path) -> dict[str, dict[str, Path]]:
    text = path.read_text(encoding="utf-8")
    raw: Any = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise TypeError(f"Registry file {path} must contain a mapping of gate_id -> series paths.")

    base_dir = path.parent
    registry: dict[str, dict[str, Path]] = {}
    for gate_id, entry in raw.items():
        if not isinstance(gate_id, str):
            raise TypeError(f"Gate id must be a string, got {gate_id!r}")
        if not isinstance(entry, dict):
            raise TypeError(f"Registry entry for '{gate_id}' must be a mapping.")
        unknown = set(entry.keys()) - _ALLOWED_SERIES_KEYS
        if unknown:
            raise ValueError(f"Unknown keys for gate '{gate_id}': {sorted(unknown)}")
        resolved_entry: dict[str, Path] = {}
        for key, raw_p in entry.items():
            if not isinstance(raw_p, str):
                raise TypeError(
                    f"Path for '{gate_id}.{key}' must be a string, got {raw_p!r}"
                )
            p = Path(raw_p)
            if not p.is_absolute():
                candidate = base_dir / p
                p = candidate if candidate.exists() else p
            resolved_entry[key] = p
        registry[gate_id] = resolved_entry
    return registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate LUMEN Rung 0 ablation gates and emit JSON and Markdown reports."
    )
    parser.add_argument(
        "--registry",
        type=Path,
        required=True,
        help="Path to JSON or YAML registry mapping gate_id to metrics JSONL paths.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Destination path for JSON ablation report.",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        required=True,
        help="Destination path for Markdown ablation report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    registry = _load_registry(args.registry)
    report = evaluate_all_gates(registry)
    save_ablation_report(report, args.output_json, args.output_markdown)
    for d in report.decisions:
        print(f"[{d.gate_id}] {d.status}: {d.rationale}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
