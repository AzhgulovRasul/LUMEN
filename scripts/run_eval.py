"""CLI entrypoint for running LUMEN evaluation suites on an exported HF bundle."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from lumen.eval.base import EvalDtype
from lumen.eval.suite import ALL_SUITES, EvalSuiteConfig, run_eval_suite


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run LUMEN evaluation suites against an exported HuggingFace bundle."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to exported HuggingFace model bundle directory.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to tokenizer.json file.",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default=",".join(ALL_SUITES),
        help=(
            "Comma-separated list of evaluation suites to run "
            f"(default: {','.join(ALL_SUITES)})."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device string (default: cpu).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Model evaluation dtype (default: float32).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke subsets with reduced token budgets.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write evaluation report JSON.",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="Optional path to write evaluation report Markdown.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    suites = tuple(part.strip() for part in args.suites.split(",") if part.strip())
    dtype = cast(EvalDtype, args.dtype)

    cfg = EvalSuiteConfig(
        model_dir=args.model_dir,
        tokenizer_path=args.tokenizer,
        suites=suites,
        device=args.device,
        dtype=dtype,
        smoke=bool(args.smoke),
        output_json=args.output_json,
        output_markdown=args.output_markdown,
    )
    report = run_eval_suite(cfg)

    for res in report.results:
        metrics_str = ", ".join(f"{k}={v:.4f}" for k, v in sorted(res.metrics.items()))
        print(f"[{res.suite}/{res.task}] n={res.num_samples} {metrics_str}")
    if "overall_mean" in report.summary_metrics:
        print(f"overall_mean={report.summary_metrics['overall_mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
