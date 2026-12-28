"""Unified evaluation suite runner aggregating all LUMEN benchmark adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from lumen.eval.base import (
    EvalAdapter,
    EvalDtype,
    EvalSuiteReport,
    EvalTaskResult,
    LumenTorchEvaluator,
    resolve_torch_dtype,
)
from lumen.eval.bfcl_eval import BFCLAdapter
from lumen.eval.code_eval import LiveCodeBenchAdapter
from lumen.eval.design2code_eval import Design2CodeAdapter
from lumen.eval.lm_harness import LumenLMHarnessAdapter
from lumen.eval.ruler_eval import RULERAdapter
from lumen.eval.vlm_eval import LumenVLMEvalAdapter

ALL_SUITES: tuple[str, ...] = (
    "lm_harness",
    "vlm_eval",
    "livecodebench",
    "bfcl",
    "design2code",
    "ruler",
)


@dataclass(frozen=True)
class EvalSuiteConfig:
    """Configuration for running one or more LUMEN evaluation suites."""

    model_dir: Path
    tokenizer_path: Path
    suites: tuple[str, ...] = ALL_SUITES
    device: str = "cpu"
    dtype: EvalDtype = "float32"
    smoke: bool = False
    output_json: Path | None = None
    output_markdown: Path | None = None

    def __post_init__(self) -> None:
        if not self.suites:
            raise ValueError(
                f"suites must not be empty; expected a subset of {ALL_SUITES}"
            )
        unknown = [name for name in self.suites if name not in ALL_SUITES]
        if unknown:
            raise ValueError(
                f"Unknown eval suite(s): {unknown}; expected choices from {ALL_SUITES}"
            )
        resolve_torch_dtype(self.dtype)


def _build_adapter(suite_name: str) -> EvalAdapter:
    if suite_name == "lm_harness":
        return LumenLMHarnessAdapter()
    if suite_name == "vlm_eval":
        return LumenVLMEvalAdapter()
    if suite_name == "livecodebench":
        return LiveCodeBenchAdapter()
    if suite_name == "bfcl":
        return BFCLAdapter()
    if suite_name == "design2code":
        return Design2CodeAdapter()
    if suite_name == "ruler":
        return RULERAdapter()
    raise ValueError(
        f"Unknown eval suite: {suite_name!r}; expected one of {ALL_SUITES}"
    )


def _compute_summary_metrics(results: Sequence[EvalTaskResult]) -> dict[str, float]:
    by_suite: dict[str, list[float]] = {}
    all_values: list[float] = []
    for res in results:
        for val in res.metrics.values():
            fval = float(val)
            by_suite.setdefault(res.suite, []).append(fval)
            all_values.append(fval)

    summary: dict[str, float] = {
        f"{suite}_mean": sum(vals) / len(vals)
        for suite, vals in by_suite.items()
        if vals
    }
    if all_values:
        summary["overall_mean"] = sum(all_values) / len(all_values)
    return summary


def run_eval_suite(cfg: EvalSuiteConfig) -> EvalSuiteReport:
    """Load an exported HF LUMEN bundle, run configured suites, and optionally save reports."""
    evaluator = LumenTorchEvaluator.from_pretrained(
        cfg.model_dir,
        cfg.tokenizer_path,
        device=cfg.device,
        dtype=cfg.dtype,
    )

    results: list[EvalTaskResult] = []
    for suite_name in cfg.suites:
        adapter = _build_adapter(suite_name)
        results.extend(adapter.evaluate(evaluator, smoke=cfg.smoke))

    summary_metrics = _compute_summary_metrics(results)
    report = EvalSuiteReport(
        model_dir=str(cfg.model_dir),
        results=results,
        summary_metrics=summary_metrics,
    )

    if cfg.output_json is not None:
        report.save_json(cfg.output_json)
    if cfg.output_markdown is not None:
        cfg.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        cfg.output_markdown.write_text(report.to_markdown(), encoding="utf-8")

    return report
