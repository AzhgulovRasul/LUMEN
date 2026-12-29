"""Analytical FLOP accounting, ablation gates, and scaling analysis helpers for LUMEN."""

from lumen.analysis.ablations import (
    DEFAULT_ABLA_GATES,
    AblationSuiteReport,
    GateDecision,
    GateSpec,
    RunPoint,
    evaluate_ablation_gate,
    evaluate_all_gates,
    load_run_series,
    render_ablation_markdown,
    save_ablation_report,
)
from lumen.analysis.flops import FlopBreakdown, estimate_flops_per_token, estimate_step_flops

__all__ = [
    "DEFAULT_ABLA_GATES",
    "AblationSuiteReport",
    "FlopBreakdown",
    "GateDecision",
    "GateSpec",
    "RunPoint",
    "estimate_flops_per_token",
    "estimate_step_flops",
    "evaluate_ablation_gate",
    "evaluate_all_gates",
    "load_run_series",
    "render_ablation_markdown",
    "save_ablation_report",
]
