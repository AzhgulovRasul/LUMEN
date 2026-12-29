"""Analytical FLOP accounting, ablation gates, scaling laws, and TRC proposal helpers for LUMEN."""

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
from lumen.analysis.scaling import (
    TPU_V5E_BF16_FLOPS_PER_S,
    TPU_V6E_BF16_FLOPS_PER_S,
    Rung3Forecast,
    ScalingLawFit,
    ScalingModelType,
    ScalingPoint,
    extract_scaling_point_from_jsonl,
    fit_scaling_law,
    forecast_rung3,
    predict_val_loss,
    render_scaling_markdown,
)
from lumen.analysis.trc_proposal import TRCProposalInputs, build_trc_proposal

__all__ = [
    "DEFAULT_ABLA_GATES",
    "TPU_V5E_BF16_FLOPS_PER_S",
    "TPU_V6E_BF16_FLOPS_PER_S",
    "AblationSuiteReport",
    "FlopBreakdown",
    "GateDecision",
    "GateSpec",
    "RunPoint",
    "Rung3Forecast",
    "ScalingLawFit",
    "ScalingModelType",
    "ScalingPoint",
    "TRCProposalInputs",
    "build_trc_proposal",
    "estimate_flops_per_token",
    "estimate_step_flops",
    "evaluate_ablation_gate",
    "evaluate_all_gates",
    "extract_scaling_point_from_jsonl",
    "fit_scaling_law",
    "forecast_rung3",
    "load_run_series",
    "predict_val_loss",
    "render_ablation_markdown",
    "render_scaling_markdown",
    "save_ablation_report",
]
