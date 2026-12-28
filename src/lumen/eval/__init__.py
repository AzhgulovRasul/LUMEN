"""Evaluation core framework and benchmark adapters for LUMEN."""

from __future__ import annotations

from lumen.eval.base import (
    EvalAdapter,
    EvalDtype,
    EvalSuiteReport,
    EvalTaskResult,
    LumenTorchEvaluator,
    MultimodalInputs,
    resolve_torch_dtype,
    truncate_at_stop,
)
from lumen.eval.lm_harness import (
    GenerativeMathItem,
    LumenLMHarnessAdapter,
    MultipleChoiceItem,
    build_lm_eval_cli_command,
)
from lumen.eval.vlm_eval import LumenVLMEvalAdapter, VLMEvalItem

__all__ = [
    "EvalAdapter",
    "EvalDtype",
    "EvalSuiteReport",
    "EvalTaskResult",
    "GenerativeMathItem",
    "LumenLMHarnessAdapter",
    "LumenTorchEvaluator",
    "LumenVLMEvalAdapter",
    "MultimodalInputs",
    "MultipleChoiceItem",
    "VLMEvalItem",
    "build_lm_eval_cli_command",
    "resolve_torch_dtype",
    "truncate_at_stop",
]
