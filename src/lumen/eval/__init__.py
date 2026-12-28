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
from lumen.eval.bfcl_eval import BFCLAdapter, BFCLCase
from lumen.eval.code_eval import CodeProblem, LiveCodeBenchAdapter
from lumen.eval.design2code_eval import Design2CodeAdapter, Design2CodeCase
from lumen.eval.lm_harness import (
    GenerativeMathItem,
    LumenLMHarnessAdapter,
    MultipleChoiceItem,
    build_lm_eval_cli_command,
)
from lumen.eval.ruler_eval import RULERAdapter
from lumen.eval.suite import ALL_SUITES, EvalSuiteConfig, run_eval_suite
from lumen.eval.vlm_eval import LumenVLMEvalAdapter, VLMEvalItem

__all__ = [
    "ALL_SUITES",
    "BFCLAdapter",
    "BFCLCase",
    "CodeProblem",
    "Design2CodeAdapter",
    "Design2CodeCase",
    "EvalAdapter",
    "EvalDtype",
    "EvalSuiteConfig",
    "EvalSuiteReport",
    "EvalTaskResult",
    "GenerativeMathItem",
    "LiveCodeBenchAdapter",
    "LumenLMHarnessAdapter",
    "LumenTorchEvaluator",
    "LumenVLMEvalAdapter",
    "MultimodalInputs",
    "MultipleChoiceItem",
    "RULERAdapter",
    "VLMEvalItem",
    "build_lm_eval_cli_command",
    "resolve_torch_dtype",
    "run_eval_suite",
    "truncate_at_stop",
]
