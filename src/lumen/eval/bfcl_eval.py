"""BFCL-style AST tool-calling and irrelevance evaluation wrapper for LUMEN."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from lumen.eval.base import EvalTaskResult, LumenTorchEvaluator

_TOOL_CALL_OPEN = "<|tool_call|>"
_TOOL_CALL_CLOSE = "<|/tool_call|>"
_TOOL_RESULT_TAG = "<|tool_result|>"


@dataclass(frozen=True)
class BFCLCase:
    """Single function-calling or irrelevance evaluation case."""

    case_id: str
    prompt: str
    expected: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...] = ()
    allow_no_call: bool = False


_DEFAULT_BFCL_CASES: tuple[BFCLCase, ...] = (
    BFCLCase(
        case_id="weather_paris",
        prompt=(
            "Available tool: get_weather(city: str, unit: str).\n"
            "User: What is the weather in Paris in celsius?\n"
            "Respond with <|tool_call|> JSON."
        ),
        tools=(
            {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
                    "required": ["city", "unit"],
                },
            },
        ),
        expected=({"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}},),
    ),
    BFCLCase(
        case_id="search_docs",
        prompt=(
            "Available tool: search_docs(query: str, limit: int).\n"
            "User: Search the docs for 'delta rule' with limit 3.\n"
            "Respond with <|tool_call|> JSON."
        ),
        tools=(
            {
                "name": "search_docs",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                    "required": ["query", "limit"],
                },
            },
        ),
        expected=({"name": "search_docs", "arguments": {"query": "delta rule", "limit": 3}},),
    ),
    BFCLCase(
        case_id="irrelevance_joke",
        prompt=(
            "Available tool: get_weather(city: str, unit: str).\n"
            "User: Write a short haiku about mountains.\n"
            "Do not call a tool if none applies."
        ),
        expected=(),
        allow_no_call=True,
    ),
    BFCLCase(
        case_id="irrelevance_math",
        prompt=(
            "Available tool: get_weather(city: str, unit: str).\n"
            "User: Explain what a prime number is.\n"
            "Do not call a tool if none applies."
        ),
        expected=(),
        allow_no_call=True,
    ),
)


def _strict_equal(left: Any, right: Any) -> bool:
    """Compare JSON values strictly without conflating ``bool`` and ``int``."""
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        if set(left.keys()) != set(right.keys()):
            return False
        return all(_strict_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        if len(left) != len(right):
            return False
        return all(_strict_equal(a, b) for a, b in zip(left, right, strict=True))
    return bool(left == right)


def _coerce_parsed_calls(obj: Any) -> list[dict[str, Any]] | None:
    if isinstance(obj, dict):
        return [obj]
    if isinstance(obj, list) and all(isinstance(item, dict) for item in obj):
        return list(obj)
    return None


def _clip_tool_payload(segment: str) -> str:
    cutoff = len(segment)
    for marker in (_TOOL_CALL_CLOSE, _TOOL_RESULT_TAG):
        idx = segment.find(marker)
        if idx != -1 and idx < cutoff:
            cutoff = idx
    return segment[:cutoff].strip()


class BFCLAdapter:
    """Offline BFCL-style adapter scoring strict JSON tool-call AST and irrelevance."""

    name: str = "bfcl"

    def __init__(
        self,
        cases: Sequence[BFCLCase] = _DEFAULT_BFCL_CASES,
        *,
        max_new_tokens: int = 64,
    ) -> None:
        self._cases = tuple(cases)
        self._max_new_tokens = max_new_tokens

    @staticmethod
    def parse_tool_calls(text: str) -> list[dict[str, Any]] | None:
        """Extract tool-call dicts from ``<|tool_call|>`` blocks or raw JSON fallback.

        Returns ``None`` on malformed JSON or when no valid tool-call payload is present.
        """
        if _TOOL_CALL_OPEN in text:
            segments = text.split(_TOOL_CALL_OPEN)[1:]
            calls: list[dict[str, Any]] = []
            for idx, segment in enumerate(segments):
                payload = _clip_tool_payload(segment)
                if not payload:
                    # Allow repeated `<|tool_call|>` used as a closing delimiter
                    # when preceding blocks were valid and this trailing segment is empty.
                    if idx == len(segments) - 1 and calls:
                        continue
                    return None
                try:
                    parsed_obj = json.loads(payload)
                except json.JSONDecodeError:
                    return None
                coerced = _coerce_parsed_calls(parsed_obj)
                if coerced is None:
                    return None
                calls.extend(coerced)
            return calls if calls else None

        stripped = text.strip()
        if not stripped:
            return None
        try:
            parsed_obj = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        return _coerce_parsed_calls(parsed_obj)

    @staticmethod
    def score_tool_call(
        predicted: list[dict[str, Any]] | None,
        expected: Sequence[dict[str, Any]],
        *,
        allow_no_call: bool = False,
    ) -> tuple[float, str]:
        """Strictly compare predicted tool calls against expected schema and values."""
        if predicted is None:
            return 0.0, "invalid_or_unparsed_tool_call"

        if not expected:
            if not predicted:
                return 1.0, "no_call_correct"
            return 0.0, "unexpected_tool_call" if allow_no_call else "call_count_mismatch"

        if len(predicted) != len(expected):
            return 0.0, f"call_count_mismatch: got {len(predicted)}, expected {len(expected)}"

        for idx, (pred_call, exp_call) in enumerate(zip(predicted, expected, strict=True)):
            pred_name = pred_call.get("name")
            exp_name = exp_call.get("name")
            if not isinstance(pred_name, str) or not pred_name or pred_name != exp_name:
                return 0.0, f"call[{idx}]_name_mismatch: got {pred_name!r}, expected {exp_name!r}"

            pred_args = pred_call.get("arguments", {})
            exp_args = exp_call.get("arguments", {})
            if not isinstance(pred_args, dict) or not isinstance(exp_args, dict):
                return 0.0, f"call[{idx}]_arguments_not_object"

            if set(pred_args.keys()) != set(exp_args.keys()):
                return (
                    0.0,
                    (
                        f"call[{idx}]_arg_keys_mismatch: "
                        f"got {sorted(pred_args.keys())}, expected {sorted(exp_args.keys())}"
                    ),
                )

            for key in exp_args:
                if not _strict_equal(pred_args[key], exp_args[key]):
                    return 0.0, f"call[{idx}]_arg_value_mismatch:{key}"

        return 1.0, "exact_match"

    def _score_case(
        self,
        raw_output: str,
        case: BFCLCase,
    ) -> tuple[float, str, list[dict[str, Any]] | None]:
        parsed = self.parse_tool_calls(raw_output)
        if (
            case.allow_no_call
            and not case.expected
            and parsed is None
            and _TOOL_CALL_OPEN not in raw_output
            and "{" not in raw_output
            and "[" not in raw_output
        ):
            parsed = []
        score, reason = self.score_tool_call(
            parsed,
            case.expected,
            allow_no_call=case.allow_no_call,
        )
        return score, reason, parsed

    def evaluate(
        self,
        evaluator: LumenTorchEvaluator,
        *,
        smoke: bool = False,
    ) -> list[EvalTaskResult]:
        """Evaluate AST tool-call accuracy and irrelevance (no-call) accuracy."""
        ast_cases = [c for c in self._cases if c.expected]
        irrel_cases = [c for c in self._cases if not c.expected and c.allow_no_call]

        if smoke:
            ast_cases = ast_cases[:1]
            irrel_cases = irrel_cases[:1]
        max_toks = min(self._max_new_tokens, 16) if smoke else self._max_new_tokens

        results: list[EvalTaskResult] = []
        for task_name, group in (
            ("ast_accuracy", ast_cases),
            ("irrelevance_accuracy", irrel_cases),
        ):
            if not group:
                continue
            total = 0.0
            details: list[dict[str, Any]] = []
            for case in group:
                raw_output = evaluator.generate(case.prompt, max_new_tokens=max_toks)
                score, reason, parsed = self._score_case(raw_output, case)
                total += score
                details.append(
                    {
                        "case_id": case.case_id,
                        "score": score,
                        "reason": reason,
                        "parsed": parsed,
                        "raw_output": raw_output[:300],
                    }
                )
            acc = total / len(group)
            results.append(
                EvalTaskResult(
                    suite=self.name,
                    task=task_name,
                    metrics={task_name: float(acc)},
                    num_samples=len(group),
                    details=details,
                )
            )
        return results
