"""lm-evaluation-harness compatible adapter and CLI command builder for LUMEN."""

from __future__ import annotations

import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lumen.eval.base import EvalTaskResult, LumenTorchEvaluator

_NUMBER_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


@dataclass(frozen=True)
class MultipleChoiceItem:
    """Single multiple-choice evaluation item scored by conditional log-likelihood."""

    prompt: str
    choices: tuple[str, ...]
    answer_index: int


@dataclass(frozen=True)
class GenerativeMathItem:
    """Single generative math evaluation item scored by exact numeric match."""

    prompt: str
    answer: str


_DEFAULT_ARC_C_ITEMS: tuple[MultipleChoiceItem, ...] = (
    MultipleChoiceItem(
        prompt="Question: What is the boiling point of water at sea level?\nAnswer:",
        choices=(" 100 degrees Celsius", " 0 degrees Celsius", " 50 degrees Celsius", " 200 degrees Celsius"),
        answer_index=0,
    ),
    MultipleChoiceItem(
        prompt="Question: Which planet is closest to the Sun?\nAnswer:",
        choices=(" Mars", " Mercury", " Jupiter", " Neptune"),
        answer_index=1,
    ),
)

_DEFAULT_MMLU_PRO_ITEMS: tuple[MultipleChoiceItem, ...] = (
    MultipleChoiceItem(
        prompt="Question: What is the capital of France?\nAnswer:",
        choices=(" Berlin", " Madrid", " Paris", " Rome"),
        answer_index=2,
    ),
    MultipleChoiceItem(
        prompt="Question: Which element has chemical symbol O?\nAnswer:",
        choices=(" Oxygen", " Gold", " Iron", " Carbon"),
        answer_index=0,
    ),
)

_DEFAULT_GSM8K_ITEMS: tuple[GenerativeMathItem, ...] = (
    GenerativeMathItem(
        prompt="Question: If you have 2 apples and buy 2 more, how many apples do you have?\nAnswer:",
        answer="4",
    ),
    GenerativeMathItem(
        prompt="Question: A store sells 10 books and has 3 left. How many books did it start with?\nAnswer:",
        answer="13",
    ),
)


def _extract_args(request: Any) -> tuple[Any, ...]:
    if hasattr(request, "args"):
        args = request.args
        return tuple(args) if isinstance(args, Sequence) and not isinstance(args, (str, bytes)) else (args,)
    if isinstance(request, tuple):
        return request
    return (request,)


def _extract_last_number(text: str) -> str | None:
    if "####" in text:
        after_marker = text.split("####")[-1].replace("$", "").strip()
        marker_matches = _NUMBER_RE.findall(after_marker)
        if marker_matches:
            return marker_matches[0].replace(",", "")
    cleaned = text.replace("$", "")
    matches = _NUMBER_RE.findall(cleaned)
    return matches[-1].replace(",", "") if matches else None


def build_lm_eval_cli_command(
    model_dir: Path | str,
    tasks: Sequence[str],
    output_path: Path | str,
    *,
    batch_size: str | int = 1,
    device: str = "cpu",
    dtype: str = "float32",
    limit: int | None = None,
) -> list[str]:
    """Build an ``lm_eval`` CLI invocation passing ``trust_remote_code=True``."""
    if not tasks:
        raise ValueError("tasks must be a non-empty sequence")
    model_args = f"pretrained={model_dir},trust_remote_code=True,dtype={dtype}"
    cmd = [
        sys.executable,
        "-m",
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        model_args,
        "--tasks",
        ",".join(tasks),
        "--batch_size",
        str(batch_size),
        "--device",
        device,
        "--output_path",
        str(output_path),
    ]
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    return cmd


class LumenLMHarnessAdapter:
    """Adapter exposing ``lm-evaluation-harness`` LM methods and offline smoke tasks."""

    name: str = "lm_harness"

    def __init__(
        self,
        evaluator: LumenTorchEvaluator | None = None,
        *,
        arc_c_items: Sequence[MultipleChoiceItem] = _DEFAULT_ARC_C_ITEMS,
        mmlu_pro_items: Sequence[MultipleChoiceItem] = _DEFAULT_MMLU_PRO_ITEMS,
        gsm8k_items: Sequence[GenerativeMathItem] = _DEFAULT_GSM8K_ITEMS,
        max_new_tokens: int = 16,
    ) -> None:
        self._evaluator = evaluator
        self._arc_c_items = tuple(arc_c_items)
        self._mmlu_pro_items = tuple(mmlu_pro_items)
        self._gsm8k_items = tuple(gsm8k_items)
        self._max_new_tokens = max_new_tokens

    def _require_evaluator(self) -> LumenTorchEvaluator:
        if self._evaluator is None:
            raise RuntimeError(
                "No LumenTorchEvaluator bound; pass evaluator=... to __init__ or call evaluate()"
            )
        return self._evaluator

    def loglikelihood(self, requests: Sequence[Any]) -> list[tuple[float, bool]]:
        """Score ``(context, continuation)`` requests matching ``lm_eval.api.model.LM``."""
        evaluator = self._require_evaluator()
        results: list[tuple[float, bool]] = []
        for req in requests:
            args = _extract_args(req)
            if len(args) != 2:
                raise ValueError(f"loglikelihood expects (context, continuation), got {args!r}")
            context, continuation = str(args[0]), str(args[1])
            results.append(evaluator.loglikelihood(context, continuation))
        return results

    def loglikelihood_rolling(self, requests: Sequence[Any]) -> list[float]:
        """Score rolling log-likelihood for text requests matching ``lm_eval.api.model.LM``."""
        evaluator = self._require_evaluator()
        results: list[float] = []
        for req in requests:
            args = _extract_args(req)
            if len(args) != 1:
                raise ValueError(f"loglikelihood_rolling expects (text,), got {args!r}")
            results.append(evaluator.loglikelihood_rolling(str(args[0])))
        return results

    def generate_until(self, requests: Sequence[Any]) -> list[str]:
        """Generate text up to stop sequences matching ``lm_eval.api.model.LM``."""
        evaluator = self._require_evaluator()
        outputs: list[str] = []
        for req in requests:
            args = _extract_args(req)
            if len(args) == 1:
                prompt = str(args[0])
                gen_kwargs: Mapping[str, Any] = {}
            elif len(args) == 2:
                prompt = str(args[0])
                if not isinstance(args[1], Mapping):
                    raise TypeError(
                        f"generate_until gen_kwargs must be a mapping, got {type(args[1]).__name__}"
                    )
                gen_kwargs = args[1]
            else:
                raise ValueError(f"generate_until expects (prompt, gen_kwargs), got {args!r}")

            raw_until = gen_kwargs.get("until", gen_kwargs.get("stop", ()))
            if isinstance(raw_until, str):
                stop: tuple[str, ...] = (raw_until,)
            elif isinstance(raw_until, Sequence):
                stop = tuple(str(s) for s in raw_until)
            else:
                stop = ()

            max_toks = int(
                gen_kwargs.get("max_gen_toks", gen_kwargs.get("max_new_tokens", self._max_new_tokens))
            )
            outputs.append(evaluator.generate(prompt, max_new_tokens=max_toks, stop=stop))
        return outputs

    def _eval_multiple_choice(
        self,
        evaluator: LumenTorchEvaluator,
        task_name: str,
        items: Sequence[MultipleChoiceItem],
    ) -> EvalTaskResult:
        correct = 0
        details: list[dict[str, Any]] = []
        for item in items:
            scores = [evaluator.loglikelihood(item.prompt, choice)[0] for choice in item.choices]
            pred_idx = max(range(len(scores)), key=lambda i: scores[i])
            is_ok = pred_idx == item.answer_index
            if is_ok:
                correct += 1
            details.append(
                {
                    "pred_index": pred_idx,
                    "answer_index": item.answer_index,
                    "correct": is_ok,
                    "scores": scores,
                }
            )
        acc = correct / len(items) if items else 0.0
        return EvalTaskResult(
            suite=self.name,
            task=task_name,
            metrics={"acc": float(acc)},
            num_samples=len(items),
            details=details,
        )

    def _eval_gsm8k(
        self,
        evaluator: LumenTorchEvaluator,
        items: Sequence[GenerativeMathItem],
        *,
        max_new_tokens: int,
    ) -> EvalTaskResult:
        correct = 0
        details: list[dict[str, Any]] = []
        for item in items:
            pred_text = evaluator.generate(
                item.prompt,
                max_new_tokens=max_new_tokens,
                stop=("\n",),
            )
            pred_num = _extract_last_number(pred_text)
            is_ok = pred_num == item.answer
            if is_ok:
                correct += 1
            details.append(
                {
                    "predicted": pred_text,
                    "extracted": pred_num,
                    "answer": item.answer,
                    "correct": is_ok,
                }
            )
        em = correct / len(items) if items else 0.0
        return EvalTaskResult(
            suite=self.name,
            task="gsm8k",
            metrics={"exact_match": float(em)},
            num_samples=len(items),
            details=details,
        )

    def evaluate(
        self,
        evaluator: LumenTorchEvaluator,
        *,
        smoke: bool = False,
    ) -> list[EvalTaskResult]:
        """Run ARC-C, MMLU-Pro, and GSM8K style tasks against ``evaluator``."""
        arc_items = self._arc_c_items[:2] if smoke else self._arc_c_items
        mmlu_items = self._mmlu_pro_items[:2] if smoke else self._mmlu_pro_items
        gsm_items = self._gsm8k_items[:2] if smoke else self._gsm8k_items
        max_toks = min(self._max_new_tokens, 8) if smoke else self._max_new_tokens

        return [
            self._eval_multiple_choice(evaluator, "arc_c", arc_items),
            self._eval_multiple_choice(evaluator, "mmlu_pro", mmlu_items),
            self._eval_gsm8k(evaluator, gsm_items, max_new_tokens=max_toks),
        ]
