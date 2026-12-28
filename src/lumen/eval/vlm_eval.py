"""VLMEvalKit-compatible multimodal adapter for LUMEN."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lumen.eval.base import EvalTaskResult, LumenTorchEvaluator


@dataclass(frozen=True)
class VLMEvalItem:
    """Single multimodal QA item for DocVQA / ChartQA / OCRBench / MMMU evaluation."""

    task: str
    prompt: str
    image_hw: tuple[int, int]
    expected: str
    seed: int


_DEFAULT_VLM_ITEMS: tuple[VLMEvalItem, ...] = (
    VLMEvalItem(
        task="docvqa",
        prompt="Read the invoice amount due from the document image.",
        image_hw=(64, 128),
        expected="99",
        seed=11,
    ),
    VLMEvalItem(
        task="chartqa",
        prompt="What is the sales value for 2025 shown in the chart?",
        image_hw=(128, 64),
        expected="42",
        seed=12,
    ),
    VLMEvalItem(
        task="ocrbench",
        prompt="Transcribe the visible text in the image.",
        image_hw=(45, 73),
        expected="LUMEN",
        seed=13,
    ),
    VLMEvalItem(
        task="mmmu",
        prompt="Select the correct option A, B, C, or D based on the figure.",
        image_hw=(64, 64),
        expected="A",
        seed=14,
    ),
)


def _load_image_value(value: Any) -> np.ndarray:
    """Load an RGB HWC numpy array from a numpy array, ``.npy`` file, or image file via Pillow."""
    if isinstance(value, np.ndarray):
        if value.ndim != 3:
            raise ValueError(f"Expected 3D (H, W, C) image array, got shape {value.shape}")
        return value

    if isinstance(value, (str, Path)):
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        if path.suffix.lower() == ".npy":
            arr = np.load(path)
            if arr.ndim != 3:
                raise ValueError(f"Expected 3D (H, W, C) array in {path}, got shape {arr.shape}")
            return arr
        try:
            pil_image_mod = importlib.import_module("PIL.Image")
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot load image file {path!r}: Pillow (PIL) is not installed. "
                "Pass a numpy RGB array or .npy path instead."
            ) from exc
        with pil_image_mod.open(path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    raise TypeError(f"Unsupported image message value type: {type(value).__name__}")


def _make_synthetic_image(hw: tuple[int, int], seed: int) -> np.ndarray:
    h, w = hw
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


class LumenVLMEvalAdapter:
    """Adapter exposing VLMEvalKit's ``generate_inner`` interface and offline smoke tasks."""

    name: str = "vlm_eval"

    def __init__(
        self,
        evaluator: LumenTorchEvaluator | None = None,
        *,
        items: Sequence[VLMEvalItem] = _DEFAULT_VLM_ITEMS,
        max_new_tokens: int = 32,
        stop: Sequence[str] = (),
    ) -> None:
        self._evaluator = evaluator
        self._items = tuple(items)
        self._max_new_tokens = max_new_tokens
        self._stop = tuple(stop)

    def _require_evaluator(self) -> LumenTorchEvaluator:
        if self._evaluator is None:
            raise RuntimeError(
                "No LumenTorchEvaluator bound; pass evaluator=... to __init__ or call evaluate()"
            )
        return self._evaluator

    def generate_inner(
        self,
        message: Sequence[Mapping[str, Any]],
        dataset: str | None = None,
    ) -> str:
        """Generate a response from a VLMEvalKit message list of text/image dicts."""
        del dataset  # reserved for dataset-specific prompt formatting in full benchmarks
        evaluator = self._require_evaluator()
        text_parts: list[str] = []
        images: list[np.ndarray] = []

        for entry in message:
            entry_type = str(entry.get("type", "")).lower()
            value = entry.get("value")
            if entry_type == "text":
                text_parts.append(str(value if value is not None else ""))
            elif entry_type == "image":
                images.append(_load_image_value(value))
            else:
                raise ValueError(
                    f"Unsupported VLMEvalKit message entry type: {entry_type!r} "
                    "(expected 'text' or 'image')"
                )

        prompt = "\n".join(part for part in text_parts if part)
        return evaluator.generate(
            prompt,
            max_new_tokens=self._max_new_tokens,
            stop=self._stop,
            images=images,
        )

    def evaluate(
        self,
        evaluator: LumenTorchEvaluator,
        *,
        smoke: bool = False,
    ) -> list[EvalTaskResult]:
        """Run DocVQA / ChartQA / OCRBench / MMMU style evaluation items."""
        prev_eval = self._evaluator
        prev_max_toks = self._max_new_tokens
        self._evaluator = evaluator
        if smoke:
            self._max_new_tokens = min(self._max_new_tokens, 8)
        try:
            grouped: dict[str, list[VLMEvalItem]] = {}
            for item in self._items:
                grouped.setdefault(item.task, []).append(item)

            results: list[EvalTaskResult] = []
            for task_name, task_items in grouped.items():
                selected = task_items[:1] if smoke else task_items
                matched = 0
                details: list[dict[str, Any]] = []
                for item in selected:
                    img = _make_synthetic_image(item.image_hw, item.seed)
                    pred = self.generate_inner(
                        [
                            {"type": "image", "value": img},
                            {"type": "text", "value": item.prompt},
                        ],
                        dataset=task_name,
                    )
                    is_ok = item.expected.lower() in pred.lower()
                    if is_ok:
                        matched += 1
                    details.append(
                        {
                            "image_hw": list(item.image_hw),
                            "predicted": pred,
                            "expected": item.expected,
                            "matched": is_ok,
                        }
                    )
                score = matched / len(selected) if selected else 0.0
                results.append(
                    EvalTaskResult(
                        suite=self.name,
                        task=task_name,
                        metrics={"contains_match": float(score)},
                        num_samples=len(selected),
                        details=details,
                    )
                )
            return results
        finally:
            self._evaluator = prev_eval
            self._max_new_tokens = prev_max_toks
