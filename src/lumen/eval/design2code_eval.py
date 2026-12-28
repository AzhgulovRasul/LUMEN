"""Design2Code-style HTML/CSS/React/SVG structural evaluation wrapper for LUMEN."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any

import numpy as np

from lumen.eval.base import EvalTaskResult, LumenTorchEvaluator

_MARKUP_FENCE_RE = re.compile(
    r"```(?:html|htm|svg|jsx|tsx|react|css|xml)[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_-]*[ \t]*\r?\n(.*?)```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(
    r"```(?:html|htm|svg|jsx|tsx|react|css|xml)?[ \t]*\r?\n(.*)",
    re.DOTALL | re.IGNORECASE,
)
_SVG_BLOCK_RE = re.compile(r"<svg\b[^>]*>.*?</svg>", re.DOTALL | re.IGNORECASE)
_SVG_OPEN_RE = re.compile(r"<svg\b", re.IGNORECASE)
_SVG_CLOSE_RE = re.compile(r"</svg\s*>", re.IGNORECASE)
_SELF_CLOSING_SVG_RE = re.compile(r"<svg\b[^>]*/\s*>", re.IGNORECASE)
_WORD_RE = re.compile(r"\w+")

_IGNORED_TEXT_TAGS = frozenset({"script", "style"})


@dataclass(frozen=True)
class Design2CodeCase:
    """Single Design2Code evaluation item comparing predicted markup to reference HTML."""

    case_id: str
    prompt: str
    reference_html: str
    image_hw: tuple[int, int] | None = (32, 32)
    seed: int = 0


_DEFAULT_DESIGN2CODE_CASES: tuple[Design2CodeCase, ...] = (
    Design2CodeCase(
        case_id="card_button",
        prompt="Generate semantic HTML for the UI card with a heading and action button.",
        reference_html='<div class="card"><h1>LUMEN</h1><p>Unified Engine</p><button>Go</button></div>',
        image_hw=(32, 32),
        seed=21,
    ),
    Design2CodeCase(
        case_id="svg_badge",
        prompt="Generate HTML with an inline SVG square badge icon.",
        reference_html=(
            '<section><h2>Badge</h2>'
            '<svg viewBox="0 0 10 10"><rect x="0" y="0" width="10" height="10"/></svg>'
            "</section>"
        ),
        image_hw=(32, 32),
        seed=22,
    ),
)


class _DOMCollector(HTMLParser):
    """Fault-tolerant stdlib HTMLParser collecting tag and visible-text counters."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: Counter[str] = Counter()
        self.words: Counter[str] = Counter()
        self._skip_depth: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        low = tag.lower()
        self.tags[low] += 1
        if low in _IGNORED_TEXT_TAGS:
            self._skip_depth += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        self.tags[tag.lower()] += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in _IGNORED_TEXT_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        for word in _WORD_RE.findall(data.lower()):
            self.words[word] += 1


def _collect_dom(markup: str) -> tuple[Counter[str], Counter[str]]:
    parser = _DOMCollector()
    parser.feed(markup)
    parser.close()
    return parser.tags, parser.words


def _counter_f1(pred: Counter[str], ref: Counter[str]) -> float:
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    overlap = sum((pred & ref).values())
    if overlap == 0:
        return 0.0
    pred_total = sum(pred.values())
    ref_total = sum(ref.values())
    precision = overlap / pred_total
    recall = overlap / ref_total
    return 2.0 * precision * recall / (precision + recall)


def _check_svg_valid(pred_html: str, ref_html: str) -> float:
    ref_has_svg = bool(_SVG_OPEN_RE.search(ref_html))
    pred_open_count = len(_SVG_OPEN_RE.findall(pred_html))
    pred_self_close_count = len(_SELF_CLOSING_SVG_RE.findall(pred_html))
    pred_close_count = len(_SVG_CLOSE_RE.findall(pred_html))
    pred_has_svg = pred_open_count > 0

    if not pred_has_svg:
        return 0.0 if ref_has_svg else 1.0

    # Unclosed or mismatched <svg> tag counts fail validity.
    if pred_open_count - pred_self_close_count != pred_close_count:
        return 0.0

    blocks = _SVG_BLOCK_RE.findall(pred_html)
    self_blocks = _SELF_CLOSING_SVG_RE.findall(pred_html)
    if not blocks and not self_blocks:
        return 0.0

    for block in (*blocks, *self_blocks):
        try:
            ET.fromstring(block)
        except ET.ParseError:
            return 0.0
    return 1.0


def _make_synthetic_image(hw: tuple[int, int], seed: int) -> np.ndarray:
    h, w = hw
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


class Design2CodeAdapter:
    """Offline Design2Code adapter scoring DOM similarity, SVG validity, and optional visuals."""

    name: str = "design2code"

    def __init__(
        self,
        cases: Sequence[Design2CodeCase] = _DEFAULT_DESIGN2CODE_CASES,
        visual_scorer: Callable[[str, str], float] | None = None,
        *,
        max_new_tokens: int = 128,
    ) -> None:
        self._cases = tuple(cases)
        self._visual_scorer = visual_scorer
        self._max_new_tokens = max_new_tokens

    @staticmethod
    def extract_markup(text: str) -> str:
        """Extract HTML/CSS/React/SVG markup from fenced blocks or fall back to stripped text."""
        markup_match = _MARKUP_FENCE_RE.search(text)
        if markup_match is not None:
            return markup_match.group(1).strip()
        any_match = _ANY_FENCE_RE.search(text)
        if any_match is not None:
            return any_match.group(1).strip()
        unclosed = _UNCLOSED_FENCE_RE.search(text)
        if unclosed is not None:
            return unclosed.group(1).strip()
        return text.strip()

    @staticmethod
    def compute_dom_similarity(pred_html: str, ref_html: str) -> dict[str, float]:
        """Compute ``tag_f1``, ``text_f1``, ``svg_valid``, and ``structural_score`` safely."""
        pred_tags, pred_words = _collect_dom(pred_html)
        ref_tags, ref_words = _collect_dom(ref_html)

        tag_f1 = _counter_f1(pred_tags, ref_tags)
        text_f1 = _counter_f1(pred_words, ref_words)
        svg_valid = _check_svg_valid(pred_html, ref_html)

        if tag_f1 == 0.0 and text_f1 == 0.0:
            structural_score = 0.0
        elif _SVG_OPEN_RE.search(ref_html) or _SVG_OPEN_RE.search(pred_html):
            structural_score = 0.45 * tag_f1 + 0.35 * text_f1 + 0.20 * svg_valid
        else:
            structural_score = 0.50 * tag_f1 + 0.50 * text_f1

        return {
            "tag_f1": float(tag_f1),
            "text_f1": float(text_f1),
            "svg_valid": float(svg_valid),
            "structural_score": float(structural_score),
        }

    def evaluate(
        self,
        evaluator: LumenTorchEvaluator,
        *,
        smoke: bool = False,
    ) -> list[EvalTaskResult]:
        """Evaluate DOM similarity (and optional ``visual_scorer`` hook) across cases."""
        selected = self._cases[:2] if smoke else self._cases
        max_toks = min(self._max_new_tokens, 16) if smoke else self._max_new_tokens

        tag_f1_vals: list[float] = []
        text_f1_vals: list[float] = []
        svg_valid_vals: list[float] = []
        structural_vals: list[float] = []
        visual_vals: list[float] = []
        details: list[dict[str, Any]] = []

        for case in selected:
            images = (
                (_make_synthetic_image(case.image_hw, case.seed),)
                if case.image_hw is not None
                else ()
            )
            raw_output = evaluator.generate(
                case.prompt,
                max_new_tokens=max_toks,
                images=images,
            )
            pred_markup = self.extract_markup(raw_output)
            dom = self.compute_dom_similarity(pred_markup, case.reference_html)
            tag_f1_vals.append(dom["tag_f1"])
            text_f1_vals.append(dom["text_f1"])
            svg_valid_vals.append(dom["svg_valid"])
            structural_vals.append(dom["structural_score"])

            detail: dict[str, Any] = {
                "case_id": case.case_id,
                **dom,
                "pred_markup": pred_markup[:300],
            }
            if self._visual_scorer is not None:
                v_score = float(self._visual_scorer(pred_markup, case.reference_html))
                visual_vals.append(v_score)
                detail["visual_score"] = v_score
            details.append(detail)

        metrics: dict[str, float] = {
            "tag_f1": float(np.mean(tag_f1_vals)) if tag_f1_vals else 0.0,
            "text_f1": float(np.mean(text_f1_vals)) if text_f1_vals else 0.0,
            "svg_valid": float(np.mean(svg_valid_vals)) if svg_valid_vals else 0.0,
            "structural_score": float(np.mean(structural_vals)) if structural_vals else 0.0,
        }
        if self._visual_scorer is not None:
            metrics["visual_score"] = float(np.mean(visual_vals)) if visual_vals else 0.0

        return [
            EvalTaskResult(
                suite=self.name,
                task="dom_similarity",
                metrics=metrics,
                num_samples=len(selected),
                details=details,
            )
        ]
