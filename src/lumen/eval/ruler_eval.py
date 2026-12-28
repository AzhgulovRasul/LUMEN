"""RULER-style long-context needle-in-a-haystack evaluation wrapper for LUMEN."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from lumen.eval.base import EvalTaskResult, LumenTorchEvaluator
from lumen.tokenizer.bpe import LumenTokenizer

_FILLER_SENTENCE = "The river flows quietly beside the pine trees under a clear sky. "
_KEY_ADJECTIVES: tuple[str, ...] = ("cobalt", "amber", "silver", "crimson", "emerald", "ivory")
_KEY_NOUNS: tuple[str, ...] = ("falcon", "anchor", "lantern", "compass", "harbor", "cedar")


def _repeat_words_to_tokens(
    tokenizer: LumenTokenizer,
    base_words: Sequence[str],
    token_budget: int,
) -> list[str]:
    """Build a list of filler words whose encoded token length fits close to ``token_budget``."""
    if token_budget <= 0 or not base_words:
        return []
    unit_ids = tokenizer.encode(" ".join(base_words) + " ", add_bos=False)
    unit_len = max(1, len(unit_ids))
    reps = max(1, (token_budget // unit_len) + 1)
    words = list(base_words) * reps

    # Trim from the end until encoded text fits within token_budget.
    lo = 0
    hi = len(words)
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = " ".join(words[:mid]) + (" " if mid > 0 else "")
        tok_len = len(tokenizer.encode(candidate, add_bos=False))
        if tok_len <= token_budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return words[:best]


class RULERAdapter:
    """Offline RULER needle-in-a-haystack recall evaluator across context lengths."""

    name: str = "ruler"

    def __init__(
        self,
        context_lengths: Sequence[int] = (256, 512),
        num_samples_per_len: int = 2,
        seed: int = 0,
        *,
        max_new_tokens: int = 16,
    ) -> None:
        if num_samples_per_len <= 0:
            raise ValueError(f"num_samples_per_len must be positive, got {num_samples_per_len}")
        for ctx_len in context_lengths:
            if ctx_len <= 0:
                raise ValueError(f"context length must be positive, got {ctx_len}")
        self._context_lengths = tuple(int(c) for c in context_lengths)
        self._num_samples_per_len = int(num_samples_per_len)
        self._seed = int(seed)
        self._max_new_tokens = max_new_tokens

    @staticmethod
    def build_needle_prompt(
        tokenizer: LumenTokenizer,
        target_tokens: int,
        needle_key: str,
        needle_value: str,
        depth_fraction: float,
    ) -> str:
        """Build a bounded needle-in-a-haystack prompt with ``len(encode(prompt)) <= target_tokens``."""
        if target_tokens <= 0:
            raise ValueError(f"target_tokens must be positive, got {target_tokens}")
        if not 0.0 <= depth_fraction <= 1.0:
            raise ValueError(f"depth_fraction must be in [0.0, 1.0], got {depth_fraction}")

        needle = f"Important fact: The secret passkey for {needle_key} is {needle_value}. "
        question = f"\nQuestion: What is the secret passkey for {needle_key}?\nAnswer:"

        needle_len = len(tokenizer.encode(needle, add_bos=False))
        question_len = len(tokenizer.encode(question, add_bos=False))
        filler_budget = target_tokens - needle_len - question_len
        if filler_budget < 0:
            raise ValueError(
                f"target_tokens={target_tokens} is too small for needle and question "
                f"(minimum {needle_len + question_len})"
            )

        prefix_budget = round(filler_budget * depth_fraction)
        suffix_budget = filler_budget - prefix_budget
        base_words = _FILLER_SENTENCE.split()

        prefix_words = _repeat_words_to_tokens(tokenizer, base_words, prefix_budget)
        suffix_words = _repeat_words_to_tokens(tokenizer, base_words, suffix_budget)

        def _assemble(p_words: list[str], s_words: list[str]) -> str:
            prefix = (" ".join(p_words) + " ") if p_words else ""
            suffix = " ".join(s_words)
            return f"{prefix}{needle}{suffix}{question}"

        prompt = _assemble(prefix_words, suffix_words)
        while len(tokenizer.encode(prompt, add_bos=False)) > target_tokens:
            if not prefix_words and not suffix_words:
                raise ValueError(
                    f"Encoded prompt with needle and question exceeds target_tokens={target_tokens}"
                )
            # Remove one word from whichever side is currently above its requested ratio.
            total_words = len(prefix_words) + len(suffix_words)
            cur_ratio = len(prefix_words) / total_words
            if prefix_words and (not suffix_words or cur_ratio >= depth_fraction):
                prefix_words.pop()
            else:
                suffix_words.pop()
            prompt = _assemble(prefix_words, suffix_words)

        return prompt

    def evaluate(
        self,
        evaluator: LumenTorchEvaluator,
        *,
        smoke: bool = False,
    ) -> list[EvalTaskResult]:
        """Evaluate needle recall at each configured context length."""
        max_pos = max(16, int(evaluator.model.config.max_position_embeddings))
        max_toks = min(self._max_new_tokens, 8) if smoke else self._max_new_tokens
        samples_per_len = 1 if smoke else self._num_samples_per_len

        results: list[EvalTaskResult] = []
        for ctx_len in self._context_lengths:
            effective_target = min(ctx_len, max(16, max_pos - max_toks))
            hits = 0
            details: list[dict[str, Any]] = []
            for idx in range(samples_per_len):
                rng = random.Random(self._seed + ctx_len * 31 + idx)
                needle_key = f"{rng.choice(_KEY_ADJECTIVES)}_{rng.choice(_KEY_NOUNS)}"
                needle_value = str(rng.randint(100000, 999999))
                depth_fraction = rng.choice((0.1, 0.5, 0.9))
                prompt = self.build_needle_prompt(
                    evaluator.tokenizer,
                    target_tokens=effective_target,
                    needle_key=needle_key,
                    needle_value=needle_value,
                    depth_fraction=depth_fraction,
                )
                prompt_tok_len = len(evaluator.tokenizer.encode(prompt, add_bos=False))
                pred = evaluator.generate(prompt, max_new_tokens=max_toks, stop=("\n",))
                matched = needle_value in pred
                if matched:
                    hits += 1
                details.append(
                    {
                        "sample_index": idx,
                        "target_tokens": ctx_len,
                        "effective_tokens": prompt_tok_len,
                        "depth_fraction": depth_fraction,
                        "needle_key": needle_key,
                        "needle_value": needle_value,
                        "predicted": pred[:120],
                        "matched": matched,
                    }
                )
            recall = hits / samples_per_len
            results.append(
                EvalTaskResult(
                    suite=self.name,
                    task=f"needle_{ctx_len}",
                    metrics={"needle_recall": float(recall)},
                    num_samples=samples_per_len,
                    details=details,
                )
            )
        return results
