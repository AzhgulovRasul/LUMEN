"""Tests for LUMEN's from-scratch byte-level BPE tokenizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from lumen.tokenizer import SPECIAL_TOKENS, LumenTokenizer, train_bpe_tokenizer


def test_special_tokens_exact() -> None:
    assert SPECIAL_TOKENS == (
        "<|bos|>",
        "<|eos|>",
        "<|pad|>",
        "<|img_start|>",
        "<|img_row_break|>",
        "<|img_end|>",
        "<|think|>",
        "<|/think|>",
        "<|tool_call|>",
        "<|tool_result|>",
    )


def test_roundtrip_and_special_tokens_atomic(tmp_path: Path) -> None:
    base_docs = [
        "def solve(x: int) -> int:\n    return x * x\n",
        '<div class="card"><svg viewBox="0 0 10 10"></svg></div>',
        "Reasoning about UI layout and agentic tool calls in English.",
    ]
    # Add diverse synthetic vocabulary so BPE can genuinely reach vocab_size=512.
    diverse_docs = [
        f"function component_{i}(props) {{ return <section data-id='{i}'>item_{i}</section>; }}"
        for i in range(60)
    ] + [
        (
            "encoder decoder embedding gradient optimizer scheduler checkpoint tokenizer "
            "pipeline multimodal benchmark accuracy latency throughput memory quantization "
            "residual normalization projection convolution recurrence sparse routing expert "
            "attention rotary position canvas geometry vector typography stylesheet script"
        )
    ] * 20
    corpus = base_docs * 50 + diverse_docs
    save_path = tmp_path / "tok.json"
    tok = train_bpe_tokenizer(corpus, vocab_size=512, save_path=save_path)
    assert save_path.exists()
    assert tok.vocab_size == 512

    sample = (
        "<|think|>plan<|/think|><|tool_call|>{}<|tool_result|>"
        "<|img_start|><|img_row_break|><|img_end|>"
    )
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.special_token_id("<|bos|>")
    assert ids[-1] == tok.special_token_id("<|eos|>")
    for st in SPECIAL_TOKENS[2:]:
        if st in sample:
            assert tok.special_token_id(st) in ids

    reloaded = LumenTokenizer.from_file(save_path)
    assert reloaded.vocab_size == tok.vocab_size
    assert reloaded.encode(sample) == tok.encode(sample)
    decoded = reloaded.decode(ids, skip_special_tokens=False)
    assert decoded.startswith("<|bos|>")
    assert decoded.endswith("<|eos|>")
    decoded_no_special = reloaded.decode(ids, skip_special_tokens=True)
    for st in SPECIAL_TOKENS:
        assert st not in decoded_no_special
    assert "plan" in decoded_no_special
    assert "{}" in decoded_no_special


def test_special_token_ids_unique_and_unknown_raises() -> None:
    corpus = ["hello world", "def foo(): return 42"] * 20
    tok = train_bpe_tokenizer(corpus, vocab_size=300)
    ids = [tok.special_token_id(st) for st in SPECIAL_TOKENS]
    assert len(set(ids)) == len(SPECIAL_TOKENS)
    with pytest.raises(KeyError):
        tok.special_token_id("<|nonexistent|>")


def test_vocab_size_validation() -> None:
    min_vocab = 256 + len(SPECIAL_TOKENS)
    with pytest.raises(ValueError, match="vocab_size"):
        train_bpe_tokenizer(["hello"], vocab_size=min_vocab - 1)


def test_byte_level_utf8_roundtrip() -> None:
    corpus = ["ascii text", "code: x = 1 + 2\n"] * 20
    tok = train_bpe_tokenizer(corpus, vocab_size=320)
    sample = "Hello 🌍 — café\n\t<svg>{'k': 1}</svg>"
    ids = tok.encode(sample)
    assert tok.decode(ids, skip_special_tokens=False) == sample


def test_save_path_creates_parent_dirs(tmp_path: Path) -> None:
    nested = tmp_path / "nested" / "dir" / "tokenizer.json"
    tok = train_bpe_tokenizer(["abc def ghi"] * 20, vocab_size=300, save_path=nested)
    assert nested.exists()
    reloaded = LumenTokenizer.from_file(nested)
    assert reloaded.encode("abc def") == tok.encode("abc def")
