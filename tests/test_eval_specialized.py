"""Tests for specialized eval wrappers: LiveCodeBench, BFCL, Design2Code, and RULER."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from flax import nnx

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    VisionConfig,
)
from lumen.eval.base import EvalAdapter, EvalTaskResult, LumenTorchEvaluator
from lumen.eval.bfcl_eval import BFCLAdapter, BFCLCase
from lumen.eval.code_eval import CodeProblem, LiveCodeBenchAdapter
from lumen.eval.design2code_eval import Design2CodeAdapter, Design2CodeCase
from lumen.eval.ruler_eval import RULERAdapter
from lumen.export.converter import export_from_params
from lumen.model.lumen import LumenModel
from lumen.tokenizer.bpe import LumenTokenizer, train_bpe_tokenizer


def _build_tiny_bundle(tmp_path: Path) -> tuple[Path, Path, LumenTokenizer]:
    corpus = [
        "The river flows quietly beside the pine trees under a clear sky.",
        "Important fact: The secret passkey for alpha is 482910.",
        "Question: What is the secret passkey for alpha? Answer: 482910.",
        "def add(a, b): return a + b",
        "<div><h1>Hello</h1><button>Click</button></div>",
        "<svg viewBox=\"0 0 10 10\"><rect x=\"0\" y=\"0\" width=\"10\" height=\"10\"/></svg>",
        "<|tool_call|>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}<|/tool_call|>",
    ]
    tok_path = tmp_path / "tokenizer.json"
    tokenizer = train_bpe_tokenizer(corpus, vocab_size=320, save_path=tok_path)

    vocab_size = ((tokenizer.vocab_size + 127) // 128) * 128
    cfg = LumenConfig(
        arch_mode="hybrid_moe",
        vocab_size=vocab_size,
        d_model=64,
        num_layers=4,
        gqa_interval=4,
        tie_embeddings=True,
        rms_norm_eps=1e-6,
        max_seq_len=256,
        vision=VisionConfig(
            patch_size=16,
            merge_size=2,
            max_tokens=32,
            in_channels=3,
        ),
        moe=MoEConfig(
            num_routed_experts=4,
            num_shared_text_experts=1,
            num_shared_vision_experts=1,
            top_k=2,
            d_ff_exp=32,
            d_ff_dense=128,
            z_loss_weight=1e-4,
            router_bias_gamma=0.0,
        ),
        deltanet=DeltaNetConfig(
            num_heads=4,
            chunk_size=8,
            conv_kernel_size=4,
            kernel_backend="portable",
        ),
        attention=AttentionConfig(
            num_heads=4,
            num_kv_heads=2,
            rope_theta=10000.0,
            attention_backend="portable",
        ),
        mtp=MTPConfig(num_steps=2, loss_weight=0.3),
    )

    model = LumenModel(cfg, rngs=nnx.Rngs(19))
    _, params = nnx.split(model)
    bundle_dir = tmp_path / "hf_bundle"
    export_from_params(
        cfg,
        params,
        bundle_dir,
        tokenizer_path=tok_path,
        dtype="float32",
    )
    return bundle_dir, tok_path, tokenizer


class _DummyCfg:
    max_position_embeddings: int = 512


class _DummyTorchModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = _DummyCfg()


class _StubEvaluator(LumenTorchEvaluator):
    """Minimal evaluator stub returning pre-canned responses for oracle/zero checks."""

    def __init__(self, responses: dict[str, str], tokenizer: LumenTokenizer) -> None:
        super().__init__(model=_DummyTorchModel(), tokenizer=tokenizer, device="cpu", dtype="float32")
        self._responses = responses

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        stop: Sequence[str] = (),
        images: Sequence[np.ndarray] = (),
    ) -> str:
        del max_new_tokens, stop, images
        for key, value in self._responses.items():
            if key in prompt:
                return value
        return ""


def _train_small_tokenizer(tmp_path: Path) -> LumenTokenizer:
    corpus = [
        "The river flows quietly beside the pine trees under a clear sky.",
        "The mountain wind whispers across the valley meadows at dawn.",
        "Important fact: The secret passkey for key_alpha is 739152.",
        "Question: What is the secret passkey for key_alpha? Answer:",
    ]
    return train_bpe_tokenizer(corpus, vocab_size=320, save_path=tmp_path / "tok.json")


def test_specialized_scorers_oracle_perfect_and_zero(tmp_path: Path) -> None:
    tokenizer = _train_small_tokenizer(tmp_path)

    # 1. LiveCodeBench: extract_python_code + run_python_tests
    raw_code = "Here is the solution:\n```python\ndef add(a, b):\n    return a + b\n```\n"
    extracted = LiveCodeBenchAdapter.extract_python_code(raw_code)
    assert extracted == "def add(a, b):\n    return a + b"
    ok, msg = LiveCodeBenchAdapter.run_python_tests(
        extracted,
        "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n",
        timeout_s=5.0,
    )
    assert ok is True
    assert msg == "passed"

    bad_ok, bad_msg = LiveCodeBenchAdapter.run_python_tests(
        "def add(a, b):\n    return a - b\n",
        "assert add(2, 3) == 5\n",
        timeout_s=5.0,
    )
    assert bad_ok is False
    assert "AssertionError" in bad_msg

    # Oracle vs zero evaluate()
    problem = CodeProblem(
        task_id="add_two",
        prompt="Write add(a, b).",
        test_code="assert add(2, 3) == 5\n",
    )
    lcb = LiveCodeBenchAdapter(problems=[problem], timeout_s=5.0)
    oracle_lcb = lcb.evaluate(_StubEvaluator({"Write add": raw_code}, tokenizer))
    zero_lcb = lcb.evaluate(_StubEvaluator({"Write add": "def add(a, b): return 0"}, tokenizer))
    assert oracle_lcb[0].metrics["pass_at_1"] == 1.0
    assert zero_lcb[0].metrics["pass_at_1"] == 0.0

    # 2. BFCL: parse_tool_calls + score_tool_call
    tool_text = (
        '<|tool_call|>{"name": "get_weather", "arguments": {"city": "Paris", "unit": "C"}}<|/tool_call|>'
    )
    parsed = BFCLAdapter.parse_tool_calls(tool_text)
    assert parsed == [{"name": "get_weather", "arguments": {"city": "Paris", "unit": "C"}}]

    # Raw JSON fallback
    raw_json_parsed = BFCLAdapter.parse_tool_calls(
        '[{"name": "get_weather", "arguments": {"city": "Paris", "unit": "C"}}]'
    )
    assert raw_json_parsed == parsed

    expected_call: list[dict[str, Any]] = [
        {"name": "get_weather", "arguments": {"city": "Paris", "unit": "C"}}
    ]
    score, reason = BFCLAdapter.score_tool_call(parsed, expected_call)
    assert score == 1.0
    assert reason == "exact_match"

    # Wrong arg value, extra arg, wrong name, bool vs int
    assert BFCLAdapter.score_tool_call(
        [{"name": "get_weather", "arguments": {"city": "Berlin", "unit": "C"}}],
        expected_call,
    )[0] == 0.0
    assert BFCLAdapter.score_tool_call(
        [{"name": "get_weather", "arguments": {"city": "Paris", "unit": "C", "extra": 1}}],
        expected_call,
    )[0] == 0.0
    assert BFCLAdapter.score_tool_call(
        [{"name": "other_fn", "arguments": {"city": "Paris", "unit": "C"}}],
        expected_call,
    )[0] == 0.0
    assert BFCLAdapter.score_tool_call(
        [{"name": "flag", "arguments": {"n": True}}],
        [{"name": "flag", "arguments": {"n": 1}}],
    )[0] == 0.0

    # Irrelevance / no-call
    assert BFCLAdapter.score_tool_call([], [], allow_no_call=True)[0] == 1.0
    assert BFCLAdapter.score_tool_call(expected_call, [], allow_no_call=True)[0] == 0.0

    # Also test <|tool_call|>{...}<|tool_call|> (LUMEN token repeated as delimiter)
    delim_parsed = BFCLAdapter.parse_tool_calls(
        '<|tool_call|>{"name": "get_weather", "arguments": {"city": "Paris", "unit": "C"}}<|tool_call|>'
    )
    assert delim_parsed == parsed

    # Oracle vs zero evaluate() for BFCL
    cases = [
        BFCLCase(
            case_id="weather",
            prompt="Check Paris weather.",
            expected=({"name": "get_weather", "arguments": {"city": "Paris", "unit": "C"}},),
        ),
        BFCLCase(
            case_id="irrel",
            prompt="Tell me a joke.",
            expected=(),
            allow_no_call=True,
        ),
    ]
    bfcl = BFCLAdapter(cases=cases)
    oracle_bfcl = bfcl.evaluate(
        _StubEvaluator(
            {"Check Paris": tool_text, "Tell me a joke": "I cannot call a tool for that."},
            tokenizer,
        )
    )
    zero_bfcl = bfcl.evaluate(
        _StubEvaluator(
            {"Check Paris": '<|tool_call|>{"name": "wrong", "arguments": {}}', "Tell me a joke": tool_text},
            tokenizer,
        )
    )
    oracle_bfcl_map = {r.task: r.metrics for r in oracle_bfcl}
    zero_bfcl_map = {r.task: r.metrics for r in zero_bfcl}
    assert oracle_bfcl_map["ast_accuracy"]["ast_accuracy"] == 1.0
    assert oracle_bfcl_map["irrelevance_accuracy"]["irrelevance_accuracy"] == 1.0
    assert zero_bfcl_map["ast_accuracy"]["ast_accuracy"] == 0.0
    assert zero_bfcl_map["irrelevance_accuracy"]["irrelevance_accuracy"] == 0.0

    # 3. Design2Code: extract_markup + compute_dom_similarity + visual_scorer hook
    ref_html = (
        '<div class="card"><h1>LUMEN</h1>'
        '<svg viewBox="0 0 10 10"><rect width="10" height="10"/></svg>'
        '<button>Go</button></div>'
    )
    fenced_html = f"Sure:\n```html\n{ref_html}\n```\n"
    assert Design2CodeAdapter.extract_markup(fenced_html) == ref_html

    perfect_dom = Design2CodeAdapter.compute_dom_similarity(ref_html, ref_html)
    assert perfect_dom["tag_f1"] == 1.0
    assert perfect_dom["text_f1"] == 1.0
    assert perfect_dom["svg_valid"] == 1.0
    assert perfect_dom["structural_score"] == 1.0

    wrong_dom = Design2CodeAdapter.compute_dom_similarity("<p>unrelated text</p>", ref_html)
    assert wrong_dom["tag_f1"] == 0.0
    assert wrong_dom["text_f1"] == 0.0
    assert wrong_dom["svg_valid"] == 0.0
    assert wrong_dom["structural_score"] == 0.0

    d2c_case = Design2CodeCase(case_id="card", prompt="Render card.", reference_html=ref_html)
    d2c_with_visual = Design2CodeAdapter(
        cases=[d2c_case],
        visual_scorer=lambda pred, ref: 1.0 if pred == ref else 0.0,
    )
    d2c_oracle = d2c_with_visual.evaluate(
        _StubEvaluator({"Render card": fenced_html}, tokenizer)
    )
    assert d2c_oracle[0].metrics["structural_score"] == 1.0
    assert d2c_oracle[0].metrics["visual_score"] == 1.0

    # 4. RULER: oracle vs zero evaluate()
    ruler = RULERAdapter(context_lengths=(128,), num_samples_per_len=1, seed=0)

    class _OracleRulerEval(_StubEvaluator):
        def generate(
            self,
            prompt: str,
            *,
            max_new_tokens: int = 64,
            stop: Sequence[str] = (),
            images: Sequence[np.ndarray] = (),
        ) -> str:
            del max_new_tokens, stop, images
            marker = " is "
            idx = prompt.find("The secret passkey for ")
            assert idx != -1
            sub = prompt[idx:]
            val_start = sub.index(marker) + len(marker)
            val_end = sub.index(".", val_start)
            return sub[val_start:val_end]

    oracle_ruler = ruler.evaluate(_OracleRulerEval({}, tokenizer))
    zero_ruler = ruler.evaluate(_StubEvaluator({}, tokenizer))
    assert oracle_ruler[0].metrics["needle_recall"] == 1.0
    assert zero_ruler[0].metrics["needle_recall"] == 0.0


def test_eval_wrappers_handle_malformed_outputs_and_timeouts() -> None:
    """Review Focus #4: infinite loops, syntax errors, bad JSON, broken HTML/SVG never hang/crash."""
    # Infinite loop times out cleanly
    ok, reason = LiveCodeBenchAdapter.run_python_tests("while True: pass", "", timeout_s=0.3)
    assert ok is False
    assert reason == "timeout"

    # Syntax error fails cleanly
    ok_syn, reason_syn = LiveCodeBenchAdapter.run_python_tests("def broken(:", "", timeout_s=5.0)
    assert ok_syn is False
    assert "SyntaxError" in reason_syn

    # Malformed tool call JSON returns None and scores 0.0 (even when allow_no_call=True)
    assert BFCLAdapter.parse_tool_calls("<|tool_call|>{bad json") is None
    assert BFCLAdapter.parse_tool_calls("<|tool_call|>") is None
    assert BFCLAdapter.parse_tool_calls("{truncated") is None
    assert BFCLAdapter.parse_tool_calls('["not_a_dict"]') is None
    assert BFCLAdapter.score_tool_call(
        BFCLAdapter.parse_tool_calls("<|tool_call|>{bad json"),
        [{"name": "f", "arguments": {}}],
    )[0] == 0.0
    assert BFCLAdapter.score_tool_call(
        BFCLAdapter.parse_tool_calls("<|tool_call|>{bad json"),
        [],
        allow_no_call=True,
    )[0] == 0.0

    # Malformed/unclosed HTML tags and invalid SVG never raise and stay in [0, 1]
    dom = Design2CodeAdapter.compute_dom_similarity("<div><span>unclosed", "<div>ok</div>")
    for key in ("tag_f1", "text_f1", "svg_valid", "structural_score"):
        assert key in dom
        assert np.isfinite(dom[key])
        assert 0.0 <= dom[key] <= 1.0

    broken_svg_dom = Design2CodeAdapter.compute_dom_similarity(
        "<svg><rect></svg>",
        "<svg><rect/></svg>",
    )
    assert broken_svg_dom["svg_valid"] == 0.0
    assert 0.0 <= broken_svg_dom["structural_score"] <= 1.0


@pytest.mark.parametrize("depth_fraction", [0.1, 0.5, 0.9])
def test_ruler_needle_placement_and_context_bounds(tmp_path: Path, depth_fraction: float) -> None:
    """Review Focus #5b: needle stays near requested depth and prompt fits within target_tokens."""
    tokenizer = _train_small_tokenizer(tmp_path)
    target_tokens = 256
    needle_key = "cobalt_falcon"
    needle_value = "918273"

    prompt = RULERAdapter.build_needle_prompt(
        tokenizer,
        target_tokens=target_tokens,
        needle_key=needle_key,
        needle_value=needle_value,
        depth_fraction=depth_fraction,
    )
    assert needle_key in prompt
    assert needle_value in prompt

    encoded = tokenizer.encode(prompt, add_bos=False)
    assert len(encoded) <= target_tokens
    assert len(encoded) >= int(target_tokens * 0.75)

    # Check actual needle character/token depth relative to body (excluding question suffix)
    question_marker = "\nQuestion:"
    body = prompt.split(question_marker, maxsplit=1)[0]
    body_tokens = tokenizer.encode(body, add_bos=False)
    prefix_text = prompt.split(needle_value, maxsplit=1)[0]
    prefix_tokens = tokenizer.encode(prefix_text, add_bos=False)
    actual_depth = len(prefix_tokens) / max(1, len(body_tokens))
    assert abs(actual_depth - depth_fraction) < 0.15


def test_all_four_specialized_adapters_smoke_on_exported_model(tmp_path: Path) -> None:
    bundle_dir, tok_path, _tok = _build_tiny_bundle(tmp_path)
    evaluator = LumenTorchEvaluator.from_pretrained(
        bundle_dir,
        tok_path,
        device="cpu",
        dtype="float32",
    )

    adapters: list[EvalAdapter] = [
        LiveCodeBenchAdapter(timeout_s=2.0),
        BFCLAdapter(),
        Design2CodeAdapter(visual_scorer=lambda pred, ref: 0.5 if pred == ref else 0.0),
        RULERAdapter(context_lengths=(128, 256), num_samples_per_len=2, seed=42),
    ]

    expected_suites = {"livecodebench", "bfcl", "design2code", "ruler"}
    seen_suites: set[str] = set()

    for adapter in adapters:
        assert isinstance(adapter, EvalAdapter)
        seen_suites.add(adapter.name)
        results = adapter.evaluate(evaluator, smoke=True)
        assert len(results) >= 1
        for res in results:
            assert isinstance(res, EvalTaskResult)
            assert res.suite == adapter.name
            assert res.num_samples > 0
            assert len(res.metrics) >= 1
            for val in res.metrics.values():
                assert np.isfinite(val)
                assert 0.0 <= val <= 1.0

    assert seen_suites == expected_suites
