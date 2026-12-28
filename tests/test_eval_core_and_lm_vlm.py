"""Tests for eval core framework, lm-evaluation-harness, and VLMEvalKit adapters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from flax import nnx

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    VisionConfig,
)
from lumen.eval.base import EvalAdapter, EvalSuiteReport, EvalTaskResult, LumenTorchEvaluator
from lumen.eval.lm_harness import LumenLMHarnessAdapter, build_lm_eval_cli_command
from lumen.eval.vlm_eval import LumenVLMEvalAdapter
from lumen.export.converter import export_from_params
from lumen.model.lumen import LumenModel
from lumen.tokenizer.bpe import train_bpe_tokenizer


def _build_tiny_bundle(tmp_path: Path) -> tuple[Path, Path, LumenConfig]:
    corpus = [
        "The capital of France is Paris. Water boils at 100 degrees Celsius.",
        "Question: What is 2 + 2? Answer: 4.",
        "Chart title: Sales. Total value is 42 in 2025.",
        "Document text: Invoice #123 amount due 99 dollars.",
        "Select the correct option A, B, C, or D.",
        "def solve(x): return x + 1",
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

    model = LumenModel(cfg, rngs=nnx.Rngs(7))
    _, params = nnx.split(model)
    bundle_dir = tmp_path / "hf_bundle"
    export_from_params(
        cfg,
        params,
        bundle_dir,
        tokenizer_path=tok_path,
        dtype="float32",
    )
    return bundle_dir, tok_path, cfg


class _FakeInstance:
    def __init__(self, args: tuple[Any, ...]) -> None:
        self.args = args


def test_lm_harness_loglikelihood_rolling_and_generate_until(tmp_path: Path) -> None:
    bundle_dir, tok_path, _cfg = _build_tiny_bundle(tmp_path)
    evaluator = LumenTorchEvaluator.from_pretrained(
        bundle_dir,
        tok_path,
        device="cpu",
        dtype="float32",
    )

    # 1. Exact loglikelihood + is_greedy parity vs manual F.log_softmax
    context = "Question: What is 2 + 2?"
    continuation = " Answer: 4."
    sum_lp, is_greedy = evaluator.loglikelihood(context, continuation)

    ctx_ids = evaluator.tokenizer.encode(context, add_bos=False)
    cont_ids = evaluator.tokenizer.encode(continuation, add_bos=False)
    assert len(ctx_ids) > 0 and len(cont_ids) > 0
    full_ids = torch.tensor([ctx_ids + cont_ids], dtype=torch.long)
    with torch.no_grad():
        logits = evaluator.model(input_ids=full_ids).logits
    assert logits is not None
    step_logits = logits[0, len(ctx_ids) - 1 : len(ctx_ids) - 1 + len(cont_ids), :].float()
    manual_logprobs = F.log_softmax(step_logits, dim=-1)
    target_ids = torch.tensor(cont_ids, dtype=torch.long)
    manual_sum_lp = float(manual_logprobs.gather(-1, target_ids.unsqueeze(-1)).sum().item())
    manual_is_greedy = bool(torch.equal(torch.argmax(step_logits, dim=-1), target_ids))

    assert abs(sum_lp - manual_sum_lp) < 1e-5
    assert is_greedy is manual_is_greedy

    # Check a forced greedy continuation returns is_greedy=True
    next_id = int(torch.argmax(logits[0, len(ctx_ids) - 1, :]).item())
    greedy_cont = evaluator.tokenizer.decode([next_id], skip_special_tokens=False)
    if evaluator.tokenizer.encode(greedy_cont, add_bos=False) == [next_id]:
        _, greedy_flag = evaluator.loglikelihood(context, greedy_cont)
        assert greedy_flag is True

    # 2. Exact loglikelihood_rolling parity vs manual F.log_softmax (with BOS prefix)
    rolling_text = "The capital of France is Paris."
    rolling_lp = evaluator.loglikelihood_rolling(rolling_text)
    bos_id = evaluator.tokenizer.special_token_id("<|bos|>")
    text_ids = evaluator.tokenizer.encode(rolling_text, add_bos=False)
    roll_inp = torch.tensor([[bos_id, *text_ids]], dtype=torch.long)
    with torch.no_grad():
        roll_logits = evaluator.model(input_ids=roll_inp).logits
    assert roll_logits is not None
    roll_lp_tensor = F.log_softmax(roll_logits[0, :-1, :].float(), dim=-1)
    roll_target = torch.tensor(text_ids, dtype=torch.long)
    manual_rolling = float(roll_lp_tensor.gather(-1, roll_target.unsqueeze(-1)).sum().item())
    assert abs(rolling_lp - manual_rolling) < 1e-5
    assert evaluator.loglikelihood_rolling("") == 0.0

    # 3. Adapter LM methods (tuple and Instance .args forms) + stop-string truncation
    adapter = LumenLMHarnessAdapter(evaluator=evaluator)
    assert isinstance(adapter, EvalAdapter)

    ll_out = adapter.loglikelihood(
        [(context, continuation), _FakeInstance((context, continuation))]
    )
    assert len(ll_out) == 2
    assert abs(ll_out[0][0] - manual_sum_lp) < 1e-5
    assert ll_out[1] == ll_out[0]

    roll_out = adapter.loglikelihood_rolling([rolling_text, _FakeInstance((rolling_text,))])
    assert len(roll_out) == 2
    assert abs(roll_out[0] - manual_rolling) < 1e-5
    assert abs(roll_out[1] - manual_rolling) < 1e-5

    raw_gen = evaluator.generate(context, max_new_tokens=6)
    assert isinstance(raw_gen, str)
    # Use a prefix-anchored stop sequence derived from actual generated text to verify truncation
    if len(raw_gen) >= 2:
        stop_tok = raw_gen[1:] if len(raw_gen) > 2 else raw_gen[1]
        truncated = adapter.generate_until(
            [(context, {"until": [stop_tok], "max_gen_toks": 6})]
        )
        assert len(truncated) == 1
        assert stop_tok not in truncated[0]
        assert truncated[0] == raw_gen[: raw_gen.find(stop_tok)]
    else:
        gen_out = adapter.generate_until([(context, {"until": ["\n"], "max_gen_toks": 6})])
        assert len(gen_out) == 1
        assert isinstance(gen_out[0], str)

    # 4. CLI command builder includes trust_remote_code=True
    out_json = tmp_path / "lm_eval_out.json"
    cmd = build_lm_eval_cli_command(
        bundle_dir,
        tasks=("arc_challenge", "mmlu_pro", "gsm8k"),
        output_path=out_json,
        dtype="bfloat16",
        limit=10,
    )
    assert "--model" in cmd and "hf" in cmd
    assert "--model_args" in cmd
    model_args = cmd[cmd.index("--model_args") + 1]
    assert "trust_remote_code=True" in model_args
    assert f"pretrained={bundle_dir}" in model_args
    assert "dtype=bfloat16" in model_args
    assert cmd[cmd.index("--tasks") + 1] == "arc_challenge,mmlu_pro,gsm8k"
    assert cmd[cmd.index("--output_path") + 1] == str(out_json)
    assert cmd[cmd.index("--limit") + 1] == "10"

    # 5. Smoke evaluation + EvalSuiteReport serialization
    results = adapter.evaluate(evaluator, smoke=True)
    assert len(results) >= 3
    task_names = {r.task for r in results}
    assert {"arc_c", "mmlu_pro", "gsm8k"}.issubset(task_names)
    for res in results:
        assert isinstance(res, EvalTaskResult)
        assert res.suite == "lm_harness"
        assert res.num_samples > 0
        for val in res.metrics.values():
            assert np.isfinite(val)

    report = EvalSuiteReport(
        model_dir=str(bundle_dir),
        results=results,
        summary_metrics={"lm_harness/mean": float(np.mean([next(iter(r.metrics.values())) for r in results]))},
    )
    saved_json = tmp_path / "report.json"
    report.save_json(saved_json)
    parsed = json.loads(saved_json.read_text(encoding="utf-8"))
    assert parsed["model_dir"] == str(bundle_dir)
    assert len(parsed["results"]) == len(results)
    md = report.to_markdown()
    assert "lm_harness" in md
    assert "arc_c" in md
    assert "gsm8k" in md


@pytest.mark.parametrize(
    ("height", "width", "expected_grid"),
    [
        (64, 128, (2, 4)),   # landscape
        (128, 64, (4, 2)),   # portrait
        (45, 73, (2, 3)),    # odd dimensions
    ],
)
def test_vlm_eval_arbitrary_aspect_ratios(
    tmp_path: Path,
    height: int,
    width: int,
    expected_grid: tuple[int, int],
) -> None:
    """Review Focus #5a: arbitrary aspect ratios align is_vision, slots, and 2D pos_ids."""
    bundle_dir, tok_path, cfg = _build_tiny_bundle(tmp_path)
    evaluator = LumenTorchEvaluator.from_pretrained(
        bundle_dir,
        tok_path,
        device="cpu",
        dtype="float32",
    )

    rng = np.random.default_rng(height * 1000 + width)
    img_rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    prompt = "Describe the image."

    mm = evaluator.build_multimodal_inputs(prompt, images=[img_rgb])
    stride = cfg.vision.patch_size * cfg.vision.merge_size
    gh, gw = expected_grid

    assert mm.grid_hws == [(gh, gw)]
    assert mm.images.shape == (1, 1, gh * stride, gw * stride, 3)
    assert mm.is_vision.shape == mm.input_ids.shape
    assert mm.vision_slot_indices.shape == mm.input_ids.shape
    assert mm.pos_ids.shape == (*mm.input_ids.shape, 2)

    vis_mask = mm.is_vision[0]
    assert int(vis_mask.sum().item()) == gh * gw

    vis_slots = mm.vision_slot_indices[0][vis_mask].tolist()
    assert vis_slots == list(range(gh * gw))

    vis_pos = mm.pos_ids[0][vis_mask].tolist()
    expected_pos = [[r, c] for r in range(gh) for c in range(gw)]
    assert vis_pos == expected_pos

    # Non-vision tokens have diagonal 1D positions (t, t) and slot 0
    txt_mask = ~vis_mask
    txt_pos = mm.pos_ids[0][txt_mask]
    assert torch.equal(txt_pos[:, 0], txt_pos[:, 1])
    assert torch.all(mm.vision_slot_indices[0][txt_mask] == 0)

    # Boundary tokens must be present and non-vision
    ids_list = mm.input_ids[0].tolist()
    assert evaluator.tokenizer.special_token_id("<|img_start|>") in ids_list
    assert evaluator.tokenizer.special_token_id("<|img_end|>") in ids_list
    assert ids_list.count(evaluator.tokenizer.special_token_id("<|img_row_break|>")) == gh

    # Run forward pass to verify finite logits
    with torch.no_grad():
        out = evaluator.model(
            input_ids=mm.input_ids,
            pos_ids=mm.pos_ids,
            is_vision=mm.is_vision,
            images=mm.images,
            vision_slot_indices=mm.vision_slot_indices,
        )
    assert out.logits is not None
    assert torch.isfinite(out.logits).all()

    # VLMEvalKit adapter generate_inner with direct ndarray and .npy file path
    adapter = LumenVLMEvalAdapter(evaluator=evaluator, max_new_tokens=4)
    assert isinstance(adapter, EvalAdapter)

    out_arr = adapter.generate_inner(
        [{"type": "image", "value": img_rgb}, {"type": "text", "value": prompt}],
        dataset="DocVQA",
    )
    assert isinstance(out_arr, str)

    npy_path = tmp_path / f"img_{height}x{width}.npy"
    np.save(npy_path, img_rgb)
    out_npy = adapter.generate_inner(
        [{"type": "image", "value": str(npy_path)}, {"type": "text", "value": prompt}],
        dataset="ChartQA",
    )
    assert out_npy == out_arr

    # Smoke evaluation covers DocVQA / ChartQA / OCRBench / MMMU
    results = adapter.evaluate(evaluator, smoke=True)
    task_names = {r.task for r in results}
    assert {"docvqa", "chartqa", "ocrbench", "mmmu"}.issubset(task_names)
    for res in results:
        assert res.suite == "vlm_eval"
        assert res.num_samples > 0
        for val in res.metrics.values():
            assert np.isfinite(val)
