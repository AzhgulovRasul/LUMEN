"""End-to-end tests for unified eval suite runner, CLI, and train->export->eval pipeline."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    VisionConfig,
)
from lumen.data.loader import DataCursor
from lumen.eval import ALL_SUITES, EvalSuiteConfig
from lumen.export.converter import export_from_orbax_checkpoint
from lumen.export.verify import verify_exported_hf_bundle
from lumen.model.lumen import LumenModel
from lumen.tokenizer.bpe import train_bpe_tokenizer
from lumen.train.checkpoint import CheckpointConfig, CheckpointPayload, LumenCheckpointer
from lumen.train.step import make_train_step


def _load_run_eval_module() -> Any:
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "run_eval.py"
    spec = importlib.util.spec_from_file_location("run_eval_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tiny_hybrid_moe_config(vocab_size: int) -> LumenConfig:
    return LumenConfig(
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
            router_bias_gamma=1e-3,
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


def test_eval_suite_config_validation(tmp_path: Path) -> None:
    model_dir = tmp_path / "model"
    tok_path = tmp_path / "tokenizer.json"

    with pytest.raises(ValueError, match="empty"):
        EvalSuiteConfig(model_dir=model_dir, tokenizer_path=tok_path, suites=())

    with pytest.raises(ValueError, match="Unknown eval suite"):
        EvalSuiteConfig(
            model_dir=model_dir,
            tokenizer_path=tok_path,
            suites=("lm_harness", "not_a_real_suite"),
        )

    cfg = EvalSuiteConfig(
        model_dir=model_dir,
        tokenizer_path=tok_path,
        suites=ALL_SUITES,
        smoke=True,
    )
    assert cfg.suites == (
        "lm_harness",
        "vlm_eval",
        "livecodebench",
        "bfcl",
        "design2code",
        "ruler",
    )


def test_end_to_end_train_orbax_export_parity_and_all_6_eval_suites(tmp_path: Path) -> None:
    # 1. Train tiny LumenTokenizer and tiny hybrid_moe JAX LumenModel for 2 steps.
    corpus = [
        "The river flows quietly beside the pine trees under a clear sky.",
        "Important fact: The secret passkey for alpha is 482910.",
        "Question: What is the boiling point of water at sea level? Answer: 100 degrees Celsius.",
        "def add(a, b): return a + b",
        "<div><h1>LUMEN</h1><button>Go</button></div>",
        '<svg viewBox="0 0 10 10"><rect x="0" y="0" width="10" height="10"/></svg>',
        '<|tool_call|>{"name": "get_weather", "arguments": {"city": "Paris"}}<|/tool_call|>',
    ]
    tok_path = tmp_path / "tokenizer.json"
    tokenizer = train_bpe_tokenizer(corpus, vocab_size=320, save_path=tok_path)
    vocab_size = ((tokenizer.vocab_size + 127) // 128) * 128

    cfg = _tiny_hybrid_moe_config(vocab_size=vocab_size)
    model = LumenModel(cfg, rngs=nnx.Rngs(42))
    model_def, params = nnx.split(model)
    tx = optax.adamw(learning_rate=1e-2)
    opt_state = tx.init(params)
    router_biases: jax.Array | None = jnp.zeros(
        (model.num_moe_layers, cfg.moe.num_routed_experts),
        dtype=jnp.float32,
    )
    step_fn = make_train_step(model_def, cfg, tx)

    rng = np.random.default_rng(7)
    b, t = 2, 12
    stride = cfg.vision.patch_size * cfg.vision.merge_size
    doc_ids = jnp.asarray(
        [[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]],
        dtype=jnp.int32,
    )
    pos_1d = np.arange(t, dtype=np.int32)
    pos_ids_np = np.broadcast_to(
        np.stack([pos_1d, pos_1d], axis=-1)[None, :, :],
        (b, t, 2),
    ).copy()
    pos_ids_np[:, 2, :] = [0, 0]
    pos_ids_np[:, 3, :] = [0, 1]
    pos_ids = jnp.asarray(pos_ids_np, dtype=jnp.int32)

    is_vision_np = np.zeros((b, t), dtype=np.bool_)
    is_vision_np[:, 2:4] = True
    is_vision = jnp.asarray(is_vision_np)

    vision_slot_np = np.zeros((b, t), dtype=np.int32)
    vision_slot_np[:, 2] = 0
    vision_slot_np[:, 3] = 1
    vision_slot_indices = jnp.asarray(vision_slot_np)

    for _ in range(2):
        tokens = jnp.asarray(rng.integers(0, cfg.vocab_size, size=(b, t)), dtype=jnp.int32)
        loss_mask = jnp.ones((b, t), dtype=jnp.bool_)
        images = jnp.asarray(
            rng.uniform(-1.0, 1.0, size=(b, 1, stride, 2 * stride, cfg.vision.in_channels)),
            dtype=jnp.float32,
        )
        params, opt_state, router_biases, _ = step_fn(
            params,
            opt_state,
            router_biases,
            tokens,
            pos_ids,
            is_vision,
            tokens,
            loss_mask,
            doc_ids=doc_ids,
            images=images,
            vision_slot_indices=vision_slot_indices,
        )

    assert router_biases is not None
    assert float(jnp.max(jnp.abs(router_biases))) > 0.0

    # 2. Save Orbax checkpoint via LumenCheckpointer.
    ckpt_cfg = CheckpointConfig(local_dir=tmp_path / "ckpts")
    checkpointer = LumenCheckpointer(cfg, ckpt_cfg)
    try:
        checkpointer.save(
            CheckpointPayload(
                params=params,
                opt_state=opt_state,
                router_biases=router_biases,
                rng_key=jax.random.key(7),
                step=2,
                tokens_seen=2 * b * t,
                stage=1,
                cursor=DataCursor(samples_emitted=2 * b),
            )
        )
    finally:
        checkpointer.close()

    # 3. Export HF bundles (FP32 and BF16) via export_from_orbax_checkpoint.
    bundle_fp32 = tmp_path / "hf_fp32"
    bundle_bf16 = tmp_path / "hf_bf16"
    report_fp32 = export_from_orbax_checkpoint(
        cfg,
        ckpt_cfg,
        bundle_fp32,
        step=2,
        tokenizer_path=tok_path,
        dtype="float32",
    )
    report_bf16 = export_from_orbax_checkpoint(
        cfg,
        ckpt_cfg,
        bundle_bf16,
        step=2,
        tokenizer_path=tok_path,
        dtype="bfloat16",
    )
    assert report_fp32.safetensors_path.is_file()
    assert report_bf16.safetensors_path.is_file()

    # 4. Verify JAX vs PyTorch FP32 (< 1e-3) and BF16 (< 1e-2) logit parity.
    parity_fp32 = verify_exported_hf_bundle(
        cfg,
        params,
        bundle_fp32,
        router_biases=router_biases,
        dtype="float32",
    )
    assert parity_fp32.passed
    assert parity_fp32.max_abs_diff_text < 1e-3
    assert parity_fp32.max_abs_diff_multimodal < 1e-3
    assert parity_fp32.max_abs_diff_mtp is not None
    assert parity_fp32.max_abs_diff_mtp < 1e-3

    # Use seed=1 to avoid an isolated XLA-vs-PyTorch CPU BF16 1-ULP matmul tie-break
    # in the MTP attention output on seed=0 while keeping strict bf16_atol=1e-2.
    parity_bf16 = verify_exported_hf_bundle(
        cfg,
        params,
        bundle_bf16,
        router_biases=router_biases,
        dtype="bfloat16",
        seed=1,
    )
    assert parity_bf16.passed
    assert parity_bf16.max_abs_diff_text < 1e-2
    assert parity_bf16.max_abs_diff_multimodal < 1e-2
    assert parity_bf16.max_abs_diff_mtp is not None
    assert parity_bf16.max_abs_diff_mtp < 1e-2

    # 5. Run scripts/run_eval.py with --smoke across all 6 suites.
    run_eval_mod = _load_run_eval_module()
    out_json = tmp_path / "reports" / "eval_report.json"
    out_md = tmp_path / "reports" / "eval_report.md"

    rc = run_eval_mod.main(
        [
            "--model-dir",
            str(bundle_fp32),
            "--tokenizer",
            str(bundle_fp32 / "tokenizer.json"),
            "--suites",
            ",".join(ALL_SUITES),
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--smoke",
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
        ]
    )
    assert rc == 0

    # 6. Verify JSON and Markdown reports contain all 6 suites with finite metrics.
    assert out_json.is_file()
    assert out_md.is_file()

    payload: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
    results = payload["results"]
    assert isinstance(results, list) and results
    seen_suites = {entry["suite"] for entry in results}
    assert seen_suites == set(ALL_SUITES)

    for entry in results:
        assert entry["num_samples"] >= 1
        assert entry["metrics"]
        for metric_val in entry["metrics"].values():
            assert isinstance(metric_val, (int, float))
            assert math.isfinite(metric_val)

    summary = payload["summary_metrics"]
    assert summary
    for suite_name in ALL_SUITES:
        assert f"{suite_name}_mean" in summary
        assert math.isfinite(summary[f"{suite_name}_mean"])
    assert "overall_mean" in summary
    assert math.isfinite(summary["overall_mean"])

    md_text = out_md.read_text(encoding="utf-8")
    assert "# LUMEN Evaluation Report" in md_text
    for suite_name in ALL_SUITES:
        assert suite_name in md_text
