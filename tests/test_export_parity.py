"""End-to-end JAX Orbax -> SafeTensors/HF export and numerical parity tests."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import torch
import yaml
from flax import nnx
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

from lumen.config import (
    ArchitectureMode,
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    VisionConfig,
)
from lumen.data.loader import DataCursor
from lumen.export.converter import (
    export_from_orbax_checkpoint,
    export_from_params,
    jax_params_to_torch_state_dict,
)
from lumen.export.verify import verify_exported_hf_bundle
from lumen.model.lumen import LumenModel
from lumen.train.checkpoint import CheckpointConfig, CheckpointPayload, LumenCheckpointer
from lumen.train.step import make_train_step


def _tiny_config(
    *,
    arch_mode: ArchitectureMode = "hybrid_moe",
    tie_embeddings: bool = True,
    mtp_num_steps: int = 2,
) -> LumenConfig:
    return LumenConfig(
        arch_mode=arch_mode,
        vocab_size=128,
        d_model=64,
        num_layers=4,
        gqa_interval=4,
        tie_embeddings=tie_embeddings,
        rms_norm_eps=1e-6,
        max_seq_len=256,
        vision=VisionConfig(
            patch_size=16,
            merge_size=2,
            max_tokens=16,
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
            router_bias_gamma=0.1,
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
        mtp=MTPConfig(num_steps=mtp_num_steps, loss_weight=0.3),
    )


def _train_tiny_model(
    cfg: LumenConfig,
    *,
    num_steps: int = 3,
) -> tuple[nnx.State, optax.OptState, jax.Array | None]:
    model = LumenModel(cfg, rngs=nnx.Rngs(42))
    model_def, params = nnx.split(model)
    tx = optax.adamw(learning_rate=1e-2)
    opt_state = tx.init(params)
    router_biases: jax.Array | None = (
        jnp.zeros((model.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32)
        if model.num_moe_layers > 0
        else None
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
    pos_ids_np = np.broadcast_to(np.stack([pos_1d, pos_1d], axis=-1)[None, :, :], (b, t, 2)).copy()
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

    for _ in range(num_steps):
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

    return params, opt_state, router_biases


def test_export_parity_trained_router_biases_multimodal_fp32_and_bf16(tmp_path: Path) -> None:
    """Review Focus #2: trained non-zero router_biases + multimodal + FP32/BF16 parity."""
    cfg = _tiny_config(arch_mode="hybrid_moe", tie_embeddings=True, mtp_num_steps=2)
    params, opt_state, router_biases = _train_tiny_model(cfg, num_steps=3)
    assert router_biases is not None
    assert float(jnp.max(jnp.abs(router_biases))) > 0.0

    ckpt_cfg = CheckpointConfig(local_dir=tmp_path / "ckpts")
    checkpointer = LumenCheckpointer(cfg, ckpt_cfg)
    try:
        checkpointer.save(
            CheckpointPayload(
                params=params,
                opt_state=opt_state,
                router_biases=router_biases,
                rng_key=jax.random.key(0),
                step=3,
                tokens_seen=72,
                stage=2,
                cursor=DataCursor(samples_emitted=3),
                metrics={"total_loss": 4.2},
            )
        )
    finally:
        checkpointer.close()

    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text(json.dumps({"version": "1.0"}), encoding="utf-8")

    # Export in FP32 and BF16 from Orbax checkpoint
    fp32_dir = tmp_path / "bundle_fp32"
    bf16_dir = tmp_path / "bundle_bf16"

    report_fp32 = export_from_orbax_checkpoint(
        cfg,
        ckpt_cfg,
        fp32_dir,
        step=3,
        tokenizer_path=tok_file,
        dtype="float32",
    )
    report_bf16 = export_from_orbax_checkpoint(
        cfg,
        ckpt_cfg,
        bf16_dir,
        step=3,
        tokenizer_path=tok_file,
        dtype="bfloat16",
    )

    for report, expected_dtype in [(report_fp32, "float32"), (report_bf16, "bfloat16")]:
        assert report.source_step == 3
        assert report.dtype == expected_dtype
        assert (report.output_dir / "model.safetensors").is_file()
        assert (report.output_dir / "config.json").is_file()
        assert (report.output_dir / "configuration_lumen.py").is_file()
        assert (report.output_dir / "modeling_lumen.py").is_file()
        assert (report.output_dir / "tokenizer.json").is_file()
        assert (report.output_dir / "export_manifest.json").is_file()

        manifest = json.loads((report.output_dir / "export_manifest.json").read_text("utf-8"))
        assert manifest["safetensors_sha256"] == report.safetensors_sha256
        assert manifest["config_hash"] == report.config_hash
        assert manifest["source_step"] == 3
        assert manifest["dtype"] == expected_dtype

        # Tied embeddings: lm_head.weight must be omitted from SafeTensors
        saved_tensors = load_file(str(report.safetensors_path))
        assert "lm_head.weight" not in saved_tensors
        assert "model.embed_tokens.weight" in saved_tensors

    # Verify via REAL AutoConfig + AutoModelForCausalLM(..., trust_remote_code=True)
    hf_cfg_loaded = AutoConfig.from_pretrained(str(fp32_dir), trust_remote_code=True)
    hf_model_fp32: Any = AutoModelForCausalLM.from_pretrained(
        str(fp32_dir),
        config=hf_cfg_loaded,
        trust_remote_code=True,
        dtype=torch.float32,
    )
    assert hf_model_fp32.lm_head.weight is hf_model_fp32.model.embed_tokens.weight
    # Confirm non-zero trained router_biases were restored into PyTorch buffers
    bias_buf = hf_model_fp32.model.blocks[1].ffn.router_bias
    assert torch.allclose(
        bias_buf.to(torch.float32),
        torch.from_numpy(np.array(router_biases[0], dtype=np.float32, copy=True)),
        atol=1e-6,
    )

    parity_fp32 = verify_exported_hf_bundle(
        cfg,
        params,
        fp32_dir,
        router_biases=router_biases,
        dtype="float32",
    )
    assert parity_fp32.passed, f"FP32 parity failed: {parity_fp32}"
    assert parity_fp32.max_abs_diff_text < 1e-3
    assert parity_fp32.max_abs_diff_multimodal < 1e-3
    assert parity_fp32.max_abs_diff_mtp is not None
    assert parity_fp32.max_abs_diff_mtp < 1e-3

    parity_bf16 = verify_exported_hf_bundle(
        cfg,
        params,
        bf16_dir,
        router_biases=router_biases,
        dtype="bfloat16",
    )
    assert parity_bf16.passed, f"BF16 parity failed: {parity_bf16}"
    assert parity_bf16.max_abs_diff_text < 1e-2
    assert parity_bf16.max_abs_diff_multimodal < 1e-2
    assert parity_bf16.max_abs_diff_mtp is not None
    assert parity_bf16.max_abs_diff_mtp < 1e-2


@pytest.mark.parametrize(
    ("arch_mode", "tie_embeddings", "mtp_num_steps"),
    [
        ("dense", True, 2),
        ("gqa_moe", True, 2),
        ("hybrid_moe", False, 1),
    ],
)
def test_export_parity_all_modes_tied_and_untied(
    tmp_path: Path,
    arch_mode: ArchitectureMode,
    tie_embeddings: bool,
    mtp_num_steps: int,
) -> None:
    cfg = _tiny_config(
        arch_mode=arch_mode,
        tie_embeddings=tie_embeddings,
        mtp_num_steps=mtp_num_steps,
    )
    model = LumenModel(cfg, rngs=nnx.Rngs(123))
    _, params = nnx.split(model)
    router_biases: jax.Array | None = (
        jnp.linspace(-0.2, 0.2, model.num_moe_layers * cfg.moe.num_routed_experts, dtype=jnp.float32)
        .reshape(model.num_moe_layers, cfg.moe.num_routed_experts)
        if model.num_moe_layers > 0
        else None
    )

    bundle_dir = tmp_path / f"{arch_mode}_tie{tie_embeddings}_mtp{mtp_num_steps}"
    report = export_from_params(
        cfg,
        params,
        bundle_dir,
        router_biases=router_biases,
        dtype="float32",
    )

    saved_tensors = load_file(str(report.safetensors_path))
    if tie_embeddings:
        assert "lm_head.weight" not in saved_tensors
    else:
        assert "lm_head.weight" in saved_tensors

    parity = verify_exported_hf_bundle(
        cfg,
        params,
        bundle_dir,
        router_biases=router_biases,
        dtype="float32",
    )
    assert parity.passed, f"Parity failed for {arch_mode}: {parity}"
    assert parity.max_abs_diff_text < 1e-3
    assert parity.max_abs_diff_multimodal < 1e-3
    if mtp_num_steps >= 2:
        assert parity.max_abs_diff_mtp is not None
        assert parity.max_abs_diff_mtp < 1e-3
    else:
        assert parity.max_abs_diff_mtp is None


def test_converter_rejects_unmapped_or_missing_weights_and_cli_export(tmp_path: Path) -> None:
    cfg = _tiny_config(arch_mode="hybrid_moe", tie_embeddings=False, mtp_num_steps=2)
    model = LumenModel(cfg, rngs=nnx.Rngs(99))
    _, params = nnx.split(model)
    router_biases = jnp.zeros(
        (model.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32
    )

    # 1. Unmapped extra JAX leaf must raise ValueError
    raw_extra = nnx.to_pure_dict(params)
    raw_extra["unexpected_extra_param"] = jnp.zeros((4,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="Unmapped JAX parameter"):
        jax_params_to_torch_state_dict(cfg, nnx.State(raw_extra), router_biases=router_biases)

    # 2. Missing required JAX leaf must raise ValueError
    raw_missing = nnx.to_pure_dict(params)
    del raw_missing["final_norm"]
    with pytest.raises(ValueError, match="Missing PyTorch"):
        jax_params_to_torch_state_dict(cfg, nnx.State(raw_missing), router_biases=router_biases)

    # 3. Shape mismatch must raise ValueError
    raw_bad_shape = nnx.to_pure_dict(params)
    raw_bad_shape["final_norm"]["scale"] = jnp.ones((cfg.d_model + 1,), dtype=jnp.float32)
    with pytest.raises(ValueError, match="Shape mismatch"):
        jax_params_to_torch_state_dict(cfg, nnx.State(raw_bad_shape), router_biases=router_biases)

    # 4. End-to-end CLI export with --verify
    cfg_path = tmp_path / "tiny.yaml"
    cfg_path.write_text(yaml.safe_dump(asdict(cfg), sort_keys=False), encoding="utf-8")

    ckpt_dir = tmp_path / "ckpts"
    tx = optax.adamw(1e-3)
    opt_state = tx.init(params)
    checkpointer = LumenCheckpointer(cfg, CheckpointConfig(local_dir=ckpt_dir))
    try:
        checkpointer.save(
            CheckpointPayload(
                params=params,
                opt_state=opt_state,
                router_biases=router_biases,
                rng_key=jax.random.key(1),
                step=1,
                tokens_seen=16,
                stage=1,
                cursor=DataCursor(samples_emitted=1),
            )
        )
    finally:
        checkpointer.close()

    out_dir = tmp_path / "cli_bundle"
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "scripts" / "export_hf.py"
    spec = importlib.util.spec_from_file_location("export_hf_cli", script_path)
    assert spec is not None and spec.loader is not None
    export_hf_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export_hf_mod)

    rc = export_hf_mod.main(
        [
            "--config",
            str(cfg_path),
            "--checkpoint-dir",
            str(ckpt_dir),
            "--step",
            "1",
            "--output-dir",
            str(out_dir),
            "--dtype",
            "float32",
            "--verify",
        ]
    )
    assert rc == 0
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "export_manifest.json").is_file()
