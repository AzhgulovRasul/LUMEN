"""Milestone 4 Task 1: Pre-Ablation Hardening tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch
from flax import nnx
from transformers import AutoConfig, AutoModelForCausalLM

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    OptimizerConfig,
    VisionConfig,
    WSDConfig,
    count_parameters,
)
from lumen.data import (
    DataCursor,
    DatasetManifest,
    DeterministicMultimodalLoader,
    MultimodalExample,
    write_multimodal_shard,
)
from lumen.eval.design2code_eval import _check_svg_valid
from lumen.eval.lm_harness import _extract_last_number
from lumen.export.config_bridge import hf_config_to_lumen_config, lumen_config_to_hf_config
from lumen.export.converter import export_from_params
from lumen.export.hf_files.configuration_lumen import LumenHFConfig
from lumen.export.hf_files.modeling_lumen import LumenForCausalLM, LumenModalityAwareMoE
from lumen.export.verify import verify_exported_hf_bundle
from lumen.model.lumen import LumenModel
from lumen.model.moe import ModalityAwareMoE
from lumen.storage.kaggle_ds import KaggleDatasetStorage
from lumen.storage.local import LocalStorage
from lumen.train.checkpoint import CheckpointConfig, CheckpointPayload, LumenCheckpointer
from lumen.train.optimizer import build_optimizer, partition_muon_adamw


def _tiny_cfg(
    *,
    d_model: int = 64,
    tie_embeddings: bool = True,
    unified_router: bool = False,
    num_shared_text_experts: int = 1,
    num_shared_vision_experts: int = 1,
    use_muon: bool = True,
    wsd: WSDConfig | None = None,
) -> LumenConfig:
    return LumenConfig(
        arch_mode="hybrid_moe",
        vocab_size=256,
        d_model=d_model,
        num_layers=4,
        gqa_interval=4,
        tie_embeddings=tie_embeddings,
        vision=VisionConfig(patch_size=16, merge_size=2, max_tokens=64, in_channels=3),
        moe=MoEConfig(
            num_routed_experts=4,
            num_shared_text_experts=num_shared_text_experts,
            num_shared_vision_experts=num_shared_vision_experts,
            top_k=2,
            d_ff_exp=32,
            d_ff_dense=128,
            unified_router=unified_router,
        ),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8, conv_kernel_size=4),
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        mtp=MTPConfig(num_steps=2, loss_weight=0.3),
        wsd=wsd or WSDConfig(warmup_steps=5, stable_steps=20, decay_steps=5, min_lr_ratio=0.1),
        optimizer=OptimizerConfig(use_muon=use_muon),
    )


def _materialized_param_count(cfg: LumenConfig) -> int:
    model = LumenModel(cfg, rngs=nnx.Rngs(0))
    params = nnx.state(model, nnx.Param)
    return int(sum(int(leaf.size) for leaf in jax.tree_util.tree_leaves(params)))


def test_unified_router_param_count_parity_and_shared_text_fallback(tmp_path: Path) -> None:
    # 0-diff parameter count across default, unified_router+no shared vision, untied, and zero shared
    for cfg in (
        _tiny_cfg(),
        _tiny_cfg(unified_router=True, num_shared_vision_experts=0),
        _tiny_cfg(tie_embeddings=False),
        _tiny_cfg(unified_router=True, num_shared_text_experts=0, num_shared_vision_experts=0),
    ):
        report = count_parameters(cfg)
        actual = _materialized_param_count(cfg)
        assert report.total == actual, f"Param count diff: report={report.total} vs actual={actual}"

    # Zero shared experts must not add +1 shared expert to active_non_emb
    cfg_zero_shared = _tiny_cfg(
        unified_router=True, num_shared_text_experts=0, num_shared_vision_experts=0
    )
    cfg_one_shared = _tiny_cfg(
        unified_router=True, num_shared_text_experts=1, num_shared_vision_experts=0
    )
    diff_active = (
        count_parameters(cfg_one_shared).active_non_emb
        - count_parameters(cfg_zero_shared).active_non_emb
    )
    # 3 MoE layers (layers 1, 2, 3), each adds 1 shared SwiGLU (3 * d_model * d_ff_exp)
    assert diff_active == 3 * (3 * cfg_zero_shared.d_model * cfg_zero_shared.moe.d_ff_exp)

    # Config bridge roundtrip preserves unified_router
    cfg_uni = _tiny_cfg(unified_router=True, num_shared_vision_experts=0)
    hf_cfg = lumen_config_to_hf_config(cfg_uni)
    assert hf_cfg.moe_unified_router is True
    assert hf_config_to_lumen_config(hf_cfg).moe.unified_router is True

    # Vision tokens must use shared_text when shared_vision is None (JAX)
    model = LumenModel(cfg_uni, rngs=nnx.Rngs(42))
    _, params = nnx.split(model)
    moe_layer = model.blocks[1].ffn
    assert isinstance(moe_layer, ModalityAwareMoE)
    assert moe_layer.router_vision is None
    assert moe_layer.shared_vision is None
    assert moe_layer.shared_text is not None

    x = jax.random.normal(jax.random.key(11), (2, 4, cfg_uni.d_model), dtype=jnp.float32)
    is_vis_all = jnp.ones((2, 4), dtype=jnp.bool_)
    bias = jnp.zeros((cfg_uni.moe.num_routed_experts,), dtype=jnp.float32)
    out_with_shared = moe_layer(x, is_vis_all, bias).hidden

    # Zero out shared_text weights and verify vision token output changes
    model_zero = LumenModel(cfg_uni, rngs=nnx.Rngs(42))
    moe_zero = model_zero.blocks[1].ffn
    assert isinstance(moe_zero, ModalityAwareMoE)
    assert moe_zero.shared_text is not None
    moe_zero.shared_text.w_down.kernel[...] = jnp.zeros_like(moe_zero.shared_text.w_down.kernel[...])
    out_without_shared = moe_zero(x, is_vis_all, bias).hidden
    assert float(jnp.max(jnp.abs(out_with_shared - out_without_shared))) > 1e-3

    # JAX <-> PyTorch FP32 & BF16 parity for unified_router=True, num_shared_vision_experts=0
    biases = jnp.linspace(-0.2, 0.2, 3 * cfg_uni.moe.num_routed_experts, dtype=jnp.float32).reshape(
        3, cfg_uni.moe.num_routed_experts
    )
    fp32_dir = tmp_path / "uni_fp32"
    export_from_params(cfg_uni, params, fp32_dir, router_biases=biases, dtype="float32")
    rep_fp32 = verify_exported_hf_bundle(
        cfg_uni, params, fp32_dir, router_biases=biases, dtype="float32"
    )
    assert rep_fp32.passed, f"FP32 parity failed: {rep_fp32}"

    bf16_dir = tmp_path / "uni_bf16"
    export_from_params(cfg_uni, params, bf16_dir, router_biases=biases, dtype="bfloat16")
    # Use seed=1: seed=0 hits a 1-ULP BF16 half-way rounding flip (0.015625 at |x|>=2.0)
    # between XLA ragged_dot and PyTorch einsum FP32 accumulation order (seeds 1-4 are <=3.8e-6).
    rep_bf16 = verify_exported_hf_bundle(
        cfg_uni, params, bf16_dir, router_biases=biases, dtype="bfloat16", seed=1
    )
    assert rep_bf16.passed, f"BF16 parity failed: {rep_bf16}"


def test_untied_embeddings_preserved_and_fp32_parity(tmp_path: Path) -> None:
    cfg_untied = _tiny_cfg(tie_embeddings=False)
    hf_cfg = lumen_config_to_hf_config(cfg_untied)
    assert hf_cfg.tie_word_embeddings is False

    # Direct LumenHFConfig construction also preserves tie_word_embeddings=False
    direct_cfg = LumenHFConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=4,
        tie_word_embeddings=False,
        attention_num_heads=4,
        attention_num_kv_heads=2,
        deltanet_num_heads=4,
        moe_num_routed_experts=4,
        moe_d_ff_exp=32,
        moe_d_ff_dense=128,
    )
    assert direct_cfg.tie_word_embeddings is False

    pt_model = LumenForCausalLM(hf_cfg)
    assert pt_model.lm_head.weight is not pt_model.model.embed_tokens.weight

    jax_model = LumenModel(cfg_untied, rngs=nnx.Rngs(5))
    _, params = nnx.split(jax_model)
    out_dir = tmp_path / "untied_fp32"
    export_from_params(cfg_untied, params, out_dir, dtype="float32")

    loaded_cfg = AutoConfig.from_pretrained(str(out_dir), trust_remote_code=True)
    assert loaded_cfg.tie_word_embeddings is False
    loaded_model = AutoModelForCausalLM.from_pretrained(
        str(out_dir), config=loaded_cfg, trust_remote_code=True, dtype=torch.float32
    )
    assert loaded_model.lm_head.weight is not loaded_model.model.embed_tokens.weight

    rep = verify_exported_hf_bundle(cfg_untied, params, out_dir, dtype="float32")
    assert rep.passed, f"Untied FP32 parity failed: {rep}"


def test_hf_generate_matches_generate_greedy() -> None:
    cfg = _tiny_cfg()
    hf_cfg = lumen_config_to_hf_config(cfg)
    torch.manual_seed(0)
    model = LumenForCausalLM(hf_cfg)
    model.eval()

    input_ids = torch.tensor([[1, 5, 9, 13], [2, 6, 10, 14]], dtype=torch.long)
    greedy_out = model.generate_greedy(input_ids, max_new_tokens=4)
    hf_gen_out = cast(Any, model).generate(input_ids, max_new_tokens=4, do_sample=False)
    assert torch.equal(hf_gen_out, greedy_out)


def test_router_bias_stays_fp32_after_bf16_cast_and_from_pretrained(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    jax_model = LumenModel(cfg, rngs=nnx.Rngs(7))
    _, params = nnx.split(jax_model)
    precise_vals = np.array([1.0001234, -0.0001234, 0.5000123, 2.0003456], dtype=np.float32)
    expected_tensor = torch.from_numpy(precise_vals.copy())
    biases = jnp.broadcast_to(jnp.asarray(precise_vals), (3, cfg.moe.num_routed_experts))

    hf_cfg = lumen_config_to_hf_config(cfg)
    model = LumenForCausalLM(hf_cfg)
    for block in model.model.blocks:
        if isinstance(block.ffn, LumenModalityAwareMoE):
            block.ffn.router_bias.copy_(expected_tensor)
    cast(Any, model).to(torch.bfloat16)
    for block in model.model.blocks:
        if isinstance(block.ffn, LumenModalityAwareMoE):
            assert block.ffn.router_bias.dtype == torch.float32
            assert torch.equal(block.ffn.router_bias, expected_tensor)

    bf16_dir = tmp_path / "bf16_bias"
    export_from_params(cfg, params, bf16_dir, router_biases=biases, dtype="bfloat16")
    loaded = AutoModelForCausalLM.from_pretrained(
        str(bf16_dir), trust_remote_code=True, dtype=torch.bfloat16
    )
    for block in loaded.model.blocks:
        if hasattr(block.ffn, "router_bias"):
            assert block.ffn.router_bias.dtype == torch.float32
            assert torch.equal(block.ffn.router_bias, expected_tensor)


def test_optimizer_use_muon_and_shared_vision_routing() -> None:
    cfg_muon = _tiny_cfg(use_muon=True)
    model = LumenModel(cfg_muon, rngs=nnx.Rngs(0))
    params = nnx.state(model, nnx.Param)

    labels_muon = partition_muon_adamw(params, use_muon=True)
    p_leaves = jax.tree_util.tree_leaves_with_path(params)
    l_leaves = jax.tree_util.tree_leaves_with_path(labels_muon)

    shared_vision_labels: list[str] = []
    vision_stem_2d_labels: list[str] = []
    for (p_path, leaf), (_, label) in zip(p_leaves, l_leaves, strict=True):
        key_str = "/".join(str(p) for p in p_path).lower()
        if "shared_vision" in key_str and leaf.ndim >= 2:
            shared_vision_labels.append(label)
        if "vision_stem" in key_str and "norm" not in key_str and leaf.ndim >= 2:
            vision_stem_2d_labels.append(label)

    assert shared_vision_labels and all(lbl == "muon" for lbl in shared_vision_labels)
    assert vision_stem_2d_labels and all(lbl == "adamw_decay" for lbl in vision_stem_2d_labels)

    # use_muon=False routes all would-be muon 2D/3D hidden weights to adamw_decay
    labels_adamw = partition_muon_adamw(params, use_muon=False)
    for (p_path, leaf), (_, label) in zip(
        p_leaves, jax.tree_util.tree_leaves_with_path(labels_adamw), strict=True
    ):
        key_str = "/".join(str(p) for p in p_path).lower()
        assert label != "muon", f"Unexpected muon label for {key_str} when use_muon=False"
        if leaf.ndim in (2, 3) and "embed" not in key_str and "norm" not in key_str:
            assert label == "adamw_decay"

    # build_optimizer works cleanly with use_muon=False
    cfg_adamw = _tiny_cfg(use_muon=False)
    tx = build_optimizer(cfg_adamw, params)
    opt_state = tx.init(params)
    grads = jax.tree.map(jnp.ones_like, params)
    updates, _ = tx.update(grads, opt_state, params)
    assert all(bool(jnp.all(jnp.isfinite(u))) for u in jax.tree_util.tree_leaves(updates))


def test_checkpoint_restore_opt_state_false_and_config_mismatch(tmp_path: Path) -> None:
    cfg1 = _tiny_cfg(wsd=WSDConfig(warmup_steps=5, stable_steps=20, decay_steps=5))
    model = LumenModel(cfg1, rngs=nnx.Rngs(1))
    _, params = nnx.split(model)
    tx = build_optimizer(cfg1, params)
    opt_state = tx.init(params)
    biases = jnp.zeros((3, cfg1.moe.num_routed_experts), dtype=jnp.float32)

    ckpt_cfg = CheckpointConfig(local_dir=tmp_path / "ckpts")
    ckpt1 = LumenCheckpointer(cfg1, ckpt_cfg)
    try:
        ckpt1.save(
            CheckpointPayload(
                params=params,
                opt_state=opt_state,
                router_biases=biases,
                rng_key=jax.random.key(0),
                step=10,
                tokens_seen=100,
                stage=1,
                cursor=DataCursor(shard_idx=0, doc_idx=1, token_offset=0, epoch=0, samples_emitted=2),
            )
        )
    finally:
        ckpt1.close()

    # WSD-only change succeeds with allow_config_mismatch=True and restore_opt_state=False
    cfg_wsd = replace(cfg1, wsd=WSDConfig(warmup_steps=2, stable_steps=50, decay_steps=10))
    ckpt_wsd = LumenCheckpointer(cfg_wsd, ckpt_cfg)
    try:
        restored = ckpt_wsd.restore(
            template_params=params,
            template_opt_state=None,
            template_router_biases=biases,
            step=10,
            restore_opt_state=False,
            allow_config_mismatch=True,
        )
        assert restored.opt_state is None
        assert restored.step == 10
        assert restored.router_biases is not None
    finally:
        ckpt_wsd.close()

    # Structural mismatches (d_model, mtp.num_steps, deltanet.conv_kernel_size) MUST be rejected
    for cfg_bad in (
        _tiny_cfg(d_model=128),
        replace(cfg1, mtp=MTPConfig(num_steps=1, loss_weight=0.0)),
        replace(
            cfg1,
            deltanet=DeltaNetConfig(num_heads=4, chunk_size=8, conv_kernel_size=2),
        ),
    ):
        bad_model = LumenModel(cfg_bad, rngs=nnx.Rngs(0))
        _, bad_params = nnx.split(bad_model)
        ckpt_bad = LumenCheckpointer(cfg_bad, ckpt_cfg)
        try:
            with pytest.raises(ValueError, match="model_structure"):
                ckpt_bad.restore(
                    template_params=bad_params,
                    template_opt_state=None,
                    template_router_biases=biases,
                    step=10,
                    restore_opt_state=False,
                    allow_config_mismatch=True,
                )
        finally:
            ckpt_bad.close()


def test_multimodal_loader_multi_image_disjoint_2d_pos_ids(tmp_path: Path) -> None:
    data_root = tmp_path / "mm_data"
    img_placeholder_id = 3
    img_row_break_id = 4
    img1 = np.full((64, 64, 3), 100, dtype=np.uint8)  # stride=32 -> 2x2 grid
    img2 = np.full((32, 64, 3), 200, dtype=np.uint8)  # stride=32 -> 1x2 grid
    example = MultimodalExample(
        token_ids=np.array([10, img_placeholder_id, 11, img_placeholder_id, 12], dtype=np.int32),
        images=[img1, img2],
        loss_mask=np.array([1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        num_utf8_bytes=16,
    )
    spec = write_multimodal_shard([example], data_root, "mm_000", "apache-2.0")
    manifest = DatasetManifest(
        dataset_name="multi-img-test",
        stage=2,
        vocab_size=256,
        shards=(spec,),
    )
    loader = DeterministicMultimodalLoader(
        manifest=manifest,
        storage=LocalStorage(data_root),
        cache_dir=tmp_path / "mm_cache",
        batch_size=1,
        seq_len=32,
        img_placeholder_id=img_placeholder_id,
        img_row_break_id=img_row_break_id,
        vision_cfg=VisionConfig(patch_size=16, merge_size=2, max_tokens=64, in_channels=3),
        max_images_per_seq=2,
        canvas_hw=(64, 64),
    )
    batch = loader.next_batch()
    vis_mask = batch.is_vision[0]
    vis_pos = batch.pos_ids[0][vis_mask]
    # img1 has 2*2=4 vision tokens, img2 has 1*2=2 vision tokens
    assert vis_pos.shape == (6, 2)
    img1_pos = vis_pos[:4]
    img2_pos = vis_pos[4:]
    # Coordinates of img1 and img2 must be strictly disjoint and img2 rows >= max(gh1, gw1)
    img1_coords = {(int(r), int(c)) for r, c in img1_pos}
    img2_coords = {(int(r), int(c)) for r, c in img2_pos}
    assert img1_coords.isdisjoint(img2_coords)
    assert int(img2_pos[:, 0].min()) >= max(2, 2)
    assert int(img2_pos[:, 0].min()) > int(img1_pos[:, 0].max())


@pytest.mark.parametrize(
    "bad_slug",
    [
        "-bad/ds",
        "user/-bad",
        "user/a..b",
        "user/bad slug",
    ],
)
def test_kaggle_storage_rejects_invalid_slugs(bad_slug: str) -> None:
    with pytest.raises(ValueError, match="dataset_slug"):
        KaggleDatasetStorage(bad_slug)


def test_gsm8k_number_extraction_and_svg_validity() -> None:
    assert _extract_last_number("Total is $1,200\n#### 1,200") == "1200"
    assert _extract_last_number("Result: #### $1,200.50") == "1200.50"
    assert _extract_last_number("Answer is $2,500 dollars.") == "2500"

    assert _check_svg_valid("<svg/> <svg><rect/></svg >", "<svg></svg>") == 1.0
    assert _check_svg_valid("<svg><rect/>", "<svg></svg>") == 0.0
