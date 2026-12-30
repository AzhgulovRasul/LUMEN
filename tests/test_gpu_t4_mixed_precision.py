"""Tests for GPU T4 x2 mixed precision (FP16/BF16), remat, grad accumulation, smoke & notebook."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.sharding import AbstractMesh, NamedSharding, PartitionSpec

import lumen.model.kernels as kernels_mod
from lumen.config import (
    AttentionConfig,
    ComputeDtype,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    OptimizerConfig,
    VisionConfig,
    WSDConfig,
)
from lumen.data import DatasetManifest, DeterministicTextLoader, write_text_shard
from lumen.model.kernels import deltanet_chunked_dispatch, gqa_attention_portable
from lumen.model.lumen import LumenModel, compute_lumen_loss
from lumen.model.moe import ModalityAwareMoE
from lumen.storage.local import LocalStorage
from lumen.train.checkpoint import CheckpointConfig
from lumen.train.logging import JSONLMetricsLogger
from lumen.train.optimizer import build_optimizer
from lumen.train.precision import (
    all_grads_finite,
    cast_params_for_compute,
    init_loss_scale,
    resolve_compute_dtype,
    scale_loss,
    unscale_grads,
    update_loss_scale,
)
from lumen.train.runner import RunConfig, TrainingRunner
from lumen.train.sharding import (
    MeshConfig,
    create_device_mesh,
    get_batch_sharding,
    get_opt_state_sharding,
    get_param_sharding,
    make_sharded_apply_updates_step,
    make_sharded_microbatch_grad_step,
    make_sharded_train_step,
    shard_pytree,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_cfg(
    *,
    compute_dtype: ComputeDtype = "float32",
    remat_blocks: bool = False,
    arch_mode: str = "hybrid_moe",
) -> LumenConfig:
    return LumenConfig(
        name="lumen-gpu-t4-test",
        arch_mode="dense" if arch_mode == "dense" else "hybrid_moe",
        vocab_size=256,
        d_model=64,
        num_layers=4,
        gqa_interval=4,
        tie_embeddings=True,
        max_seq_len=64,
        compute_dtype=compute_dtype,
        remat_blocks=remat_blocks,
        vision=VisionConfig(patch_size=16, merge_size=2, max_tokens=64, in_channels=3),
        moe=MoEConfig(
            num_routed_experts=4,
            num_shared_text_experts=1,
            num_shared_vision_experts=1,
            top_k=2,
            d_ff_exp=32,
            d_ff_dense=64,
        ),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8, conv_kernel_size=4),
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        mtp=MTPConfig(num_steps=2, loss_weight=0.3),
        wsd=WSDConfig(warmup_steps=4, stable_steps=20, decay_steps=4, min_lr_ratio=0.1),
        optimizer=OptimizerConfig(use_muon=True),
    )


def _synthetic_batch(
    batch_size: int, seq_len: int, vocab_size: int, seed: int = 0
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    tokens = jax.random.randint(
        jax.random.key(seed), (batch_size, seq_len), minval=1, maxval=vocab_size, dtype=jnp.int32
    )
    pos_1d = jnp.arange(seq_len, dtype=jnp.int32)[None, :, None]
    pos_ids = jnp.broadcast_to(pos_1d, (batch_size, seq_len, 2))
    is_vision = jnp.zeros((batch_size, seq_len), dtype=jnp.bool_)
    loss_mask = jnp.ones((batch_size, seq_len), dtype=jnp.float32)
    doc_ids = jnp.zeros((batch_size, seq_len), dtype=jnp.int32)
    return tokens, pos_ids, is_vision, tokens, loss_mask, doc_ids


def test_config_compute_dtype_and_remat_validation() -> None:
    default_cfg = LumenConfig()
    assert default_cfg.compute_dtype == "float32"
    assert default_cfg.remat_blocks is False

    cfg_fp16 = _tiny_cfg(compute_dtype="float16", remat_blocks=True)
    assert cfg_fp16.compute_dtype == "float16"
    assert cfg_fp16.remat_blocks is True

    with pytest.raises(ValueError, match="compute_dtype"):
        _tiny_cfg(compute_dtype=cast(ComputeDtype, "float64"))


def test_remat_blocks_forward_and_grad_parity() -> None:
    cfg_plain = _tiny_cfg(compute_dtype="float32", remat_blocks=False)
    cfg_remat = _tiny_cfg(compute_dtype="float32", remat_blocks=True)

    model_plain = LumenModel(cfg_plain, rngs=nnx.Rngs(42))
    model_remat = LumenModel(cfg_remat, rngs=nnx.Rngs(42))

    def_plain, params_plain = nnx.split(model_plain)
    def_remat, params_remat = nnx.split(model_remat)

    input_ids, pos_ids, is_vision, targets, loss_mask, doc_ids = _synthetic_batch(2, 16, 256, 7)

    out_plain = nnx.merge(def_plain, params_plain)(input_ids, pos_ids, is_vision, doc_ids=doc_ids)
    out_remat = nnx.merge(def_remat, params_remat)(input_ids, pos_ids, is_vision, doc_ids=doc_ids)

    max_logit_diff = float(
        jnp.max(jnp.abs(out_plain.logits.astype(jnp.float32) - out_remat.logits.astype(jnp.float32)))
    )
    assert max_logit_diff < 1e-6, f"Forward logits mismatch with remat_blocks: {max_logit_diff}"

    def loss_plain(p: nnx.State) -> jax.Array:
        out = nnx.merge(def_plain, p)(input_ids, pos_ids, is_vision, doc_ids=doc_ids)
        loss, _ = compute_lumen_loss(out, targets, loss_mask, cfg_plain, doc_ids=doc_ids)
        return loss

    def loss_remat(p: nnx.State) -> jax.Array:
        out = nnx.merge(def_remat, p)(input_ids, pos_ids, is_vision, doc_ids=doc_ids)
        loss, _ = compute_lumen_loss(out, targets, loss_mask, cfg_remat, doc_ids=doc_ids)
        return loss

    grads_plain = jax.grad(loss_plain)(params_plain)
    grads_remat = jax.grad(loss_remat)(params_remat)

    diffs = jax.tree.leaves(
        jax.tree.map(lambda a, b: jnp.max(jnp.abs(a - b)), grads_plain, grads_remat)
    )
    max_grad_diff = max(float(d) for d in diffs)
    assert max_grad_diff < 1e-5, f"Gradient mismatch with remat_blocks: {max_grad_diff}"


def test_cast_params_for_compute_preserves_1d_norms_in_float32() -> None:
    cfg = _tiny_cfg(compute_dtype="float32")
    model = LumenModel(cfg, rngs=nnx.Rngs(0))
    _, params = nnx.split(model)

    # Fast-path float32 returns unchanged
    same_params = cast_params_for_compute(params, "float32")
    assert same_params is params

    dtype_cases: tuple[tuple[ComputeDtype, object], ...] = (
        ("float16", jnp.float16),
        ("bfloat16", jnp.bfloat16),
    )
    for dtype_name, expected_dtype in dtype_cases:
        assert resolve_compute_dtype(dtype_name) == expected_dtype
        casted = cast_params_for_compute(params, dtype_name)
        seen_2d = 0
        seen_1d_norm = 0
        for path, leaf in jax.tree_util.tree_leaves_with_path(casted):
            if not isinstance(leaf, jax.Array) or not jnp.issubdtype(leaf.dtype, jnp.floating):
                continue
            key_str = "/".join(str(p) for p in path).lower()
            if leaf.ndim >= 2:
                assert leaf.dtype == expected_dtype, (
                    f"Expected {expected_dtype} for {key_str} (ndim={leaf.ndim}), got {leaf.dtype}"
                )
                seen_2d += 1
            else:
                assert leaf.dtype == jnp.float32, (
                    f"Expected float32 for 1D/0D param {key_str}, got {leaf.dtype}"
                )
                if "norm" in key_str:
                    seen_1d_norm += 1
        assert seen_2d > 0
        assert seen_1d_norm > 0


def test_dynamic_loss_scale_overflow_and_growth_and_apply_guard() -> None:
    ls_f32 = init_loss_scale("float32")
    ls_bf16 = init_loss_scale("bfloat16")
    ls_fp16 = init_loss_scale("float16", initial_scale=1024.0)
    assert float(ls_f32.scale) == 1.0
    assert float(ls_bf16.scale) == 1.0
    assert float(ls_fp16.scale) == 1024.0
    assert int(ls_fp16.good_steps) == 0

    scaled = scale_loss(jnp.asarray(2.5, dtype=jnp.float32), ls_fp16)
    assert float(scaled) == pytest.approx(2560.0)

    grads = {"w": jnp.asarray([1024.0, -2048.0], dtype=jnp.float16)}
    unscaled = unscale_grads(grads, ls_fp16)
    assert unscaled["w"].dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(unscaled["w"]), [1.0, -2.0], atol=1e-5)
    assert bool(all_grads_finite(unscaled)) is True

    bad_grads = {"w": jnp.asarray([1.0, jnp.inf], dtype=jnp.float32)}
    assert bool(all_grads_finite(bad_grads)) is False

    # Growth after growth_interval finite steps, clamped to max_scale
    ls = init_loss_scale("float16", initial_scale=16.0)
    for _ in range(3):
        ls = update_loss_scale(ls, jnp.asarray(True), growth_interval=3, max_scale=32.0)
    assert float(ls.scale) == 32.0
    assert int(ls.good_steps) == 0

    for _ in range(3):
        ls = update_loss_scale(ls, jnp.asarray(True), growth_interval=3, max_scale=32.0)
    assert float(ls.scale) == 32.0  # clamped at max_scale

    # Overflow halves scale and resets good_steps
    ls = update_loss_scale(ls, jnp.asarray(True), growth_interval=3, max_scale=64.0)
    assert int(ls.good_steps) == 1
    ls = update_loss_scale(ls, jnp.asarray(False), growth_interval=3, min_scale=1.0)
    assert float(ls.scale) == 16.0
    assert int(ls.good_steps) == 0

    # Verify apply_updates_step leaves params, opt_state, router_biases bitwise unchanged on overflow
    cfg = _tiny_cfg(compute_dtype="float16")
    mesh = create_device_mesh(MeshConfig(fsdp=1, ep=1), devices=jax.devices()[:1])
    model = LumenModel(cfg, rngs=nnx.Rngs(1))
    _, params = nnx.split(model)
    tx = build_optimizer(cfg, params)
    opt_state = tx.init(params)
    router_biases = jnp.zeros(
        (model.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32
    )

    param_sharding = get_param_sharding(params, mesh)
    opt_state_sharding = get_opt_state_sharding(opt_state, param_sharding, mesh)
    router_bias_sharding = NamedSharding(mesh, PartitionSpec())

    params = shard_pytree(params, param_sharding)
    opt_state = shard_pytree(opt_state, opt_state_sharding)
    router_biases = shard_pytree(router_biases, router_bias_sharding)

    apply_fn = make_sharded_apply_updates_step(
        cfg=cfg,
        tx=tx,
        mesh=mesh,
        param_sharding=param_sharding,
        opt_state_sharding=opt_state_sharding,
        router_bias_sharding=router_bias_sharding,
    )

    inf_grads = jax.tree.map(lambda x: jnp.full_like(x, jnp.inf, dtype=jnp.float32), params)
    loads = jnp.ones_like(router_biases, dtype=jnp.float32)
    init_ls = init_loss_scale("float16", initial_scale=1024.0)

    new_params, new_opt_state, new_biases, new_ls, _, grads_finite = apply_fn(
        params,
        opt_state,
        router_biases,
        inf_grads,
        loads,
        jnp.asarray(False),
        init_ls,
    )
    assert bool(grads_finite) is False
    assert float(new_ls.scale) == 512.0
    assert int(new_ls.good_steps) == 0

    for old_l, new_l in zip(jax.tree.leaves(params), jax.tree.leaves(new_params), strict=True):
        np.testing.assert_array_equal(np.asarray(old_l), np.asarray(new_l))
    for old_l, new_l in zip(
        jax.tree.leaves(opt_state), jax.tree.leaves(new_opt_state), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(old_l), np.asarray(new_l))
    assert new_biases is not None
    np.testing.assert_array_equal(np.asarray(router_biases), np.asarray(new_biases))


def test_grad_accum_parity_batch2x2_vs_batch4x1() -> None:
    cfg = _tiny_cfg(compute_dtype="float32")
    mesh = create_device_mesh(MeshConfig(fsdp=1, ep=1), devices=jax.devices()[:1])

    model_single = LumenModel(cfg, rngs=nnx.Rngs(11))
    model_accum = LumenModel(cfg, rngs=nnx.Rngs(11))
    model_def_s, params_s = nnx.split(model_single)
    model_def_a, params_a = nnx.split(model_accum)

    tx = build_optimizer(cfg, params_s)
    opt_state_s = tx.init(params_s)
    opt_state_a = tx.init(params_a)
    biases_s = jnp.zeros((model_single.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32)
    biases_a = jnp.zeros((model_accum.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32)

    param_sharding = get_param_sharding(params_s, mesh)
    opt_state_sharding = get_opt_state_sharding(opt_state_s, param_sharding, mesh)
    router_bias_sharding = NamedSharding(mesh, PartitionSpec())
    batch_sharding_4 = get_batch_sharding(mesh, 4)
    batch_sharding_2 = get_batch_sharding(mesh, 2)

    params_s = shard_pytree(params_s, param_sharding)
    opt_state_s = shard_pytree(opt_state_s, opt_state_sharding)
    biases_s = shard_pytree(biases_s, router_bias_sharding)

    params_a = shard_pytree(params_a, param_sharding)
    opt_state_a = shard_pytree(opt_state_a, opt_state_sharding)
    biases_a = shard_pytree(biases_a, router_bias_sharding)

    full_ids, full_pos, full_vis, full_tgt, full_mask, full_doc = _synthetic_batch(4, 16, 256, 99)

    step_fn = make_sharded_train_step(
        model_def=model_def_s,
        cfg=cfg,
        tx=tx,
        mesh=mesh,
        param_sharding=param_sharding,
        opt_state_sharding=opt_state_sharding,
        router_bias_sharding=router_bias_sharding,
        batch_sharding=batch_sharding_4,
        donate=False,
    )
    new_params_s, _, _, _ = step_fn(
        params_s,
        opt_state_s,
        biases_s,
        full_ids,
        full_pos,
        full_vis,
        full_tgt,
        full_mask,
        doc_ids=full_doc,
    )

    micro_fn = make_sharded_microbatch_grad_step(
        model_def=model_def_a,
        cfg=cfg,
        mesh=mesh,
        param_sharding=param_sharding,
        router_bias_sharding=router_bias_sharding,
        batch_sharding=batch_sharding_2,
    )
    apply_fn = make_sharded_apply_updates_step(
        cfg=cfg,
        tx=tx,
        mesh=mesh,
        param_sharding=param_sharding,
        opt_state_sharding=opt_state_sharding,
        router_bias_sharding=router_bias_sharding,
    )

    ls = init_loss_scale("float32")
    g0, _, loads0, has_vis0 = micro_fn(
        params_a,
        biases_a,
        ls,
        full_ids[:2],
        full_pos[:2],
        full_vis[:2],
        full_tgt[:2],
        full_mask[:2],
        doc_ids=full_doc[:2],
    )
    g1, _, loads1, has_vis1 = micro_fn(
        params_a,
        biases_a,
        ls,
        full_ids[2:],
        full_pos[2:],
        full_vis[2:],
        full_tgt[2:],
        full_mask[2:],
        doc_ids=full_doc[2:],
    )
    mean_grads = jax.tree.map(lambda a, b: 0.5 * (a + b), g0, g1)
    assert loads0 is not None and loads1 is not None
    mean_loads = 0.5 * (loads0 + loads1)
    has_vis = jnp.logical_or(has_vis0, has_vis1)

    new_params_a, _, _, _, _, _ = apply_fn(
        params_a, opt_state_a, biases_a, mean_grads, mean_loads, has_vis, ls
    )

    diffs = jax.tree.leaves(
        jax.tree.map(lambda a, b: jnp.max(jnp.abs(a - b)), new_params_s, new_params_a)
    )
    max_param_diff = max(float(d) for d in diffs)
    assert max_param_diff < 1e-4, f"Grad accum param parity mismatch: {max_param_diff}"


def test_training_runner_fp16_remat_grad_accum(tmp_path: Path) -> None:
    cfg = _tiny_cfg(compute_dtype="float16", remat_blocks=True)
    data_root = tmp_path / "store"
    rng = np.random.default_rng(1234)
    docs = [rng.integers(4, 250, size=24, dtype=np.int32).tolist() for _ in range(16)]
    spec = write_text_shard(docs, data_root, "shard_000", "apache-2.0")
    manifest = DatasetManifest(
        dataset_name="fp16-runner-test",
        stage=1,
        vocab_size=256,
        shards=(spec,),
    )
    storage = LocalStorage(data_root)
    loader = DeterministicTextLoader(
        manifest=manifest,
        storage=storage,
        cache_dir=tmp_path / "cache",
        batch_size=2,
        seq_len=16,
    )
    eval_loader = DeterministicTextLoader(
        manifest=manifest,
        storage=storage,
        cache_dir=tmp_path / "val_cache",
        batch_size=2,
        seq_len=16,
    )
    metrics_path = tmp_path / "metrics.jsonl"
    logger = JSONLMetricsLogger(path=metrics_path)

    run_cfg = RunConfig(
        max_steps=2,
        batch_size=2,
        grad_accum_steps=2,
        seq_len=16,
        log_every=1,
        checkpoint_every=10,
        eval_every=2,
        eval_steps=1,
        resume=False,
        work_dir=tmp_path / "work",
    )
    ckpt_cfg = CheckpointConfig(
        local_dir=tmp_path / "work" / "checkpoints",
        remote_prefix="checkpoints",
        keep_last=1,
        milestone_steps=(),
        async_remote_upload=False,
    )
    runner = TrainingRunner(
        cfg=cfg,
        run_cfg=run_cfg,
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=ckpt_cfg,
        storage=None,
        loader=loader,
        logger=logger,
        eval_loader=eval_loader,
        devices=jax.devices()[:1],
    )
    result = runner.run()
    assert result.final_step == 2
    assert result.tokens_seen == 2 * 2 * 2 * 16  # steps * grad_accum * batch_size * seq_len
    assert math.isfinite(result.final_loss)

    lines = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 2
    for row in lines:
        assert math.isfinite(float(row["total_loss"]))
        assert "loss_scale" in row
        assert float(row["loss_scale"]) >= 1.0
    assert "val_bpb" in lines[-1]
    assert math.isfinite(float(lines[-1]["val_bpb"]))


def test_tpu_smoke_check_fp16_remat_cli(tmp_path: Path) -> None:
    script = _REPO_ROOT / "scripts" / "tpu_smoke_check.py"
    out_json = tmp_path / "smoke_fp16.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--backend",
            "portable",
            "--dtype",
            "float16",
            "--remat",
            "--seq-len",
            "128",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"FP16+remat smoke failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["all_passed"] is True
    assert payload["dtype"] == "float16"
    step_check = payload["checks"]["sharded_train_step"]
    assert step_check["passed"] is True
    assert step_check["params_dtype"] == "float32"
    assert step_check["compute_dtype"] == "float16"
    assert step_check["dtype"] == "float16"
    assert step_check["remat_blocks"] is True
    assert step_check["cold_step_ms"] > 0.0
    assert step_check["steady_step_ms"] > 0.0
    assert step_check["steady_tok_per_s"] > 0.0
    assert step_check["mfu_gpu_t4x2"] > 0.0
    assert step_check["mfu_tpu_v5e8"] > 0.0


def test_sparse_ragged_dot_moe_matches_dense_reference_and_grads() -> None:
    cfg = _tiny_cfg(compute_dtype="float32")
    moe = ModalityAwareMoE(cfg, rngs=nnx.Rngs(17))
    model_def, params = nnx.split(moe)

    def _dense_reference(
        m: ModalityAwareMoE,
        x: jax.Array,
        is_vision: jax.Array,
        router_bias: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        orig_shape = x.shape
        orig_dtype = x.dtype
        is_vis_mask = is_vision.astype(jnp.bool_)[..., None]

        logits = (
            m.router_text(x)
            if m.router_vision is None
            else jnp.where(is_vis_mask, m.router_vision(x), m.router_text(x))
        )
        logits_f32 = logits.astype(jnp.float32)
        z_loss = jnp.asarray(m.z_loss_weight, dtype=jnp.float32) * jnp.mean(
            jnp.square(jax.scipy.special.logsumexp(logits_f32, axis=-1))
        )
        scores_raw = jax.nn.sigmoid(logits_f32)
        selection_scores = scores_raw + jax.lax.stop_gradient(router_bias.astype(jnp.float32))
        _, top_k_indices = jax.lax.top_k(selection_scores, m.top_k)
        top_k_weights = jnp.take_along_axis(scores_raw, top_k_indices, axis=-1)
        top_k_weights = top_k_weights / (jnp.sum(top_k_weights, axis=-1, keepdims=True) + 1e-8)

        x_flat = x.reshape(-1, m.d_model)
        idx_flat = top_k_indices.reshape(-1, m.top_k)
        w_flat = top_k_weights.reshape(-1, m.top_k)
        one_hot = jax.nn.one_hot(idx_flat, m.num_routed_experts, dtype=jnp.float32)
        expert_loads = jnp.mean(one_hot, axis=(0, 1))
        expert_weights = jnp.einsum("nk,nke->ne", w_flat, one_hot).astype(orig_dtype)

        w_gate = m.w_gate[...].astype(orig_dtype)
        w_up = m.w_up[...].astype(orig_dtype)
        w_down = m.w_down[...].astype(orig_dtype)
        gate = jnp.einsum("nd,edf->nef", x_flat, w_gate)
        up = jnp.einsum("nd,edf->nef", x_flat, w_up)
        expert_hidden = jax.nn.silu(gate.astype(jnp.float32)).astype(orig_dtype) * up
        expert_out = jnp.einsum("nef,efd->ned", expert_hidden, w_down)
        routed_out = jnp.einsum("ne,ned->nd", expert_weights, expert_out).reshape(orig_shape)

        shared_text_out = (
            m.shared_text(x) if m.shared_text is not None else jnp.zeros_like(x)
        )
        shared_out = (
            jnp.where(is_vis_mask, m.shared_vision(x), shared_text_out)
            if m.shared_vision is not None
            else shared_text_out
        )
        return routed_out + shared_out, expert_loads, z_loss

    key = jax.random.key(3)
    x_f32 = jax.random.normal(key, (2, 16, cfg.d_model), dtype=jnp.float32) * 0.5
    is_vis = jnp.array(
        [[False] * 10 + [True] * 6, [True] * 4 + [False] * 12],
        dtype=jnp.bool_,
    )
    bias = jnp.linspace(-0.2, 0.2, cfg.moe.num_routed_experts, dtype=jnp.float32)

    # Confirm sparse ragged_dot primitive is emitted in Jaxpr
    jaxpr = jax.make_jaxpr(lambda x_in: nnx.merge(model_def, params)(x_in, is_vis, bias).hidden)(
        x_f32
    )
    prim_names = [eqn.primitive.name for eqn in jaxpr.jaxpr.eqns]
    assert any("ragged_dot" in name for name in prim_names), (
        f"Expected ragged_dot primitive in MoE jaxpr, got primitives: {sorted(set(prim_names))}"
    )

    # Float32 forward & gradient parity
    out_sparse = moe(x_f32, is_vis, bias)
    ref_hidden, ref_loads, ref_z = _dense_reference(moe, x_f32, is_vis, bias)
    assert float(jnp.max(jnp.abs(out_sparse.hidden - ref_hidden))) < 1e-5
    assert float(jnp.max(jnp.abs(out_sparse.expert_loads - ref_loads))) < 1e-6
    assert float(jnp.abs(out_sparse.z_loss - ref_z)) < 1e-6

    def loss_sparse(p: nnx.State, x_in: jax.Array) -> jax.Array:
        out = nnx.merge(model_def, p)(x_in, is_vis, bias)
        return jnp.mean(out.hidden**2) + out.z_loss

    def loss_ref(p: nnx.State, x_in: jax.Array) -> jax.Array:
        h, _, z = _dense_reference(nnx.merge(model_def, p), x_in, is_vis, bias)
        return jnp.mean(h**2) + z

    g_sparse_p, g_sparse_x = jax.grad(loss_sparse, argnums=(0, 1))(params, x_f32)
    g_ref_p, g_ref_x = jax.grad(loss_ref, argnums=(0, 1))(params, x_f32)
    assert float(jnp.max(jnp.abs(g_sparse_x - g_ref_x))) < 1e-5
    for gs, gr in zip(jax.tree.leaves(g_sparse_p), jax.tree.leaves(g_ref_p), strict=True):
        assert float(jnp.max(jnp.abs(gs - gr))) < 1e-5

    # Float16 parity against dense reference (using FP16 compute params as in real training)
    moe_f16 = nnx.merge(model_def, cast_params_for_compute(params, "float16"))
    x_f16 = x_f32.astype(jnp.float16)
    out_f16 = moe_f16(x_f16, is_vis, bias)
    assert out_f16.hidden.dtype == jnp.float16
    assert bool(jnp.all(jnp.isfinite(out_f16.hidden)))
    assert float(jnp.max(jnp.abs(out_f16.hidden.astype(jnp.float32) - ref_hidden))) < 2e-2

    # T=0 empty sequence guard (must not fail or produce NaNs)
    x_empty = jnp.zeros((2, 0, cfg.d_model), dtype=jnp.float16)
    vis_empty = jnp.zeros((2, 0), dtype=jnp.bool_)
    out_empty = moe_f16(x_empty, vis_empty, bias)
    assert out_empty.hidden.shape == (2, 0, cfg.d_model)
    assert out_empty.hidden.dtype == jnp.float16
    assert out_empty.expert_loads.shape == (cfg.moe.num_routed_experts,)
    assert bool(jnp.all(jnp.isfinite(out_empty.expert_loads)))
    assert bool(jnp.isfinite(out_empty.z_loss))


def test_gqa_portable_fp16_tensor_core_parity() -> None:
    key = jax.random.key(29)
    kq, kk, kv = jax.random.split(key, 3)
    b, t, h_q, h_kv, d = 2, 32, 4, 2, 16

    q_f32 = jax.random.normal(kq, (b, t, h_q, d), dtype=jnp.float32) * 0.5
    k_f32 = jax.random.normal(kk, (b, t, h_kv, d), dtype=jnp.float32) * 0.5
    v_f32 = jax.random.normal(kv, (b, t, h_kv, d), dtype=jnp.float32) * 0.5
    doc_ids = jnp.array(
        [[0] * 12 + [1] * 20, [0] * 8 + [1] * 10 + [2] * 14],
        dtype=jnp.int32,
    )

    ref = gqa_attention_portable(q_f32, k_f32, v_f32, doc_ids=doc_ids)

    for dt in (jnp.float16, jnp.bfloat16):
        out = gqa_attention_portable(
            q_f32.astype(dt), k_f32.astype(dt), v_f32.astype(dt), doc_ids=doc_ids
        )
        assert out.dtype == dt
        assert bool(jnp.all(jnp.isfinite(out)))
        max_diff = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref)))
        assert max_diff < 2e-2, f"gqa_attention_portable {dt} diff={max_diff}"

    # Verify FP16 dot_general uses FP16 operands with FP32 accumulation (Tensor Cores)
    jaxpr = jax.make_jaxpr(gqa_attention_portable)(
        q_f32.astype(jnp.float16),
        k_f32.astype(jnp.float16),
        v_f32.astype(jnp.float16),
        doc_ids,
    )
    dot_eqns = [eqn for eqn in jaxpr.jaxpr.eqns if eqn.primitive.name == "dot_general"]
    assert len(dot_eqns) >= 2
    for eqn in dot_eqns:
        assert eqn.invars[0].aval.dtype == jnp.float16
        assert eqn.invars[1].aval.dtype == jnp.float16
        assert eqn.params.get("preferred_element_type") == jnp.float32


def test_deltanet_dispatch_uses_tpu_kernel_on_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    key = jax.random.key(31)
    kq, kk, kv = jax.random.split(key, 3)
    b, t, h, d = 2, 16, 4, 8
    q = jax.random.normal(kq, (b, t, h, d), dtype=jnp.float16) * 0.25
    k = jax.random.normal(kk, (b, t, h, d), dtype=jnp.float16) * 0.25
    v = jax.random.normal(kv, (b, t, h, d), dtype=jnp.float16) * 0.25
    alpha = jnp.full((b, t, h), 0.9, dtype=jnp.float32)
    beta = jnp.full((b, t, h), 0.1, dtype=jnp.float32)
    doc_ids = jnp.zeros((b, t), dtype=jnp.int32)

    orig_tpu_fn = kernels_mod.deltanet_chunked_tpu
    calls: list[int] = []

    def _spy(
        q_: jax.Array,
        k_: jax.Array,
        v_: jax.Array,
        a_: jax.Array,
        b_: jax.Array,
        chunk_size: int = 64,
        doc_ids: jax.Array | None = None,
    ) -> jax.Array:
        calls.append(chunk_size)
        return orig_tpu_fn(q_, k_, v_, a_, b_, chunk_size=chunk_size, doc_ids=doc_ids)

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(kernels_mod, "deltanet_chunked_tpu", _spy)

    out = deltanet_chunked_dispatch(
        q, k, v, alpha, beta, chunk_size=8, doc_ids=doc_ids, backend="auto"
    )
    assert calls == [8], f"Expected deltanet_chunked_tpu to be invoked on GPU, got calls={calls}"
    assert out.shape == (b, t, h, d)
    assert out.dtype == jnp.float16
    assert bool(jnp.all(jnp.isfinite(out)))


def test_gpu_t4x2_notebook_valid_json_and_python_ast() -> None:
    nb_path = _REPO_ROOT / "notebooks" / "00_lumen_gpu_t4x2_smoke_and_setup.ipynb"
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    cells = nb["cells"]
    assert len(cells) == 8
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) == 6
    for idx, cell in enumerate(code_cells):
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        ast.parse(source, filename=f"{nb_path.name}#code_cell_{idx}")

    cell3_src = "".join(cells[2]["source"])
    assert 'str(REPO_DIR / "src")' in cell3_src
    assert "sys.path.insert(0," in cell3_src

    cell7_src = "".join(cells[6]["source"])
    sys_path_idx = cell7_src.index('"/kaggle/working/LUMEN/src"')
    lumen_import_idx = cell7_src.index("from lumen.")
    assert sys_path_idx < lumen_import_idx
    assert "(2, 4)" in cell7_src or ("batch_size = 2" in cell7_src and "batch_size = 4" in cell7_src) or "[2, 4]" in cell7_src
    assert 'MeshConfig(fsdp=0, ep=1, sharding_mode="ddp")' in cell7_src
    assert 'sharding_mode="ddp"' in cell7_src


def test_ddp_sharding_mode_replicates_params_and_matches_fsdp() -> None:
    # Validation: DDP rejects ep > 1 and invalid sharding_mode
    ddp_cfg = MeshConfig(fsdp=0, ep=1, sharding_mode="ddp")
    assert ddp_cfg.sharding_mode == "ddp"

    with pytest.raises(ValueError, match="ddp"):
        MeshConfig(fsdp=0, ep=2, sharding_mode="ddp")

    with pytest.raises(ValueError, match="sharding_mode"):
        MeshConfig(fsdp=0, ep=1, sharding_mode=cast(Any, "invalid"))

    # On a 2-device abstract mesh, DDP replicates every param while batch stays sharded on "fsdp"
    cfg = _tiny_cfg(compute_dtype="float32")
    model = LumenModel(cfg, rngs=nnx.Rngs(23))
    model_def, params = nnx.split(model)

    mesh_2dev = AbstractMesh((2, 1), ("fsdp", "ep"))
    ddp_sharding = get_param_sharding(params, mesh_2dev, sharding_mode="ddp")
    fsdp_sharding = get_param_sharding(params, mesh_2dev, sharding_mode="fsdp")

    ddp_leaves = jax.tree.leaves(ddp_sharding)
    assert len(ddp_leaves) > 0
    for leaf in ddp_leaves:
        assert isinstance(leaf, NamedSharding)
        assert leaf.spec == PartitionSpec(), f"Expected replicated PartitionSpec(), got {leaf.spec}"

    fsdp_specs = [leaf.spec for leaf in jax.tree.leaves(fsdp_sharding)]
    assert any("fsdp" in spec for spec in fsdp_specs), "Expected FSDP mode to shard >=1 param"

    batch_sharding_2dev = get_batch_sharding(mesh_2dev, batch_size=2)
    assert batch_sharding_2dev.spec == PartitionSpec("fsdp")

    # Numerical parity: 1-step training with sharding_mode="ddp" matches "fsdp" (< 1e-5)
    mesh_1dev = create_device_mesh(MeshConfig(fsdp=0, ep=1, sharding_mode="ddp"), devices=jax.devices()[:1])
    tx = build_optimizer(cfg, params)
    opt_state_ddp = tx.init(params)
    opt_state_fsdp = tx.init(params)
    biases_ddp = jnp.zeros((model.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32)
    biases_fsdp = jnp.zeros((model.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32)

    p_sh_ddp = get_param_sharding(params, mesh_1dev, sharding_mode="ddp")
    p_sh_fsdp = get_param_sharding(params, mesh_1dev, sharding_mode="fsdp")
    o_sh_ddp = get_opt_state_sharding(opt_state_ddp, p_sh_ddp, mesh_1dev)
    o_sh_fsdp = get_opt_state_sharding(opt_state_fsdp, p_sh_fsdp, mesh_1dev)
    r_sh = NamedSharding(mesh_1dev, PartitionSpec())
    b_sh = get_batch_sharding(mesh_1dev, batch_size=2)

    batch = _synthetic_batch(2, 16, 256, seed=55)
    input_ids, pos_ids, is_vision, targets, loss_mask, doc_ids = batch

    step_ddp = make_sharded_train_step(
        model_def=model_def,
        cfg=cfg,
        tx=tx,
        mesh=mesh_1dev,
        param_sharding=p_sh_ddp,
        opt_state_sharding=o_sh_ddp,
        router_bias_sharding=r_sh,
        batch_sharding=b_sh,
        donate=False,
    )
    step_fsdp = make_sharded_train_step(
        model_def=model_def,
        cfg=cfg,
        tx=tx,
        mesh=mesh_1dev,
        param_sharding=p_sh_fsdp,
        opt_state_sharding=o_sh_fsdp,
        router_bias_sharding=r_sh,
        batch_sharding=b_sh,
        donate=False,
    )

    new_p_ddp, _, _, m_ddp = step_ddp(
        shard_pytree(params, p_sh_ddp),
        shard_pytree(opt_state_ddp, o_sh_ddp),
        shard_pytree(biases_ddp, r_sh),
        input_ids,
        pos_ids,
        is_vision,
        targets,
        loss_mask,
        doc_ids=doc_ids,
    )
    new_p_fsdp, _, _, m_fsdp = step_fsdp(
        shard_pytree(params, p_sh_fsdp),
        shard_pytree(opt_state_fsdp, o_sh_fsdp),
        shard_pytree(biases_fsdp, r_sh),
        input_ids,
        pos_ids,
        is_vision,
        targets,
        loss_mask,
        doc_ids=doc_ids,
    )

    assert abs(float(m_ddp.total_loss) - float(m_fsdp.total_loss)) < 1e-5
    max_param_diff = max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(jax.tree.leaves(new_p_ddp), jax.tree.leaves(new_p_fsdp), strict=True)
    )
    assert max_param_diff < 1e-5, f"DDP vs FSDP param diff too large: {max_param_diff}"


def test_ddp_shard_map_matches_single_device_across_two_devices() -> None:
    code = """
import math
import jax
import jax.numpy as jnp
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec
from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    OptimizerConfig,
    VisionConfig,
    WSDConfig,
)
from lumen.model.lumen import LumenModel
from lumen.train.optimizer import build_optimizer
from lumen.train.precision import init_loss_scale
from lumen.train.sharding import (
    MeshConfig,
    _is_ddp_shard_map_eligible,
    create_device_mesh,
    get_batch_sharding,
    get_opt_state_sharding,
    get_param_sharding,
    make_sharded_apply_updates_step,
    make_sharded_microbatch_grad_step,
    make_sharded_train_step,
    shard_pytree,
)
from lumen.train.step import make_train_step

assert len(jax.devices()) == 2, f"Expected 2 CPU devices, got {len(jax.devices())}"

def make_cfg(compute_dtype: str) -> LumenConfig:
    return LumenConfig(
        name="ddp-shard-map-test",
        arch_mode="hybrid_moe",
        vocab_size=256,
        d_model=64,
        num_layers=4,
        gqa_interval=4,
        tie_embeddings=True,
        max_seq_len=64,
        compute_dtype=compute_dtype,
        vision=VisionConfig(patch_size=16, merge_size=2, max_tokens=64, in_channels=3),
        moe=MoEConfig(
            num_routed_experts=4,
            num_shared_text_experts=1,
            num_shared_vision_experts=1,
            top_k=2,
            d_ff_exp=32,
            d_ff_dense=64,
        ),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8, conv_kernel_size=4),
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        mtp=MTPConfig(num_steps=2, loss_weight=0.3),
        wsd=WSDConfig(warmup_steps=4, stable_steps=20, decay_steps=4, min_lr_ratio=0.1),
        optimizer=OptimizerConfig(use_muon=True),
    )

cfg_f32 = make_cfg("float32")
mesh_ddp = create_device_mesh(MeshConfig(fsdp=0, ep=1, sharding_mode="ddp"))
mesh_ep2 = create_device_mesh(MeshConfig(fsdp=0, ep=2, sharding_mode="fsdp"))
mesh_1dev = create_device_mesh(MeshConfig(fsdp=1, ep=1, sharding_mode="ddp"), devices=jax.devices()[:1])

model = LumenModel(cfg_f32, rngs=nnx.Rngs(19))
model_def, params_init = nnx.split(model)
tx = build_optimizer(cfg_f32, params_init)
opt_state_init = tx.init(params_init)
biases_init = jnp.zeros((model.num_moe_layers, cfg_f32.moe.num_routed_experts), dtype=jnp.float32)

p_sh_ddp = get_param_sharding(params_init, mesh_ddp, sharding_mode="ddp")
p_sh_fsdp = get_param_sharding(params_init, mesh_ddp, sharding_mode="fsdp")
p_sh_ep2 = get_param_sharding(params_init, mesh_ep2, sharding_mode="fsdp")
p_sh_1dev = get_param_sharding(params_init, mesh_1dev, sharding_mode="ddp")

b_sh_ddp = get_batch_sharding(mesh_ddp, batch_size=4)
b_sh_rep = NamedSharding(mesh_ddp, PartitionSpec())
b_sh_1dev = get_batch_sharding(mesh_1dev, batch_size=4)
b_sh_ep2 = get_batch_sharding(mesh_ep2, batch_size=4)

assert _is_ddp_shard_map_eligible(mesh_ddp, p_sh_ddp, b_sh_ddp) is True
assert _is_ddp_shard_map_eligible(mesh_ddp, p_sh_fsdp, b_sh_ddp) is False
assert _is_ddp_shard_map_eligible(mesh_ddp, p_sh_ddp, b_sh_rep) is False
assert _is_ddp_shard_map_eligible(mesh_1dev, p_sh_1dev, b_sh_1dev) is False
assert _is_ddp_shard_map_eligible(mesh_ep2, p_sh_ep2, b_sh_ep2) is False

# Synthetic batch (B=4, T=16)
tokens = jax.random.randint(jax.random.key(77), (4, 16), minval=1, maxval=256, dtype=jnp.int32)
pos_1d = jnp.arange(16, dtype=jnp.int32)[None, :, None]
pos_ids = jnp.broadcast_to(pos_1d, (4, 16, 2))
is_vision = jnp.zeros((4, 16), dtype=jnp.bool_)
loss_mask = jnp.ones((4, 16), dtype=jnp.float32)
doc_ids = jnp.zeros((4, 16), dtype=jnp.int32)

# Reference single-device make_train_step
ref_step = make_train_step(model_def, cfg_f32, tx)
ref_params, _, ref_biases, ref_metrics = ref_step(
    params_init,
    opt_state_init,
    biases_init,
    tokens,
    pos_ids,
    is_vision,
    tokens,
    loss_mask,
    doc_ids=doc_ids,
)

# 1. make_sharded_train_step under 2-device DDP
o_sh_ddp = get_opt_state_sharding(opt_state_init, p_sh_ddp, mesh_ddp)
r_sh_ddp = NamedSharding(mesh_ddp, PartitionSpec())

ddp_step = make_sharded_train_step(
    model_def=model_def,
    cfg=cfg_f32,
    tx=tx,
    mesh=mesh_ddp,
    param_sharding=p_sh_ddp,
    opt_state_sharding=o_sh_ddp,
    router_bias_sharding=r_sh_ddp,
    batch_sharding=b_sh_ddp,
    donate=False,
)

sh_tokens = jax.device_put(tokens, b_sh_ddp)
sh_pos = jax.device_put(pos_ids, b_sh_ddp)
sh_vis = jax.device_put(is_vision, b_sh_ddp)
sh_mask = jax.device_put(loss_mask, b_sh_ddp)
sh_doc = jax.device_put(doc_ids, b_sh_ddp)

ddp_params, _, ddp_biases, ddp_metrics = ddp_step(
    shard_pytree(params_init, p_sh_ddp),
    shard_pytree(opt_state_init, o_sh_ddp),
    shard_pytree(biases_init, r_sh_ddp),
    sh_tokens,
    sh_pos,
    sh_vis,
    sh_tokens,
    sh_mask,
    doc_ids=sh_doc,
)

loss_diff = abs(float(ddp_metrics.total_loss) - float(ref_metrics.total_loss))
assert loss_diff < 1e-5, f"DDP train_step loss diff={loss_diff}"
param_diff = max(
    float(jnp.max(jnp.abs(a - b)))
    for a, b in zip(jax.tree.leaves(ddp_params), jax.tree.leaves(ref_params), strict=True)
)
assert param_diff < 1e-5, f"DDP train_step param diff={param_diff}"
assert ddp_biases is not None and ref_biases is not None
bias_diff = float(jnp.max(jnp.abs(ddp_biases - ref_biases)))
assert bias_diff < 1e-5, f"DDP train_step router_bias diff={bias_diff}"

# 2a. make_sharded_microbatch_grad_step + make_sharded_apply_updates_step (float32 parity)
micro_f32 = make_sharded_microbatch_grad_step(
    model_def=model_def,
    cfg=cfg_f32,
    mesh=mesh_ddp,
    param_sharding=p_sh_ddp,
    router_bias_sharding=r_sh_ddp,
    batch_sharding=b_sh_ddp,
)
apply_f32 = make_sharded_apply_updates_step(
    cfg=cfg_f32,
    tx=tx,
    mesh=mesh_ddp,
    param_sharding=p_sh_ddp,
    opt_state_sharding=o_sh_ddp,
    router_bias_sharding=r_sh_ddp,
)
ls_f32 = jax.device_put(init_loss_scale("float32"), r_sh_ddp)
grads_f32, loss_metrics_f32, loads_f32, has_vis_f32 = micro_f32(
    shard_pytree(params_init, p_sh_ddp),
    shard_pytree(biases_init, r_sh_ddp),
    ls_f32,
    sh_tokens,
    sh_pos,
    sh_vis,
    sh_tokens,
    sh_mask,
    doc_ids=sh_doc,
)
mb_params, _, mb_biases, _, mb_gnorm, mb_finite = apply_f32(
    shard_pytree(params_init, p_sh_ddp),
    shard_pytree(opt_state_init, o_sh_ddp),
    shard_pytree(biases_init, r_sh_ddp),
    grads_f32,
    loads_f32,
    has_vis_f32,
    ls_f32,
)
assert bool(mb_finite) is True
assert math.isfinite(float(mb_gnorm))
mb_loss_diff = abs(float(loss_metrics_f32["total_loss"]) - float(ref_metrics.total_loss))
assert mb_loss_diff < 1e-5, f"DDP microbatch loss diff={mb_loss_diff}"
mb_param_diff = max(
    float(jnp.max(jnp.abs(a - b)))
    for a, b in zip(jax.tree.leaves(mb_params), jax.tree.leaves(ref_params), strict=True)
)
assert mb_param_diff < 1e-5, f"DDP microbatch param diff={mb_param_diff}"
assert mb_biases is not None
mb_bias_diff = float(jnp.max(jnp.abs(mb_biases - ref_biases)))
assert mb_bias_diff < 1e-5, f"DDP microbatch router_bias diff={mb_bias_diff}"

# 2b. make_sharded_microbatch_grad_step + make_sharded_apply_updates_step (float16)
cfg_f16 = make_cfg("float16")
model_f16 = LumenModel(cfg_f16, rngs=nnx.Rngs(19))
model_def_f16, params_f16_init = nnx.split(model_f16)
tx_f16 = build_optimizer(cfg_f16, params_f16_init)
opt_state_f16_init = tx_f16.init(params_f16_init)

micro_f16 = make_sharded_microbatch_grad_step(
    model_def=model_def_f16,
    cfg=cfg_f16,
    mesh=mesh_ddp,
    param_sharding=p_sh_ddp,
    router_bias_sharding=r_sh_ddp,
    batch_sharding=b_sh_ddp,
)
apply_f16 = make_sharded_apply_updates_step(
    cfg=cfg_f16,
    tx=tx_f16,
    mesh=mesh_ddp,
    param_sharding=p_sh_ddp,
    opt_state_sharding=o_sh_ddp,
    router_bias_sharding=r_sh_ddp,
)
ls_f16 = jax.device_put(init_loss_scale("float16", initial_scale=1024.0), r_sh_ddp)
grads_f16, loss_metrics_f16, loads_f16, has_vis_f16 = micro_f16(
    shard_pytree(params_f16_init, p_sh_ddp),
    shard_pytree(biases_init, r_sh_ddp),
    ls_f16,
    sh_tokens,
    sh_pos,
    sh_vis,
    sh_tokens,
    sh_mask,
    doc_ids=sh_doc,
)
new_p_f16, _, new_b_f16, new_ls_f16, gnorm_f16, finite_f16 = apply_f16(
    shard_pytree(params_f16_init, p_sh_ddp),
    shard_pytree(opt_state_f16_init, o_sh_ddp),
    shard_pytree(biases_init, r_sh_ddp),
    grads_f16,
    loads_f16,
    has_vis_f16,
    ls_f16,
)
assert bool(finite_f16) is True
assert math.isfinite(float(loss_metrics_f16["total_loss"]))
assert math.isfinite(float(gnorm_f16))
assert float(new_ls_f16.scale) >= 1.0
assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(new_p_f16))
assert new_b_f16 is not None and bool(jnp.all(jnp.isfinite(new_b_f16)))

print("DDP_SHARD_MAP_OK", float(ddp_metrics.total_loss), float(loss_metrics_f16["total_loss"]))
"""
    env = dict(os.environ)
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"2-device DDP shard_map test failed:\n{proc.stdout}\n{proc.stderr}"
    assert "DDP_SHARD_MAP_OK" in proc.stdout


def test_tpu_smoke_check_ep2_two_devices(tmp_path: Path) -> None:
    script = _REPO_ROOT / "scripts" / "tpu_smoke_check.py"
    out_json = tmp_path / "smoke_ep2.json"
    env = dict(os.environ)
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--backend",
            "portable",
            "--dtype",
            "float16",
            "--remat",
            "--seq-len",
            "128",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"2-device EP=2 smoke failed:\n{proc.stdout}\n{proc.stderr}"
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["all_passed"] is True
    assert payload["num_devices"] == 2


def test_tpu_v5e8_notebook_valid_json_and_python_ast() -> None:
    nb_path = _REPO_ROOT / "notebooks" / "00_lumen_tpu_v5e8_smoke_and_setup.ipynb"
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) >= 1
    for idx, cell in enumerate(code_cells):
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
        ast.parse(source, filename=f"{nb_path.name}#code_cell_{idx}")

    cell3_src = "".join(cells[2]["source"])
    assert 'str(REPO_DIR / "src")' in cell3_src
    assert "sys.path.insert(0," in cell3_src
