"""Tests for GPU T4 x2 mixed precision (FP16/BF16), remat, grad accumulation, smoke & notebook."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec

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
from lumen.model.lumen import LumenModel, compute_lumen_loss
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
