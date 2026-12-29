"""Tests for FLOP accounting, deterministic val_bpb eval loop, init_from_checkpoint, and Stage 2 CLI."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
import yaml
from flax import nnx

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    VisionConfig,
    WSDConfig,
    count_parameters,
)
from lumen.data import (
    DatasetManifest,
    DeterministicTextLoader,
    MultimodalExample,
    save_manifest,
    write_multimodal_shard,
    write_text_shard,
)
from lumen.model.lumen import LumenModel
from lumen.storage.local import LocalStorage
from lumen.tokenizer import train_bpe_tokenizer
from lumen.train.checkpoint import CheckpointConfig, CheckpointPayload, LumenCheckpointer
from lumen.train.logging import JSONLMetricsLogger
from lumen.train.optimizer import build_optimizer
from lumen.train.runner import RunConfig, TrainingRunner
from lumen.train.sharding import MeshConfig


def _tiny_cfg(
    *,
    arch_mode: str = "hybrid_moe",
    wsd: WSDConfig | None = None,
    vocab_size: int = 256,
) -> LumenConfig:
    return LumenConfig(
        arch_mode="gqa_moe" if arch_mode == "gqa_moe" else ("dense" if arch_mode == "dense" else "hybrid_moe"),
        vocab_size=vocab_size,
        d_model=64,
        num_layers=4,
        tie_embeddings=True,
        vision=VisionConfig(patch_size=16, merge_size=2, max_tokens=16, in_channels=3),
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
        moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
        mtp=MTPConfig(num_steps=2, loss_weight=0.3),
        wsd=wsd
        if wsd is not None
        else WSDConfig(warmup_steps=2, stable_steps=10, decay_steps=4, min_lr_ratio=0.1),
    )


def _make_text_manifests(
    tmp_path: Path,
) -> tuple[DatasetManifest, DatasetManifest, LocalStorage]:
    data_root = tmp_path / "remote_store"
    rng = np.random.default_rng(1234)
    train_docs = [rng.integers(4, 250, size=24, dtype=np.int32).tolist() for _ in range(8)]
    val_docs = [rng.integers(4, 250, size=20, dtype=np.int32).tolist() for _ in range(6)]
    train_spec = write_text_shard(train_docs, data_root, "train_000", "apache-2.0")
    val_spec = write_text_shard(val_docs, data_root, "val_000", "mit")
    train_manifest = DatasetManifest(
        dataset_name="tiny-train",
        stage=1,
        vocab_size=256,
        shards=(train_spec,),
    )
    val_manifest = DatasetManifest(
        dataset_name="tiny-val",
        stage=1,
        vocab_size=256,
        shards=(val_spec,),
    )
    return train_manifest, val_manifest, LocalStorage(data_root)


def _load_kaggle_train_module() -> Any:
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "kaggle_train.py"
    spec = importlib.util.spec_from_file_location("kaggle_train", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").strip().splitlines()
        if line.strip()
    ]


def test_estimate_flops_hybrid_vs_gqa_and_validation() -> None:
    from lumen.analysis import FlopBreakdown, estimate_flops_per_token, estimate_step_flops

    hybrid_cfg = _tiny_cfg(arch_mode="hybrid_moe")
    gqa_cfg = _tiny_cfg(arch_mode="gqa_moe")

    seq_len = 16_384
    h_flops = estimate_flops_per_token(hybrid_cfg, seq_len)
    g_flops = estimate_flops_per_token(gqa_cfg, seq_len)

    assert isinstance(h_flops, FlopBreakdown)
    assert isinstance(g_flops, FlopBreakdown)

    # Check exact analytical breakdown for hybrid (3 DeltaNet + 1 GQA for 4 layers, 1 MTP block)
    h_report = count_parameters(hybrid_cfg)
    assert math.isclose(h_flops.params_flops_per_token, 6.0 * h_report.active_non_emb)
    assert math.isclose(h_flops.attention_flops_per_token, 6.0 * 1 * hybrid_cfg.d_model * seq_len)
    assert math.isclose(
        h_flops.deltanet_flops_per_token,
        6.0 * 3 * hybrid_cfg.d_model * hybrid_cfg.deltanet.chunk_size,
    )
    assert math.isclose(
        h_flops.mtp_flops_per_token,
        6.0 * h_report.mtp + 6.0 * 1 * hybrid_cfg.d_model * seq_len,
    )
    assert math.isclose(
        h_flops.total_flops_per_token,
        h_flops.params_flops_per_token
        + h_flops.attention_flops_per_token
        + h_flops.deltanet_flops_per_token
        + h_flops.mtp_flops_per_token,
    )

    # Pure GQA has 4 GQA layers and 0 DeltaNet layers -> attention FLOPs 4x higher
    assert g_flops.deltanet_flops_per_token == 0.0
    assert math.isclose(g_flops.attention_flops_per_token, 4.0 * h_flops.attention_flops_per_token)
    assert g_flops.total_flops_per_token > 1.8 * h_flops.total_flops_per_token

    step_flops = estimate_step_flops(hybrid_cfg, batch_size=2, seq_len=16)
    expected_step_flops = estimate_flops_per_token(hybrid_cfg, 16).total_flops_per_token * 32
    assert math.isclose(step_flops, expected_step_flops)

    with pytest.raises(ValueError):
        estimate_flops_per_token(hybrid_cfg, 0)
    with pytest.raises(ValueError):
        estimate_flops_per_token(hybrid_cfg, -4)
    with pytest.raises(ValueError):
        estimate_step_flops(hybrid_cfg, 0, 16)
    with pytest.raises(ValueError):
        estimate_step_flops(hybrid_cfg, 2, 0)


def test_runner_deterministic_val_bpb_and_telemetry(tmp_path: Path) -> None:
    from lumen.analysis import estimate_step_flops
    from lumen.train.schedule import build_wsd_schedule

    cfg = _tiny_cfg()
    train_manifest, val_manifest, storage = _make_text_manifests(tmp_path)
    step_flops = estimate_step_flops(cfg, batch_size=2, seq_len=16)
    wsd_sched = build_wsd_schedule(cfg.wsd, 1.0)

    def _run_once(name: str) -> list[dict[str, Any]]:
        work_dir = tmp_path / name
        run_cfg = RunConfig(
            max_steps=4,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=42,
            log_every=10,  # Forces eval_every to emit records even on non-log_every steps
            checkpoint_every=100,
            max_wall_time_s=40_500.0,
            resume=False,
            work_dir=work_dir,
            eval_every=2,
            eval_steps=2,
        )
        train_loader = DeterministicTextLoader(
            manifest=train_manifest,
            storage=storage,
            cache_dir=work_dir / "train_cache",
            batch_size=2,
            seq_len=16,
        )
        eval_loader = DeterministicTextLoader(
            manifest=val_manifest,
            storage=storage,
            cache_dir=work_dir / "val_cache",
            batch_size=2,
            seq_len=16,
        )
        runner = TrainingRunner(
            cfg=cfg,
            run_cfg=run_cfg,
            mesh_cfg=MeshConfig(fsdp=1, ep=1),
            ckpt_cfg=CheckpointConfig(
                local_dir=work_dir / "ckpts",
                remote_prefix=f"{name}_ckpts",
                keep_last=1,
                async_remote_upload=False,
            ),
            storage=storage,
            loader=train_loader,
            logger=JSONLMetricsLogger(path=work_dir / "metrics.jsonl"),
            eval_loader=eval_loader,
        )
        res = runner.run()
        assert res.final_step == 4
        return _read_jsonl(work_dir / "metrics.jsonl")

    recs1 = _run_once("run_a")
    recs2 = _run_once("run_b")

    assert [r["step"] for r in recs1] == [2, 4]
    assert [r["step"] for r in recs2] == [2, 4]

    for r1, r2 in zip(recs1, recs2, strict=True):
        step = int(r1["step"])
        assert math.isclose(r1["val_loss"], r2["val_loss"], abs_tol=1e-6)
        assert math.isclose(r1["val_bpb"], r2["val_bpb"], abs_tol=1e-6)
        assert r1["val_loss"] > 0.0
        assert r1["val_bpb"] > 0.0
        assert math.isclose(r1["cumulative_flops"], float(step * step_flops), rel_tol=1e-9)
        assert math.isclose(r1["cumulative_flops"], r2["cumulative_flops"], abs_tol=1e-6)
        expected_scale = float(np.asarray(wsd_sched(step)))
        assert math.isclose(r1["lr_scale"], expected_scale, abs_tol=1e-6)
        assert math.isclose(r1["lr_scale"], r2["lr_scale"], abs_tol=1e-6)
        assert r1["elapsed_s"] >= 0.0
        assert r2["elapsed_s"] >= 0.0

    # Validation check on RunConfig
    with pytest.raises(ValueError):
        RunConfig(max_steps=1, batch_size=1, seq_len=8, eval_every=-1)
    with pytest.raises(ValueError):
        RunConfig(max_steps=1, batch_size=1, seq_len=8, eval_steps=0)


def test_init_from_checkpoint_restores_weights_and_resets_state(tmp_path: Path) -> None:
    src_cfg = _tiny_cfg(
        wsd=WSDConfig(warmup_steps=2, stable_steps=10, decay_steps=4, min_lr_ratio=0.1)
    )
    dst_cfg = _tiny_cfg(
        wsd=WSDConfig(warmup_steps=0, stable_steps=0, decay_steps=4, min_lr_ratio=0.05)
    )
    train_manifest, val_manifest, storage = _make_text_manifests(tmp_path)

    # Create a distinctive source checkpoint at step 7 with non-zero router biases
    src_model = LumenModel(src_cfg, rngs=nnx.Rngs(11))
    _, src_params = nnx.split(src_model)
    src_tx = build_optimizer(src_cfg, src_params)
    src_opt_state = src_tx.init(src_params)
    src_biases = jax.numpy.full(
        (src_model.num_moe_layers, src_cfg.moe.num_routed_experts),
        0.25,
        dtype=jax.numpy.float32,
    )
    init_dir = tmp_path / "stage1_ckpts"
    ckpt = LumenCheckpointer(
        src_cfg,
        CheckpointConfig(local_dir=init_dir, remote_prefix="checkpoints", keep_last=2),
        storage=None,
    )
    from lumen.data.loader import DataCursor

    ckpt.save(
        CheckpointPayload(
            params=src_params,
            opt_state=src_opt_state,
            router_biases=src_biases,
            rng_key=jax.random.key(11),
            step=7,
            tokens_seen=999,
            stage=1,
            cursor=DataCursor(shard_idx=0, doc_idx=3, token_offset=5),
            metrics={"total_loss": 3.5},
        )
    )
    ckpt.close()

    # Run Stage 2 with different seed and modified WSDConfig, initialized from init_dir
    work_dir = tmp_path / "stage2_work"
    train_loader = DeterministicTextLoader(
        manifest=train_manifest,
        storage=storage,
        cache_dir=work_dir / "train_cache",
        batch_size=2,
        seq_len=16,
    )
    eval_loader = DeterministicTextLoader(
        manifest=val_manifest,
        storage=storage,
        cache_dir=work_dir / "val_cache",
        batch_size=2,
        seq_len=16,
    )
    runner = TrainingRunner(
        cfg=dst_cfg,
        run_cfg=RunConfig(
            max_steps=1,
            batch_size=2,
            seq_len=16,
            stage=2,
            seed=999,  # Different seed than checkpoint
            log_every=1,
            checkpoint_every=100,
            resume=True,  # No checkpoint exists in work_dir/ckpts yet
            work_dir=work_dir,
            eval_every=1,
            eval_steps=1,
            init_from_checkpoint=init_dir,
            init_from_step=7,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=work_dir / "ckpts",
            remote_prefix="stage2_ckpts",
            keep_last=1,
            async_remote_upload=False,
        ),
        storage=storage,
        loader=train_loader,
        logger=JSONLMetricsLogger(path=work_dir / "metrics.jsonl"),
        eval_loader=eval_loader,
    )
    res = runner.run()
    # Fresh step=0 + 1 step = final_step 1, fresh tokens_seen = 1 * 2 * 16 = 32
    assert res.final_step == 1
    assert res.tokens_seen == 32
    assert res.last_checkpoint_step == 1

    # Compare against a cold run from the same seed=999 without init_from_checkpoint
    cold_dir = tmp_path / "cold_work"
    cold_runner = TrainingRunner(
        cfg=dst_cfg,
        run_cfg=RunConfig(
            max_steps=1,
            batch_size=2,
            seq_len=16,
            stage=2,
            seed=999,
            log_every=1,
            checkpoint_every=100,
            resume=False,
            work_dir=cold_dir,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=cold_dir / "ckpts",
            remote_prefix="cold_ckpts",
            keep_last=1,
            async_remote_upload=False,
        ),
        storage=storage,
        loader=DeterministicTextLoader(
            manifest=train_manifest,
            storage=storage,
            cache_dir=cold_dir / "train_cache",
            batch_size=2,
            seq_len=16,
        ),
        logger=JSONLMetricsLogger(path=cold_dir / "metrics.jsonl"),
    )
    cold_res = cold_runner.run()
    assert not math.isclose(res.final_loss, cold_res.final_loss, abs_tol=1e-4)

    # Verify restored checkpoint started from cursor (0, 0), not (0, 3, 5)
    after_ckpt = LumenCheckpointer(
        dst_cfg,
        CheckpointConfig(local_dir=work_dir / "ckpts", remote_prefix="stage2_ckpts"),
        storage=None,
    )
    fresh_loader = DeterministicTextLoader(
        manifest=train_manifest,
        storage=storage,
        cache_dir=tmp_path / "cursor_ref",
        batch_size=2,
        seq_len=16,
    )
    fresh_loader.next_batch()
    expected_cursor = fresh_loader.get_cursor()
    restored_after = after_ckpt.restore(
        template_params=src_params,
        template_opt_state=src_opt_state,
        template_router_biases=src_biases,
        step=1,
        allow_config_mismatch=True,
    )
    after_ckpt.close()
    assert restored_after.cursor == expected_cursor

    # Verify lr_scale came from dst_cfg WSDConfig (decay step 1 of 4, not src_cfg warmup)
    recs = _read_jsonl(work_dir / "metrics.jsonl")
    assert len(recs) == 1
    expected_lr_scale = 0.05 + (1.0 - 0.05) * 0.5 * (1.0 + math.cos(math.pi * (1.0 / 4.0)))
    assert math.isclose(recs[0]["lr_scale"], expected_lr_scale, abs_tol=1e-6)


def test_resume_takes_strict_priority_over_init_from_checkpoint(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    train_manifest, _, storage = _make_text_manifests(tmp_path)

    # Create an active checkpoint at step 2 in work_dir/ckpts
    work_dir = tmp_path / "active_work"
    ckpt_dir = work_dir / "ckpts"
    part1 = TrainingRunner(
        cfg=cfg,
        run_cfg=RunConfig(
            max_steps=2,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=7,
            log_every=1,
            checkpoint_every=100,
            resume=False,
            work_dir=work_dir,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=ckpt_dir,
            remote_prefix="prio_ckpts",
            keep_last=2,
            async_remote_upload=False,
        ),
        storage=storage,
        loader=DeterministicTextLoader(
            manifest=train_manifest,
            storage=storage,
            cache_dir=work_dir / "cache",
            batch_size=2,
            seq_len=16,
        ),
        logger=JSONLMetricsLogger(path=work_dir / "metrics.jsonl"),
    )
    res1 = part1.run()
    assert res1.final_step == 2

    # Point init_from_checkpoint to a non-existent directory; resume=True must ignore it
    bogus_init = tmp_path / "does_not_exist_init"
    part2 = TrainingRunner(
        cfg=cfg,
        run_cfg=RunConfig(
            max_steps=4,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=999,
            log_every=1,
            checkpoint_every=100,
            resume=True,
            work_dir=work_dir,
            init_from_checkpoint=bogus_init,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=ckpt_dir,
            remote_prefix="prio_ckpts",
            keep_last=2,
            async_remote_upload=False,
        ),
        storage=storage,
        loader=DeterministicTextLoader(
            manifest=train_manifest,
            storage=storage,
            cache_dir=work_dir / "cache",
            batch_size=2,
            seq_len=16,
        ),
        logger=JSONLMetricsLogger(path=work_dir / "metrics.jsonl"),
    )
    res2 = part2.run()
    assert res2.final_step == 4
    assert res2.tokens_seen == 4 * 2 * 16


def test_kaggle_train_stage2_multimodal_and_requires_tokenizer(tmp_path: Path) -> None:
    kaggle_train = _load_kaggle_train_module()

    # Train a tiny tokenizer (>= 266 vocab)
    tok_path = tmp_path / "tok.json"
    tok = train_bpe_tokenizer(
        ["hello world", "describe the image cleanly"],
        vocab_size=384,
        save_path=tok_path,
        backend="rust",
    )
    img_start_id = tok.special_token_id("<|img_start|>")

    # Write tiny multimodal train & val shards with canvas_hw=(32,32), patch=8, merge=2 -> 2x2 grid
    data_root = tmp_path / "mm_store"
    rng = np.random.default_rng(77)

    def _examples(n: int) -> list[MultimodalExample]:
        out: list[MultimodalExample] = []
        for _ in range(n):
            text_toks = tok.encode("hello world")
            toks = np.asarray([*text_toks, img_start_id, *text_toks], dtype=np.int32)
            img = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            out.append(MultimodalExample(token_ids=toks, images=[img], num_utf8_bytes=22))
        return out

    train_spec = write_multimodal_shard(_examples(6), data_root, "mm_train_000", "mit")
    val_spec = write_multimodal_shard(_examples(4), data_root, "mm_val_000", "apache-2.0")

    train_manifest_path = tmp_path / "mm_train.json"
    val_manifest_path = tmp_path / "mm_val.json"
    save_manifest(
        DatasetManifest(
            dataset_name="mm-train",
            stage=2,
            vocab_size=384,
            shards=(train_spec,),
        ),
        train_manifest_path,
    )
    save_manifest(
        DatasetManifest(
            dataset_name="mm-val",
            stage=2,
            vocab_size=384,
            shards=(val_spec,),
        ),
        val_manifest_path,
    )

    model_cfg_path = tmp_path / "model.yaml"
    model_cfg_path.write_text(
        yaml.safe_dump(
            {
                "arch_mode": "hybrid_moe",
                "vocab_size": 384,
                "d_model": 64,
                "num_layers": 4,
                "tie_embeddings": True,
                "vision": {"patch_size": 16, "merge_size": 2, "max_tokens": 16, "in_channels": 3},
                "attention": {"num_heads": 4, "num_kv_heads": 2},
                "deltanet": {"num_heads": 4, "chunk_size": 8},
                "moe": {
                    "num_routed_experts": 4,
                    "top_k": 2,
                    "d_ff_exp": 32,
                    "d_ff_dense": 128,
                },
                "wsd": {
                    "warmup_steps": 1,
                    "stable_steps": 5,
                    "decay_steps": 2,
                    "min_lr_ratio": 0.1,
                },
            }
        ),
        encoding="utf-8",
    )

    storage_cfg_path = tmp_path / "storage.yaml"
    storage_cfg_path.write_text(
        yaml.safe_dump({"backend": "local", "root": str(data_root)}),
        encoding="utf-8",
    )

    # Missing --tokenizer on --stage 2 must fail cleanly
    with pytest.raises(ValueError, match="tokenizer"):
        kaggle_train.main(
            [
                "--config",
                str(model_cfg_path),
                "--manifest",
                str(train_manifest_path),
                "--storage-config",
                str(storage_cfg_path),
                "--work-dir",
                str(tmp_path / "bad_work"),
                "--stage",
                "2",
                "--max-steps",
                "1",
                "--batch-size",
                "2",
                "--seq-len",
                "16",
                "--canvas-hw",
                "64,64",
            ]
        )

    work_dir = tmp_path / "mm_work"
    rc = kaggle_train.main(
        [
            "--config",
            str(model_cfg_path),
            "--manifest",
            str(train_manifest_path),
            "--val-manifest",
            str(val_manifest_path),
            "--storage-config",
            str(storage_cfg_path),
            "--work-dir",
            str(work_dir),
            "--stage",
            "2",
            "--tokenizer",
            str(tok_path),
            "--max-steps",
            "2",
            "--eval-every",
            "1",
            "--eval-steps",
            "1",
            "--max-images-per-seq",
            "1",
            "--canvas-hw",
            "64,64",
            "--batch-size",
            "2",
            "--seq-len",
            "16",
            "--no-resume",
        ]
    )
    assert rc == 0
    recs = _read_jsonl(work_dir / "metrics.jsonl")
    assert [r["step"] for r in recs] == [1, 2]
    for r in recs:
        assert "val_loss" in r and r["val_loss"] > 0.0
        assert "val_bpb" in r and r["val_bpb"] > 0.0
        assert "cumulative_flops" in r and r["cumulative_flops"] > 0.0
        assert "lr_scale" in r
        assert "elapsed_s" in r and r["elapsed_s"] >= 0.0
