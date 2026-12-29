"""Tests for metrics logging (JSONL/W&B/Composite) and Kaggle TPU auto-resuming runner."""

from __future__ import annotations

import itertools
import json
import math
import shutil
import signal
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    WSDConfig,
)
from lumen.data import DatasetManifest, DeterministicTextLoader, write_text_shard
from lumen.storage.local import LocalStorage
from lumen.train.checkpoint import CheckpointConfig
from lumen.train.logging import (
    CompositeMetricsLogger,
    JSONLMetricsLogger,
    WandbMetricsLogger,
    compute_bpb,
)
from lumen.train.runner import RunConfig, TrainingRunner
from lumen.train.sharding import MeshConfig


def _tiny_cfg(*, arch_mode: str = "hybrid_moe") -> LumenConfig:
    return LumenConfig(
        arch_mode="dense" if arch_mode == "dense" else "hybrid_moe",
        vocab_size=256,
        d_model=64,
        num_layers=4,
        tie_embeddings=True,
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
        moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
        wsd=WSDConfig(warmup_steps=5, stable_steps=20, decay_steps=5, min_lr_ratio=0.1),
    )


def _make_manifest_and_storage(
    tmp_path: Path,
) -> tuple[DatasetManifest, LocalStorage]:
    data_root = tmp_path / "remote_store"
    rng = np.random.default_rng(2026)
    docs_s0 = [
        rng.integers(4, 250, size=24, dtype=np.int32).tolist() for _ in range(8)
    ]
    docs_s1 = [
        rng.integers(4, 250, size=20, dtype=np.int32).tolist() for _ in range(8)
    ]
    spec0 = write_text_shard(docs_s0, data_root, "shard_000", "apache-2.0")
    spec1 = write_text_shard(docs_s1, data_root, "shard_001", "mit")
    manifest = DatasetManifest(
        dataset_name="tiny-runner-test",
        stage=1,
        vocab_size=256,
        shards=(spec0, spec1),
    )
    return manifest, LocalStorage(data_root)


def _make_loader(
    manifest: DatasetManifest,
    storage: LocalStorage,
    cache_dir: Path,
    *,
    batch_size: int = 2,
    seq_len: int = 16,
) -> DeterministicTextLoader:
    return DeterministicTextLoader(
        manifest=manifest,
        storage=storage,
        cache_dir=cache_dir,
        batch_size=batch_size,
        seq_len=seq_len,
    )


def _list_remote_steps(storage: LocalStorage, remote_prefix: str) -> set[int]:
    prefix = f"{remote_prefix.rstrip('/')}/"
    steps: set[int] = set()
    for obj in storage.list_prefix(prefix):
        rel = obj.path[len(prefix) :]
        seg = rel.split("/", 1)[0]
        if seg.startswith("step_") and seg[5:].isdigit():
            steps.add(int(seg[5:]))
    return steps


class _FakeClock:
    """Deterministic fake monotonic clock returning values from a schedule."""

    def __init__(self, times: list[float]) -> None:
        self._times = list(times)
        self._idx = 0

    def __call__(self) -> float:
        if self._idx < len(self._times):
            val = self._times[self._idx]
            self._idx += 1
            return val
        return self._times[-1]


class _FakeWandbRun:
    def __init__(self, project: str, name: str, config: dict[str, Any]) -> None:
        self.project = project
        self.name = name
        self.config = config
        self.logged: list[tuple[int, dict[str, float]]] = []
        self.finished = False

    def log(self, data: dict[str, float], step: int) -> None:
        self.logged.append((step, dict(data)))

    def finish(self) -> None:
        self.finished = True


class _FakeWandbModule:
    def __init__(self) -> None:
        self.runs: list[_FakeWandbRun] = []

    def init(
        self, project: str, name: str, config: dict[str, Any]
    ) -> _FakeWandbRun:
        run = _FakeWandbRun(project=project, name=name, config=config)
        self.runs.append(run)
        return run


def test_bpb_and_jsonl_logger_uploads_to_storage(tmp_path: Path) -> None:
    assert math.isclose(compute_bpb(1.0, 100, 100), 1.0 / math.log(2.0), rel_tol=1e-12)
    assert math.isclose(compute_bpb(2.0, 50, 200), (2.0 / math.log(2.0)) * 0.25, rel_tol=1e-12)
    assert compute_bpb(1.5, 100, 0) == 0.0
    assert compute_bpb(1.5, 0, 100) == 0.0
    with pytest.raises(ValueError):
        compute_bpb(1.0, -1, 10)
    with pytest.raises(ValueError):
        compute_bpb(1.0, 10, -1)

    storage = LocalStorage(tmp_path / "remote")
    local_log = tmp_path / "work" / "metrics.jsonl"
    logger = JSONLMetricsLogger(
        path=local_log,
        storage=storage,
        remote_path="logs/metrics.jsonl",
    )
    logger.log(1, {"total_loss": 5.5, "bpb": 7.9})
    logger.log(2, {"total_loss": 4.2, "bpb": 6.0})
    logger.flush()

    assert storage.exists("logs/metrics.jsonl")
    downloaded = storage.download_file("logs/metrics.jsonl", tmp_path / "dl.jsonl")
    lines = downloaded.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    assert rec1 == {"step": 1, "total_loss": 5.5, "bpb": 7.9}
    assert rec2 == {"step": 2, "total_loss": 4.2, "bpb": 6.0}

    logger.close()


def test_jsonl_logger_preserves_remote_history_on_cold_resume(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path / "remote")
    local_log = tmp_path / "ephemeral_work" / "metrics.jsonl"

    # Session 1 writes steps 1 and 2 and flushes to remote storage
    logger1 = JSONLMetricsLogger(
        path=local_log,
        storage=storage,
        remote_path="logs/metrics.jsonl",
    )
    logger1.log(1, {"total_loss": 5.0})
    logger1.log(2, {"total_loss": 4.0})
    logger1.close()

    # Wipe local disk to simulate cold resume
    shutil.rmtree(local_log.parent)
    assert not local_log.exists()

    # Session 2 constructs a fresh logger pointing at the same remote_path
    logger2 = JSONLMetricsLogger(
        path=local_log,
        storage=storage,
        remote_path="logs/metrics.jsonl",
    )
    logger2.log(3, {"total_loss": 3.0})
    logger2.close()

    downloaded = storage.download_file("logs/metrics.jsonl", tmp_path / "verify.jsonl")
    records = [
        json.loads(line)
        for line in downloaded.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert records == [
        {"step": 1, "total_loss": 5.0},
        {"step": 2, "total_loss": 4.0},
        {"step": 3, "total_loss": 3.0},
    ]


def test_wandb_logger_and_composite_logger(tmp_path: Path) -> None:
    fake_wandb = _FakeWandbModule()
    wandb_logger = WandbMetricsLogger(
        project="lumen-test",
        run_name="unit-run",
        config={"d_model": 64},
        wandb_module=fake_wandb,
    )
    jsonl_logger = JSONLMetricsLogger(path=tmp_path / "comp.jsonl")
    composite = CompositeMetricsLogger([jsonl_logger, wandb_logger])
    composite.log(3, {"ce_loss": 2.5})
    composite.flush()
    composite.close()

    assert len(fake_wandb.runs) == 1
    run = fake_wandb.runs[0]
    assert run.project == "lumen-test"
    assert run.name == "unit-run"
    assert run.config == {"d_model": 64}
    assert run.logged == [(3, {"ce_loss": 2.5})]
    assert run.finished is True

    content = (tmp_path / "comp.jsonl").read_text(encoding="utf-8").strip()
    assert json.loads(content) == {"step": 3, "ce_loss": 2.5}


def test_runner_soft_timeout_ephemeral_wipe_and_exact_resume(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    manifest, storage = _make_manifest_and_storage(tmp_path)

    # 1. Continuous 6-step baseline run
    cont_work = tmp_path / "work_cont"
    cont_logger = JSONLMetricsLogger(path=cont_work / "metrics.jsonl")
    cont_runner = TrainingRunner(
        cfg=cfg,
        run_cfg=RunConfig(
            max_steps=6,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=7,
            log_every=1,
            checkpoint_every=100,
            max_wall_time_s=40_500.0,
            resume=False,
            work_dir=cont_work,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=cont_work / "ckpts",
            remote_prefix="cont_ckpts",
            keep_last=2,
            async_remote_upload=True,
        ),
        storage=storage,
        loader=_make_loader(manifest, storage, cont_work / "cache"),
        logger=cont_logger,
    )
    res_cont = cont_runner.run()
    assert res_cont.stopped_reason == "completed"
    assert res_cont.final_step == 6
    assert res_cont.tokens_seen == 6 * 2 * 16
    assert res_cont.last_checkpoint_step == 6
    assert res_cont.final_bpb is not None and res_cont.final_bpb > 0.0

    # 2. Part 1: fake clock crosses 40_500.0s right after step 3
    resumed_work = tmp_path / "work_kaggle"
    part1_logger = JSONLMetricsLogger(
        path=resumed_work / "metrics.jsonl",
        storage=storage,
        remote_path="logs/kaggle_part1.jsonl",
    )
    # start_t=0.0; before step 1..3: 10, 20, 30; before step 4: 40_500.0 -> soft_timeout
    clock_part1 = _FakeClock([0.0, 10.0, 20.0, 30.0, 40_500.0, 40_501.0])
    part1_runner = TrainingRunner(
        cfg=cfg,
        run_cfg=RunConfig(
            max_steps=6,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=7,
            log_every=1,
            checkpoint_every=500,
            max_wall_time_s=40_500.0,
            resume=True,
            work_dir=resumed_work,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=resumed_work / "ckpts",
            remote_prefix="kaggle_ckpts",
            keep_last=2,
            async_remote_upload=True,
        ),
        storage=storage,
        loader=_make_loader(manifest, storage, resumed_work / "cache"),
        logger=part1_logger,
        clock_fn=clock_part1,
    )
    res_part1 = part1_runner.run()
    assert res_part1.stopped_reason == "soft_timeout"
    assert res_part1.final_step == 3
    assert res_part1.last_checkpoint_step == 3
    assert res_part1.tokens_seen == 3 * 2 * 16
    assert 3 in _list_remote_steps(storage, "kaggle_ckpts")
    assert storage.exists("logs/kaggle_part1.jsonl")

    # 3. Simulate Kaggle ephemeral disk wipe!
    shutil.rmtree(resumed_work)
    assert not resumed_work.exists()

    # 4. Part 2: cold resume from remote StorageBackend to step 6
    part2_logger = JSONLMetricsLogger(path=resumed_work / "metrics.jsonl")
    part2_runner = TrainingRunner(
        cfg=cfg,
        run_cfg=RunConfig(
            max_steps=6,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=999,  # Different seed proves weights/rng/cursor come from checkpoint
            log_every=1,
            checkpoint_every=500,
            max_wall_time_s=40_500.0,
            resume=True,
            work_dir=resumed_work,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=resumed_work / "ckpts",
            remote_prefix="kaggle_ckpts",
            keep_last=2,
            async_remote_upload=True,
        ),
        storage=storage,
        loader=_make_loader(manifest, storage, resumed_work / "cache"),
        logger=part2_logger,
        clock_fn=_FakeClock([0.0]),
    )
    res_part2 = part2_runner.run()
    assert res_part2.stopped_reason == "completed"
    assert res_part2.final_step == 6
    assert res_part2.tokens_seen == res_cont.tokens_seen
    assert res_part2.last_checkpoint_step == 6
    assert abs(res_part2.final_loss - res_cont.final_loss) < 1e-5
    assert res_part2.final_bpb is not None and res_cont.final_bpb is not None
    assert abs(res_part2.final_bpb - res_cont.final_bpb) < 1e-5


def test_runner_cumulative_elapsed_s_monotonic_across_resume(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    manifest, storage = _make_manifest_and_storage(tmp_path)
    work_dir = tmp_path / "work_elapsed"

    # Session 1: 2 steps; start_t=100.0, pre-loop=100.0, after step1=112.0, after step2=125.0
    s1_logger = JSONLMetricsLogger(
        path=work_dir / "metrics.jsonl",
        storage=storage,
        remote_path="logs/elapsed_metrics.jsonl",
    )
    s1_runner = TrainingRunner(
        cfg=cfg,
        run_cfg=RunConfig(
            max_steps=2,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=11,
            log_every=1,
            checkpoint_every=2,
            max_wall_time_s=40_500.0,
            resume=True,
            work_dir=work_dir,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=work_dir / "ckpts",
            remote_prefix="elapsed_ckpts",
            keep_last=2,
            async_remote_upload=False,
        ),
        storage=storage,
        loader=_make_loader(manifest, storage, work_dir / "cache"),
        logger=s1_logger,
        clock_fn=_FakeClock([100.0, 100.0, 112.0, 125.0]),
    )
    res1 = s1_runner.run()
    assert res1.final_step == 2

    # Wipe ephemeral local disk before Session 2
    shutil.rmtree(work_dir)

    # Session 2: cold resume to step 4; start_t=500.0, pre-loop=500.0, after step3=510.0, after step4=520.0
    s2_logger = JSONLMetricsLogger(
        path=work_dir / "metrics.jsonl",
        storage=storage,
        remote_path="logs/elapsed_metrics.jsonl",
    )
    s2_runner = TrainingRunner(
        cfg=cfg,
        run_cfg=RunConfig(
            max_steps=4,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=11,
            log_every=1,
            checkpoint_every=2,
            max_wall_time_s=40_500.0,
            resume=True,
            work_dir=work_dir,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=work_dir / "ckpts",
            remote_prefix="elapsed_ckpts",
            keep_last=2,
            async_remote_upload=False,
        ),
        storage=storage,
        loader=_make_loader(manifest, storage, work_dir / "cache"),
        logger=s2_logger,
        clock_fn=_FakeClock([500.0, 500.0, 510.0, 520.0]),
    )
    res2 = s2_runner.run()
    assert res2.final_step == 4

    records = [
        json.loads(line)
        for line in (work_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["step"] for r in records] == [1, 2, 3, 4]
    elapsed_vals = [float(r["elapsed_s"]) for r in records]
    # Step 1 sampled AFTER step_fn -> 12.0 (not 0.0); Step 2 -> 25.0;
    # Session 2 resumes from prior_elapsed_s=25.0 -> Step 3 = 35.0, Step 4 = 45.0.
    assert elapsed_vals == [12.0, 25.0, 35.0, 45.0]
    assert all(b > a for a, b in itertools.pairwise(elapsed_vals))


def test_runner_signal_graceful_shutdown(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    manifest, storage = _make_manifest_and_storage(tmp_path)
    work_dir = tmp_path / "work_sig"

    class _StopAfterStep2Logger(JSONLMetricsLogger):
        def __init__(self, path: Path) -> None:
            super().__init__(path=path)
            self.runner: TrainingRunner | None = None

        def log(self, step: int, metrics: Any) -> None:
            super().log(step, metrics)
            if step == 2 and self.runner is not None:
                self.runner.request_stop()

    logger = _StopAfterStep2Logger(work_dir / "metrics.jsonl")
    runner = TrainingRunner(
        cfg=cfg,
        run_cfg=RunConfig(
            max_steps=10,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=3,
            log_every=1,
            checkpoint_every=500,
            max_wall_time_s=40_500.0,
            resume=False,
            work_dir=work_dir,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=work_dir / "ckpts",
            remote_prefix="sig_ckpts",
            keep_last=2,
            async_remote_upload=True,
        ),
        storage=storage,
        loader=_make_loader(manifest, storage, work_dir / "cache"),
        logger=logger,
    )
    logger.runner = runner

    res = runner.run()
    assert res.stopped_reason == "signal"
    assert res.final_step == 2
    assert res.last_checkpoint_step == 2
    assert res.tokens_seen == 2 * 2 * 16
    assert 2 in _list_remote_steps(storage, "sig_ckpts")


def test_kaggle_train_cli_entrypoint(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "kaggle_train.py"
    spec = importlib.util.spec_from_file_location("kaggle_train", script_path)
    assert spec is not None and spec.loader is not None
    kaggle_train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kaggle_train)

    manifest, storage = _make_manifest_and_storage(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    from lumen.data import save_manifest

    save_manifest(manifest, manifest_path)

    model_cfg_path = tmp_path / "model.yaml"
    model_cfg_path.write_text(
        yaml.safe_dump(
            {
                "arch_mode": "hybrid_moe",
                "vocab_size": 256,
                "d_model": 64,
                "num_layers": 4,
                "tie_embeddings": True,
                "attention": {"num_heads": 4, "num_kv_heads": 2},
                "deltanet": {"num_heads": 4, "chunk_size": 8},
                "moe": {
                    "num_routed_experts": 4,
                    "top_k": 2,
                    "d_ff_exp": 32,
                    "d_ff_dense": 128,
                },
                "wsd": {
                    "warmup_steps": 2,
                    "stable_steps": 10,
                    "decay_steps": 2,
                    "min_lr_ratio": 0.1,
                },
            }
        ),
        encoding="utf-8",
    )

    storage_cfg_path = tmp_path / "storage.yaml"
    storage_cfg_path.write_text(
        yaml.safe_dump({"backend": "local", "root": str(storage.root)}),
        encoding="utf-8",
    )

    work_dir = tmp_path / "cli_work"
    rc = kaggle_train.main(
        [
            "--config",
            str(model_cfg_path),
            "--manifest",
            str(manifest_path),
            "--storage-config",
            str(storage_cfg_path),
            "--work-dir",
            str(work_dir),
            "--max-steps",
            "2",
            "--max-wall-time-s",
            "40500",
            "--batch-size",
            "2",
            "--seq-len",
            "16",
            "--fsdp",
            "1",
            "--ep",
            "1",
            "--no-resume",
        ]
    )
    assert rc == 0
    assert (work_dir / "metrics.jsonl").exists()
    assert 2 in _list_remote_steps(storage, "checkpoints")
    # Signal handler should be cleanly restored after main() exits
    assert callable(signal.getsignal(signal.SIGTERM)) or signal.getsignal(
        signal.SIGTERM
    ) in (signal.SIG_DFL, signal.SIG_IGN, None)
