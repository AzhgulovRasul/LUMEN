"""Tests for deterministic Orbax checkpointing, async StorageBackend sync, and rotation."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    WSDConfig,
)
from lumen.data import (
    DataCursor,
    DatasetManifest,
    DeterministicTextLoader,
    write_text_shard,
)
from lumen.model.lumen import LumenModel
from lumen.storage.base import RemoteObject
from lumen.storage.local import LocalStorage
from lumen.train.checkpoint import (
    CheckpointConfig,
    CheckpointPayload,
    LumenCheckpointer,
    compute_config_hash,
)
from lumen.train.optimizer import MuonState, build_optimizer
from lumen.train.step import make_train_step


def _tiny_cfg(*, d_model: int = 64, arch_mode: str = "hybrid_moe") -> LumenConfig:
    return LumenConfig(
        arch_mode="dense" if arch_mode == "dense" else "hybrid_moe",
        vocab_size=256,
        d_model=d_model,
        num_layers=4,
        tie_embeddings=True,
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
        moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
        wsd=WSDConfig(warmup_steps=5, stable_steps=20, decay_steps=5, min_lr_ratio=0.1),
    )


def _make_text_manifest_and_storage(tmp_path: Path) -> tuple[DatasetManifest, LocalStorage]:
    data_root = tmp_path / "data_store"
    rng = np.random.default_rng(1234)
    docs_s0 = [rng.integers(4, 250, size=24, dtype=np.int32).tolist() for _ in range(8)]
    docs_s1 = [rng.integers(4, 250, size=20, dtype=np.int32).tolist() for _ in range(8)]
    spec0 = write_text_shard(docs_s0, data_root, "shard_000", "apache-2.0")
    spec1 = write_text_shard(docs_s1, data_root, "shard_001", "mit")
    manifest = DatasetManifest(
        dataset_name="tiny-ckpt-test",
        stage=1,
        vocab_size=256,
        shards=(spec0, spec1),
    )
    return manifest, LocalStorage(data_root)


def _init_model_and_opt(
    cfg: LumenConfig,
    *,
    seed: int,
) -> tuple[nnx.GraphDef[LumenModel], nnx.State, Any, Any]:
    model = LumenModel(cfg, rngs=nnx.Rngs(seed))
    model_def, params = nnx.split(model)
    tx = build_optimizer(cfg, params)
    opt_state = tx.init(params)
    return model_def, params, tx, opt_state


def _extract_muon_steps(opt_state: Any) -> list[int]:
    steps: list[int] = []
    for leaf in jax.tree_util.tree_leaves(
        opt_state, is_leaf=lambda x: isinstance(x, MuonState)
    ):
        if isinstance(leaf, MuonState):
            steps.append(int(np.asarray(leaf.step)))
    return steps


def _list_remote_step_dirs(storage: LocalStorage, remote_prefix: str) -> set[int]:
    prefix = f"{remote_prefix.rstrip('/')}/"
    steps: set[int] = set()
    for obj in storage.list_prefix(prefix):
        rel = obj.path[len(prefix) :]
        seg = rel.split("/", 1)[0]
        if seg.startswith("step_") and seg[5:].isdigit():
            steps.add(int(seg[5:]))
    return steps


def test_orbax_checkpoint_roundtrip_and_loss_resume_parity(tmp_path: Path) -> None:
    cfg = _tiny_cfg(d_model=64)
    manifest, data_storage = _make_text_manifest_and_storage(tmp_path)
    remote_storage = LocalStorage(tmp_path / "remote_store")
    local_dir = tmp_path / "local_ckpts"

    model_def, params, tx, opt_state = _init_model_and_opt(cfg, seed=7)
    step_fn = make_train_step(model_def, cfg, tx)
    loader = DeterministicTextLoader(
        manifest=manifest,
        storage=data_storage,
        cache_dir=tmp_path / "cache_cont",
        batch_size=2,
        seq_len=16,
    )

    ckpt_cfg = CheckpointConfig(
        local_dir=local_dir,
        remote_prefix="runs/test/checkpoints",
        keep_last=2,
        async_remote_upload=True,
    )
    checkpointer = LumenCheckpointer(cfg, ckpt_cfg, storage=remote_storage)

    router_biases: jax.Array | None = None
    rng_key = jax.random.key(42)
    tokens_seen = 0
    saved_cursor: DataCursor | None = None
    saved_rng_key: jax.Array | None = None
    saved_router_biases: jax.Array | None = None
    saved_tokens_seen = 0
    continuous_losses: dict[int, float] = {}

    try:
        for step in range(1, 7):
            batch = loader.next_batch()
            rng_key, _ = jax.random.split(rng_key)
            params, opt_state, router_biases, metrics = step_fn(
                params,
                opt_state,
                router_biases,
                jnp.asarray(batch.input_ids),
                jnp.asarray(batch.pos_ids),
                jnp.asarray(batch.is_vision),
                jnp.asarray(batch.targets),
                jnp.asarray(batch.loss_mask),
                doc_ids=jnp.asarray(batch.doc_ids),
            )
            tokens_seen += int(batch.input_ids.size)
            loss_val = float(metrics.total_loss)
            continuous_losses[step] = loss_val

            if step == 3:
                saved_cursor = loader.get_cursor()
                saved_rng_key = rng_key
                saved_router_biases = router_biases
                saved_tokens_seen = tokens_seen
                payload = CheckpointPayload(
                    params=params,
                    opt_state=opt_state,
                    router_biases=router_biases,
                    rng_key=rng_key,
                    step=step,
                    tokens_seen=tokens_seen,
                    stage=1,
                    cursor=saved_cursor,
                    metrics={"total_loss": loss_val},
                )
                saved_path = checkpointer.save(payload)
                assert saved_path.exists()
                checkpointer.flush_remote()

        assert saved_cursor is not None
        assert saved_rng_key is not None
        assert saved_router_biases is not None
        assert _list_remote_step_dirs(remote_storage, ckpt_cfg.remote_prefix) == {3}

        # Restore into a brand-new model/optimizer initialized with a different seed
        fresh_def, fresh_params, fresh_tx, fresh_opt_state = _init_model_and_opt(cfg, seed=999)
        template_biases = jnp.zeros_like(saved_router_biases)
        restored = checkpointer.restore(
            fresh_params,
            fresh_opt_state,
            template_biases,
            step=3,
        )

        assert restored.step == 3
        assert restored.tokens_seen == saved_tokens_seen
        assert restored.stage == 1
        assert restored.cursor == saved_cursor
        assert restored.metrics["total_loss"] == pytest.approx(continuous_losses[3], abs=1e-7)
        assert restored.router_biases is not None
        np.testing.assert_array_equal(
            np.asarray(restored.router_biases), np.asarray(saved_router_biases)
        )
        np.testing.assert_array_equal(
            np.asarray(jax.random.key_data(restored.rng_key)),
            np.asarray(jax.random.key_data(saved_rng_key)),
        )

        resumed_step_fn = make_train_step(fresh_def, cfg, fresh_tx)
        resumed_loader = DeterministicTextLoader(
            manifest=manifest,
            storage=data_storage,
            cache_dir=tmp_path / "cache_resumed",
            batch_size=2,
            seq_len=16,
            cursor=restored.cursor,
        )
        r_params = restored.params
        r_opt_state = restored.opt_state
        r_biases = restored.router_biases
        r_rng = restored.rng_key

        resumed_losses: dict[int, float] = {}
        for step in range(4, 7):
            batch = resumed_loader.next_batch()
            r_rng, _ = jax.random.split(r_rng)
            r_params, r_opt_state, r_biases, metrics = resumed_step_fn(
                r_params,
                r_opt_state,
                r_biases,
                jnp.asarray(batch.input_ids),
                jnp.asarray(batch.pos_ids),
                jnp.asarray(batch.is_vision),
                jnp.asarray(batch.targets),
                jnp.asarray(batch.loss_mask),
                doc_ids=jnp.asarray(batch.doc_ids),
            )
            resumed_losses[step] = float(metrics.total_loss)

        for step in (4, 5, 6):
            assert abs(resumed_losses[step] - continuous_losses[step]) < 1e-5
    finally:
        checkpointer.close()

    # Also verify router_biases=None roundtrip (dense architecture)
    dense_cfg = _tiny_cfg(d_model=64, arch_mode="dense")
    _, d_params, _, d_opt_state = _init_model_and_opt(dense_cfg, seed=11)
    dense_ckpt = LumenCheckpointer(
        dense_cfg,
        CheckpointConfig(local_dir=tmp_path / "dense_ckpts", async_remote_upload=False),
        storage=None,
    )
    try:
        dense_payload = CheckpointPayload(
            params=d_params,
            opt_state=d_opt_state,
            router_biases=None,
            rng_key=jax.random.key(99),
            step=1,
            tokens_seen=32,
            stage=1,
            cursor=DataCursor(shard_idx=0, doc_idx=1, token_offset=2, epoch=0, samples_emitted=1),
            metrics={"total_loss": 5.5},
        )
        dense_ckpt.save(dense_payload)
        _, d_params2, _, d_opt_state2 = _init_model_and_opt(dense_cfg, seed=22)
        dense_restored = dense_ckpt.restore(d_params2, d_opt_state2, None)
        assert dense_restored.router_biases is None
        assert dense_restored.step == 1
        assert dense_restored.cursor == dense_payload.cursor
    finally:
        dense_ckpt.close()


def test_checkpoint_config_mismatch_and_cold_remote_restore(tmp_path: Path) -> None:
    cfg_64 = _tiny_cfg(d_model=64)
    cfg_128 = _tiny_cfg(d_model=128)
    assert compute_config_hash(cfg_64) == compute_config_hash(_tiny_cfg(d_model=64))
    assert compute_config_hash(cfg_64) != compute_config_hash(cfg_128)

    manifest, data_storage = _make_text_manifest_and_storage(tmp_path)
    remote_storage = LocalStorage(tmp_path / "remote_store")
    local_dir = tmp_path / "ephemeral_local"

    model_def, params, tx, opt_state = _init_model_and_opt(cfg_64, seed=5)
    step_fn = make_train_step(model_def, cfg_64, tx)
    loader = DeterministicTextLoader(
        manifest=manifest,
        storage=data_storage,
        cache_dir=tmp_path / "cache_data",
        batch_size=2,
        seq_len=16,
    )
    router_biases: jax.Array | None = None
    for _ in range(2):
        batch = loader.next_batch()
        params, opt_state, router_biases, _ = step_fn(
            params,
            opt_state,
            router_biases,
            jnp.asarray(batch.input_ids),
            jnp.asarray(batch.pos_ids),
            jnp.asarray(batch.is_vision),
            jnp.asarray(batch.targets),
            jnp.asarray(batch.loss_mask),
            doc_ids=jnp.asarray(batch.doc_ids),
        )

    assert router_biases is not None
    expected_muon_steps = _extract_muon_steps(opt_state)
    assert expected_muon_steps and all(s == 2 for s in expected_muon_steps)

    ckpt_cfg = CheckpointConfig(
        local_dir=local_dir,
        remote_prefix="checkpoints",
        keep_last=2,
        async_remote_upload=True,
    )
    saved_rng = jax.random.key(777)
    saved_cursor = loader.get_cursor()
    payload = CheckpointPayload(
        params=params,
        opt_state=opt_state,
        router_biases=router_biases,
        rng_key=saved_rng,
        step=2,
        tokens_seen=64,
        stage=1,
        cursor=saved_cursor,
        metrics={"total_loss": 4.25},
    )

    ckpt_64 = LumenCheckpointer(cfg_64, ckpt_cfg, storage=remote_storage)
    try:
        ckpt_64.save(payload, blocking_remote=True)
    finally:
        ckpt_64.close()

    # Mismatched config (d_model=128 vs saved d_model=64) must raise ValueError mentioning config_hash
    _, params_128, _, opt_state_128 = _init_model_and_opt(cfg_128, seed=1)
    ckpt_128 = LumenCheckpointer(cfg_128, ckpt_cfg, storage=remote_storage)
    try:
        with pytest.raises(ValueError, match="config_hash"):
            ckpt_128.restore(params_128, opt_state_128, jnp.zeros_like(router_biases))
    finally:
        ckpt_128.close()

    # Wipe local_dir completely to simulate Kaggle ephemeral disk reset
    shutil.rmtree(local_dir)
    assert not local_dir.exists()

    cold_ckpt = LumenCheckpointer(cfg_64, ckpt_cfg, storage=remote_storage)
    try:
        assert cold_ckpt.latest_step(check_remote=False) is None
        assert cold_ckpt.latest_step(check_remote=True) == 2

        _, fresh_params, _, fresh_opt_state = _init_model_and_opt(cfg_64, seed=888)
        restored = cold_ckpt.restore(
            fresh_params,
            fresh_opt_state,
            jnp.zeros_like(router_biases),
        )

        assert restored.step == 2
        assert restored.tokens_seen == 64
        assert restored.cursor == saved_cursor
        assert _extract_muon_steps(restored.opt_state) == expected_muon_steps
        assert restored.router_biases is not None
        np.testing.assert_array_equal(
            np.asarray(restored.router_biases), np.asarray(router_biases)
        )
        np.testing.assert_array_equal(
            np.asarray(jax.random.key_data(restored.rng_key)),
            np.asarray(jax.random.key_data(saved_rng)),
        )
        for orig_leaf, rest_leaf in zip(
            jax.tree_util.tree_leaves(params),
            jax.tree_util.tree_leaves(restored.params),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(rest_leaf), np.asarray(orig_leaf))
        for orig_leaf, rest_leaf in zip(
            jax.tree_util.tree_leaves(opt_state),
            jax.tree_util.tree_leaves(restored.opt_state),
            strict=True,
        ):
            np.testing.assert_array_equal(np.asarray(rest_leaf), np.asarray(orig_leaf))
    finally:
        cold_ckpt.close()


class _FailOnStepUploadStorage:
    """Storage wrapper that fails ``upload_dir`` when ``remote_prefix`` matches a target."""

    def __init__(self, inner: LocalStorage, fail_substring: str) -> None:
        self._inner = inner
        self._fail_substring = fail_substring

    def exists(self, remote_path: str) -> bool:
        return self._inner.exists(remote_path)

    def list_prefix(self, prefix: str) -> list[RemoteObject]:
        return self._inner.list_prefix(prefix)

    def download_file(self, remote_path: str, local_path: Path) -> Path:
        return self._inner.download_file(remote_path, local_path)

    def download_dir(self, remote_prefix: str, local_dir: Path) -> Path:
        return self._inner.download_dir(remote_prefix, local_dir)

    def upload_file(self, local_path: Path, remote_path: str) -> None:
        self._inner.upload_file(local_path, remote_path)

    def upload_dir(self, local_dir: Path, remote_prefix: str) -> None:
        if self._fail_substring in remote_prefix:
            raise RuntimeError(f"Simulated upload failure for {remote_prefix}")
        self._inner.upload_dir(local_dir, remote_prefix)

    def delete_prefix(self, remote_prefix: str) -> None:
        self._inner.delete_prefix(remote_prefix)


def test_checkpoint_rotation_keeps_milestones_and_survives_upload_failure(
    tmp_path: Path,
) -> None:
    cfg = _tiny_cfg(d_model=64)
    _, params, _, opt_state = _init_model_and_opt(cfg, seed=3)
    router_biases = jnp.zeros((3, 4), dtype=jnp.float32)

    remote_inner = LocalStorage(tmp_path / "remote_rot")
    failing_storage = _FailOnStepUploadStorage(remote_inner, fail_substring="step_00000050")

    ckpt_cfg = CheckpointConfig(
        local_dir=tmp_path / "local_rot",
        remote_prefix="checkpoints",
        keep_last=2,
        milestone_steps=(10,),
        async_remote_upload=True,
    )
    ckpt = LumenCheckpointer(cfg, ckpt_cfg, storage=failing_storage)
    try:
        for step in (10, 20, 30, 40):
            payload = CheckpointPayload(
                params=params,
                opt_state=opt_state,
                router_biases=router_biases,
                rng_key=jax.random.key(step),
                step=step,
                tokens_seen=step * 32,
                stage=1,
                cursor=DataCursor(samples_emitted=step),
                metrics={"total_loss": float(100 - step)},
            )
            ckpt.save(payload)
        ckpt.flush_remote()

        # keep_last=2 + milestone_steps=(10,) retains {10, 30, 40} and prunes {20}
        assert _list_remote_step_dirs(remote_inner, "checkpoints") == {10, 30, 40}

        # Step 50 upload fails -> flush_remote raises and remote checkpoints are NOT pruned
        payload_50 = CheckpointPayload(
            params=params,
            opt_state=opt_state,
            router_biases=router_biases,
            rng_key=jax.random.key(50),
            step=50,
            tokens_seen=50 * 32,
            stage=1,
            cursor=DataCursor(samples_emitted=50),
            metrics={"total_loss": 50.0},
        )
        ckpt.save(payload_50)
        with pytest.raises(RuntimeError, match="Simulated upload failure"):
            ckpt.flush_remote()

        assert _list_remote_step_dirs(remote_inner, "checkpoints") == {10, 30, 40}
    finally:
        ckpt.close()


class _ImmutableDeleteStorage:
    """Storage wrapper whose ``delete_prefix`` raises ``NotImplementedError`` (like Kaggle)."""

    def __init__(self, inner: LocalStorage) -> None:
        self._inner = inner

    def exists(self, remote_path: str) -> bool:
        return self._inner.exists(remote_path)

    def list_prefix(self, prefix: str) -> list[RemoteObject]:
        return self._inner.list_prefix(prefix)

    def download_file(self, remote_path: str, local_path: Path) -> Path:
        return self._inner.download_file(remote_path, local_path)

    def download_dir(self, remote_prefix: str, local_dir: Path) -> Path:
        return self._inner.download_dir(remote_prefix, local_dir)

    def upload_file(self, local_path: Path, remote_path: str) -> None:
        self._inner.upload_file(local_path, remote_path)

    def upload_dir(self, local_dir: Path, remote_prefix: str) -> None:
        self._inner.upload_dir(local_dir, remote_prefix)

    def delete_prefix(self, remote_prefix: str) -> None:
        raise NotImplementedError("Immutable storage does not support delete_prefix")


def _list_local_step_dirs(local_dir: Path) -> set[int]:
    if not local_dir.is_dir():
        return set()
    return {
        int(entry.name)
        for entry in local_dir.iterdir()
        if entry.is_dir() and entry.name.isascii() and entry.name.isdigit()
    }


def test_local_checkpoint_pruning_and_immutable_remote_delete(tmp_path: Path) -> None:
    cfg = _tiny_cfg(d_model=64)
    _, params, _, opt_state = _init_model_and_opt(cfg, seed=13)
    router_biases = jnp.zeros((3, 4), dtype=jnp.float32)

    def _make_payload(step: int) -> CheckpointPayload:
        return CheckpointPayload(
            params=params,
            opt_state=opt_state,
            router_biases=router_biases,
            rng_key=jax.random.key(step),
            step=step,
            tokens_seen=step * 32,
            stage=1,
            cursor=DataCursor(samples_emitted=step),
            metrics={"total_loss": float(100 - step)},
        )

    # 1. Local-only mode (storage=None): prunes local dirs keeping keep_last + milestones
    local_only_dir = tmp_path / "local_only"
    local_ckpt = LumenCheckpointer(
        cfg,
        CheckpointConfig(
            local_dir=local_only_dir,
            keep_last=2,
            milestone_steps=(10,),
            async_remote_upload=False,
        ),
        storage=None,
    )
    try:
        for step in (10, 20, 30, 40):
            local_ckpt.save(_make_payload(step))
        assert _list_local_step_dirs(local_only_dir) == {10, 30, 40}
    finally:
        local_ckpt.close()

    # 2. Remote mode: prunes local dirs after successful upload, NOT on failed upload
    remote_inner = LocalStorage(tmp_path / "remote_local_prune")
    failing_storage = _FailOnStepUploadStorage(remote_inner, fail_substring="step_00000050")
    remote_local_dir = tmp_path / "local_with_remote"
    remote_ckpt = LumenCheckpointer(
        cfg,
        CheckpointConfig(
            local_dir=remote_local_dir,
            remote_prefix="checkpoints",
            keep_last=2,
            milestone_steps=(10,),
            async_remote_upload=True,
        ),
        storage=failing_storage,
    )
    try:
        for step in (10, 20, 30, 40):
            remote_ckpt.save(_make_payload(step))
        remote_ckpt.flush_remote()
        assert _list_local_step_dirs(remote_local_dir) == {10, 30, 40}
        assert _list_remote_step_dirs(remote_inner, "checkpoints") == {10, 30, 40}

        # Step 50 upload fails -> local dirs must NOT be pruned (step 30 must remain)
        remote_ckpt.save(_make_payload(50))
        with pytest.raises(RuntimeError, match="Simulated upload failure"):
            remote_ckpt.flush_remote()
        assert _list_local_step_dirs(remote_local_dir) == {10, 30, 40, 50}
        assert _list_remote_step_dirs(remote_inner, "checkpoints") == {10, 30, 40}
    finally:
        remote_ckpt.close()

    # 3. Immutable remote storage (delete_prefix raises NotImplementedError):
    #    upload succeeds and local pruning still runs cleanly.
    imm_inner = LocalStorage(tmp_path / "remote_imm")
    imm_storage = _ImmutableDeleteStorage(imm_inner)
    imm_local_dir = tmp_path / "local_imm"
    imm_ckpt = LumenCheckpointer(
        cfg,
        CheckpointConfig(
            local_dir=imm_local_dir,
            remote_prefix="checkpoints",
            keep_last=2,
            milestone_steps=(10,),
            async_remote_upload=True,
        ),
        storage=imm_storage,
    )
    try:
        for step in (10, 20, 30, 40):
            imm_ckpt.save(_make_payload(step))
        imm_ckpt.flush_remote()
        assert _list_local_step_dirs(imm_local_dir) == {10, 30, 40}
        assert _list_remote_step_dirs(imm_inner, "checkpoints") == {10, 20, 30, 40}
    finally:
        imm_ckpt.close()
