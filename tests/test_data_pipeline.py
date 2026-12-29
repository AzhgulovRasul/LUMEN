"""Tests for permissive dataset manifests, Stage 1/2 shards, and deterministic loaders."""

from __future__ import annotations

from pathlib import Path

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
    MTPConfig,
    VisionConfig,
)
from lumen.data import (
    ALLOWED_LICENSES,
    DataCursor,
    DatasetManifest,
    DeterministicMultimodalLoader,
    DeterministicTextLoader,
    MultimodalExample,
    MultimodalShardReader,
    ShardSpec,
    TextShardReader,
    load_manifest,
    save_manifest,
    validate_manifest,
    write_multimodal_shard,
    write_text_shard,
)
from lumen.model.lumen import LumenModel
from lumen.storage.local import LocalStorage
from lumen.tokenizer.bpe import SPECIAL_TOKENS


def _make_tiny_model_cfg(vision_cfg: VisionConfig | None = None) -> LumenConfig:
    return LumenConfig(
        arch_mode="hybrid_moe",
        vocab_size=512,
        d_model=64,
        num_layers=4,
        gqa_interval=4,
        tie_embeddings=True,
        vision=vision_cfg or VisionConfig(patch_size=16, merge_size=2, max_tokens=64),
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
        moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
        mtp=MTPConfig(num_steps=2, loss_weight=0.3),
    )


def _assert_batches_equal(a: object, b: object) -> None:
    assert type(a) is type(b)
    for field_name in ("input_ids", "pos_ids", "is_vision", "targets", "loss_mask", "doc_ids"):
        np.testing.assert_array_equal(getattr(a, field_name), getattr(b, field_name))


def test_manifest_rejects_non_permissive_and_cursor_shard_boundary(tmp_path: Path) -> None:
    expected_licenses = {
        "apache-2.0",
        "mit",
        "cc-by-4.0",
        "cc-by-3.0",
        "odc-by",
        "cc0-1.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "unlicense",
    }
    assert ALLOWED_LICENSES == expected_licenses

    # Case-insensitive normalization succeeds for permissive licenses.
    ok_manifest = DatasetManifest(
        dataset_name="ok-ds",
        stage=1,
        vocab_size=512,
        shards=(
            ShardSpec(
                name="s0",
                path="s0.bin",
                license="  Apache-2.0 ",
                num_tokens=10,
                num_docs=1,
                num_bytes=40,
                idx_path="s0.idx",
            ),
            ShardSpec(
                name="s1",
                path="s1.bin",
                license="MIT",
                num_tokens=10,
                num_docs=1,
                num_bytes=40,
                idx_path="s1.idx",
            ),
            ShardSpec(
                name="s2",
                path="s2.bin",
                license="Cc-By-4.0",
                num_tokens=10,
                num_docs=1,
                num_bytes=40,
                idx_path="s2.idx",
            ),
            ShardSpec(
                name="s3",
                path="s3.bin",
                license="ODC-By",
                num_tokens=10,
                num_docs=1,
                num_bytes=40,
                idx_path="s3.idx",
            ),
        ),
    )
    validate_manifest(ok_manifest)

    # Round-trip save/load manifest preserves fields.
    manifest_path = tmp_path / "manifest.json"
    save_manifest(ok_manifest, manifest_path)
    loaded = load_manifest(manifest_path)
    assert loaded.dataset_name == ok_manifest.dataset_name
    assert loaded.stage == ok_manifest.stage
    assert loaded.vocab_size == ok_manifest.vocab_size
    assert len(loaded.shards) == 4

    # Non-permissive, empty, or missing licenses are rejected even if only one shard is bad.
    for bad_license in ("cc-by-nc-4.0", "gpl-3.0", "llama-community", "", "   "):
        bad_manifest = DatasetManifest(
            dataset_name="bad-ds",
            stage=1,
            vocab_size=512,
            shards=(
                ShardSpec(
                    name="good",
                    path="good.bin",
                    license="mit",
                    num_tokens=5,
                    num_docs=1,
                    num_bytes=20,
                    idx_path="good.idx",
                ),
                ShardSpec(
                    name="bad",
                    path="bad.bin",
                    license=bad_license,
                    num_tokens=5,
                    num_docs=1,
                    num_bytes=20,
                    idx_path="bad.idx",
                ),
            ),
        )
        with pytest.raises(ValueError, match="license"):
            validate_manifest(bad_manifest)

    # Write 3 small Stage 1 shards into LocalStorage.
    staging = tmp_path / "staging"
    remote_root = tmp_path / "remote"
    storage = LocalStorage(remote_root)

    shard_docs = [
        [list(range(1, 13)), list(range(20, 26))],  # 18 tokens total
        [list(range(100, 114))],  # 14 tokens total
        [list(range(200, 209)), list(range(220, 231))],  # 20 tokens total
    ]
    specs: list[ShardSpec] = []
    for i, docs in enumerate(shard_docs):
        spec = write_text_shard(docs, staging, f"shard_{i}", "apache-2.0")
        storage.upload_file(staging / spec.path, f"stage1/{spec.path}")
        storage.upload_file(staging / spec.idx_path, f"stage1/{spec.idx_path}")
        specs.append(
            ShardSpec(
                name=spec.name,
                path=f"stage1/{spec.path}",
                license=spec.license,
                num_tokens=spec.num_tokens,
                num_docs=spec.num_docs,
                num_bytes=spec.num_bytes,
                sha256=spec.sha256,
                idx_path=f"stage1/{spec.idx_path}",
                modality="text",
            )
        )

    # Mismatched SHA-256 must raise ValueError on download.
    tampered_spec = ShardSpec(
        name=specs[0].name,
        path=specs[0].path,
        license=specs[0].license,
        num_tokens=specs[0].num_tokens,
        num_docs=specs[0].num_docs,
        num_bytes=specs[0].num_bytes,
        sha256="0" * 64,
        idx_path=specs[0].idx_path,
        modality="text",
    )
    bad_sha_manifest = DatasetManifest("tampered", stage=1, vocab_size=512, shards=(tampered_spec,))
    bad_sha_loader = DeterministicTextLoader(
        bad_sha_manifest,
        storage,
        tmp_path / "bad_cache",
        batch_size=1,
        seq_len=8,
    )
    with pytest.raises(ValueError, match="SHA-256"):
        bad_sha_loader.next_batch()

    # Exact deterministic resumption across shard boundaries, mid-document, and epoch transition.
    manifest = DatasetManifest("stage1-test", stage=1, vocab_size=512, shards=tuple(specs))
    reader = TextShardReader(staging / "shard_0.bin", staging / "shard_0.idx")
    assert reader.num_docs == 2
    np.testing.assert_array_equal(reader.read_doc(0), np.arange(1, 13, dtype=np.int32))
    np.testing.assert_array_equal(reader.read_doc(1), np.arange(20, 26, dtype=np.int32))

    # Batch size 1, seq_len 12 -> batch 0 consumes doc 0 of shard 0 exactly (offset 12);
    # batch 1 starts shard 0 doc 1 (6 tokens) + shard 1 doc 0 (6 tokens, mid-doc!);
    # batch 2 finishes shard 1 doc 0 (8 tokens) + shard 2 doc 0 (4 tokens, mid-doc!);
    # batch 4 wraps into epoch 1.
    loader_a = DeterministicTextLoader(
        manifest,
        storage,
        tmp_path / "cache_a",
        batch_size=1,
        seq_len=12,
        max_cached_shards=2,
    )
    snapshots: list[tuple[DataCursor, list[object]]] = []
    all_batches: list[object] = []
    for _ in range(10):
        snapshots.append((loader_a.get_cursor(), []))
        all_batches.append(loader_a.next_batch())

    # Verify epoch transition actually occurred during the 10 batches (120 tokens > 52 total).
    assert loader_a.get_cursor().epoch >= 2

    for idx in (1, 2, 3, 4):
        saved_cursor = DataCursor.from_dict(snapshots[idx][0].to_dict())
        loader_b = DeterministicTextLoader(
            manifest,
            storage,
            tmp_path / f"cache_b_{idx}",
            batch_size=1,
            seq_len=12,
            max_cached_shards=2,
            cursor=saved_cursor,
        )
        for offset in range(5):
            _assert_batches_equal(loader_b.next_batch(), all_batches[idx + offset])


def test_text_loader_packing_doc_ids_pos_ids_and_cache_lru(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    remote_root = tmp_path / "remote"
    storage = LocalStorage(remote_root)

    specs: list[ShardSpec] = []
    for s in range(4):
        docs = [
            [10 * s + 1, 10 * s + 2, 10 * s + 3, 10 * s + 4],
            [10 * s + 5, 10 * s + 6, 10 * s + 7],
            [10 * s + 8, 10 * s + 9, 10 * s + 10, 10 * s + 11, 10 * s + 12],
        ]
        utf8_bytes = [len(d) * 3 for d in docs]
        spec = write_text_shard(docs, staging, f"sh_{s}", "cc0-1.0", doc_utf8_bytes=utf8_bytes)
        storage.upload_file(staging / spec.path, spec.path)
        storage.upload_file(staging / spec.idx_path, spec.idx_path)
        specs.append(spec)

    manifest = DatasetManifest("lru-test", stage=1, vocab_size=512, shards=tuple(specs))
    cache_dir = tmp_path / "lru_cache"
    loader = DeterministicTextLoader(
        manifest,
        storage,
        cache_dir,
        batch_size=2,
        seq_len=10,
        max_cached_shards=2,
    )

    seen_doc_transitions = 0
    for _ in range(6):
        batch = loader.next_batch()
        assert batch.input_ids.shape == (2, 10)
        assert batch.targets.shape == (2, 10)
        assert batch.pos_ids.shape == (2, 10, 2)
        assert batch.doc_ids.shape == (2, 10)
        assert batch.loss_mask.shape == (2, 10)
        assert batch.is_vision.shape == (2, 10)

        np.testing.assert_array_equal(batch.targets, batch.input_ids)
        assert not bool(np.any(batch.is_vision))
        np.testing.assert_array_equal(batch.loss_mask, np.ones((2, 10), dtype=np.float32))
        np.testing.assert_array_equal(batch.pos_ids[..., 0], batch.pos_ids[..., 1])
        assert batch.num_utf8_bytes > 0

        for row in range(2):
            for col in range(1, 10):
                if batch.doc_ids[row, col] != batch.doc_ids[row, col - 1]:
                    seen_doc_transitions += 1
                    assert batch.doc_ids[row, col] == batch.doc_ids[row, col - 1] + 1
                    assert batch.pos_ids[row, col, 0] == 0
                else:
                    assert batch.pos_ids[row, col, 0] == batch.pos_ids[row, col - 1, 0] + 1

        # LRU cache keeps at most max_cached_shards shards on disk.
        cached_bins = list(cache_dir.rglob("*.bin"))
        cached_idxs = list(cache_dir.rglob("*.idx"))
        assert len(cached_bins) <= 2
        assert len(cached_idxs) <= 2

    assert seen_doc_transitions > 0


def test_multimodal_loader_2d_mrope_and_vision_slots(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    remote_root = tmp_path / "remote"
    storage = LocalStorage(remote_root)

    img_placeholder_id = len(SPECIAL_TOKENS) + 256  # unused regular ID inside 512 vocab
    img_row_break_id = SPECIAL_TOKENS.index("<|img_row_break|>")

    # Two images with differing aspect ratios:
    # img_a: 32x64 (stride 32 -> grid 1x2, 2 visual tokens + 1 row_break)
    # img_b: 64x32 (stride 32 -> grid 2x1, 2 visual tokens + 2 row_breaks)
    img_a = np.full((32, 64, 3), 255, dtype=np.uint8)
    img_b = np.zeros((64, 32, 3), dtype=np.uint8)

    ex0 = MultimodalExample(
        token_ids=np.array([15, img_placeholder_id, 16, img_placeholder_id, 17], dtype=np.int32),
        images=[img_a, img_b],
        loss_mask=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        num_utf8_bytes=24,
    )
    ex1 = MultimodalExample(
        token_ids=np.array([21, 22, 23, 24], dtype=np.int32),
        images=[],
        loss_mask=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
        num_utf8_bytes=12,
    )

    spec = write_multimodal_shard([ex0, ex1], staging, "mm_0", "bsd-3-clause")
    storage.upload_file(staging / spec.path, f"stage2/{spec.path}")
    mm_spec = ShardSpec(
        name=spec.name,
        path=f"stage2/{spec.path}",
        license=spec.license,
        num_tokens=spec.num_tokens,
        num_docs=spec.num_docs,
        num_bytes=spec.num_bytes,
        sha256=spec.sha256,
        modality="multimodal",
    )

    # Verify shard reader round-trip preserves shapes & pixel values.
    mm_reader = MultimodalShardReader(staging / spec.path)
    assert mm_reader.num_docs == 2
    r0 = mm_reader.read_example(0)
    assert len(r0.images) == 2
    np.testing.assert_array_equal(r0.images[0], img_a)
    np.testing.assert_array_equal(r0.images[1], img_b)

    vision_cfg = VisionConfig(patch_size=16, merge_size=2, max_tokens=16)
    canvas_hw = (64, 64)  # stride=32 -> 2x2 grid = 4 tokens/image slot
    manifest = DatasetManifest("mm-test", stage=2, vocab_size=512, shards=(mm_spec,))

    loader = DeterministicMultimodalLoader(
        manifest=manifest,
        storage=storage,
        cache_dir=tmp_path / "mm_cache",
        batch_size=2,
        seq_len=16,
        img_placeholder_id=img_placeholder_id,
        img_row_break_id=img_row_break_id,
        vision_cfg=vision_cfg,
        max_images_per_seq=2,
        canvas_hw=canvas_hw,
        max_cached_shards=1,
    )
    batch = loader.next_batch()
    assert batch.images is not None
    assert batch.vision_slot_indices is not None
    assert batch.images.shape == (2, 2, 64, 64, 3)
    assert float(np.min(batch.images)) >= -1.0
    assert float(np.max(batch.images)) <= 1.0
    assert batch.vision_slot_indices.shape == (2, 16)

    # Row 0 should contain ex0:
    # [15, vis(0,0)->slot 0, vis(0,1)->slot 1, break, 16,
    #  vis(0,0)->slot 4, break, vis(1,0)->slot 6, break, 17, ...]
    row0_ids = batch.input_ids[0]
    row0_vis = batch.is_vision[0]
    row0_pos = batch.pos_ids[0]
    row0_mask = batch.loss_mask[0]
    row0_slots = batch.vision_slot_indices[0]

    assert row0_ids[0] == 15
    assert not row0_vis[0]
    np.testing.assert_array_equal(row0_pos[0], [0, 0])

    # img_a (1x2 grid in slot 0 of 2x2 canvas, offset by text_pos=1)
    assert row0_vis[1] and row0_vis[2]
    assert row0_mask[1] == 0.0 and row0_mask[2] == 0.0
    np.testing.assert_array_equal(row0_pos[1], [1, 1])
    np.testing.assert_array_equal(row0_pos[2], [1, 2])
    assert row0_slots[1] == 0
    assert row0_slots[2] == 1
    assert row0_ids[3] == img_row_break_id
    assert not row0_vis[3]
    np.testing.assert_array_equal(row0_pos[3], [1, 3])

    # Text token 16 (text_pos = 1 + max(1, 2) = 3)
    assert row0_ids[4] == 16
    assert not row0_vis[4]
    np.testing.assert_array_equal(row0_pos[4], [3, 3])

    # img_b (2x1 grid in slot 1 of 2x2 canvas, offset = 4, text_pos = 4)
    assert row0_vis[5]
    assert row0_mask[5] == 0.0
    np.testing.assert_array_equal(row0_pos[5], [4, 4])
    assert row0_slots[5] == 4
    assert row0_ids[6] == img_row_break_id
    assert not row0_vis[6]
    assert row0_vis[7]
    assert row0_mask[7] == 0.0
    np.testing.assert_array_equal(row0_pos[7], [5, 4])
    assert row0_slots[7] == 6
    assert row0_ids[8] == img_row_break_id
    assert not row0_vis[8]

    # Text token 17
    assert row0_ids[9] == 17
    assert not row0_vis[9]

    # Feed directly into LumenModel.__call__ and verify finite logits.
    cfg = _make_tiny_model_cfg(vision_cfg)
    model = LumenModel(cfg, rngs=nnx.Rngs(0))
    out = model(
        jnp.asarray(batch.input_ids),
        jnp.asarray(batch.pos_ids),
        jnp.asarray(batch.is_vision),
        doc_ids=jnp.asarray(batch.doc_ids),
        images=jnp.asarray(batch.images),
        vision_slot_indices=jnp.asarray(batch.vision_slot_indices),
    )
    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert bool(jnp.all(jnp.isfinite(out.logits)))
    assert out.mtp_logits is not None
    assert bool(jnp.all(jnp.isfinite(out.mtp_logits)))

    # Assert canvas_hw divisibility validation.
    with pytest.raises(ValueError, match="multiple"):
        DeterministicMultimodalLoader(
            manifest=manifest,
            storage=storage,
            cache_dir=tmp_path / "bad_mm_cache",
            batch_size=1,
            seq_len=16,
            img_placeholder_id=img_placeholder_id,
            img_row_break_id=img_row_break_id,
            vision_cfg=vision_cfg,
            canvas_hw=(50, 64),
        )

    # Confirm deterministic cursor restoration for multimodal loader too.
    saved = loader.get_cursor()
    b_next = loader.next_batch()
    loader_r = DeterministicMultimodalLoader(
        manifest=manifest,
        storage=storage,
        cache_dir=tmp_path / "mm_cache_r",
        batch_size=2,
        seq_len=16,
        img_placeholder_id=img_placeholder_id,
        img_row_break_id=img_row_break_id,
        vision_cfg=vision_cfg,
        max_images_per_seq=2,
        canvas_hw=canvas_hw,
        cursor=saved,
    )
    b_resumed = loader_r.next_batch()
    _assert_batches_equal(b_next, b_resumed)
    assert b_resumed.images is not None and b_next.images is not None
    np.testing.assert_array_equal(b_next.images, b_resumed.images)
    assert b_resumed.vision_slot_indices is not None and b_next.vision_slot_indices is not None
    np.testing.assert_array_equal(b_next.vision_slot_indices, b_resumed.vision_slot_indices)

    # Text token 17
    assert row0_ids[9] == 17
    assert not row0_vis[9]
    assert batch.doc_ids[0, 9] == 0

    # ex1 (4 text tokens, 0 images) packs cleanly into row 0 after ex0 with doc_id=1.
    np.testing.assert_array_equal(row0_ids[10:14], [21, 22, 23, 24])
    np.testing.assert_array_equal(batch.doc_ids[0, 10:14], [1, 1, 1, 1])
    assert not bool(np.any(row0_vis[10:]))
    np.testing.assert_array_equal(row0_mask[10:14], [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(row0_mask[14:], [0.0, 0.0])
    assert float(jax.device_get(jnp.sum(jnp.abs(out.logits)))) > 0.0
