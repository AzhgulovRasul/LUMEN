"""Deterministic resumable Stage 1 text and Stage 2 multimodal sharded data loaders."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from lumen.config import VisionConfig
from lumen.data.manifest import DatasetManifest, ShardSpec, validate_manifest
from lumen.data.shards import (
    MultimodalExample,
    MultimodalShardReader,
    TextShardReader,
    verify_sha256,
)
from lumen.model.vision import preprocess_image
from lumen.storage.base import StorageBackend, normalize_remote_path


@dataclass
class DataCursor:
    """Serializable exact streaming position across epochs, shards, docs, and token offsets."""

    shard_idx: int = 0
    doc_idx: int = 0
    token_offset: int = 0
    epoch: int = 0
    samples_emitted: int = 0

    def __post_init__(self) -> None:
        for field_name in ("shard_idx", "doc_idx", "token_offset", "epoch", "samples_emitted"):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"DataCursor.{field_name} must be a non-negative int, got {val!r}")

    def to_dict(self) -> dict[str, int]:
        return {
            "shard_idx": int(self.shard_idx),
            "doc_idx": int(self.doc_idx),
            "token_offset": int(self.token_offset),
            "epoch": int(self.epoch),
            "samples_emitted": int(self.samples_emitted),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DataCursor:
        def _req_int(key: str) -> int:
            if key not in d:
                raise ValueError(f"Missing DataCursor field {key!r}")
            val = d[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(f"DataCursor.{key} must be an int, got {val!r}")
            return val

        return cls(
            shard_idx=_req_int("shard_idx"),
            doc_idx=_req_int("doc_idx"),
            token_offset=_req_int("token_offset"),
            epoch=_req_int("epoch"),
            samples_emitted=_req_int("samples_emitted"),
        )


@dataclass(frozen=True)
class PackedBatch:
    """Packed static-shape training batch consumed by ``LumenModel`` and ``make_train_step``."""

    input_ids: np.ndarray
    pos_ids: np.ndarray
    is_vision: np.ndarray
    targets: np.ndarray
    loss_mask: np.ndarray
    doc_ids: np.ndarray
    images: np.ndarray | None = None
    vision_slot_indices: np.ndarray | None = None
    num_utf8_bytes: int = 0


def _local_path_for_remote(cache_dir: Path, remote_path: str) -> Path:
    norm = normalize_remote_path(remote_path)
    return cache_dir / Path(*norm.split("/"))


def _prune_empty_parents(path: Path, stop_at: Path) -> None:
    parent = path.parent
    stop_resolved = stop_at.resolve()
    while parent.resolve() != stop_resolved:
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


class _BaseShardCache:
    """Bounded LRU local disk cache backed by a :class:`StorageBackend`."""

    def __init__(
        self,
        shards: tuple[ShardSpec, ...],
        storage: StorageBackend,
        cache_dir: Path,
        max_cached_shards: int,
    ) -> None:
        if max_cached_shards < 1:
            raise ValueError(f"max_cached_shards must be >= 1, got {max_cached_shards}")
        self._shards = shards
        self._storage = storage
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._max_cached_shards = max_cached_shards
        self._entries: OrderedDict[
            int, tuple[TextShardReader | MultimodalShardReader, tuple[Path, ...]]
        ] = OrderedDict()

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self._max_cached_shards:
            _, (reader, paths) = self._entries.popitem(last=False)
            reader.close()
            for file_path in paths:
                file_path.unlink(missing_ok=True)
                _prune_empty_parents(file_path, self._cache_dir)

    def get_text(self, shard_idx: int) -> TextShardReader:
        if shard_idx in self._entries:
            self._entries.move_to_end(shard_idx)
            reader, _ = self._entries[shard_idx]
            if not isinstance(reader, TextShardReader):
                raise TypeError(f"Cached shard {shard_idx} is not a TextShardReader")
            return reader

        spec = self._shards[shard_idx]
        if not spec.idx_path:
            raise ValueError(f"Text shard {spec.name!r} is missing idx_path")

        local_bin = _local_path_for_remote(self._cache_dir, spec.path)
        local_idx = _local_path_for_remote(self._cache_dir, spec.idx_path)
        self._storage.download_file(spec.path, local_bin)
        if spec.sha256:
            try:
                verify_sha256(local_bin, spec.sha256)
            except BaseException:
                local_bin.unlink(missing_ok=True)
                raise
        self._storage.download_file(spec.idx_path, local_idx)

        reader_obj = TextShardReader(local_bin, local_idx)
        self._entries[shard_idx] = (reader_obj, (local_bin, local_idx))
        self._evict_if_needed()
        return reader_obj

    def get_multimodal(self, shard_idx: int) -> MultimodalShardReader:
        if shard_idx in self._entries:
            self._entries.move_to_end(shard_idx)
            reader, _ = self._entries[shard_idx]
            if not isinstance(reader, MultimodalShardReader):
                raise TypeError(f"Cached shard {shard_idx} is not a MultimodalShardReader")
            return reader

        spec = self._shards[shard_idx]
        local_npz = _local_path_for_remote(self._cache_dir, spec.path)
        self._storage.download_file(spec.path, local_npz)
        if spec.sha256:
            try:
                verify_sha256(local_npz, spec.sha256)
            except BaseException:
                local_npz.unlink(missing_ok=True)
                raise

        reader_obj = MultimodalShardReader(local_npz)
        self._entries[shard_idx] = (reader_obj, (local_npz,))
        self._evict_if_needed()
        return reader_obj


class DeterministicTextLoader:
    """Deterministic, resumable Stage 1 text loader emitting packed ``(B, T)`` batches."""

    def __init__(
        self,
        manifest: DatasetManifest,
        storage: StorageBackend,
        cache_dir: Path,
        batch_size: int,
        seq_len: int,
        max_cached_shards: int = 2,
        cursor: DataCursor | None = None,
    ) -> None:
        validate_manifest(manifest)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        for spec in manifest.shards:
            if spec.modality != "text":
                raise ValueError(
                    f"DeterministicTextLoader requires text shards, got {spec.modality!r} "
                    f"for shard {spec.name!r}"
                )

        self.manifest = manifest
        self.batch_size = batch_size
        self.seq_len = seq_len
        self._cache = _BaseShardCache(
            shards=manifest.shards,
            storage=storage,
            cache_dir=cache_dir,
            max_cached_shards=max_cached_shards,
        )
        self._cursor = DataCursor()
        if cursor is not None:
            self.set_cursor(cursor)

    def get_cursor(self) -> DataCursor:
        return DataCursor(**self._cursor.to_dict())

    def set_cursor(self, cursor: DataCursor) -> None:
        if cursor.shard_idx >= len(self.manifest.shards):
            raise ValueError(
                f"cursor.shard_idx ({cursor.shard_idx}) out of range "
                f"[0, {len(self.manifest.shards)})"
            )
        self._cursor = DataCursor(**cursor.to_dict())

    def _advance_to_valid_doc(self) -> tuple[TextShardReader, np.ndarray]:
        num_shards = len(self.manifest.shards)
        shards_checked = 0
        while True:
            reader = self._cache.get_text(self._cursor.shard_idx)
            if self._cursor.doc_idx >= reader.num_docs:
                self._cursor.shard_idx += 1
                self._cursor.doc_idx = 0
                self._cursor.token_offset = 0
                shards_checked += 1
                if self._cursor.shard_idx >= num_shards:
                    self._cursor.shard_idx = 0
                    self._cursor.epoch += 1
                if shards_checked > num_shards and self._cursor.doc_idx == 0:
                    raise ValueError("Dataset manifest contains no non-empty documents")
                continue

            doc = reader.read_doc(self._cursor.doc_idx)
            if self._cursor.token_offset >= int(doc.size):
                self._cursor.doc_idx += 1
                self._cursor.token_offset = 0
                continue
            return reader, doc

    def next_batch(self) -> PackedBatch:
        input_ids = np.zeros((self.batch_size, self.seq_len), dtype=np.int32)
        pos_ids = np.zeros((self.batch_size, self.seq_len, 2), dtype=np.int32)
        doc_ids = np.zeros((self.batch_size, self.seq_len), dtype=np.int32)
        loss_mask = np.ones((self.batch_size, self.seq_len), dtype=np.float32)
        is_vision = np.zeros((self.batch_size, self.seq_len), dtype=np.bool_)
        total_utf8_bytes = 0.0

        for row in range(self.batch_size):
            col = 0
            local_doc_id = 0
            while col < self.seq_len:
                _, doc = self._advance_to_valid_doc()
                spec = self.manifest.shards[self._cursor.shard_idx]
                offset = self._cursor.token_offset
                remaining_doc = int(doc.size) - offset
                take = min(remaining_doc, self.seq_len - col)

                input_ids[row, col : col + take] = doc[offset : offset + take]
                positions = np.arange(offset, offset + take, dtype=np.int32)
                pos_ids[row, col : col + take, 0] = positions
                pos_ids[row, col : col + take, 1] = positions
                doc_ids[row, col : col + take] = local_doc_id

                if spec.num_tokens > 0 and spec.num_bytes > 0:
                    total_utf8_bytes += take * (spec.num_bytes / spec.num_tokens)

                col += take
                self._cursor.token_offset += take
                if self._cursor.token_offset >= int(doc.size):
                    self._cursor.doc_idx += 1
                    self._cursor.token_offset = 0
                    local_doc_id += 1

        # Normalize cursor to the canonical start of the next readable token/epoch.
        self._advance_to_valid_doc()
        self._cursor.samples_emitted += self.batch_size

        return PackedBatch(
            input_ids=input_ids,
            pos_ids=pos_ids,
            is_vision=is_vision,
            targets=input_ids.copy(),
            loss_mask=loss_mask,
            doc_ids=doc_ids,
            num_utf8_bytes=round(total_utf8_bytes),
        )


def _fit_image_to_canvas(image_hwc: np.ndarray, canvas_hw: tuple[int, int]) -> np.ndarray:
    """Proportionally downscale ``image_hwc`` if it exceeds ``canvas_hw``."""
    h, w, c = image_hwc.shape
    canvas_h, canvas_w = canvas_hw
    if h <= canvas_h and w <= canvas_w:
        return image_hwc
    scale = min(canvas_h / h, canvas_w / w)
    new_h = max(1, min(canvas_h, math.floor(h * scale)))
    new_w = max(1, min(canvas_w, math.floor(w * scale)))
    resized = jax.image.resize(
        jnp.asarray(image_hwc, dtype=jnp.float32),
        (new_h, new_w, c),
        method="bilinear",
    )
    if np.issubdtype(image_hwc.dtype, np.integer):
        return np.clip(np.asarray(resized), 0.0, 255.0).astype(np.uint8)
    return np.asarray(resized, dtype=np.float32)


@dataclass(frozen=True)
class _ExpandedExample:
    token_ids: np.ndarray
    pos_ids: np.ndarray
    is_vision: np.ndarray
    loss_mask: np.ndarray
    vision_slot_indices: np.ndarray
    canvases: list[np.ndarray]
    num_utf8_bytes: int


class DeterministicMultimodalLoader:
    """Deterministic Stage 2 multimodal loader emitting 2D-MRoPE packed batches with canvases."""

    def __init__(
        self,
        manifest: DatasetManifest,
        storage: StorageBackend,
        cache_dir: Path,
        batch_size: int,
        seq_len: int,
        img_placeholder_id: int,
        img_row_break_id: int,
        vision_cfg: VisionConfig,
        max_images_per_seq: int = 2,
        canvas_hw: tuple[int, int] = (256, 256),
        max_cached_shards: int = 2,
        cursor: DataCursor | None = None,
    ) -> None:
        validate_manifest(manifest)
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if max_images_per_seq < 1:
            raise ValueError(f"max_images_per_seq must be >= 1, got {max_images_per_seq}")

        stride = vision_cfg.patch_size * vision_cfg.merge_size
        canvas_h, canvas_w = canvas_hw
        if canvas_h <= 0 or canvas_w <= 0 or canvas_h % stride != 0 or canvas_w % stride != 0:
            raise ValueError(
                f"canvas_hw {canvas_hw} must be positive multiples of "
                f"patch_size * merge_size ({stride})"
            )

        for spec in manifest.shards:
            if spec.modality != "multimodal":
                raise ValueError(
                    f"DeterministicMultimodalLoader requires multimodal shards, "
                    f"got {spec.modality!r} for shard {spec.name!r}"
                )

        self.manifest = manifest
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.img_placeholder_id = img_placeholder_id
        self.img_row_break_id = img_row_break_id
        self.vision_cfg = vision_cfg
        self.max_images_per_seq = max_images_per_seq
        self.canvas_hw = canvas_hw
        self._stride = stride
        self._grid_h = canvas_h // stride
        self._grid_w = canvas_w // stride
        self._tokens_per_img = self._grid_h * self._grid_w
        self._cache = _BaseShardCache(
            shards=manifest.shards,
            storage=storage,
            cache_dir=cache_dir,
            max_cached_shards=max_cached_shards,
        )
        self._cursor = DataCursor()
        if cursor is not None:
            self.set_cursor(cursor)

    def get_cursor(self) -> DataCursor:
        return DataCursor(**self._cursor.to_dict())

    def set_cursor(self, cursor: DataCursor) -> None:
        if cursor.shard_idx >= len(self.manifest.shards):
            raise ValueError(
                f"cursor.shard_idx ({cursor.shard_idx}) out of range "
                f"[0, {len(self.manifest.shards)})"
            )
        self._cursor = DataCursor(**cursor.to_dict())

    def _advance_to_valid_example(self) -> MultimodalExample:
        num_shards = len(self.manifest.shards)
        shards_checked = 0
        while True:
            reader = self._cache.get_multimodal(self._cursor.shard_idx)
            if self._cursor.doc_idx >= reader.num_docs:
                self._cursor.shard_idx += 1
                self._cursor.doc_idx = 0
                self._cursor.token_offset = 0
                shards_checked += 1
                if self._cursor.shard_idx >= num_shards:
                    self._cursor.shard_idx = 0
                    self._cursor.epoch += 1
                if shards_checked > num_shards and self._cursor.doc_idx == 0:
                    raise ValueError("Dataset manifest contains no non-empty multimodal examples")
                continue

            example = reader.read_example(self._cursor.doc_idx)
            if int(example.token_ids.size) == 0:
                self._cursor.doc_idx += 1
                self._cursor.token_offset = 0
                continue
            return example

    def _expand_example(self, example: MultimodalExample, base_img_slot: int) -> _ExpandedExample:
        canvas_h, canvas_w = self.canvas_hw
        tokens: list[int] = []
        pos_list: list[tuple[int, int]] = []
        is_vis_list: list[bool] = []
        mask_list: list[float] = []
        slot_list: list[int] = []
        canvases: list[np.ndarray] = []

        ex_mask = (
            example.loss_mask
            if example.loss_mask is not None
            else np.ones((example.token_ids.size,), dtype=np.float32)
        )

        text_pos = 0
        img_ptr = 0
        max_tokens = min(self.vision_cfg.max_tokens, self._tokens_per_img)

        for i, tok_raw in enumerate(example.token_ids.tolist()):
            tok = int(tok_raw)
            if (
                tok == self.img_placeholder_id
                and img_ptr < len(example.images)
                and (base_img_slot + len(canvases)) < self.max_images_per_seq
            ):
                fitted = _fit_image_to_canvas(example.images[img_ptr], self.canvas_hw)
                pre = preprocess_image(
                    fitted,
                    patch_size=self.vision_cfg.patch_size,
                    merge_size=self.vision_cfg.merge_size,
                    max_tokens=max_tokens,
                )
                pre_np = np.asarray(pre.pixels, dtype=np.float32)
                gh, gw = pre.grid_hw
                canvas = np.zeros((canvas_h, canvas_w, self.vision_cfg.in_channels), np.float32)
                ph, pw, _ = pre_np.shape
                canvas[:ph, :pw, :] = pre_np

                slot_base = (base_img_slot + len(canvases)) * self._tokens_per_img
                canvases.append(canvas)

                for r in range(gh):
                    for c in range(gw):
                        tokens.append(self.img_placeholder_id)
                        pos_list.append((text_pos + r, text_pos + c))
                        is_vis_list.append(True)
                        mask_list.append(0.0)
                        slot_list.append(slot_base + r * self._grid_w + c)

                    tokens.append(self.img_row_break_id)
                    pos_list.append((text_pos + r, text_pos + gw))
                    is_vis_list.append(False)
                    mask_list.append(0.0)
                    slot_list.append(0)

                text_pos += max(gh, gw)
                img_ptr += 1
            else:
                tokens.append(tok)
                pos_list.append((text_pos, text_pos))
                is_vis_list.append(False)
                mask_list.append(float(ex_mask[i]))
                slot_list.append(0)
                text_pos += 1

        return _ExpandedExample(
            token_ids=np.asarray(tokens, dtype=np.int32),
            pos_ids=np.asarray(pos_list, dtype=np.int32),
            is_vision=np.asarray(is_vis_list, dtype=np.bool_),
            loss_mask=np.asarray(mask_list, dtype=np.float32),
            vision_slot_indices=np.asarray(slot_list, dtype=np.int32),
            canvases=canvases,
            num_utf8_bytes=example.num_utf8_bytes,
        )

    def next_batch(self) -> PackedBatch:
        canvas_h, canvas_w = self.canvas_hw
        input_ids = np.zeros((self.batch_size, self.seq_len), dtype=np.int32)
        pos_ids = np.zeros((self.batch_size, self.seq_len, 2), dtype=np.int32)
        is_vision = np.zeros((self.batch_size, self.seq_len), dtype=np.bool_)
        loss_mask = np.zeros((self.batch_size, self.seq_len), dtype=np.float32)
        doc_ids = np.zeros((self.batch_size, self.seq_len), dtype=np.int32)
        images = np.zeros(
            (self.batch_size, self.max_images_per_seq, canvas_h, canvas_w,
             self.vision_cfg.in_channels),
            dtype=np.float32,
        )
        vision_slot_indices = np.zeros((self.batch_size, self.seq_len), dtype=np.int32)
        total_utf8_bytes = 0

        for row in range(self.batch_size):
            col = 0
            local_doc_id = 0
            img_slot = 0

            while col < self.seq_len:
                example = self._advance_to_valid_example()
                # Check if packing this example into the current row would overflow token or
                # image-slot budgets; if so, leave padding and start it cleanly in the next row.
                if col > 0 and img_slot + len(example.images) > self.max_images_per_seq:
                    doc_ids[row, col:] = local_doc_id
                    break

                expanded = self._expand_example(example, base_img_slot=img_slot)
                length = int(expanded.token_ids.size)
                if col > 0 and length > (self.seq_len - col):
                    doc_ids[row, col:] = local_doc_id
                    break

                take = min(length, self.seq_len - col)
                input_ids[row, col : col + take] = expanded.token_ids[:take]
                pos_ids[row, col : col + take] = expanded.pos_ids[:take]
                is_vision[row, col : col + take] = expanded.is_vision[:take]
                loss_mask[row, col : col + take] = expanded.loss_mask[:take]
                vision_slot_indices[row, col : col + take] = expanded.vision_slot_indices[:take]
                doc_ids[row, col : col + take] = local_doc_id

                for canvas in expanded.canvases:
                    if img_slot < self.max_images_per_seq:
                        images[row, img_slot] = canvas
                        img_slot += 1

                total_utf8_bytes += expanded.num_utf8_bytes
                col += take
                self._cursor.doc_idx += 1
                self._cursor.token_offset = 0
                local_doc_id += 1

        self._advance_to_valid_example()
        self._cursor.samples_emitted += self.batch_size

        return PackedBatch(
            input_ids=input_ids,
            pos_ids=pos_ids,
            is_vision=is_vision,
            targets=input_ids.copy(),
            loss_mask=loss_mask,
            doc_ids=doc_ids,
            images=images,
            vision_slot_indices=vision_slot_indices,
            num_utf8_bytes=total_utf8_bytes,
        )
