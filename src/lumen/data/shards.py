"""Stage 1 text (.bin/.idx) and Stage 2 multimodal (.npz) shard writers and readers."""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np

from lumen.data.manifest import ShardSpec, normalize_license

_HASH_CHUNK_BYTES = 1024 * 1024


def _validate_shard_name(shard_name: str) -> str:
    if not shard_name or not shard_name.strip():
        raise ValueError("shard_name must not be empty")
    if "/" in shard_name or "\\" in shard_name or ".." in shard_name or "\x00" in shard_name:
        raise ValueError(f"Invalid shard_name: {shard_name!r}")
    return shard_name


def compute_sha256(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> None:
    """Verify that ``path`` matches ``expected_sha256`` (case-insensitive)."""
    expected = expected_sha256.strip().lower()
    actual = compute_sha256(path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )


def write_text_shard(
    docs: Sequence[Sequence[int]],
    out_dir: Path,
    shard_name: str,
    license_id: str,
    doc_utf8_bytes: Sequence[int] | None = None,
) -> ShardSpec:
    """Write a Stage 1 text shard (``<shard_name>.bin`` uint32 LE + ``.idx`` uint64 LE offsets)."""
    safe_name = _validate_shard_name(shard_name)
    norm_license = normalize_license(license_id)
    if doc_utf8_bytes is not None and len(doc_utf8_bytes) != len(docs):
        raise ValueError(
            f"doc_utf8_bytes length ({len(doc_utf8_bytes)}) must match docs length ({len(docs)})"
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    bin_path = out_path / f"{safe_name}.bin"
    idx_path = out_path / f"{safe_name}.idx"

    offsets = np.empty(len(docs) + 1, dtype="<u8")
    offsets[0] = 0
    total_tokens = 0
    chunks: list[np.ndarray] = []

    for i, doc in enumerate(docs):
        arr = np.asarray(doc, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"Document {i} must be 1D, got shape {arr.shape}")
        if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) > 0xFFFFFFFF):
            raise ValueError(f"Document {i} contains token IDs outside uint32 range")
        u32 = arr.astype("<u4")
        chunks.append(u32)
        total_tokens += int(u32.size)
        offsets[i + 1] = total_tokens

    flat = np.concatenate(chunks) if chunks else np.empty((0,), dtype="<u4")
    flat.tofile(bin_path)
    offsets.tofile(idx_path)

    sha256 = compute_sha256(bin_path)
    num_bytes = int(sum(doc_utf8_bytes)) if doc_utf8_bytes is not None else bin_path.stat().st_size

    return ShardSpec(
        name=safe_name,
        path=f"{safe_name}.bin",
        license=norm_license,
        num_tokens=total_tokens,
        num_docs=len(docs),
        num_bytes=num_bytes,
        sha256=sha256,
        idx_path=f"{safe_name}.idx",
        modality="text",
    )


class TextShardReader:
    """Random-access reader over a Stage 1 ``.bin`` / ``.idx`` text shard pair.

    Reads individual documents via positional file I/O rather than holding open
    memory maps so evicted shard files can always be unlinked cleanly on Windows.
    """

    def __init__(self, bin_path: Path, idx_path: Path) -> None:
        self.bin_path = Path(bin_path)
        self.idx_path = Path(idx_path)
        if not self.bin_path.is_file():
            raise FileNotFoundError(f"Text shard .bin not found: {self.bin_path}")
        if not self.idx_path.is_file():
            raise FileNotFoundError(f"Text shard .idx not found: {self.idx_path}")

        offsets = np.fromfile(self.idx_path, dtype="<u8")
        if offsets.size < 1 or int(offsets[0]) != 0:
            raise ValueError(f"Invalid offset table in {self.idx_path}")
        if offsets.size > 1 and bool(np.any(offsets[1:] < offsets[:-1])):
            raise ValueError(f"Non-monotonic offsets in {self.idx_path}")

        bin_size = self.bin_path.stat().st_size
        if bin_size % 4 != 0:
            raise ValueError(f"Text shard size ({bin_size}) is not a multiple of 4 bytes")
        num_tokens = bin_size // 4
        if int(offsets[-1]) != num_tokens:
            raise ValueError(
                f"Offset table final count ({int(offsets[-1])}) != .bin token count ({num_tokens})"
            )

        self._offsets = offsets

    @property
    def num_docs(self) -> int:
        return int(self._offsets.size - 1)

    def read_doc(self, doc_idx: int) -> np.ndarray:
        if doc_idx < 0 or doc_idx >= self.num_docs:
            raise IndexError(f"doc_idx {doc_idx} out of range [0, {self.num_docs})")
        start = int(self._offsets[doc_idx])
        end = int(self._offsets[doc_idx + 1])
        if end == start:
            return np.empty((0,), dtype=np.int32)
        with self.bin_path.open("rb") as fh:
            fh.seek(start * 4)
            raw = fh.read((end - start) * 4)
        return np.frombuffer(raw, dtype="<u4").astype(np.int32, copy=True)

    def close(self) -> None:
        """No-op hook for uniform reader lifecycle management."""

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True)
class MultimodalExample:
    """Single Stage 2 interleaved text-and-image example."""

    token_ids: np.ndarray
    images: list[np.ndarray]
    loss_mask: np.ndarray | None = None
    num_utf8_bytes: int = 0


def write_multimodal_shard(
    examples: Sequence[MultimodalExample],
    out_dir: Path,
    shard_name: str,
    license_id: str,
) -> ShardSpec:
    """Write a Stage 2 multimodal shard as an uncompressed ``<shard_name>.npz`` archive."""
    safe_name = _validate_shard_name(shard_name)
    norm_license = normalize_license(license_id)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    npz_path = out_path / f"{safe_name}.npz"

    token_offsets = np.empty(len(examples) + 1, dtype=np.uint64)
    image_offsets = np.empty(len(examples) + 1, dtype=np.uint64)
    utf8_bytes = np.empty(len(examples), dtype=np.int64)
    token_offsets[0] = 0
    image_offsets[0] = 0

    token_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []
    arrays: dict[str, np.ndarray] = {}

    total_tokens = 0
    total_images = 0

    for i, ex in enumerate(examples):
        toks = np.asarray(ex.token_ids, dtype=np.int64)
        if toks.ndim != 1:
            raise ValueError(f"Example {i} token_ids must be 1D, got shape {toks.shape}")
        if toks.size > 0 and (int(np.min(toks)) < 0 or int(np.max(toks)) > 0xFFFFFFFF):
            raise ValueError(f"Example {i} contains token IDs outside uint32 range")
        toks_u32 = toks.astype(np.uint32)

        if ex.loss_mask is None:
            mask = np.ones((toks_u32.size,), dtype=np.float32)
        else:
            mask = np.asarray(ex.loss_mask, dtype=np.float32)
            if mask.shape != toks_u32.shape:
                raise ValueError(
                    f"Example {i} loss_mask shape {mask.shape} != token_ids shape {toks_u32.shape}"
                )
            if not bool(np.all(np.isfinite(mask))):
                raise ValueError(f"Example {i} loss_mask must contain only finite values")

        token_chunks.append(toks_u32)
        mask_chunks.append(mask)
        total_tokens += int(toks_u32.size)
        token_offsets[i + 1] = total_tokens
        utf8_bytes[i] = int(ex.num_utf8_bytes)

        for img in ex.images:
            img_arr = np.asarray(img)
            if img_arr.ndim != 3 or img_arr.shape[2] != 3:
                raise ValueError(
                    f"Example {i} image must have shape (H, W, 3), got {img_arr.shape}"
                )
            if not np.issubdtype(img_arr.dtype, np.number) or not bool(np.all(np.isfinite(img_arr))):
                raise ValueError(
                    f"Example {i} image must contain only finite numeric values, "
                    f"got dtype={img_arr.dtype}"
                )
            if img_arr.dtype != np.uint8:
                img_arr = np.clip(img_arr, 0, 255).astype(np.uint8)
            arrays[f"img_{total_images}"] = img_arr
            total_images += 1
        image_offsets[i + 1] = total_images

    arrays["num_docs"] = np.asarray([len(examples)], dtype=np.int64)
    arrays["token_offsets"] = token_offsets
    arrays["image_offsets"] = image_offsets
    arrays["tokens"] = np.concatenate(token_chunks) if token_chunks else np.empty((0,), np.uint32)
    arrays["loss_masks"] = (
        np.concatenate(mask_chunks) if mask_chunks else np.empty((0,), np.float32)
    )
    arrays["num_utf8_bytes"] = utf8_bytes

    with zipfile.ZipFile(npz_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key, arr in arrays.items():
            with zf.open(f"{key}.npy", mode="w", force_zip64=True) as entry:
                np.save(entry, arr, allow_pickle=False)

    sha256 = compute_sha256(npz_path)
    total_utf8 = int(np.sum(utf8_bytes))
    num_bytes = total_utf8 if total_utf8 > 0 else npz_path.stat().st_size

    return ShardSpec(
        name=safe_name,
        path=f"{safe_name}.npz",
        license=norm_license,
        num_tokens=total_tokens,
        num_docs=len(examples),
        num_bytes=num_bytes,
        sha256=sha256,
        idx_path="",
        modality="multimodal",
    )


class MultimodalShardReader:
    """Lazy reader over a Stage 2 ``.npz`` multimodal shard.

    Only metadata and token/mask arrays are loaded at open time; image arrays
    (``img_{k}.npy``) are read on demand from the underlying ``ZipFile``.
    """

    def __init__(self, npz_path: Path) -> None:
        self.npz_path = Path(npz_path)
        if not self.npz_path.is_file():
            raise FileNotFoundError(f"Multimodal shard .npz not found: {self.npz_path}")

        self._zip: zipfile.ZipFile | None = zipfile.ZipFile(self.npz_path, mode="r")
        try:
            self._num_docs = int(self._read_array("num_docs")[0])
            self._token_offsets = np.asarray(self._read_array("token_offsets"), dtype=np.uint64)
            self._image_offsets = np.asarray(self._read_array("image_offsets"), dtype=np.uint64)
            self._tokens = np.asarray(self._read_array("tokens"), dtype=np.uint32)
            self._loss_masks = np.asarray(self._read_array("loss_masks"), dtype=np.float32)
            self._num_utf8_bytes = np.asarray(self._read_array("num_utf8_bytes"), dtype=np.int64)
        except BaseException:
            self.close()
            raise

    def _read_array(self, name: str) -> np.ndarray:
        if self._zip is None:
            raise ValueError("MultimodalShardReader is closed")
        raw = self._zip.read(f"{name}.npy")
        return np.asarray(np.load(io.BytesIO(raw), allow_pickle=False))

    @property
    def num_docs(self) -> int:
        return self._num_docs

    def read_example(self, idx: int) -> MultimodalExample:
        if idx < 0 or idx >= self._num_docs:
            raise IndexError(f"example idx {idx} out of range [0, {self._num_docs})")
        if self._zip is None:
            raise ValueError("MultimodalShardReader is closed")
        t_start = int(self._token_offsets[idx])
        t_end = int(self._token_offsets[idx + 1])
        i_start = int(self._image_offsets[idx])
        i_end = int(self._image_offsets[idx + 1])
        images = [
            np.asarray(self._read_array(f"img_{k}"), dtype=np.uint8)
            for k in range(i_start, i_end)
        ]
        return MultimodalExample(
            token_ids=self._tokens[t_start:t_end].astype(np.int32, copy=True),
            images=images,
            loss_mask=self._loss_masks[t_start:t_end].copy(),
            num_utf8_bytes=int(self._num_utf8_bytes[idx]),
        )

    def close(self) -> None:
        """Close the underlying ZipFile handle so the shard can be unlinked on Windows."""
        if self._zip is not None:
            self._zip.close()
            self._zip = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
