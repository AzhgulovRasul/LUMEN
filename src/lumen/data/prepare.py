"""Streaming permissive-license corpus sharding pipelines for Stage 1 and Stage 2."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from lumen.data.manifest import (
    DatasetManifest,
    ShardSpec,
    normalize_license,
    save_manifest,
)
from lumen.data.shards import MultimodalExample, write_multimodal_shard, write_text_shard
from lumen.storage.base import StorageBackend, normalize_remote_path
from lumen.tokenizer.bpe import LumenTokenizer


def _join_remote_path(norm_prefix: str, filename: str) -> str:
    if not norm_prefix:
        return normalize_remote_path(filename)
    return normalize_remote_path(f"{norm_prefix}/{filename}")


def _validate_common_args(
    inputs: Sequence[Path],
    dataset_name: str,
    license_id: str,
    stage: int,
    remote_prefix: str,
) -> tuple[str, str]:
    norm_license = normalize_license(license_id)
    if not dataset_name or not dataset_name.strip():
        raise ValueError("dataset_name must not be empty")
    if stage < 1:
        raise ValueError(f"stage must be >= 1, got {stage}")
    if not inputs:
        raise ValueError("inputs must not be empty")
    norm_prefix = normalize_remote_path(remote_prefix) if remote_prefix else ""
    return norm_license, norm_prefix


def iter_text_documents(
    inputs: Sequence[Path],
    text_field: str = "text",
) -> Iterator[str]:
    """Stream text documents from ``.jsonl`` records or non-empty lines of plain text files."""
    for raw_path in inputs:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
        if path.suffix.lower() == ".jsonl":
            with path.open("r", encoding="utf-8") as fh:
                for line_no, line in enumerate(fh, start=1):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise TypeError(
                            f"{path}:{line_no}: expected JSON object, got {type(record).__name__}"
                        )
                    if text_field not in record:
                        raise KeyError(f"{path}:{line_no}: missing field {text_field!r}")
                    text = record[text_field]
                    if not isinstance(text, str):
                        raise TypeError(
                            f"{path}:{line_no}: field {text_field!r} must be a string, "
                            f"got {type(text).__name__}"
                        )
                    yield text
        else:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    yield line.rstrip("\r\n")


def _resolve_safe_image_path(base_dir: Path, raw_rel: str, context: str) -> Path:
    if "\x00" in raw_rel or not raw_rel.strip():
        raise ValueError(f"{context}: invalid image path {raw_rel!r}")
    candidate = Path(raw_rel)
    if (
        candidate.is_absolute()
        or bool(candidate.drive)
        or bool(candidate.root)
        or raw_rel.startswith(("/", "\\"))
    ):
        raise ValueError(f"{context}: image path must be relative, got {raw_rel!r}")
    resolved = (base_dir / candidate).resolve()
    if not resolved.is_relative_to(base_dir):
        raise ValueError(
            f"{context}: image path {raw_rel!r} escapes JSONL directory {base_dir}"
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"{context}: image file not found: {resolved}")
    return resolved


def _upload_outputs(
    storage: StorageBackend,
    out_dir: Path,
    local_filenames: Sequence[str],
    remote_prefix: str,
) -> None:
    for filename in local_filenames:
        storage.upload_file(out_dir / filename, _join_remote_path(remote_prefix, filename))
    storage.upload_file(
        out_dir / "manifest.json",
        _join_remote_path(remote_prefix, "manifest.json"),
    )


def prepare_text_shards(
    inputs: Sequence[Path],
    out_dir: Path,
    tokenizer: LumenTokenizer,
    *,
    dataset_name: str,
    license_id: str,
    tokens_per_shard: int = 50_000_000,
    text_field: str = "text",
    stage: int = 1,
    remote_prefix: str = "",
    storage: StorageBackend | None = None,
) -> DatasetManifest:
    """Tokenize and shard text inputs into Stage 1 ``.bin``/``.idx`` files + ``manifest.json``."""
    norm_license, norm_prefix = _validate_common_args(
        inputs, dataset_name, license_id, stage, remote_prefix
    )
    if tokens_per_shard <= 0:
        raise ValueError(f"tokens_per_shard must be > 0, got {tokens_per_shard}")

    out_path = Path(out_dir)
    specs: list[ShardSpec] = []
    local_files: list[str] = []
    buf_docs: list[list[int]] = []
    buf_bytes: list[int] = []
    buf_tokens = 0
    shard_idx = 0

    def _flush() -> None:
        nonlocal buf_docs, buf_bytes, buf_tokens, shard_idx
        if not buf_docs:
            return
        shard_name = f"shard_{shard_idx:05d}"
        spec = write_text_shard(
            buf_docs,
            out_path,
            shard_name,
            norm_license,
            doc_utf8_bytes=buf_bytes,
        )
        local_files.extend([spec.path, spec.idx_path])
        if norm_prefix:
            spec = replace(
                spec,
                path=_join_remote_path(norm_prefix, spec.path),
                idx_path=_join_remote_path(norm_prefix, spec.idx_path),
            )
        specs.append(spec)
        buf_docs = []
        buf_bytes = []
        buf_tokens = 0
        shard_idx += 1

    for text in iter_text_documents(inputs, text_field=text_field):
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        buf_docs.append(ids)
        buf_bytes.append(len(text.encode("utf-8")))
        buf_tokens += len(ids)
        if buf_tokens >= tokens_per_shard:
            _flush()

    _flush()
    if not specs:
        raise ValueError("No text documents found in inputs")

    manifest = DatasetManifest(
        dataset_name=dataset_name,
        stage=stage,
        vocab_size=tokenizer.vocab_size,
        shards=tuple(specs),
    )
    save_manifest(manifest, out_path / "manifest.json")

    if storage is not None:
        _upload_outputs(storage, out_path, local_files, norm_prefix)

    return manifest


def prepare_multimodal_shards(
    jsonl_inputs: Sequence[Path],
    out_dir: Path,
    tokenizer: LumenTokenizer,
    *,
    dataset_name: str,
    license_id: str,
    examples_per_shard: int = 4096,
    stage: int = 2,
    remote_prefix: str = "",
    storage: StorageBackend | None = None,
) -> DatasetManifest:
    """Tokenize and shard multimodal JSONL inputs into Stage 2 ``.npz`` files + ``manifest.json``."""
    norm_license, norm_prefix = _validate_common_args(
        jsonl_inputs, dataset_name, license_id, stage, remote_prefix
    )
    if examples_per_shard <= 0:
        raise ValueError(f"examples_per_shard must be > 0, got {examples_per_shard}")

    img_start_id = tokenizer.special_token_id("<|img_start|>")
    out_path = Path(out_dir)
    specs: list[ShardSpec] = []
    local_files: list[str] = []
    buf: list[MultimodalExample] = []
    shard_idx = 0

    def _flush() -> None:
        nonlocal buf, shard_idx
        if not buf:
            return
        shard_name = f"shard_{shard_idx:05d}"
        spec = write_multimodal_shard(buf, out_path, shard_name, norm_license)
        local_files.append(spec.path)
        if norm_prefix:
            spec = replace(spec, path=_join_remote_path(norm_prefix, spec.path))
        specs.append(spec)
        buf = []
        shard_idx += 1

    for raw_path in jsonl_inputs:
        jsonl_path = Path(raw_path)
        if not jsonl_path.is_file():
            raise FileNotFoundError(f"Input JSONL file not found: {jsonl_path}")
        base_dir = jsonl_path.resolve().parent

        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                ctx = f"{jsonl_path}:{line_no}"
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise TypeError(f"{ctx}: expected JSON object, got {type(record).__name__}")
                if "text" not in record or not isinstance(record["text"], str):
                    raise ValueError(f"{ctx}: field 'text' must be a string")
                raw_images = record.get("images")
                if not isinstance(raw_images, list) or not all(
                    isinstance(item, str) for item in raw_images
                ):
                    raise ValueError(f"{ctx}: field 'images' must be a list of path strings")

                text = record["text"]
                images: list[np.ndarray] = []
                for img_rel in raw_images:
                    resolved = _resolve_safe_image_path(base_dir, img_rel, ctx)
                    loaded = np.load(resolved, allow_pickle=False)
                    if not isinstance(loaded, np.ndarray):
                        close_fn = getattr(loaded, "close", None)
                        if callable(close_fn):
                            close_fn()
                        raise TypeError(
                            f"{ctx}: expected .npy ndarray in {resolved}, "
                            f"got {type(loaded).__name__}"
                        )
                    if not np.issubdtype(loaded.dtype, np.number) or not bool(
                        np.all(np.isfinite(loaded))
                    ):
                        raise ValueError(
                            f"{ctx}: image {img_rel!r} must contain only finite numeric values, "
                            f"got dtype={loaded.dtype}"
                        )
                    images.append(loaded)

                token_arr = np.asarray(
                    tokenizer.encode(text, add_bos=True, add_eos=True),
                    dtype=np.int32,
                )
                raw_mask = record.get("loss_mask")
                if raw_mask is None:
                    loss_mask = np.ones((token_arr.size,), dtype=np.float32)
                    loss_mask[token_arr == img_start_id] = 0.0
                else:
                    if not isinstance(raw_mask, list) or any(
                        isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_mask
                    ):
                        raise ValueError(f"{ctx}: field 'loss_mask' must be a list of numbers")
                    loss_mask = np.asarray(raw_mask, dtype=np.float32)
                    if loss_mask.shape != token_arr.shape:
                        raise ValueError(
                            f"{ctx}: loss_mask length ({loss_mask.size}) != "
                            f"token_ids length ({token_arr.size})"
                        )
                    if not bool(np.all(np.isfinite(loss_mask))):
                        raise ValueError(
                            f"{ctx}: field 'loss_mask' must contain only finite values"
                        )

                buf.append(
                    MultimodalExample(
                        token_ids=token_arr,
                        images=images,
                        loss_mask=loss_mask,
                        num_utf8_bytes=len(text.encode("utf-8")),
                    )
                )
                if len(buf) >= examples_per_shard:
                    _flush()

    _flush()
    if not specs:
        raise ValueError("No multimodal examples found in jsonl_inputs")

    manifest = DatasetManifest(
        dataset_name=dataset_name,
        stage=stage,
        vocab_size=tokenizer.vocab_size,
        shards=tuple(specs),
    )
    save_manifest(manifest, out_path / "manifest.json")

    if storage is not None:
        _upload_outputs(storage, out_path, local_files, norm_prefix)

    return manifest
