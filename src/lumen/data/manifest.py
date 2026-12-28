"""Permissive-license dataset manifest schema, validation, and JSON serialization."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast

from lumen.storage.base import normalize_remote_path

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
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
)

_VALID_MODALITIES: frozenset[str] = frozenset({"text", "multimodal"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def normalize_license(license_id: str) -> str:
    """Normalize and validate a shard license identifier against :data:`ALLOWED_LICENSES`."""
    if not isinstance(license_id, str):
        raise ValueError(f"license must be a string, got {type(license_id).__name__}")
    norm = license_id.strip().lower()
    if not norm:
        raise ValueError("Shard license must not be empty or missing")
    if norm not in ALLOWED_LICENSES:
        raise ValueError(
            f"Non-permissive license {license_id!r} (normalized {norm!r}); "
            f"allowed licenses are {sorted(ALLOWED_LICENSES)}"
        )
    return norm


@dataclass(frozen=True)
class ShardSpec:
    """Metadata describing a single text or multimodal dataset shard."""

    name: str
    path: str
    license: str
    num_tokens: int
    num_docs: int
    num_bytes: int
    sha256: str = ""
    idx_path: str = ""
    modality: Literal["text", "multimodal"] = "text"


@dataclass(frozen=True)
class DatasetManifest:
    """Validated collection of dataset shards for a given training stage."""

    dataset_name: str
    stage: int
    vocab_size: int
    shards: tuple[ShardSpec, ...]


def validate_manifest(manifest: DatasetManifest) -> None:
    """Validate manifest metadata, remote paths, checksums, and strict permissive licenses."""
    if not manifest.dataset_name or not manifest.dataset_name.strip():
        raise ValueError("manifest.dataset_name must not be empty")
    if manifest.stage < 1:
        raise ValueError(f"manifest.stage must be >= 1, got {manifest.stage}")
    if manifest.vocab_size <= 0:
        raise ValueError(f"manifest.vocab_size must be positive, got {manifest.vocab_size}")
    if not manifest.shards:
        raise ValueError("manifest.shards must not be empty")

    seen_names: set[str] = set()
    for shard in manifest.shards:
        if not shard.name or not shard.name.strip():
            raise ValueError("Shard name must not be empty")
        if shard.name in seen_names:
            raise ValueError(f"Duplicate shard name in manifest: {shard.name!r}")
        seen_names.add(shard.name)

        normalize_remote_path(shard.path)
        if shard.idx_path:
            normalize_remote_path(shard.idx_path)

        normalize_license(shard.license)

        if shard.modality not in _VALID_MODALITIES:
            raise ValueError(
                f"Shard {shard.name!r} has invalid modality {shard.modality!r}; "
                f"expected one of {sorted(_VALID_MODALITIES)}"
            )
        if shard.num_tokens < 0:
            raise ValueError(f"Shard {shard.name!r} num_tokens must be >= 0, got {shard.num_tokens}")
        if shard.num_docs < 0:
            raise ValueError(f"Shard {shard.name!r} num_docs must be >= 0, got {shard.num_docs}")
        if shard.num_bytes < 0:
            raise ValueError(f"Shard {shard.name!r} num_bytes must be >= 0, got {shard.num_bytes}")

        if shard.sha256:
            sha_norm = shard.sha256.strip().lower()
            if not _SHA256_RE.match(sha_norm):
                raise ValueError(
                    f"Shard {shard.name!r} has invalid SHA-256 digest {shard.sha256!r}"
                )


def save_manifest(manifest: DatasetManifest, path: Path) -> None:
    """Validate and serialize ``manifest`` as formatted UTF-8 JSON."""
    validate_manifest(manifest)
    normalized_shards = [
        {
            **asdict(shard),
            "license": normalize_license(shard.license),
            "sha256": shard.sha256.strip().lower() if shard.sha256 else "",
        }
        for shard in manifest.shards
    ]
    payload: dict[str, Any] = {
        "dataset_name": manifest.dataset_name,
        "stage": manifest.stage,
        "vocab_size": manifest.vocab_size,
        "shards": normalized_shards,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _parse_int_field(obj: dict[str, Any], key: str, context: str) -> int:
    if key not in obj:
        raise ValueError(f"Missing required field {key!r} in {context}")
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Field {key!r} in {context} must be an int, got {value!r}")
    return value


def _parse_str_field(obj: dict[str, Any], key: str, context: str, *, required: bool = True) -> str:
    if key not in obj:
        if required:
            raise ValueError(f"Missing required field {key!r} in {context}")
        return ""
    value = obj[key]
    if not isinstance(value, str):
        raise ValueError(f"Field {key!r} in {context} must be a string, got {value!r}")
    return value


def load_manifest(path: Path) -> DatasetManifest:
    """Load and validate a :class:`DatasetManifest` from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest {path} must contain a JSON object")

    dataset_name = _parse_str_field(raw, "dataset_name", "manifest")
    stage = _parse_int_field(raw, "stage", "manifest")
    vocab_size = _parse_int_field(raw, "vocab_size", "manifest")

    raw_shards = raw.get("shards")
    if not isinstance(raw_shards, list):
        raise ValueError("Field 'shards' in manifest must be a list")

    shards: list[ShardSpec] = []
    for idx, entry in enumerate(raw_shards):
        ctx = f"shards[{idx}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{ctx} must be a JSON object")
        modality_raw = entry.get("modality", "text")
        if not isinstance(modality_raw, str) or modality_raw not in _VALID_MODALITIES:
            raise ValueError(f"Invalid modality {modality_raw!r} in {ctx}")
        shards.append(
            ShardSpec(
                name=_parse_str_field(entry, "name", ctx),
                path=_parse_str_field(entry, "path", ctx),
                license=_parse_str_field(entry, "license", ctx),
                num_tokens=_parse_int_field(entry, "num_tokens", ctx),
                num_docs=_parse_int_field(entry, "num_docs", ctx),
                num_bytes=_parse_int_field(entry, "num_bytes", ctx),
                sha256=_parse_str_field(entry, "sha256", ctx, required=False),
                idx_path=_parse_str_field(entry, "idx_path", ctx, required=False),
                modality=cast(Literal["text", "multimodal"], modality_raw),
            )
        )

    manifest = DatasetManifest(
        dataset_name=dataset_name,
        stage=stage,
        vocab_size=vocab_size,
        shards=tuple(shards),
    )
    validate_manifest(manifest)
    return manifest
