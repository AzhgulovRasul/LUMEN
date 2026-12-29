"""CLI entrypoint for sharding permissive-license Stage 1 text and Stage 2 multimodal corpora."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from lumen.data.prepare import prepare_multimodal_shards, prepare_text_shards
from lumen.storage.base import StorageBackend
from lumen.storage.factory import StorageConfig, build_storage_backend
from lumen.tokenizer.bpe import LumenTokenizer


def _load_storage_config(path: Path) -> StorageConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Storage config file {path} must contain a YAML mapping")
    kwargs: dict[str, Any] = dict(raw)
    if "milestone_steps" in kwargs and isinstance(kwargs["milestone_steps"], list):
        kwargs["milestone_steps"] = tuple(int(s) for s in kwargs["milestone_steps"])
    return StorageConfig(**kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Shard permissive-license Stage 1 text or Stage 2 multimodal datasets."
    )
    parser.add_argument(
        "--stage",
        choices=(1, 2),
        type=int,
        required=True,
        help="Training stage (1=text .bin/.idx, 2=multimodal .npz).",
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        type=Path,
        required=True,
        help="Input file path (repeatable).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to tokenizer JSON file.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for shards and manifest.json.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        required=True,
        help="Dataset identifier stored in manifest.json.",
    )
    parser.add_argument(
        "--license",
        dest="license_id",
        type=str,
        required=True,
        help="Permissive SPDX license identifier (validated against ALLOWED_LICENSES).",
    )
    parser.add_argument(
        "--tokens-per-shard",
        type=int,
        default=50_000_000,
        help="Target tokens per Stage 1 shard (default: 50000000).",
    )
    parser.add_argument(
        "--examples-per-shard",
        type=int,
        default=4096,
        help="Maximum examples per Stage 2 shard (default: 4096).",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default="text",
        help="JSON field containing document text for Stage 1 .jsonl inputs (default: text).",
    )
    parser.add_argument(
        "--storage-config",
        type=Path,
        default=None,
        help="Optional StorageConfig YAML path to upload shards and manifest.json.",
    )
    parser.add_argument(
        "--remote-prefix",
        type=str,
        default="",
        help="Optional remote key prefix for uploaded shards and manifest.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tokenizer = LumenTokenizer.from_file(args.tokenizer)
    storage: StorageBackend | None = None
    if args.storage_config is not None:
        storage = build_storage_backend(_load_storage_config(args.storage_config))

    if args.stage == 1:
        manifest = prepare_text_shards(
            args.inputs,
            args.out_dir,
            tokenizer,
            dataset_name=args.dataset_name,
            license_id=args.license_id,
            tokens_per_shard=args.tokens_per_shard,
            text_field=args.text_field,
            stage=1,
            remote_prefix=args.remote_prefix,
            storage=storage,
        )
    else:
        manifest = prepare_multimodal_shards(
            args.inputs,
            args.out_dir,
            tokenizer,
            dataset_name=args.dataset_name,
            license_id=args.license_id,
            examples_per_shard=args.examples_per_shard,
            stage=2,
            remote_prefix=args.remote_prefix,
            storage=storage,
        )

    total_tokens = sum(s.num_tokens for s in manifest.shards)
    total_docs = sum(s.num_docs for s in manifest.shards)
    print(
        f"Prepared stage={manifest.stage} dataset={manifest.dataset_name!r}: "
        f"{len(manifest.shards)} shards, {total_docs} docs, {total_tokens} tokens "
        f"-> {args.out_dir / 'manifest.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
