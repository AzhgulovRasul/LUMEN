"""CLI entrypoint for training LUMEN's byte-level BPE tokenizer."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

from lumen.data.prepare import iter_text_documents
from lumen.tokenizer.bpe import train_bpe_tokenizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a byte-level BPE tokenizer for LUMEN."
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        type=Path,
        required=True,
        help="Input .jsonl or plain text file (repeatable).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=65_536,
        help="Target vocabulary size including special tokens (default: 65536).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for tokenizer JSON.",
    )
    parser.add_argument(
        "--backend",
        choices=("rust", "python"),
        default="rust",
        help="BPE trainer backend (default: rust).",
    )
    parser.add_argument(
        "--text-field",
        type=str,
        default="text",
        help="JSON field containing document text for .jsonl inputs (default: text).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    backend = cast(Literal["rust", "python"], args.backend)
    docs = iter_text_documents(args.inputs, text_field=args.text_field)
    tok = train_bpe_tokenizer(
        docs,
        vocab_size=args.vocab_size,
        save_path=args.output,
        backend=backend,
    )
    print(f"Saved tokenizer (vocab_size={tok.vocab_size}, backend={backend}) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
