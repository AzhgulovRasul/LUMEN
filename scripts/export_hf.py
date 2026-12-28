"""CLI entrypoint for exporting a LUMEN Orbax checkpoint to a HuggingFace SafeTensors bundle."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import load_config
from lumen.export.converter import ExportDtype, export_from_params
from lumen.export.verify import verify_exported_hf_bundle
from lumen.model.lumen import LumenModel
from lumen.train.checkpoint import CheckpointConfig, LumenCheckpointer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a LUMEN JAX Orbax checkpoint to SafeTensors + standalone HF bundle."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to LUMEN YAML config.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Path to local Orbax checkpoint root directory.",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Checkpoint step to export (defaults to latest step).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Optional path to tokenizer.json to bundle alongside the model.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for the exported HuggingFace bundle.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help="Export tensor dtype (default: float32).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run automated JAX vs PyTorch numerical logit parity check after export.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    dtype = cast(ExportDtype, args.dtype)

    template_model = LumenModel(cfg, rngs=nnx.Rngs(0))
    _, template_params = nnx.split(template_model)
    template_biases: jax.Array | None = (
        jnp.zeros((template_model.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32)
        if template_model.num_moe_layers > 0
        else None
    )

    ckpt_cfg = CheckpointConfig(local_dir=args.checkpoint_dir)
    checkpointer = LumenCheckpointer(cfg, ckpt_cfg)
    try:
        payload = checkpointer.restore(
            template_params=template_params,
            template_opt_state=None,
            template_router_biases=template_biases,
            step=args.step,
        )
    finally:
        checkpointer.close()

    report = export_from_params(
        cfg,
        payload.params,
        args.output_dir,
        router_biases=payload.router_biases,
        tokenizer_path=args.tokenizer,
        dtype=dtype,
        source_step=payload.step,
    )
    print(
        f"Exported step {report.source_step} ({report.dtype}) -> {report.output_dir} "
        f"[{report.num_tensors} tensors, {report.num_parameters} params, "
        f"sha256={report.safetensors_sha256[:12]}]"
    )

    if args.verify:
        parity = verify_exported_hf_bundle(
            cfg,
            payload.params,
            report.output_dir,
            router_biases=payload.router_biases,
            dtype=dtype,
        )
        print(
            f"Parity ({parity.dtype}): text={parity.max_abs_diff_text:.3e}, "
            f"multimodal={parity.max_abs_diff_multimodal:.3e}, "
            f"mtp={parity.max_abs_diff_mtp}, passed={parity.passed}"
        )
        if not parity.passed:
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
