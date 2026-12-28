"""CLI entrypoint for auto-resuming Kaggle TPU v5e-8 training runs."""

from __future__ import annotations

import argparse
import signal
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from lumen.config import load_config
from lumen.data import DeterministicTextLoader, load_manifest
from lumen.storage.factory import StorageConfig, build_storage_backend
from lumen.train.checkpoint import CheckpointConfig
from lumen.train.logging import (
    CompositeMetricsLogger,
    JSONLMetricsLogger,
    MetricsLogger,
    WandbMetricsLogger,
)
from lumen.train.runner import RunConfig, TrainingRunner
from lumen.train.sharding import MeshConfig


def _load_storage_config(path: Path) -> StorageConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Storage config file {path} must contain a YAML mapping")
    kwargs: dict[str, Any] = dict(raw)
    if "milestone_steps" in kwargs and isinstance(kwargs["milestone_steps"], list):
        kwargs["milestone_steps"] = tuple(int(s) for s in kwargs["milestone_steps"])
    return StorageConfig(**kwargs)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run LUMEN training with Orbax checkpointing and 11h15m soft-timeout."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to model YAML config.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to dataset manifest JSON.")
    parser.add_argument(
        "--storage-config",
        type=Path,
        required=True,
        help="Path to StorageConfig YAML file.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("work"),
        help="Local ephemeral working directory for cache, checkpoints, and logs.",
    )
    parser.add_argument("--max-steps", type=int, required=True, help="Total target training steps.")
    parser.add_argument(
        "--max-wall-time-s",
        type=float,
        default=40_500.0,
        help="Soft-timeout wall-clock budget in seconds (default: 40500 = 11h15m).",
    )
    parser.add_argument("--batch-size", type=int, required=True, help="Global batch size.")
    parser.add_argument("--seq-len", type=int, required=True, help="Sequence length.")
    parser.add_argument("--fsdp", type=int, default=1, help="FSDP mesh axis size (0 = auto).")
    parser.add_argument("--ep", type=int, default=1, help="Expert parallelism mesh axis size.")
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from latest local/remote checkpoint if available.",
    )
    parser.add_argument("--stage", type=int, default=1, help="Training stage identifier.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--log-every", type=int, default=10, help="Logging interval in steps.")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=500,
        help="Periodic checkpoint interval in steps.",
    )
    parser.add_argument(
        "--remote-prefix",
        type=str,
        default="checkpoints",
        help="Remote storage prefix for checkpoints.",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help="Optional W&B project name (lazy-imports wandb when set).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="lumen-run",
        help="Run name for W&B / telemetry.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    manifest = load_manifest(args.manifest)
    storage_cfg = _load_storage_config(args.storage_config)
    storage = build_storage_backend(storage_cfg)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    run_cfg = RunConfig(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        stage=args.stage,
        seed=args.seed,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
        max_wall_time_s=args.max_wall_time_s,
        resume=args.resume,
        work_dir=work_dir,
        wandb_project=args.wandb_project,
        run_name=args.run_name,
    )
    mesh_cfg = MeshConfig(fsdp=args.fsdp, ep=args.ep)
    ckpt_cfg = CheckpointConfig(
        local_dir=work_dir / "checkpoints",
        remote_prefix=args.remote_prefix,
        keep_last=storage_cfg.keep_last_checkpoints,
        milestone_steps=storage_cfg.milestone_steps,
        async_remote_upload=True,
    )

    loader = DeterministicTextLoader(
        manifest=manifest,
        storage=storage,
        cache_dir=work_dir / "shard_cache",
        batch_size=run_cfg.batch_size,
        seq_len=run_cfg.seq_len,
    )

    sinks: list[MetricsLogger] = [
        JSONLMetricsLogger(
            path=work_dir / "metrics.jsonl",
            storage=storage,
            remote_path=f"logs/{run_cfg.run_name}.jsonl",
        )
    ]
    if run_cfg.wandb_project:
        sinks.append(
            WandbMetricsLogger(
                project=run_cfg.wandb_project,
                run_name=run_cfg.run_name,
                config=asdict(cfg),
            )
        )
    logger: MetricsLogger = sinks[0] if len(sinks) == 1 else CompositeMetricsLogger(sinks)

    runner = TrainingRunner(
        cfg=cfg,
        run_cfg=run_cfg,
        mesh_cfg=mesh_cfg,
        ckpt_cfg=ckpt_cfg,
        storage=storage,
        loader=loader,
        logger=logger,
    )

    def _handle_stop(signum: int, frame: Any) -> None:
        del signum, frame
        runner.request_stop()

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)
    try:
        result = runner.run()
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    print(
        f"run_finished step={result.final_step} tokens_seen={result.tokens_seen} "
        f"final_loss={result.final_loss:.6f} stopped_reason={result.stopped_reason} "
        f"last_checkpoint_step={result.last_checkpoint_step}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
