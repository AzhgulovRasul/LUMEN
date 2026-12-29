"""Auto-resuming SPMD training runner with Kaggle TPU v5e-8 11h15m soft-timeout."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec

from lumen.config import LumenConfig
from lumen.data.loader import DataCursor, PackedBatch
from lumen.model.lumen import LumenModel
from lumen.storage.base import StorageBackend
from lumen.train.checkpoint import CheckpointConfig, CheckpointPayload, LumenCheckpointer
from lumen.train.logging import MetricsLogger, compute_bpb
from lumen.train.optimizer import build_optimizer
from lumen.train.sharding import (
    MeshConfig,
    create_device_mesh,
    get_batch_sharding,
    get_opt_state_sharding,
    get_param_sharding,
    make_sharded_train_step,
    shard_pytree,
)

StoppedReason = Literal["completed", "soft_timeout", "signal"]


class BatchLoader(Protocol):
    """Minimal protocol satisfied by deterministic Stage 1 and Stage 2 data loaders."""

    def next_batch(self) -> PackedBatch: ...

    def get_cursor(self) -> DataCursor: ...

    def set_cursor(self, cursor: DataCursor) -> None: ...


@dataclass(frozen=True)
class RunConfig:
    """Runtime settings for :class:`TrainingRunner` (default soft-timeout = 11h 15m)."""

    max_steps: int
    batch_size: int
    seq_len: int
    stage: int = 1
    seed: int = 0
    log_every: int = 10
    checkpoint_every: int = 500
    max_wall_time_s: float = 40_500.0
    resume: bool = True
    work_dir: Path = Path("work")
    wandb_project: str | None = None
    run_name: str = "lumen-run"

    def __post_init__(self) -> None:
        if self.max_steps < 0:
            raise ValueError(f"max_steps must be non-negative, got {self.max_steps}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}")
        if self.stage < 1:
            raise ValueError(f"stage must be positive, got {self.stage}")
        if self.log_every < 1:
            raise ValueError(f"log_every must be positive, got {self.log_every}")
        if self.checkpoint_every < 1:
            raise ValueError(f"checkpoint_every must be positive, got {self.checkpoint_every}")
        if self.max_wall_time_s <= 0.0:
            raise ValueError(f"max_wall_time_s must be positive, got {self.max_wall_time_s}")


@dataclass(frozen=True)
class RunResult:
    """Summary returned when :meth:`TrainingRunner.run` exits."""

    final_step: int
    tokens_seen: int
    final_loss: float
    final_bpb: float | None
    stopped_reason: StoppedReason
    last_checkpoint_step: int | None


class TrainingRunner:
    """Orchestrates SPMD training, periodic Orbax sync, soft-timeout, and signal shutdown."""

    def __init__(
        self,
        cfg: LumenConfig,
        run_cfg: RunConfig,
        mesh_cfg: MeshConfig,
        ckpt_cfg: CheckpointConfig,
        storage: StorageBackend | None,
        loader: BatchLoader,
        logger: MetricsLogger,
        *,
        clock_fn: Callable[[], float] = time.monotonic,
        devices: Sequence[Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.run_cfg = run_cfg
        self.mesh_cfg = mesh_cfg
        self.ckpt_cfg = ckpt_cfg
        self.storage = storage
        self.loader = loader
        self.logger = logger
        self._clock_fn = clock_fn
        self._devices = devices
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        """Request graceful shutdown after the current step completes."""
        self._stop_event.set()

    def run(self) -> RunResult:
        """Execute training until completion, soft-timeout, or external stop signal."""
        start_t = self._clock_fn()
        perf_start = time.perf_counter()
        self.run_cfg.work_dir.mkdir(parents=True, exist_ok=True)

        mesh = create_device_mesh(self.mesh_cfg, devices=self._devices)
        model = LumenModel(self.cfg, rngs=nnx.Rngs(self.run_cfg.seed))
        model_def, params = nnx.split(model)
        tx = build_optimizer(self.cfg, params)
        opt_state = tx.init(params)
        router_biases: jax.Array | None = (
            jnp.zeros(
                (model.num_moe_layers, self.cfg.moe.num_routed_experts),
                dtype=jnp.float32,
            )
            if model.num_moe_layers > 0
            else None
        )
        rng_key = jax.random.key(self.run_cfg.seed)

        step = 0
        tokens_seen = 0
        final_loss = 0.0
        final_bpb: float | None = None
        last_checkpoint_step: int | None = None
        last_metrics: dict[str, float] = {}

        checkpointer = LumenCheckpointer(self.cfg, self.ckpt_cfg, storage=self.storage)
        try:
            if self.run_cfg.resume:
                latest = checkpointer.latest_step(check_remote=True)
                if latest is not None:
                    restored = checkpointer.restore(
                        template_params=params,
                        template_opt_state=opt_state,
                        template_router_biases=router_biases,
                        step=latest,
                    )
                    params = restored.params
                    if restored.opt_state is not None:
                        opt_state = restored.opt_state
                    router_biases = restored.router_biases
                    rng_key = restored.rng_key
                    step = restored.step
                    tokens_seen = restored.tokens_seen
                    last_checkpoint_step = restored.step
                    last_metrics = dict(restored.metrics)
                    final_loss = float(last_metrics.get("total_loss", 0.0))
                    final_bpb = last_metrics.get("bpb")
                    self.loader.set_cursor(restored.cursor)

            start_step = step
            param_sharding = get_param_sharding(params, mesh)
            opt_state_sharding = get_opt_state_sharding(opt_state, param_sharding, mesh)
            router_bias_sharding = (
                NamedSharding(mesh, PartitionSpec()) if router_biases is not None else None
            )
            batch_sharding = get_batch_sharding(mesh, self.run_cfg.batch_size)

            params = shard_pytree(params, param_sharding)
            opt_state = shard_pytree(opt_state, opt_state_sharding)
            if router_biases is not None and router_bias_sharding is not None:
                router_biases = shard_pytree(router_biases, router_bias_sharding)

            step_fn = make_sharded_train_step(
                model_def=model_def,
                cfg=self.cfg,
                tx=tx,
                mesh=mesh,
                param_sharding=param_sharding,
                opt_state_sharding=opt_state_sharding,
                router_bias_sharding=router_bias_sharding,
                batch_sharding=batch_sharding,
                donate=True,
            )

            stopped_reason: StoppedReason = "completed"
            session_tokens = 0

            while step < self.run_cfg.max_steps:
                if self._stop_event.is_set():
                    stopped_reason = "signal"
                    break
                if self._clock_fn() - start_t >= self.run_cfg.max_wall_time_s:
                    stopped_reason = "soft_timeout"
                    break

                batch = self.loader.next_batch()
                input_ids = jax.device_put(jnp.asarray(batch.input_ids), batch_sharding)
                pos_ids = jax.device_put(jnp.asarray(batch.pos_ids), batch_sharding)
                is_vision = jax.device_put(jnp.asarray(batch.is_vision), batch_sharding)
                targets = jax.device_put(jnp.asarray(batch.targets), batch_sharding)
                loss_mask = jax.device_put(jnp.asarray(batch.loss_mask), batch_sharding)
                doc_ids = jax.device_put(jnp.asarray(batch.doc_ids), batch_sharding)
                images = (
                    jax.device_put(jnp.asarray(batch.images), batch_sharding)
                    if batch.images is not None
                    else None
                )
                vision_slot_indices = (
                    jax.device_put(jnp.asarray(batch.vision_slot_indices), batch_sharding)
                    if batch.vision_slot_indices is not None
                    else None
                )

                params, opt_state, router_biases, step_metrics = step_fn(
                    params,
                    opt_state,
                    router_biases,
                    input_ids,
                    pos_ids,
                    is_vision,
                    targets,
                    loss_mask,
                    doc_ids=doc_ids,
                    images=images,
                    vision_slot_indices=vision_slot_indices,
                )

                step += 1
                batch_tokens = int(batch.input_ids.size)
                tokens_seen += batch_tokens
                session_tokens += batch_tokens

                total_loss_val = float(np.asarray(step_metrics.total_loss))
                ce_loss_val = float(np.asarray(step_metrics.ce_loss))
                mtp_loss_val = float(np.asarray(step_metrics.mtp_loss))
                z_loss_val = float(np.asarray(step_metrics.z_loss))
                grad_norm_val = float(np.asarray(step_metrics.grad_norm))

                final_loss = total_loss_val
                num_bpb_tokens = int(np.sum(batch.loss_mask > 0.0))
                bpb_val: float | None = (
                    compute_bpb(ce_loss_val, num_bpb_tokens, batch.num_utf8_bytes)
                    if batch.num_utf8_bytes > 0
                    else None
                )
                final_bpb = bpb_val

                perf_elapsed = max(time.perf_counter() - perf_start, 1e-9)
                log_dict: dict[str, float] = {
                    "total_loss": total_loss_val,
                    "ce_loss": ce_loss_val,
                    "mtp_loss": mtp_loss_val,
                    "z_loss": z_loss_val,
                    "grad_norm": grad_norm_val,
                    "tokens_seen": float(tokens_seen),
                    "tok_per_s": session_tokens / perf_elapsed,
                }
                if bpb_val is not None:
                    log_dict["bpb"] = bpb_val
                last_metrics = log_dict

                if step % self.run_cfg.log_every == 0 or step == self.run_cfg.max_steps:
                    self.logger.log(step, log_dict)
                    self.logger.flush()

                if step % self.run_cfg.checkpoint_every == 0:
                    checkpointer.save(
                        CheckpointPayload(
                            params=params,
                            opt_state=opt_state,
                            router_biases=router_biases,
                            rng_key=rng_key,
                            step=step,
                            tokens_seen=tokens_seen,
                            stage=self.run_cfg.stage,
                            cursor=self.loader.get_cursor(),
                            metrics=last_metrics,
                        ),
                        blocking_remote=False,
                    )
                    last_checkpoint_step = step

            if step > start_step and last_checkpoint_step != step:
                checkpointer.save(
                    CheckpointPayload(
                        params=params,
                        opt_state=opt_state,
                        router_biases=router_biases,
                        rng_key=rng_key,
                        step=step,
                        tokens_seen=tokens_seen,
                        stage=self.run_cfg.stage,
                        cursor=self.loader.get_cursor(),
                        metrics=last_metrics,
                    ),
                    blocking_remote=True,
                )
                last_checkpoint_step = step

            # Surface any pending async remote upload failure before exiting.
            checkpointer.flush_remote()
            self.logger.flush()
            return RunResult(
                final_step=step,
                tokens_seen=tokens_seen,
                final_loss=final_loss,
                final_bpb=final_bpb,
                stopped_reason=stopped_reason,
                last_checkpoint_step=last_checkpoint_step,
            )
        finally:
            try:
                checkpointer.flush_remote()
            finally:
                checkpointer.close()
                self.logger.close()
