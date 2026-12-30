"""Auto-resuming SPMD training runner with Kaggle TPU v5e-8 11h15m soft-timeout."""

from __future__ import annotations

import math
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
from jax.sharding import Mesh, NamedSharding, PartitionSpec

from lumen.analysis.flops import estimate_step_flops
from lumen.config import LumenConfig
from lumen.data.loader import DataCursor, PackedBatch
from lumen.model.lumen import LumenModel, compute_lumen_loss
from lumen.storage.base import StorageBackend
from lumen.train.checkpoint import CheckpointConfig, CheckpointPayload, LumenCheckpointer
from lumen.train.logging import MetricsLogger, compute_bpb
from lumen.train.optimizer import build_optimizer
from lumen.train.precision import (
    DynamicLossScale,
    cast_params_for_compute,
    init_loss_scale,
)
from lumen.train.schedule import build_wsd_schedule
from lumen.train.sharding import (
    MeshConfig,
    create_device_mesh,
    get_batch_sharding,
    get_opt_state_sharding,
    get_param_sharding,
    make_sharded_apply_updates_step,
    make_sharded_microbatch_grad_step,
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
    grad_accum_steps: int = 1
    stage: int = 1
    seed: int = 0
    log_every: int = 10
    checkpoint_every: int = 500
    max_wall_time_s: float = 40_500.0
    resume: bool = True
    work_dir: Path = Path("work")
    wandb_project: str | None = None
    run_name: str = "lumen-run"
    eval_every: int = 0
    eval_steps: int = 4
    init_from_checkpoint: Path | None = None
    init_from_step: int | None = None

    def __post_init__(self) -> None:
        if self.max_steps < 0:
            raise ValueError(f"max_steps must be non-negative, got {self.max_steps}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be positive, got {self.seq_len}")
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be positive, got {self.grad_accum_steps}")
        if self.stage < 1:
            raise ValueError(f"stage must be positive, got {self.stage}")
        if self.log_every < 1:
            raise ValueError(f"log_every must be positive, got {self.log_every}")
        if self.checkpoint_every < 1:
            raise ValueError(f"checkpoint_every must be positive, got {self.checkpoint_every}")
        if self.max_wall_time_s <= 0.0:
            raise ValueError(f"max_wall_time_s must be positive, got {self.max_wall_time_s}")
        if self.eval_every < 0:
            raise ValueError(f"eval_every must be non-negative, got {self.eval_every}")
        if self.eval_steps < 1:
            raise ValueError(f"eval_steps must be positive, got {self.eval_steps}")
        if self.init_from_step is not None and self.init_from_step < 0:
            raise ValueError(
                f"init_from_step must be non-negative, got {self.init_from_step}"
            )


@dataclass(frozen=True)
class RunResult:
    """Summary returned when :meth:`TrainingRunner.run` exits."""

    final_step: int
    tokens_seen: int
    final_loss: float
    final_bpb: float | None
    stopped_reason: StoppedReason
    last_checkpoint_step: int | None


def _make_sharded_eval_step(
    model_def: nnx.GraphDef[LumenModel],
    cfg: LumenConfig,
    mesh: Mesh,
    param_sharding: Any,
    router_bias_sharding: NamedSharding | None,
    batch_sharding: NamedSharding,
) -> Callable[..., jax.Array]:
    """Create a JIT-compiled forward-only masked CE eval step supporting text and multimodal."""
    replicated = NamedSharding(mesh, PartitionSpec())
    compiled_cache: dict[tuple[bool, bool, bool, bool], Callable[..., jax.Array]] = {}

    def _raw_eval(
        params: nnx.State,
        router_biases: jax.Array | None,
        input_ids: jax.Array,
        pos_ids: jax.Array,
        is_vision: jax.Array,
        targets: jax.Array,
        loss_mask: jax.Array,
        doc_ids: jax.Array | None,
        images: jax.Array | None,
        vision_slot_indices: jax.Array | None,
    ) -> jax.Array:
        p_compute = cast_params_for_compute(params, cfg.compute_dtype)
        model = nnx.merge(model_def, p_compute)
        output = model(
            input_ids,
            pos_ids,
            is_vision,
            router_biases=router_biases,
            doc_ids=doc_ids,
            images=images,
            vision_slot_indices=vision_slot_indices,
        )
        _, loss_metrics = compute_lumen_loss(output, targets, loss_mask, cfg, doc_ids=doc_ids)
        return loss_metrics["ce_loss"]

    def eval_step_fn(
        params: nnx.State,
        router_biases: jax.Array | None,
        input_ids: jax.Array,
        pos_ids: jax.Array,
        is_vision: jax.Array,
        targets: jax.Array,
        loss_mask: jax.Array,
        doc_ids: jax.Array | None = None,
        images: jax.Array | None = None,
        vision_slot_indices: jax.Array | None = None,
    ) -> jax.Array:
        presence = (
            router_biases is not None,
            doc_ids is not None,
            images is not None,
            vision_slot_indices is not None,
        )
        compiled = compiled_cache.get(presence)
        if compiled is None:
            has_biases, has_doc_ids, has_images, has_slots = presence
            eff_router_sharding = (
                router_bias_sharding if router_bias_sharding is not None else replicated
            )
            in_shardings: tuple[Any, ...] = (
                param_sharding,
                eff_router_sharding if has_biases else None,
                batch_sharding,
                batch_sharding,
                batch_sharding,
                batch_sharding,
                batch_sharding,
                batch_sharding if has_doc_ids else None,
                batch_sharding if has_images else None,
                batch_sharding if has_slots else None,
            )
            compiled = jax.jit(
                _raw_eval,
                in_shardings=in_shardings,
                out_shardings=replicated,
            )
            compiled_cache[presence] = compiled
        return compiled(
            params,
            router_biases,
            input_ids,
            pos_ids,
            is_vision,
            targets,
            loss_mask,
            doc_ids,
            images,
            vision_slot_indices,
        )

    return eval_step_fn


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
        eval_loader: BatchLoader | None = None,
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
        self.eval_loader = eval_loader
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
        prior_elapsed_s = 0.0

        checkpointer = LumenCheckpointer(self.cfg, self.ckpt_cfg, storage=self.storage)
        try:
            resumed_from_active = False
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
                    raw_prior_elapsed = last_metrics.get("elapsed_s", 0.0)
                    if isinstance(raw_prior_elapsed, (int, float)) and not isinstance(
                        raw_prior_elapsed, bool
                    ):
                        prior_val = float(raw_prior_elapsed)
                        if math.isfinite(prior_val) and prior_val >= 0.0:
                            prior_elapsed_s = prior_val
                    final_loss = float(last_metrics.get("total_loss", 0.0))
                    final_bpb = last_metrics.get("bpb")
                    self.loader.set_cursor(restored.cursor)
                    resumed_from_active = True

            if not resumed_from_active and self.run_cfg.init_from_checkpoint is not None:
                init_ckpt_cfg = CheckpointConfig(
                    local_dir=Path(self.run_cfg.init_from_checkpoint),
                    remote_prefix="checkpoints",
                    keep_last=1,
                    milestone_steps=(),
                    async_remote_upload=False,
                )
                init_checkpointer = LumenCheckpointer(self.cfg, init_ckpt_cfg, storage=None)
                try:
                    restored_init = init_checkpointer.restore(
                        template_params=params,
                        template_opt_state=None,
                        template_router_biases=router_biases,
                        step=self.run_cfg.init_from_step,
                        restore_opt_state=False,
                        allow_config_mismatch=True,
                    )
                finally:
                    init_checkpointer.close()
                params = restored_init.params
                router_biases = restored_init.router_biases
                self.loader.set_cursor(DataCursor(0, 0))

            start_step = step
            param_sharding = get_param_sharding(
                params, mesh, sharding_mode=self.mesh_cfg.sharding_mode
            )
            opt_state_sharding = get_opt_state_sharding(opt_state, param_sharding, mesh)
            router_bias_sharding = (
                NamedSharding(mesh, PartitionSpec()) if router_biases is not None else None
            )
            batch_sharding = get_batch_sharding(mesh, self.run_cfg.batch_size)

            params = shard_pytree(params, param_sharding)
            opt_state = shard_pytree(opt_state, opt_state_sharding)
            if router_biases is not None and router_bias_sharding is not None:
                router_biases = shard_pytree(router_biases, router_bias_sharding)

            use_microbatch_path = (
                self.run_cfg.grad_accum_steps > 1 or self.cfg.compute_dtype == "float16"
            )
            step_fn = (
                None
                if use_microbatch_path
                else make_sharded_train_step(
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
            )
            microbatch_grad_fn = (
                make_sharded_microbatch_grad_step(
                    model_def=model_def,
                    cfg=self.cfg,
                    mesh=mesh,
                    param_sharding=param_sharding,
                    router_bias_sharding=router_bias_sharding,
                    batch_sharding=batch_sharding,
                )
                if use_microbatch_path
                else None
            )
            apply_updates_fn = (
                make_sharded_apply_updates_step(
                    cfg=self.cfg,
                    tx=tx,
                    mesh=mesh,
                    param_sharding=param_sharding,
                    opt_state_sharding=opt_state_sharding,
                    router_bias_sharding=router_bias_sharding,
                    donate=True,
                )
                if use_microbatch_path
                else None
            )
            replicated = NamedSharding(mesh, PartitionSpec())
            init_ls = init_loss_scale(self.cfg.compute_dtype)
            loss_scale: DynamicLossScale = jax.tree.map(
                lambda x: jax.device_put(x, replicated), init_ls
            )
            inv_accum = jnp.asarray(1.0 / self.run_cfg.grad_accum_steps, dtype=jnp.float32)
            eval_step_fn = (
                _make_sharded_eval_step(
                    model_def=model_def,
                    cfg=self.cfg,
                    mesh=mesh,
                    param_sharding=param_sharding,
                    router_bias_sharding=router_bias_sharding,
                    batch_sharding=batch_sharding,
                )
                if self.eval_loader is not None and self.run_cfg.eval_every > 0
                else None
            )
            step_flops = estimate_step_flops(
                self.cfg,
                self.run_cfg.batch_size * self.run_cfg.grad_accum_steps,
                self.run_cfg.seq_len,
            )
            wsd_lr_scale = build_wsd_schedule(self.cfg.wsd, 1.0)

            stopped_reason: StoppedReason = "completed"
            session_tokens = 0
            last_clock_t = self._clock_fn()

            while step < self.run_cfg.max_steps:
                if self._stop_event.is_set():
                    stopped_reason = "signal"
                    break
                if last_clock_t - start_t >= self.run_cfg.max_wall_time_s:
                    stopped_reason = "soft_timeout"
                    break

                if not use_microbatch_path and step_fn is not None:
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

                    batch_tokens = int(batch.input_ids.size)
                    num_bpb_tokens = int(np.sum(batch.loss_mask > 0.0))
                    num_utf8_bytes = int(batch.num_utf8_bytes)
                    total_loss_val = float(np.asarray(step_metrics.total_loss))
                    ce_loss_val = float(np.asarray(step_metrics.ce_loss))
                    mtp_loss_val = float(np.asarray(step_metrics.mtp_loss))
                    z_loss_val = float(np.asarray(step_metrics.z_loss))
                    grad_norm_val = float(np.asarray(step_metrics.grad_norm))
                else:
                    assert microbatch_grad_fn is not None and apply_updates_fn is not None
                    accum_steps = self.run_cfg.grad_accum_steps
                    acc_grads: nnx.State | None = None
                    acc_loads: jax.Array | None = None
                    acc_has_vision = jnp.asarray(False, dtype=jnp.bool_)
                    sum_total_loss = 0.0
                    sum_ce_loss = 0.0
                    sum_mtp_loss = 0.0
                    sum_z_loss = 0.0
                    batch_tokens = 0
                    num_bpb_tokens = 0
                    num_utf8_bytes = 0

                    for _ in range(accum_steps):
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

                        mb_grads, mb_metrics, mb_loads, mb_has_vision = microbatch_grad_fn(
                            params,
                            router_biases,
                            loss_scale,
                            input_ids,
                            pos_ids,
                            is_vision,
                            targets,
                            loss_mask,
                            doc_ids=doc_ids,
                            images=images,
                            vision_slot_indices=vision_slot_indices,
                        )
                        if acc_grads is None:
                            acc_grads = mb_grads
                        else:
                            acc_grads = jax.tree.map(lambda a, b: a + b, acc_grads, mb_grads)
                        if mb_loads is not None:
                            acc_loads = mb_loads if acc_loads is None else acc_loads + mb_loads
                        acc_has_vision = jnp.logical_or(acc_has_vision, mb_has_vision)

                        sum_total_loss += float(np.asarray(mb_metrics["total_loss"]))
                        sum_ce_loss += float(np.asarray(mb_metrics["ce_loss"]))
                        sum_mtp_loss += float(np.asarray(mb_metrics["mtp_loss"]))
                        sum_z_loss += float(np.asarray(mb_metrics["z_loss"]))
                        batch_tokens += int(batch.input_ids.size)
                        num_bpb_tokens += int(np.sum(batch.loss_mask > 0.0))
                        num_utf8_bytes += int(batch.num_utf8_bytes)

                    assert acc_grads is not None
                    mean_grads = (
                        jax.tree.map(lambda g: g * inv_accum, acc_grads)
                        if accum_steps > 1
                        else acc_grads
                    )
                    mean_loads = (
                        acc_loads * inv_accum
                        if acc_loads is not None and accum_steps > 1
                        else acc_loads
                    )

                    (
                        params,
                        opt_state,
                        router_biases,
                        loss_scale,
                        grad_norm_arr,
                        _,
                    ) = apply_updates_fn(
                        params,
                        opt_state,
                        router_biases,
                        mean_grads,
                        mean_loads,
                        acc_has_vision,
                        loss_scale,
                    )

                    total_loss_val = sum_total_loss / accum_steps
                    ce_loss_val = sum_ce_loss / accum_steps
                    mtp_loss_val = sum_mtp_loss / accum_steps
                    z_loss_val = sum_z_loss / accum_steps
                    grad_norm_val = float(np.asarray(grad_norm_arr))

                step += 1
                tokens_seen += batch_tokens
                session_tokens += batch_tokens

                last_clock_t = self._clock_fn()
                last_elapsed_s = prior_elapsed_s + max(0.0, float(last_clock_t - start_t))

                final_loss = total_loss_val
                bpb_val: float | None = (
                    compute_bpb(ce_loss_val, num_bpb_tokens, num_utf8_bytes)
                    if num_utf8_bytes > 0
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
                    "cumulative_flops": float(step * step_flops),
                    "elapsed_s": last_elapsed_s,
                    "lr_scale": float(np.asarray(wsd_lr_scale(step))),
                }
                if self.cfg.compute_dtype == "float16":
                    log_dict["loss_scale"] = float(np.asarray(loss_scale.scale))
                if bpb_val is not None:
                    log_dict["bpb"] = bpb_val

                should_eval = (
                    self.eval_loader is not None
                    and eval_step_fn is not None
                    and self.run_cfg.eval_every > 0
                    and (step % self.run_cfg.eval_every == 0 or step == self.run_cfg.max_steps)
                )
                if should_eval and self.eval_loader is not None and eval_step_fn is not None:
                    self.eval_loader.set_cursor(DataCursor(0, 0))
                    weighted_nll = 0.0
                    total_ce_weight = 0.0
                    total_loss_tokens = 0
                    total_utf8_bytes = 0
                    for _ in range(self.run_cfg.eval_steps):
                        eb = self.eval_loader.next_batch()
                        e_input_ids = jax.device_put(jnp.asarray(eb.input_ids), batch_sharding)
                        e_pos_ids = jax.device_put(jnp.asarray(eb.pos_ids), batch_sharding)
                        e_is_vision = jax.device_put(jnp.asarray(eb.is_vision), batch_sharding)
                        e_targets = jax.device_put(jnp.asarray(eb.targets), batch_sharding)
                        e_loss_mask = jax.device_put(jnp.asarray(eb.loss_mask), batch_sharding)
                        e_doc_ids = jax.device_put(jnp.asarray(eb.doc_ids), batch_sharding)
                        e_images = (
                            jax.device_put(jnp.asarray(eb.images), batch_sharding)
                            if eb.images is not None
                            else None
                        )
                        e_slots = (
                            jax.device_put(
                                jnp.asarray(eb.vision_slot_indices), batch_sharding
                            )
                            if eb.vision_slot_indices is not None
                            else None
                        )
                        e_ce = float(
                            np.asarray(
                                eval_step_fn(
                                    params,
                                    router_biases,
                                    e_input_ids,
                                    e_pos_ids,
                                    e_is_vision,
                                    e_targets,
                                    e_loss_mask,
                                    doc_ids=e_doc_ids,
                                    images=e_images,
                                    vision_slot_indices=e_slots,
                                )
                            )
                        )
                        ce_mask_np = eb.loss_mask[:, 1:].astype(np.float32) * (
                            eb.doc_ids[:, 1:] == eb.doc_ids[:, :-1]
                        ).astype(np.float32)
                        ce_weight = float(np.sum(ce_mask_np))
                        weighted_nll += e_ce * ce_weight
                        total_ce_weight += ce_weight
                        total_loss_tokens += int(np.sum(eb.loss_mask > 0.0))
                        total_utf8_bytes += int(eb.num_utf8_bytes)

                    val_loss = weighted_nll / total_ce_weight if total_ce_weight > 0.0 else 0.0
                    val_bpb = compute_bpb(val_loss, total_loss_tokens, total_utf8_bytes)
                    log_dict["val_loss"] = val_loss
                    log_dict["val_bpb"] = val_bpb

                last_metrics = log_dict

                if (
                    should_eval
                    or step % self.run_cfg.log_every == 0
                    or step == self.run_cfg.max_steps
                ):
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
