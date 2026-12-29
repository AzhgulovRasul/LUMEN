"""Deterministic Orbax checkpointing with async StorageBackend sync and rotation."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax import nnx

from lumen.config import LumenConfig
from lumen.data.loader import DataCursor
from lumen.storage.base import (
    StorageBackend,
    normalize_remote_path,
    prune_checkpoint_steps,
)

_LOCAL_STEP_RE = re.compile(r"^\d+$")
_REMOTE_STEP_RE = re.compile(r"^step_(\d+)$")


def compute_config_hash(cfg: LumenConfig) -> str:
    """Compute a deterministic SHA-256 hex digest over canonical JSON of ``cfg``."""
    canonical = json.dumps(asdict(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _extract_model_structure(cfg: LumenConfig) -> dict[str, Any]:
    """Extract structural model fields that must match across checkpoint restore."""
    return {
        "arch_mode": cfg.arch_mode,
        "vocab_size": int(cfg.vocab_size),
        "d_model": int(cfg.d_model),
        "num_layers": int(cfg.num_layers),
        "gqa_interval": int(cfg.gqa_interval),
        "tie_embeddings": bool(cfg.tie_embeddings),
        "vision_in_channels": int(cfg.vision.in_channels),
        "vision_merge_size": int(cfg.vision.merge_size),
        "vision_patch_size": int(cfg.vision.patch_size),
        "moe_num_routed_experts": int(cfg.moe.num_routed_experts),
        "moe_d_ff_exp": int(cfg.moe.d_ff_exp),
        "moe_d_ff_dense": int(cfg.moe.d_ff_dense),
        "moe_unified_router": bool(cfg.moe.unified_router),
        "moe_num_shared_text_experts": int(cfg.moe.num_shared_text_experts),
        "moe_num_shared_vision_experts": int(cfg.moe.num_shared_vision_experts),
        "deltanet_num_heads": int(cfg.deltanet.num_heads),
        "deltanet_conv_kernel_size": int(cfg.deltanet.conv_kernel_size),
        "attention_num_heads": int(cfg.attention.num_heads),
        "attention_num_kv_heads": int(cfg.attention.num_kv_heads),
        "mtp_num_steps": int(cfg.mtp.num_steps),
    }


@dataclass(frozen=True)
class CheckpointConfig:
    """Configuration for local Orbax checkpointing and remote StorageBackend sync."""

    local_dir: Path
    remote_prefix: str = "checkpoints"
    keep_last: int = 2
    milestone_steps: tuple[int, ...] = ()
    async_remote_upload: bool = True

    def __post_init__(self) -> None:
        if self.keep_last < 0:
            raise ValueError(f"keep_last must be non-negative, got {self.keep_last}")
        normalize_remote_path(self.remote_prefix)
        for step in self.milestone_steps:
            if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                raise ValueError(
                    f"milestone_steps must contain non-negative ints, got {step!r}"
                )


@dataclass
class CheckpointPayload:
    """Complete deterministic training state persisted in a checkpoint."""

    params: nnx.State
    opt_state: optax.OptState | None
    router_biases: jax.Array | None
    rng_key: jax.Array
    step: int
    tokens_seen: int
    stage: int
    cursor: DataCursor
    metrics: dict[str, float] = field(default_factory=dict)


class LumenCheckpointer:
    """Atomic Orbax checkpointer with background StorageBackend sync and safe rotation."""

    def __init__(
        self,
        cfg: LumenConfig,
        ckpt_cfg: CheckpointConfig,
        storage: StorageBackend | None = None,
    ) -> None:
        self.cfg = cfg
        self.ckpt_cfg = ckpt_cfg
        self.storage = storage
        self._config_hash = compute_config_hash(cfg)
        self._local_dir = Path(ckpt_cfg.local_dir).resolve()
        self._remote_prefix = normalize_remote_path(ckpt_cfg.remote_prefix)
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="lumen-ckpt-upload")
            if (storage is not None and ckpt_cfg.async_remote_upload)
            else None
        )
        self._pending_futures: list[Future[None]] = []
        self._pending_steps: set[int] = set()
        self._lock = threading.Lock()
        self._closed = False

    def _remote_step_prefix(self, step: int) -> str:
        return f"{self._remote_prefix}/step_{step:08d}"

    def _local_step_dir(self, step: int) -> Path:
        return self._local_dir / str(step)

    def _open_manager(self) -> ocp.CheckpointManager:
        self._local_dir.mkdir(parents=True, exist_ok=True)
        options = ocp.CheckpointManagerOptions(
            enable_async_checkpointing=False,
            max_to_keep=None,
        )
        return ocp.CheckpointManager(self._local_dir, options=options)

    def _list_local_steps(self) -> list[int]:
        if not self._local_dir.is_dir():
            return []
        steps: list[int] = []
        for entry in self._local_dir.iterdir():
            if entry.is_dir() and _LOCAL_STEP_RE.match(entry.name) is not None:
                steps.append(int(entry.name))
        return sorted(steps)

    def _prune_local(self, active_step: int) -> None:
        local_steps = self._list_local_steps()
        to_prune = prune_checkpoint_steps(
            local_steps,
            keep_last=self.ckpt_cfg.keep_last,
            keep_milestones=self.ckpt_cfg.milestone_steps,
        )
        with self._lock:
            protected = set(self._pending_steps)
        protected.add(active_step)
        for old_step in to_prune:
            if old_step in protected:
                continue
            step_dir = self._local_step_dir(old_step)
            if step_dir.is_dir():
                shutil.rmtree(step_dir, ignore_errors=False)

    def _drain_completed_futures(self) -> None:
        if not self._pending_futures:
            return
        done: list[Future[None]] = []
        still_pending: list[Future[None]] = []
        for fut in self._pending_futures:
            if fut.done():
                done.append(fut)
            else:
                still_pending.append(fut)
        self._pending_futures = still_pending
        for fut in done:
            fut.result()

    def _list_remote_steps(self) -> list[int]:
        if self.storage is None:
            return []
        prefix_with_slash = f"{self._remote_prefix}/"
        steps: set[int] = set()
        for obj in self.storage.list_prefix(prefix_with_slash):
            if not obj.path.startswith(prefix_with_slash):
                continue
            rel = obj.path[len(prefix_with_slash) :]
            first_seg = rel.split("/", 1)[0]
            match = _REMOTE_STEP_RE.match(first_seg)
            if match is not None:
                steps.add(int(match.group(1)))
        return sorted(steps)

    def _upload_and_prune_remote(self, step_dir: Path, step: int) -> None:
        assert self.storage is not None
        try:
            self.storage.upload_dir(step_dir, self._remote_step_prefix(step))
            # Prune older remote checkpoints ONLY after upload_dir succeeds.
            remote_steps = self._list_remote_steps()
            to_prune = prune_checkpoint_steps(
                remote_steps,
                keep_last=self.ckpt_cfg.keep_last,
                keep_milestones=self.ckpt_cfg.milestone_steps,
            )
            for old_step in to_prune:
                if old_step == step:
                    continue
                try:
                    self.storage.delete_prefix(self._remote_step_prefix(old_step))
                except NotImplementedError:
                    break
            self._prune_local(active_step=step)
        finally:
            with self._lock:
                self._pending_steps.discard(step)

    def save(self, payload: CheckpointPayload, *, blocking_remote: bool = False) -> Path:
        """Save ``payload`` atomically via Orbax and optionally sync to ``storage``."""
        if self._closed:
            raise RuntimeError("Cannot save using a closed LumenCheckpointer")
        if payload.step < 0:
            raise ValueError(f"payload.step must be non-negative, got {payload.step}")
        if payload.opt_state is None:
            raise ValueError("payload.opt_state must not be None when saving a checkpoint")

        has_router_biases = payload.router_biases is not None
        biases_to_save = (
            payload.router_biases
            if payload.router_biases is not None
            else jnp.zeros((1,), dtype=jnp.float32)
        )

        is_typed_rng_key = bool(
            jnp.issubdtype(payload.rng_key.dtype, jax.dtypes.prng_key)
        )
        rng_key_data = (
            jax.random.key_data(payload.rng_key)
            if is_typed_rng_key
            else jnp.asarray(payload.rng_key)
        )

        metadata_dict: dict[str, Any] = {
            "step": int(payload.step),
            "tokens_seen": int(payload.tokens_seen),
            "stage": int(payload.stage),
            "cursor": payload.cursor.to_dict(),
            "config_hash": self._config_hash,
            "model_structure": _extract_model_structure(self.cfg),
            "has_router_biases": has_router_biases,
            "is_typed_rng_key": is_typed_rng_key,
            "rng_key_shape": [int(dim) for dim in rng_key_data.shape],
            "rng_key_dtype": str(rng_key_data.dtype),
            "metrics": {str(k): float(v) for k, v in payload.metrics.items()},
        }

        if self.storage is not None:
            self._drain_completed_futures()
            with self._lock:
                self._pending_steps.add(payload.step)

        try:
            mgr = self._open_manager()
            try:
                mgr.save(
                    payload.step,
                    args=ocp.args.Composite(
                        params=ocp.args.StandardSave(payload.params),
                        opt_state=ocp.args.StandardSave(payload.opt_state),
                        router_biases=ocp.args.StandardSave({"value": biases_to_save}),
                        rng_key_data=ocp.args.StandardSave({"value": rng_key_data}),
                        metadata=ocp.args.JsonSave(metadata_dict),
                    ),
                    force=True,
                )
                mgr.wait_until_finished()
            finally:
                mgr.close()

            step_dir = self._local_step_dir(payload.step)

            if self.storage is None:
                self._prune_local(active_step=payload.step)
            elif self._executor is not None and not blocking_remote:
                fut = self._executor.submit(
                    self._upload_and_prune_remote, step_dir, payload.step
                )
                self._pending_futures.append(fut)
            else:
                self.flush_remote()
                self._upload_and_prune_remote(step_dir, payload.step)
        except BaseException:
            if self.storage is not None:
                with self._lock:
                    self._pending_steps.discard(payload.step)
            raise

        return step_dir

    def latest_step(self, *, check_remote: bool = True) -> int | None:
        """Return the highest available checkpoint step across local (and remote) storage."""
        steps = set(self._list_local_steps())
        if check_remote and self.storage is not None:
            steps.update(self._list_remote_steps())
        return max(steps) if steps else None

    def restore(
        self,
        template_params: nnx.State,
        template_opt_state: optax.OptState | None,
        template_router_biases: jax.Array | None,
        step: int | None = None,
        *,
        restore_opt_state: bool = True,
        allow_config_mismatch: bool = False,
    ) -> CheckpointPayload:
        """Restore a checkpoint, downloading from ``storage`` if absent locally."""
        if step is None:
            target_step = self.latest_step(check_remote=True)
            if target_step is None:
                raise FileNotFoundError(
                    f"No checkpoints found in {self._local_dir} or remote prefix "
                    f"{self._remote_prefix!r}"
                )
        else:
            target_step = int(step)

        local_step_dir = self._local_step_dir(target_step)
        if not local_step_dir.is_dir() or not any(local_step_dir.iterdir()):
            if self.storage is None:
                raise FileNotFoundError(
                    f"Checkpoint step {target_step} not found in {self._local_dir}"
                )
            self._local_dir.mkdir(parents=True, exist_ok=True)
            self.storage.download_dir(
                self._remote_step_prefix(target_step), local_step_dir
            )

        should_restore_opt = restore_opt_state and template_opt_state is not None

        mgr = self._open_manager()
        try:
            # Restore metadata first so config/structure mismatches fail cleanly before tensor restore.
            meta_bundle = cast(
                dict[str, Any],
                mgr.restore(
                    target_step,
                    args=ocp.args.Composite(metadata=ocp.args.JsonRestore()),
                ),
            )
            meta = cast(dict[str, Any], meta_bundle["metadata"])

            if not allow_config_mismatch:
                saved_hash = meta.get("config_hash")
                if saved_hash != self._config_hash:
                    raise ValueError(
                        f"Checkpoint config_hash mismatch at step {target_step}: "
                        f"saved={saved_hash!r}, active={self._config_hash!r}"
                    )
            else:
                saved_structure = meta.get("model_structure")
                expected_structure = _extract_model_structure(self.cfg)
                if saved_structure is None or saved_structure != expected_structure:
                    raise ValueError(
                        f"Checkpoint model_structure mismatch at step {target_step}: "
                        f"saved={saved_structure!r}, active={expected_structure!r}"
                    )

            has_router_biases = bool(meta["has_router_biases"])
            if has_router_biases:
                biases_restore_arg = (
                    ocp.args.StandardRestore({"value": template_router_biases})
                    if template_router_biases is not None
                    else ocp.args.StandardRestore()
                )
            else:
                biases_restore_arg = ocp.args.StandardRestore(
                    {"value": jnp.zeros((1,), dtype=jnp.float32)}
                )

            rng_shape = tuple(int(dim) for dim in meta["rng_key_shape"])
            rng_dtype = jnp.dtype(str(meta["rng_key_dtype"]))
            rng_template = jnp.zeros(rng_shape, dtype=rng_dtype)

            composite_kwargs: dict[str, Any] = {
                "params": ocp.args.StandardRestore(template_params),
                "router_biases": biases_restore_arg,
                "rng_key_data": ocp.args.StandardRestore({"value": rng_template}),
            }
            if should_restore_opt:
                composite_kwargs["opt_state"] = ocp.args.StandardRestore(template_opt_state)

            restored = cast(
                dict[str, Any],
                mgr.restore(
                    target_step,
                    args=ocp.args.Composite(**composite_kwargs),
                ),
            )
        finally:
            mgr.close()

        restored_biases_dict = cast(dict[str, Any], restored["router_biases"])
        restored_biases: jax.Array | None = (
            cast(jax.Array, restored_biases_dict["value"]) if has_router_biases else None
        )
        restored_key_dict = cast(dict[str, Any], restored["rng_key_data"])
        restored_key_data = cast(jax.Array, restored_key_dict["value"])
        is_typed_rng_key = bool(meta.get("is_typed_rng_key", True))
        rng_key = (
            jax.random.wrap_key_data(restored_key_data)
            if is_typed_rng_key
            else restored_key_data
        )

        cursor = DataCursor.from_dict(cast(dict[str, Any], meta["cursor"]))
        raw_metrics = cast(dict[str, Any], meta.get("metrics", {}))
        metrics = {str(k): float(v) for k, v in raw_metrics.items()}

        return CheckpointPayload(
            params=cast(nnx.State, restored["params"]),
            opt_state=cast(optax.OptState, restored["opt_state"]) if should_restore_opt else None,
            router_biases=restored_biases,
            rng_key=rng_key,
            step=int(meta["step"]),
            tokens_seen=int(meta["tokens_seen"]),
            stage=int(meta["stage"]),
            cursor=cursor,
            metrics=metrics,
        )

    def flush_remote(self) -> None:
        """Wait for all pending background remote uploads and re-raise any failure."""
        if not self._pending_futures:
            return
        pending = self._pending_futures
        self._pending_futures = []
        wait(pending)
        for fut in pending:
            fut.result()

    def close(self) -> None:
        """Release background upload worker resources."""
        if self._closed:
            return
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
