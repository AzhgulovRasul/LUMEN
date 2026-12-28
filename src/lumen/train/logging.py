"""Structured metrics logging (JSONL + optional W&B + composite) and BPB helper."""

from __future__ import annotations

import importlib
import json
import math
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Protocol, TextIO

from lumen.storage.base import StorageBackend, normalize_remote_path


def compute_bpb(ce_loss_nats: float, num_tokens: int, num_utf8_bytes: int) -> float:
    """Compute bits-per-byte (BPB) from cross-entropy loss in nats.

    Formula: ``(ce_loss_nats / ln(2)) * (num_tokens / num_utf8_bytes)``.

    Raises ``ValueError`` if ``num_tokens`` or ``num_utf8_bytes`` is negative.
    Returns ``0.0`` when ``num_utf8_bytes == 0`` or ``num_tokens == 0``.
    """
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
    if num_utf8_bytes < 0:
        raise ValueError(f"num_utf8_bytes must be non-negative, got {num_utf8_bytes}")
    if num_utf8_bytes == 0 or num_tokens == 0:
        return 0.0
    return (float(ce_loss_nats) / math.log(2.0)) * (num_tokens / num_utf8_bytes)


class MetricsLogger(Protocol):
    """Minimal protocol for scalar training telemetry sinks."""

    def log(self, step: int, metrics: Mapping[str, float]) -> None: ...

    def flush(self) -> None: ...

    def close(self) -> None: ...


class JSONLMetricsLogger:
    """Append-only JSONL metrics logger with optional remote :class:`StorageBackend` sync."""

    def __init__(
        self,
        path: Path,
        storage: StorageBackend | None = None,
        remote_path: str | None = None,
    ) -> None:
        if (storage is None) != (remote_path is None):
            raise ValueError("storage and remote_path must either both be set or both be None")
        self.path = Path(path)
        self.storage = storage
        self.remote_path = normalize_remote_path(remote_path) if remote_path is not None else None
        self._file: TextIO | None = None
        self._closed = False
        if (
            self.storage is not None
            and self.remote_path is not None
            and not self.path.exists()
            and self.storage.exists(self.remote_path)
        ):
            self.storage.download_file(self.remote_path, self.path)

    def _ensure_open(self) -> TextIO:
        if self._closed:
            raise RuntimeError("Cannot write to a closed JSONLMetricsLogger")
        if self._file is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("a", encoding="utf-8")
        return self._file

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        handle = self._ensure_open()
        record: dict[str, int | float] = {"step": int(step)}
        for key, value in metrics.items():
            record[str(key)] = float(value)
        handle.write(json.dumps(record, sort_keys=False) + "\n")

    def flush(self) -> None:
        if self._file is not None and not self._file.closed:
            self._file.flush()
        if self.storage is not None and self.remote_path is not None and self.path.exists():
            self.storage.upload_file(self.path, self.remote_path)

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.flush()
        finally:
            self._closed = True
            if self._file is not None and not self._file.closed:
                self._file.close()
            self._file = None


class WandbMetricsLogger:
    """Optional Weights & Biases logger that lazy-imports ``wandb`` only when constructed."""

    def __init__(
        self,
        project: str,
        run_name: str,
        config: dict[str, Any],
        wandb_module: Any | None = None,
    ) -> None:
        wandb_mod = importlib.import_module("wandb") if wandb_module is None else wandb_module
        self._run: Any = wandb_mod.init(project=project, name=run_name, config=config)
        self._closed = False

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        if self._closed:
            raise RuntimeError("Cannot write to a closed WandbMetricsLogger")
        payload = {str(k): float(v) for k, v in metrics.items()}
        self._run.log(payload, step=int(step))

    def flush(self) -> None:
        return None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._run.finish()


class CompositeMetricsLogger:
    """Fan-out logger forwarding every call to a sequence of :class:`MetricsLogger` sinks."""

    def __init__(self, loggers: Sequence[MetricsLogger]) -> None:
        self._loggers: tuple[MetricsLogger, ...] = tuple(loggers)

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        for logger in self._loggers:
            logger.log(step, metrics)

    def flush(self) -> None:
        for logger in self._loggers:
            logger.flush()

    def close(self) -> None:
        with ExitStack() as stack:
            for logger in self._loggers:
                stack.callback(logger.close)
