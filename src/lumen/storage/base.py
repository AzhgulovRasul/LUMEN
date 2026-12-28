"""Core StorageBackend protocol, path sanitization, retry policy, and checkpoint rotation."""

from __future__ import annotations

import errno
import re
import time
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar, runtime_checkable

T = TypeVar("T")

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_NON_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404})

_TRANSIENT_ERRNOS: frozenset[int] = frozenset(
    code
    for name in (
        "ECONNRESET",
        "ECONNREFUSED",
        "ECONNABORTED",
        "ETIMEDOUT",
        "EHOSTUNREACH",
        "ENETUNREACH",
        "ENETDOWN",
        "EPIPE",
        "EAI_AGAIN",
        "WSAECONNRESET",
        "WSAECONNREFUSED",
        "WSAECONNABORTED",
        "WSAETIMEDOUT",
        "WSAEHOSTUNREACH",
        "WSAENETUNREACH",
    )
    if (code := getattr(errno, name, None)) is not None
)


@dataclass(frozen=True)
class RemoteObject:
    """Metadata describing a single object stored in a StorageBackend."""

    path: str
    size_bytes: int


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff configuration for transient storage failures."""

    max_retries: int = 5
    base_delay_s: float = 1.0
    max_delay_s: float = 60.0
    backoff_factor: float = 2.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be non-negative, got {self.max_retries}")
        if self.base_delay_s < 0.0:
            raise ValueError(f"base_delay_s must be non-negative, got {self.base_delay_s}")
        if self.max_delay_s < 0.0:
            raise ValueError(f"max_delay_s must be non-negative, got {self.max_delay_s}")
        if self.backoff_factor < 1.0:
            raise ValueError(f"backoff_factor must be >= 1.0, got {self.backoff_factor}")


def extract_http_status(exc: BaseException) -> int | None:
    """Extract an HTTP status code from common client exception shapes."""
    response = getattr(exc, "response", None)
    for candidate in (
        getattr(response, "status_code", None) if response is not None else None,
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
    ):
        if (
            isinstance(candidate, int)
            and not isinstance(candidate, bool)
            and 100 <= candidate <= 599
        ):
            return candidate
    return None


def is_retryable_error(exc: BaseException) -> bool:
    """Return True for transient network/rate-limit/5xx errors, False otherwise."""
    if isinstance(exc, ValueError):
        return False
    status = extract_http_status(exc)
    if status is not None:
        if status in _NON_RETRYABLE_STATUS_CODES:
            return False
        return status in _RETRYABLE_STATUS_CODES
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    if isinstance(exc, OSError):
        return exc.errno in _TRANSIENT_ERRNOS
    return False


def retry_with_backoff(
    fn: Callable[[], T],
    policy: RetryPolicy | None = None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    """Invoke ``fn`` with bounded exponential backoff on retryable errors."""
    cfg = policy if policy is not None else RetryPolicy()
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= cfg.max_retries or not is_retryable_error(exc):
                raise
            delay = min(cfg.max_delay_s, cfg.base_delay_s * (cfg.backoff_factor**attempt))
            sleep_fn(delay)
            attempt += 1


def normalize_remote_path(remote_path: str) -> str:
    """Validate and normalize a relative POSIX remote path.

    Rejects empty paths, null bytes, leading slashes/backslashes, Windows drive
    prefixes (e.g. ``C:\\foo``, ``C:/foo``), and ``..`` traversal segments.
    """
    if "\x00" in remote_path:
        raise ValueError(f"remote_path contains null byte: {remote_path!r}")
    if not remote_path or not remote_path.strip():
        raise ValueError("remote_path must not be empty")
    if remote_path.startswith(("/", "\\")):
        raise ValueError(f"remote_path must be relative, got {remote_path!r}")
    if _WINDOWS_DRIVE_RE.match(remote_path):
        raise ValueError(f"remote_path must not contain a drive prefix: {remote_path!r}")

    unified = remote_path.replace("\\", "/")
    raw_segments = unified.split("/")
    parts: list[str] = []
    for seg in raw_segments:
        if seg == "..":
            raise ValueError(f"remote_path must not contain '..' segments: {remote_path!r}")
        if not seg or seg == ".":
            continue
        parts.append(seg)

    if not parts:
        raise ValueError(f"remote_path resolved to empty path: {remote_path!r}")
    return "/".join(parts)


def prune_checkpoint_steps(
    steps: Iterable[int],
    keep_last: int = 2,
    keep_milestones: Collection[int] = (),
) -> list[int]:
    """Return sorted step IDs eligible for deletion while preserving recent and milestone steps."""
    if keep_last < 0:
        raise ValueError(f"keep_last must be non-negative, got {keep_last}")
    unique_steps = sorted(set(steps))
    if not unique_steps:
        return []
    keep_set = set(keep_milestones)
    if keep_last > 0:
        keep_set.update(unique_steps[-keep_last:])
    return [step for step in unique_steps if step not in keep_set]


@runtime_checkable
class StorageBackend(Protocol):
    """Abstract object/directory storage contract for checkpoints, shards, and logs."""

    def exists(self, remote_path: str) -> bool: ...

    def list_prefix(self, prefix: str) -> list[RemoteObject]: ...

    def download_file(self, remote_path: str, local_path: Path) -> Path: ...

    def download_dir(self, remote_prefix: str, local_dir: Path) -> Path: ...

    def upload_file(self, local_path: Path, remote_path: str) -> None: ...

    def upload_dir(self, local_dir: Path, remote_prefix: str) -> None: ...

    def delete_prefix(self, remote_prefix: str) -> None: ...
