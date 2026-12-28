"""Google Cloud Storage StorageBackend implementation (lazy-imported for TRC runs)."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lumen.storage.base import (
    RemoteObject,
    RetryPolicy,
    normalize_remote_path,
    retry_with_backoff,
)


class GCSStorage:
    """StorageBackend backed by a GCS bucket with optional key prefix."""

    def __init__(
        self,
        bucket_name: str,
        prefix: str = "",
        retry_policy: RetryPolicy | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not bucket_name or not bucket_name.strip():
            raise ValueError("bucket_name must be a non-empty string")
        self.bucket_name = bucket_name
        self.prefix = "" if prefix == "" else normalize_remote_path(prefix)
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._sleep_fn = sleep_fn
        if client is not None:
            self._client: Any = client
        else:
            from google.cloud import storage as gcs_storage

            self._client = gcs_storage.Client()
        self._bucket: Any = self._client.bucket(self.bucket_name)

    def _call(self, fn: Callable[[], Any]) -> Any:
        return retry_with_backoff(fn, self.retry_policy, sleep_fn=self._sleep_fn)

    def _blob_name(self, remote_path: str) -> str:
        norm = normalize_remote_path(remote_path)
        return f"{self.prefix}/{norm}" if self.prefix else norm

    def _list_full_prefix(self, prefix: str) -> str:
        if prefix == "":
            return self.prefix
        norm = normalize_remote_path(prefix)
        return f"{self.prefix}/{norm}" if self.prefix else norm

    def _strip_prefix(self, blob_name: str) -> str:
        if not self.prefix:
            return blob_name
        lead = f"{self.prefix}/"
        if blob_name.startswith(lead):
            return blob_name[len(lead) :]
        return blob_name

    def exists(self, remote_path: str) -> bool:
        name = self._blob_name(remote_path)
        return bool(self._call(lambda: self._bucket.blob(name).exists()))

    def list_prefix(self, prefix: str) -> list[RemoteObject]:
        full = self._list_full_prefix(prefix)
        blobs = self._call(lambda: list(self._bucket.list_blobs(prefix=full)))
        results = [
            RemoteObject(path=self._strip_prefix(blob.name), size_bytes=int(blob.size or 0))
            for blob in blobs
        ]
        results.sort(key=lambda obj: obj.path)
        return results

    def download_file(self, remote_path: str, local_path: Path) -> Path:
        name = self._blob_name(remote_path)
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        self._call(lambda: self._bucket.blob(name).download_to_filename(str(dst)))
        return dst

    def download_dir(self, remote_prefix: str, local_dir: Path) -> Path:
        norm = normalize_remote_path(remote_prefix)
        dst_dir = Path(local_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        lead = f"{norm}/"
        for obj in self.list_prefix(norm):
            if obj.path.startswith(lead):
                rel = obj.path[len(lead) :]
            elif obj.path == norm:
                rel = Path(norm).name
            else:
                continue
            self.download_file(obj.path, dst_dir / Path(*rel.split("/")))
        return dst_dir

    def upload_file(self, local_path: Path, remote_path: str) -> None:
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        name = self._blob_name(remote_path)
        self._call(lambda: self._bucket.blob(name).upload_from_filename(str(src)))

    def upload_dir(self, local_dir: Path, remote_prefix: str) -> None:
        src_dir = Path(local_dir)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Local directory not found: {local_dir}")
        norm = normalize_remote_path(remote_prefix)
        for src in sorted(src_dir.rglob("*")):
            if not src.is_file():
                continue
            rel_posix = src.relative_to(src_dir).as_posix()
            self.upload_file(src, f"{norm}/{rel_posix}")

    def delete_prefix(self, remote_prefix: str) -> None:
        full = self._blob_name(remote_prefix)
        lead = f"{full}/"
        blobs = self._call(lambda: list(self._bucket.list_blobs(prefix=full)))
        for blob in blobs:
            if blob.name == full or blob.name.startswith(lead):
                self._call(lambda b=blob: b.delete())
