"""Hugging Face Hub StorageBackend implementation with exponential-backoff retry."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from lumen.storage.base import (
    RemoteObject,
    RetryPolicy,
    extract_http_status,
    normalize_remote_path,
    retry_with_backoff,
)


class HFHubStorage:
    """StorageBackend backed by a Hugging Face Hub repository via ``HfApi``."""

    def __init__(
        self,
        repo_id: str,
        repo_type: str = "model",
        token: str | None = None,
        retry_policy: RetryPolicy | None = None,
        api: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not repo_id or not repo_id.strip():
            raise ValueError("repo_id must be a non-empty string")
        self.repo_id = repo_id
        self.repo_type = repo_type
        self.token = token
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._sleep_fn = sleep_fn
        if api is not None:
            self._api: Any = api
        else:
            from huggingface_hub import HfApi

            self._api = HfApi(token=token)

    def _call(self, fn: Callable[[], Any]) -> Any:
        return retry_with_backoff(fn, self.retry_policy, sleep_fn=self._sleep_fn)

    def exists(self, remote_path: str) -> bool:
        norm = normalize_remote_path(remote_path)
        try:
            return bool(
                self._call(
                    lambda: self._api.file_exists(
                        repo_id=self.repo_id,
                        filename=norm,
                        repo_type=self.repo_type,
                        token=self.token,
                    )
                )
            )
        except Exception as exc:
            if extract_http_status(exc) == 404:
                return False
            raise

    def list_prefix(self, prefix: str) -> list[RemoteObject]:
        norm = "" if prefix == "" else normalize_remote_path(prefix)
        try:
            entries = self._call(
                lambda: list(
                    self._api.list_repo_tree(
                        repo_id=self.repo_id,
                        path_in_repo=norm or None,
                        recursive=True,
                        repo_type=self.repo_type,
                        token=self.token,
                    )
                )
            )
        except Exception as exc:
            if extract_http_status(exc) == 404:
                return []
            raise

        results: list[RemoteObject] = []
        for entry in entries:
            size = getattr(entry, "size", None)
            path = getattr(entry, "path", None)
            if size is None or not isinstance(path, str):
                continue
            results.append(RemoteObject(path=path, size_bytes=int(size)))
        results.sort(key=lambda obj: obj.path)
        return results

    def download_file(self, remote_path: str, local_path: Path) -> Path:
        norm = normalize_remote_path(remote_path)
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        downloaded = self._call(
            lambda: self._api.hf_hub_download(
                repo_id=self.repo_id,
                filename=norm,
                repo_type=self.repo_type,
                token=self.token,
                local_dir=str(dst.parent),
            )
        )
        src = Path(downloaded)
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
        return dst

    def download_dir(self, remote_prefix: str, local_dir: Path) -> Path:
        norm = normalize_remote_path(remote_prefix)
        dst_dir = Path(local_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        self._call(
            lambda: self._api.snapshot_download(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                token=self.token,
                allow_patterns=f"{norm}/**",
                local_dir=str(dst_dir),
            )
        )
        nested = dst_dir / Path(*norm.split("/"))
        if nested.is_dir() and nested.resolve() != dst_dir.resolve():
            for item in sorted(nested.rglob("*")):
                if not item.is_file():
                    continue
                target = dst_dir / item.relative_to(nested)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), str(target))
            shutil.rmtree(nested, ignore_errors=True)
        return dst_dir

    def upload_file(self, local_path: Path, remote_path: str) -> None:
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        norm = normalize_remote_path(remote_path)
        self._call(
            lambda: self._api.upload_file(
                path_or_fileobj=str(src),
                path_in_repo=norm,
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                token=self.token,
                commit_message=f"Upload {norm}",
            )
        )

    def upload_dir(self, local_dir: Path, remote_prefix: str) -> None:
        src_dir = Path(local_dir)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Local directory not found: {local_dir}")
        norm = normalize_remote_path(remote_prefix)
        self._call(
            lambda: self._api.upload_folder(
                folder_path=str(src_dir),
                path_in_repo=norm,
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                token=self.token,
                commit_message=f"Upload {norm}",
            )
        )

    def delete_prefix(self, remote_prefix: str) -> None:
        norm = normalize_remote_path(remote_prefix)
        self._call(
            lambda: self._api.delete_folder(
                path_in_repo=norm,
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                token=self.token,
                commit_message=f"Delete {norm}",
            )
        )
