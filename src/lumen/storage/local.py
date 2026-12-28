"""Filesystem-backed StorageBackend implementation for local development and tests."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

from lumen.storage.base import RemoteObject, normalize_remote_path


class LocalStorage:
    """StorageBackend storing objects under a local root directory."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()

    def _resolve(self, remote_path: str) -> Path:
        norm = normalize_remote_path(remote_path)
        target = (self.root / Path(*norm.split("/"))).resolve()
        try:
            target.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"remote_path escapes storage root: {remote_path!r}") from exc
        return target

    def _relative_posix(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def exists(self, remote_path: str) -> bool:
        return self._resolve(remote_path).exists()

    def list_prefix(self, prefix: str) -> list[RemoteObject]:
        if not self.root.exists():
            return []
        if prefix == "":
            norm = ""
        else:
            norm = normalize_remote_path(prefix)

        results: list[RemoteObject] = []
        for entry in sorted(self.root.rglob("*")):
            if not entry.is_file():
                continue
            rel = self._relative_posix(entry)
            if not norm or rel == norm or rel.startswith(norm):
                results.append(RemoteObject(path=rel, size_bytes=entry.stat().st_size))
        results.sort(key=lambda obj: obj.path)
        return results

    def download_file(self, remote_path: str, local_path: Path) -> Path:
        src = self._resolve(remote_path)
        if not src.is_file():
            raise FileNotFoundError(f"Remote file not found: {remote_path}")
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst

    def download_dir(self, remote_prefix: str, local_dir: Path) -> Path:
        src_dir = self._resolve(remote_prefix)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Remote directory not found: {remote_prefix}")
        dst_dir = Path(local_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(src_dir.rglob("*")):
            if not src.is_file():
                continue
            rel = src.relative_to(src_dir)
            dst = dst_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        return dst_dir

    def upload_file(self, local_path: Path, remote_path: str) -> None:
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        dst = self._resolve(remote_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=dst.parent)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            shutil.copy2(src, tmp_path)
            os.replace(tmp_path, dst)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    def upload_dir(self, local_dir: Path, remote_prefix: str) -> None:
        src_dir = Path(local_dir)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Local directory not found: {local_dir}")
        norm = normalize_remote_path(remote_prefix)
        self._resolve(norm).mkdir(parents=True, exist_ok=True)
        for src in sorted(src_dir.rglob("*")):
            if not src.is_file():
                continue
            rel_posix = src.relative_to(src_dir).as_posix()
            self.upload_file(src, f"{norm}/{rel_posix}")

    def delete_prefix(self, remote_prefix: str) -> None:
        target = self._resolve(remote_prefix)
        if target.is_dir():
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
