"""Kaggle Datasets StorageBackend implementation via the ``kaggle`` CLI."""

from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from lumen.storage.base import (
    RemoteObject,
    RetryPolicy,
    normalize_remote_path,
    retry_with_backoff,
)


def _default_runner(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return proc.stdout


_SLUG_PART_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def _validate_dataset_slug(dataset_slug: str) -> str:
    parts = dataset_slug.strip().split("/")
    if len(parts) != 2:
        raise ValueError(
            f"dataset_slug must be in 'owner/dataset' format, got {dataset_slug!r}"
        )
    owner, dataset = parts[0].strip(), parts[1].strip()
    if not (_SLUG_PART_RE.fullmatch(owner) and _SLUG_PART_RE.fullmatch(dataset)):
        raise ValueError(
            f"dataset_slug segments must match [A-Za-z0-9][A-Za-z0-9_-]*, got {dataset_slug!r}"
        )
    return f"{owner}/{dataset}"


class KaggleDatasetStorage:
    """StorageBackend wrapping the Kaggle Datasets CLI with injectable command runner."""

    def __init__(
        self,
        dataset_slug: str,
        retry_policy: RetryPolicy | None = None,
        runner: Callable[[list[str]], str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.dataset_slug = _validate_dataset_slug(dataset_slug)
        self.retry_policy = retry_policy if retry_policy is not None else RetryPolicy()
        self._runner = runner if runner is not None else _default_runner
        self._sleep_fn = sleep_fn

    def _run(self, cmd: list[str]) -> str:
        return retry_with_backoff(
            lambda: self._runner(cmd),
            self.retry_policy,
            sleep_fn=self._sleep_fn,
        )

    def _write_metadata(self, stage_dir: Path) -> None:
        dataset_name = self.dataset_slug.split("/", 1)[1]
        meta = {
            "title": dataset_name,
            "id": self.dataset_slug,
            "licenses": [{"name": "apache-2.0"}],
        }
        (stage_dir / "dataset-metadata.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )

    def list_prefix(self, prefix: str) -> list[RemoteObject]:
        norm = "" if prefix == "" else normalize_remote_path(prefix)
        output = self._run(["kaggle", "datasets", "files", self.dataset_slug, "--csv"])
        reader = csv.DictReader(io.StringIO(output))
        results: list[RemoteObject] = []
        for row in reader:
            raw_name = (row.get("name") or "").strip()
            if not raw_name:
                continue
            item_path = normalize_remote_path(raw_name)
            if norm and not (item_path == norm or item_path.startswith(norm)):
                continue
            raw_size = (row.get("size") or "0").strip()
            try:
                size_bytes = int(raw_size)
            except ValueError:
                size_bytes = 0
            results.append(RemoteObject(path=item_path, size_bytes=size_bytes))
        results.sort(key=lambda obj: obj.path)
        return results

    def exists(self, remote_path: str) -> bool:
        norm = normalize_remote_path(remote_path)
        return any(
            obj.path == norm or obj.path.startswith(norm + "/")
            for obj in self.list_prefix(norm)
        )

    def download_file(self, remote_path: str, local_path: Path) -> Path:
        norm = normalize_remote_path(remote_path)
        dst = Path(local_path)
        with tempfile.TemporaryDirectory(prefix="lumen_kaggle_dl_") as tmp:
            stage_dir = Path(tmp)
            self._run(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    self.dataset_slug,
                    "-f",
                    norm,
                    "-p",
                    str(stage_dir),
                    "--unzip",
                ]
            )
            nested_candidate = stage_dir / Path(*norm.split("/"))
            flat_candidate = stage_dir / Path(norm).name
            if nested_candidate.is_file():
                src = nested_candidate
            elif flat_candidate.is_file():
                src = flat_candidate
            else:
                raise FileNotFoundError(
                    f"Remote file {norm!r} not found in Kaggle dataset {self.dataset_slug}"
                )
            dst.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=".lumen_tmp_")
            os.close(fd)
            tmp_dst = Path(tmp_name)
            try:
                shutil.copy2(src, tmp_dst)
                os.replace(tmp_dst, dst)
            except BaseException:
                tmp_dst.unlink(missing_ok=True)
                raise
        return dst

    def download_dir(self, remote_prefix: str, local_dir: Path) -> Path:
        norm = normalize_remote_path(remote_prefix)
        dst_dir = Path(local_dir)
        with tempfile.TemporaryDirectory(prefix="lumen_kaggle_dl_") as tmp:
            stage_dir = Path(tmp)
            self._run(
                [
                    "kaggle",
                    "datasets",
                    "download",
                    self.dataset_slug,
                    "-p",
                    str(stage_dir),
                    "--unzip",
                ]
            )
            src_dir = stage_dir / Path(*norm.split("/"))
            if not src_dir.is_dir():
                raise FileNotFoundError(
                    f"Remote prefix {norm!r} not found in Kaggle dataset {self.dataset_slug}"
                )
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=True)
        return dst_dir

    def upload_file(self, local_path: Path, remote_path: str) -> None:
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Local file not found: {local_path}")
        norm = normalize_remote_path(remote_path)
        with tempfile.TemporaryDirectory(prefix="lumen_kaggle_") as tmp:
            stage_dir = Path(tmp)
            target = stage_dir / Path(*norm.split("/"))
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            self._write_metadata(stage_dir)
            self._run(
                [
                    "kaggle",
                    "datasets",
                    "version",
                    "-p",
                    str(stage_dir),
                    "-m",
                    f"Upload {norm}",
                    "--dir-mode",
                    "zip",
                ]
            )

    def upload_dir(self, local_dir: Path, remote_prefix: str) -> None:
        src_dir = Path(local_dir)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Local directory not found: {local_dir}")
        norm = normalize_remote_path(remote_prefix)
        with tempfile.TemporaryDirectory(prefix="lumen_kaggle_") as tmp:
            stage_dir = Path(tmp)
            target_dir = stage_dir / Path(*norm.split("/"))
            shutil.copytree(src_dir, target_dir)
            self._write_metadata(stage_dir)
            self._run(
                [
                    "kaggle",
                    "datasets",
                    "version",
                    "-p",
                    str(stage_dir),
                    "-m",
                    f"Upload {norm}",
                    "--dir-mode",
                    "zip",
                ]
            )

    def delete_prefix(self, remote_prefix: str) -> None:
        normalize_remote_path(remote_prefix)
        raise NotImplementedError(
            "KaggleDatasetStorage does not support delete_prefix directly; "
            "publish a new dataset version without the prefix."
        )
