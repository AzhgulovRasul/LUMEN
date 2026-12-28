"""Tests for LUMEN StorageBackend abstraction, retry policy, security, and checkpoint rotation."""

from __future__ import annotations

import errno
from pathlib import Path
from typing import Any

import pytest

from lumen.storage import (
    GCSStorage,
    HFHubStorage,
    KaggleDatasetStorage,
    LocalStorage,
    RemoteObject,
    RetryPolicy,
    StorageBackend,
    StorageConfig,
    build_storage_backend,
    is_retryable_error,
    normalize_remote_path,
    prune_checkpoint_steps,
    retry_with_backoff,
)


class _FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _FakeHTTPError(Exception):
    def __init__(self, status_code: int, message: str = "http error") -> None:
        super().__init__(message)
        self.response = _FakeResponse(status_code)


class _FakeStatusCodeError(Exception):
    def __init__(self, code: int, message: str = "api error") -> None:
        super().__init__(message)
        self.code = code


class _FakeRepoFile:
    def __init__(self, path: str, size: int) -> None:
        self.path = path
        self.size = size


class _FakeRepoFolder:
    def __init__(self, path: str) -> None:
        self.path = path


class _FakeHfApi:
    def __init__(self, failures: dict[str, list[BaseException]] | None = None) -> None:
        self.failures = {k: list(v) for k, v in (failures or {}).items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.tree: list[Any] = []

    def _record_and_maybe_fail(self, name: str, kwargs: dict[str, Any]) -> None:
        self.calls.append((name, kwargs))
        queue = self.failures.get(name)
        if queue:
            raise queue.pop(0)

    def file_exists(self, **kwargs: Any) -> bool:
        self._record_and_maybe_fail("file_exists", kwargs)
        return any(
            isinstance(item, _FakeRepoFile) and item.path == kwargs["filename"]
            for item in self.tree
        )

    def list_repo_tree(self, **kwargs: Any) -> list[Any]:
        self._record_and_maybe_fail("list_repo_tree", kwargs)
        return list(self.tree)

    def upload_file(self, **kwargs: Any) -> str:
        self._record_and_maybe_fail("upload_file", kwargs)
        return "commit-file"

    def upload_folder(self, **kwargs: Any) -> str:
        self._record_and_maybe_fail("upload_folder", kwargs)
        return "commit-folder"

    def delete_folder(self, **kwargs: Any) -> str:
        self._record_and_maybe_fail("delete_folder", kwargs)
        return "commit-delete"

    def hf_hub_download(self, **kwargs: Any) -> str:
        self._record_and_maybe_fail("hf_hub_download", kwargs)
        local_dir = Path(kwargs["local_dir"])
        cache_file = local_dir / ".cache" / "huggingface" / "download" / "meta.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text("{}", encoding="utf-8")
        out = local_dir / Path(*kwargs["filename"].split("/"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"hf-file-content")
        return str(out)

    def snapshot_download(self, **kwargs: Any) -> str:
        self._record_and_maybe_fail("snapshot_download", kwargs)
        local_dir = Path(kwargs["local_dir"])
        cache_file = local_dir / ".cache" / "huggingface" / "download" / "meta.json"
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text("{}", encoding="utf-8")
        patterns = kwargs.get("allow_patterns", "")
        prefix = patterns.rstrip("/*") if isinstance(patterns, str) else ""
        target = local_dir / prefix / "model.bin" if prefix else local_dir / "model.bin"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"hf-dir-content")
        return str(local_dir)


class _FakeGCSBlob:
    def __init__(self, bucket: _FakeGCSBucket, name: str) -> None:
        self._bucket = bucket
        self.name = name

    @property
    def size(self) -> int:
        return len(self._bucket.store.get(self.name, b""))

    def exists(self) -> bool:
        return self.name in self._bucket.store

    def upload_from_filename(self, filename: str) -> None:
        self._bucket.calls.append(("upload", self.name))
        self._bucket.store[self.name] = Path(filename).read_bytes()

    def download_to_filename(self, filename: str) -> None:
        self._bucket.calls.append(("download", self.name))
        if self.name not in self._bucket.store:
            raise _FakeStatusCodeError(404, "not found")
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        Path(filename).write_bytes(self._bucket.store[self.name])

    def delete(self) -> None:
        self._bucket.calls.append(("delete", self.name))
        self._bucket.store.pop(self.name, None)


class _FakeGCSBucket:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.calls: list[tuple[str, str]] = []

    def blob(self, name: str) -> _FakeGCSBlob:
        return _FakeGCSBlob(self, name)

    def list_blobs(self, prefix: str = "") -> list[_FakeGCSBlob]:
        self.calls.append(("list", prefix))
        return [
            _FakeGCSBlob(self, key)
            for key in sorted(self.store)
            if key.startswith(prefix)
        ]


class _FakeGCSClient:
    def __init__(self) -> None:
        self.buckets: dict[str, _FakeGCSBucket] = {}

    def bucket(self, name: str) -> _FakeGCSBucket:
        if name not in self.buckets:
            self.buckets[name] = _FakeGCSBucket()
        return self.buckets[name]


def test_local_storage_file_and_dir_roundtrip(tmp_path: Path) -> None:
    root = tmp_path / "remote"
    storage = LocalStorage(root)
    assert isinstance(storage, StorageBackend)

    src_file = tmp_path / "src.bin"
    src_file.write_bytes(b"hello lumen")

    assert not storage.exists("shards/s0.bin")
    storage.upload_file(src_file, "shards/s0.bin")
    assert storage.exists("shards/s0.bin")

    dst_file = tmp_path / "downloads" / "s0.bin"
    returned = storage.download_file("shards/s0.bin", dst_file)
    assert returned == dst_file
    assert dst_file.read_bytes() == b"hello lumen"

    # Nested directory upload / list / download / delete
    src_dir = tmp_path / "ckpt_src"
    (src_dir / "nested").mkdir(parents=True)
    (src_dir / "meta.json").write_text('{"step": 10}', encoding="utf-8")
    (src_dir / "nested" / "weights.bin").write_bytes(b"123456")

    storage.upload_dir(src_dir, "checkpoints/step_10")
    storage.upload_dir(src_dir, "checkpoints/step_100")
    assert storage.exists("checkpoints/step_10")

    listed = storage.list_prefix("checkpoints/step_10")
    assert RemoteObject("checkpoints/step_10/meta.json", 12) in listed
    assert RemoteObject("checkpoints/step_10/nested/weights.bin", 6) in listed

    all_objects = storage.list_prefix("")
    assert any(obj.path == "shards/s0.bin" for obj in all_objects)

    dst_dir = tmp_path / "ckpt_dst"
    assert storage.download_dir("checkpoints/step_10", dst_dir) == dst_dir
    assert (dst_dir / "meta.json").read_text(encoding="utf-8") == '{"step": 10}'
    assert (dst_dir / "nested" / "weights.bin").read_bytes() == b"123456"

    # delete_prefix on step_10 must NOT delete step_100
    storage.delete_prefix("checkpoints/step_10")
    assert not storage.exists("checkpoints/step_10")
    assert storage.exists("checkpoints/step_100")

    with pytest.raises(FileNotFoundError):
        storage.download_file("does/not/exist.bin", tmp_path / "missing.bin")


def test_storage_security_retry_and_safe_rotation(tmp_path: Path) -> None:
    # Path traversal and invalid absolute paths must be rejected
    for bad in [
        "",
        "   ",
        "../secret",
        "a/../b",
        "..",
        "/etc/passwd",
        "\\windows\\system32",
        "C:\\foo\\bar",
        "C:/foo/bar",
        "d:relative",
        "foo\x00bar",
    ]:
        with pytest.raises(ValueError):
            normalize_remote_path(bad)

    assert normalize_remote_path("checkpoints/step_0001/") == "checkpoints/step_0001"
    assert normalize_remote_path("checkpoints\\step_0002") == "checkpoints/step_0002"

    # Retry classification
    for code in (429, 500, 502, 503, 504):
        assert is_retryable_error(_FakeHTTPError(code))
        assert is_retryable_error(_FakeStatusCodeError(code))
    assert is_retryable_error(TimeoutError("timed out"))
    assert is_retryable_error(ConnectionError("conn dropped"))
    assert is_retryable_error(OSError(errno.ECONNRESET, "reset"))

    for code in (400, 401, 403, 404):
        assert not is_retryable_error(_FakeHTTPError(code))
        assert not is_retryable_error(_FakeStatusCodeError(code))
    assert not is_retryable_error(ValueError("bad input"))
    assert not is_retryable_error(FileNotFoundError("no such file"))

    # Exponential backoff bounded by max_delay_s
    sleeps: list[float] = []
    attempts = {"n": 0}

    def _flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 4:
            raise _FakeHTTPError(503, "busy")
        return "ok"

    policy = RetryPolicy(max_retries=5, base_delay_s=1.0, max_delay_s=3.0, backoff_factor=2.0)
    assert retry_with_backoff(_flaky, policy, sleep_fn=sleeps.append) == "ok"
    assert sleeps == [1.0, 2.0, 3.0]

    # HFHubStorage retries HTTP 429 twice then succeeds on attempt 3
    upload_dir = tmp_path / "ckpt_upload"
    upload_dir.mkdir()
    (upload_dir / "state.bin").write_bytes(b"abc")

    hf_sleeps: list[float] = []
    fake_api = _FakeHfApi(
        failures={
            "upload_folder": [
                _FakeHTTPError(429, "rate limited"),
                _FakeHTTPError(429, "rate limited"),
            ]
        }
    )
    hf = HFHubStorage(
        repo_id="org/lumen-ckpts",
        repo_type="model",
        retry_policy=RetryPolicy(max_retries=4, base_delay_s=0.5, max_delay_s=10.0),
        api=fake_api,
        sleep_fn=hf_sleeps.append,
    )
    hf.upload_dir(upload_dir, "checkpoints/step_10")
    assert len([c for c in fake_api.calls if c[0] == "upload_folder"]) == 3
    assert hf_sleeps == [0.5, 1.0]

    # HFHubStorage fails fast (1 call, 0 sleeps) on HTTP 401 and 403
    for status in (401, 403):
        ff_sleeps: list[float] = []
        ff_api = _FakeHfApi(failures={"upload_folder": [_FakeHTTPError(status, "auth error")]})
        ff_hf = HFHubStorage(
            repo_id="org/lumen-ckpts",
            api=ff_api,
            sleep_fn=ff_sleeps.append,
        )
        with pytest.raises(_FakeHTTPError):
            ff_hf.upload_dir(upload_dir, "checkpoints/step_10")
        assert len([c for c in ff_api.calls if c[0] == "upload_folder"]) == 1
        assert ff_sleeps == []

    # HFHubStorage list/exists/download/delete
    fake_api.tree = [
        _FakeRepoFolder("checkpoints"),
        _FakeRepoFile("checkpoints/step_10/state.bin", 3),
    ]
    assert hf.exists("checkpoints/step_10/state.bin")
    assert hf.list_prefix("checkpoints") == [
        RemoteObject("checkpoints/step_10/state.bin", 3)
    ]
    dl_file = hf.download_file("checkpoints/step_10/state.bin", tmp_path / "hf_dl" / "local.bin")
    assert dl_file.read_bytes() == b"hf-file-content"
    assert not (dl_file.parent / ".cache").exists()
    assert not (dl_file.parent / "checkpoints").exists()
    dl_dir = hf.download_dir("checkpoints/step_10", tmp_path / "hf_dir")
    assert (dl_dir / "model.bin").read_bytes() == b"hf-dir-content"
    assert not (dl_dir / ".cache").exists()
    assert not (dl_dir / "checkpoints").exists()
    hf.delete_prefix("checkpoints/step_10")
    assert any(c[0] == "delete_folder" for c in fake_api.calls)

    # Checkpoint rotation preserves keep_last largest steps and all keep_milestones
    assert prune_checkpoint_steps(
        [100, 200, 300, 400, 500],
        keep_last=2,
        keep_milestones={100},
    ) == [200, 300]
    assert prune_checkpoint_steps([500, 100, 300, 300], keep_last=1, keep_milestones={100}) == [
        300
    ]
    assert prune_checkpoint_steps([10, 20], keep_last=5) == []
    with pytest.raises(ValueError):
        prune_checkpoint_steps([10, 20], keep_last=-1)


def test_kaggle_dataset_and_gcs_storage_with_mock_clients(tmp_path: Path) -> None:
    # KaggleDatasetStorage with injected runner
    kaggle_cmds: list[list[str]] = []

    def _fake_runner(cmd: list[str]) -> str:
        kaggle_cmds.append(cmd)
        if cmd[:3] == ["kaggle", "datasets", "files"]:
            return (
                "name,size,creationDate\n"
                "checkpoints/step_00000010/meta.json,128,2026-12-28\n"
                "checkpoints/step_00000010/nested/weights.bin,64,2026-12-28\n"
                "shards/s0.bin,4096,2026-12-28\n"
            )
        if cmd[:3] == ["kaggle", "datasets", "download"]:
            p_idx = cmd.index("-p")
            stage_dir = Path(cmd[p_idx + 1])
            if "-f" in cmd:
                f_idx = cmd.index("-f")
                remote_name = cmd[f_idx + 1]
                if remote_name == "shards/s0.bin":
                    # Kaggle CLI often extracts single-file downloads flat by basename
                    out = stage_dir / Path(remote_name).name
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(b"kaggle-shard-bytes")
                elif remote_name == "logs/metrics.jsonl":
                    out = stage_dir / Path(*remote_name.split("/"))
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text('{"step": 1}\n', encoding="utf-8")
            else:
                ckpt_dir = stage_dir / "checkpoints" / "step_00000010"
                (ckpt_dir / "nested").mkdir(parents=True, exist_ok=True)
                (ckpt_dir / "meta.json").write_text('{"step": 10}', encoding="utf-8")
                (ckpt_dir / "nested" / "weights.bin").write_bytes(b"kaggle-weights")
                other_dir = stage_dir / "shards"
                other_dir.mkdir(parents=True, exist_ok=True)
                (other_dir / "s0.bin").write_bytes(b"other-shard")
        return "ok"

    kaggle = KaggleDatasetStorage(
        dataset_slug="lumen/checkpoints",
        runner=_fake_runner,
        sleep_fn=lambda _: None,
    )
    assert kaggle.list_prefix("checkpoints") == [
        RemoteObject("checkpoints/step_00000010/meta.json", 128),
        RemoteObject("checkpoints/step_00000010/nested/weights.bin", 64),
    ]
    assert kaggle.exists("checkpoints/step_00000010/meta.json")
    assert not kaggle.exists("checkpoints/step_99/meta.json")

    src_dir = tmp_path / "k_src"
    src_dir.mkdir()
    (src_dir / "data.bin").write_bytes(b"payload")
    kaggle.upload_dir(src_dir, "checkpoints/step_20")
    assert any(cmd[:3] == ["kaggle", "datasets", "version"] for cmd in kaggle_cmds)
    assert not (src_dir / "dataset-metadata.json").exists()

    kaggle.upload_file(src_dir / "data.bin", "shards/data.bin")
    assert any(cmd[:3] == ["kaggle", "datasets", "version"] for cmd in kaggle_cmds)

    # download_file relocates to an arbitrary target filename (both flat & nested extraction)
    dl_file = kaggle.download_file("shards/s0.bin", tmp_path / "k_dl" / "custom_name.bin")
    assert dl_file == tmp_path / "k_dl" / "custom_name.bin"
    assert dl_file.read_bytes() == b"kaggle-shard-bytes"
    assert any(cmd[:3] == ["kaggle", "datasets", "download"] for cmd in kaggle_cmds)

    dl_nested_file = kaggle.download_file(
        "logs/metrics.jsonl", tmp_path / "k_dl" / "restored.jsonl"
    )
    assert dl_nested_file.read_text(encoding="utf-8") == '{"step": 1}\n'

    with pytest.raises(FileNotFoundError):
        kaggle.download_file("does/not/exist.bin", tmp_path / "k_dl" / "missing.bin")

    # download_dir flattens checkpoints/step_00000010 directly into local_dir
    dl_dir = kaggle.download_dir("checkpoints/step_00000010", tmp_path / "k_dir")
    assert dl_dir == tmp_path / "k_dir"
    assert (dl_dir / "meta.json").read_text(encoding="utf-8") == '{"step": 10}'
    assert (dl_dir / "nested" / "weights.bin").read_bytes() == b"kaggle-weights"
    assert not (dl_dir / "checkpoints").exists()
    assert not (dl_dir / "shards").exists()

    with pytest.raises(FileNotFoundError):
        kaggle.download_dir("checkpoints/step_99999999", tmp_path / "k_dir_missing")

    with pytest.raises(ValueError):
        KaggleDatasetStorage(dataset_slug="invalid-slug", runner=_fake_runner)

    with pytest.raises(NotImplementedError):
        kaggle.delete_prefix("checkpoints/step_10")

    # GCSStorage with injected fake client
    fake_client = _FakeGCSClient()
    gcs = GCSStorage(
        bucket_name="lumen-bucket",
        prefix="exp1",
        client=fake_client,
        sleep_fn=lambda _: None,
    )
    assert not gcs.exists("checkpoints/step_1/a.bin")

    src_file = tmp_path / "a.bin"
    src_file.write_bytes(b"gcs-bytes")
    gcs.upload_file(src_file, "checkpoints/step_1/a.bin")
    assert gcs.exists("checkpoints/step_1/a.bin")

    gcs.upload_dir(src_dir, "checkpoints/step_10")
    gcs.upload_dir(src_dir, "checkpoints/step_100")

    listed = gcs.list_prefix("checkpoints")
    assert RemoteObject("checkpoints/step_1/a.bin", 9) in listed
    assert RemoteObject("checkpoints/step_10/data.bin", 7) in listed

    dl_gcs_file = gcs.download_file("checkpoints/step_1/a.bin", tmp_path / "g_dl" / "a.bin")
    assert dl_gcs_file.read_bytes() == b"gcs-bytes"

    dl_gcs_dir = gcs.download_dir("checkpoints/step_10", tmp_path / "g_dir")
    assert (dl_gcs_dir / "data.bin").read_bytes() == b"payload"

    # delete_prefix must not remove step_100 when deleting step_10
    gcs.delete_prefix("checkpoints/step_10")
    assert not gcs.exists("checkpoints/step_10/data.bin")
    assert gcs.exists("checkpoints/step_100/data.bin")


def test_build_storage_backend_factory(tmp_path: Path) -> None:
    local_backend = build_storage_backend(StorageConfig(backend="local", root=str(tmp_path)))
    assert isinstance(local_backend, LocalStorage)

    hf_backend = build_storage_backend(
        StorageConfig(backend="hf_hub", repo_id="org/lumen", repo_type="dataset")
    )
    assert isinstance(hf_backend, HFHubStorage)

    kaggle_backend = build_storage_backend(
        StorageConfig(backend="kaggle_dataset", dataset_slug="org/lumen-ds")
    )
    assert isinstance(kaggle_backend, KaggleDatasetStorage)

    # Invalid configs must fail fast with ValueError
    with pytest.raises(ValueError):
        build_storage_backend(StorageConfig(backend="local", root=""))
    with pytest.raises(ValueError):
        build_storage_backend(StorageConfig(backend="hf_hub", repo_id=""))
    with pytest.raises(ValueError):
        build_storage_backend(StorageConfig(backend="kaggle_dataset", dataset_slug=""))
    with pytest.raises(ValueError):
        build_storage_backend(StorageConfig(backend="gcs", bucket=""))
    with pytest.raises(ValueError):
        StorageConfig(backend="local", root=str(tmp_path), keep_last_checkpoints=-1)
