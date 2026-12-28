"""Config dataclass and factory function for constructing StorageBackend instances."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lumen.storage.base import StorageBackend
from lumen.storage.gcs import GCSStorage
from lumen.storage.hf_hub import HFHubStorage
from lumen.storage.kaggle_ds import KaggleDatasetStorage
from lumen.storage.local import LocalStorage

BackendKind = Literal["local", "hf_hub", "kaggle_dataset", "gcs"]
_VALID_BACKENDS: frozenset[str] = frozenset({"local", "hf_hub", "kaggle_dataset", "gcs"})


@dataclass(frozen=True)
class StorageConfig:
    """Declarative configuration selecting and parameterizing a StorageBackend."""

    backend: BackendKind = "local"
    root: str = ""
    repo_id: str = ""
    repo_type: str = "model"
    dataset_slug: str = ""
    bucket: str = ""
    prefix: str = ""
    keep_last_checkpoints: int = 2
    milestone_steps: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(
                f"storage.backend must be one of {sorted(_VALID_BACKENDS)}, got {self.backend!r}"
            )
        if self.keep_last_checkpoints < 0:
            raise ValueError(
                "storage.keep_last_checkpoints must be non-negative, "
                f"got {self.keep_last_checkpoints}"
            )
        if self.backend == "local" and not self.root.strip():
            raise ValueError("storage.root must be set when backend='local'")
        if self.backend == "hf_hub" and not self.repo_id.strip():
            raise ValueError("storage.repo_id must be set when backend='hf_hub'")
        if self.backend == "kaggle_dataset" and not self.dataset_slug.strip():
            raise ValueError("storage.dataset_slug must be set when backend='kaggle_dataset'")
        if self.backend == "gcs" and not self.bucket.strip():
            raise ValueError("storage.bucket must be set when backend='gcs'")


def build_storage_backend(cfg: StorageConfig) -> StorageBackend:
    """Construct the concrete StorageBackend specified by ``cfg``."""
    cfg.validate()
    if cfg.backend == "local":
        return LocalStorage(root=cfg.root)
    if cfg.backend == "hf_hub":
        return HFHubStorage(repo_id=cfg.repo_id, repo_type=cfg.repo_type)
    if cfg.backend == "kaggle_dataset":
        return KaggleDatasetStorage(dataset_slug=cfg.dataset_slug)
    if cfg.backend == "gcs":
        return GCSStorage(bucket_name=cfg.bucket, prefix=cfg.prefix)
    raise ValueError(f"Unsupported storage backend: {cfg.backend!r}")
