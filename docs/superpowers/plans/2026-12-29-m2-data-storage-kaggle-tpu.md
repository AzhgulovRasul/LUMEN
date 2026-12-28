# LUMEN Milestone 2 (Data, Storage, Checkpointing, SPMD & Kaggle TPU Runner) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build LUMEN's production-grade training infrastructure: M1 audit hardening (3D MoE Muon, strict μP, raw-pixel vision training, MTP doc-boundary masking, fast BPE), `StorageBackend` (Local/HF Hub/Kaggle Datasets/GCS with retry and checkpoint rotation), deterministic permissive-licensed Stage 1 & Stage 2 sharded data streaming, deterministic Orbax checkpointing, SPMD FSDP+EP sharding, TPU-optimized Pallas SplashAttention + MXU DeltaNet kernels, and the 11h15m Kaggle TPU v5e-8 auto-resuming runner.

**Architecture:** All storage I/O goes through a narrow `StorageBackend` protocol (`LocalStorage`, `HFHubStorage`, `KaggleDatasetStorage`, `GCSStorage`) with exponential backoff and safe checkpoint rotation so free-tier R&D (HF Hub + Kaggle Datasets) switches to GCS via config alone. Training state (`params`, `opt_state`, `router_biases`, `rng_key`, `DataCursor`, `step`, `config_hash`) checkpoints atomically via Orbax `Composite` handlers and resumes bitwise-deterministically across Kaggle ephemeral disk wipes, while SPMD `jax.sharding` (`("fsdp", "ep")`) and TPU kernels (`SplashAttention` + MXU log-depth Neumann `GatedDeltaNet` with `jax.remat`) scale cleanly from 1 CPU to TPU v5e-8 and TRC pods.

**Tech Stack:** Python 3.11+, `jax==0.10.2`, `flax==0.12.8` (NNX), `optax==0.2.9`, `orbax-checkpoint==0.12.13`, `huggingface-hub==2.8.0`, `google-cloud-storage`, `numpy`, `pyyaml`, `tokenizers==1.0.1`, `pytest`, `ruff`, `pyright`.

**Spec:** [2026-12-28-lumen-4b-multimodal-design.md](../specs/2026-12-28-lumen-4b-multimodal-design.md) and [PROJECT_STATE.md](../../PROJECT_STATE.md)

## Global Constraints

- **100% from-scratch weights:** No pretrained LLM or vision checkpoints anywhere; all weights initialize randomly.
- **Strictly permissive licenses (ADR-006):** Every dataset/shard manifest MUST declare a permissive license in `{"apache-2.0", "mit", "cc-by-4.0", "cc-by-3.0", "odc-by", "cc0-1.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense"}`; non-commercial or anti-distillation sources are rejected at manifest validation.
- **Zero paid cloud storage in R&D (ADR-006):** Free-tier `HFHubStorage` + `KaggleDatasetStorage` with bounded local ephemeral cache, rate-limit retry, and checkpoint rotation; `GCSStorage` ready as a 1-config switch for Google TRC.
- **Kaggle TPU v5e-8 constraints:** 8 chips (16 GB/chip HBM), 12h hard session kill -> **11h15m (`40_500s`) soft-timeout** with final synchronous checkpoint + remote push; ephemeral local disk -> auto-resume from remote `StorageBackend`.
- **Deterministic resumption:** Resuming from any checkpoint MUST restore `params`, `opt_state` (including `MuonState.step`/`momentum`), `router_biases`, `rng_key`, `step`, `tokens_seen`, and exact `DataCursor` with `max |Δloss| < 1e-5`.
- **TPU-first + portable parity:** Pallas SplashAttention and MXU chunked DeltaNet MUST achieve `max |Δout| < 1e-3` against M1 portable JAX references (forward and finite backward gradients); no Triton/CUDA backend in v1.
- **Environment & Quality Gates:** Run all commands offline inside sandbox via `uv run --no-sync ...` (Windows PowerShell 5.1; `;` not `&&`). Zero `ruff` errors, zero `pyright` errors, zero `# noqa` / `# type: ignore` / skipped tests, zero new heavy dependencies (reuse already-installed `orbax-checkpoint`, `huggingface-hub`, `google-cloud-storage`, `numpy`, stdlib).
- **Non-Goals for M2:** Full Rung 0 ablation runs (M4), HF PyTorch / SafeTensors export (M3), Stage 3 distillation & Stage 4 SFT/RLVR (M5), custom vLLM/SGLang runners (M6).

## Review Focus

1. **Cross-document MTP leakage & 1–2 token packed documents:** Packed sequences with 1–2 token documents or masked padding tails must never mix `next_token_embeds` across `doc_ids` boundaries and must return finite `0.0` MTP loss when all `t+2` targets are masked out -> pinned in **Task 1** (`test_mtp_doc_boundary_isolation_and_short_docs`).
2. **Path traversal, transient rate-limit bursts, and unsafe rotation:** `StorageBackend` must reject `..` / absolute paths, retry HTTP 429/5xx with bounded exponential backoff, fail fast on 401/403/404, and never prune older checkpoints when a new upload fails -> pinned in **Task 2** (`test_storage_security_retry_and_safe_rotation`).
3. **Non-permissive license smuggling & shard/epoch boundary cursor resumption:** Manifests with even one non-permissive or unlabeled shard must fail validation; resuming `DataCursor` exactly at a shard wrap-around or epoch transition must produce bitwise-identical next batches without duplicating or skipping tokens -> pinned in **Task 3** (`test_manifest_rejects_non_permissive_and_cursor_shard_boundary`).
4. **Config drift & cold ephemeral-disk restore in Orbax:** Resuming a checkpoint whose `config_hash` does not match the active `LumenConfig` must raise `ValueError`; wiping the local directory and cold-restoring from `StorageBackend` must preserve exact `rng_key`, `MuonState.step`, `router_biases`, `opt_state`, and `DataCursor` -> pinned in **Task 4** (`test_checkpoint_config_mismatch_and_cold_remote_restore`).
5. **Non-multiple-of-128 sequence lengths in SplashAttention & extreme DeltaNet gates:** `gqa_attention_splash` on `T = 70` (not divisible by 128) with packed `doc_ids` starting at `0` must match portable GQA within `< 1e-3` with zero padding leakage; `deltanet_chunked_tpu` must stay finite within `< 1e-3` when `alpha` approaches `0` or `1` and `doc_ids` resets mid-chunk -> pinned in **Task 6** (`test_splash_non_multiple_128_and_deltanet_extreme_gates`).

---

### Task 1: M1 Audit Hardening (3D MoE Muon, Strict μP, Raw-Pixel Vision Step, MTP Doc Boundaries, Heap BPE)

**Files:**
- Modify: `src/lumen/train/optimizer.py`
- Modify: `src/lumen/model/vision.py`
- Modify: `src/lumen/model/lumen.py`
- Modify: `src/lumen/train/step.py`
- Modify: `src/lumen/tokenizer/bpe.py`
- Modify: `tests/test_train_step.py`
- Modify: `tests/test_lumen_model.py`
- Modify: `tests/test_rope_and_vision.py`
- Modify: `tests/test_tokenizer.py`

**Interfaces:**
- Consumes: Existing M1 `LumenConfig`, `LumenModel`, `NativeVisionStem`, `newton_schulz_5`, `build_wsd_schedule`, `LumenTokenizer`.
- Produces:
  - `partition_muon_adamw(params: nnx.State) -> Any` returning labels in `{"muon", "adamw_decay", "adamw_no_decay"}`:
    - `"muon"`: 2D hidden Linear kernels and 3D routed MoE expert weights `(E, d_in, d_out)` whose path does NOT contain `embed`, `lm_head`, `router`, `norm`, `conv`, `vision`.
    - `"adamw_decay"`: non-Muon multi-dimensional weights (`ndim >= 2`) excluding `embed` and `norm` (e.g., `router`, `conv`, `vision` 2D/4D weights, untied `lm_head`).
    - `"adamw_no_decay"`: `embed` weights and all 1D/0D parameters (`ndim <= 1`, e.g., `RMSNorm` scales).
  - `scale_by_muon(...)`: supports both 2D `(d_in, d_out)` and 3D `(E, d_in, d_out)` leaves via `jax.vmap(newton_schulz_5)` over axis `0`, with Flax aspect scaling `sqrt(max(1.0, g.shape[-1] / g.shape[-2]))`.
  - `build_optimizer(cfg: LumenConfig, params: nnx.State) -> optax.GradientTransformation`: applies `width_scale = cfg.optimizer.base_d_model / cfg.d_model` to `"muon"` and `"adamw_decay"`, keeps `"adamw_no_decay"` at unscaled `adamw_lr` with `weight_decay=0.0`.
  - `NativeVisionStem.encode_batch(self, pixels: jax.Array) -> jax.Array`: encodes `(N_img, H, W, C)` -> `(N_img, gh * gw, d_model)` via `jax.vmap(self.__call__)`; `__init__` asserts `cfg.vision.patch_size == 16`.
  - `LumenModel.__init__`: asserts `cfg.mtp.num_steps in (1, 2)`.
  - `LumenModel.__call__(self, input_ids, pos_ids, is_vision, router_biases=None, vision_embeds=None, doc_ids=None, images=None, vision_slot_indices=None) -> LumenOutput`: when `images` `(B, M, H, W, C)` and `vision_slot_indices` `(B, T)` are given, encodes `images` via `jax.vmap(self.vision_stem.encode_batch)(images)`, flattens `(B, M * gh * gw, d_model)`, gathers at `vision_slot_indices`, and selects with `is_vision`. Zeros `next_token_embeds` across `doc_ids[:, 1:] != doc_ids[:, :-1]`.
  - `compute_lumen_loss(output, targets, loss_mask, cfg, doc_ids=None)`: masks out `t->t+1` CE across `doc_ids[:, 1:] != doc_ids[:, :-1]` and masks out `t->t+2` MTP CE whenever `doc_ids[:, 1:-1] != doc_ids[:, :-2]` OR `doc_ids[:, 2:] != doc_ids[:, :-2]`.
  - `make_train_step(model_def, cfg, tx)` step function accepts optional `images: jax.Array | None = None` and `vision_slot_indices: jax.Array | None = None`, passing `doc_ids`, `images`, and `vision_slot_indices` through `loss_fn`.
  - `_train_byte_level_bpe` uses a lazy `heapq` max-heap keyed by `(-count, pair)` producing identical deterministic output to M1.

- [ ] **Step 1: Write failing tests**
  - In `tests/test_train_step.py`:
    - Update `test_partition_muon_adamw_tied_and_untied` for the 3-way partition (`"muon"`, `"adamw_decay"`, `"adamw_no_decay"`), asserting 3D routed MoE `w_gate`/`w_up`/`w_down` map to `"muon"`, `embed` and `norm` map to `"adamw_no_decay"`, and `router`/`vision`/`lm_head` map to `"adamw_decay"`.
    - Add `test_muon_3d_moe_vmap_and_strict_mup_no_wd_on_norms`: verify `scale_by_muon` on `(E, 16, 32)` matches per-expert `newton_schulz_5` with aspect scale `sqrt(32/16)`, and verify `build_optimizer` applies zero weight decay to `RMSNorm` & `embed` (with zero gradient, `embed`/`norm` remain unchanged even when `weight_decay=0.1` and `d_model != base_d_model`).
    - Add `test_train_step_raw_images_updates_vision_stem`: pass raw `images` `(2, 1, 32, 32, 3)` + `vision_slot_indices` into `step_fn` and assert `vision_stem` (`conv1`, `conv2`, `merger`, `norm`), `shared_vision`, and `router_vision` all receive non-zero updates while loss drops.
  - In `tests/test_lumen_model.py`:
    - Add `test_mtp_doc_boundary_isolation_and_short_docs` (Review Focus #1): construct packed sequence with 1-token and 2-token documents + normal docs; verify mutating doc B's first token does NOT change doc A's MTP logits, and verify a batch of all 1-token documents produces finite `0.0` `mtp_loss` and `ce_loss`.
    - Add test asserting `LumenModel` raises `ValueError` for `mtp.num_steps=3`.
  - In `tests/test_rope_and_vision.py`:
    - Add test for `NativeVisionStem.encode_batch` matching stacked single-image `__call__`, and asserting `patch_size != 16` raises `ValueError`.
  - In `tests/test_tokenizer.py`:
    - Add `test_heap_bpe_deterministic_and_preserves_merges`: verify identical vocab/merges across repeated runs and round-trip encoding on code+markup corpus.

- [ ] **Step 2: Run tests to verify failure**
  Run: `uv run --no-sync pytest tests/test_train_step.py tests/test_lumen_model.py tests/test_rope_and_vision.py tests/test_tokenizer.py -v`
  Expected: FAIL on the new assertions/parameters.

- [ ] **Step 3: Implement Task 1 changes across `optimizer.py`, `vision.py`, `lumen.py`, `step.py`, and `bpe.py`**
  - In `optimizer.py`: in `_compute_step`, branch on `direction.ndim == 3` using `jax.vmap(lambda x: newton_schulz_5(x, eps=eps))(direction)` and `rows, cols = g.shape[-2], g.shape[-1]`. Partition into `"muon"`, `"adamw_decay"`, `"adamw_no_decay"`.
  - In `vision.py`: validate `cfg.vision.patch_size == 16` in `__init__`; add `encode_batch(self, pixels: jax.Array) -> jax.Array` validating `pixels.ndim == 4` and calling `jax.vmap(self.__call__)(pixels)`.
  - In `lumen.py`: validate `cfg.mtp.num_steps in (1, 2)`. Reject passing both `images` and `vision_embeds` simultaneously (`ValueError`). Compute `same_next_doc = (doc_ids[:, 1:] == doc_ids[:, :-1])` to zero cross-doc `next_token_embeds` and mask `ce_loss` / `mtp_loss` in `compute_lumen_loss`.
  - In `step.py`: add `images=None, vision_slot_indices=None` kwargs to `step_fn`, pass through `model(...)` and `doc_ids=doc_ids` to `compute_lumen_loss(...)`.
  - In `bpe.py`: maintain a lazy `heapq` heap `(-count, pair)` in `_train_byte_level_bpe`; pop stale entries where `-neg_count != pair_counts.get(pair, 0)` before merging.

- [ ] **Step 4: Run full verification**
  Run: `uv run --no-sync pytest -v; uv run --no-sync ruff check src tests; uv run --no-sync pyright src tests`
  Expected: All tests PASS, 0 ruff errors, 0 pyright errors.

- [ ] **Step 5: Commit**
  ```powershell
  git add src/lumen/train/optimizer.py src/lumen/model/vision.py src/lumen/model/lumen.py src/lumen/train/step.py src/lumen/tokenizer/bpe.py tests/test_train_step.py tests/test_lumen_model.py tests/test_rope_and_vision.py tests/test_tokenizer.py
  git commit -m "feat(m2): harden M1 optimizer (3D MoE Muon, strict muP), MTP doc masks, raw vision step, and heap BPE"
  ```

---

### Task 2: `StorageBackend` Abstraction (`Local`, `HFHub`, `KaggleDataset`, `GCS`) with Retry & Checkpoint Rotation

**Files:**
- Modify: `pyproject.toml` (explicitly list already-installed `orbax-checkpoint` and `huggingface-hub` in `dependencies`)
- Create: `src/lumen/storage/__init__.py`
- Create: `src/lumen/storage/base.py`
- Create: `src/lumen/storage/local.py`
- Create: `src/lumen/storage/hf_hub.py`
- Create: `src/lumen/storage/kaggle_ds.py`
- Create: `src/lumen/storage/gcs.py`
- Create: `src/lumen/storage/factory.py`
- Test: `tests/test_storage.py`

**Interfaces:**
- Consumes: Standard library, `huggingface_hub.HfApi`, `google.cloud.storage` (lazy/injectable), `pyyaml`.
- Produces:
  - `RemoteObject(path: str, size_bytes: int)` (frozen dataclass)
  - `RetryPolicy(max_retries: int = 5, base_delay_s: float = 1.0, max_delay_s: float = 60.0, backoff_factor: float = 2.0)` + `is_retryable_error(exc: BaseException) -> bool` + `retry_with_backoff(fn, policy, sleep_fn=time.sleep)`
  - `normalize_remote_path(remote_path: str) -> str`: rejects empty segments with `..`, leading `/` or `\`, or Windows drive prefixes (`ValueError`).
  - `StorageBackend(Protocol)`:
    - `exists(self, remote_path: str) -> bool`
    - `list_prefix(self, prefix: str) -> list[RemoteObject]`
    - `download_file(self, remote_path: str, local_path: Path) -> Path`
    - `download_dir(self, remote_prefix: str, local_dir: Path) -> Path`
    - `upload_file(self, local_path: Path, remote_path: str) -> None`
    - `upload_dir(self, local_dir: Path, remote_prefix: str) -> None`
    - `delete_prefix(self, remote_prefix: str) -> None`
  - `prune_checkpoint_steps(steps: Iterable[int], keep_last: int = 2, keep_milestones: Collection[int] = ()) -> list[int]`: returns sorted step IDs to delete while always keeping the `keep_last` largest steps and all `keep_milestones`.
  - Concrete adapters: `LocalStorage(root: Path)`, `HFHubStorage(repo_id, repo_type="model", token=None, retry_policy=..., api=None, sleep_fn=...)`, `KaggleDatasetStorage(dataset_slug, retry_policy=..., runner=None, sleep_fn=...)`, `GCSStorage(bucket_name, prefix="", retry_policy=..., client=None, sleep_fn=...)`.
  - `StorageConfig(backend: Literal["local", "hf_hub", "kaggle_dataset", "gcs"] = "local", root: str = "", repo_id: str = "", repo_type: str = "model", dataset_slug: str = "", bucket: str = "", prefix: str = "", keep_last_checkpoints: int = 2, milestone_steps: tuple[int, ...] = ())`
  - `build_storage_backend(cfg: StorageConfig) -> StorageBackend`

- [ ] **Step 1: Write failing tests in `tests/test_storage.py`**
  - `test_local_storage_file_and_dir_roundtrip`: upload/download single file and nested directory, verify `exists`, `list_prefix`, `delete_prefix`.
  - `test_storage_security_retry_and_safe_rotation` (Review Focus #2):
    - Verify `normalize_remote_path` rejects `../secret`, `/etc/passwd`, `a/../b`, `C:\foo`.
    - Inject fake `HfApi` raising a transient 429 error twice then succeeding -> assert `HFHubStorage.upload_dir` retries with mocked `sleep_fn` delays and succeeds on attempt 3.
    - Inject fake `HfApi` raising HTTP 401/403 -> assert fail-fast (1 call, 0 sleeps).
    - Verify `prune_checkpoint_steps([100, 200, 300, 400, 500], keep_last=2, keep_milestones={100}) == [200, 300]`.
  - `test_kaggle_dataset_and_gcs_storage_with_mock_clients`: verify `KaggleDatasetStorage` CLI/runner invocations and `GCSStorage` blob upload/download/list/delete using lightweight fake clients (zero network).
  - `test_build_storage_backend_factory`: verify `StorageConfig` dispatches cleanly to each backend and rejects invalid configs.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_storage.py -v`
  Expected: FAIL with `ModuleNotFoundError: No module named 'lumen.storage'`.

- [ ] **Step 3: Implement `src/lumen/storage/` and update `pyproject.toml`**
  - Add `"orbax-checkpoint"` and `"huggingface-hub"` to `pyproject.toml` `dependencies`.
  - Implement `base.py`, `local.py`, `hf_hub.py`, `kaggle_ds.py`, `gcs.py`, `factory.py`, `__init__.py`.
  - Keep `HFHubStorage` using `HfApi.upload_file`, `HfApi.upload_folder`, `HfApi.list_repo_tree`, `HfApi.delete_folder`, `HfApi.hf_hub_download`, `HfApi.snapshot_download` wrapped with `retry_with_backoff`.
  - `is_retryable_error` checks status codes `429, 500, 502, 503, 504` (e.g. `response.status_code`), `TimeoutError`, `ConnectionError`, `OSError` transient network errors; never retries `400, 401, 403, 404` or `ValueError`.

- [ ] **Step 4: Run verification**
  Run: `uv run --no-sync pytest tests/test_storage.py -v; uv run --no-sync ruff check src tests; uv run --no-sync pyright src tests`
  Expected: PASS, 0 ruff errors, 0 pyright errors.

- [ ] **Step 5: Commit**
  ```powershell
  git add pyproject.toml src/lumen/storage tests/test_storage.py
  git commit -m "feat(m2): add StorageBackend abstraction (Local, HF Hub, Kaggle, GCS) with retry and rotation"
  ```

---

### Task 3: Permissive Dataset Manifest & Deterministic Resumable Sharded Data Streaming (Stage 1 & Stage 2)

**Files:**
- Create: `src/lumen/data/__init__.py`
- Create: `src/lumen/data/manifest.py`
- Create: `src/lumen/data/shards.py`
- Create: `src/lumen/data/loader.py`
- Test: `tests/test_data_pipeline.py`

**Interfaces:**
- Consumes: `StorageBackend` (Task 2), `preprocess_image` (`lumen.model.vision`), `SPECIAL_TOKENS` (`lumen.tokenizer.bpe`).
- Produces:
  - `ALLOWED_LICENSES: frozenset[str]` (strict permissive set from Global Constraints).
  - `ShardSpec(name: str, path: str, license: str, num_tokens: int, num_docs: int, num_bytes: int, sha256: str = "", idx_path: str = "", modality: Literal["text", "multimodal"] = "text")`
  - `DatasetManifest(dataset_name: str, stage: int, vocab_size: int, shards: tuple[ShardSpec, ...])` + `validate_manifest(manifest: DatasetManifest) -> None` + `load_manifest(path: Path) -> DatasetManifest` + `save_manifest(manifest: DatasetManifest, path: Path) -> None`.
  - Stage 1 shard writers/readers:
    - `write_text_shard(docs: Sequence[Sequence[int]], out_dir: Path, shard_name: str, license_id: str, doc_utf8_bytes: Sequence[int] | None = None) -> ShardSpec`: writes `<shard_name>.bin` (`uint32` LE) and `<shard_name>.idx` (`uint64` LE cumulative doc offsets `[0, len0, len0+len1, ...]`) + SHA-256.
    - `TextShardReader(bin_path: Path, idx_path: Path)`: `num_docs`, `read_doc(doc_idx: int) -> np.ndarray`.
  - Stage 2 multimodal shard writers/readers:
    - `MultimodalExample(token_ids: np.ndarray, images: list[np.ndarray], loss_mask: np.ndarray | None = None, num_utf8_bytes: int = 0)`
    - `write_multimodal_shard(examples: Sequence[MultimodalExample], out_dir: Path, shard_name: str, license_id: str) -> ShardSpec`: writes `.npz` shard storing token sequences, image RGB arrays (`uint8 (H, W, 3)`), offsets, and masks + SHA-256.
    - `MultimodalShardReader(npz_path: Path)`: `num_docs`, `read_example(idx: int) -> MultimodalExample`.
  - `DataCursor(shard_idx: int = 0, doc_idx: int = 0, token_offset: int = 0, epoch: int = 0, samples_emitted: int = 0)` with `to_dict() -> dict[str, int]` and `from_dict(d: Mapping[str, Any]) -> DataCursor`.
  - `PackedBatch(input_ids: np.ndarray, pos_ids: np.ndarray, is_vision: np.ndarray, targets: np.ndarray, loss_mask: np.ndarray, doc_ids: np.ndarray, images: np.ndarray | None = None, vision_slot_indices: np.ndarray | None = None, num_utf8_bytes: int = 0)`.
  - `DeterministicTextLoader(manifest: DatasetManifest, storage: StorageBackend, cache_dir: Path, batch_size: int, seq_len: int, max_cached_shards: int = 2, cursor: DataCursor | None = None)`: `next_batch() -> PackedBatch`, `get_cursor() -> DataCursor`, `set_cursor(cursor: DataCursor) -> None`.
  - `DeterministicMultimodalLoader(manifest: DatasetManifest, storage: StorageBackend, cache_dir: Path, batch_size: int, seq_len: int, img_placeholder_id: int, img_row_break_id: int, vision_cfg: VisionConfig, max_images_per_seq: int = 2, canvas_hw: tuple[int, int] = (256, 256), max_cached_shards: int = 2, cursor: DataCursor | None = None)`: produces static-shape `PackedBatch` with `images` `(B, max_images_per_seq, H, W, 3)`, 2D `(row, col)` `pos_ids` for visual tokens, 1D `(t, t)` for text tokens, `is_vision` mask, and `vision_slot_indices` `(B, T)`.

- [ ] **Step 1: Write failing tests in `tests/test_data_pipeline.py`**
  - `test_manifest_rejects_non_permissive_and_cursor_shard_boundary` (Review Focus #3):
    - Assert `validate_manifest` accepts `apache-2.0`, `mit`, `cc-by-4.0`, `odc-by` (case-insensitive normalization) and raises `ValueError` for `cc-by-nc-4.0`, `gpl-3.0`, `llama-community`, empty license, or mismatched SHA-256.
    - Write 3 small Stage 1 shards into `LocalStorage`, iterate batches across shard boundaries and into epoch 1; snapshot `cursor` right before a shard wrap-around and mid-document; instantiate a brand-new `DeterministicTextLoader(..., cursor=saved_cursor)` and assert the next 5 `PackedBatch` outputs are bitwise-identical (`input_ids`, `pos_ids`, `doc_ids`, `loss_mask`).
  - `test_text_loader_packing_doc_ids_pos_ids_and_cache_lru`: verify `pos_ids` resets to `0` at every `doc_ids` transition, `is_vision` is all `False`, and `cache_dir` never exceeds `max_cached_shards` files on disk.
  - `test_multimodal_loader_2d_mrope_and_vision_slots`: write Stage 2 `.npz` shard with RGB images of differing aspect ratios, load a `PackedBatch`, verify `images` shape `(B, M, H, W, 3)` normalized in `[-1, 1]`, `is_vision` aligns with `vision_slot_indices`, 2D `pos_ids` matches `(row, col)` grid coordinates, `<|img_row_break|>` tokens are non-vision, and `PackedBatch` feeds directly into `LumenModel.__call__` with finite logits.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_data_pipeline.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `manifest.py`, `shards.py`, `loader.py`, `__init__.py`**
  - Enforce SHA-256 verification on shard download when `ShardSpec.sha256` is non-empty.
  - Implement bounded LRU local cache (`OrderedDict` of cached shard paths; unlink evicted shard files cleanly when `len(cache) > max_cached_shards`).
  - In `DeterministicTextLoader`, emit packed `(B, seq_len)` sequences where `targets` equals `input_ids` (matching M1's `compute_lumen_loss` convention that shifts `logits[:, :-1]` vs `targets[:, 1:]`), incrementing `doc_ids` per document and resetting `pos_ids` per document.
  - In `DeterministicMultimodalLoader`, preprocess each image with `preprocess_image`, pad onto `(canvas_h, canvas_w, 3)` (asserting both are multiples of `patch_size * merge_size`), insert visual placeholder tokens + `<|img_row_break|>` per row, set `is_vision=True` and `loss_mask=0.0` on visual patch positions, and populate `vision_slot_indices` indexing into the `(M * grid_h * grid_w)` flattened canvas grid.

- [ ] **Step 4: Run verification**
  Run: `uv run --no-sync pytest tests/test_data_pipeline.py -v; uv run --no-sync ruff check src tests; uv run --no-sync pyright src tests`
  Expected: PASS, 0 ruff errors, 0 pyright errors.

- [ ] **Step 5: Commit**
  ```powershell
  git add src/lumen/data tests/test_data_pipeline.py
  git commit -m "feat(m2): add permissive dataset manifests and deterministic resumable Stage 1/2 shard loaders"
  ```

---

### Task 4: Deterministic Orbax Checkpointing & Async Storage Sync

**Files:**
- Create: `src/lumen/train/checkpoint.py`
- Test: `tests/test_checkpoint.py`

**Interfaces:**
- Consumes: `LumenConfig`, `StorageBackend`, `prune_checkpoint_steps`, `DataCursor`, `orbax.checkpoint as ocp`.
- Produces:
  - `compute_config_hash(cfg: LumenConfig) -> str`: deterministic SHA-256 hex digest over canonical JSON of `dataclasses.asdict(cfg)`.
  - `CheckpointConfig(local_dir: Path, remote_prefix: str = "checkpoints", keep_last: int = 2, milestone_steps: tuple[int, ...] = (), async_remote_upload: bool = True)`
  - `CheckpointPayload(params: nnx.State, opt_state: optax.OptState, router_biases: jax.Array | None, rng_key: jax.Array, step: int, tokens_seen: int, stage: int, cursor: DataCursor, metrics: dict[str, float])`
  - `LumenCheckpointer(cfg: LumenConfig, ckpt_cfg: CheckpointConfig, storage: StorageBackend | None = None)`:
    - `save(self, payload: CheckpointPayload, *, blocking_remote: bool = False) -> Path`
    - `latest_step(self, *, check_remote: bool = True) -> int | None`
    - `restore(self, template_params: nnx.State, template_opt_state: optax.OptState, template_router_biases: jax.Array | None, step: int | None = None) -> CheckpointPayload`
    - `flush_remote(self) -> None` (waits for background remote upload thread and re-raises any upload failure)
    - `close(self) -> None`

- [ ] **Step 1: Write failing tests in `tests/test_checkpoint.py`**
  - `test_orbax_checkpoint_roundtrip_and_loss_resume_parity`:
    - Run 6 steps of `make_train_step` on a tiny `LumenModel` + `DeterministicTextLoader`, saving a checkpoint at step 3 via `LumenCheckpointer` (with `LocalStorage` remote).
    - Restore into a brand-new model/optimizer/loader at step 3, run steps 3..6, and assert `abs(loss_resumed - loss_continuous) < 1e-5`, exact `router_biases`, exact `rng_key` (`jax.random.key_data`), exact `step`, `tokens_seen`, and `DataCursor`.
  - `test_checkpoint_config_mismatch_and_cold_remote_restore` (Review Focus #4):
    - Save checkpoint with `d_model=64`, attempt restore with `d_model=128` -> raises `ValueError` mentioning `config_hash`.
    - Delete `local_dir` completely (simulating Kaggle ephemeral disk wipe), call `latest_step(check_remote=True)` and `restore(...)` -> downloads from `StorageBackend` and restores exact payload.
  - `test_checkpoint_rotation_keeps_milestones_and_survives_upload_failure`:
    - Save steps `10, 20, 30, 40` with `keep_last=2, milestone_steps=(10,)` -> assert remote storage retains `{10, 30, 40}` and pruned `{20}`.
    - If remote upload raises an error, assert `flush_remote()` surfaces the exception and does NOT prune previously uploaded checkpoints.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_checkpoint.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/lumen/train/checkpoint.py`**
  - Use `ocp.CheckpointManager` with `enable_async_checkpointing=False` locally (ensuring Windows/TPU atomic completion before remote upload) and `ocp.args.Composite`:
    - `params`: `ocp.args.StandardSave(params)` / `StandardRestore(template_params)`
    - `opt_state`: `ocp.args.StandardSave(opt_state)` / `StandardRestore(template_opt_state)`
    - `router_biases`: `ocp.args.StandardSave(biases_or_empty)` / `StandardRestore(...)` (store a sentinel `jnp.zeros((0,), jnp.float32)` when `router_biases is None`, tracked by `has_router_biases: bool` in JSON metadata).
    - `rng_key_data`: `ocp.args.StandardSave(jax.random.key_data(rng_key))` restored via `jax.random.wrap_key_data(data)`.
    - `metadata`: `ocp.args.JsonSave({...})` with `step`, `tokens_seen`, `stage`, `cursor`, `config_hash`, `has_router_biases`, `metrics`.
  - Upload step folder `<remote_prefix>/step_<step:08d>` via single-worker `ThreadPoolExecutor(max_workers=1)` when `async_remote_upload=True` and `not blocking_remote`; prune old remote steps ONLY after upload succeeds.

- [ ] **Step 4: Run verification**
  Run: `uv run --no-sync pytest tests/test_checkpoint.py -v; uv run --no-sync ruff check src tests; uv run --no-sync pyright src tests`
  Expected: PASS, 0 ruff errors, 0 pyright errors.

- [ ] **Step 5: Commit**
  ```powershell
  git add src/lumen/train/checkpoint.py tests/test_checkpoint.py
  git commit -m "feat(m2): add deterministic Orbax checkpointing with async StorageBackend sync and rotation"
  ```

---

### Task 5: SPMD `jax.sharding` Mesh & Sharded Train Step (FSDP + Expert Parallelism)

**Files:**
- Create: `src/lumen/train/sharding.py`
- Test: `tests/test_sharding.py`

**Interfaces:**
- Consumes: `LumenConfig`, `make_train_step`, `TrainStepMetrics`.
- Produces:
  - `MeshConfig(fsdp: int = 1, ep: int = 1)` (validated: positive ints).
  - `create_device_mesh(mesh_cfg: MeshConfig, devices: Sequence[jax.Device] | None = None) -> jax.sharding.Mesh`: creates 2D mesh with axes `("fsdp", "ep")`; validates `fsdp * ep == len(devices)` (or auto-infers `(len(devices), 1)` if `fsdp == 0`).
  - `get_param_sharding(params: nnx.State, mesh: jax.sharding.Mesh) -> Any`: returns PyTree of `NamedSharding`:
    - 3D routed MoE expert weights `(E, d_in, d_out)` where path contains `w_gate`/`w_up`/`w_down`: shard axis `0` on `"ep"` (if `E % ep == 0`), and shard largest divisible remaining axis on `"fsdp"`.
    - 2D weights (`ndim == 2`): shard largest divisible axis on `"fsdp"` (or replicated if neither axis is divisible).
    - 1D/0D/small weights (norms, convs not divisible): `PartitionSpec()` (replicated).
  - `get_opt_state_sharding(opt_state: optax.OptState, param_sharding: Any, mesh: jax.sharding.Mesh) -> Any`: mirrors `param_sharding` for array leaves matching parameter shapes and replicates scalar step counters.
  - `get_batch_sharding(mesh: jax.sharding.Mesh, batch_size: int) -> jax.sharding.NamedSharding`: `PartitionSpec("fsdp")` when `batch_size % mesh.shape["fsdp"] == 0`, else `PartitionSpec()`.
  - `shard_pytree(tree: Any, sharding_tree: Any) -> Any`: places arrays via `jax.device_put`.
  - `make_sharded_train_step(model_def, cfg, tx, mesh, param_sharding, opt_state_sharding, router_bias_sharding, batch_sharding, *, donate: bool = True)`: returns `jax.jit`-compiled train step with explicit `in_shardings` / `out_shardings` and optional `donate_argnums=(0, 1, 2)` for TPU HBM efficiency.

- [ ] **Step 1: Write failing tests in `tests/test_sharding.py`**
  - `test_mesh_and_param_sharding_rules_abstract_8_devices`: build `AbstractMesh` or 8-device layout logic check verifying 3D routed MoE weights shard along `("ep", "fsdp")` when `fsdp=4, ep=2`, 2D hidden weights shard along `"fsdp"`, and 1D norms replicate (`PartitionSpec()`).
  - `test_sharded_train_step_single_device_matches_unsharded`: verify `make_sharded_train_step` on 1 CPU matches `make_train_step` to `< 1e-6` across 3 steps.
  - `test_sharded_train_step_4_cpu_devices_fsdp_ep_parity`: spawn a short `uv run --no-sync python -c ...` subprocess with `XLA_FLAGS=--xla_force_host_platform_device_count=4` running `MeshConfig(fsdp=2, ep=2)` on tiny `LumenModel` and asserting `< 1e-5` loss/param parity vs single-device execution!

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_sharding.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/lumen/train/sharding.py`**
  - Implement `MeshConfig`, `create_device_mesh`, `get_param_sharding`, `get_opt_state_sharding`, `get_batch_sharding`, `shard_pytree`, and `make_sharded_train_step`.
  - Ensure `make_sharded_train_step` gracefully handles `vision_embeds=None`, `doc_ids=None`, `images=None`, `vision_slot_indices=None` (either fixed signature or `static_argnums` / optional sharding entries matching passed args so `in_shardings` matches the exact argument structure).

- [ ] **Step 4: Run verification**
  Run: `uv run --no-sync pytest tests/test_sharding.py -v; uv run --no-sync ruff check src tests; uv run --no-sync pyright src tests`
  Expected: PASS, 0 ruff errors, 0 pyright errors.

- [ ] **Step 5: Commit**
  ```powershell
  git add src/lumen/train/sharding.py tests/test_sharding.py
  git commit -m "feat(m2): add SPMD jax.sharding FSDP+EP mesh and donated sharded train step"
  ```

---

### Task 6: TPU Pallas SplashAttention & MXU-Optimized Chunked DeltaNet Kernels

**Files:**
- Create: `src/lumen/model/kernels.py`
- Modify: `src/lumen/config.py` (add `attention_backend: Literal["auto", "portable", "pallas"] = "auto"` to `AttentionConfig`, `kernel_backend: Literal["auto", "portable", "pallas"] = "auto"` to `DeltaNetConfig`)
- Modify: `src/lumen/model/gqa.py`
- Modify: `src/lumen/model/deltanet.py`
- Test: `tests/test_pallas_kernels.py`

**Interfaces:**
- Consumes: `jax.experimental.pallas.ops.tpu.splash_attention`, M1 `GQAAttention` & `gated_deltanet_chunked`.
- Produces:
  - `KernelBackend = Literal["auto", "portable", "pallas"]`
  - `resolve_attention_backend(backend: KernelBackend, seq_len: int) -> Literal["portable", "pallas"]`: `"auto"` -> `"pallas"` iff `jax.default_backend() == "tpu"` and `seq_len >= 128`, else `"portable"`.
  - `gqa_attention_portable(q, k, v, doc_ids=None) -> jax.Array`: M1 reference `(B, T, H, D)` -> `(B, T, H, D)`.
  - `gqa_attention_splash(q, k, v, doc_ids=None, *, block_size: int = 128, interpret: bool | None = None) -> jax.Array`:
    - Scales `q` by `1.0 / math.sqrt(head_dim)` before SplashAttention (CRITICAL: SplashAttention does NOT apply `1/sqrt(d)` internally!).
    - Pads `T` to `t_pad = ((t + block_size - 1) // block_size) * block_size` (`block_size` multiple of 128) with monotonic `seg_id >= 1` for real tokens and `0` for padded tail so `SegmentIds` never collides with `doc_ids == 0`.
    - Uses `sa.make_splash_mha_single_device(MultiHeadMask([CausalMask((t_pad, t_pad)) ...]), block_sizes=BlockSizes(...), interpret=...)` vmapped across batch `B`, then slices `[:, :t, :, :]`.
  - `deltanet_chunked_tpu(q, k, v, alpha, beta, chunk_size: int = 64, doc_ids: jax.Array | None = None) -> jax.Array`:
    - Replaces VPU `triangular_solve` with exact MXU-bound log-depth Neumann block inversion: for strictly lower-triangular `A = -lower` of size `C x C`, `(I - A)^{-1} = prod_{m=0}^{ceil(log2(C))-1} (I + A^{2^m})` (only 6 MXU matmuls for `C=64`, 7 for `C=128`), then computes `W, U0 = inv @ [rhs_w, rhs_u]`.
    - Wraps inter-chunk `chunk_step` in `jax.checkpoint` (`jax.remat`) to keep HBM activation memory bounded on 16 GB/chip TPU v5e-8.
  - `deltanet_chunked_dispatch(q, k, v, alpha, beta, chunk_size=64, doc_ids=None, backend="auto") -> jax.Array`: routes `"pallas"` (or `"auto"` on TPU) to `deltanet_chunked_tpu`, else M1 `gated_deltanet_chunked`.

- [ ] **Step 1: Write failing tests in `tests/test_pallas_kernels.py`**
  - `test_splash_attention_parity_and_gradients`: compare `gqa_attention_splash(..., interpret=True)` vs `gqa_attention_portable` on `(B=2, T=128, H=4, D=64)` in FP32 (`max |Δ| < 1e-4`) and BF16 (`max |Δ| < 1e-3`), plus finite backward gradients matching portable within `< 1e-3`.
  - `test_splash_non_multiple_128_and_deltanet_extreme_gates` (Review Focus #5):
    - Run `gqa_attention_splash(..., interpret=True)` on `T = 70` (not divisible by 128) with multi-document `doc_ids` starting at `0` -> assert `< 1e-4` parity with portable GQA and zero cross-doc/padding leakage.
    - Run `deltanet_chunked_tpu` vs `gated_deltanet_recurrent` and `gated_deltanet_chunked` with extreme gates (`alpha` near `1e-5` and `0.9999`, `beta` near `0` and `1`), non-multiple-of-chunk `T = 70`, and mid-chunk `doc_ids` resets -> assert finite outputs, finite gradients, and `max |Δ| < 1e-3` (in fact `< 1e-4` in FP32).
  - `test_lumen_model_pallas_backend_end_to_end`: instantiate tiny `LumenModel` with `attention_backend="pallas"` and `kernel_backend="pallas"` vs `"portable"`, verify forward logits match within `< 1e-3` and gradients are finite.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_pallas_kernels.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `kernels.py` and wire `config.py`, `gqa.py`, `deltanet.py`**
  - Add `attention_backend` and `kernel_backend` fields with default `"auto"` and validation against `{"auto", "portable", "pallas"}` in `src/lumen/config.py`.
  - Implement `gqa_attention_portable`, `gqa_attention_splash`, `deltanet_chunked_tpu`, `deltanet_chunked_dispatch` in `src/lumen/model/kernels.py`.
  - Update `GQAAttention.__call__` and `GatedDeltaNet.__call__` to dispatch cleanly while preserving identical behavior for default configs on CPU.

- [ ] **Step 4: Run verification**
  Run: `uv run --no-sync pytest -v; uv run --no-sync ruff check src tests; uv run --no-sync pyright src tests`
  Expected: All tests PASS, 0 ruff errors, 0 pyright errors.

- [ ] **Step 5: Commit**
  ```powershell
  git add src/lumen/model/kernels.py src/lumen/config.py src/lumen/model/gqa.py src/lumen/model/deltanet.py tests/test_pallas_kernels.py
  git commit -m "feat(m2): add Pallas SplashAttention and MXU Neumann + remat chunked DeltaNet kernels"
  ```

---

### Task 7: Structured Logging (JSONL + Optional W&B) & Kaggle TPU v5e-8 11h15m Soft-Timeout Runner

**Files:**
- Create: `src/lumen/train/logging.py`
- Create: `src/lumen/train/runner.py`
- Create: `scripts/kaggle_train.py`
- Test: `tests/test_runner.py`

**Interfaces:**
- Consumes: `LumenConfig`, `StorageBackend` & `StorageConfig`, `DatasetManifest` & `DeterministicTextLoader` / `DeterministicMultimodalLoader`, `LumenCheckpointer` & `CheckpointConfig`, `MeshConfig` & `make_sharded_train_step`, `TrainStepMetrics`.
- Produces:
  - `compute_bpb(ce_loss_nats: float, num_tokens: int, num_utf8_bytes: int) -> float`: `(ce_loss_nats / math.log(2.0)) * (num_tokens / num_utf8_bytes)` (guarded against `num_utf8_bytes <= 0`).
  - `MetricsLogger(Protocol)`: `log(self, step: int, metrics: Mapping[str, float]) -> None`, `flush(self) -> None`, `close(self) -> None`.
  - `JSONLMetricsLogger(path: Path, storage: StorageBackend | None = None, remote_path: str | None = None)` + `WandbMetricsLogger(project: str, run_name: str, config: dict[str, Any], wandb_module: Any | None = None)` (lazy-imports `wandb` only when enabled) + `CompositeMetricsLogger(loggers)`.
  - `RunConfig(max_steps: int, batch_size: int, seq_len: int, stage: int = 1, seed: int = 0, log_every: int = 10, checkpoint_every: int = 500, max_wall_time_s: float = 40_500.0, resume: bool = True, work_dir: Path = Path("work"), wandb_project: str | None = None, run_name: str = "lumen-run")` (note `40_500.0s == 11h 15m`).
  - `RunResult(final_step: int, tokens_seen: int, final_loss: float, final_bpb: float | None, stopped_reason: Literal["completed", "soft_timeout", "signal"], last_checkpoint_step: int | None)`
  - `TrainingRunner(cfg, run_cfg, mesh_cfg, ckpt_cfg, storage, loader, logger, *, clock_fn=time.monotonic, devices=None)`: `run(self) -> RunResult`, `request_stop(self) -> None`.
  - `scripts/kaggle_train.py`: CLI entrypoint (`--config`, `--manifest`, `--storage-config`, `--work-dir`, `--max-steps`, `--max-wall-time-s`, `--batch-size`, `--seq-len`, `--fsdp`, `--ep`, `--resume/--no-resume`) with `SIGTERM`/`SIGINT` handler wired to `runner.request_stop()`.

- [ ] **Step 1: Write failing tests in `tests/test_runner.py`**
  - `test_bpb_and_jsonl_logger_uploads_to_storage`: verify `compute_bpb` formula (exact `1 / ln(2)` when 1 token == 1 byte), verify `JSONLMetricsLogger` writes valid JSONL lines and syncs to `LocalStorage` on `flush()`.
  - `test_runner_soft_timeout_ephemeral_wipe_and_exact_resume`:
    - Generate 2 small permissive Stage 1 shards in `LocalStorage`.
    - Run `TrainingRunner` continuously for 6 steps (`res_cont`).
    - Run `TrainingRunner` with a fake `clock_fn` that crosses `max_wall_time_s=40_500.0` right after step 3 -> assert `res_part1.stopped_reason == "soft_timeout"`, `res_part1.final_step == 3`, `res_part1.last_checkpoint_step == 3`.
    - Delete `work_dir` completely (simulating Kaggle ephemeral disk loss!), start a fresh `TrainingRunner(resume=True)` with fresh `clock_fn` -> assert `res_part2.stopped_reason == "completed"`, `res_part2.final_step == 6`, `res_part2.tokens_seen == res_cont.tokens_seen`, and `abs(res_part2.final_loss - res_cont.final_loss) < 1e-5`!
  - `test_runner_signal_graceful_shutdown`: call `runner.request_stop()` via a step hook / mock after step 2 -> assert `stopped_reason == "signal"` and final checkpoint saved & flushed to remote storage.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_runner.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/lumen/train/logging.py`, `src/lumen/train/runner.py`, and `scripts/kaggle_train.py`**
  - In `TrainingRunner.run`:
    - Initialize `LumenModel`, split `(graphdef, params)`, build `tx`, initialize `opt_state`, `router_biases`, `rng_key`.
    - If `run_cfg.resume`: check `checkpointer.latest_step(check_remote=True)`; if found, restore payload and call `loader.set_cursor(payload.cursor)`!
    - Shard state onto `Mesh` via `sharding.py` and compile `make_sharded_train_step`.
    - Loop from `step` to `run_cfg.max_steps`: check `clock_fn() - start_t >= run_cfg.max_wall_time_s` or `_stop_requested` -> save final blocking checkpoint (`blocking_remote=True`), flush logger, close checkpointer, return `RunResult`.
    - Periodically save checkpoints at `checkpoint_every` (async remote upload) and log scalar metrics (`total_loss`, `ce_loss`, `mtp_loss`, `z_loss`, `grad_norm`, `tokens_seen`, `tok_per_s`, `bpb`).

- [ ] **Step 4: Run full Milestone 2 verification suite**
  Run: `uv run --no-sync pytest -v; uv run --no-sync ruff check src tests scripts; uv run --no-sync pyright src tests scripts`
  Expected: All M1 + M2 tests PASS, 0 ruff errors, 0 pyright errors.

- [ ] **Step 5: Commit**
  ```powershell
  git add src/lumen/train/logging.py src/lumen/train/runner.py scripts/kaggle_train.py tests/test_runner.py
  git commit -m "feat(m2): add JSONL/W&B metrics logging and 11h15m Kaggle TPU auto-resuming runner"
  ```
