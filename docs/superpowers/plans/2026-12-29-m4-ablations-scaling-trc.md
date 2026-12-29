# LUMEN Milestone 4 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the complete scientific validation, data-preparation, ablation-gate, scaling-law, Kaggle TPU v5e-8 execution, and Google TRC grant proposal infrastructure for `LUMEN`.

**Architecture:** Harden M1–M3 modules with the queued audit fixes and Gate 2/5 toggles (`unified_router`, `use_muon`, `shared_vision` Muon symmetry, `GenerationMixin`, FP32 `router_bias`, `restore_opt_state=False`, multi-image 2D MRoPE offset). Add a fast Rust 64K BPE trainer and permissive sharding CLI, FLOP-accounting and deterministic `val_bpb` eval loops with Stage 2 / WSD Decay wiring, all 5 Rung 0 Ablation Gate config pairs plus a Kill Rule evaluator, a pure-NumPy scaling-law fitter (`145M → 525M → 1.26B → 4.04B`) and Google TRC grant generator, and a Kaggle TPU v5e-8 smoke-check/runbook with an offline end-to-end dry-run test.

**Tech Stack:** Python 3.11+, JAX `0.10.2`, Flax NNX `0.12.8`, Optax `0.2.9`, Orbax `0.12.13`, `tokenizers==0.23.3`, `transformers==5.27.1`, `torch==2.16.0+cpu`, `safetensors==0.8.0`, NumPy, PyYAML, Pytest, Ruff, Pyright. **0 new external dependencies.**

**Spec:** [2026-12-28-lumen-4b-multimodal-design.md](../specs/2026-12-28-lumen-4b-multimodal-design.md) (§5.1, §6, §7.1, §8.1)

## Global Constraints

- 100% random weight initialization; strictly permissive open licenses (`ALLOWED_LICENSES` in `src/lumen/data/manifest.py`).
- Free-tier R&D storage (`HF Hub` + `Kaggle Datasets`) behind `StorageBackend` with 1-config switch to `GCS` for TRC.
- Kaggle TPU v5e-8 soft timeout `11h15m` (`40_500s`) with deterministic checkpointing (`step`, `rng_key`, `opt_state`, `router_biases`, `DataCursor`).
- Quality bar: `0` errors in `uv run --no-sync ruff check --no-cache src tests scripts`, `0` errors in `uv run --no-sync pyright src tests scripts`, `0` `# noqa`, `0` `# type: ignore`, `0` skipped tests.
- Windows PowerShell 5.1 syntax (`;`), offline `uv run --no-sync ...`, subagent model pool restricted to `Gemini Helium` and `Gemini Neon`.

## Review Focus

1. **Unfair FLOP comparison in Ablation Gates:** Compare strictly on the common overlapping FLOP budget via log-FLOP interpolation; return `INCONCLUSIVE` when `< 2` eval points or overlap ratio `< 50%`.
2. **Stage 2 / WSD Decay weight transfer vs `--resume` priority:** `init_from_checkpoint` validates structural model compatibility, loads `params` + `router_biases` with `restore_opt_state=False` and fresh `step=0`; existing `--resume` checkpoint in current `work_dir` always takes priority.
3. **`count_parameters` and JAX↔PyTorch parity on `unified_router=True` & `tie_embeddings=False`:** `LumenHFConfig` preserves `tie_word_embeddings=False` in `super().__init__`, `_tied_weights_keys` is conditional, and `num_shared_vision_experts=0` falls back to `shared_text`.
4. **Rust `BpeTrainer` special token IDs and `MultimodalShardReader` memory:** `SPECIAL_TOKENS` must occupy IDs `0..9` in both `rust` and `python` backends; `MultimodalShardReader` must lazy-load `img_{k}.npy` on demand from the zip archive.
5. **Scaling-law fit stability on 3 rungs:** Log-parameterized constrained Levenberg-Marquardt in pure NumPy guarantees positive exponents and `E >= 0`, falls back to $L(C) = E + K C^{-\gamma}$ for `< 5` points or collinear `(N, D)`, and reports `r2`, `rmse`, `converged`, and `warnings`.

---

### Task 1: Pre-Ablation Hardening (Model, Optimizer, Checkpointer, Loader, Storage, Export & Eval)

**Files:**
- Modify: `src/lumen/config.py`, `src/lumen/model/moe.py`, `src/lumen/train/optimizer.py`, `src/lumen/train/checkpoint.py`, `src/lumen/data/loader.py`, `src/lumen/storage/kaggle_ds.py`
- Modify: `src/lumen/export/hf_files/configuration_lumen.py`, `src/lumen/export/config_bridge.py`, `src/lumen/export/hf_files/modeling_lumen.py`, `src/lumen/export/converter.py`, `src/lumen/export/verify.py`
- Modify: `src/lumen/eval/lm_harness.py`, `src/lumen/eval/design2code_eval.py`
- Test: `tests/test_m4_hardening.py`

**Interfaces:**
- Produces: `MoEConfig.unified_router: bool = False`, `OptimizerConfig.use_muon: bool = True`, `partition_muon_adamw(params, *, use_muon: bool = True)`, `CheckpointPayload.opt_state: optax.OptState | None`, `LumenCheckpointer.restore(..., restore_opt_state: bool = True, allow_config_mismatch: bool = False)`, `LumenHFConfig.moe_unified_router: bool = False`, `LumenForCausalLM` inheriting `GenerationMixin` with `prepare_inputs_for_generation`.

- [ ] **Step 1:** Write failing tests in `tests/test_m4_hardening.py` covering `unified_router=True` + `num_shared_vision_experts=0` (0-diff `count_parameters`, FP32/BF16 parity, non-zero shared_text fallback for vision), `tie_embeddings=False` (`LumenHFConfig` + untied `lm_head.weight`), `GenerationMixin.generate()` matching `generate_greedy`, FP32 `router_bias` preserved after BF16 cast/load, `use_muon=False` and `shared_vision` Muon routing, `LumenCheckpointer.restore(..., restore_opt_state=False, allow_config_mismatch=True)` and structural mismatch rejection, multi-image 2D MRoPE offset, strict `dataset_slug` validation, GSM8K `####` + comma parsing, and mixed `<svg/> <svg><rect/></svg >` validation.
- [ ] **Step 2:** Implement minimal changes across the listed files.
- [ ] **Step 3:** Run `uv run --no-sync pytest tests/test_m4_hardening.py -v`, `ruff check --no-cache`, and `pyright`.
- [ ] **Step 4:** Fresh read-only reviewer check, fix findings if any, commit.

### Task 2: Fast Rust 64K BPE Trainer & Permissive Corpus Sharding Pipeline

**Files:**
- Modify: `src/lumen/tokenizer/bpe.py`, `src/lumen/data/shards.py`
- Create: `src/lumen/data/prepare.py`, `scripts/train_tokenizer.py`, `scripts/prepare_shards.py`
- Test: `tests/test_tokenizer_rust_and_prepare.py`

**Interfaces:**
- Produces: `LumenTokenizer.save(path: Path) -> None`, `train_bpe_tokenizer(..., backend: Literal["rust", "python"] = "rust")`, lazy `MultimodalShardReader`, `prepare_text_shards(...) -> DatasetManifest`, `prepare_multimodal_shards(...) -> DatasetManifest`, CLI `scripts/train_tokenizer.py` & `scripts/prepare_shards.py`.

- [ ] **Step 1:** Write failing tests for Rust BPE IDs `0..9`, Unicode/code round-trip, `save()`/`from_file()`, non-permissive license rejection, lazy `MultimodalShardReader`, and end-to-end shard preparation → loader reads.
- [ ] **Step 2:** Implement changes and CLI scripts.
- [ ] **Step 3:** Run tests, `ruff check --no-cache`, and `pyright`.
- [ ] **Step 4:** Review and commit.

### Task 3: FLOP Accounting, Validation BPB Loop & Stage 2 / WSD Annealing Wiring

**Files:**
- Create: `src/lumen/analysis/__init__.py`, `src/lumen/analysis/flops.py`
- Modify: `src/lumen/train/runner.py`, `scripts/kaggle_train.py`
- Test: `tests/test_flops_and_eval_runner.py`

**Interfaces:**
- Produces: `FlopBreakdown`, `estimate_flops_per_token(cfg, seq_len) -> FlopBreakdown`, `estimate_step_flops(cfg, batch_size, seq_len) -> float`, `RunConfig.{eval_every, eval_steps, init_from_checkpoint, init_from_step}`, `TrainingRunner(..., eval_loader=None)`, `val_bpb`/`val_loss`/`cumulative_flops`/`elapsed_s`/`lr_scale` in `metrics.jsonl`, Stage 2 & WSD Decay CLI flags in `scripts/kaggle_train.py`.

- [ ] **Step 1:** Write failing tests for FLOP scaling (Pure GQA vs 3:1 DeltaNet at 16K), deterministic `val_bpb` logging, `init_from_checkpoint` vs `--resume` priority, and `kaggle_train.py --stage 2` 2-step run.
- [ ] **Step 2:** Implement FLOP estimator, runner eval/init hooks, and CLI wiring.
- [ ] **Step 3:** Run tests, `ruff check --no-cache`, and `pyright`.
- [ ] **Step 4:** Review and commit.

### Task 4: Controlled Rung 0 Ablation Gate Suite (All 5 Gates + Kill Rule Engine)

**Files:**
- Create: `configs/ablations/{gate1_dense,gate1_moe,gate2_adamw,gate2_muon_adamw,gate3_pure_gqa,gate3_hybrid_deltanet,gate4_no_mtp,gate4_mtp_k2,gate5_unified_vision,gate5_mot_vision}.yaml`
- Create: `src/lumen/analysis/ablations.py`, `scripts/run_ablation_report.py`
- Test: `tests/test_ablation_gates.py`

**Interfaces:**
- Produces: `GateSpec`, `RunPoint`, `GateDecision`, `AblationSuiteReport`, `DEFAULT_ABLA_GATES`, `load_run_series`, `evaluate_ablation_gate`, `evaluate_all_gates`, `render_ablation_markdown`, `save_ablation_report`, CLI `scripts/run_ablation_report.py`.

- [ ] **Step 1:** Write failing tests for all 10 YAML configs, Gate 1 FLOP-matching (`<= 10%` at `seq_len=4096`), `KEEP`/`KILL`/`INCONCLUSIVE` outcomes, Gate 3 long-context check, and Gate 5 text-BPB regression guard.
- [ ] **Step 2:** Create the 10 YAML configs, `ablations.py`, and CLI runner.
- [ ] **Step 3:** Run tests, `ruff check --no-cache`, and `pyright`.
- [ ] **Step 4:** Review and commit.

### Task 5: Scaling-Law Fitter (`145M → 525M → 1.26B → 4.04B`) & Google TRC Grant Package Generator

**Files:**
- Create: `src/lumen/analysis/scaling.py`, `src/lumen/analysis/trc_proposal.py`, `scripts/analyze_scaling.py`, `scripts/build_trc_proposal.py`
- Test: `tests/test_scaling_and_trc.py`

**Interfaces:**
- Produces: `ScalingPoint`, `ScalingLawFit`, `Rung3Forecast`, `fit_scaling_law`, `forecast_rung3`, `extract_scaling_point_from_jsonl`, `TRCProposalInputs`, `build_trc_proposal`, CLIs `scripts/analyze_scaling.py` & `scripts/build_trc_proposal.py`.

- [ ] **Step 1:** Write failing tests for synthetic Hoffmann recovery (`< 2%` Rung 3 error, `r2 > 0.99`), 3-point `compute_power_law` fallback with warning, non-permissive license rejection in `build_trc_proposal`, and CLI outputs.
- [ ] **Step 2:** Implement pure-NumPy scaling fitter, TRC proposal generator, and CLI scripts.
- [ ] **Step 3:** Run tests, `ruff check --no-cache`, and `pyright`.
- [ ] **Step 4:** Review and commit.

### Task 6: Kaggle TPU v5e-8 Execution Kit, BF16 SplashAttention Smoke Check & Full M4 E2E Dry-Run

**Files:**
- Create: `scripts/tpu_smoke_check.py`, `configs/storage/{hf_hub_rd,kaggle_ds_rd,gcs_trc}.yaml`, `configs/wsd_anneal/{rung1_525m_decay,rung2_1_26b_decay}.yaml`, `docs/KAGGLE_TPU_RUNBOOK.md`
- Test: `tests/test_m4_pipeline_e2e.py`

**Interfaces:**
- Produces: executable TPU smoke-check CLI, storage & WSD annealing YAML templates, Kaggle TPU v5e-8 runbook, and full offline M4 e2e dry-run test.

- [ ] **Step 1:** Write failing tests in `tests/test_m4_pipeline_e2e.py` (Rust BPE → Stage 1/2 shards → train + `val_bpb` + WSD Decay `init_from_checkpoint` → ablation report → scaling fit → TRC proposal → `tpu_smoke_check.py --backend portable` → YAML template validation).
- [ ] **Step 2:** Create `scripts/tpu_smoke_check.py`, storage/WSD YAML templates, and `docs/KAGGLE_TPU_RUNBOOK.md`.
- [ ] **Step 3:** Run full verification (`pytest -v`, `ruff check --no-cache src tests scripts`, `pyright src tests scripts`).
- [ ] **Step 4:** Review, final audit (`Gemini Neon (High)`), update `docs/PROJECT_STATE.md`, and commit.
