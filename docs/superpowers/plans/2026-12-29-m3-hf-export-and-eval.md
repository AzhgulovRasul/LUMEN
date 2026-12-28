# LUMEN Milestone 3 (JAX→SafeTensors/HF PyTorch Export & Eval Wrappers) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a verified `JAX Orbax → SafeTensors + standalone HuggingFace PyTorch modeling_lumen.py` (`trust_remote_code=True`) exporter with automated FP32 (`< 1e-3`) and BF16 (`< 1e-2`) numerical logit parity verification on text and multimodal inputs, plus end-to-end smoke-tested evaluation wrappers for `lm-evaluation-harness`, `VLMEvalKit`, `LiveCodeBench`, `BFCL`, `Design2Code`, and `RULER`.

**Architecture:** `configuration_lumen.py` and `modeling_lumen.py` live under `src/lumen/export/hf_files/` as strictly self-contained modules (stdlib + `torch` + `transformers` only, zero `lumen.*` imports) copied into every exported bundle alongside `model.safetensors` and `config.json` (`auto_map`) so external users and harnesses load the model via `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`. The exporter converts all Flax NNX kernels, Conv2D/depthwise-Conv1D tensors, 3D routed MoE weights, and trained `router_biases` buffers with 100% key coverage validation, while `src/lumen/eval/` provides a uniform `EvalAdapter` protocol and standalone offline-testable wrappers for all 6 benchmark families.

**Tech Stack:** Python 3.11+, existing JAX/Flax/Orbax stack + new optional `[export]` dependency group: CPU-only `torch`, `safetensors`, `transformers` (no heavy external benchmark suite repos required in `.venv`), `pytest`, `ruff`, `pyright`.

**Spec:** [2026-12-28-lumen-4b-multimodal-design.md](../specs/2026-12-28-lumen-4b-multimodal-design.md) and [PROJECT_STATE.md](../../PROJECT_STATE.md)

## Global Constraints

- **Numerical parity bar (Pass/Fail):** Exported PyTorch `LumenForCausalLM` logits MUST match JAX `LumenModel` within `max |Δlogits| < 1e-3` in FP32 and `< 1e-2` in BF16 across both packed multi-document text inputs and raw-image multimodal inputs (including non-zero trained `router_biases` and `mtp_logits`).
- **Exact JAX↔PyTorch math fidelity:**
  - `nnx.Linear` `(in, out)` -> `nn.Linear` `(out, in)` (transpose `(1, 0)`).
  - `nnx.Conv` `(kH, kW, C_in, C_out)` -> `nn.Conv2d` `(C_out, C_in, kH, kW)` (transpose `(3, 2, 0, 1)`), and `LumenNativeVisionStem` MUST use `F.gelu(..., approximate="tanh")` to match `jax.nn.gelu`'s default `approximate=True`!
  - `ModalityAwareMoE` 3D routed weights `(E, d, d_ff_exp)` / `(E, d_ff_exp, d)` keep identical layout AND export trained `router_biases` as persistent PyTorch buffers (`register_buffer`).
  - `LumenRMSNorm` computes variance in `float32` and casts back to input dtype.
  - Tied embeddings (`tie_embeddings=True`) omit duplicate `lm_head.weight` from SafeTensors and bind via `PreTrainedModel.tie_weights()`.
- **Standalone `trust_remote_code=True`:** Exported `configuration_lumen.py` and `modeling_lumen.py` MUST NOT import anything from `lumen.*`; they must load cleanly via `transformers.AutoConfig.from_pretrained` and `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`.
- **Minimal dependencies (Type 1 approval required before Task 1):** Add `[project.optional-dependencies] export = ["torch", "safetensors", "transformers"]` using CPU-only PyTorch wheel (`https://download.pytorch.org/whl/cpu`) so `.venv` stays lightweight (~300 MB vs multi-GB CUDA). External benchmark repos (`lm_eval`, `vlmeval`, `playwright`) are NOT installed in `.venv` — adapters lazy-integrate when present and run end-to-end smoke tests offline on exported PyTorch bundles.
- **Environment & Quality Gates:** After the one-time `uv sync --dev --extra export` (outside sandbox), run all test/lint/typecheck commands offline inside sandbox via `uv run --no-sync ...` (Windows PowerShell 5.1; `;` not `&&`). Zero `ruff` errors, zero `pyright` errors, zero `# noqa` / `# type: ignore` / skipped tests.
- **Non-Goals for M3:** Custom vLLM/SGLang serving runners (M6), running full Rung 0–2 training ablations (M4), Stage 3 distillation & Stage 4 SFT/RLVR (M5), downloading multi-GB benchmark datasets.

## Review Focus

1. **Autoregressive `LumenCache` drift vs full-sequence forward pass:** Step-by-step cached decoding mixing `LumenGatedDeltaNet` `O(1)` recurrent state + `conv_state` with `LumenGQAAttention` KV cache must match full prefill within `max |Δlogits| < 1e-4` -> pinned in **Task 2** (`test_cached_decode_matches_full_forward_parity`).
2. **Non-zero `router_biases`, `gelu(approximate="tanh")`, and strict weight mapping completeness:** Exporting a trained checkpoint with non-zero `router_biases`, untied `lm_head`, and raw-pixel vision inputs must achieve `< 1e-3` FP32 / `< 1e-2` BF16 parity and fail loudly if any JAX leaf is unmapped or any PyTorch tensor is missing/misshapen -> pinned in **Task 3** (`test_export_parity_trained_router_biases_multimodal_fp32_and_bf16`).
3. **Hidden `from lumen` coupling in exported `trust_remote_code` files:** `configuration_lumen.py` and `modeling_lumen.py` must be 100% standalone with zero `lumen` imports so `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` works from any directory -> pinned in **Task 2 & Task 3** (`test_hf_files_are_strictly_self_contained`).
4. **Malformed outputs & infinite-loop timeouts in specialized eval wrappers:** `LiveCodeBenchAdapter` (infinite loops, syntax errors), `BFCLAdapter` (truncated/invalid JSON inside `<|tool_call|>`), and `Design2CodeAdapter` (broken HTML/SVG) must never hang or crash, returning clean `0.0` scores with structured diagnostics -> pinned in **Task 5** (`test_eval_wrappers_handle_malformed_outputs_and_timeouts`).
5. **Visual token misalignment & context length bounds in `VLMEvalKit` / `RULER`:** `LumenVLMEvalAdapter` must align `is_vision`, `vision_slot_indices`, and 2D `MRoPE` across arbitrary aspect ratios without index errors; `RULERAdapter` must keep generated prompts within `max_seq_len` while placing needles accurately across depths -> pinned in **Task 4 & Task 5** (`test_vlm_eval_arbitrary_aspect_ratios` & `test_ruler_needle_placement_and_context_bounds`).

---

### Task 1: `[export]` Optional Dependencies & Standalone `configuration_lumen.py` (`LumenHFConfig`)

**Files:**
- Modify: `pyproject.toml` (add optional `export = ["torch", "safetensors", "transformers"]` and CPU PyTorch index configuration for `uv`)
- Create: `src/lumen/export/__init__.py`
- Create: `src/lumen/export/hf_files/__init__.py`
- Create: `src/lumen/export/hf_files/configuration_lumen.py`
- Create: `src/lumen/export/config_bridge.py`
- Test: `tests/test_hf_config.py`

**Interfaces:**
- Consumes: `LumenConfig` (`lumen.config`), `transformers.PretrainedConfig`.
- Produces:
  - `LumenHFConfig(PretrainedConfig)` in `src/lumen/export/hf_files/configuration_lumen.py`:
    - `model_type = "lumen"`
    - Stores all architectural fields (`arch_mode`, `vocab_size`, `hidden_size` / `d_model`, `num_hidden_layers` / `num_layers`, `gqa_interval`, `tie_word_embeddings`, `rms_norm_eps`, `max_position_embeddings`, `vision_patch_size`, `vision_merge_size`, `vision_max_tokens`, `vision_in_channels`, `moe_num_routed_experts`, `moe_num_shared_text_experts`, `moe_num_shared_vision_experts`, `moe_top_k`, `moe_d_ff_exp`, `moe_d_ff_dense`, `moe_z_loss_weight`, `deltanet_num_heads`, `deltanet_chunk_size`, `deltanet_conv_kernel_size`, `attention_num_heads`, `attention_num_kv_heads`, `rope_theta`, `mtp_num_steps`, `mtp_loss_weight`).
    - Sets `auto_map = {"AutoConfig": "configuration_lumen.LumenHFConfig", "AutoModelForCausalLM": "modeling_lumen.LumenForCausalLM"}`.
    - Strictly self-contained (zero `lumen.*` imports).
  - `lumen_config_to_hf_config(cfg: LumenConfig) -> LumenHFConfig`
  - `hf_config_to_lumen_config(hf_cfg: LumenHFConfig) -> LumenConfig`

- [ ] **Step 1: Add `[export]` optional deps to `pyproject.toml` and sync CPU PyTorch + `safetensors` + `transformers` once**
  - Configure CPU PyTorch wheel index in `pyproject.toml` (`[[tool.uv.index]]` explicit `pytorch-cpu` at `https://download.pytorch.org/whl/cpu` + `[tool.uv.sources] torch = { index = "pytorch-cpu" }`) and `export = ["torch", "safetensors", "transformers"]`.
  - Run `uv sync --dev --extra export --python C:\Users\mihal\AppData\Local\Programs\Python\Python311\python.exe` (single isolated command outside sandbox) and verify offline import inside sandbox via `uv run --no-sync python -c "import torch, safetensors, transformers; print(torch.__version__, safetensors.__version__, transformers.__version__)"`.

- [ ] **Step 2: Write failing tests in `tests/test_hf_config.py`**
  - `test_lumen_hf_config_roundtrip_all_modes_and_ladder`: round-trip `LumenConfig -> LumenHFConfig -> save_pretrained -> AutoConfig.from_pretrained(..., trust_remote_code=True) -> hf_config_to_lumen_config` for `rung0_145m.yaml`, `rung3_4b.yaml`, `baseline_rung0_dense.yaml`, `baseline_rung0_gqa_moe.yaml`.
  - `test_configuration_lumen_is_strictly_self_contained`: AST-parse `configuration_lumen.py` and assert zero imports from `lumen`.

- [ ] **Step 3: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_hf_config.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 4: Implement `configuration_lumen.py` and `config_bridge.py`**
  - Implement `LumenHFConfig` with exact defaults and `auto_map`, plus bidirectional conversion in `config_bridge.py`.

- [ ] **Step 5: Run verification & commit**
  Run: `uv run --no-sync pytest tests/test_hf_config.py -v; uv run --no-sync ruff check --no-cache src tests scripts; uv run --no-sync pyright src tests scripts`
  ```powershell
  git add pyproject.toml uv.lock src/lumen/export tests/test_hf_config.py
  git commit -m "feat(m3): add optional export deps and standalone LumenHFConfig"
  ```

---

### Task 2: Self-Contained PyTorch `modeling_lumen.py` (`LumenForCausalLM`, `LumenCache`, `trust_remote_code`)

**Files:**
- Create: `src/lumen/export/hf_files/modeling_lumen.py`
- Test: `tests/test_torch_modeling.py`

**Interfaces:**
- Consumes: `LumenHFConfig` (via relative import `from .configuration_lumen import LumenHFConfig`), `torch`, `transformers.PreTrainedModel`, `transformers.modeling_outputs.CausalLMOutputWithPast`.
- Produces (all inside standalone `modeling_lumen.py`):
  - `LumenCache`: per-layer cache storing `(k, v)` for GQA layers and `(recurrent_state, q_conv_state, k_conv_state, v_conv_state)` for DeltaNet layers, plus `seen_tokens: int`.
  - `LumenRMSNorm`, `apply_mrope_torch`, `LumenNativeVisionStem` (using `F.gelu(..., approximate="tanh")`), `LumenGQAAttention`, `LumenCausalDepthwiseConv1D`, `LumenGatedDeltaNet`, `LumenSwiGLU`, `LumenModalityAwareMoE` (with persistent `router_bias` buffer), `LumenMTPHead`, `LumenBlock`.
  - `LumenBackbone(PreTrainedModel)` and `LumenForCausalLM(PreTrainedModel)`:
    - `config_class = LumenHFConfig`
    - `_tied_weights_keys = ["lm_head.weight"]` (when `tie_word_embeddings=True`)
    - `forward(input_ids, attention_mask=None, pos_ids=None, is_vision=None, vision_embeds=None, images=None, vision_slot_indices=None, doc_ids=None, past_key_values=None, use_cache=False, return_mtp_logits=False)` returning `LumenCausalLMOutput` (subclass of `CausalLMOutputWithPast` adding optional `mtp_logits: torch.Tensor | None`).
    - `generate_greedy(input_ids, max_new_tokens, *, eos_token_id=None, pos_ids=None, is_vision=None, images=None, vision_slot_indices=None) -> torch.Tensor` using `LumenCache` cleanly for both text and multimodal prompts.

- [ ] **Step 1: Write failing tests in `tests/test_torch_modeling.py`**
  - `test_torch_lumen_all_modes_and_multimodal_forward`: verify shapes and finite outputs for `hybrid_moe`, `dense`, `gqa_moe`, tied & untied embeddings, and raw `images` + `vision_slot_indices` + 2D `pos_ids`.
  - `test_cached_decode_matches_full_forward_parity` (Review Focus #1): run full prefill on `(B=2, T=12)` and compare logits at positions `8..11` against prefill `0..7` (`use_cache=True`) followed by 4 single-token cached steps -> assert `max |Δlogits| < 1e-4` (tests BOTH `GatedDeltaNet` recurrent + conv state carry AND `GQAAttention` KV cache!).
  - `test_hf_files_are_strictly_self_contained` (Review Focus #3): AST-parse `modeling_lumen.py` and verify zero `lumen` imports, plus verify `generate_greedy` respects `eos_token_id` and `max_new_tokens`.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_torch_modeling.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/lumen/export/hf_files/modeling_lumen.py`**
  - Match every JAX mathematical detail: float32 `RMSNorm` variance, exact pair-rotation `apply_mrope_torch`, `F.gelu(..., approximate="tanh")` in `LumenNativeVisionStem`, exact `doc_ids` reset in `LumenCausalDepthwiseConv1D` and `LumenGatedDeltaNet` (float32 state recurrence), aux-loss-free sigmoid + `router_bias` top-k routing in `LumenModalityAwareMoE`, and cross-doc zeroed `next_token_embeds` in `LumenMTPHead`.
  - Handle `LumenCache` updates cleanly when `use_cache=True` (storing last `k-1` pre-conv projections for `q_conv`/`k_conv`/`v_conv` and final DeltaNet recurrent state `M_t` `(B, H, D_k, D_v)`).

- [ ] **Step 4: Run verification & commit**
  Run: `uv run --no-sync pytest tests/test_torch_modeling.py -v; uv run --no-sync ruff check --no-cache src tests scripts; uv run --no-sync pyright src tests scripts`
  ```powershell
  git add src/lumen/export/hf_files/modeling_lumen.py tests/test_torch_modeling.py
  git commit -m "feat(m3): implement standalone PyTorch modeling_lumen.py with LumenCache"
  ```

---

### Task 3: `JAX Orbax → SafeTensors + HF Bundle` Converter & Automated Numerical Parity Verifier

**Files:**
- Create: `src/lumen/export/converter.py`
- Create: `src/lumen/export/verify.py`
- Create: `scripts/export_hf.py`
- Test: `tests/test_export_parity.py`

**Interfaces:**
- Consumes: `LumenConfig`, `LumenModel`, `LumenCheckpointer` (Task 4 M2), `LumenHFConfig`, `LumenForCausalLM`, `safetensors.torch.save_file`, `transformers.AutoConfig`, `transformers.AutoModelForCausalLM`.
- Produces:
  - `ExportReport(output_dir: Path, safetensors_path: Path, safetensors_sha256: str, num_tensors: int, num_parameters: int, dtype: str, config_hash: str, source_step: int | None)`
  - `jax_params_to_torch_state_dict(cfg: LumenConfig, params: nnx.State, router_biases: jax.Array | None = None, *, dtype: Literal["float32", "bfloat16"] = "float32") -> dict[str, torch.Tensor]`:
    - Maps 100% of JAX parameter leaves and `router_biases` to exact `LumenForCausalLM` state_dict keys with required transpositions (`Linear` `(1, 0)`, `Conv2d` `(3, 2, 0, 1)`).
    - Validates exact bidirectional key set and tensor shapes against a `LumenForCausalLM(hf_cfg)` template; raises `ValueError` on any unmapped JAX leaf, missing PyTorch key, or shape mismatch.
  - `export_from_params(cfg, params, output_dir, *, router_biases=None, tokenizer_path=None, dtype="float32", source_step=None) -> ExportReport`: writes `model.safetensors`, `config.json`, `configuration_lumen.py`, `modeling_lumen.py`, optional `tokenizer.json`, and `export_manifest.json`.
  - `export_from_orbax_checkpoint(cfg, ckpt_cfg, output_dir, *, storage=None, step=None, tokenizer_path=None, dtype="float32") -> ExportReport`: restores checkpoint via `LumenCheckpointer` and exports bundle.
  - `ParityReport(dtype: str, max_abs_diff_text: float, max_abs_diff_multimodal: float, max_abs_diff_mtp: float | None, passed: bool)`
  - `verify_jax_torch_parity(cfg, jax_params, torch_model, *, router_biases=None, dtype="float32", fp32_atol=1e-3, bf16_atol=1e-2) -> ParityReport`
  - `verify_exported_hf_bundle(cfg, jax_params, bundle_dir, *, router_biases=None, dtype="float32") -> ParityReport`: loads bundle strictly via `AutoConfig.from_pretrained(bundle_dir, trust_remote_code=True)` + `AutoModelForCausalLM.from_pretrained(bundle_dir, trust_remote_code=True)` and runs `verify_jax_torch_parity`.
  - `scripts/export_hf.py`: CLI entrypoint (`--config`, `--checkpoint-dir`, `--step`, `--tokenizer`, `--output-dir`, `--dtype`, `--verify`).

- [ ] **Step 1: Write failing tests in `tests/test_export_parity.py`**
  - `test_export_parity_trained_router_biases_multimodal_fp32_and_bf16` (Review Focus #2):
    - Train a tiny `hybrid_moe` `LumenModel` for 3 steps (so `router_biases` are non-zero and weights are non-trivial), save via `LumenCheckpointer`, export via `export_from_orbax_checkpoint` in BOTH `float32` and `bfloat16`.
    - Load exported bundles via REAL `AutoModelForCausalLM.from_pretrained(bundle_dir, trust_remote_code=True)`.
    - Assert FP32 `max |Δlogits| < 1e-3` (and `mtp_logits < 1e-3`) on BOTH packed multi-doc text AND raw-image multimodal inputs; assert BF16 `max |Δlogits| < 1e-2` on BOTH text AND multimodal inputs!
  - `test_export_parity_all_modes_tied_and_untied`: verify exact export & FP32 parity `< 1e-3` across `dense`, `gqa_moe`, and untied `hybrid_moe` (`tie_embeddings=False`, `mtp.num_steps=1`).
  - `test_converter_rejects_unmapped_or_missing_weights_and_cli_export`: verify strict key-coverage `ValueError` on corrupted/missing parameter keys, and test `scripts/export_hf.py` CLI end-to-end with `--verify`.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_export_parity.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `converter.py`, `verify.py`, and `scripts/export_hf.py`**
  - Ensure `export_from_params` copies `configuration_lumen.py` and `modeling_lumen.py` into `output_dir` and writes `config.json` with `auto_map`.
  - Use `torch_dtype` consistent with `dtype` when loading back for BF16 parity check.

- [ ] **Step 4: Run verification & commit**
  Run: `uv run --no-sync pytest tests/test_export_parity.py -v; uv run --no-sync ruff check --no-cache src tests scripts; uv run --no-sync pyright src tests scripts`
  ```powershell
  git add src/lumen/export/converter.py src/lumen/export/verify.py src/lumen/export/__init__.py scripts/export_hf.py tests/test_export_parity.py
  git commit -m "feat(m3): add JAX Orbax to SafeTensors HF exporter and FP32/BF16 parity verifier"
  ```

---

### Task 4: Eval Core Framework + `lm-evaluation-harness` & `VLMEvalKit` Wrappers

**Files:**
- Create: `src/lumen/eval/__init__.py`
- Create: `src/lumen/eval/base.py`
- Create: `src/lumen/eval/lm_harness.py`
- Create: `src/lumen/eval/vlm_eval.py`
- Test: `tests/test_eval_core_and_lm_vlm.py`

**Interfaces:**
- Consumes: `LumenTokenizer` (`lumen.tokenizer.bpe`), `preprocess_image` (`lumen.model.vision`), exported HF bundle (`AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)`).
- Produces:
  - `EvalTaskResult(suite: str, task: str, metrics: dict[str, float], num_samples: int, details: list[dict[str, Any]] = field(default_factory=list))`
  - `EvalSuiteReport(model_dir: str, results: list[EvalTaskResult], summary_metrics: dict[str, float])` with `to_dict()` / `save_json(path)` / `to_markdown()`.
  - `EvalAdapter(Protocol)`: `name: str`, `evaluate(self, evaluator: LumenTorchEvaluator, *, smoke: bool = False) -> list[EvalTaskResult]`.
  - `LumenTorchEvaluator`:
    - `from_pretrained(model_dir: Path, tokenizer_path: Path, *, device: str = "cpu", dtype: Literal["float32", "bfloat16"] = "float32") -> LumenTorchEvaluator`
    - `loglikelihood(self, context: str, continuation: str) -> tuple[float, bool]` (returns `(sum_logprob, is_greedy)`)
    - `loglikelihood_rolling(self, text: str) -> float`
    - `generate(self, prompt: str, *, max_new_tokens: int = 64, stop: Sequence[str] = (), images: Sequence[np.ndarray] = ()) -> str`: builds 1D or multimodal 2D-MRoPE inputs (using `preprocess_image`, `<|img_start|>`, `<|img_row_break|>`, `<|img_end|>`) and runs `model.generate_greedy(...)`, truncating at any `stop` sequence.
  - `LumenLMHarnessAdapter`: implements `lm-evaluation-harness` `LM` methods (`loglikelihood(requests)`, `loglikelihood_rolling(requests)`, `generate_until(requests)`), `build_lm_eval_cli_command(model_dir, tasks, output_path)` (passing `trust_remote_code=True`), and `evaluate(evaluator, smoke=True)` covering multiple-choice loglikelihood (ARC-C/MMLU-Pro style) + generative math (GSM8K style).
  - `LumenVLMEvalAdapter`: implements `VLMEvalKit`-compatible `generate_inner(message: Sequence[dict[str, Any]], dataset: str | None = None) -> str` (accepting text + numpy RGB / image path entries) and `evaluate(evaluator, smoke=True)` covering DocVQA / ChartQA / OCRBench / MMMU-style smoke items.

- [ ] **Step 1: Write failing tests in `tests/test_eval_core_and_lm_vlm.py`**
  - `test_lm_harness_loglikelihood_rolling_and_generate_until`: export tiny bundle, verify `LumenTorchEvaluator.loglikelihood` matches manual `F.log_softmax` calculation to `< 1e-5`, verify `is_greedy`, `loglikelihood_rolling`, `generate_until` stop-string truncation, `build_lm_eval_cli_command` flags (`trust_remote_code=True`), and `LumenLMHarnessAdapter.evaluate(..., smoke=True)`.
  - `test_vlm_eval_arbitrary_aspect_ratios` (Review Focus #5a): test `LumenVLMEvalAdapter.generate_inner` and `evaluate(..., smoke=True)` on landscape (`64×128`), portrait (`128×64`), and odd-dimension (`45×73`) RGB images, verifying aligned `is_vision`, `vision_slot_indices`, 2D `pos_ids`, and finite non-crashing outputs.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_eval_core_and_lm_vlm.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `base.py`, `lm_harness.py`, `vlm_eval.py`, `__init__.py`**
  - Support image paths in `VLMEvalKit` messages cleanly (accepting `np.ndarray` directly, `.npy` files, or PNG/JPEG via lazy `PIL.Image` import if installed).

- [ ] **Step 4: Run verification & commit**
  Run: `uv run --no-sync pytest tests/test_eval_core_and_lm_vlm.py -v; uv run --no-sync ruff check --no-cache src tests scripts; uv run --no-sync pyright src tests scripts`
  ```powershell
  git add src/lumen/eval tests/test_eval_core_and_lm_vlm.py
  git commit -m "feat(m3): add eval core framework and lm-evaluation-harness / VLMEvalKit adapters"
  ```

---

### Task 5: Specialized Eval Wrappers (`LiveCodeBench`, `BFCL`, `Design2Code`, `RULER`)

**Files:**
- Create: `src/lumen/eval/code_eval.py`
- Create: `src/lumen/eval/bfcl_eval.py`
- Create: `src/lumen/eval/design2code_eval.py`
- Create: `src/lumen/eval/ruler_eval.py`
- Test: `tests/test_eval_specialized.py`

**Interfaces:**
- Consumes: `EvalAdapter`, `EvalTaskResult`, `LumenTorchEvaluator` (`lumen.eval.base`), stdlib (`subprocess`, `json`, `html.parser`, `xml.etree.ElementTree`, `re`, `tempfile`).
- Produces:
  - `LiveCodeBenchAdapter(problems=..., timeout_s: float = 5.0)`:
    - `extract_python_code(text: str) -> str`
    - `run_python_tests(code: str, test_code: str, timeout_s: float = 5.0) -> tuple[bool, str]` (runs `sys.executable -I` in temp dir with strict `timeout=timeout_s`, catching `TimeoutExpired` -> `(False, "timeout")`)
    - `evaluate(evaluator, smoke=False) -> list[EvalTaskResult]` (`pass_at_1`)
  - `BFCLAdapter(cases=...)`:
    - `parse_tool_calls(text: str) -> list[dict[str, Any]] | None` (extracts JSON payloads between `<|tool_call|>` blocks or raw JSON fallback; returns `None` on malformed JSON)
    - `score_tool_call(predicted, expected, *, allow_no_call: bool = False) -> tuple[float, str]` (strict function name + argument schema/value match + irrelevance/no-call check)
    - `evaluate(evaluator, smoke=False) -> list[EvalTaskResult]` (`ast_accuracy`, `irrelevance_accuracy`)
  - `Design2CodeAdapter(cases=..., visual_scorer: Callable[[str, str], float] | None = None)`:
    - `extract_markup(text: str) -> str` (HTML/CSS/React/SVG fenced block extraction)
    - `compute_dom_similarity(pred_html: str, ref_html: str) -> dict[str, float]` (`tag_f1`, `text_f1`, `svg_valid`, `structural_score`, using stdlib `HTMLParser` without crashing on malformed tags)
    - `evaluate(evaluator, smoke=False) -> list[EvalTaskResult]` (integrates optional `visual_scorer` hook when headless browser rendering is enabled in M5+)
  - `RULERAdapter(context_lengths: Sequence[int] = (256, 512), num_samples_per_len: int = 2, seed: int = 0)`:
    - `build_needle_prompt(tokenizer, target_tokens: int, needle_key: str, needle_value: str, depth_fraction: float) -> str` (guarantees encoded prompt fits within `target_tokens` and preserves exact needle at requested depth)
    - `evaluate(evaluator, smoke=False) -> list[EvalTaskResult]` (`needle_recall` per context length)

- [ ] **Step 1: Write failing tests in `tests/test_eval_specialized.py`**
  - `test_specialized_scorers_oracle_perfect_and_zero`: verify `1.0` on valid oracle outputs and `0.0` on wrong outputs for all 4 adapters (`LiveCodeBench`, `BFCL`, `Design2Code`, `RULER`).
  - `test_eval_wrappers_handle_malformed_outputs_and_timeouts` (Review Focus #4):
    - `LiveCodeBenchAdapter.run_python_tests("while True: pass", "", timeout_s=0.3)` returns `(False, "timeout")` cleanly without hanging; syntax error returns `(False, ...)`.
    - `BFCLAdapter.parse_tool_calls("<|tool_call|>{bad json") -> None` and `score_tool_call` -> `0.0`.
    - `Design2CodeAdapter.compute_dom_similarity("<div><span>unclosed", "<div>ok</div>")` returns finite score in `[0, 1]` without raising.
  - `test_ruler_needle_placement_and_context_bounds` (Review Focus #5b): verify `build_needle_prompt` respects `target_tokens` budget and places the needle accurately near `depth_fraction` (`0.1`, `0.5`, `0.9`).
  - `test_all_four_specialized_adapters_smoke_on_exported_model`: run all 4 adapters with `smoke=True` on a real exported `LumenTorchEvaluator`.

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_eval_specialized.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `code_eval.py`, `bfcl_eval.py`, `design2code_eval.py`, `ruler_eval.py`**
  - Use `sys.executable` with `-I` (isolated mode) and explicit `timeout` in `LiveCodeBenchAdapter` so subprocesses run inside Windows sandbox cleanly.

- [ ] **Step 4: Run verification & commit**
  Run: `uv run --no-sync pytest tests/test_eval_specialized.py -v; uv run --no-sync ruff check --no-cache src tests scripts; uv run --no-sync pyright src tests scripts`
  ```powershell
  git add src/lumen/eval/code_eval.py src/lumen/eval/bfcl_eval.py src/lumen/eval/design2code_eval.py src/lumen/eval/ruler_eval.py tests/test_eval_specialized.py
  git commit -m "feat(m3): add LiveCodeBench, BFCL, Design2Code, and RULER eval wrappers"
  ```

---

### Task 6: Unified Eval CLI (`scripts/run_eval.py`) & End-to-End Export-to-Eval Smoke Test

**Files:**
- Create: `src/lumen/eval/suite.py`
- Modify: `src/lumen/eval/__init__.py`
- Create: `scripts/run_eval.py`
- Test: `tests/test_eval_suite_e2e.py`

**Interfaces:**
- Consumes: All 6 adapters (`LumenLMHarnessAdapter`, `LumenVLMEvalAdapter`, `LiveCodeBenchAdapter`, `BFCLAdapter`, `Design2CodeAdapter`, `RULERAdapter`), `LumenTorchEvaluator`, `EvalSuiteReport`.
- Produces:
  - `ALL_SUITES: tuple[str, ...] = ("lm_harness", "vlm_eval", "livecodebench", "bfcl", "design2code", "ruler")`
  - `EvalSuiteConfig(model_dir: Path, tokenizer_path: Path, suites: tuple[str, ...] = ALL_SUITES, device: str = "cpu", dtype: Literal["float32", "bfloat16"] = "float32", smoke: bool = False, output_json: Path | None = None, output_markdown: Path | None = None)`
  - `run_eval_suite(cfg: EvalSuiteConfig) -> EvalSuiteReport`
  - `scripts/run_eval.py`: CLI entrypoint (`--model-dir`, `--tokenizer`, `--suites`, `--device`, `--dtype`, `--smoke`, `--output-json`, `--output-markdown`).

- [ ] **Step 1: Write failing test in `tests/test_eval_suite_e2e.py`**
  - `test_end_to_end_train_orbax_export_parity_and_all_6_eval_suites`:
    1. Train a tiny `LumenTokenizer` and a tiny `hybrid_moe` JAX `LumenModel` for 2 steps with `make_train_step`.
    2. Save an Orbax checkpoint via `LumenCheckpointer`.
    3. Export to an HF bundle via `export_from_orbax_checkpoint`.
    4. Verify JAX vs PyTorch FP32 (`< 1e-3`) and BF16 (`< 1e-2`) logit parity via `verify_exported_hf_bundle`.
    5. Run `scripts/run_eval.py` (`main([...])`) with `--smoke` across ALL 6 suites (`lm_harness`, `vlm_eval`, `livecodebench`, `bfcl`, `design2code`, `ruler`).
    6. Assert JSON and Markdown reports are written, contain all 6 suites with finite metrics, and exit cleanly!

- [ ] **Step 2: Run test to verify failure**
  Run: `uv run --no-sync pytest tests/test_eval_suite_e2e.py -v`
  Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/lumen/eval/suite.py`, update `src/lumen/eval/__init__.py`, and create `scripts/run_eval.py`**

- [ ] **Step 4: Run full Milestone 3 verification suite**
  Run: `uv run --no-sync pytest -v; uv run --no-sync ruff check --no-cache src tests scripts; uv run --no-sync pyright src tests scripts`
  Expected: All M1 + M2 + M3 tests PASS, 0 ruff errors, 0 pyright errors.

- [ ] **Step 5: Commit**
  ```powershell
  git add src/lumen/eval/suite.py src/lumen/eval/__init__.py scripts/run_eval.py tests/test_eval_suite_e2e.py
  git commit -m "feat(m3): add unified eval suite runner CLI and end-to-end export-to-eval smoke test"
  ```
