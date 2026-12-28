# LUMEN Milestone 1 — Core Architecture & Local Training Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the complete, config-driven `LUMEN` Flax NNX model (64K byte-level BPE tokenizer, NaViT Conv2D + 2×2 pixel-shuffle Vision Stem, 1D/2D MRoPE, 3:1 Gated DeltaNet + GQA 4:1 hybrid, DeepSeek-V3 aux-loss-free MoT MoE, MTP `k=2`), hybrid Muon+AdamW+μP optimizer, WSD schedule, and deterministic local training step across Rung 0–3 plus equal-FLOP baseline configs.

**Architecture:** Single config-driven Flax NNX codebase supporting `hybrid_moe`, `dense`, and `gqa_moe` modes via YAML/dataclass configuration, with a pure JAX/XLA portable reference path verified on CPU and clean module seams for TPU Pallas kernels in Milestone 2.

**Tech Stack:** Python 3.11+ (`uv`), `jax` (CPU default; `[tpu]` extra for Kaggle/TRC), `flax` (NNX), `optax`, `tokenizers`, `pyyaml`, `numpy`, `pytest`, `ruff`, `pyright`.

**Spec:** `docs/superpowers/specs/2026-12-28-lumen-4b-multimodal-design.md`

## Global Constraints

- 100% random initialization of all weights (no pretrained checkpoints anywhere in model, vision stem, or tokenizer).
- Language/scope v1: English + code + HTML/CSS/React/SVG + tool-call markup; `vocab_size = 65,536` (multiple of 128 for TPU XLA).
- Special tokens: `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|img_start|>`, `<|img_row_break|>`, `<|img_end|>`, `<|think|>`, `<|/think|>`, `<|tool_call|>`, `<|tool_result|>`.
- 3:1 Hybrid skeleton: Layer 0 = `GatedDeltaNet` + Dense SwiGLU FFN; Layers `1..L-1` repeat 3 `GatedDeltaNet` : 1 `GQAAttention` (4:1 Q:KV ratio, RMSNorm QK-Norm, 1D/2D MRoPE).
- Fine-grained MoE: DeepSeek-V3 sigmoid gating + aux-loss-free per-expert bias updated strictly outside backprop (`b_i <- b_i + gamma * sign(mean_c - c_i)`), optional z-loss `1e-4`; modality-aware `E_shared_text`, `E_shared_vision`, `W_router_text`, `W_router_vision` selected by static `is_vision` mask (no dynamic XLA branching).
- Native Vision Stem: NaViT aspect-preserving resize/pad to multiples of `32` (`patch_size=16`, `merge_size=2`), 2-layer Conv2D (`3 -> d/4 -> d`, stride `16×16`) + mandatory `2×2` pixel-shuffle merger (effective stride `32×32`), hard cap `<= 1024` merged visual tokens per image.
- MTP: `k = 2` (predicts `t+1` and `t+2`), auxiliary loss weight `λ = 0.3`.
- Scaling ladder parameter targets: Rung 0 `~145M` (`~28M` non-emb active), Rung 1 `~525M` (`~150M` non-emb active), Rung 2 `~1.26B` (`~285M` non-emb active), Rung 3 `~4.04B` (`~0.93B` non-emb active).
- Optimizer: hybrid Muon (2D matrices of hidden layers only) + AdamW (embeddings, `lm_head`, routers, `RMSNorm`, 1D/2D convs) + μP width scaling + WSD LR schedule.
- Permissive open-source dependencies only (`Apache 2.0 / MIT / BSD`); local Windows dev runs commands via `uv run ...`.
- **Non-Goals for Milestone 1:** No real dataset downloading/streaming, no `StorageBackend` (HF Hub/Kaggle/GCS), no Kaggle 12h runner, no Pallas TPU kernels, no HF PyTorch exporter, no Stage 3 distillation or Stage 4 RLVR.

## Review Focus

1. **Gated DeltaNet chunked-vs-recurrent divergence or causal leak:** numerical mismatch or future-token leakage in the parallel WY-chunked formulation → pinned by `test_chunked_matches_recurrent` and `test_deltanet_strictly_causal` in Task 5.
2. **MoE router bias `b_i` leaking into backprop gradients or failing to rebalance skewed loads:** `router_bias` must have exact zero grad and `update_router_biases` must lower load CV → pinned by `test_router_bias_zero_grad` and `test_update_router_biases_rebalances` in Task 6.
3. **Stage 1 text-only batches (`is_vision` all False) updating vision weights or producing NaNs:** `E_shared_vision` and `W_router_vision` must have exact zero grad and finite loss when no vision tokens exist → pinned by `test_text_only_zero_vision_grads` (Task 6) and `test_train_step_text_only_leaves_vision_untouched` (Task 8).
4. **Odd/huge image aspect ratios overflowing 1024 visual tokens or desyncing 2D/1D MRoPE positions:** `preprocess_image` must cap merged tokens `<= 1024`, preserve aspect ratio, and pad to `32`-multiples with exact `(row, col)` coordinates → pinned by `test_preprocess_odd_and_huge_images` in Task 3.
5. **Muon mistakenly applied to embeddings/`lm_head`/routers/norms/convs (both tied and untied):** `partition_muon_adamw` must route every non-hidden-2D leaf to `"adamw"` → pinned by `test_partition_muon_adamw_tied_and_untied` in Task 8.

---

## File Structure

- `pyproject.toml` — `uv` project config, dependencies, `[tpu]` extra, `pytest`/`ruff`/`pyright` settings.
- `.gitignore` — ignores `.venv/`, caches, checkpoints, local tokenizer/data artifacts.
- `configs/rung0_145m.yaml` — Rung 0 (`~145M`, 12L, `d=512`, tied) config.
- `configs/rung1_525m.yaml` — Rung 1 (`~525M`, 16L, `d=1024`, tied) config.
- `configs/rung2_1_26b.yaml` — Rung 2 (`~1.26B`, 20L, `d=1280`, untied) config.
- `configs/rung3_4b.yaml` — Rung 3 (`~4.04B`, 28L, `d=2048`, untied) config.
- `configs/baseline_rung0_dense.yaml` — equal-active-FLOP Dense Transformer baseline at Rung 0.
- `configs/baseline_rung0_gqa_moe.yaml` — equal-active-FLOP pure GQA-MoE baseline at Rung 0.
- `src/lumen/__init__.py` — package root.
- `src/lumen/config.py` — typed config dataclasses, validation, YAML loader, analytical parameter counter.
- `src/lumen/tokenizer/__init__.py` & `src/lumen/tokenizer/bpe.py` — from-scratch 64K byte-level BPE tokenizer wrapper.
- `src/lumen/model/__init__.py` — model package exports.
- `src/lumen/model/norm.py` — `RMSNorm`.
- `src/lumen/model/rope.py` — 1D/2D `MRoPE` rotary embedding helper.
- `src/lumen/model/vision.py` — NaViT aspect-preserving preprocessor and `NativeVisionStem` (Conv2D + 2×2 pixel-shuffle merger).
- `src/lumen/model/gqa.py` — `GQAAttention` (4:1 GQA + QK-Norm + MRoPE + packed `doc_ids` causal mask).
- `src/lumen/model/deltanet.py` — `GatedDeltaNet` (Depthwise Conv1D `k=4`, L2 Q/K norm, recurrent reference & WY-chunked parallel scan).
- `src/lumen/model/moe.py` — `SwiGLU`, `ModalityAwareMoE` (DeepSeek-V3 aux-loss-free + MoT static `is_vision`), `update_router_biases`.
- `src/lumen/model/mtp.py` — `MTPHead` (`k=2` next-token predictor).
- `src/lumen/model/lumen.py` — `LumenBlock`, `LumenModel`, `compute_lumen_loss`.
- `src/lumen/train/__init__.py` — training package exports.
- `src/lumen/train/schedule.py` — `WSD` (Warmup → Stable → Decay) learning-rate schedule.
- `src/lumen/train/optimizer.py` — `newton_schulz_5`, `partition_muon_adamw`, hybrid `Muon + AdamW` with μP scaling.
- `src/lumen/train/step.py` — JIT-compiled deterministic `train_step` with out-of-graph router bias updates.
- `tests/test_*.py` — unit, parity, invariant, and smoke-overfit tests covering every task and Review Focus item.

---

### Task 1: Project Scaffolding, `LumenConfig`, Scaling-Ladder YAML Configs & Parameter Counter

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/lumen/__init__.py`, `src/lumen/config.py`
- Create: `configs/rung0_145m.yaml`, `configs/rung1_525m.yaml`, `configs/rung2_1_26b.yaml`, `configs/rung3_4b.yaml`, `configs/baseline_rung0_dense.yaml`, `configs/baseline_rung0_gqa_moe.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `ArchitectureMode = Literal["hybrid_moe", "dense", "gqa_moe"]`
  - Dataclasses: `VisionConfig`, `MoEConfig`, `DeltaNetConfig`, `AttentionConfig`, `MTPConfig`, `WSDConfig`, `OptimizerConfig`, `LumenConfig` (frozen dataclasses with `validate() -> None` called in `__post_init__`)
  - `ParamReport(total: int, active_total: int, active_non_emb: int, embeddings: int, vision_stem: int, mtp: int)`
  - `load_config(path: Path) -> LumenConfig`
  - `count_parameters(cfg: LumenConfig) -> ParamReport`

- [ ] **Step 1: Initialize `pyproject.toml`, `.gitignore`, `src/lumen/__init__.py`, and sync `uv` env**

Configure Python `>=3.11`, dependencies (`jax`, `flax`, `optax`, `tokenizers`, `pyyaml`, `numpy`), optional extra `tpu = ["jax[tpu]"]`, dev group (`pytest`, `ruff`, `pyright`), `[tool.pytest.ini_options] testpaths = ["tests"]`, `[tool.ruff] line-length = 100`, `[tool.pyright] typeCheckingMode = "standard"`, and `src` layout. Run `git init` and `uv sync --dev`.

- [ ] **Step 2: Write failing tests in `tests/test_config.py`**

```python
def test_scaling_ladder_parameter_budgets():
    expected = {
        "configs/rung0_145m.yaml": (145e6, 28e6),
        "configs/rung1_525m.yaml": (525e6, 150e6),
        "configs/rung2_1_26b.yaml": (1.26e9, 285e6),
        "configs/rung3_4b.yaml": (4.04e9, 0.93e9),
    }
    for path, (exp_total, exp_active_non_emb) in expected.items():
        cfg = load_config(Path(path))
        report = count_parameters(cfg)
        assert 0.90 * exp_total <= report.total <= 1.10 * exp_total
        assert 0.85 * exp_active_non_emb <= report.active_non_emb <= 1.15 * exp_active_non_emb

def test_baselines_load_and_validate():
    for path in ("configs/baseline_rung0_dense.yaml", "configs/baseline_rung0_gqa_moe.yaml"):
        cfg = load_config(Path(path))
        assert count_parameters(cfg).total > 0

def test_validation_rejects_bad_vocab_and_gqa():
    with pytest.raises(ValueError, match="vocab_size"):
        LumenConfig(vocab_size=65000)
    with pytest.raises(ValueError, match="num_kv_heads"):
        LumenConfig(attention=AttentionConfig(num_heads=8, num_kv_heads=3))
```

- [ ] **Step 3: Run tests to verify failure**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'lumen.config'`)

- [ ] **Step 4: Implement `src/lumen/config.py` and the 6 YAML configs**

Exact validation rules in `LumenConfig.__post_init__`: `vocab_size % 128 == 0`, `d_model % attention.num_heads == 0`, `attention.num_heads % attention.num_kv_heads == 0`, `num_layers >= 4` for `hybrid_moe`, `moe.top_k <= moe.num_routed_experts`. `count_parameters(cfg)` analytically sums embeddings (tied vs untied), Layer 0 dense FFN, MoE routed + `shared_text` + `shared_vision` + dual routers on layers `1..L-1`, DeltaNet/GQA mixers, RMSNorms, Conv2D Vision Stem, and MTP head. Populate the 6 YAML files with exact spec values (Rung 0: 12L `d=512`, Rung 1: 16L `d=1024`, Rung 2: 20L `d=1280` untied, Rung 3: 28L `d=2048` untied; `gqa_interval=4`, `vision.patch_size=16`, `vision.merge_size=2`, `vision.max_tokens=1024`, `mtp.num_steps=2`, `mtp.loss_weight=0.3`).

- [ ] **Step 5: Run verification & commit**

Run: `uv run pytest tests/test_config.py -v; uv run ruff check .; uv run pyright`
Expected: PASS (all 3 green)
Commit: `git add pyproject.toml .gitignore src/lumen/__init__.py src/lumen/config.py configs/ tests/test_config.py && git commit -m "feat: scaffold LUMEN config system and scaling ladder"`

---

### Task 2: From-Scratch 64K Byte-Level BPE Tokenizer (`LumenTokenizer`)

**Files:**
- Create: `src/lumen/tokenizer/__init__.py`, `src/lumen/tokenizer/bpe.py`
- Test: `tests/test_tokenizer.py`

**Interfaces:**
- Consumes: `LumenConfig.vocab_size` (optional default `65_536`).
- Produces:
  - `SPECIAL_TOKENS: tuple[str, ...]` = `("<|bos|>", "<|eos|>", "<|pad|>", "<|img_start|>", "<|img_row_break|>", "<|img_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|tool_result|>")`
  - `train_bpe_tokenizer(texts: Iterable[str], vocab_size: int = 65_536, save_path: Path | None = None) -> LumenTokenizer`
  - `LumenTokenizer.from_file(path: Path) -> LumenTokenizer`
  - `.vocab_size -> int`, `.special_token_id(token: str) -> int`
  - `.encode(text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]`
  - `.decode(ids: Sequence[int], skip_special_tokens: bool = False) -> str`

- [ ] **Step 1: Write failing tests in `tests/test_tokenizer.py`**

```python
def test_roundtrip_and_special_tokens_atomic(tmp_path: Path):
    corpus = [
        "def solve(x: int) -> int:\n    return x * x\n",
        '<div class="card"><svg viewBox="0 0 10 10"></svg></div>',
        "Reasoning about UI layout and agentic tool calls in English.",
    ] * 50
    tok = train_bpe_tokenizer(corpus, vocab_size=512, save_path=tmp_path / "tok.json")
    sample = "<|think|>plan<|/think|><|tool_call|>{}<|tool_result|><|img_start|><|img_row_break|><|img_end|>"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.special_token_id("<|bos|>")
    assert ids[-1] == tok.special_token_id("<|eos|>")
    for st in SPECIAL_TOKENS[2:]:
        if st in sample:
            assert tok.special_token_id(st) in ids
    reloaded = LumenTokenizer.from_file(tmp_path / "tok.json")
    assert reloaded.encode(sample) == tok.encode(sample)
    assert reloaded.decode(ids, skip_special_tokens=False).endswith("<|eos|>")
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_tokenizer.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'lumen.tokenizer'`)

- [ ] **Step 3: Implement `src/lumen/tokenizer/bpe.py` and `__init__.py`**

Wrap HuggingFace `tokenizers.Tokenizer(BPE())` with `ByteLevel` pre-tokenizer & decoder, `AddedToken(..., special=True)` for `SPECIAL_TOKENS`, and `BpeTrainer(vocab_size=vocab_size, special_tokens=list(SPECIAL_TOKENS), initial_alphabet=ByteLevel.alphabet())`. Validate `vocab_size >= 256 + len(SPECIAL_TOKENS)`.

- [ ] **Step 4: Run verification & commit**

Run: `uv run pytest tests/test_tokenizer.py -v; uv run ruff check .; uv run pyright`
Expected: PASS
Commit: `git add src/lumen/tokenizer/ tests/test_tokenizer.py && git commit -m "feat: add from-scratch byte-level BPE tokenizer"`

---

### Task 3: `RMSNorm`, 1D/2D `MRoPE` & Native Early-Fusion `NativeVisionStem`

**Files:**
- Create: `src/lumen/model/__init__.py`, `src/lumen/model/norm.py`, `src/lumen/model/rope.py`, `src/lumen/model/vision.py`
- Test: `tests/test_rope_and_vision.py`

**Interfaces:**
- Consumes: `LumenConfig`, `VisionConfig` from `lumen.config`.
- Produces:
  - `RMSNorm(dim: int, eps: float = 1e-6, *, rngs: nnx.Rngs)` with `__call__(self, x: jax.Array) -> jax.Array`
  - `apply_mrope(q: jax.Array, k: jax.Array, pos_ids: jax.Array, theta: float = 10000.0) -> tuple[jax.Array, jax.Array]` — `q, k`: `(B, T, H, D)` with even `D % 4 == 0`; `pos_ids`: `(B, T, 2)` (`(t, t)` for text, `(row, col)` for vision; first half of `D` rotated by `pos_ids[..., 0]`, second half by `pos_ids[..., 1]`)
  - `PreprocessedImage(pixels: jax.Array, grid_hw: tuple[int, int], token_coords: jax.Array)`
  - `preprocess_image(image_hwc: np.ndarray, patch_size: int = 16, merge_size: int = 2, max_tokens: int = 1024) -> PreprocessedImage`
  - `NativeVisionStem(cfg: LumenConfig, *, rngs: nnx.Rngs)` with `__call__(self, pixels: jax.Array) -> jax.Array` returning `(grid_h * grid_w, d_model)`

- [ ] **Step 1: Write failing tests in `tests/test_rope_and_vision.py` (includes Review Focus #4)**

```python
def test_rmsnorm_unit_rms():
    norm = RMSNorm(64, rngs=nnx.Rngs(0))
    y = norm(jax.random.normal(jax.random.key(1), (2, 10, 64)) * 7.0)
    rms = jnp.sqrt(jnp.mean(y**2, axis=-1))
    assert jnp.allclose(rms, 1.0, atol=1e-4)

def test_mrope_norm_preserving_and_relative_2d():
    q = jax.random.normal(jax.random.key(0), (1, 4, 2, 16))
    k = jax.random.normal(jax.random.key(1), (1, 4, 2, 16))
    p1 = jnp.array([[[0, 0], [0, 1], [2, 3], [5, 5]]])
    p2 = p1 + jnp.array([[[7, 11]]])
    q1, k1 = apply_mrope(q, k, p1)
    q2, k2 = apply_mrope(q, k, p2)
    assert jnp.allclose(jnp.linalg.norm(q1, axis=-1), jnp.linalg.norm(q, axis=-1), atol=1e-4)
    assert jnp.allclose(jnp.einsum("bthd,bshd->bhts", q1, k1), jnp.einsum("bthd,bshd->bhts", q2, k2), atol=1e-4)

def test_preprocess_odd_and_huge_images():  # Review Focus #4
    for h, w in [(333, 777), (4096, 2048), (128, 128), (1024, 1024)]:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        out = preprocess_image(img, patch_size=16, merge_size=2, max_tokens=1024)
        ph, pw = out.pixels.shape[:2]
        assert ph % 32 == 0 and pw % 32 == 0
        gh, gw = out.grid_hw
        assert gh == ph // 32 and gw == pw // 32
        assert gh * gw <= 1024
        assert out.token_coords.shape == (gh * gw, 2)
        orig_ratio, new_ratio = w / h, pw / ph
        assert abs(orig_ratio - new_ratio) / orig_ratio < 0.25

def test_native_vision_stem_shape_and_grad():
    cfg = LumenConfig(d_model=128, num_layers=4)
    stem = NativeVisionStem(cfg, rngs=nnx.Rngs(0))
    pre = preprocess_image(np.ones((256, 512, 3), dtype=np.uint8), max_tokens=1024)
    out = stem(pre.pixels)
    assert out.shape == (pre.grid_hw[0] * pre.grid_hw[1], cfg.d_model)
    assert jnp.isfinite(out).all()
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_rope_and_vision.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `norm.py`, `rope.py`, `vision.py`, and `model/__init__.py`**

`RMSNorm` computes variance in float32 and casts back to input dtype. `apply_mrope` splits `D` into two halves for `(row, col)` angles and rotates adjacent even/odd pairs. `preprocess_image` scales down proportionally when `(ceil(H/32)*ceil(W/32)) > max_tokens`, pads to multiples of `patch_size * merge_size` (`32`), normalizes pixels to `[-1, 1]`, and emits `(row, col)` meshgrid coords. `NativeVisionStem` uses two `nnx.Conv` layers (`3 -> d/4` stride `4`, `d/4 -> d` stride `4`; total stride `16×16`), rearranges `2×2` patches into `4*d` followed by linear projection to `d_model`, and applies `RMSNorm`.

- [ ] **Step 4: Run verification & commit**

Run: `uv run pytest tests/test_rope_and_vision.py -v; uv run ruff check .; uv run pyright`
Expected: PASS
Commit: `git add src/lumen/model/ tests/test_rope_and_vision.py && git commit -m "feat: add RMSNorm, 1D/2D MRoPE, and NaViT Conv2D vision stem"`

---

### Task 4: `GQAAttention` (4:1 GQA + QK-Norm + MRoPE + Packed-Document Causal Mask)

**Files:**
- Create: `src/lumen/model/gqa.py`
- Test: `tests/test_gqa.py`

**Interfaces:**
- Consumes: `LumenConfig`, `RMSNorm`, `apply_mrope`.
- Produces:
  - `GQAAttention(cfg: LumenConfig, *, rngs: nnx.Rngs)` with `__call__(self, x: jax.Array, pos_ids: jax.Array, doc_ids: jax.Array | None = None) -> jax.Array`

- [ ] **Step 1: Write failing tests in `tests/test_gqa.py`**

```python
def test_gqa_shape_and_causality():
    cfg = LumenConfig(d_model=128, num_layers=4, attention=AttentionConfig(num_heads=8, num_kv_heads=2))
    attn = GQAAttention(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 16, 128))
    pos = jnp.broadcast_to(jnp.arange(16)[None, :, None], (2, 16, 2))
    y1 = attn(x, pos)
    assert y1.shape == x.shape
    x_perturbed = x.at[:, 10:, :].add(5.0)
    y2 = attn(x_perturbed, pos)
    assert jnp.allclose(y1[:, :10, :], y2[:, :10, :], atol=1e-5)

def test_gqa_packed_doc_isolation():
    cfg = LumenConfig(d_model=128, num_layers=4, attention=AttentionConfig(num_heads=8, num_kv_heads=2))
    attn = GQAAttention(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (1, 12, 128))
    pos = jnp.broadcast_to(jnp.arange(12)[None, :, None], (1, 12, 2))
    doc_ids = jnp.array([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]])
    y1 = attn(x, pos, doc_ids=doc_ids)
    x_doc0_changed = x.at[:, :6, :].add(10.0)
    y2 = attn(x_doc0_changed, pos, doc_ids=doc_ids)
    assert jnp.allclose(y1[:, 6:, :], y2[:, 6:, :], atol=1e-5)
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_gqa.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `src/lumen/model/gqa.py`**

Bias-free `q_proj`, `k_proj`, `v_proj`, `o_proj`; `RMSNorm` applied per-head to `q` and `k` (QK-Norm); `apply_mrope(q, k, pos_ids, theta=cfg.attention.rope_theta)`; repeat KV heads `num_heads // num_kv_heads`; causal boolean mask intersected with `doc_ids[:, :, None] == doc_ids[:, None, :]` when `doc_ids` is provided; float32 softmax stability.

- [ ] **Step 4: Run verification & commit**

Run: `uv run pytest tests/test_gqa.py -v; uv run ruff check .; uv run pyright`
Expected: PASS
Commit: `git add src/lumen/model/gqa.py tests/test_gqa.py && git commit -m "feat: add GQA attention with QK-Norm, MRoPE, and doc masking"`

---

### Task 5: `GatedDeltaNet` (Depthwise Conv1D `k=4`, L2 Q/K Norm, Recurrent & Chunked WY Scan)

**Files:**
- Create: `src/lumen/model/deltanet.py`
- Test: `tests/test_deltanet.py`

**Interfaces:**
- Consumes: `LumenConfig`, `RMSNorm`.
- Produces:
  - `gated_deltanet_recurrent(q: jax.Array, k: jax.Array, v: jax.Array, alpha: jax.Array, beta: jax.Array, doc_ids: jax.Array | None = None) -> jax.Array` — `q, k, v`: `(B, T, H, D)`, `alpha, beta`: `(B, T, H)` in `(0, 1]`
  - `gated_deltanet_chunked(q: jax.Array, k: jax.Array, v: jax.Array, alpha: jax.Array, beta: jax.Array, chunk_size: int = 64, doc_ids: jax.Array | None = None) -> jax.Array`
  - `GatedDeltaNet(cfg: LumenConfig, *, rngs: nnx.Rngs)` with `__call__(self, x: jax.Array, doc_ids: jax.Array | None = None) -> jax.Array`

**Recurrence spec (exact):**
$$S_t = \alpha_t S_{t-1} (I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t$$
When `doc_ids` changes (`doc_ids[t] != doc_ids[t-1]`), reset $S_{t-1} = 0$ before step $t$. In `gated_deltanet_chunked`, pad `T` to a multiple of `chunk_size`, use the WY / block-triangular solve inside each chunk with cumulative decay `g_t = cumsum(log(alpha_t))` (resetting segments at document boundaries by setting `alpha_t = 0` at `doc_ids` transitions) and carry state `S` across chunks via `jax.lax.scan`, then slice back to `T`.

- [ ] **Step 1: Write failing tests in `tests/test_deltanet.py` (includes Review Focus #1)**

```python
def test_chunked_matches_recurrent():  # Review Focus #1
    keys = jax.random.split(jax.random.key(0), 5)
    b, t, h, d = 2, 48, 4, 16
    q = jax.random.normal(keys[0], (b, t, h, d))
    q = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
    k = jax.random.normal(keys[1], (b, t, h, d))
    k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = jax.random.normal(keys[2], (b, t, h, d))
    alpha = jax.nn.sigmoid(jax.random.normal(keys[3], (b, t, h)) + 1.5)
    beta = jax.nn.sigmoid(jax.random.normal(keys[4], (b, t, h)))
    o_rec = gated_deltanet_recurrent(q, k, v, alpha, beta)
    o_chk = gated_deltanet_chunked(q, k, v, alpha, beta, chunk_size=16)
    assert jnp.allclose(o_rec, o_chk, atol=1e-4, rtol=1e-4)

def test_deltanet_strictly_causal_and_doc_isolated():  # Review Focus #1
    cfg = LumenConfig(d_model=128, num_layers=4, deltanet=DeltaNetConfig(num_heads=4, chunk_size=16))
    layer = GatedDeltaNet(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (1, 32, 128))
    y1 = layer(x)
    y2 = layer(x.at[:, 20:, :].add(5.0))
    assert jnp.allclose(y1[:, :20, :], y2[:, :20, :], atol=1e-5)
    doc_ids = jnp.array([[0] * 16 + [1] * 16])
    d1 = layer(x, doc_ids=doc_ids)
    d2 = layer(x.at[:, :16, :].add(5.0), doc_ids=doc_ids)
    assert jnp.allclose(d1[:, 16:, :], d2[:, 16:, :], atol=1e-5)
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_deltanet.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `src/lumen/model/deltanet.py`**

`GatedDeltaNet` projects `x` to `q, k, v`, applies causal Depthwise Conv1D (`k=4`, left-padded by 3, zeroed across `doc_ids` boundaries) + SiLU, L2-normalizes `q, k`, computes `alpha = sigmoid(a_proj(x))` and `beta = sigmoid(b_proj(x))`, runs `gated_deltanet_chunked`, applies `RMSNorm`, output gate `silu(g_proj(x))`, and `o_proj`.

- [ ] **Step 4: Run verification & commit**

Run: `uv run pytest tests/test_deltanet.py -v; uv run ruff check .; uv run pyright`
Expected: PASS
Commit: `git add src/lumen/model/deltanet.py tests/test_deltanet.py && git commit -m "feat: add GatedDeltaNet with recurrent reference and chunked WY scan"`

---

### Task 6: `SwiGLU` & `ModalityAwareMoE` (DeepSeek-V3 Aux-Loss-Free + MoT Static `is_vision`)

**Files:**
- Create: `src/lumen/model/moe.py`
- Test: `tests/test_moe.py`

**Interfaces:**
- Consumes: `LumenConfig`, `MoEConfig`.
- Produces:
  - `SwiGLU(d_model: int, d_ff: int, *, rngs: nnx.Rngs)` with `__call__(self, x: jax.Array) -> jax.Array`
  - `MoEOutput(hidden: jax.Array, expert_loads: jax.Array, z_loss: jax.Array)`
  - `ModalityAwareMoE(cfg: LumenConfig, *, rngs: nnx.Rngs)` with `__call__(self, x: jax.Array, is_vision: jax.Array, router_bias: jax.Array) -> MoEOutput`
  - `update_router_biases(router_bias: jax.Array, expert_loads: jax.Array, gamma: float) -> jax.Array`

**Dispatch spec:** Static XLA-safe masks only:
- `logits = jnp.where(is_vision[..., None], self.router_vision(x), self.router_text(x))`
- `scores_raw = jax.nn.sigmoid(logits)`
- Top-k selection uses `scores_raw + jax.lax.stop_gradient(router_bias)`; combining weights gather from `scores_raw` (unbiased) and normalize to sum to 1.
- Shared output: `jnp.where(is_vision[..., None], self.shared_vision(x), self.shared_text(x))`.
- `expert_loads`: `(num_routed_experts,)` fraction of tokens selecting each expert.
- `update_router_biases`: `router_bias + gamma * jnp.sign(jnp.mean(expert_loads) - expert_loads)`.

- [ ] **Step 1: Write failing tests in `tests/test_moe.py` (includes Review Focus #2 & #3)**

```python
def test_router_bias_zero_grad_and_rebalances():  # Review Focus #2
    cfg = LumenConfig(d_model=64, num_layers=4, moe=MoEConfig(num_routed_experts=8, top_k=2, d_ff_exp=32))
    moe = ModalityAwareMoE(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 16, 64))
    is_vis = jnp.zeros((2, 16), dtype=jnp.bool_)
    bias = jnp.zeros((8,))
    grad_bias = jax.grad(lambda b: jnp.sum(moe(x, is_vis, b).hidden**2))(bias)
    assert jnp.allclose(grad_bias, 0.0)
    skewed_loads = jnp.array([0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    new_bias = update_router_biases(bias, skewed_loads, gamma=0.01)
    assert new_bias[0] < 0.0 and new_bias[2] > 0.0

def test_text_only_zero_vision_grads():  # Review Focus #3
    cfg = LumenConfig(d_model=64, num_layers=4, moe=MoEConfig(num_routed_experts=8, top_k=2, d_ff_exp=32))
    moe = ModalityAwareMoE(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 16, 64))
    is_vis = jnp.zeros((2, 16), dtype=jnp.bool_)
    bias = jnp.zeros((8,))
    def loss_fn(m: ModalityAwareMoE) -> jax.Array:
        out = m(x, is_vis, bias)
        return jnp.mean(out.hidden**2) + out.z_loss
    loss, grads = nnx.value_and_grad(loss_fn)(moe)
    assert jnp.isfinite(loss)
    for leaf in jax.tree.leaves(grads["shared_vision"]):
        assert jnp.allclose(leaf, 0.0)
    for leaf in jax.tree.leaves(grads["router_vision"]):
        assert jnp.allclose(leaf, 0.0)
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_moe.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `src/lumen/model/moe.py`**

Implement `SwiGLU`, batched routed expert weights (`w_gate`, `w_up`, `w_down` of shape `(E, ...)` executed via clean `einsum` / `gather` portable JAX path), `shared_text`, `shared_vision`, `router_text`, `router_vision`, optional `z_loss = cfg.moe.z_loss_weight * mean(logsumexp(logits, -1)**2)`, and `update_router_biases`.

- [ ] **Step 4: Run verification & commit**

Run: `uv run pytest tests/test_moe.py -v; uv run ruff check .; uv run pyright`
Expected: PASS
Commit: `git add src/lumen/model/moe.py tests/test_moe.py && git commit -m "feat: add SwiGLU and modality-aware aux-loss-free MoE"`

---

### Task 7: `MTPHead` (`k=2`) & Full `LumenModel` (3:1 Hybrid + Baselines)

**Files:**
- Create: `src/lumen/model/mtp.py`, `src/lumen/model/lumen.py`
- Test: `tests/test_lumen_model.py`

**Interfaces:**
- Consumes: `LumenConfig`, `RMSNorm`, `GQAAttention`, `GatedDeltaNet`, `SwiGLU`, `ModalityAwareMoE`, `NativeVisionStem`.
- Produces:
  - `MTPHead(cfg: LumenConfig, *, rngs: nnx.Rngs)` with `__call__(self, hidden: jax.Array, next_token_embeds: jax.Array, pos_ids: jax.Array, doc_ids: jax.Array | None = None) -> jax.Array` returning projected hidden `(B, T, d_model)` for predicting `t+2`
  - `LumenBlock(cfg: LumenConfig, layer_idx: int, *, rngs: nnx.Rngs)`
  - `LumenOutput(logits: jax.Array, mtp_logits: jax.Array | None, expert_loads: jax.Array | None, z_loss: jax.Array)`
  - `LumenModel(cfg: LumenConfig, *, rngs: nnx.Rngs)` with `__call__(self, input_ids: jax.Array, pos_ids: jax.Array, is_vision: jax.Array, router_biases: jax.Array | None = None, vision_embeds: jax.Array | None = None, doc_ids: jax.Array | None = None) -> LumenOutput`
  - `compute_lumen_loss(output: LumenOutput, targets: jax.Array, loss_mask: jax.Array, cfg: LumenConfig) -> tuple[jax.Array, dict[str, jax.Array]]`

- [ ] **Step 1: Write failing tests in `tests/test_lumen_model.py`**

```python
def test_all_modes_forward_backward_and_param_parity():
    for mode in ("hybrid_moe", "dense", "gqa_moe"):
        cfg = LumenConfig(
            arch_mode=mode, vocab_size=512, d_model=64, num_layers=4,
            attention=AttentionConfig(num_heads=4, num_kv_heads=2),
            deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
            moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
            tie_embeddings=True,
        )
        model = LumenModel(cfg, rngs=nnx.Rngs(0))
        actual = sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param)))
        expected = count_parameters(cfg).total
        assert abs(actual - expected) / expected < 0.05
        ids = jax.random.randint(jax.random.key(0), (2, 16), 0, 512)
        pos = jnp.broadcast_to(jnp.arange(16)[None, :, None], (2, 16, 2))
        is_vis = jnp.zeros((2, 16), dtype=jnp.bool_)
        mask = jnp.ones((2, 16), dtype=jnp.float32)
        loss, _ = nnx.value_and_grad(lambda m: compute_lumen_loss(m(ids, pos, is_vis), ids, mask, cfg)[0])(model)
        assert jnp.isfinite(loss)

def test_multimodal_mask_and_mtp_loss():
    cfg = LumenConfig(
        vocab_size=512, d_model=64, num_layers=4,
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
        moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
    )
    model = LumenModel(cfg, rngs=nnx.Rngs(0))
    ids = jax.random.randint(jax.random.key(0), (1, 16), 0, 512)
    vis = jax.random.normal(jax.random.key(1), (1, 16, 64))
    is_vis = jnp.array([[False]*4 + [True]*4 + [False]*8])
    pos = jnp.broadcast_to(jnp.arange(16)[None, :, None], (1, 16, 2))
    loss_mask = (~is_vis).astype(jnp.float32)
    out = model(ids, pos, is_vis, vision_embeds=vis)
    assert out.mtp_logits is not None and out.mtp_logits.shape == out.logits.shape
    total, metrics = compute_lumen_loss(out, ids, loss_mask, cfg)
    assert jnp.isfinite(total) and "mtp_loss" in metrics and "ce_loss" in metrics
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_lumen_model.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `src/lumen/model/mtp.py` and `src/lumen/model/lumen.py`**

`MTPHead` applies `RMSNorm` to both `hidden` and `next_token_embeds`, concatenates and projects `2*d_model -> d_model`, then passes through 1 lightweight `GQAAttention` + `SwiGLU` block. `LumenModel` mixes `GatedDeltaNet` / `GQAAttention` (for `hybrid_moe`: layer 0 is `DeltaNet + Dense SwiGLU`, layers `1..L-1` follow `3:1` repeating pattern; for `dense`: all GQA + Dense; for `gqa_moe`: all GQA + MoE), splices `vision_embeds` via `jnp.where(is_vision[..., None], vision_embeds, text_embeds)`, returns `expert_loads` of shape `(num_moe_layers, num_routed_experts)`, and applies tied or untied `lm_head`. `compute_lumen_loss` computes masked next-token CE (`t+1`), masked MTP CE (`t+2`, weight `cfg.mtp.loss_weight`), plus `z_loss`.

- [ ] **Step 4: Run verification & commit**

Run: `uv run pytest tests/test_lumen_model.py -v; uv run ruff check .; uv run pyright`
Expected: PASS
Commit: `git add src/lumen/model/mtp.py src/lumen/model/lumen.py tests/test_lumen_model.py && git commit -m "feat: add MTP head and full LUMEN hybrid MoE model"`

---

### Task 8: `WSD` Schedule, Hybrid `Muon + AdamW` + `μP` Optimizer & Deterministic `TrainStep`

**Files:**
- Create: `src/lumen/train/__init__.py`, `src/lumen/train/schedule.py`, `src/lumen/train/optimizer.py`, `src/lumen/train/step.py`
- Test: `tests/test_train_step.py`

**Interfaces:**
- Consumes: `LumenConfig`, `WSDConfig`, `LumenModel`, `compute_lumen_loss`, `update_router_biases`.
- Produces:
  - `build_wsd_schedule(cfg: WSDConfig, base_lr: float) -> optax.Schedule`
  - `newton_schulz_5(g: jax.Array, eps: float = 1e-7) -> jax.Array`
  - `partition_muon_adamw(params: nnx.State) -> Any` — returns PyTree of `"muon"` | `"adamw"` matching `params`
  - `build_optimizer(cfg: LumenConfig, params: nnx.State) -> optax.GradientTransformation`
  - `TrainStepMetrics(total_loss: jax.Array, ce_loss: jax.Array, mtp_loss: jax.Array, z_loss: jax.Array, grad_norm: jax.Array)`
  - `make_train_step(model_def: nnx.GraphDef, cfg: LumenConfig, tx: optax.GradientTransformation) -> Callable` returning `(new_params, new_opt_state, new_router_biases, metrics)`

- [ ] **Step 1: Write failing tests in `tests/test_train_step.py` (includes Review Focus #3 & #5)**

```python
def test_wsd_schedule_phases():
    cfg = WSDConfig(warmup_steps=10, stable_steps=20, decay_steps=10, min_lr_ratio=0.1)
    sched = build_wsd_schedule(cfg, base_lr=1.0)
    assert jnp.isclose(sched(0), 0.0)
    assert jnp.isclose(sched(10), 1.0)
    assert jnp.isclose(sched(25), 1.0)
    assert jnp.isclose(sched(40), 0.1, atol=1e-4)

def test_partition_muon_adamw_tied_and_untied():  # Review Focus #5
    for tied in (True, False):
        cfg = LumenConfig(
            vocab_size=256, d_model=64, num_layers=4, tie_embeddings=tied,
            attention=AttentionConfig(num_heads=4, num_kv_heads=2),
            deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
            moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
        )
        model = LumenModel(cfg, rngs=nnx.Rngs(0))
        params = nnx.state(model, nnx.Param)
        labels = partition_muon_adamw(params)
        for path, label in jax.tree_util.tree_leaves_with_path(labels):
            key_str = "/".join(str(p) for p in path).lower()
            if any(k in key_str for k in ("embed", "lm_head", "router", "norm", "conv", "vision")):
                assert label == "adamw", f"Expected adamw for {key_str}, got {label}"

def test_train_step_overfit_resume_and_vision_isolation():  # Review Focus #3
    cfg = LumenConfig(
        vocab_size=256, d_model=64, num_layers=4,
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
        moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
        wsd=WSDConfig(warmup_steps=5, stable_steps=20, decay_steps=5),
    )
    model = LumenModel(cfg, rngs=nnx.Rngs(0))
    graphdef, params0 = nnx.split(model, nnx.Param)
    tx = build_optimizer(cfg, params0)
    step_fn = make_train_step(graphdef, cfg, tx)
    ids = jax.random.randint(jax.random.key(0), (2, 16), 0, 256)
    pos = jnp.broadcast_to(jnp.arange(16)[None, :, None], (2, 16, 2))
    is_vis = jnp.zeros((2, 16), dtype=jnp.bool_)
    mask = jnp.ones((2, 16), dtype=jnp.float32)
    biases0 = jnp.zeros((3, 4))
    # Continuous 30 steps vs stop at 15 and resume
    p, opt, b = params0, tx.init(params0), biases0
    losses = []
    for i in range(30):
        p, opt, b, m = step_fn(p, opt, b, ids, pos, is_vis, ids, mask)
        losses.append(float(m.total_loss))
        if i == 14:
            p15, opt15, b15 = p, opt, b
    assert losses[-1] < 0.5 * losses[0]
    for leaf_a, leaf_b in zip(
        jax.tree.leaves(p["blocks"][1]["ffn"]["shared_vision"]),
        jax.tree.leaves(params0["blocks"][1]["ffn"]["shared_vision"]),
    ):
        assert jnp.allclose(leaf_a, leaf_b)
    # Resume parity
    pr, optr, br = p15, opt15, b15
    for _ in range(15):
        pr, optr, br, mr = step_fn(pr, optr, br, ids, pos, is_vis, ids, mask)
    assert abs(float(mr.total_loss) - losses[-1]) < 1e-5
```

- [ ] **Step 2: Run test to verify failure**

Run: `uv run pytest tests/test_train_step.py -v`
Expected: FAIL

- [ ] **Step 3: Implement `schedule.py`, `optimizer.py`, `step.py`, and `train/__init__.py`**

`build_wsd_schedule` builds linear warmup → constant stable → cosine decay down to `min_lr_ratio * base_lr`. `newton_schulz_5` runs 5 quintic iterations (`a=3.4445, b=-4.7750, c=2.0315`) on normalized 2D tensors. `partition_muon_adamw` inspects each leaf's path and ndim: assigns `"adamw"` for any `ndim != 2` or path matching `embed`/`lm_head`/`router`/`norm`/`conv`/`vision`, and `"muon"` for remaining 2D hidden weights. `build_optimizer` wraps `optax.multi_transform` with global grad-norm clipping (`1.0`) and μP width scaling (`base_d_model / d_model` for Muon/hidden AdamW). `make_train_step` wraps forward/backward, `tx.update`, `optax.apply_updates`, and out-of-graph `update_router_biases` in `@jax.jit`.

- [ ] **Step 4: Run full Milestone 1 verification suite & commit**

Run: `uv run pytest -v; uv run ruff check .; uv run pyright`
Expected: PASS (all Milestone 1 tests, lint, and typecheck green)
Commit: `git add src/lumen/train/ tests/test_train_step.py && git commit -m "feat: add WSD schedule, hybrid Muon+AdamW optimizer, and JIT train step"`
