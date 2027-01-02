# `LUMEN` — Состояние проекта и дорожная карта

> **Единый источник правды** о текущем состоянии, архитектурных решениях (ADR), этапах (milestones) и следующем шаге. Обновляется после каждого крупного чекпоинта и в конце этапа.

- **Название:** `LUMEN` (*Local Unified Multimodal Engine*)
- **Цель:** мультимодальная гибридная MoE-модель **полностью с нуля** (100% random init, English + Code + UI/Design-via-Code + Agentic) с масштабированием по лестнице `145M → 525M → 1.26B → 4.04B` (~0.93B активных non-emb параметров) и претензией на лидерство среди открытых 4B-моделей.
- **Утверждённая спецификация:** [2026-12-28-lumen-4b-multimodal-design.md](superpowers/specs/2026-12-28-lumen-4b-multimodal-design.md)
- **Детальный план текущего этапа (M1):** [2026-12-29-m1-lumen-core-architecture.md](superpowers/plans/2026-12-29-m1-lumen-core-architecture.md)
- **Детальный план этапа M2 (завершён):** [2026-12-29-m2-data-storage-kaggle-tpu.md](superpowers/plans/2026-12-29-m2-data-storage-kaggle-tpu.md)
- **Детальный план этапа M3 (завершён):** [2026-12-29-m3-hf-export-and-eval.md](superpowers/plans/2026-12-29-m3-hf-export-and-eval.md)
- **Детальный план этапа M4 (инфраструктура завершена):** [2026-12-29-m4-ablations-scaling-trc.md](superpowers/plans/2026-12-29-m4-ablations-scaling-trc.md)
- **Runbook запусков на Kaggle TPU v5e-8:** [KAGGLE_TPU_RUNBOOK.md](KAGGLE_TPU_RUNBOOK.md)

---

## Ключевые архитектурные решения (ADR)

- **ADR-001 — JAX + Flax NNX + Optax + Orbax (TPU-first + GPU T4 x2 R&D):** изначально выбран под Kaggle TPU v5e-8 (128 GB HBM, BF16) и грант Google TRC. Из-за длинных очередей на Kaggle TPU v5e-8 активным бесплатным R&D-стендом назначен **Kaggle `GPU T4 x2`** (2×16 GB VRAM, 30 ч/нед): добавлены `compute_dtype="float16"` с FP32 master-весами и dynamic loss scaling (`src/lumen/train/precision.py`), `remat_blocks` (`jax.checkpoint` на `LumenBlock`) и `grad_accum_steps` (`runner.py`/`sharding.py`). Код остаётся на 100% единым и переносимым на TPU v5e/v6e (TRC). Triton/CUDA C++ бэкенд в v1 не пишем.
- **ADR-002 — 3:1 Gated DeltaNet + GQA (4:1, QK-Norm, MRoPE):** 75% слоёв линейной памяти удерживают `O(1)` состояние на длинных агентных трейсах, кодовых базах и скриншотах; GQA 4:1 на 25% слоёв уменьшает KV-кеш в 16× без сложности MLA RoPE-декаплинга (MLA остаётся опциональной абляцией на Rung 0).
- **ADR-003 — Fine-Grained DeepSeek-V3 MoE + модальная специализация MoT:** aux-loss-free балансировка (`b_i` обновляется вне backprop) + раздельные `E_shared_text`/`E_shared_vision` и `W_router_text`/`W_router_vision`, выбираемые статической маской `is_vision` (без динамического ветвления в XLA и с нулевым оверхедом на Stage 1).
- **ADR-004 — Нативный Early-Fusion Vision Stem (Conv2D 16×16 + обязательный 2×2 pixel-shuffle merger):** свёрточный стем ускоряет сходимость OCR и мелкого UI-текста с нуля, а 2×2 merger (эффективный stride `32×32`) позволяет уложить `1024×1024` / `1280×768` / `1536×512` в лимит ≤1024 визуальных токенов.
- **ADR-005 — 64K BPE + Muon/AdamW + μP + WSD + MTP (`k=2`):** словарь `65,536` экономит ~268M параметров на эмбеддингах для English+Code; μP переносит гиперпараметры вверх по лестнице; WSD позволяет безопасно паузить/продолжать 12-часовые сессии Kaggle; MTP усиливает сигнал обучения и даёт бесплатный 2-token speculative decoding.
- **ADR-006 — Free-tier R&D Storage & Permissive Open Release:** платного облака пока нет → R&D работает через абстракцию `StorageBackend` поверх бесплатных HF Hub + Kaggle Datasets (с ротацией чекпоинтов и rate-limit retry), с готовым переключением на GCS под TRC. Все датасеты, синтетика и учителя для дистилляции — строго пермиссивные лицензии (`Apache 2.0 / MIT / CC-BY / ODC-BY`).

---

## Дорожная карта (Milestones)

| Этап | Статус | Цель и основные модули | Явные Non-Goals | Критерии приёмки (Pass/Fail) |
|---|---|---|---|---|
| **M1** | `done` | Фундамент репозитория, `LumenConfig` + конфиги Rung 0–3 и бейзлайнов, 64K BPE, `NativeVisionStem`, 1D/2D `MRoPE`, `GQAAttention`, `GatedDeltaNet`, `ModalityAwareMoE`, `MTPHead`, `LumenModel`, `Muon+AdamW+μP`, `WSD`, локальный `train_step` (`src/lumen/`, `configs/`, `tests/`). | Реальные стриминговые датасеты, `StorageBackend`, Kaggle runner, Pallas TPU ядра, HF PyTorch экспорт, Stage 3/4. | **PASS** (`2718e65..2b7d4cb`): `uv run --no-sync pytest -v` **44/44** green, `ruff` 0 ошибок, `pyright` 0 ошибок; точный 0-diff паритет параметров; паритет chunked vs recurrent DeltaNet `< 1e-4` (вкл. градиенты и `doc_ids`); все 5 Review Focus пройдены; фикс инвертированного Muon aspect-ratio scaling для Flax `(d_in, d_out)` (`2b7d4cb`). |
| **M2** | `done` | Стриминг пермиссивных данных, `StorageBackend` (HF Hub + Kaggle Datasets + GCS-адаптер), детерминированный Orbax-чекпоинтинг с ротацией, SPMD-шардинг, Kaggle TPU v5e-8 раннер (мягкий лимит 11ч15м) и оптимизированные Pallas TPU ядра. | Полные Rung 0 абляции, HF PyTorch экспорт, RLVR. | **PASS** (`583030b..c1ff0a8`): **75 тестов** (`73/73` полный прогон + `14/14` после аудиторских фиксов `c1ff0a8`), `ruff check --no-cache` 0 ошибок, `pyright` 0 ошибок; cold-restore & 4-device FSDP+EP parity `< 1e-5`; Pallas SplashAttention & exact MXU 2×2 deltaNet parity `< 1e-3` (до `~1e-6` FP32). |
| **M3** | `done` | Конвертер `JAX Orbax → SafeTensors + HF PyTorch modeling_lumen.py` (`trust_remote_code`) и eval-обёртки (`lm-evaluation-harness`, `VLMEvalKit`, `LiveCodeBench`, `BFCL`, `Design2Code`, `RULER`). | Кастомные vLLM/SGLang раннеры, обучение моделей. | **PASS** (`c4e28c2..0a7dc8e`): **104/104 тестов** (`07:46`), `ruff check --no-cache` 0 ошибок, `pyright` 0 ошибок; FP32 `< 1e-3`, BF16 `< 1e-2` (до `0.0` с float32 `silu`/`gelu`), `LumenCache` `< 1e-4`; автономный `trust_remote_code=True`; все 6 eval-обёрток проходят `--smoke`. |
| **M4** | `in_progress (3/5 gates KEEP)` | Научная валидация: pre-ablation hardening (M2/M3 аудит-заметки + Gate 2/5 переключатели), быстрый Rust 64K BPE и пермиссивное шардирование (`prepare.py`), учёт FLOPs и детерминированный `val_bpb` + Stage 2 / WSD Decay CLI, все 5 Rung 0 Ablation Gate конфигов и Kill Rule движок (`ablations.py`), pure-NumPy фиттер scaling laws (`scaling.py`) и генератор заявки Google TRC (`trc_proposal.py`), `tpu_smoke_check.py`, шаблоны хранилищ/WSD Decay и `KAGGLE_TPU_RUNBOOK.md`. | Обучение 4B флагмана, Stage 4 RLVR. | **Инфра PASS** (`35d883c..36f8265`) + **GPU T4 x2 / данные PASS** (`86387c8..306efb6`: FP16 + remat + `shard_map` DDP, 64K Rust BPE + `231M` train / `4.7M` val в `Razae1/lumen-rd-checkpoints`). Живые гейты: **`gate1` KEEP**, **`gate2` KEEP**, **`gate3` KEEP**; остались `gate4` и `gate5` (+ опц. бонусный `gate6`), далее Rung 1 `525M` и заявка Google TRC. |
| **M5** | `pending` | Полный стек Stage 3 (on-policy/offline logit-дистилляция от пермиссивных учителей) и Stage 4 (SFT + Verifiable RLVR GRPO: песочницы кода/математики/tool-calling + headless-рендеринг UI/SVG), обкатка end-to-end на Rung 0/1. | Масштабирование на 4B. | Детерминированные юнит-тесты всех верификаторов и песочниц; доказанный рост reward и целевых метрик на Rung 0/1 чекпоинте. |
| **M6** | `pending` | Флагман `LUMEN-4B` (Rung 3, 2T–5T токенов на TRC/внешних мощностях), полные бенчмарки против Qwen3-4B / Gemma-3-4B / Phi-4-mini / Qwen2.5-VL-3B, кастомные vLLM/SGLang раннеры и открытый релиз. | — | Публикация весов, кода и отчёта с воспроизводимыми таблицами бенчмарков и верифицированным serving в vLLM/SGLang. |

---

## Заметки к M2 (из аудита M1)

- **Токенайзер (`tokenizers==1.0.1`):** в установленной версии удалён `BpeTrainer`, поэтому в M1 сделан детерминированный pure-Python byte-level BPE тренер с компиляцией в `CompiledTokenizer`. Для обучения полного словаря `64K` на реальных корпусах в M2 перейти на быстрый Rust-тренер (или зафиксировать `tokenizers<1.0`).
- **Muon на 3D routed-экспертах MoE:** сейчас `w_gate`/`w_up`/`w_down` формы `(E, d, d_ff_exp)` идут в `adamw` (`ndim != 2`). До Ablation Gate 2 в M4 добавить `vmap(newton_schulz_5)` по оси экспертов `E`.
- **Строгий μP и weight decay:** не применять `base_d_model / d_model` и `weight_decay` к эмбеддингам и 1D `RMSNorm`-параметрам в `build_optimizer`.
- **MTP + `vision_stem` в реальном `train_step` M2:** передавать сырые пиксели через `model.vision_stem(pixels)` внутри `loss_fn` (иначе при предвычисленных `vision_embeds` weight decay будет затухать на `vision_stem`), и обнулять `next_token_embeds` / `loss_mask` на 2-токенных границах упакованных `doc_ids`.
- **Локальное окружение Windows:** `.venv` собран на `C:\Users\mihal\AppData\Local\Programs\Python\Python311\python.exe` (`jax==0.10.2`, `flax==0.12.8`, `optax==0.2.9`, `tokenizers==1.0.1`), доступном внутри песочницы.

---

## Заметки к M3/M4 (из аудита M2)

- **Stage 2 CLI-диспетчер (`scripts/kaggle_train.py`):** сейчас инстанцирует `DeterministicTextLoader`; до прогонов Stage 2 в M4 подключить `DeterministicMultimodalLoader` + спецтокены при `--stage 2`.
- **Multi-image 2D MRoPE offset (`src/lumen/data/loader.py`):** каждое изображение начинает координаты с `(0, 0)`; для мульти-картиночных документов Stage 2 в M4 стоит сдвигать координаты на `text_pos`.
- **Симметрия Muon на `shared_vision` (`src/lumen/train/optimizer.py`):** подстрока `"vision"` сейчас отправляет 2D-матрицы `shared_vision` в `adamw_decay`, тогда как `shared_text` идёт в `muon` — пересмотреть перед Ablation Gate 5 в M4.
- **Smoke-прогон Mosaic SplashAttention на реальном TPU v5e-8:** проверить компиляцию `gqa_attention_splash(..., interpret=False)` в BF16 для Rung 0 (`head_dim=64`) и Rung 1 (`head_dim=128`).
- **Быстрый Rust BPE тренер:** до обучения полного словаря `64K` на мульти-GB корпусе в M4 перейти на Rust/C++ тренер (или `tokenizers<1.0`).
- **Defense-in-depth для `dataset_slug` (`src/lumen/storage/kaggle_ds.py`):** отклонять ведущий `-` в сегментах `owner`/`dataset`.

---

## Заметки к M4/M5 (из аудита M3)

- **Внешний `lm_eval --model hf` под `transformers 5.x` (`modeling_lumen.py`):** унаследовать `GenerationMixin` и реализовать `prepare_inputs_for_generation` перед запуском генеративных задач (`gsm8k`, `humaneval`) через внешний CLI.
- **FP32 `router_bias` при BF16-загрузке (`modeling_lumen.py`, `verify.py`):** удерживать `router_bias` в `float32` при `from_pretrained(..., dtype=torch.bfloat16)` и явно кастовать PyTorch `F.silu`/`F.gelu` в `float32` для кросс-бэкенд (CUDA/MPS/XPU) паритета.
- **Совместимость `LumenHFConfig` с `transformers 4.x`:** пробрасывать `tie_word_embeddings` в `super().__init__`.
- **Экспорт 4B чекпоинтов (`checkpoint.py`):** добавить `restore_opt_state: bool = True`, чтобы не поднимать состояние оптимизатора в RAM при экспорте.
- **Мелкие улучшения eval:** тысячи с запятыми в GSM8K (`lm_harness.py`), regex для смешанных `<svg/>` + `<svg>...</svg>` (`design2code_eval.py`), и контейнер/OS-песочница для недоверенного кода в M5 RLVR (`code_eval.py`).

---

## Живые результаты M4 — Rung 0 Ablation Gates (`GPU T4 x2`)

Данные: `Razae1/lumen-rd-checkpoints` (`64K Rust BPE`, `shards/stage1_train` ≈ `231M` токенов, `shards/stage1_val` ≈ `4.7M` токенов).

| Gate | Сравнение | Статус | Common FLOPs | Base BPB | Cand BPB | ΔBPB Gain | Speedup | Примечание |
|---|---|---|---:|---:|---:|---:|---:|---|
| **gate1** | `Dense` vs `Aux-Loss-Free MoE` | **KEEP** | `1.160e+16` | `1.3815` | `1.3560` | **`+0.02547`** | `0.43×` | В 5× выше порога `0.005` |
| **gate2** | `AdamW` vs `Muon + AdamW` | **KEEP** | `9.550e+15` | `1.6420` | `1.3886` | **`+0.25334`** | `0.98×` | В 50× выше порога `0.005` |
| **gate3** | `Pure GQA` vs `3:1 Gated DeltaNet + GQA` | **KEEP** | `9.550e+15` | `1.4124` | `1.3898` | **`+0.02258`** | `0.98×` | На 4K длинном контексте **`long_bpb_gain = +0.08126`** |
| **gate4** | `Single-Token` vs `MTP (k=2)` | `pending` | — | — | — | — | — | Следующий запуск (`GATE_ID = "gate4"`) |
| **gate5** | `Unified Router` vs `MoT + Shared Vision` | `pending` | — | — | — | — | — | После подготовки Stage 2 vision-шардов |

---

## Бонусные R&D-идеи (после базовых Gate 1–5)

- **Бонусный Gate 6 — Looped Hybrid MoE (вдохновлено Grok 5, дек. 2026):** проверить рекурсивный проход (`num_loops = 2`) по среднему стеку `3:1 (DeltaNet : GQA)` + `ModalityAwareMoE` (`Layer 0` и `Vision Stem` остаются вне цикла) с обучаемым `loop_embed` (`2 × d_model`) и раздельными `router_biases` на пару `(loop, layer)` (+ отдельные слоты `LumenCache` в `modeling_lumen.py`). Два FLOP-matched режима на Rung 0: (а) Equal-Params & Equal-FLOPs (`12L × 1` vs `6L × 2` с 2× ёмкостью MoE-экспертов) и (б) Depth-vs-Tokens (`12L × 1` vs `12L × 2` на 0.5× токенов).

---

## Пауза / Передача

- **Сделано:** **Milestone 1–3 завершены**, **M4 инфра завершена** (`35d883c..36f8265`), **GPU T4 x2 стек** внедрён и проверен на живых картах (`86387c8..306efb6`: FP16 + dynamic loss scaling + `remat_blocks` + `grad_accum_steps` + `jax.shard_map` DDP), **Step 1 завершён** (`64K Rust BPE` + `231M` train / `4.7M` val в `Razae1/lumen-rd-checkpoints`), **3 из 5 Rung 0 Ablation Gates пройдены со статусом `KEEP`**: `gate1` (`+0.02547` BPB), `gate2` (`+0.25334` BPB), `gate3` (`+0.02258` BPB @ 2K и **`+0.08126` BPB @ 4K**). Отчёт `reports/ablation_report.md` и все 8 JSONL-логов сохранены на HF Hub. Зафиксирована идея **Бонусного Gate 6 — Looped Hybrid MoE**.
- **Точка остановки:** чистая ветка `master` после `306efb6` и обновления `PROJECT_STATE.md`.
- **Открытые ошибки:** нет.
- **Следующий шаг:** запустить **`GATE_ID = "gate4"`** (`Single-Token` vs `MTP k=2`) в [02_lumen_ablation_gates_t4x2.ipynb](../notebooks/02_lumen_ablation_gates_t4x2.ipynb), затем подготовить Stage 2 мультимодальные шарды для **Gate 5 (`MoT Vision`)**, опционально проверить **Бонусный Gate 6 (`Looped Hybrid MoE`)**, после чего перейти к Rung 1 (`525M`) / scaling laws / заявке Google TRC.
