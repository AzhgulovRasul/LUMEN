# `LUMEN` — Состояние проекта и дорожная карта

> **Единый источник правды** о текущем состоянии, архитектурных решениях (ADR), этапах (milestones) и следующем шаге. Обновляется после каждого крупного чекпоинта и в конце этапа.

- **Название:** `LUMEN` (*Local Unified Multimodal Engine*)
- **Цель:** мультимодальная гибридная MoE-модель **полностью с нуля** (100% random init, English + Code + UI/Design-via-Code + Agentic) с масштабированием по лестнице `145M → 525M → 1.26B → 4.04B` (~0.93B активных non-emb параметров) и претензией на лидерство среди открытых 4B-моделей.
- **Утверждённая спецификация:** [2026-12-28-lumen-4b-multimodal-design.md](superpowers/specs/2026-12-28-lumen-4b-multimodal-design.md)
- **Детальный план текущего этапа (M1):** [2026-12-29-m1-lumen-core-architecture.md](superpowers/plans/2026-12-29-m1-lumen-core-architecture.md)
- **Детальный план этапа M2 (утверждён):** [2026-12-29-m2-data-storage-kaggle-tpu.md](superpowers/plans/2026-12-29-m2-data-storage-kaggle-tpu.md)

---

## Ключевые архитектурные решения (ADR)

- **ADR-001 — JAX + Flax NNX + Optax + Orbax (TPU-first):** на Kaggle TPU v5e-8 (128 GB HBM, BF16) примерно в 10× быстрее 2×T4 и даёт прямой перенос на грант Google TRC. Для локальных тестов на CPU/GPU поддерживается чистый portable JAX/XLA эталон; Triton/CUDA-бэкенд в v1 не пишем.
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
| **M2** | `in_progress` | Стриминг пермиссивных данных, `StorageBackend` (HF Hub + Kaggle Datasets + GCS-адаптер), детерминированный Orbax-чекпоинтинг с ротацией, SPMD-шардинг, Kaggle TPU v5e-8 раннер (мягкий лимит 11ч15м) и оптимизированные Pallas TPU ядра. | Полные Rung 0 абляции, HF PyTorch экспорт, RLVR. | Детерминированное возобновление (`step`, `rng`, optimizer, `b_i`, dataloader cursor) с точностью лосса `< 1e-5`; smoke-прогон на Kaggle TPU v5e-8 с автосохранением и ротацией на HF Hub; Pallas vs portable parity `< 1e-3`. |
| **M3** | `pending` | Конвертер `JAX Orbax → SafeTensors + HF PyTorch modeling_lumen.py` (`trust_remote_code`) и eval-обёртки (`lm-evaluation-harness`, `VLMEvalKit`, `LiveCodeBench`, `BFCL`, `Design2Code`, `RULER`). | Кастомные vLLM/SGLang раннеры, обучение моделей. | Численный паритет логитов JAX vs PyTorch (`max \|Δlogits\| < 1e-3` FP32, `< 1e-2` BF16) на текстовых и мультимодальных входах; end-to-end smoke-прогон всех eval-обёрток. |
| **M4** | `pending` | Научная валидация на Kaggle TPU v5e-8: все 5 Rung 0 Ablation Gates (с Kill Rule) → Rung 1 (525M, Stage 1+2) → усечённый Rung 2 (1.26B, WSD Decay-ветка) + пакет заявки на грант Google TRC. | Обучение 4B флагмана, Stage 4 RLVR. | Воспроизводимые отчёты FLOP-matched BPB по всем 5 гейтам; зафиксированная финальная архитектура после Kill Rule; кривая scaling laws `145M → 525M → 1.26B`. |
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

## Пауза / Передача

- **Сделано:** **Milestone 1 завершён и прошёл независимый аудит** (`2718e65..2b7d4cb`, 44/44 тестов, `ruff` и `pyright` — 0 ошибок). Все 5 инвариантов Review Focus подтверждены, включая фикс Muon aspect-ratio scaling для Flax `(d_in, d_out)` ядер (`2b7d4cb`).
- **Точка остановки:** чистая ветка `master` после закрытия M1.
- **Открытые ошибки:** нет.
- **Следующий шаг:** подготовить детальный план реализации **Milestone 2** (`StorageBackend` под бесплатные HF Hub / Kaggle Datasets + GCS-адаптер, стриминг пермиссивных данных, детерминированный Orbax-чекпоинтинг, SPMD-шардинг, Kaggle TPU v5e-8 11ч15м раннер и Pallas TPU ядра).
