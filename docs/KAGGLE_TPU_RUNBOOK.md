# LUMEN Milestone 4 — Kaggle TPU v5e-8 Operational Runbook

Практическая шпаргалка для запуска научной валидации **LUMEN** (`145M → 525M → 1.26B` + заявка в Google TRC на `4.04B`) на бесплатной сессии **Kaggle TPU v5e-8** (8×16 GB HBM = 128 GB, пик `1.576 PFLOP/s` BF16).

---

## (0) Проверка окружения и BF16 Pallas/MXU smoke-check

Перед первым длинным прогоном убедитесь, что Mosaic SplashAttention (`head_dim=64` для Rung 0 и `head_dim=128` для Rung 1/3), MXU Gated DeltaNet и 1 шардированный шаг FSDP+EP компилируются и дают конечные значения без `NaN`/`Inf`:

```bash
uv run --no-sync python scripts/tpu_smoke_check.py \
  --backend pallas \
  --dtype bfloat16 \
  --seq-len 256 \
  --output-json work/smoke_tpu_v5e8.json
```

Ожидаемый результат: код возврата `0`, `"all_passed": true`, зафиксированные `latency_ms`, `tok_per_s` и ориентировочный `mfu_tpu_v5e8`. На локальных CPU/GPU используйте `--backend portable`.

---

## (1) Обучение 64K BPE и шардирование пермиссивных корпусов

Перед запуском настройте `configs/storage/hf_hub_rd.yaml` (или `configs/storage/kaggle_ds_rd.yaml`), указав свой `repo_id` / `dataset_slug` и токен доступа в переменных окружения Kaggle Secrets (`HF_TOKEN`, `KAGGLE_USERNAME`/`KAGGLE_KEY`).

### 1.1. Обучение байт-уровневого токенайзера `65,536` (Rust backend)

```bash
uv run --no-sync python scripts/train_tokenizer.py \
  --input data/raw/text_en.jsonl \
  --input data/raw/code_permissive.jsonl \
  --vocab-size 65536 \
  --backend rust \
  --output artifacts/tokenizer_64k.json
```

### 1.2. Шардирование Stage 1 (текст `.bin`/`.idx`) и Stage 2 (мультимодальный `.npz`)

`prepare_shards.py` валидирует каждую лицензию по строгому белому списку `ALLOWED_LICENSES` (`Apache-2.0`, `MIT`, `CC-BY-4.0`, `ODC-BY` и т.д.).

```bash
# Stage 1 (текст + код)
uv run --no-sync python scripts/prepare_shards.py \
  --stage 1 \
  --input data/raw/stage1_train.jsonl \
  --tokenizer artifacts/tokenizer_64k.json \
  --out-dir data/shards/stage1_train \
  --dataset-name lumen-s1-train \
  --license Apache-2.0 \
  --tokens-per-shard 50000000 \
  --storage-config configs/storage/hf_hub_rd.yaml \
  --remote-prefix shards/stage1_train

# Stage 2 (мультимодальный: .jsonl + относительные пути к .npy)
uv run --no-sync python scripts/prepare_shards.py \
  --stage 2 \
  --input data/raw/stage2_mm.jsonl \
  --tokenizer artifacts/tokenizer_64k.json \
  --out-dir data/shards/stage2_mm \
  --dataset-name lumen-s2-mm \
  --license CC-BY-4.0 \
  --examples-per-shard 4096 \
  --storage-config configs/storage/hf_hub_rd.yaml \
  --remote-prefix shards/stage2_mm
```

---

## (2) Все 5 Rung 0 Ablation Gates и Kill Rule отчёт

Все пары конфигов находятся в `configs/ablations/`:
- **Gate 1 (Dense vs Aux-Loss-Free MoE):** `gate1_dense.yaml` vs `gate1_moe.yaml`
- **Gate 2 (AdamW vs Muon+AdamW):** `gate2_adamw.yaml` vs `gate2_muon_adamw.yaml`
- **Gate 3 (Pure GQA vs 3:1 Gated DeltaNet + GQA):** `gate3_pure_gqa.yaml` vs `gate3_hybrid_deltanet.yaml` (плюс long-context прогон)
- **Gate 4 (Single-Token vs MTP k=2):** `gate4_no_mtp.yaml` vs `gate4_mtp_k2.yaml`
- **Gate 5 (Unified Router vs Modality-Aware MoT + Shared Vision):** `gate5_unified_vision.yaml` vs `gate5_mot_vision.yaml` (плюс text-guard на Stage 1)

Пример запуска одного гейта (повторить для каждого конфига со своим `--run-name` и `--remote-prefix`):

```bash
uv run --no-sync python scripts/kaggle_train.py \
  --config configs/ablations/gate1_moe.yaml \
  --manifest data/shards/stage1_train/manifest.json \
  --val-manifest data/shards/stage1_val/manifest.json \
  --storage-config configs/storage/hf_hub_rd.yaml \
  --work-dir work/gate1_moe \
  --remote-prefix checkpoints/gate1_moe \
  --run-name gate1_moe \
  --stage 1 \
  --max-steps 2000 \
  --batch-size 16 \
  --seq-len 2048 \
  --fsdp 0 \
  --ep 1 \
  --eval-every 200 \
  --eval-steps 8 \
  --checkpoint-every 500 \
  --max-wall-time-s 40500
```

После завершения всех пар соберите JSON-реестр `reports/ablation_registry.yaml` и сгенерируйте Kill Rule отчёт:

```bash
uv run --no-sync python scripts/run_ablation_report.py \
  --registry reports/ablation_registry.yaml \
  --output-json reports/ablation_report.json \
  --output-markdown reports/ablation_report.md
```

---

## (3) Rung 1 (`525M`): Stage 1 → Stage 2 + ветка WSD Decay

> **Примечание (свежая 12-часовая Kaggle-сессия):** флаг `--init-from-checkpoint` читает чекпоинт с **локального диска**. Если Stage 2 или WSD Decay запускаются в новой сессии после сброса `/kaggle/working`, сначала скачайте нужный чекпоинт из HF Hub / Kaggle Datasets в локальную директорию (например, `work/rung1_s1/checkpoints`).

```bash
# Stage 1 (текст + код)
uv run --no-sync python scripts/kaggle_train.py \
  --config configs/rung1_525m.yaml \
  --manifest data/shards/stage1_train/manifest.json \
  --val-manifest data/shards/stage1_val/manifest.json \
  --storage-config configs/storage/hf_hub_rd.yaml \
  --work-dir work/rung1_s1 \
  --remote-prefix checkpoints/rung1_s1 \
  --run-name rung1_s1 \
  --stage 1 \
  --max-steps 6000 \
  --batch-size 16 \
  --seq-len 4096 \
  --fsdp 0 \
  --ep 1 \
  --eval-every 250 \
  --checkpoint-every 500 \
  --max-wall-time-s 40500

# Stage 2 (мультимодальный, старт весов из Stage 1)
uv run --no-sync python scripts/kaggle_train.py \
  --config configs/rung1_525m.yaml \
  --manifest data/shards/stage2_mm/manifest.json \
  --val-manifest data/shards/stage2_val/manifest.json \
  --tokenizer artifacts/tokenizer_64k.json \
  --storage-config configs/storage/hf_hub_rd.yaml \
  --work-dir work/rung1_s2 \
  --remote-prefix checkpoints/rung1_s2 \
  --run-name rung1_s2 \
  --stage 2 \
  --init-from-checkpoint work/rung1_s1/checkpoints \
  --max-steps 2000 \
  --batch-size 8 \
  --seq-len 4096 \
  --canvas-hw 256,256 \
  --max-images-per-seq 2 \
  --fsdp 0 \
  --ep 1 \
  --eval-every 200 \
  --checkpoint-every 500 \
  --max-wall-time-s 40500

# WSD Decay-ветка (аннилинг LR до 0.0 со стартом шага 0 и свежим оптимизатором)
uv run --no-sync python scripts/kaggle_train.py \
  --config configs/wsd_anneal/rung1_525m_decay.yaml \
  --manifest data/shards/stage2_mm/manifest.json \
  --val-manifest data/shards/stage2_val/manifest.json \
  --tokenizer artifacts/tokenizer_64k.json \
  --storage-config configs/storage/hf_hub_rd.yaml \
  --work-dir work/rung1_decay \
  --remote-prefix checkpoints/rung1_decay \
  --run-name rung1_decay \
  --stage 2 \
  --init-from-checkpoint work/rung1_s2/checkpoints \
  --max-steps 550 \
  --batch-size 8 \
  --seq-len 4096 \
  --fsdp 0 \
  --ep 1 \
  --eval-every 50 \
  --checkpoint-every 250 \
  --max-wall-time-s 40500
```

---

## (4) Усечённый Rung 2 (`1.26B`) + WSD Decay якорь для scaling laws

```bash
# Усечённый прогон Stage 1
uv run --no-sync python scripts/kaggle_train.py \
  --config configs/rung2_1_26b.yaml \
  --manifest data/shards/stage1_train/manifest.json \
  --val-manifest data/shards/stage1_val/manifest.json \
  --storage-config configs/storage/hf_hub_rd.yaml \
  --work-dir work/rung2_s1 \
  --remote-prefix checkpoints/rung2_s1 \
  --run-name rung2_s1 \
  --stage 1 \
  --max-steps 4000 \
  --batch-size 8 \
  --seq-len 4096 \
  --fsdp 0 \
  --ep 2 \
  --eval-every 250 \
  --checkpoint-every 500 \
  --max-wall-time-s 40500

# Короткий WSD Decay якорь для точки scaling-law
uv run --no-sync python scripts/kaggle_train.py \
  --config configs/wsd_anneal/rung2_1_26b_decay.yaml \
  --manifest data/shards/stage1_train/manifest.json \
  --val-manifest data/shards/stage1_val/manifest.json \
  --storage-config configs/storage/hf_hub_rd.yaml \
  --work-dir work/rung2_decay \
  --remote-prefix checkpoints/rung2_decay \
  --run-name rung2_decay \
  --stage 1 \
  --init-from-checkpoint work/rung2_s1/checkpoints \
  --max-steps 1100 \
  --batch-size 8 \
  --seq-len 4096 \
  --fsdp 0 \
  --ep 2 \
  --eval-every 100 \
  --checkpoint-every 500 \
  --max-wall-time-s 40500
```

---

## (5) Анализ scaling laws и генерация заявки Google TRC

Для веток **WSD Decay** (которые стартуют с `step=0` и обнулённого `tokens_seen` / `cumulative_flops` через `--init-from-checkpoint`) указывайте в записи `reports/scaling_points.json` поле `prior_metrics_jsonl` (список `metrics.jsonl` предшествующих этапов Stage 1 / Stage 2) и/или явные `prior_tokens` и `prior_flops` — `analyze_scaling.py` автоматически суммирует финальные `tokens_seen` и `cumulative_flops` предшествующих стадий с веткой decay:

```json
{
  "rung": "rung1_decay",
  "config": "configs/wsd_anneal/rung1_525m_decay.yaml",
  "metrics_jsonl": "work/rung1_decay/metrics.jsonl",
  "prior_metrics_jsonl": ["work/rung1_s1/metrics.jsonl", "work/rung1_s2/metrics.jsonl"],
  "seq_len": 4096,
  "is_annealed": true
}
```

```bash
uv run --no-sync python scripts/analyze_scaling.py \
  --points-json reports/scaling_points.json \
  --rung3-config configs/rung3_4b.yaml \
  --seq-len 8192 \
  --token-budgets 2000000000000,5000000000000 \
  --output-json reports/scaling_report.json \
  --output-markdown reports/scaling_report.md

uv run --no-sync python scripts/build_trc_proposal.py \
  --spec reports/trc_spec.yaml \
  --output reports/trc_proposal_lumen_4b.md
```

---

## Эксплуатационные заметки (Kaggle TPU v5e-8 & переход на TRC)

- **Мягкий таймаут 11ч15м (`40500` сек):** сессии Kaggle обрываются на 12 часах. Флаг `--max-wall-time-s 40500` (и обработчики `SIGTERM`/`SIGINT`) гарантируют сохранение Orbax-чекпоинта и блокирующую выгрузку в удалённое хранилище за 45 минут до жёсткого лимита.
- **Приоритет авто-резюма:** при `--resume` (включён по умолчанию) раннер сначала проверяет свежий чекпоинт в `--work-dir/checkpoints` и удалённом `--remote-prefix`. Флаг `--init-from-checkpoint` срабатывает **только** если активного чекпоинта в новом `--work-dir` / `--remote-prefix` нет — поэтому для WSD Decay и Stage 2 всегда задавайте **новый** `--work-dir` и `--remote-prefix`.
- **Ротация чекпоинтов (HF Hub / Kaggle Datasets):** задаётся полями `keep_last_checkpoints` и `milestone_steps` в `configs/storage/*.yaml`, чтобы не упираться в бесплатные лимиты объёма и rate limits (в адаптерах встроен exponential backoff).
- **Переключение на Google Cloud TRC в 1 конфиг:** после получения гранта просто замените `--storage-config configs/storage/hf_hub_rd.yaml` на `--storage-config configs/storage/gcs_trc.yaml` (предварительно указав свой GCS `bucket` и `prefix`).
