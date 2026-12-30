"""End-to-end Milestone 4 pipeline dry-run and execution kit validation tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from lumen.analysis.ablations import evaluate_all_gates, save_ablation_report
from lumen.analysis.scaling import ScalingPoint, fit_scaling_law, forecast_rung3
from lumen.analysis.trc_proposal import TRCProposalInputs, build_trc_proposal
from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    OptimizerConfig,
    VisionConfig,
    WSDConfig,
    load_config,
)
from lumen.data import DeterministicTextLoader
from lumen.data.prepare import prepare_multimodal_shards, prepare_text_shards
from lumen.storage.factory import StorageConfig
from lumen.storage.local import LocalStorage
from lumen.tokenizer.bpe import train_bpe_tokenizer
from lumen.train.checkpoint import CheckpointConfig
from lumen.train.logging import JSONLMetricsLogger
from lumen.train.runner import RunConfig, TrainingRunner
from lumen.train.sharding import MeshConfig

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_storage_yaml(path: Path) -> StorageConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"Expected YAML mapping in {path}"
    kwargs: dict[str, Any] = dict(raw)
    if "milestone_steps" in kwargs and isinstance(kwargs["milestone_steps"], list):
        kwargs["milestone_steps"] = tuple(int(s) for s in kwargs["milestone_steps"])
    return StorageConfig(**kwargs)


def _write_jsonl(path: Path, records: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _tiny_m4_config(wsd: WSDConfig) -> LumenConfig:
    return LumenConfig(
        name="lumen-m4-e2e-tiny",
        arch_mode="hybrid_moe",
        vocab_size=384,
        d_model=64,
        num_layers=4,
        gqa_interval=4,
        tie_embeddings=True,
        max_seq_len=64,
        vision=VisionConfig(patch_size=16, merge_size=2, max_tokens=64, in_channels=3),
        moe=MoEConfig(
            num_routed_experts=4,
            num_shared_text_experts=1,
            num_shared_vision_experts=1,
            top_k=2,
            d_ff_exp=32,
            d_ff_dense=64,
        ),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8, conv_kernel_size=4),
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        mtp=MTPConfig(num_steps=2, loss_weight=0.3),
        wsd=wsd,
        optimizer=OptimizerConfig(use_muon=True),
    )


def test_storage_yaml_templates_load_cleanly() -> None:
    storage_dir = _REPO_ROOT / "configs" / "storage"
    expected_files = ("hf_hub_rd.yaml", "kaggle_ds_rd.yaml", "gcs_trc.yaml")
    for filename in expected_files:
        path = storage_dir / filename
        assert path.is_file(), f"Missing storage template: {path}"
        cfg = _load_storage_yaml(path)
        cfg.validate()

    yaml_files = sorted(storage_dir.glob("*.yaml"))
    assert len(yaml_files) >= len(expected_files)
    for path in yaml_files:
        cfg = _load_storage_yaml(path)
        cfg.validate()

    hf_cfg = _load_storage_yaml(storage_dir / "hf_hub_rd.yaml")
    kg_cfg = _load_storage_yaml(storage_dir / "kaggle_ds_rd.yaml")
    gcs_cfg = _load_storage_yaml(storage_dir / "gcs_trc.yaml")
    assert hf_cfg.backend == "hf_hub"
    assert kg_cfg.backend == "kaggle_dataset"
    assert gcs_cfg.backend == "gcs"


def test_wsd_anneal_templates_match_base_rungs() -> None:
    anneal_dir = _REPO_ROOT / "configs" / "wsd_anneal"
    pairs = (
        ("rung1_525m.yaml", "rung1_525m_decay.yaml", WSDConfig(50, 0, 500, 0.0)),
        ("rung2_1_26b.yaml", "rung2_1_26b_decay.yaml", WSDConfig(100, 0, 1000, 0.0)),
    )
    for base_name, decay_name, expected_wsd in pairs:
        base_path = _REPO_ROOT / "configs" / base_name
        decay_path = anneal_dir / decay_name
        assert decay_path.is_file(), f"Missing WSD anneal config: {decay_path}"

        base_raw = yaml.safe_load(base_path.read_text(encoding="utf-8"))
        decay_raw = yaml.safe_load(decay_path.read_text(encoding="utf-8"))
        assert isinstance(base_raw, dict)
        assert isinstance(decay_raw, dict)
        assert set(base_raw.keys()) == set(decay_raw.keys())
        assert decay_raw["name"] != base_raw["name"]
        for key in base_raw:
            if key in ("name", "wsd"):
                continue
            assert decay_raw[key] == base_raw[key], f"Mismatch in {decay_name} field {key!r}"

        decay_cfg = load_config(decay_path)
        assert decay_cfg.wsd == expected_wsd

    runbook = _REPO_ROOT / "docs" / "KAGGLE_TPU_RUNBOOK.md"
    assert runbook.is_file(), f"Missing runbook: {runbook}"
    runbook_text = runbook.read_text(encoding="utf-8")
    for needle in (
        "scripts/tpu_smoke_check.py",
        "scripts/train_tokenizer.py",
        "scripts/prepare_shards.py",
        "scripts/kaggle_train.py",
        "scripts/run_ablation_report.py",
        "scripts/analyze_scaling.py",
        "scripts/build_trc_proposal.py",
        "40500",
        "configs/storage/gcs_trc.yaml",
        "--init-from-checkpoint",
    ):
        assert needle in runbook_text, f"Missing {needle!r} in KAGGLE_TPU_RUNBOOK.md"


def test_full_m4_offline_e2e_dry_run(tmp_path: Path) -> None:
    # 1. Train Rust BPE tokenizer on synthetic English + Code + Unicode corpus.
    #    byte-level BPE requires vocab_size >= 256 + 10 special tokens (266);
    #    384 is the smallest multiple of 128 accepted by both BPE and LumenConfig.
    corpus_docs = [
        "def lumen_attention(q, k, v): return q @ k.T @ v  # causal GQA kernel",
        "LUMEN combines Gated DeltaNet linear memory with sparse Mixture-of-Experts routing.",
        "for i in range(64): state = alpha * state + beta * (k[i] * v[i])",
        "Multimodal UI code: <div class='card'><h1>Hello мир 你好 🚀</h1></div>",
    ] * 8
    tok_path = tmp_path / "tok.json"
    tok = train_bpe_tokenizer(corpus_docs, vocab_size=384, save_path=tok_path, backend="rust")
    assert tok_path.is_file()
    assert tok.vocab_size == 384

    # 2. Prepare Stage 1 (.bin/.idx) and Stage 2 (.npz with 64x64x3 images) shards.
    s1_in = tmp_path / "stage1.jsonl"
    s1_in.write_text(
        "\n".join(json.dumps({"text": doc}) for doc in corpus_docs) + "\n",
        encoding="utf-8",
    )
    s1_out = tmp_path / "shards_s1"
    s1_manifest = prepare_text_shards(
        [s1_in],
        s1_out,
        tok,
        dataset_name="synthetic-text",
        license_id="MIT",
        tokens_per_shard=10_000,
    )
    assert len(s1_manifest.shards) >= 1
    assert (s1_out / "manifest.json").is_file()
    assert any(p.suffix == ".bin" for p in s1_out.iterdir())
    assert any(p.suffix == ".idx" for p in s1_out.iterdir())

    s2_dir = tmp_path / "stage2_raw"
    s2_dir.mkdir(parents=True, exist_ok=True)
    img_arr = np.linspace(0.0, 1.0, 64 * 64 * 3, dtype=np.float32).reshape(64, 64, 3)
    np.save(s2_dir / "img0.npy", img_arr)
    s2_in = s2_dir / "stage2.jsonl"
    s2_in.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "text": "<|img_start|><div>UI card</div>",
                        "images": ["img0.npy"],
                    }
                ),
                json.dumps(
                    {
                        "text": "<|img_start|><svg><rect width='10' height='10'/></svg>",
                        "images": ["img0.npy"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    s2_out = tmp_path / "shards_s2"
    s2_manifest = prepare_multimodal_shards(
        [s2_in],
        s2_out,
        tok,
        dataset_name="synthetic-mm",
        license_id="MIT",
        examples_per_shard=16,
    )
    assert len(s2_manifest.shards) >= 1
    assert (s2_out / "manifest.json").is_file()
    assert any(p.suffix == ".npz" for p in s2_out.iterdir())

    # 3. Run 2 steps of tiny Stage 1 training with eval_loader, then 2 steps of WSD Decay.
    storage = LocalStorage(root=str(s1_out))
    s1_cfg = _tiny_m4_config(
        WSDConfig(warmup_steps=1, stable_steps=1, decay_steps=0, min_lr_ratio=1.0)
    )
    s1_work = tmp_path / "work_s1"
    s1_metrics_path = s1_work / "metrics.jsonl"
    s1_loader = DeterministicTextLoader(
        manifest=s1_manifest,
        storage=storage,
        cache_dir=s1_work / "cache",
        batch_size=2,
        seq_len=16,
    )
    s1_eval_loader = DeterministicTextLoader(
        manifest=s1_manifest,
        storage=storage,
        cache_dir=s1_work / "eval_cache",
        batch_size=2,
        seq_len=16,
    )
    s1_runner = TrainingRunner(
        cfg=s1_cfg,
        run_cfg=RunConfig(
            max_steps=2,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=0,
            log_every=1,
            checkpoint_every=2,
            resume=False,
            work_dir=s1_work,
            run_name="e2e-s1",
            eval_every=1,
            eval_steps=1,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=s1_work / "checkpoints",
            remote_prefix="checkpoints",
            keep_last=2,
            milestone_steps=(),
            async_remote_upload=False,
        ),
        storage=None,
        loader=s1_loader,
        eval_loader=s1_eval_loader,
        logger=JSONLMetricsLogger(path=s1_metrics_path),
    )
    s1_result = s1_runner.run()
    assert s1_result.final_step == 2
    assert s1_result.last_checkpoint_step == 2

    s1_records = [
        json.loads(line)
        for line in s1_metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["step"] for r in s1_records] == [1, 2]
    for rec in s1_records:
        assert "val_bpb" in rec and np.isfinite(rec["val_bpb"])
        assert "cumulative_flops" in rec and rec["cumulative_flops"] > 0.0

    # WSD Decay branch starting at step=0 from Stage 1 checkpoint
    decay_cfg = _tiny_m4_config(
        WSDConfig(warmup_steps=0, stable_steps=0, decay_steps=2, min_lr_ratio=0.0)
    )
    decay_work = tmp_path / "work_decay"
    decay_metrics_path = decay_work / "metrics.jsonl"
    decay_loader = DeterministicTextLoader(
        manifest=s1_manifest,
        storage=storage,
        cache_dir=decay_work / "cache",
        batch_size=2,
        seq_len=16,
    )
    decay_eval_loader = DeterministicTextLoader(
        manifest=s1_manifest,
        storage=storage,
        cache_dir=decay_work / "eval_cache",
        batch_size=2,
        seq_len=16,
    )
    decay_runner = TrainingRunner(
        cfg=decay_cfg,
        run_cfg=RunConfig(
            max_steps=2,
            batch_size=2,
            seq_len=16,
            stage=1,
            seed=1,
            log_every=1,
            checkpoint_every=2,
            resume=False,
            work_dir=decay_work,
            run_name="e2e-decay",
            eval_every=1,
            eval_steps=1,
            init_from_checkpoint=s1_work / "checkpoints",
            init_from_step=2,
        ),
        mesh_cfg=MeshConfig(fsdp=1, ep=1),
        ckpt_cfg=CheckpointConfig(
            local_dir=decay_work / "checkpoints",
            remote_prefix="checkpoints",
            keep_last=2,
            milestone_steps=(),
            async_remote_upload=False,
        ),
        storage=None,
        loader=decay_loader,
        eval_loader=decay_eval_loader,
        logger=JSONLMetricsLogger(path=decay_metrics_path),
    )
    decay_result = decay_runner.run()
    assert decay_result.final_step == 2
    decay_records = [
        json.loads(line)
        for line in decay_metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Must start from step 0 -> records logged at steps 1 and 2 (not 3 and 4)
    assert [r["step"] for r in decay_records] == [1, 2]
    assert decay_records[1]["lr_scale"] < decay_records[0]["lr_scale"]
    for rec in decay_records:
        assert "val_bpb" in rec and np.isfinite(rec["val_bpb"])
        assert "cumulative_flops" in rec and rec["cumulative_flops"] > 0.0

    # 4. Synthetic ablation gate evaluation + report export
    gates_dir = tmp_path / "gates"
    registry: dict[str, dict[str, Path]] = {}
    for gate_id in ("gate1", "gate2", "gate3", "gate4", "gate5"):
        base_p = gates_dir / f"{gate_id}_base.jsonl"
        cand_p = gates_dir / f"{gate_id}_cand.jsonl"
        _write_jsonl(
            base_p,
            [
                {"step": 1, "cumulative_flops": 1e14, "elapsed_s": 10.0, "val_bpb": 1.20, "val_loss": 2.40, "tok_per_s": 1e4},
                {"step": 2, "cumulative_flops": 2e14, "elapsed_s": 20.0, "val_bpb": 1.10, "val_loss": 2.20, "tok_per_s": 1e4},
            ],
        )
        _write_jsonl(
            cand_p,
            [
                {"step": 1, "cumulative_flops": 1e14, "elapsed_s": 9.0, "val_bpb": 1.18, "val_loss": 2.36, "tok_per_s": 1.1e4},
                {"step": 2, "cumulative_flops": 2e14, "elapsed_s": 18.0, "val_bpb": 1.07, "val_loss": 2.14, "tok_per_s": 1.1e4},
            ],
        )
        entry: dict[str, Path] = {"baseline": base_p, "candidate": cand_p}
        if gate_id == "gate3":
            entry["baseline_long"] = base_p
            entry["candidate_long"] = cand_p
        if gate_id == "gate5":
            entry["baseline_text"] = base_p
            entry["candidate_text"] = cand_p
        registry[gate_id] = entry

    ablation_report = evaluate_all_gates(registry)
    assert ablation_report.summary_counts["KEEP"] == 5
    ab_json = tmp_path / "reports" / "ablation.json"
    ab_md = tmp_path / "reports" / "ablation.md"
    save_ablation_report(ablation_report, ab_json, ab_md)
    assert ab_json.is_file() and ab_md.is_file()

    # 5. Scaling law fit across 3 synthetic rungs + Rung 3 forecast
    scaling_points = [
        ScalingPoint("rung0", 145_000_000, 60_000_000, 3_000_000_000, 1.2e18, 2.55, 0.92),
        ScalingPoint("rung1", 525_000_000, 190_000_000, 10_000_000_000, 1.2e19, 2.12, 0.77),
        ScalingPoint("rung2", 1_260_000_000, 420_000_000, 20_000_000_000, 5.2e19, 1.88, 0.68),
    ]
    scaling_fit = fit_scaling_law(scaling_points)
    rung3_cfg = load_config(_REPO_ROOT / "configs" / "rung3_4b.yaml")
    forecasts = forecast_rung3(
        scaling_fit,
        rung3_cfg,
        seq_len=8192,
        token_budgets=[2_000_000_000_000, 5_000_000_000_000],
    )
    assert len(forecasts) == 2

    # 6. Build Google TRC grant proposal and verify all key sections exist
    proposal_md = build_trc_proposal(
        TRCProposalInputs(
            project_name="LUMEN-4B",
            applicant_summary="Open-source 4B multimodal hybrid MoE foundation model.",
            rung_configs={
                "rung0": load_config(_REPO_ROOT / "configs" / "rung0_145m.yaml"),
                "rung1": load_config(_REPO_ROOT / "configs" / "rung1_525m.yaml"),
                "rung2": load_config(_REPO_ROOT / "configs" / "rung2_1_26b.yaml"),
                "rung3": rung3_cfg,
            },
            ablation_report=ablation_report,
            scaling_fit=scaling_fit,
            forecasts=forecasts,
            dataset_licenses=[("synthetic-text", "MIT"), ("synthetic-mm", "Apache-2.0")],
            eval_summary_md="Dry-run evaluation summary verified.",
        )
    )
    for section in (
        "## Executive Summary",
        "## Architecture & Kill Rule Outcomes",
        "## Parameter & Active-FLOP Table",
        "## Empirical Ablation Results",
        "## Scaling Laws & 4.04B Forecast",
        "## TPU v5e / v6e Compute Request & Justification",
        "## Permissive License Audit",
        "## Evaluation Summary",
        "## Open-Source Release & Reproducibility Plan",
    ):
        assert section in proposal_md, f"Missing TRC proposal section: {section}"


def test_tpu_smoke_check_cli_portable(tmp_path: Path) -> None:
    script = _REPO_ROOT / "scripts" / "tpu_smoke_check.py"
    assert script.is_file(), f"Missing smoke check script: {script}"

    proc_f32 = subprocess.run(
        [sys.executable, str(script), "--backend", "portable", "--dtype", "float32"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_f32.returncode == 0, f"float32 smoke failed:\n{proc_f32.stdout}\n{proc_f32.stderr}"

    out_json = tmp_path / "smoke_bf16.json"
    proc_bf16 = subprocess.run(
        [
            sys.executable,
            str(script),
            "--backend",
            "portable",
            "--dtype",
            "bfloat16",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bf16.returncode == 0, (
        f"bfloat16 smoke failed:\n{proc_bf16.stdout}\n{proc_bf16.stderr}"
    )
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["all_passed"] is True
    assert payload["dtype"] == "bfloat16"
    assert "checks" in payload
    for key in (
        "gqa_attention_hd64",
        "gqa_attention_hd128",
        "deltanet_chunked_tpu",
        "sharded_train_step",
    ):
        assert key in payload["checks"], f"Missing check {key!r} in smoke JSON"
        assert payload["checks"][key]["passed"] is True

    step_check = payload["checks"]["sharded_train_step"]
    assert step_check["params_dtype"] == "float32"
    assert step_check["compute_dtype"] == "bfloat16"
    assert step_check["includes_jit_compile"] is True
    assert step_check["cold_step_ms"] > 0.0
    assert step_check["cold_step_ms"] == step_check["latency_ms"]
