"""Google Cloud TPU Research Cloud (TRC) grant proposal generator for LUMEN."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from lumen.analysis.ablations import AblationSuiteReport, render_ablation_markdown
from lumen.analysis.flops import estimate_flops_per_token
from lumen.analysis.scaling import (
    TPU_V5E_BF16_FLOPS_PER_S,
    TPU_V6E_BF16_FLOPS_PER_S,
    Rung3Forecast,
    ScalingLawFit,
)
from lumen.config import LumenConfig, count_parameters
from lumen.data.manifest import ALLOWED_LICENSES, normalize_license


@dataclass(frozen=True)
class TRCProposalInputs:
    """All empirical and architectural inputs required to assemble a TRC grant proposal."""

    project_name: str
    applicant_summary: str
    rung_configs: Mapping[str, LumenConfig]
    ablation_report: AblationSuiteReport
    scaling_fit: ScalingLawFit
    forecasts: Sequence[Rung3Forecast]
    dataset_licenses: Sequence[tuple[str, str]]
    eval_summary_md: str = ""


def _audit_licenses(dataset_licenses: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """Validate every dataset license against :data:`ALLOWED_LICENSES`."""
    if not dataset_licenses:
        raise ValueError("dataset_licenses must not be empty for TRC license audit")
    audited: list[tuple[str, str]] = []
    for dataset_name, license_id in dataset_licenses:
        if not dataset_name or not dataset_name.strip():
            raise ValueError("Dataset name in dataset_licenses must not be empty")
        normalized = normalize_license(license_id)
        if normalized not in ALLOWED_LICENSES:
            raise ValueError(
                f"Non-permissive license {license_id!r} for dataset {dataset_name!r}"
            )
        audited.append((dataset_name.strip(), normalized))
    return audited


def build_trc_proposal(inputs: TRCProposalInputs) -> str:
    """Audit dataset licenses first, then render a grant-ready TRC Markdown proposal."""
    audited_licenses = _audit_licenses(inputs.dataset_licenses)

    if not inputs.project_name.strip():
        raise ValueError("project_name must not be empty")

    keep_count = inputs.ablation_report.summary_counts.get("KEEP", 0)
    kill_count = inputs.ablation_report.summary_counts.get("KILL", 0)
    inc_count = inputs.ablation_report.summary_counts.get("INCONCLUSIVE", 0)

    lines: list[str] = [
        f"# {inputs.project_name} — Google Cloud TPU Research Cloud (TRC) Grant Proposal",
        "",
        "## Executive Summary",
        "",
        inputs.applicant_summary.strip(),
        "",
        (
            f"This proposal requests Google Cloud TPU v5e / v6e compute to scale "
            f"**{inputs.project_name}** to Rung 3 (4.04B total / ~1.0B active non-embedding "
            f"parameters) following controlled Rung 0 ablation gating "
            f"(KEEP={keep_count}, KILL={kill_count}, INCONCLUSIVE={inc_count}) and "
            f"multi-rung empirical scaling-law calibration (`{inputs.scaling_fit.model_type}`, "
            f"R^2={inputs.scaling_fit.r2:.4f}, RMSE={inputs.scaling_fit.rmse:.4f} nats)."
        ),
        "",
        "## Architecture & Kill Rule Outcomes",
        "",
        (
            "LUMEN combines a 3:1 Gated DeltaNet + Grouped-Query Attention hybrid sequence mixer, "
            "DeepSeek-V3 aux-loss-free modality-aware Mixture-of-Experts with dedicated shared "
            "text/vision experts, a NaViT native-resolution vision stem, Multi-Token Prediction "
            "(k=2), and a muP-scaled Muon + AdamW optimizer under a Warmup-Stable-Decay schedule."
        ),
        "",
        "### Controlled Gate Outcomes",
        "",
    ]
    for decision in inputs.ablation_report.decisions:
        lines.append(
            f"- **{decision.gate_id} ({decision.name})**: `{decision.status}` — {decision.rationale}"
        )

    lines.extend(
        [
            "",
            "## Parameter & Active-FLOP Table",
            "",
            (
                "| Rung | Mode | d_model | Layers | Total Params | Active Non-Emb | "
                "Embeddings | Seq Len | Active FLOPs/tok |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rung_name, cfg in inputs.rung_configs.items():
        p_rep = count_parameters(cfg)
        f_rep = estimate_flops_per_token(cfg, cfg.max_seq_len)
        lines.append(
            f"| {rung_name} | {cfg.arch_mode} | {cfg.d_model} | {cfg.num_layers} | "
            f"{p_rep.total:,} | {p_rep.active_non_emb:,} | {p_rep.embeddings:,} | "
            f"{cfg.max_seq_len:,} | {f_rep.total_flops_per_token:.3e} |"
        )

    lines.extend(
        [
            "",
            "## Empirical Ablation Results",
            "",
            render_ablation_markdown(inputs.ablation_report).strip(),
            "",
            "## Scaling Laws & 4.04B Forecast",
            "",
            f"- **Model Type:** `{inputs.scaling_fit.model_type}`",
            f"- **Converged:** `{inputs.scaling_fit.converged}`",
            (
                "- **Fitted Parameters:** "
                + ", ".join(f"`{k}={v:.6g}`" for k, v in inputs.scaling_fit.params.items())
            ),
            f"- **R^2:** `{inputs.scaling_fit.r2:.6f}`",
            f"- **RMSE (nats):** `{inputs.scaling_fit.rmse:.6f}`",
            f"- **Mean BPB per nat:** `{inputs.scaling_fit.mean_bpb_per_nat:.6f}`",
        ]
    )
    if inputs.scaling_fit.warnings:
        lines.append("- **Diagnostics / Warnings:**")
        for warning in inputs.scaling_fit.warnings:
            lines.append(f"  - {warning}")

    lines.extend(
        [
            "",
            "| Target Tokens | Total FLOPs | Predicted Val Loss (nats) | Predicted Val BPB |",
            "| ---: | ---: | ---: | ---: |",
        ]
    )
    for forecast in inputs.forecasts:
        lines.append(
            f"| {forecast.target_tokens / 1e12:.2f}T ({forecast.target_tokens:,}) | "
            f"{forecast.total_flops:.3e} | {forecast.predicted_val_loss:.4f} | "
            f"{forecast.predicted_val_bpb:.4f} |"
        )

    lines.extend(
        [
            "",
            "## TPU v5e / v6e Compute Request & Justification",
            "",
            (
                f"Compute estimates assume peak BF16 throughput of "
                f"{TPU_V5E_BF16_FLOPS_PER_S / 1e12:.0f} TFLOP/s per TPU v5e chip and "
                f"{TPU_V6E_BF16_FLOPS_PER_S / 1e12:.0f} TFLOP/s per TPU v6e (Trillium) chip."
            ),
            "",
            (
                "| Target Tokens | Total FLOPs | v5e Chip-Hours (30% MFU) | "
                "v5e Chip-Hours (40% MFU) | v6e Chip-Hours (35% MFU) | "
                "v5e-256 Days (35% MFU) | v6e-64 Days (35% MFU) |"
            ),
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for forecast in inputs.forecasts:
        v5e_35_chip_h = forecast.total_flops / (TPU_V5E_BF16_FLOPS_PER_S * 0.35 * 3600.0)
        v5e_256_days = v5e_35_chip_h / (256.0 * 24.0)
        v6e_64_days = forecast.tpu_v6e_chip_hours_mfu35 / (64.0 * 24.0)
        lines.append(
            f"| {forecast.target_tokens / 1e12:.2f}T | {forecast.total_flops:.3e} | "
            f"{forecast.tpu_v5e_chip_hours_mfu30:,.1f} | "
            f"{forecast.tpu_v5e_chip_hours_mfu40:,.1f} | "
            f"{forecast.tpu_v6e_chip_hours_mfu35:,.1f} | "
            f"{v5e_256_days:,.1f} | {v6e_64_days:,.1f} |"
        )

    lines.extend(
        [
            "",
            "## Permissive License Audit",
            "",
            (
                "Every training corpus shard is validated against LUMEN's strict permissive "
                "license allowlist (`ALLOWED_LICENSES`) prior to pretraining and proposal export."
            ),
            "",
            "| Dataset | Normalized License | Status |",
            "| --- | --- | --- |",
        ]
    )
    for dataset_name, norm_license in audited_licenses:
        lines.append(f"| {dataset_name} | `{norm_license}` | APPROVED |")

    if inputs.eval_summary_md.strip():
        lines.extend(
            [
                "",
                "## Evaluation Summary",
                "",
                inputs.eval_summary_md.strip(),
            ]
        )

    lines.extend(
        [
            "",
            "## Open-Source Release & Reproducibility Plan",
            "",
            (
                "- **Weights & Checkpoints:** Full Rung 0–3 base and annealed checkpoints "
                "released under Apache-2.0 in HuggingFace SafeTensors format."
            ),
            (
                "- **Code & Kernels:** Complete JAX/Flax/Pallas training, evaluation, and "
                "scaling-law analysis codebase released under Apache-2.0."
            ),
            (
                "- **Data Provenance:** SHA-256-verified dataset manifests and tokenizer artifacts "
                "published alongside every training stage for end-to-end reproducibility."
            ),
            (
                "- **Evaluation Logs:** Raw JSONL training curves, ablation gate decisions, and "
                "benchmark harness outputs published for independent verification."
            ),
        ]
    )

    return "\n".join(lines) + "\n"
