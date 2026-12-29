"""Automated JAX vs PyTorch numerical logit parity verification for exported LUMEN bundles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import torch
from flax import nnx
from transformers import AutoConfig, AutoModelForCausalLM

from lumen.config import LumenConfig
from lumen.export.converter import ExportDtype
from lumen.model.lumen import LumenModel


@dataclass(frozen=True)
class ParityReport:
    """Numerical parity results comparing JAX ``LumenModel`` against PyTorch ``LumenForCausalLM``."""

    dtype: str
    max_abs_diff_text: float
    max_abs_diff_multimodal: float
    max_abs_diff_mtp: float | None
    passed: bool


def _max_abs_diff(jax_arr: jax.Array, pt_tensor: torch.Tensor) -> float:
    jax_np = np.asarray(jax.device_get(jnp.asarray(jax_arr, dtype=jnp.float32)), dtype=np.float32)
    pt_np = pt_tensor.detach().to(torch.float32).cpu().numpy()
    if jax_np.shape != pt_np.shape:
        raise ValueError(f"Logit shape mismatch: JAX {jax_np.shape} vs PyTorch {pt_np.shape}")
    if not (np.isfinite(jax_np).all() and np.isfinite(pt_np).all()):
        return float("inf")
    return float(np.max(np.abs(jax_np - pt_np)))


def verify_jax_torch_parity(
    cfg: LumenConfig,
    jax_params: nnx.State,
    torch_model: Any,
    *,
    router_biases: jax.Array | None = None,
    dtype: ExportDtype = "float32",
    fp32_atol: float = 1e-3,
    bf16_atol: float = 1e-2,
    seed: int = 0,
) -> ParityReport:
    """Compare JAX ``LumenModel`` and PyTorch ``LumenForCausalLM`` logits on text and multimodal inputs."""
    if dtype not in ("float32", "bfloat16"):
        raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float32' or 'bfloat16'")

    if dtype == "bfloat16":
        eval_params = jax.tree_util.tree_map(
            lambda leaf: leaf.astype(jnp.bfloat16)
            if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
            else leaf,
            jax_params,
        )
    else:
        eval_params = jax_params

    model_def, _ = nnx.split(LumenModel(cfg, rngs=nnx.Rngs(0)))
    jax_model = nnx.merge(model_def, eval_params)
    if dtype == "bfloat16":
        jax_model.embed.dtype = jnp.bfloat16
    torch_model.eval()

    rng = np.random.default_rng(seed)
    b, t = 2, 12
    input_ids_np = rng.integers(0, cfg.vocab_size, size=(b, t), dtype=np.int32)
    doc_ids_np = np.array(
        [
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
        ],
        dtype=np.int32,
    )
    pos_1d = np.arange(t, dtype=np.int32)
    text_pos_np = np.broadcast_to(
        np.stack([pos_1d, pos_1d], axis=-1)[None, :, :],
        (b, t, 2),
    ).copy()
    text_is_vision_np = np.zeros((b, t), dtype=np.bool_)

    # 1. Packed multi-document text forward pass (+ MTP when enabled)
    jax_text_out = jax_model(
        jnp.asarray(input_ids_np, dtype=jnp.int32),
        jnp.asarray(text_pos_np, dtype=jnp.int32),
        jnp.asarray(text_is_vision_np),
        router_biases=router_biases,
        doc_ids=jnp.asarray(doc_ids_np, dtype=jnp.int32),
    )
    return_mtp = cfg.mtp.num_steps >= 2
    with torch.no_grad():
        pt_text_out = torch_model(
            input_ids=torch.from_numpy(input_ids_np).to(torch.long),
            pos_ids=torch.from_numpy(text_pos_np).to(torch.long),
            is_vision=torch.from_numpy(text_is_vision_np),
            doc_ids=torch.from_numpy(doc_ids_np).to(torch.long),
            return_mtp_logits=return_mtp,
        )

    max_diff_text = _max_abs_diff(jax_text_out.logits, pt_text_out.logits)
    max_diff_mtp: float | None = None
    if return_mtp:
        if jax_text_out.mtp_logits is None or pt_text_out.mtp_logits is None:
            raise RuntimeError("Expected mtp_logits when cfg.mtp.num_steps >= 2")
        max_diff_mtp = _max_abs_diff(jax_text_out.mtp_logits, pt_text_out.mtp_logits)

    # 2. Raw-image multimodal forward pass with 2D MRoPE + packed doc_ids
    stride = cfg.vision.patch_size * cfg.vision.merge_size
    images_np = rng.uniform(
        -1.0,
        1.0,
        size=(b, 1, stride, 2 * stride, cfg.vision.in_channels),
    ).astype(np.float32)
    mm_is_vision_np = np.zeros((b, t), dtype=np.bool_)
    mm_is_vision_np[:, 2:4] = True
    mm_slots_np = np.zeros((b, t), dtype=np.int32)
    mm_slots_np[:, 2] = 0
    mm_slots_np[:, 3] = 1
    mm_pos_np = text_pos_np.copy()
    mm_pos_np[:, 2, :] = [0, 0]
    mm_pos_np[:, 3, :] = [0, 1]

    jax_images_dtype = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
    jax_mm_out = jax_model(
        jnp.asarray(input_ids_np, dtype=jnp.int32),
        jnp.asarray(mm_pos_np, dtype=jnp.int32),
        jnp.asarray(mm_is_vision_np),
        router_biases=router_biases,
        doc_ids=jnp.asarray(doc_ids_np, dtype=jnp.int32),
        images=jnp.asarray(images_np, dtype=jax_images_dtype),
        vision_slot_indices=jnp.asarray(mm_slots_np, dtype=jnp.int32),
    )
    torch_images_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32
    with torch.no_grad():
        pt_mm_out = torch_model(
            input_ids=torch.from_numpy(input_ids_np).to(torch.long),
            pos_ids=torch.from_numpy(mm_pos_np).to(torch.long),
            is_vision=torch.from_numpy(mm_is_vision_np),
            doc_ids=torch.from_numpy(doc_ids_np).to(torch.long),
            images=torch.from_numpy(images_np).to(torch_images_dtype),
            vision_slot_indices=torch.from_numpy(mm_slots_np).to(torch.long),
            return_mtp_logits=return_mtp,
        )

    max_diff_mm = _max_abs_diff(jax_mm_out.logits, pt_mm_out.logits)
    if return_mtp:
        if jax_mm_out.mtp_logits is None or pt_mm_out.mtp_logits is None:
            raise RuntimeError("Expected multimodal mtp_logits when cfg.mtp.num_steps >= 2")
        mm_mtp_diff = _max_abs_diff(jax_mm_out.mtp_logits, pt_mm_out.mtp_logits)
        assert max_diff_mtp is not None
        max_diff_mtp = max(max_diff_mtp, mm_mtp_diff)

    atol = fp32_atol if dtype == "float32" else bf16_atol
    passed = (
        math.isfinite(max_diff_text)
        and math.isfinite(max_diff_mm)
        and max_diff_text < atol
        and max_diff_mm < atol
        and (max_diff_mtp is None or (math.isfinite(max_diff_mtp) and max_diff_mtp < atol))
    )

    return ParityReport(
        dtype=dtype,
        max_abs_diff_text=max_diff_text,
        max_abs_diff_multimodal=max_diff_mm,
        max_abs_diff_mtp=max_diff_mtp,
        passed=passed,
    )


def verify_exported_hf_bundle(
    cfg: LumenConfig,
    jax_params: nnx.State,
    bundle_dir: str | Path,
    *,
    router_biases: jax.Array | None = None,
    dtype: ExportDtype = "float32",
    fp32_atol: float = 1e-3,
    bf16_atol: float = 1e-2,
    seed: int = 0,
) -> ParityReport:
    """Load an exported HF bundle via ``AutoModelForCausalLM(..., trust_remote_code=True)`` and verify parity."""
    bundle_path = Path(bundle_dir)
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float32

    hf_cfg = AutoConfig.from_pretrained(str(bundle_path), trust_remote_code=True)
    torch_model: Any = AutoModelForCausalLM.from_pretrained(
        str(bundle_path),
        config=hf_cfg,
        trust_remote_code=True,
        dtype=torch_dtype,
    )
    if cfg.tie_embeddings and (
        torch_model.lm_head.weight is not torch_model.model.embed_tokens.weight
    ):
        raise RuntimeError(
            "Expected tied embeddings (lm_head.weight is model.embed_tokens.weight) "
            "after AutoModelForCausalLM.from_pretrained"
        )

    return verify_jax_torch_parity(
        cfg,
        jax_params,
        torch_model,
        router_biases=router_biases,
        dtype=dtype,
        fp32_atol=fp32_atol,
        bf16_atol=bf16_atol,
        seed=seed,
    )
