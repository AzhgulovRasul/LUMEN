"""JAX Orbax / NNX -> SafeTensors + standalone HuggingFace bundle converter."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import torch
from flax import nnx
from safetensors.torch import save_file

from lumen.config import LumenConfig
from lumen.export.config_bridge import lumen_config_to_hf_config
from lumen.export.hf_files.modeling_lumen import LumenForCausalLM
from lumen.model.lumen import LumenModel
from lumen.storage.base import StorageBackend
from lumen.train.checkpoint import CheckpointConfig, LumenCheckpointer, compute_config_hash

ExportDtype = Literal["float32", "bfloat16"]

_HF_FILES_DIR = Path(__file__).resolve().parent / "hf_files"
_LINEAR_MIXER_PROJS = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "g_proj", "a_proj", "b_proj"}
)
_DEPTHWISE_CONV_NAMES = frozenset({"q_conv", "k_conv", "v_conv"})
_MIXER_NORM_NAMES = frozenset({"q_norm", "k_norm", "out_norm"})
_FFN_LINEAR_PROJS = frozenset({"w_gate", "w_up", "w_down", "router_text", "router_vision"})
_FFN_SHARED_NAMES = frozenset({"shared_text", "shared_vision"})
_FFN_3D_WEIGHTS = frozenset({"w_gate", "w_up", "w_down"})
_MTP_ATTN_PROJS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
_MTP_ATTN_NORMS = frozenset({"q_norm", "k_norm"})
_MTP_FFN_PROJS = frozenset({"w_gate", "w_up", "w_down"})


@dataclass(frozen=True)
class ExportReport:
    """Summary metadata produced after exporting a LUMEN HF bundle."""

    output_dir: Path
    safetensors_path: Path
    safetensors_sha256: str
    num_tensors: int
    num_parameters: int
    dtype: str
    config_hash: str
    source_step: int | None


def _resolve_torch_dtype(dtype: ExportDtype) -> torch.dtype:
    if dtype == "float32":
        return torch.float32
    if dtype == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported export dtype {dtype!r}; expected 'float32' or 'bfloat16'")


def _iter_param_leaves(
    node: Any,
    prefix: tuple[str, ...] = (),
) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Yield ``(path_tuple, array_leaf)`` for every parameter leaf in an NNX state tree."""
    if isinstance(node, nnx.State):
        yield from _iter_param_leaves(nnx.to_pure_dict(node), prefix)
        return
    if isinstance(node, Mapping):
        for key, value in node.items():
            yield from _iter_param_leaves(value, (*prefix, str(key)))
        return
    if isinstance(node, (list, tuple)):
        for idx, value in enumerate(node):
            yield from _iter_param_leaves(value, (*prefix, str(idx)))
        return
    if hasattr(node, "value") and not isinstance(node, (jax.Array, np.ndarray)):
        yield from _iter_param_leaves(node.value, prefix)
        return
    if node is None:
        return
    yield prefix, node


def _map_jax_path_to_torch(
    path: tuple[str, ...],
    *,
    tie_embeddings: bool,
) -> tuple[str, tuple[int, ...] | None]:
    """Map a single flattened JAX parameter path to ``(torch_key, transpose_axes)``."""
    if path == ("embed", "embedding"):
        return "model.embed_tokens.weight", None

    if path == ("lm_head", "kernel"):
        if tie_embeddings:
            raise ValueError(
                "Unmapped JAX parameter ('lm_head', 'kernel'): tie_embeddings=True "
                "must not contain a separate lm_head kernel"
            )
        return "lm_head.weight", (1, 0)

    if path == ("final_norm", "scale"):
        return "model.final_norm.scale", None

    if len(path) == 3 and path[0] == "vision_stem":
        sub, leaf = path[1], path[2]
        if sub in ("conv1", "conv2") and leaf == "kernel":
            return f"model.vision_stem.{sub}.weight", (3, 2, 0, 1)
        if sub == "merger" and leaf == "kernel":
            return "model.vision_stem.merger.weight", (1, 0)
        if sub == "norm" and leaf == "scale":
            return "model.vision_stem.norm.scale", None

    if len(path) >= 3 and path[0] == "blocks":
        layer_str = path[1]
        if not layer_str.isdigit():
            raise ValueError(f"Unmapped JAX parameter leaf: {path}")
        rest = path[2:]
        if rest == ("mixer_norm", "scale"):
            return f"model.blocks.{layer_str}.mixer_norm.scale", None
        if rest == ("ffn_norm", "scale"):
            return f"model.blocks.{layer_str}.ffn_norm.scale", None
        if len(rest) == 3 and rest[0] == "mixer":
            sub, leaf = rest[1], rest[2]
            if sub in _LINEAR_MIXER_PROJS and leaf == "kernel":
                return f"model.blocks.{layer_str}.mixer.{sub}.weight", (1, 0)
            if sub in _DEPTHWISE_CONV_NAMES and leaf == "kernel":
                return f"model.blocks.{layer_str}.mixer.{sub}.kernel", None
            if sub in _MIXER_NORM_NAMES and leaf == "scale":
                return f"model.blocks.{layer_str}.mixer.{sub}.scale", None
        if len(rest) == 2 and rest[0] == "ffn" and rest[1] in _FFN_3D_WEIGHTS:
            return f"model.blocks.{layer_str}.ffn.{rest[1]}", None
        if len(rest) == 3 and rest[0] == "ffn":
            sub, leaf = rest[1], rest[2]
            if sub in _FFN_LINEAR_PROJS and leaf == "kernel":
                return f"model.blocks.{layer_str}.ffn.{sub}.weight", (1, 0)
        if len(rest) == 4 and rest[0] == "ffn":
            shared, proj, leaf = rest[1], rest[2], rest[3]
            if shared in _FFN_SHARED_NAMES and proj in _FFN_3D_WEIGHTS and leaf == "kernel":
                return f"model.blocks.{layer_str}.ffn.{shared}.{proj}.weight", (1, 0)

    if len(path) >= 2 and path[0] == "mtp":
        rest = path[1:]
        if rest == ("hidden_norm", "scale"):
            return "mtp.hidden_norm.scale", None
        if rest == ("embed_norm", "scale"):
            return "mtp.embed_norm.scale", None
        if rest == ("proj", "kernel"):
            return "mtp.proj.weight", (1, 0)
        if rest == ("attn_norm", "scale"):
            return "mtp.attn_norm.scale", None
        if rest == ("ffn_norm", "scale"):
            return "mtp.ffn_norm.scale", None
        if len(rest) == 3 and rest[0] == "attn":
            sub, leaf = rest[1], rest[2]
            if sub in _MTP_ATTN_PROJS and leaf == "kernel":
                return f"mtp.attn.{sub}.weight", (1, 0)
            if sub in _MTP_ATTN_NORMS and leaf == "scale":
                return f"mtp.attn.{sub}.scale", None
        if len(rest) == 3 and rest[0] == "ffn":
            sub, leaf = rest[1], rest[2]
            if sub in _MTP_FFN_PROJS and leaf == "kernel":
                return f"mtp.ffn.{sub}.weight", (1, 0)

    raise ValueError(f"Unmapped JAX parameter leaf: {path}")


def _jax_array_to_torch(
    arr: Any,
    *,
    transpose_axes: tuple[int, ...] | None,
    torch_dtype: torch.dtype,
) -> torch.Tensor:
    np_f32 = np.array(jax.device_get(jnp.asarray(arr, dtype=jnp.float32)), dtype=np.float32, copy=True)
    if transpose_axes is not None:
        if np_f32.ndim != len(transpose_axes):
            raise ValueError(
                f"Cannot transpose array of shape {np_f32.shape} with axes {transpose_axes}"
            )
        np_f32 = np.transpose(np_f32, transpose_axes)
    return torch.from_numpy(np.array(np_f32, copy=True, order="C")).to(torch_dtype).contiguous()


def jax_params_to_torch_state_dict(
    cfg: LumenConfig,
    params: nnx.State,
    router_biases: jax.Array | None = None,
    *,
    dtype: ExportDtype = "float32",
) -> dict[str, torch.Tensor]:
    """Convert JAX NNX ``params`` + ``router_biases`` into a validated PyTorch state dict.

    Raises:
        ValueError: If any JAX leaf is unmapped, any expected PyTorch key is missing or
            unexpected, or any tensor shape mismatches ``LumenForCausalLM``.
    """
    torch_dtype = _resolve_torch_dtype(dtype)
    hf_cfg = lumen_config_to_hf_config(cfg)
    with torch.device("meta"):
        template_model = LumenForCausalLM(hf_cfg)
    template_sd = template_model.state_dict()

    state_dict: dict[str, torch.Tensor] = {}
    for path, leaf in _iter_param_leaves(params):
        pt_key, transpose_axes = _map_jax_path_to_torch(
            path,
            tie_embeddings=cfg.tie_embeddings,
        )
        if pt_key in state_dict:
            raise ValueError(f"Duplicate PyTorch key mapped from JAX path {path}: {pt_key!r}")
        state_dict[pt_key] = _jax_array_to_torch(
            leaf,
            transpose_axes=transpose_axes,
            torch_dtype=torch_dtype,
        )

    moe_layer_indices = [
        i for i in range(cfg.num_layers) if i > 0 and cfg.arch_mode != "dense"
    ]
    if moe_layer_indices:
        expected_bias_shape = (len(moe_layer_indices), cfg.moe.num_routed_experts)
        if router_biases is None:
            bias_np = np.zeros(expected_bias_shape, dtype=np.float32)
        else:
            bias_np = np.array(
                jax.device_get(jnp.asarray(router_biases, dtype=jnp.float32)),
                dtype=np.float32,
                copy=True,
            )
            if tuple(bias_np.shape) != expected_bias_shape:
                raise ValueError(
                    f"Shape mismatch for router_biases: got {tuple(bias_np.shape)}, "
                    f"expected {expected_bias_shape}"
                )
        for moe_idx, layer_idx in enumerate(moe_layer_indices):
            bias_key = f"model.blocks.{layer_idx}.ffn.router_bias"
            state_dict[bias_key] = torch.from_numpy(
                np.array(bias_np[moe_idx], copy=True, order="C")
            ).to(torch.float32).contiguous()
    elif router_biases is not None:
        raise ValueError(
            "router_biases was provided for a model with zero MoE layers "
            f"(arch_mode={cfg.arch_mode!r})"
        )

    expected_keys = set(template_sd.keys())
    if cfg.tie_embeddings:
        expected_keys.discard("lm_head.weight")

    actual_keys = set(state_dict.keys())
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing:
        raise ValueError(f"Missing PyTorch state_dict keys: {missing}")
    if unexpected:
        raise ValueError(f"Unexpected PyTorch state_dict keys: {unexpected}")

    for key in sorted(expected_keys):
        actual_shape = tuple(state_dict[key].shape)
        expected_shape = tuple(template_sd[key].shape)
        if actual_shape != expected_shape:
            raise ValueError(
                f"Shape mismatch for {key!r}: got {actual_shape}, expected {expected_shape}"
            )

    return state_dict


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def export_from_params(
    cfg: LumenConfig,
    params: nnx.State,
    output_dir: str | Path,
    *,
    router_biases: jax.Array | None = None,
    tokenizer_path: str | Path | None = None,
    dtype: ExportDtype = "float32",
    source_step: int | None = None,
) -> ExportReport:
    """Export JAX ``params`` and optional ``router_biases`` into a standalone HF bundle."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    state_dict = jax_params_to_torch_state_dict(
        cfg,
        params,
        router_biases=router_biases,
        dtype=dtype,
    )

    safetensors_path = out_dir / "model.safetensors"
    save_file(state_dict, str(safetensors_path), metadata={"format": "pt"})
    safetensors_sha256 = _sha256_file(safetensors_path)

    hf_cfg = lumen_config_to_hf_config(cfg)
    hf_cfg.save_pretrained(out_dir)

    shutil.copy2(_HF_FILES_DIR / "configuration_lumen.py", out_dir / "configuration_lumen.py")
    shutil.copy2(_HF_FILES_DIR / "modeling_lumen.py", out_dir / "modeling_lumen.py")

    if tokenizer_path is not None:
        tok_src = Path(tokenizer_path)
        if not tok_src.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_src}")
        shutil.copy2(tok_src, out_dir / "tokenizer.json")

    config_hash = compute_config_hash(cfg)
    num_tensors = len(state_dict)
    num_parameters = int(sum(t.numel() for t in state_dict.values()))

    manifest: dict[str, Any] = {
        "safetensors_file": safetensors_path.name,
        "safetensors_sha256": safetensors_sha256,
        "num_tensors": num_tensors,
        "num_parameters": num_parameters,
        "dtype": dtype,
        "config_hash": config_hash,
        "source_step": source_step,
        "arch_mode": cfg.arch_mode,
        "tie_embeddings": cfg.tie_embeddings,
    }
    (out_dir / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return ExportReport(
        output_dir=out_dir,
        safetensors_path=safetensors_path,
        safetensors_sha256=safetensors_sha256,
        num_tensors=num_tensors,
        num_parameters=num_parameters,
        dtype=dtype,
        config_hash=config_hash,
        source_step=source_step,
    )


def export_from_orbax_checkpoint(
    cfg: LumenConfig,
    ckpt_cfg: CheckpointConfig,
    output_dir: str | Path,
    *,
    storage: StorageBackend | None = None,
    step: int | None = None,
    tokenizer_path: str | Path | None = None,
    dtype: ExportDtype = "float32",
) -> ExportReport:
    """Restore an Orbax checkpoint via :class:`LumenCheckpointer` and export an HF bundle."""
    template_model = LumenModel(cfg, rngs=nnx.Rngs(0))
    _, template_params = nnx.split(template_model)
    template_biases: jax.Array | None = (
        jnp.zeros((template_model.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32)
        if template_model.num_moe_layers > 0
        else None
    )

    checkpointer = LumenCheckpointer(cfg, ckpt_cfg, storage=storage)
    try:
        payload = checkpointer.restore(
            template_params=template_params,
            template_opt_state=None,
            template_router_biases=template_biases,
            step=step,
            restore_opt_state=False,
        )
    finally:
        checkpointer.close()

    return export_from_params(
        cfg,
        payload.params,
        output_dir,
        router_biases=payload.router_biases,
        tokenizer_path=tokenizer_path,
        dtype=dtype,
        source_step=payload.step,
    )
