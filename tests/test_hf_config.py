"""Tests for standalone LumenHFConfig and LumenConfig <-> LumenHFConfig bridge."""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path
from typing import cast

import pytest
from transformers import AutoConfig, PretrainedConfig

from lumen.config import load_config
from lumen.export.config_bridge import hf_config_to_lumen_config, lumen_config_to_hf_config
from lumen.export.hf_files.configuration_lumen import LumenHFConfig

_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIGS_DIR = _REPO_ROOT / "configs"
_HF_CONFIG_PATH = _REPO_ROOT / "src" / "lumen" / "export" / "hf_files" / "configuration_lumen.py"

_EXPECTED_AUTO_MAP = {
    "AutoConfig": "configuration_lumen.LumenHFConfig",
    "AutoModelForCausalLM": "modeling_lumen.LumenForCausalLM",
}


@pytest.mark.parametrize(
    "config_name",
    [
        "rung0_145m.yaml",
        "rung3_4b.yaml",
        "baseline_rung0_dense.yaml",
        "baseline_rung0_gqa_moe.yaml",
    ],
)
def test_lumen_hf_config_roundtrip_all_modes_and_ladder(
    tmp_path: Path,
    config_name: str,
) -> None:
    orig_cfg = load_config(_CONFIGS_DIR / config_name)
    hf_cfg = lumen_config_to_hf_config(orig_cfg)

    assert isinstance(hf_cfg, LumenHFConfig)
    assert isinstance(hf_cfg, PretrainedConfig)
    assert hf_cfg.model_type == "lumen"
    assert hf_cfg.auto_map == _EXPECTED_AUTO_MAP
    assert hf_cfg.hidden_size == orig_cfg.d_model
    assert hf_cfg.d_model == orig_cfg.d_model
    assert hf_cfg.num_hidden_layers == orig_cfg.num_layers
    assert hf_cfg.num_layers == orig_cfg.num_layers
    assert hf_cfg.tie_word_embeddings == orig_cfg.tie_embeddings
    assert hf_cfg.max_position_embeddings == orig_cfg.max_seq_len

    bundle_dir = tmp_path / config_name.removesuffix(".yaml")
    hf_cfg.save_pretrained(bundle_dir)
    shutil.copy2(_HF_CONFIG_PATH, bundle_dir / "configuration_lumen.py")

    raw_json = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    assert raw_json["model_type"] == "lumen"
    assert raw_json["auto_map"] == _EXPECTED_AUTO_MAP

    reloaded_hf = AutoConfig.from_pretrained(str(bundle_dir), trust_remote_code=True)
    assert isinstance(reloaded_hf, PretrainedConfig)
    assert reloaded_hf.model_type == "lumen"
    assert reloaded_hf.auto_map == _EXPECTED_AUTO_MAP

    roundtripped_cfg = hf_config_to_lumen_config(cast(LumenHFConfig, reloaded_hf))

    assert roundtripped_cfg.arch_mode == orig_cfg.arch_mode
    assert roundtripped_cfg.vocab_size == orig_cfg.vocab_size
    assert roundtripped_cfg.d_model == orig_cfg.d_model
    assert roundtripped_cfg.num_layers == orig_cfg.num_layers
    assert roundtripped_cfg.gqa_interval == orig_cfg.gqa_interval
    assert roundtripped_cfg.tie_embeddings == orig_cfg.tie_embeddings
    assert roundtripped_cfg.rms_norm_eps == orig_cfg.rms_norm_eps
    assert roundtripped_cfg.max_seq_len == orig_cfg.max_seq_len
    assert roundtripped_cfg.vision == orig_cfg.vision
    assert roundtripped_cfg.moe.num_routed_experts == orig_cfg.moe.num_routed_experts
    assert roundtripped_cfg.moe.num_shared_text_experts == orig_cfg.moe.num_shared_text_experts
    assert roundtripped_cfg.moe.num_shared_vision_experts == orig_cfg.moe.num_shared_vision_experts
    assert roundtripped_cfg.moe.top_k == orig_cfg.moe.top_k
    assert roundtripped_cfg.moe.d_ff_exp == orig_cfg.moe.d_ff_exp
    assert roundtripped_cfg.moe.d_ff_dense == orig_cfg.moe.d_ff_dense
    assert roundtripped_cfg.moe.z_loss_weight == orig_cfg.moe.z_loss_weight
    assert roundtripped_cfg.deltanet.num_heads == orig_cfg.deltanet.num_heads
    assert roundtripped_cfg.deltanet.chunk_size == orig_cfg.deltanet.chunk_size
    assert roundtripped_cfg.deltanet.conv_kernel_size == orig_cfg.deltanet.conv_kernel_size
    assert roundtripped_cfg.attention.num_heads == orig_cfg.attention.num_heads
    assert roundtripped_cfg.attention.num_kv_heads == orig_cfg.attention.num_kv_heads
    assert roundtripped_cfg.attention.rope_theta == orig_cfg.attention.rope_theta
    assert roundtripped_cfg.mtp == orig_cfg.mtp


def test_configuration_lumen_is_strictly_self_contained() -> None:
    source = _HF_CONFIG_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_HF_CONFIG_PATH))

    forbidden: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "lumen" or alias.name.startswith("lumen."):
                    forbidden.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level > 0:
                forbidden.append(f"from {'.' * node.level}{module} import ...")
            elif module == "lumen" or module.startswith("lumen."):
                forbidden.append(f"from {module} import ...")

    assert forbidden == [], f"Forbidden imports in configuration_lumen.py: {forbidden}"
