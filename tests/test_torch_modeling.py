"""Tests for standalone PyTorch modeling_lumen.py (LumenForCausalLM & LumenCache)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from lumen.export.hf_files.configuration_lumen import LumenHFConfig
from lumen.export.hf_files.modeling_lumen import (
    LumenCache,
    LumenForCausalLM,
    LumenModalityAwareMoE,
)


def _tiny_hf_config(
    *,
    arch_mode: str = "hybrid_moe",
    tie_word_embeddings: bool = True,
    mtp_num_steps: int = 2,
) -> LumenHFConfig:
    return LumenHFConfig(
        arch_mode=arch_mode,
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        gqa_interval=4,
        tie_word_embeddings=tie_word_embeddings,
        rms_norm_eps=1e-6,
        max_position_embeddings=256,
        vision_patch_size=16,
        vision_merge_size=2,
        vision_max_tokens=16,
        vision_in_channels=3,
        moe_num_routed_experts=4,
        moe_num_shared_text_experts=1,
        moe_num_shared_vision_experts=1,
        moe_top_k=2,
        moe_d_ff_exp=32,
        moe_d_ff_dense=128,
        deltanet_num_heads=4,
        deltanet_chunk_size=8,
        deltanet_conv_kernel_size=4,
        attention_num_heads=4,
        attention_num_kv_heads=2,
        rope_theta=10000.0,
        mtp_num_steps=mtp_num_steps,
    )


@pytest.mark.parametrize(
    ("arch_mode", "tie_word_embeddings", "mtp_num_steps"),
    [
        ("hybrid_moe", True, 2),
        ("hybrid_moe", False, 1),
        ("dense", True, 2),
        ("gqa_moe", False, 2),
    ],
)
def test_torch_lumen_all_modes_and_multimodal_forward(
    arch_mode: str,
    tie_word_embeddings: bool,
    mtp_num_steps: int,
) -> None:
    torch.manual_seed(0)
    cfg = _tiny_hf_config(
        arch_mode=arch_mode,
        tie_word_embeddings=tie_word_embeddings,
        mtp_num_steps=mtp_num_steps,
    )
    model = LumenForCausalLM(cfg)
    model.eval()

    if tie_word_embeddings:
        assert model.lm_head.weight is model.model.embed_tokens.weight
    else:
        assert model.lm_head.weight is not model.model.embed_tokens.weight

    b, t = 2, 10
    input_ids = torch.randint(0, cfg.vocab_size, (b, t), dtype=torch.long)
    doc_ids = torch.tensor(
        [[0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]],
        dtype=torch.long,
    )

    # 1D text forward with MTP
    with torch.no_grad():
        out_text = model(input_ids=input_ids, doc_ids=doc_ids, return_mtp_logits=True)
    assert out_text.logits is not None
    assert out_text.logits.shape == (b, t, cfg.vocab_size)
    assert torch.isfinite(out_text.logits).all()
    if mtp_num_steps >= 2:
        assert out_text.mtp_logits is not None
        assert out_text.mtp_logits.shape == (b, t, cfg.vocab_size)
        assert torch.isfinite(out_text.mtp_logits).all()
    else:
        assert out_text.mtp_logits is None

    # Multimodal forward with raw images (B, M=1, H=32, W=64, C=3) -> 1x2 = 2 vision tokens
    images = torch.randn(b, 1, 32, 64, 3, dtype=torch.float32)
    is_vision = torch.zeros((b, t), dtype=torch.bool)
    is_vision[:, 2:4] = True
    vision_slot_indices = torch.zeros((b, t), dtype=torch.long)
    vision_slot_indices[:, 2] = 0
    vision_slot_indices[:, 3] = 1

    pos_1d = torch.arange(t, dtype=torch.long)
    pos_ids = torch.stack([pos_1d, pos_1d], dim=-1).unsqueeze(0).repeat(b, 1, 1)
    pos_ids[:, 2, :] = torch.tensor([0, 0], dtype=torch.long)
    pos_ids[:, 3, :] = torch.tensor([0, 1], dtype=torch.long)

    with torch.no_grad():
        out_mm = model(
            input_ids=input_ids,
            pos_ids=pos_ids,
            is_vision=is_vision,
            images=images,
            vision_slot_indices=vision_slot_indices,
            doc_ids=doc_ids,
        )
    assert out_mm.logits is not None
    assert out_mm.logits.shape == (b, t, cfg.vocab_size)
    assert torch.isfinite(out_mm.logits).all()
    assert not torch.allclose(out_mm.logits, out_text.logits)


def test_cached_decode_matches_full_forward_parity() -> None:
    """Review Focus #1: step-by-step cached decoding matches full forward within < 1e-4."""
    torch.manual_seed(42)
    cfg = _tiny_hf_config(arch_mode="hybrid_moe", tie_word_embeddings=True, mtp_num_steps=2)
    model = LumenForCausalLM(cfg)
    model.eval()

    # Set non-zero router_bias buffers to verify MoE routing consistency during cached decode
    for module in model.modules():
        if isinstance(module, LumenModalityAwareMoE):
            module.router_bias.copy_(torch.tensor([0.15, -0.2, 0.05, 0.1], dtype=torch.float32))

    b, t_full, t_prefill = 2, 12, 8
    input_ids = torch.randint(0, cfg.vocab_size, (b, t_full), dtype=torch.long)

    with torch.no_grad():
        full_out = model(input_ids=input_ids, use_cache=False)
        assert full_out.logits is not None

        prefill_out = model(input_ids=input_ids[:, :t_prefill], use_cache=True)
        cache = prefill_out.cache
        assert isinstance(cache, LumenCache)
        assert cache.seen_tokens == t_prefill
        # Layer 3 is GQA; layers 0, 1, 2 are DeltaNet
        assert 3 in cache.gqa_kv
        assert 0 in cache.deltanet_state and 1 in cache.deltanet_state and 2 in cache.deltanet_state

        step_logits_list: list[torch.Tensor] = []
        for step_idx in range(t_prefill, t_full):
            step_out = model(
                input_ids=input_ids[:, step_idx : step_idx + 1],
                past_key_values=cache,
                use_cache=True,
            )
            assert step_out.logits is not None
            assert isinstance(step_out.cache, LumenCache)
            cache = step_out.cache
            step_logits_list.append(step_out.logits)

    assert cache.seen_tokens == t_full
    cached_tail = torch.cat(step_logits_list, dim=1)
    full_tail = full_out.logits[:, t_prefill:, :]

    max_abs_diff = float(torch.max(torch.abs(cached_tail - full_tail)).item())
    assert max_abs_diff < 1e-4, f"Cached decode drifted from full forward: max |Δ|={max_abs_diff}"


def test_hf_files_are_strictly_self_contained() -> None:
    """Review Focus #3: zero lumen.* imports in modeling_lumen.py + generate_greedy checks."""
    modeling_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "lumen"
        / "export"
        / "hf_files"
        / "modeling_lumen.py"
    )
    tree = ast.parse(modeling_path.read_text(encoding="utf-8"), filename=str(modeling_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("lumen"), (
                    f"Forbidden lumen import in modeling_lumen.py: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith("lumen"), (
                f"Forbidden lumen import in modeling_lumen.py: from {node.module}"
            )

    torch.manual_seed(7)
    cfg = _tiny_hf_config(arch_mode="hybrid_moe", tie_word_embeddings=True, mtp_num_steps=1)
    model = LumenForCausalLM(cfg)
    model.eval()

    prompt = torch.randint(0, cfg.vocab_size, (1, 5), dtype=torch.long)

    # Respects max_new_tokens when eos_token_id is None
    gen_full = model.generate_greedy(prompt, max_new_tokens=6)
    assert gen_full.shape == (1, 5 + 6)
    assert torch.equal(gen_full[:, :5], prompt)

    # Respects eos_token_id and stops early as soon as eos is emitted
    first_generated_token = int(gen_full[0, 5].item())
    gen_eos = model.generate_greedy(prompt, max_new_tokens=6, eos_token_id=first_generated_token)
    assert gen_eos.shape == (1, 5 + 1)
    assert int(gen_eos[0, 5].item()) == first_generated_token

    # Multimodal greedy generation with images
    images = torch.randn(1, 1, 32, 32, 3, dtype=torch.float32)
    is_vision = torch.tensor([[False, True, False, False, False]], dtype=torch.bool)
    vision_slot_indices = torch.tensor([[0, 0, 0, 0, 0]], dtype=torch.long)
    pos_ids = torch.tensor(
        [[[0, 0], [0, 0], [1, 1], [2, 2], [3, 3]]],
        dtype=torch.long,
    )
    gen_mm = model.generate_greedy(
        prompt,
        max_new_tokens=3,
        pos_ids=pos_ids,
        is_vision=is_vision,
        images=images,
        vision_slot_indices=vision_slot_indices,
    )
    assert gen_mm.shape == (1, 5 + 3)


def test_left_padded_attention_mask_no_nan_and_matches_unpadded() -> None:
    """Regression: left-padded attention_mask must not produce NaN or drift real tokens."""
    torch.manual_seed(123)
    cfg = _tiny_hf_config(arch_mode="hybrid_moe", tie_word_embeddings=True, mtp_num_steps=1)
    cfg.num_hidden_layers = 5  # Layer 3 is GQA, layer 4 is DeltaNet
    model = LumenForCausalLM(cfg)
    model.eval()

    seq_real = torch.tensor([[11, 22, 33]], dtype=torch.long)
    padded_ids = torch.tensor(
        [
            [0, 0, 11, 22, 33],
            [5, 6, 7, 8, 9],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [0, 0, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    with torch.no_grad():
        padded_out = model(input_ids=padded_ids, attention_mask=attention_mask)
        unpadded_out = model(input_ids=seq_real)

    assert padded_out.logits is not None
    assert unpadded_out.logits is not None
    assert torch.isfinite(padded_out.logits).all()

    real_logits_from_padded = padded_out.logits[0:1, 2:, :]
    max_abs_diff = float(torch.max(torch.abs(real_logits_from_padded - unpadded_out.logits)).item())
    assert max_abs_diff < 1e-4, (
        f"Left-padded real-token logits drifted from unpadded: max |Δ|={max_abs_diff}"
    )

