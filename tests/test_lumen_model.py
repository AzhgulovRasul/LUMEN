"""Tests for MTPHead, LumenBlock, LumenModel, and compute_lumen_loss."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from lumen.config import (
    ArchitectureMode,
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    count_parameters,
    load_config,
)
from lumen.model.lumen import LumenModel, LumenOutput, compute_lumen_loss
from lumen.model.mtp import MTPHead


def _tiny_cfg(
    arch_mode: ArchitectureMode = "hybrid_moe",
    *,
    tie_embeddings: bool = True,
    mtp_steps: int = 2,
) -> LumenConfig:
    return LumenConfig(
        arch_mode=arch_mode,
        vocab_size=512,
        d_model=64,
        num_layers=4,
        gqa_interval=4,
        tie_embeddings=tie_embeddings,
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
        moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
        mtp=MTPConfig(num_steps=mtp_steps, loss_weight=0.3),
    )


def _count_nnx_params(model: nnx.Module) -> int:
    return int(sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param))))


@pytest.mark.parametrize("mode", ["hybrid_moe", "dense", "gqa_moe"])
def test_all_modes_forward_backward_and_param_parity(mode: ArchitectureMode) -> None:
    cfg = _tiny_cfg(arch_mode=mode, tie_embeddings=True)
    model = LumenModel(cfg, rngs=nnx.Rngs(0))

    actual = _count_nnx_params(model)
    expected = count_parameters(cfg).total
    assert actual == expected

    ids = jax.random.randint(jax.random.key(0), (2, 16), 0, cfg.vocab_size)
    pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :, None], (2, 16, 2))
    is_vis = jnp.zeros((2, 16), dtype=jnp.bool_)
    mask = jnp.ones((2, 16), dtype=jnp.float32)

    out = model(ids, pos, is_vis)
    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert out.mtp_logits is not None and out.mtp_logits.shape == (2, 16, cfg.vocab_size)
    if mode == "dense":
        assert out.expert_loads is None
    else:
        assert out.expert_loads is not None
        assert out.expert_loads.shape == (cfg.num_layers - 1, cfg.moe.num_routed_experts)

    def loss_fn(m: LumenModel) -> jax.Array:
        return compute_lumen_loss(m(ids, pos, is_vis), ids, mask, cfg)[0]

    loss, grads = nnx.value_and_grad(loss_fn)(model)
    assert jnp.isfinite(loss)
    grad_leaves = jax.tree.leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in grad_leaves)


def test_untied_embeddings_and_no_mtp_param_parity() -> None:
    cfg = _tiny_cfg(arch_mode="hybrid_moe", tie_embeddings=False, mtp_steps=1)
    model = LumenModel(cfg, rngs=nnx.Rngs(1))

    assert _count_nnx_params(model) == count_parameters(cfg).total
    assert model.lm_head is not None
    assert model.mtp is None

    ids = jax.random.randint(jax.random.key(2), (1, 12), 0, cfg.vocab_size)
    pos = jnp.broadcast_to(jnp.arange(12, dtype=jnp.int32)[None, :, None], (1, 12, 2))
    is_vis = jnp.zeros((1, 12), dtype=jnp.bool_)
    out = model(ids, pos, is_vis)
    assert out.logits.shape == (1, 12, cfg.vocab_size)
    assert out.mtp_logits is None


def test_rung0_145m_eval_shape_param_parity() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "rung0_145m.yaml"
    cfg = load_config(cfg_path)
    abstract_model = nnx.eval_shape(lambda: LumenModel(cfg, rngs=nnx.Rngs(0)))
    actual = sum(x.size for x in jax.tree.leaves(nnx.state(abstract_model, nnx.Param)))
    expected = count_parameters(cfg).total
    assert actual == expected


def test_multimodal_mask_and_mtp_loss() -> None:
    cfg = _tiny_cfg(arch_mode="hybrid_moe")
    model = LumenModel(cfg, rngs=nnx.Rngs(0))

    # Verify Task 8 state path contract for shared_vision inside MoE blocks
    _, params = nnx.split(model, nnx.Param)
    assert "shared_vision" in params["blocks"][1]["ffn"]

    ids = jax.random.randint(jax.random.key(0), (1, 16), 0, cfg.vocab_size)
    vis = jax.random.normal(jax.random.key(1), (1, 16, cfg.d_model))
    is_vis = jnp.array([[False] * 4 + [True] * 4 + [False] * 8], dtype=jnp.bool_)
    pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :, None], (1, 16, 2))
    loss_mask = (~is_vis).astype(jnp.float32)

    out = model(ids, pos, is_vis, vision_embeds=vis)
    assert out.mtp_logits is not None and out.mtp_logits.shape == out.logits.shape

    def loss_fn(m: LumenModel) -> tuple[jax.Array, dict[str, jax.Array]]:
        return compute_lumen_loss(m(ids, pos, is_vis, vision_embeds=vis), ids, loss_mask, cfg)

    (total, metrics), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    assert jnp.isfinite(total)
    for key in ("ce_loss", "mtp_loss", "z_loss", "total_loss"):
        assert key in metrics and jnp.isfinite(metrics[key])
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(grads))


def test_compute_lumen_loss_manual_next_2_token_parity() -> None:
    cfg = _tiny_cfg(arch_mode="hybrid_moe", mtp_steps=2)
    b, t, v = 2, 8, cfg.vocab_size
    logits = jax.random.normal(jax.random.key(10), (b, t, v), dtype=jnp.float32)
    mtp_logits = jax.random.normal(jax.random.key(11), (b, t, v), dtype=jnp.float32)
    targets = jax.random.randint(jax.random.key(12), (b, t), 0, v)
    loss_mask = jnp.array(
        [
            [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        ],
        dtype=jnp.float32,
    )
    z_loss = jnp.asarray(0.0125, dtype=jnp.float32)
    output = LumenOutput(logits=logits, mtp_logits=mtp_logits, expert_loads=None, z_loss=z_loss)

    total, metrics = compute_lumen_loss(output, targets, loss_mask, cfg)

    # Manual next-1-token CE
    lp1 = jax.nn.log_softmax(logits[:, :-1, :], axis=-1)
    nll1 = -jnp.take_along_axis(lp1, targets[:, 1:, None], axis=-1)[..., 0]
    m1 = loss_mask[:, 1:]
    expected_ce = jnp.sum(nll1 * m1) / jnp.sum(m1)

    # Manual next-2-token CE
    lp2 = jax.nn.log_softmax(mtp_logits[:, :-2, :], axis=-1)
    nll2 = -jnp.take_along_axis(lp2, targets[:, 2:, None], axis=-1)[..., 0]
    m2 = loss_mask[:, 2:]
    expected_mtp = jnp.sum(nll2 * m2) / jnp.sum(m2)

    expected_total = expected_ce + cfg.mtp.loss_weight * expected_mtp + z_loss

    assert jnp.allclose(metrics["ce_loss"], expected_ce, atol=1e-6)
    assert jnp.allclose(metrics["mtp_loss"], expected_mtp, atol=1e-6)
    assert jnp.allclose(metrics["z_loss"], z_loss, atol=1e-6)
    assert jnp.allclose(metrics["total_loss"], expected_total, atol=1e-6)
    assert jnp.allclose(total, expected_total, atol=1e-6)


def test_mtp_head_doc_isolation() -> None:
    cfg = _tiny_cfg(arch_mode="hybrid_moe")
    head = MTPHead(cfg, rngs=nnx.Rngs(3))

    hidden = jax.random.normal(jax.random.key(20), (1, 10, cfg.d_model))
    next_embeds = jax.random.normal(jax.random.key(21), (1, 10, cfg.d_model))
    pos = jnp.broadcast_to(jnp.arange(10, dtype=jnp.int32)[None, :, None], (1, 10, 2))
    doc_ids = jnp.array([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]], dtype=jnp.int32)

    out_a = head(hidden, next_embeds, pos, doc_ids=doc_ids)
    # Perturb doc 0 only -> doc 1 outputs must be strictly unaffected
    hidden_perturbed = hidden.at[:, :5, :].set(hidden[:, :5, :] + 10.0)
    out_b = head(hidden_perturbed, next_embeds, pos, doc_ids=doc_ids)

    assert out_a.shape == (1, 10, cfg.d_model)
    assert jnp.allclose(out_a[:, 5:, :], out_b[:, 5:, :], atol=1e-6)
