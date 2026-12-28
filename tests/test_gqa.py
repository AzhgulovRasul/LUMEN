"""Tests for GQAAttention (4:1 GQA, QK-Norm, MRoPE, packed-document causal mask)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import AttentionConfig, LumenConfig
from lumen.model.gqa import GQAAttention


def _make_cfg(
    *,
    d_model: int = 128,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    rope_theta: float = 10000.0,
) -> LumenConfig:
    return LumenConfig(
        d_model=d_model,
        num_layers=4,
        attention=AttentionConfig(
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            rope_theta=rope_theta,
        ),
    )


def _text_pos(batch: int, seq_len: int) -> jax.Array:
    return jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :, None], (batch, seq_len, 2))


def test_gqa_shape_param_count_and_no_bias() -> None:
    cfg = _make_cfg(d_model=128, num_heads=8, num_kv_heads=2)
    attn = GQAAttention(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 16, 128))
    pos = _text_pos(2, 16)
    y = attn(x, pos)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    assert jnp.isfinite(y).all()

    head_dim = cfg.d_model // cfg.attention.num_heads
    kv_dim = cfg.attention.num_kv_heads * head_dim
    expected_params = (
        cfg.d_model * cfg.d_model
        + cfg.d_model * kv_dim
        + cfg.d_model * kv_dim
        + cfg.d_model * cfg.d_model
        + 2 * head_dim
    )
    _, params = nnx.split(attn, nnx.Param)
    actual_params = sum(leaf.size for leaf in jax.tree.leaves(params))
    assert actual_params == expected_params

    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
        assert proj.bias is None


def test_gqa_qk_norm_effect() -> None:
    cfg = _make_cfg(d_model=64, num_heads=4, num_kv_heads=1)
    attn = GQAAttention(cfg, rngs=nnx.Rngs(1))
    x = jax.random.normal(jax.random.key(2), (2, 8, 64))
    pos = _text_pos(2, 8)

    # With QK-Norm and bias-free projections, scaling x by c leaves attention weights
    # nearly invariant (up to eps), so attn(c * x) ~= c * attn(x).
    scale = 20.0
    y_base = attn(x, pos)
    y_scaled = attn(x * scale, pos)
    assert jnp.allclose(y_scaled / scale, y_base, atol=1e-3, rtol=1e-3)


def test_gqa_strict_causality() -> None:
    cfg = _make_cfg(d_model=128, num_heads=8, num_kv_heads=2)
    attn = GQAAttention(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 16, 128))
    pos = _text_pos(2, 16)
    y1 = attn(x, pos)

    x_perturbed = x.at[:, 10:, :].add(5.0)
    y2 = attn(x_perturbed, pos)
    delta_past = jnp.max(jnp.abs(y1[:, :10, :] - y2[:, :10, :]))
    assert float(delta_past) == 0.0
    assert float(jnp.max(jnp.abs(y1[:, 10:, :] - y2[:, 10:, :]))) > 0.0


def test_gqa_packed_doc_isolation() -> None:
    cfg = _make_cfg(d_model=128, num_heads=8, num_kv_heads=2)
    attn = GQAAttention(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 12, 128))
    pos = _text_pos(2, 12)
    doc_ids = jnp.array(
        [
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2],
        ],
        dtype=jnp.int32,
    )
    y1 = attn(x, pos, doc_ids=doc_ids)

    # Perturbing doc 0 in batch 0 must not affect doc 1 in batch 0.
    x_doc0_changed = x.at[0, :6, :].add(10.0)
    y2 = attn(x_doc0_changed, pos, doc_ids=doc_ids)
    assert float(jnp.max(jnp.abs(y1[0, 6:, :] - y2[0, 6:, :]))) == 0.0
    assert float(jnp.max(jnp.abs(y1[1] - y2[1]))) == 0.0

    # Perturbing doc 1 in batch 1 must not affect doc 0 or doc 2 in batch 1.
    x_doc1_changed = x.at[1, 3:7, :].add(10.0)
    y3 = attn(x_doc1_changed, pos, doc_ids=doc_ids)
    assert float(jnp.max(jnp.abs(y1[1, :3, :] - y3[1, :3, :]))) == 0.0
    assert float(jnp.max(jnp.abs(y1[1, 7:, :] - y3[1, 7:, :]))) == 0.0


def test_gqa_bf16_dtype_and_finite_grads() -> None:
    cfg = _make_cfg(d_model=128, num_heads=8, num_kv_heads=2)
    attn = GQAAttention(cfg, rngs=nnx.Rngs(3))
    x_f32 = jax.random.normal(jax.random.key(4), (2, 12, 128))
    pos = _text_pos(2, 12)
    doc_ids = jnp.array([[0] * 6 + [1] * 6, [0] * 4 + [1] * 8], dtype=jnp.int32)

    y_bf16 = attn(x_f32.astype(jnp.bfloat16), pos, doc_ids=doc_ids)
    assert y_bf16.dtype == jnp.bfloat16
    assert jnp.isfinite(y_bf16).all()

    def loss_fn(mod: GQAAttention) -> jax.Array:
        return jnp.mean(mod(x_f32, pos, doc_ids=doc_ids) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(attn)
    assert jnp.isfinite(loss)
    grad_leaves = jax.tree.leaves(grads)
    assert len(grad_leaves) > 0
    assert all(jnp.isfinite(g).all() for g in grad_leaves)
    assert all(jnp.any(g != 0.0) for g in grad_leaves)
