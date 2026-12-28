"""Tests for GatedDeltaNet: recurrent reference, chunked WY scan, causality, and doc isolation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import DeltaNetConfig, LumenConfig, _deltanet_params
from lumen.model.deltanet import (
    GatedDeltaNet,
    gated_deltanet_chunked,
    gated_deltanet_recurrent,
)


def _sample_inputs(
    seed: int, b: int, t: int, h: int, d: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    keys = jax.random.split(jax.random.key(seed), 5)
    q = jax.random.normal(keys[0], (b, t, h, d))
    q = q / (jnp.linalg.norm(q, axis=-1, keepdims=True) + 1e-6)
    k = jax.random.normal(keys[1], (b, t, h, d))
    k = k / (jnp.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = jax.random.normal(keys[2], (b, t, h, d))
    alpha = jax.nn.sigmoid(jax.random.normal(keys[3], (b, t, h)) + 1.5)
    beta = jax.nn.sigmoid(jax.random.normal(keys[4], (b, t, h)))
    return q, k, v, alpha, beta


def test_chunked_matches_recurrent() -> None:
    """Chunked WY scan must match recurrent reference on exact and padded lengths."""
    q, k, v, alpha, beta = _sample_inputs(seed=0, b=2, t=48, h=4, d=16)
    o_rec = gated_deltanet_recurrent(q, k, v, alpha, beta)
    o_chk = gated_deltanet_chunked(q, k, v, alpha, beta, chunk_size=16)
    assert o_rec.shape == (2, 48, 4, 16)
    assert o_chk.shape == (2, 48, 4, 16)
    assert jnp.allclose(o_rec, o_chk, atol=1e-4, rtol=1e-4)

    # Also verify non-multiple-of-chunk_size T (padding path)
    q_odd, k_odd, v_odd, a_odd, b_odd = _sample_inputs(seed=7, b=2, t=43, h=4, d=16)
    o_rec_odd = gated_deltanet_recurrent(q_odd, k_odd, v_odd, a_odd, b_odd)
    o_chk_odd = gated_deltanet_chunked(q_odd, k_odd, v_odd, a_odd, b_odd, chunk_size=16)
    assert jnp.allclose(o_rec_odd, o_chk_odd, atol=1e-4, rtol=1e-4)


def test_chunked_matches_recurrent_with_doc_ids() -> None:
    """Chunked WY must match recurrent across chunk-edge and mid-chunk doc boundaries with finite grads."""
    q, k, v, alpha, beta = _sample_inputs(seed=1, b=2, t=48, h=4, d=16)
    # Boundaries at 10 (mid-chunk 0), 16 (chunk edge), 25 (mid-chunk 1), 37 (mid-chunk 2)
    doc_row_0 = [0] * 10 + [1] * 6 + [2] * 9 + [3] * 12 + [4] * 11
    doc_row_1 = [0] * 16 + [1] * 16 + [2] * 5 + [3] * 11
    doc_ids = jnp.array([doc_row_0, doc_row_1], dtype=jnp.int32)

    o_rec = gated_deltanet_recurrent(q, k, v, alpha, beta, doc_ids=doc_ids)
    o_chk = gated_deltanet_chunked(q, k, v, alpha, beta, chunk_size=16, doc_ids=doc_ids)
    assert jnp.allclose(o_rec, o_chk, atol=1e-4, rtol=1e-4)

    def loss_rec(
        q_: jax.Array, k_: jax.Array, v_: jax.Array, a_: jax.Array, b_: jax.Array
    ) -> jax.Array:
        return jnp.sum(gated_deltanet_recurrent(q_, k_, v_, a_, b_, doc_ids=doc_ids) ** 2)

    def loss_chk(
        q_: jax.Array, k_: jax.Array, v_: jax.Array, a_: jax.Array, b_: jax.Array
    ) -> jax.Array:
        return jnp.sum(
            gated_deltanet_chunked(q_, k_, v_, a_, b_, chunk_size=16, doc_ids=doc_ids) ** 2
        )

    grads_rec = jax.grad(loss_rec, argnums=(0, 1, 2, 3, 4))(q, k, v, alpha, beta)
    grads_chk = jax.grad(loss_chk, argnums=(0, 1, 2, 3, 4))(q, k, v, alpha, beta)
    for g_rec, g_chk in zip(grads_rec, grads_chk, strict=True):
        assert jnp.isfinite(g_chk).all()
        assert jnp.allclose(g_rec, g_chk, atol=1e-3, rtol=1e-3)


def test_deltanet_strictly_causal_and_doc_isolated() -> None:
    """Perturbing future tokens or prior packed documents must not affect target tokens."""
    cfg = LumenConfig(
        d_model=128,
        num_layers=4,
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=16, conv_kernel_size=4),
    )
    layer = GatedDeltaNet(cfg, rngs=nnx.Rngs(0))

    # Verify exact analytical parameter parity with _deltanet_params(cfg)
    actual_params = sum(p.size for p in jax.tree.leaves(nnx.state(layer, nnx.Param)))
    assert actual_params == _deltanet_params(cfg)

    x = jax.random.normal(jax.random.key(2), (1, 32, 128))
    y1 = layer(x)
    assert y1.shape == x.shape

    # Strict causality: perturbing tokens >= 20 must yield exact 0 delta on tokens < 20
    y2 = layer(x.at[:, 20:, :].add(5.0))
    assert jnp.allclose(y1[:, :20, :], y2[:, :20, :], atol=1e-5)

    # Doc isolation on chunk edge (16): both Conv1D and recurrence must reset
    doc_ids_edge = jnp.array([[0] * 16 + [1] * 16], dtype=jnp.int32)
    d1 = layer(x, doc_ids=doc_ids_edge)
    d2 = layer(x.at[:, :16, :].add(5.0), doc_ids=doc_ids_edge)
    assert jnp.allclose(d1[:, 16:, :], d2[:, 16:, :], atol=1e-5)

    # Doc isolation mid-chunk (11): both Conv1D and recurrence must reset
    doc_ids_mid = jnp.array([[0] * 11 + [1] * 21], dtype=jnp.int32)
    m1 = layer(x, doc_ids=doc_ids_mid)
    m2 = layer(x.at[:, :11, :].add(5.0), doc_ids=doc_ids_mid)
    assert jnp.allclose(m1[:, 11:, :], m2[:, 11:, :], atol=1e-5)


def test_deltanet_grad_finite_and_dtype_preserved() -> None:
    """BF16 inputs must preserve BF16 output dtype and produce finite gradients."""
    cfg = LumenConfig(
        d_model=64,
        num_layers=4,
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=16, conv_kernel_size=4),
    )
    layer = GatedDeltaNet(cfg, rngs=nnx.Rngs(3))
    x = jax.random.normal(jax.random.key(4), (2, 24, 64)).astype(jnp.bfloat16)
    doc_ids = jnp.array([[0] * 10 + [1] * 14, [0] * 16 + [1] * 8], dtype=jnp.int32)

    out = layer(x, doc_ids=doc_ids)
    assert out.shape == x.shape
    assert out.dtype == jnp.bfloat16
    assert jnp.isfinite(out).all()

    def loss_fn(model: GatedDeltaNet, inp: jax.Array) -> jax.Array:
        y = model(inp, doc_ids=doc_ids)
        return jnp.mean(y.astype(jnp.float32) ** 2)

    loss, (param_grads, x_grad) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(layer, x)
    assert jnp.isfinite(loss)
    assert jnp.isfinite(x_grad).all()
    for leaf in jax.tree.leaves(param_grads):
        assert jnp.isfinite(leaf).all()
