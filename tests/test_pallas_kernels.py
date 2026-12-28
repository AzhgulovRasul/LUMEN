"""Tests for Pallas SplashAttention and MXU-optimized chunked DeltaNet kernels."""

from __future__ import annotations

from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    MTPConfig,
)
from lumen.model.deltanet import gated_deltanet_chunked, gated_deltanet_recurrent
from lumen.model.kernels import (
    deltanet_chunked_dispatch,
    deltanet_chunked_tpu,
    gqa_attention_portable,
    gqa_attention_splash,
    resolve_attention_backend,
)
from lumen.model.lumen import LumenModel, compute_lumen_loss


def test_backend_config_validation_and_resolution() -> None:
    with pytest.raises(ValueError, match="attention_backend"):
        AttentionConfig(attention_backend=cast(Any, "triton"))
    with pytest.raises(ValueError, match="kernel_backend"):
        DeltaNetConfig(kernel_backend=cast(Any, "cuda"))

    assert resolve_attention_backend("portable", 256) == "portable"
    assert resolve_attention_backend("pallas", 16) == "pallas"
    if jax.default_backend() != "tpu":
        assert resolve_attention_backend("auto", 256) == "portable"


def test_splash_attention_parity_and_gradients() -> None:
    key = jax.random.key(0)
    k_q, k_k, k_v = jax.random.split(key, 3)
    b, t, h_q, h_kv, d = 2, 128, 4, 2, 64

    q_f32 = jax.random.normal(k_q, (b, t, h_q, d), dtype=jnp.float32) * 0.5
    k_f32 = jax.random.normal(k_k, (b, t, h_kv, d), dtype=jnp.float32) * 0.5
    v_f32 = jax.random.normal(k_v, (b, t, h_kv, d), dtype=jnp.float32) * 0.5

    # FP32 parity (GQA 4:2)
    ref_f32 = gqa_attention_portable(q_f32, k_f32, v_f32)
    spl_f32 = gqa_attention_splash(q_f32, k_f32, v_f32, interpret=True)
    assert spl_f32.shape == ref_f32.shape
    assert spl_f32.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(spl_f32 - ref_f32))) < 1e-4

    # BF16 parity (MHA 4:4)
    k_bf16 = jnp.repeat(k_f32, h_q // h_kv, axis=2).astype(jnp.bfloat16)
    v_bf16 = jnp.repeat(v_f32, h_q // h_kv, axis=2).astype(jnp.bfloat16)
    q_bf16 = q_f32.astype(jnp.bfloat16)
    ref_bf16 = gqa_attention_portable(q_bf16, k_bf16, v_bf16)
    spl_bf16 = gqa_attention_splash(q_bf16, k_bf16, v_bf16, interpret=True)
    assert spl_bf16.dtype == jnp.bfloat16
    assert float(jnp.max(jnp.abs(spl_bf16.astype(jnp.float32) - ref_bf16.astype(jnp.float32)))) < 1e-3

    # Backward gradient parity in FP32
    def loss_ref(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        return jnp.mean(gqa_attention_portable(q, k, v) ** 2)

    def loss_spl(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
        return jnp.mean(gqa_attention_splash(q, k, v, interpret=True) ** 2)

    g_ref = jax.grad(loss_ref, argnums=(0, 1, 2))(q_f32, k_f32, v_f32)
    g_spl = jax.grad(loss_spl, argnums=(0, 1, 2))(q_f32, k_f32, v_f32)
    for gr, gs in zip(g_ref, g_spl, strict=True):
        assert bool(jnp.all(jnp.isfinite(gs)))
        assert float(jnp.max(jnp.abs(gs - gr))) < 1e-3


def test_splash_non_multiple_128_and_deltanet_extreme_gates() -> None:
    """Review Focus #5: T=70 with doc_ids starting at 0 in SplashAttention and extreme DeltaNet gates."""
    key = jax.random.key(42)
    k_q, k_k, k_v, k_a, k_b = jax.random.split(key, 5)
    b, t, h, d = 2, 70, 4, 32

    doc_ids = jnp.array(
        [
            [0] * 17 + [1] * 28 + [2] * 25,
            [0] * 11 + [1] * 35 + [2] * 24,
        ],
        dtype=jnp.int32,
    )

    # 1. SplashAttention on T = 70 (non-multiple of 128) with packed doc_ids starting at 0
    q_s = jax.random.normal(k_q, (b, t, h, d), dtype=jnp.float32) * 0.5
    k_s = jax.random.normal(k_k, (b, t, 2, d), dtype=jnp.float32) * 0.5
    v_s = jax.random.normal(k_v, (b, t, 2, d), dtype=jnp.float32) * 0.5

    ref_s = gqa_attention_portable(q_s, k_s, v_s, doc_ids=doc_ids)
    spl_s = gqa_attention_splash(q_s, k_s, v_s, doc_ids=doc_ids, interpret=True)
    assert spl_s.shape == (b, t, h, d)
    assert bool(jnp.all(jnp.isfinite(spl_s)))
    assert float(jnp.max(jnp.abs(spl_s - ref_s))) < 1e-4

    # Cross-doc & padding isolation: perturbing doc 0 in batch 0 must not affect doc 1 or doc 2.
    q_pert = q_s.at[0, :17].add(10.0)
    k_pert = k_s.at[0, :17].add(10.0)
    v_pert = v_s.at[0, :17].add(10.0)
    spl_pert = gqa_attention_splash(q_pert, k_pert, v_pert, doc_ids=doc_ids, interpret=True)
    assert float(jnp.max(jnp.abs(spl_pert[0, 17:] - spl_s[0, 17:]))) == 0.0
    assert float(jnp.max(jnp.abs(spl_pert[1] - spl_s[1]))) == 0.0

    # Gradients on T=70 padded SplashAttention
    g_ref_s = jax.grad(
        lambda q, k, v: jnp.mean(gqa_attention_portable(q, k, v, doc_ids=doc_ids) ** 2),
        argnums=(0, 1, 2),
    )(q_s, k_s, v_s)
    g_spl_s = jax.grad(
        lambda q, k, v: jnp.mean(
            gqa_attention_splash(q, k, v, doc_ids=doc_ids, interpret=True) ** 2
        ),
        argnums=(0, 1, 2),
    )(q_s, k_s, v_s)
    for gr, gs in zip(g_ref_s, g_spl_s, strict=True):
        assert bool(jnp.all(jnp.isfinite(gs)))
        assert float(jnp.max(jnp.abs(gs - gr))) < 1e-3

    # 2. deltanet_chunked_tpu with extreme alpha/beta, T=70, mid-chunk doc_ids resets
    q_d = jax.random.normal(k_q, (b, t, h, d), dtype=jnp.float32)
    k_d = jax.random.normal(k_k, (b, t, h, d), dtype=jnp.float32)
    q_d = q_d / (jnp.linalg.norm(q_d, axis=-1, keepdims=True) + 1e-6)
    k_d = k_d / (jnp.linalg.norm(k_d, axis=-1, keepdims=True) + 1e-6)
    v_d = jax.random.normal(k_v, (b, t, h, d), dtype=jnp.float32)

    # Mix extreme alpha near 1e-5 and 0.9999, and extreme beta near 0.0 and 1.0
    a_sel = jax.random.bernoulli(k_a, 0.5, (b, t, h))
    b_sel = jax.random.bernoulli(k_b, 0.5, (b, t, h))
    alpha = jnp.where(a_sel, 0.9999, 1e-5).astype(jnp.float32)
    beta = jnp.where(b_sel, 1.0, 0.0).astype(jnp.float32)

    ref_rec = gated_deltanet_recurrent(q_d, k_d, v_d, alpha, beta, doc_ids=doc_ids)
    ref_chk = gated_deltanet_chunked(q_d, k_d, v_d, alpha, beta, chunk_size=32, doc_ids=doc_ids)
    tpu_chk = deltanet_chunked_tpu(q_d, k_d, v_d, alpha, beta, chunk_size=32, doc_ids=doc_ids)
    disp_chk = deltanet_chunked_dispatch(
        q_d, k_d, v_d, alpha, beta, chunk_size=32, doc_ids=doc_ids, backend="pallas"
    )

    assert bool(jnp.all(jnp.isfinite(tpu_chk)))
    assert float(jnp.max(jnp.abs(tpu_chk - ref_rec))) < 1e-4
    assert float(jnp.max(jnp.abs(tpu_chk - ref_chk))) < 1e-4
    assert float(jnp.max(jnp.abs(disp_chk - tpu_chk))) == 0.0

    # Adversarial collinear keys with alpha=0.9999, beta=1.0, chunk_size=64
    k_collinear = jnp.broadcast_to(k_d[:, :1, :, :], (b, t, h, d))
    alpha_hi = jnp.full((b, t, h), 0.9999, dtype=jnp.float32)
    beta_hi = jnp.ones((b, t, h), dtype=jnp.float32)
    ref_col = gated_deltanet_recurrent(q_d, k_collinear, v_d, alpha_hi, beta_hi, doc_ids=doc_ids)
    tpu_col = deltanet_chunked_tpu(
        q_d, k_collinear, v_d, alpha_hi, beta_hi, chunk_size=64, doc_ids=doc_ids
    )
    assert bool(jnp.all(jnp.isfinite(tpu_col)))
    assert float(jnp.max(jnp.abs(tpu_col - ref_col))) < 1e-4

    # Gradients through deltanet_chunked_tpu vs gated_deltanet_chunked
    def dn_loss_ref(
        q: jax.Array, k: jax.Array, v: jax.Array, a: jax.Array, bt: jax.Array
    ) -> jax.Array:
        return jnp.mean(gated_deltanet_chunked(q, k, v, a, bt, chunk_size=32, doc_ids=doc_ids) ** 2)

    def dn_loss_tpu(
        q: jax.Array, k: jax.Array, v: jax.Array, a: jax.Array, bt: jax.Array
    ) -> jax.Array:
        return jnp.mean(deltanet_chunked_tpu(q, k, v, a, bt, chunk_size=32, doc_ids=doc_ids) ** 2)

    g_dn_ref = jax.grad(dn_loss_ref, argnums=(0, 1, 2, 3, 4))(q_d, k_d, v_d, alpha, beta)
    g_dn_tpu = jax.grad(dn_loss_tpu, argnums=(0, 1, 2, 3, 4))(q_d, k_d, v_d, alpha, beta)
    for gr, gt in zip(g_dn_ref, g_dn_tpu, strict=True):
        assert bool(jnp.all(jnp.isfinite(gt)))
        assert float(jnp.max(jnp.abs(gt - gr))) < 1e-3


def test_lumen_model_pallas_backend_end_to_end() -> None:
    def _make_cfg(backend: Literal["auto", "portable", "pallas"]) -> LumenConfig:
        return LumenConfig(
            arch_mode="hybrid_moe",
            vocab_size=512,
            d_model=64,
            num_layers=4,
            gqa_interval=4,
            tie_embeddings=True,
            attention=AttentionConfig(
                num_heads=4,
                num_kv_heads=2,
                attention_backend=backend,
            ),
            deltanet=DeltaNetConfig(
                num_heads=4,
                chunk_size=16,
                kernel_backend=backend,
            ),
            moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
            mtp=MTPConfig(num_steps=2, loss_weight=0.3),
        )

    cfg_port = _make_cfg("portable")
    cfg_pal = _make_cfg("pallas")
    model_port = LumenModel(cfg_port, rngs=nnx.Rngs(0))
    model_pal = LumenModel(cfg_pal, rngs=nnx.Rngs(0))

    b, t = 2, 32
    ids = jax.random.randint(jax.random.key(7), (b, t), 0, cfg_port.vocab_size)
    pos = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :, None], (b, t, 2))
    is_vis = jnp.zeros((b, t), dtype=jnp.bool_)
    doc_ids = jnp.array([[0] * 16 + [1] * 16, [0] * 10 + [1] * 22], dtype=jnp.int32)
    mask = jnp.ones((b, t), dtype=jnp.float32)

    out_port = model_port(ids, pos, is_vis, doc_ids=doc_ids)
    out_pal = model_pal(ids, pos, is_vis, doc_ids=doc_ids)

    assert float(jnp.max(jnp.abs(out_pal.logits - out_port.logits))) < 1e-3
    assert out_port.mtp_logits is not None and out_pal.mtp_logits is not None
    assert float(jnp.max(jnp.abs(out_pal.mtp_logits - out_port.mtp_logits))) < 1e-3

    def loss_fn(m: LumenModel, cfg: LumenConfig) -> jax.Array:
        return compute_lumen_loss(
            m(ids, pos, is_vis, doc_ids=doc_ids), ids, mask, cfg, doc_ids=doc_ids
        )[0]

    loss_port, grads_port = nnx.value_and_grad(lambda m: loss_fn(m, cfg_port))(model_port)
    loss_pal, grads_pal = nnx.value_and_grad(lambda m: loss_fn(m, cfg_pal))(model_pal)

    assert bool(jnp.isfinite(loss_pal))
    assert abs(float(loss_pal) - float(loss_port)) < 1e-3
    for gp, gpal in zip(jax.tree.leaves(grads_port), jax.tree.leaves(grads_pal), strict=True):
        assert bool(jnp.all(jnp.isfinite(gpal)))
        assert float(jnp.max(jnp.abs(gpal - gp))) < 1e-3
