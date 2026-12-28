"""Tests for RMSNorm, 1D/2D MRoPE, NaViT preprocessing, and NativeVisionStem."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from lumen.config import LumenConfig, VisionConfig, count_parameters
from lumen.model import (
    NativeVisionStem,
    PreprocessedImage,
    RMSNorm,
    apply_mrope,
    preprocess_image,
)


def test_rmsnorm_unit_rms_and_dtype() -> None:
    norm = RMSNorm(64, rngs=nnx.Rngs(0))
    x_f32 = jax.random.normal(jax.random.key(1), (2, 10, 64)) * 7.0
    y_f32 = norm(x_f32)
    assert y_f32.dtype == jnp.float32
    rms = jnp.sqrt(jnp.mean(y_f32**2, axis=-1))
    assert jnp.allclose(rms, 1.0, atol=1e-4)

    x_bf16 = x_f32.astype(jnp.bfloat16)
    y_bf16 = norm(x_bf16)
    assert y_bf16.dtype == jnp.bfloat16
    assert jnp.isfinite(y_bf16).all()


def test_mrope_norm_preserving_and_relative_2d() -> None:
    q = jax.random.normal(jax.random.key(0), (1, 4, 2, 16))
    k = jax.random.normal(jax.random.key(1), (1, 4, 2, 16))
    p1 = jnp.array([[[0, 0], [0, 1], [2, 3], [5, 5]]], dtype=jnp.int32)
    p2 = p1 + jnp.array([[[7, 11]]], dtype=jnp.int32)
    q1, k1 = apply_mrope(q, k, p1)
    q2, k2 = apply_mrope(q, k, p2)
    assert jnp.allclose(jnp.linalg.norm(q1, axis=-1), jnp.linalg.norm(q, axis=-1), atol=1e-4)
    assert jnp.allclose(jnp.linalg.norm(k1, axis=-1), jnp.linalg.norm(k, axis=-1), atol=1e-4)
    assert jnp.allclose(
        jnp.einsum("bthd,bshd->bhts", q1, k1),
        jnp.einsum("bthd,bshd->bhts", q2, k2),
        atol=1e-4,
    )


def test_mrope_gqa_head_broadcast_and_validation() -> None:
    q = jax.random.normal(jax.random.key(2), (2, 6, 8, 32))
    k = jax.random.normal(jax.random.key(3), (2, 6, 2, 32))
    pos = jnp.broadcast_to(jnp.arange(6, dtype=jnp.int32)[None, :, None], (2, 6, 2))
    q_rot, k_rot = apply_mrope(q, k, pos)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape

    q_bad = jax.random.normal(jax.random.key(4), (1, 4, 2, 14))
    k_bad = jax.random.normal(jax.random.key(5), (1, 4, 2, 14))
    with pytest.raises(ValueError, match="divisible by 4"):
        apply_mrope(q_bad, k_bad, pos[:1, :4, :])


def test_preprocess_odd_and_huge_images() -> None:  # Review Focus #4
    for h, w in [(333, 777), (4096, 2048), (128, 128), (1024, 1024)]:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        out = preprocess_image(img, patch_size=16, merge_size=2, max_tokens=1024)
        assert isinstance(out, PreprocessedImage)
        ph, pw = out.pixels.shape[:2]
        assert ph % 32 == 0 and pw % 32 == 0
        gh, gw = out.grid_hw
        assert gh == ph // 32 and gw == pw // 32
        assert gh * gw <= 1024
        assert out.token_coords.shape == (gh * gw, 2)
        assert out.token_coords.dtype == jnp.int32
        assert jnp.min(out.pixels) >= -1.0 and jnp.max(out.pixels) <= 1.0
        # Verify exact (row, col) meshgrid bounds
        assert int(out.token_coords[0, 0]) == 0 and int(out.token_coords[0, 1]) == 0
        assert int(out.token_coords[-1, 0]) == gh - 1 and int(out.token_coords[-1, 1]) == gw - 1
        orig_ratio, new_ratio = w / h, pw / ph
        assert abs(orig_ratio - new_ratio) / orig_ratio < 0.25


def test_native_vision_stem_shape_grad_and_param_count() -> None:
    cfg = LumenConfig(d_model=128, num_layers=4)
    stem = NativeVisionStem(cfg, rngs=nnx.Rngs(0))
    pre = preprocess_image(np.ones((256, 512, 3), dtype=np.uint8) * 128, max_tokens=1024)
    out = stem(pre.pixels)
    assert out.shape == (pre.grid_hw[0] * pre.grid_hw[1], cfg.d_model)
    assert jnp.isfinite(out).all()

    # Exact parameter alignment with count_parameters(cfg).vision_stem
    _, params = nnx.split(stem, nnx.Param)
    actual_params = sum(leaf.size for leaf in jax.tree.leaves(params))
    assert actual_params == count_parameters(cfg).vision_stem

    # End-to-end differentiability
    def loss_fn(model: NativeVisionStem) -> jax.Array:
        return jnp.mean(model(pre.pixels) ** 2)

    loss, grads = nnx.value_and_grad(loss_fn)(stem)
    assert jnp.isfinite(loss)
    grad_leaves = jax.tree.leaves(grads)
    assert len(grad_leaves) > 0
    assert all(jnp.isfinite(g).all() for g in grad_leaves)
    assert any(jnp.any(g != 0.0) for g in grad_leaves)


def test_native_vision_stem_encode_batch_and_patch_size_validation() -> None:
    cfg = LumenConfig(d_model=128, num_layers=4)
    stem = NativeVisionStem(cfg, rngs=nnx.Rngs(0))
    batch = jax.random.normal(jax.random.key(9), (3, 64, 96, 3), dtype=jnp.float32)
    batched = stem.encode_batch(batch)
    stacked = jnp.stack([stem(batch[i]) for i in range(3)], axis=0)
    assert batched.shape == (3, (64 // 32) * (96 // 32), cfg.d_model)
    assert jnp.allclose(batched, stacked, atol=1e-5)

    with pytest.raises(ValueError, match="4"):
        stem.encode_batch(batch[0])

    bad_cfg = LumenConfig(d_model=128, num_layers=4, vision=VisionConfig(patch_size=14))
    with pytest.raises(ValueError, match="16"):
        NativeVisionStem(bad_cfg, rngs=nnx.Rngs(0))
