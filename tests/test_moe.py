"""Tests for SwiGLU and ModalityAwareMoE."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import LumenConfig, MoEConfig
from lumen.model.moe import ModalityAwareMoE, MoEOutput, SwiGLU, update_router_biases


def test_router_bias_zero_grad_and_rebalances() -> None:
    cfg = LumenConfig(
        d_model=64,
        num_layers=4,
        moe=MoEConfig(num_routed_experts=8, top_k=2, d_ff_exp=32),
    )
    moe = ModalityAwareMoE(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 16, 64))
    is_vis = jnp.zeros((2, 16), dtype=jnp.bool_)
    bias = jnp.zeros((8,))

    grad_bias = jax.grad(lambda b: jnp.sum(moe(x, is_vis, b).hidden ** 2))(bias)
    assert jnp.allclose(grad_bias, 0.0)

    skewed_loads = jnp.array([0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    new_bias = update_router_biases(bias, skewed_loads, gamma=0.01)
    assert new_bias[0] < 0.0
    assert new_bias[2] > 0.0

    # Also verify batched (num_moe_layers, num_routed_experts) update works
    batched_bias = jnp.zeros((3, 8))
    batched_loads = jnp.broadcast_to(skewed_loads, (3, 8))
    new_batched_bias = update_router_biases(batched_bias, batched_loads, gamma=0.01)
    assert new_batched_bias.shape == (3, 8)
    assert jnp.all(new_batched_bias[:, 0] < 0.0)
    assert jnp.all(new_batched_bias[:, 2] > 0.0)


def test_text_only_zero_vision_grads() -> None:
    cfg = LumenConfig(
        d_model=64,
        num_layers=4,
        moe=MoEConfig(num_routed_experts=8, top_k=2, d_ff_exp=32),
    )
    moe = ModalityAwareMoE(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 16, 64))
    is_vis = jnp.zeros((2, 16), dtype=jnp.bool_)
    bias = jnp.zeros((8,))

    def loss_fn(m: ModalityAwareMoE) -> jax.Array:
        out = m(x, is_vis, bias)
        return jnp.mean(out.hidden**2) + out.z_loss

    loss, grads = nnx.value_and_grad(loss_fn)(moe)
    assert jnp.isfinite(loss)
    for leaf in jax.tree.leaves(grads["shared_vision"]):
        assert jnp.allclose(leaf, 0.0)
    for leaf in jax.tree.leaves(grads["router_vision"]):
        assert jnp.allclose(leaf, 0.0)
    # Text pathway must receive non-zero gradients
    assert any(not jnp.allclose(leaf, 0.0) for leaf in jax.tree.leaves(grads["shared_text"]))
    assert any(not jnp.allclose(leaf, 0.0) for leaf in jax.tree.leaves(grads["router_text"]))


def test_multimodal_batch_routes_both_modalities() -> None:
    cfg = LumenConfig(
        d_model=64,
        num_layers=4,
        moe=MoEConfig(num_routed_experts=8, top_k=2, d_ff_exp=32),
    )
    moe = ModalityAwareMoE(cfg, rngs=nnx.Rngs(1))
    x = jax.random.normal(jax.random.key(2), (2, 16, 64))
    is_vis = jnp.array(
        [
            [False] * 8 + [True] * 8,
            [True] * 4 + [False] * 12,
        ],
        dtype=jnp.bool_,
    )
    bias = jnp.zeros((8,))

    def loss_fn(m: ModalityAwareMoE) -> jax.Array:
        out = m(x, is_vis, bias)
        return jnp.mean(out.hidden**2) + out.z_loss

    loss, grads = nnx.value_and_grad(loss_fn)(moe)
    assert jnp.isfinite(loss)
    for key in ("shared_text", "shared_vision", "router_text", "router_vision"):
        leaves = jax.tree.leaves(grads[key])
        assert len(leaves) > 0
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
        assert any(not jnp.allclose(leaf, 0.0) for leaf in leaves), f"Zero grad for {key}"


def test_moe_output_shapes_and_param_parity() -> None:
    cfg = LumenConfig(
        d_model=64,
        num_layers=4,
        moe=MoEConfig(
            num_routed_experts=8,
            num_shared_text_experts=1,
            num_shared_vision_experts=1,
            top_k=2,
            d_ff_exp=32,
            d_ff_dense=128,
        ),
    )
    # SwiGLU standalone check
    swiglu = SwiGLU(cfg.d_model, cfg.moe.d_ff_dense, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(0), (2, 16, cfg.d_model))
    y = swiglu(x)
    assert y.shape == x.shape
    swiglu_params = sum(leaf.size for leaf in jax.tree.leaves(nnx.state(swiglu, nnx.Param)))
    assert swiglu_params == 3 * cfg.d_model * cfg.moe.d_ff_dense

    # ModalityAwareMoE shape, JIT, and exact parameter parity check
    moe = ModalityAwareMoE(cfg, rngs=nnx.Rngs(0))
    is_vis = jnp.zeros((2, 16), dtype=jnp.bool_)
    bias = jnp.zeros((cfg.moe.num_routed_experts,))

    out = jax.jit(lambda m, inp, vis, b: m(inp, vis, b))(moe, x, is_vis, bias)
    assert isinstance(out, MoEOutput)
    assert out.hidden.shape == (2, 16, cfg.d_model)
    assert out.expert_loads.shape == (cfg.moe.num_routed_experts,)
    assert out.z_loss.shape == ()
    assert jnp.isfinite(out.hidden).all()
    assert jnp.isfinite(out.z_loss)
    assert jnp.isclose(jnp.sum(out.expert_loads), 1.0, atol=1e-5)

    actual_params = sum(leaf.size for leaf in jax.tree.leaves(nnx.state(moe, nnx.Param)))
    n_total_exp = (
        cfg.moe.num_routed_experts
        + cfg.moe.num_shared_text_experts
        + cfg.moe.num_shared_vision_experts
    )
    expected_params = (
        n_total_exp * 3 * cfg.d_model * cfg.moe.d_ff_exp
        + 2 * cfg.d_model * cfg.moe.num_routed_experts
    )
    assert actual_params == expected_params
