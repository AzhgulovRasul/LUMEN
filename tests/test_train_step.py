"""Tests for WSD schedule, hybrid Muon + AdamW optimizer, and JIT TrainStep."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    WSDConfig,
)
from lumen.model.lumen import LumenModel
from lumen.train.optimizer import (
    build_optimizer,
    newton_schulz_5,
    partition_muon_adamw,
    scale_by_muon,
)
from lumen.train.schedule import build_wsd_schedule
from lumen.train.step import TrainStepMetrics, make_train_step


def _tiny_cfg(*, tie_embeddings: bool = True) -> LumenConfig:
    return LumenConfig(
        vocab_size=256,
        d_model=64,
        num_layers=4,
        tie_embeddings=tie_embeddings,
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
        moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
        wsd=WSDConfig(warmup_steps=5, stable_steps=20, decay_steps=5, min_lr_ratio=0.1),
    )


def _path_str(path: tuple[Any, ...]) -> str:
    return "/".join(str(p) for p in path).lower()


def test_wsd_schedule_phases() -> None:
    cfg = WSDConfig(warmup_steps=10, stable_steps=20, decay_steps=10, min_lr_ratio=0.1)
    sched = build_wsd_schedule(cfg, base_lr=1.0)

    # Warmup phase
    assert jnp.isclose(sched(0), 0.0, atol=1e-6)
    assert jnp.isclose(sched(5), 0.5, atol=1e-6)
    assert jnp.isclose(sched(10), 1.0, atol=1e-6)

    # Stable phase
    assert jnp.isclose(sched(20), 1.0, atol=1e-6)
    assert jnp.isclose(sched(25), 1.0, atol=1e-6)
    assert jnp.isclose(sched(30), 1.0, atol=1e-6)

    # Cosine decay phase
    assert jnp.isclose(sched(35), 0.55, atol=1e-5)
    assert jnp.isclose(sched(40), 0.1, atol=1e-4)

    # Clamped after decay end
    assert jnp.isclose(sched(100), 0.1, atol=1e-4)

    # Works under JIT with JAX scalar step
    jitted = jax.jit(sched)
    assert jnp.isclose(jitted(jnp.asarray(10, dtype=jnp.int32)), 1.0, atol=1e-6)

    # Edge cases: zero warmup / zero decay
    no_warmup = build_wsd_schedule(
        WSDConfig(warmup_steps=0, stable_steps=10, decay_steps=10, min_lr_ratio=0.2),
        base_lr=2.0,
    )
    assert jnp.isclose(no_warmup(0), 2.0, atol=1e-6)
    assert jnp.isclose(no_warmup(20), 0.4, atol=1e-4)

    no_decay = build_wsd_schedule(
        WSDConfig(warmup_steps=5, stable_steps=10, decay_steps=0, min_lr_ratio=0.1),
        base_lr=2.0,
    )
    assert jnp.isclose(no_decay(0), 0.0, atol=1e-6)
    assert jnp.isclose(no_decay(5), 2.0, atol=1e-6)
    assert jnp.isclose(no_decay(50), 2.0, atol=1e-6)


def test_newton_schulz_5_orthogonalizes() -> None:
    # Tall matrix (m > n): X^T X approximates I_n and aligns closely with polar factor U @ V^T
    g_tall = jax.random.normal(jax.random.key(0), (32, 16), dtype=jnp.float32)
    x_tall = newton_schulz_5(g_tall)
    assert x_tall.shape == g_tall.shape
    assert jnp.all(jnp.isfinite(x_tall))
    u_t, _, vt_t = jnp.linalg.svd(g_tall, full_matrices=False)
    polar_t = u_t @ vt_t
    cos_t = jnp.sum(x_tall * polar_t) / (jnp.linalg.norm(x_tall) * jnp.linalg.norm(polar_t))
    assert float(cos_t) > 0.97
    gram_tall = x_tall.T @ x_tall
    eye_tall = jnp.eye(16, dtype=jnp.float32)
    rel_err_tall = jnp.linalg.norm(gram_tall - eye_tall) / jnp.linalg.norm(eye_tall)
    assert float(rel_err_tall) < 0.45
    s_tall = jnp.linalg.svd(x_tall, compute_uv=False)
    assert float(jnp.min(s_tall)) > 0.65 and float(jnp.max(s_tall)) < 1.25

    # Wide matrix (m < n): X X^T approximates I_m and matches transpose equivariance
    g_wide = jax.random.normal(jax.random.key(1), (16, 32), dtype=jnp.float32)
    x_wide = newton_schulz_5(g_wide)
    assert x_wide.shape == g_wide.shape
    assert jnp.all(jnp.isfinite(x_wide))
    u_w, _, vt_w = jnp.linalg.svd(g_wide, full_matrices=False)
    polar_w = u_w @ vt_w
    cos_w = jnp.sum(x_wide * polar_w) / (jnp.linalg.norm(x_wide) * jnp.linalg.norm(polar_w))
    assert float(cos_w) > 0.97
    gram_wide = x_wide @ x_wide.T
    eye_wide = jnp.eye(16, dtype=jnp.float32)
    rel_err_wide = jnp.linalg.norm(gram_wide - eye_wide) / jnp.linalg.norm(eye_wide)
    assert float(rel_err_wide) < 0.45
    s_wide = jnp.linalg.svd(x_wide, compute_uv=False)
    assert float(jnp.min(s_wide)) > 0.65 and float(jnp.max(s_wide)) < 1.25

    # Transpose equivariance: NS5(G^T) == NS5(G)^T
    assert jnp.allclose(newton_schulz_5(g_tall.T), x_tall.T, atol=1e-5)

    # Zero matrix must return exact finite zeros
    g_zero = jnp.zeros((16, 16), dtype=jnp.float32)
    x_zero = newton_schulz_5(g_zero)
    assert x_zero.shape == g_zero.shape
    assert jnp.all(jnp.isfinite(x_zero))
    assert jnp.array_equal(x_zero, g_zero)

    # Non-2D input must raise ValueError
    with pytest.raises(ValueError, match="2D"):
        newton_schulz_5(jnp.ones((4, 4, 4), dtype=jnp.float32))


def test_muon_aspect_ratio_scaling_flax_convention() -> None:
    # Flax nnx.Linear kernels have shape (in_features, out_features).
    # Muon scales by sqrt(max(1, d_out / d_in)) = sqrt(max(1, cols / rows)).
    tx = scale_by_muon(learning_rate=1.0, momentum=0.95, nesterov=True, weight_decay=0.0)
    g_tall = jax.random.normal(jax.random.key(42), (32, 8), dtype=jnp.float32)  # d_in=32, d_out=8
    g_wide = g_tall.T  # d_in=8, d_out=32 -> sqrt(32 / 8) == 2.0

    params = {"tall": jnp.zeros_like(g_tall), "wide": jnp.zeros_like(g_wide)}
    grads = {"tall": g_tall, "wide": g_wide}
    state = tx.init(params)
    updates_raw, _ = tx.update(grads, state, params)
    updates = cast(dict[str, jax.Array], updates_raw)
    upd_tall = updates["tall"]
    upd_wide = updates["wide"]

    expected_tall = -1.0 * newton_schulz_5(g_tall)
    expected_wide = -2.0 * newton_schulz_5(g_wide)

    assert jnp.allclose(upd_tall, expected_tall, atol=1e-5)
    assert jnp.allclose(upd_wide, expected_wide, atol=1e-5)
    norm_ratio = jnp.linalg.norm(upd_wide) / jnp.linalg.norm(upd_tall)
    assert jnp.isclose(norm_ratio, 2.0, atol=1e-5)


def test_partition_muon_adamw_tied_and_untied() -> None:
    adamw_keywords = ("embed", "lm_head", "router", "norm", "conv", "vision")
    expected_muon_keywords = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "g_proj",
        "a_proj",
        "b_proj",
        "shared_text",
    )

    for tied in (True, False):
        cfg = _tiny_cfg(tie_embeddings=tied)
        model = LumenModel(cfg, rngs=nnx.Rngs(0))
        params = nnx.state(model, nnx.Param)
        labels = partition_muon_adamw(params)

        param_leaves = jax.tree_util.tree_leaves_with_path(params)
        label_leaves = jax.tree_util.tree_leaves_with_path(labels)
        assert len(param_leaves) == len(label_leaves)

        muon_paths: list[str] = []
        adamw_paths: list[str] = []

        for (p_path, leaf), (l_path, label) in zip(param_leaves, label_leaves, strict=True):
            assert p_path == l_path
            key_str = _path_str(p_path)
            assert label in ("muon", "adamw")

            is_adamw_expected = leaf.ndim != 2 or any(k in key_str for k in adamw_keywords)
            if is_adamw_expected:
                assert label == "adamw", f"Expected adamw for {key_str} (ndim={leaf.ndim}), got {label}"
                adamw_paths.append(key_str)
            else:
                assert label == "muon", f"Expected muon for {key_str} (ndim={leaf.ndim}), got {label}"
                muon_paths.append(key_str)

        # Ensure every expected hidden matrix family is present and routed to Muon
        for kw in expected_muon_keywords:
            assert any(kw in p for p in muon_paths), f"No muon leaf matched {kw!r}"
        assert any("mtp" in p and "proj" in p for p in muon_paths)
        assert any("blocks" in p and "ffn" in p and "w_gate" in p for p in muon_paths)

        # Ensure untied lm_head is explicitly routed to AdamW when tie_embeddings=False
        if not tied:
            assert any("lm_head" in p for p in adamw_paths)


def test_train_step_overfit_resume_and_vision_isolation() -> None:
    cfg = _tiny_cfg(tie_embeddings=True)
    model = LumenModel(cfg, rngs=nnx.Rngs(0))
    graphdef, params0 = nnx.split(model, nnx.Param)
    tx = build_optimizer(cfg, params0)
    step_fn = make_train_step(graphdef, cfg, tx)

    ids = jax.random.randint(jax.random.key(0), (2, 16), 0, cfg.vocab_size)
    pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :, None], (2, 16, 2))
    is_vis = jnp.zeros((2, 16), dtype=jnp.bool_)
    mask = jnp.ones((2, 16), dtype=jnp.float32)
    biases0 = jnp.zeros((cfg.num_layers - 1, cfg.moe.num_routed_experts), dtype=jnp.float32)

    opt0 = tx.init(params0)
    p, opt, b = params0, opt0, biases0
    losses: list[float] = []
    p15 = p
    opt15 = opt
    b15 = b
    last_metrics: TrainStepMetrics | None = None

    for i in range(30):
        p, opt, b, m = step_fn(p, opt, b, ids, pos, is_vis, ids, mask)
        assert isinstance(m, TrainStepMetrics)
        assert jnp.isfinite(m.total_loss)
        assert jnp.isfinite(m.ce_loss)
        assert jnp.isfinite(m.mtp_loss)
        assert jnp.isfinite(m.z_loss)
        assert jnp.isfinite(m.grad_norm)
        losses.append(float(m.total_loss))
        last_metrics = m
        if i == 14:
            p15, opt15, b15 = p, opt, b

    assert last_metrics is not None
    assert losses[-1] < 0.5 * losses[0], f"Loss did not drop >50%: {losses[0]} -> {losses[-1]}"

    # Router biases must update outside backprop and remain finite
    assert b is not None
    assert jnp.all(jnp.isfinite(b))
    assert not jnp.array_equal(b, biases0)

    # Bitwise identical vision parameters across shared_vision, router_vision, and vision_stem
    for (path, leaf_final), (_, leaf_init) in zip(
        jax.tree_util.tree_leaves_with_path(p),
        jax.tree_util.tree_leaves_with_path(params0),
        strict=True,
    ):
        key_str = _path_str(path)
        if "vision" in key_str:
            assert jnp.array_equal(leaf_final, leaf_init), f"Vision param mutated: {key_str}"

    # Bitwise identical vision optimizer state leaves on text-only steps
    for (path, opt_final), (_, opt_init) in zip(
        jax.tree_util.tree_leaves_with_path(opt),
        jax.tree_util.tree_leaves_with_path(opt0),
        strict=True,
    ):
        key_str = _path_str(path)
        if "vision" in key_str:
            assert jnp.array_equal(opt_final, opt_init), f"Vision opt_state mutated: {key_str}"

    # Deterministic resume parity from step 15 -> 30
    pr, optr, br = p15, opt15, b15
    mr: TrainStepMetrics | None = None
    for _ in range(15):
        pr, optr, br, mr = step_fn(pr, optr, br, ids, pos, is_vis, ids, mask)
    assert mr is not None
    assert abs(float(mr.total_loss) - losses[-1]) < 1e-5


def test_train_step_multimodal_overfits_and_updates_vision() -> None:
    cfg = _tiny_cfg(tie_embeddings=True)
    model = LumenModel(cfg, rngs=nnx.Rngs(1))
    graphdef, params0 = nnx.split(model, nnx.Param)
    tx = build_optimizer(cfg, params0)
    step_fn = make_train_step(graphdef, cfg, tx)

    ids = jax.random.randint(jax.random.key(10), (2, 16), 0, cfg.vocab_size)
    vis_embeds = jax.random.normal(jax.random.key(11), (2, 16, cfg.d_model), dtype=jnp.float32)
    is_vis = jnp.broadcast_to(
        jnp.array([[False] * 4 + [True] * 4 + [False] * 8], dtype=jnp.bool_),
        (2, 16),
    )
    pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :, None], (2, 16, 2))
    loss_mask = (~is_vis).astype(jnp.float32)
    biases0 = jnp.zeros((cfg.num_layers - 1, cfg.moe.num_routed_experts), dtype=jnp.float32)

    p, opt, b = params0, tx.init(params0), biases0
    losses: list[float] = []
    for _ in range(30):
        p, opt, b, m = step_fn(
            p,
            opt,
            b,
            ids,
            pos,
            is_vis,
            ids,
            loss_mask,
            vision_embeds=vis_embeds,
        )
        assert jnp.isfinite(m.total_loss)
        losses.append(float(m.total_loss))

    assert losses[-1] < 0.5 * losses[0], f"Multimodal loss did not drop >50%: {losses[0]} -> {losses[-1]}"

    # shared_vision and router_vision MUST update cleanly on multimodal batches
    shared_vision_changed = False
    router_vision_changed = False
    for (path, leaf_final), (_, leaf_init) in zip(
        jax.tree_util.tree_leaves_with_path(p),
        jax.tree_util.tree_leaves_with_path(params0),
        strict=True,
    ):
        key_str = _path_str(path)
        assert jnp.all(jnp.isfinite(leaf_final)), f"Non-finite param {key_str}"
        if "shared_vision" in key_str and not jnp.array_equal(leaf_final, leaf_init):
            shared_vision_changed = True
        if "router_vision" in key_str and not jnp.array_equal(leaf_final, leaf_init):
            router_vision_changed = True

    assert shared_vision_changed, "shared_vision did not update on multimodal batch"
    assert router_vision_changed, "router_vision did not update on multimodal batch"
