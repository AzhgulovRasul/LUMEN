"""Tests for WSD schedule, hybrid Muon + AdamW optimizer, and JIT TrainStep."""

from __future__ import annotations

from typing import Any, cast

import jax
import jax.numpy as jnp
import optax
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
    adamw_decay_keywords = ("lm_head", "router", "conv", "vision_stem")
    adamw_no_decay_keywords = ("embed", "norm")
    expected_muon_keywords = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "g_proj",
        "a_proj",
        "b_proj",
        "shared_text",
        "shared_vision",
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
        muon_3d_paths: list[str] = []
        adamw_decay_paths: list[str] = []
        adamw_no_decay_paths: list[str] = []

        for (p_path, leaf), (l_path, label) in zip(param_leaves, label_leaves, strict=True):
            assert p_path == l_path
            key_str = _path_str(p_path)
            assert label in ("muon", "adamw_decay", "adamw_no_decay")

            if leaf.ndim <= 1 or any(k in key_str for k in adamw_no_decay_keywords):
                expected = "adamw_no_decay"
            elif leaf.ndim in (2, 3) and not any(k in key_str for k in adamw_decay_keywords):
                expected = "muon"
            else:
                expected = "adamw_decay"

            assert label == expected, (
                f"Expected {expected} for {key_str} (ndim={leaf.ndim}), got {label}"
            )
            if label == "muon":
                muon_paths.append(key_str)
                if leaf.ndim == 3:
                    muon_3d_paths.append(key_str)
            elif label == "adamw_decay":
                adamw_decay_paths.append(key_str)
            else:
                adamw_no_decay_paths.append(key_str)

        # Ensure every expected hidden matrix family (2D and 3D MoE) is routed to Muon
        for kw in expected_muon_keywords:
            assert any(kw in p for p in muon_paths), f"No muon leaf matched {kw!r}"
        assert any("mtp" in p and "proj" in p for p in muon_paths)
        assert any("blocks" in p and "ffn" in p and "w_gate" in p for p in muon_paths)
        assert any("w_gate" in p for p in muon_3d_paths)
        assert any("w_up" in p for p in muon_3d_paths)
        assert any("w_down" in p for p in muon_3d_paths)

        # Ensure embed and norms are routed to adamw_no_decay
        assert any("embed" in p for p in adamw_no_decay_paths)
        assert any("norm" in p for p in adamw_no_decay_paths)

        # Ensure router and vision_stem are routed to adamw_decay
        assert any("router" in p for p in adamw_decay_paths)
        assert any("vision_stem" in p for p in adamw_decay_paths)

        # Ensure untied lm_head is explicitly routed to adamw_decay when tie_embeddings=False
        if not tied:
            assert any("lm_head" in p for p in adamw_decay_paths)


def test_muon_3d_moe_vmap_and_strict_mup_no_wd_on_norms() -> None:
    # 3D routed MoE expert weight (E, d_in, d_out) = (4, 16, 32)
    tx_muon = scale_by_muon(learning_rate=1.0, momentum=0.95, nesterov=True, weight_decay=0.0)
    g3 = jax.random.normal(jax.random.key(77), (4, 16, 32), dtype=jnp.float32)
    p3 = jnp.zeros_like(g3)
    state = tx_muon.init({"w": p3})
    updates_raw, _ = tx_muon.update({"w": g3}, state, {"w": p3})
    upd3 = cast(dict[str, jax.Array], updates_raw)["w"]
    expected_scale = (32.0 / 16.0) ** 0.5
    expected_upd = jnp.stack([-expected_scale * newton_schulz_5(g3[e]) for e in range(4)], axis=0)
    assert upd3.shape == g3.shape
    assert jnp.allclose(upd3, expected_upd, atol=1e-5)

    # Strict muP: zero weight decay on RMSNorm & embed even with weight_decay=0.1
    cfg = LumenConfig(
        vocab_size=256,
        d_model=64,
        num_layers=4,
        tie_embeddings=True,
        attention=AttentionConfig(num_heads=4, num_kv_heads=2),
        deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
        moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
        wsd=WSDConfig(warmup_steps=0, stable_steps=10, decay_steps=0, min_lr_ratio=1.0),
    )
    # Set strong weight decay and non-unit d_model != base_d_model
    from dataclasses import replace

    cfg = replace(
        cfg,
        optimizer=replace(cfg.optimizer, weight_decay=0.1, base_d_model=256, adamw_lr=1e-2),
    )
    model = LumenModel(cfg, rngs=nnx.Rngs(0))
    params = nnx.state(model, nnx.Param)
    tx = build_optimizer(cfg, params)
    opt_state = tx.init(params)
    zero_grads = jax.tree.map(jnp.zeros_like, params)
    updates, _ = tx.update(zero_grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)

    for (path, leaf_new), (_, leaf_old) in zip(
        jax.tree_util.tree_leaves_with_path(new_params),
        jax.tree_util.tree_leaves_with_path(params),
        strict=True,
    ):
        key_str = _path_str(path)
        if "embed" in key_str or "norm" in key_str or leaf_old.ndim <= 1:
            assert jnp.array_equal(leaf_new, leaf_old), f"Weight decay leaked onto {key_str}"
        elif "router" in key_str or "conv" in key_str or "vision" in key_str:
            assert not jnp.array_equal(leaf_new, leaf_old), (
                f"Expected weight decay on adamw_decay leaf {key_str}"
            )


def test_train_step_raw_images_updates_vision_stem() -> None:
    cfg = _tiny_cfg(tie_embeddings=True)
    model = LumenModel(cfg, rngs=nnx.Rngs(5))
    graphdef, params0 = nnx.split(model, nnx.Param)
    tx = build_optimizer(cfg, params0)
    step_fn = make_train_step(graphdef, cfg, tx)

    ids = jax.random.randint(jax.random.key(20), (2, 16), 0, cfg.vocab_size)
    # 1 image of 32x32x3 per sequence -> 1x1=1 merged visual token per image
    images = jax.random.normal(jax.random.key(21), (2, 1, 32, 32, 3), dtype=jnp.float32)
    is_vis = jnp.broadcast_to(
        jnp.array([[False] * 4 + [True] * 1 + [False] * 11], dtype=jnp.bool_),
        (2, 16),
    )
    vision_slot_indices = jnp.zeros((2, 16), dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(16, dtype=jnp.int32)[None, :, None], (2, 16, 2))
    loss_mask = (~is_vis).astype(jnp.float32)
    biases0 = jnp.zeros((cfg.num_layers - 1, cfg.moe.num_routed_experts), dtype=jnp.float32)

    p, opt, b = params0, tx.init(params0), biases0
    losses: list[float] = []
    for _ in range(15):
        p, opt, b, m = step_fn(
            p,
            opt,
            b,
            ids,
            pos,
            is_vis,
            ids,
            loss_mask,
            images=images,
            vision_slot_indices=vision_slot_indices,
        )
        assert jnp.isfinite(m.total_loss)
        losses.append(float(m.total_loss))

    assert losses[-1] < losses[0], f"Raw-image loss did not drop: {losses[0]} -> {losses[-1]}"

    expected_updated = (
        "vision_stem",
        "conv1",
        "conv2",
        "merger",
        "shared_vision",
        "router_vision",
    )
    updated_flags = {kw: False for kw in expected_updated}
    for (path, leaf_final), (_, leaf_init) in zip(
        jax.tree_util.tree_leaves_with_path(p),
        jax.tree_util.tree_leaves_with_path(params0),
        strict=True,
    ):
        key_str = _path_str(path)
        assert jnp.all(jnp.isfinite(leaf_final)), f"Non-finite param {key_str}"
        if not jnp.array_equal(leaf_final, leaf_init):
            for kw in expected_updated:
                if kw in key_str:
                    updated_flags[kw] = True

    for kw, flag in updated_flags.items():
        assert flag, f"Expected {kw!r} to receive non-zero updates on raw-image step"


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
