"""Tests for SPMD jax.sharding FSDP+EP mesh, sharding specs, and donated sharded train step."""

from __future__ import annotations

import os
import subprocess
from typing import Any

import jax
import jax.numpy as jnp
import pytest
from flax import nnx
from jax.sharding import AbstractMesh, NamedSharding, PartitionSpec

from lumen.config import (
    AttentionConfig,
    DeltaNetConfig,
    LumenConfig,
    MoEConfig,
    WSDConfig,
)
from lumen.model.lumen import LumenModel
from lumen.train.optimizer import build_optimizer
from lumen.train.sharding import (
    MeshConfig,
    create_device_mesh,
    get_batch_sharding,
    get_opt_state_sharding,
    get_param_sharding,
    make_sharded_train_step,
    shard_pytree,
)
from lumen.train.step import make_train_step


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


def test_mesh_config_and_create_device_mesh_validation() -> None:
    with pytest.raises(ValueError):
        MeshConfig(fsdp=-1, ep=1)
    with pytest.raises(ValueError):
        MeshConfig(fsdp=1, ep=0)
    with pytest.raises(ValueError):
        MeshConfig(fsdp=1, ep=-2)

    devices = jax.devices()
    mesh_auto = create_device_mesh(MeshConfig(fsdp=0, ep=1), devices=devices)
    assert mesh_auto.axis_names == ("fsdp", "ep")
    assert int(mesh_auto.shape["fsdp"]) == len(devices)
    assert int(mesh_auto.shape["ep"]) == 1

    with pytest.raises(ValueError):
        create_device_mesh(MeshConfig(fsdp=len(devices) + 1, ep=1), devices=devices)


def test_mesh_and_param_sharding_rules_abstract_8_devices() -> None:
    mesh = AbstractMesh((4, 2), ("fsdp", "ep"))
    cfg = _tiny_cfg(tie_embeddings=False)
    model = LumenModel(cfg, rngs=nnx.Rngs(0))
    _, params = nnx.split(model)

    param_sharding = get_param_sharding(params, mesh)
    param_leaves = jax.tree_util.tree_leaves_with_path(params)
    sharding_leaves = jax.tree_util.tree_leaves_with_path(param_sharding)
    assert len(param_leaves) == len(sharding_leaves)

    found_moe_gate = False
    found_moe_up = False
    found_moe_down = False
    found_2d_hidden = False
    found_1d_norm = False
    found_3d_conv = False
    found_4d_vision_conv = False

    for (path, leaf), (_, sharding) in zip(param_leaves, sharding_leaves, strict=True):
        assert isinstance(sharding, NamedSharding)
        key = _path_str(path)
        if leaf.ndim == 3 and any(name in key for name in ("w_gate", "w_up", "w_down")):
            if "w_gate" in key:
                found_moe_gate = True
                assert sharding.spec == PartitionSpec("ep", "fsdp", None)
            elif "w_up" in key:
                found_moe_up = True
                assert sharding.spec == PartitionSpec("ep", "fsdp", None)
            elif "w_down" in key:
                found_moe_down = True
                assert sharding.spec == PartitionSpec("ep", None, "fsdp")
        elif leaf.ndim == 3 and "conv" in key:
            found_3d_conv = True
            assert sharding.spec == PartitionSpec()
        elif leaf.ndim == 4 and "vision_stem" in key:
            found_4d_vision_conv = True
            assert sharding.spec == PartitionSpec()
        elif leaf.ndim == 2:
            if "q_proj" in key:
                found_2d_hidden = True
            # Largest axis divisible by fsdp=4 gets "fsdp"
            if leaf.shape[0] >= leaf.shape[1] and leaf.shape[0] % 4 == 0:
                assert sharding.spec == PartitionSpec("fsdp", None)
            elif leaf.shape[1] % 4 == 0:
                assert sharding.spec == PartitionSpec(None, "fsdp")
            else:
                assert sharding.spec == PartitionSpec()
        elif leaf.ndim <= 1:
            if "norm" in key:
                found_1d_norm = True
            assert sharding.spec == PartitionSpec()

    assert found_moe_gate
    assert found_moe_up
    assert found_moe_down
    assert found_2d_hidden
    assert found_1d_norm
    assert found_3d_conv
    assert found_4d_vision_conv

    # Optimizer state sharding mirrors parameter shardings and replicates scalar counters
    tx = build_optimizer(cfg, params)
    opt_state = tx.init(params)
    opt_sharding = get_opt_state_sharding(opt_state, param_sharding, mesh)

    opt_leaves = jax.tree_util.tree_leaves_with_path(opt_state)
    opt_sharding_leaves = jax.tree_util.tree_leaves_with_path(opt_sharding)
    assert len(opt_leaves) == len(opt_sharding_leaves)

    found_scalar_counter = False
    found_opt_moe_gate = False
    for (path, leaf), (_, sharding) in zip(opt_leaves, opt_sharding_leaves, strict=True):
        assert isinstance(sharding, NamedSharding)
        key = _path_str(path)
        if leaf.ndim == 0:
            found_scalar_counter = True
            assert sharding.spec == PartitionSpec()
        elif leaf.ndim == 3 and "w_gate" in key:
            found_opt_moe_gate = True
            assert sharding.spec == PartitionSpec("ep", "fsdp", None)

    assert found_scalar_counter
    assert found_opt_moe_gate

    # Batch sharding rule
    assert get_batch_sharding(mesh, batch_size=8).spec == PartitionSpec("fsdp")
    assert get_batch_sharding(mesh, batch_size=3).spec == PartitionSpec()


def test_sharded_train_step_single_device_matches_unsharded() -> None:
    cfg = _tiny_cfg()
    model_ref = LumenModel(cfg, rngs=nnx.Rngs(7))
    model_shd = LumenModel(cfg, rngs=nnx.Rngs(7))
    model_def_ref, params_ref = nnx.split(model_ref)
    model_def_shd, params_shd = nnx.split(model_shd)

    tx = build_optimizer(cfg, params_ref)
    opt_state_ref = tx.init(params_ref)
    opt_state_shd = tx.init(params_shd)

    router_biases_ref = jnp.zeros(
        (model_ref.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32
    )
    router_biases_shd = jnp.zeros_like(router_biases_ref)

    mesh = create_device_mesh(MeshConfig(fsdp=1, ep=1), devices=jax.devices()[:1])
    param_sharding = get_param_sharding(params_shd, mesh)
    opt_state_sharding = get_opt_state_sharding(opt_state_shd, param_sharding, mesh)
    router_bias_sharding = NamedSharding(mesh, PartitionSpec())
    batch_sharding = get_batch_sharding(mesh, batch_size=2)

    params_shd = shard_pytree(params_shd, param_sharding)
    opt_state_shd = shard_pytree(opt_state_shd, opt_state_sharding)
    router_biases_shd = shard_pytree(router_biases_shd, router_bias_sharding)

    ref_step = make_train_step(model_def_ref, cfg, tx)
    shd_step = make_sharded_train_step(
        model_def_shd,
        cfg,
        tx,
        mesh,
        param_sharding,
        opt_state_sharding,
        router_bias_sharding,
        batch_sharding,
        donate=True,
    )

    b, t = 2, 16
    for step_idx in range(3):
        key = jax.random.key(100 + step_idx)
        input_ids = jax.random.randint(key, (b, t), 0, cfg.vocab_size, dtype=jnp.int32)
        pos_ids = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :, None], (b, t, 2))
        is_vision = jnp.zeros((b, t), dtype=jnp.bool_)
        targets = jnp.roll(input_ids, shift=-1, axis=1)
        loss_mask = jnp.ones((b, t), dtype=jnp.float32)
        doc_ids = jnp.zeros((b, t), dtype=jnp.int32) if step_idx == 1 else None

        params_ref, opt_state_ref, router_biases_ref, metrics_ref = ref_step(
            params_ref,
            opt_state_ref,
            router_biases_ref,
            input_ids,
            pos_ids,
            is_vision,
            targets,
            loss_mask,
            doc_ids=doc_ids,
        )

        shd_batch = shard_pytree(
            (input_ids, pos_ids, is_vision, targets, loss_mask),
            (batch_sharding,) * 5,
        )
        shd_doc_ids = shard_pytree(doc_ids, batch_sharding) if doc_ids is not None else None
        params_shd, opt_state_shd, router_biases_shd, metrics_shd = shd_step(
            params_shd,
            opt_state_shd,
            router_biases_shd,
            *shd_batch,
            doc_ids=shd_doc_ids,
        )

        assert abs(float(metrics_shd.total_loss) - float(metrics_ref.total_loss)) < 1e-6
        assert abs(float(metrics_shd.ce_loss) - float(metrics_ref.ce_loss)) < 1e-6
        assert abs(float(metrics_shd.mtp_loss) - float(metrics_ref.mtp_loss)) < 1e-6
        assert abs(float(metrics_shd.z_loss) - float(metrics_ref.z_loss)) < 1e-6
        assert abs(float(metrics_shd.grad_norm) - float(metrics_ref.grad_norm)) < 1e-6

    assert router_biases_ref is not None and router_biases_shd is not None
    assert float(jnp.max(jnp.abs(router_biases_shd - router_biases_ref))) < 1e-6
    for p_ref, p_shd in zip(
        jax.tree.leaves(params_ref), jax.tree.leaves(params_shd), strict=True
    ):
        assert float(jnp.max(jnp.abs(p_shd - p_ref))) < 1e-6


def test_sharded_train_step_4_cpu_devices_fsdp_ep_parity() -> None:
    script = """
import jax
import jax.numpy as jnp
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec

from lumen.config import AttentionConfig, DeltaNetConfig, LumenConfig, MoEConfig, WSDConfig
from lumen.model.lumen import LumenModel
from lumen.train.optimizer import build_optimizer
from lumen.train.sharding import (
    MeshConfig,
    create_device_mesh,
    get_batch_sharding,
    get_opt_state_sharding,
    get_param_sharding,
    make_sharded_train_step,
    shard_pytree,
)
from lumen.train.step import make_train_step

devices = jax.devices()
assert len(devices) == 4, f"Expected 4 CPU devices, got {len(devices)}"

cfg = LumenConfig(
    vocab_size=256,
    d_model=64,
    num_layers=4,
    attention=AttentionConfig(num_heads=4, num_kv_heads=2),
    deltanet=DeltaNetConfig(num_heads=4, chunk_size=8),
    moe=MoEConfig(num_routed_experts=4, top_k=2, d_ff_exp=32, d_ff_dense=128),
    wsd=WSDConfig(warmup_steps=5, stable_steps=20, decay_steps=5, min_lr_ratio=0.1),
)

# Single-device reference
with jax.default_device(devices[0]):
    model_ref = LumenModel(cfg, rngs=nnx.Rngs(11))
    model_def_ref, params_ref = nnx.split(model_ref)
    tx_ref = build_optimizer(cfg, params_ref)
    opt_state_ref = tx_ref.init(params_ref)
    router_biases_ref = jnp.zeros(
        (model_ref.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32
    )
    ref_step = make_train_step(model_def_ref, cfg, tx_ref)

# 4-device FSDP=2 x EP=2 sharded run
model_shd = LumenModel(cfg, rngs=nnx.Rngs(11))
model_def_shd, params_shd = nnx.split(model_shd)
tx_shd = build_optimizer(cfg, params_shd)
opt_state_shd = tx_shd.init(params_shd)
router_biases_shd = jnp.zeros(
    (model_shd.num_moe_layers, cfg.moe.num_routed_experts), dtype=jnp.float32
)

mesh = create_device_mesh(MeshConfig(fsdp=2, ep=2), devices=devices)
param_sharding = get_param_sharding(params_shd, mesh)
opt_state_sharding = get_opt_state_sharding(opt_state_shd, param_sharding, mesh)
router_bias_sharding = NamedSharding(mesh, PartitionSpec())
batch_sharding = get_batch_sharding(mesh, batch_size=4)

params_shd = shard_pytree(params_shd, param_sharding)
opt_state_shd = shard_pytree(opt_state_shd, opt_state_sharding)
router_biases_shd = shard_pytree(router_biases_shd, router_bias_sharding)

shd_step = make_sharded_train_step(
    model_def_shd,
    cfg,
    tx_shd,
    mesh,
    param_sharding,
    opt_state_sharding,
    router_bias_sharding,
    batch_sharding,
    donate=True,
)

b, t = 4, 16
for step_idx in range(3):
    key = jax.random.key(200 + step_idx)
    input_ids = jax.random.randint(key, (b, t), 0, cfg.vocab_size, dtype=jnp.int32)
    pos_ids = jnp.broadcast_to(jnp.arange(t, dtype=jnp.int32)[None, :, None], (b, t, 2))
    is_vision = jnp.zeros((b, t), dtype=jnp.bool_)
    targets = jnp.roll(input_ids, shift=-1, axis=1)
    loss_mask = jnp.ones((b, t), dtype=jnp.float32)

    with jax.default_device(devices[0]):
        params_ref, opt_state_ref, router_biases_ref, metrics_ref = ref_step(
            params_ref,
            opt_state_ref,
            router_biases_ref,
            jax.device_put(input_ids, devices[0]),
            jax.device_put(pos_ids, devices[0]),
            jax.device_put(is_vision, devices[0]),
            jax.device_put(targets, devices[0]),
            jax.device_put(loss_mask, devices[0]),
        )

    shd_batch = shard_pytree(
        (input_ids, pos_ids, is_vision, targets, loss_mask),
        (batch_sharding,) * 5,
    )
    params_shd, opt_state_shd, router_biases_shd, metrics_shd = shd_step(
        params_shd,
        opt_state_shd,
        router_biases_shd,
        *shd_batch,
    )

    loss_diff = abs(float(metrics_shd.total_loss) - float(metrics_ref.total_loss))
    assert loss_diff < 1e-5, f"Step {step_idx} loss diff {loss_diff} >= 1e-5"

# Verify physical sharding of 3D MoE weights
found_sharded_moe = False
for path, leaf in jax.tree_util.tree_leaves_with_path(params_shd):
    key = "/".join(str(p) for p in path).lower()
    if leaf.ndim == 3 and "w_gate" in key:
        found_sharded_moe = True
        assert leaf.sharding.spec == PartitionSpec("ep", "fsdp", None)
assert found_sharded_moe

max_param_diff = max(
    float(jnp.max(jnp.abs(jax.device_get(p_shd) - jax.device_get(p_ref))))
    for p_ref, p_shd in zip(
        jax.tree.leaves(params_ref), jax.tree.leaves(params_shd), strict=True
    )
)
assert max_param_diff < 1e-5, f"Max param diff {max_param_diff} >= 1e-5"
rb_diff = float(jnp.max(jnp.abs(jax.device_get(router_biases_shd) - jax.device_get(router_biases_ref))))
assert rb_diff < 1e-5, f"Router bias diff {rb_diff} >= 1e-5"
print(f"OK loss_diff={loss_diff:.2e} max_param_diff={max_param_diff:.2e} rb_diff={rb_diff:.2e}")
"""
    env = os.environ.copy()
    existing_xla = env.get("XLA_FLAGS", "").strip()
    flag = "--xla_force_host_platform_device_count=4"
    env["XLA_FLAGS"] = f"{existing_xla} {flag}".strip() if existing_xla else flag

    proc = subprocess.run(
        ["uv", "run", "--no-sync", "python", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK " in proc.stdout
