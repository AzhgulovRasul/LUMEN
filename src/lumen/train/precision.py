"""Mixed-precision casting and branchless XLA-safe dynamic loss scaling for FP16/BF16."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import ComputeDtype


def resolve_compute_dtype(name: ComputeDtype) -> Any:
    """Resolve a :data:`ComputeDtype` string to the corresponding JAX dtype."""
    if name == "float32":
        return jnp.float32
    if name == "bfloat16":
        return jnp.bfloat16
    if name == "float16":
        return jnp.float16
    raise ValueError(f"Unsupported compute_dtype: {name!r}")


def cast_params_for_compute(params: nnx.State, compute_dtype: ComputeDtype) -> nnx.State:
    """Cast ``ndim >= 2`` floating parameter leaves to ``compute_dtype``, keeping 1D/0D in fp32."""
    if compute_dtype == "float32":
        return params
    target_dtype = resolve_compute_dtype(compute_dtype)

    def _cast_leaf(leaf: Any) -> Any:
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
            if leaf.ndim >= 2:
                return leaf.astype(target_dtype)
            return leaf.astype(jnp.float32)
        return leaf

    return jax.tree.map(_cast_leaf, params)


class DynamicLossScale(NamedTuple):
    """XLA-safe dynamic loss scaling state for FP16 mixed-precision training."""

    scale: jax.Array
    good_steps: jax.Array


def init_loss_scale(
    compute_dtype: ComputeDtype,
    initial_scale: float = 1024.0,
) -> DynamicLossScale:
    """Initialize :class:`DynamicLossScale` (``initial_scale`` for fp16, ``1.0`` otherwise)."""
    scale_val = float(initial_scale) if compute_dtype == "float16" else 1.0
    return DynamicLossScale(
        scale=jnp.asarray(scale_val, dtype=jnp.float32),
        good_steps=jnp.asarray(0, dtype=jnp.int32),
    )


def scale_loss(loss: jax.Array, ls: DynamicLossScale) -> jax.Array:
    """Multiply scalar loss by ``ls.scale`` in float32."""
    return loss.astype(jnp.float32) * ls.scale.astype(jnp.float32)


def unscale_grads(grads: Any, ls: DynamicLossScale) -> Any:
    """Cast floating gradient leaves to float32 and divide by ``ls.scale``."""
    inv_scale = jnp.asarray(1.0, dtype=jnp.float32) / ls.scale.astype(jnp.float32)

    def _unscale_leaf(leaf: Any) -> Any:
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf.astype(jnp.float32) * inv_scale
        return leaf

    return jax.tree.map(_unscale_leaf, grads)


def all_grads_finite(grads: Any) -> jax.Array:
    """Return a boolean scalar indicating whether every floating gradient leaf is finite."""
    checks = [
        jnp.all(jnp.isfinite(leaf))
        for leaf in jax.tree.leaves(grads)
        if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jnp.floating)
    ]
    if not checks:
        return jnp.asarray(True, dtype=jnp.bool_)
    return jnp.all(jnp.stack(checks))


def update_loss_scale(
    ls: DynamicLossScale,
    grads_finite: jax.Array,
    *,
    growth_interval: int = 2000,
    backoff_factor: float = 0.5,
    growth_factor: float = 2.0,
    min_scale: float = 1.0,
    max_scale: float = 65536.0,
) -> DynamicLossScale:
    """Branchlessly update dynamic loss scale based on gradient finiteness."""
    finite = jnp.asarray(grads_finite, dtype=jnp.bool_)
    cur_scale = ls.scale.astype(jnp.float32)
    cur_good = ls.good_steps.astype(jnp.int32)

    backed_off_scale = jnp.maximum(
        cur_scale * jnp.asarray(backoff_factor, dtype=jnp.float32),
        jnp.asarray(min_scale, dtype=jnp.float32),
    )

    next_good = cur_good + jnp.asarray(1, dtype=jnp.int32)
    should_grow = next_good >= jnp.asarray(growth_interval, dtype=jnp.int32)
    grown_scale = jnp.minimum(
        cur_scale * jnp.asarray(growth_factor, dtype=jnp.float32),
        jnp.asarray(max_scale, dtype=jnp.float32),
    )

    good_scale = jnp.where(should_grow, grown_scale, cur_scale)
    good_counter = jnp.where(should_grow, jnp.asarray(0, dtype=jnp.int32), next_good)

    new_scale = jnp.where(finite, good_scale, backed_off_scale)
    new_good = jnp.where(finite, good_counter, jnp.asarray(0, dtype=jnp.int32))
    return DynamicLossScale(scale=new_scale, good_steps=new_good)
