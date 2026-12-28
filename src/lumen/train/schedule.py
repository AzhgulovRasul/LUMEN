"""Warmup-Stable-Decay (WSD) learning-rate schedule for LUMEN."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import optax

from lumen.config import WSDConfig


def build_wsd_schedule(cfg: WSDConfig, base_lr: float) -> optax.Schedule:
    """Build a linear-warmup, constant-stable, cosine-decay Optax schedule.

    Phases:
      - ``step < warmup_steps``: linear ramp from ``0`` to ``base_lr``.
      - ``warmup_steps <= step <= warmup_steps + stable_steps``: constant ``base_lr``.
      - ``step > warmup_steps + stable_steps``: cosine decay to ``min_lr_ratio * base_lr``
        over ``decay_steps`` (clamped afterwards; stays at ``base_lr`` if ``decay_steps == 0``).
    """
    if base_lr < 0.0:
        raise ValueError(f"base_lr must be non-negative, got {base_lr}")

    warmup = float(cfg.warmup_steps)
    stable_end = float(cfg.warmup_steps + cfg.stable_steps)
    decay = float(cfg.decay_steps)
    min_ratio = float(cfg.min_lr_ratio)

    def schedule(count: jax.typing.ArrayLike) -> jax.Array:
        step = jnp.asarray(count, dtype=jnp.float32)
        base = jnp.asarray(base_lr, dtype=jnp.float32)

        if warmup > 0.0:
            warmup_lr = base * jnp.clip(step / warmup, 0.0, 1.0)
        else:
            warmup_lr = base

        if decay > 0.0:
            progress = jnp.clip((step - stable_end) / decay, 0.0, 1.0)
            cosine = 0.5 * (1.0 + jnp.cos(jnp.pi * progress))
            decay_lr = base * (min_ratio + (1.0 - min_ratio) * cosine)
        else:
            decay_lr = base

        return jnp.where(
            step < warmup,
            warmup_lr,
            jnp.where(step <= stable_end, base, decay_lr),
        )

    return schedule
