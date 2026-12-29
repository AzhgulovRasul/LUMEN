"""Hybrid Muon + AdamW optimizer with Newton-Schulz orthogonalization and muP width scaling."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from lumen.config import LumenConfig
from lumen.train.schedule import build_wsd_schedule

_ADAMW_PATH_SUBSTRINGS: tuple[str, ...] = (
    "embed",
    "lm_head",
    "router",
    "norm",
    "conv",
    "vision_stem",
)


def newton_schulz_5(g: jax.Array, eps: float = 1e-7) -> jax.Array:
    """Run 5 quintic Newton-Schulz iterations to approximately orthogonalize a 2D matrix."""
    if g.ndim != 2:
        raise ValueError(f"newton_schulz_5 expects a 2D matrix, got shape {g.shape}")

    orig_dtype = g.dtype
    x = g.astype(jnp.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T

    norm = jnp.linalg.norm(x)
    x = x / (norm + jnp.asarray(eps, dtype=jnp.float32))

    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(5):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.T
    return x.astype(orig_dtype)


def partition_muon_adamw(params: nnx.State, *, use_muon: bool = True) -> Any:
    """Partition parameter PyTree leaves into ``'muon'``, ``'adamw_decay'``, and ``'adamw_no_decay'``.

    - ``'muon'``: when ``use_muon=True``, 2D hidden Linear kernels and 3D routed MoE expert weights
      ``(E, d_in, d_out)`` whose lowercased path does not contain ``embed``, ``lm_head``,
      ``router``, ``norm``, ``conv``, or ``vision_stem``.
    - ``'adamw_decay'``: remaining multi-dimensional weights (``ndim >= 2``) excluding ``embed``
      and ``norm`` (e.g., ``router``, ``conv``, ``vision_stem`` 2D/4D weights, untied ``lm_head``,
      and all hidden matrices when ``use_muon=False``).
    - ``'adamw_no_decay'``: ``embed`` weights and all 1D/0D parameters (``ndim <= 1``, e.g.,
      ``RMSNorm`` scales).
    """

    def _label_leaf(path: tuple[Any, ...], leaf: jax.Array) -> str:
        key_str = "/".join(str(p) for p in path).lower()
        if "embed" in key_str or "norm" in key_str or leaf.ndim <= 1:
            return "adamw_no_decay"
        if (
            use_muon
            and leaf.ndim in (2, 3)
            and not any(sub in key_str for sub in _ADAMW_PATH_SUBSTRINGS)
        ):
            return "muon"
        return "adamw_decay"

    return jax.tree_util.tree_map_with_path(_label_leaf, params)


class MuonState(NamedTuple):
    """Optimizer state for the Muon orthogonalized-momentum update."""

    step: jax.Array
    momentum: optax.Updates


def scale_by_muon(
    learning_rate: float | optax.Schedule,
    momentum: float = 0.95,
    nesterov: bool = True,
    weight_decay: float = 0.0,
    eps: float = 1e-7,
) -> optax.GradientTransformation:
    """Create a Muon :class:`optax.GradientTransformation` with 5-step Newton-Schulz."""
    beta = float(momentum)
    wd = float(weight_decay)

    def init_fn(params: optax.Params) -> MuonState:
        return MuonState(
            step=jnp.zeros((), dtype=jnp.int32),
            momentum=jax.tree.map(jnp.zeros_like, params),
        )

    def update_fn(
        updates: optax.Updates,
        state: optax.OptState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, MuonState]:
        assert isinstance(state, MuonState)
        lr = (
            jnp.asarray(learning_rate(state.step), dtype=jnp.float32)
            if callable(learning_rate)
            else jnp.asarray(learning_rate, dtype=jnp.float32)
        )

        def _update_momentum(g: jax.Array, m: jax.Array) -> jax.Array:
            next_m = beta * m.astype(jnp.float32) + (1.0 - beta) * g.astype(jnp.float32)
            return next_m.astype(m.dtype)

        new_momentum = jax.tree.map(_update_momentum, updates, state.momentum)

        def _compute_step(
            g: jax.Array,
            new_m: jax.Array,
            p: jax.Array | None,
        ) -> jax.Array:
            g_f32 = g.astype(jnp.float32)
            m_f32 = new_m.astype(jnp.float32)
            direction = ((1.0 - beta) * g_f32 + beta * m_f32) if nesterov else m_f32
            if direction.ndim == 3:
                orth = jax.vmap(lambda x: newton_schulz_5(x, eps=eps))(direction)
            else:
                orth = newton_schulz_5(direction, eps=eps)
            rows, cols = g.shape[-2], g.shape[-1]
            # Flax nnx.Linear uses (in_features, out_features), so d_out / d_in = cols / rows.
            aspect_scale = (max(1.0, cols / rows)) ** 0.5
            step = -lr * jnp.asarray(aspect_scale, dtype=jnp.float32) * orth
            if wd > 0.0 and p is not None:
                step = step - lr * jnp.asarray(wd, dtype=jnp.float32) * p.astype(jnp.float32)
            return step.astype(g.dtype)

        if params is not None:
            new_updates = jax.tree.map(_compute_step, updates, new_momentum, params)
        else:
            new_updates = jax.tree.map(
                lambda g, m: _compute_step(g, m, None),
                updates,
                new_momentum,
            )

        new_state = MuonState(
            step=optax.safe_int32_increment(state.step),
            momentum=new_momentum,
        )
        return new_updates, new_state

    return optax.GradientTransformation(init=init_fn, update=update_fn)


def build_optimizer(cfg: LumenConfig, params: nnx.State) -> optax.GradientTransformation:
    """Build hybrid Muon + AdamW optimizer with WSD schedule, strict muP scaling, and grad clip."""
    opt_cfg = cfg.optimizer
    width_scale = opt_cfg.base_d_model / cfg.d_model

    muon_schedule = build_wsd_schedule(cfg.wsd, opt_cfg.muon_lr * width_scale)
    adamw_decay_schedule = build_wsd_schedule(cfg.wsd, opt_cfg.adamw_lr * width_scale)
    adamw_no_decay_schedule = build_wsd_schedule(cfg.wsd, opt_cfg.adamw_lr)

    muon_tx = scale_by_muon(
        learning_rate=muon_schedule,
        momentum=opt_cfg.muon_momentum,
        nesterov=True,
        weight_decay=opt_cfg.weight_decay,
    )
    adamw_decay_tx = optax.adamw(
        learning_rate=adamw_decay_schedule,
        b1=opt_cfg.beta1,
        b2=opt_cfg.beta2,
        weight_decay=opt_cfg.weight_decay,
    )
    adamw_no_decay_tx = optax.adamw(
        learning_rate=adamw_no_decay_schedule,
        b1=opt_cfg.beta1,
        b2=opt_cfg.beta2,
        weight_decay=0.0,
    )

    labels = partition_muon_adamw(params, use_muon=opt_cfg.use_muon)
    return optax.chain(
        optax.clip_by_global_norm(opt_cfg.grad_clip_norm),
        optax.multi_transform(
            {
                "muon": muon_tx,
                "adamw_decay": adamw_decay_tx,
                "adamw_no_decay": adamw_no_decay_tx,
            },
            labels,
        ),
    )
