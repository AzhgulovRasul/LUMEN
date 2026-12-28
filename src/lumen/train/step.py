"""Deterministic JIT-compiled training step with Stage 1 vision isolation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx

from lumen.config import LumenConfig
from lumen.model.lumen import LumenModel, compute_lumen_loss
from lumen.model.moe import update_router_biases


class TrainStepMetrics(NamedTuple):
    """Scalar loss and gradient-norm telemetry emitted by a single training step."""

    total_loss: jax.Array
    ce_loss: jax.Array
    mtp_loss: jax.Array
    z_loss: jax.Array
    grad_norm: jax.Array


def _freeze_vision_leaves(new_tree: Any, old_tree: Any, has_vision: jax.Array) -> Any:
    """Keep all leaves whose path contains ``'vision'`` bitwise identical when ``~has_vision``."""

    def _select(path: tuple[Any, ...], new_leaf: Any, old_leaf: Any) -> Any:
        key_str = "/".join(str(p) for p in path).lower()
        if "vision" in key_str and isinstance(new_leaf, jax.Array):
            return jnp.where(has_vision, new_leaf, old_leaf)
        return new_leaf

    return jax.tree_util.tree_map_with_path(_select, new_tree, old_tree)


def make_train_step(
    model_def: nnx.GraphDef[LumenModel],
    cfg: LumenConfig,
    tx: optax.GradientTransformation,
) -> Callable[..., tuple[nnx.State, optax.OptState, jax.Array | None, TrainStepMetrics]]:
    """Create a JIT-compiled deterministic training step for :class:`LumenModel`."""

    @jax.jit
    def step_fn(
        params: nnx.State,
        opt_state: optax.OptState,
        router_biases: jax.Array | None,
        input_ids: jax.Array,
        pos_ids: jax.Array,
        is_vision: jax.Array,
        targets: jax.Array,
        loss_mask: jax.Array,
        vision_embeds: jax.Array | None = None,
        doc_ids: jax.Array | None = None,
        images: jax.Array | None = None,
        vision_slot_indices: jax.Array | None = None,
    ) -> tuple[nnx.State, optax.OptState, jax.Array | None, TrainStepMetrics]:
        def loss_fn(
            p: nnx.State,
        ) -> tuple[jax.Array, tuple[dict[str, jax.Array], jax.Array | None]]:
            model = nnx.merge(model_def, p)
            output = model(
                input_ids,
                pos_ids,
                is_vision,
                router_biases=router_biases,
                vision_embeds=vision_embeds,
                doc_ids=doc_ids,
                images=images,
                vision_slot_indices=vision_slot_indices,
            )
            total_loss, loss_metrics = compute_lumen_loss(
                output, targets, loss_mask, cfg, doc_ids=doc_ids
            )
            return total_loss, (loss_metrics, output.expert_loads)

        (_, (loss_metrics, expert_loads)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        grad_norm = optax.tree.norm(grads)

        updates, candidate_opt_state = tx.update(grads, opt_state, params)
        candidate_params = optax.apply_updates(params, updates)

        # Static XLA-safe Stage 1 vision weight-decay & optimizer-state isolation
        has_vision = jnp.any(is_vision.astype(jnp.bool_))
        new_params = _freeze_vision_leaves(candidate_params, params, has_vision)
        new_opt_state = _freeze_vision_leaves(candidate_opt_state, opt_state, has_vision)

        if expert_loads is not None:
            base_biases = (
                router_biases
                if router_biases is not None
                else jnp.zeros_like(expert_loads, dtype=jnp.float32)
            )
            new_router_biases: jax.Array | None = update_router_biases(
                base_biases,
                expert_loads,
                cfg.moe.router_bias_gamma,
            )
        else:
            new_router_biases = router_biases

        metrics = TrainStepMetrics(
            total_loss=loss_metrics["total_loss"],
            ce_loss=loss_metrics["ce_loss"],
            mtp_loss=loss_metrics["mtp_loss"],
            z_loss=loss_metrics["z_loss"],
            grad_norm=grad_norm,
        )
        return new_params, new_opt_state, new_router_biases, metrics

    return step_fn
