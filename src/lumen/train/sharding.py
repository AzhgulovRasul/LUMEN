"""SPMD jax.sharding mesh, FSDP+EP sharding policies, and donated sharded train step."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec

from lumen.config import LumenConfig
from lumen.model.lumen import LumenModel, compute_lumen_loss
from lumen.model.moe import update_router_biases
from lumen.train.precision import (
    DynamicLossScale,
    all_grads_finite,
    cast_params_for_compute,
    init_loss_scale,
    scale_loss,
    unscale_grads,
    update_loss_scale,
)
from lumen.train.step import TrainStepMetrics, _freeze_vision_leaves

_MeshLike = Mesh | AbstractMesh
_MOE_EXPERT_WEIGHT_NAMES: tuple[str, ...] = ("w_gate", "w_up", "w_down")
ShardingMode = Literal["fsdp", "ddp"]


@dataclass(frozen=True)
class MeshConfig:
    """2D SPMD device mesh configuration for ``("fsdp", "ep")`` parallelism.

    Set ``fsdp=0`` to auto-infer ``fsdp = len(devices) // ep`` (defaulting to
    ``(len(devices), 1)`` when ``ep=1``) inside :func:`create_device_mesh`.
    Set ``sharding_mode="ddp"`` to replicate parameters across the ``"fsdp"``
    data-parallel axis while sharding the batch axis (requires ``ep=1``).
    """

    fsdp: int = 1
    ep: int = 1
    sharding_mode: ShardingMode = "fsdp"

    def __post_init__(self) -> None:
        if isinstance(self.fsdp, bool) or not isinstance(self.fsdp, int) or self.fsdp < 0:
            raise ValueError(f"MeshConfig.fsdp must be a non-negative int, got {self.fsdp!r}")
        if isinstance(self.ep, bool) or not isinstance(self.ep, int) or self.ep < 1:
            raise ValueError(f"MeshConfig.ep must be a positive int, got {self.ep!r}")
        if self.sharding_mode not in ("fsdp", "ddp"):
            raise ValueError(
                f"MeshConfig.sharding_mode must be 'fsdp' or 'ddp', got {self.sharding_mode!r}"
            )
        if self.sharding_mode == "ddp" and self.ep > 1:
            raise ValueError(
                f"MeshConfig.sharding_mode='ddp' requires ep == 1, got ep={self.ep!r}"
            )


def create_device_mesh(
    mesh_cfg: MeshConfig,
    devices: Sequence[Any] | None = None,
) -> Mesh:
    """Create a 2D :class:`jax.sharding.Mesh` over axes ``("fsdp", "ep")``."""
    dev_list = list(jax.devices()) if devices is None else list(devices)
    num_devices = len(dev_list)
    if num_devices == 0:
        raise ValueError("At least one JAX device is required to create a device mesh")

    if mesh_cfg.fsdp == 0:
        if num_devices % mesh_cfg.ep != 0:
            raise ValueError(
                f"Cannot auto-infer fsdp for {num_devices} devices with ep={mesh_cfg.ep}: "
                f"{num_devices} is not divisible by {mesh_cfg.ep}"
            )
        fsdp_size = num_devices // mesh_cfg.ep
        ep_size = mesh_cfg.ep
    else:
        fsdp_size = mesh_cfg.fsdp
        ep_size = mesh_cfg.ep
        if fsdp_size * ep_size != num_devices:
            raise ValueError(
                f"MeshConfig(fsdp={fsdp_size}, ep={ep_size}) requires "
                f"{fsdp_size * ep_size} devices, got {num_devices}"
            )

    device_grid = np.asarray(dev_list).reshape(fsdp_size, ep_size)
    return Mesh(device_grid, axis_names=("fsdp", "ep"))


def _validate_mesh_axes(mesh: _MeshLike) -> tuple[int, int]:
    if "fsdp" not in mesh.shape or "ep" not in mesh.shape:
        raise ValueError(
            f"Expected mesh with axes ('fsdp', 'ep'), got axis_names={mesh.axis_names!r}"
        )
    return int(mesh.shape["fsdp"]), int(mesh.shape["ep"])


def get_param_sharding(
    params: nnx.State,
    mesh: _MeshLike,
    *,
    sharding_mode: ShardingMode = "fsdp",
) -> Any:
    """Build a PyTree of :class:`NamedSharding` matching LUMEN's FSDP + EP or DDP rules.

    Rules:
    - When ``sharding_mode == "ddp"``: replicate every leaf ``PartitionSpec()``.
    - When ``sharding_mode == "fsdp"``:
      - 3D routed MoE expert weights ``(E, d_in, d_out)`` whose path contains
        ``w_gate``, ``w_up``, or ``w_down``: shard axis ``0`` on ``"ep"`` (if
        ``E % ep == 0``) and the largest divisible remaining axis on ``"fsdp"``.
      - 2D weights (``ndim == 2``): shard the largest divisible axis on ``"fsdp"``
        (or replicate if neither axis is divisible).
      - 1D/0D/other weights (norms, 3D depthwise convs, 4D vision convs):
        replicated ``PartitionSpec()``.
    """
    if sharding_mode not in ("fsdp", "ddp"):
        raise ValueError(
            f"sharding_mode must be 'fsdp' or 'ddp', got {sharding_mode!r}"
        )
    fsdp_size, ep_size = _validate_mesh_axes(mesh)
    replicated = NamedSharding(mesh, PartitionSpec())
    if sharding_mode == "ddp":
        return jax.tree.map(lambda _: replicated, params)

    def _shard_leaf(path: tuple[Any, ...], leaf: Any) -> NamedSharding:
        if not (hasattr(leaf, "ndim") and hasattr(leaf, "shape")):
            return replicated
        shape: tuple[int, ...] = tuple(int(dim) for dim in leaf.shape)
        ndim = int(leaf.ndim)
        key_str = "/".join(str(p) for p in path).lower()

        if ndim == 3 and any(name in key_str for name in _MOE_EXPERT_WEIGHT_NAMES):
            ep_axis: str | None = "ep" if shape[0] % ep_size == 0 else None
            divisible = [ax for ax in (1, 2) if shape[ax] % fsdp_size == 0]
            fsdp_axis = max(divisible, key=lambda ax: shape[ax]) if divisible else None
            axes: list[str | None] = [ep_axis, None, None]
            if fsdp_axis is not None:
                axes[fsdp_axis] = "fsdp"
            if all(a is None for a in axes):
                return replicated
            return NamedSharding(mesh, PartitionSpec(*axes))

        if ndim == 2:
            divisible = [ax for ax in (0, 1) if shape[ax] % fsdp_size == 0]
            if not divisible:
                return replicated
            fsdp_axis = max(divisible, key=lambda ax: shape[ax])
            spec = PartitionSpec("fsdp", None) if fsdp_axis == 0 else PartitionSpec(None, "fsdp")
            return NamedSharding(mesh, spec)

        return replicated

    return jax.tree_util.tree_map_with_path(_shard_leaf, params)


def _spec_compatible_with_shape(
    spec: PartitionSpec,
    shape: tuple[int, ...],
    mesh: _MeshLike,
) -> bool:
    if len(spec) > len(shape):
        return False
    for ax_idx, axis_entry in enumerate(spec):
        if axis_entry is None:
            continue
        if isinstance(axis_entry, tuple):
            denom = 1
            for sub_axis in axis_entry:
                denom *= int(mesh.shape[sub_axis])
        else:
            denom = int(mesh.shape[axis_entry])
        if shape[ax_idx] % denom != 0:
            return False
    return True


def get_opt_state_sharding(
    opt_state: optax.OptState,
    param_sharding: Any,
    mesh: _MeshLike,
) -> Any:
    """Mirror ``param_sharding`` onto parameter-shaped optimizer state leaves; replicate scalars."""
    _validate_mesh_axes(mesh)
    replicated = NamedSharding(mesh, PartitionSpec())

    path_to_sharding: dict[tuple[str, ...], NamedSharding] = {}
    for path, sharding in jax.tree_util.tree_leaves_with_path(param_sharding):
        if isinstance(sharding, NamedSharding):
            path_to_sharding[tuple(str(p) for p in path)] = sharding

    def _shard_opt_leaf(path: tuple[Any, ...], leaf: Any) -> NamedSharding:
        if not (hasattr(leaf, "ndim") and hasattr(leaf, "shape")):
            return replicated
        if int(leaf.ndim) == 0:
            return replicated

        shape = tuple(int(dim) for dim in leaf.shape)
        opt_key = tuple(str(p) for p in path)
        for start in range(len(opt_key)):
            candidate = path_to_sharding.get(opt_key[start:])
            if candidate is not None and _spec_compatible_with_shape(candidate.spec, shape, mesh):
                return candidate
        return replicated

    return jax.tree_util.tree_map_with_path(_shard_opt_leaf, opt_state)


def get_batch_sharding(mesh: _MeshLike, batch_size: int) -> NamedSharding:
    """Return ``PartitionSpec("fsdp")`` when ``batch_size % fsdp == 0``, else replicated."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive int, got {batch_size!r}")
    fsdp_size, _ = _validate_mesh_axes(mesh)
    spec = PartitionSpec("fsdp") if batch_size % fsdp_size == 0 else PartitionSpec()
    return NamedSharding(mesh, spec)


def shard_pytree(tree: Any, sharding_tree: Any) -> Any:
    """Place every array leaf of ``tree`` according to ``sharding_tree`` via ``jax.device_put``."""
    if tree is None:
        return None
    return jax.tree.map(jax.device_put, tree, sharding_tree)


def _is_ddp_shard_map_eligible(
    mesh: Mesh,
    param_sharding: Any,
    batch_sharding: NamedSharding,
) -> bool:
    """Return True iff the mesh and shardings represent multi-device pure DDP."""
    fsdp_size, ep_size = _validate_mesh_axes(mesh)
    if ep_size != 1 or fsdp_size < 2:
        return False
    if batch_sharding.spec != PartitionSpec("fsdp"):
        return False
    sharding_leaves = [
        leaf for leaf in jax.tree.leaves(param_sharding) if isinstance(leaf, NamedSharding)
    ]
    return len(sharding_leaves) > 0 and all(
        leaf.spec == PartitionSpec() for leaf in sharding_leaves
    )


def _select_if_finite(candidate: Any, old: Any, grads_finite: jax.Array) -> Any:
    """Branchlessly keep ``old`` leaves when ``~grads_finite``."""

    def _sel(new_leaf: Any, old_leaf: Any) -> Any:
        if isinstance(new_leaf, jax.Array) and isinstance(old_leaf, jax.Array):
            return jnp.where(grads_finite, new_leaf, old_leaf)
        return new_leaf

    return jax.tree.map(_sel, candidate, old)


def make_sharded_train_step(
    model_def: nnx.GraphDef[LumenModel],
    cfg: LumenConfig,
    tx: optax.GradientTransformation,
    mesh: Mesh,
    param_sharding: Any,
    opt_state_sharding: Any,
    router_bias_sharding: NamedSharding | None,
    batch_sharding: NamedSharding,
    *,
    donate: bool = True,
) -> Callable[..., tuple[nnx.State, optax.OptState, jax.Array | None, TrainStepMetrics]]:
    """Create a JIT-compiled SPMD training step with explicit shardings and optional donation."""
    _validate_mesh_axes(mesh)
    replicated = NamedSharding(mesh, PartitionSpec())
    has_moe = cfg.arch_mode != "dense" and cfg.num_layers > 1
    use_fp16_scale = cfg.compute_dtype == "float16"
    use_ddp_shard_map = _is_ddp_shard_map_eligible(mesh, param_sharding, batch_sharding)
    static_ls = init_loss_scale(cfg.compute_dtype, initial_scale=1024.0)
    compiled_cache: dict[
        tuple[bool, bool, bool, bool, bool],
        Callable[..., tuple[nnx.State, optax.OptState, jax.Array | None, TrainStepMetrics]],
    ] = {}

    def _raw_step(
        params: nnx.State,
        opt_state: optax.OptState,
        router_biases: jax.Array | None,
        input_ids: jax.Array,
        pos_ids: jax.Array,
        is_vision: jax.Array,
        targets: jax.Array,
        loss_mask: jax.Array,
        vision_embeds: jax.Array | None,
        doc_ids: jax.Array | None,
        images: jax.Array | None,
        vision_slot_indices: jax.Array | None,
    ) -> tuple[nnx.State, optax.OptState, jax.Array | None, TrainStepMetrics]:
        if use_ddp_shard_map:
            rep_spec = PartitionSpec()
            batch_spec = PartitionSpec("fsdp")
            in_specs: tuple[Any, ...] = (
                rep_spec,
                rep_spec if router_biases is not None else None,
                batch_spec,
                batch_spec,
                batch_spec,
                batch_spec,
                batch_spec,
                batch_spec if vision_embeds is not None else None,
                batch_spec if doc_ids is not None else None,
                batch_spec if images is not None else None,
                batch_spec if vision_slot_indices is not None else None,
            )
            out_specs: tuple[Any, ...] = (
                rep_spec,
                rep_spec,
                rep_spec if has_moe else None,
                rep_spec,
            )

            def _local_grad_step(
                local_params: nnx.State,
                local_router_biases: jax.Array | None,
                local_input_ids: jax.Array,
                local_pos_ids: jax.Array,
                local_is_vision: jax.Array,
                local_targets: jax.Array,
                local_loss_mask: jax.Array,
                local_vision_embeds: jax.Array | None,
                local_doc_ids: jax.Array | None,
                local_images: jax.Array | None,
                local_vision_slot_indices: jax.Array | None,
            ) -> tuple[nnx.State, dict[str, jax.Array], jax.Array | None, jax.Array]:
                def loss_fn(
                    p: nnx.State,
                ) -> tuple[jax.Array, tuple[dict[str, jax.Array], jax.Array | None]]:
                    p_compute = cast_params_for_compute(p, cfg.compute_dtype)
                    model = nnx.merge(model_def, p_compute)
                    output = model(
                        local_input_ids,
                        local_pos_ids,
                        local_is_vision,
                        router_biases=local_router_biases,
                        vision_embeds=local_vision_embeds,
                        doc_ids=local_doc_ids,
                        images=local_images,
                        vision_slot_indices=local_vision_slot_indices,
                    )
                    total_loss, local_metrics = compute_lumen_loss(
                        output, local_targets, local_loss_mask, cfg, doc_ids=local_doc_ids
                    )
                    opt_loss = scale_loss(total_loss, static_ls) if use_fp16_scale else total_loss
                    return opt_loss, (local_metrics, output.expert_loads)

                (_, (local_loss_metrics, local_expert_loads)), raw_grads = jax.value_and_grad(
                    loss_fn, has_aux=True
                )(local_params)
                local_grads = unscale_grads(raw_grads, static_ls) if use_fp16_scale else raw_grads
                synced_grads = jax.lax.pmean(local_grads, "fsdp")
                synced_metrics = jax.lax.pmean(local_loss_metrics, "fsdp")
                synced_loads = (
                    None
                    if local_expert_loads is None
                    else jax.lax.pmean(local_expert_loads, "fsdp")
                )
                local_has_vis = jnp.any(local_is_vision.astype(jnp.bool_))
                synced_has_vis = jax.lax.pmax(
                    local_has_vis.astype(jnp.int32), "fsdp"
                ).astype(jnp.bool_)
                return synced_grads, synced_metrics, synced_loads, synced_has_vis

            grads, loss_metrics, expert_loads, has_vision = jax.shard_map(
                _local_grad_step,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=False,
            )(
                params,
                router_biases,
                input_ids,
                pos_ids,
                is_vision,
                targets,
                loss_mask,
                vision_embeds,
                doc_ids,
                images,
                vision_slot_indices,
            )
        else:
            def loss_fn(
                p: nnx.State,
            ) -> tuple[jax.Array, tuple[dict[str, jax.Array], jax.Array | None]]:
                p_compute = cast_params_for_compute(p, cfg.compute_dtype)
                model = nnx.merge(model_def, p_compute)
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
                total_loss, local_loss_metrics = compute_lumen_loss(
                    output, targets, loss_mask, cfg, doc_ids=doc_ids
                )
                opt_loss = scale_loss(total_loss, static_ls) if use_fp16_scale else total_loss
                return opt_loss, (local_loss_metrics, output.expert_loads)

            (_, (loss_metrics, expert_loads)), raw_grads = jax.value_and_grad(
                loss_fn, has_aux=True
            )(params)
            grads = unscale_grads(raw_grads, static_ls) if use_fp16_scale else raw_grads
            has_vision = jnp.any(is_vision.astype(jnp.bool_))

        grad_norm = optax.tree.norm(grads)

        updates, candidate_opt_state = tx.update(grads, opt_state, params)
        candidate_params = optax.apply_updates(params, updates)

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
            base_biases = router_biases
            new_router_biases = router_biases

        if use_fp16_scale:
            grads_finite = all_grads_finite(grads)
            new_params = _select_if_finite(new_params, params, grads_finite)
            new_opt_state = _select_if_finite(new_opt_state, opt_state, grads_finite)
            if new_router_biases is not None and base_biases is not None:
                new_router_biases = _select_if_finite(new_router_biases, base_biases, grads_finite)

        metrics = TrainStepMetrics(
            total_loss=loss_metrics["total_loss"],
            ce_loss=loss_metrics["ce_loss"],
            mtp_loss=loss_metrics["mtp_loss"],
            z_loss=loss_metrics["z_loss"],
            grad_norm=grad_norm,
        )
        return new_params, new_opt_state, new_router_biases, metrics

    def _get_compiled(
        presence: tuple[bool, bool, bool, bool, bool],
    ) -> Callable[..., tuple[nnx.State, optax.OptState, jax.Array | None, TrainStepMetrics]]:
        compiled = compiled_cache.get(presence)
        if compiled is not None:
            return compiled

        (
            has_router_biases,
            has_vision_embeds,
            has_doc_ids,
            has_images,
            has_vision_slot_indices,
        ) = presence

        eff_router_sharding = (
            router_bias_sharding if router_bias_sharding is not None else replicated
        )
        in_shardings: tuple[Any, ...] = (
            param_sharding,
            opt_state_sharding,
            eff_router_sharding if has_router_biases else None,
            batch_sharding,
            batch_sharding,
            batch_sharding,
            batch_sharding,
            batch_sharding,
            batch_sharding if has_vision_embeds else None,
            batch_sharding if has_doc_ids else None,
            batch_sharding if has_images else None,
            batch_sharding if has_vision_slot_indices else None,
        )
        out_router_sharding = eff_router_sharding if (has_router_biases or has_moe) else None
        out_shardings: tuple[Any, ...] = (
            param_sharding,
            opt_state_sharding,
            out_router_sharding,
            replicated,
        )
        donate_argnums: tuple[int, ...] = (
            ((0, 1, 2) if has_router_biases else (0, 1)) if donate else ()
        )

        compiled = jax.jit(
            _raw_step,
            in_shardings=in_shardings,
            out_shardings=out_shardings,
            donate_argnums=donate_argnums,
        )
        compiled_cache[presence] = compiled
        return compiled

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
        presence = (
            router_biases is not None,
            vision_embeds is not None,
            doc_ids is not None,
            images is not None,
            vision_slot_indices is not None,
        )
        compiled = _get_compiled(presence)
        return compiled(
            params,
            opt_state,
            router_biases,
            input_ids,
            pos_ids,
            is_vision,
            targets,
            loss_mask,
            vision_embeds,
            doc_ids,
            images,
            vision_slot_indices,
        )

    return step_fn


def make_sharded_microbatch_grad_step(
    model_def: nnx.GraphDef[LumenModel],
    cfg: LumenConfig,
    mesh: Mesh,
    param_sharding: Any,
    router_bias_sharding: NamedSharding | None,
    batch_sharding: NamedSharding,
) -> Callable[..., tuple[nnx.State, dict[str, jax.Array], jax.Array | None, jax.Array]]:
    """Create a JIT-compiled microbatch gradient step for gradient accumulation / FP16 scaling."""
    _validate_mesh_axes(mesh)
    replicated = NamedSharding(mesh, PartitionSpec())
    has_moe = cfg.arch_mode != "dense" and cfg.num_layers > 1
    use_fp16_scale = cfg.compute_dtype == "float16"
    use_ddp_shard_map = _is_ddp_shard_map_eligible(mesh, param_sharding, batch_sharding)
    compiled_cache: dict[
        tuple[bool, bool, bool, bool, bool],
        Callable[..., tuple[nnx.State, dict[str, jax.Array], jax.Array | None, jax.Array]],
    ] = {}

    def _raw_microbatch(
        params: nnx.State,
        router_biases: jax.Array | None,
        loss_scale: DynamicLossScale,
        input_ids: jax.Array,
        pos_ids: jax.Array,
        is_vision: jax.Array,
        targets: jax.Array,
        loss_mask: jax.Array,
        vision_embeds: jax.Array | None,
        doc_ids: jax.Array | None,
        images: jax.Array | None,
        vision_slot_indices: jax.Array | None,
    ) -> tuple[nnx.State, dict[str, jax.Array], jax.Array | None, jax.Array]:
        if use_ddp_shard_map:
            rep_spec = PartitionSpec()
            batch_spec = PartitionSpec("fsdp")
            in_specs: tuple[Any, ...] = (
                rep_spec,
                rep_spec if router_biases is not None else None,
                rep_spec,
                batch_spec,
                batch_spec,
                batch_spec,
                batch_spec,
                batch_spec,
                batch_spec if vision_embeds is not None else None,
                batch_spec if doc_ids is not None else None,
                batch_spec if images is not None else None,
                batch_spec if vision_slot_indices is not None else None,
            )
            out_specs: tuple[Any, ...] = (
                rep_spec,
                rep_spec,
                rep_spec if has_moe else None,
                rep_spec,
            )

            def _local_microbatch(
                local_params: nnx.State,
                local_router_biases: jax.Array | None,
                local_loss_scale: DynamicLossScale,
                local_input_ids: jax.Array,
                local_pos_ids: jax.Array,
                local_is_vision: jax.Array,
                local_targets: jax.Array,
                local_loss_mask: jax.Array,
                local_vision_embeds: jax.Array | None,
                local_doc_ids: jax.Array | None,
                local_images: jax.Array | None,
                local_vision_slot_indices: jax.Array | None,
            ) -> tuple[nnx.State, dict[str, jax.Array], jax.Array | None, jax.Array]:
                def loss_fn(
                    p: nnx.State,
                ) -> tuple[jax.Array, tuple[dict[str, jax.Array], jax.Array | None]]:
                    p_compute = cast_params_for_compute(p, cfg.compute_dtype)
                    model = nnx.merge(model_def, p_compute)
                    output = model(
                        local_input_ids,
                        local_pos_ids,
                        local_is_vision,
                        router_biases=local_router_biases,
                        vision_embeds=local_vision_embeds,
                        doc_ids=local_doc_ids,
                        images=local_images,
                        vision_slot_indices=local_vision_slot_indices,
                    )
                    total_loss, local_metrics = compute_lumen_loss(
                        output, local_targets, local_loss_mask, cfg, doc_ids=local_doc_ids
                    )
                    opt_loss = (
                        scale_loss(total_loss, local_loss_scale)
                        if use_fp16_scale
                        else total_loss
                    )
                    return opt_loss, (local_metrics, output.expert_loads)

                (_, (local_loss_metrics, local_expert_loads)), raw_grads = jax.value_and_grad(
                    loss_fn, has_aux=True
                )(local_params)
                if use_fp16_scale:
                    local_grads_f32 = unscale_grads(raw_grads, local_loss_scale)
                else:
                    local_grads_f32 = jax.tree.map(
                        lambda x: (
                            x.astype(jnp.float32)
                            if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)
                            else x
                        ),
                        raw_grads,
                    )
                synced_grads = jax.lax.pmean(local_grads_f32, "fsdp")
                synced_metrics = jax.lax.pmean(local_loss_metrics, "fsdp")
                synced_loads = (
                    None
                    if local_expert_loads is None
                    else jax.lax.pmean(local_expert_loads, "fsdp")
                )
                local_has_vis = jnp.any(local_is_vision.astype(jnp.bool_))
                synced_has_vis = jax.lax.pmax(
                    local_has_vis.astype(jnp.int32), "fsdp"
                ).astype(jnp.bool_)
                return synced_grads, synced_metrics, synced_loads, synced_has_vis

            return jax.shard_map(
                _local_microbatch,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=out_specs,
                check_vma=False,
            )(
                params,
                router_biases,
                loss_scale,
                input_ids,
                pos_ids,
                is_vision,
                targets,
                loss_mask,
                vision_embeds,
                doc_ids,
                images,
                vision_slot_indices,
            )

        def loss_fn(
            p: nnx.State,
        ) -> tuple[jax.Array, tuple[dict[str, jax.Array], jax.Array | None]]:
            p_compute = cast_params_for_compute(p, cfg.compute_dtype)
            model = nnx.merge(model_def, p_compute)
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
            opt_loss = scale_loss(total_loss, loss_scale) if use_fp16_scale else total_loss
            return opt_loss, (loss_metrics, output.expert_loads)

        (_, (loss_metrics, expert_loads)), raw_grads = jax.value_and_grad(loss_fn, has_aux=True)(
            params
        )
        if use_fp16_scale:
            grads_f32 = unscale_grads(raw_grads, loss_scale)
        else:
            grads_f32 = jax.tree.map(
                lambda x: (
                    x.astype(jnp.float32)
                    if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating)
                    else x
                ),
                raw_grads,
            )
        has_vision = jnp.any(is_vision.astype(jnp.bool_))
        return grads_f32, loss_metrics, expert_loads, has_vision

    def _get_compiled(
        presence: tuple[bool, bool, bool, bool, bool],
    ) -> Callable[..., tuple[nnx.State, dict[str, jax.Array], jax.Array | None, jax.Array]]:
        compiled = compiled_cache.get(presence)
        if compiled is not None:
            return compiled

        (
            has_router_biases,
            has_vision_embeds,
            has_doc_ids,
            has_images,
            has_vision_slot_indices,
        ) = presence

        eff_router_sharding = (
            router_bias_sharding if router_bias_sharding is not None else replicated
        )
        in_shardings: tuple[Any, ...] = (
            param_sharding,
            eff_router_sharding if has_router_biases else None,
            replicated,
            batch_sharding,
            batch_sharding,
            batch_sharding,
            batch_sharding,
            batch_sharding,
            batch_sharding if has_vision_embeds else None,
            batch_sharding if has_doc_ids else None,
            batch_sharding if has_images else None,
            batch_sharding if has_vision_slot_indices else None,
        )
        out_shardings: tuple[Any, ...] = (
            param_sharding,
            replicated,
            replicated if has_moe else None,
            replicated,
        )
        compiled = jax.jit(
            _raw_microbatch,
            in_shardings=in_shardings,
            out_shardings=out_shardings,
        )
        compiled_cache[presence] = compiled
        return compiled

    def microbatch_fn(
        params: nnx.State,
        router_biases: jax.Array | None,
        loss_scale: DynamicLossScale,
        input_ids: jax.Array,
        pos_ids: jax.Array,
        is_vision: jax.Array,
        targets: jax.Array,
        loss_mask: jax.Array,
        *,
        vision_embeds: jax.Array | None = None,
        doc_ids: jax.Array | None = None,
        images: jax.Array | None = None,
        vision_slot_indices: jax.Array | None = None,
    ) -> tuple[nnx.State, dict[str, jax.Array], jax.Array | None, jax.Array]:
        presence = (
            router_biases is not None,
            vision_embeds is not None,
            doc_ids is not None,
            images is not None,
            vision_slot_indices is not None,
        )
        compiled = _get_compiled(presence)
        return compiled(
            params,
            router_biases,
            loss_scale,
            input_ids,
            pos_ids,
            is_vision,
            targets,
            loss_mask,
            vision_embeds,
            doc_ids,
            images,
            vision_slot_indices,
        )

    return microbatch_fn


def make_sharded_apply_updates_step(
    cfg: LumenConfig,
    tx: optax.GradientTransformation,
    mesh: Mesh,
    param_sharding: Any,
    opt_state_sharding: Any,
    router_bias_sharding: NamedSharding | None,
    *,
    donate: bool = False,
) -> Callable[
    ...,
    tuple[
        nnx.State,
        optax.OptState,
        jax.Array | None,
        DynamicLossScale,
        jax.Array,
        jax.Array,
    ],
]:
    """Create a JIT-compiled optimizer update step with FP16 overflow guard & dynamic loss scale."""
    _validate_mesh_axes(mesh)
    replicated = NamedSharding(mesh, PartitionSpec())
    use_fp16_scale = cfg.compute_dtype == "float16"
    compiled_cache: dict[
        tuple[bool, bool],
        Callable[
            ...,
            tuple[
                nnx.State,
                optax.OptState,
                jax.Array | None,
                DynamicLossScale,
                jax.Array,
                jax.Array,
            ],
        ],
    ] = {}

    def _raw_apply(
        params: nnx.State,
        opt_state: optax.OptState,
        router_biases: jax.Array | None,
        mean_grads: nnx.State,
        mean_expert_loads: jax.Array | None,
        has_vision: jax.Array,
        loss_scale: DynamicLossScale,
    ) -> tuple[
        nnx.State,
        optax.OptState,
        jax.Array | None,
        DynamicLossScale,
        jax.Array,
        jax.Array,
    ]:
        grad_norm = optax.tree.norm(mean_grads)
        grads_finite = all_grads_finite(mean_grads)

        updates, candidate_opt_state = tx.update(mean_grads, opt_state, params)
        candidate_params = optax.apply_updates(params, updates)

        new_params = _freeze_vision_leaves(candidate_params, params, has_vision)
        new_opt_state = _freeze_vision_leaves(candidate_opt_state, opt_state, has_vision)

        if mean_expert_loads is not None:
            base_biases = (
                router_biases
                if router_biases is not None
                else jnp.zeros_like(mean_expert_loads, dtype=jnp.float32)
            )
            new_router_biases: jax.Array | None = update_router_biases(
                base_biases,
                mean_expert_loads,
                cfg.moe.router_bias_gamma,
            )
        else:
            base_biases = router_biases
            new_router_biases = router_biases

        if use_fp16_scale:
            new_params = _select_if_finite(new_params, params, grads_finite)
            new_opt_state = _select_if_finite(new_opt_state, opt_state, grads_finite)
            if new_router_biases is not None and base_biases is not None:
                new_router_biases = _select_if_finite(new_router_biases, base_biases, grads_finite)
            new_loss_scale = update_loss_scale(loss_scale, grads_finite)
        else:
            new_loss_scale = loss_scale

        return new_params, new_opt_state, new_router_biases, new_loss_scale, grad_norm, grads_finite

    def _get_compiled(
        presence: tuple[bool, bool],
    ) -> Callable[
        ...,
        tuple[
            nnx.State,
            optax.OptState,
            jax.Array | None,
            DynamicLossScale,
            jax.Array,
            jax.Array,
        ],
    ]:
        compiled = compiled_cache.get(presence)
        if compiled is not None:
            return compiled

        has_router_biases, has_expert_loads = presence
        eff_router_sharding = (
            router_bias_sharding if router_bias_sharding is not None else replicated
        )
        in_shardings: tuple[Any, ...] = (
            param_sharding,
            opt_state_sharding,
            eff_router_sharding if has_router_biases else None,
            param_sharding,
            replicated if has_expert_loads else None,
            replicated,
            replicated,
        )
        out_router_sharding = (
            eff_router_sharding if (has_router_biases or has_expert_loads) else None
        )
        out_shardings: tuple[Any, ...] = (
            param_sharding,
            opt_state_sharding,
            out_router_sharding,
            replicated,
            replicated,
            replicated,
        )
        donate_argnums: tuple[int, ...] = (
            ((0, 1, 2) if has_router_biases else (0, 1)) if donate else ()
        )
        compiled = jax.jit(
            _raw_apply,
            in_shardings=in_shardings,
            out_shardings=out_shardings,
            donate_argnums=donate_argnums,
        )
        compiled_cache[presence] = compiled
        return compiled

    def apply_fn(
        params: nnx.State,
        opt_state: optax.OptState,
        router_biases: jax.Array | None,
        mean_grads: nnx.State,
        mean_expert_loads: jax.Array | None,
        has_vision: jax.Array,
        loss_scale: DynamicLossScale,
    ) -> tuple[
        nnx.State,
        optax.OptState,
        jax.Array | None,
        DynamicLossScale,
        jax.Array,
        jax.Array,
    ]:
        presence = (router_biases is not None, mean_expert_loads is not None)
        compiled = _get_compiled(presence)
        return compiled(
            params,
            opt_state,
            router_biases,
            mean_grads,
            mean_expert_loads,
            has_vision,
            loss_scale,
        )

    return apply_fn
