"""TPU v5e-8 smoke check for SplashAttention, MXU DeltaNet, and sharded FSDP+EP train step."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.sharding import NamedSharding, PartitionSpec

from lumen.analysis.flops import estimate_step_flops
from lumen.config import (
    AttentionConfig,
    ComputeDtype,
    DeltaNetConfig,
    KernelBackend,
    LumenConfig,
    MoEConfig,
    MTPConfig,
    VisionConfig,
    WSDConfig,
)
from lumen.model.kernels import (
    deltanet_chunked_tpu,
    gqa_attention_portable,
    gqa_attention_splash,
    resolve_attention_backend,
)
from lumen.model.lumen import LumenModel
from lumen.train.optimizer import build_optimizer
from lumen.train.precision import resolve_compute_dtype
from lumen.train.sharding import (
    MeshConfig,
    create_device_mesh,
    get_batch_sharding,
    get_opt_state_sharding,
    get_param_sharding,
    make_sharded_train_step,
    shard_pytree,
)

TPU_V5E8_PEAK_BF16_FLOPS_PER_S = 1.576e15
GPU_T4X2_PEAK_FP16_FLOPS_PER_S = 130.0e12
DTypeName = ComputeDtype


def _resolve_dtype(name: DTypeName) -> Any:
    return resolve_compute_dtype(name)


def _check_gqa_attention(
    *,
    head_dim: int,
    seq_len: int,
    dtype_name: DTypeName,
    effective_backend: Literal["portable", "pallas"],
    use_interpret: bool,
    seed: int,
) -> dict[str, Any]:
    dtype = _resolve_dtype(dtype_name)
    key = jax.random.key(seed)
    k_q, k_k, k_v = jax.random.split(key, 3)
    batch_size = 1
    num_heads = 4
    num_kv_heads = 2

    q = jax.random.normal(k_q, (batch_size, seq_len, num_heads, head_dim), dtype=dtype) * 0.5
    k = jax.random.normal(k_k, (batch_size, seq_len, num_kv_heads, head_dim), dtype=dtype) * 0.5
    v = jax.random.normal(k_v, (batch_size, seq_len, num_kv_heads, head_dim), dtype=dtype) * 0.5

    t0 = time.perf_counter()
    if effective_backend == "pallas":
        out = gqa_attention_splash(q, k, v, block_size=128, interpret=use_interpret)
    else:
        out = gqa_attention_portable(q, k, v)
    out = jax.block_until_ready(out)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    all_finite = bool(np.all(np.isfinite(np.asarray(out.astype(jnp.float32)))))
    return {
        "passed": all_finite,
        "all_finite": all_finite,
        "head_dim": head_dim,
        "seq_len": seq_len,
        "dtype": dtype_name,
        "backend_used": effective_backend,
        "interpret": use_interpret if effective_backend == "pallas" else False,
        "output_shape": [int(dim) for dim in out.shape],
        "latency_ms": float(latency_ms),
    }


def _check_deltanet_tpu(
    *,
    seq_len: int,
    dtype_name: DTypeName,
    chunk_size: int = 64,
    seed: int = 10,
) -> dict[str, Any]:
    dtype = _resolve_dtype(dtype_name)
    key = jax.random.key(seed)
    k_q, k_k, k_v, k_a, k_b = jax.random.split(key, 5)
    batch_size = 1
    num_heads = 4
    head_dim = 64

    q = jax.random.normal(k_q, (batch_size, seq_len, num_heads, head_dim), dtype=dtype) * 0.2
    k = jax.random.normal(k_k, (batch_size, seq_len, num_heads, head_dim), dtype=dtype) * 0.2
    v = jax.random.normal(k_v, (batch_size, seq_len, num_heads, head_dim), dtype=dtype) * 0.2
    alpha = jax.nn.sigmoid(
        jax.random.normal(k_a, (batch_size, seq_len, num_heads), dtype=jnp.float32) + 1.0
    ).astype(dtype)
    beta = jax.nn.sigmoid(
        jax.random.normal(k_b, (batch_size, seq_len, num_heads), dtype=jnp.float32) - 1.0
    ).astype(dtype)

    t0 = time.perf_counter()
    out = deltanet_chunked_tpu(q, k, v, alpha, beta, chunk_size=chunk_size)
    out = jax.block_until_ready(out)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    all_finite = bool(np.all(np.isfinite(np.asarray(out.astype(jnp.float32)))))
    return {
        "passed": all_finite,
        "all_finite": all_finite,
        "chunk_size": chunk_size,
        "seq_len": seq_len,
        "dtype": dtype_name,
        "output_shape": [int(dim) for dim in out.shape],
        "latency_ms": float(latency_ms),
    }


def _check_sharded_train_step(
    *,
    seq_len: int,
    dtype_name: DTypeName,
    effective_backend: Literal["portable", "pallas"],
    remat: bool = False,
) -> dict[str, Any]:
    num_devices = len(jax.devices())
    batch_size = max(2, num_devices)
    cfg = LumenConfig(
        name="lumen-smoke-rung0",
        arch_mode="hybrid_moe",
        vocab_size=256,
        d_model=64,
        num_layers=4,
        gqa_interval=4,
        tie_embeddings=True,
        max_seq_len=max(seq_len, 256),
        compute_dtype=dtype_name,
        remat_blocks=remat,
        vision=VisionConfig(patch_size=16, merge_size=2, max_tokens=64, in_channels=3),
        moe=MoEConfig(
            num_routed_experts=4,
            num_shared_text_experts=1,
            num_shared_vision_experts=1,
            top_k=2,
            d_ff_exp=32,
            d_ff_dense=64,
        ),
        deltanet=DeltaNetConfig(
            num_heads=4,
            chunk_size=64,
            conv_kernel_size=4,
            kernel_backend=effective_backend,
        ),
        attention=AttentionConfig(
            num_heads=4,
            num_kv_heads=2,
            attention_backend="portable",
        ),
        mtp=MTPConfig(num_steps=2, loss_weight=0.3),
        wsd=WSDConfig(warmup_steps=10, stable_steps=100, decay_steps=10, min_lr_ratio=0.1),
    )

    ep = 2 if (num_devices >= 2 and num_devices % 2 == 0) else 1
    mesh = create_device_mesh(MeshConfig(fsdp=0, ep=ep))
    model = LumenModel(cfg, rngs=nnx.Rngs(0))
    model_def, params = nnx.split(model)
    tx = build_optimizer(cfg, params)
    opt_state = tx.init(params)
    router_biases: jax.Array | None = jnp.zeros(
        (model.num_moe_layers, cfg.moe.num_routed_experts),
        dtype=jnp.float32,
    )

    param_sharding = get_param_sharding(params, mesh)
    opt_state_sharding = get_opt_state_sharding(opt_state, param_sharding, mesh)
    router_bias_sharding = NamedSharding(mesh, PartitionSpec())
    batch_sharding = get_batch_sharding(mesh, batch_size)

    params = shard_pytree(params, param_sharding)
    opt_state = shard_pytree(opt_state, opt_state_sharding)
    router_biases = shard_pytree(router_biases, router_bias_sharding)

    step_fn = make_sharded_train_step(
        model_def=model_def,
        cfg=cfg,
        tx=tx,
        mesh=mesh,
        param_sharding=param_sharding,
        opt_state_sharding=opt_state_sharding,
        router_bias_sharding=router_bias_sharding,
        batch_sharding=batch_sharding,
        donate=True,
    )

    tokens = jax.random.randint(
        jax.random.key(7), (batch_size, seq_len), minval=0, maxval=cfg.vocab_size, dtype=jnp.int32
    )
    pos_1d = jnp.arange(seq_len, dtype=jnp.int32)[None, :, None]
    pos_ids = jnp.broadcast_to(pos_1d, (batch_size, seq_len, 2))
    is_vision = jnp.zeros((batch_size, seq_len), dtype=jnp.bool_)
    loss_mask = jnp.ones((batch_size, seq_len), dtype=jnp.float32)
    doc_ids = jnp.zeros((batch_size, seq_len), dtype=jnp.int32)

    input_ids = jax.device_put(tokens, batch_sharding)
    pos_ids = jax.device_put(pos_ids, batch_sharding)
    is_vision = jax.device_put(is_vision, batch_sharding)
    targets = jax.device_put(tokens, batch_sharding)
    loss_mask = jax.device_put(loss_mask, batch_sharding)
    doc_ids = jax.device_put(doc_ids, batch_sharding)

    t0 = time.perf_counter()
    params, opt_state, router_biases, cold_metrics = step_fn(
        params,
        opt_state,
        router_biases,
        input_ids,
        pos_ids,
        is_vision,
        targets,
        loss_mask,
        doc_ids=doc_ids,
    )
    cold_loss_arr = jax.block_until_ready(cold_metrics.total_loss)
    cold_gnorm_arr = jax.block_until_ready(cold_metrics.grad_norm)
    cold_elapsed_s = max(time.perf_counter() - t0, 1e-9)

    t1 = time.perf_counter()
    params, opt_state, router_biases, warm_metrics = step_fn(
        params,
        opt_state,
        router_biases,
        input_ids,
        pos_ids,
        is_vision,
        targets,
        loss_mask,
        doc_ids=doc_ids,
    )
    total_loss_arr = jax.block_until_ready(warm_metrics.total_loss)
    grad_norm_arr = jax.block_until_ready(warm_metrics.grad_norm)
    steady_elapsed_s = max(time.perf_counter() - t1, 1e-9)

    cold_loss = float(np.asarray(cold_loss_arr))
    cold_gnorm = float(np.asarray(cold_gnorm_arr))
    total_loss = float(np.asarray(total_loss_arr))
    grad_norm = float(np.asarray(grad_norm_arr))
    all_finite = (
        math.isfinite(cold_loss)
        and math.isfinite(cold_gnorm)
        and math.isfinite(total_loss)
        and math.isfinite(grad_norm)
    )

    tokens_per_step = batch_size * seq_len
    tok_per_s = tokens_per_step / cold_elapsed_s
    steady_tok_per_s = tokens_per_step / steady_elapsed_s
    step_flops = estimate_step_flops(cfg, batch_size, seq_len)
    mfu_gpu_t4x2 = (step_flops / steady_elapsed_s) / GPU_T4X2_PEAK_FP16_FLOPS_PER_S
    mfu_tpu_v5e8 = (step_flops / steady_elapsed_s) / TPU_V5E8_PEAK_BF16_FLOPS_PER_S

    cold_step_ms = float(cold_elapsed_s * 1000.0)
    steady_step_ms = float(steady_elapsed_s * 1000.0)
    return {
        "passed": all_finite,
        "all_finite": all_finite,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "dtype": dtype_name,
        "params_dtype": "float32",
        "compute_dtype": dtype_name,
        "requested_dtype": dtype_name,
        "remat_blocks": remat,
        "mesh_fsdp": int(mesh.shape["fsdp"]),
        "mesh_ep": int(mesh.shape["ep"]),
        "total_loss": total_loss,
        "grad_norm": grad_norm,
        "latency_ms": cold_step_ms,
        "cold_step_ms": cold_step_ms,
        "steady_step_ms": steady_step_ms,
        "includes_jit_compile": True,
        "tok_per_s": float(tok_per_s),
        "steady_tok_per_s": float(steady_tok_per_s),
        "step_flops": float(step_flops),
        "mfu_gpu_t4x2": float(mfu_gpu_t4x2),
        "mfu_tpu_v5e8": float(mfu_tpu_v5e8),
    }


def run_smoke_check(
    *,
    backend: KernelBackend = "auto",
    dtype: DTypeName = "bfloat16",
    seq_len: int = 256,
    remat: bool = False,
) -> dict[str, Any]:
    """Run SplashAttention, MXU DeltaNet, and sharded FSDP+EP smoke checks."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be positive, got {seq_len}")
    jax_backend = jax.default_backend()
    effective_backend = resolve_attention_backend(backend, seq_len)
    use_interpret = jax_backend != "tpu"

    checks: dict[str, dict[str, Any]] = {
        "gqa_attention_hd64": _check_gqa_attention(
            head_dim=64,
            seq_len=seq_len,
            dtype_name=dtype,
            effective_backend=effective_backend,
            use_interpret=use_interpret,
            seed=0,
        ),
        "gqa_attention_hd128": _check_gqa_attention(
            head_dim=128,
            seq_len=seq_len,
            dtype_name=dtype,
            effective_backend=effective_backend,
            use_interpret=use_interpret,
            seed=1,
        ),
        "deltanet_chunked_tpu": _check_deltanet_tpu(
            seq_len=seq_len,
            dtype_name=dtype,
            chunk_size=64,
            seed=10,
        ),
        "sharded_train_step": _check_sharded_train_step(
            seq_len=seq_len,
            dtype_name=dtype,
            effective_backend=effective_backend,
            remat=remat,
        ),
    }
    all_passed = all(bool(item["passed"]) for item in checks.values())
    return {
        "all_passed": all_passed,
        "backend_requested": backend,
        "backend_effective": effective_backend,
        "jax_backend": jax_backend,
        "num_devices": len(jax.devices()),
        "dtype": dtype,
        "remat": remat,
        "seq_len": seq_len,
        "checks": checks,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run TPU v5e-8 / GPU T4 x2 smoke checks for LUMEN kernels and sharded training."
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "portable", "pallas"),
        default="auto",
        help="Kernel backend selection (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Target compute/activation dtype for kernel and step checks (default: bfloat16).",
    )
    parser.add_argument(
        "--remat",
        action="store_true",
        help="Enable activation rematerialization (jax.checkpoint) on transformer blocks.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=256,
        help="Sequence length for kernel and training step checks (default: 256).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save structured JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_smoke_check(
        backend=cast(KernelBackend, args.backend),
        dtype=cast(DTypeName, args.dtype),
        seq_len=args.seq_len,
        remat=bool(args.remat),
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if report["all_passed"] else "FAIL"
    print(
        f"[smoke] {status} jax_backend={report['jax_backend']} "
        f"devices={report['num_devices']} backend={report['backend_effective']} "
        f"dtype={report['dtype']} remat={report['remat']} seq_len={report['seq_len']}"
    )
    for name, item in report["checks"].items():
        extra = ""
        if name == "sharded_train_step":
            extra = (
                f" loss={item['total_loss']:.4f} grad_norm={item['grad_norm']:.4f}"
                f" steady_ms={item['steady_step_ms']:.1f}"
                f" steady_tok/s={item['steady_tok_per_s']:.1f}"
                f" mfu_t4x2={item['mfu_gpu_t4x2']:.4f}"
                f" mfu_v5e8={item['mfu_tpu_v5e8']:.6f}"
            )
        mark = "OK" if item["passed"] else "FAIL"
        print(f"  - {name}: {mark} ({item['latency_ms']:.1f} ms){extra}")

    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
