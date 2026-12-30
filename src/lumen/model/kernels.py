"""TPU-optimized Pallas SplashAttention and MXU chunked Gated DeltaNet kernels."""

from __future__ import annotations

import math
from typing import Literal, cast

import jax
import jax.numpy as jnp
from jax.experimental.pallas.ops.tpu import splash_attention as sa

from lumen.config import KernelBackend

_VALID_BACKENDS: frozenset[str] = frozenset({"auto", "portable", "pallas"})
_SPLASH_LANE_MULTIPLE = 128


def resolve_attention_backend(
    backend: KernelBackend,
    seq_len: int,
) -> Literal["portable", "pallas"]:
    """Resolve the effective attention kernel backend for the active device and sequence length."""
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"attention_backend must be one of {sorted(_VALID_BACKENDS)}, got {backend!r}"
        )
    if backend == "portable":
        return "portable"
    if backend == "pallas":
        return "pallas"
    if jax.default_backend() == "tpu" and seq_len >= _SPLASH_LANE_MULTIPLE:
        return "pallas"
    return "portable"


def _validate_gqa_inputs(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    doc_ids: jax.Array | None,
) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D (B, T, H, D) tensors for q, k, v; got {q.shape}, {k.shape}, {v.shape}"
        )
    b, t, h_q, d = q.shape
    h_kv = k.shape[2]
    if k.shape != (b, t, h_kv, d):
        raise ValueError(f"Expected k shape {(b, t, h_kv, d)}, got {k.shape}")
    if v.shape != (b, t, h_kv, d):
        raise ValueError(f"Expected v shape {(b, t, h_kv, d)}, got {v.shape}")
    if h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"q heads ({h_q}) must be a positive multiple of kv heads ({h_kv})")
    if doc_ids is not None and doc_ids.shape != (b, t):
        raise ValueError(f"Expected doc_ids shape {(b, t)}, got {doc_ids.shape}")
    return b, t, h_q, h_kv, d


def _compute_doc_reset(doc_ids: jax.Array | None, b: int, t: int) -> jax.Array:
    if doc_ids is None:
        return jnp.zeros((b, t), dtype=jnp.bool_)
    if t == 0:
        return jnp.zeros((b, 0), dtype=jnp.bool_)
    return jnp.concatenate(
        [jnp.zeros((b, 1), dtype=jnp.bool_), doc_ids[:, 1:] != doc_ids[:, :-1]],
        axis=1,
    )


def gqa_attention_portable(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    doc_ids: jax.Array | None = None,
) -> jax.Array:
    """Portable JAX reference causal GQA attention on ``(B, T, H, D)`` tensors."""
    b, t, h_q, h_kv, d = _validate_gqa_inputs(q, k, v, doc_ids)
    orig_dtype = q.dtype
    if t == 0:
        return jnp.zeros((b, 0, h_q, d), dtype=orig_dtype)

    if h_q != h_kv:
        repeats = h_q // h_kv
        k = jnp.repeat(k, repeats, axis=2)
        v = jnp.repeat(v, repeats, axis=2)

    scale = 1.0 / math.sqrt(d)
    scores = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32) * scale

    idx = jnp.arange(t)
    causal_mask = idx[:, None] >= idx[None, :]
    if doc_ids is not None:
        seg_id = jnp.cumsum(_compute_doc_reset(doc_ids, b, t).astype(jnp.int32), axis=1)
        doc_mask = seg_id[:, :, None] == seg_id[:, None, :]
        mask = causal_mask[None, None, :, :] & doc_mask[:, None, :, :]
    else:
        mask = causal_mask[None, None, :, :]

    scores = jnp.where(mask, scores, -jnp.inf)
    attn_weights = jax.nn.softmax(scores, axis=-1)
    if orig_dtype == jnp.float16:
        out = jnp.einsum(
            "bhts,bshd->bthd",
            attn_weights.astype(orig_dtype),
            v,
            preferred_element_type=jnp.float32,
        )
    else:
        out = jnp.einsum("bhts,bshd->bthd", attn_weights, v.astype(jnp.float32))
    return out.astype(orig_dtype)


def gqa_attention_splash(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    doc_ids: jax.Array | None = None,
    *,
    block_size: int = 128,
    interpret: bool | None = None,
) -> jax.Array:
    """TPU Pallas SplashAttention causal GQA kernel with 128-lane padding and doc segmentation.

    Scales ``q`` by ``1 / sqrt(head_dim)`` explicitly (SplashAttention does not scale internally),
    pads sequence length ``T`` up to a multiple of ``block_size`` (a multiple of 128), and assigns
    monotonic ``seg_id >= 1`` to real tokens and ``0`` to padded tail positions so ``SegmentIds``
    never leaks across document boundaries or into padding.
    """
    if block_size <= 0 or block_size % _SPLASH_LANE_MULTIPLE != 0:
        raise ValueError(
            f"block_size must be a positive multiple of {_SPLASH_LANE_MULTIPLE}, got {block_size}"
        )
    b, t, h_q, _h_kv, d = _validate_gqa_inputs(q, k, v, doc_ids)
    orig_dtype = q.dtype
    if t == 0:
        return jnp.zeros((b, 0, h_q, d), dtype=orig_dtype)

    t_pad = ((t + block_size - 1) // block_size) * block_size
    pad_len = t_pad - t

    scale = 1.0 / math.sqrt(d)
    q_scaled = (q.astype(jnp.float32) * scale).astype(orig_dtype)

    if pad_len > 0:
        q_pad = jnp.pad(q_scaled, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        k_pad = jnp.pad(k, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        v_pad = jnp.pad(v, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
    else:
        q_pad = q_scaled
        k_pad = k
        v_pad = v

    # SplashAttention expects (H, T_pad, D) per batch element.
    q_bhtd = jnp.transpose(q_pad, (0, 2, 1, 3))
    k_bhtd = jnp.transpose(k_pad, (0, 2, 1, 3))
    v_bhtd = jnp.transpose(v_pad, (0, 2, 1, 3))

    use_interpret = (jax.default_backend() != "tpu") if interpret is None else interpret
    mask = sa.MultiHeadMask([sa.CausalMask((t_pad, t_pad)) for _ in range(h_q)])
    block_sizes = sa.BlockSizes(
        block_q=block_size,
        block_kv=block_size,
        block_kv_compute=block_size,
        block_q_dkv=block_size,
        block_kv_dkv=block_size,
        block_kv_dkv_compute=block_size,
        block_q_dq=block_size,
        block_kv_dq=block_size,
    )
    splash_fn = sa.make_splash_mha_single_device(
        mask,
        block_sizes=block_sizes,
        interpret=use_interpret,
    )

    if doc_ids is not None or pad_len > 0:
        if doc_ids is not None:
            reset = _compute_doc_reset(doc_ids, b, t)
            seg_real = jnp.cumsum(reset.astype(jnp.int32), axis=1) + 1
        else:
            seg_real = jnp.ones((b, t), dtype=jnp.int32)
        seg = (
            jnp.pad(seg_real, ((0, 0), (0, pad_len)), constant_values=0)
            if pad_len > 0
            else seg_real
        )

        def _run_with_seg(
            qi: jax.Array, ki: jax.Array, vi: jax.Array, si: jax.Array
        ) -> jax.Array:
            return cast(jax.Array, splash_fn(qi, ki, vi, sa.SegmentIds(q=si, kv=si)))

        out_bhtd = jax.vmap(_run_with_seg)(q_bhtd, k_bhtd, v_bhtd, seg)
    else:
        def _run_no_seg(qi: jax.Array, ki: jax.Array, vi: jax.Array) -> jax.Array:
            return cast(jax.Array, splash_fn(qi, ki, vi))

        out_bhtd = jax.vmap(_run_no_seg)(q_bhtd, k_bhtd, v_bhtd)

    out_bthd = jnp.transpose(out_bhtd, (0, 2, 1, 3))
    return out_bthd[:, :t, :, :].astype(orig_dtype)


def _validate_deltanet_inputs(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    doc_ids: jax.Array | None,
) -> tuple[int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D (B, T, H, D) tensors for q, k, v; got {q.shape}, {k.shape}, {v.shape}"
        )
    b, t, h, d_k = q.shape
    d_v = v.shape[-1]
    if k.shape != (b, t, h, d_k):
        raise ValueError(f"Expected k shape {(b, t, h, d_k)}, got {k.shape}")
    if v.shape[:3] != (b, t, h):
        raise ValueError(f"Expected v leading shape {(b, t, h)}, got {v.shape}")
    if alpha.shape != (b, t, h):
        raise ValueError(f"Expected alpha shape {(b, t, h)}, got {alpha.shape}")
    if beta.shape != (b, t, h):
        raise ValueError(f"Expected beta shape {(b, t, h)}, got {beta.shape}")
    if doc_ids is not None and doc_ids.shape != (b, t):
        raise ValueError(f"Expected doc_ids shape {(b, t)}, got {doc_ids.shape}")
    return b, t, h, d_k, d_v


def _invert_unit_lower_mxu(lower: jax.Array) -> jax.Array:
    """Exact log-depth MXU block inversion of ``(I + L)`` for strictly lower-triangular ``L``.

    Uses recursive 2x2 block inversion: for ``M = [[M_00, 0], [L_10, M_11]]``,
    ``M^{-1} = [[M_00^{-1}, 0], [-M_11^{-1} @ L_10 @ M_00^{-1}, M_11^{-1}]]`` in
    ``ceil(log2(C))`` pure-MXU matmul stages. Avoids both sequential VPU ``triangular_solve``
    and high-power Neumann cancellation when keys are collinear with ``alpha, beta -> 1``.
    """
    c = lower.shape[-1]
    if c <= 1:
        return jnp.broadcast_to(jnp.eye(c, dtype=lower.dtype), lower.shape)

    pad = 1 << (c - 1).bit_length()
    lead = lower.shape[:-2]
    if pad > c:
        pad_width = [(0, 0)] * len(lead) + [(0, pad - c), (0, pad - c)]
        l_pad = jnp.pad(lower, pad_width)
    else:
        l_pad = lower

    inv = jnp.broadcast_to(jnp.eye(pad, dtype=lower.dtype), (*lead, pad, pad))
    bs = 1
    while bs < pad:
        nb = pad // (2 * bs)
        idx = jnp.arange(nb)
        l_view = l_pad.reshape(*lead, nb, 2, bs, nb, 2, bs)
        inv_view = inv.reshape(*lead, nb, 2, bs, nb, 2, bs)

        l_10 = l_view[..., idx, 1, :, idx, 0, :]
        inv_00 = inv_view[..., idx, 0, :, idx, 0, :]
        inv_11 = inv_view[..., idx, 1, :, idx, 1, :]
        upd = -jnp.matmul(jnp.matmul(inv_11, l_10), inv_00)

        inv = inv_view.at[..., idx, 1, :, idx, 0, :].set(upd).reshape(*lead, pad, pad)
        bs *= 2

    return inv[..., :c, :c]


def deltanet_chunked_tpu(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    chunk_size: int = 64,
    doc_ids: jax.Array | None = None,
) -> jax.Array:
    """TPU MXU-optimized chunked Gated DeltaNet using log-depth block inversion and ``jax.remat``.

    Replaces VPU ``jax.lax.linalg.triangular_solve`` with exact log-depth MXU block inversion
    of ``(I + L)`` and wraps the inter-chunk scan step in ``jax.checkpoint`` to bound HBM
    activation memory on 16 GB/chip TPU v5e-8.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    b, t, h, d_k, d_v = _validate_deltanet_inputs(q, k, v, alpha, beta, doc_ids)
    orig_dtype = q.dtype
    if t == 0:
        return jnp.zeros((b, 0, h, d_v), dtype=orig_dtype)

    q_f32 = q.astype(jnp.float32)
    k_f32 = k.astype(jnp.float32)
    v_f32 = v.astype(jnp.float32)
    alpha_f32 = alpha.astype(jnp.float32)
    beta_f32 = beta.astype(jnp.float32)

    pad_len = (chunk_size - (t % chunk_size)) % chunk_size
    t_pad = t + pad_len
    num_chunks = t_pad // chunk_size

    reset_raw = _compute_doc_reset(doc_ids, b, t)
    if pad_len > 0:
        q_f32 = jnp.pad(q_f32, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        k_f32 = jnp.pad(k_f32, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        v_f32 = jnp.pad(v_f32, ((0, 0), (0, pad_len), (0, 0), (0, 0)))
        alpha_f32 = jnp.pad(alpha_f32, ((0, 0), (0, pad_len), (0, 0)), constant_values=1.0)
        beta_f32 = jnp.pad(beta_f32, ((0, 0), (0, pad_len), (0, 0)))
        reset = jnp.pad(reset_raw, ((0, 0), (0, pad_len)), constant_values=False)
    else:
        reset = reset_raw

    seg_id = jnp.cumsum(reset.astype(jnp.int32), axis=1)
    log_alpha = jnp.where(reset[..., None], 0.0, jnp.log(jnp.clip(alpha_f32, 1e-6, 1.0)))

    q_c = jnp.transpose(q_f32.reshape(b, num_chunks, chunk_size, h, d_k), (0, 1, 3, 2, 4))
    k_c = jnp.transpose(k_f32.reshape(b, num_chunks, chunk_size, h, d_k), (0, 1, 3, 2, 4))
    v_c = jnp.transpose(v_f32.reshape(b, num_chunks, chunk_size, h, d_v), (0, 1, 3, 2, 4))
    beta_c = jnp.transpose(beta_f32.reshape(b, num_chunks, chunk_size, h), (0, 1, 3, 2))
    log_alpha_c = jnp.transpose(log_alpha.reshape(b, num_chunks, chunk_size, h), (0, 1, 3, 2))
    seg_c = seg_id.reshape(b, num_chunks, chunk_size)

    g = jnp.cumsum(log_alpha_c, axis=-1)

    prev_chunk_seg = jnp.concatenate(
        [jnp.full((b, 1), -1, dtype=jnp.int32), seg_c[:, :-1, -1]],
        axis=1,
    )
    carry_mask = (seg_c == prev_chunk_seg[:, :, None])[:, :, None, :]
    gamma_prev = jnp.where(carry_mask, jnp.exp(jnp.where(carry_mask, g, 0.0)), 0.0)

    idx = jnp.arange(chunk_size)
    tril_mask = idx[:, None] >= idx[None, :]
    strict_tril_mask = idx[:, None] > idx[None, :]
    same_seg = seg_c[:, :, :, None] == seg_c[:, :, None, :]
    causal_same_seg = (tril_mask[None, None, :, :] & same_seg)[:, :, None, :, :]
    strict_causal_same_seg = (strict_tril_mask[None, None, :, :] & same_seg)[:, :, None, :, :]

    g_diff = g[..., :, None] - g[..., None, :]
    decay = jnp.where(causal_same_seg, jnp.exp(jnp.where(causal_same_seg, g_diff, 0.0)), 0.0)

    k_c_in = k_c.astype(orig_dtype)
    q_c_in = q_c.astype(orig_dtype)
    kk = jnp.einsum("bnhik,bnhjk->bnhij", k_c_in, k_c_in, preferred_element_type=jnp.float32)
    lower = jnp.where(strict_causal_same_seg, beta_c[..., :, None] * decay * kk, 0.0)

    inv_unit_lower = _invert_unit_lower_mxu(lower)
    rhs_w = (beta_c * gamma_prev)[..., None] * k_c
    rhs_u = beta_c[..., None] * v_c
    rhs = jnp.concatenate([rhs_w, rhs_u], axis=-1)
    sol = jnp.matmul(inv_unit_lower, rhs)
    w_chunks = sol[..., :d_k]
    u0_chunks = sol[..., d_k:]

    qk = jnp.einsum("bnhik,bnhjk->bnhij", q_c_in, k_c_in, preferred_element_type=jnp.float32)
    p_chunks = jnp.where(causal_same_seg, decay * qk, 0.0)
    gamma_end = decay[..., -1, :]
    gamma_chunk_total = gamma_prev[..., -1]

    q_scaled = gamma_prev[..., None] * q_c
    k_end = gamma_end[..., None] * k_c

    scan_inputs = (
        jnp.swapaxes(q_scaled, 0, 1),
        jnp.swapaxes(w_chunks, 0, 1),
        jnp.swapaxes(u0_chunks, 0, 1),
        jnp.swapaxes(p_chunks, 0, 1),
        jnp.swapaxes(k_end, 0, 1),
        jnp.swapaxes(gamma_chunk_total, 0, 1),
    )
    init_state = jnp.zeros((b, h, d_k, d_v), dtype=jnp.float32)

    @jax.checkpoint
    def chunk_step(
        state: jax.Array,
        xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        q_sc, w_c, u0_c, p_c, k_e, g_tot = xs
        u_c = u0_c - jnp.einsum("bhck,bhkv->bhcv", w_c, state)
        o_c = jnp.einsum("bhck,bhkv->bhcv", q_sc, state) + jnp.einsum("bhij,bhjv->bhiv", p_c, u_c)
        next_state = g_tot[..., None, None] * state + jnp.einsum("bhck,bhcv->bhkv", k_e, u_c)
        return next_state, o_c

    _, o_chunks = jax.lax.scan(chunk_step, init_state, scan_inputs)
    out = jnp.transpose(o_chunks, (1, 0, 3, 2, 4)).reshape(b, t_pad, h, d_v)
    return out[:, :t, :, :].astype(orig_dtype)


def deltanet_chunked_dispatch(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    chunk_size: int = 64,
    doc_ids: jax.Array | None = None,
    backend: KernelBackend = "auto",
) -> jax.Array:
    """Dispatch chunked Gated DeltaNet to the TPU MXU kernel or M1 portable reference."""
    if backend not in _VALID_BACKENDS:
        raise ValueError(
            f"kernel_backend must be one of {sorted(_VALID_BACKENDS)}, got {backend!r}"
        )
    use_tpu_kernel = backend == "pallas" or (
        backend == "auto" and jax.default_backend() in ("tpu", "gpu")
    )
    if use_tpu_kernel:
        return deltanet_chunked_tpu(q, k, v, alpha, beta, chunk_size=chunk_size, doc_ids=doc_ids)

    from lumen.model.deltanet import gated_deltanet_chunked

    return gated_deltanet_chunked(q, k, v, alpha, beta, chunk_size=chunk_size, doc_ids=doc_ids)
