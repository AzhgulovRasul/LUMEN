"""Gated DeltaNet linear sequence mixer: recurrent reference and chunked WY parallel scan."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from flax import nnx

from lumen.config import KernelBackend, LumenConfig
from lumen.model.kernels import deltanet_chunked_dispatch
from lumen.model.norm import RMSNorm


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


def _compute_doc_reset(doc_ids: jax.Array | None, b: int, t: int) -> jax.Array:
    if doc_ids is None:
        return jnp.zeros((b, t), dtype=jnp.bool_)
    if t == 0:
        return jnp.zeros((b, 0), dtype=jnp.bool_)
    return jnp.concatenate(
        [jnp.zeros((b, 1), dtype=jnp.bool_), doc_ids[:, 1:] != doc_ids[:, :-1]],
        axis=1,
    )


def _l2_normalize(x: jax.Array, eps: float = 1e-6) -> jax.Array:
    orig_dtype = x.dtype
    x_f32 = x.astype(jnp.float32)
    inv_norm = jax.lax.rsqrt(jnp.sum(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_norm).astype(orig_dtype)


def gated_deltanet_recurrent(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    doc_ids: jax.Array | None = None,
) -> jax.Array:
    """Reference recurrent Gated DeltaNet scan.

    Implements the exact recurrence (column-vector convention):
        ``S_t = alpha_t * S_{t-1} @ (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T``
        ``o_t = S_t @ q_t``
    storing ``M_t = S_t^T`` of shape ``(B, H, D_k, D_v)`` so that
    ``M_t = alpha_t * (M_{t-1} - beta_t * k_t (k_t^T M_{t-1})) + beta_t * k_t v_t^T``
    and ``o_t = q_t^T M_t``. Resets ``M_{t-1} = 0`` at ``doc_ids`` transitions.
    """
    b, t, h, d_k, d_v = _validate_deltanet_inputs(q, k, v, alpha, beta, doc_ids)
    orig_dtype = q.dtype
    if t == 0:
        return jnp.zeros((b, 0, h, d_v), dtype=orig_dtype)

    q_t = jnp.swapaxes(q.astype(jnp.float32), 0, 1)
    k_t = jnp.swapaxes(k.astype(jnp.float32), 0, 1)
    v_t = jnp.swapaxes(v.astype(jnp.float32), 0, 1)
    a_t = jnp.swapaxes(alpha.astype(jnp.float32), 0, 1)
    b_t = jnp.swapaxes(beta.astype(jnp.float32), 0, 1)
    reset_t = jnp.swapaxes(_compute_doc_reset(doc_ids, b, t), 0, 1)

    init_state = jnp.zeros((b, h, d_k, d_v), dtype=jnp.float32)

    def step(
        state: jax.Array,
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        qt, kt, vt, at, bt, rst = inputs
        state = jnp.where(rst[:, None, None, None], 0.0, state)
        alpha_s = at[:, :, None, None]
        beta_s = bt[:, :, None, None]
        k_dot_m = jnp.einsum("bhk,bhkv->bhv", kt, state)
        state = alpha_s * (
            state - beta_s * jnp.einsum("bhk,bhv->bhkv", kt, k_dot_m)
        ) + beta_s * jnp.einsum("bhk,bhv->bhkv", kt, vt)
        ot = jnp.einsum("bhk,bhkv->bhv", qt, state)
        return state, ot

    _, out_t = jax.lax.scan(step, init_state, (q_t, k_t, v_t, a_t, b_t, reset_t))
    return jnp.swapaxes(out_t, 0, 1).astype(orig_dtype)


def gated_deltanet_chunked(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    alpha: jax.Array,
    beta: jax.Array,
    chunk_size: int = 64,
    doc_ids: jax.Array | None = None,
) -> jax.Array:
    """Parallel WY-chunked Gated DeltaNet matching :func:`gated_deltanet_recurrent`.

    Computes intra-chunk block-triangular WY factors in parallel across all chunks in float32,
    then carries the recurrent state across chunks via ``jax.lax.scan``. Safely resets state
    on arbitrary chunk-edge and mid-chunk ``doc_ids`` boundaries without ``log(0.0)`` NaNs.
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

    # Monotonic segment IDs ensure strict isolation even if doc_ids values repeat.
    seg_id = jnp.cumsum(reset.astype(jnp.int32), axis=1)

    # NaN-safe log decay: clip alpha away from 0 and zero out reset boundaries before cumsum.
    log_alpha = jnp.where(reset[..., None], 0.0, jnp.log(jnp.clip(alpha_f32, 1e-6, 1.0)))

    # Reshape to (B, N, H, C, ...) for batched intra-chunk matmuls and triangular solves.
    q_c = jnp.transpose(q_f32.reshape(b, num_chunks, chunk_size, h, d_k), (0, 1, 3, 2, 4))
    k_c = jnp.transpose(k_f32.reshape(b, num_chunks, chunk_size, h, d_k), (0, 1, 3, 2, 4))
    v_c = jnp.transpose(v_f32.reshape(b, num_chunks, chunk_size, h, d_v), (0, 1, 3, 2, 4))
    beta_c = jnp.transpose(beta_f32.reshape(b, num_chunks, chunk_size, h), (0, 1, 3, 2))
    log_alpha_c = jnp.transpose(log_alpha.reshape(b, num_chunks, chunk_size, h), (0, 1, 3, 2))
    seg_c = seg_id.reshape(b, num_chunks, chunk_size)

    # Chunk-local cumulative log-decay g[i] = sum_{r=0..i} log_alpha[r] <= 0.
    g = jnp.cumsum(log_alpha_c, axis=-1)

    # Carried state M_prev belongs to the previous chunk's last segment (chunk 0 uses -1).
    prev_chunk_seg = jnp.concatenate(
        [jnp.full((b, 1), -1, dtype=jnp.int32), seg_c[:, :-1, -1]],
        axis=1,
    )
    carry_mask = (seg_c == prev_chunk_seg[:, :, None])[:, :, None, :]  # (B, N, 1, C)
    gamma_prev = jnp.where(carry_mask, jnp.exp(jnp.where(carry_mask, g, 0.0)), 0.0)

    # Intra-chunk causal & same-segment transition decay Gamma_{i, j} = exp(g_i - g_j).
    idx = jnp.arange(chunk_size)
    tril_mask = idx[:, None] >= idx[None, :]
    strict_tril_mask = idx[:, None] > idx[None, :]
    same_seg = seg_c[:, :, :, None] == seg_c[:, :, None, :]  # (B, N, C, C)
    causal_same_seg = (tril_mask[None, None, :, :] & same_seg)[:, :, None, :, :]
    strict_causal_same_seg = (strict_tril_mask[None, None, :, :] & same_seg)[:, :, None, :, :]

    g_diff = g[..., :, None] - g[..., None, :]
    decay = jnp.where(causal_same_seg, jnp.exp(jnp.where(causal_same_seg, g_diff, 0.0)), 0.0)

    # WY block-triangular system: (I + L) [W, U0] = [diag(beta * gamma_prev) K, diag(beta) V].
    kk = jnp.einsum("bnhik,bnhjk->bnhij", k_c, k_c)
    lower = jnp.where(strict_causal_same_seg, beta_c[..., :, None] * decay * kk, 0.0)
    unit_lower = jnp.eye(chunk_size, dtype=jnp.float32) + lower

    rhs_w = (beta_c * gamma_prev)[..., None] * k_c
    rhs_u = beta_c[..., None] * v_c
    rhs = jnp.concatenate([rhs_w, rhs_u], axis=-1)
    sol = jax.lax.linalg.triangular_solve(
        unit_lower,
        rhs,
        left_side=True,
        lower=True,
        unit_diagonal=True,
    )
    w_chunks = sol[..., :d_k]
    u0_chunks = sol[..., d_k:]

    # Intra-chunk output kernel P_{i, j} = Gamma_{i, j} (q_i^T k_j) and end-of-chunk decays.
    qk = jnp.einsum("bnhik,bnhjk->bnhij", q_c, k_c)
    p_chunks = jnp.where(causal_same_seg, decay * qk, 0.0)
    gamma_end = decay[..., -1, :]  # (B, N, H, C)
    gamma_chunk_total = gamma_prev[..., -1]  # (B, N, H)

    q_scaled = gamma_prev[..., None] * q_c
    k_end = gamma_end[..., None] * k_c

    # Scan across chunks: axis 0 is chunk index N.
    scan_inputs = (
        jnp.swapaxes(q_scaled, 0, 1),
        jnp.swapaxes(w_chunks, 0, 1),
        jnp.swapaxes(u0_chunks, 0, 1),
        jnp.swapaxes(p_chunks, 0, 1),
        jnp.swapaxes(k_end, 0, 1),
        jnp.swapaxes(gamma_chunk_total, 0, 1),
    )
    init_state = jnp.zeros((b, h, d_k, d_v), dtype=jnp.float32)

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
    # o_chunks: (N, B, H, C, D_v) -> (B, N, C, H, D_v) -> (B, T_pad, H, D_v)
    out = jnp.transpose(o_chunks, (1, 0, 3, 2, 4)).reshape(b, t_pad, h, d_v)
    return out[:, :t, :, :].astype(orig_dtype)


class _CausalDepthwiseConv1D(nnx.Module):
    """Bias-free causal depthwise 1D convolution zeroed across ``doc_ids`` boundaries."""

    def __init__(self, dim: int, kernel_size: int, *, rngs: nnx.Rngs) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if kernel_size <= 0:
            raise ValueError(f"kernel_size must be positive, got {kernel_size}")
        self.dim = dim
        self.kernel_size = kernel_size
        init = jax.nn.initializers.normal(stddev=1.0 / math.sqrt(kernel_size))
        self.kernel = nnx.Param(init(rngs.params(), (kernel_size, 1, dim), jnp.float32))

    def __call__(self, x: jax.Array, seg_id: jax.Array | None = None) -> jax.Array:
        orig_dtype = x.dtype
        _, t, _ = x.shape
        k = self.kernel_size
        x_f32 = x.astype(jnp.float32)
        w = self.kernel[...].astype(jnp.float32)

        x_pad = jnp.pad(x_f32, ((0, 0), (k - 1, 0), (0, 0)))
        seg_pad = (
            jnp.pad(seg_id, ((0, 0), (k - 1, 0)), constant_values=-1)
            if seg_id is not None
            else None
        )

        acc = jnp.zeros_like(x_f32)
        for offset in range(k):
            start = k - 1 - offset
            x_shift = x_pad[:, start : start + t, :]
            if seg_id is not None and seg_pad is not None:
                seg_shift = seg_pad[:, start : start + t]
                x_shift = jnp.where((seg_shift == seg_id)[..., None], x_shift, 0.0)
            acc = acc + x_shift * w[offset, 0, :][None, None, :]

        return acc.astype(orig_dtype)


class GatedDeltaNet(nnx.Module):
    """Gated DeltaNet linear sequence mixer with causal depthwise Conv1D and L2 Q/K norm."""

    def __init__(self, cfg: LumenConfig, *, rngs: nnx.Rngs) -> None:
        self.d_model = cfg.d_model
        self.num_heads = cfg.deltanet.num_heads
        self.head_dim = self.d_model // self.num_heads
        self.chunk_size = cfg.deltanet.chunk_size
        self.conv_kernel_size = cfg.deltanet.conv_kernel_size
        self.kernel_backend: KernelBackend = cfg.deltanet.kernel_backend

        self.q_proj = nnx.Linear(self.d_model, self.d_model, use_bias=False, rngs=rngs)
        self.k_proj = nnx.Linear(self.d_model, self.d_model, use_bias=False, rngs=rngs)
        self.v_proj = nnx.Linear(self.d_model, self.d_model, use_bias=False, rngs=rngs)
        self.g_proj = nnx.Linear(self.d_model, self.d_model, use_bias=False, rngs=rngs)
        self.o_proj = nnx.Linear(self.d_model, self.d_model, use_bias=False, rngs=rngs)

        self.a_proj = nnx.Linear(self.d_model, self.num_heads, use_bias=False, rngs=rngs)
        self.b_proj = nnx.Linear(self.d_model, self.num_heads, use_bias=False, rngs=rngs)

        self.q_conv = _CausalDepthwiseConv1D(self.d_model, self.conv_kernel_size, rngs=rngs)
        self.k_conv = _CausalDepthwiseConv1D(self.d_model, self.conv_kernel_size, rngs=rngs)
        self.v_conv = _CausalDepthwiseConv1D(self.d_model, self.conv_kernel_size, rngs=rngs)

        self.out_norm = RMSNorm(self.d_model, eps=cfg.rms_norm_eps, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        doc_ids: jax.Array | None = None,
    ) -> jax.Array:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"Expected x of shape (B, T, {self.d_model}), got {x.shape}")
        b, t, _ = x.shape
        if doc_ids is not None and doc_ids.shape != (b, t):
            raise ValueError(f"Expected doc_ids of shape ({b}, {t}), got {doc_ids.shape}")

        orig_dtype = x.dtype
        seg_id = (
            jnp.cumsum(_compute_doc_reset(doc_ids, b, t).astype(jnp.int32), axis=1)
            if doc_ids is not None
            else None
        )

        q = jax.nn.silu(
            self.q_conv(self.q_proj(x).astype(orig_dtype), seg_id=seg_id).astype(jnp.float32)
        ).astype(orig_dtype)
        k = jax.nn.silu(
            self.k_conv(self.k_proj(x).astype(orig_dtype), seg_id=seg_id).astype(jnp.float32)
        ).astype(orig_dtype)
        v = jax.nn.silu(
            self.v_conv(self.v_proj(x).astype(orig_dtype), seg_id=seg_id).astype(jnp.float32)
        ).astype(orig_dtype)

        q = _l2_normalize(q.reshape(b, t, self.num_heads, self.head_dim)).astype(orig_dtype)
        k = _l2_normalize(k.reshape(b, t, self.num_heads, self.head_dim)).astype(orig_dtype)
        v = v.reshape(b, t, self.num_heads, self.head_dim).astype(orig_dtype)

        alpha = jax.nn.sigmoid(self.a_proj(x).astype(jnp.float32))
        beta = jax.nn.sigmoid(self.b_proj(x).astype(jnp.float32))

        out = deltanet_chunked_dispatch(
            q,
            k,
            v,
            alpha,
            beta,
            chunk_size=self.chunk_size,
            doc_ids=doc_ids,
            backend=self.kernel_backend,
        )
        out = self.out_norm(out.reshape(b, t, self.d_model))
        gate = jax.nn.silu(self.g_proj(x).astype(jnp.float32))
        out = (out.astype(jnp.float32) * gate).astype(orig_dtype)
        return self.o_proj(out).astype(orig_dtype)
