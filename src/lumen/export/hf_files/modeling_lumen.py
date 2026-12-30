"""Standalone PyTorch implementation of LUMEN for HuggingFace ``trust_remote_code=True``.

This module intentionally has zero imports from the ``lumen`` package so exported
checkpoints load cleanly from any directory via
``AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_lumen import LumenHFConfig


def _compute_doc_reset(doc_ids: torch.Tensor | None, b: int, t: int, device: torch.device) -> torch.Tensor:
    if doc_ids is None:
        return torch.zeros((b, t), device=device, dtype=torch.bool)
    if t == 0:
        return torch.zeros((b, 0), device=device, dtype=torch.bool)
    first = torch.zeros((b, 1), device=doc_ids.device, dtype=torch.bool)
    return torch.cat([first, doc_ids[:, 1:] != doc_ids[:, :-1]], dim=1)


def _l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    inv_norm = torch.rsqrt(torch.sum(x_f32 * x_f32, dim=-1, keepdim=True) + eps)
    return (x_f32 * inv_norm).to(orig_dtype)


class LumenRMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computing variance in float32."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"LumenRMSNorm dim must be positive, got {dim}")
        self.dim = dim
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.to(torch.float32)
        variance = torch.mean(x_f32 * x_f32, dim=-1, keepdim=True)
        normed = x_f32 * torch.rsqrt(variance + self.eps)
        scale = self.scale.to(torch.float32)
        return (normed * scale).to(orig_dtype)


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    x_even = x_f32[..., 0::2]
    x_odd = x_f32[..., 1::2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    out = torch.stack([rot_even, rot_odd], dim=-1).reshape(x.shape)
    return out.to(orig_dtype)


def apply_mrope_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D/2D Multimodal Rotary Position Embeddings matching ``lumen.model.rope.apply_mrope``.

    Args:
        q: Query tensor of shape ``(B, T, H_q, D)`` with ``D % 4 == 0``.
        k: Key tensor of shape ``(B, T, H_kv, D)`` with ``D == q.shape[-1]``.
        pos_ids: Position IDs of shape ``(B, T, 2)``. First half of ``D`` is rotated by
            ``pos_ids[..., 0]`` and second half by ``pos_ids[..., 1]``.
        theta: Rotary base frequency.
    """
    head_dim = q.shape[-1]
    if head_dim % 4 != 0:
        raise ValueError(f"MRoPE requires head_dim divisible by 4, got {head_dim}")
    if k.shape[-1] != head_dim:
        raise ValueError(f"q and k head_dim must match, got {head_dim} vs {k.shape[-1]}")
    if pos_ids.ndim != 3 or pos_ids.shape[-1] != 2:
        raise ValueError(f"pos_ids must have shape (B, T, 2), got {tuple(pos_ids.shape)}")

    half_dim = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half_dim, 2, device=q.device, dtype=torch.float32) / half_dim)
    )

    pos_0 = pos_ids[..., 0].to(torch.float32)
    pos_1 = pos_ids[..., 1].to(torch.float32)
    angles_0 = pos_0.unsqueeze(-1) * inv_freq
    angles_1 = pos_1.unsqueeze(-1) * inv_freq
    angles = torch.cat([angles_0, angles_1], dim=-1)  # (B, T, half_dim)

    cos = torch.cos(angles).unsqueeze(2)
    sin = torch.sin(angles).unsqueeze(2)
    return _rotate_pairs(q, cos, sin), _rotate_pairs(k, cos, sin)


@dataclass
class LumenCache:
    """Hybrid inference cache for LUMEN (GQA KV cache + Gated DeltaNet recurrent & conv states)."""

    gqa_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    deltanet_state: dict[
        int,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = field(default_factory=dict)
    seen_tokens: int = 0

    def get_gqa(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        return self.gqa_kv.get(layer_idx)

    def update_gqa(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        self.gqa_kv[layer_idx] = (k, v)

    def get_deltanet(
        self,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        return self.deltanet_state.get(layer_idx)

    def update_deltanet(
        self,
        layer_idx: int,
        recurrent_state: torch.Tensor,
        q_conv_state: torch.Tensor,
        k_conv_state: torch.Tensor,
        v_conv_state: torch.Tensor,
    ) -> None:
        self.deltanet_state[layer_idx] = (
            recurrent_state,
            q_conv_state,
            k_conv_state,
            v_conv_state,
        )

    def advance(self, num_tokens: int) -> None:
        self.seen_tokens += num_tokens

    def get_seq_length(self) -> int:
        return self.seen_tokens


class LumenNativeVisionStem(nn.Module):
    """2-layer Conv2D stem (stride 16x16) + 2x2 pixel-shuffle merger + RMSNorm."""

    def __init__(self, config: LumenHFConfig) -> None:
        super().__init__()
        if config.vision_patch_size != 16:
            raise ValueError(
                f"LumenNativeVisionStem requires vision_patch_size == 16, "
                f"got {config.vision_patch_size}"
            )
        d = config.hidden_size
        if d % 4 != 0:
            raise ValueError(f"hidden_size must be divisible by 4 for LumenNativeVisionStem, got {d}")
        d_mid = d // 4
        self.d_model = d
        self.patch_size = config.vision_patch_size
        self.merge_size = config.vision_merge_size

        self.conv1 = nn.Conv2d(
            in_channels=config.vision_in_channels,
            out_channels=d_mid,
            kernel_size=4,
            stride=4,
            padding=0,
            bias=False,
        )
        self.conv2 = nn.Conv2d(
            in_channels=d_mid,
            out_channels=d,
            kernel_size=4,
            stride=4,
            padding=0,
            bias=False,
        )
        merge_sq = self.merge_size * self.merge_size
        self.merger = nn.Linear(merge_sq * d, d, bias=False)
        self.norm = LumenRMSNorm(d, eps=config.rms_norm_eps)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode a single image ``(H, W, C) -> (gh * gw, d_model)``."""
        if pixels.ndim != 3:
            raise ValueError(
                f"LumenNativeVisionStem expects (H, W, C) pixels, got {tuple(pixels.shape)}"
            )
        return self.encode_batch(pixels.unsqueeze(0)).squeeze(0)

    def encode_batch(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode a batch of images ``(N, H, W, C) -> (N, gh * gw, d_model)``."""
        if pixels.ndim != 4:
            raise ValueError(
                f"LumenNativeVisionStem.encode_batch expects (N, H, W, C) pixels, "
                f"got {tuple(pixels.shape)}"
            )
        stride = self.patch_size * self.merge_size
        n, h, w, _ = pixels.shape
        if h % stride != 0 or w % stride != 0:
            raise ValueError(
                f"Pixel height/width ({h}, {w}) must be divisible by patch_size*merge_size={stride}"
            )

        x = pixels.to(self.conv1.weight.dtype).permute(0, 3, 1, 2).contiguous()
        c1 = self.conv1(x)
        x = F.gelu(c1.to(torch.float32), approximate="tanh").to(c1.dtype)
        x = self.conv2(x)
        x = x.permute(0, 2, 3, 1).contiguous()  # (N, H // 16, W // 16, d_model)

        _, hp, wp, d = x.shape
        m = self.merge_size
        gh = hp // m
        gw = wp // m
        x = x.reshape(n, gh, m, gw, m, d)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.reshape(n, gh * gw, m * m * d)
        x = self.merger(x)
        return self.norm(x)


class LumenGQAAttention(nn.Module):
    """Grouped-Query Attention with per-head QK-Norm, MRoPE, and causal + doc_ids masking."""

    def __init__(self, config: LumenHFConfig) -> None:
        super().__init__()
        self.d_model = config.hidden_size
        self.num_heads = config.attention_num_heads
        self.num_kv_heads = config.attention_num_kv_heads
        self.head_dim = self.d_model // self.num_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rope_theta = config.rope_theta
        kv_dim = self.num_kv_heads * self.head_dim

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, kv_dim, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.q_norm = LumenRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = LumenRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"Expected x of shape (B, T, {self.d_model}), got {tuple(x.shape)}")
        b, t_q, _ = x.shape
        if doc_ids is not None and doc_ids.shape != (b, t_q):
            raise ValueError(f"Expected doc_ids of shape ({b}, {t_q}), got {tuple(doc_ids.shape)}")

        orig_dtype = x.dtype
        q = self.q_proj(x).reshape(b, t_q, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(b, t_q, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(b, t_q, self.num_kv_heads, self.head_dim)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = apply_mrope_torch(q, k, pos_ids, theta=self.rope_theta)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=1)
            v = torch.cat([past_kv[1], v], dim=1)

        present_kv = (k, v) if use_cache else None

        if self.num_heads != self.num_kv_heads:
            k_exp = k.repeat_interleave(self.num_kv_groups, dim=2)
            v_exp = v.repeat_interleave(self.num_kv_groups, dim=2)
        else:
            k_exp = k
            v_exp = v

        t_k = k_exp.shape[1]
        past_len = t_k - t_q
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = (
            torch.einsum("bthd,bshd->bhts", q.to(torch.float32), k_exp.to(torch.float32)) * scale
        )

        q_idx = torch.arange(past_len, t_k, device=x.device)
        k_idx = torch.arange(t_k, device=x.device)
        mask = (q_idx[:, None] >= k_idx[None, :])[None, None, :, :]

        if doc_ids is not None and past_len == 0:
            seg_id = torch.cumsum(_compute_doc_reset(doc_ids, b, t_q, x.device).to(torch.int32), dim=1)
            doc_mask = seg_id[:, :, None] == seg_id[:, None, :]
            mask = mask & doc_mask[:, None, :, :]

        if attention_mask is not None:
            if attention_mask.ndim == 2 and attention_mask.shape == (b, t_k):
                mask = mask & attention_mask[:, None, None, :].to(torch.bool)
            else:
                raise ValueError(
                    f"Expected 2D attention_mask of shape ({b}, {t_k}), "
                    f"got {tuple(attention_mask.shape)}"
                )

        has_valid = mask.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~mask, float("-inf"))
        attn_weights = torch.where(
            has_valid,
            torch.softmax(scores.masked_fill(~has_valid, 0.0), dim=-1),
            torch.zeros_like(scores),
        )
        out = torch.einsum("bhts,bshd->bthd", attn_weights, v_exp.to(torch.float32))
        out = out.reshape(b, t_q, self.d_model).to(orig_dtype)
        return self.o_proj(out).to(orig_dtype), present_kv


class LumenCausalDepthwiseConv1D(nn.Module):
    """Bias-free causal depthwise 1D convolution zeroed across ``doc_ids`` boundaries."""

    def __init__(self, dim: int, kernel_size: int) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if kernel_size <= 0:
            raise ValueError(f"kernel_size must be positive, got {kernel_size}")
        self.dim = dim
        self.kernel_size = kernel_size
        self.kernel = nn.Parameter(torch.empty(kernel_size, 1, dim, dtype=torch.float32))
        nn.init.normal_(self.kernel, mean=0.0, std=1.0 / math.sqrt(kernel_size))

    def forward(
        self,
        x: torch.Tensor,
        seg_id: torch.Tensor | None = None,
        conv_state: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        orig_dtype = x.dtype
        b, t, d = x.shape
        k = self.kernel_size
        x_f32 = x.to(torch.float32)
        w = self.kernel.to(torch.float32)

        if k > 1:
            if conv_state is not None:
                prefix = conv_state.to(torch.float32)
            else:
                prefix = torch.zeros((b, k - 1, d), device=x.device, dtype=torch.float32)
            x_pad = torch.cat([prefix, x_f32], dim=1)
            next_conv_state: torch.Tensor | None = (
                x_pad[:, -(k - 1) :, :].to(orig_dtype) if use_cache else None
            )
        else:
            x_pad = x_f32
            next_conv_state = (
                torch.zeros((b, 0, d), device=x.device, dtype=orig_dtype) if use_cache else None
            )

        seg_pad = F.pad(seg_id, (k - 1, 0), value=-1) if seg_id is not None else None

        acc = torch.zeros_like(x_f32)
        for offset in range(k):
            start = k - 1 - offset
            x_shift = x_pad[:, start : start + t, :]
            if seg_id is not None and seg_pad is not None:
                seg_shift = seg_pad[:, start : start + t]
                x_shift = torch.where((seg_shift == seg_id).unsqueeze(-1), x_shift, 0.0)
            acc = acc + x_shift * w[offset, 0, :].view(1, 1, d)

        return acc.to(orig_dtype), next_conv_state


class LumenGatedDeltaNet(nn.Module):
    """Gated DeltaNet linear sequence mixer matching JAX ``gated_deltanet_recurrent``."""

    def __init__(self, config: LumenHFConfig) -> None:
        super().__init__()
        self.d_model = config.hidden_size
        self.num_heads = config.deltanet_num_heads
        self.head_dim = self.d_model // self.num_heads
        self.conv_kernel_size = config.deltanet_conv_kernel_size

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.g_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.a_proj = nn.Linear(self.d_model, self.num_heads, bias=False)
        self.b_proj = nn.Linear(self.d_model, self.num_heads, bias=False)

        self.q_conv = LumenCausalDepthwiseConv1D(self.d_model, self.conv_kernel_size)
        self.k_conv = LumenCausalDepthwiseConv1D(self.d_model, self.conv_kernel_size)
        self.v_conv = LumenCausalDepthwiseConv1D(self.d_model, self.conv_kernel_size)

        self.out_norm = LumenRMSNorm(self.d_model, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        past_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"Expected x of shape (B, T, {self.d_model}), got {tuple(x.shape)}")
        b, t, _ = x.shape
        if doc_ids is not None and doc_ids.shape != (b, t):
            raise ValueError(f"Expected doc_ids of shape ({b}, {t}), got {tuple(doc_ids.shape)}")

        orig_dtype = x.dtype
        reset = _compute_doc_reset(doc_ids, b, t, x.device)
        seg_id = torch.cumsum(reset.to(torch.int32), dim=1) if doc_ids is not None else None
        valid_mask: torch.Tensor | None = None
        if attention_mask is not None:
            if attention_mask.ndim != 2 or attention_mask.shape[0] != b or attention_mask.shape[1] < t:
                raise ValueError(
                    f"Expected 2D attention_mask with batch {b} and length >= {t}, "
                    f"got {tuple(attention_mask.shape)}"
                )
            valid_mask = attention_mask[:, -t:].to(torch.bool)

        past_m = past_state[0] if past_state is not None else None
        past_q_conv = past_state[1] if past_state is not None else None
        past_k_conv = past_state[2] if past_state is not None else None
        past_v_conv = past_state[3] if past_state is not None else None

        q_in = self.q_proj(x).to(orig_dtype)
        k_in = self.k_proj(x).to(orig_dtype)
        v_in = self.v_proj(x).to(orig_dtype)
        if valid_mask is not None:
            mask_f = valid_mask.unsqueeze(-1)
            q_in = torch.where(mask_f, q_in, torch.zeros_like(q_in))
            k_in = torch.where(mask_f, k_in, torch.zeros_like(k_in))
            v_in = torch.where(mask_f, v_in, torch.zeros_like(v_in))

        q_conv_out, next_q_conv = self.q_conv(
            q_in,
            seg_id=seg_id,
            conv_state=past_q_conv,
            use_cache=use_cache,
        )
        k_conv_out, next_k_conv = self.k_conv(
            k_in,
            seg_id=seg_id,
            conv_state=past_k_conv,
            use_cache=use_cache,
        )
        v_conv_out, next_v_conv = self.v_conv(
            v_in,
            seg_id=seg_id,
            conv_state=past_v_conv,
            use_cache=use_cache,
        )

        q = F.silu(q_conv_out.to(torch.float32)).to(orig_dtype)
        k = F.silu(k_conv_out.to(torch.float32)).to(orig_dtype)
        v = F.silu(v_conv_out.to(torch.float32)).to(orig_dtype)

        q = _l2_normalize(q.reshape(b, t, self.num_heads, self.head_dim)).to(orig_dtype)
        k = _l2_normalize(k.reshape(b, t, self.num_heads, self.head_dim)).to(orig_dtype)
        v = v.reshape(b, t, self.num_heads, self.head_dim).to(orig_dtype)

        alpha = torch.sigmoid(self.a_proj(x).to(torch.float32))
        beta = torch.sigmoid(self.b_proj(x).to(torch.float32))

        q_f32 = q.to(torch.float32)
        k_f32 = k.to(torch.float32)
        v_f32 = v.to(torch.float32)

        state = (
            past_m.to(torch.float32)
            if past_m is not None
            else torch.zeros(
                (b, self.num_heads, self.head_dim, self.head_dim),
                device=x.device,
                dtype=torch.float32,
            )
        )

        if t == 0:
            out_seq = torch.zeros(
                (b, 0, self.num_heads, self.head_dim), device=x.device, dtype=orig_dtype
            )
        else:
            outs: list[torch.Tensor] = []
            for step_idx in range(t):
                if doc_ids is not None:
                    rst = reset[:, step_idx]
                    state = torch.where(rst[:, None, None, None], 0.0, state)
                qt = q_f32[:, step_idx]
                kt = k_f32[:, step_idx]
                vt = v_f32[:, step_idx]
                at = alpha[:, step_idx, :, None, None]
                bt = beta[:, step_idx, :, None, None]

                k_dot_m = torch.einsum("bhk,bhkv->bhv", kt, state)
                next_state = at * (
                    state - bt * torch.einsum("bhk,bhv->bhkv", kt, k_dot_m)
                ) + bt * torch.einsum("bhk,bhv->bhkv", kt, vt)
                if valid_mask is not None:
                    step_valid = valid_mask[:, step_idx]
                    state = torch.where(step_valid[:, None, None, None], next_state, state)
                else:
                    state = next_state
                ot = torch.einsum("bhk,bhkv->bhv", qt, state)
                outs.append(ot)
            out_seq = torch.stack(outs, dim=1).to(orig_dtype)

        out = self.out_norm(out_seq.reshape(b, t, self.d_model))
        gate = F.silu(self.g_proj(x).to(torch.float32))
        out = (out.to(torch.float32) * gate).to(orig_dtype)
        out = self.o_proj(out).to(orig_dtype)

        present_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if (
            use_cache
            and next_q_conv is not None
            and next_k_conv is not None
            and next_v_conv is not None
        ):
            present_state = (state, next_q_conv, next_k_conv, next_v_conv)
        return out, present_state


class LumenSwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward network."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"LumenSwiGLU d_model must be positive, got {d_model}")
        if d_ff <= 0:
            raise ValueError(f"LumenSwiGLU d_ff must be positive, got {d_ff}")
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.w_gate(x)
        return self.w_down(F.silu(gate.to(torch.float32)).to(gate.dtype) * self.w_up(x))


class LumenModalityAwareMoE(nn.Module):
    """DeepSeek-V3 aux-loss-free modality-aware MoE with persistent ``router_bias`` buffer."""

    router_bias: torch.Tensor

    def __init__(self, config: LumenHFConfig) -> None:
        super().__init__()
        d = config.hidden_size
        num_routed = config.moe_num_routed_experts
        d_ff_exp = config.moe_d_ff_exp

        self.d_model = d
        self.num_routed_experts = num_routed
        self.top_k = config.moe_top_k
        self.d_ff_exp = d_ff_exp
        self.unified_router = bool(getattr(config, "moe_unified_router", False))

        self.router_text = nn.Linear(d, num_routed, bias=False)
        self.router_vision: nn.Linear | None = (
            None if self.unified_router else nn.Linear(d, num_routed, bias=False)
        )

        d_shared_text = config.moe_num_shared_text_experts * d_ff_exp
        d_shared_vision = config.moe_num_shared_vision_experts * d_ff_exp
        self.shared_text: LumenSwiGLU | None = (
            LumenSwiGLU(d, d_shared_text) if d_shared_text > 0 else None
        )
        self.shared_vision: LumenSwiGLU | None = (
            LumenSwiGLU(d, d_shared_vision) if d_shared_vision > 0 else None
        )

        self.w_gate = nn.Parameter(torch.empty(num_routed, d, d_ff_exp, dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty(num_routed, d, d_ff_exp, dtype=torch.float32))
        self.w_down = nn.Parameter(torch.empty(num_routed, d_ff_exp, d, dtype=torch.float32))
        self.register_buffer(
            "router_bias",
            torch.zeros(num_routed, dtype=torch.float32),
            persistent=True,
        )

        nn.init.normal_(self.w_gate, mean=0.0, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.w_up, mean=0.0, std=1.0 / math.sqrt(d))
        nn.init.normal_(self.w_down, mean=0.0, std=1.0 / math.sqrt(d_ff_exp))

    def _apply(self, fn: Any, recurse: bool = True) -> LumenModalityAwareMoE:
        orig_bias = self.router_bias
        super()._apply(fn, recurse=recurse)
        if orig_bias.is_meta:
            self.router_bias = self.router_bias.to(dtype=torch.float32)
        else:
            self.router_bias = orig_bias.to(device=self.router_bias.device, dtype=torch.float32)
        return self

    def forward(self, x: torch.Tensor, is_vision: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        is_vis_mask = is_vision.to(torch.bool).unsqueeze(-1)

        logits = (
            self.router_text(x)
            if self.router_vision is None
            else torch.where(is_vis_mask, self.router_vision(x), self.router_text(x))
        )
        logits_f32 = logits.to(torch.float32)

        scores_raw = torch.sigmoid(logits_f32)
        selection_scores = scores_raw + self.router_bias.to(torch.float32)
        _, top_k_indices = torch.topk(selection_scores, self.top_k, dim=-1)

        top_k_weights = torch.take_along_dim(scores_raw, top_k_indices, dim=-1)
        top_k_weights = top_k_weights / (torch.sum(top_k_weights, dim=-1, keepdim=True) + 1e-8)

        x_flat = x.reshape(-1, self.d_model)
        idx_flat = top_k_indices.reshape(-1, self.top_k)
        w_flat = top_k_weights.reshape(-1, self.top_k)

        one_hot = F.one_hot(idx_flat, self.num_routed_experts).to(torch.float32)
        expert_weights = torch.einsum("nk,nke->ne", w_flat, one_hot)

        w_gate = self.w_gate.to(orig_dtype)
        w_up = self.w_up.to(orig_dtype)
        w_down = self.w_down.to(orig_dtype)

        x_f32 = x_flat.to(torch.float32)
        gate = torch.einsum("nd,edf->nef", x_f32, w_gate.to(torch.float32))
        up = torch.einsum("nd,edf->nef", x_f32, w_up.to(torch.float32))
        expert_hidden = (F.silu(gate) * up).to(orig_dtype)
        expert_out = torch.einsum(
            "nef,efd->ned", expert_hidden.to(torch.float32), w_down.to(torch.float32)
        )
        routed_out = (
            torch.einsum("ne,ned->nd", expert_weights, expert_out)
            .to(orig_dtype)
            .reshape(orig_shape)
        )

        shared_text_out = (
            self.shared_text(x) if self.shared_text is not None else torch.zeros_like(x)
        )
        if self.shared_vision is not None:
            shared_out = torch.where(is_vis_mask, self.shared_vision(x), shared_text_out)
        else:
            shared_out = shared_text_out
        return routed_out + shared_out


class LumenMTPHead(nn.Module):
    """Single-step lookahead head predicting token ``t+2`` from hidden ``t`` and embed ``t+1``."""

    def __init__(self, config: LumenHFConfig) -> None:
        super().__init__()
        d = config.hidden_size
        self.d_model = d
        self.hidden_norm = LumenRMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = LumenRMSNorm(d, eps=config.rms_norm_eps)
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.attn_norm = LumenRMSNorm(d, eps=config.rms_norm_eps)
        self.attn = LumenGQAAttention(config)
        self.ffn_norm = LumenRMSNorm(d, eps=config.rms_norm_eps)
        self.ffn = LumenSwiGLU(d, config.moe_d_ff_dense)

    def forward(
        self,
        hidden: torch.Tensor,
        next_token_embeds: torch.Tensor,
        pos_ids: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != self.d_model:
            raise ValueError(
                f"Expected hidden of shape (B, T, {self.d_model}), got {tuple(hidden.shape)}"
            )
        if next_token_embeds.shape != hidden.shape:
            raise ValueError(
                f"Expected next_token_embeds of shape {tuple(hidden.shape)}, "
                f"got {tuple(next_token_embeds.shape)}"
            )

        h = torch.cat([self.hidden_norm(hidden), self.embed_norm(next_token_embeds)], dim=-1)
        h = self.proj(h)
        attn_out, _ = self.attn(self.attn_norm(h), pos_ids, doc_ids=doc_ids)
        h = h + attn_out
        h = h + self.ffn(self.ffn_norm(h))
        return h


class LumenBlock(nn.Module):
    """Single Pre-Norm LUMEN transformer block (DeltaNet/GQA mixer + Dense/MoE FFN)."""

    def __init__(self, config: LumenHFConfig, layer_idx: int) -> None:
        super().__init__()
        if layer_idx < 0 or layer_idx >= config.num_hidden_layers:
            raise ValueError(
                f"layer_idx ({layer_idx}) out of range [0, {config.num_hidden_layers})"
            )
        self.layer_idx = layer_idx

        if config.arch_mode == "hybrid_moe":
            is_gqa = (
                layer_idx > 0
                and (layer_idx % config.gqa_interval == config.gqa_interval - 1)
            )
        else:
            is_gqa = True
        self.is_gqa = is_gqa
        self.mixer: LumenGQAAttention | LumenGatedDeltaNet = (
            LumenGQAAttention(config) if is_gqa else LumenGatedDeltaNet(config)
        )

        self.is_moe = layer_idx > 0 and config.arch_mode != "dense"
        self.ffn: LumenModalityAwareMoE | LumenSwiGLU = (
            LumenModalityAwareMoE(config)
            if self.is_moe
            else LumenSwiGLU(config.hidden_size, config.moe_d_ff_dense)
        )

        self.mixer_norm = LumenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_norm = LumenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        is_vision: torch.Tensor,
        doc_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        cache: LumenCache | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        normed = self.mixer_norm(x)
        if isinstance(self.mixer, LumenGQAAttention):
            past_kv = cache.get_gqa(self.layer_idx) if cache is not None else None
            mixer_out, present_kv = self.mixer(
                normed,
                pos_ids,
                doc_ids=doc_ids,
                attention_mask=attention_mask,
                past_kv=past_kv,
                use_cache=use_cache,
            )
            if use_cache and cache is not None and present_kv is not None:
                cache.update_gqa(self.layer_idx, present_kv[0], present_kv[1])
        else:
            past_dn = cache.get_deltanet(self.layer_idx) if cache is not None else None
            mixer_out, present_dn = self.mixer(
                normed,
                doc_ids=doc_ids,
                attention_mask=attention_mask,
                past_state=past_dn,
                use_cache=use_cache,
            )
            if use_cache and cache is not None and present_dn is not None:
                cache.update_deltanet(
                    self.layer_idx,
                    present_dn[0],
                    present_dn[1],
                    present_dn[2],
                    present_dn[3],
                )
        x = x + mixer_out

        normed = self.ffn_norm(x)
        if isinstance(self.ffn, LumenModalityAwareMoE):
            x = x + self.ffn(normed, is_vision)
        else:
            x = x + self.ffn(normed)
        return x


@dataclass
class LumenCausalLMOutput(CausalLMOutputWithPast):
    """Causal LM output extending ``CausalLMOutputWithPast`` with optional MTP logits."""

    logits: torch.Tensor | None = None
    cache: Any = None
    mtp_logits: torch.Tensor | None = None

    @property
    def past_key_values(self) -> LumenCache | None:
        return self.cache


class LumenPreTrainedModel(PreTrainedModel):
    """Base HuggingFace PreTrainedModel for LUMEN."""

    config_class = LumenHFConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, LumenRMSNorm):
            nn.init.ones_(module.scale)
        elif isinstance(module, LumenCausalDepthwiseConv1D):
            nn.init.normal_(
                module.kernel,
                mean=0.0,
                std=1.0 / math.sqrt(module.kernel_size),
            )
        elif isinstance(module, LumenModalityAwareMoE):
            nn.init.normal_(module.w_gate, mean=0.0, std=1.0 / math.sqrt(module.d_model))
            nn.init.normal_(module.w_up, mean=0.0, std=1.0 / math.sqrt(module.d_model))
            nn.init.normal_(module.w_down, mean=0.0, std=1.0 / math.sqrt(module.d_ff_exp))
            module.router_bias.zero_()


class LumenBackbone(LumenPreTrainedModel):
    """LUMEN multimodal hybrid backbone (embeddings + vision stem + hybrid blocks + final norm)."""

    def __init__(self, config: LumenHFConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.vision_stem = LumenNativeVisionStem(config)
        self.blocks = nn.ModuleList(
            [LumenBlock(config, i) for i in range(config.num_hidden_layers)]
        )
        self.final_norm = LumenRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed_inputs(
        self,
        input_ids: torch.Tensor,
        is_vision: torch.Tensor,
        *,
        vision_embeds: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        vision_slot_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t = input_ids.shape
        if images is not None and vision_embeds is not None:
            raise ValueError("Cannot pass both images and vision_embeds simultaneously")
        if vision_embeds is not None and vision_embeds.shape != (b, t, self.config.hidden_size):
            raise ValueError(
                f"Expected vision_embeds of shape ({b}, {t}, {self.config.hidden_size}), "
                f"got {tuple(vision_embeds.shape)}"
            )
        if images is not None:
            if images.ndim != 5 or images.shape[0] != b:
                raise ValueError(
                    f"Expected images of shape ({b}, M, H, W, C), got {tuple(images.shape)}"
                )
            if vision_slot_indices is None:
                raise ValueError("vision_slot_indices must be provided when images is passed")
            if vision_slot_indices.shape != (b, t):
                raise ValueError(
                    f"Expected vision_slot_indices of shape ({b}, {t}), "
                    f"got {tuple(vision_slot_indices.shape)}"
                )

        text_embeds = self.embed_tokens(input_ids)
        if images is not None and vision_slot_indices is not None:
            m_imgs, h_img, w_img, c_img = images.shape[1:]
            flat_imgs = images.reshape(b * m_imgs, h_img, w_img, c_img)
            encoded = self.vision_stem.encode_batch(flat_imgs)
            flat_vis = encoded.reshape(b, -1, self.config.hidden_size)
            safe_indices = torch.clamp(
                vision_slot_indices.to(torch.long),
                min=0,
                max=flat_vis.shape[1] - 1,
            )
            gather_idx = safe_indices.unsqueeze(-1).expand(b, t, self.config.hidden_size)
            gathered_vis = torch.gather(flat_vis, dim=1, index=gather_idx)
            return torch.where(
                is_vision.to(torch.bool).unsqueeze(-1),
                gathered_vis.to(text_embeds.dtype),
                text_embeds,
            )
        if vision_embeds is not None:
            return torch.where(
                is_vision.to(torch.bool).unsqueeze(-1),
                vision_embeds.to(text_embeds.dtype),
                text_embeds,
            )
        return text_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
        is_vision: torch.Tensor | None = None,
        vision_embeds: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        vision_slot_indices: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        past_key_values: LumenCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, LumenCache | None]:
        if input_ids.ndim != 2:
            raise ValueError(f"Expected input_ids of shape (B, T), got {tuple(input_ids.shape)}")
        b, t = input_ids.shape

        if is_vision is None:
            is_vision = torch.zeros((b, t), device=input_ids.device, dtype=torch.bool)
        elif is_vision.shape != (b, t):
            raise ValueError(f"Expected is_vision of shape ({b}, {t}), got {tuple(is_vision.shape)}")

        cache = past_key_values
        if use_cache and cache is None:
            cache = LumenCache()
        past_len = cache.seen_tokens if cache is not None else 0

        if pos_ids is None:
            positions = torch.arange(past_len, past_len + t, device=input_ids.device, dtype=torch.long)
            pos_ids = torch.stack([positions, positions], dim=-1).unsqueeze(0).expand(b, t, 2)

        input_embeds = self.embed_inputs(
            input_ids,
            is_vision,
            vision_embeds=vision_embeds,
            images=images,
            vision_slot_indices=vision_slot_indices,
        )

        h = input_embeds
        for block in self.blocks:
            h = block(
                h,
                pos_ids,
                is_vision,
                doc_ids=doc_ids,
                attention_mask=attention_mask,
                cache=cache,
                use_cache=use_cache,
            )

        if use_cache and cache is not None:
            cache.advance(t)

        return h, input_embeds, (cache if use_cache else None)


class LumenForCausalLM(LumenPreTrainedModel, GenerationMixin):
    """Standalone HuggingFace CausalLM wrapper for LUMEN."""

    def __init__(self, config: LumenHFConfig) -> None:
        super().__init__(config)
        self._tied_weights_keys = (
            {"lm_head.weight": "model.embed_tokens.weight"}
            if config.tie_word_embeddings
            else {}
        )
        if config.mtp_num_steps not in (1, 2):
            raise ValueError(
                f"LumenForCausalLM supports mtp_num_steps in (1, 2), got {config.mtp_num_steps}"
            )
        self.model = LumenBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp: LumenMTPHead | None = (
            LumenMTPHead(config) if config.mtp_num_steps >= 2 else None
        )
        self.post_init()

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        next_sequence_length: int | None = None,
        cache: Any = None,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_first_iteration: bool | None = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del next_sequence_length, inputs_embeds, is_first_iteration
        resolved_cache: LumenCache | None = (
            cache if cache is not None else kwargs.get("past_key_values")
        )
        if resolved_cache is not None and resolved_cache.get_seq_length() > 0:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "past_key_values": resolved_cache,
            "attention_mask": attention_mask,
            "use_cache": kwargs.get("use_cache", True),
        }

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        if not isinstance(value, nn.Embedding):
            raise TypeError(f"Expected nn.Embedding, got {type(value).__name__}")
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        if not isinstance(new_embeddings, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(new_embeddings).__name__}")
        self.lm_head = new_embeddings

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model.final_norm(hidden))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
        is_vision: torch.Tensor | None = None,
        vision_embeds: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        vision_slot_indices: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        past_key_values: LumenCache | None = None,
        use_cache: bool = False,
        return_mtp_logits: bool = False,
        return_dict: bool | None = None,
        **_kwargs: Any,
    ) -> LumenCausalLMOutput:
        del return_dict
        b, t = input_ids.shape
        past_len = past_key_values.seen_tokens if past_key_values is not None else 0
        if pos_ids is None:
            positions = torch.arange(past_len, past_len + t, device=input_ids.device, dtype=torch.long)
            resolved_pos_ids = (
                torch.stack([positions, positions], dim=-1).unsqueeze(0).expand(b, t, 2)
            )
        else:
            resolved_pos_ids = pos_ids

        h, input_embeds, next_cache = self.model(
            input_ids,
            attention_mask=attention_mask,
            pos_ids=resolved_pos_ids,
            is_vision=is_vision,
            vision_embeds=vision_embeds,
            images=images,
            vision_slot_indices=vision_slot_indices,
            doc_ids=doc_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self._project_logits(h)

        mtp_logits: torch.Tensor | None = None
        if return_mtp_logits and self.mtp is not None:
            next_token_embeds = torch.cat(
                [input_embeds[:, 1:, :], torch.zeros_like(input_embeds[:, :1, :])],
                dim=1,
            )
            if doc_ids is not None:
                same_next_doc = torch.cat(
                    [
                        doc_ids[:, 1:] == doc_ids[:, :-1],
                        torch.zeros((b, 1), device=doc_ids.device, dtype=torch.bool),
                    ],
                    dim=1,
                )
                next_token_embeds = torch.where(
                    same_next_doc.unsqueeze(-1),
                    next_token_embeds,
                    torch.zeros_like(next_token_embeds),
                )
            mtp_hidden = self.mtp(h, next_token_embeds, resolved_pos_ids, doc_ids=doc_ids)
            mtp_logits = self._project_logits(mtp_hidden)

        return LumenCausalLMOutput(
            logits=logits,
            cache=next_cache,
            mtp_logits=mtp_logits,
        )

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        eos_token_id: int | None = None,
        pos_ids: torch.Tensor | None = None,
        is_vision: torch.Tensor | None = None,
        images: torch.Tensor | None = None,
        vision_slot_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Greedy autoregressive decoding using :class:`LumenCache`."""
        if max_new_tokens <= 0:
            return input_ids.clone()

        b, t = input_ids.shape
        device = input_ids.device

        out = self.forward(
            input_ids=input_ids,
            pos_ids=pos_ids,
            is_vision=is_vision,
            images=images,
            vision_slot_indices=vision_slot_indices,
            use_cache=True,
        )
        assert out.logits is not None
        cache = out.cache

        if pos_ids is not None:
            next_pos = pos_ids.to(torch.long).amax(dim=(1, 2)) + 1
        else:
            next_pos = torch.full((b,), t, device=device, dtype=torch.long)

        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        generated: list[torch.Tensor] = [input_ids, next_token]

        finished = (
            next_token.squeeze(-1) == eos_token_id
            if eos_token_id is not None
            else torch.zeros((b,), device=device, dtype=torch.bool)
        )

        for _ in range(max_new_tokens - 1):
            if eos_token_id is not None and bool(torch.all(finished)):
                break
            step_pos = torch.stack([next_pos, next_pos], dim=-1).unsqueeze(1)
            next_pos = next_pos + 1
            step_is_vision = torch.zeros((b, 1), device=device, dtype=torch.bool)

            out = self.forward(
                input_ids=next_token,
                pos_ids=step_pos,
                is_vision=step_is_vision,
                past_key_values=cache,
                use_cache=True,
            )
            assert out.logits is not None
            cache = out.cache
            next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
            if eos_token_id is not None:
                next_token = torch.where(
                    finished.unsqueeze(-1),
                    torch.full_like(next_token, eos_token_id),
                    next_token,
                )
                finished = finished | (next_token.squeeze(-1) == eos_token_id)
            generated.append(next_token)

        return torch.cat(generated, dim=1)
