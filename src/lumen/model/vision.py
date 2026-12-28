"""NaViT aspect-preserving image preprocessing and Conv2D + pixel-shuffle NativeVisionStem."""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from lumen.config import LumenConfig
from lumen.model.norm import RMSNorm


@dataclass(frozen=True)
class PreprocessedImage:
    """Preprocessed image ready for :class:`NativeVisionStem`."""

    pixels: jax.Array
    grid_hw: tuple[int, int]
    token_coords: jax.Array


def preprocess_image(
    image_hwc: np.ndarray,
    patch_size: int = 16,
    merge_size: int = 2,
    max_tokens: int = 1024,
) -> PreprocessedImage:
    """Resize proportionally if needed, pad to ``patch_size * merge_size``, and normalize to [-1, 1].

    Args:
        image_hwc: Input image array of shape ``(H, W, C)``.
        patch_size: Base Conv2D patch stride (default ``16``).
        merge_size: Pixel-shuffle spatial merge factor (default ``2``).
        max_tokens: Hard cap on merged visual tokens ``grid_h * grid_w``.

    Returns:
        :class:`PreprocessedImage` with normalized ``pixels`` of shape ``(pad_h, pad_w, C)``,
        ``grid_hw = (gh, gw)``, and ``token_coords`` of shape ``(gh * gw, 2)`` (int32).
    """
    if image_hwc.ndim != 3:
        raise ValueError(f"Expected (H, W, C) image, got shape {image_hwc.shape}")
    h, w, c = image_hwc.shape
    if h <= 0 or w <= 0:
        raise ValueError(f"Image height and width must be positive, got ({h}, {w})")

    stride = patch_size * merge_size
    if stride <= 0 or max_tokens <= 0:
        raise ValueError(
            f"patch_size * merge_size ({stride}) and max_tokens ({max_tokens}) must be positive"
        )

    # Normalize to [-1, 1] in float32
    if np.issubdtype(image_hwc.dtype, np.integer):
        pixels_np = image_hwc.astype(np.float32) / 127.5 - 1.0
    else:
        img_f32 = image_hwc.astype(np.float32)
        if float(np.max(img_f32)) > 1.0:
            pixels_np = img_f32 / 127.5 - 1.0
        else:
            pixels_np = img_f32 * 2.0 - 1.0
    pixels = jnp.clip(jnp.asarray(pixels_np, dtype=jnp.float32), -1.0, 1.0)

    gh = math.ceil(h / stride)
    gw = math.ceil(w / stride)
    new_h, new_w = h, w

    if gh * gw > max_tokens:
        scale = math.sqrt(max_tokens / (gh * gw))
        new_h = max(1, round(h * scale))
        new_w = max(1, round(w * scale))
        while math.ceil(new_h / stride) * math.ceil(new_w / stride) > max_tokens:
            cur_gh = math.ceil(new_h / stride)
            cur_gw = math.ceil(new_w / stride)
            if cur_gh >= cur_gw and cur_gh > 1:
                new_h = (cur_gh - 1) * stride
            elif cur_gw > 1:
                new_w = (cur_gw - 1) * stride
            else:
                break
        pixels = jnp.clip(
            jax.image.resize(pixels, (new_h, new_w, c), method="bilinear"),
            -1.0,
            1.0,
        )
        gh = math.ceil(new_h / stride)
        gw = math.ceil(new_w / stride)

    pad_h = gh * stride
    pad_w = gw * stride
    if pad_h > new_h or pad_w > new_w:
        pixels = jnp.pad(
            pixels,
            ((0, pad_h - new_h), (0, pad_w - new_w), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )

    rows = jnp.arange(gh, dtype=jnp.int32)
    cols = jnp.arange(gw, dtype=jnp.int32)
    grid_r, grid_c = jnp.meshgrid(rows, cols, indexing="ij")
    token_coords = jnp.stack([grid_r.reshape(-1), grid_c.reshape(-1)], axis=-1)

    return PreprocessedImage(pixels=pixels, grid_hw=(gh, gw), token_coords=token_coords)


class NativeVisionStem(nnx.Module):
    """2-layer Conv2D stem (stride 16x16) + 2x2 pixel-shuffle merger + RMSNorm."""

    def __init__(self, cfg: LumenConfig, *, rngs: nnx.Rngs) -> None:
        if cfg.vision.patch_size != 16:
            raise ValueError(
                f"NativeVisionStem requires patch_size == 16, got {cfg.vision.patch_size}"
            )
        d = cfg.d_model
        if d % 4 != 0:
            raise ValueError(f"d_model must be divisible by 4 for NativeVisionStem, got {d}")
        d_mid = d // 4
        self.d_model = d
        self.patch_size = cfg.vision.patch_size
        self.merge_size = cfg.vision.merge_size

        self.conv1 = nnx.Conv(
            in_features=cfg.vision.in_channels,
            out_features=d_mid,
            kernel_size=(4, 4),
            strides=(4, 4),
            padding="VALID",
            use_bias=False,
            rngs=rngs,
        )
        self.conv2 = nnx.Conv(
            in_features=d_mid,
            out_features=d,
            kernel_size=(4, 4),
            strides=(4, 4),
            padding="VALID",
            use_bias=False,
            rngs=rngs,
        )
        merge_sq = self.merge_size * self.merge_size
        self.merger = nnx.Linear(
            in_features=merge_sq * d,
            out_features=d,
            use_bias=False,
            rngs=rngs,
        )
        self.norm = RMSNorm(d, eps=cfg.rms_norm_eps, rngs=rngs)

    def __call__(self, pixels: jax.Array) -> jax.Array:
        if pixels.ndim != 3:
            raise ValueError(f"NativeVisionStem expects (H, W, C) pixels, got {pixels.shape}")
        stride = self.patch_size * self.merge_size
        h, w, _ = pixels.shape
        if h % stride != 0 or w % stride != 0:
            raise ValueError(
                f"Pixel height/width ({h}, {w}) must be divisible by patch_size*merge_size={stride}"
            )

        x = pixels[None, ...]
        conv1_out = self.conv1(x)
        x = jax.nn.gelu(conv1_out.astype(jnp.float32)).astype(conv1_out.dtype)
        x = self.conv2(x)
        x = x[0]  # (H // 16, W // 16, d_model)

        hp, wp, d = x.shape
        m = self.merge_size
        gh = hp // m
        gw = wp // m
        x = x.reshape(gh, m, gw, m, d)
        x = jnp.transpose(x, (0, 2, 1, 3, 4))
        x = x.reshape(gh * gw, m * m * d)
        x = self.merger(x)
        return self.norm(x)

    def encode_batch(self, pixels: jax.Array) -> jax.Array:
        """Encode a batch of images ``(N_img, H, W, C) -> (N_img, gh * gw, d_model)``."""
        if pixels.ndim != 4:
            raise ValueError(
                f"NativeVisionStem.encode_batch expects (N_img, H, W, C) pixels, got {pixels.shape}"
            )
        return jax.vmap(self.__call__)(pixels)
