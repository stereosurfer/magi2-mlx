"""Pure-MLX Wan 2.2 VAE Encoder (``Wan2_2_VAE`` encoder-only) for MAGI-2 I2V & parity."""
from __future__ import annotations

import collections
import gc
import io
import json
import pickle
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from PIL import Image, ImageOps

from .turbo_vaed import WAN22_LATENT_MEAN, WAN22_LATENT_STD

CACHE_T = 2

_PT_STORAGE_DTYPES: dict[str, tuple[np.dtype, str]] = {
    "FloatStorage": (np.dtype("<f4"), "float32"),
    "HalfStorage": (np.dtype("<f2"), "float16"),
    "BFloat16Storage": (np.dtype("<u2"), "bfloat16"),
    "DoubleStorage": (np.dtype("<f8"), "float64"),
    "IntStorage": (np.dtype("<i4"), "int32"),
    "LongStorage": (np.dtype("<i8"), "int64"),
    "ShortStorage": (np.dtype("<i2"), "int16"),
    "CharStorage": (np.dtype("i1"), "int8"),
    "ByteStorage": (np.dtype("u1"), "uint8"),
    "BoolStorage": (np.dtype("?"), "bool"),
}

_ST_DTYPE_INFO: dict[str, tuple[np.dtype, str]] = {
    "F32": (np.dtype("<f4"), "float32"),
    "F16": (np.dtype("<f2"), "float16"),
    "BF16": (np.dtype("<u2"), "bfloat16"),
    "F64": (np.dtype("<f8"), "float64"),
    "I32": (np.dtype("<i4"), "int32"),
    "I64": (np.dtype("<i8"), "int64"),
    "I16": (np.dtype("<i2"), "int16"),
    "I8": (np.dtype("i1"), "int8"),
    "U8": (np.dtype("u1"), "uint8"),
    "BOOL": (np.dtype("?"), "bool"),
}


@dataclass(frozen=True)
class Wan22EncoderConfig:
    """Configuration for the Wan 2.2 3D causal VAE encoder."""

    in_channels: int = 3
    z_dim: int = 48
    dim: int = 160
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    attn_scales: tuple[float, ...] = ()
    temporal_downsample: tuple[bool, ...] = (False, True, True)
    patch_size: int = 2
    dropout: float = 0.0

    @property
    def spatial_compression_ratio(self) -> int:
        return self.patch_size * (2 ** (len(self.dim_mult) - 1))

    @property
    def temporal_compression_ratio(self) -> int:
        return 2 ** sum(1 for flag in self.temporal_downsample if flag)

    @classmethod
    def wan2_2_vae(cls) -> "Wan22EncoderConfig":
        """Exact configuration of MAGI-2's ``Wan2.2_VAE.pth`` encoder."""
        return cls()


def patchify_ndhwc(x: mx.array, patch_size: int = 2) -> mx.array:
    """Convert ``[B, T, H * p, W * p, C]`` -> ``[B, T, H, W, C * p * p]``.

    Matches ``upstream_ref/inference/model/vae2_2.py:patchify`` packing:
    ``rearrange(x, "b c f (h q) (w r) -> b (c r q) f h w", q=p, r=p)``.
    """
    if patch_size == 1:
        return x
    if x.ndim != 5:
        raise ValueError(f"Expected 5D NDHWC tensor, got {x.shape}")
    b, t, h_full, w_full, c = x.shape
    p = patch_size
    if h_full % p != 0 or w_full % p != 0:
        raise ValueError(
            f"Spatial dimensions {(h_full, w_full)} must be divisible by patch_size={p}"
        )
    h, w = h_full // p, w_full // p
    x = x.reshape(b, t, h, p, w, p, c)
    x = x.transpose(0, 1, 2, 4, 6, 5, 3)
    return x.reshape(b, t, h, w, c * p * p)


class RMSNormChannelLast(nn.Module):
    """Channel-last RMSNorm matching ``vae2_2.RMSNorm`` (affine ``gamma``, ``eps=1e-12``)."""

    def __init__(self, dim: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.gamma = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        gamma = self.gamma if self.gamma.dtype == x.dtype else self.gamma.astype(x.dtype)
        return mx.fast.rms_norm(x, gamma, self.eps)


class CausalConv3d(nn.Module):
    """Causal 3D convolution in NDHWC layout with PyTorch-compatible ``weight``/``bias`` keys."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (
            kernel_size
            if isinstance(kernel_size, tuple)
            else (kernel_size, kernel_size, kernel_size)
        )
        self.stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding, padding)

        kt, kh, kw = self.kernel_size
        self.weight = mx.zeros((out_channels, kt, kh, kw, in_channels), dtype=mx.float32)
        self.bias = mx.zeros((out_channels,), dtype=mx.float32) if bias else None

    def __call__(self, x: mx.array, cache_x: mx.array | None = None) -> mx.array:
        pad_t_front = 2 * self.padding[0]
        pad_h, pad_w = self.padding[1], self.padding[2]
        if cache_x is not None and pad_t_front > 0:
            if cache_x.dtype != x.dtype:
                cache_x = cache_x.astype(x.dtype)
            x = mx.concatenate([cache_x, x], axis=1)
            pad_t_front = max(0, pad_t_front - int(cache_x.shape[1]))

        if pad_t_front > 0:
            x = mx.pad(x, [(0, 0), (pad_t_front, 0), (0, 0), (0, 0), (0, 0)])

        weight = self.weight if self.weight.dtype == x.dtype else self.weight.astype(x.dtype)
        bias = None
        if self.bias is not None:
            bias = self.bias if self.bias.dtype == x.dtype else self.bias.astype(x.dtype)

        k_t, k_h, k_w = self.kernel_size
        s_t, s_h, s_w = self.stride
        if k_t == 1 and k_h == 1 and k_w == 1 and s_t == 1 and s_h == 1 and s_w == 1 and pad_h == 0 and pad_w == 0:
            y = mx.matmul(x, weight.reshape(self.out_channels, self.in_channels).T)
            return y + bias if bias is not None else y

        b, t_pad, h, w, cin = x.shape
        t_out = (t_pad - k_t) // s_t + 1
        elem_budget = b * t_out * h * w * cin
        t_chunk = 2 if elem_budget >= 40_000_000 else (4 if elem_budget >= 4_000_000 else t_out)

        chunks: list[mx.array] = []
        for t0 in range(0, t_out, t_chunk):
            tc = min(t_chunk, t_out - t0)
            acc = None
            for kt in range(k_t):
                t_start = t0 * s_t + kt
                t_stop = (t0 + tc) * s_t + kt
                x_slice = x[:, t_start:t_stop:s_t, :, :, :]
                y_2d = mx.conv2d(
                    x_slice.reshape(b * tc, h, w, cin),
                    weight[:, kt, :, :, :],
                    stride=(s_h, s_w),
                    padding=(pad_h, pad_w),
                )
                acc = y_2d if acc is None else (acc + y_2d)
            if bias is not None:
                acc = acc + bias
            _, h_out, w_out, _ = acc.shape
            yc = acc.reshape(b, tc, h_out, w_out, self.out_channels)
            if t_chunk < t_out:
                mx.eval(yc)
            chunks.append(yc)
        return mx.concatenate(chunks, axis=1) if len(chunks) > 1 else chunks[0]


class ZeroPad2dBottomRight(nn.Module):
    """Equivalent to PyTorch ``nn.ZeroPad2d((0, 1, 0, 1))`` in NHWC layout."""

    def __call__(self, x: mx.array) -> mx.array:
        return mx.pad(x, [(0, 0), (0, 1), (0, 1), (0, 0)])


class Resample(nn.Module):
    """Spatial 2x and optional causal temporal 2x downsampling block in NDHWC layout."""

    def __init__(self, dim: int, mode: str) -> None:
        super().__init__()
        if mode not in ("none", "downsample2d", "downsample3d"):
            raise ValueError(f"Unsupported encoder Resample mode: {mode!r}")
        self.dim = dim
        self.mode = mode
        if mode in ("downsample2d", "downsample3d"):
            self.resample = [
                ZeroPad2dBottomRight(),
                nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=0),
            ]
        else:
            self.resample = None
        if mode == "downsample3d":
            self.time_conv = CausalConv3d(
                dim, dim, kernel_size=(3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0)
            )
        else:
            self.time_conv = None

    def __call__(
        self,
        x: mx.array,
        feat_cache: list[mx.array | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> mx.array:
        b, t, h, w, c = x.shape
        if self.resample is not None:
            x_2d = self.resample[0](x.reshape(b * t, h, w, c))
            x_2d = self.resample[1](x_2d)
            _, h2, w2, c2 = x_2d.shape
            x = x_2d.reshape(b, t, h2, w2, c2)

        if self.mode == "downsample3d" and feat_cache is not None:
            if feat_idx is None:
                raise ValueError("feat_idx must be provided when feat_cache is used")
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x
            else:
                cache_x = x[:, -1:, :, :, :]
                x = self.time_conv(
                    mx.concatenate([feat_cache[idx][:, -1:, :, :, :], x], axis=1)
                )
                feat_cache[idx] = cache_x
            feat_idx[0] += 1
        return x


class AvgDown3D(nn.Module):
    """3D average-pooling shortcut matching ``vae2_2.AvgDown3D`` in NDHWC layout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        factor_t: int,
        factor_s: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        if (in_channels * self.factor) % out_channels != 0:
            raise ValueError(
                f"in_channels * factor ({in_channels * self.factor}) must be divisible by "
                f"out_channels ({out_channels})"
            )
        self.group_size = (in_channels * self.factor) // out_channels

    def __call__(self, x: mx.array) -> mx.array:
        pad_t = (self.factor_t - int(x.shape[1]) % self.factor_t) % self.factor_t
        if pad_t > 0:
            x = mx.pad(x, [(0, 0), (pad_t, 0), (0, 0), (0, 0), (0, 0)])
        b, t, h, w, c = x.shape
        t_out = t // self.factor_t
        h_out = h // self.factor_s
        w_out = w // self.factor_s
        x = x.reshape(b, t_out, self.factor_t, h_out, self.factor_s, w_out, self.factor_s, c)
        x = x.transpose(0, 1, 3, 5, 7, 2, 4, 6)
        x = x.reshape(b, t_out, h_out, w_out, self.out_channels, self.group_size)
        return mx.mean(x, axis=-1)


class ResidualBlock(nn.Module):
    """Causal 3D ResNet block matching ``vae2_2.ResidualBlock``."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.residual = [
            RMSNormChannelLast(in_dim),
            nn.SiLU(),
            CausalConv3d(in_dim, out_dim, 3, padding=1),
            RMSNormChannelLast(out_dim),
            nn.SiLU(),
            nn.Identity(),
            CausalConv3d(out_dim, out_dim, 3, padding=1),
        ]
        self.shortcut = CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else None

    def __call__(
        self,
        x: mx.array,
        feat_cache: list[mx.array | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> mx.array:
        h = self.shortcut(x) if self.shortcut is not None else x
        for layer in self.residual:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                if feat_idx is None:
                    raise ValueError("feat_idx must be provided when feat_cache is used")
                idx = feat_idx[0]
                cache_x = x[:, -CACHE_T:, :, :, :]
                if int(cache_x.shape[1]) < CACHE_T and feat_cache[idx] is not None:
                    cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class AttentionBlock(nn.Module):
    """Per-frame single-head spatial self-attention matching ``vae2_2.AttentionBlock``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.norm = RMSNormChannelLast(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, kernel_size=1)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    def __call__(self, x: mx.array) -> mx.array:
        identity = x
        b, t, h, w, c = x.shape
        x_2d = self.norm(x.reshape(b * t, h, w, c))
        qkv = self.to_qkv(x_2d).reshape(b * t, 1, h * w, c * 3)
        q, k, v = mx.split(qkv, 3, axis=-1)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=c ** -0.5)
        out = self.proj(attn.reshape(b * t, h, w, c)).reshape(b, t, h, w, c)
        return out + identity


class DownResidualBlock(nn.Module):
    """Encoder downsampling stage matching ``vae2_2.DownResidualBlock``."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temporal_downsample: bool = False,
        down_flag: bool = False,
    ) -> None:
        super().__init__()
        self.avg_shortcut = AvgDown3D(
            in_dim,
            out_dim,
            factor_t=2 if temporal_downsample else 1,
            factor_s=2 if down_flag else 1,
        )
        downsamples: list[nn.Module] = []
        cur_dim = in_dim
        for _ in range(mult):
            downsamples.append(ResidualBlock(cur_dim, out_dim, dropout))
            cur_dim = out_dim
        if down_flag:
            mode = "downsample3d" if temporal_downsample else "downsample2d"
            downsamples.append(Resample(out_dim, mode=mode))
        self.downsamples = downsamples

    def __call__(
        self,
        x: mx.array,
        feat_cache: list[mx.array | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> mx.array:
        x_shortcut = self.avg_shortcut(x)
        for module in self.downsamples:
            x = module(x, feat_cache, feat_idx)
        return x + x_shortcut


class Encoder3d(nn.Module):
    """Wan 2.2 3D causal encoder backbone matching ``vae2_2.Encoder3d``."""

    def __init__(
        self,
        dim: int = 160,
        z_dim: int = 96,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales: tuple[float, ...] = (),
        temporal_downsample: tuple[bool, ...] = (False, True, True),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = tuple(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = tuple(attn_scales)
        self.temporal_downsample = tuple(temporal_downsample)

        dims = [dim * u for u in (1,) + self.dim_mult]
        self.conv1 = CausalConv3d(12, dims[0], 3, padding=1)

        downsamples: list[DownResidualBlock] = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_down_flag = self.temporal_downsample[i] if i < len(self.temporal_downsample) else False
            downsamples.append(
                DownResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks,
                    temporal_downsample=t_down_flag,
                    down_flag=i != len(self.dim_mult) - 1,
                )
            )
        self.downsamples = downsamples

        mid_dim = dims[-1]
        self.middle = [
            ResidualBlock(mid_dim, mid_dim, dropout),
            AttentionBlock(mid_dim),
            ResidualBlock(mid_dim, mid_dim, dropout),
        ]
        self.head = [
            RMSNormChannelLast(mid_dim),
            nn.SiLU(),
            CausalConv3d(mid_dim, z_dim, 3, padding=1),
        ]

    def __call__(
        self,
        x: mx.array,
        feat_cache: list[mx.array | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> mx.array:
        if feat_cache is not None:
            if feat_idx is None:
                raise ValueError("feat_idx must be provided when feat_cache is used")
            idx = feat_idx[0]
            cache_x = x[:, -CACHE_T:, :, :, :]
            if int(cache_x.shape[1]) < CACHE_T and feat_cache[idx] is not None:
                cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)

        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx)

        for layer in self.middle:
            if isinstance(layer, ResidualBlock):
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.head:
            if isinstance(layer, CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, -CACHE_T:, :, :, :]
                if int(cache_x.shape[1]) < CACHE_T and feat_cache[idx] is not None:
                    cache_x = mx.concatenate([feat_cache[idx][:, -1:, :, :, :], cache_x], axis=1)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class _LatentStats:
    """Non-parameter holder so constant normalization buffers stay out of model.parameters()."""

    def __init__(self, mean: mx.array, std: mx.array) -> None:
        self.mean = mean
        self.std = std


def _count_cached_encoder_slots(encoder: Encoder3d) -> int:
    """Count total feature-cache slots consumed by ``Encoder3d`` (matches ``count_conv3d`` upper bound)."""
    count = 1  # encoder.conv1
    for down in encoder.downsamples:
        for mod in down.downsamples:
            if isinstance(mod, ResidualBlock):
                count += 2  # residual[2], residual[6]
            elif isinstance(mod, Resample) and mod.mode == "downsample3d":
                count += 1
    count += 4  # middle[0] (2) + middle[2] (2)
    count += 1  # head[2]
    return count


class Wan22Encoder(nn.Module):
    """Pure-MLX encoder-only port of ``Wan2_2_VAE`` (``patchify -> Encoder3d -> conv1 -> mu``)."""

    def __init__(self, config: Wan22EncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or Wan22EncoderConfig.wan2_2_vae()
        self.z_dim = self.config.z_dim
        self.encoder = Encoder3d(
            dim=self.config.dim,
            z_dim=self.config.z_dim * 2,
            dim_mult=self.config.dim_mult,
            num_res_blocks=self.config.num_res_blocks,
            attn_scales=self.config.attn_scales,
            temporal_downsample=self.config.temporal_downsample,
            dropout=self.config.dropout,
        )
        self.conv1 = CausalConv3d(self.config.z_dim * 2, self.config.z_dim * 2, 1)
        self._num_cached_slots = _count_cached_encoder_slots(self.encoder)

        mean = WAN22_LATENT_MEAN[: self.z_dim]
        std = WAN22_LATENT_STD[: self.z_dim]
        if len(mean) < self.z_dim:
            raise ValueError(
                f"z_dim={self.z_dim} exceeds available Wan 2.2 latent stats ({len(WAN22_LATENT_MEAN)})"
            )
        self._latent_stats = _LatentStats(
            mean=mx.array(mean, dtype=mx.float32),
            std=mx.array(std, dtype=mx.float32),
        )

    @property
    def mean(self) -> mx.array:
        return self._latent_stats.mean

    @property
    def std(self) -> mx.array:
        return self._latent_stats.std

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str | Path,
        *,
        config: Wan22EncoderConfig | None = None,
        dtype: mx.Dtype | None = mx.float32,
        strict: bool = True,
    ) -> "Wan22Encoder":
        """Instantiate ``Wan22Encoder`` and load encoder-only weights from ``.pth`` or ``.safetensors``."""
        model = cls(config=config)
        load_wan22_encoder_weights(model, checkpoint_path, dtype=dtype, strict=strict)
        return model

    def encode(
        self,
        video: mx.array,
        *,
        channels_first: bool = True,
        normalize: bool = True,
        output_float32: bool = True,
    ) -> mx.array:
        """Encode video ``[B, 3, T, H, W]`` (or NDHWC) into normalized latents ``[B, z_dim, T_lat, H_lat, W_lat]``."""
        x = video.transpose(0, 2, 3, 4, 1) if channels_first else video
        weight_dtype = self.conv1.weight.dtype
        if x.dtype != weight_dtype:
            x = x.astype(weight_dtype)
        x = patchify_ndhwc(x, patch_size=self.config.patch_size)

        t = int(x.shape[1])
        if t < 1:
            raise ValueError(f"Expected temporal length >= 1, got {t}")
        num_iters = 1 + (t - 1) // 4
        feat_cache: list[mx.array | None] = [None] * self._num_cached_slots

        out_chunks: list[mx.array] = []
        for i in range(num_iters):
            feat_idx = [0]
            if i == 0:
                x_chunk = x[:, :1, :, :, :]
            else:
                x_chunk = x[:, 1 + 4 * (i - 1) : 1 + 4 * i, :, :, :]
            out_i = self.encoder(x_chunk, feat_cache=feat_cache, feat_idx=feat_idx)
            mx.eval(out_i)
            out_chunks.append(out_i)

        out = mx.concatenate(out_chunks, axis=1) if len(out_chunks) > 1 else out_chunks[0]
        moments = self.conv1(out)
        mu, _ = mx.split(moments, 2, axis=-1)

        if normalize:
            mean = self.mean.reshape(1, 1, 1, 1, self.z_dim)
            inv_std = 1.0 / self.std.reshape(1, 1, 1, 1, self.z_dim)
            mu_fp32 = (mu.astype(mx.float32) - mean) * inv_std
            mu = mu_fp32 if output_float32 else mu_fp32.astype(mu.dtype)
        elif output_float32 and mu.dtype != mx.float32:
            mu = mu.astype(mx.float32)

        return mu.transpose(0, 4, 1, 2, 3) if channels_first else mu

    def __call__(self, video: mx.array, **kwargs: Any) -> mx.array:
        return self.encode(video, **kwargs)


# ---------------------------------------------------------------------------
# Encoder-only .pth / .safetensors loader (zero decoder weights loaded)
# ---------------------------------------------------------------------------


def normalize_wan22_encoder_key(raw_key: str) -> str | None:
    """Strip wrapper prefixes and keep only ``encoder.*`` / ``conv1.*`` keys."""
    k = raw_key
    while True:
        if k.startswith("module."):
            k = k[len("module.") :]
        elif k.startswith("vae."):
            k = k[len("vae.") :]
        else:
            break
    if k.startswith("encoder.") or k.startswith("conv1."):
        return k
    return None


@dataclass(frozen=True)
class _LazyTorchStorage:
    storage_key: str
    np_dtype: np.dtype
    dtype_name: str
    numel: int


@dataclass(frozen=True)
class _LazyTorchTensor:
    storage: _LazyTorchStorage
    offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]


def _rebuild_tensor_v2(
    storage: _LazyTorchStorage,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
) -> _LazyTorchTensor:
    return _LazyTorchTensor(
        storage=storage,
        offset=int(storage_offset),
        size=tuple(int(s) for s in size),
        stride=tuple(int(s) for s in stride),
    )


def _rebuild_tensor_v3(
    storage: _LazyTorchStorage,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    dtype: Any = None,
) -> _LazyTorchTensor:
    return _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks)


def _rebuild_parameter(
    data: Any,
    requires_grad: bool = False,
    backward_hooks: Any = None,
) -> Any:
    return data


def _find_torch_global(module: str, name: str) -> Any:
    if module == "torch._utils":
        if name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if name == "_rebuild_tensor_v3":
            return _rebuild_tensor_v3
        if name == "_rebuild_parameter":
            return _rebuild_parameter
    if module == "torch":
        if name in _PT_STORAGE_DTYPES:
            return name
        if name == "Size":
            return tuple
    if module == "collections" and name == "OrderedDict":
        return collections.OrderedDict
    if module == "builtins":
        safe_builtins = {
            "dict": dict,
            "list": list,
            "tuple": tuple,
            "set": set,
            "frozenset": frozenset,
            "slice": slice,
            "complex": complex,
        }
        if name in safe_builtins:
            return safe_builtins[name]
    raise pickle.UnpicklingError(f"Unsupported global in PyTorch checkpoint: {module}.{name}")


class _LazyTorchUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        return _find_torch_global(module, name)

    def persistent_load(self, saved_id: Any) -> _LazyTorchStorage:
        if not isinstance(saved_id, tuple) or len(saved_id) < 5 or saved_id[0] != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent_load id: {saved_id!r}")
        _, storage_type, key, _location, numel = saved_id[:5]
        storage_name = storage_type if isinstance(storage_type, str) else getattr(storage_type, "__name__", str(storage_type))
        if storage_name not in _PT_STORAGE_DTYPES:
            raise pickle.UnpicklingError(f"Unsupported PyTorch storage type: {storage_name!r}")
        np_dtype, dtype_name = _PT_STORAGE_DTYPES[storage_name]
        return _LazyTorchStorage(
            storage_key=str(key),
            np_dtype=np_dtype,
            dtype_name=dtype_name,
            numel=int(numel),
        )


def _unwrap_state_dict(raw_obj: Mapping[str, Any]) -> Mapping[str, Any]:
    for wrapper_key in ("ema_state_dict", "state_dict", "model"):
        if wrapper_key in raw_obj and isinstance(raw_obj[wrapper_key], Mapping):
            return raw_obj[wrapper_key]
    return raw_obj


def _materialize_lazy_tensor(
    zf: zipfile.ZipFile,
    prefix: str,
    lazy: _LazyTorchTensor,
) -> tuple[np.ndarray, str]:
    member = f"{prefix}/data/{lazy.storage.storage_key}" if prefix else f"data/{lazy.storage.storage_key}"
    raw_bytes = zf.read(member)
    flat = np.frombuffer(raw_bytes, dtype=lazy.storage.np_dtype)
    itemsize = lazy.storage.np_dtype.itemsize
    if lazy.size == ():
        arr = np.array(flat[lazy.offset], copy=True)
    else:
        expected_c_strides = tuple(
            int(np.prod(lazy.size[i + 1 :])) if i + 1 < len(lazy.size) else 1
            for i in range(len(lazy.size))
        )
        if lazy.stride == expected_c_strides:
            count = int(np.prod(lazy.size))
            arr = flat[lazy.offset : lazy.offset + count].reshape(lazy.size).copy()
        else:
            byte_strides = tuple(s * itemsize for s in lazy.stride)
            view = np.lib.stride_tricks.as_strided(
                flat[lazy.offset :],
                shape=lazy.size,
                strides=byte_strides,
            )
            arr = np.ascontiguousarray(view)
    return arr, lazy.storage.dtype_name


def _numpy_raw_to_mx(arr: np.ndarray, dtype_name: str, target_dtype: mx.Dtype | None) -> mx.array:
    if dtype_name == "bfloat16":
        mx_arr = mx.array(np.ascontiguousarray(arr, dtype=np.uint16)).view(mx.bfloat16)
    else:
        mx_arr = mx.array(np.ascontiguousarray(arr))
    if target_dtype is not None and mx_arr.dtype != target_dtype:
        mx_arr = mx_arr.astype(target_dtype)
    return mx_arr


def _convert_layout_np(key: str, arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 5:
        return np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 4, 1)))
    if arr.ndim == 4:
        if key.endswith(".gamma") or "norm" in key:
            return np.ascontiguousarray(arr.reshape(-1))
        return np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))
    if arr.ndim == 3 and (key.endswith(".gamma") or "norm" in key):
        return np.ascontiguousarray(arr.reshape(-1))
    return np.ascontiguousarray(arr)


def _load_encoder_tensors_from_pth_zip(
    path: Path,
    *,
    dtype: mx.Dtype | None,
) -> dict[str, mx.array]:
    converted: dict[str, mx.array] = {}
    with zipfile.ZipFile(path, "r") as zf:
        pkl_candidates = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pkl_candidates:
            raise ValueError(f"Could not locate data.pkl inside PyTorch archive {path}")
        pkl_name = pkl_candidates[0]
        prefix = pkl_name.rsplit("/", 1)[0] if "/" in pkl_name else ""
        with zf.open(pkl_name, "r") as pkl_file:
            raw_obj = _LazyTorchUnpickler(io.BytesIO(pkl_file.read())).load()
        if not isinstance(raw_obj, Mapping):
            raise TypeError(f"Expected state_dict mapping in {path}, got {type(raw_obj).__name__}")
        state_dict = _unwrap_state_dict(raw_obj)
        for raw_k, raw_v in state_dict.items():
            norm_k = normalize_wan22_encoder_key(raw_k)
            if norm_k is None:
                continue
            if not isinstance(raw_v, _LazyTorchTensor):
                raise TypeError(f"Expected tensor for key {raw_k!r}, got {type(raw_v).__name__}")
            arr, dtype_name = _materialize_lazy_tensor(zf, prefix, raw_v)
            arr = _convert_layout_np(norm_k, arr)
            converted[norm_k] = _numpy_raw_to_mx(arr, dtype_name, dtype)
    gc.collect()
    return converted


def _load_encoder_tensors_from_safetensors(
    path: Path,
    *,
    dtype: mx.Dtype | None,
) -> dict[str, mx.array]:
    converted: dict[str, mx.array] = {}
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        for raw_k, meta in header.items():
            if raw_k == "__metadata__":
                continue
            norm_k = normalize_wan22_encoder_key(raw_k)
            if norm_k is None:
                continue
            st_dtype = meta["dtype"]
            if st_dtype not in _ST_DTYPE_INFO:
                raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for {raw_k!r}")
            np_dtype, dtype_name = _ST_DTYPE_INFO[st_dtype]
            start, end = meta["data_offsets"]
            f.seek(data_start + int(start))
            raw_bytes = f.read(int(end) - int(start))
            arr = np.frombuffer(raw_bytes, dtype=np_dtype).reshape(tuple(meta["shape"]))
            arr = _convert_layout_np(norm_k, arr)
            converted[norm_k] = _numpy_raw_to_mx(arr, dtype_name, dtype)
    return converted


def convert_wan22_encoder_state_dict(
    state_dict: Mapping[str, Any],
    *,
    dtype: mx.Dtype | None = None,
) -> dict[str, mx.array]:
    """Convert an in-memory PyTorch/NumPy/MLX state_dict to encoder-only MLX weights."""
    sd = _unwrap_state_dict(state_dict)
    converted: dict[str, mx.array] = {}
    for raw_k, raw_v in sd.items():
        norm_k = normalize_wan22_encoder_key(raw_k)
        if norm_k is None:
            continue
        if isinstance(raw_v, mx.array):
            if raw_v.dtype == mx.bfloat16:
                u16 = _convert_layout_np(norm_k, np.array(raw_v.view(mx.uint16), copy=False))
                converted[norm_k] = _numpy_raw_to_mx(u16, "bfloat16", dtype)
            else:
                arr = _convert_layout_np(norm_k, np.array(raw_v, copy=False))
                converted[norm_k] = _numpy_raw_to_mx(arr, str(arr.dtype), dtype)
            continue
        if hasattr(raw_v, "detach"):
            t_cpu = raw_v.detach().cpu()
            if str(getattr(t_cpu, "dtype", "")) == "torch.bfloat16":
                import torch  # only reached if a PyTorch tensor was passed directly

                u16 = _convert_layout_np(norm_k, t_cpu.view(torch.uint16).numpy())
                converted[norm_k] = _numpy_raw_to_mx(u16, "bfloat16", dtype)
                continue
            raw_v = t_cpu.numpy()
        arr = _convert_layout_np(norm_k, np.asarray(raw_v))
        converted[norm_k] = _numpy_raw_to_mx(arr, str(arr.dtype), dtype)
    return converted


def load_wan22_encoder_weights(
    model: Wan22Encoder,
    source: str | Path | Mapping[str, Any],
    *,
    dtype: mx.Dtype | None = None,
    strict: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    """Load encoder-only weights from ``.pth``, ``.safetensors``, or a mapping into ``model``.

    Decoder and ``conv2`` keys are filtered out before reading tensor payloads.
    Returns ``(loaded_keys, missing_keys, unexpected_keys)``.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix == ".safetensors":
            converted = _load_encoder_tensors_from_safetensors(path, dtype=dtype)
        elif zipfile.is_zipfile(path):
            converted = _load_encoder_tensors_from_pth_zip(path, dtype=dtype)
        else:
            try:
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    f"Non-zipfile PyTorch checkpoint {path} requires torch or zipfile/safetensors format"
                ) from exc
            raw_sd = torch.load(str(path), map_location="cpu")
            converted = convert_wan22_encoder_state_dict(raw_sd, dtype=dtype)
    else:
        converted = convert_wan22_encoder_state_dict(source, dtype=dtype)

    expected = dict(tree_flatten(model.parameters()))
    loaded_keys: list[str] = []
    unexpected_keys: list[str] = []
    updates: list[tuple[str, mx.array]] = []
    for k, v in converted.items():
        if k not in expected:
            unexpected_keys.append(k)
            continue
        if tuple(v.shape) != tuple(expected[k].shape):
            raise ValueError(
                f"Shape mismatch for {k}: converted {tuple(v.shape)} != expected {tuple(expected[k].shape)}"
            )
        updates.append((k, v))
        loaded_keys.append(k)

    missing_keys = [k for k in expected.keys() if k not in converted]
    if strict and (missing_keys or unexpected_keys):
        raise RuntimeError(
            f"Strict load failed: missing={missing_keys[:5]}, unexpected={unexpected_keys[:5]}"
        )
    if updates:
        model.update(tree_unflatten(updates))
        mx.eval(model.parameters())
    return loaded_keys, missing_keys, unexpected_keys


# ---------------------------------------------------------------------------
# I2V first-frame preprocessing + encoding helper
# ---------------------------------------------------------------------------


def _align_floor(value: int, stride: int) -> int:
    if value < stride:
        return stride
    return value - (value % stride)


def _to_pil_rgb(image: str | Path | Image.Image | np.ndarray | mx.array) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")

    arr = (
        np.asarray(image.astype(mx.float32) if image.dtype == mx.bfloat16 else image, dtype=np.float32)
        if isinstance(image, mx.array)
        else np.asarray(image)
    )
    if arr.ndim == 5 and arr.shape[0] == 1 and arr.shape[2] == 1:
        arr = arr[0, :, 0, :, :].transpose(1, 2, 0)
    elif arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] in (1, 3, 4):
        arr = arr[0].transpose(1, 2, 0)
    elif arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = arr.transpose(1, 2, 0)

    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Unsupported image shape for I2V preprocessing: {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        vmin, vmax = float(arr.min()), float(arr.max())
        if vmin < 0.0:
            arr_u8 = np.clip((arr + 1.0) * 127.5, 0.0, 255.0).round().astype(np.uint8)
        elif vmax <= 1.0:
            arr_u8 = np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)
        else:
            arr_u8 = np.clip(arr, 0.0, 255.0).round().astype(np.uint8)
    else:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr_u8, mode="RGB")


def _resize_pil_image(
    pil_img: Image.Image,
    th: int,
    tw: int,
    *,
    mode: Literal["resizepad", "cover_crop", "stretch"],
    pad_rgb: tuple[int, int, int],
) -> Image.Image:
    w, h = pil_img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions {(w, h)}")
    rgb = pil_img.convert("RGB")
    if (w, h) == (tw, th):
        return rgb
    if mode == "stretch":
        return rgb.resize((tw, th), resample=Image.Resampling.LANCZOS)
    if mode == "resizepad":
        scale = min(tw / w, th / h)
        target_w = max(1, int(round(w * scale)))
        target_h = max(1, int(round(h * scale)))
        resized = rgb.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (tw, th), pad_rgb)
        canvas.paste(resized, ((tw - target_w) // 2, (th - target_h) // 2))
        return canvas
    if mode == "cover_crop":
        scale = max(tw / w, th / h)
        target_w = max(tw, int(round(w * scale)))
        target_h = max(th, int(round(h * scale)))
        resized = rgb.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        left = (target_w - tw) // 2
        top = (target_h - th) // 2
        return resized.crop((left, top, left + tw, top + th))
    raise ValueError(f"Unsupported resize_mode: {mode!r}")


def encode_image_to_i2v_latent(
    encoder: Wan22Encoder,
    image: str | Path | Image.Image | np.ndarray | mx.array,
    *,
    height: int | None = None,
    width: int | None = None,
    spec: Any | None = None,
    resize_mode: Literal["resizepad", "cover_crop", "stretch"] | None = None,
    stride: int | None = None,
    pad_rgb: tuple[int, int, int] | None = None,
    output_float32: bool = True,
) -> mx.array:
    """Preprocess an RGB image, run ``T=1`` encode, and return ``[1, z_dim, 1, H//16, W//16]`` latent.

    Compatible with ``magi2_mlx.i2v.I2VSpec`` and ``I2VConditioner``.
    """
    eff_stride = int(
        stride if stride is not None else getattr(spec, "stride", encoder.config.spatial_compression_ratio)
    )
    raw_h = int(height if height is not None else getattr(spec, "height", 256))
    raw_w = int(width if width is not None else getattr(spec, "width", 448))
    th = _align_floor(raw_h, eff_stride)
    tw = _align_floor(raw_w, eff_stride)
    eff_mode: Literal["resizepad", "cover_crop", "stretch"] = (
        resize_mode if resize_mode is not None else getattr(spec, "resize_mode", "resizepad")
    )
    eff_pad = pad_rgb if pad_rgb is not None else getattr(spec, "pad_rgb", (255, 255, 255))

    video: mx.array | None = None
    if isinstance(image, (mx.array, np.ndarray)):
        arr_np = (
            np.asarray(image.astype(mx.float32) if image.dtype == mx.bfloat16 else image)
            if isinstance(image, mx.array)
            else np.asarray(image)
        )
        if (
            np.issubdtype(arr_np.dtype, np.floating)
            and arr_np.shape == (1, 3, 1, th, tw)
            and float(arr_np.min()) >= -1.0001
            and float(arr_np.max()) <= 1.0001
        ):
            video = mx.array(arr_np.astype(np.float32, copy=False), dtype=mx.float32)

    if video is None:
        pil_img = _to_pil_rgb(image)
        fitted = _resize_pil_image(pil_img, th, tw, mode=eff_mode, pad_rgb=eff_pad)
        arr = np.asarray(fitted, dtype=np.float32) / 255.0
        tensor = 2.0 * arr.transpose(2, 0, 1)[None, :, None, :, :] - 1.0
        video = mx.array(np.ascontiguousarray(tensor, dtype=np.float32), dtype=mx.float32)

    return encoder.encode(video, channels_first=True, normalize=True, output_float32=output_float32)


__all__ = [
    "AttentionBlock",
    "AvgDown3D",
    "CausalConv3d",
    "DownResidualBlock",
    "Encoder3d",
    "RMSNormChannelLast",
    "Resample",
    "ResidualBlock",
    "Wan22Encoder",
    "Wan22EncoderConfig",
    "ZeroPad2dBottomRight",
    "convert_wan22_encoder_state_dict",
    "encode_image_to_i2v_latent",
    "load_wan22_encoder_weights",
    "normalize_wan22_encoder_key",
    "patchify_ndhwc",
]
