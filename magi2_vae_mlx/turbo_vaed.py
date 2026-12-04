"""Pure-MLX port of MAGI-2's TurboVAED distilled video decoder (TurboV3-Wan22-TinyShallow_7_7)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

# Wan 2.2 per-channel latent statistics (48 channels) from upstream_ref/inference/model/turbo_vaed.py
WAN22_LATENT_MEAN: tuple[float, ...] = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)

WAN22_LATENT_STD: tuple[float, ...] = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)


def _turbo_vae_tile_config() -> tuple[tuple[int, int] | None, int]:
    value = os.environ.get("MAGI2_TURBO_VAE_TILE_HW", "").strip()
    if not value:
        return None, 16

    try:
        tile_hw = tuple(int(part) for part in value.replace(",", " ").split())
    except ValueError as exc:
        raise ValueError(
            "MAGI2_TURBO_VAE_TILE_HW must be two positive integers, e.g. '16 16'"
        ) from exc
    if len(tile_hw) != 2 or min(tile_hw) <= 0:
        raise ValueError(
            "MAGI2_TURBO_VAE_TILE_HW must be two positive integers, e.g. '16 16'"
        )

    try:
        overlap = int(os.environ.get("MAGI2_TURBO_VAE_TILE_OVERLAP", "16"))
    except ValueError as exc:
        raise ValueError("MAGI2_TURBO_VAE_TILE_OVERLAP must be a non-negative integer") from exc
    if overlap < 0:
        raise ValueError("MAGI2_TURBO_VAE_TILE_OVERLAP must be a non-negative integer")
    return tile_hw, overlap


@dataclass(frozen=True)
class TurboVAEDConfig:
    """Configuration for TurboVAED (defaults match ``TurboV3-Wan22-TinyShallow_7_7.json``)."""

    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 48
    decoder_block_out_channels: tuple[int, ...] = (64, 128, 256, 512)
    decoder_layers_per_block: tuple[int, ...] = (2, 2, 2, 3, 3)
    decoder_spatio_temporal_scaling: tuple[bool, ...] = (False, True, True, True)
    patch_size: int = 2
    patch_size_t: int = 1
    resnet_norm_eps: float = 1e-6
    scaling_factor: float = 1.0
    decoder_causal: bool = False
    decoder_is_dw_conv: tuple[bool, ...] = (False, False, False, False, False)
    decoder_dw_kernel_size: int = 5
    decoder_spatio_only: tuple[bool, ...] = (False, True, False, False)
    first_chunk_size: int = 7
    step_size: int = 7
    spatial_compression_ratio: int = 16
    temporal_compression_ratio: int = 4
    use_unpatchify: bool = True

    @classmethod
    def tiny_shallow_7_7(cls) -> "TurboVAEDConfig":
        """Exact configuration of ``TurboV3-Wan22-TinyShallow_7_7.json``."""
        return cls()

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> "TurboVAEDConfig":
        """Build from a JSON config dict, ignoring training-only metadata keys."""
        tuple_fields = {
            "decoder_block_out_channels",
            "decoder_layers_per_block",
            "decoder_spatio_temporal_scaling",
            "decoder_is_dw_conv",
            "decoder_spatio_only",
        }
        kwargs: dict[str, Any] = {}
        for field_name in cls.__dataclass_fields__:
            if field_name in cfg:
                val = cfg[field_name]
                if field_name in tuple_fields:
                    val = tuple(val)
                kwargs[field_name] = val
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: str | Path) -> "TurboVAEDConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def _get_activation(act_fn: str):
    key = act_fn.lower()
    if key in ("swish", "silu"):
        return nn.silu
    if key == "relu":
        return nn.relu
    if key == "gelu":
        return nn.gelu
    if key == "mish":
        return nn.mish
    raise ValueError(f"Unsupported activation {act_fn!r}")


def turbo_unpatchify_ndhwc(x: mx.array, patch_size: int) -> mx.array:
    """Convert ``[B, T, H, W, C * p * p]`` -> ``[B, T, H * p, W * p, C]``.

    Matches ``upstream_ref/inference/model/turbo_vaed.py:_turbo_unpatchify`` channel packing
    where channel axis stores ``(C, p_w, p_h)`` before spatial expansion.
    """
    if patch_size == 1:
        return x
    if x.ndim != 5:
        raise ValueError(f"Expected 5D NDHWC tensor, got {x.shape}")
    b, t, h, w, c_patches = x.shape
    p = patch_size
    if c_patches % (p * p) != 0:
        raise ValueError(f"Channel count {c_patches} not divisible by patch_size^2={p*p}")
    c = c_patches // (p * p)
    # Channel packing matches PyTorch view(b, c, p_w, p_h, t, h, w).permute(0, 1, 4, 5, 3, 6, 2)
    x = x.reshape(b, t, h, w, c, p, p)
    x = x.transpose(0, 1, 2, 6, 3, 5, 4)
    return x.reshape(b, t, h * p, w * p, c)


class RMSNormChannelLast(nn.Module):
    """Channel-last RMSNorm over axis=-1 using MLX's fused ``mx.fast.rms_norm``."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-8,
        elementwise_affine: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = mx.ones((dim,), dtype=mx.float32)
        else:
            self.weight = None

    def __call__(self, hidden_states: mx.array) -> mx.array:
        weight = None
        if self.weight is not None:
            weight = (
                self.weight
                if self.weight.dtype == hidden_states.dtype
                else self.weight.astype(hidden_states.dtype)
            )
        return mx.fast.rms_norm(hidden_states, weight, self.eps)


class WanUpsample2d(nn.Module):
    """Nearest-exact 2D spatial upsampling by integer factor 2 on ``[N, H, W, C]``."""

    def __init__(self, scale_factor: tuple[int, int] = (2, 2)) -> None:
        super().__init__()
        self.scale_h, self.scale_w = int(scale_factor[0]), int(scale_factor[1])

    def __call__(self, x: mx.array) -> mx.array:
        n, h, w, c = x.shape
        x = mx.broadcast_to(
            x[:, :, None, :, None, :],
            (n, h, self.scale_h, w, self.scale_w, c),
        )
        return x.reshape(n, h * self.scale_h, w * self.scale_w, c)


class TurboVAEDConv2dSplitUpsampler(nn.Module):
    """2D Conv + PixelShuffle spatial upsampler used when ``use_unpatchify=False``."""

    def __init__(
        self,
        in_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        padding = (self.kernel_size[0] // 2, self.kernel_size[1] // 2)
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=self.kernel_size,
            stride=1,
            padding=padding,
        )

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv(x)
        r = self.stride[0]
        n, h, w, c_r2 = x.shape
        c = c_r2 // (r * r)
        # PyTorch PixelShuffle: [N, C, r_h, r_w, H, W] -> [N, C, H, r_h, W, r_w]
        x = x.reshape(n, h, w, c, r, r).transpose(0, 1, 4, 2, 5, 3)
        return x.reshape(n, h * r, w * r, c)


class TurboVAEDCausalConv3d(nn.Module):
    """Symmetric replicate-padded temporal + zero-padded spatial Conv3d in NDHWC layout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
        dilation: int | tuple[int, int, int] = 1,
        is_causal: bool = False,
    ) -> None:
        super().__init__()
        if is_causal:
            raise ValueError("TurboVAEDCausalConv3d requires is_causal=False (upstream invariant)")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.is_causal = is_causal
        self.kernel_size = (
            kernel_size
            if isinstance(kernel_size, tuple)
            else (kernel_size, kernel_size, kernel_size)
        )
        self.stride_t = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.dilation_t = dilation if isinstance(dilation, tuple) else (dilation, 1, 1)
        self.spatial_pad = (self.kernel_size[1] // 2, self.kernel_size[2] // 2)
        padding = (0, self.spatial_pad[0], self.spatial_pad[1])

        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=self.kernel_size,
            stride=self.stride_t,
            padding=padding,
            dilation=self.dilation_t,
        )

    def __call__(self, hidden_states: mx.array) -> mx.array:
        k_t = self.kernel_size[0]
        if k_t > 1:
            pad_count = (k_t - 1) // 2
            left = hidden_states[:, :1, :, :, :]
            right = hidden_states[:, -1:, :, :, :]
            if pad_count > 1:
                left = mx.repeat(left, pad_count, axis=1)
                right = mx.repeat(right, pad_count, axis=1)
            hidden_states = mx.concatenate([left, hidden_states, right], axis=1)

        b, t_pad, h, w, cin = hidden_states.shape
        s_t, s_h, s_w = self.stride_t
        d_t, d_h, d_w = self.dilation_t
        t_out = (t_pad - (d_t * (k_t - 1) + 1)) // s_t + 1

        # Decompose Conv3d over temporal slices using Metal Conv2d + temporal chunking
        # to avoid MLX Conv3d's large 3D im2col workspace on high-res video tensors.
        elem_budget = b * t_out * h * w * cin
        if elem_budget <= 2_000_000 and k_t == 1 and s_t == 1:
            return self.conv(hidden_states)

        t_chunk = 2 if elem_budget >= 40_000_000 else (4 if elem_budget >= 4_000_000 else t_out)
        weight = self.conv.weight  # [Cout, kT, kH, kW, Cin]
        bias = getattr(self.conv, "bias", None)
        cout = weight.shape[0]

        chunks: list[mx.array] = []
        for t0 in range(0, t_out, t_chunk):
            tc = min(t_chunk, t_out - t0)
            acc = None
            for kt in range(k_t):
                t_start = t0 * s_t + kt * d_t
                t_stop = (t0 + tc) * s_t + kt * d_t
                x_slice = hidden_states[:, t_start:t_stop:s_t, :, :, :]
                x_2d = x_slice.reshape(b * tc, h, w, cin)
                y_2d = mx.conv2d(
                    x_2d,
                    weight[:, kt, :, :, :],
                    stride=(s_h, s_w),
                    padding=self.spatial_pad,
                    dilation=(d_h, d_w),
                )
                acc = y_2d if acc is None else (acc + y_2d)
            if bias is not None:
                acc = acc + bias
            _, h_out, w_out, _ = acc.shape
            yc = acc.reshape(b, tc, h_out, w_out, cout)
            if t_chunk < t_out:
                mx.eval(yc)
            chunks.append(yc)
        return mx.concatenate(chunks, axis=1) if len(chunks) > 1 else chunks[0]


class TurboVAEDCausalDepthwiseSeparableConv3d(nn.Module):
    """Depthwise-separable 3D conv fallback if ``decoder_is_dw_conv`` has True entries."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        stride: int | tuple[int, int, int] = 1,
        dilation: int | tuple[int, int, int] = 1,
        is_causal: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.is_causal = is_causal
        self.kernel_size = (
            kernel_size
            if isinstance(kernel_size, tuple)
            else (kernel_size, kernel_size, kernel_size)
        )
        self.stride = stride if isinstance(stride, tuple) else (stride, stride, stride)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, 1, 1)
        self.spatial_pad = (self.kernel_size[1] // 2, self.kernel_size[2] // 2)

        # Store depthwise kernel in standard Conv3d layout [C_in, kT, kH, kW, 1] for weight parity
        self.depthwise_weight = mx.zeros(
            (in_channels, self.kernel_size[0], self.kernel_size[1], self.kernel_size[2], 1)
        )
        self.depthwise_bias = mx.zeros((in_channels,))
        self.pointwise_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        k_t = self.kernel_size[0]
        if k_t > 1:
            pad_count = (k_t - 1) // 2
            left = mx.repeat(hidden_states[:, :1], pad_count, axis=1)
            right = mx.repeat(hidden_states[:, -1:], pad_count, axis=1)
            hidden_states = mx.concatenate([left, hidden_states, right], axis=1)

        # MLX conv_general allows groups != 1 only in 1D/2D; sum grouped 2D slices over k_t.
        t_pad = hidden_states.shape[1]
        t_out = (t_pad - (self.dilation[0] * (k_t - 1) + 1)) // self.stride[0] + 1
        b = hidden_states.shape[0]
        acc = None
        for kt in range(k_t):
            t_start = kt * self.dilation[0]
            t_stop = t_start + t_out * self.stride[0]
            x_slice = hidden_states[:, t_start : t_stop : self.stride[0], :, :, :]
            _, _, h, w, c = x_slice.shape
            x_2d = x_slice.reshape(b * t_out, h, w, c)
            w_2d = self.depthwise_weight[:, kt, :, :, :]  # [C, kH, kW, 1]
            y_2d = mx.conv_general(
                x_2d,
                w_2d,
                stride=(self.stride[1], self.stride[2]),
                padding=self.spatial_pad,
                kernel_dilation=(self.dilation[1], self.dilation[2]),
                groups=self.in_channels,
            )
            acc = y_2d if acc is None else (acc + y_2d)

        _, h_out, w_out, c_out = acc.shape
        hidden_states = (acc + self.depthwise_bias).reshape(b, t_out, h_out, w_out, c_out)
        return self.pointwise_conv(hidden_states)


class TurboVAEDResNetBlock3d(nn.Module):
    """3D ResNet block with RMSNorm, SiLU (or ReLU when upsampler-modified), and optional shortcut."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        eps: float = 1e-6,
        elementwise_affine: bool = False,
        non_linearity: str = "swish",
        is_causal: bool = False,
        is_upsampler_modified: bool = False,
        is_dw_conv: bool = False,
        dw_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        self.nonlinearity = _get_activation(non_linearity)
        self.replace_nonlinearity = _get_activation("relu")
        self.is_upsampler_modified = is_upsampler_modified

        conv_cls = (
            TurboVAEDCausalDepthwiseSeparableConv3d
            if is_dw_conv
            else TurboVAEDCausalConv3d
        )
        kernel_size = dw_kernel_size if is_dw_conv else 3

        self.norm1 = RMSNormChannelLast(in_channels, eps=1e-8, elementwise_affine=elementwise_affine)
        self.conv1 = conv_cls(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            is_causal=is_causal,
        )
        self.norm2 = RMSNormChannelLast(out_channels, eps=1e-8, elementwise_affine=elementwise_affine)
        self.conv2 = conv_cls(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            is_causal=is_causal,
        )

        self.norm3 = None
        self.conv_shortcut = None
        if in_channels != out_channels:
            self.norm3 = RMSNormChannelLast(
                in_channels, eps=eps, elementwise_affine=elementwise_affine
            )
            self.conv_shortcut = conv_cls(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                is_causal=is_causal,
            )

    def __call__(self, inputs: mx.array) -> mx.array:
        h = self.norm1(inputs)
        h = self.replace_nonlinearity(h) if self.is_upsampler_modified else self.nonlinearity(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = self.nonlinearity(h)
        h = self.conv2(h)

        residual = inputs
        if self.norm3 is not None:
            residual = self.norm3(residual)
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)
        out = h + residual
        if out.size >= 4_000_000:
            mx.eval(out)
        return out


class WanResample(nn.Module):
    """Spatial 2x and optional temporal 2x upsampling block in NDHWC layout."""

    def __init__(self, dim: int, mode: str, upsample_out_dim: int | None = None) -> None:
        super().__init__()
        self.dim = dim
        self.mode = mode
        if upsample_out_dim is None:
            upsample_out_dim = dim // 2

        if mode in ("upsample2d", "upsample3d"):
            # List index 0=WanUpsample2d, index 1=Conv2d matches PyTorch `.resample.1.*` keys
            self.resample = [
                WanUpsample2d(scale_factor=(2, 2)),
                nn.Conv2d(dim, upsample_out_dim, kernel_size=3, padding=1),
            ]
            if mode == "upsample3d":
                self.time_conv = TurboVAEDCausalConv3d(dim, dim * 2, kernel_size=(3, 1, 1))
            else:
                self.time_conv = None
        else:
            self.resample = None
            self.time_conv = None

    def __call__(self, x: mx.array, is_first_chunk: bool = True) -> mx.array:
        b, t, h, w, c = x.shape
        if self.mode == "upsample3d":
            x = self.time_conv(x)
            # PyTorch: rearrange(x, "b (n_split c) t h w -> b c (t n_split) h w", n_split=2)
            x = x.reshape(b, t, h, w, 2, c).transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)
            if is_first_chunk:
                x = x[:, 1:, :, :, :]
            t = x.shape[1]

        if self.resample is not None:
            t_chunk = 4 if (b * t * h * w * c) >= 2_000_000 else t
            if t_chunk >= t:
                x_2d = self.resample[0](x.reshape(b * t, h, w, c))
                x_2d = self.resample[1](x_2d)
                _, h2, w2, c2 = x_2d.shape
                x = x_2d.reshape(b, t, h2, w2, c2)
            else:
                chunks: list[mx.array] = []
                for t0 in range(0, t, t_chunk):
                    tc = min(t_chunk, t - t0)
                    xc_2d = self.resample[0](x[:, t0 : t0 + tc, :, :, :].reshape(b * tc, h, w, c))
                    xc_2d = self.resample[1](xc_2d)
                    _, h2, w2, c2 = xc_2d.shape
                    yc = xc_2d.reshape(b, tc, h2, w2, c2)
                    mx.eval(yc)
                    chunks.append(yc)
                x = mx.concatenate(chunks, axis=1)
        return x


class TurboVAEDMidBlock3d(nn.Module):
    """Middle 3D ResNet stack for TurboVAED."""

    def __init__(
        self,
        in_channels: int,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "swish",
        is_causal: bool = False,
        is_dw_conv: bool = False,
        dw_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.resnets = [
            TurboVAEDResNetBlock3d(
                in_channels=in_channels,
                out_channels=in_channels,
                eps=resnet_eps,
                non_linearity=resnet_act_fn,
                is_causal=is_causal,
                is_dw_conv=is_dw_conv,
                dw_kernel_size=dw_kernel_size,
            )
            for _ in range(num_layers)
        ]

    def __call__(self, hidden_states: mx.array) -> mx.array:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        return hidden_states


class TurboVAEDUpBlock3d(nn.Module):
    """Upsampling stage with optional channel projection, WanResample, and ResNet blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        num_layers: int = 1,
        resnet_eps: float = 1e-6,
        resnet_act_fn: str = "swish",
        spatio_temporal_scale: bool = True,
        is_causal: bool = False,
        is_dw_conv: bool = False,
        dw_kernel_size: int = 3,
        spatio_only: bool = False,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels

        self.conv_in = None
        if in_channels != out_channels:
            self.conv_in = TurboVAEDResNetBlock3d(
                in_channels=in_channels,
                out_channels=out_channels,
                eps=resnet_eps,
                non_linearity=resnet_act_fn,
                is_causal=is_causal,
                is_dw_conv=is_dw_conv,
                dw_kernel_size=dw_kernel_size,
            )

        self.upsamplers = None
        if spatio_temporal_scale:
            self.upsamplers = [
                WanResample(
                    dim=out_channels,
                    mode="upsample2d" if spatio_only else "upsample3d",
                    upsample_out_dim=out_channels,
                )
            ]

        self.resnets = [
            TurboVAEDResNetBlock3d(
                in_channels=out_channels,
                out_channels=out_channels,
                eps=resnet_eps,
                non_linearity=resnet_act_fn,
                is_causal=is_causal,
                is_dw_conv=is_dw_conv,
                dw_kernel_size=dw_kernel_size,
                is_upsampler_modified=spatio_temporal_scale,
            )
            for _ in range(num_layers)
        ]

    def __call__(self, hidden_states: mx.array, is_first_chunk: bool) -> mx.array:
        if self.conv_in is not None:
            hidden_states = self.conv_in(hidden_states)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states, is_first_chunk=is_first_chunk)
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        return hidden_states


class TurboVAEDDecoder3d(nn.Module):
    """3D decoder core running natively in MLX NDHWC layout."""

    def __init__(
        self,
        in_channels: int = 48,
        out_channels: int = 3,
        block_out_channels: tuple[int, ...] = (64, 128, 256, 512),
        spatio_temporal_scaling: tuple[bool, ...] = (False, True, True, True),
        layers_per_block: tuple[int, ...] = (2, 2, 2, 3, 3),
        patch_size: int = 2,
        patch_size_t: int = 1,
        resnet_norm_eps: float = 1e-6,
        is_causal: bool = False,
        decoder_is_dw_conv: tuple[bool, ...] = (False, False, False, False, False),
        decoder_dw_kernel_size: int = 5,
        spatio_only: tuple[bool, ...] = (False, True, False, False),
        use_unpatchify: bool = True,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.out_channels = out_channels
        self.use_unpatchify = use_unpatchify

        rev_channels = tuple(reversed(block_out_channels))
        rev_st_scaling = tuple(reversed(spatio_temporal_scaling))
        rev_layers = tuple(reversed(layers_per_block))
        rev_dw = tuple(reversed(decoder_is_dw_conv))
        rev_spatio_only = tuple(reversed(spatio_only))

        output_channel = rev_channels[0]
        self.conv_in = TurboVAEDCausalConv3d(
            in_channels=in_channels,
            out_channels=output_channel,
            kernel_size=3,
            stride=1,
            is_causal=is_causal,
        )
        self.mid_block = TurboVAEDMidBlock3d(
            in_channels=output_channel,
            num_layers=rev_layers[0],
            resnet_eps=resnet_norm_eps,
            is_causal=is_causal,
            is_dw_conv=rev_dw[0],
            dw_kernel_size=decoder_dw_kernel_size,
        )

        self.up_blocks = []
        for i, block_ch in enumerate(rev_channels):
            input_channel = output_channel
            output_channel = block_ch
            self.up_blocks.append(
                TurboVAEDUpBlock3d(
                    in_channels=input_channel,
                    out_channels=output_channel,
                    num_layers=rev_layers[i + 1],
                    resnet_eps=resnet_norm_eps,
                    spatio_temporal_scale=rev_st_scaling[i],
                    is_causal=is_causal,
                    is_dw_conv=rev_dw[i + 1],
                    dw_kernel_size=decoder_dw_kernel_size,
                    spatio_only=rev_spatio_only[i],
                )
            )

        if self.patch_size != 2:
            raise ValueError(f"Expected patch_size == 2, got {self.patch_size}")

        self.norm_up_1 = None
        self.upsampler2d_1 = None
        if not self.use_unpatchify:
            self.norm_up_1 = RMSNormChannelLast(output_channel, eps=1e-8, elementwise_affine=False)
            self.upsampler2d_1 = TurboVAEDConv2dSplitUpsampler(
                in_channels=output_channel, kernel_size=3, stride=(2, 2)
            )
            output_channel = output_channel // 4

        conv_out_channels = (
            self.out_channels * self.patch_size * self.patch_size
            if self.use_unpatchify
            else self.out_channels
        )
        self.conv_out = TurboVAEDCausalConv3d(
            in_channels=output_channel,
            out_channels=conv_out_channels,
            kernel_size=3,
            stride=1,
            is_causal=is_causal,
        )

    def __call__(self, hidden_states: mx.array, is_first_chunk: bool = True) -> mx.array:
        hidden_states = self.conv_in(hidden_states)
        hidden_states = self.mid_block(hidden_states)
        for up_block in self.up_blocks:
            hidden_states = up_block(hidden_states, is_first_chunk=is_first_chunk)

        if not self.use_unpatchify:
            hidden_states = nn.silu(self.norm_up_1(hidden_states))
            b, t, h, w, c = hidden_states.shape
            hidden_states = self.upsampler2d_1(hidden_states.reshape(b * t, h, w, c))
            _, h2, w2, c2 = hidden_states.shape
            hidden_states = hidden_states.reshape(b, t, h2, w2, c2)

        hidden_states = mx.fast.rms_norm(hidden_states, None, 1e-8)
        hidden_states = nn.silu(hidden_states)
        hidden_states = self.conv_out(hidden_states)

        if self.use_unpatchify:
            hidden_states = turbo_unpatchify_ndhwc(hidden_states, self.patch_size)
        return hidden_states


class _LatentStats:
    """Non-parameter holder so constant normalization buffers stay out of model.parameters()."""

    def __init__(self, mean: mx.array, std: mx.array) -> None:
        self.mean = mean
        self.std = std


class TurboVAED(nn.Module):
    """Pure-MLX distilled TurboVAED video decoder matching ``upstream_ref/inference/model/turbo_vaed.py``."""

    def __init__(self, config: TurboVAEDConfig | None = None, **overrides: Any) -> None:
        super().__init__()
        if config is None:
            config = TurboVAEDConfig.from_dict(overrides) if overrides else TurboVAEDConfig.tiny_shallow_7_7()
        elif overrides:
            merged = {**config.__dict__, **overrides}
            config = TurboVAEDConfig.from_dict(merged)
        self.config = config

        self.decoder = TurboVAEDDecoder3d(
            in_channels=config.latent_channels,
            out_channels=config.out_channels,
            block_out_channels=config.decoder_block_out_channels,
            spatio_temporal_scaling=config.decoder_spatio_temporal_scaling,
            layers_per_block=config.decoder_layers_per_block,
            patch_size=config.patch_size,
            patch_size_t=config.patch_size_t,
            resnet_norm_eps=config.resnet_norm_eps,
            is_causal=config.decoder_causal,
            decoder_is_dw_conv=config.decoder_is_dw_conv,
            decoder_dw_kernel_size=config.decoder_dw_kernel_size,
            spatio_only=config.decoder_spatio_only,
            use_unpatchify=config.use_unpatchify,
        )

        self.first_chunk_size = config.first_chunk_size
        self.step_size = config.step_size
        self.spatial_compression_ratio = config.spatial_compression_ratio
        self.temporal_compression_ratio = config.temporal_compression_ratio
        self.z_dim = config.latent_channels

        self._latent_stats = _LatentStats(
            mean=mx.array(WAN22_LATENT_MEAN[: self.z_dim], dtype=mx.float32),
            std=mx.array(WAN22_LATENT_STD[: self.z_dim], dtype=mx.float32),
        )

    @property
    def mean(self) -> mx.array:
        return self._latent_stats.mean

    @property
    def std(self) -> mx.array:
        return self._latent_stats.std

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | str | Path) -> "TurboVAED":
        cfg = (
            TurboVAEDConfig.from_json(config)
            if isinstance(config, (str, Path))
            else TurboVAEDConfig.from_dict(config)
        )
        return cls(cfg)

    def _decode_window_ndhwc(
        self,
        z_ndhwc: mx.array,
        is_first_chunk: bool,
        tile_hw: tuple[int, int] | None = None,
        tile_overlap: int = 16,
    ) -> mx.array:
        if tile_hw is None:
            return self.decoder(z_ndhwc, is_first_chunk=is_first_chunk)

        tile_h, tile_w = tile_hw
        _, _, latent_h, latent_w, _ = z_ndhwc.shape
        scale = self.spatial_compression_ratio
        rows = []
        for h0 in range(0, latent_h, tile_h):
            h1 = min(h0 + tile_h, latent_h)
            hs = max(0, h0 - tile_overlap)
            he = min(latent_h, h1 + tile_overlap)
            row = []
            for w0 in range(0, latent_w, tile_w):
                w1 = min(w0 + tile_w, latent_w)
                ws = max(0, w0 - tile_overlap)
                we = min(latent_w, w1 + tile_overlap)
                tile = self.decoder(
                    z_ndhwc[:, :, hs:he, ws:we, :],
                    is_first_chunk=is_first_chunk,
                )
                expected_hw = ((he - hs) * scale, (we - ws) * scale)
                if tile.shape[2:4] != expected_hw:
                    raise RuntimeError(
                        f"TurboVAE spatial tiling expected {expected_hw}, got {tile.shape[2:4]}"
                    )
                core = tile[
                    :,
                    :,
                    (h0 - hs) * scale : (h1 - hs) * scale,
                    (w0 - ws) * scale : (w1 - ws) * scale,
                    :,
                ]
                mx.eval(core)
                row.append(core)
            rows.append(mx.concatenate(row, axis=3))
        return mx.concatenate(rows, axis=2)

    def decode(
        self,
        z: mx.array,
        *,
        tile_hw: tuple[int, int] | None = None,
        tile_overlap: int | None = None,
        channels_first: bool = True,
    ) -> mx.array:
        """Decode video latents ``[B, 48, T, H, W]`` -> ``[B, 3, T_out, H_out, W_out]``."""
        if tile_hw is None and tile_overlap is None:
            tile_hw, tile_overlap = _turbo_vae_tile_config()
        elif tile_overlap is None:
            tile_overlap = 16

        z_dtype = z.dtype
        z_ndhwc = z.transpose(0, 2, 3, 4, 1) if channels_first else z

        # Match upstream: z = z / (1.0 / std) + mean in fp32, then cast back to z_dtype
        inv_std = 1.0 / self.std.reshape(1, 1, 1, 1, self.z_dim)
        mean = self.mean.reshape(1, 1, 1, 1, self.z_dim)
        z_ndhwc = (z_ndhwc.astype(mx.float32) / inv_std + mean).astype(z_dtype)

        first_chunk_size = self.first_chunk_size
        step = self.step_size
        num_overlap_pixel_frames = self.temporal_compression_ratio
        num_frames = int(z_ndhwc.shape[1])

        num_padding_frames = 0
        if num_frames < first_chunk_size:
            num_padding_frames = first_chunk_size - num_frames
        elif (num_frames - first_chunk_size) % step != 0:
            num_padding_frames = step - (num_frames - first_chunk_size) % step

        if num_padding_frames > 0:
            pad_tail = mx.repeat(z_ndhwc[:, -1:, :, :, :], num_padding_frames, axis=1)
            z_ndhwc = mx.concatenate([z_ndhwc, pad_tail], axis=1)
            num_frames += num_padding_frames

        out_chunks: list[mx.array] = []
        if num_frames == first_chunk_size:
            out = self._decode_window_ndhwc(
                z_ndhwc, is_first_chunk=True, tile_hw=tile_hw, tile_overlap=tile_overlap
            )
            out_chunks.append(out)
        else:
            out_0 = self._decode_window_ndhwc(
                z_ndhwc[:, 0 : first_chunk_size + 1, :, :, :],
                is_first_chunk=True,
                tile_hw=tile_hw,
                tile_overlap=tile_overlap,
            )
            out_chunks.append(out_0[:, :-num_overlap_pixel_frames, :, :, :])

            for i in range(first_chunk_size, num_frames, step):
                is_last = i + step == num_frames
                left = i - 1
                right = i + step if is_last else i + step + 1
                out_i = self._decode_window_ndhwc(
                    z_ndhwc[:, left:right, :, :, :],
                    is_first_chunk=False,
                    tile_hw=tile_hw,
                    tile_overlap=tile_overlap,
                )
                if is_last:
                    out_i = out_i[:, num_overlap_pixel_frames:, :, :, :]
                else:
                    out_i = out_i[:, num_overlap_pixel_frames:-num_overlap_pixel_frames, :, :, :]
                out_chunks.append(out_i)

        out_ndhwc = mx.concatenate(out_chunks, axis=1) if len(out_chunks) > 1 else out_chunks[0]
        if num_padding_frames > 0:
            trim = num_padding_frames * self.temporal_compression_ratio
            out_ndhwc = out_ndhwc[:, :-trim, :, :, :]

        return out_ndhwc.transpose(0, 4, 1, 2, 3) if channels_first else out_ndhwc

    def __call__(self, z: mx.array, **kwargs: Any) -> mx.array:
        return self.decode(z, **kwargs)


# ---------------------------------------------------------------------------
# PyTorch -> MLX weight conversion utilities
# ---------------------------------------------------------------------------


def convert_turbo_vaed_tensor(
    key: str,
    tensor: np.ndarray | mx.array,
) -> tuple[str, np.ndarray] | None:
    """Convert a single PyTorch TurboVAED state_dict entry to MLX layout.

    - Strips optional ``module.`` prefix.
    - Ignores encoder / distillation-only alignment projection keys.
    - Adds ``decoder.`` prefix if missing.
    - Converts Conv3d ``[C_out, C_in, kT, kH, kW] -> [C_out, kT, kH, kW, C_in]``.
    - Converts Conv2d ``[C_out, C_in, kH, kW] -> [C_out, kH, kW, C_in]``.
    """
    k = key[7:] if key.startswith("module.") else key
    if (
        k.startswith("encoder.")
        or "aligned_feature_projection" in k
        or k in ("mean", "std", "scale")
    ):
        return None
    if not k.startswith("decoder."):
        k = f"decoder.{k}"
    k = k.replace(".resample.layers.1.", ".resample.1.")
    k = k.replace(".depthwise_conv.weight", ".depthwise_weight")
    k = k.replace(".depthwise_conv.bias", ".depthwise_bias")

    arr = np.array(tensor, copy=False) if isinstance(tensor, mx.array) else np.asarray(tensor)
    if arr.ndim == 5:
        arr = np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 4, 1)))
    elif arr.ndim == 4:
        if "norm" in k:
            arr = np.ascontiguousarray(arr.reshape(-1))
        else:
            arr = np.ascontiguousarray(np.transpose(arr, (0, 2, 3, 1)))
    return k, arr


def convert_turbo_vaed_state_dict(
    state_dict: Mapping[str, Any],
    *,
    dtype: mx.Dtype | None = None,
) -> dict[str, mx.array]:
    """Convert a PyTorch TurboVAED state_dict (NumPy/array mapping) to MLX parameter dict."""
    if "ema_state_dict" in state_dict and isinstance(state_dict["ema_state_dict"], Mapping):
        state_dict = state_dict["ema_state_dict"]
    elif "state_dict" in state_dict and isinstance(state_dict["state_dict"], Mapping):
        state_dict = state_dict["state_dict"]

    converted: dict[str, mx.array] = {}
    for raw_k, raw_v in state_dict.items():
        if hasattr(raw_v, "detach"):
            raw_v = raw_v.detach().cpu().numpy()
        mapped = convert_turbo_vaed_tensor(raw_k, raw_v)
        if mapped is None:
            continue
        k, arr = mapped
        mx_arr = mx.array(arr)
        if dtype is not None:
            mx_arr = mx_arr.astype(dtype)
        converted[k] = mx_arr
    return converted


def load_turbo_vaed_weights(
    model: TurboVAED,
    source: str | Path | Mapping[str, Any],
    *,
    dtype: mx.Dtype | None = None,
    strict: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Load converted PyTorch/safetensors TurboVAED weights into ``model``.

    Returns ``(loaded_keys, missing_keys, unexpected_keys)``.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix == ".safetensors":
            from safetensors import safe_open

            raw_dict: dict[str, np.ndarray] = {}
            with safe_open(str(path), framework="numpy") as f:
                for k in f.keys():
                    raw_dict[k] = f.get_tensor(k)
        else:
            try:
                import torch  # Optional; only if loading a raw PyTorch .ckpt/.pth file
            except ImportError as exc:
                raise RuntimeError(
                    f"Loading non-safetensors checkpoint {path} requires torch or pre-conversion to .safetensors"
                ) from exc
            raw_dict = torch.load(str(path), map_location="cpu")
    else:
        raw_dict = source

    converted = convert_turbo_vaed_state_dict(raw_dict, dtype=dtype)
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
    return loaded_keys, missing_keys, unexpected_keys
