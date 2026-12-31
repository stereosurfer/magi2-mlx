"""Pure-MLX full Wan 2.2 VAE Video Decoder (``Wan2_2_VAE`` decoder-only) for MAGI-2.

Zero PyTorch imports. Reuses the zero-PyTorch ``.pth`` zip/pickle loader and
core causal 3D primitives from ``magi2_vae_mlx.wan22_encoder`` (read-only).
"""
from __future__ import annotations

import gc
import io
import json
import struct
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from magi2_vae_mlx.turbo_vaed import WAN22_LATENT_MEAN, WAN22_LATENT_STD
from magi2_vae_mlx.wan22_encoder import (
    CACHE_T,
    AttentionBlock,
    CausalConv3d,
    RMSNormChannelLast,
    ResidualBlock,
    _LatentStats,
    _LazyTorchTensor,
    _LazyTorchUnpickler,
    _ST_DTYPE_INFO,
    _convert_layout_np,
    _materialize_lazy_tensor,
    _numpy_raw_to_mx,
    _unwrap_state_dict,
)


@dataclass(frozen=True)
class Wan22DecoderConfig:
    """Configuration for the full Wan 2.2 3D causal VAE decoder."""

    out_channels: int = 3
    z_dim: int = 48
    dim: int = 256  # upstream WanVAE_ default dec_dim=256 (encoder dim=160)
    dim_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    attn_scales: tuple[float, ...] = ()
    temporal_upsample: tuple[bool, ...] = (True, True, False)
    patch_size: int = 2
    dropout: float = 0.0

    @property
    def spatial_compression_ratio(self) -> int:
        return self.patch_size * (2 ** (len(self.dim_mult) - 1))

    @property
    def temporal_compression_ratio(self) -> int:
        return 2 ** sum(1 for flag in self.temporal_upsample if flag)

    @classmethod
    def wan2_2_vae(cls) -> "Wan22DecoderConfig":
        """Exact decoder configuration of MAGI-2's ``Wan2.2_VAE.pth``."""
        return cls()


def unpatchify_ndhwc(x: mx.array, patch_size: int = 2) -> mx.array:
    """Convert ``[B, T, H, W, C * p * p]`` -> ``[B, T, H * p, W * p, C]``.

    Exact inverse of ``wan22_encoder.patchify_ndhwc`` and NDHWC equivalent of
    ``vae2_2.py:unpatchify`` (``b (c r q) f h w -> b c f (h q) (w r)``).
    """
    if patch_size == 1:
        return x
    if x.ndim != 5:
        raise ValueError(f"Expected 5D NDHWC tensor, got {x.shape}")
    b, t, h, w, cp2 = x.shape
    p = patch_size
    if cp2 % (p * p) != 0:
        raise ValueError(f"Channel dim {cp2} not divisible by patch_size^2={p * p}")
    c = cp2 // (p * p)
    x = x.reshape(b, t, h, w, c, p, p)
    x = x.transpose(0, 1, 2, 6, 3, 5, 4)
    return x.reshape(b, t, h * p, w * p, c)


class FastCausalConv3d(CausalConv3d):
    """``CausalConv3d`` subclass using ``mx.matmul`` for ``(k_t, 1, 1)`` kernels (e.g. ``time_conv``)."""

    def __call__(self, x: mx.array, cache_x: mx.array | None = None) -> mx.array:
        k_t, k_h, k_w = self.kernel_size
        s_t, s_h, s_w = self.stride
        pad_h, pad_w = self.padding[1], self.padding[2]
        if not (k_h == 1 and k_w == 1 and s_h == 1 and s_w == 1 and pad_h == 0 and pad_w == 0):
            return super().__call__(x, cache_x=cache_x)

        pad_t_front = 2 * self.padding[0]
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

        if k_t == 1 and s_t == 1:
            y = mx.matmul(x, weight[:, 0, 0, 0, :].T)
            return y + bias if bias is not None else y

        b, t_pad, h, w, cin = x.shape
        t_out = (t_pad - k_t) // s_t + 1
        elem_budget = b * t_out * h * w * cin
        t_chunk = 1 if elem_budget >= 160_000_000 else (2 if elem_budget >= 40_000_000 else t_out)

        chunks: list[mx.array] = []
        for t0 in range(0, t_out, t_chunk):
            tc = min(t_chunk, t_out - t0)
            acc = None
            for kt in range(k_t):
                t_start = t0 * s_t + kt
                t_stop = (t0 + tc) * s_t + kt
                x_slice = x[:, t_start:t_stop:s_t, :, :, :]
                y_kt = mx.matmul(x_slice, weight[:, kt, 0, 0, :].T)
                acc = y_kt if acc is None else (acc + y_kt)
            if bias is not None:
                acc = acc + bias
            if t_chunk < t_out:
                mx.eval(acc)
            chunks.append(acc)
        return mx.concatenate(chunks, axis=1) if len(chunks) > 1 else chunks[0]


class NearestUpsample2x(nn.Module):
    """Exact 2x nearest-neighbor spatial upsample matching PyTorch ``mode='nearest-exact'`` in NHWC."""

    def __call__(self, x: mx.array) -> mx.array:
        return mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)


class DecoderResample(nn.Module):
    """Spatial 2x and optional causal temporal 2x upsampling block in NDHWC layout."""

    def __init__(self, dim: int, mode: str) -> None:
        super().__init__()
        if mode not in ("none", "upsample2d", "upsample3d"):
            raise ValueError(f"Unsupported decoder Resample mode: {mode!r}")
        self.dim = dim
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = [
                NearestUpsample2x(),
                nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1),
            ]
        else:
            self.resample = None
        if mode == "upsample3d":
            self.time_conv = FastCausalConv3d(
                dim, dim * 2, kernel_size=(3, 1, 1), stride=(1, 1, 1), padding=(1, 0, 0)
            )
        else:
            self.time_conv = None

    def __call__(
        self,
        x: mx.array,
        feat_cache: list[mx.array | str | None] | None = None,
        feat_idx: list[int] | None = None,
    ) -> mx.array:
        b, t, h, w, c = x.shape
        if self.mode == "upsample3d" and feat_cache is not None:
            if feat_idx is None:
                raise ValueError("feat_idx must be provided when feat_cache is used")
            idx = feat_idx[0]
            cached = feat_cache[idx]
            if cached is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                is_rep = isinstance(cached, str) and cached == "Rep"
                cache_x = x[:, -CACHE_T:, :, :, :]
                if int(cache_x.shape[1]) < CACHE_T and not is_rep:
                    cache_x = mx.concatenate([cached[:, -1:, :, :, :], cache_x], axis=1)
                elif int(cache_x.shape[1]) < CACHE_T and is_rep:
                    cache_x = mx.concatenate([mx.zeros_like(cache_x), cache_x], axis=1)
                if is_rep:
                    x = self.time_conv(x)
                else:
                    x = self.time_conv(x, cached)
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                # PyTorch: reshape(b, 2, c, t, h, w) -> stack(([:,0], [:,1]), dim=3) -> reshape(b, c, t*2, h, w)
                x = x.reshape(b, t, h, w, 2, c).transpose(0, 1, 4, 2, 3, 5).reshape(b, t * 2, h, w, c)

        t = int(x.shape[1])
        if self.resample is not None:
            x_2d = x.reshape(b * t, h, w, c)
            x_2d = self.resample[0](x_2d)
            x_2d = self.resample[1](x_2d)
            _, h2, w2, c2 = x_2d.shape
            x = x_2d.reshape(b, t, h2, w2, c2)
        return x


class DupUp3D(nn.Module):
    """3D repeat-interleave upsampling shortcut matching ``vae2_2.DupUp3D`` in NDHWC layout."""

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
        if (out_channels * self.factor) % in_channels != 0:
            raise ValueError(
                f"out_channels * factor ({out_channels * self.factor}) must be divisible by "
                f"in_channels ({in_channels})"
            )
        self.repeats = (out_channels * self.factor) // in_channels

    def __call__(self, x: mx.array, first_chunk: bool = False) -> mx.array:
        b, t, h, w, _ = x.shape
        x = mx.repeat(x, self.repeats, axis=-1)
        x = x.reshape(b, t, h, w, self.out_channels, self.factor_t, self.factor_s, self.factor_s)
        x = x.transpose(0, 1, 5, 2, 6, 3, 7, 4)
        x = x.reshape(b, t * self.factor_t, h * self.factor_s, w * self.factor_s, self.out_channels)
        if first_chunk and self.factor_t > 1:
            x = x[:, self.factor_t - 1 :, :, :, :]
        return x


class UpResidualBlock(nn.Module):
    """Decoder upsampling stage matching ``vae2_2.UpResidualBlock``."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        dropout: float,
        mult: int,
        temporal_upsample: bool = False,
        up_flag: bool = False,
    ) -> None:
        super().__init__()
        if up_flag:
            self.avg_shortcut = DupUp3D(
                in_dim,
                out_dim,
                factor_t=2 if temporal_upsample else 1,
                factor_s=2,
            )
        else:
            self.avg_shortcut = None

        upsamples: list[nn.Module] = []
        cur_dim = in_dim
        for _ in range(mult):
            upsamples.append(ResidualBlock(cur_dim, out_dim, dropout))
            cur_dim = out_dim
        if up_flag:
            mode = "upsample3d" if temporal_upsample else "upsample2d"
            upsamples.append(DecoderResample(out_dim, mode=mode))
        self.upsamples = upsamples

    def __call__(
        self,
        x: mx.array,
        feat_cache: list[mx.array | str | None] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
    ) -> mx.array:
        x_main = x
        for module in self.upsamples:
            x_main = module(x_main, feat_cache, feat_idx)
        if self.avg_shortcut is not None:
            return x_main + self.avg_shortcut(x, first_chunk=first_chunk)
        return x_main


class Decoder3d(nn.Module):
    """Wan 2.2 3D causal decoder backbone matching ``vae2_2.Decoder3d``."""

    def __init__(
        self,
        dim: int = 256,
        z_dim: int = 48,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        attn_scales: tuple[float, ...] = (),
        temporal_upsample: tuple[bool, ...] = (True, True, False),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.z_dim = z_dim
        self.dim_mult = tuple(dim_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_scales = tuple(attn_scales)
        self.temporal_upsample = tuple(temporal_upsample)

        dims = [dim * u for u in (self.dim_mult[-1],) + self.dim_mult[::-1]]
        self.conv1 = CausalConv3d(z_dim, dims[0], 3, padding=1)

        self.middle = [
            ResidualBlock(dims[0], dims[0], dropout),
            AttentionBlock(dims[0]),
            ResidualBlock(dims[0], dims[0], dropout),
        ]

        upsamples: list[UpResidualBlock] = []
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            t_up_flag = self.temporal_upsample[i] if i < len(self.temporal_upsample) else False
            upsamples.append(
                UpResidualBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    dropout=dropout,
                    mult=num_res_blocks + 1,
                    temporal_upsample=t_up_flag,
                    up_flag=i != len(self.dim_mult) - 1,
                )
            )
        self.upsamples = upsamples

        out_dim = dims[-1]
        self.head = [
            RMSNormChannelLast(out_dim),
            nn.SiLU(),
            CausalConv3d(out_dim, 12, 3, padding=1),
        ]

    def __call__(
        self,
        x: mx.array,
        feat_cache: list[mx.array | str | None] | None = None,
        feat_idx: list[int] | None = None,
        first_chunk: bool = False,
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

        for layer in self.middle:
            if isinstance(layer, ResidualBlock):
                x = layer(x, feat_cache, feat_idx)
            else:
                x = layer(x)

        for layer in self.upsamples:
            x = layer(x, feat_cache, feat_idx, first_chunk=first_chunk)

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


def _count_cached_decoder_slots(decoder: Decoder3d) -> int:
    """Count exact feature-cache slots consumed by ``Decoder3d``."""
    count = 1  # decoder.conv1
    count += 4  # middle[0] (2) + middle[2] (2)
    for up in decoder.upsamples:
        for mod in up.upsamples:
            if isinstance(mod, ResidualBlock):
                count += 2
            elif isinstance(mod, DecoderResample) and mod.mode == "upsample3d":
                count += 1
    count += 1  # head[2]
    return count


class Wan22Decoder(nn.Module):
    """Pure-MLX decoder-only port of ``Wan2_2_VAE`` (``denorm -> conv2 -> Decoder3d -> unpatchify``)."""

    def __init__(self, config: Wan22DecoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or Wan22DecoderConfig.wan2_2_vae()
        self.z_dim = self.config.z_dim
        self.conv2 = FastCausalConv3d(self.config.z_dim, self.config.z_dim, 1)
        self.decoder = Decoder3d(
            dim=self.config.dim,
            z_dim=self.config.z_dim,
            dim_mult=self.config.dim_mult,
            num_res_blocks=self.config.num_res_blocks,
            attn_scales=self.config.attn_scales,
            temporal_upsample=self.config.temporal_upsample,
            dropout=self.config.dropout,
        )
        self._num_cached_slots = _count_cached_decoder_slots(self.decoder)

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
        self.load_report: dict[str, int] | None = None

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
        config: Wan22DecoderConfig | None = None,
        dtype: mx.Dtype | None = mx.float32,
        strict: bool = True,
    ) -> "Wan22Decoder":
        """Instantiate ``Wan22Decoder`` and load decoder-only weights from ``.pth`` or ``.safetensors``."""
        model = cls(config=config)
        loaded, missing, unexpected = load_wan22_decoder_weights(
            model, checkpoint_path, dtype=dtype, strict=strict
        )
        model.load_report = {
            "loaded": len(loaded),
            "missing": len(missing),
            "unexpected": len(unexpected),
        }
        return model

    def decode(
        self,
        z: mx.array,
        *,
        channels_first: bool = True,
        denormalize: bool = True,
        clamp: bool = True,
        output_float32: bool = True,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> mx.array:
        """Decode latents ``[B, z_dim, T_lat, H_lat, W_lat]`` (or NDHWC) -> ``[B, 3, T_out, H_out, W_out]``."""
        x = z.transpose(0, 2, 3, 4, 1) if channels_first else z
        if denormalize:
            mean = self.mean.reshape(1, 1, 1, 1, self.z_dim)
            inv_std = 1.0 / self.std.reshape(1, 1, 1, 1, self.z_dim)
            x = x.astype(mx.float32) / inv_std + mean

        weight_dtype = self.conv2.weight.dtype
        if x.dtype != weight_dtype:
            x = x.astype(weight_dtype)

        x = self.conv2(x)
        mx.eval(x)

        t_lat = int(x.shape[1])
        if t_lat < 1:
            raise ValueError(f"Expected latent temporal length >= 1, got {t_lat}")
        feat_cache: list[mx.array | str | None] = [None] * self._num_cached_slots

        out_chunks: list[mx.array] = []
        for i in range(t_lat):
            feat_idx = [0]
            out_i = self.decoder(
                x[:, i : i + 1, :, :, :],
                feat_cache=feat_cache,
                feat_idx=feat_idx,
                first_chunk=(i == 0),
            )
            cache_arrays = [c for c in feat_cache if isinstance(c, mx.array)]
            mx.eval(out_i, *cache_arrays)
            out_chunks.append(out_i)
            if progress_cb is not None:
                progress_cb(i + 1, t_lat)

        out = mx.concatenate(out_chunks, axis=1) if len(out_chunks) > 1 else out_chunks[0]
        out = unpatchify_ndhwc(out, patch_size=self.config.patch_size)
        if output_float32 and out.dtype != mx.float32:
            out = out.astype(mx.float32)
        if clamp:
            out = mx.clip(out, -1.0, 1.0)
        return out.transpose(0, 4, 1, 2, 3) if channels_first else out

    def __call__(self, z: mx.array, **kwargs: Any) -> mx.array:
        return self.decode(z, **kwargs)


# ---------------------------------------------------------------------------
# Decoder-only zero-PyTorch .pth / .safetensors loader
# ---------------------------------------------------------------------------


def normalize_wan22_decoder_key(raw_key: str) -> str | None:
    """Strip wrapper prefixes and keep only ``decoder.*`` / ``conv2.*`` keys."""
    k = raw_key
    while True:
        if k.startswith("module."):
            k = k[len("module.") :]
        elif k.startswith("vae."):
            k = k[len("vae.") :]
        else:
            break
    if k.startswith("decoder.") or k.startswith("conv2."):
        return k
    return None


def _load_decoder_tensors_from_pth_zip(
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
            norm_k = normalize_wan22_decoder_key(raw_k)
            if norm_k is None:
                continue
            if not isinstance(raw_v, _LazyTorchTensor):
                raise TypeError(f"Expected tensor for key {raw_k!r}, got {type(raw_v).__name__}")
            arr, dtype_name = _materialize_lazy_tensor(zf, prefix, raw_v)
            arr = _convert_layout_np(norm_k, arr)
            converted[norm_k] = _numpy_raw_to_mx(arr, dtype_name, dtype)
    gc.collect()
    return converted


def _load_decoder_tensors_from_safetensors(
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
            norm_k = normalize_wan22_decoder_key(raw_k)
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


def convert_wan22_decoder_state_dict(
    state_dict: Mapping[str, Any],
    *,
    dtype: mx.Dtype | None = None,
) -> dict[str, mx.array]:
    """Convert an in-memory NumPy/MLX mapping to decoder-only MLX weights (zero PyTorch)."""
    sd = _unwrap_state_dict(state_dict)
    converted: dict[str, mx.array] = {}
    for raw_k, raw_v in sd.items():
        norm_k = normalize_wan22_decoder_key(raw_k)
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
        arr = _convert_layout_np(norm_k, np.asarray(raw_v))
        converted[norm_k] = _numpy_raw_to_mx(arr, str(arr.dtype), dtype)
    return converted


def load_wan22_decoder_weights(
    model: Wan22Decoder,
    source: str | Path | Mapping[str, Any],
    *,
    dtype: mx.Dtype | None = None,
    strict: bool = True,
) -> tuple[list[str], list[str], list[str]]:
    """Load decoder-only weights from ``.pth`` zip or ``.safetensors`` into ``model``.

    Encoder and ``conv1`` keys are filtered out before reading tensor payloads.
    Returns ``(loaded_keys, missing_keys, unexpected_keys)``.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix == ".safetensors":
            converted = _load_decoder_tensors_from_safetensors(path, dtype=dtype)
        elif zipfile.is_zipfile(path):
            converted = _load_decoder_tensors_from_pth_zip(path, dtype=dtype)
        else:
            raise RuntimeError(
                f"Expected zipfile PyTorch .pth or .safetensors checkpoint for zero-PyTorch load: {path}"
            )
    else:
        converted = convert_wan22_decoder_state_dict(source, dtype=dtype)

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
            f"Strict decoder load failed: missing={len(missing_keys)} ({missing_keys[:5]}), "
            f"unexpected={len(unexpected_keys)} ({unexpected_keys[:5]})"
        )
    if updates:
        model.update(tree_unflatten(updates))
        mx.eval(model.parameters())
    return loaded_keys, missing_keys, unexpected_keys


__all__ = [
    "Decoder3d",
    "DecoderResample",
    "DupUp3D",
    "FastCausalConv3d",
    "NearestUpsample2x",
    "UpResidualBlock",
    "Wan22Decoder",
    "Wan22DecoderConfig",
    "load_wan22_decoder_weights",
    "normalize_wan22_decoder_key",
    "unpatchify_ndhwc",
]
