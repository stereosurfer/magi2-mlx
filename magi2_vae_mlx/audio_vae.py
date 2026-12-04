"""Pure-MLX Oobleck Autoencoder (Stable Audio Open 1.0 AudioVAE) for MAGI-2."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from .audio_post import resample_audio_sinc

SA_RESCALE_MEAN: tuple[float, ...] = (0.0,)
SA_RESCALE_STD: tuple[float, ...] = (1.0,)

_DECODER_TRANSPOSE_CONV_RE = re.compile(r"^decoder\.layers\.\d+\.layers\.1\.weight$")


@dataclass(frozen=True)
class AudioVAEConfig:
    """Stable Audio Open 1.0 Oobleck Autoencoder configuration."""

    sample_rate: int = 44100
    downsampling_ratio: int = 2048
    io_channels: int = 2
    in_channels: int = 2
    out_channels: int = 2
    latent_dim: int = 64
    encoder_latent_dim: int = 128
    channels: int = 128
    c_mults: tuple[int, ...] = (1, 2, 4, 8, 16)
    strides: tuple[int, ...] = (2, 4, 4, 8, 8)
    use_snake: bool = True
    use_nearest_upsample: bool = False
    final_tanh: bool = False
    soft_clip: bool = False
    use_bottleneck: bool = True
    rescale_mean: tuple[float, ...] = SA_RESCALE_MEAN
    rescale_std: tuple[float, ...] = SA_RESCALE_STD

    @classmethod
    def stable_audio_open_1_0(cls) -> "AudioVAEConfig":
        return cls()

    @classmethod
    def from_model_config(cls, config_or_path: Mapping[str, Any] | str | Path) -> "AudioVAEConfig":
        """Parse Stable Audio Open ``model_config.json`` or standalone autoencoder config."""
        if isinstance(config_or_path, (str, Path)):
            with Path(config_or_path).open("r", encoding="utf-8") as f:
                raw = json.load(f)
        else:
            raw = config_or_path

        sample_rate = int(raw.get("sample_rate", 44100))
        if raw.get("model_type") == "autoencoder":
            ae = raw["model"]
        elif "model" in raw and "pretransform" in raw["model"]:
            ae = raw["model"]["pretransform"]["config"]
        else:
            ae = raw

        enc_cfg = ae.get("encoder", {}).get("config", {})
        dec_cfg = ae.get("decoder", {}).get("config", {})
        latent_dim = int(ae.get("latent_dim", dec_cfg.get("latent_dim", 64)))
        has_bottleneck = ae.get("bottleneck") is not None
        enc_latent_dim = int(
            enc_cfg.get("latent_dim", latent_dim * 2 if has_bottleneck else latent_dim)
        )
        io_channels = int(ae.get("io_channels", 2))

        return cls(
            sample_rate=sample_rate,
            downsampling_ratio=int(ae.get("downsampling_ratio", 2048)),
            io_channels=io_channels,
            in_channels=int(ae.get("in_channels") or enc_cfg.get("in_channels", io_channels)),
            out_channels=int(ae.get("out_channels") or dec_cfg.get("out_channels", io_channels)),
            latent_dim=latent_dim,
            encoder_latent_dim=enc_latent_dim,
            channels=int(dec_cfg.get("channels", enc_cfg.get("channels", 128))),
            c_mults=tuple(dec_cfg.get("c_mults", enc_cfg.get("c_mults", (1, 2, 4, 8, 16)))),
            strides=tuple(dec_cfg.get("strides", enc_cfg.get("strides", (2, 4, 4, 8, 8)))),
            use_snake=bool(dec_cfg.get("use_snake", enc_cfg.get("use_snake", True))),
            use_nearest_upsample=bool(dec_cfg.get("use_nearest_upsample", False)),
            final_tanh=bool(dec_cfg.get("final_tanh", False)),
            soft_clip=bool(dec_cfg.get("soft_clip", False)),
            use_bottleneck=has_bottleneck,
        )


@mx.compile
def _snake_beta_compiled(x: mx.array, alpha: mx.array, beta: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    af = alpha.astype(mx.float32)
    bf = beta.astype(mx.float32)
    y = xf + (1.0 / (bf + 1e-9)) * mx.square(mx.sin(xf * af))
    return y.astype(x.dtype)


@mx.compile
def _snake_beta_log_compiled(x: mx.array, log_alpha: mx.array, log_beta: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    af = mx.exp(log_alpha.astype(mx.float32))
    bf = mx.exp(log_beta.astype(mx.float32))
    y = xf + (1.0 / (bf + 1e-9)) * mx.square(mx.sin(xf * af))
    return y.astype(x.dtype)


class SnakeBeta(nn.Module):
    """Channel-last SnakeBeta activation: ``x + (1 / (beta + 1e-9)) * sin(x * alpha)^2``."""

    def __init__(
        self,
        in_features: int,
        alpha: float = 1.0,
        alpha_logscale: bool = True,
    ) -> None:
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.alpha = mx.zeros((in_features,), dtype=mx.float32) * alpha
        self.beta = mx.zeros((in_features,), dtype=mx.float32) * alpha

    def __call__(self, x: mx.array) -> mx.array:
        if self.alpha_logscale:
            return _snake_beta_log_compiled(x, self.alpha, self.beta)
        return _snake_beta_compiled(x, self.alpha, self.beta)


class IdentityModule(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        return x


class TanhModule(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        return mx.tanh(x)


def _get_activation(
    activation: Literal["elu", "snake", "none"],
    channels: int | None = None,
) -> nn.Module:
    if activation == "elu":
        return nn.ELU()
    if activation == "snake":
        if channels is None:
            raise ValueError("channels must be specified for snake activation")
        return SnakeBeta(channels)
    if activation == "none":
        return IdentityModule()
    raise ValueError(f"Unknown activation {activation!r}")


class NearestUpsample1d(nn.Module):
    """1D nearest-neighbor upsampling on NLC ``[B, L, C]``."""

    def __init__(self, scale_factor: int) -> None:
        super().__init__()
        self.scale_factor = int(scale_factor)

    def __call__(self, x: mx.array) -> mx.array:
        b, length, c = x.shape
        x = mx.broadcast_to(x[:, :, None, :], (b, length, self.scale_factor, c))
        return x.reshape(b, length * self.scale_factor, c)


class SamePadConv1d(nn.Module):
    """Conv1d with PyTorch ``padding='same'`` semantics for even/odd kernels in NLC layout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        total_pad = max(kernel_size - 1, 0)
        self.pad_left = total_pad // 2
        self.pad_right = total_pad - self.pad_left
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0, bias=bias
        )

    def __call__(self, x: mx.array) -> mx.array:
        if self.pad_left > 0 or self.pad_right > 0:
            x = mx.pad(x, [(0, 0), (self.pad_left, self.pad_right), (0, 0)])
        return self.conv(x)


class VAEBottleneck(nn.Module):
    """Diagonal Gaussian VAE bottleneck operating in channel-last NLC ``[B, L, 2*D]``."""

    def encode(
        self,
        x: mx.array,
        return_info: bool = False,
        deterministic: bool = False,
    ) -> mx.array | tuple[mx.array, dict[str, mx.array]]:
        mean, scale = mx.split(x, 2, axis=-1)
        stdev = nn.softplus(scale) + 1e-4
        var = stdev * stdev
        logvar = mx.log(var)
        noise = mx.zeros_like(mean) if deterministic else mx.random.normal(mean.shape, dtype=mean.dtype)
        latents = noise * stdev + mean
        kl = mx.mean(mx.sum(mean * mean + var - logvar - 1.0, axis=-1))
        if return_info:
            return latents, {"kl": kl}
        return latents

    def decode(self, x: mx.array) -> mx.array:
        return x


class ResidualUnit(nn.Module):
    """Dilated Conv1d residual unit (NLC layout) matching ``sa_audio_vae.py:ResidualUnit``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dilation: int,
        use_snake: bool = False,
    ) -> None:
        super().__init__()
        padding = (dilation * (7 - 1)) // 2
        act = "snake" if use_snake else "elu"
        self.layers = [
            _get_activation(act, channels=out_channels),
            nn.Conv1d(in_channels, out_channels, kernel_size=7, dilation=dilation, padding=padding),
            _get_activation(act, channels=out_channels),
            nn.Conv1d(out_channels, out_channels, kernel_size=1),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        h = x
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if h.shape[1] >= 128_000 and idx == 1:
                mx.eval(h)
        out = h + x
        if out.shape[1] >= 16_000:
            mx.eval(out)
        return out


class EncoderBlock(nn.Module):
    """Oobleck encoder downsampling stage (dilations 1, 3, 9 + strided Conv1d)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        use_snake: bool = False,
    ) -> None:
        super().__init__()
        act = "snake" if use_snake else "elu"
        self.layers = [
            ResidualUnit(in_channels, in_channels, 1, use_snake=use_snake),
            ResidualUnit(in_channels, in_channels, 3, use_snake=use_snake),
            ResidualUnit(in_channels, in_channels, 9, use_snake=use_snake),
            _get_activation(act, channels=in_channels),
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
            if x.shape[1] >= 16_000:
                mx.eval(x)
        return x


class DecoderBlock(nn.Module):
    """Oobleck decoder upsampling stage (Snake/ELU + ConvTranspose1d + dilations 1, 3, 9)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int,
        use_snake: bool = False,
        use_nearest_upsample: bool = False,
    ) -> None:
        super().__init__()
        act = "snake" if use_snake else "elu"
        if use_nearest_upsample:
            upsample: Any = [
                NearestUpsample1d(stride),
                SamePadConv1d(in_channels, out_channels, kernel_size=2 * stride, stride=1, bias=False),
            ]
        else:
            upsample = nn.ConvTranspose1d(
                in_channels,
                out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            )
        self.layers = [
            _get_activation(act, channels=in_channels),
            upsample,
            ResidualUnit(out_channels, out_channels, 1, use_snake=use_snake),
            ResidualUnit(out_channels, out_channels, 3, use_snake=use_snake),
            ResidualUnit(out_channels, out_channels, 9, use_snake=use_snake),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for idx, layer in enumerate(self.layers):
            if isinstance(layer, list):
                for sub in layer:
                    x = sub(x)
            else:
                x = layer(x)
            if idx == 1 and x.shape[1] >= 16_000:
                mx.eval(x)
        return x


class OobleckEncoder(nn.Module):
    """Oobleck 1D convolutional encoder operating in NLC ``[B, L, C]``."""

    def __init__(
        self,
        in_channels: int = 2,
        channels: int = 128,
        latent_dim: int = 128,
        c_mults: tuple[int, ...] | list[int] = (1, 2, 4, 8, 16),
        strides: tuple[int, ...] | list[int] = (2, 4, 4, 8, 8),
        use_snake: bool = True,
    ) -> None:
        super().__init__()
        mults = [1] + list(c_mults)
        layers: list[nn.Module] = [nn.Conv1d(in_channels, mults[0] * channels, kernel_size=7, padding=3)]
        for i in range(len(mults) - 1):
            layers.append(
                EncoderBlock(
                    mults[i] * channels,
                    mults[i + 1] * channels,
                    int(strides[i]),
                    use_snake=use_snake,
                )
            )
        act = "snake" if use_snake else "elu"
        layers.extend(
            [
                _get_activation(act, channels=mults[-1] * channels),
                nn.Conv1d(mults[-1] * channels, latent_dim, kernel_size=3, padding=1),
            ]
        )
        self.layers = layers

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
            if x.shape[1] >= 16_000:
                mx.eval(x)
        return x


class OobleckDecoder(nn.Module):
    """Oobleck 1D convolutional decoder operating in NLC ``[B, L, C]``."""

    def __init__(
        self,
        out_channels: int = 2,
        channels: int = 128,
        latent_dim: int = 64,
        c_mults: tuple[int, ...] | list[int] = (1, 2, 4, 8, 16),
        strides: tuple[int, ...] | list[int] = (2, 4, 4, 8, 8),
        use_snake: bool = True,
        use_nearest_upsample: bool = False,
        final_tanh: bool = False,
    ) -> None:
        super().__init__()
        mults = [1] + list(c_mults)
        layers: list[nn.Module] = [
            nn.Conv1d(latent_dim, mults[-1] * channels, kernel_size=7, padding=3)
        ]
        for i in range(len(mults) - 1, 0, -1):
            layers.append(
                DecoderBlock(
                    mults[i] * channels,
                    mults[i - 1] * channels,
                    int(strides[i - 1]),
                    use_snake=use_snake,
                    use_nearest_upsample=use_nearest_upsample,
                )
            )
        act = "snake" if use_snake else "elu"
        layers.extend(
            [
                _get_activation(act, channels=mults[0] * channels),
                nn.Conv1d(mults[0] * channels, out_channels, kernel_size=7, padding=3, bias=False),
                TanhModule() if final_tanh else IdentityModule(),
            ]
        )
        self.downsampling_ratio = math.prod(int(s) for s in strides)
        self.layers = layers

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
            if x.shape[1] >= 16_000:
                mx.eval(x)
        return x

    def decode_chunked(
        self,
        z: mx.array,
        *,
        chunk: int = 64,
        halo: int = 24,
    ) -> mx.array:
        """Decode ``[B, L, C]`` latents using fixed-width overlapping sliding windows."""
        if chunk <= 0:
            raise ValueError(f"chunk must be positive, got {chunk}")
        if halo < 0:
            raise ValueError(f"halo must be non-negative, got {halo}")
        L = int(z.shape[1])
        win = min(L, int(chunk) + 2 * int(halo))
        if L <= win:
            out = self(z)
            mx.eval(out)
            return out

        ratio = self.downsampling_ratio
        pieces: list[mx.array] = []
        for s0 in range(0, L, chunk):
            s1 = min(s0 + chunk, L)
            a0 = min(max(0, s0 - halo), L - win)
            a1 = a0 + win
            w_out = self(z[:, a0:a1, :])
            crop0 = (s0 - a0) * ratio
            crop1 = (s1 - a0) * ratio
            part = w_out[:, crop0:crop1, :]
            mx.eval(part)
            pieces.append(part)
        out = pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=1)
        mx.eval(out)
        return out


class AudioAutoencoder(nn.Module):
    """Pure-MLX Stable Audio Open Oobleck Autoencoder."""

    def __init__(
        self,
        config: AudioVAEConfig | None = None,
        *,
        include_encoder: bool = True,
    ) -> None:
        super().__init__()
        cfg = config or AudioVAEConfig.stable_audio_open_1_0()
        self.config = cfg
        self.downsampling_ratio = cfg.downsampling_ratio
        self.sample_rate = cfg.sample_rate
        self.latent_dim = cfg.latent_dim
        self.io_channels = cfg.io_channels
        self.in_channels = cfg.in_channels
        self.out_channels = cfg.out_channels
        self.soft_clip = cfg.soft_clip

        self.bottleneck = VAEBottleneck() if cfg.use_bottleneck else None
        self.encoder = (
            OobleckEncoder(
                in_channels=cfg.in_channels,
                channels=cfg.channels,
                latent_dim=cfg.encoder_latent_dim,
                c_mults=cfg.c_mults,
                strides=cfg.strides,
                use_snake=cfg.use_snake,
            )
            if include_encoder
            else None
        )
        self.decoder = OobleckDecoder(
            out_channels=cfg.out_channels,
            channels=cfg.channels,
            latent_dim=cfg.latent_dim,
            c_mults=cfg.c_mults,
            strides=cfg.strides,
            use_snake=cfg.use_snake,
            use_nearest_upsample=cfg.use_nearest_upsample,
            final_tanh=cfg.final_tanh,
        )

    def encode(
        self,
        audio: mx.array,
        *,
        skip_bottleneck: bool = False,
        return_info: bool = False,
        channels_first: bool = True,
        deterministic: bool = False,
    ) -> mx.array | tuple[mx.array, dict[str, Any]]:
        if self.encoder is None:
            raise RuntimeError("AudioAutoencoder was constructed with include_encoder=False")
        x_nlc = audio.transpose(0, 2, 1) if channels_first else audio
        latents = self.encoder(x_nlc)
        info: dict[str, Any] = {
            "pre_bottleneck_latents": latents.transpose(0, 2, 1) if channels_first else latents
        }
        if self.bottleneck is not None and not skip_bottleneck:
            latents, bottleneck_info = self.bottleneck.encode(
                latents, return_info=True, deterministic=deterministic
            )
            info.update(bottleneck_info)
        out = latents.transpose(0, 2, 1) if channels_first else latents
        if return_info:
            return out, info
        return out

    def decode(
        self,
        latents: mx.array,
        *,
        skip_bottleneck: bool = False,
        channels_first: bool = True,
    ) -> mx.array:
        x_nlc = latents.transpose(0, 2, 1) if channels_first else latents
        if self.bottleneck is not None and not skip_bottleneck:
            x_nlc = self.bottleneck.decode(x_nlc)
        decoded = self.decoder(x_nlc)
        if self.soft_clip:
            decoded = mx.tanh(decoded)
        return decoded.transpose(0, 2, 1) if channels_first else decoded

    def decode_chunked(
        self,
        z: mx.array,
        *,
        skip_bottleneck: bool = False,
        channels_first: bool = True,
        chunk: int = 64,
        halo: int = 24,
    ) -> mx.array:
        x_nlc = z.transpose(0, 2, 1) if channels_first else z
        if self.bottleneck is not None and not skip_bottleneck:
            x_nlc = self.bottleneck.decode(x_nlc)
        decoded = self.decoder.decode_chunked(x_nlc, chunk=chunk, halo=halo)
        if self.soft_clip:
            decoded = mx.tanh(decoded)
        return decoded.transpose(0, 2, 1) if channels_first else decoded

    def __call__(self, latents: mx.array, **kwargs: Any) -> mx.array:
        return self.decode(latents, **kwargs)


class _RescaleStats:
    """Non-parameter holder so rescale constants stay out of model.parameters()."""

    def __init__(self, mean: mx.array, std: mx.array) -> None:
        self.mean = mean
        self.std = std


class AudioVAE(nn.Module):
    """MAGI-2 audio decoder wrapper matching ``upstream_ref/inference/pipeline/audio_decoder.py``."""

    def __init__(
        self,
        config: AudioVAEConfig | None = None,
        *,
        include_encoder: bool = True,
    ) -> None:
        super().__init__()
        cfg = config or AudioVAEConfig.stable_audio_open_1_0()
        self.config = cfg
        self.sample_rate = cfg.sample_rate
        self.downsampling_ratio = cfg.downsampling_ratio
        self.vae_model = AudioAutoencoder(cfg, include_encoder=include_encoder)
        self._rescale_stats = _RescaleStats(
            mean=mx.array(cfg.rescale_mean, dtype=mx.float32),
            std=mx.array(cfg.rescale_std, dtype=mx.float32),
        )

    @property
    def rescale_mean(self) -> mx.array:
        return self._rescale_stats.mean

    @property
    def rescale_std(self) -> mx.array:
        return self._rescale_stats.std

    @property
    def latent_fps(self) -> float:
        return float(self.sample_rate) / float(self.downsampling_ratio)

    @classmethod
    def from_model_config(
        cls,
        config_or_path: Mapping[str, Any] | str | Path,
        *,
        include_encoder: bool = True,
    ) -> "AudioVAE":
        return cls(AudioVAEConfig.from_model_config(config_or_path), include_encoder=include_encoder)

    def _prepare_latents_nlc(
        self,
        latents: mx.array,
        *,
        input_layout: Literal["auto", "lc", "bcl", "blc"] = "auto",
    ) -> mx.array:
        if latents.ndim == 2:
            # MAGI-2 DiT output / z_aud_f32 shape: [L_lat, 64] = [250, 64]
            x_nlc = latents[None, :, :]
        elif latents.ndim == 3:
            if input_layout == "bcl" or (
                input_layout == "auto" and latents.shape[1] == self.config.latent_dim and latents.shape[2] != self.config.latent_dim
            ):
                x_nlc = latents.transpose(0, 2, 1)
            else:
                x_nlc = latents
        else:
            raise ValueError(f"Expected 2D [L, C] or 3D latents, got shape {latents.shape}")

        mean = self.rescale_mean.reshape(1, 1, -1).astype(x_nlc.dtype)
        std = self.rescale_std.reshape(1, 1, -1).astype(x_nlc.dtype)
        return x_nlc * std + mean

    def decode(
        self,
        latents: mx.array,
        *,
        input_layout: Literal["auto", "lc", "bcl", "blc"] = "auto",
    ) -> mx.array:
        """Decode audio latents ``[250, 64]`` -> ``[1, 2, 512000]``.

        Also accepts PyTorch-style ``[B, 64, L]`` or NLC ``[B, L, 64]`` (when ``L != 64``
        or explicitly selected via ``input_layout``).
        """
        x_nlc = self._prepare_latents_nlc(latents, input_layout=input_layout)
        wav_nlc = self.vae_model.decode(x_nlc, channels_first=False)
        return wav_nlc.transpose(0, 2, 1)

    def decode_chunked(
        self,
        z: mx.array,
        *,
        chunk: int = 64,
        halo: int = 24,
        input_layout: Literal["auto", "lc", "bcl", "blc"] = "auto",
    ) -> mx.array:
        """Decode audio latents ``[250, 64]`` -> ``[1, 2, 512000]`` via sliding windows."""
        x_nlc = self._prepare_latents_nlc(z, input_layout=input_layout)
        wav_nlc = self.vae_model.decode_chunked(
            x_nlc,
            channels_first=False,
            chunk=chunk,
            halo=halo,
        )
        return wav_nlc.transpose(0, 2, 1)

    def decode_and_resample(
        self,
        latents: mx.array,
        time_stretching: float = 441.0 / 512.0,
        *,
        backend: str = "mlx",
        chunk: int = 0,
        halo: int = 24,
    ) -> np.ndarray:
        """Decode ``[250, 64]`` -> ``[1, 2, 512000]`` and resample -> ``[441000, 2]``."""
        wav = (
            self.decode_chunked(latents, chunk=chunk, halo=halo)
            if chunk > 0
            else self.decode(latents)
        )
        if wav.shape[0] != 1:
            raise ValueError(f"decode_and_resample expects batch=1, got {wav.shape}")
        wav_lc = wav[0].transpose(1, 0)  # [512000, 2]
        resamp = resample_audio_sinc(wav_lc, time_stretching, axis=0, backend=backend)
        mx.eval(resamp)
        return np.array(resamp, copy=False).astype(np.float32, copy=False)

    def encode(self, waveform: mx.array, *, channels_first: bool = True, deterministic: bool = False) -> mx.array:
        x = waveform[None, :, :] if waveform.ndim == 2 else waveform
        latents = self.vae_model.encode(x, channels_first=channels_first, deterministic=deterministic)
        if channels_first:
            mean = self.rescale_mean.reshape(1, -1, 1).astype(latents.dtype)
            std = self.rescale_std.reshape(1, -1, 1).astype(latents.dtype)
        else:
            mean = self.rescale_mean.reshape(1, 1, -1).astype(latents.dtype)
            std = self.rescale_std.reshape(1, 1, -1).astype(latents.dtype)
        return (latents - mean) / std

    def __call__(self, latents: mx.array, **kwargs: Any) -> mx.array:
        return self.decode(latents, **kwargs)


# ---------------------------------------------------------------------------
# Weight-norm fusion & PyTorch -> MLX Oobleck state_dict converter
# ---------------------------------------------------------------------------


def _fuse_weight_norm_np(weight_g: np.ndarray, weight_v: np.ndarray) -> np.ndarray:
    """Reproduce PyTorch ``torch.nn.utils.weight_norm(..., dim=0)``."""
    v = np.asarray(weight_v, dtype=np.float32)
    g = np.asarray(weight_g, dtype=np.float32)
    axes = tuple(range(1, v.ndim))
    norm_v = np.sqrt(np.sum(v * v, axis=axes, keepdims=True))
    return g * (v / np.maximum(norm_v, 1e-12))


def map_oobleck_key(key: str, *, use_nearest_upsample: bool = False) -> str:
    """Map Stable Audio Open / MAGI-2 checkpoint key to ``AudioAutoencoder`` MLX key."""
    if key.startswith("pretransform.model."):
        key = key[len("pretransform.model.") :]
    if use_nearest_upsample:
        key = re.sub(
            r"^(decoder\.layers\.\d+\.layers\.1)\.1\.",
            r"\1.1.conv.",
            key,
        )
    return key


def convert_oobleck_state_dict(
    state_dict: Mapping[str, Any],
    *,
    use_nearest_upsample: bool = False,
    include_encoder: bool = True,
    target_prefix: str = "",
    dtype: mx.Dtype | None = None,
) -> dict[str, mx.array]:
    """Convert Stable Audio Open PyTorch weights (including ``weight_g``/``weight_v``) to MLX.

    Handles both full Stable Audio Open checkpoints (``pretransform.model.*``) and standalone
    autoencoder dicts (``decoder.*`` / ``encoder.*``).
    """
    has_pretransform = any(k.startswith("pretransform.model.") for k in state_dict.keys())
    raw_items: dict[str, np.ndarray] = {}
    for raw_k, raw_v in state_dict.items():
        if has_pretransform and not raw_k.startswith("pretransform.model."):
            continue
        k = map_oobleck_key(raw_k, use_nearest_upsample=use_nearest_upsample)
        if not include_encoder and k.startswith("encoder."):
            continue
        arr = raw_v.detach().cpu().numpy() if hasattr(raw_v, "detach") else (
            np.array(raw_v, copy=False) if isinstance(raw_v, mx.array) else np.asarray(raw_v)
        )
        raw_items[k] = arr

    # Fuse weight_norm (weight_g, weight_v) -> weight
    fused_items: dict[str, np.ndarray] = {}
    consumed: set[str] = set()
    for k, arr in raw_items.items():
        if k.endswith(".weight_g"):
            base = k[: -len(".weight_g")]
            v_key = f"{base}.weight_v"
            if v_key not in raw_items:
                raise KeyError(f"Found {k} without matching {v_key}")
            fused_items[f"{base}.weight"] = _fuse_weight_norm_np(arr, raw_items[v_key])
            consumed.add(k)
            consumed.add(v_key)
    for k, arr in raw_items.items():
        if k in consumed:
            continue
        fused_items[k] = arr

    converted: dict[str, mx.array] = {}
    for k, arr in fused_items.items():
        if k.endswith(".weight") and arr.ndim == 3:
            if not use_nearest_upsample and _DECODER_TRANSPOSE_CONV_RE.match(k):
                # PyTorch ConvTranspose1d [C_in, C_out, K] -> MLX [C_out, K, C_in]
                arr = np.ascontiguousarray(np.transpose(arr, (1, 2, 0)))
            else:
                # PyTorch Conv1d [C_out, C_in, K] -> MLX [C_out, K, C_in]
                arr = np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))
        elif arr.ndim == 3 and (k.endswith(".alpha") or k.endswith(".beta")):
            arr = np.ascontiguousarray(arr.reshape(-1))

        out_k = f"{target_prefix}{k}" if target_prefix else k
        mx_arr = mx.array(arr)
        if dtype is not None:
            mx_arr = mx_arr.astype(dtype)
        converted[out_k] = mx_arr
    return converted


def load_audio_vae_weights(
    model: AudioVAE | AudioAutoencoder,
    source: str | Path | Mapping[str, Any],
    *,
    dtype: mx.Dtype | None = None,
    strict: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    """Load PyTorch/safetensors Stable Audio Open weights into ``AudioVAE`` or ``AudioAutoencoder``."""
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
                import torch
            except ImportError as exc:
                raise RuntimeError(
                    f"Loading non-safetensors checkpoint {path} requires torch or .safetensors"
                ) from exc
            raw_dict = torch.load(str(path), map_location="cpu")
    else:
        raw_dict = source

    is_wrapper = isinstance(model, AudioVAE)
    cfg = model.config
    target_prefix = "vae_model." if is_wrapper else ""
    include_encoder = (model.vae_model.encoder if is_wrapper else model.encoder) is not None

    converted = convert_oobleck_state_dict(
        raw_dict,
        use_nearest_upsample=cfg.use_nearest_upsample,
        include_encoder=include_encoder,
        target_prefix=target_prefix,
        dtype=dtype,
    )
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
