"""Pure-MLX implementation of 44.1 kHz εar-VAE (matching SandAI MAGI-2 inference/model/ear_vae.py).

Supports both encode ([2, S] -> [S/1024, 64]) and decode ([A, 64] -> [2, A*1024])
with fused weight-norm Conv1d / ConvTranspose1d, SnakeBeta, and the 2-layer
rotary ContinuousTransformer before the decoder.
"""
from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np


def _fuse_weight_norm_np(weight_g: np.ndarray, weight_v: np.ndarray) -> np.ndarray:
    """Fuse PyTorch weight_norm (dim=0): w = g * v / ||v||_2 over axes (1, 2, ...)."""
    g = weight_g.astype(np.float32)
    v = weight_v.astype(np.float32)
    axes = tuple(range(1, v.ndim))
    norm = np.sqrt(np.sum(v * v, axis=axes, keepdims=True))
    return g * (v / np.maximum(norm, 1e-12))


def _conv1d_weight_to_mlx(w_oci: np.ndarray, dtype: mx.Dtype = mx.float32) -> mx.array:
    """PyTorch Conv1d [C_out, C_in, K] -> MLX conv1d [C_out, K, C_in]."""
    return mx.array(np.ascontiguousarray(w_oci.transpose(0, 2, 1)), dtype=dtype)


def _conv_transpose1d_weight_to_mlx(w_ico: np.ndarray, dtype: mx.Dtype = mx.float32) -> mx.array:
    """PyTorch ConvTranspose1d [C_in, C_out, K] -> MLX conv_transpose1d [C_out, K, C_in]."""
    return mx.array(np.ascontiguousarray(w_ico.transpose(1, 2, 0)), dtype=dtype)


@mx.compile
def _snake_beta_fn(x: mx.array, alpha: mx.array, beta: mx.array) -> mx.array:
    """x: [B, T, C]; alpha, beta: [1, 1, C] (already exp'd in float32)."""
    xf = x.astype(mx.float32)
    s = mx.sin(xf * alpha)
    out = xf + (1.0 / (beta + 1e-9)) * (s * s)
    return out.astype(x.dtype)


class SnakeBetaMLX:
    def __init__(self, alpha_log: np.ndarray, beta_log: np.ndarray) -> None:
        self.alpha = mx.array(np.exp(alpha_log.astype(np.float32))[None, None, :], dtype=mx.float32)
        self.beta = mx.array(np.exp(beta_log.astype(np.float32))[None, None, :], dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        return _snake_beta_fn(x, self.alpha, self.beta)


class Conv1dMLX:
    def __init__(
        self,
        weight_oci: np.ndarray,
        bias: np.ndarray | None,
        *,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        dtype: mx.Dtype = mx.float32,
    ) -> None:
        self.w = _conv1d_weight_to_mlx(weight_oci, dtype=dtype)
        self.b = mx.array(bias.astype(np.float32), dtype=dtype) if bias is not None else None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def __call__(self, x: mx.array) -> mx.array:
        y = mx.conv1d(x, self.w, stride=self.stride, padding=self.padding, dilation=self.dilation)
        return y + self.b if self.b is not None else y


class ConvTranspose1dMLX:
    def __init__(
        self,
        weight_ico: np.ndarray,
        bias: np.ndarray | None,
        *,
        stride: int = 1,
        padding: int = 0,
        dtype: mx.Dtype = mx.float32,
    ) -> None:
        self.w = _conv_transpose1d_weight_to_mlx(weight_ico, dtype=dtype)
        self.b = mx.array(bias.astype(np.float32), dtype=dtype) if bias is not None else None
        self.stride = stride
        self.padding = padding

    def __call__(self, x: mx.array) -> mx.array:
        y = mx.conv_transpose1d(x, self.w, stride=self.stride, padding=self.padding)
        return y + self.b if self.b is not None else y


class ResidualUnitMLX:
    def __init__(self, sd: dict[str, np.ndarray], prefix: str, dilation: int, dtype: mx.Dtype) -> None:
        # In upstream EAR_VAE, layers.0 and layers.2 are the SAME shared SnakeBeta module
        # (layers.2 keys may be absent or identical to layers.0 in state_dict)
        a0 = sd[f"{prefix}.layers.0.alpha"]
        b0 = sd[f"{prefix}.layers.0.beta"]
        self.act1 = SnakeBetaMLX(a0, b0)
        if f"{prefix}.layers.2.alpha" in sd:
            self.act2 = SnakeBetaMLX(sd[f"{prefix}.layers.2.alpha"], sd[f"{prefix}.layers.2.beta"])
        else:
            self.act2 = self.act1

        pad = (dilation * (7 - 1)) // 2
        w1 = _fuse_weight_norm_np(sd[f"{prefix}.layers.1.weight_g"], sd[f"{prefix}.layers.1.weight_v"])
        b1 = sd.get(f"{prefix}.layers.1.bias")
        self.conv1 = Conv1dMLX(w1, b1, stride=1, padding=pad, dilation=dilation, dtype=dtype)

        w3 = _fuse_weight_norm_np(sd[f"{prefix}.layers.3.weight_g"], sd[f"{prefix}.layers.3.weight_v"])
        b3 = sd.get(f"{prefix}.layers.3.bias")
        self.conv2 = Conv1dMLX(w3, b3, stride=1, padding=0, dilation=1, dtype=dtype)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.conv1(self.act1(x))
        h = self.conv2(self.act2(h))
        return x + h


class EncoderBlockMLX:
    def __init__(self, sd: dict[str, np.ndarray], prefix: str, stride: int, dtype: mx.Dtype) -> None:
        self.res1 = ResidualUnitMLX(sd, f"{prefix}.layers.0", dilation=1, dtype=dtype)
        self.res3 = ResidualUnitMLX(sd, f"{prefix}.layers.1", dilation=3, dtype=dtype)
        self.res9 = ResidualUnitMLX(sd, f"{prefix}.layers.2", dilation=9, dtype=dtype)
        self.act = SnakeBetaMLX(sd[f"{prefix}.layers.3.alpha"], sd[f"{prefix}.layers.3.beta"])
        w = _fuse_weight_norm_np(sd[f"{prefix}.layers.4.weight_g"], sd[f"{prefix}.layers.4.weight_v"])
        b = sd.get(f"{prefix}.layers.4.bias")
        self.down = Conv1dMLX(w, b, stride=stride, padding=math.ceil(stride / 2), dtype=dtype)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.res1(x)
        x = self.res3(x)
        x = self.res9(x)
        return self.down(self.act(x))


class DecoderBlockMLX:
    def __init__(self, sd: dict[str, np.ndarray], prefix: str, stride: int, dtype: mx.Dtype) -> None:
        self.act = SnakeBetaMLX(sd[f"{prefix}.layers.0.alpha"], sd[f"{prefix}.layers.0.beta"])
        w = _fuse_weight_norm_np(sd[f"{prefix}.layers.1.weight_g"], sd[f"{prefix}.layers.1.weight_v"])
        b = sd.get(f"{prefix}.layers.1.bias")
        self.up = ConvTranspose1dMLX(w, b, stride=stride, padding=math.ceil(stride / 2), dtype=dtype)
        self.res1 = ResidualUnitMLX(sd, f"{prefix}.layers.2", dilation=1, dtype=dtype)
        self.res3 = ResidualUnitMLX(sd, f"{prefix}.layers.3", dilation=3, dtype=dtype)
        self.res9 = ResidualUnitMLX(sd, f"{prefix}.layers.4", dilation=9, dtype=dtype)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.up(self.act(x))
        x = self.res1(x)
        x = self.res3(x)
        return self.res9(x)


def _layer_norm_no_bias(x: mx.array, gamma: mx.array, eps: float = 1e-5) -> mx.array:
    xf = x.astype(mx.float32)
    mean = mx.mean(xf, axis=-1, keepdims=True)
    var = mx.mean((xf - mean) ** 2, axis=-1, keepdims=True)
    out = (xf - mean) * mx.rsqrt(var + eps) * gamma.astype(mx.float32)
    return out.astype(x.dtype)


def _apply_rotary_pos_emb_mlx(t: mx.array, freqs: mx.array) -> mx.array:
    """t: [B, H, N, D], freqs: [N, rot_dim]. Matches upstream rotate_half (split in half)."""
    rot_dim = freqs.shape[-1]
    tf = t.astype(mx.float32)
    t_rot, t_pass = tf[..., :rot_dim], tf[..., rot_dim:]
    half = rot_dim // 2
    x1, x2 = t_rot[..., :half], t_rot[..., half:]
    rot_half = mx.concatenate([-x2, x1], axis=-1)
    cos_f = mx.cos(freqs)[None, None, :, :]
    sin_f = mx.sin(freqs)[None, None, :, :]
    t_rot = t_rot * cos_f + rot_half * sin_f
    out = mx.concatenate([t_rot, t_pass], axis=-1) if rot_dim < t.shape[-1] else t_rot
    return out.astype(t.dtype)


class TransformerBlockMLX:
    def __init__(self, sd: dict[str, np.ndarray], prefix: str, dim: int, dim_heads: int, dtype: mx.Dtype) -> None:
        self.num_heads = dim // dim_heads
        self.dim_heads = dim_heads
        self.scale = 1.0 / math.sqrt(dim_heads)

        self.pre_norm_g = mx.array(sd[f"{prefix}.pre_norm.gamma"].astype(np.float32), dtype=mx.float32)
        self.to_qkv_w = mx.array(sd[f"{prefix}.self_attn.to_qkv.weight"].astype(np.float32), dtype=dtype)
        self.to_out_w = mx.array(sd[f"{prefix}.self_attn.to_out.weight"].astype(np.float32), dtype=dtype)

        self.ff_norm_g = mx.array(sd[f"{prefix}.ff_norm.gamma"].astype(np.float32), dtype=mx.float32)
        self.ff_in_w = mx.array(sd[f"{prefix}.ff.ff.0.proj.weight"].astype(np.float32), dtype=dtype)
        self.ff_in_b = mx.array(sd[f"{prefix}.ff.ff.0.proj.bias"].astype(np.float32), dtype=dtype)
        self.ff_out_w = mx.array(sd[f"{prefix}.ff.ff.2.weight"].astype(np.float32), dtype=dtype)
        self.ff_out_b = mx.array(sd[f"{prefix}.ff.ff.2.bias"].astype(np.float32), dtype=dtype)

    def __call__(self, x: mx.array, freqs: mx.array) -> mx.array:
        B, N, D = x.shape
        h = _layer_norm_no_bias(x, self.pre_norm_g)
        qkv = mx.matmul(h, self.to_qkv_w.T)
        q, k, v = mx.split(qkv, 3, axis=-1)
        q = q.reshape(B, N, self.num_heads, self.dim_heads).transpose(0, 2, 1, 3)
        k = k.reshape(B, N, self.num_heads, self.dim_heads).transpose(0, 2, 1, 3)
        v = v.reshape(B, N, self.num_heads, self.dim_heads).transpose(0, 2, 1, 3)
        q = _apply_rotary_pos_emb_mlx(q, freqs)
        k = _apply_rotary_pos_emb_mlx(k, freqs)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, N, D)
        x = x + mx.matmul(attn, self.to_out_w.T)

        h2 = _layer_norm_no_bias(x, self.ff_norm_g)
        fg = mx.matmul(h2, self.ff_in_w.T) + self.ff_in_b
        val, gate = mx.split(fg, 2, axis=-1)
        ff = mx.matmul(val * (gate * mx.sigmoid(gate)), self.ff_out_w.T) + self.ff_out_b
        return x + ff


class ContinuousTransformerMLX:
    def __init__(self, sd: dict[str, np.ndarray], prefix: str, dim: int = 64, depth: int = 2, dim_heads: int = 32, dtype: mx.Dtype = mx.float32) -> None:
        rot_dim = max(dim_heads // 2, 32)
        if f"{prefix}.rotary_pos_emb.inv_freq" in sd:
            inv_freq = sd[f"{prefix}.rotary_pos_emb.inv_freq"].astype(np.float32)
        else:
            inv_freq = 1.0 / (10000.0 ** (np.arange(0, rot_dim, 2, dtype=np.float32) / rot_dim))
        self.inv_freq = mx.array(inv_freq, dtype=mx.float32)
        self.layers = [
            TransformerBlockMLX(sd, f"{prefix}.layers.{i}", dim=dim, dim_heads=dim_heads, dtype=dtype)
            for i in range(depth)
        ]

    def __call__(self, x: mx.array) -> mx.array:
        N = x.shape[1]
        t = mx.arange(N, dtype=mx.float32)
        freqs = t[:, None] * self.inv_freq[None, :]
        freqs = mx.concatenate([freqs, freqs], axis=-1)
        for layer in self.layers:
            x = layer(x, freqs)
        return x


class EARVAEMLX:
    """Pure-MLX 44.1 kHz εar-VAE matching SandAI MAGI-2 AudioVAE."""

    sample_rate = 44100

    def __init__(
        self,
        sd: dict[str, np.ndarray],
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        *,
        strides: tuple[int, ...] = (2, 4, 4, 4, 8),
        dtype: mx.Dtype = mx.float32,
        load_encoder: bool = True,
    ) -> None:
        self.dtype = dtype
        self.mean = mx.array(mean.astype(np.float32)[None, None, :], dtype=mx.float32) if mean is not None else None
        self.std = mx.array(std.astype(np.float32)[None, None, :], dtype=mx.float32) if std is not None else None

        # Latent transformer (depth=2, dim=64, dim_heads=32)
        self.transformers = ContinuousTransformerMLX(sd, "transformers", dim=64, depth=2, dim_heads=32, dtype=dtype)

        # Oobleck Decoder: layers.0 (Conv1d 64->2048), layers.1..5 (DecoderBlocks, reversed strides),
        # layers.6 (SnakeBeta), layers.7 (Conv1d 128->2, bias=False)
        rev_strides = list(reversed(strides))
        self.dec_in = Conv1dMLX(
            _fuse_weight_norm_np(sd["decoder.layers.0.weight_g"], sd["decoder.layers.0.weight_v"]),
            sd.get("decoder.layers.0.bias"),
            stride=1,
            padding=3,
            dtype=dtype,
        )
        self.dec_blocks = [
            DecoderBlockMLX(sd, f"decoder.layers.{i + 1}", stride=s, dtype=dtype)
            for i, s in enumerate(rev_strides)
        ]
        n_dec = len(rev_strides)
        self.dec_act = SnakeBetaMLX(sd[f"decoder.layers.{n_dec + 1}.alpha"], sd[f"decoder.layers.{n_dec + 1}.beta"])
        self.dec_out = Conv1dMLX(
            _fuse_weight_norm_np(sd[f"decoder.layers.{n_dec + 2}.weight_g"], sd[f"decoder.layers.{n_dec + 2}.weight_v"]),
            sd.get(f"decoder.layers.{n_dec + 2}.bias"),
            stride=1,
            padding=3,
            dtype=dtype,
        )

        # Optional Oobleck Encoder
        self.has_encoder = load_encoder
        if load_encoder:
            self.enc_in = Conv1dMLX(
                _fuse_weight_norm_np(sd["encoder.layers.0.weight_g"], sd["encoder.layers.0.weight_v"]),
                sd.get("encoder.layers.0.bias"),
                stride=1,
                padding=3,
                dtype=dtype,
            )
            self.enc_blocks = [
                EncoderBlockMLX(sd, f"encoder.layers.{i + 1}", stride=s, dtype=dtype)
                for i, s in enumerate(strides)
            ]
            n_enc = len(strides)
            self.enc_act = SnakeBetaMLX(sd[f"encoder.layers.{n_enc + 1}.alpha"], sd[f"encoder.layers.{n_enc + 1}.beta"])
            self.enc_out = Conv1dMLX(
                _fuse_weight_norm_np(sd[f"encoder.layers.{n_enc + 2}.weight_g"], sd[f"encoder.layers.{n_enc + 2}.weight_v"]),
                sd.get(f"encoder.layers.{n_enc + 2}.bias"),
                stride=1,
                padding=1,
                dtype=dtype,
            )

    def decode_raw(self, z_btc: mx.array) -> mx.array:
        """[B, A, 64] unnormalized latents -> [B, A * 1024, 2] stereo waveform."""
        h = self.transformers(z_btc.astype(self.dtype))
        h = self.dec_in(h)
        for blk in self.dec_blocks:
            h = blk(h)
            mx.eval(h)
        return self.dec_out(self.dec_act(h))

    def decode(self, latents_a64: mx.array) -> mx.array:
        """[A, 64] MAGI-2 normalized latents -> [A * 1024, 2] stereo waveform."""
        z = latents_a64[None, :, :].astype(mx.float32)
        if self.std is not None and self.mean is not None:
            z = z * self.std + self.mean
        return self.decode_raw(z)[0]

    def encode_raw(self, wav_bt2: mx.array) -> mx.array:
        """[B, S, 2] stereo waveform -> [B, S / 1024, 64] unnormalized posterior mean."""
        if not self.has_encoder:
            raise RuntimeError("Encoder not loaded")
        h = self.enc_in(wav_bt2.astype(self.dtype))
        for blk in self.enc_blocks:
            h = blk(h)
            mx.eval(h)
        h = self.enc_out(self.enc_act(h))
        mean, _ = mx.split(h, 2, axis=-1)
        return mean

    def encode(self, wav_s2: mx.array) -> mx.array:
        """[S, 2] stereo waveform -> [S / 1024, 64] MAGI-2 normalized latents."""
        z = self.encode_raw(wav_s2[None, :, :]).astype(mx.float32)
        if self.std is not None and self.mean is not None:
            z = (z - self.mean) / self.std
        return z[0]
