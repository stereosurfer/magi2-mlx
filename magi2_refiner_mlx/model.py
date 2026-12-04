"""MAGI-2 Refiner model in MLX matching ``upstream_ref/inference/model/magi2_refiner.py``."""
from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import Magi2RefinerConfig
from .window_attn import (
    Modality,
    WindowLocalAttnHandler,
    dense_gqa_attention,
    window_local_gqa_attention,
)


def swiglu7(
    x: mx.array,
    alpha: float = 1.702,
    limit: float = 7.0,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Exact port of ``swiglu7`` from ``magi2_refiner.py:84-95``.

    Splits interleaved even/odd channels, clamps ``x_glu`` max to ``limit`` and
    ``x_linear`` to ``[-limit, limit]``, applies ``x_glu * sigmoid(alpha * x_glu) * (x_linear + 1)``.
    """
    target_dtype = x.dtype if out_dtype is None else out_dtype
    xf = x.astype(mx.float32)
    x_glu = mx.minimum(xf[..., ::2], limit)
    x_linear = mx.clip(xf[..., 1::2], -limit, limit)
    out_glu = x_glu * mx.sigmoid(alpha * x_glu)
    out = out_glu * (x_linear + 1.0)
    return out if target_dtype == mx.float32 else out.astype(target_dtype)


def freq_bands(num_bands: int, temperature: float = 10000.0, step: int = 1) -> mx.array:
    """Inverse frequency bands matching ``magi2_refiner.py:636``."""
    exp = mx.arange(0, num_bands, step, dtype=mx.float32) / float(num_bands)
    return 1.0 / (temperature ** exp)


class ElementWiseFourierEmbed(nn.Module):
    """3D element-wise Fourier embedding matching ``ElementWiseFourierEmbed`` in ``magi2_refiner.py``."""

    def __init__(
        self,
        dim: int,
        temperature: float = 10000.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.temperature = float(temperature)
        self.bands = freq_bands(dim // 8, temperature=self.temperature, step=1)

    def __call__(self, coords: mx.array) -> mx.array:
        """Compute ``[L, 6 * (dim // 8)]`` packed ``(sin, cos)`` RoPE table from ``[L, 9]`` coords."""
        c = coords.astype(mx.float32)
        coords_xyz = c[:, :3]
        sizes = c[:, 3:6]
        refs = c[:, 6:9]

        one_mask = (refs == 1.0) & (sizes == 1.0)
        denom = mx.where(one_mask, 1.0, sizes - 1.0)
        scales = mx.where(one_mask, 1.0, (refs - 1.0) / denom)

        centers_hw = (sizes[:, 1:] - 1.0) / 2.0
        centers = mx.concatenate(
            [mx.zeros((c.shape[0], 1), dtype=mx.float32), centers_hw], axis=1
        )
        coords_xyz = coords_xyz - centers

        proj = coords_xyz[:, :, None] * scales[:, :, None] * self.bands[None, None, :]
        sin_proj = mx.sin(proj)
        cos_proj = mx.cos(proj)
        return mx.concatenate([sin_proj, cos_proj], axis=1).reshape(c.shape[0], -1)


def apply_rotary_emb(
    x: mx.array,  # [S, H, D]
    cos: mx.array,  # [S, ro_dim // 2]
    sin: mx.array,  # [S, ro_dim // 2]
) -> mx.array:
    """Non-interleaved partial RoPE matching ``apply_rotary_emb_torch(..., interleaved=False)``."""
    half = cos.shape[-1]
    ro_dim = half * 2
    x_rot = x[..., :ro_dim]
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    c = cos[:, None, :].astype(x.dtype)
    s = sin[:, None, :].astype(x.dtype)
    rotated = mx.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
    if ro_dim < x.shape[-1]:
        return mx.concatenate([rotated, x[..., ro_dim:]], axis=-1)
    return rotated


class MultiModalityRMSNorm(nn.Module):
    """Zero-initialized ``(weight + 1)`` RMSNorm with per-modality experts."""

    def __init__(self, dim: int, eps: float = 1e-6, num_modality: int = 1) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.num_modality = int(num_modality)
        self.weight = mx.zeros((self.dim * self.num_modality,), dtype=mx.float32)

    def __call__(
        self,
        x: mx.array,
        modality_slices: Sequence[tuple[int, int]] | None = None,
    ) -> mx.array:
        orig_dtype = x.dtype
        t = x.astype(mx.float32)
        t = t * mx.rsqrt(mx.mean(t * t, axis=-1, keepdims=True) + self.eps)

        if self.num_modality == 1 or modality_slices is None:
            out = t * (self.weight.astype(mx.float32) + 1.0)
        else:
            parts: list[mx.array] = []
            w_f32 = self.weight.astype(mx.float32)
            for i, (s, e) in enumerate(modality_slices):
                if e <= s:
                    continue
                wi = w_f32[i * self.dim : (i + 1) * self.dim]
                parts.append(t[s:e] * (wi + 1.0))
            out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        return out if orig_dtype == mx.float32 else out.astype(orig_dtype)


class GroupedLinear(nn.Module):
    """Linear layer supporting single-expert (BaseLinear) and multi-modality (NativeMoELinear)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int = 1,
        bias: bool = False,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.num_experts = int(num_experts)
        self.compute_dtype = compute_dtype
        self.weight = mx.zeros(
            (self.out_features * self.num_experts, self.in_features),
            dtype=compute_dtype,
        )
        if bias:
            self.bias = mx.zeros(
                (self.out_features * self.num_experts,),
                dtype=compute_dtype,
            )
        else:
            self.bias = None

    def _linear_expert(
        self,
        x: mx.array,
        w: mx.array,
        b: mx.array | None,
        out_dtype: mx.Dtype,
    ) -> mx.array:
        xc = x.astype(self.compute_dtype)
        wc = w.astype(self.compute_dtype)
        y = xc @ wc.T
        if b is not None:
            y = y + b.astype(self.compute_dtype)
        return y if y.dtype == out_dtype else y.astype(out_dtype)

    def __call__(
        self,
        x: mx.array,
        output_dtype: mx.Dtype | None = None,
        modality_slices: Sequence[tuple[int, int]] | None = None,
    ) -> mx.array:
        out_dtype = x.dtype if output_dtype is None else output_dtype
        if self.num_experts == 1 or modality_slices is None:
            return self._linear_expert(x, self.weight, self.bias, out_dtype)

        parts: list[mx.array] = []
        for i, (s, e) in enumerate(modality_slices):
            if e <= s:
                continue
            w_i = self.weight[i * self.out_features : (i + 1) * self.out_features]
            b_i = (
                self.bias[i * self.out_features : (i + 1) * self.out_features]
                if self.bias is not None
                else None
            )
            parts.append(self._linear_expert(x[s:e], w_i, b_i, out_dtype))
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


class RefinerAdapter(nn.Module):
    """Per-modality input linear embeddings + 3D ``ElementWiseFourierEmbed`` RoPE."""

    def __init__(self, cfg: Magi2RefinerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.video_embedder = nn.Linear(cfg.video_in_channels, cfg.hidden_size, bias=True)
        self.text_embedder = nn.Linear(cfg.text_in_channels, cfg.hidden_size, bias=True)
        self.audio_embedder = nn.Linear(cfg.audio_in_channels, cfg.hidden_size, bias=True)
        self.rope = ElementWiseFourierEmbed(cfg.head_dim)

    def __call__(
        self,
        x: mx.array,  # [S, max_in_ch]
        coords_mapping: mx.array,  # [S, 9]
        video_idx: mx.array,
        audio_idx: mx.array,
        text_idx: mx.array,
    ) -> tuple[mx.array, mx.array]:
        rope = self.rope(coords_mapping)
        xf = x.astype(mx.float32)
        out = mx.zeros((x.shape[0], self.cfg.hidden_size), dtype=mx.float32)

        if text_idx.size > 0:
            out[text_idx] = self.text_embedder(xf[text_idx, : self.cfg.text_in_channels]).astype(
                mx.float32
            )
        if audio_idx.size > 0:
            out[audio_idx] = self.audio_embedder(xf[audio_idx, : self.cfg.audio_in_channels]).astype(
                mx.float32
            )
        if video_idx.size > 0:
            out[video_idx] = self.video_embedder(xf[video_idx, : self.cfg.video_in_channels]).astype(
                mx.float32
            )
        return out, rope


def _iter_modality_chunks(
    n_tok: int,
    num_modality: int,
    modality_slices: Sequence[tuple[int, int]] | None,
    chunk_tokens: int,
) -> list[tuple[int, int, Sequence[tuple[int, int]] | None]]:
    """Split ``[0, n_tok)`` into per-modality chunks of at most ``chunk_tokens`` tokens."""
    if num_modality == 1 or modality_slices is None:
        return [
            (a, min(a + chunk_tokens, n_tok), None)
            for a in range(0, n_tok, chunk_tokens)
        ]
    chunks: list[tuple[int, int, Sequence[tuple[int, int]] | None]] = []
    for mod_i, (ms, me) in enumerate(modality_slices):
        if me <= ms:
            continue
        for a in range(ms, me, chunk_tokens):
            b = min(a + chunk_tokens, me)
            sub_slices = tuple(
                (0, b - a) if j == mod_i else (0, 0) for j in range(num_modality)
            )
            chunks.append((a, b, sub_slices))
    return chunks


class RefinerAttention(nn.Module):
    """GQA Self-Attention with MultiModality QK-RMSNorm, 3D RoPE, Sigmoid Gate, and 3D Window Attn."""

    def __init__(
        self,
        cfg: Magi2RefinerConfig,
        layer_idx: int,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.compute_dtype = compute_dtype
        self.num_modality = 3 if layer_idx in cfg.mm_layers else 1
        self.use_local_attn = layer_idx in cfg.local_attn_layers
        self.enable_attn_gating = cfg.enable_attn_gating

        self.num_heads_q = cfg.num_heads_q
        self.num_heads_kv = cfg.num_heads_kv
        self.head_dim = cfg.head_dim
        self.q_size = self.num_heads_q * self.head_dim
        self.kv_size = self.num_heads_kv * self.head_dim

        self.pre_norm = MultiModalityRMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, num_modality=self.num_modality
        )
        self.linear_qkv = GroupedLinear(
            cfg.hidden_size,
            self.q_size + 2 * self.kv_size,
            num_experts=self.num_modality,
            bias=False,
            compute_dtype=compute_dtype,
        )
        if self.enable_attn_gating:
            self.linear_g = GroupedLinear(
                cfg.hidden_size,
                self.num_heads_q,
                num_experts=self.num_modality,
                bias=False,
                compute_dtype=compute_dtype,
            )
        self.linear_proj = GroupedLinear(
            self.q_size,
            cfg.hidden_size,
            num_experts=self.num_modality,
            bias=False,
            compute_dtype=compute_dtype,
        )
        self.q_norm = MultiModalityRMSNorm(
            self.head_dim, eps=cfg.rms_norm_eps, num_modality=self.num_modality
        )
        self.k_norm = MultiModalityRMSNorm(
            self.head_dim, eps=cfg.rms_norm_eps, num_modality=self.num_modality
        )

    def __call__(
        self,
        hidden_states: mx.array,  # [S, H] in modality-sorted order
        rope: mx.array,  # [S, ro_dim] in token_order
        permute_mapping: mx.array,
        inv_permute_mapping: mx.array,
        modality_slices: Sequence[tuple[int, int]],
        local_attn_handler: WindowLocalAttnHandler | None = None,
        *,
        chunk_blocks: int = 16,
        mlp_chunk_tokens: int = 16384,
    ) -> mx.array:
        n_tok = hidden_states.shape[0]
        half_rope = rope.shape[-1] // 2

        if mlp_chunk_tokens > 0 and n_tok > mlp_chunk_tokens:
            rope_sorted = rope[permute_mapping]
            sin_sorted = rope_sorted[..., :half_rope]
            cos_sorted = rope_sorted[..., half_rope:]
            q_parts: list[mx.array] = []
            k_parts: list[mx.array] = []
            v_parts: list[mx.array] = []
            g_parts: list[mx.array] = []
            chunks = _iter_modality_chunks(
                n_tok, self.num_modality, modality_slices, mlp_chunk_tokens
            )
            for a, b, sub_slices in chunks:
                h_c = self.pre_norm(hidden_states[a:b], modality_slices=sub_slices).astype(
                    self.compute_dtype
                )
                qkv_c = self.linear_qkv(h_c, modality_slices=sub_slices).astype(mx.float32)
                c_len = b - a
                q_c = qkv_c[:, : self.q_size].reshape(c_len, self.num_heads_q, self.head_dim)
                k_c = qkv_c[:, self.q_size : self.q_size + self.kv_size].reshape(
                    c_len, self.num_heads_kv, self.head_dim
                )
                v_c = qkv_c[:, self.q_size + self.kv_size :].reshape(
                    c_len, self.num_heads_kv, self.head_dim
                )
                if self.enable_attn_gating:
                    g_c = self.linear_g(h_c, modality_slices=sub_slices).astype(mx.float32)[..., None]
                q_c = self.q_norm(q_c, modality_slices=sub_slices)
                k_c = self.k_norm(k_c, modality_slices=sub_slices)
                q_c = apply_rotary_emb(q_c, cos_sorted[a:b], sin_sorted[a:b]).astype(
                    self.compute_dtype
                )
                k_c = apply_rotary_emb(k_c, cos_sorted[a:b], sin_sorted[a:b]).astype(
                    self.compute_dtype
                )
                v_c = v_c.astype(self.compute_dtype)
                if self.enable_attn_gating:
                    mx.eval(q_c, k_c, v_c, g_c)
                    g_parts.append(g_c)
                else:
                    mx.eval(q_c, k_c, v_c)
                q_parts.append(q_c)
                k_parts.append(k_c)
                v_parts.append(v_c)

            q = (q_parts[0] if len(q_parts) == 1 else mx.concatenate(q_parts, axis=0))[
                inv_permute_mapping
            ]
            k = (k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=0))[
                inv_permute_mapping
            ]
            v = (v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=0))[
                inv_permute_mapping
            ]
            g = (
                (g_parts[0] if len(g_parts) == 1 else mx.concatenate(g_parts, axis=0))
                if self.enable_attn_gating
                else None
            )
        else:
            h = self.pre_norm(hidden_states, modality_slices=modality_slices).astype(
                self.compute_dtype
            )
            qkv = self.linear_qkv(h, modality_slices=modality_slices).astype(mx.float32)

            q = qkv[:, : self.q_size].reshape(n_tok, self.num_heads_q, self.head_dim)
            k = qkv[:, self.q_size : self.q_size + self.kv_size].reshape(
                n_tok, self.num_heads_kv, self.head_dim
            )
            v = qkv[:, self.q_size + self.kv_size :].reshape(
                n_tok, self.num_heads_kv, self.head_dim
            )

            g = None
            if self.enable_attn_gating:
                g = self.linear_g(h, modality_slices=modality_slices).astype(mx.float32)[..., None]

            q = self.q_norm(q, modality_slices=modality_slices)
            k = self.k_norm(k, modality_slices=modality_slices)

            # Un-permute back to token_order for RoPE and range-based window attention.
            q = q[inv_permute_mapping]
            k = k[inv_permute_mapping]
            v = v[inv_permute_mapping]

            sin_emb = rope[..., :half_rope]
            cos_emb = rope[..., half_rope:]
            q = apply_rotary_emb(q, cos_emb, sin_emb).astype(self.compute_dtype)
            k = apply_rotary_emb(k, cos_emb, sin_emb).astype(self.compute_dtype)
            v = v.astype(self.compute_dtype)

        if self.use_local_attn and local_attn_handler is not None:
            attn_out = window_local_gqa_attention(
                q, k, v, local_attn_handler, chunk_blocks=chunk_blocks
            )
        else:
            attn_out = dense_gqa_attention(q, k, v)

        attn_out = attn_out[permute_mapping]
        if mlp_chunk_tokens > 0 and n_tok > mlp_chunk_tokens:
            proj_parts: list[mx.array] = []
            chunks = _iter_modality_chunks(
                n_tok, self.num_modality, modality_slices, mlp_chunk_tokens
            )
            for a, b, sub_slices in chunks:
                ao_c = attn_out[a:b]
                if g is not None:
                    ao_c = ao_c.astype(mx.float32) * mx.sigmoid(g[a:b])
                ao_flat = ao_c.reshape(b - a, self.q_size).astype(self.compute_dtype)
                proj_c = self.linear_proj(ao_flat, modality_slices=sub_slices)
                mx.eval(proj_c)
                proj_parts.append(proj_c)
            return proj_parts[0] if len(proj_parts) == 1 else mx.concatenate(proj_parts, axis=0)

        if g is not None:
            attn_out = attn_out.astype(mx.float32) * mx.sigmoid(g)

        attn_flat = attn_out.reshape(n_tok, self.q_size).astype(self.compute_dtype)
        return self.linear_proj(attn_flat, modality_slices=modality_slices)


class RefinerMLP(nn.Module):
    """SwiGLU7 MLP with per-modality RMSNorm and linear experts on mm_layers."""

    def __init__(
        self,
        cfg: Magi2RefinerConfig,
        layer_idx: int,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.compute_dtype = compute_dtype
        self.num_modality = 3 if layer_idx in cfg.mm_layers else 1
        inter = cfg.mlp_intermediate_size

        self.pre_norm = MultiModalityRMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps, num_modality=self.num_modality
        )
        self.up_gate_proj = GroupedLinear(
            cfg.hidden_size,
            inter * 2,
            num_experts=self.num_modality,
            bias=False,
            compute_dtype=compute_dtype,
        )
        self.down_proj = GroupedLinear(
            inter,
            cfg.hidden_size,
            num_experts=self.num_modality,
            bias=False,
            compute_dtype=compute_dtype,
        )

    def _forward_chunk(
        self,
        x: mx.array,
        modality_slices: Sequence[tuple[int, int]] | None,
    ) -> mx.array:
        h = self.pre_norm(x, modality_slices=modality_slices).astype(self.compute_dtype)
        h = self.up_gate_proj(h, modality_slices=modality_slices).astype(mx.float32)
        h = swiglu7(h, out_dtype=self.compute_dtype)
        return self.down_proj(h, modality_slices=modality_slices).astype(mx.float32)

    def __call__(
        self,
        x: mx.array,
        modality_slices: Sequence[tuple[int, int]],
        *,
        chunk_tokens: int = 16384,
    ) -> mx.array:
        n_tok = x.shape[0]
        if chunk_tokens <= 0 or n_tok <= chunk_tokens:
            return self._forward_chunk(x, modality_slices)
        parts: list[mx.array] = []
        for a, b, sub_slices in _iter_modality_chunks(
            n_tok, self.num_modality, modality_slices, chunk_tokens
        ):
            out_c = self._forward_chunk(x[a:b], sub_slices)
            mx.eval(out_c)
            parts.append(out_c)
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


class RefinerLayer(nn.Module):
    """Single MAGI-2 Refiner transformer layer matching ``TransformerLayer``."""

    def __init__(
        self,
        cfg: Magi2RefinerConfig,
        layer_idx: int,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.post_norm = layer_idx in cfg.post_norm_layers
        num_modality = 3 if layer_idx in cfg.mm_layers else 1

        self.attention = RefinerAttention(cfg, layer_idx, compute_dtype=compute_dtype)
        self.mlp = RefinerMLP(cfg, layer_idx, compute_dtype=compute_dtype)
        if self.post_norm:
            self.attn_post_norm = MultiModalityRMSNorm(
                cfg.hidden_size, eps=cfg.rms_norm_eps, num_modality=num_modality
            )
            self.mlp_post_norm = MultiModalityRMSNorm(
                cfg.hidden_size, eps=cfg.rms_norm_eps, num_modality=num_modality
            )

    def __call__(
        self,
        hidden_states: mx.array,
        rope: mx.array,
        permute_mapping: mx.array,
        inv_permute_mapping: mx.array,
        modality_slices: Sequence[tuple[int, int]],
        local_attn_handler: WindowLocalAttnHandler | None = None,
        *,
        chunk_blocks: int = 16,
        mlp_chunk_tokens: int = 16384,
    ) -> mx.array:
        attn_out = self.attention(
            hidden_states,
            rope,
            permute_mapping,
            inv_permute_mapping,
            modality_slices,
            local_attn_handler=local_attn_handler,
            chunk_blocks=chunk_blocks,
            mlp_chunk_tokens=mlp_chunk_tokens,
        )
        if self.post_norm:
            attn_out = self.attn_post_norm(attn_out, modality_slices=modality_slices)
        hidden_states = hidden_states + attn_out

        mlp_out = self.mlp(
            hidden_states, modality_slices=modality_slices, chunk_tokens=mlp_chunk_tokens
        )
        if self.post_norm:
            mlp_out = self.mlp_post_norm(mlp_out, modality_slices=modality_slices)
        return hidden_states + mlp_out


class RefinerBlock(nn.Module):
    """Container holding ``layers`` to mirror upstream ``TransformerBlock`` state_dict keys."""

    def __init__(
        self,
        cfg: Magi2RefinerConfig,
        *,
        compute_dtype: mx.Dtype = mx.bfloat16,
    ) -> None:
        super().__init__()
        self.layers = [
            RefinerLayer(cfg, idx, compute_dtype=compute_dtype)
            for idx in range(cfg.num_layers)
        ]


class RefinerPostAdapter(nn.Module):
    """Final per-modality RMSNorm and linear projection back to latent channels (float32)."""

    def __init__(self, cfg: Magi2RefinerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.final_norm_video = MultiModalityRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.final_norm_audio = MultiModalityRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.final_linear_video = nn.Linear(cfg.hidden_size, cfg.video_in_channels, bias=False)
        self.final_linear_audio = nn.Linear(cfg.hidden_size, cfg.audio_in_channels, bias=False)

    def __call__(
        self,
        x: mx.array,
        video_idx: mx.array,
        audio_idx: mx.array,
    ) -> mx.array:
        out_ch = max(self.cfg.video_in_channels, self.cfg.audio_in_channels)
        x_out = mx.zeros((x.shape[0], out_ch), dtype=x.dtype)

        if video_idx.size > 0:
            xv = self.final_norm_video(x[video_idx].astype(mx.float32))
            xv = self.final_linear_video(xv).astype(x.dtype)
            if self.cfg.video_in_channels < out_ch:
                xv = mx.pad(xv, [(0, 0), (0, out_ch - self.cfg.video_in_channels)])
            x_out[video_idx] = xv

        if audio_idx.size > 0:
            xa = self.final_norm_audio(x[audio_idx].astype(mx.float32))
            xa = self.final_linear_audio(xa).astype(x.dtype)
            if self.cfg.audio_in_channels < out_ch:
                xa = mx.pad(xa, [(0, 0), (0, out_ch - self.cfg.audio_in_channels)])
            x_out[audio_idx] = xa

        return x_out


class Magi2RefinerModel(nn.Module):
    """Full MAGI-2 Refiner Transformer in MLX matching ``magi2_refiner.Transformer``."""

    def __init__(
        self,
        cfg: Magi2RefinerConfig,
        *,
        compute_dtype: mx.Dtype | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        if compute_dtype is None:
            compute_dtype = (
                mx.float32 if cfg.params_dtype == "float32" else mx.bfloat16
            )
        self.compute_dtype = compute_dtype
        self.pre_adapter = RefinerAdapter(cfg)
        self.block = RefinerBlock(cfg, compute_dtype=compute_dtype)
        self.post_adapter = RefinerPostAdapter(cfg)

    def __call__(
        self,
        x: mx.array,
        coords_mapping: mx.array,
        modality_mapping: mx.array,
        local_attn_handler: WindowLocalAttnHandler | None = None,
        *,
        chunk_blocks: int = 16,
        mlp_chunk_tokens: int = 16384,
    ) -> mx.array:
        mod_np = np.asarray(modality_mapping, dtype=np.int32)
        # Stable sort groups tokens by Modality (VIDEO=0, AUDIO=1, TEXT=2),
        # matching ModalityDispatcher in magi2_refiner.py.
        perm_np = np.argsort(mod_np, kind="stable").astype(np.int32)
        inv_perm_np = np.argsort(perm_np, kind="stable").astype(np.int32)
        counts = np.bincount(mod_np[perm_np], minlength=3)
        s0 = 0
        s1 = int(counts[0])
        s2 = s1 + int(counts[1])
        s3 = s2 + int(counts[2])
        modality_slices = ((s0, s1), (s1, s2), (s2, s3))

        video_idx = mx.array(np.nonzero(mod_np == int(Modality.VIDEO))[0].astype(np.int32))
        audio_idx = mx.array(np.nonzero(mod_np == int(Modality.AUDIO))[0].astype(np.int32))
        text_idx = mx.array(np.nonzero(mod_np == int(Modality.TEXT))[0].astype(np.int32))
        perm_mx = mx.array(perm_np)
        inv_perm_mx = mx.array(inv_perm_np)

        h, rope = self.pre_adapter(x, coords_mapping, video_idx, audio_idx, text_idx)
        h = h.astype(self.compute_dtype)
        h = h[perm_mx]
        mx.eval(h, rope)

        for layer in self.block.layers:
            h = layer(
                h,
                rope,
                perm_mx,
                inv_perm_mx,
                modality_slices,
                local_attn_handler=local_attn_handler,
                chunk_blocks=chunk_blocks,
                mlp_chunk_tokens=mlp_chunk_tokens,
            )
            mx.eval(h)

        h = h[inv_perm_mx]
        return self.post_adapter(h, video_idx, audio_idx)

    @staticmethod
    def resolve_safetensors_shards(ckpt_path: str | Path) -> list[Path]:
        """Discover safetensors shards from a single ``.safetensors`` file or ``refiner/`` dir."""
        root = Path(ckpt_path)
        if not root.exists():
            raise FileNotFoundError(f"Safetensors path does not exist: {root}")
        if root.is_file():
            if root.suffix != ".safetensors":
                raise ValueError(f"Expected .safetensors file, got {root}")
            return [root]
        index_path = root / "model.safetensors.index.json"
        if index_path.exists():
            with index_path.open("r", encoding="utf-8") as f:
                index = json.load(f)
            weight_map = index.get("weight_map", {})
            seen = list(dict.fromkeys(weight_map.values()))
            shards = [root / s for s in seen]
            missing_shards = [str(s) for s in shards if not s.is_file()]
            if missing_shards:
                raise FileNotFoundError(
                    f"Missing shard(s) referenced in {index_path}: {missing_shards[:4]}"
                )
            return shards
        shards = sorted(root.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {root}")
        return shards

    def load_from_safetensors_dir(
        self,
        ckpt_path: str | Path,
        *,
        strict: bool = True,
        ignore_buffers: Iterable[str] = ("pre_adapter.rope.bands",),
    ) -> dict[str, Any]:
        """Stream-load ``refiner/*.safetensors`` (dir or single file) into this MLX model.

        Avoids holding multiple copies of the 13.5 GB checkpoint in host RAM by
        loading and evaluating one shard at a time.
        """
        shards = self.resolve_safetensors_shards(ckpt_path)
        expected = {k: v for k, v in _flatten_params(self.parameters()).items()}
        ignored = set(ignore_buffers)
        loaded_keys: set[str] = set()
        unexpected_keys: list[str] = []

        for shard_path in shards:
            raw = mx.load(str(shard_path))
            pairs: list[tuple[str, mx.array]] = []
            for key, tensor in raw.items():
                if key in ignored:
                    continue
                if key not in expected:
                    unexpected_keys.append(key)
                    continue
                if tuple(tensor.shape) != tuple(expected[key].shape):
                    raise ValueError(
                        f"Shape mismatch for {key!r}: got {tuple(tensor.shape)}, "
                        f"expected {tuple(expected[key].shape)}"
                    )
                target_dtype = expected[key].dtype
                arr = tensor if tensor.dtype == target_dtype else tensor.astype(target_dtype)
                pairs.append((key, arr))
                loaded_keys.add(key)

            if pairs:
                self.load_weights(pairs, strict=False)
                mx.eval([p[1] for p in pairs])
            del raw, pairs
            gc.collect()

        missing_keys = sorted(set(expected.keys()) - loaded_keys - ignored)
        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(
                f"Safetensors load mismatch: missing={missing_keys[:8]} (total {len(missing_keys)}), "
                f"unexpected={unexpected_keys[:8]} (total {len(unexpected_keys)})"
            )
        return {
            "shards_loaded": len(shards),
            "tensors_loaded": len(loaded_keys),
            "missing_keys": missing_keys,
            "unexpected_keys": unexpected_keys,
        }

    def load_from_safetensors(
        self,
        ckpt_path: str | Path,
        *,
        strict: bool = True,
        ignore_buffers: Iterable[str] = ("pre_adapter.rope.bands",),
    ) -> dict[str, Any]:
        """Alias for :meth:`load_from_safetensors_dir` supporting single files and shard dirs."""
        return self.load_from_safetensors_dir(
            ckpt_path, strict=strict, ignore_buffers=ignore_buffers
        )


def _flatten_params(tree: Any, prefix: str = "") -> dict[str, mx.array]:
    out: dict[str, mx.array] = {}
    if isinstance(tree, mx.array):
        out[prefix] = tree
    elif isinstance(tree, dict):
        for k, v in tree.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_params(v, key))
    elif isinstance(tree, list):
        for idx, v in enumerate(tree):
            key = f"{prefix}.{idx}" if prefix else str(idx)
            out.update(_flatten_params(v, key))
    return out
