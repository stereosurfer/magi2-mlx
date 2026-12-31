"""Complete 40-layer pure-MLX MAGI-2 482B NVFP4 Diffusion Transformer + Ping-Pong SSD Streamer + 6-step DMD2 LoRA.

Matches SandAI-org/MAGI-2 (482B, 40L: Dense [0,1,38,39] + MoE [2..37], GQA 64Q/8KV + sinks, 4-axis 96-dim RoPE,
4-stream mHC, split swiglu7) while combining:
  - 16 KiB-aligned .mg2l NVFP4 shards + 4-thread F_NOCACHE preadv into reusable ping-pong buffers (~13 GiB/s)
  - Zero-dequantization runtime LoRA bypass (109 MB magi2_dmd2_v3 6-step Turbo LoRA)
  - Optional GQA Block-Sparse Attention (Sparse30) for video tokens (all audio/text tokens kept dense)
  - Both 16-step full quality and 6/8-step DMD2 shifted Euler denoising (no CFG)
"""
from __future__ import annotations

import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import numpy as np

from .layer import (
    ALIGN,
    F_NOCACHE,
    MAGIC,
    NUM_MODALITY,
    NVFP4_GROUP_SIZE,
    AUDIO,
    TEXT,
    VIDEO,
    _DTYPE_TO_NP,
    apply_rope_482b_mlx,
    grouped_linear_fp32_mlx,
    mhc_post_mlx,
    mhc_pre_mlx,
    rms_norm_grouped_mlx,
    swiglu7_chunk_mlx,
    swiglu7_chunk_scaled_mlx,
)
from .lora import LoRAAdapter, Magi2LoRABundle, load_magi2_lora
from .mhc_metal import mhc_post_metal, mhc_pre_metal

MM_LAYERS = frozenset({0, 1, 38, 39})
MOE_LAYERS = tuple(range(2, 38))
NUM_LAYERS = 40
HIDDEN_SIZE = 6144
NUM_STREAM = 4
HEAD_DIM = 128
NUM_HEADS_Q = 64
NUM_HEADS_KV = 8
REFERENCE_VIDEO_FPS = 12.5


# ---------------------------------------------------------------------------
# NVFP4 Linear with zero-dequant runtime LoRA bypass
# ---------------------------------------------------------------------------


@dataclass
class NVFP4LinearLoRA:
    """2D NVFP4 linear ([N, K//8] u32, [N, K//16] u8, scalar f32 scale2) with optional runtime LoRA bypass."""

    w_q: mx.array
    scales: mx.array
    scale2: mx.array
    out_features: int
    in_features: int
    num_modality: int = 1
    lora: LoRAAdapter | None = None
    _w_chunks: tuple[tuple[mx.array, mx.array], ...] | None = None

    def __post_init__(self) -> None:
        if self.num_modality > 1:
            wq_s = mx.split(self.w_q, self.num_modality, axis=0)
            sc_s = mx.split(self.scales, self.num_modality, axis=0)
            self._w_chunks = tuple(zip(wq_s, sc_s))

    def __call__(self, x: mx.array, sizes: list[int] | None = None, *, use_lora: bool = True) -> mx.array:
        s2 = self.scale2.astype(x.dtype)
        if self.num_modality == 1:
            y = (
                mx.quantized_matmul(
                    x,
                    self.w_q,
                    self.scales,
                    biases=None,
                    transpose=True,
                    group_size=NVFP4_GROUP_SIZE,
                    bits=4,
                    mode="nvfp4",
                )
                * s2
            )
            if use_lora and self.lora is not None:
                # Compute low-rank projection [S, in] -> [S, r] -> [S, out]
                h = mx.matmul(x, self.lora.a.T)
                delta = mx.matmul(h, self.lora.b.T)
                if self.lora.scale != 1.0:
                    delta = delta * mx.array(self.lora.scale, dtype=y.dtype)
                y = y + delta
            return y

        assert sizes is not None and self._w_chunks is not None
        parts = []
        off = 0
        for c, (wq_m, sc_m) in zip(sizes, self._w_chunks):
            if c > 0:
                ym = (
                    mx.quantized_matmul(
                        x[off : off + c],
                        wq_m,
                        sc_m,
                        biases=None,
                        transpose=True,
                        group_size=NVFP4_GROUP_SIZE,
                        bits=4,
                        mode="nvfp4",
                    )
                    * s2
                )
                parts.append(ym)
                off += c
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


# ---------------------------------------------------------------------------
# GQA Block-Sparse SDPA (Sparse30) with automatic grid divisor fallback
# ---------------------------------------------------------------------------


def _choose_block_grid(lat_shape: tuple[int, int, int]) -> tuple[int, int, int]:
    lt, lh, lw = lat_shape
    bt = 2 if (lt >= 4 and lt % 2 == 0) else 1
    bh = 4 if (lh % 4 == 0) else (2 if lh % 2 == 0 else 1)
    bw = 4 if (lw % 4 == 0) else (2 if lw % 2 == 0 else 1)
    return bt, bh, bw


def _aligned_q_ranges(
    n_vid: int,
    seq_len: int,
    frame_toks: int,
    qt: int,
    *,
    pin_first_frame: bool,
    bt: int = 1,
    nh_nw: int = 0,
    nt: int = 1,
    keep_frac: float = 1.0,
) -> list[tuple[int, int, int, int]]:
    q_step = max(1, int(qt))
    v_start = frame_toks if (pin_first_frame and n_vid > frame_toks) else 0
    out: list[tuple[int, int, int, int]] = [(0, v_start, 0, 0)] if v_start > 0 else []
    t_unit = max(1, int(bt)) * frame_toks
    u = max(1, q_step // t_unit)
    if nh_nw > 0 and keep_frac < 0.99:
        u = min(u, max(1, int(keep_frac * nt * 0.75)))
    v_step = u * t_unit
    for st in range(v_start, n_vid, v_step):
        en = min(st + v_step, n_vid)
        out.append((st, en, ((st - v_start) // t_unit) * nh_nw, ((en - v_start + t_unit - 1) // t_unit) * nh_nw))
    out.extend((st, min(st + q_step, seq_len), 0, 0) for st in range(n_vid, seq_len, q_step))
    return out


def _pin_self_scores(t_scores: mx.array, sb0: int, sb1: int, n_blk: int) -> mx.array:
    if sb1 <= sb0:
        return t_scores
    ar = mx.arange(n_blk, dtype=mx.int32)[None, :]
    return mx.where((ar >= sb0) & (ar < sb1), mx.array(1e9, dtype=mx.float32), t_scores.astype(mx.float32))


def gqa_block_sparse_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    sinks: mx.array,
    scale: float,
    *,
    n_vid: int,
    lat_shape: tuple[int, int, int],
    keep_frac: float = 0.30,
    q_tile: int = 4096,
    q_sub_blk: int = 128,
    pin_first_frame: bool = False,
    pin_self_blocks: bool = True,
) -> mx.array:
    """Video-block-sparse GQA SDPA with frame-aligned tiles, self-block pinning & dense audio/text/I2V f0."""
    _, Hq, S, D = q.shape
    Hkv = k.shape[1]
    rep = Hq // Hkv
    lt, lh, lw = lat_shape
    if n_vid != lt * lh * lw or n_vid < 1024 or keep_frac >= 0.99:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)

    v_start = 0
    eff_lt = lt
    k_f0: mx.array | None = None
    v_f0: mx.array | None = None
    if pin_first_frame and lt > 1:
        n_f0 = lh * lw
        if n_vid - n_f0 < 1024:
            return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)
        k_f0 = k[:, :, :n_f0, :]
        v_f0 = v[:, :, :n_f0, :]
        v_start = n_f0
        eff_lt = lt - 1

    eff_shape = (eff_lt, lh, lw)
    bt, bh, bw = _choose_block_grid(eff_shape)
    nt, nh, nw = eff_lt // bt, lh // bh, lw // bw
    n_blk, blk_sz = nt * nh * nw, bt * bh * bw
    k_sel = max(1, min(n_blk, int(round(keep_frac * n_blk))))
    if k_sel >= n_blk:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)

    k_blk = (
        k[0, :, v_start:n_vid, :]
        .reshape(Hkv, nt, bt, nh, bh, nw, bw, D)
        .transpose(0, 1, 3, 5, 2, 4, 6, 7)
        .reshape(Hkv, n_blk, blk_sz, D)
    )
    v_blk = (
        v[0, :, v_start:n_vid, :]
        .reshape(Hkv, nt, bt, nh, bh, nw, bw, D)
        .transpose(0, 1, 3, 5, 2, 4, 6, 7)
        .reshape(Hkv, n_blk, blk_sz, D)
    )
    k_alw = k[:, :, n_vid:, :] if n_vid < S else None
    v_alw = v[:, :, n_vid:, :] if n_vid < S else None

    k_mean = mx.mean(k_blk, axis=2)
    pad_q = (-S) % q_sub_blk
    q0 = q[0] if pad_q == 0 else mx.concatenate([q[0], mx.zeros((Hq, pad_q, D), dtype=q.dtype)], axis=1)
    n_sub = q0.shape[1] // q_sub_blk
    q_sub = mx.mean(q0.reshape(Hkv, rep, n_sub, q_sub_blk, D), axis=3)
    coarse_kv = mx.max(mx.matmul(q_sub, k_mean[:, None, :, :].transpose(0, 1, 3, 2)) * scale, axis=1)

    ranges = _aligned_q_ranges(
        n_vid, S, lh * lw, q_tile, pin_first_frame=pin_first_frame,
        bt=bt, nh_nw=nh * nw, nt=nt, keep_frac=keep_frac if pin_self_blocks else 1.0,
    )
    out_chunks = []
    for start, end, sb0, sb1 in ranges:
        sub0 = start // q_sub_blk
        sub1 = max(sub0 + 1, (end + q_sub_blk - 1) // q_sub_blk)
        tile_scores = mx.max(coarse_kv[:, sub0:sub1, :], axis=1)
        pin = pin_self_blocks and sb1 > sb0
        ks = min(n_blk, max(k_sel, sb1 - sb0)) if pin else k_sel
        if ks >= n_blk:
            out_tile = mx.fast.scaled_dot_product_attention(q[:, :, start:end, :], k, v, scale=scale, sinks=sinks)
        else:
            sel_scores = _pin_self_scores(tile_scores, sb0, sb1, n_blk) if pin else tile_scores
            top_idx = mx.argpartition(-sel_scores, kth=ks - 1, axis=-1)[:, :ks].astype(mx.uint32)
            sel_idx = top_idx[:, :, None, None]
            k_cat = mx.take_along_axis(k_blk, sel_idx, axis=1).reshape(1, Hkv, ks * blk_sz, D)
            v_cat = mx.take_along_axis(v_blk, sel_idx, axis=1).reshape(1, Hkv, ks * blk_sz, D)
            if k_f0 is not None and v_f0 is not None:
                k_cat = mx.concatenate([k_f0, k_cat], axis=2)
                v_cat = mx.concatenate([v_f0, v_cat], axis=2)
            if k_alw is not None and v_alw is not None:
                k_cat = mx.concatenate([k_cat, k_alw], axis=2)
                v_cat = mx.concatenate([v_cat, v_alw], axis=2)
            out_tile = mx.fast.scaled_dot_product_attention(q[:, :, start:end, :], k_cat, v_cat, scale=scale, sinks=sinks)
        mx.async_eval(out_tile)
        out_chunks.append(out_tile)
        if len(out_chunks) > 2:
            mx.eval(out_chunks[-3])
    mx.eval(out_chunks[-1])
    return mx.concatenate(out_chunks, axis=2) if len(out_chunks) > 1 else out_chunks[0]


# ---------------------------------------------------------------------------
# 4-Axis 96-dim FourierRoPE & Pre/Post Adapters
# ---------------------------------------------------------------------------


class FourierRope4AxisMLX:
    """Official 482B FourierRope: head_dim = hidden_size // num_heads_q = 96 -> 12 bands x 4 axes -> [S, 96]."""

    def __init__(self, rope_dim: int = 96, multimodal: bool = True) -> None:
        self.rope_dim = rope_dim
        self.multimodal = multimodal
        num_bands = rope_dim // 8  # 12
        exp = mx.arange(0, num_bands, dtype=mx.float32) / float(num_bands)
        self.bands = 1.0 / (10000.0**exp)

    def __call__(self, coords: mx.array) -> mx.array:
        c = coords.astype(mx.float32)
        first = 1 if self.multimodal else 0
        thw = c[:, first : first + 3]
        sizes = c[:, first + 3 : first + 6]
        refs = c[:, first + 6 : first + 9]
        unit = (refs == 1.0) & (sizes == 1.0)
        scales = mx.where(unit, 1.0, (refs - 1.0) / mx.where(unit, 1.0, sizes - 1.0))
        centers = (sizes - 1.0) / 2.0
        centers = mx.concatenate([mx.zeros((c.shape[0], 1), dtype=mx.float32), centers[:, 1:]], axis=-1)
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = mx.concatenate([c[:, :1], pos], axis=-1)
        proj = pos[:, :, None] * self.bands[None, None, :]  # [S, 4, 12]
        return mx.concatenate([mx.sin(proj), mx.cos(proj)], axis=1).reshape(c.shape[0], -1)


class PreAdapterMLX:
    """FP32 PreAdapter matching SandAI-org/MAGI-2 (loaded from shard 01 .mg2l)."""

    def __init__(self, tensors: dict[str, mx.array]) -> None:
        self.width = HIDDEN_SIZE * NUM_STREAM  # 24576
        self.vid_w = tensors["pre_adapter.video_embedder.weight"].astype(mx.float32)
        self.vid_b = tensors["pre_adapter.video_embedder.bias"].astype(mx.float32)
        self.txt_w = tensors["pre_adapter.text_embedder.weight"].astype(mx.float32)
        self.txt_b = tensors["pre_adapter.text_embedder.bias"].astype(mx.float32)
        self.aud_w = tensors["pre_adapter.audio_embedder.weight"].astype(mx.float32)
        self.aud_b = tensors["pre_adapter.audio_embedder.bias"].astype(mx.float32)
        self.rope = FourierRope4AxisMLX(rope_dim=HIDDEN_SIZE // NUM_HEADS_Q, multimodal=True)

    def __call__(self, x: mx.array, text: mx.array, modality_np: np.ndarray) -> mx.array:
        L = x.shape[0]
        out = mx.zeros((L, self.width), dtype=mx.bfloat16)

        txt_idx = np.nonzero(modality_np == TEXT)[0].astype(np.int32)
        if txt_idx.size > 0:
            emb = (mx.matmul(text.astype(mx.float32), self.txt_w.T) + self.txt_b).astype(mx.bfloat16)
            out[mx.array(txt_idx)] = emb

        for m, w, b in ((AUDIO, self.aud_w, self.aud_b), (VIDEO, self.vid_w, self.vid_b)):
            idx = np.nonzero(modality_np == m)[0].astype(np.int32)
            if idx.size > 0:
                idx_mx = mx.array(idx)
                in_c = w.shape[1]
                emb = (mx.matmul(x[idx_mx, :in_c].astype(mx.float32), w.T) + b).astype(mx.bfloat16)
                out[idx_mx] = emb
        return out


class PostAdapterMLX:
    """FP32 PostAdapter matching SandAI-org/MAGI-2 (loaded from shard 01 .mg2l)."""

    def __init__(self, tensors: dict[str, mx.array]) -> None:
        self.vid_w = tensors["post_adapter.final_linear_video.weight"].astype(mx.float32)  # [48, 24576]
        self.aud_w = tensors["post_adapter.final_linear_audio.weight"].astype(mx.float32)  # [64, 24576]
        self.out_dim = max(self.vid_w.shape[0], self.aud_w.shape[0])  # 64

    def __call__(self, x: mx.array, modality_np: np.ndarray) -> mx.array:
        L = x.shape[0]
        out = mx.zeros((L, self.out_dim), dtype=mx.float32)
        for m, w in ((VIDEO, self.vid_w), (AUDIO, self.aud_w)):
            idx = np.nonzero(modality_np == m)[0].astype(np.int32)
            if idx.size > 0:
                idx_mx = mx.array(idx)
                xn = rms_norm_grouped_mlx(x[idx_mx], None, [], 1e-6, mx.float32)
                y = mx.matmul(xn, w.T)
                if w.shape[0] < self.out_dim:
                    y = mx.concatenate([y, mx.zeros((idx.size, self.out_dim - w.shape[0]), dtype=mx.float32)], axis=-1)
                out[idx_mx] = y
        return out


# ---------------------------------------------------------------------------
# Dense Layer (mm_layers: 0, 1, 38, 39) & MoE Layer (2..37)
# ---------------------------------------------------------------------------


class Magi2DenseLayer482BMLX:
    """482B Dense TransformerLayer (layers 0, 1, 38, 39; num_modality=3 across Attention, DenseMLP, mHC)."""

    def __init__(self, tensors: dict[str, mx.array], layer_idx: int) -> None:
        p = f"block.layers.{layer_idx}"
        self.layer_idx = layer_idx
        self.q_size = NUM_HEADS_Q * HEAD_DIM
        self.kv_size = NUM_HEADS_KV * HEAD_DIM

        self.mhc_attn_w = tensors[f"{p}.mhc_attn.proj.weight"]
        self.mhc_attn_b = tensors[f"{p}.mhc_attn.bias"]
        self.mhc_mlp_w = tensors[f"{p}.mhc_mlp.proj.weight"]
        self.mhc_mlp_b = tensors[f"{p}.mhc_mlp.bias"]

        self.attn_pre_norm = tensors[f"{p}.attention.pre_norm.weight"]
        self.attn_g = tensors[f"{p}.attention.linear_g.weight"]
        self.attn_qkv = NVFP4LinearLoRA(
            tensors[f"{p}.attention.linear_qkv.w_q"],
            tensors[f"{p}.attention.linear_qkv.scales"],
            tensors[f"{p}.attention.linear_qkv.scale2"],
            out_features=10240,
            in_features=6144,
            num_modality=NUM_MODALITY,
        )
        self.attn_proj = NVFP4LinearLoRA(
            tensors[f"{p}.attention.linear_proj.w_q"],
            tensors[f"{p}.attention.linear_proj.scales"],
            tensors[f"{p}.attention.linear_proj.scale2"],
            out_features=6144,
            in_features=8192,
            num_modality=NUM_MODALITY,
        )
        self.q_norm = tensors[f"{p}.attention.q_norm.weight"]
        self.k_norm = tensors[f"{p}.attention.k_norm.weight"]
        self.sinks = tensors[f"{p}.attention.sinks"].astype(mx.bfloat16)

        self.mlp_pre_norm = tensors[f"{p}.mlp.pre_norm.weight"]
        self.mlp_gu = NVFP4LinearLoRA(
            tensors[f"{p}.mlp.gate_up_proj.w_q"],
            tensors[f"{p}.mlp.gate_up_proj.scales"],
            tensors[f"{p}.mlp.gate_up_proj.scale2"],
            out_features=32768,
            in_features=6144,
            num_modality=NUM_MODALITY,
        )
        self.mlp_down = NVFP4LinearLoRA(
            tensors[f"{p}.mlp.down_proj.w_q"],
            tensors[f"{p}.mlp.down_proj.scales"],
            tensors[f"{p}.mlp.down_proj.scale2"],
            out_features=6144,
            in_features=16384,
            num_modality=NUM_MODALITY,
        )

    def run_attention(
        self,
        x: mx.array,
        rope: mx.array,
        sizes: list[int],
        perm: mx.array | None,
        inv_perm: mx.array | None,
        *,
        sparse_keep_frac: float | None = None,
        n_vid: int = 0,
        lat_shape: tuple[int, int, int] = (1, 1, 1),
        pin_first_frame: bool = False,
    ) -> mx.array:
        rows = x.shape[0]
        xn = rms_norm_grouped_mlx(x, self.attn_pre_norm, sizes, 1e-6, mx.bfloat16)
        g = grouped_linear_fp32_mlx(xn.astype(mx.float32), self.attn_g, sizes, NUM_MODALITY)
        qkv = self.attn_qkv(xn, sizes)
        q = qkv[:, : self.q_size].reshape(rows, NUM_HEADS_Q, HEAD_DIM)
        k = qkv[:, self.q_size : self.q_size + self.kv_size].reshape(rows, NUM_HEADS_KV, HEAD_DIM)
        v = qkv[:, self.q_size + self.kv_size :].reshape(rows, NUM_HEADS_KV, HEAD_DIM)

        q = rms_norm_grouped_mlx(q, self.q_norm, sizes, 1e-6, mx.float32)
        k = rms_norm_grouped_mlx(k, self.k_norm, sizes, 1e-6, mx.float32)
        if inv_perm is not None:
            q, k, v = q[inv_perm], k[inv_perm], v[inv_perm]
        q = apply_rope_482b_mlx(q, rope).transpose(1, 0, 2)[None]
        k = apply_rope_482b_mlx(k, rope).transpose(1, 0, 2)[None]
        v = v.transpose(1, 0, 2)[None]

        scale = 1.0 / math.sqrt(HEAD_DIM)
        if sparse_keep_frac is not None:
            out = gqa_block_sparse_sdpa(
                q, k, v, self.sinks, scale, n_vid=n_vid, lat_shape=lat_shape,
                keep_frac=sparse_keep_frac, pin_first_frame=pin_first_frame,
            )[0].transpose(1, 0, 2)
        else:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=self.sinks)[0].transpose(1, 0, 2)
        if perm is not None:
            out = out[perm]
        gate = mx.sigmoid(g).reshape(rows, NUM_HEADS_Q, 1)
        out = (out.astype(mx.float32) * gate).reshape(rows, self.q_size).astype(mx.bfloat16)
        return self.attn_proj(out, sizes)

    def __call__(
        self,
        x: mx.array,
        rope: mx.array,
        sizes: list[int],
        perm: mx.array | None = None,
        inv_perm: mx.array | None = None,
        *,
        sparse_keep_frac: float | None = None,
        n_vid: int = 0,
        lat_shape: tuple[int, int, int] = (1, 1, 1),
        pin_first_frame: bool = False,
        fast_mhc: bool = False,
        mhc_proj_dtype: str = "fp32",
    ) -> mx.array:
        s = x.reshape(x.shape[0], NUM_STREAM, HIDDEN_SIZE)
        _pre = (lambda *a, **kw: mhc_pre_metal(*a, proj_dtype=mhc_proj_dtype, **kw)) if fast_mhc else mhc_pre_mlx
        _post = mhc_post_metal if fast_mhc else mhc_post_mlx
        hp, hr, inp = _pre(s, self.mhc_attn_w, self.mhc_attn_b, sizes, num_modality=NUM_MODALITY)
        a_out = self.run_attention(
            inp, rope, sizes, perm, inv_perm, sparse_keep_frac=sparse_keep_frac,
            n_vid=n_vid, lat_shape=lat_shape, pin_first_frame=pin_first_frame,
        )
        s = _post(s, a_out, hp, hr)
        mx.eval(s)

        hp, hr, inp = _pre(s, self.mhc_mlp_w, self.mhc_mlp_b, sizes, num_modality=NUM_MODALITY)
        xn = rms_norm_grouped_mlx(inp, self.mlp_pre_norm, sizes, 1e-6, mx.bfloat16)
        mlp_out = self.mlp_down(swiglu7_chunk_mlx(self.mlp_gu(xn, sizes)), sizes)
        s = _post(s, mlp_out, hp, hr)
        return s.reshape(x.shape[0], -1)


class Magi2MoELayer482BFullMLX:
    """482B MoE TransformerLayer (layers 2..37) with runtime DMD2 LoRA bypass & optional Sparse30 GQA."""

    def __init__(
        self,
        tensors: dict[str, mx.array],
        layer_idx: int,
        lora_adapters: dict[str, LoRAAdapter] | None = None,
    ) -> None:
        p = f"block.layers.{layer_idx}"
        la = lora_adapters or {}
        self.layer_idx = layer_idx
        self.q_size = NUM_HEADS_Q * HEAD_DIM
        self.kv_size = NUM_HEADS_KV * HEAD_DIM
        self.moe_num_heads = 16
        self.moe_experts = 256
        self.moe_head_dim = 512
        self.moe_top_k = 8
        self.moe_route_scale = 5.16

        self.mhc_attn_w = tensors[f"{p}.mhc_attn.proj.weight"]
        self.mhc_attn_b = tensors[f"{p}.mhc_attn.bias"]
        self.mhc_mlp_w = tensors[f"{p}.mhc_mlp.proj.weight"]
        self.mhc_mlp_b = tensors[f"{p}.mhc_mlp.bias"]

        self.attn_pre_norm = tensors[f"{p}.attention.pre_norm.weight"]
        self.attn_g = tensors[f"{p}.attention.linear_g.weight"]
        self.attn_qkv = NVFP4LinearLoRA(
            tensors[f"{p}.attention.linear_qkv.w_q"],
            tensors[f"{p}.attention.linear_qkv.scales"],
            tensors[f"{p}.attention.linear_qkv.scale2"],
            out_features=10240,
            in_features=6144,
            num_modality=1,
            lora=la.get("attention.linear_qkv"),
        )
        self.attn_proj = NVFP4LinearLoRA(
            tensors[f"{p}.attention.linear_proj.w_q"],
            tensors[f"{p}.attention.linear_proj.scales"],
            tensors[f"{p}.attention.linear_proj.scale2"],
            out_features=6144,
            in_features=8192,
            num_modality=1,
            lora=la.get("attention.linear_proj"),
        )
        self.q_norm = tensors[f"{p}.attention.q_norm.weight"]
        self.k_norm = tensors[f"{p}.attention.k_norm.weight"]
        self.sinks = tensors[f"{p}.attention.sinks"].astype(mx.bfloat16)

        self.mlp_pre_norm = tensors[f"{p}.mlp.pre_norm.weight"]
        self.split_linear = NVFP4LinearLoRA(
            tensors[f"{p}.mlp.split_linear.w_q"],
            tensors[f"{p}.mlp.split_linear.scales"],
            tensors[f"{p}.mlp.split_linear.scale2"],
            out_features=8192,
            in_features=6144,
            num_modality=1,
            lora=la.get("mlp.split_linear"),
        )
        self.merge_linear = NVFP4LinearLoRA(
            tensors[f"{p}.mlp.merge_linear.w_q"],
            tensors[f"{p}.mlp.merge_linear.scales"],
            tensors[f"{p}.mlp.merge_linear.scale2"],
            out_features=6144,
            in_features=8192,
            num_modality=1,
            lora=la.get("mlp.merge_linear"),
        )
        self.shared_gu = NVFP4LinearLoRA(
            tensors[f"{p}.mlp.shared_gate_up_proj.w_q"],
            tensors[f"{p}.mlp.shared_gate_up_proj.scales"],
            tensors[f"{p}.mlp.shared_gate_up_proj.scale2"],
            out_features=4096,
            in_features=6144,
            num_modality=1,
            lora=la.get("mlp.shared_gate_up_proj"),
        )
        self.shared_down = NVFP4LinearLoRA(
            tensors[f"{p}.mlp.shared_down_proj.w_q"],
            tensors[f"{p}.mlp.shared_down_proj.scales"],
            tensors[f"{p}.mlp.shared_down_proj.scale2"],
            out_features=6144,
            in_features=2048,
            num_modality=1,
            lora=la.get("mlp.shared_down_proj"),
        )
        self.mod_gu = NVFP4LinearLoRA(
            tensors[f"{p}.mlp.modality_gate_up_proj.w_q"],
            tensors[f"{p}.mlp.modality_gate_up_proj.scales"],
            tensors[f"{p}.mlp.modality_gate_up_proj.scale2"],
            out_features=4096,
            in_features=6144,
            num_modality=NUM_MODALITY,
        )
        self.mod_down = NVFP4LinearLoRA(
            tensors[f"{p}.mlp.modality_down_proj.w_q"],
            tensors[f"{p}.mlp.modality_down_proj.scales"],
            tensors[f"{p}.mlp.modality_down_proj.scale2"],
            out_features=6144,
            in_features=2048,
            num_modality=NUM_MODALITY,
        )

        self.router_w = tensors[f"{p}.mlp.moe_mlp.router.weight"].astype(mx.float32).reshape(16, 256, 512)
        self.router_bias = tensors[f"{p}.mlp.moe_mlp.router.expert_bias"].astype(mx.float32).reshape(16, 1, 256)
        self.w_gu_q = tensors[f"{p}.mlp.moe_mlp.W_gate_up.w_q"]
        self.w_gu_s = tensors[f"{p}.mlp.moe_mlp.W_gate_up.scales"]
        self.w_gu_s2 = tensors[f"{p}.mlp.moe_mlp.W_gate_up.scale2"]
        self.w_d_q = tensors[f"{p}.mlp.moe_mlp.W_down.w_q"]
        self.w_d_s = tensors[f"{p}.mlp.moe_mlp.W_down.scales"]
        self.w_d_s2 = tensors[f"{p}.mlp.moe_mlp.W_down.scale2"]

    def run_attention(
        self,
        x: mx.array,
        rope: mx.array,
        sizes: list[int],
        perm: mx.array | None,
        inv_perm: mx.array | None,
        *,
        use_lora: bool = True,
        sparse_keep_frac: float | None = None,
        n_vid: int = 0,
        lat_shape: tuple[int, int, int] = (1, 1, 1),
        pin_first_frame: bool = False,
    ) -> mx.array:
        rows = x.shape[0]
        xn = rms_norm_grouped_mlx(x, self.attn_pre_norm, sizes, 1e-6, mx.bfloat16)
        g = mx.matmul(xn.astype(mx.float32), self.attn_g.T)
        qkv = self.attn_qkv(xn, use_lora=use_lora)
        q = qkv[:, : self.q_size].reshape(rows, NUM_HEADS_Q, HEAD_DIM)
        k = qkv[:, self.q_size : self.q_size + self.kv_size].reshape(rows, NUM_HEADS_KV, HEAD_DIM)
        v = qkv[:, self.q_size + self.kv_size :].reshape(rows, NUM_HEADS_KV, HEAD_DIM)

        q = rms_norm_grouped_mlx(q, self.q_norm, sizes, 1e-6, mx.float32)
        k = rms_norm_grouped_mlx(k, self.k_norm, sizes, 1e-6, mx.float32)
        if inv_perm is not None:
            q, k, v = q[inv_perm], k[inv_perm], v[inv_perm]
        q = apply_rope_482b_mlx(q, rope).transpose(1, 0, 2)[None]
        k = apply_rope_482b_mlx(k, rope).transpose(1, 0, 2)[None]
        v = v.transpose(1, 0, 2)[None]

        scale = 1.0 / math.sqrt(HEAD_DIM)
        if sparse_keep_frac is not None:
            out = gqa_block_sparse_sdpa(
                q, k, v, self.sinks, scale, n_vid=n_vid, lat_shape=lat_shape,
                keep_frac=sparse_keep_frac, pin_first_frame=pin_first_frame,
            )[0].transpose(1, 0, 2)
        else:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=self.sinks)[0].transpose(1, 0, 2)
        if perm is not None:
            out = out[perm]
        gate = mx.sigmoid(g).reshape(rows, NUM_HEADS_Q, 1)
        out = (out.astype(mx.float32) * gate).reshape(rows, self.q_size).astype(mx.bfloat16)
        return self.attn_proj(out, use_lora=use_lora)

    def run_moe_mlp(
        self,
        x_mid: mx.array,
        chunk_tokens: int = 16384,
        head_eval_stride: int = 4,
    ) -> mx.array:
        S = x_mid.shape[0]
        xh = x_mid.reshape(S, self.moe_num_heads, self.moe_head_dim)
        logits = mx.einsum("shd,hed->hse", xh.astype(mx.float32), self.router_w)
        scores = mx.sigmoid(logits)
        biased = scores + self.router_bias
        ids = mx.argpartition(-biased, kth=self.moe_top_k - 1, axis=-1)[..., : self.moe_top_k]
        top_scores = mx.take_along_axis(scores, ids, axis=-1)
        probs = top_scores / (mx.sum(top_scores, axis=-1, keepdims=True) + 1e-12) * self.moe_route_scale

        def _head_chunk(xh_h: mx.array, e_flat: mx.array, p_flat: mx.array, h: int, slen: int) -> mx.array:
            order = mx.argsort(e_flat)
            e_sorted = e_flat[order].astype(mx.uint32)
            tok_ids = (order // self.moe_top_k).astype(mx.uint32)
            x_g = xh_h[tok_ids][:, None, :]
            base, end = h * self.moe_experts, (h + 1) * self.moe_experts

            gu = mx.gather_qmm(
                x_g,
                self.w_gu_q[base:end],
                self.w_gu_s[base:end],
                biases=None,
                lhs_indices=None,
                rhs_indices=e_sorted,
                transpose=True,
                group_size=NVFP4_GROUP_SIZE,
                bits=4,
                mode="nvfp4",
                sorted_indices=True,
            )[:, 0, :]
            gu_s2_tok = self.w_gu_s2[base:end][e_sorted][:, None]
            act = swiglu7_chunk_scaled_mlx(gu, gu_s2_tok)

            down = mx.gather_qmm(
                act[:, None, :],
                self.w_d_q[base:end],
                self.w_d_s[base:end],
                biases=None,
                lhs_indices=None,
                rhs_indices=e_sorted,
                transpose=True,
                group_size=NVFP4_GROUP_SIZE,
                bits=4,
                mode="nvfp4",
                sorted_indices=True,
            )[:, 0, :]
            p_eff = (p_flat[order].astype(mx.float32) * self.w_d_s2[base:end][e_sorted])[:, None]
            weighted = down.astype(mx.float32) * p_eff
            acc = mx.zeros((slen, self.moe_head_dim), dtype=mx.float32)
            acc = acc.at[tok_ids].add(weighted)
            return acc.astype(x_mid.dtype)

        head_outs: list[mx.array] = []
        for h in range(self.moe_num_heads):
            if S <= chunk_tokens:
                out_h = _head_chunk(xh[:, h, :], ids[h].reshape(-1), probs[h].reshape(-1), h, S)
                mx.async_eval(out_h)
            else:
                parts = []
                for start in range(0, S, chunk_tokens):
                    end_s = min(start + chunk_tokens, S)
                    p_out = _head_chunk(
                        xh[start:end_s, h, :],
                        ids[h, start:end_s].reshape(-1),
                        probs[h, start:end_s].reshape(-1),
                        h,
                        end_s - start,
                    )
                    mx.async_eval(p_out)
                    parts.append(p_out)
                    if len(parts) > 1:
                        mx.eval(parts[-2])
                mx.eval(parts[-1])
                out_h = mx.concatenate(parts, axis=0)
            head_outs.append(out_h)
            if head_eval_stride > 0 and (h + 1) % head_eval_stride == 0:
                mx.eval(*head_outs[-head_eval_stride:])
        return mx.stack(head_outs, axis=1).reshape(S, 8192)

    def run_mlp(
        self,
        x: mx.array,
        sizes: list[int],
        *,
        use_lora: bool = True,
        chunk_tokens: int = 16384,
        head_eval_stride: int = 4,
    ) -> mx.array:
        xn = rms_norm_grouped_mlx(x, self.mlp_pre_norm, sizes, 1e-6, mx.bfloat16)
        routed = self.merge_linear(
            self.run_moe_mlp(
                self.split_linear(xn, use_lora=use_lora),
                chunk_tokens=chunk_tokens,
                head_eval_stride=head_eval_stride,
            ),
            use_lora=use_lora,
        )
        shared = self.shared_down(swiglu7_chunk_mlx(self.shared_gu(xn, use_lora=use_lora)), use_lora=use_lora)
        specific = self.mod_down(swiglu7_chunk_mlx(self.mod_gu(xn, sizes)), sizes)
        return routed + (shared + specific)

    def __call__(
        self,
        x: mx.array,
        rope: mx.array,
        sizes: list[int],
        perm: mx.array | None = None,
        inv_perm: mx.array | None = None,
        *,
        use_lora: bool = True,
        chunk_tokens: int = 16384,
        head_eval_stride: int = 4,
        sparse_keep_frac: float | None = None,
        n_vid: int = 0,
        lat_shape: tuple[int, int, int] = (1, 1, 1),
        pin_first_frame: bool = False,
        fast_mhc: bool = False,
        mhc_proj_dtype: str = "fp32",
    ) -> mx.array:
        s = x.reshape(x.shape[0], NUM_STREAM, HIDDEN_SIZE)
        _pre = (lambda *a, **kw: mhc_pre_metal(*a, proj_dtype=mhc_proj_dtype, **kw)) if fast_mhc else mhc_pre_mlx
        _post = mhc_post_metal if fast_mhc else mhc_post_mlx
        hp, hr, inp = _pre(s, self.mhc_attn_w, self.mhc_attn_b, sizes, num_modality=1)
        a_out = self.run_attention(
            inp,
            rope,
            sizes,
            perm,
            inv_perm,
            use_lora=use_lora,
            sparse_keep_frac=sparse_keep_frac,
            n_vid=n_vid,
            lat_shape=lat_shape,
            pin_first_frame=pin_first_frame,
        )
        s = _post(s, a_out, hp, hr)
        mx.eval(s)

        hp, hr, inp = _pre(s, self.mhc_mlp_w, self.mhc_mlp_b, sizes, num_modality=1)
        mlp_out = self.run_mlp(
            inp, sizes, use_lora=use_lora, chunk_tokens=chunk_tokens, head_eval_stride=head_eval_stride
        )
        s = _post(s, mlp_out, hp, hr)
        return s.reshape(x.shape[0], -1)

    def forward_batch(
        self,
        h_list: list[mx.array],
        ropes: list[mx.array],
        sizes_list: list[list[int]],
        perms: list[mx.array | None],
        inv_perms: list[mx.array | None],
        *,
        use_lora: bool = True,
        chunk_tokens: int = 16384,
        head_eval_stride: int = 4,
        sparse_keep_frac: float | None = None,
        n_vids: list[int] | None = None,
        lat_shapes: list[tuple[int, int, int]] | None = None,
        pin_first_frames: list[bool] | None = None,
        fast_mhc: bool = False,
        mhc_proj_dtype: str = "fp32",
    ) -> list[mx.array]:
        """Run B clips with isolated Attention and fused shared-weight MoE + shared MLP."""
        bsz = len(h_list)
        nv = n_vids if n_vids is not None else [0] * bsz
        ls = lat_shapes if lat_shapes is not None else [(1, 1, 1)] * bsz
        pff = pin_first_frames if pin_first_frames is not None else [False] * bsz
        if bsz == 1:
            return [
                self.__call__(
                    h_list[0],
                    ropes[0],
                    sizes_list[0],
                    perms[0],
                    inv_perms[0],
                    use_lora=use_lora,
                    chunk_tokens=chunk_tokens,
                    head_eval_stride=head_eval_stride,
                    sparse_keep_frac=sparse_keep_frac,
                    n_vid=nv[0],
                    lat_shape=ls[0],
                    pin_first_frame=pff[0],
                    fast_mhc=fast_mhc,
                    mhc_proj_dtype=mhc_proj_dtype,
                )
            ]

        _pre = (lambda *a, **kw: mhc_pre_metal(*a, proj_dtype=mhc_proj_dtype, **kw)) if fast_mhc else mhc_pre_mlx
        _post = mhc_post_metal if fast_mhc else mhc_post_mlx
        xn_list: list[mx.array] = []
        lens: list[int] = []
        clip_states: list[tuple[mx.array, mx.array, mx.array, mx.array, int]] = []
        for idx in range(bsz):
            x_c = h_list[idx]
            rows_c = int(x_c.shape[0])
            sizes_c = sizes_list[idx]
            s_c = x_c.reshape(rows_c, NUM_STREAM, HIDDEN_SIZE)
            hp_a, hr_a, inp_a = _pre(s_c, self.mhc_attn_w, self.mhc_attn_b, sizes_c, num_modality=1)
            a_out = self.run_attention(
                inp_a,
                ropes[idx],
                sizes_c,
                perms[idx],
                inv_perms[idx],
                use_lora=use_lora,
                sparse_keep_frac=sparse_keep_frac,
                n_vid=nv[idx],
                lat_shape=ls[idx],
                pin_first_frame=pff[idx],
            )
            s_c = _post(s_c, a_out, hp_a, hr_a)

            hp_m, hr_m, inp_m = _pre(s_c, self.mhc_mlp_w, self.mhc_mlp_b, sizes_c, num_modality=1)
            xn_c = rms_norm_grouped_mlx(inp_m, self.mlp_pre_norm, sizes_c, 1e-6, mx.bfloat16)
            mod_c = self.mod_down(swiglu7_chunk_mlx(self.mod_gu(xn_c, sizes_c)), sizes_c)
            xn_list.append(xn_c)
            lens.append(rows_c)
            clip_states.append((s_c, hp_m, hr_m, mod_c, rows_c))

        mx.eval(*xn_list, *[cs[0] for cs in clip_states], *[cs[3] for cs in clip_states])
        xn_all = mx.concatenate(xn_list, axis=0)
        routed_all = self.merge_linear(
            self.run_moe_mlp(
                self.split_linear(xn_all, use_lora=use_lora),
                chunk_tokens=chunk_tokens,
                head_eval_stride=head_eval_stride,
            ),
            use_lora=use_lora,
        )
        shared_all = self.shared_down(swiglu7_chunk_mlx(self.shared_gu(xn_all, use_lora=use_lora)), use_lora=use_lora)
        comb_all = routed_all + shared_all

        outs: list[mx.array] = []
        off = 0
        for s_c, hp_m, hr_m, mod_c, rows_c in clip_states:
            mlp_c = comb_all[off : off + rows_c] + mod_c
            off += rows_c
            outs.append(_post(s_c, mlp_c, hp_m, hr_m).reshape(rows_c, -1))
        return outs


# ---------------------------------------------------------------------------
# High-speed Ping-Pong F_NOCACHE preadv .mg2l Streamer (~13 GiB/s)
# ---------------------------------------------------------------------------


@dataclass
class StreamTelemetry:
    cache_hits: int = 0
    disk_reads: int = 0
    disk_bytes: int = 0
    pread_seconds: float = 0.0
    ingest_seconds: float = 0.0
    wait_seconds: float = 0.0

    @property
    def pread_gib_per_s(self) -> float:
        return (self.disk_bytes / (1024**3)) / self.pread_seconds if self.pread_seconds > 0 else 0.0


def _read_mg2l_header(path: Path) -> tuple[dict[str, Any], int]:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        head = os.pread(fd, 16, 0)
        if head[:8] != MAGIC:
            raise ValueError(f"Bad magic in {path}")
        hdr_len = struct.unpack("<Q", head[8:16])[0]
        hdr = json.loads(os.pread(fd, hdr_len, 16).decode("utf-8"))
        data_start = ((16 + hdr_len + ALIGN - 1) // ALIGN) * ALIGN
        return hdr, data_start
    finally:
        os.close(fd)


class PingPongMG2LStreamer:
    """Pins N MoE layers in unified RAM and streams the rest with 4-thread F_NOCACHE preadv into 2 ping-pong buffers."""

    def __init__(
        self,
        layer_paths: dict[int, Path],
        *,
        resident_moe_layers: int = 8,
        io_threads: int = 4,
        lora: Magi2LoRABundle | None = None,
    ) -> None:
        self.layer_paths = {int(k): Path(v) for k, v in layer_paths.items()}
        self.moe_order = sorted(k for k in self.layer_paths if k in MOE_LAYERS)
        self.resident_count = max(0, min(resident_moe_layers, len(self.moe_order)))
        self.resident_ids = set(self.moe_order[: self.resident_count])
        self.streamed_order = [k for k in self.moe_order if k not in self.resident_ids]
        self.lora = lora
        self.io_threads = io_threads

        self.resident: dict[int, Magi2MoELayer482BFullMLX] = {}
        self.stats = StreamTelemetry()
        self._io_pool = concurrent.futures.ThreadPoolExecutor(max_workers=io_threads, thread_name_prefix="mg2l-preadv")
        self._prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mg2l-prefetch")
        self._inflight: dict[int, concurrent.futures.Future[tuple[Magi2MoELayer482BFullMLX, dict[str, float]]]] = {}
        self._slot = 0

        # Pre-allocate a single reusable staging buffer (prefetch_pool max_workers=1, copied into mx.array before return)
        max_payload = 0
        for idx in self.streamed_order:
            hdr, _ = _read_mg2l_header(self.layer_paths[idx])
            max_payload = max(max_payload, int(hdr["payload_bytes"]))
        self._bufs = [np.empty(max_payload, dtype=np.uint8)] if max_payload else []

    def _load_tensors(self, path: Path, buf: np.ndarray | None) -> tuple[dict[str, mx.array], dict[str, float]]:
        t0 = time.perf_counter()
        fd = os.open(str(path), os.O_RDONLY)
        try:
            fcntl.fcntl(fd, F_NOCACHE, 1)
            head = os.pread(fd, 16, 0)
            if head[:8] != MAGIC:
                raise ValueError(f"Bad magic in {path}")
            hdr_len = struct.unpack("<Q", head[8:16])[0]
            hdr = json.loads(os.pread(fd, hdr_len, 16).decode("utf-8"))
            data_start = ((16 + hdr_len + ALIGN - 1) // ALIGN) * ALIGN
            payload_bytes = int(hdr["payload_bytes"])
            dst = buf if (buf is not None and len(buf) >= payload_bytes) else np.empty(payload_bytes, dtype=np.uint8)

            stride = (payload_bytes // self.io_threads) & ~4095
            ranges = [
                (i * stride, payload_bytes if i == self.io_threads - 1 else (i + 1) * stride)
                for i in range(self.io_threads)
            ]

            def _worker(seg: tuple[int, int]) -> None:
                s, e = seg
                mv = memoryview(dst)[s:e]
                pos = 0
                tot = e - s
                while pos < tot:
                    sz = min(32 * 1024 * 1024, tot - pos)
                    n = os.preadv(fd, [mv[pos : pos + sz]], data_start + s + pos)
                    if n <= 0:
                        raise EOFError(f"Short read in {path} at {s + pos}/{e}")
                    pos += n

            list(self._io_pool.map(_worker, ranges))
        finally:
            os.close(fd)
        t_read = time.perf_counter() - t0

        t1 = time.perf_counter()
        out: dict[str, mx.array] = {}
        bf16_keys: list[str] = []
        for m in hdr["tensors"]:
            s, e = m["offset"], m["offset"] + m["nbytes"]
            np_dt = _DTYPE_TO_NP[m["dtype"]]
            # Pure host-buffer ingest (no lazy GPU ops in background thread; bf16 view happens on main thread)
            out[m["name"]] = mx.array(dst[s:e].view(np_dt).reshape(m["shape"]))
            if m["dtype"] == "bfloat16":
                bf16_keys.append(m["name"])
        t_ingest = time.perf_counter() - t1
        return out, {"pread_s": t_read, "ingest_s": t_ingest, "bytes": float(payload_bytes), "bf16_keys": bf16_keys}

    def _finalize_moe_layer(
        self, layer_idx: int, tensors: dict[str, mx.array], st: dict[str, Any]
    ) -> Magi2MoELayer482BFullMLX:
        # Must run on the main thread so lazy ops (view/astype/split) bind to the main thread's GPU stream.
        for k in st.get("bf16_keys", ()):
            tensors[k] = tensors[k].view(mx.bfloat16)
        la = self.lora.for_layer(layer_idx) if self.lora is not None else None
        return Magi2MoELayer482BFullMLX(tensors, layer_idx, lora_adapters=la)

    def preload_resident(self) -> float:
        t0 = time.perf_counter()
        for idx in sorted(self.resident_ids):
            if idx not in self.resident:
                tensors, st = self._load_tensors(self.layer_paths[idx], buf=None)
                self.resident[idx] = self._finalize_moe_layer(idx, tensors, st)
        return time.perf_counter() - t0

    def prefetch(self, layer_idx: int) -> None:
        if layer_idx in self.resident or layer_idx in self._inflight or layer_idx not in self.layer_paths:
            return
        buf = self._bufs[0] if self._bufs else None
        self._inflight[layer_idx] = self._prefetch_pool.submit(self._load_tensors, self.layer_paths[layer_idx], buf)

    def acquire(self, layer_idx: int, next_layer_idx: int | None = None) -> tuple[Magi2MoELayer482BFullMLX, bool]:
        """Returns (layer, is_resident). Launches prefetch for next_layer_idx immediately."""
        if layer_idx in self.resident:
            if next_layer_idx is not None:
                self.prefetch(next_layer_idx)
            self.stats.cache_hits += 1
            return self.resident[layer_idx], True

        t0 = time.perf_counter()
        fut = self._inflight.pop(layer_idx, None)
        if fut is not None:
            tensors, st = fut.result()
        else:
            buf = self._bufs[0] if self._bufs else None
            tensors, st = self._load_tensors(self.layer_paths[layer_idx], buf)
        lyr = self._finalize_moe_layer(layer_idx, tensors, st)
        if next_layer_idx is not None:
            self.prefetch(next_layer_idx)
        self.stats.wait_seconds += time.perf_counter() - t0
        self.stats.disk_reads += 1
        self.stats.disk_bytes += int(st["bytes"])
        self.stats.pread_seconds += st["pread_s"]
        self.stats.ingest_seconds += st["ingest_s"]
        return lyr, False

    def close(self) -> None:
        for fut in self._inflight.values():
            fut.cancel()
        self._inflight.clear()
        self.resident.clear()
        self._bufs.clear()
        self._prefetch_pool.shutdown(wait=False)
        self._io_pool.shutdown(wait=False)


# ---------------------------------------------------------------------------
# Full 40-Layer Model Container
# ---------------------------------------------------------------------------


def shard_filename_for_index(shard_num: int) -> str:
    if shard_num == 1:
        return "shard_01_adapters.mg2l"
    layer_idx = shard_num - 2
    kind = "dense" if layer_idx in MM_LAYERS else "moe"
    return f"layer_{layer_idx:02d}_{kind}_nvfp4.mg2l"


class Magi2Model482BMLX:
    """Complete 40-layer MAGI-2 482B pure-MLX model (Adapters + 4 Dense + 36 Streamed/Resident MoE)."""

    def __init__(
        self,
        mg2l_dir: str | Path,
        *,
        resident_moe_layers: int = 8,
        lora_path: str | Path | None = None,
        lora_strength: float = 1.0,
        skip_edge_lora: bool = True,
        sparse_keep_frac: float | None = None,
        chunk_tokens: int = 16384,
        head_eval_stride: int = 4,
        mlx_cache_limit_gib: float = 12.0,
        fast_mhc: bool = False,
        mhc_proj_dtype: str = "fp32",
    ) -> None:
        self.mg2l_dir = Path(mg2l_dir)
        self.sparse_keep_frac = sparse_keep_frac
        self.chunk_tokens = chunk_tokens
        self.head_eval_stride = head_eval_stride
        self.mlx_cache_limit_gib = mlx_cache_limit_gib
        self.fast_mhc = fast_mhc
        self.mhc_proj_dtype = mhc_proj_dtype
        if mlx_cache_limit_gib > 0:
            limit_bytes = int(mlx_cache_limit_gib * (1024**3))
            mx.set_cache_limit(limit_bytes)
            print(f"[magi2-482b] MLX cache limit set to {mlx_cache_limit_gib:.1f} GiB", flush=True)
        self.lora = (
            load_magi2_lora(lora_path, strength=lora_strength, skip_edge_layers=skip_edge_lora)
            if lora_path is not None
            else None
        )

        # Load shard 1 (PreAdapter + PostAdapter) and 4 Dense layers [0, 1, 38, 39] (~3.2 GiB total)
        def _load_static(p: Path) -> dict[str, mx.array]:
            from .layer import load_mlx_bin_nocache
            t, _ = load_mlx_bin_nocache(p, num_threads=4)
            return t

        ad_path = self.mg2l_dir / shard_filename_for_index(1)
        ad_t = _load_static(ad_path)
        self.pre_adapter = PreAdapterMLX(ad_t)
        self.post_adapter = PostAdapterMLX(ad_t)

        self.dense_layers: dict[int, Magi2DenseLayer482BMLX] = {}
        for lidx in sorted(MM_LAYERS):
            lp = self.mg2l_dir / shard_filename_for_index(lidx + 2)
            self.dense_layers[lidx] = Magi2DenseLayer482BMLX(_load_static(lp), lidx)

        moe_paths = {lidx: self.mg2l_dir / shard_filename_for_index(lidx + 2) for lidx in MOE_LAYERS}
        self.streamer = PingPongMG2LStreamer(
            moe_paths, resident_moe_layers=resident_moe_layers, io_threads=4, lora=self.lora
        )
        t_pin = self.streamer.preload_resident()
        print(
            f"[magi2-482b] loaded adapters + 4 dense + {len(self.streamer.resident)} resident MoE layers "
            f"in {t_pin:.1f}s (streamed={len(self.streamer.streamed_order)}, "
            f"lora={self.lora.total_adapters if self.lora else 0}, sparse={sparse_keep_frac})",
            flush=True,
        )

    def forward_batch(
        self,
        items: list[dict[str, Any]],
        *,
        use_lora: bool = True,
        log_layers: bool = False,
    ) -> list[mx.array]:
        """Run B clips sharing each streamed MoE shard read (edge layers 0,1,38,39 are always dense)."""
        bsz = len(items)
        perms: list[mx.array] = []
        inv_perms: list[mx.array] = []
        sizes_list: list[list[int]] = []
        ropes: list[mx.array] = []
        h_list: list[mx.array] = []
        n_vids: list[int] = []
        lat_shapes: list[tuple[int, int, int]] = []
        pin_first_frames: list[bool] = []
        mod_nps: list[np.ndarray] = []

        for it in items:
            modality_np = it["modality_np"]
            perm_np = np.argsort(modality_np, kind="stable").astype(np.int32)
            inv_perm_np = np.argsort(perm_np).astype(np.int32)
            sizes = [int(c) for c in np.bincount(modality_np, minlength=NUM_MODALITY).tolist()]
            perm = mx.array(perm_np)
            inv_perm = mx.array(inv_perm_np)
            rope = self.pre_adapter.rope(it["coords"])
            hidden = self.pre_adapter(it["x"], it["text"], modality_np)
            tf = it["time_features"]
            t_dim = tf.shape[-1]
            hidden = mx.concatenate([tf.astype(hidden.dtype), hidden[:, t_dim:]], axis=-1)
            hidden = hidden[perm]

            mod_nps.append(modality_np)
            perms.append(perm)
            inv_perms.append(inv_perm)
            sizes_list.append(sizes)
            ropes.append(rope)
            h_list.append(hidden)
            n_vids.append(int(it["n_vid"]))
            lat_shapes.append(tuple(it["lat_shape"]))
            pin_first_frames.append(bool(it.get("pin_first_frame", False)))

        # Kick off first streamed MoE shard BEFORE dense layers 0 and 1 run!
        if self.streamer.streamed_order:
            self.streamer.prefetch(self.streamer.streamed_order[0])

        total_toks = sum(int(h.shape[0]) for h in h_list)
        eff_chunk = self.chunk_tokens
        if bsz > 1 and total_toks > 32768:
            eff_stride = min(self.head_eval_stride, 2)
        else:
            eff_stride = self.head_eval_stride

        for lidx in range(NUM_LAYERS):
            t_l0 = time.perf_counter() if log_layers else 0.0
            if lidx in MM_LAYERS:
                # Edge layers [0, 1, 38, 39] stay 100% dense (avoids documented ~25% Layer 39 sparse error).
                dlyr = self.dense_layers[lidx]
                h_list = [
                    dlyr(
                        h_list[i],
                        ropes[i],
                        sizes_list[i],
                        perms[i],
                        inv_perms[i],
                        sparse_keep_frac=None,
                        n_vid=n_vids[i],
                        lat_shape=lat_shapes[i],
                        pin_first_frame=pin_first_frames[i],
                        fast_mhc=self.fast_mhc,
                        mhc_proj_dtype=self.mhc_proj_dtype,
                    )
                    for i in range(bsz)
                ]
                mx.eval(*h_list)
            else:
                nxt = lidx + 1 if (lidx + 1) in MOE_LAYERS else None
                lyr, is_res = self.streamer.acquire(lidx, next_layer_idx=nxt)
                h_list = lyr.forward_batch(
                    h_list,
                    ropes,
                    sizes_list,
                    perms,
                    inv_perms,
                    use_lora=use_lora,
                    chunk_tokens=eff_chunk,
                    head_eval_stride=eff_stride,
                    sparse_keep_frac=self.sparse_keep_frac,
                    n_vids=n_vids,
                    lat_shapes=lat_shapes,
                    pin_first_frames=pin_first_frames,
                    fast_mhc=self.fast_mhc,
                    mhc_proj_dtype=self.mhc_proj_dtype,
                )
                # Exactly 1 layer-boundary sync so streamed weights can be dropped safely without pipeline thrash
                mx.eval(*h_list)
                if not is_res:
                    del lyr
            if log_layers and lidx in (0, 1, 2, 3, 4, 5, 10, 20, 30, 37, 39):
                dt_l = time.perf_counter() - t_l0
                act_gib = mx.get_active_memory() / (1024**3)
                cac_gib = mx.get_cache_memory() / (1024**3)
                pr = self.streamer.stats.pread_gib_per_s
                print(
                    f"[step1-layer] L{lidx:02d} dt={dt_l:.2f}s active={act_gib:.2f}GiB cache={cac_gib:.2f}GiB pread={pr:.2f}GiB/s",
                    flush=True,
                )

        outs = [self.post_adapter(h_list[i][inv_perms[i]], mod_nps[i]) for i in range(bsz)]
        mx.eval(*outs)
        return outs

    def __call__(
        self,
        x: mx.array,
        text: mx.array,
        coords: mx.array,
        modality_np: np.ndarray,
        time_features: mx.array,
        *,
        n_vid: int,
        lat_shape: tuple[int, int, int],
        use_lora: bool = True,
    ) -> mx.array:
        return self.forward_batch(
            [
                {
                    "x": x,
                    "text": text,
                    "coords": coords,
                    "modality_np": modality_np,
                    "time_features": time_features,
                    "n_vid": n_vid,
                    "lat_shape": lat_shape,
                }
            ],
            use_lora=use_lora,
        )[0]

    def close(self) -> None:
        self.streamer.close()


# ---------------------------------------------------------------------------
# Sequence Builder & Shifted Euler Solver (16-step Full / 6-step & 8-step DMD2)
# ---------------------------------------------------------------------------

SIZES = {
    "360p": {"16:9": (640, 352), "9:16": (352, 640), "4:3": (576, 432), "3:4": (432, 576), "1:1": (480, 480)},
    "540p": {"16:9": (896, 512), "9:16": (512, 896), "4:3": (832, 624), "3:4": (624, 832), "1:1": (720, 720), "21:9": (1120, 480)},
    "720p": {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1120, 832), "3:4": (832, 1120), "1:1": (960, 960), "21:9": (1472, 640)},
}


def latent_lengths(seconds: float, fps: float, stride: int = 4) -> tuple[int, int]:
    tail = 1 if fps == 25.0 else 0
    frames = seconds * fps
    snapped = round(frames) if math.isclose(frames, round(frames), abs_tol=1e-6) else frames
    video = max(1, math.ceil((snapped - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * 44100.0 / 1024.0))


def shifted_sigmas(steps: int, shift: float) -> np.ndarray:
    t = np.linspace(1.0, 0.0, steps + 1, dtype=np.float32)
    return (shift * t / (1.0 + (shift - 1.0) * t)).astype(np.float32)


def sinusoidal_time_embedding(dim: int, position: mx.array) -> mx.array:
    pos = position.astype(mx.float32) * 1000.0
    half = dim // 2
    freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / float(half))
    args = pos[:, None] * freqs[None, :]
    return mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)


def _get_coords_3d(shape: tuple[int, int, int], ref_shape: tuple[int, int, int], t_pos: np.ndarray | None = None) -> np.ndarray:
    T, H, W = shape
    t = np.arange(T, dtype=np.float32) if t_pos is None else np.asarray(t_pos, dtype=np.float32)
    gt, gh, gw = np.meshgrid(t, np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    flat = np.stack([gt, gh, gw], axis=-1).reshape(-1, 3)
    meta = np.broadcast_to(np.array([T, H, W, *ref_shape], dtype=np.float32)[None, :], (flat.shape[0], 6))
    return np.concatenate([flat, meta], axis=-1)


def _to_4axis(coords3: np.ndarray, axis0: np.ndarray, zero_thw: bool = False) -> np.ndarray:
    thw = np.zeros_like(coords3[:, :3]) if zero_thw else coords3[:, :3]
    return np.concatenate([axis0[:, None].astype(np.float32), thw, coords3[:, 3:]], axis=-1)


@dataclass
class ReferencesMLX:
    """Reference latents in slot order per kind (matching upstream data_proxy.py)."""

    audios: list[mx.array] = field(default_factory=list)  # [A_ref, 64] normalized
    images: list[mx.array] = field(default_factory=list)  # [48, 1, h, w] normalized
    videos: list[mx.array] = field(default_factory=list)  # [48, t, h, w] normalized
    audio_parents: list[int] = field(default_factory=list)


def unipc2_schedule(steps: int, shift: float) -> np.ndarray:
    """MAGI-2 paired LogSNR schedule for no-LoRA 8-step UniPC BH2 (port of alisson-anjos/MAGI-2-ComfyUI)."""
    if steps < 3:
        t = np.linspace(1.0, 0.0, steps + 1, dtype=np.float64)
    else:
        bound = math.log(15.0)
        lin = np.linspace(bound, -bound, steps - 1, dtype=np.float64)
        u = 1.0 / (1.0 + np.exp(-lin))
        t = np.concatenate([np.ones(1, dtype=np.float64), u, np.zeros(1, dtype=np.float64)])
    return (shift * t / (1.0 + (shift - 1.0) * t)).astype(np.float32)


class UniPC2RF:
    """Second-order UniPC BH2 rectified-flow solver (one instance per modality)."""

    def __init__(self) -> None:
        self.state: dict[str, Any] = {}

    def reset(self) -> None:
        self.state = {}

    def advance(self, x: mx.array, velocity: mx.array, sigma: float, target: float) -> mx.array:
        s, t = float(sigma), float(target)
        xf = x.astype(mx.float32)
        clean = xf - s * velocity.astype(mx.float32)
        if t == 0.0:
            self.reset()
            return clean

        old = self.state
        if old:
            xf = old["base"] + old["weight"] * (
                old["history"] + old["correct"] * (clean - old["clean"])
            )
        ratio = t / s
        weight = 1.0 - ratio
        base = ratio * xf + weight * clean
        if s == 1.0:
            self.reset()
            return base

        h = math.log((1.0 - t) * s / (t * (1.0 - s)))
        result, history, correct = base, 0.0, 0.5
        if old:
            r = -old["h"] / h
            b = math.expm1(-h)
            b1 = (b / (-h) - 1.0) / b
            b2 = (2.0 * (b / (-h) - 1.0) / (-h) - 1.0) / b
            a = (b2 - b1) / (r - 1.0)
            slope = (old["clean"] - clean) / r
            result = base + 0.5 * weight * slope
            history, correct = a * slope, b1 - a
        self.state = {
            "base": base,
            "weight": weight,
            "history": history,
            "correct": correct,
            "clean": clean,
            "h": h,
        }
        return result


def build_4axis_coords(
    grid: tuple[int, int, int],
    fps: float,
    audio_len: int,
    text_len: int,
    *,
    refs: ReferencesMLX | None = None,
    stride: int = 4,
    time_pos_fps: float = 5.0,
    audio_latent_fps: float = 44100.0 / 1024.0,
) -> np.ndarray:
    """Exact 4-axis coordinates for T2V / I2V / R2V (matching upstream data_proxy.py)."""
    T, H, W = grid
    vid_sec = (1.0 + (T - 1) * stride) / fps if T > 0 else 0.0
    aud_sec = audio_len / audio_latent_fps if audio_len > 0 else 0.0
    seconds = max(vid_sec, aud_sec)

    def _vid_pos(latent_t: int, vfps: float, span: float | None = None) -> np.ndarray:
        sec = ((1.0 + (latent_t - 1) * stride) / vfps if latent_t > 0 else 0.0) if span is None else span
        if latent_t == 1:
            return np.zeros((1,), dtype=np.float32)
        chunk = (sec - 1.0 / vfps) / (latent_t - 1)
        return (
            np.concatenate([np.zeros((1,), dtype=np.float32), 1.0 / vfps + chunk * (np.arange(latent_t - 1, dtype=np.float32) + 0.5)])
            * time_pos_fps
        )

    def _aud_pos(n: int, start: float, span: float | None = None) -> np.ndarray:
        step = (1.0 / audio_latent_fps) if span is None else (span / n)
        return start + (np.arange(n, dtype=np.float32) + 0.5) * step * time_pos_fps

    parts: list[np.ndarray] = []
    cursor = 0
    v_c = _get_coords_3d((T, H, W), (T, H, W), _vid_pos(T, fps, seconds))
    parts.append(_to_4axis(v_c, np.full((v_c.shape[0],), cursor, dtype=np.float32)))
    cursor += 1
    if audio_len > 0:
        a_c = _get_coords_3d((audio_len, 1, 1), (audio_len, 1, 1), _aud_pos(audio_len, 0.0, seconds))
        parts.append(_to_4axis(a_c, np.full((a_c.shape[0],), cursor, dtype=np.float32)))
        cursor += 1
    if text_len > 0:
        t_c = _get_coords_3d((text_len, 1, 1), (1, 1, 1))
        parts.append(_to_4axis(t_c, np.arange(cursor, cursor + text_len, dtype=np.float32), zero_thw=True))
        cursor += text_len + 1

    if refs is not None and (refs.audios or refs.images or refs.videos):
        paired = {p: k for k, p in enumerate(refs.audio_parents) if p != -1}
        slots: list[tuple[tuple[str, int], float]] = [
            (("audio", k), audio.shape[0] / audio_latent_fps)
            for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents))
            if parent == -1
        ]
        slots += [(("image", k), 0.0) for k in range(len(refs.images))]
        for k, video in enumerate(refs.videos):
            span = (1.0 + (video.shape[1] - 1) * stride) / REFERENCE_VIDEO_FPS
            if k in paired:
                span = max(span, refs.audios[paired[k]].shape[0] / audio_latent_fps)
            slots.append((("video", k), span))

        where: dict[tuple[str, int], tuple[int, float]] = {}
        start_t = (seconds + 1.0) * time_pos_fps
        for key, span in slots:
            where[key] = (cursor, start_t)
            cursor += 1
            start_t += (span + 1.0) * time_pos_fps

        for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents)):
            group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
            n = audio.shape[0]
            ra_c = _get_coords_3d((n, 1, 1), (n, 1, 1), _aud_pos(n, t0))
            parts.append(_to_4axis(ra_c, np.full((ra_c.shape[0],), group, dtype=np.float32)))
        for k, image in enumerate(refs.images):
            group, t0 = where[("image", k)]
            ih, iw = int(image.shape[-2]), int(image.shape[-1])
            ri_c = _get_coords_3d((1, ih, iw), (1, ih, iw), np.array([t0], dtype=np.float32))
            parts.append(_to_4axis(ri_c, np.full((ri_c.shape[0],), group, dtype=np.float32)))
        for k, video in enumerate(refs.videos):
            group, t0 = where[("video", k)]
            vt, vh, vw = int(video.shape[1]), int(video.shape[2]), int(video.shape[3])
            rv_c = _get_coords_3d((vt, vh, vw), (vt, vh, vw), t0 + _vid_pos(vt, REFERENCE_VIDEO_FPS))
            parts.append(_to_4axis(rv_c, np.full((rv_c.shape[0],), group, dtype=np.float32)))

    return np.concatenate(parts, axis=0)


def sample_noise_deterministic(shape: tuple[int, ...], *, seed: int, stream: str) -> mx.array:
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    seed64 = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    rng = np.random.default_rng(seed64)
    return mx.array(rng.standard_normal(shape, dtype=np.float32))


def _latent_to_tokens_np(lat: mx.array) -> np.ndarray:
    c = int(lat.shape[0])
    arr = np.asarray(lat.astype(mx.float32))
    return np.ascontiguousarray(arr.reshape(c, -1).T)


def _align_guide_audio(guide: mx.array, audio_len: int) -> mx.array:
    g = guide.astype(mx.float32)
    cur = int(g.shape[0])
    if cur == audio_len:
        return g
    if cur > audio_len:
        return g[:audio_len]
    return mx.concatenate([g, mx.zeros((audio_len - cur, g.shape[1]), dtype=mx.float32)], axis=0)


def _mix_variation_noise(
    base: mx.array,
    *,
    stream: str,
    variation: float,
    variation_seed: int | None,
) -> mx.array:
    if variation <= 0.0 or variation_seed is None:
        return base
    alt = sample_noise_deterministic(tuple(base.shape), seed=variation_seed, stream=stream)
    denom = math.sqrt((1.0 - variation) ** 2 + variation ** 2)
    return ((1.0 - variation) * base + variation * alt) / denom


def denoise_482b_batch(
    model: Magi2Model482BMLX,
    *,
    clips: list[dict[str, Any]],
    grid: tuple[int, int, int],
    fps: float,
    audio_len: int,
    steps: int = 6,
    sampler: str = "euler",
    audio_sampler: str = "same",
    unipc_schedule: str = "logsnr",
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    lora_first_step: int = 1,
) -> tuple[list[mx.array], list[mx.array], list[dict[str, float]]]:
    """Run B clips simultaneously sharing every streamed MoE SSD read (per-clip isolated Attention & solvers)."""
    bsz = len(clips)
    if bsz == 0:
        raise ValueError("clips must be non-empty")

    T, H, W = grid
    V = T * H * W
    A = audio_len

    if sampler not in ("euler", "unipc2"):
        raise ValueError(f"Unsupported sampler {sampler!r}; expected 'euler' or 'unipc2'")
    eff_a_sampler = sampler if audio_sampler == "same" else audio_sampler
    if eff_a_sampler not in ("euler", "unipc2"):
        raise ValueError(f"Unsupported audio_sampler {audio_sampler!r}; expected 'same', 'euler' or 'unipc2'")
    if unipc_schedule not in ("logsnr", "shifted"):
        raise ValueError(f"Unsupported unipc_schedule {unipc_schedule!r}; expected 'logsnr' or 'shifted'")

    v_ts = unipc2_schedule(steps, video_shift) if (sampler == "unipc2" and unipc_schedule == "logsnr") else shifted_sigmas(steps, video_shift)
    a_ts = unipc2_schedule(steps, audio_shift) if (eff_a_sampler == "unipc2" and unipc_schedule == "logsnr") else shifted_sigmas(steps, audio_shift)

    clip_ctx: list[dict[str, Any]] = []
    for ci, c in enumerate(clips):
        tf = c["text_features"]
        L = int(tf.shape[0])
        refs: ReferencesMLX | None = c.get("refs")
        first_lat: mx.array | None = c.get("first_frame_latent")
        guide_aud_raw: mx.array | None = c.get("guide_audio_latent")
        guide_aud = _align_guide_audio(guide_aud_raw, A) if (guide_aud_raw is not None and A > 0) else None
        seed = int(c.get("seed", 42))
        var = float(c.get("variation", 0.0))
        var_seed = c.get("variation_seed")
        svar_raw = c.get("sound_variation")
        svar = var if (svar_raw is None or float(svar_raw) < 0.0) else float(svar_raw)

        ref_chunks: list[tuple[int, np.ndarray]] = []
        if refs is not None:
            for a_ref in refs.audios:
                ref_chunks.append((AUDIO, np.asarray(a_ref.astype(mx.float32))))
            for im_ref in refs.images:
                ref_chunks.append((VIDEO, _latent_to_tokens_np(im_ref)))
            for vid_ref in refs.videos:
                ref_chunks.append((VIDEO, _latent_to_tokens_np(vid_ref)))

        sizes = [V, A, L] + [rows.shape[0] for _, rows in ref_chunks]
        total = sum(sizes)
        mod_kinds = [VIDEO, AUDIO, TEXT] + [m for m, _ in ref_chunks]
        modality_np = np.repeat(np.array(mod_kinds, dtype=np.int32), np.array(sizes, dtype=np.int64))
        coords = mx.array(build_4axis_coords(grid, fps, A, L, refs=refs))

        static_x = np.zeros((total, 64), dtype=np.float32)
        off = V + A + L
        for _, rows in ref_chunks:
            static_x[off : off + rows.shape[0], : rows.shape[1]] = rows
            off += rows.shape[0]

        v0 = sample_noise_deterministic((48, T, H, W), seed=seed, stream="base_video")
        a0 = sample_noise_deterministic((A, 64), seed=seed, stream="base_audio")
        v0 = _mix_variation_noise(v0, stream="var_video", variation=var, variation_seed=var_seed)
        a0 = _mix_variation_noise(a0, stream="var_audio", variation=svar, variation_seed=var_seed)

        clip_ctx.append({
            "text_bf16": tf.astype(mx.bfloat16),
            "coords": coords,
            "modality_np": modality_np,
            "static_x": static_x,
            "total": total,
            "first_lat": first_lat,
            "guide_aud": guide_aud,
            "video": v0,
            "audio": a0,
            "v_solver": UniPC2RF() if sampler == "unipc2" else None,
            "a_solver": UniPC2RF() if eff_a_sampler == "unipc2" else None,
        })

    def _hold_vid(v: mx.array, first_lat: mx.array | None) -> mx.array:
        if first_lat is None:
            return v
        return mx.concatenate([first_lat.astype(v.dtype), v[:, 1:]], axis=1)

    def _hold_aud(a: mx.array, guide_aud: mx.array | None) -> mx.array:
        if guide_aud is None:
            return a
        return guide_aud.astype(a.dtype)

    step_logs: list[dict[str, float]] = []
    for i in range(steps):
        t0 = time.perf_counter()
        use_lora = (model.lora is not None) and ((i + 1) >= lora_first_step)
        batch_items: list[dict[str, Any]] = []
        for ctx in clip_ctx:
            ctx["video"] = _hold_vid(ctx["video"], ctx["first_lat"])
            ctx["audio"] = _hold_aud(ctx["audio"], ctx["guide_aud"])
            x_np = ctx["static_x"].copy()
            x_np[:V, :48] = _latent_to_tokens_np(ctx["video"])
            if A > 0:
                x_np[V : V + A, :64] = np.asarray(ctx["audio"].astype(mx.float32))

            vt = np.full((T,), v_ts[i], dtype=np.float32)
            if ctx["first_lat"] is not None:
                vt[0] = 0.0
            raw_t = np.zeros((ctx["total"],), dtype=np.float32)
            raw_t[:V] = np.repeat(vt, H * W)
            if A > 0:
                raw_t[V : V + A] = 0.0 if ctx["guide_aud"] is not None else float(a_ts[i])

            batch_items.append({
                "x": mx.array(x_np),
                "text": ctx["text_bf16"],
                "coords": ctx["coords"],
                "modality_np": ctx["modality_np"],
                "time_features": sinusoidal_time_embedding(64, mx.array(raw_t)),
                "n_vid": V,
                "lat_shape": grid,
                "pin_first_frame": ctx["first_lat"] is not None,
            })

        outs = model.forward_batch(batch_items, use_lora=use_lora, log_layers=(i == 0))
        eval_list: list[mx.array] = []
        dv = float(v_ts[i] - v_ts[i + 1])
        da = float(a_ts[i] - a_ts[i + 1])
        for ctx, out in zip(clip_ctx, outs):
            v_vel = mx.transpose(out[:V, :48].reshape(T, H, W, 48), (3, 0, 1, 2))
            a_vel = out[V : V + A]
            if ctx["v_solver"] is not None:
                v_next = ctx["v_solver"].advance(ctx["video"], v_vel, float(v_ts[i]), float(v_ts[i + 1]))
            else:
                v_next = ctx["video"] - v_vel * dv
            if ctx["a_solver"] is not None:
                a_next = ctx["a_solver"].advance(ctx["audio"], a_vel, float(a_ts[i]), float(a_ts[i + 1]))
            else:
                a_next = ctx["audio"] - a_vel * da
            ctx["video"] = _hold_vid(v_next, ctx["first_lat"])
            ctx["audio"] = _hold_aud(a_next, ctx["guide_aud"])
            eval_list.extend([ctx["video"], ctx["audio"]])
        mx.eval(*eval_list)

        dt = time.perf_counter() - t0
        st = model.streamer.stats
        step_logs.append({
            "step": i + 1,
            "dt_s": round(dt, 2),
            "dt_per_clip_s": round(dt / bsz, 2),
            "batch_size": bsz,
            "use_lora": bool(use_lora),
            "v_sigma": round(float(v_ts[i]), 4),
            "a_sigma": round(float(a_ts[i]), 4),
            "pread_gib_s": round(st.pread_gib_per_s, 2),
            "wait_s": round(st.wait_seconds, 2),
        })
        print(
            f"[magi2-482b] [{sampler} B={bsz} lora={int(use_lora)}] step {i + 1}/{steps} done in {dt:.1f}s "
            f"({dt / bsz:.1f}s/clip, pread={st.pread_gib_per_s:.2f} GiB/s, wait={st.wait_seconds:.1f}s)",
            flush=True,
        )
    return [c["video"] for c in clip_ctx], [c["audio"] for c in clip_ctx], step_logs


def denoise_482b(
    model: Magi2Model482BMLX,
    *,
    grid: tuple[int, int, int],
    fps: float,
    audio_len: int,
    text_features: mx.array,
    seed: int = 42,
    steps: int = 6,
    sampler: str = "euler",
    audio_sampler: str = "same",
    unipc_schedule: str = "logsnr",
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    first_frame_latent: mx.array | None = None,
    refs: ReferencesMLX | None = None,
    guide_audio_latent: mx.array | None = None,
    lora_first_step: int = 1,
    variation: float = 0.0,
    variation_seed: int | None = None,
    sound_variation: float | None = None,
) -> tuple[mx.array, mx.array, list[dict[str, float]]]:
    """Run no-CFG denoising with shifted Euler (6/8-step DMD2 or 16-step) or UniPC2 BH2 LogSNR (8-step no-LoRA)."""
    vids, auds, step_logs = denoise_482b_batch(
        model,
        clips=[
            {
                "text_features": text_features,
                "seed": seed,
                "first_frame_latent": first_frame_latent,
                "refs": refs,
                "guide_audio_latent": guide_audio_latent,
                "variation": variation,
                "variation_seed": variation_seed,
                "sound_variation": sound_variation,
            }
        ],
        grid=grid,
        fps=fps,
        audio_len=audio_len,
        steps=steps,
        sampler=sampler,
        audio_sampler=audio_sampler,
        unipc_schedule=unipc_schedule,
        video_shift=video_shift,
        audio_shift=audio_shift,
        lora_first_step=lora_first_step,
    )
    return vids[0], auds[0], step_logs


def denoise_euler_482b(
    model: Magi2Model482BMLX,
    *,
    grid: tuple[int, int, int],
    fps: float,
    audio_len: int,
    text_features: mx.array,
    seed: int = 42,
    steps: int = 6,
    video_shift: float = 7.0,
    audio_shift: float = 3.0,
    first_frame_latent: mx.array | None = None,
) -> tuple[mx.array, mx.array, list[dict[str, float]]]:
    return denoise_482b(
        model,
        grid=grid,
        fps=fps,
        audio_len=audio_len,
        text_features=text_features,
        seed=seed,
        steps=steps,
        sampler="euler",
        video_shift=video_shift,
        audio_shift=audio_shift,
        first_frame_latent=first_frame_latent,
    )
