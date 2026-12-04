"""Magi2SelfAttention with native 1D bfloat16 SDPA sinks, QK-Norm, 3D RoPE, Q-Tile chunking, and block-sparse KV hook."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx

from .config import TokenLayout
from .mhc import rms_norm


def split_packed_rope(rope: mx.array) -> tuple[mx.array, mx.array]:
    """Split packed [..., 2*R] RoPE tensor (sin || cos, matching golden ref) into (cos, sin)."""
    half = rope.shape[-1] // 2
    sin = rope[..., :half]
    cos = rope[..., half:]
    return cos, sin


def build_3d_rope_freqs(
    num_frames: int,
    lat_h: int,
    lat_w: int,
    *,
    num_audio_tokens: int = 0,
    num_text_tokens: int = 0,
    axis_dims: tuple[int, int, int] = (32, 32, 32),
    theta: float = 10000.0,
    dtype: mx.Dtype = mx.float32,
) -> tuple[mx.array, mx.array]:
    """Construct 3D RoPE (cos, sin) of shape [S, sum(axis_dims)//2] for [video, audio, text].

    Default axis_dims=(32, 32, 32) matches MAGI-2 Preview's 96-dim (48 pair) 3D RoPE
    leaving the remaining 32 dims of D=128 unrotated.
    """
    dt, dh, dw = axis_dims
    if dt % 2 != 0 or dh % 2 != 0 or dw % 2 != 0:
        raise ValueError(f"Each axis dim must be even, got {axis_dims}")

    def _inv_freq(dim_axis: int) -> mx.array:
        exponents = mx.arange(0, dim_axis, 2, dtype=mx.float32) / float(dim_axis)
        return 1.0 / (theta**exponents)

    inv_t = _inv_freq(dt)
    inv_h = _inv_freq(dh)
    inv_w = _inv_freq(dw)

    # Video 3D grid positions (t, h, w)
    t_pos = mx.arange(num_frames, dtype=mx.float32)[:, None, None]
    h_pos = mx.arange(lat_h, dtype=mx.float32)[None, :, None]
    w_pos = mx.arange(lat_w, dtype=mx.float32)[None, None, :]

    tt = mx.broadcast_to(t_pos, (num_frames, lat_h, lat_w)).reshape(-1)
    hh = mx.broadcast_to(h_pos, (num_frames, lat_h, lat_w)).reshape(-1)
    ww = mx.broadcast_to(w_pos, (num_frames, lat_h, lat_w)).reshape(-1)

    ang_t = tt[:, None] * inv_t[None, :]
    ang_h = hh[:, None] * inv_h[None, :]
    ang_w = ww[:, None] * inv_w[None, :]
    vid_angles = mx.concatenate([ang_t, ang_h, ang_w], axis=-1)  # [N_vid, 48]

    parts = [vid_angles]
    # Audio & text 1D continuation along temporal axis (diagonal/zero spatial coords)
    if num_audio_tokens > 0:
        a_pos = mx.arange(num_audio_tokens, dtype=mx.float32) + float(num_frames)
        ang_a_t = a_pos[:, None] * inv_t[None, :]
        zeros_hw = mx.zeros((num_audio_tokens, (dh + dw) // 2), dtype=mx.float32)
        parts.append(mx.concatenate([ang_a_t, zeros_hw], axis=-1))

    if num_text_tokens > 0:
        offset = float(num_frames + num_audio_tokens)
        x_pos = mx.arange(num_text_tokens, dtype=mx.float32) + offset
        ang_x_t = x_pos[:, None] * inv_t[None, :]
        zeros_hw = mx.zeros((num_text_tokens, (dh + dw) // 2), dtype=mx.float32)
        parts.append(mx.concatenate([ang_x_t, zeros_hw], axis=-1))

    angles = mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
    return mx.cos(angles).astype(dtype), mx.sin(angles).astype(dtype)


@mx.compile
def _rope_non_interleaved(
    x1: mx.array,
    x2: mx.array,
    c: mx.array,
    s: mx.array,
) -> mx.array:
    """Compiled non-interleaved 3D RoPE rotation in float32, returning x1.dtype."""
    x1f = x1.astype(mx.float32)
    x2f = x2.astype(mx.float32)
    cf = c.astype(mx.float32)
    sf = s.astype(mx.float32)
    o1 = x1f * cf - x2f * sf
    o2 = x2f * cf + x1f * sf
    rotated = mx.concatenate([o1, o2], axis=-1)
    return rotated if x1.dtype == mx.float32 else rotated.astype(x1.dtype)


@mx.compile
def gate_attn_output(attn_out: mx.array, g: mx.array) -> mx.array:
    """Compiled per-head sigmoid output gate: (attn_out * sigmoid(g)[:, :, None]).astype(attn_out.dtype)."""
    g_sig = mx.sigmoid(g.astype(mx.float32))
    g_exp = g_sig[:, :, None] if g.ndim == 2 else g_sig[..., None]
    out = attn_out.astype(mx.float32) * g_exp
    return out if attn_out.dtype == mx.float32 else out.astype(attn_out.dtype)


def apply_3d_rope(
    x: mx.array,
    rope_cos: mx.array,
    rope_sin: mx.array,
    *,
    interleaved: bool = False,
) -> mx.array:
    """Apply partial or full 3D RoPE to x of shape [B, S, H, D].

    `rope_cos` and `rope_sin` may have shape [S, R], [1, S, 1, R], or [B, S, 1, R],
    where 2*R <= D. Channels beyond 2*R are passed through unmodified.
    """
    B, S, H, D = x.shape
    cos = rope_cos
    sin = rope_sin
    if cos.ndim == 2:
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
    elif cos.ndim == 3:
        cos = cos[:, :, None, :]
        sin = sin[:, :, None, :]

    R = cos.shape[-1]
    rot_dim = 2 * R
    if rot_dim > D:
        raise ValueError(f"RoPE rot_dim={rot_dim} exceeds head_dim D={D}")

    if interleaved:
        cos_d = cos.astype(x.dtype)
        sin_d = sin.astype(x.dtype)
        x_rot = x[..., :rot_dim]
        x_even = x_rot[..., 0::2]
        x_odd = x_rot[..., 1::2]
        out_even = x_even * cos_d - x_odd * sin_d
        out_odd = x_odd * cos_d + x_even * sin_d
        rotated = mx.stack([out_even, out_odd], axis=-1).reshape(B, S, H, rot_dim)
    else:
        x1 = x[..., :R]
        x2 = x[..., R:rot_dim]
        rotated = _rope_non_interleaved(x1, x2, cos, sin)

    if rot_dim == D:
        return rotated
    return mx.concatenate([rotated, x[..., rot_dim:]], axis=-1)


@dataclass
class BlockSparseProfile:
    """Configuration for block-sparse 3D attention calibrated from attn_sparsity_profile.json."""

    block_grid: tuple[int, int, int] = (2, 4, 4)
    keep_video_block_frac: float = 0.30
    temporal_window_dt: int | None = None
    always_keep_audio: bool = True
    always_keep_text: bool = True
    dense_layers: tuple[int, ...] = (0, 1, 38, 39)
    q_tile: int = 2048
    q_sub_blk: int = 128
    eval_batch_tiles: int = 2
    target_video_recall: float = 0.85
    layer_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    layer_keep_fracs: dict[int, float] = field(default_factory=dict)

    @staticmethod
    def _calibrate_layer_frac(layer_data: dict[str, Any], target_recall: float) -> float | None:
        if "keep_video_block_frac" in layer_data:
            return float(layer_data["keep_video_block_frac"])
        recall = layer_data.get("video_3d_block_recall")
        if not isinstance(recall, dict):
            return None
        for pct, key in (
            (0.10, "top_10pct_vs_vid"),
            (0.20, "top_20pct_vs_vid"),
            (0.30, "top_30pct_vs_vid"),
            (0.40, "top_40pct_vs_vid"),
            (0.50, "top_50pct_vs_vid"),
        ):
            val = recall.get(key)
            if val is not None and float(val) >= target_recall:
                return pct
        return 0.50

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        target_video_recall: float = 0.85,
        num_layers: int = 40,
        dense_layers: tuple[int, ...] = (0, 1, 38, 39),
        min_frac: float = 0.20,
        max_frac: float = 0.50,
    ) -> "BlockSparseProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        # Explicit profile dict format
        if "block_grid" in data:
            raw_fracs = data.get("layer_keep_fracs", {})
            return cls(
                block_grid=tuple(data["block_grid"]),
                keep_video_block_frac=float(data.get("keep_video_block_frac", 0.30)),
                temporal_window_dt=data.get("temporal_window_dt"),
                always_keep_audio=bool(data.get("always_keep_audio", True)),
                always_keep_text=bool(data.get("always_keep_text", True)),
                dense_layers=tuple(data.get("dense_layers", dense_layers)),
                q_tile=int(data.get("q_tile", 2048)),
                q_sub_blk=int(data.get("q_sub_blk", 128)),
                eval_batch_tiles=int(data.get("eval_batch_tiles", 2)),
                target_video_recall=float(data.get("target_video_recall", target_video_recall)),
                layer_overrides=dict(data.get("layer_overrides", {})),
                layer_keep_fracs={int(k): float(v) for k, v in raw_fracs.items()},
            )

        # Raw golden_ref/attn_sparsity_profile.json format ("layer_0", "layer_2", ...)
        anchors: list[tuple[int, float]] = []
        for key, val in data.items():
            if not key.startswith("layer_") or not isinstance(val, dict):
                continue
            try:
                layer_idx = int(key.split("_", 1)[1])
            except ValueError:
                continue
            frac = cls._calibrate_layer_frac(val, target_video_recall)
            if frac is not None:
                anchors.append((layer_idx, max(min_frac, min(max_frac, frac))))
        anchors.sort(key=lambda item: item[0])

        layer_keep_fracs: dict[int, float] = {}
        dense_set = set(dense_layers)
        if anchors:
            # Interpolate sparse keep-fraction across all non-dense layers 0..num_layers-1
            sparse_anchors = [(idx, f) for idx, f in anchors if idx not in dense_set] or anchors
            for idx in range(num_layers):
                if idx in dense_set:
                    layer_keep_fracs[idx] = 1.0
                elif idx <= sparse_anchors[0][0]:
                    layer_keep_fracs[idx] = round(sparse_anchors[0][1], 4)
                elif idx >= sparse_anchors[-1][0]:
                    layer_keep_fracs[idx] = round(sparse_anchors[-1][1], 4)
                else:
                    for (i0, f0), (i1, f1) in zip(sparse_anchors, sparse_anchors[1:]):
                        if i0 <= idx <= i1:
                            t = (idx - i0) / float(max(1, i1 - i0))
                            interp = max(min_frac, min(max_frac, f0 + t * (f1 - f0)))
                            layer_keep_fracs[idx] = round(interp, 4)
                            break

        default_frac = (
            round(sum(v for k, v in layer_keep_fracs.items() if k not in dense_set) / max(1, num_layers - len(dense_set)), 4)
            if layer_keep_fracs
            else 0.30
        )
        return cls(
            block_grid=(2, 4, 4),
            keep_video_block_frac=default_frac,
            always_keep_audio=True,
            always_keep_text=True,
            dense_layers=tuple(dense_layers),
            target_video_recall=target_video_recall,
            layer_overrides=data,
            layer_keep_fracs=layer_keep_fracs,
        )

    def should_sparsify(self, layer_idx: int) -> bool:
        return layer_idx not in self.dense_layers

    def keep_frac_for_layer(self, layer_idx: int) -> float:
        if not self.should_sparsify(layer_idx):
            return 1.0
        if layer_idx in self.layer_keep_fracs:
            return float(self.layer_keep_fracs[layer_idx])
        ov = self.layer_overrides.get(f"layer_{layer_idx}")
        if isinstance(ov, dict):
            cal = self._calibrate_layer_frac(ov, self.target_video_recall)
            if cal is not None:
                return cal
        return float(self.keep_video_block_frac)


KVMaskHook = Callable[
    [int, mx.array, mx.array, mx.array, int, int, TokenLayout | None, int],
    tuple[mx.array, mx.array, mx.array | None],
]


def _extract_always_kv(
    k: mx.array,
    v: mx.array,
    n_vid: int,
    layout: TokenLayout | None,
    profile: BlockSparseProfile,
) -> tuple[mx.array | None, mx.array | None]:
    """Slice always-dense Audio + Text KV tokens (plus any unaligned tail)."""
    S = k.shape[2]
    if n_vid >= S:
        return None, None
    n_aud = layout.num_audio_tokens if layout is not None else (S - n_vid)
    aud_end = min(S, n_vid + n_aud)
    if profile.always_keep_audio and profile.always_keep_text:
        return k[:, :, n_vid:, :], v[:, :, n_vid:, :]
    k_parts: list[mx.array] = []
    v_parts: list[mx.array] = []
    if profile.always_keep_audio and aud_end > n_vid:
        k_parts.append(k[:, :, n_vid:aud_end, :])
        v_parts.append(v[:, :, n_vid:aud_end, :])
    if profile.always_keep_text and aud_end < S:
        k_parts.append(k[:, :, aud_end:, :])
        v_parts.append(v[:, :, aud_end:, :])
    if not k_parts:
        return None, None
    if len(k_parts) == 1:
        return k_parts[0], v_parts[0]
    return mx.concatenate(k_parts, axis=2), mx.concatenate(v_parts, axis=2)


def _pack_video_blocks(
    k: mx.array,
    v: mx.array,
    layout: TokenLayout | None,
    profile: BlockSparseProfile,
) -> tuple[mx.array, mx.array, int, int, int] | None:
    """Reorder video KV tokens [0:n_vid] into contiguous 3D or 1D blocks [B, H, n_blk, blk_sz, D]."""
    B, H, S, D = k.shape
    bt, bh, bw = profile.block_grid
    blk_sz = bt * bh * bw
    if layout is not None:
        n_vid = layout.num_video_tokens
        if n_vid <= 0 or n_vid > S:
            return None
        gt = layout.num_frames_lat // bt
        gh = layout.lat_h // bh
        gw = layout.lat_w // bw
        n_blk = gt * gh * gw
        if n_blk > 0 and n_blk * blk_sz == n_vid:
            k_blk = (
                k[:, :, :n_vid, :]
                .reshape(B, H, gt, bt, gh, bh, gw, bw, D)
                .transpose(0, 1, 2, 4, 6, 3, 5, 7, 8)
                .reshape(B, H, n_blk, blk_sz, D)
            )
            v_blk = (
                v[:, :, :n_vid, :]
                .reshape(B, H, gt, bt, gh, bh, gw, bw, D)
                .transpose(0, 1, 2, 4, 6, 3, 5, 7, 8)
                .reshape(B, H, n_blk, blk_sz, D)
            )
            return k_blk, v_blk, n_vid, n_blk, blk_sz

    # 1D fallback when layout is omitted or dimensions are unaligned
    n_blk = S // blk_sz
    if n_blk <= 1:
        return None
    n_vid = n_blk * blk_sz
    k_blk = k[:, :, :n_vid, :].reshape(B, H, n_blk, blk_sz, D)
    v_blk = v[:, :, :n_vid, :].reshape(B, H, n_blk, blk_sz, D)
    return k_blk, v_blk, n_vid, n_blk, blk_sz


def block_sparse_selected_kv_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    sinks: mx.array | None,
    profile: BlockSparseProfile,
    layer_idx: int,
    layout: TokenLayout | None = None,
    q_tile: int | None = None,
) -> mx.array:
    """Pure-MLX per-head Selected-KV 3D Block-Sparse SDPA (attn_lab fast path).

    Retains all N_always Audio+Text tokens dense and gathers top-K 3D video KV blocks
    per attention head via coarse Q sub-block scoring + mx.take_along_axis.
    """
    B, H, S, D = q.shape
    keep_frac = profile.keep_frac_for_layer(layer_idx)
    if not profile.should_sparsify(layer_idx) or keep_frac >= 1.0:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)

    packed = _pack_video_blocks(k, v, layout, profile)
    if packed is None:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)
    k_vid_blk, v_vid_blk, n_vid, n_blk, blk_sz = packed
    k_sel = max(1, min(n_blk, int(round(keep_frac * n_blk))))
    if k_sel >= n_blk:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)

    k_alw, v_alw = _extract_always_kv(k, v, n_vid, layout, profile)
    eff_q_tile = q_tile if q_tile is not None else profile.q_tile
    q_sub_blk = max(1, min(profile.q_sub_blk, eff_q_tile, S))

    n_q_sub = (S + q_sub_blk - 1) // q_sub_blk
    q_pad_len = n_q_sub * q_sub_blk - S

    batch_outs: list[mx.array] = []
    for b_idx in range(B):
        qb = q[b_idx]  # [H, S, D]
        kb_blk = k_vid_blk[b_idx]  # [H, n_blk, blk_sz, D]
        vb_blk = v_vid_blk[b_idx]
        kb_alw = k_alw[b_idx : b_idx + 1] if k_alw is not None else None
        vb_alw = v_alw[b_idx : b_idx + 1] if v_alw is not None else None

        k_vid_mean = mx.mean(kb_blk, axis=2)  # [H, n_blk, D]
        if q_pad_len > 0:
            q_for_pool = mx.concatenate([qb, mx.zeros((H, q_pad_len, D), dtype=q.dtype)], axis=1)
        else:
            q_for_pool = qb
        q_sub_mean = mx.mean(q_for_pool.reshape(H, n_q_sub, q_sub_blk, D), axis=2)
        coarse_scores = mx.matmul(q_sub_mean, k_vid_mean.transpose(0, 2, 1)) * scale

        out_chunks: list[mx.array] = []
        for start in range(0, S, eff_q_tile):
            end = min(start + eff_q_tile, S)
            sub0 = start // q_sub_blk
            sub1 = max(sub0 + 1, (end + q_sub_blk - 1) // q_sub_blk)
            tile_scores = mx.max(coarse_scores[:, sub0:sub1, :], axis=1)  # [H, n_blk]
            top_idx = mx.argpartition(-tile_scores, kth=k_sel - 1, axis=-1)[:, :k_sel].astype(mx.uint32)
            sel_idx = top_idx[:, :, None, None]
            k_cat = mx.take_along_axis(kb_blk, sel_idx, axis=1).reshape(1, H, k_sel * blk_sz, D)
            v_cat = mx.take_along_axis(vb_blk, sel_idx, axis=1).reshape(1, H, k_sel * blk_sz, D)
            if kb_alw is not None and vb_alw is not None:
                k_cat = mx.concatenate([k_cat, kb_alw], axis=2)
                v_cat = mx.concatenate([v_cat, vb_alw], axis=2)

            out_tile = mx.fast.scaled_dot_product_attention(
                q[b_idx : b_idx + 1, :, start:end, :],
                k_cat,
                v_cat,
                scale=scale,
                sinks=sinks,
            )
            mx.async_eval(out_tile)
            out_chunks.append(out_tile)
            if profile.eval_batch_tiles > 0 and len(out_chunks) > profile.eval_batch_tiles:
                mx.eval(out_chunks[-profile.eval_batch_tiles - 1])

        if out_chunks:
            mx.eval(out_chunks[-1])
        batch_outs.append(mx.concatenate(out_chunks, axis=2) if len(out_chunks) > 1 else out_chunks[0])

    return mx.concatenate(batch_outs, axis=0) if B > 1 else batch_outs[0]


class BlockSparseKVSelector:
    """Pure-MLX block-sparse KV selector driven by BlockSparseProfile.

    Supports both:
      - Fast whole-layer ``run_sdpa(...)`` (precomputes 3D video blocks & coarse Q-scores once)
      - Per-tile ``KVMaskHook`` protocol ``__call__(...)`` with per-head block selection.
    """

    def __init__(self, profile: BlockSparseProfile) -> None:
        self.profile = profile

    def run_sdpa(
        self,
        layer_idx: int,
        q: mx.array,
        k: mx.array,
        v: mx.array,
        *,
        scale: float,
        sinks: mx.array | None,
        layout: TokenLayout | None = None,
        q_tile: int | None = None,
    ) -> mx.array:
        return block_sparse_selected_kv_sdpa(
            q,
            k,
            v,
            scale=scale,
            sinks=sinks,
            profile=self.profile,
            layer_idx=layer_idx,
            layout=layout,
            q_tile=q_tile,
        )

    def __call__(
        self,
        layer_idx: int,
        q_tile: mx.array,  # [B, H, Q_t, D]
        k: mx.array,  # [B, H, S, D]
        v: mx.array,  # [B, H, S, D]
        q_start: int,
        q_end: int,
        layout: TokenLayout | None,
        num_text_tokens: int,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        keep_frac = self.profile.keep_frac_for_layer(layer_idx)
        if not self.profile.should_sparsify(layer_idx) or keep_frac >= 1.0:
            return k, v, None

        packed = _pack_video_blocks(k, v, layout, self.profile)
        if packed is None:
            return k, v, None
        k_vid_blk, v_vid_blk, n_vid, n_blk, blk_sz = packed
        k_sel = max(1, min(n_blk, int(round(keep_frac * n_blk))))
        if k_sel >= n_blk:
            return k, v, None

        B, H, _, D = q_tile.shape
        k_vid_mean = mx.mean(k_vid_blk, axis=3)  # [B, H, n_blk, D]
        q_mean = mx.mean(q_tile, axis=2, keepdims=True)  # [B, H, 1, D]
        blk_scores = mx.matmul(q_mean, k_vid_mean.transpose(0, 1, 3, 2))[:, :, 0, :]  # [B, H, n_blk]
        top_blk = mx.argpartition(-blk_scores, kth=k_sel - 1, axis=-1)[:, :, :k_sel].astype(mx.uint32)
        sel_idx = top_blk[:, :, :, None, None]

        k_sel_vid = mx.take_along_axis(k_vid_blk, sel_idx, axis=2).reshape(B, H, k_sel * blk_sz, D)
        v_sel_vid = mx.take_along_axis(v_vid_blk, sel_idx, axis=2).reshape(B, H, k_sel * blk_sz, D)
        k_alw, v_alw = _extract_always_kv(k, v, n_vid, layout, self.profile)
        if k_alw is not None and v_alw is not None:
            return mx.concatenate([k_sel_vid, k_alw], axis=2), mx.concatenate([v_sel_vid, v_alw], axis=2), None
        return k_sel_vid, v_sel_vid, None


class Magi2SelfAttention:
    """MAGI-2 Self-Attention with native 1D (H,) bfloat16 sinks, QK-Norm, 3D RoPE, and Q-Tile SDPA."""

    def __init__(
        self,
        *,
        num_heads: int = 24,
        head_dim: int = 128,
        w_qkv: mx.array,
        w_g: mx.array,
        w_proj: mx.array,
        q_norm_w: mx.array,
        k_norm_w: mx.array,
        sinks: mx.array | None = None,
        norm_w: mx.array | None = None,
        rms_norm_eps: float = 1e-6,
        layer_idx: int = 0,
        q_tile: int | None = None,
        kv_hook: KVMaskHook | None = None,
    ) -> None:
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = num_heads * head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.w_qkv = w_qkv
        self.w_g = w_g
        self.w_proj = w_proj
        self.q_norm_w = q_norm_w
        self.k_norm_w = k_norm_w
        self.norm_w = norm_w
        self.rms_norm_eps = rms_norm_eps
        self.layer_idx = layer_idx
        self.q_tile = q_tile
        self.kv_hook = kv_hook

        if sinks is not None:
            if sinks.ndim != 1 or sinks.shape[0] != num_heads:
                raise ValueError(f"Expected 1D sinks of shape ({num_heads},), got {sinks.shape}")
            self.sinks: mx.array | None = sinks.astype(mx.bfloat16)
        else:
            self.sinks = None

    def _sdpa(
        self,
        q: mx.array,  # [B, H, S, D]
        k: mx.array,  # [B, H, S, D]
        v: mx.array,  # [B, H, S, D]
        *,
        q_tile: int | None,
        kv_hook: KVMaskHook | None,
        layout: TokenLayout | None,
        num_text_tokens: int,
    ) -> mx.array:
        S = q.shape[2]
        if q_tile is None and kv_hook is None:
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, sinks=self.sinks
            )

        run_sdpa_fn = getattr(kv_hook, "run_sdpa", None) if kv_hook is not None else None
        if callable(run_sdpa_fn):
            return run_sdpa_fn(
                self.layer_idx,
                q,
                k,
                v,
                scale=self.scale,
                sinks=self.sinks,
                layout=layout,
                q_tile=q_tile,
            )

        tile = q_tile if q_tile is not None else S
        out_chunks: list[mx.array] = []
        for qs in range(0, S, tile):
            qe = min(qs + tile, S)
            q_chunk = q[:, :, qs:qe, :]
            if kv_hook is not None:
                k_sub, v_sub, mask_sub = kv_hook(
                    self.layer_idx, q_chunk, k, v, qs, qe, layout, num_text_tokens
                )
            else:
                k_sub, v_sub, mask_sub = k, v, None
            out_chunk = mx.fast.scaled_dot_product_attention(
                q_chunk,
                k_sub,
                v_sub,
                scale=self.scale,
                mask=mask_sub,
                sinks=self.sinks,
            )
            out_chunks.append(out_chunk)
        return mx.concatenate(out_chunks, axis=2) if len(out_chunks) > 1 else out_chunks[0]

    def __call__(
        self,
        x: mx.array,
        *,
        rope_cos: mx.array | None = None,
        rope_sin: mx.array | None = None,
        packed_rope: mx.array | None = None,
        rope_interleaved: bool = False,
        q_tile: int | None = None,
        kv_hook: KVMaskHook | None = None,
        layout: TokenLayout | None = None,
        num_text_tokens: int = 0,
    ) -> mx.array:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x_in = x[None, :, :]
        elif x.ndim == 3:
            x_in = x
        else:
            raise ValueError(f"Expected 2D or 3D input, got shape {x.shape}")

        B, S, dim = x_in.shape
        if dim != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {dim}")

        xn = rms_norm(x_in, self.norm_w, self.rms_norm_eps) if self.norm_w is not None else x_in
        g_logits = mx.matmul(xn, self.w_g.T)  # [B, S, H]
        qkv = mx.matmul(xn, self.w_qkv.T)
        q, k, v = mx.split(qkv, 3, axis=-1)

        q = mx.fast.rms_norm(q.reshape(B, S, self.num_heads, self.head_dim), self.q_norm_w, self.rms_norm_eps)
        k = mx.fast.rms_norm(k.reshape(B, S, self.num_heads, self.head_dim), self.k_norm_w, self.rms_norm_eps)
        v = v.reshape(B, S, self.num_heads, self.head_dim)

        if packed_rope is not None:
            rope_cos, rope_sin = split_packed_rope(packed_rope)
        if rope_cos is not None and rope_sin is not None:
            q = apply_3d_rope(q, rope_cos, rope_sin, interleaved=rope_interleaved)
            k = apply_3d_rope(k, rope_cos, rope_sin, interleaved=rope_interleaved)

        q_bhsd = q.transpose(0, 2, 1, 3)
        k_bhsd = k.transpose(0, 2, 1, 3)
        v_bhsd = v.transpose(0, 2, 1, 3)

        eff_q_tile = q_tile if q_tile is not None else self.q_tile
        eff_kv_hook = kv_hook if kv_hook is not None else self.kv_hook
        attn_out = self._sdpa(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            q_tile=eff_q_tile,
            kv_hook=eff_kv_hook,
            layout=layout,
            num_text_tokens=num_text_tokens,
        )
        # Apply per-head sigmoid gate and output projection
        gated = gate_attn_output(attn_out.transpose(0, 2, 1, 3), g_logits)
        out = mx.matmul(gated.reshape(B, S, self.dim), self.w_proj.T)
        return out[0] if squeeze_batch else out


def make_synthetic_attention(
    *,
    num_heads: int = 24,
    head_dim: int = 128,
    use_sinks: bool = True,
    with_pre_norm: bool = True,
    q_tile: int | None = None,
    layer_idx: int = 0,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 0,
) -> Magi2SelfAttention:
    """Create a synthetic Magi2SelfAttention module for testing."""
    dim = num_heads * head_dim
    mx.random.seed(seed)
    norm_w = mx.ones((dim,), dtype=dtype) if with_pre_norm else None
    q_norm_w = mx.ones((head_dim,), dtype=dtype)
    k_norm_w = mx.ones((head_dim,), dtype=dtype)
    w_qkv = mx.random.normal((3 * dim, dim), dtype=dtype) * 0.02
    w_g = mx.random.normal((num_heads, dim), dtype=dtype) * 0.02
    w_proj = mx.random.normal((dim, dim), dtype=dtype) * 0.02
    sinks = (mx.random.normal((num_heads,), dtype=mx.float32) * 0.5).astype(mx.bfloat16) if use_sinks else None
    mx.eval(q_norm_w, k_norm_w, w_qkv, w_g, w_proj)
    if norm_w is not None:
        mx.eval(norm_w)
    if sinks is not None:
        mx.eval(sinks)
    return Magi2SelfAttention(
        num_heads=num_heads,
        head_dim=head_dim,
        w_qkv=w_qkv,
        w_g=w_g,
        w_proj=w_proj,
        q_norm_w=q_norm_w,
        k_norm_w=k_norm_w,
        sinks=sinks,
        norm_w=norm_w,
        layer_idx=layer_idx,
        q_tile=q_tile,
    )
