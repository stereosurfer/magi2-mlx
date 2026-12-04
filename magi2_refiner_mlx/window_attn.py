"""3D Block-Local Window Attention, GQA, and Refiner data-proxy range builders for MLX."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import math
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from .config import Magi2RefinerConfig


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2


@dataclass(frozen=True)
class WindowSegment:
    """Single non-overlapping query span paired with merged disjoint key intervals."""

    q_start: int
    q_end: int
    k_intervals: tuple[tuple[int, int], ...]
    total_k_len: int


@dataclass
class WindowChunk:
    """Batched gather plan for a chunk of windowed query segments."""

    q_starts: tuple[int, ...]
    q_ends: tuple[int, ...]
    q_lens: tuple[int, ...]
    uniform_q_len: bool
    q_gather_idx: mx.array  # [B, max_q_len] int32
    k_gather_idx: mx.array  # [B, max_k_len] int32
    k_mask: mx.array  # [B, 1, 1, max_k_len] bool


@dataclass
class WindowAttentionPlan:
    """Precomputed O(S * W) execution plan avoiding O(S^2) dense attention matrices."""

    seqlen: int
    full_q_segments: tuple[tuple[int, int], ...]
    window_chunks: tuple[WindowChunk, ...]
    windowed_segments: tuple[WindowSegment, ...]
    max_window_k: int

    @classmethod
    def from_ranges(
        cls,
        q_ranges: np.ndarray,
        k_ranges: np.ndarray,
        seqlen: int,
        *,
        chunk_blocks: int = 16,
    ) -> "WindowAttentionPlan":
        q_ranges = np.asarray(q_ranges, dtype=np.int64)
        k_ranges = np.asarray(k_ranges, dtype=np.int64)
        if q_ranges.size == 0:
            return cls(
                seqlen=seqlen,
                full_q_segments=(),
                window_chunks=(),
                windowed_segments=(),
                max_window_k=0,
            )

        # Partition query space at all range boundaries in O(R log R).
        bounds = np.unique(np.concatenate([q_ranges.ravel(), np.array([0, seqlen], dtype=np.int64)]))
        num_seg = len(bounds) - 1
        q_lo = np.searchsorted(bounds, q_ranges[:, 0])
        q_hi = np.searchsorted(bounds, q_ranges[:, 1])

        seg_k_lists: list[list[tuple[int, int]]] = [[] for _ in range(num_seg)]
        single_mask = (q_hi - q_lo) == 1
        single_idx = np.nonzero(single_mask)[0]
        for idx in single_idx.tolist():
            seg_k_lists[int(q_lo[idx])].append((int(k_ranges[idx, 0]), int(k_ranges[idx, 1])))

        wide_idx = np.nonzero(~single_mask)[0]
        for idx in wide_idx.tolist():
            ks, ke = int(k_ranges[idx, 0]), int(k_ranges[idx, 1])
            for s in range(int(q_lo[idx]), int(q_hi[idx])):
                seg_k_lists[s].append((ks, ke))

        full_q_segments: list[tuple[int, int]] = []
        windowed_segments: list[WindowSegment] = []
        max_window_k = 0

        for s in range(num_seg):
            raw_intervals = seg_k_lists[s]
            if not raw_intervals:
                continue
            qs = int(bounds[s])
            qe = int(bounds[s + 1])
            if qe <= qs:
                continue
            merged = _merge_intervals(raw_intervals)
            if len(merged) == 1 and merged[0] == (0, seqlen):
                full_q_segments.append((qs, qe))
            else:
                tot_k = sum(ke - ks for ks, ke in merged)
                max_window_k = max(max_window_k, tot_k)
                windowed_segments.append(
                    WindowSegment(
                        q_start=qs,
                        q_end=qe,
                        k_intervals=tuple(merged),
                        total_k_len=tot_k,
                    )
                )

        # Merge adjacent full-attention query segments if contiguous.
        merged_full_q = _merge_intervals(full_q_segments) if full_q_segments else []

        # Build batched gather chunks for windowed segments.
        chunks: list[WindowChunk] = []
        for start in range(0, len(windowed_segments), max(1, chunk_blocks)):
            group = windowed_segments[start : start + max(1, chunk_blocks)]
            bsz = len(group)
            q_lens = tuple(seg.q_end - seg.q_start for seg in group)
            max_q = max(q_lens)
            max_k = max(seg.total_k_len for seg in group)

            q_idx = np.zeros((bsz, max_q), dtype=np.int32)
            k_idx = np.zeros((bsz, max_k), dtype=np.int32)
            k_mask = np.zeros((bsz, 1, 1, max_k), dtype=np.bool_)

            for b, seg in enumerate(group):
                ql = seg.q_end - seg.q_start
                q_idx[b, :ql] = np.arange(seg.q_start, seg.q_end, dtype=np.int32)
                pos = 0
                for ks, ke in seg.k_intervals:
                    span = ke - ks
                    k_idx[b, pos : pos + span] = np.arange(ks, ke, dtype=np.int32)
                    pos += span
                k_mask[b, 0, 0, :pos] = True

            chunks.append(
                WindowChunk(
                    q_starts=tuple(seg.q_start for seg in group),
                    q_ends=tuple(seg.q_end for seg in group),
                    q_lens=q_lens,
                    uniform_q_len=(len(set(q_lens)) == 1),
                    q_gather_idx=mx.array(q_idx),
                    k_gather_idx=mx.array(k_idx),
                    k_mask=mx.array(k_mask),
                )
            )

        return cls(
            seqlen=seqlen,
            full_q_segments=tuple(merged_full_q),
            window_chunks=tuple(chunks),
            windowed_segments=tuple(windowed_segments),
            max_window_k=max_window_k,
        )


@dataclass
class WindowLocalAttnHandler:
    """Range-based local attention descriptor matching upstream ``WindowLocalAttnHandler``."""

    q_ranges: np.ndarray
    k_ranges: np.ndarray
    max_seqlen_q: int
    max_seqlen_k: int
    attn_type_map: np.ndarray
    softmax_scale: float | None = None
    auto_range_merge: bool = False
    sparse_load: bool = False
    _plan_cache: dict[int, WindowAttentionPlan] = field(default_factory=dict, repr=False)

    def get_plan(self, seqlen: int, chunk_blocks: int = 16) -> WindowAttentionPlan:
        plan = self._plan_cache.get(chunk_blocks)
        if plan is None or plan.seqlen != seqlen:
            plan = WindowAttentionPlan.from_ranges(
                self.q_ranges, self.k_ranges, seqlen, chunk_blocks=chunk_blocks
            )
            self._plan_cache[chunk_blocks] = plan
        return plan


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    sorted_iv = sorted(intervals)
    merged: list[tuple[int, int]] = [sorted_iv[0]]
    for s, e in sorted_iv[1:]:
        if e <= s:
            continue
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _dim_block_sizes(dim_size: int, block_size: int) -> np.ndarray:
    n_blocks = math.ceil(dim_size / block_size)
    sizes = np.full((n_blocks,), block_size, dtype=np.int32)
    sizes[-1] = dim_size - block_size * (n_blocks - 1)
    return sizes


def build_video_block_ranges(
    patch_nums: tuple[int, int, int],
    block_sizes: tuple[int, int, int],
) -> np.ndarray:
    """Compute contiguous ``[start, end)`` ranges for each 3D video block."""
    t_num, h_num, w_num = patch_nums
    bs_t, bs_h, bs_w = block_sizes
    t_sizes = _dim_block_sizes(t_num, bs_t)
    h_sizes = _dim_block_sizes(h_num, bs_h)
    w_sizes = _dim_block_sizes(w_num, bs_w)
    block_sizes_flat = (
        t_sizes[:, None, None] * h_sizes[None, :, None] * w_sizes[None, None, :]
    ).reshape(-1)
    ends = np.cumsum(block_sizes_flat, dtype=np.int32)
    starts = ends - block_sizes_flat
    return np.stack([starts, ends], axis=1)


def build_block_order(
    patch_nums: tuple[int, int, int],
    block_sizes: tuple[int, int, int],
    valid_token_num: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int]]:
    """Reorder raster ``(T, H, W)`` video tokens into contiguous 3D block order.

    Matches ``Magi2RefinerDataProxy._build_block_order`` in ``refiner_data_proxy.py``.
    """
    video_token_num = math.prod(patch_nums)
    video_token_indices = np.arange(video_token_num, dtype=np.int32).reshape(patch_nums)
    padded_nums = tuple(
        math.ceil(p / b) * b for p, b in zip(patch_nums, block_sizes)
    )
    padded = np.full(padded_nums, -1, dtype=np.int32)
    padded[: patch_nums[0], : patch_nums[1], : patch_nums[2]] = video_token_indices
    bs_t, bs_h, bs_w = block_sizes
    padded = (
        padded.reshape(
            padded_nums[0] // bs_t,
            bs_t,
            padded_nums[1] // bs_h,
            bs_h,
            padded_nums[2] // bs_w,
            bs_w,
        )
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(-1)
    )
    video_order = padded[padded >= 0]
    tail_indices = np.arange(video_token_num, valid_token_num, dtype=np.int32)
    token_order = np.concatenate([video_order, tail_indices], axis=0)
    token_restore_order = np.empty_like(token_order)
    token_restore_order[token_order] = np.arange(token_order.size, dtype=np.int32)
    block_grid_shape = (
        math.ceil(patch_nums[0] / bs_t),
        math.ceil(patch_nums[1] / bs_h),
        math.ceil(patch_nums[2] / bs_w),
    )
    video_block_ranges = build_video_block_ranges(patch_nums, block_sizes)
    return token_order, token_restore_order, video_block_ranges, block_grid_shape


def build_block_grid_ranges(
    block_ranges: np.ndarray,
    block_grid_shape: tuple[int, int, int],
    radius: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Match ``BlockGridLocalAttn.build_ranges()`` in ``refiner_data_proxy.py``."""
    num_blocks = int(block_ranges.shape[0])
    if num_blocks == 0:
        empty = np.empty((0, 2), dtype=np.int32)
        return empty, empty
    nt, nh, nw = block_grid_shape
    if nt * nh * nw != num_blocks:
        raise ValueError(
            f"block_grid_shape product {nt*nh*nw} != num_blocks {num_blocks}"
        )
    rt, rh, rw = radius
    q_block = np.arange(num_blocks, dtype=np.int64)
    q_t = q_block // (nh * nw)
    q_h = (q_block // nw) % nh
    q_w = q_block % nw

    q_parts: list[np.ndarray] = []
    k_parts: list[np.ndarray] = []
    for dt in range(-rt, rt + 1):
        kt = q_t + dt
        valid_t = (kt >= 0) & (kt < nt)
        if not np.any(valid_t):
            continue
        for dh in range(-rh, rh + 1):
            kh = q_h + dh
            valid_th = valid_t & (kh >= 0) & (kh < nh)
            if not np.any(valid_th):
                continue
            for dw in range(-rw, rw + 1):
                kw = q_w + dw
                valid = valid_th & (kw >= 0) & (kw < nw)
                if not np.any(valid):
                    continue
                valid_idx = np.nonzero(valid)[0]
                k_block = kt[valid_idx] * (nh * nw) + kh[valid_idx] * nw + kw[valid_idx]
                q_parts.append(block_ranges[valid_idx])
                k_parts.append(block_ranges[k_block])

    if not q_parts:
        empty = np.empty((0, 2), dtype=np.int32)
        return empty, empty
    return np.concatenate(q_parts, axis=0).astype(np.int32), np.concatenate(k_parts, axis=0).astype(np.int32)


def build_block_scan_ranges(
    block_ranges: np.ndarray,
    win_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Match ``BlockLocalAttn.build_ranges()`` in ``refiner_data_proxy.py``."""
    num_blocks = int(block_ranges.shape[0])
    if num_blocks == 0:
        empty = np.empty((0, 2), dtype=np.int32)
        return empty, empty
    window_width = min(num_blocks, max(1, int(win_size)))
    q_block = np.arange(num_blocks, dtype=np.int64)
    left_width = window_width // 2
    window_start = np.clip(q_block - left_width, 0, num_blocks - window_width)
    window_end = window_start + window_width
    q_ranges = block_ranges[q_block].astype(np.int32)
    k_ranges = np.stack(
        [block_ranges[window_start, 0], block_ranges[window_end - 1, 1]],
        axis=1,
    ).astype(np.int32)
    return q_ranges, k_ranges


def build_frame_window_ranges(
    num_frames: int,
    token_per_frame: int,
    radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Match frame-level window attention in ``Magi2RefinerDataProxy``."""
    if radius < 0:
        raise ValueError("frame-level window attention requires frame_receptive_field >= 0")
    frame_idx = np.arange(num_frames, dtype=np.int32)
    q_ranges = np.stack(
        [frame_idx * token_per_frame, (frame_idx + 1) * token_per_frame], axis=1
    ).astype(np.int32)
    start_f = np.clip(frame_idx - radius, 0, num_frames)
    end_f = np.clip(frame_idx + radius + 1, 0, num_frames)
    k_ranges = np.stack(
        [start_f * token_per_frame, end_f * token_per_frame], axis=1
    ).astype(np.int32)
    return q_ranges, k_ranges


def calc_local_qk_range(
    num_video_tokens: int,
    num_audio_and_txt_tokens: int,
    num_frames: int,
    frame_receptive_field: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact port of ``calc_local_qk_range`` from ``magi2_refiner.py:1386``."""
    token_per_frame = num_video_tokens // num_frames
    total_tokens = num_video_tokens + num_audio_and_txt_tokens
    frame_idx = np.arange(num_frames, dtype=np.int32)
    local_q = np.stack([frame_idx * token_per_frame, (frame_idx + 1) * token_per_frame], axis=1)
    local_k = np.stack(
        [
            (frame_idx - frame_receptive_field) * token_per_frame,
            (frame_idx + frame_receptive_field + 1) * token_per_frame,
        ],
        axis=1,
    )
    local_k = np.clip(local_k, 0, num_video_tokens)

    video_q = np.array([[0, num_video_tokens]], dtype=np.int32)
    video_k = np.array([[num_video_tokens, total_tokens]], dtype=np.int32)
    at_q = np.array([[num_video_tokens, total_tokens]], dtype=np.int32)
    at_k = np.array([[0, total_tokens]], dtype=np.int32)

    q_ranges = np.concatenate([local_q, video_q, at_q], axis=0).astype(np.int32)
    k_ranges = np.concatenate([local_k, video_k, at_k], axis=0).astype(np.int32)
    return q_ranges, k_ranges


def _dense_context_q_ranges(q_start: int, q_end: int, block_size: int) -> np.ndarray:
    if q_end <= q_start:
        return np.empty((0, 2), dtype=np.int32)
    step = max(1, int(block_size))
    q_starts = np.arange(q_start, q_end, step, dtype=np.int32)
    q_ends = np.minimum(q_starts + step, q_end)
    return np.stack([q_starts, q_ends], axis=1).astype(np.int32)


def build_window_local_attn_handler(
    patch_nums: tuple[int, int, int],
    total_token_num: int,
    cfg: Magi2RefinerConfig,
) -> WindowLocalAttnHandler:
    """Build ``WindowLocalAttnHandler`` matching ``Magi2RefinerDataProxy._build_window_local_attn_handler``."""
    t_num, h_num, w_num = patch_nums
    token_per_frame = h_num * w_num
    video_token_num = t_num * h_num * w_num
    tail_range = (video_token_num, total_token_num)
    video_range = (0, video_token_num)

    level = cfg.window_level.lower()
    if level == "block":
        block_sizes = cfg.block_sizes
        _, _, video_block_ranges, block_grid_shape = build_block_order(
            patch_nums=patch_nums,
            block_sizes=block_sizes,
            valid_token_num=total_token_num,
        )
        bmode = cfg.window_block_mode.lower()
        if bmode == "grid":
            fwd_q, fwd_k = build_block_grid_ranges(video_block_ranges, block_grid_shape, cfg.radius)
        elif bmode == "scan":
            fwd_q, fwd_k = build_block_scan_ranges(video_block_ranges, cfg.win_size)
        else:
            raise ValueError(f"Unsupported window_block_mode: {bmode!r}")
        video_dense_q_ranges = video_block_ranges
        dense_context_q_block_size = max(math.prod(block_sizes), 1)
    elif level == "frame":
        fwd_q, fwd_k = build_frame_window_ranges(
            t_num, token_per_frame, cfg.frame_receptive_field
        )
        frame_idx = np.arange(t_num, dtype=np.int32)
        video_dense_q_ranges = np.stack(
            [frame_idx * token_per_frame, (frame_idx + 1) * token_per_frame], axis=1
        ).astype(np.int32)
        dense_context_q_block_size = max(token_per_frame, 1)
    else:
        raise ValueError(f"Unsupported window_level: {level!r}")

    dense_q_parts: list[np.ndarray] = []
    dense_k_parts: list[np.ndarray] = []
    if tail_range[0] < tail_range[1]:
        tail_q1 = _dense_context_q_ranges(tail_range[0], tail_range[1], dense_context_q_block_size)
        tail_q2 = _dense_context_q_ranges(tail_range[0], tail_range[1], dense_context_q_block_size)
        dense_q_parts = [video_dense_q_ranges, tail_q1, tail_q2]
        dense_k_parts = [
            np.broadcast_to(np.array(tail_range, dtype=np.int32), (video_dense_q_ranges.shape[0], 2)),
            np.broadcast_to(np.array(video_range, dtype=np.int32), (tail_q1.shape[0], 2)),
            np.broadcast_to(np.array(tail_range, dtype=np.int32), (tail_q2.shape[0], 2)),
        ]

    q_list = [*dense_q_parts, fwd_q]
    k_list = [*dense_k_parts, fwd_k]
    q_ranges = np.concatenate([r for r in q_list if r.size > 0], axis=0).astype(np.int32)
    k_ranges = np.concatenate([r for r in k_list if r.size > 0], axis=0).astype(np.int32)
    max_q = int((q_ranges[:, 1] - q_ranges[:, 0]).max()) if q_ranges.size > 0 else 0
    return WindowLocalAttnHandler(
        q_ranges=q_ranges,
        k_ranges=k_ranges,
        max_seqlen_q=max_q,
        max_seqlen_k=total_token_num,
        attn_type_map=np.zeros((q_ranges.shape[0],), dtype=np.int32),
        auto_range_merge=cfg.auto_range_merge,
        sparse_load=cfg.sparse_load,
    )


def get_coords(
    shape: tuple[int, int, int],
    ref_feat_shape: tuple[int, int, int],
    offset_thw: tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Match ``get_coords`` in ``refiner_data_proxy.py:213`` -> ``[T*H*W, 9]`` float32."""
    ori_t, ori_h, ori_w = shape
    ref_t, ref_h, ref_w = ref_feat_shape
    ot, oh, ow = offset_thw

    t_rng = np.arange(ori_t, dtype=np.float32) + float(ot)
    h_rng = np.arange(ori_h, dtype=np.float32) + float(oh)
    w_rng = np.arange(ori_w, dtype=np.float32) + float(ow)
    tt, hh, ww = np.meshgrid(t_rng, h_rng, w_rng, indexing="ij")
    coords_flat = np.stack([tt, hh, ww], axis=-1).reshape(-1, 3)
    meta = np.array(
        [ori_t, ori_h, ori_w, ref_t, ref_h, ref_w], dtype=np.float32
    )
    meta_exp = np.broadcast_to(meta[None, :], (coords_flat.shape[0], 6))
    return np.concatenate([coords_flat, meta_exp], axis=-1).astype(np.float32)


def build_coords_mapping(
    *,
    t: int,
    h: int,
    w: int,
    t_patch_size: int = 1,
    patch_size: int = 1,
    audio_feat_len: int = 0,
    txt_feat_len: int = 0,
    ref_audio_feat_len: int = 0,
    ref_video_feat_len: int = 0,
    spatial_rope_interpolation: str = "extra",
) -> np.ndarray:
    """Build ``[total_tokens, 9]`` coords mapping matching ``SingleData.coords_mapping``."""
    tp = t // t_patch_size
    hp = h // patch_size
    wp = w // patch_size
    video_ref = (tp, 32, 32) if spatial_rope_interpolation == "inter" else (tp, hp, wp)
    parts = [get_coords((tp, hp, wp), video_ref)]

    if audio_feat_len > 0:
        magic_audio_ref_t = (audio_feat_len - 1) // 8 + 1
        parts.append(get_coords((audio_feat_len, 1, 1), (magic_audio_ref_t // t_patch_size, 1, 1)))

    if txt_feat_len > 0:
        parts.append(get_coords((txt_feat_len, 1, 1), (1, 1, 1), offset_thw=(-txt_feat_len, 0, 0)))

    if ref_audio_feat_len > 0:
        ref_audio_ref_t = math.ceil(((ref_audio_feat_len - 1) // 8 + 1) / t_patch_size)
        if ref_audio_feat_len > 1:
            ref_audio_ref_t = max(ref_audio_ref_t, 2)
        parts.append(
            get_coords(
                (ref_audio_feat_len, 1, 1),
                (ref_audio_ref_t, 1, 1),
                offset_thw=(2 * audio_feat_len, 0, 0),
            )
        )

    if ref_video_feat_len > 0:
        ref_spatial = int(math.ceil(math.sqrt(ref_video_feat_len)))
        parts.append(
            get_coords(
                (1, ref_spatial, ref_spatial),
                (1, ref_spatial, ref_spatial),
                offset_thw=(1000, 0, 0),
            )[:ref_video_feat_len]
        )

    return np.concatenate(parts, axis=0).astype(np.float32)


@dataclass
class PackedRefinerInputs:
    """Packed inputs & restore metadata matching ``Magi2RefinerDataProxy.process_input``."""

    x: mx.array  # [total_tokens, max_channels]
    coords_mapping: mx.array  # [total_tokens, 9]
    modality_mapping: mx.array  # [total_tokens] int32
    local_attn_handler: WindowLocalAttnHandler | None
    token_restore_order: np.ndarray | None
    video_shape_cthw: tuple[int, int, int, int]
    audio_shape_lc: tuple[int, int]
    patch_nums: tuple[int, int, int]
    t_patch_size: int
    patch_size: int


def pack_refiner_inputs(
    video_latent: mx.array,  # [1, C_v, T, H, W]
    txt_feat: mx.array,  # [1, L_txt, C_txt]
    cfg: Magi2RefinerConfig,
    *,
    audio_latent: mx.array | None = None,  # [1, L_a, C_a]
    ref_audio_feat: mx.array | None = None,  # [1, L_ra, C_a]
    ref_video_feat: mx.array | None = None,  # [1, C_v, T_r, H_r, W_r]
    ref_video_feat_len: int = 0,
) -> PackedRefinerInputs:
    """Pack video/audio/text tensors into block-ordered sequence matching upstream DataProxy."""
    bsz, c_v, t, h, w = video_latent.shape
    if bsz != 1:
        raise ValueError(f"Refiner window attention supports batch_size=1, got {bsz}")

    tp = t // cfg.t_patch_size
    hp = h // cfg.patch_size
    wp = w // cfg.patch_size
    if cfg.t_patch_size != 1 or cfg.patch_size != 1:
        # Unfold patches (T, H, W) -> (tp, hp, wp, pT*pH*pW*C)
        v_tokens = (
            video_latent[0]
            .reshape(c_v, tp, cfg.t_patch_size, hp, cfg.patch_size, wp, cfg.patch_size)
            .transpose(1, 3, 5, 2, 4, 6, 0)
            .reshape(tp * hp * wp, cfg.t_patch_size * cfg.patch_size * cfg.patch_size * c_v)
        )
    else:
        v_tokens = video_latent[0].transpose(1, 2, 3, 0).reshape(t * h * w, c_v)

    a_tokens = (
        audio_latent[0]
        if audio_latent is not None and audio_latent.shape[1] > 0
        else mx.zeros((0, cfg.audio_in_channels), dtype=video_latent.dtype)
    )
    t_tokens = txt_feat[0]
    ra_tokens = (
        ref_audio_feat[0]
        if ref_audio_feat is not None and ref_audio_feat.shape[1] > 0
        else mx.zeros((0, cfg.audio_in_channels), dtype=video_latent.dtype)
    )
    if ref_video_feat is not None and ref_video_feat_len > 0:
        rv_tokens = (
            ref_video_feat[0]
            .transpose(1, 2, 3, 0)
            .reshape(-1, c_v)[:ref_video_feat_len]
        )
    else:
        rv_tokens = mx.zeros((0, c_v), dtype=video_latent.dtype)

    tensors = [v_tokens, a_tokens, t_tokens, ra_tokens, rv_tokens]
    max_ch = max(ten.shape[-1] for ten in tensors)
    padded = []
    for ten in tensors:
        if ten.shape[0] == 0:
            continue
        if ten.shape[-1] < max_ch:
            ten = mx.pad(ten, [(0, 0), (0, max_ch - ten.shape[-1])])
        padded.append(ten.astype(mx.float32))
    x_seq = mx.concatenate(padded, axis=0)

    n_v = int(v_tokens.shape[0])
    n_a = int(a_tokens.shape[0])
    n_t = int(t_tokens.shape[0])
    n_ra = int(ra_tokens.shape[0])
    n_rv = int(rv_tokens.shape[0])
    total_tokens = n_v + n_a + n_t + n_ra + n_rv

    mod_parts = [
        np.full((n_v,), Modality.VIDEO, dtype=np.int32),
        np.full((n_a,), Modality.AUDIO, dtype=np.int32),
        np.full((n_t,), Modality.TEXT, dtype=np.int32),
        np.full((n_ra,), Modality.AUDIO, dtype=np.int32),
        np.full((n_rv,), Modality.VIDEO, dtype=np.int32),
    ]
    modality_np = np.concatenate([m for m in mod_parts if m.size > 0], axis=0)
    coords_np = build_coords_mapping(
        t=t,
        h=h,
        w=w,
        t_patch_size=cfg.t_patch_size,
        patch_size=cfg.patch_size,
        audio_feat_len=n_a,
        txt_feat_len=n_t,
        ref_audio_feat_len=n_ra,
        ref_video_feat_len=n_rv,
        spatial_rope_interpolation=cfg.spatial_rope_interpolation,
    )

    patch_nums = (tp, hp, wp)
    token_restore_order: np.ndarray | None = None
    handler: WindowLocalAttnHandler | None = None

    if cfg.attn_mode.lower() == "window":
        handler = build_window_local_attn_handler(patch_nums, total_tokens, cfg)
        if cfg.window_level.lower() == "block":
            token_order, token_restore_order, _, _ = build_block_order(
                patch_nums=patch_nums,
                block_sizes=cfg.block_sizes,
                valid_token_num=total_tokens,
            )
            order_mx = mx.array(token_order)
            x_seq = x_seq[order_mx]
            coords_np = coords_np[token_order]
            modality_np = modality_np[token_order]

    return PackedRefinerInputs(
        x=x_seq,
        coords_mapping=mx.array(coords_np),
        modality_mapping=mx.array(modality_np),
        local_attn_handler=handler,
        token_restore_order=token_restore_order,
        video_shape_cthw=(c_v, t, h, w),
        audio_shape_lc=(n_a, cfg.audio_in_channels),
        patch_nums=patch_nums,
        t_patch_size=cfg.t_patch_size,
        patch_size=cfg.patch_size,
    )


def unpack_refiner_outputs(
    model_out: mx.array,  # [total_tokens, max(c_v, c_a)]
    packed: PackedRefinerInputs,
) -> tuple[mx.array, mx.array]:
    """Restore block order and depack ``(video_latent [1, C_v, T, H, W], audio_latent [1, L_a, C_a])``."""
    if packed.token_restore_order is not None:
        model_out = model_out[mx.array(packed.token_restore_order)]

    c_v, t, h, w = packed.video_shape_cthw
    tp, hp, wp = packed.patch_nums
    n_v = tp * hp * wp
    pt, ph, pw = packed.t_patch_size, packed.patch_size, packed.patch_size
    c_patch = c_v // (pt * ph * pw) if (pt * ph * pw) > 1 else c_v

    v_tok = model_out[:n_v, : c_patch * pt * ph * pw]
    if pt == 1 and ph == 1 and pw == 1:
        video_out = v_tok.reshape(tp, hp, wp, c_v).transpose(3, 0, 1, 2)[None]
    else:
        video_out = (
            v_tok.reshape(tp, hp, wp, pt, ph, pw, c_patch)
            .transpose(6, 0, 3, 1, 4, 2, 5)
            .reshape(1, c_patch, t, h, w)
        )

    n_a, c_a = packed.audio_shape_lc
    audio_out = model_out[n_v : n_v + n_a, :c_a][None]
    return video_out, audio_out


def dense_gqa_attention(
    q: mx.array,  # [S, H_q, D]
    k: mx.array,  # [S, H_kv, D]
    v: mx.array,  # [S, H_kv, D]
    *,
    softmax_scale: float | None = None,
) -> mx.array:
    """Full-sequence GQA attention via ``mx.fast.scaled_dot_product_attention``."""
    scale = (q.shape[-1] ** -0.5) if softmax_scale is None else float(softmax_scale)
    q_b = q.transpose(1, 0, 2)[None]  # [1, H_q, S, D]
    k_b = k.transpose(1, 0, 2)[None]  # [1, H_kv, S, D]
    v_b = v.transpose(1, 0, 2)[None]  # [1, H_kv, S, D]
    out_b = mx.fast.scaled_dot_product_attention(q_b, k_b, v_b, scale=scale)
    return out_b[0].transpose(1, 0, 2)  # [S, H_q, D]


def window_local_gqa_attention(
    q: mx.array,  # [S, H_q, D]
    k: mx.array,  # [S, H_kv, D]
    v: mx.array,  # [S, H_kv, D]
    handler: WindowLocalAttnHandler,
    *,
    chunk_blocks: int = 16,
    softmax_scale: float | None = None,
) -> mx.array:
    """3D Block-Local Window GQA Attention in MLX without O(S^2) dense materialization.

    Uses ``mx.fast.scaled_dot_product_attention`` natively for GQA (no KV pre-tiling).
    Windowed video blocks are gathered into bounded ``[B_chunk, H_kv, K_win, D]``
    slabs with a ``[B_chunk, 1, 1, K_win]`` boolean mask; full-attention tail tokens
    (audio/text/ref) run against the full ``[1, H_kv, S, D]`` KV sequence in one call.
    """
    seqlen, num_heads_q, head_dim = q.shape
    scale = (head_dim ** -0.5) if softmax_scale is None else (
        float(softmax_scale) if handler.softmax_scale is None else float(handler.softmax_scale)
    )
    if handler.softmax_scale is not None and softmax_scale is None:
        scale = float(handler.softmax_scale)

    plan = handler.get_plan(seqlen, chunk_blocks=chunk_blocks)
    if not plan.window_chunks and not plan.full_q_segments:
        return mx.zeros_like(q)

    # Fast path: single full segment covering the entire sequence.
    if not plan.window_chunks and plan.full_q_segments == ((0, seqlen),):
        return dense_gqa_attention(q, k, v, softmax_scale=scale)

    outputs: list[tuple[int, int, mx.array]] = []

    # 1. Windowed query chunks (video blocks).
    for chunk in plan.window_chunks:
        q_c = q[chunk.q_gather_idx].transpose(0, 2, 1, 3)  # [B, H_q, max_q, D]
        k_c = k[chunk.k_gather_idx].transpose(0, 2, 1, 3)  # [B, H_kv, max_k, D]
        v_c = v[chunk.k_gather_idx].transpose(0, 2, 1, 3)  # [B, H_kv, max_k, D]
        out_c = mx.fast.scaled_dot_product_attention(
            q_c, k_c, v_c, scale=scale, mask=chunk.k_mask
        )  # [B, H_q, max_q, D]
        out_c = out_c.transpose(0, 2, 1, 3)  # [B, max_q, H_q, D]
        if chunk.uniform_q_len and _is_contiguous_span(chunk.q_starts, chunk.q_ends):
            outputs.append(
                (chunk.q_starts[0], chunk.q_ends[-1], out_c.reshape(-1, num_heads_q, head_dim))
            )
        else:
            for b, (qs, qe, ql) in enumerate(zip(chunk.q_starts, chunk.q_ends, chunk.q_lens)):
                outputs.append((qs, qe, out_c[b, :ql]))

    # 2. Full-sequence query segments (audio, text, ref tokens).
    if plan.full_q_segments:
        k_full = k.transpose(1, 0, 2)[None]
        v_full = v.transpose(1, 0, 2)[None]
        for qs, qe in plan.full_q_segments:
            q_seg = q[qs:qe].transpose(1, 0, 2)[None]
            out_seg = mx.fast.scaled_dot_product_attention(
                q_seg, k_full, v_full, scale=scale
            )[0].transpose(1, 0, 2)
            outputs.append((qs, qe, out_seg))

    # Assemble in sequence order, inserting zeros if any uncovered gap exists.
    outputs.sort(key=lambda item: item[0])
    pieces: list[mx.array] = []
    cursor = 0
    for qs, qe, ten in outputs:
        if qs > cursor:
            pieces.append(mx.zeros((qs - cursor, num_heads_q, head_dim), dtype=q.dtype))
        pieces.append(ten)
        cursor = qe
    if cursor < seqlen:
        pieces.append(mx.zeros((seqlen - cursor, num_heads_q, head_dim), dtype=q.dtype))

    return pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=0)


def _is_contiguous_span(starts: tuple[int, ...], ends: tuple[int, ...]) -> bool:
    for i in range(1, len(starts)):
        if starts[i] != ends[i - 1]:
            return False
    return True
