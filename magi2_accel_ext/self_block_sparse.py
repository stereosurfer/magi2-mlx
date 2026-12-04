"""Self-block-preserving 3D block-sparse attention selector for MAGI-2 Preview on MLX.

Fixes Experiment 1's 40-step PSNR collapse by:
1. Packing video Q/K/V into true 3D spatial-temporal blocks ``(gt, gh, gw, bt*bh*bw)``
   instead of slicing raster-ordered sequences with large ``q_tile=1024`` windows.
2. Using block-aligned query tiling (``q_tile = 128`` or ``256``).
3. Enforcing mandatory local self-block (+ optional 3D radius neighborhood) inclusion
   prior to filling remaining ``keep_frac`` budget via deduplicated Top-K coarse scoring.
4. Keeping all Audio + Text tokens dense (both as KV for all queries and optionally as
   dense queries).
5. Supporting step-aware warmup / final dense scheduling via ``StepAwareSparseSchedule``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

from magi2_mlx.attention import BlockSparseProfile, _extract_always_kv, _pack_video_blocks
from magi2_mlx.config import TokenLayout


@dataclass
class StepAwareSparseSchedule:
    """Controls when block-sparse attention is active across denoising steps."""

    warmup_dense_steps: int = 4
    final_dense_steps: int = 0
    total_steps: int = 40
    current_step: int = 0

    def set_step(self, step: int, total_steps: int | None = None) -> None:
        self.current_step = int(step)
        if total_steps is not None:
            self.total_steps = int(total_steps)

    def is_sparse_step(self, step: int | None = None) -> bool:
        s = self.current_step if step is None else int(step)
        if s < self.warmup_dense_steps:
            return False
        if self.final_dense_steps > 0 and s >= max(0, self.total_steps - self.final_dense_steps):
            return False
        return True


@dataclass
class SelfBlockSparseProfile:
    """Configuration for 3D block-aligned Self-Block-Sparse attention."""

    block_grid: tuple[int, int, int] = (2, 4, 4)
    keep_video_block_frac: float = 0.30
    local_radius_thw: tuple[int, int, int] = (0, 1, 1)
    always_keep_audio: bool = True
    always_keep_text: bool = True
    dense_always_queries: bool = True
    dense_layers: tuple[int, ...] = (0, 1, 38, 39)
    q_tile: int = 256
    eval_batch_tiles: int = 1
    min_sparse_blocks: int = 0
    layer_keep_fracs: dict[int, float] = field(default_factory=dict)
    schedule: StepAwareSparseSchedule | None = None

    @classmethod
    def from_block_sparse_profile(
        cls,
        base: BlockSparseProfile,
        *,
        local_radius_thw: tuple[int, int, int] = (0, 1, 1),
        q_tile: int = 128,
        eval_batch_tiles: int = 4,
        dense_always_queries: bool = True,
        min_sparse_blocks: int = 0,
        schedule: StepAwareSparseSchedule | None = None,
    ) -> "SelfBlockSparseProfile":
        return cls(
            block_grid=base.block_grid,
            keep_video_block_frac=base.keep_video_block_frac,
            local_radius_thw=local_radius_thw,
            always_keep_audio=base.always_keep_audio,
            always_keep_text=base.always_keep_text,
            dense_always_queries=dense_always_queries,
            dense_layers=base.dense_layers,
            q_tile=q_tile,
            eval_batch_tiles=eval_batch_tiles,
            min_sparse_blocks=min_sparse_blocks,
            layer_keep_fracs=dict(base.layer_keep_fracs),
            schedule=schedule,
        )

    def should_sparsify(self, layer_idx: int) -> bool:
        if layer_idx in self.dense_layers:
            return False
        if self.schedule is not None and not self.schedule.is_sparse_step():
            return False
        return self.keep_frac_for_layer(layer_idx) < 1.0

    def keep_frac_for_layer(self, layer_idx: int) -> float:
        if layer_idx in self.dense_layers:
            return 1.0
        if layer_idx in self.layer_keep_fracs:
            return float(self.layer_keep_fracs[layer_idx])
        return float(self.keep_video_block_frac)


_MANDATORY_MASK_CACHE: dict[tuple[Any, ...], mx.array] = {}


def _grid_dims(layout: TokenLayout | None, n_blk: int, block_grid: tuple[int, int, int]) -> tuple[int, int, int]:
    if layout is not None:
        bt, bh, bw = block_grid
        gt = layout.num_frames_lat // bt
        gh = layout.lat_h // bh
        gw = layout.lat_w // bw
        if gt * gh * gw == n_blk:
            return gt, gh, gw
    return n_blk, 1, 1


def _get_mandatory_boost_table(
    gt: int,
    gh: int,
    gw: int,
    q_blocks_per_tile: int,
    local_radius_thw: tuple[int, int, int],
    k_sel: int,
) -> mx.array:
    """Build cached [n_tiles, n_blk] float32 boost (+1e6 for mandatory self/local blocks)."""
    key = (gt, gh, gw, q_blocks_per_tile, local_radius_thw, k_sel)
    cached = _MANDATORY_MASK_CACHE.get(key)
    if cached is not None:
        return cached

    n_blk = gt * gh * gw
    dt, dh, dw = (int(local_radius_thw[0]), int(local_radius_thw[1]), int(local_radius_thw[2]))
    idx = np.arange(n_blk, dtype=np.int32)
    bt_i = idx // (gh * gw)
    rem = idx % (gh * gw)
    bh_i = rem // gw
    bw_i = rem % gw

    n_tiles = (n_blk + q_blocks_per_tile - 1) // q_blocks_per_tile
    boost = np.zeros((n_tiles, n_blk), dtype=np.float32)

    for t_idx in range(n_tiles):
        b0 = t_idx * q_blocks_per_tile
        b1 = min(b0 + q_blocks_per_tile, n_blk)
        dist_min = np.full((n_blk,), 1_000_000, dtype=np.int32)
        in_radius = np.zeros((n_blk,), dtype=bool)
        for b in range(b0, b1):
            d_t = np.abs(bt_i - bt_i[b])
            d_h = np.abs(bh_i - bh_i[b])
            d_w = np.abs(bw_i - bw_i[b])
            cand = (d_t <= dt) & (d_h <= dh) & (d_w <= dw)
            in_radius |= cand
            dist_min = np.minimum(dist_min, d_t + d_h + d_w)

        cand_idx = np.flatnonzero(in_radius)
        if cand_idx.size > k_sel:
            order = np.lexsort((cand_idx, dist_min[cand_idx]))
            cand_idx = cand_idx[order[:k_sel]]
        boost[t_idx, cand_idx] = 1e6

    arr = mx.array(boost, dtype=mx.float32)
    mx.eval(arr)
    _MANDATORY_MASK_CACHE[key] = arr
    return arr


def _compute_q_block_means(
    q_b: mx.array,
    n_vid: int,
    gt: int,
    gh: int,
    gw: int,
    block_grid: tuple[int, int, int],
    blk_sz: int,
    n_blk: int,
) -> mx.array:
    """Compute [H, n_blk, D] coarse query block means without materializing full packed Q."""
    H, _, D = q_b.shape
    bt, bh, bw = block_grid
    if (gh, gw) == (1, 1) or gt * bt * gh * bh * gw * bw != n_vid:
        qm = mx.mean(q_b[:, :n_vid, :].reshape(H, n_blk, blk_sz, D), axis=2)
        mx.eval(qm)
        return qm

    tokens_per_gt = gh * gw * blk_sz
    gt_step = max(1, min(gt, 4))
    qm_parts: list[mx.array] = []
    for gt0 in range(0, gt, gt_step):
        gt1 = min(gt0 + gt_step, gt)
        q_sub = q_b[:, gt0 * tokens_per_gt : gt1 * tokens_per_gt, :]
        qc = (
            q_sub.reshape(H, gt1 - gt0, bt, gh, bh, gw, bw, D)
            .transpose(0, 1, 3, 5, 2, 4, 6, 7)
            .reshape(H, (gt1 - gt0) * gh * gw, blk_sz, D)
        )
        qm_c = mx.mean(qc, axis=2)
        mx.eval(qm_c)
        qm_parts.append(qm_c)
    qm = qm_parts[0] if len(qm_parts) == 1 else mx.concatenate(qm_parts, axis=1)
    mx.eval(qm)
    return qm


def _unpack_video_blocks(
    out_blk: mx.array,
    B: int,
    H: int,
    n_vid: int,
    D: int,
    gt: int,
    gh: int,
    gw: int,
    block_grid: tuple[int, int, int],
) -> mx.array:
    """Inverse-permute [B, H, n_vid, D] from 3D block order back to flat [T, H, W] order."""
    bt, bh, bw = block_grid
    if (gh, gw) != (1, 1) and gt * bt * gh * bh * gw * bw == n_vid:
        return (
            out_blk.reshape(B, H, gt, gh, gw, bt, bh, bw, D)
            .transpose(0, 1, 2, 5, 3, 6, 4, 7, 8)
            .reshape(B, H, n_vid, D)
        )
    return out_blk.reshape(B, H, n_vid, D)


def _pack_kv_blocks_1b(
    k_b: mx.array,
    v_b: mx.array,
    n_vid: int,
    gt: int,
    gh: int,
    gw: int,
    block_grid: tuple[int, int, int],
    blk_sz: int,
    n_blk: int,
) -> tuple[mx.array, mx.array]:
    """Pack single-batch [H, S, D] video K/V into [H, n_blk, blk_sz, D] sequentially."""
    H, _, D = k_b.shape
    bt, bh, bw = block_grid
    is_3d = (gh, gw) != (1, 1) and gt * bt * gh * bh * gw * bw == n_vid

    def _pack_one(arr: mx.array) -> mx.array:
        if is_3d:
            out = (
                arr[:, :n_vid, :]
                .reshape(H, gt, bt, gh, bh, gw, bw, D)
                .transpose(0, 1, 3, 5, 2, 4, 6, 7)
                .reshape(H, n_blk, blk_sz, D)
            )
        else:
            out = arr[:, :n_vid, :].reshape(H, n_blk, blk_sz, D)
        mx.eval(out)
        return out

    return _pack_one(k_b), _pack_one(v_b)


def _pack_q_gt_window(
    q_b: mx.array,
    n_vid: int,
    gt0: int,
    gt1: int,
    gt: int,
    gh: int,
    gw: int,
    block_grid: tuple[int, int, int],
    blk_sz: int,
) -> mx.array:
    """Pack [gt0:gt1] frame-pair window of Q into [H, (gt1-gt0)*gh*gw, blk_sz, D] (~42 MB)."""
    H, _, D = q_b.shape
    bt, bh, bw = block_grid
    tokens_per_gt = gh * gw * blk_sz
    q_sub = q_b[:, gt0 * tokens_per_gt : gt1 * tokens_per_gt, :]
    out = (
        q_sub.reshape(H, gt1 - gt0, bt, gh, bh, gw, bw, D)
        .transpose(0, 1, 3, 5, 2, 4, 6, 7)
        .reshape(H, (gt1 - gt0) * gh * gw, blk_sz, D)
    )
    mx.eval(out)
    return out


def _resolve_video_layout_dims(
    S: int,
    layout: TokenLayout | None,
    block_grid: tuple[int, int, int],
) -> tuple[int, int, int, int, int, int] | None:
    """Return ``(n_vid, n_blk, blk_sz, gt, gh, gw)`` or ``None`` if sequence is too short."""
    bt, bh, bw = block_grid
    blk_sz = bt * bh * bw
    if layout is not None:
        n_vid = layout.num_video_tokens
        if 0 < n_vid <= S:
            gt = layout.num_frames_lat // bt
            gh = layout.lat_h // bh
            gw = layout.lat_w // bw
            n_blk = gt * gh * gw
            if n_blk > 0 and n_blk * blk_sz == n_vid:
                return n_vid, n_blk, blk_sz, gt, gh, gw
    n_blk = S // blk_sz
    if n_blk <= 1:
        return None
    n_vid = n_blk * blk_sz
    return n_vid, n_blk, blk_sz, n_blk, 1, 1


def self_block_sparse_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    sinks: mx.array | None,
    profile: SelfBlockSparseProfile,
    layer_idx: int,
    layout: TokenLayout | None = None,
    q_tile: int | None = None,
) -> mx.array:
    """3D Block-Aligned Self-Block-Preserving Selected-KV SDPA."""
    B, H, S, D = q.shape
    keep_frac = profile.keep_frac_for_layer(layer_idx)
    if not profile.should_sparsify(layer_idx) or keep_frac >= 1.0:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)

    dims = _resolve_video_layout_dims(S, layout, profile.block_grid)
    if dims is None:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)
    n_vid, n_blk, blk_sz, gt, gh, gw = dims
    if profile.min_sparse_blocks > 0 and n_blk < profile.min_sparse_blocks:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)
    k_sel = max(1, min(n_blk, int(round(keep_frac * n_blk))))
    if k_sel >= n_blk:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)

    k_alw, v_alw = _extract_always_kv(k, v, n_vid, layout, profile)  # type: ignore[arg-type]

    eff_q_tile = q_tile if q_tile is not None else profile.q_tile
    # Auto-cap on short grids and keep self-blocks <= 25% of k_sel so cross-row/global context survives
    max_bpt = max(1, n_blk // 4) if n_blk <= 32 else n_blk
    q_blocks_per_tile = max(1, min(max_bpt, eff_q_tile // blk_sz, max(1, k_sel // 4)))
    mandatory_boost = _get_mandatory_boost_table(
        gt, gh, gw, q_blocks_per_tile, profile.local_radius_thw, k_sel
    )

    batch_outs: list[mx.array] = []
    for b_idx in range(B):
        qb = q[b_idx]  # [H, S, D]
        kb_alw = k_alw[b_idx : b_idx + 1] if k_alw is not None else None
        vb_alw = v_alw[b_idx : b_idx + 1] if v_alw is not None else None

        q_blk_mean = _compute_q_block_means(
            qb, n_vid, gt, gh, gw, profile.block_grid, blk_sz, n_blk
        )
        kb_blk, vb_blk = _pack_kv_blocks_1b(
            k[b_idx], v[b_idx], n_vid, gt, gh, gw, profile.block_grid, blk_sz, n_blk
        )
        k_blk_mean: mx.array | None = mx.mean(kb_blk, axis=2)  # [H, n_blk, D]
        k_blk_mean_t = k_blk_mean.transpose(0, 2, 1)  # [H, D, n_blk]
        mx.eval(q_blk_mean, k_blk_mean_t)
        if profile.dense_always_queries:
            k_blk_mean = None

        vid_chunks: list[mx.array] = []
        n_tiles = (n_blk + q_blocks_per_tile - 1) // q_blocks_per_tile
        ebt = 0 if (profile.eval_batch_tiles <= 0 or n_blk * k_sel > 400_000) else int(profile.eval_batch_tiles)
        # Score coarse blocks in 16-tile chunks (~8-20 MB) instead of full [H, n_blk, n_blk] (154 MB)
        score_chunk_tiles = 16
        coarse_chunk: mx.array | None = None
        chunk_b0 = 0
        # Pack Q in 2-gt windows (~42 MB instead of 336 MB) for fast O(1) tile slicing
        bt, bh, bw = profile.block_grid
        is_3d_q = (gh, gw) != (1, 1) and gt * bt * gh * bh * gw * bw == n_vid
        blk_per_gt = gh * gw
        q_win_blk: mx.array | None = None
        win_gt0 = 0
        win_gt1 = 0
        if not is_3d_q:
            q_win_blk = qb[:, :n_vid, :].reshape(H, n_blk, blk_sz, D)
            mx.eval(q_win_blk)

        for t_idx in range(n_tiles):
            if coarse_chunk is None or (t_idx % score_chunk_tiles) == 0:
                chunk_b0 = t_idx * q_blocks_per_tile
                chunk_b1 = min((t_idx + score_chunk_tiles) * q_blocks_per_tile, n_blk)
                coarse_chunk = mx.matmul(q_blk_mean[:, chunk_b0:chunk_b1, :], k_blk_mean_t) * scale
                mx.eval(coarse_chunk)
            b0 = t_idx * q_blocks_per_tile
            b1 = min(b0 + q_blocks_per_tile, n_blk)
            if is_3d_q:
                need_gt0 = b0 // blk_per_gt
                need_gt1 = (b1 - 1) // blk_per_gt + 1
                if q_win_blk is None or need_gt0 < win_gt0 or need_gt1 > win_gt1:
                    q_win_blk = None
                    win_gt0 = need_gt0
                    win_gt1 = min(gt, max(need_gt1, need_gt0 + 2))
                    q_win_blk = _pack_q_gt_window(
                        qb, n_vid, win_gt0, win_gt1, gt, gh, gw, profile.block_grid, blk_sz
                    )
                qb_off = win_gt0 * blk_per_gt
                q_tile_blk = q_win_blk[:, b0 - qb_off : b1 - qb_off, :, :].reshape(
                    1, H, (b1 - b0) * blk_sz, D
                )
            else:
                assert q_win_blk is not None
                q_tile_blk = q_win_blk[:, b0:b1, :, :].reshape(1, H, (b1 - b0) * blk_sz, D)

            lb0 = b0 - chunk_b0
            lb1 = b1 - chunk_b0
            tile_scores = coarse_chunk[:, lb0, :] if (lb1 - lb0) == 1 else mx.max(coarse_chunk[:, lb0:lb1, :], axis=1)

            boosted = mx.clip(tile_scores.astype(mx.float32), -1e4, 1e4) + mandatory_boost[t_idx][None, :]
            top_idx = mx.argpartition(-boosted, kth=k_sel - 1, axis=-1)[:, :k_sel].astype(mx.uint32)
            sel_idx = top_idx[:, :, None, None]

            k_cat = mx.take_along_axis(kb_blk, sel_idx, axis=1).reshape(1, H, k_sel * blk_sz, D)
            if kb_alw is not None:
                k_cat = mx.concatenate([k_cat, kb_alw], axis=2)
            if ebt == 0:
                mx.eval(k_cat)

            v_cat = mx.take_along_axis(vb_blk, sel_idx, axis=1).reshape(1, H, k_sel * blk_sz, D)
            if vb_alw is not None:
                v_cat = mx.concatenate([v_cat, vb_alw], axis=2)
            if ebt == 0:
                mx.eval(v_cat)

            out_tile = mx.fast.scaled_dot_product_attention(
                q_tile_blk, k_cat, v_cat, scale=scale, sinks=sinks
            )
            del q_tile_blk, tile_scores, boosted, top_idx, sel_idx, k_cat, v_cat
            if ebt == 0:
                mx.eval(out_tile)
                vid_chunks.append(out_tile)
            else:
                mx.async_eval(out_tile)
                vid_chunks.append(out_tile)
                if len(vid_chunks) > ebt:
                    mx.eval(vid_chunks[-ebt - 1])

        if ebt > 0 and vid_chunks:
            mx.eval(vid_chunks[-1])
        del q_blk_mean, k_blk_mean_t, coarse_chunk

        if S > n_vid and not profile.dense_always_queries:
            assert k_blk_mean is not None
            q_alw = q[b_idx : b_idx + 1, :, n_vid:, :]
            q_alw_mean = mx.mean(q_alw[0], axis=1, keepdims=True)  # [H, 1, D]
            alw_scores = mx.matmul(q_alw_mean, k_blk_mean.transpose(0, 2, 1))[:, 0, :] * scale
            top_alw = mx.argpartition(-alw_scores, kth=k_sel - 1, axis=-1)[:, :k_sel].astype(mx.uint32)
            sel_alw = top_alw[:, :, None, None]
            k_cat = mx.take_along_axis(kb_blk, sel_alw, axis=1).reshape(1, H, k_sel * blk_sz, D)
            v_cat = mx.take_along_axis(vb_blk, sel_alw, axis=1).reshape(1, H, k_sel * blk_sz, D)
            if kb_alw is not None and vb_alw is not None:
                k_cat = mx.concatenate([k_cat, kb_alw], axis=2)
                v_cat = mx.concatenate([v_cat, vb_alw], axis=2)
            out_alw = mx.fast.scaled_dot_product_attention(
                q_alw, k_cat, v_cat, scale=scale, sinks=sinks
            )
            mx.eval(out_alw)
            del k_cat, v_cat, top_alw, sel_alw
        else:
            out_alw = None

        del q_win_blk, k_blk_mean, kb_blk, vb_blk
        out_vid_packed = (
            mx.concatenate(vid_chunks, axis=2) if len(vid_chunks) > 1 else vid_chunks[0]
        )
        mx.eval(out_vid_packed)
        del vid_chunks
        out_vid = _unpack_video_blocks(
            out_vid_packed, 1, H, n_vid, D, gt, gh, gw, profile.block_grid
        )
        mx.eval(out_vid)
        del out_vid_packed

        if S > n_vid:
            if out_alw is None:
                q_alw = q[b_idx : b_idx + 1, :, n_vid:, :]
                out_alw = mx.fast.scaled_dot_product_attention(
                    q_alw,
                    k[b_idx : b_idx + 1],
                    v[b_idx : b_idx + 1],
                    scale=scale,
                    sinks=sinks,
                )
                mx.eval(out_alw)
            out_full = mx.concatenate([out_vid, out_alw], axis=2)
            mx.eval(out_full)
            del out_vid, out_alw
            batch_outs.append(out_full)
        else:
            batch_outs.append(out_vid)

    return mx.concatenate(batch_outs, axis=0) if B > 1 else batch_outs[0]


class SelfBlockSparseKVSelector:
    """Drop-in replacement for ``BlockSparseKVSelector`` on ``Magi2PreviewModel``.

    Compatible with ``Magi2CheckpointAttention`` via ``selector.profile.should_sparsify(layer_idx)``
    and ``selector.run_sdpa(...)``.
    """

    def __init__(
        self,
        profile: SelfBlockSparseProfile,
        schedule: StepAwareSparseSchedule | None = None,
    ) -> None:
        self.profile = profile
        if schedule is not None:
            self.profile.schedule = schedule
        elif self.profile.schedule is None:
            self.profile.schedule = StepAwareSparseSchedule(warmup_dense_steps=0, final_dense_steps=0)

    @property
    def schedule(self) -> StepAwareSparseSchedule | None:
        return self.profile.schedule

    def set_step(self, step: int, total_steps: int | None = None) -> None:
        if self.profile.schedule is not None:
            self.profile.schedule.set_step(step, total_steps=total_steps)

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
        return self_block_sparse_sdpa(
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

    def select_indices_for_tile(
        self,
        q: mx.array,
        k: mx.array,
        *,
        scale: float,
        layer_idx: int,
        layout: TokenLayout | None = None,
        q_tile: int | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Diagnostic helper returning ``(selected_block_indices [H, n_tiles, k_sel], mandatory_mask [n_tiles, n_blk])``."""
        packed = _pack_video_blocks(k, k, layout, self.profile)  # type: ignore[arg-type]
        if packed is None:
            raise ValueError("Sequence cannot be packed into 3D video blocks")
        k_vid_blk, _, n_vid, n_blk, blk_sz = packed
        keep_frac = self.profile.keep_frac_for_layer(layer_idx)
        k_sel = max(1, min(n_blk, int(round(keep_frac * n_blk))))
        gt, gh, gw = _grid_dims(layout, n_blk, self.profile.block_grid)
        eff_q_tile = q_tile if q_tile is not None else self.profile.q_tile
        max_bpt = max(1, n_blk // 4) if n_blk <= 32 else n_blk
        q_blocks_per_tile = max(1, min(max_bpt, eff_q_tile // blk_sz, k_sel))
        mandatory_boost = _get_mandatory_boost_table(
            gt, gh, gw, q_blocks_per_tile, self.profile.local_radius_thw, k_sel
        )
        q_blk_mean = _compute_q_block_means(
            q[0], n_vid, gt, gh, gw, self.profile.block_grid, blk_sz, n_blk
        )
        k_blk_mean = mx.mean(k_vid_blk[0], axis=2)
        coarse_scores = mx.matmul(q_blk_mean, k_blk_mean.transpose(0, 2, 1)) * scale
        n_tiles = (n_blk + q_blocks_per_tile - 1) // q_blocks_per_tile
        indices: list[mx.array] = []
        for t_idx in range(n_tiles):
            b0 = t_idx * q_blocks_per_tile
            b1 = min(b0 + q_blocks_per_tile, n_blk)
            ts = coarse_scores[:, b0, :] if b1 - b0 == 1 else mx.max(coarse_scores[:, b0:b1, :], axis=1)
            boosted = mx.clip(ts.astype(mx.float32), -1e4, 1e4) + mandatory_boost[t_idx][None, :]
            top_idx = mx.argpartition(-boosted, kth=k_sel - 1, axis=-1)[:, :k_sel].astype(mx.uint32)
            indices.append(top_idx)
        out_idx = mx.stack(indices, axis=1)
        mx.eval(out_idx)
        return out_idx, (mandatory_boost > 0.0)
