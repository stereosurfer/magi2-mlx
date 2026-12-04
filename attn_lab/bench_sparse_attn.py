"""Attention Lab: Pure-MLX Sparse & Tiled Attention Benchmarks for MAGI-2 on Apple M5 Max.

Measures on Apple M5 Max (MLX 0.32.5):
1. Baseline Dense SDPA: B=1, H=24, D=128, sinks=(24,) at S=15,000 (272p) and S=58,112 (540p),
   comparing bfloat16 vs float16 throughput and peak memory.
2. Q-Tile Chunked Dense SDPA: q_tile in {1024, 2048, 4096} vs monolithic SDPA.
3. Pure-MLX Block-Sparse Selected-KV SDPA: B_tok in {128, 64}, keeping N_always=1024
   audio+text tokens always dense + Top-K {10%, 20%, 30%, 50%} video KV blocks per Q-tile
   with sinks=(24,) bf16. Measures ms/layer, speedup vs dense, projected 40-layer time,
   peak memory (<10 GiB), and numerical rel_l2 vs dense on peaked synthetic Q/K.
4. Mask Overhead Check at S=15,000: compares mx.fast.scaled_dot_product_attention(..., mask=bool_mask)
   (both broadcast 1-head and full 24-head 4D masks, and varying sparsity densities) against
   gathered/selected-KV block-sparse SDPA to verify whether MLX skips masked tiles.
"""
from __future__ import annotations

import importlib.metadata
import json
import math
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx

LAB_DIR = Path(__file__).resolve().parent
B = 1
H = 24
D = 128
N_ALWAYS = 1024
NUM_LAYERS = 40
SEQ_LENGTHS = [15000, 58112]
TOP_K_PCTS = [0.10, 0.20, 0.30, 0.50]


def sysctl_str(key: str) -> str:
    try:
        return subprocess.check_output(["/usr/sbin/sysctl", "-n", key], text=True, timeout=2.0).strip()
    except Exception:
        return ""


def read_vm_stats() -> dict[str, Any]:
    pressure = int(sysctl_str("kern.memorystatus_vm_pressure_level") or -1)
    wired_limit_mb = int(sysctl_str("iogpu.wired_limit_mb") or -1)
    hw_mem_bytes = int(sysctl_str("hw.memsize") or 0)
    avail_gib = -1.0
    try:
        vm = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=2.0)
        m_ps = re.search(r"page size of (\d+) bytes", vm)
        ps = int(m_ps.group(1)) if m_ps else 16384
        vals = {k: int(v) for k, v in re.findall(r"^([^:]+):\s+(\d+)\.", vm, re.M)}
        pages = (
            vals.get("Pages free", 0)
            + vals.get("Pages inactive", 0)
            + vals.get("Pages purgeable", 0)
            + vals.get("Pages speculative", 0)
        )
        avail_gib = pages * ps / (1024**3)
    except Exception:
        pass
    return {
        "vm_pressure": pressure,
        "iogpu_wired_limit_mb": wired_limit_mb,
        "hw_mem_gib": round(hw_mem_bytes / (1024**3), 2),
        "available_gib": round(avail_gib, 2),
    }


def bench_fn(fn: Callable[[], Any], warmup: int = 1, runs: int = 3) -> dict[str, Any]:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    mx.reset_peak_memory()
    base_active = mx.get_active_memory()
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    peak_bytes = mx.get_peak_memory()
    return {
        "median_ms": round(statistics.median(times_ms), 2),
        "min_ms": round(min(times_ms), 2),
        "max_ms": round(max(times_ms), 2),
        "runs_ms": [round(t, 2) for t in times_ms],
        "peak_gib": round(peak_bytes / (1024**3), 3),
        "delta_peak_gib": round(max(0, peak_bytes - base_active) / (1024**3), 3),
    }


def tflops_dense(s: int, ms: float) -> float:
    flops = 4.0 * B * H * s * s * D
    return round(flops / (ms * 1e-3 * 1e12), 2)


def make_peaked_qkv(
    s: int,
    *,
    b_tok: int = 128,
    n_always: int = N_ALWAYS,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 42,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Generate synthetic Q, K, V, sinks with realistic peaked sparse block structure.

    Every query attends strongly to:
      - N_always audio+text tokens (dims 0:16, logit ~ +8.5)
      - 3 decaying semantic/spatiotemporal clusters out of 24 (~12.5% of video blocks):
        primary (~4.2%, logit ~ +9.5), secondary (~4.2%, logit ~ +7.5),
        tertiary (~4.2%, logit ~ +5.5) on dims 16:80, while background blocks
        have near-zero uncorrelated dot products.
    """
    mx.random.seed(seed)
    q = mx.random.normal((B, H, s, D), dtype=mx.float32) * 0.35
    k = mx.random.normal((B, H, s, D), dtype=mx.float32) * 0.35
    v = mx.random.normal((B, H, s, D), dtype=mx.float32)
    sinks = (mx.random.normal((H,), dtype=mx.float32) * 1.5).astype(dtype)

    # Always-dense signal on dims 0:16 (dot / sqrt(128) ~ 8.5)
    alw_u = mx.random.normal((1, H, 1, 16), dtype=mx.float32)
    alw_u = alw_u / (mx.sqrt(mx.sum(alw_u * alw_u, axis=-1, keepdims=True)) + 1e-6)
    q_alw = mx.broadcast_to(alw_u * 9.8, (1, H, s, 16))
    k_alw = mx.broadcast_to(alw_u * 9.8, (1, H, n_always, 16))

    # 24 orthonormal cluster directions in R^64 (dims 16:80)
    n_clusters = 24
    raw_dir = mx.random.normal((n_clusters, 64), dtype=mx.float32)
    # Gram-Schmidt orthogonalization in small 24x64 matrix
    ortho = []
    for i in range(n_clusters):
        vec = raw_dir[i]
        for prev in ortho:
            vec = vec - mx.sum(vec * prev) * prev
        vec = vec / (mx.sqrt(mx.sum(vec * vec)) + 1e-6)
        ortho.append(vec)
    cluster_dirs = mx.stack(ortho, axis=0)  # (24, 64)

    n_vid = s - n_always
    n_blk = n_vid // b_tok
    vid_end = n_always + n_blk * b_tok

    # Assign each video block per head to a cluster (H, n_blk)
    blk_cluster = (mx.arange(n_blk, dtype=mx.int32)[None, :] + mx.arange(H, dtype=mx.int32)[:, None] * 3) % n_clusters
    k_cluster_vecs = cluster_dirs[blk_cluster] * 10.0  # (H, n_blk, 64), norm=10
    k_vid_sig = mx.broadcast_to(k_cluster_vecs[None, :, :, None, :], (1, H, n_blk, b_tok, 64)).reshape(
        1, H, n_blk * b_tok, 64
    )

    # Each Q window of 512 tokens prefers 3 clusters with decaying strength:
    # dot(q, k) / sqrt(128): (10.8*10)/11.31=9.55, (8.5*10)/11.31=7.51, (6.2*10)/11.31=5.48
    q_win = 512
    n_qwin = (s + q_win - 1) // q_win
    w_ids = mx.arange(n_qwin, dtype=mx.int32)[None, :]
    h_ids = mx.arange(H, dtype=mx.int32)[:, None]
    c0 = (w_ids + h_ids * 5) % n_clusters
    c1 = (c0 + 7) % n_clusters
    c2 = (c0 + 13) % n_clusters
    q_win_vecs = (
        cluster_dirs[c0] * 10.8
        + cluster_dirs[c1] * 8.5
        + cluster_dirs[c2] * 6.2
    )  # (H, n_qwin, 64)
    q_vid_sig = mx.broadcast_to(q_win_vecs[None, :, :, None, :], (1, H, n_qwin, q_win, 64)).reshape(
        1, H, n_qwin * q_win, 64
    )[:, :, :s, :]

    q_final = mx.concatenate(
        [q[:, :, :, :16] + q_alw, q[:, :, :, 16:80] + q_vid_sig, q[:, :, :, 80:]],
        axis=-1,
    ).astype(dtype)

    k_ch0 = mx.concatenate([k[:, :, :n_always, :16] + k_alw, k[:, :, n_always:, :16]], axis=2)
    k_ch1_vid = k[:, :, n_always:vid_end, 16:80] + k_vid_sig
    if vid_end < s:
        k_ch1 = mx.concatenate([k[:, :, :n_always, 16:80], k_ch1_vid, k[:, :, vid_end:, 16:80]], axis=2)
    else:
        k_ch1 = mx.concatenate([k[:, :, :n_always, 16:80], k_ch1_vid], axis=2)
    k_final = mx.concatenate([k_ch0, k_ch1, k[:, :, :, 80:]], axis=-1).astype(dtype)

    v_final = v.astype(dtype)
    mx.eval(q_final, k_final, v_final, sinks)
    del q, k, v, alw_u, q_alw, k_alw, raw_dir, ortho, cluster_dirs, blk_cluster, k_cluster_vecs
    del k_vid_sig, q_win_vecs, q_vid_sig, k_ch0, k_ch1_vid, k_ch1
    mx.clear_cache()
    return q_final, k_final, v_final, sinks


def qtile_dense_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    sinks: mx.array,
    q_tile: int,
    eval_per_tile: bool = False,
) -> mx.array:
    s = q.shape[2]
    chunks: list[mx.array] = []
    for start in range(0, s, q_tile):
        end = min(start + q_tile, s)
        out_c = mx.fast.scaled_dot_product_attention(
            q[:, :, start:end, :],
            k,
            v,
            scale=scale,
            sinks=sinks,
        )
        if eval_per_tile:
            mx.eval(out_c)
        chunks.append(out_c)
    return mx.concatenate(chunks, axis=2)


def block_sparse_selected_kv_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    scale: float,
    sinks: mx.array,
    b_tok: int,
    q_tile: int,
    top_p: float,
    n_always: int = N_ALWAYS,
    q_sub_blk: int = 128,
    eval_batch_tiles: int = 2,
) -> mx.array:
    """Pure-MLX Block-Sparse Selected-KV SDPA.

    1. Splits KV into:
       - N_always (1024) dense audio+text tokens (plus any tail remainder < b_tok)
       - N_blk video blocks of size b_tok
       When n_always is a multiple of b_tok (1024 % 128 == 0, 1024 % 64 == 0),
       we stack all full blocks [0 .. n_always_blk + N_blk) and perform ONE
       per-head gather per Q-tile, avoiding an extra large KV concatenate!
    2. Coarse scoring:
       - Pool Q into sub-blocks of size q_sub_blk -> (H, n_q_sub, D)
       - Pool video KV blocks -> k_blk_mean (H, N_blk, D)
       - Single matmul for coarse scores (H, n_q_sub, N_blk) * scale
       - Per Q-tile, max-pool coarse scores across sub-blocks in the tile -> (H, N_blk)
       - argpartition Top-K blocks per head -> (H, k_sel)
    3. Gather selected KV blocks + always-dense blocks -> call native NAX SDPA with sinks.
    """
    _, h_cnt, s, d_dim = q.shape
    n_vid_total = s - n_always
    n_blk = n_vid_total // b_tok
    vid_end = n_always + n_blk * b_tok
    n_rem = s - vid_end
    k_sel = max(1, min(n_blk, int(round(top_p * n_blk))))

    # Check if n_always aligns cleanly with b_tok (true for both 128 and 64 since 1024=8*128=16*64)
    always_aligned = (n_always % b_tok) == 0
    if always_aligned:
        n_alw_blk = n_always // b_tok
        k_all_blk = k[0, :, :vid_end, :].reshape(h_cnt, n_alw_blk + n_blk, b_tok, d_dim)
        v_all_blk = v[0, :, :vid_end, :].reshape(h_cnt, n_alw_blk + n_blk, b_tok, d_dim)
        k_vid_mean = mx.mean(k_all_blk[:, n_alw_blk:, :, :], axis=2)  # (H, N_blk, D)
        alw_idx = mx.broadcast_to(mx.arange(n_alw_blk, dtype=mx.uint32)[None, :], (h_cnt, n_alw_blk))
        if n_rem > 0:
            k_rem = k[:, :, vid_end:, :]
            v_rem = v[:, :, vid_end:, :]
    else:
        k_dense = k[:, :, :n_always, :]
        v_dense = v[:, :, :n_always, :]
        if n_rem > 0:
            k_dense = mx.concatenate([k_dense, k[:, :, vid_end:, :]], axis=2)
            v_dense = mx.concatenate([v_dense, v[:, :, vid_end:, :]], axis=2)
        k_vid_blk = k[0, :, n_always:vid_end, :].reshape(h_cnt, n_blk, b_tok, d_dim)
        v_vid_blk = v[0, :, n_always:vid_end, :].reshape(h_cnt, n_blk, b_tok, d_dim)
        k_vid_mean = mx.mean(k_vid_blk, axis=2)

    # Coarse Q pooling (pad Q tail to multiple of q_sub_blk for scoring only)
    n_q_sub = (s + q_sub_blk - 1) // q_sub_blk
    q_pad_len = n_q_sub * q_sub_blk - s
    if q_pad_len > 0:
        q_for_pool = mx.concatenate(
            [q[0], mx.zeros((h_cnt, q_pad_len, d_dim), dtype=q.dtype)],
            axis=1,
        )
    else:
        q_for_pool = q[0]
    q_sub_mean = mx.mean(q_for_pool.reshape(h_cnt, n_q_sub, q_sub_blk, d_dim), axis=2)
    coarse_scores = mx.matmul(q_sub_mean, k_vid_mean.transpose(0, 2, 1)) * scale  # (H, n_q_sub, N_blk)

    out_chunks: list[mx.array] = []
    for start in range(0, s, q_tile):
        end = min(start + q_tile, s)
        sub0 = start // q_sub_blk
        sub1 = max(sub0 + 1, (end + q_sub_blk - 1) // q_sub_blk)
        tile_scores = mx.max(coarse_scores[:, sub0:sub1, :], axis=1)  # (H, N_blk)
        top_idx = mx.argpartition(-tile_scores, kth=k_sel - 1, axis=-1)[:, :k_sel].astype(mx.uint32)

        if always_aligned:
            sel_idx = mx.concatenate([alw_idx, top_idx + n_alw_blk], axis=1)[:, :, None, None]
            k_cat = mx.take_along_axis(k_all_blk, sel_idx, axis=1).reshape(
                1, h_cnt, (n_alw_blk + k_sel) * b_tok, d_dim
            )
            v_cat = mx.take_along_axis(v_all_blk, sel_idx, axis=1).reshape(
                1, h_cnt, (n_alw_blk + k_sel) * b_tok, d_dim
            )
            if n_rem > 0:
                k_cat = mx.concatenate([k_cat, k_rem], axis=2)
                v_cat = mx.concatenate([v_cat, v_rem], axis=2)
        else:
            sel_idx = top_idx[:, :, None, None]
            k_sel_arr = mx.take_along_axis(k_vid_blk, sel_idx, axis=1).reshape(1, h_cnt, k_sel * b_tok, d_dim)
            v_sel_arr = mx.take_along_axis(v_vid_blk, sel_idx, axis=1).reshape(1, h_cnt, k_sel * b_tok, d_dim)
            k_cat = mx.concatenate([k_dense, k_sel_arr], axis=2)
            v_cat = mx.concatenate([v_dense, v_sel_arr], axis=2)

        out_tile = mx.fast.scaled_dot_product_attention(
            q[:, :, start:end, :],
            k_cat,
            v_cat,
            scale=scale,
            sinks=sinks,
        )
        mx.async_eval(out_tile)
        out_chunks.append(out_tile)
        if eval_batch_tiles > 0 and len(out_chunks) > eval_batch_tiles:
            mx.eval(out_chunks[-eval_batch_tiles - 1])

    if out_chunks:
        mx.eval(out_chunks[-1])
    return mx.concatenate(out_chunks, axis=2)


def run_part1_baseline(report: dict[str, Any]) -> dict[tuple[int, str], float]:
    print("\n=== Part 1: Baseline Dense SDPA (bf16 vs fp16, sinks=(24,)) ===")
    scale = 1.0 / math.sqrt(D)
    part1: dict[str, Any] = {}
    dense_ms_map: dict[tuple[int, str], float] = {}

    for s in SEQ_LENGTHS:
        s_res: dict[str, Any] = {}
        for dtype_name, dtype in [("bfloat16", mx.bfloat16), ("float16", mx.float16)]:
            mx.random.seed(100 + s)
            q = mx.random.normal((B, H, s, D), dtype=dtype)
            k = mx.random.normal((B, H, s, D), dtype=dtype)
            v = mx.random.normal((B, H, s, D), dtype=dtype)
            sinks = (mx.random.normal((H,), dtype=mx.float32) * 1.5).astype(dtype)
            mx.eval(q, k, v, sinks)

            res = bench_fn(
                lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks),
                warmup=1,
                runs=3,
            )
            res["effective_tflops"] = tflops_dense(s, res["median_ms"])
            res["proj_40_layers_s"] = round(NUM_LAYERS * res["median_ms"] / 1000.0, 2)
            s_res[dtype_name] = res
            dense_ms_map[(s, dtype_name)] = res["median_ms"]

            print(
                f"  S={s:5d} {dtype_name:8s}: median={res['median_ms']:7.2f} ms | "
                f"{res['effective_tflops']:5.2f} TFLOP/s | 40L={res['proj_40_layers_s']:5.2f}s | "
                f"peak={res['peak_gib']:.3f} GiB"
            )
            del q, k, v, sinks
            mx.clear_cache()

        bf_ms = s_res["bfloat16"]["median_ms"]
        fp_ms = s_res["float16"]["median_ms"]
        s_res["fp16_vs_bf16_speedup"] = round(bf_ms / fp_ms, 3)
        part1[str(s)] = s_res

    report["part1_baseline_dense"] = part1
    return dense_ms_map


def run_part2_qtile_dense(report: dict[str, Any], dense_ms_map: dict[tuple[int, str], float]) -> None:
    print("\n=== Part 2: Q-Tile Chunked Dense SDPA (bf16, sinks=(24,)) ===")
    scale = 1.0 / math.sqrt(D)
    part2: dict[str, Any] = {}

    for s in SEQ_LENGTHS:
        mx.random.seed(200 + s)
        q = mx.random.normal((B, H, s, D), dtype=mx.bfloat16)
        k = mx.random.normal((B, H, s, D), dtype=mx.bfloat16)
        v = mx.random.normal((B, H, s, D), dtype=mx.bfloat16)
        sinks = (mx.random.normal((H,), dtype=mx.float32) * 1.5).astype(mx.bfloat16)
        mx.eval(q, k, v, sinks)

        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)
        mx.eval(ref)
        ref_norm = float(mx.sqrt(mx.sum(ref.astype(mx.float32) ** 2)).item()) + 1e-8

        s_res: dict[str, Any] = {"monolithic_ms": dense_ms_map[(s, "bfloat16")]}
        for q_tile in [1024, 2048, 4096]:
            for eval_flag, tag in [(False, f"q{q_tile}_lazy"), (True, f"q{q_tile}_eval")]:
                if eval_flag and q_tile != 2048:
                    # Only probe eval_per_tile overhead at q_tile=2048 to keep run concise
                    continue
                res = bench_fn(
                    lambda qt=q_tile, ef=eval_flag: qtile_dense_sdpa(
                        q, k, v, scale=scale, sinks=sinks, q_tile=qt, eval_per_tile=ef
                    ),
                    warmup=1,
                    runs=3,
                )
                out_chk = qtile_dense_sdpa(q, k, v, scale=scale, sinks=sinks, q_tile=q_tile, eval_per_tile=eval_flag)
                mx.eval(out_chk)
                diff = out_chk.astype(mx.float32) - ref.astype(mx.float32)
                rel_l2 = float(mx.sqrt(mx.sum(diff * diff)).item()) / ref_norm
                del out_chk, diff
                res["vs_monolithic_ratio"] = round(res["median_ms"] / dense_ms_map[(s, "bfloat16")], 3)
                res["rel_l2_vs_monolithic"] = round(rel_l2, 7)
                s_res[tag] = res
                print(
                    f"  S={s:5d} {tag:12s}: median={res['median_ms']:7.2f} ms "
                    f"({res['vs_monolithic_ratio']:.3f}x dense) | peak={res['peak_gib']:.3f} GiB | "
                    f"rel_l2={res['rel_l2_vs_monolithic']}"
                )
        del q, k, v, sinks, ref
        mx.clear_cache()
        part2[str(s)] = s_res

    report["part2_qtile_dense"] = part2


def run_part3_block_sparse(report: dict[str, Any], dense_ms_map: dict[tuple[int, str], float]) -> dict[str, Any]:
    print("\n=== Part 3: Pure-MLX Block-Sparse Selected-KV SDPA (bf16, sinks=(24,)) ===")
    scale = 1.0 / math.sqrt(D)
    part3: dict[str, Any] = {}
    s15k_best_ref: dict[str, Any] = {}

    for s in SEQ_LENGTHS:
        # Build peaked synthetic Q, K, V for accurate rel_l2 AND real timing
        q, k, v, sinks = make_peaked_qkv(s, b_tok=128, n_always=N_ALWAYS, dtype=mx.bfloat16, seed=300 + s)
        ref_dense = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)
        mx.eval(ref_dense)
        ref_norm = float(mx.sqrt(mx.sum(ref_dense.astype(mx.float32) ** 2)).item()) + 1e-8
        dense_ms = dense_ms_map[(s, "bfloat16")]

        s_res: dict[str, Any] = {
            "dense_bf16_ms": dense_ms,
            "dense_40L_s": round(NUM_LAYERS * dense_ms / 1000.0, 2),
            "configs": {},
        }

        # Sweep B_tok=128 with q_tile=2048 across all Top-K {10%, 20%, 30%, 50%}
        # Also test q_tile=1024 at Top-20% (and all Top-K at S=15,000), plus B_tok=64 at Top-20%
        configs_to_run: list[tuple[int, int, float]] = []
        for top_p in TOP_K_PCTS:
            configs_to_run.append((128, 2048, top_p))
        for top_p in TOP_K_PCTS:
            configs_to_run.append((128, 1024, top_p))
        configs_to_run.append((64, 2048, 0.20))
        configs_to_run.append((64, 1024, 0.20))

        for b_tok, q_tile, top_p in configs_to_run:
            # Adjust eval batch size so peak stays comfortably < 5 GiB
            eval_batch = 2 if s == 58112 else 4
            tag = f"btok{b_tok}_qt{q_tile}_top{int(round(top_p * 100))}"
            res = bench_fn(
                lambda bt=b_tok, qt=q_tile, tp=top_p, eb=eval_batch: block_sparse_selected_kv_sdpa(
                    q, k, v, scale=scale, sinks=sinks, b_tok=bt, q_tile=qt, top_p=tp, eval_batch_tiles=eb
                ),
                warmup=1,
                runs=3,
            )
            out_sp = block_sparse_selected_kv_sdpa(
                q, k, v, scale=scale, sinks=sinks, b_tok=b_tok, q_tile=q_tile, top_p=top_p, eval_batch_tiles=eval_batch
            )
            mx.eval(out_sp)
            diff = out_sp.astype(mx.float32) - ref_dense.astype(mx.float32)
            rel_l2 = float(mx.sqrt(mx.sum(diff * diff)).item()) / ref_norm
            del out_sp, diff
            mx.clear_cache()

            n_vid = s - N_ALWAYS
            n_blk = n_vid // b_tok
            k_sel = max(1, min(n_blk, int(round(top_p * n_blk))))
            n_eff_kv = N_ALWAYS + k_sel * b_tok + (n_vid % b_tok)
            speedup = dense_ms / res["median_ms"]
            proj_40l_s = NUM_LAYERS * res["median_ms"] / 1000.0

            entry = {
                "b_tok": b_tok,
                "q_tile": q_tile,
                "top_p": top_p,
                "n_always": N_ALWAYS,
                "n_blk_total": n_blk,
                "k_blk_selected": k_sel,
                "effective_kv_tokens": n_eff_kv,
                "effective_kv_pct": round(100.0 * n_eff_kv / s, 1),
                **res,
                "speedup_vs_dense": round(speedup, 2),
                "proj_40_layers_s": round(proj_40l_s, 2),
                "rel_l2_vs_dense_peaked": round(rel_l2, 5),
            }
            s_res["configs"][tag] = entry
            print(
                f"  S={s:5d} {tag:20s}: {res['median_ms']:6.2f} ms | "
                f"{speedup:4.2f}x | 40L={proj_40l_s:5.2f}s | kv={n_eff_kv:5d} ({entry['effective_kv_pct']:4.1f}%) | "
                f"peak={res['peak_gib']:.3f} GiB | rel_l2={entry['rel_l2_vs_dense_peaked']:.5f}"
            )

            if s == 15000 and tag in ("btok128_qt2048_top10", "btok128_qt2048_top20"):
                s15k_best_ref[tag] = entry

        del q, k, v, sinks, ref_dense
        mx.clear_cache()
        part3[str(s)] = s_res

    report["part3_block_sparse"] = part3
    return s15k_best_ref


def make_block_bool_mask(
    s: int,
    num_mask_heads: int,
    *,
    b_tok: int = 128,
    n_always: int = N_ALWAYS,
    top_p: float = 0.10,
) -> mx.array:
    """Create a 4D boolean block-sparse mask (1, num_mask_heads, S, S) matching N_always + top_p blocks."""
    n_q_blk = (s + b_tok - 1) // b_tok
    n_k_blk = (s + b_tok - 1) // b_tok
    n_alw_blk = (n_always + b_tok - 1) // b_tok
    n_vid_k_blk = max(1, n_k_blk - n_alw_blk)
    k_sel = max(1, int(round(top_p * n_vid_k_blk)))

    # Construct block-level boolean mask (1, num_mask_heads, n_q_blk, n_k_blk)
    # Use float scores + top-k threshold to pick exact density
    mx.random.seed(777)
    scores = mx.random.uniform(shape=(1, num_mask_heads, n_q_blk, n_vid_k_blk))
    # Threshold at (1 - top_p)
    vid_mask = scores >= (1.0 - (k_sel / n_vid_k_blk))
    alw_mask = mx.ones((1, num_mask_heads, n_q_blk, n_alw_blk), dtype=mx.bool_)
    blk_mask = mx.concatenate([alw_mask, vid_mask], axis=-1)

    # Expand blocks cleanly to token-level (1, num_mask_heads, S, S)
    # Repeat along q_blk and k_blk, then slice to (1, num_mask_heads, s, s)
    full_mask = mx.repeat(blk_mask, b_tok, axis=2)
    full_mask = mx.repeat(full_mask, b_tok, axis=3)[:, :, :s, :s]
    mx.eval(full_mask)
    return full_mask


def run_part4_mask_overhead(
    report: dict[str, Any],
    dense_ms_map: dict[tuple[int, str], float],
    s15k_sparse_ref: dict[str, Any],
) -> None:
    print("\n=== Part 4: Mask Overhead Check at S=15,000 (bf16, sinks=(24,)) ===")
    s = 15000
    scale = 1.0 / math.sqrt(D)
    dense_ms = dense_ms_map[(s, "bfloat16")]

    mx.random.seed(400)
    q = mx.random.normal((B, H, s, D), dtype=mx.bfloat16)
    k = mx.random.normal((B, H, s, D), dtype=mx.bfloat16)
    v = mx.random.normal((B, H, s, D), dtype=mx.bfloat16)
    sinks = (mx.random.normal((H,), dtype=mx.float32) * 1.5).astype(mx.bfloat16)
    mx.eval(q, k, v, sinks)

    part4: dict[str, Any] = {
        "dense_unmasked_ms": dense_ms,
        "gathered_sparse_ref": s15k_sparse_ref,
        "masked_sdpa_runs": {},
    }

    # Test 1: Broadcast 4D bool mask (1, 1, S, S) at ~10% and ~50% video density
    # Test 2: Full per-head 4D bool mask (1, 24, S, S) at ~10% video density (~5.03 GiB mask)
    mask_cases = [
        ("bool_4d_1x1xSxS_top10", 1, 0.10),
        ("bool_4d_1x1xSxS_top50", 1, 0.50),
        ("bool_4d_1x24xSxS_top10", H, 0.10),
    ]

    for name, m_heads, top_p in mask_cases:
        try:
            mask = make_block_bool_mask(s, m_heads, b_tok=128, n_always=N_ALWAYS, top_p=top_p)
            active_gib = mx.get_active_memory() / (1024**3)
            if active_gib > 8.5:
                raise MemoryError(f"Active memory {active_gib:.2f} GiB too close to 10 GiB limit")

            density = float(mx.mean(mask.astype(mx.float32)).item())
            res = bench_fn(
                lambda m=mask: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=m, sinks=sinks),
                warmup=1,
                runs=3,
            )
            res["mask_shape"] = list(mask.shape)
            res["mask_active_frac"] = round(density, 4)
            res["vs_dense_ratio"] = round(res["median_ms"] / dense_ms, 2)
            ref_top10 = s15k_sparse_ref.get("btok128_qt2048_top10", {}).get("median_ms")
            if ref_top10:
                res["vs_gathered_top10_ratio"] = round(res["median_ms"] / ref_top10, 2)
            part4["masked_sdpa_runs"][name] = res
            print(
                f"  {name:24s} shape={list(mask.shape)} active={density*100:4.1f}%: "
                f"{res['median_ms']:7.2f} ms ({res['vs_dense_ratio']:.2f}x dense) | peak={res['peak_gib']:.3f} GiB"
            )
            del mask
            mx.clear_cache()
        except Exception as e:
            part4["masked_sdpa_runs"][name] = {"error": str(e)}
            print(f"  {name:24s} FAILED: {e}")
            mx.clear_cache()

    del q, k, v, sinks
    mx.clear_cache()
    report["part4_mask_overhead"] = part4


def main() -> None:
    LAB_DIR.mkdir(parents=True, exist_ok=True)
    dev_info = mx.device_info()
    mlx_ver = getattr(mx, "__version__", None) or importlib.metadata.version("mlx")
    vm_before = read_vm_stats()

    print(
        f"MAGI-2 Attention Lab | MLX {mlx_ver} | {dev_info.get('device_name')} | "
        f"avail={vm_before['available_gib']} GiB | pressure={vm_before['vm_pressure']}"
    )

    report: dict[str, Any] = {
        "mlx_version": mlx_ver,
        "device_info": {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in dev_info.items()},
        "config": {
            "B": B,
            "H": H,
            "D": D,
            "N_always": N_ALWAYS,
            "num_layers": NUM_LAYERS,
            "seq_lengths": SEQ_LENGTHS,
            "top_k_pcts": TOP_K_PCTS,
        },
        "vm_before": vm_before,
    }

    dense_ms_map = run_part1_baseline(report)
    run_part2_qtile_dense(report, dense_ms_map)
    s15k_sparse_ref = run_part3_block_sparse(report, dense_ms_map)
    run_part4_mask_overhead(report, dense_ms_map, s15k_sparse_ref)

    vm_after = read_vm_stats()
    report["vm_after"] = vm_after

    out_path = LAB_DIR / "attn_lab_metrics.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nSaved metrics -> {out_path} | pressure_after={vm_after['vm_pressure']} | avail_after={vm_after['available_gib']} GiB")


if __name__ == "__main__":
    main()
