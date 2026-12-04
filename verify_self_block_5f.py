#!/usr/bin/env python3
"""5-frame real-weight proof and 10s 1-NFE benchmark for SelfBlockSparse attention on M5 Max MLX."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(os.environ.get("MAGI2_MLX_HOME", str(Path(__file__).resolve().parent)))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from magi2_accel_ext import SelfBlockSparseKVSelector
from magi2_mlx import (
    CFGConfig,
    FlowUniPCMultistepScheduler,
    LAYOUT_272P,
    LAYOUT_540P,
    Magi2Config,
    Magi2PreviewModel,
    RuntimeMemoryWatchdog,
    ShardedNVFP4Loader,
    TokenLayout,
    combine_cfg,
    precalculate_cfg,
)
from magi2_vae_mlx import (
    AudioVAE,
    TurboVAED,
    load_audio_vae_weights,
    load_turbo_vaed_weights,
)
from run_magi2_local_mvp import (
    AUDIO_CFG_PATH,
    AUDIO_WEIGHTS_PATH,
    GOLDEN_DIR,
    STEP0_272P_GOLDEN_PATH,
    TEXT_EMBEDS_PATH,
    TURBO_CFG_PATH,
    TURBO_WEIGHTS_PATH,
    _build_sparse_profile,
    _check_finite,
    _check_vm_pressure_ok,
    _hard_abort_watchdog,
    _install_sparse_profile,
    _load_st_mx,
    _make_watchdog_probe,
    _metrics,
    _mlx_wired_guard,
    _read_swap_used_mb,
    _resolve_dit_preview_dir,
)

DEFAULT_OUT_DIR = BASE_DIR / "outputs" / "self_block_proof"
STEP0_540P_GOLDEN_PATH = GOLDEN_DIR / "step0_golden_ref.safetensors"

PART_A_MODES: tuple[str, ...] = (
    "dense",
    "self_block_quality",
    "self_block_balanced",
    "self_block_fast",
)
MODE_TO_PRESET: dict[str, str] = {
    "dense": "dense",
    "self_block_quality": "quality",
    "self_block_balanced": "balanced",
    "self_block_fast": "fast",
}
GRID_LABELS: dict[str, str] = {
    "dense": "dense (100%)",
    "self_block_quality": "self_block_quality (w=6, r=0,1,1)",
    "self_block_balanced": "self_block_balanced (w=6, r=0,1,1)",
    "self_block_fast": "self_block_fast (w=6, r=0,1,1)",
}


def _rms(arr: mx.array | np.ndarray) -> float:
    if isinstance(arr, mx.array):
        return float(mx.sqrt(mx.mean(arr.astype(mx.float32) * arr.astype(mx.float32))).item())
    a = np.asarray(arr, dtype=np.float32)
    return float(np.sqrt(np.mean(a * a)))


def _latent_psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    mse = float(np.mean((af - bf) ** 2))
    if mse <= 1e-12:
        return 99.0
    drange = float(np.max(bf) - np.min(bf))
    if drange <= 1e-12:
        drange = 1.0
    return float(20.0 * np.log10(drange) - 10.0 * np.log10(mse))


def _psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def _build_mode_profile(
    mode: str,
    *,
    resolution: str,
    warmup_steps: int = 6,
    total_steps: int = 40,
    local_radius: tuple[int, int, int] = (0, 1, 1),
):
    preset = MODE_TO_PRESET[mode]
    if preset == "dense":
        return None
    return _build_sparse_profile(
        preset,
        resolution=resolution,
        sparse_mode="self_block",
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        local_radius=local_radius,
    )


def _profile_meta(mode: str, *, resolution: str = "272p") -> dict[str, Any]:
    profile = _build_mode_profile(mode, resolution=resolution)
    if profile is None:
        return {
            "sparse_mode": "dense",
            "mean_keep_frac": 1.0,
            "dense_layers_count": 40,
            "sparse_layers_count": 0,
            "warmup_steps": 0,
            "local_radius_thw": [0, 0, 0],
        }
    dense_set = set(profile.dense_layers)
    all_fracs = [profile.keep_frac_for_layer(i) for i in range(40)]
    sparse_fracs = [profile.keep_frac_for_layer(i) for i in range(40) if i not in dense_set]
    return {
        "sparse_mode": "self_block",
        "mean_keep_frac": round(float(np.mean(all_fracs)), 4),
        "mean_sparse_layer_keep_frac": round(float(np.mean(sparse_fracs)) if sparse_fracs else 1.0, 4),
        "dense_layers_count": len(dense_set),
        "sparse_layers_count": 40 - len(dense_set),
        "q_tile": int(profile.q_tile),
        "warmup_steps": int(profile.schedule.warmup_dense_steps if profile.schedule else 0),
        "local_radius_thw": list(profile.local_radius_thw),
    }


def _write_summary(summary_path: Path, summary: dict[str, Any]) -> None:
    tmp_path = summary_path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp_path.replace(summary_path)


def _clear_mlx_and_gc() -> None:
    mx.clear_cache()
    gc.collect()


def _run_part_a_mode(
    mode: str,
    *,
    model: Magi2PreviewModel,
    cfg: Magi2Config,
    lat_v0: mx.array,
    lat_a0: mx.array,
    text_rows_cond: mx.array,
    text_rows_uncond: mx.array,
    layout: TokenLayout,
    out_dir: Path,
    warmup_steps: int,
    local_radius: tuple[int, int, int],
    swap_start_mb: float,
    raw_pressure_max: list[int],
    warn_counter: list[int],
    dense_ref: tuple[np.ndarray, np.ndarray] | None,
    dense_time_s: float | None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run 5-frame (T_lat=2) 272p 40-step generation for one mode."""
    steps = 40
    shift = 7.0
    profile = _build_mode_profile(
        mode,
        resolution="272p",
        warmup_steps=warmup_steps,
        total_steps=steps,
        local_radius=local_radius,
    )
    _install_sparse_profile(model, profile)
    use_sparse = profile is not None

    lat_v = lat_v0
    lat_a = lat_a0
    v_sched = FlowUniPCMultistepScheduler(
        num_train_timesteps=cfg.num_train_timesteps,
        solver_order=2,
        lower_order_final=True,
    )
    a_sched = FlowUniPCMultistepScheduler(
        num_train_timesteps=cfg.num_train_timesteps,
        solver_order=2,
        lower_order_final=True,
    )
    v_sched.set_timesteps(steps, shift=shift)
    a_sched.set_timesteps(steps, shift=shift)

    cfg_conf = CFGConfig(video_txt_guidance_scale=5.0, audio_txt_guidance_scale=7.0, cfg_rescale=0.35)
    v_cfgs, a_cfgs = precalculate_cfg(v_sched.timesteps, layout.num_frames_lat, cfg_conf)

    _clear_mlx_and_gc()
    mx.reset_peak_memory()
    step_times_s: list[float] = []
    t0 = time.perf_counter()

    for s_idx in range(steps):
        ts0 = time.perf_counter()
        if isinstance(model.sparse_selector, SelfBlockSparseKVSelector):
            model.sparse_selector.set_step(s_idx, total_steps=steps)
        t_step = float(v_sched.timesteps[s_idx])

        pv_c, pa_c = model(
            lat_v,
            lat_a,
            None,
            t_step=t_step,
            layout=layout,
            use_sparse=use_sparse,
            precomputed_text_rows=text_rows_cond,
            eval_per_layer=True,
        )
        mx.eval(pv_c, pa_c)

        pv_u, pa_u = model(
            lat_v,
            lat_a,
            None,
            t_step=t_step,
            layout=layout,
            use_sparse=use_sparse,
            precomputed_text_rows=text_rows_uncond,
            eval_per_layer=True,
        )
        mx.eval(pv_u, pa_u)

        v_cfg_v = combine_cfg(pv_c, pv_u, v_cfgs[s_idx], cfg_rescale=0.35)
        v_cfg_a = combine_cfg(pa_c, pa_u, a_cfgs[s_idx], cfg_rescale=0.0)
        lat_v = v_sched.step(v_cfg_v, s_idx, lat_v)
        lat_a = a_sched.step(v_cfg_a, s_idx, lat_a)
        mx.eval(lat_v, lat_a)
        _check_finite(lat_v, f"partA_{mode}_s{s_idx}_lat_v")
        _check_finite(lat_a, f"partA_{mode}_s{s_idx}_lat_a")
        del pv_c, pa_c, pv_u, pa_u, v_cfg_v, v_cfg_a
        step_times_s.append(round(time.perf_counter() - ts0, 3))

    t_denoise = time.perf_counter() - t0
    _clear_mlx_and_gc()
    p_end, avail_end, swap_d_end = _check_vm_pressure_ok(
        f"partA-{mode}", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], p_end)

    lat_v_np = np.array(lat_v.astype(mx.float32), copy=False)
    lat_a_np = np.array(lat_a.astype(mx.float32), copy=False)
    lat_path = out_dir / f"{mode}_272p_t2_40steps_latents.npz"
    np.savez(str(lat_path), video_latent=lat_v_np, audio_latent=lat_a_np)

    ref_v, ref_a = dense_ref if dense_ref is not None else (lat_v_np, lat_a_np)
    base_time = dense_time_s if dense_time_s is not None else t_denoise
    speedup = round(base_time / max(t_denoise, 1e-6), 3)
    warmup_slice = step_times_s[:warmup_steps] if warmup_steps > 0 else []
    sparse_slice = step_times_s[warmup_steps:] if warmup_steps < steps else step_times_s

    rec = {
        "mode": mode,
        **_profile_meta(mode, resolution="272p"),
        "steps": steps,
        "denoise_total_s": round(t_denoise, 2),
        "mean_step_s": round(t_denoise / steps, 3),
        "warmup_mean_step_s": round(float(np.mean(warmup_slice)), 3) if warmup_slice else None,
        "sparse_mean_step_s": round(float(np.mean(sparse_slice)), 3) if sparse_slice else None,
        "step_times_s": step_times_s,
        "speedup_vs_dense": speedup,
        "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
        "avail_gib": round(avail_end, 2),
        "vm_pressure": int(p_end),
        "swap_delta_mb": round(swap_d_end, 2),
        "lat_v_rms": round(_rms(lat_v_np), 4),
        "lat_a_rms": round(_rms(lat_a_np), 4),
        "lat_v_psnr_db": round(_latent_psnr_db(lat_v_np, ref_v), 2),
        "lat_v_vs_dense": _metrics(lat_v_np, ref_v),
        "lat_a_vs_dense": _metrics(lat_a_np, ref_a),
        "out_latents": str(lat_path),
    }
    print(
        f"[PartA:{mode:20s}] denoise={t_denoise:6.2f}s ({t_denoise/steps:5.2f}s/step, {speedup:.3f}x) "
        f"| psnr={rec['lat_v_psnr_db']:5.2f}dB rel_l2={rec['lat_v_vs_dense']['rel_l2']:.4f} "
        f"cos={rec['lat_v_vs_dense']['cosine_sim']:.4f} | peak={rec['peak_mlx_gib']:.2f}G vm_p={p_end}",
        flush=True,
    )
    return rec, lat_v_np, lat_a_np


def _run_part_b_geom(
    geom_name: str,
    *,
    layout: TokenLayout,
    ref_path: Path,
    resolution: str,
    token_chunk: int | None,
    use_chunked_adapters: bool,
    model: Magi2PreviewModel,
    text_rows_cond: mx.array,
    warmup_steps: int,
    local_radius: tuple[int, int, int],
    swap_start_mb: float,
    raw_pressure_max: list[int],
    warn_counter: list[int],
    summary: dict[str, Any],
    summary_path: Path,
) -> dict[str, Any]:
    """Measure real 1-NFE timing comparison (`dense` vs `self_block_balanced`) at 10s geometry."""
    ref = _load_st_mx(ref_path, keys=["latent_init", "audio_latent_init"])
    lat_v = ref["latent_init"][:, :, : layout.num_frames_lat, :, :].astype(mx.float32)
    lat_a = ref["audio_latent_init"][:, : layout.num_audio_tokens, :].astype(mx.float32)

    results: dict[str, Any] = {}
    geom_entry: dict[str, Any] = {
        "geometry": geom_name,
        "resolution": resolution,
        "width": layout.width,
        "height": layout.height,
        "num_frames_lat": layout.num_frames_lat,
        "num_video_tokens": layout.num_video_tokens,
        "num_video_blocks": layout.num_video_blocks,
        "num_audio_tokens": layout.num_audio_tokens,
        "num_text_tokens": int(text_rows_cond.shape[0]),
        "num_total_tokens": layout.total_tokens(int(text_rows_cond.shape[0])),
        "token_chunk": token_chunk,
        "use_chunked_adapters": use_chunked_adapters,
        "modes": results,
    }
    summary["part_b_throughput_1nfe"][geom_name] = geom_entry

    pv_dense_np: np.ndarray | None = None
    pa_dense_np: np.ndarray | None = None
    dense_fwd_s: float | None = None

    for mode in ("dense", "self_block_balanced"):
        profile = _build_mode_profile(
            mode,
            resolution=resolution,
            warmup_steps=warmup_steps,
            total_steps=40,
            local_radius=local_radius,
        )
        _install_sparse_profile(model, profile)
        use_sparse = profile is not None
        if isinstance(model.sparse_selector, SelfBlockSparseKVSelector):
            # Advance past warmup so 1-NFE benchmarks active sparse execution
            model.sparse_selector.set_step(warmup_steps, total_steps=40)

        _clear_mlx_and_gc()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        pv, pa = model(
            lat_v,
            lat_a,
            None,
            t_step=999.0,
            layout=layout,
            use_sparse=use_sparse,
            token_chunk=token_chunk,
            precomputed_text_rows=text_rows_cond,
            use_chunked_adapters=use_chunked_adapters,
            eval_per_layer=True,
        )
        mx.eval(pv, pa)
        fwd_s = time.perf_counter() - t0
        _check_finite(pv, f"partB_{geom_name}_{mode}_pv")
        _check_finite(pa, f"partB_{geom_name}_{mode}_pa")

        pv_np = np.array(pv.astype(mx.float32), copy=False)
        pa_np = np.array(pa.astype(mx.float32), copy=False)
        del pv, pa
        _clear_mlx_and_gc()

        p_cur, avail_cur, swap_d_cur = _check_vm_pressure_ok(
            f"partB-{geom_name}-{mode}", swap_start_mb=swap_start_mb, warn_counter=warn_counter
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], p_cur)

        if pv_dense_np is None:
            pv_dense_np = pv_np
            pa_dense_np = pa_np
            dense_fwd_s = fwd_s

        speedup = round((dense_fwd_s or fwd_s) / max(fwd_s, 1e-6), 3)
        warm_step_s = round(2.0 * fwd_s, 2)
        rec = {
            "mode": mode,
            **_profile_meta(mode, resolution=resolution),
            "fwd_1nfe_s": round(fwd_s, 2),
            "warm_step_s": warm_step_s,
            "est_40step_min": round(warm_step_s * 40.0 / 60.0, 2),
            "speedup_vs_dense": speedup,
            "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
            "avail_gib": round(avail_cur, 2),
            "vm_pressure": int(p_cur),
            "swap_delta_mb": round(swap_d_cur, 2),
            "pred_vid_vs_dense": _metrics(pv_np, pv_dense_np),
            "pred_aud_vs_dense": _metrics(pa_np, pa_dense_np),
        }
        results[mode] = rec
        _write_summary(summary_path, summary)
        print(
            f"[PartB:{geom_name}:{mode:20s}] 1NFE={fwd_s:6.2f}s warm_step={warm_step_s:6.2f}s ({speedup:.3f}x) "
            f"| pred_v_rel={rec['pred_vid_vs_dense']['rel_l2']:.4f} | peak={rec['peak_mlx_gib']:.2f}G vm_p={p_cur}",
            flush=True,
        )

    return geom_entry


def cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "run_summary.json"

    cache_limit_gib = float(args.cache_limit_gib)
    wired_limit_gib = float(args.wired_limit_gib)
    mx.set_cache_limit(int(round(cache_limit_gib * (1024**3))))

    swap_start_mb = _read_swap_used_mb()
    warn_counter = [0]
    raw_pressure_max = [1]
    p0, avail0, _ = _check_vm_pressure_ok(
        "self-block-proof-start", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], p0)

    dit_dir = _resolve_dit_preview_dir()
    cfg = Magi2Config(moe_chunk_tokens=16384)
    wd_probe = _make_watchdog_probe(
        swap_start_mb=swap_start_mb,
        max_swap_delta_mb=4096.0,
        allow_warn_avail_gib=20.0,
        raw_pressure_max=raw_pressure_max,
        warn_counter=warn_counter,
    )

    warmup_steps = int(args.warmup_steps)
    local_radius = tuple(int(x) for x in args.local_radius.split(","))
    if len(local_radius) != 3:
        raise ValueError(f"Expected 3 ints for --local-radius, got {args.local_radius!r}")
    local_radius_thw = (local_radius[0], local_radius[1], local_radius[2])

    summary: dict[str, Any] = {
        "ok": False,
        "status": "loading",
        "kernel_turbo": {
            "cache_limit_gib": cache_limit_gib,
            "wired_limit_gib": wired_limit_gib,
            "router_bias_source": "ema",
            "video_cfg": 5.0,
            "audio_cfg": 7.0,
            "cfg_rescale": 0.35,
            "audio_cfg_rescale": 0.0,
        },
        "sparse_config": {
            "warmup_steps": warmup_steps,
            "local_radius_thw": list(local_radius_thw),
        },
        "avail_start_gib": round(avail0, 2),
        "part_a_272p_t2_40steps": {},
        "part_b_throughput_1nfe": {},
    }
    _write_summary(summary_path, summary)

    mx.reset_peak_memory()
    with _mlx_wired_guard(wired_limit_gib), RuntimeMemoryWatchdog(
        on_trip=_hard_abort_watchdog,
        label="self-block-proof",
        min_available_gib=16.0,
        interval_s=0.5,
        probe=wd_probe,
    ) as wd:
        t_load0 = time.perf_counter()
        model = Magi2PreviewModel.empty_for_load(cfg, sparse_profile=None, dtype=mx.bfloat16)
        loader = ShardedNVFP4Loader(
            dit_dir,
            config=cfg,
            router_bias_source="ema",
            preserve_high_outlier_precision=True,
        )
        load_stats = loader.load_into(model, clear_cache_per_layer=True)
        t_load = time.perf_counter() - t_load0
        p_loaded, avail_loaded, _ = _check_vm_pressure_ok(
            "self-block-proof-loaded", swap_start_mb=swap_start_mb, warn_counter=warn_counter
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], p_loaded)
        print(
            f"[proof] Loaded 40L NVFP4 (router_bias=ema) in {t_load:.1f}s "
            f"| active={mx.get_active_memory()/2**30:.2f} GiB | avail={avail_loaded:.2f} GiB",
            flush=True,
        )

        txt = _load_st_mx(TEXT_EMBEDS_PATH, keys=["text_embed_cond", "text_embed_uncond"])
        text_rows_cond = model.pre_adapter.embed_text_once(txt["text_embed_cond"].astype(mx.float32))
        text_rows_uncond = model.pre_adapter.embed_text_once(txt["text_embed_uncond"].astype(mx.float32))
        mx.eval(text_rows_cond, text_rows_uncond)
        model.pre_adapter.release_text_embedder()
        del txt
        _clear_mlx_and_gc()

        summary["status"] = "part_a"
        summary["load_s"] = round(t_load, 2)
        summary["load_stats"] = load_stats
        summary["avail_loaded_gib"] = round(avail_loaded, 2)
        _write_summary(summary_path, summary)

        # Part A: 5-frame (T_lat=2) 272p 40-step sweep across 4 modes
        ref272 = _load_st_mx(STEP0_272P_GOLDEN_PATH, keys=["latent_init", "audio_latent_init"])
        lat_v0 = ref272["latent_init"][:, :, :2, :, :].astype(mx.float32)
        lat_a0 = ref272["audio_latent_init"][:, :16, :].astype(mx.float32)
        layout_t2 = TokenLayout(
            name="272p_t2",
            width=448,
            height=256,
            num_frames_lat=2,
            lat_h=16,
            lat_w=28,
            num_audio_tokens=16,
            block_grid=(2, 4, 4),
        )

        dense_ref: tuple[np.ndarray, np.ndarray] | None = None
        dense_time_s: float | None = None
        for mode in PART_A_MODES:
            rec, lv_np, la_np = _run_part_a_mode(
                mode,
                model=model,
                cfg=cfg,
                lat_v0=lat_v0,
                lat_a0=lat_a0,
                text_rows_cond=text_rows_cond,
                text_rows_uncond=text_rows_uncond,
                layout=layout_t2,
                out_dir=out_dir,
                warmup_steps=warmup_steps,
                local_radius=local_radius_thw,
                swap_start_mb=swap_start_mb,
                raw_pressure_max=raw_pressure_max,
                warn_counter=warn_counter,
                dense_ref=dense_ref,
                dense_time_s=dense_time_s,
            )
            if dense_ref is None:
                dense_ref = (lv_np, la_np)
                dense_time_s = rec["denoise_total_s"]
            summary["part_a_272p_t2_40steps"][mode] = rec
            summary["vm_pressure_max"] = int(raw_pressure_max[0])
            summary["vm_warn_count"] = int(warn_counter[0])
            _write_summary(summary_path, summary)

        # Part B: Real 1-NFE timing comparison at 272p_10s and 540p_10s
        summary["status"] = "part_b"
        _write_summary(summary_path, summary)
        _run_part_b_geom(
            "272p_10s",
            layout=LAYOUT_272P,
            ref_path=STEP0_272P_GOLDEN_PATH,
            resolution="272p",
            token_chunk=None,
            use_chunked_adapters=False,
            model=model,
            text_rows_cond=text_rows_cond,
            warmup_steps=warmup_steps,
            local_radius=local_radius_thw,
            swap_start_mb=swap_start_mb,
            raw_pressure_max=raw_pressure_max,
            warn_counter=warn_counter,
            summary=summary,
            summary_path=summary_path,
        )
        _run_part_b_geom(
            "540p_10s",
            layout=LAYOUT_540P,
            ref_path=STEP0_540P_GOLDEN_PATH,
            resolution="540p",
            token_chunk=8192,
            use_chunked_adapters=True,
            model=model,
            text_rows_cond=text_rows_cond,
            warmup_steps=warmup_steps,
            local_radius=local_radius_thw,
            swap_start_mb=swap_start_mb,
            raw_pressure_max=raw_pressure_max,
            warn_counter=warn_counter,
            summary=summary,
            summary_path=summary_path,
        )

    vm_max = raw_pressure_max[0]
    summary["ok"] = vm_max < 4
    summary["status"] = "completed"
    summary["min_avail_seen_gib"] = round(wd.min_available_gib_seen or avail_loaded, 2)
    summary["vm_pressure_max"] = int(vm_max)
    summary["vm_warn_count"] = int(warn_counter[0])
    _write_summary(summary_path, summary)
    print(f"[proof] Saved run summary -> {summary_path} | ok={summary['ok']}", flush=True)
    return 0 if summary["ok"] else 2


def _make_2x2_grid(frames: dict[str, np.ndarray], out_path: Path, frame_title: str) -> None:
    """Arrange 4 modes in a crisp 2x2 grid with labeled dark header banners."""
    banner_h = 28
    sample = next(iter(frames.values()))
    h, w, _ = sample.shape
    cell_w, cell_h = w, h + banner_h
    canvas = Image.new("RGB", (cell_w * 2, cell_h * 2), color=(18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    positions = {
        "dense": (0, 0),
        "self_block_quality": (cell_w, 0),
        "self_block_balanced": (0, cell_h),
        "self_block_fast": (cell_w, cell_h),
    }
    for mode, (x0, y0) in positions.items():
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + banner_h - 1], fill=(15, 17, 24))
        label = f"{GRID_LABELS[mode]}  |  {frame_title}"
        draw.text((x0 + 10, y0 + 8), label, fill=(240, 244, 250))
        img = Image.fromarray(frames[mode])
        canvas.paste(img, (x0, y0 + banner_h))
    canvas.save(str(out_path))


def cmd_decode(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.reset_peak_memory()

    lat_by_mode: dict[str, dict[str, np.ndarray]] = {}
    for mode in PART_A_MODES:
        p = out_dir / f"{mode}_272p_t2_40steps_latents.npz"
        if not p.is_file():
            raise FileNotFoundError(f"Missing Part A latent file: {p}. Run `verify_self_block_5f.py run` first.")
        lat_by_mode[mode] = dict(np.load(str(p)))

    # 1. Decode video across all 4 modes with TurboVAED (isolated before AudioVAE)
    turbo = TurboVAED.from_config(TURBO_CFG_PATH)
    load_turbo_vaed_weights(turbo, TURBO_WEIGHTS_PATH, dtype=mx.bfloat16, strict=True)

    decoded_vid: dict[str, np.ndarray] = {}
    f000_frames: dict[str, np.ndarray] = {}
    f004_frames: dict[str, np.ndarray] = {}
    video_metrics: dict[str, Any] = {}

    for mode in PART_A_MODES:
        lat_v = lat_by_mode[mode]["video_latent"].astype(np.float32)
        t0 = time.perf_counter()
        vid_mx = turbo.decode(mx.array(lat_v, dtype=mx.bfloat16), channels_first=True)
        mx.eval(vid_mx)
        dec_s = time.perf_counter() - t0
        vid_f32 = np.array(vid_mx.astype(mx.float32), copy=False)
        vid_u8 = (np.clip(vid_f32[0].transpose(1, 2, 3, 0) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
        vid_u8 = np.ascontiguousarray(vid_u8)
        decoded_vid[mode] = vid_u8
        f000_frames[mode] = vid_u8[0]
        f004_frames[mode] = vid_u8[-1]
        Image.fromarray(vid_u8[0]).save(str(out_dir / f"{mode}_f000.png"))
        Image.fromarray(vid_u8[-1]).save(str(out_dir / f"{mode}_f004.png"))

        ref_u8 = decoded_vid["dense"]
        diff_all = np.abs(vid_u8.astype(np.float32) - ref_u8.astype(np.float32))
        per_frame_psnr = [round(_psnr_u8(vid_u8[i], ref_u8[i]), 2) for i in range(vid_u8.shape[0])]
        video_metrics[mode] = {
            "decode_s": round(dec_s, 3),
            "shape_thwc": list(vid_u8.shape),
            "video_uint8_std": round(float(np.std(vid_u8.astype(np.float32))), 3),
            "video_clip_pct": round(float(np.mean((vid_u8 == 0) | (vid_u8 == 255)) * 100.0), 3),
            "psnr_all_db": round(_psnr_u8(vid_u8, ref_u8), 2),
            "psnr_mean_5f_db": round(float(np.mean(per_frame_psnr)), 2),
            "psnr_per_frame_db": per_frame_psnr,
            "psnr_f000_db": per_frame_psnr[0],
            "psnr_f004_db": per_frame_psnr[-1],
            "mean_abs_all_255": round(float(np.mean(diff_all)), 3),
            "max_abs_all_255": round(float(np.max(diff_all)), 1),
        }

    grid0_path = out_dir / "compare_f000_grid.png"
    grid4_path = out_dir / "compare_f004_grid.png"
    _make_2x2_grid(f000_frames, grid0_path, "f000")
    _make_2x2_grid(f004_frames, grid4_path, "f004")

    del turbo, vid_mx, vid_f32
    _clear_mlx_and_gc()

    # 2. Decode audio across all 4 modes with AudioVAE
    aud = AudioVAE.from_model_config(AUDIO_CFG_PATH, include_encoder=False)
    load_audio_vae_weights(aud, AUDIO_WEIGHTS_PATH, dtype=mx.float32, strict=False)

    decoded_aud: dict[str, np.ndarray] = {}
    audio_metrics: dict[str, Any] = {}
    for mode in PART_A_MODES:
        lat_a = lat_by_mode[mode]["audio_latent"].astype(np.float32)
        lat_a_2d = lat_a[0] if (lat_a.ndim == 3 and lat_a.shape[0] == 1) else lat_a
        t0 = time.perf_counter()
        wav_44k = aud.decode_and_resample(mx.array(lat_a_2d, dtype=mx.float32), 441.0 / 512.0, backend="mlx")
        dec_s = time.perf_counter() - t0
        wav_np = np.asarray(wav_44k, dtype=np.float32)
        decoded_aud[mode] = wav_np
        raw_rms = _rms(wav_np)
        raw_db = float(20.0 * np.log10(max(raw_rms, 1e-12)))
        peak = float(np.max(np.abs(wav_np))) if wav_np.size else 0.0
        audio_metrics[mode] = {
            "audio_decode_s": round(dec_s, 3),
            "audio_raw_rms": round(raw_rms, 6),
            "audio_raw_rms_db": round(raw_db, 2),
            "audio_peak": round(peak, 6),
            "audio_wav_vs_dense": _metrics(wav_np, decoded_aud["dense"]),
        }

    out = {
        "ok": grid0_path.is_file() and grid4_path.is_file(),
        "grids": [str(grid0_path), str(grid4_path)],
        "modes": {
            m: {**video_metrics[m], **audio_metrics[m]}
            for m in PART_A_MODES
        },
        "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
    }
    summary_path = out_dir / "decode_summary.json"
    _write_summary(summary_path, out)
    for m in PART_A_MODES:
        rec = out["modes"][m]
        print(
            f"[decode:{m:20s}] psnr_mean={rec['psnr_mean_5f_db']:5.2f}dB (f0={rec['psnr_f000_db']:5.2f}, f4={rec['psnr_f004_db']:5.2f}) "
            f"| mean_abs={rec['mean_abs_all_255']:5.2f}/255 clip={rec['video_clip_pct']:5.2f}% "
            f"| aud={rec['audio_raw_rms_db']:6.2f}dB wav_cos={rec['audio_wav_vs_dense']['cosine_sim']:.4f}",
            flush=True,
        )
    print(f"[decode] Saved grids & summary -> {summary_path}", flush=True)
    return 0 if out["ok"] else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="MAGI-2 SelfBlockSparse 5-frame proof & 10s 1-NFE benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run Part A (5f 40-step 4-mode sweep) & Part B (272p_10s/540p_10s 1-NFE)")
    p_run.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_run.add_argument("--cache-limit-gib", type=float, default=12.0)
    p_run.add_argument("--wired-limit-gib", type=float, default=92.0)
    p_run.add_argument("--warmup-steps", type=int, default=6)
    p_run.add_argument("--local-radius", default="0,1,1", help="Comma-separated t,h,w radius")

    p_dec = sub.add_parser("decode", help="Decode Part A .npz latents via TurboVAED + AudioVAE and render 2x2 grids")
    p_dec.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))

    args = ap.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "decode":
        return cmd_decode(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
