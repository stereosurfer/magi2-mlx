#!/usr/bin/env python3
"""Block-sparse attention ladder benchmark (`dense` / `quality` / `balanced` / `fast`) on M5 Max MLX."""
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
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np

BASE_DIR = Path(os.environ.get("MAGI2_MLX_HOME", str(Path(__file__).resolve().parent)))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from magi2_mlx import (
    CFGConfig,
    FlowUniPCMultistepScheduler,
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
    _load_st_mx,
    _make_watchdog_probe,
    _metrics,
    _read_swap_used_mb,
    _resolve_dit_preview_dir,
)

DEFAULT_OUT_DIR = BASE_DIR / "outputs" / "sparse_ladder"
STEP0_540P_GOLDEN_PATH = GOLDEN_DIR / "step0_golden_ref.safetensors"
PRESETS: tuple[str, ...] = ("dense", "quality", "balanced", "fast")
GRID_LABELS: dict[str, str] = {
    "dense": "dense (100%)",
    "quality": "quality (~39.4%)",
    "balanced": "balanced (~25.5%)",
    "fast": "fast (~17.3%)",
}


def _rms(arr: mx.array | np.ndarray) -> float:
    if isinstance(arr, mx.array):
        return float(mx.sqrt(mx.mean(arr.astype(mx.float32) * arr.astype(mx.float32))).item())
    a = np.asarray(arr, dtype=np.float32)
    return float(np.sqrt(np.mean(a * a)))


def _profile_meta(preset: str) -> dict[str, Any]:
    profile = _build_sparse_profile(preset)
    if profile is None:
        return {"mean_keep_frac": 1.0, "dense_layers_count": 40, "sparse_layers_count": 0}
    dense_set = set(profile.dense_layers)
    all_fracs = [profile.keep_frac_for_layer(i) for i in range(40)]
    sparse_fracs = [profile.keep_frac_for_layer(i) for i in range(40) if i not in dense_set]
    return {
        "mean_keep_frac": round(float(np.mean(all_fracs)), 4),
        "mean_sparse_layer_keep_frac": round(float(np.mean(sparse_fracs)) if sparse_fracs else 1.0, 4),
        "dense_layers_count": len(dense_set),
        "sparse_layers_count": 40 - len(dense_set),
    }


def _run_part_a_preset(
    preset: str,
    *,
    model: Magi2PreviewModel,
    cfg: Magi2Config,
    lat_v0: mx.array,
    lat_a0: mx.array,
    txt_cond: mx.array,
    txt_uncond: mx.array,
    layout: TokenLayout,
    out_dir: Path,
    swap_start_mb: float,
    raw_pressure_max: list[int],
    warn_counter: list[int],
    dense_ref: tuple[np.ndarray, np.ndarray] | None,
    dense_time_s: float | None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Run 5-frame (T_lat=2) 272p 40-step clean generation for one sparse preset."""
    profile = _build_sparse_profile(preset)
    model.set_sparse_profile(profile)
    use_sparse = profile is not None

    lat_v = lat_v0
    lat_a = lat_a0
    steps = 40
    shift = 7.0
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

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    for s_idx in range(steps):
        t_step = float(v_sched.timesteps[s_idx])
        pv_c, pa_c = model(
            lat_v,
            lat_a,
            txt_cond,
            t_step=t_step,
            layout=layout,
            use_sparse=use_sparse,
            eval_per_layer=True,
        )
        mx.eval(pv_c, pa_c)
        mx.clear_cache()

        pv_u, pa_u = model(
            lat_v,
            lat_a,
            txt_uncond,
            t_step=t_step,
            layout=layout,
            use_sparse=use_sparse,
            eval_per_layer=True,
        )
        mx.eval(pv_u, pa_u)
        mx.clear_cache()

        v_cfg_v = combine_cfg(pv_c, pv_u, v_cfgs[s_idx], cfg_rescale=0.35)
        v_cfg_a = combine_cfg(pa_c, pa_u, a_cfgs[s_idx], cfg_rescale=0.0)
        lat_v = v_sched.step(v_cfg_v, s_idx, lat_v)
        lat_a = a_sched.step(v_cfg_a, s_idx, lat_a)
        mx.eval(lat_v, lat_a)
        _check_finite(lat_v, f"partA_{preset}_s{s_idx}_lat_v")
        _check_finite(lat_a, f"partA_{preset}_s{s_idx}_lat_a")
        del pv_c, pa_c, pv_u, pa_u, v_cfg_v, v_cfg_a
        mx.clear_cache()

    t_denoise = time.perf_counter() - t0
    p_end, avail_end, swap_d_end = _check_vm_pressure_ok(
        f"partA-{preset}", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], p_end)

    lat_v_np = np.array(lat_v.astype(mx.float32), copy=False)
    lat_a_np = np.array(lat_a.astype(mx.float32), copy=False)
    lat_path = out_dir / f"{preset}_272p_t2_40steps_latents.safetensors"
    save_safetensors_np({"video_latent": lat_v_np, "audio_latent": lat_a_np}, str(lat_path))

    ref_v, ref_a = dense_ref if dense_ref is not None else (lat_v_np, lat_a_np)
    base_time = dense_time_s if dense_time_s is not None else t_denoise
    speedup = round(base_time / max(t_denoise, 1e-6), 3)

    rec = {
        "preset": preset,
        **_profile_meta(preset),
        "steps": steps,
        "denoise_total_s": round(t_denoise, 2),
        "mean_step_s": round(t_denoise / steps, 2),
        "speedup_vs_dense": speedup,
        "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
        "avail_gib": round(avail_end, 2),
        "vm_pressure": int(p_end),
        "swap_delta_mb": round(swap_d_end, 2),
        "lat_v_rms": round(_rms(lat_v_np), 4),
        "lat_a_rms": round(_rms(lat_a_np), 4),
        "lat_v_vs_dense": _metrics(lat_v_np, ref_v),
        "lat_a_vs_dense": _metrics(lat_a_np, ref_a),
        "out_latents": str(lat_path),
    }
    print(
        f"[PartA:{preset:8s}] denoise={t_denoise:6.2f}s ({t_denoise/steps:5.2f}s/step, {speedup:.3f}x) "
        f"| lv_rel={rec['lat_v_vs_dense']['rel_l2']:.4f} cos={rec['lat_v_vs_dense']['cosine_sim']:.4f} "
        f"| peak={rec['peak_mlx_gib']:.2f}G avail={avail_end:.1f}G",
        flush=True,
    )
    return rec, lat_v_np, lat_a_np


def _run_part_b_geom(
    geom_name: str,
    *,
    width: int,
    height: int,
    lat_h: int,
    lat_w: int,
    ref_path: Path,
    model: Magi2PreviewModel,
    txt_cond: mx.array,
    swap_start_mb: float,
    raw_pressure_max: list[int],
    warn_counter: list[int],
) -> dict[str, Any]:
    """Measure 1-NFE cond forward wall time and Step-0 prediction fidelity at 5.0s geometries."""
    num_frames_lat = 16
    num_audio_tokens = 125
    layout = TokenLayout(
        name=geom_name,
        width=width,
        height=height,
        num_frames_lat=num_frames_lat,
        lat_h=lat_h,
        lat_w=lat_w,
        num_audio_tokens=num_audio_tokens,
        block_grid=(2, 4, 4),
    )
    ref = _load_st_mx(ref_path, keys=["latent_init", "audio_latent_init"])
    lat_v = ref["latent_init"][:, :, :num_frames_lat, :, :].astype(mx.float32)
    lat_a = ref["audio_latent_init"][:, :num_audio_tokens, :].astype(mx.float32)

    bt, bh, bw = layout.block_grid
    n_vid_blocks = (num_frames_lat // bt) * (lat_h // bh) * (lat_w // bw)

    results: dict[str, Any] = {}
    pv_dense_np: np.ndarray | None = None
    pa_dense_np: np.ndarray | None = None
    dense_fwd_s: float | None = None

    for preset in PRESETS:
        profile = _build_sparse_profile(preset)
        model.set_sparse_profile(profile)
        use_sparse = profile is not None

        mx.clear_cache()
        mx.reset_peak_memory()
        t0 = time.perf_counter()
        pv, pa = model(
            lat_v,
            lat_a,
            txt_cond,
            t_step=999.0,
            layout=layout,
            use_sparse=use_sparse,
            eval_per_layer=True,
        )
        mx.eval(pv, pa)
        fwd_s = time.perf_counter() - t0
        _check_finite(pv, f"partB_{geom_name}_{preset}_pv")
        _check_finite(pa, f"partB_{geom_name}_{preset}_pa")

        pv_np = np.array(pv.astype(mx.float32), copy=False)
        pa_np = np.array(pa.astype(mx.float32), copy=False)
        del pv, pa
        mx.clear_cache()

        p_cur, avail_cur, swap_d_cur = _check_vm_pressure_ok(
            f"partB-{geom_name}-{preset}", swap_start_mb=swap_start_mb, warn_counter=warn_counter
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], p_cur)

        if pv_dense_np is None:
            pv_dense_np = pv_np
            pa_dense_np = pa_np
            dense_fwd_s = fwd_s

        speedup = round((dense_fwd_s or fwd_s) / max(fwd_s, 1e-6), 3)
        rec = {
            "preset": preset,
            **_profile_meta(preset),
            "fwd_1nfe_s": round(fwd_s, 2),
            "est_40step_min": round(fwd_s * 80.0 / 60.0, 2),
            "speedup_vs_dense": speedup,
            "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
            "avail_gib": round(avail_cur, 2),
            "vm_pressure": int(p_cur),
            "swap_delta_mb": round(swap_d_cur, 2),
            "pred_vid_vs_dense": _metrics(pv_np, pv_dense_np),
            "pred_aud_vs_dense": _metrics(pa_np, pa_dense_np),
        }
        results[preset] = rec
        print(
            f"[PartB:{geom_name}:{preset:8s}] 1NFE={fwd_s:6.2f}s ({speedup:.3f}x) "
            f"est40={rec['est_40step_min']:5.1f}m | pred_v_rel={rec['pred_vid_vs_dense']['rel_l2']:.4f} "
            f"| peak={rec['peak_mlx_gib']:.2f}G avail={avail_cur:.1f}G",
            flush=True,
        )

    return {
        "geometry": geom_name,
        "width": width,
        "height": height,
        "num_frames_lat": num_frames_lat,
        "num_video_tokens": layout.num_video_tokens,
        "num_video_blocks": n_vid_blocks,
        "num_audio_tokens": num_audio_tokens,
        "presets": results,
    }


def cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 1024**3)
    swap_start_mb = _read_swap_used_mb()
    warn_counter = [0]
    raw_pressure_max = [1]

    p0, avail0, _ = _check_vm_pressure_ok(
        "ladder-start", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], p0)

    dit_dir = _resolve_dit_preview_dir()
    cfg = Magi2Config()
    wd_probe = _make_watchdog_probe(
        swap_start_mb=swap_start_mb,
        max_swap_delta_mb=4096.0,
        allow_warn_avail_gib=20.0,
        raw_pressure_max=raw_pressure_max,
        warn_counter=warn_counter,
    )

    mx.reset_peak_memory()
    with RuntimeMemoryWatchdog(
        on_trip=_hard_abort_watchdog,
        label="sparse-ladder",
        min_available_gib=16.0,
        interval_s=0.5,
        probe=wd_probe,
    ) as wd:
        t_load0 = time.perf_counter()
        model = Magi2PreviewModel.empty_for_load(cfg, sparse_profile=None, dtype=mx.bfloat16)
        loader = ShardedNVFP4Loader(
            dit_dir,
            config=cfg,
            router_bias_source="main",
            preserve_high_outlier_precision=True,
        )
        load_stats = loader.load_into(model, clear_cache_per_layer=True)
        t_load = time.perf_counter() - t_load0
        p_loaded, avail_loaded, _ = _check_vm_pressure_ok(
            "ladder-loaded", swap_start_mb=swap_start_mb, warn_counter=warn_counter
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], p_loaded)
        print(
            f"[ladder] Loaded 40L NVFP4 in {t_load:.1f}s | active={mx.get_active_memory()/2**30:.2f} GiB "
            f"| avail={avail_loaded:.2f} GiB",
            flush=True,
        )

        txt = _load_st_mx(TEXT_EMBEDS_PATH, keys=["text_embed_cond", "text_embed_uncond"])
        txt_cond = txt["text_embed_cond"].astype(mx.float32)
        txt_uncond = txt["text_embed_uncond"].astype(mx.float32)

        # Part A: 5-frame (T_lat=2) 272p 40-step visual/audio fidelity ladder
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

        part_a: dict[str, Any] = {}
        dense_ref: tuple[np.ndarray, np.ndarray] | None = None
        dense_time_s: float | None = None
        for preset in PRESETS:
            rec, lv_np, la_np = _run_part_a_preset(
                preset,
                model=model,
                cfg=cfg,
                lat_v0=lat_v0,
                lat_a0=lat_a0,
                txt_cond=txt_cond,
                txt_uncond=txt_uncond,
                layout=layout_t2,
                out_dir=out_dir,
                swap_start_mb=swap_start_mb,
                raw_pressure_max=raw_pressure_max,
                warn_counter=warn_counter,
                dense_ref=dense_ref,
                dense_time_s=dense_time_s,
            )
            if dense_ref is None:
                dense_ref = (lv_np, la_np)
                dense_time_s = rec["denoise_total_s"]
            part_a[preset] = rec

        # Part B: Real 5.0s 1-NFE throughput ladder at 272p_5s & 540p_5s
        part_b = {
            "272p_5s": _run_part_b_geom(
                "272p_5s",
                width=448,
                height=256,
                lat_h=16,
                lat_w=28,
                ref_path=STEP0_272P_GOLDEN_PATH,
                model=model,
                txt_cond=txt_cond,
                swap_start_mb=swap_start_mb,
                raw_pressure_max=raw_pressure_max,
                warn_counter=warn_counter,
            ),
            "540p_5s": _run_part_b_geom(
                "540p_5s",
                width=896,
                height=512,
                lat_h=32,
                lat_w=56,
                ref_path=STEP0_540P_GOLDEN_PATH,
                model=model,
                txt_cond=txt_cond,
                swap_start_mb=swap_start_mb,
                raw_pressure_max=raw_pressure_max,
                warn_counter=warn_counter,
            ),
        }

    vm_max = raw_pressure_max[0]
    summary = {
        "ok": vm_max < 4,
        "load_s": round(t_load, 2),
        "load_stats": load_stats,
        "avail_start_gib": round(avail0, 2),
        "avail_loaded_gib": round(avail_loaded, 2),
        "min_avail_seen_gib": round(wd.min_available_gib_seen or avail_loaded, 2),
        "vm_pressure_max": int(vm_max),
        "vm_warn_count": int(warn_counter[0]),
        "part_a_272p_t2_40steps": part_a,
        "part_b_throughput_1nfe": part_b,
    }
    summary_path = out_dir / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ladder] Saved run summary -> {summary_path}", flush=True)
    return 0 if summary["ok"] else 2


def _make_2x2_grid(frames: dict[str, np.ndarray], out_path: Path, frame_title: str) -> None:
    """Arrange 4 presets in a crisp 2x2 grid with black label banners."""
    banner_h = 26
    sample = next(iter(frames.values()))
    h, w, _ = sample.shape
    cell_w, cell_h = w, h + banner_h
    canvas = Image.new("RGB", (cell_w * 2, cell_h * 2), color=(18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    positions = {
        "dense": (0, 0),
        "quality": (cell_w, 0),
        "balanced": (0, cell_h),
        "fast": (cell_w, cell_h),
    }
    for preset, (x0, y0) in positions.items():
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + banner_h - 1], fill=(15, 17, 24))
        label = f"{GRID_LABELS[preset]}  |  {frame_title}"
        draw.text((x0 + 10, y0 + 7), label, fill=(240, 244, 250))
        img = Image.fromarray(frames[preset])
        canvas.paste(img, (x0, y0 + banner_h))
    canvas.save(str(out_path))


def _psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def cmd_decode(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.reset_peak_memory()

    lat_by_preset: dict[str, dict[str, np.ndarray]] = {}
    for preset in PRESETS:
        p = out_dir / f"{preset}_272p_t2_40steps_latents.safetensors"
        lat_by_preset[preset] = load_safetensors_np(str(p))

    # 1. Decode video across all 4 presets with TurboVAED (isolated before AudioVAE)
    turbo = TurboVAED.from_config(TURBO_CFG_PATH)
    load_turbo_vaed_weights(turbo, TURBO_WEIGHTS_PATH, dtype=mx.bfloat16, strict=True)

    decoded_vid: dict[str, np.ndarray] = {}
    f000_frames: dict[str, np.ndarray] = {}
    f004_frames: dict[str, np.ndarray] = {}
    video_metrics: dict[str, Any] = {}

    for preset in PRESETS:
        lat_v = lat_by_preset[preset]["video_latent"].astype(np.float32)
        t0 = time.perf_counter()
        vid_mx = turbo.decode(mx.array(lat_v, dtype=mx.bfloat16), channels_first=True)
        mx.eval(vid_mx)
        dec_s = time.perf_counter() - t0
        vid_f32 = np.array(vid_mx.astype(mx.float32), copy=False)
        vid_u8 = (np.clip(vid_f32[0].transpose(1, 2, 3, 0) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
        vid_u8 = np.ascontiguousarray(vid_u8)
        decoded_vid[preset] = vid_u8
        f000_frames[preset] = vid_u8[0]
        f004_frames[preset] = vid_u8[-1]
        Image.fromarray(vid_u8[0]).save(str(out_dir / f"{preset}_f000.png"))
        Image.fromarray(vid_u8[-1]).save(str(out_dir / f"{preset}_f004.png"))

        ref_u8 = decoded_vid["dense"]
        diff_all = np.abs(vid_u8.astype(np.float32) - ref_u8.astype(np.float32))
        video_metrics[preset] = {
            "decode_s": round(dec_s, 3),
            "shape_thwc": list(vid_u8.shape),
            "video_uint8_std": round(float(np.std(vid_u8.astype(np.float32))), 3),
            "video_clip_pct": round(float(np.mean((vid_u8 == 0) | (vid_u8 == 255)) * 100.0), 3),
            "psnr_all_db": round(_psnr_u8(vid_u8, ref_u8), 2),
            "psnr_f000_db": round(_psnr_u8(vid_u8[0], ref_u8[0]), 2),
            "psnr_f004_db": round(_psnr_u8(vid_u8[-1], ref_u8[-1]), 2),
            "mean_abs_all_255": round(float(np.mean(diff_all)), 3),
            "max_abs_all_255": round(float(np.max(diff_all)), 1),
        }

    grid0_path = out_dir / "compare_f000_grid.png"
    grid4_path = out_dir / "compare_f004_grid.png"
    _make_2x2_grid(f000_frames, grid0_path, "f000")
    _make_2x2_grid(f004_frames, grid4_path, "f004")

    del turbo, vid_mx, vid_f32
    mx.clear_cache()
    gc.collect()

    # 2. Decode audio across all 4 presets with AudioVAE
    aud = AudioVAE.from_model_config(AUDIO_CFG_PATH, include_encoder=False)
    load_audio_vae_weights(aud, AUDIO_WEIGHTS_PATH, dtype=mx.float32, strict=False)

    decoded_aud: dict[str, np.ndarray] = {}
    audio_metrics: dict[str, Any] = {}
    for preset in PRESETS:
        lat_a = lat_by_preset[preset]["audio_latent"].astype(np.float32)
        lat_a_2d = lat_a[0] if (lat_a.ndim == 3 and lat_a.shape[0] == 1) else lat_a
        t0 = time.perf_counter()
        wav_44k = aud.decode_and_resample(mx.array(lat_a_2d, dtype=mx.float32), 441.0 / 512.0, backend="mlx")
        dec_s = time.perf_counter() - t0
        wav_np = np.asarray(wav_44k, dtype=np.float32)
        decoded_aud[preset] = wav_np
        raw_rms = _rms(wav_np)
        raw_db = float(20.0 * np.log10(max(raw_rms, 1e-12)))
        peak = float(np.max(np.abs(wav_np))) if wav_np.size else 0.0
        audio_metrics[preset] = {
            "decode_s": round(dec_s, 3),
            "audio_raw_rms": round(raw_rms, 6),
            "audio_raw_rms_db": round(raw_db, 2),
            "audio_peak": round(peak, 6),
            "audio_wav_vs_dense": _metrics(wav_np, decoded_aud["dense"]),
        }

    out = {
        "ok": grid0_path.is_file() and grid4_path.is_file(),
        "grids": [str(grid0_path), str(grid4_path)],
        "presets": {
            p: {**video_metrics[p], **audio_metrics[p]}
            for p in PRESETS
        },
        "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
    }
    summary_path = out_dir / "decode_summary.json"
    summary_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for p in PRESETS:
        m = out["presets"][p]
        print(
            f"[decode:{p:8s}] psnr_all={m['psnr_all_db']:5.2f}dB (f0={m['psnr_f000_db']:5.2f}, f4={m['psnr_f004_db']:5.2f}) "
            f"| mean_abs={m['mean_abs_all_255']:5.2f}/255 clip={m['video_clip_pct']:5.2f}% "
            f"| aud={m['audio_raw_rms_db']:6.2f}dB wav_cos={m['audio_wav_vs_dense']['cosine_sim']:.4f}",
            flush=True,
        )
    print(f"[decode] Saved grids & summary -> {summary_path}", flush=True)
    return 0 if out["ok"] else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="MAGI-2 Block-Sparse Attention Ladder Benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "decode"):
        p = sub.add_parser(name)
        p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = ap.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "decode":
        return cmd_decode(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
