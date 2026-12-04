#!/usr/bin/env python3
"""Zero-training acceleration benchmark (`SelfBlockSparse` + `TaylorSeer` + `CFG-Cache` + `AudioRMSDriftGuard`).

Subcommands:
  - `run`: Loads 40-layer NVFP4 preview DiT once (`128 GB` unified RAM) and sweeps
    requested `--modes` under Kernel-Turbo (`router_bias_source="ema"`, `cfg_rescale=0.35`,
    `audio_cfg_rescale=0.0`, sequential cond/uncond), saving `{tag}_latents.npz` and
    incrementally updating `run_summary.json`.
  - `decode`: Separate OS process decoding saved `.npz` latents with `TurboVAED` and
    `AudioVAE.decode_and_resample(..., backend="mlx")`, muxing playable `.mp4` with
    44.1 kHz stereo audio via `ffmpeg`, computing pixel PSNR & `|audio_rms_rel_diff_pct|`,
    and rendering `compare_f000.png`, `compare_fmid.png`, `compare_flast.png`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import wave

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
    Magi2Config,
    Magi2PreviewModel,
    MemoryGuardError,
    RuntimeMemoryWatchdog,
    ShardedNVFP4Loader,
    TokenLayout,
    precalculate_cfg,
)
from magi2_vae_mlx import (
    AudioVAE,
    TurboVAED,
    adaptive_volume_scaling,
    load_audio_vae_weights,
    load_turbo_vaed_weights,
)
from run_magi2_local_mvp import (
    ACCEL_PRESET_CHOICES,
    AUDIO_CFG_PATH,
    AUDIO_WEIGHTS_PATH,
    FFMPEG_BIN,
    GOLDEN_DIR,
    STEP0_272P_GOLDEN_PATH,
    STEP0_540P_GOLDEN_PATH,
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
    build_accel_controller,
    resolve_accel_config,
)

DEFAULT_OUT_DIR = BASE_DIR / "outputs" / "zero_train_accel"
SPARSE_PRESET_CHOICES: tuple[str, ...] = ("dense", "quality", "balanced", "fast")


def parse_mode_spec(mode: str) -> tuple[str, str]:
    """Parse a mode tag like `dense_off` or `sb_balanced_accel_balanced` -> `(sparse_preset, accel_preset)`."""
    key = mode.strip().lower()
    if key.startswith("dense_"):
        accel_preset = key[len("dense_") :]
        if accel_preset not in ACCEL_PRESET_CHOICES:
            raise ValueError(
                f"Invalid accel preset {accel_preset!r} in mode {mode!r}; expected one of {ACCEL_PRESET_CHOICES}"
            )
        return "dense", accel_preset

    if key.startswith("sb_") and "_accel_" in key:
        body = key[len("sb_") :]
        sparse_preset, accel_preset = body.split("_accel_", 1)
        if sparse_preset not in ("quality", "balanced", "fast"):
            raise ValueError(
                f"Invalid sparse preset {sparse_preset!r} in mode {mode!r}; expected quality|balanced|fast"
            )
        if accel_preset not in ACCEL_PRESET_CHOICES:
            raise ValueError(
                f"Invalid accel preset {accel_preset!r} in mode {mode!r}; expected one of {ACCEL_PRESET_CHOICES}"
            )
        return sparse_preset, accel_preset

    raise ValueError(
        f"Unrecognized mode {mode!r}. Use `dense_<off|quality|balanced|fast>` or "
        "`sb_<quality|balanced|fast>_accel_<off|quality|balanced|fast>`."
    )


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


def _write_summary(summary_path: Path, summary: dict[str, Any]) -> None:
    tmp_path = summary_path.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp_path.replace(summary_path)


def _clear_mlx_and_gc() -> None:
    mx.clear_cache()
    gc.collect()


def _build_layout(cfg: Magi2Config, resolution: str, duration_s: float) -> TokenLayout:
    base_layout = cfg.layouts[resolution]
    vid_lat_t = (round(duration_s * 25.0) - 1) // 8 + 1
    aud_lat_len = round(duration_s * 25.0)
    return TokenLayout(
        name=f"{resolution}_{duration_s:g}s",
        width=base_layout.width,
        height=base_layout.height,
        num_frames_lat=vid_lat_t,
        lat_h=base_layout.lat_h,
        lat_w=base_layout.lat_w,
        num_audio_tokens=aud_lat_len,
        block_grid=base_layout.block_grid,
    )


def _run_mode(
    mode: str,
    *,
    model: Magi2PreviewModel,
    cfg: Magi2Config,
    resolution: str,
    duration_s: float,
    steps: int,
    lat_v0: mx.array,
    lat_a0: mx.array,
    text_rows_cond: mx.array,
    text_rows_uncond: mx.array,
    layout: TokenLayout,
    token_chunk: int | None,
    use_chunked_adapters: bool,
    out_dir: Path,
    checkpoint_every: int,
    swap_start_mb: float,
    raw_pressure_max: list[int],
    warn_counter: list[int],
    trip_msg: list[str],
    baseline_ref: tuple[np.ndarray, np.ndarray] | None,
    baseline_time_s: float | None,
    summary: dict[str, Any],
    summary_path: Path,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    sparse_preset, accel_preset = parse_mode_spec(mode)
    tag = f"{mode}_{resolution}_{duration_s:g}s_{steps}steps"

    profile = _build_sparse_profile(
        sparse_preset,
        resolution=resolution,
        sparse_mode="self_block",
        warmup_steps=6,
        total_steps=steps,
        local_radius=(0, 1, 1),
    )
    _install_sparse_profile(model, profile)
    use_sparse = profile is not None

    accel_cfg = resolve_accel_config(accel_preset, steps=steps)
    ctrl = build_accel_controller(accel_preset, steps=steps)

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
    shift = 7.0
    v_sched.set_timesteps(steps, shift=shift)
    a_sched.set_timesteps(steps, shift=shift)

    cfg_conf = CFGConfig(video_txt_guidance_scale=5.0, audio_txt_guidance_scale=7.0, cfg_rescale=0.35)
    v_cfgs, a_cfgs = precalculate_cfg(v_sched.timesteps, layout.num_frames_lat, cfg_conf)

    lat_v = lat_v0
    lat_a = lat_a0
    _clear_mlx_and_gc()
    mx.reset_peak_memory()

    nfe_total = 0
    taylor_skipped_steps = 0
    cfg_cache_steps = 0
    aud_guard_clamped_count = 0
    aud_guard_force_refresh_count = 0
    step_logs: list[dict[str, Any]] = []
    ckpt_path = out_dir / f"{tag}_ckpt_latents.npz"
    t0 = time.perf_counter()

    for s_idx in range(steps):
        if trip_msg:
            raise MemoryGuardError(trip_msg[0])
        ts0 = time.perf_counter()
        if isinstance(model.sparse_selector, SelfBlockSparseKVSelector):
            model.sparse_selector.set_step(s_idx, total_steps=steps)

        t_step = float(v_sched.timesteps[s_idx])
        sigma_cur = float(v_sched.sigmas[s_idx])
        plan = ctrl.plan_step(s_idx)

        pv_c = pa_c = pv_u = pa_u = None
        if plan.run_cond:
            pv_c, pa_c = model(
                lat_v,
                lat_a,
                None,
                t_step=t_step,
                layout=layout,
                use_sparse=use_sparse,
                token_chunk=token_chunk,
                precomputed_text_rows=text_rows_cond,
                use_chunked_adapters=use_chunked_adapters,
                eval_per_layer=True,
            )
            mx.eval(pv_c, pa_c)

        if plan.run_uncond:
            pv_u, pa_u = model(
                lat_v,
                lat_a,
                None,
                t_step=t_step,
                layout=layout,
                use_sparse=use_sparse,
                token_chunk=token_chunk,
                precomputed_text_rows=text_rows_uncond,
                use_chunked_adapters=use_chunked_adapters,
                eval_per_layer=True,
            )
            mx.eval(pv_u, pa_u)

        nfe_total += int(plan.run_cond) + int(plan.run_uncond)
        if plan.mode == "taylor_forecast":
            taylor_skipped_steps += 1
        elif plan.mode == "cfg_cache":
            cfg_cache_steps += 1

        v_cfg_v, v_cfg_a, aud_rep = ctrl.resolve_velocities(
            plan,
            t_coord=(float(s_idx) if accel_cfg["use_step_coord"] else sigma_cur),
            pred_video_cond=pv_c,
            pred_video_uncond=pv_u,
            pred_audio_cond=pa_c,
            pred_audio_uncond=pa_u,
            video_cfg_scale=v_cfgs[s_idx],
            audio_cfg_scale=a_cfgs[s_idx],
            cfg_rescale=0.35,
            audio_cfg_rescale=0.0,
        )
        if aud_rep.clamped:
            aud_guard_clamped_count += 1
        if aud_rep.force_refresh:
            aud_guard_force_refresh_count += 1

        lat_v = v_sched.step(v_cfg_v, s_idx, lat_v)
        lat_a = a_sched.step(v_cfg_a, s_idx, lat_a)
        mx.eval(lat_v, lat_a)
        _check_finite(lat_v, f"{tag}_s{s_idx}_lat_v")
        _check_finite(lat_a, f"{tag}_s{s_idx}_lat_a")
        del pv_c, pa_c, pv_u, pa_u, v_cfg_v, v_cfg_a

        dt_s = time.perf_counter() - ts0
        p_cur, avail_cur, swap_d_cur = _check_vm_pressure_ok(
            f"{tag}-s{s_idx}", swap_start_mb=swap_start_mb, warn_counter=warn_counter
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], p_cur)
        step_logs.append(
            {
                "step": s_idx,
                "t": round(t_step, 2),
                "mode": plan.mode,
                "dt_s": round(dt_s, 3),
                "aud_guard_clamped": bool(aud_rep.clamped),
                "aud_guard_force_refresh": bool(aud_rep.force_refresh),
                "avail_gib": round(avail_cur, 2),
                "vm_pressure": p_cur,
                "swap_delta_mb": round(swap_d_cur, 1),
            }
        )
        print(
            f"[{tag} {s_idx+1:02d}/{steps}] mode={plan.mode:15s} dt={dt_s:5.2f}s "
            f"| nfe={nfe_total} avail={avail_cur:.1f}G",
            flush=True,
        )

        if checkpoint_every > 0 and ((s_idx + 1) % checkpoint_every == 0) and (s_idx + 1 < steps):
            tmp_npz = out_dir / f"{tag}_ckpt_latents.tmp.npz"
            np.savez(
                str(tmp_npz),
                video_latent=np.array(lat_v.astype(mx.float32), copy=False),
                audio_latent=np.array(lat_a.astype(mx.float32), copy=False),
                step_completed=np.array([s_idx], dtype=np.int32),
            )
            os.replace(tmp_npz, ckpt_path)
            summary["current_mode"] = {
                "mode": mode,
                "tag": tag,
                "step_completed": s_idx + 1,
                "steps": steps,
                "nfe_so_far": nfe_total,
            }
            _write_summary(summary_path, summary)

    t_denoise = time.perf_counter() - t0
    _clear_mlx_and_gc()
    p_end, avail_end, swap_d_end = _check_vm_pressure_ok(
        f"{tag}-end", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], p_end)

    lat_v_np = np.array(lat_v.astype(mx.float32), copy=False)
    lat_a_np = np.array(lat_a.astype(mx.float32), copy=False)
    lat_path = out_dir / f"{tag}_latents.npz"
    tmp_final = out_dir / f"{tag}_latents.tmp.npz"
    np.savez(str(tmp_final), video_latent=lat_v_np, audio_latent=lat_a_np)
    os.replace(tmp_final, lat_path)
    if ckpt_path.is_file():
        ckpt_path.unlink()

    ref_v, ref_a = baseline_ref if baseline_ref is not None else (lat_v_np, lat_a_np)
    wall_speedup = round(baseline_time_s / max(t_denoise, 1e-6), 3) if baseline_time_s is not None else 1.0
    rec = {
        "mode": mode,
        "tag": tag,
        "sparse_preset": sparse_preset,
        "accel_preset": accel_preset,
        "resolution": resolution,
        "duration_s": duration_s,
        "steps": steps,
        "nfe_total": nfe_total,
        "nfe_speedup_vs_full": round((2.0 * steps) / max(1, nfe_total), 4),
        "taylor_skipped_steps": taylor_skipped_steps,
        "cfg_cache_steps": cfg_cache_steps,
        "aud_guard_clamped_count": aud_guard_clamped_count,
        "aud_guard_force_refresh_count": aud_guard_force_refresh_count,
        "denoise_total_s": round(t_denoise, 2),
        "mean_step_s": round(t_denoise / max(1, steps), 3),
        "wall_speedup_vs_baseline": wall_speedup,
        "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
        "avail_gib": round(avail_end, 2),
        "vm_pressure": int(p_end),
        "swap_delta_mb": round(swap_d_end, 2),
        "lat_v_rms": round(_rms(lat_v_np), 4),
        "lat_a_rms": round(_rms(lat_a_np), 4),
        "lat_v_psnr_db": round(_latent_psnr_db(lat_v_np, ref_v), 2),
        "lat_v_vs_baseline": _metrics(lat_v_np, ref_v),
        "lat_a_vs_baseline": _metrics(lat_a_np, ref_a),
        "out_latents": str(lat_path),
        "step_logs": step_logs,
    }
    return rec, lat_v_np, lat_a_np


def cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "run_summary.json"

    modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    if not modes:
        raise ValueError("No modes specified in --modes")
    for m in modes:
        parse_mode_spec(m)

    resolution = str(args.resolution)
    duration_s = float(args.duration_s)
    steps = int(args.steps)
    cache_limit_gib = float(args.cache_limit_gib)
    wired_limit_gib = float(args.wired_limit_gib)
    mx.set_cache_limit(int(round(cache_limit_gib * (1024**3))))

    token_chunk = 8192 if resolution == "540p" else None
    use_chunked_adapters = resolution == "540p"

    swap_start_mb = _read_swap_used_mb()
    warn_counter = [0]
    raw_pressure_max = [1]
    p0, avail0, _ = _check_vm_pressure_ok(
        "zero-train-accel-start", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], p0)

    dit_dir = _resolve_dit_preview_dir()
    cfg = Magi2Config(moe_chunk_tokens=16384)
    layout = _build_layout(cfg, resolution, duration_s)
    wd_probe = _make_watchdog_probe(
        swap_start_mb=swap_start_mb,
        max_swap_delta_mb=4096.0,
        allow_warn_avail_gib=20.0,
        raw_pressure_max=raw_pressure_max,
        warn_counter=warn_counter,
    )
    trip_msg: list[str] = []

    summary: dict[str, Any] = {
        "ok": False,
        "status": "loading",
        "resolution": resolution,
        "duration_s": duration_s,
        "steps": steps,
        "requested_modes": modes,
        "kernel_turbo": {
            "cache_limit_gib": cache_limit_gib,
            "wired_limit_gib": wired_limit_gib,
            "router_bias_source": "ema",
            "forward_pair": False,
            "token_chunk": token_chunk,
            "use_chunked_adapters": use_chunked_adapters,
            "video_cfg": 5.0,
            "audio_cfg": 7.0,
            "cfg_rescale": 0.35,
            "audio_cfg_rescale": 0.0,
            "sparse_min_blocks": 64,
            "sparse_dense_layers": [0, 1, 38, 39],
        },
        "geometry": {
            "name": layout.name,
            "width": layout.width,
            "height": layout.height,
            "num_frames_lat": layout.num_frames_lat,
            "num_video_tokens": layout.num_video_tokens,
            "num_audio_tokens": layout.num_audio_tokens,
        },
        "avail_start_gib": round(avail0, 2),
        "modes": {},
    }
    _write_summary(summary_path, summary)

    mx.reset_peak_memory()
    with _mlx_wired_guard(wired_limit_gib), RuntimeMemoryWatchdog(
        on_trip=_hard_abort_watchdog,
        label=f"zero-train-accel-{resolution}",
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
            "zero-train-accel-loaded", swap_start_mb=swap_start_mb, warn_counter=warn_counter
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], p_loaded)

        txt = _load_st_mx(TEXT_EMBEDS_PATH, keys=["text_embed_cond", "text_embed_uncond"])
        text_rows_cond = model.pre_adapter.embed_text_once(txt["text_embed_cond"].astype(mx.float32))
        text_rows_uncond = model.pre_adapter.embed_text_once(txt["text_embed_uncond"].astype(mx.float32))
        mx.eval(text_rows_cond, text_rows_uncond)
        model.pre_adapter.release_text_embedder()
        del txt
        _clear_mlx_and_gc()

        golden_path = STEP0_540P_GOLDEN_PATH if resolution == "540p" else STEP0_272P_GOLDEN_PATH
        ref = _load_st_mx(golden_path, keys=["latent_init", "audio_latent_init"])
        lat_v0 = ref["latent_init"][:, :, : layout.num_frames_lat, :, :].astype(mx.float32)
        lat_a0 = ref["audio_latent_init"][:, : layout.num_audio_tokens, :].astype(mx.float32)

        summary["status"] = "running"
        summary["load_s"] = round(t_load, 2)
        summary["load_stats"] = load_stats
        summary["avail_loaded_gib"] = round(avail_loaded, 2)
        _write_summary(summary_path, summary)

        baseline_ref: tuple[np.ndarray, np.ndarray] | None = None
        baseline_time_s: float | None = None

        for mode in modes:
            rec, lv_np, la_np = _run_mode(
                mode,
                model=model,
                cfg=cfg,
                resolution=resolution,
                duration_s=duration_s,
                steps=steps,
                lat_v0=lat_v0,
                lat_a0=lat_a0,
                text_rows_cond=text_rows_cond,
                text_rows_uncond=text_rows_uncond,
                layout=layout,
                token_chunk=token_chunk,
                use_chunked_adapters=use_chunked_adapters,
                out_dir=out_dir,
                checkpoint_every=int(args.checkpoint_every),
                swap_start_mb=swap_start_mb,
                raw_pressure_max=raw_pressure_max,
                warn_counter=warn_counter,
                trip_msg=trip_msg,
                baseline_ref=baseline_ref,
                baseline_time_s=baseline_time_s,
                summary=summary,
                summary_path=summary_path,
            )
            if baseline_ref is None:
                baseline_ref = (lv_np, la_np)
                baseline_time_s = rec["denoise_total_s"]
            summary["modes"][mode] = rec
            summary.pop("current_mode", None)
            summary["vm_pressure_max"] = int(raw_pressure_max[0])
            summary["vm_warn_count"] = int(warn_counter[0])
            _write_summary(summary_path, summary)

    vm_max = raw_pressure_max[0]
    summary["ok"] = (not trip_msg) and vm_max < 4
    summary["status"] = "completed"
    summary["min_avail_seen_gib"] = round(wd.min_available_gib_seen or avail_loaded, 2)
    summary["vm_pressure_max"] = int(vm_max)
    summary["vm_warn_count"] = int(warn_counter[0])
    _write_summary(summary_path, summary)
    print(f"[zero-train-accel] Saved run summary -> {summary_path} | ok={summary['ok']}", flush=True)
    return 0 if summary["ok"] else 2


def _render_compare_panel(
    frames: list[tuple[str, str, np.ndarray]],
    out_path: Path,
    frame_title: str,
) -> None:
    """Render side-by-side (or 2-col grid) comparison PNG with dark header banners."""
    banner_h = 28
    _, _, sample = frames[0]
    h, w, _ = sample.shape
    ncols = min(2, len(frames)) if len(frames) > 2 else len(frames)
    nrows = (len(frames) + ncols - 1) // ncols
    cell_w, cell_h = w, h + banner_h
    canvas = Image.new("RGB", (cell_w * ncols, cell_h * nrows), color=(18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for idx, (mode, subtitle, img_arr) in enumerate(frames):
        col = idx % ncols
        row = idx // ncols
        x0 = col * cell_w
        y0 = row * cell_h
        draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + banner_h - 1], fill=(15, 17, 24))
        label = f"{mode} | {frame_title}" + (f" | {subtitle}" if subtitle else "")
        draw.text((x0 + 10, y0 + 8), label, fill=(240, 244, 250))
        canvas.paste(Image.fromarray(img_arr), (x0, y0 + banner_h))
    canvas.save(str(out_path))


def _discover_decode_entries(out_dir: Path, modes_arg: str) -> list[tuple[str, str, Path]]:
    """Return list of `(mode, tag, latents_path)` to decode."""
    wanted = [m.strip() for m in modes_arg.split(",") if m.strip()] if modes_arg else []
    summary_path = out_dir / "run_summary.json"
    entries: list[tuple[str, str, Path]] = []

    if summary_path.is_file():
        run_sum = json.loads(summary_path.read_text(encoding="utf-8"))
        mode_map = run_sum.get("modes", {})
        keys = wanted if wanted else list(mode_map.keys())
        for m in keys:
            if m in mode_map:
                rec = mode_map[m]
                p = Path(rec["out_latents"])
                if not p.is_file():
                    p = out_dir / p.name
                entries.append((m, str(rec.get("tag", m)), p))
                continue
            matches = sorted(out_dir.glob(f"{m}*_latents.npz"))
            if not matches:
                raise FileNotFoundError(f"No latent file found for mode {m!r} in {out_dir}")
            entries.append((m, matches[0].stem.replace("_latents", ""), matches[0]))
        if entries:
            return entries

    if wanted:
        for m in wanted:
            matches = sorted(out_dir.glob(f"{m}*_latents.npz"))
            if not matches:
                raise FileNotFoundError(f"No latent file found for mode {m!r} in {out_dir}")
            entries.append((m, matches[0].stem.replace("_latents", ""), matches[0]))
        return entries

    for p in sorted(out_dir.glob("*_latents.npz")):
        if p.name.endswith("_ckpt_latents.npz"):
            continue
        tag = p.stem.replace("_latents", "")
        entries.append((tag, tag, p))
    if not entries:
        raise FileNotFoundError(f"No *_latents.npz files found in {out_dir}")
    return entries


def cmd_decode(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.reset_peak_memory()

    entries = _discover_decode_entries(out_dir, str(args.modes))
    lat_by_mode: dict[str, dict[str, np.ndarray]] = {}
    tag_by_mode: dict[str, str] = {}
    modes: list[str] = []
    for mode, tag, lat_path in entries:
        if not lat_path.is_file():
            raise FileNotFoundError(f"Missing latent file: {lat_path}")
        lat_by_mode[mode] = dict(np.load(str(lat_path)))
        tag_by_mode[mode] = tag
        modes.append(mode)

    baseline_mode = str(args.baseline_mode)
    has_baseline = baseline_mode in lat_by_mode
    if not has_baseline:
        cand = sorted(out_dir.glob(f"{baseline_mode}*_latents.npz"))
        if cand:
            lat_by_mode[baseline_mode] = dict(np.load(str(cand[0])))
            tag_by_mode[baseline_mode] = cand[0].stem.replace("_latents", "")
            has_baseline = True

    # 1. Decode video with TurboVAED (isolated before AudioVAE)
    turbo = TurboVAED.from_config(TURBO_CFG_PATH)
    load_turbo_vaed_weights(turbo, TURBO_WEIGHTS_PATH, dtype=mx.bfloat16, strict=True)

    decode_order = ([baseline_mode] + [m for m in modes if m != baseline_mode]) if has_baseline else list(modes)
    decoded_vid: dict[str, np.ndarray] = {}
    video_metrics: dict[str, Any] = {}
    vid_shapes: dict[str, tuple[int, int, int]] = {}

    for mode in decode_order:
        lat_v = lat_by_mode[mode]["video_latent"].astype(np.float32)
        t0 = time.perf_counter()
        vid_mx = turbo.decode(mx.array(lat_v, dtype=mx.bfloat16), channels_first=True)
        mx.eval(vid_mx)
        dec_s = time.perf_counter() - t0
        vid_f32 = np.array(vid_mx.astype(mx.float32), copy=False)
        vid_u8 = (np.clip(vid_f32[0].transpose(1, 2, 3, 0) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
        vid_u8 = np.ascontiguousarray(vid_u8)
        decoded_vid[mode] = vid_u8
        t_out, h_out, w_out, _ = vid_u8.shape
        vid_shapes[mode] = (t_out, h_out, w_out)

        if mode in modes:
            tag = tag_by_mode[mode]
            f_mid = t_out // 2
            f_last = t_out - 1
            Image.fromarray(vid_u8[0]).save(str(out_dir / f"{tag}_f000.png"))
            Image.fromarray(vid_u8[f_mid]).save(str(out_dir / f"{tag}_fmid.png"))
            Image.fromarray(vid_u8[f_last]).save(str(out_dir / f"{tag}_flast.png"))

        if has_baseline:
            ref_u8 = decoded_vid[baseline_mode]
            per_frame_psnr = [_psnr_u8(vid_u8[i], ref_u8[i]) for i in range(t_out)]
            psnr_mean = round(float(np.mean(per_frame_psnr)), 2)
            psnr_f000 = round(per_frame_psnr[0], 2)
            psnr_fmid = round(per_frame_psnr[t_out // 2], 2)
            psnr_flast = round(per_frame_psnr[-1], 2)
            mean_abs = round(float(np.mean(np.abs(vid_u8.astype(np.float32) - ref_u8.astype(np.float32)))), 3)
        else:
            psnr_mean = psnr_f000 = psnr_fmid = psnr_flast = mean_abs = None

        if mode in modes:
            video_metrics[mode] = {
                "decode_s": round(dec_s, 3),
                "shape_thwc": list(vid_u8.shape),
                "video_uint8_std": round(float(np.std(vid_u8.astype(np.float32))), 3),
                "video_clip_pct": round(float(np.mean((vid_u8 == 0) | (vid_u8 == 255)) * 100.0), 3),
                "psnr_mean_db": psnr_mean,
                "psnr_f000_db": psnr_f000,
                "psnr_fmid_db": psnr_fmid,
                "psnr_flast_db": psnr_flast,
                "mean_abs_255": mean_abs,
            }

    del turbo, vid_mx, vid_f32
    _clear_mlx_and_gc()

    # Render comparison PNGs
    f000_panel: list[tuple[str, str, np.ndarray]] = []
    fmid_panel: list[tuple[str, str, np.ndarray]] = []
    flast_panel: list[tuple[str, str, np.ndarray]] = []
    for mode in modes:
        v = decoded_vid[mode]
        vm = video_metrics[mode]
        p_sub = f"PSNR={vm['psnr_mean_db']:.2f}dB" if vm["psnr_mean_db"] is not None else ""
        f000_panel.append((mode, p_sub, v[0]))
        fmid_panel.append((mode, p_sub, v[v.shape[0] // 2]))
        flast_panel.append((mode, p_sub, v[-1]))

    cmp_f000 = out_dir / "compare_f000.png"
    cmp_fmid = out_dir / "compare_fmid.png"
    cmp_flast = out_dir / "compare_flast.png"
    _render_compare_panel(f000_panel, cmp_f000, "f000")
    _render_compare_panel(fmid_panel, cmp_fmid, "fmid")
    _render_compare_panel(flast_panel, cmp_flast, "flast")

    # 2. Decode & resample audio with AudioVAE, then mux MP4
    aud = AudioVAE.from_model_config(AUDIO_CFG_PATH, include_encoder=False)
    load_audio_vae_weights(aud, AUDIO_WEIGHTS_PATH, dtype=mx.float32, strict=False)

    decoded_aud_raw: dict[str, np.ndarray] = {}
    audio_metrics: dict[str, Any] = {}
    audio_chunk = int(args.audio_chunk)

    for mode in decode_order:
        lat_a = lat_by_mode[mode]["audio_latent"].astype(np.float32)
        lat_a_2d = lat_a[0] if (lat_a.ndim == 3 and lat_a.shape[0] == 1) else lat_a
        t0 = time.perf_counter()
        wav_44k_raw = aud.decode_and_resample(
            mx.array(lat_a_2d, dtype=mx.float32),
            441.0 / 512.0,
            backend="mlx",
            chunk=audio_chunk,
        )
        dec_s = time.perf_counter() - t0
        wav_raw_np = np.asarray(wav_44k_raw, dtype=np.float32)
        decoded_aud_raw[mode] = wav_raw_np
        raw_rms = _rms(wav_raw_np)
        raw_db = float(20.0 * np.log10(max(raw_rms, 1e-12)))

        if mode not in modes:
            continue

        tag = tag_by_mode[mode]
        wav_44k_scaled = adaptive_volume_scaling(wav_raw_np, target_rms_db=-31.0, max_gain_db=0.0)
        wav_44k_clipped = np.clip(np.asarray(wav_44k_scaled, dtype=np.float32), -1.0, 1.0)
        scaled_rms = _rms(wav_44k_clipped)
        scaled_peak = float(np.max(np.abs(wav_44k_clipped))) if wav_44k_clipped.size else 0.0

        wav_path = out_dir / f"{tag}.wav"
        pcm_i16 = np.ascontiguousarray((wav_44k_clipped * 32767.0).astype("<i2"))
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(pcm_i16.tobytes())

        _, h_out, w_out = vid_shapes[mode]
        mp4_path = out_dir / f"{tag}.mp4"
        cmd = [
            FFMPEG_BIN,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w_out}x{h_out}",
            "-r",
            str(float(args.fps)),
            "-i",
            "pipe:0",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(mp4_path),
        ]
        proc = subprocess.run(cmd, input=decoded_vid[mode].tobytes(), capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}):\n{proc.stderr.decode('utf-8', errors='replace')}")

        if has_baseline:
            base_wav = decoded_aud_raw[baseline_mode]
            base_raw_rms = _rms(base_wav)
            rms_rel_diff_pct = round(abs(raw_rms - base_raw_rms) / max(base_raw_rms, 1e-12) * 100.0, 3)
            wav_vs_base = _metrics(wav_raw_np, base_wav)
        else:
            rms_rel_diff_pct = None
            wav_vs_base = None

        audio_metrics[mode] = {
            "audio_decode_s": round(dec_s, 3),
            "audio_raw_rms": round(raw_rms, 6),
            "audio_raw_rms_db": round(raw_db, 2),
            "audio_scaled_rms": round(scaled_rms, 6),
            "audio_peak": round(scaled_peak, 6),
            "audio_rms_rel_diff_pct": rms_rel_diff_pct,
            "audio_wav_vs_baseline": wav_vs_base,
            "wav_path": str(wav_path),
            "mp4_path": str(mp4_path),
            "mp4_bytes": mp4_path.stat().st_size,
        }

    out = {
        "ok": cmp_f000.is_file() and cmp_fmid.is_file() and cmp_flast.is_file(),
        "baseline_mode": baseline_mode if has_baseline else None,
        "comparisons": [str(cmp_f000), str(cmp_fmid), str(cmp_flast)],
        "modes": {m: {**video_metrics[m], **audio_metrics[m]} for m in modes},
        "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
    }
    summary_path = out_dir / "decode_summary.json"
    _write_summary(summary_path, out)
    for m in modes:
        rec = out["modes"][m]
        psnr_str = (
            f"psnr_mean={rec['psnr_mean_db']:.2f}dB (f0={rec['psnr_f000_db']:.2f}, flast={rec['psnr_flast_db']:.2f})"
            if rec["psnr_mean_db"] is not None
            else "psnr=N/A"
        )
        aud_str = (
            f"|aud_rms_diff|={rec['audio_rms_rel_diff_pct']:.2f}%"
            if rec["audio_rms_rel_diff_pct"] is not None
            else "aud_diff=N/A"
        )
        print(f"[decode:{m}] {psnr_str} | {aud_str} | mp4={rec['mp4_path']}", flush=True)
    print(f"[decode] Saved summary -> {summary_path}", flush=True)
    return 0 if out["ok"] else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-training acceleration benchmark (SelfBlock + TaylorSeer + CFG-Cache)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run DiT modes under Kernel-Turbo and save latents + run_summary.json")
    p_run.add_argument("--resolution", choices=["272p", "540p"], default="272p")
    p_run.add_argument("--duration-s", type=float, choices=[5.0, 10.0], default=10.0)
    p_run.add_argument("--steps", type=int, default=40)
    p_run.add_argument(
        "--modes",
        default="dense_off,sb_balanced_accel_balanced",
        help="Comma-separated modes (e.g. dense_off,sb_balanced_accel_balanced)",
    )
    p_run.add_argument("--cache-limit-gib", type=float, default=12.0)
    p_run.add_argument("--wired-limit-gib", type=float, default=92.0)
    p_run.add_argument("--checkpoint-every", type=int, default=10, help="Incremental checkpoint interval in steps (0=disable)")
    p_run.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))

    p_dec = sub.add_parser("decode", help="Decode saved .npz latents with TurboVAED + AudioVAE, mux MP4, compute PSNR")
    p_dec.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    p_dec.add_argument("--modes", default="", help="Optional comma-separated modes (defaults to run_summary.json / discovered)")
    p_dec.add_argument("--baseline-mode", default="dense_off")
    p_dec.add_argument("--audio-chunk", type=int, default=0, help="Optional AudioVAE decode_chunked window size (0=full)")
    p_dec.add_argument("--fps", type=float, default=12.5)

    args = ap.parse_args()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "decode":
        return cmd_decode(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
