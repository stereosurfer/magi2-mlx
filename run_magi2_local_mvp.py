#!/usr/bin/env python3
"""End-to-end local Apple Silicon MLX runner for MAGI-2 Preview (272p MVP).

Subcommands run as independent OS processes so 100% of unified RAM is freed
between heavy stages (`verify-vae`, `verify-step0`, `generate`, `decode`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import wave

import mlx.core as mx
import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np

BASE_DIR = Path(os.environ.get("MAGI2_MLX_HOME", str(Path(__file__).resolve().parent)))
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from magi2_mlx import (
    AccelerationController,
    AudioRMSDriftGuard,
    BlockSparseProfile,
    CFGConfig,
    FlowUniPCMultistepScheduler,
    LAYOUT_272P,
    Magi2Config,
    Magi2PreviewModel,
    MemoryGuardError,
    RuntimeMemoryWatchdog,
    SafetensorsStreamReader,
    ShardedNVFP4Loader,
    TokenLayout,
    audit_checkpoint_dir,
    combine_cfg_pair,
    precalculate_cfg,
    sample_memory,
)
from magi2_vae_mlx import (
    AudioVAE,
    TurboVAED,
    adaptive_volume_scaling,
    load_audio_vae_weights,
    load_turbo_vaed_weights,
)

GOLDEN_DIR = BASE_DIR / "golden_ref"
WEIGHTS_DIR = BASE_DIR / "weights"
OUTPUTS_DIR = BASE_DIR / "outputs"
ACCEL_PRESETS_PATH = BASE_DIR / "accel_lab" / "accel_presets.json"

VAE_GOLDEN_PATH = GOLDEN_DIR / "vae_golden_ref.safetensors"
STEP0_272P_GOLDEN_PATH = GOLDEN_DIR / "step0_272p_golden_ref.safetensors"
TEXT_EMBEDS_PATH = GOLDEN_DIR / "text_embeds.safetensors"

TURBO_CFG_PATH = WEIGHTS_DIR / "ckpt" / "turbo_vae" / "TurboV3-Wan22-TinyShallow_7_7.json"
TURBO_WEIGHTS_PATH = WEIGHTS_DIR / "ckpt_mlx" / "turbo_vaed.safetensors"
AUDIO_CFG_PATH = WEIGHTS_DIR / "ckpt" / "stable-audio-open-1.0" / "model_config.json"
AUDIO_WEIGHTS_PATH = WEIGHTS_DIR / "ckpt" / "stable-audio-open-1.0" / "model.safetensors"

FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def _resolve_dit_preview_dir() -> Path:
    for cand in (
        WEIGHTS_DIR / "ckpt-nvfp4" / "preview",
        WEIGHTS_DIR / "ckpt-nvfp4",
    ):
        if cand.is_dir() and any(cand.glob("*.safetensors")):
            return cand
    raise FileNotFoundError(f"Could not find NVFP4 preview shards under {WEIGHTS_DIR / 'ckpt-nvfp4'}")


def _load_st_mx(path: Path, keys: list[str] | None = None) -> dict[str, mx.array]:
    """Load safetensors (including BF16/F16/F32) natively into MLX arrays."""
    reader = SafetensorsStreamReader(path)
    want = keys if keys is not None else reader.keys()
    out = {k: reader.read_mlx(k) for k in want}
    if out:
        mx.eval(*out.values())
    return out


def _to_np_f32(x: mx.array | np.ndarray) -> np.ndarray:
    if isinstance(x, mx.array):
        return np.array(x.astype(mx.float32), copy=False)
    return np.asarray(x, dtype=np.float32)


def _metrics(a: mx.array | np.ndarray, b: mx.array | np.ndarray) -> dict[str, float]:
    af = _to_np_f32(a).reshape(-1)
    bf = _to_np_f32(b).reshape(-1)
    diff = af - bf
    norm_b = float(np.linalg.norm(bf))
    norm_a = float(np.linalg.norm(af))
    rel_l2 = float(np.linalg.norm(diff) / (norm_b + 1e-8))
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    cos = float(np.dot(af, bf) / (norm_a * norm_b + 1e-12)) if diff.size else 1.0
    rms_a = float(np.sqrt(np.mean(af * af))) if af.size else 0.0
    rms_b = float(np.sqrt(np.mean(bf * bf))) if bf.size else 0.0
    mse = float(np.mean(diff * diff)) if diff.size else 0.0
    return {
        "rel_l2": round(rel_l2, 6),
        "max_abs": round(max_abs, 6),
        "cosine_sim": round(cos, 6),
        "rms_mlx": round(rms_a, 6),
        "rms_ref": round(rms_b, 6),
        "rms_ratio": round(rms_a / max(rms_b, 1e-12), 6),
        "mse": round(mse, 8),
    }


def _check_finite(arr: mx.array | np.ndarray, name: str) -> None:
    np_arr = np.array(arr, copy=False) if isinstance(arr, mx.array) else np.asarray(arr)
    if not np.all(np.isfinite(np_arr)):
        raise FloatingPointError(f"Non-finite values detected in {name}")


def _build_sparse_profile(preset_name: str) -> BlockSparseProfile | None:
    key = preset_name.lower()
    if key == "dense":
        return None
    mapping = {"quality": "Quality", "balanced": "Balanced", "fast": "Fast"}
    if key not in mapping:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of dense, quality, balanced, fast")
    data = json.loads(ACCEL_PRESETS_PATH.read_text(encoding="utf-8"))
    policy = data["sparse_attention_presets"][mapping[key]]["policy"]
    layer_keep_fracs = {int(k): float(v["top_p"]) for k, v in policy["layer_overrides"].items()}
    return BlockSparseProfile(
        block_grid=tuple(int(x) for x in policy["block_grid"]),
        keep_video_block_frac=float(
            np.mean([frac for l_idx, frac in layer_keep_fracs.items() if l_idx not in policy["dense_layers"]])
        ),
        always_keep_audio=bool(policy.get("always_keep_audio", True)),
        always_keep_text=bool(policy.get("always_keep_text", True)),
        dense_layers=tuple(int(i) for i in policy["dense_layers"]),
        q_tile=int(policy.get("q_tile", 1024)),
        q_sub_blk=int(policy.get("b_tok", 128)),
        target_video_recall=float(policy.get("min_vid_recall_target", 0.85)),
        layer_overrides=dict(policy["layer_overrides"]),
        layer_keep_fracs=layer_keep_fracs,
    )


def _read_swap_used_mb() -> float:
    """Parse macOS vm.swapusage used swap in MiB (or -1.0 if unavailable)."""
    for cmd in ("/usr/sbin/sysctl", "sysctl"):
        try:
            out = subprocess.check_output([cmd, "-n", "vm.swapusage"], text=True, timeout=2.0)
            m = re.search(r"used\s*=\s*([0-9.]+)M", out)
            if m:
                return float(m.group(1))
        except OSError:
            continue
        except Exception:
            return -1.0
    return -1.0


def _check_vm_pressure_ok(
    label: str,
    *,
    min_avail_gib: float = 16.0,
    allow_warn_avail_gib: float = 20.0,
    swap_start_mb: float | None = None,
    max_swap_delta_mb: float = 4096.0,
    warn_counter: list[int] | None = None,
) -> tuple[int, float, float]:
    pressure, avail_gib = sample_memory()
    act_gib = mx.get_active_memory() / (1024**3)
    cache_gib = mx.get_cache_memory() / (1024**3)
    peak_gib = mx.get_peak_memory() / (1024**3)
    swap_now_mb = _read_swap_used_mb()
    swap_delta_mb = (
        (swap_now_mb - swap_start_mb)
        if (swap_start_mb is not None and swap_start_mb >= 0.0 and swap_now_mb >= 0.0)
        else 0.0
    )
    print(
        f"[mem:{label}] act={act_gib:.2f}G cache={cache_gib:.2f}G peak={peak_gib:.2f}G "
        f"| vm_pressure={int(pressure)} avail={avail_gib:.2f}G swap_delta={swap_delta_mb:+.1f}M",
        flush=True,
    )
    if act_gib > 85.0:
        raise MemoryGuardError(f"[{label}] MLX active memory {act_gib:.2f} GiB exceeded 85.0 GiB ceiling")
    if swap_delta_mb > max_swap_delta_mb:
        raise MemoryGuardError(f"[{label}] Swap growth {swap_delta_mb:.1f} MiB > {max_swap_delta_mb:.1f} MiB ceiling")
    if int(pressure) >= 4:
        raise MemoryGuardError(f"[{label}] macOS VM pressure CRITICAL ({pressure}), avail={avail_gib:.2f} GiB")
    if 0.0 <= float(avail_gib) < min_avail_gib:
        raise MemoryGuardError(f"[{label}] Available unified RAM {avail_gib:.2f} GiB < {min_avail_gib:.2f} GiB")
    if int(pressure) == 2:
        if 0.0 <= float(avail_gib) < allow_warn_avail_gib:
            raise MemoryGuardError(
                f"[{label}] macOS VM pressure WARN (2) with avail={avail_gib:.2f} GiB < {allow_warn_avail_gib:.2f} GiB"
            )
        if warn_counter is not None:
            warn_counter[0] += 1
        print(
            f"[WARN:{label}] Transient macOS VM pressure=2 (Warn) with avail={avail_gib:.2f} GiB >= {allow_warn_avail_gib:.2f} GiB; trimming cache",
            flush=True,
        )
        mx.clear_cache()
        gc.collect()
    elif int(pressure) != 1:
        raise MemoryGuardError(f"[{label}] Unexpected macOS VM pressure {pressure}, avail={avail_gib:.2f} GiB")
    return int(pressure), float(avail_gib), float(swap_delta_mb)


def _make_watchdog_probe(
    *,
    swap_start_mb: float,
    max_swap_delta_mb: float,
    allow_warn_avail_gib: float,
    raw_pressure_max: list[int],
    warn_counter: list[int],
):
    def _probe() -> tuple[int, float]:
        p, avail = sample_memory()
        raw_pressure_max[0] = max(raw_pressure_max[0], int(p))
        swap_now = _read_swap_used_mb()
        if swap_start_mb >= 0.0 and swap_now >= 0.0 and (swap_now - swap_start_mb) > max_swap_delta_mb:
            return 4, float(avail)
        if int(p) == 2 and (avail < 0.0 or avail >= allow_warn_avail_gib):
            warn_counter[0] += 1
            return 1, float(avail)
        return int(p), float(avail)

    return _probe


def _hard_abort_watchdog(msg: str) -> None:
    """Immediately release unified RAM if a memory pressure trip fires."""
    print(f"[FATAL WATCHDOG] {msg}", file=sys.stderr, flush=True)
    os._exit(99)


def cmd_verify_vae(_args: argparse.Namespace) -> int:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    mx.reset_peak_memory()
    t0 = time.perf_counter()

    refs = load_safetensors_np(str(VAE_GOLDEN_PATH))
    z_vid_ref = refs["z_vid_f32"]
    vid_turbo_ref = refs["vid_turbo_f16"].astype(np.float32)
    z_aud_ref = refs["z_aud_f32"]
    audio_wav_ref = refs["audio_wav_raw_f16"].astype(np.float32)

    # 1. TurboVAED check (isolated before AudioVAE)
    turbo = TurboVAED.from_config(TURBO_CFG_PATH)
    loaded_t, missing_t, unexp_t = load_turbo_vaed_weights(
        turbo, TURBO_WEIGHTS_PATH, dtype=mx.bfloat16, strict=True
    )
    t_load_turbo = time.perf_counter() - t0
    z_vid_mx = mx.array(z_vid_ref, dtype=mx.bfloat16)
    t_dec0 = time.perf_counter()
    vid_out = turbo.decode(z_vid_mx, channels_first=True)
    mx.eval(vid_out)
    t_dec_turbo = time.perf_counter() - t_dec0
    vid_np = np.array(vid_out.astype(mx.float32), copy=False)
    turbo_m = _metrics(vid_np, vid_turbo_ref)
    psnr_db = float(-10.0 * np.log10(max(np.mean(((vid_np * 0.5 + 0.5) - (vid_turbo_ref * 0.5 + 0.5)) ** 2), 1e-12)))
    turbo_m["psnr_db"] = round(psnr_db, 3)
    turbo_peak_gib = mx.get_peak_memory() / (1024**3)
    print(
        f"[verify-vae] TurboVAED loaded={len(loaded_t)} missing={len(missing_t)} unexpected={len(unexp_t)} "
        f"| dec={t_dec_turbo:.2f}s | rel_l2={turbo_m['rel_l2']:.6f} | cos={turbo_m['cosine_sim']:.6f} | psnr={psnr_db:.2f} dB",
        flush=True,
    )
    del turbo, vid_out, z_vid_mx
    mx.clear_cache()
    gc.collect()

    # 2. AudioVAE check (float32, include_encoder=False)
    t1 = time.perf_counter()
    aud = AudioVAE.from_model_config(AUDIO_CFG_PATH, include_encoder=False)
    loaded_a, missing_a, unexp_a = load_audio_vae_weights(
        aud, AUDIO_WEIGHTS_PATH, dtype=mx.float32, strict=False
    )
    t_load_aud = time.perf_counter() - t1
    if missing_a:
        raise RuntimeError(f"AudioVAE has missing decoder keys: {missing_a[:10]}")
    z_aud_mx = mx.array(z_aud_ref, dtype=mx.float32)
    t_adec0 = time.perf_counter()
    wav_raw = aud.decode(z_aud_mx)
    mx.eval(wav_raw)
    t_dec_aud = time.perf_counter() - t_adec0
    wav_np = np.array(wav_raw.astype(mx.float32), copy=False)
    aud_m = _metrics(wav_np, audio_wav_ref)

    resamp_np = aud.decode_and_resample(z_aud_mx, 441.0 / 512.0, backend="mlx")
    resamp_rms = float(np.sqrt(np.mean(resamp_np * resamp_np)))
    overall_peak_gib = mx.get_peak_memory() / (1024**3)
    print(
        f"[verify-vae] AudioVAE loaded={len(loaded_a)} missing={len(missing_a)} unexp_enc={len(unexp_a)} "
        f"| dec={t_dec_aud:.2f}s | rel_l2={aud_m['rel_l2']:.6f} | cos={aud_m['cosine_sim']:.6f} "
        f"| resamp={resamp_np.shape} rms={resamp_rms:.6f}",
        flush=True,
    )

    out = {
        "ok": (turbo_m["rel_l2"] < 0.05) and (aud_m["rel_l2"] < 0.02) and (len(missing_t) == 0) and (len(missing_a) == 0),
        "turbo_vae": {
            "loaded_keys": len(loaded_t),
            "missing_keys": len(missing_t),
            "unexpected_keys": len(unexp_t),
            "load_s": round(t_load_turbo, 3),
            "decode_s": round(t_dec_turbo, 3),
            "output_shape": list(vid_np.shape),
            "peak_gib": round(turbo_peak_gib, 3),
            **turbo_m,
        },
        "audio_vae": {
            "loaded_keys": len(loaded_a),
            "missing_keys": len(missing_a),
            "unexpected_ignored_keys": len(unexp_a),
            "load_s": round(t_load_aud, 3),
            "decode_s": round(t_dec_aud, 3),
            "raw_shape": list(wav_np.shape),
            "resampled_shape": list(resamp_np.shape),
            "resampled_rms": round(resamp_rms, 6),
            **aud_m,
        },
        "peak_mlx_gib": round(overall_peak_gib, 3),
    }
    metrics_path = OUTPUTS_DIR / "verify_vae_metrics.json"
    metrics_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[verify-vae] Metrics -> {metrics_path} | ok={out['ok']}", flush=True)
    return 0 if out["ok"] else 2


def cmd_verify_step0(_args: argparse.Namespace) -> int:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 1024**3)
    swap_start_mb = _read_swap_used_mb()
    warn_counter = [0]
    raw_pressure_max = [1]
    pressure0, avail0, swap_d0 = _check_vm_pressure_ok(
        "verify-step0-start", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], pressure0)
    dit_dir = _resolve_dit_preview_dir()

    audit = audit_checkpoint_dir(dit_dir, config=Magi2Config())
    if not audit.passed:
        raise RuntimeError(
            f"Checkpoint audit failed: missing={audit.missing_keys[:5]}, unexpected={audit.unexpected_keys[:5]}, "
            f"shape_mismatches={audit.shape_mismatches[:5]}, dtype_mismatches={audit.dtype_mismatches[:5]}"
        )
    print(
        f"[verify-step0] Audit OK: non_expert={audit.non_expert_covered_count}/{audit.non_expert_inventory_count} "
        f"routed={audit.routed_expert_covered_count}/{audit.routed_expert_inventory_count} avail={avail0:.2f} GiB",
        flush=True,
    )

    trip_msg: list[str] = []
    cfg = Magi2Config()
    mx.reset_peak_memory()
    wd_probe = _make_watchdog_probe(
        swap_start_mb=swap_start_mb,
        max_swap_delta_mb=4096.0,
        allow_warn_avail_gib=20.0,
        raw_pressure_max=raw_pressure_max,
        warn_counter=warn_counter,
    )

    with RuntimeMemoryWatchdog(
        on_trip=_hard_abort_watchdog,
        label="verify-step0",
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
        pressure_loaded, avail_loaded, swap_d_loaded = _check_vm_pressure_ok(
            "verify-step0-loaded", swap_start_mb=swap_start_mb, warn_counter=warn_counter
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], pressure_loaded)
        print(
            f"[verify-step0] Model loaded in {t_load:.1f}s | mlx_active={mx.get_active_memory()/2**30:.2f} GiB "
            f"| avail={avail_loaded:.2f} GiB | stats={load_stats}",
            flush=True,
        )

        ref = _load_st_mx(STEP0_272P_GOLDEN_PATH)
        txt = _load_st_mx(TEXT_EMBEDS_PATH)

        lat_init = ref["latent_init"].astype(mx.float32)
        aud_init = ref["audio_latent_init"].astype(mx.float32)
        txt_cond = txt["text_embed_cond"].astype(mx.float32)
        txt_uncond = txt["text_embed_uncond"].astype(mx.float32)
        t0 = float(ref["timestep_0"].reshape(-1)[0].item())

        cap_cond: dict[str, mx.array] = {}
        t_fc0 = time.perf_counter()
        pv_c, pa_c = model(
            lat_init,
            aud_init,
            txt_cond,
            t_step=t0,
            layout=LAYOUT_272P,
            use_sparse=False,
            eval_per_layer=True,
            capture_dict=cap_cond,
            capture_layers=(0, 2, 20, 39),
            capture_tokens=384,
        )
        mx.eval(pv_c, pa_c, *cap_cond.values())
        t_fc = time.perf_counter() - t_fc0
        if trip_msg:
            raise MemoryGuardError(trip_msg[0])
        mx.clear_cache()

        cap_uncond: dict[str, mx.array] = {}
        t_fu0 = time.perf_counter()
        pv_u, pa_u = model(
            lat_init,
            aud_init,
            txt_uncond,
            t_step=t0,
            layout=LAYOUT_272P,
            use_sparse=False,
            eval_per_layer=True,
            capture_dict=cap_uncond,
            capture_layers=(0, 2, 20, 39),
            capture_tokens=384,
        )
        mx.eval(pv_u, pa_u, *cap_uncond.values())
        t_fu = time.perf_counter() - t_fu0
        if trip_msg:
            raise MemoryGuardError(trip_msg[0])

        pred_v_pair = mx.concatenate([pv_c, pv_u], axis=0)
        pred_a_pair = mx.concatenate([pa_c, pa_u], axis=0)

        v_sched = FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps, solver_order=2, lower_order_final=True)
        a_sched = FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps, solver_order=2, lower_order_final=True)
        v_sched.set_timesteps(cfg.default_num_steps, shift=cfg.flow_shift)
        a_sched.set_timesteps(cfg.default_num_steps, shift=cfg.flow_shift)
        cfg_conf = CFGConfig(video_txt_guidance_scale=cfg.video_cfg_scale, audio_txt_guidance_scale=cfg.audio_cfg_scale)
        v_cfgs, a_cfgs = precalculate_cfg(v_sched.timesteps, LAYOUT_272P.num_frames_lat, cfg_conf)
        v_cfg_v, v_cfg_a = combine_cfg_pair(pred_v_pair, pred_a_pair, v_cfgs[0], a_cfgs[0])
        lat_after = v_sched.step(v_cfg_v, 0, lat_init)
        aud_after = a_sched.step(v_cfg_a, 0, aud_init)
        mx.eval(v_cfg_v, v_cfg_a, lat_after, aud_after)

        comparisons: dict[str, dict[str, float]] = {}
        for prefix, cap in (("b0", cap_cond), ("b1", cap_uncond)):
            for cname, gname in (
                ("pre_adapter_x", f"{prefix}_pre_adapter_x"),
                ("layer_0", f"{prefix}_layer_0"),
                ("layer_2", f"{prefix}_layer_2"),
                ("layer_20", f"{prefix}_layer_20"),
                ("layer_39", f"{prefix}_layer_39"),
                ("block_out", f"{prefix}_block_out"),
            ):
                comparisons[gname] = _metrics(cap[cname], ref[gname])

        comparisons["pred_video_cond_uncond"] = _metrics(pred_v_pair, ref["pred_video_cond_uncond"])
        comparisons["pred_audio_cond_uncond"] = _metrics(pred_a_pair, ref["pred_audio_cond_uncond"])
        comparisons["v_cfg_video"] = _metrics(v_cfg_v, ref["v_cfg_video"])
        comparisons["v_cfg_audio"] = _metrics(v_cfg_a, ref["v_cfg_audio"])
        comparisons["latent_after_step0"] = _metrics(lat_after, ref["latent_after_step0"])
        comparisons["audio_after_step0"] = _metrics(aud_after, ref["audio_after_step0"])

    p_end, avail_end, swap_d_end = _check_vm_pressure_ok(
        "verify-step0-end", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    peak_mlx_gib = mx.get_peak_memory() / (1024**3)
    act_mlx_gib = mx.get_active_memory() / (1024**3)
    vm_max = max(raw_pressure_max[0], int(p_end))
    swap_delta_mb = max(swap_d0, swap_d_loaded, swap_d_end)

    ok = (
        comparisons["pred_video_cond_uncond"]["rel_l2"] < 0.05
        and comparisons["pred_audio_cond_uncond"]["rel_l2"] < 0.05
        and comparisons["latent_after_step0"]["rel_l2"] < 0.01
        and comparisons["audio_after_step0"]["rel_l2"] < 0.01
        and vm_max < 4
        and swap_delta_mb <= 4096.0
        and not trip_msg
    )

    out = {
        "ok": ok,
        "checkpoint_dir": str(dit_dir),
        "load_s": round(t_load, 2),
        "cond_fwd_s": round(t_fc, 2),
        "uncond_fwd_s": round(t_fu, 2),
        "active_mlx_gib": round(act_mlx_gib, 3),
        "peak_mlx_gib": round(peak_mlx_gib, 3),
        "avail_start_gib": round(avail0, 2),
        "avail_loaded_gib": round(avail_loaded, 2),
        "avail_end_gib": round(avail_end, 2),
        "min_avail_seen_gib": round(wd.min_available_gib_seen or avail_end, 2),
        "vm_pressure_max": vm_max,
        "vm_warn_count": warn_counter[0],
        "swap_delta_mb": round(swap_delta_mb, 2),
        "load_stats": load_stats,
        "comparisons": comparisons,
    }
    metrics_path = OUTPUTS_DIR / "verify_step0_272p_metrics.json"
    metrics_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k in (
        "b0_pre_adapter_x",
        "b0_layer_0",
        "b0_layer_2",
        "b0_layer_20",
        "b0_layer_39",
        "b0_block_out",
        "pred_video_cond_uncond",
        "pred_audio_cond_uncond",
        "latent_after_step0",
        "audio_after_step0",
    ):
        m = comparisons[k]
        print(f"[verify-step0] {k:24s} rel_l2={m['rel_l2']:.6f} cos={m['cosine_sim']:.6f} rms_ratio={m['rms_ratio']:.4f}", flush=True)
    print(f"[verify-step0] Saved -> {metrics_path} | ok={ok}", flush=True)
    return 0 if ok else 2


def cmd_generate(args: argparse.Namespace) -> int:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(2 * 1024**3)
    swap_start_mb = _read_swap_used_mb()
    warn_counter = [0]
    raw_pressure_max = [1]
    p0, avail0, swap_d0 = _check_vm_pressure_ok(
        "generate-start", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], p0)
    dit_dir = _resolve_dit_preview_dir()
    profile = _build_sparse_profile(args.preset)
    cfg = Magi2Config()
    trip_msg: list[str] = []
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
        label="generate-272p",
        min_available_gib=16.0,
        interval_s=0.5,
        probe=wd_probe,
    ) as wd:
        t_load0 = time.perf_counter()
        model = Magi2PreviewModel.empty_for_load(cfg, sparse_profile=profile, dtype=mx.bfloat16)
        loader = ShardedNVFP4Loader(
            dit_dir,
            config=cfg,
            router_bias_source="main",
            preserve_high_outlier_precision=True,
        )
        load_stats = loader.load_into(model, clear_cache_per_layer=True)
        t_load = time.perf_counter() - t_load0
        p_loaded, avail_loaded, swap_d_loaded = _check_vm_pressure_ok(
            "generate-loaded", swap_start_mb=swap_start_mb, warn_counter=warn_counter
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], p_loaded)
        print(
            f"[generate] Loaded 40L NVFP4 in {t_load:.1f}s | preset={args.preset} | steps={args.steps} "
            f"| active={mx.get_active_memory()/2**30:.2f} GiB | avail={avail_loaded:.2f} GiB",
            flush=True,
        )

        vid_lat_t = (round(args.seconds * 25.0) - 1) // 8 + 1
        aud_lat_len = round(args.seconds * 25.0)
        if vid_lat_t <= 0 or vid_lat_t > 32 or aud_lat_len <= 0 or aud_lat_len > 250:
            raise ValueError(f"--seconds {args.seconds} out of range for 272p golden_ref slices (T={vid_lat_t}, A={aud_lat_len})")
        gen_layout = TokenLayout(
            name=f"272p_{args.seconds:g}s",
            width=448,
            height=256,
            num_frames_lat=vid_lat_t,
            lat_h=16,
            lat_w=28,
            num_audio_tokens=aud_lat_len,
            block_grid=(2, 4, 4),
        )

        ref = _load_st_mx(STEP0_272P_GOLDEN_PATH, keys=["latent_init", "audio_latent_init"])
        txt = _load_st_mx(TEXT_EMBEDS_PATH, keys=["text_embed_cond", "text_embed_uncond"])
        lat_v = ref["latent_init"][:, :, :vid_lat_t, :, :].astype(mx.float32)
        lat_a = ref["audio_latent_init"][:, :aud_lat_len, :].astype(mx.float32)
        txt_cond = txt["text_embed_cond"].astype(mx.float32)
        txt_uncond = txt["text_embed_uncond"].astype(mx.float32)
        print(
            f"[generate] Geometry {gen_layout.name}: video_lat={tuple(lat_v.shape)} ({gen_layout.num_video_tokens} tok) "
            f"audio_lat={tuple(lat_a.shape)}",
            flush=True,
        )

        v_sched = FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps, solver_order=2, lower_order_final=True)
        a_sched = FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps, solver_order=2, lower_order_final=True)
        v_sched.set_timesteps(args.steps, shift=args.shift)
        a_sched.set_timesteps(args.steps, shift=args.shift)

        cfg_conf = CFGConfig(
            video_txt_guidance_scale=args.video_cfg,
            audio_txt_guidance_scale=args.audio_cfg,
            cfg_rescale=args.cfg_rescale,
        )
        v_cfgs, a_cfgs = precalculate_cfg(v_sched.timesteps, gen_layout.num_frames_lat, cfg_conf)

        use_o2_d05 = args.taylor_mode == "o2_step_d05"
        ctrl = AccelerationController(
            enable_taylor=use_o2_d05,
            taylor_order=2,
            taylor_damping_o2=(0.5 if use_o2_d05 else 1.0),
            taylor_audio_order=(1 if use_o2_d05 else 2),
            taylor_warmup=(max(5, args.steps // 6) if use_o2_d05 else 3),
            taylor_skip_interval=2,
            tail_full_start=(max(args.steps - 4, 0) if use_o2_d05 else None),
            enable_cfg_cache=args.enable_cfg_cache,
            cfg_cache_warmup=max(2, args.steps // 5),
            cfg_cache_interval=2,
            audio_guard=AudioRMSDriftGuard(),
        )
        use_sparse = profile is not None
        step_logs: list[dict[str, Any]] = []
        nfe_total = 0
        taylor_skipped_steps = 0
        t_gen0 = time.perf_counter()

        for s_idx in range(args.steps):
            if trip_msg:
                raise MemoryGuardError(trip_msg[0])
            ts0 = time.perf_counter()
            t_step = float(v_sched.timesteps[s_idx])
            sigma_cur = float(v_sched.sigmas[s_idx])
            plan = ctrl.plan_step(s_idx)

            pv_c: mx.array | None = None
            pa_c: mx.array | None = None
            if plan.run_cond:
                pv_c, pa_c = model(
                    lat_v,
                    lat_a,
                    txt_cond,
                    t_step=t_step,
                    layout=gen_layout,
                    use_sparse=use_sparse,
                    eval_per_layer=True,
                )
                mx.eval(pv_c, pa_c)
                mx.clear_cache()

            pv_u: mx.array | None = None
            pa_u: mx.array | None = None
            if plan.run_uncond:
                pv_u, pa_u = model(
                    lat_v,
                    lat_a,
                    txt_uncond,
                    t_step=t_step,
                    layout=gen_layout,
                    use_sparse=use_sparse,
                    eval_per_layer=True,
                )
                mx.eval(pv_u, pa_u)
                mx.clear_cache()

            nfe_total += int(plan.run_cond) + int(plan.run_uncond)
            if plan.mode == "taylor_forecast":
                taylor_skipped_steps += 1

            v_cfg_v, v_cfg_a, aud_rep = ctrl.resolve_velocities(
                plan,
                t_coord=(float(s_idx) if use_o2_d05 else sigma_cur),
                pred_video_cond=pv_c,
                pred_video_uncond=pv_u,
                pred_audio_cond=pa_c,
                pred_audio_uncond=pa_u,
                video_cfg_scale=v_cfgs[s_idx],
                audio_cfg_scale=a_cfgs[s_idx],
                cfg_rescale=args.cfg_rescale,
                audio_cfg_rescale=args.audio_cfg_rescale,
            )
            lat_v = v_sched.step(v_cfg_v, s_idx, lat_v)
            lat_a = a_sched.step(v_cfg_a, s_idx, lat_a)
            mx.eval(lat_v, lat_a)
            mx.clear_cache()

            _check_finite(lat_v, f"step_{s_idx}_lat_v")
            _check_finite(lat_a, f"step_{s_idx}_lat_a")

            if args.checkpoint:
                ckpt_path = Path(args.checkpoint)
                tmp_ckpt = ckpt_path.with_suffix(".tmp.safetensors")
                save_safetensors_np(
                    {
                        "video_latent": np.array(lat_v.astype(mx.float32), copy=False),
                        "audio_latent": np.array(lat_a.astype(mx.float32), copy=False),
                        "step_completed": np.array([s_idx], dtype=np.int32),
                    },
                    str(tmp_ckpt),
                )
                os.replace(tmp_ckpt, ckpt_path)

            dt_s = time.perf_counter() - ts0
            p_cur, avail_cur, swap_d_cur = _check_vm_pressure_ok(
                f"step-{s_idx}", swap_start_mb=swap_start_mb, warn_counter=warn_counter
            )
            raw_pressure_max[0] = max(raw_pressure_max[0], p_cur)
            act_g = mx.get_active_memory() / (1024**3)
            peak_g = mx.get_peak_memory() / (1024**3)
            v_rms = float(mx.sqrt(mx.mean(lat_v * lat_v)).item())
            a_rms = float(mx.sqrt(mx.mean(lat_a * lat_a)).item())
            rec = {
                "step": s_idx,
                "t": round(t_step, 2),
                "sigma": round(sigma_cur, 5),
                "mode": plan.mode,
                "dt_s": round(dt_s, 2),
                "active_gib": round(act_g, 2),
                "peak_gib": round(peak_g, 2),
                "avail_gib": round(avail_cur, 2),
                "vm_pressure": p_cur,
                "swap_delta_mb": round(swap_d_cur, 1),
                "vid_rms": round(v_rms, 4),
                "aud_rms": round(a_rms, 4),
                "aud_guard_clamped": bool(aud_rep.clamped),
            }
            step_logs.append(rec)
            print(
                f"[step {s_idx+1:02d}/{args.steps}] t={t_step:5.1f} mode={plan.mode:8s} dt={dt_s:5.2f}s "
                f"| v_rms={v_rms:.4f} a_rms={a_rms:.4f} | act={act_g:.1f}G peak={peak_g:.1f}G avail={avail_cur:.1f}G",
                flush=True,
            )

        t_gen = time.perf_counter() - t_gen0

    lat_v_np = np.array(lat_v.astype(mx.float32), copy=False)
    lat_a_np = np.array(lat_a.astype(mx.float32), copy=False)
    out_lat_path = Path(args.out_latents)
    save_safetensors_np({"video_latent": lat_v_np, "audio_latent": lat_a_np}, str(out_lat_path))

    vm_max = max([raw_pressure_max[0]] + [r["vm_pressure"] for r in step_logs])
    max_swap_d = max([swap_d0, swap_d_loaded] + [r["swap_delta_mb"] for r in step_logs])
    summary = {
        "ok": (not trip_msg) and vm_max < 4 and max_swap_d <= 4096.0 and out_lat_path.is_file(),
        "preset": args.preset,
        "taylor_mode": args.taylor_mode,
        "seconds": args.seconds,
        "num_frames_lat": vid_lat_t,
        "num_audio_tokens": aud_lat_len,
        "steps": args.steps,
        "nfe_total": nfe_total,
        "taylor_skipped_steps": taylor_skipped_steps,
        "shift": args.shift,
        "video_cfg": args.video_cfg,
        "audio_cfg": args.audio_cfg,
        "cfg_rescale": args.cfg_rescale,
        "audio_cfg_rescale": (args.cfg_rescale if args.audio_cfg_rescale is None else args.audio_cfg_rescale),
        "enable_cfg_cache": bool(args.enable_cfg_cache),
        "load_s": round(t_load, 2),
        "denoise_total_s": round(t_gen, 2),
        "mean_step_s": round(t_gen / max(1, args.steps), 2),
        "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
        "min_avail_seen_gib": round(wd.min_available_gib_seen or avail0, 2),
        "vm_pressure_max": vm_max,
        "vm_warn_count": warn_counter[0],
        "swap_delta_mb": round(max_swap_d, 2),
        "load_stats": load_stats,
        "out_latents": str(out_lat_path),
        "video_latent_shape": list(lat_v_np.shape),
        "audio_latent_shape": list(lat_a_np.shape),
        "step_logs": step_logs,
    }
    m_path = Path(args.out_metrics)
    m_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[generate] Saved latents -> {out_lat_path} & metrics -> {m_path} in {t_gen:.1f}s", flush=True)
    return 0 if summary["ok"] else 2


def cmd_decode(args: argparse.Namespace) -> int:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    mx.reset_peak_memory()

    lat_path = Path(args.latents)
    lats = load_safetensors_np(str(lat_path))
    lat_v_np = lats["video_latent"].astype(np.float32)
    lat_a_np = lats["audio_latent"].astype(np.float32)
    if lat_a_np.ndim == 3 and lat_a_np.shape[0] == 1:
        lat_a_2d = lat_a_np[0]
    else:
        lat_a_2d = lat_a_np

    # 1. Decode video with TurboVAED (isolated before AudioVAE)
    t0 = time.perf_counter()
    turbo = TurboVAED.from_config(TURBO_CFG_PATH)
    load_turbo_vaed_weights(turbo, TURBO_WEIGHTS_PATH, dtype=mx.bfloat16, strict=True)
    vid_mx = turbo.decode(mx.array(lat_v_np, dtype=mx.bfloat16), channels_first=True)
    mx.eval(vid_mx)
    t_vid = time.perf_counter() - t0
    vid_f32 = np.array(vid_mx.astype(mx.float32), copy=False)  # [1, 3, T_out, H, W]
    vid_u8 = (np.clip(vid_f32[0].transpose(1, 2, 3, 0) * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    vid_u8 = np.ascontiguousarray(vid_u8)
    t_out, h_out, w_out, _ = vid_u8.shape

    preview_paths: list[str] = []
    preview_indices = [0, t_out // 3, (2 * t_out) // 3, t_out - 1]
    seen_idx: set[int] = set()
    for f_idx in preview_indices:
        if f_idx in seen_idx:
            continue
        seen_idx.add(f_idx)
        p_path = OUTPUTS_DIR / f"{args.preview_prefix}_f{f_idx:03d}.png"
        Image.fromarray(vid_u8[f_idx]).save(str(p_path))
        preview_paths.append(str(p_path))
    print(f"[decode] TurboVAED decoded {vid_u8.shape} in {t_vid:.2f}s | saved {len(preview_paths)} PNGs", flush=True)
    del turbo, vid_mx, vid_f32
    mx.clear_cache()
    gc.collect()

    # 2. Decode & resample audio with AudioVAE
    t1 = time.perf_counter()
    aud = AudioVAE.from_model_config(AUDIO_CFG_PATH, include_encoder=False)
    load_audio_vae_weights(aud, AUDIO_WEIGHTS_PATH, dtype=mx.float32, strict=False)
    wav_44k_raw = aud.decode_and_resample(mx.array(lat_a_2d, dtype=mx.float32), 441.0 / 512.0, backend="mlx")
    raw_rms = float(np.sqrt(np.mean(wav_44k_raw * wav_44k_raw)))
    wav_44k_scaled = adaptive_volume_scaling(wav_44k_raw, target_rms_db=-31.0, max_gain_db=0.0)
    wav_44k_clipped = np.clip(np.asarray(wav_44k_scaled, dtype=np.float32), -1.0, 1.0)
    scaled_rms = float(np.sqrt(np.mean(wav_44k_clipped * wav_44k_clipped)))
    scaled_peak = float(np.max(np.abs(wav_44k_clipped)))
    t_aud = time.perf_counter() - t1

    wav_path = Path(args.out_wav) if args.out_wav else (OUTPUTS_DIR / "magi2_272p_mvp_audio.wav")
    pcm_i16 = np.ascontiguousarray((wav_44k_clipped * 32767.0).astype("<i2"))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(pcm_i16.tobytes())
    print(
        f"[decode] AudioVAE decoded {wav_44k_clipped.shape} @ 44100Hz in {t_aud:.2f}s "
        f"| raw_rms={raw_rms:.5f} scaled_rms={scaled_rms:.5f} peak={scaled_peak:.4f}",
        flush=True,
    )

    # 3. Mux raw RGB24 video + stereo WAV into MP4 via ffmpeg
    mp4_path = Path(args.out_mp4)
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
        "12.5",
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
    proc = subprocess.run(cmd, input=vid_u8.tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}):\n{proc.stderr.decode('utf-8', errors='replace')}")

    vid_std = float(np.std(vid_u8.astype(np.float32)))
    vid_clip_pct = float(np.mean((vid_u8 == 0) | (vid_u8 == 255)) * 100.0)
    aud_raw_rms_db = float(20.0 * np.log10(max(raw_rms, 1e-12)))
    out = {
        "ok": mp4_path.is_file() and mp4_path.stat().st_size > 0 and scaled_rms > 1e-4,
        "mp4_path": str(mp4_path),
        "mp4_bytes": mp4_path.stat().st_size,
        "wav_path": str(wav_path),
        "preview_pngs": preview_paths,
        "video_shape_thwc": list(vid_u8.shape),
        "video_uint8_std": round(vid_std, 3),
        "video_clip_pct": round(vid_clip_pct, 3),
        "video_decode_s": round(t_vid, 2),
        "audio_shape_lc": list(wav_44k_clipped.shape),
        "audio_raw_rms": round(raw_rms, 6),
        "audio_raw_rms_db": round(aud_raw_rms_db, 2),
        "audio_scaled_rms": round(scaled_rms, 6),
        "audio_peak": round(scaled_peak, 6),
        "audio_decode_s": round(t_aud, 2),
        "peak_mlx_gib": round(mx.get_peak_memory() / (1024**3), 3),
    }
    m_path = Path(args.out_metrics)
    m_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[decode] MP4 saved -> {mp4_path} ({mp4_path.stat().st_size/1024:.1f} KiB) | metrics -> {m_path}", flush=True)
    return 0 if out["ok"] else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="MAGI-2 Preview Local MLX MVP Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-vae", help="Gate 1: Verify TurboVAED & AudioVAE against golden_ref/vae_golden_ref.safetensors")
    sub.add_parser("verify-step0", help="Gate 2: Verify 40-layer NVFP4 DiT Step-0 vs golden_ref/step0_272p_golden_ref.safetensors")

    p_gen = sub.add_parser("generate", help="Gate 3a: Run multi-step 272p denoising to latents safetensors")
    p_gen.add_argument("--preset", choices=["dense", "quality", "balanced", "fast"], default="balanced")
    p_gen.add_argument("--taylor-mode", choices=["off", "o2_step_d05"], default="off")
    p_gen.add_argument("--seconds", type=float, default=10.0)
    p_gen.add_argument("--steps", type=int, default=30)
    p_gen.add_argument("--shift", type=float, default=7.0)
    p_gen.add_argument("--video-cfg", type=float, default=5.0)
    p_gen.add_argument("--audio-cfg", type=float, default=7.0)
    p_gen.add_argument("--cfg-rescale", type=float, default=0.0)
    p_gen.add_argument("--audio-cfg-rescale", type=float, default=None)
    p_gen.add_argument("--enable-cfg-cache", action="store_true")
    p_gen.add_argument("--checkpoint", default="")
    p_gen.add_argument("--out-latents", default=str(OUTPUTS_DIR / "magi2_272p_mvp_latents.safetensors"))
    p_gen.add_argument("--out-metrics", default=str(OUTPUTS_DIR / "generate_272p_mvp_metrics.json"))

    p_dec = sub.add_parser("decode", help="Gate 3b: Decode latents with TurboVAED + AudioVAE and mux MP4")
    p_dec.add_argument("--latents", default=str(OUTPUTS_DIR / "magi2_272p_mvp_latents.safetensors"))
    p_dec.add_argument("--out-mp4", default=str(OUTPUTS_DIR / "magi2_272p_mvp.mp4"))
    p_dec.add_argument("--preview-prefix", default="preview")
    p_dec.add_argument("--out-wav", default="")
    p_dec.add_argument("--out-metrics", default=str(OUTPUTS_DIR / "decode_272p_mvp_metrics.json"))

    args = ap.parse_args()
    if args.cmd == "verify-vae":
        return cmd_verify_vae(args)
    if args.cmd == "verify-step0":
        return cmd_verify_step0(args)
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "decode":
        return cmd_decode(args)
    raise ValueError(f"Unsupported command {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
