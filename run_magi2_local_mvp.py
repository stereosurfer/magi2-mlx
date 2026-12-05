#!/usr/bin/env python3
"""End-to-end local Apple Silicon MLX runner for MAGI-2 Preview (272p MVP).

Subcommands run as independent OS processes so 100% of unified RAM is freed
between heavy stages (`verify-vae`, `verify-step0`, `generate`, `decode`).
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import replace as dc_replace
import gc
import inspect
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

from magi2_accel_ext import (
    AppliedAdapterHandle,
    SelfBlockSparseKVSelector,
    SelfBlockSparseProfile,
    StepAwareSparseSchedule,
    apply_adapter,
)
from magi2_mlx import (
    AccelerationController,
    AudioRMSDriftGuard,
    BlockSparseProfile,
    CFGConfig,
    DEFAULT_NEGATIVE_PROMPT,
    FlowUniPCMultistepScheduler,
    I2VConditioner,
    LAYOUT_272P,
    LAYOUT_540P,
    Magi2Config,
    Magi2PreviewModel,
    MemoryGuardError,
    Qwen35StreamingEncoder,
    RuntimeMemoryWatchdog,
    SafetensorsStreamReader,
    ShardedNVFP4Loader,
    TokenLayout,
    audit_checkpoint_dir,
    combine_cfg_pair,
    normalize_prompt,
    precalculate_cfg,
    sample_memory,
)
from magi2_refiner_mlx import (
    Magi2RefinerConfig,
    Magi2RefinerModel,
    refine_latents,
)
from magi2_vae_mlx import (
    AudioVAE,
    TurboVAED,
    adaptive_volume_scaling,
    load_audio_vae_weights,
    load_turbo_vaed_weights,
)

GOLDEN_DIR = Path(os.environ.get("MAGI2_GOLDEN_DIR", str(BASE_DIR / "golden_ref")))
WEIGHTS_DIR = BASE_DIR / "weights"
OUTPUTS_DIR = BASE_DIR / "outputs"
ACCEL_PRESETS_PATH = BASE_DIR / "accel_lab" / "accel_presets.json"

VAE_GOLDEN_PATH = GOLDEN_DIR / "vae_golden_ref.safetensors"
STEP0_272P_GOLDEN_PATH = GOLDEN_DIR / "step0_272p_golden_ref.safetensors"
STEP0_540P_GOLDEN_PATH = GOLDEN_DIR / "step0_golden_ref.safetensors"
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


def _parse_local_radius(raw: str) -> tuple[int, int, int]:
    """Parse comma-separated 't,h,w' local self-block radius."""
    parts = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if len(parts) != 3 or any(p < 0 for p in parts):
        raise ValueError(f"Expected 3 non-negative ints 't,h,w' for --sparse-local-radius, got {raw!r}")
    return (parts[0], parts[1], parts[2])


def _build_sparse_profile(
    preset_name: str,
    resolution: str = "272p",
    *,
    sparse_mode: str = "legacy",
    warmup_steps: int = 6,
    total_steps: int = 40,
    local_radius: tuple[int, int, int] = (0, 1, 1),
) -> BlockSparseProfile | SelfBlockSparseProfile | None:
    key = preset_name.lower()
    if key == "dense":
        return None
    mapping = {"quality": "Quality", "balanced": "Balanced", "fast": "Fast"}
    if key not in mapping:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of dense, quality, balanced, fast")
    data = json.loads(ACCEL_PRESETS_PATH.read_text(encoding="utf-8"))
    policy = data["sparse_attention_presets"][mapping[key]]["policy"]
    layer_keep_fracs = {int(k): float(v["top_p"]) for k, v in policy["layer_overrides"].items()}
    res_q_tile = 4096 if resolution == "272p" else 2048
    res_eval_batch = 0 if resolution == "272p" else 2
    base_profile = BlockSparseProfile(
        block_grid=tuple(int(x) for x in policy["block_grid"]),
        keep_video_block_frac=float(
            np.mean([frac for l_idx, frac in layer_keep_fracs.items() if l_idx not in policy["dense_layers"]])
        ),
        always_keep_audio=bool(policy.get("always_keep_audio", True)),
        always_keep_text=bool(policy.get("always_keep_text", True)),
        dense_layers=tuple(int(i) for i in policy["dense_layers"]),
        q_tile=res_q_tile,
        q_sub_blk=int(policy.get("b_tok", 128)),
        eval_batch_tiles=res_eval_batch,
        target_video_recall=float(policy.get("min_vid_recall_target", 0.85)),
        layer_overrides=dict(policy["layer_overrides"]),
        layer_keep_fracs=layer_keep_fracs,
    )
    if sparse_mode == "legacy":
        return base_profile
    if sparse_mode == "self_block":
        schedule = StepAwareSparseSchedule(
            warmup_dense_steps=max(0, int(warmup_steps)),
            final_dense_steps=0,
            total_steps=max(1, int(total_steps)),
        )
        prof = SelfBlockSparseProfile.from_block_sparse_profile(
            base_profile,
            local_radius_thw=local_radius,
            q_tile=512,
            eval_batch_tiles=(4 if resolution == "272p" else 1),
            dense_always_queries=True,
            min_sparse_blocks=64,
            schedule=schedule,
        )
        prof.dense_layers = tuple(sorted(set(prof.dense_layers) | {0, 1, 38, 39}))
        return prof
    raise ValueError(f"Unknown sparse_mode {sparse_mode!r}; expected one of self_block, legacy")


def _install_sparse_profile(
    model: Magi2PreviewModel,
    profile: BlockSparseProfile | SelfBlockSparseProfile | None,
) -> None:
    """Attach legacy BlockSparseKVSelector or SelfBlockSparseKVSelector onto model."""
    if isinstance(profile, SelfBlockSparseProfile):
        model.sparse_profile = profile  # type: ignore[assignment]
        model.sparse_selector = SelfBlockSparseKVSelector(profile, schedule=profile.schedule)  # type: ignore[assignment]
    else:
        model.set_sparse_profile(profile)


ACCEL_PRESET_CHOICES: tuple[str, ...] = ("off", "quality", "balanced", "fast")


def resolve_accel_config(
    args_or_preset: argparse.Namespace | str,
    steps: int | None = None,
) -> dict[str, Any]:
    """Resolve `--accel-preset` + explicit Taylor/CFG-Cache flags into controller kwargs."""
    if isinstance(args_or_preset, str):
        preset = args_or_preset.lower()
        explicit_taylor_mode = "off"
        explicit_cfg_cache = False
        eff_steps = 40 if steps is None else int(steps)
    else:
        preset = str(getattr(args_or_preset, "accel_preset", "off")).lower()
        explicit_taylor_mode = str(getattr(args_or_preset, "taylor_mode", "off"))
        explicit_cfg_cache = bool(getattr(args_or_preset, "enable_cfg_cache", False))
        eff_steps = int(getattr(args_or_preset, "steps", 40) if steps is None else steps)

    if preset not in ACCEL_PRESET_CHOICES:
        raise ValueError(f"Unknown accel preset {preset!r}; expected one of {ACCEL_PRESET_CHOICES}")
    eff_steps = max(1, eff_steps)

    if preset == "off":
        use_o2_d05 = explicit_taylor_mode == "o2_step_d05"
        enable_cfg_cache = explicit_cfg_cache
        return {
            "accel_preset": "off",
            "taylor_mode": explicit_taylor_mode,
            "use_step_coord": use_o2_d05,
            "enable_taylor": use_o2_d05,
            "taylor_order": 2,
            "taylor_damping_o2": (0.5 if use_o2_d05 else 1.0),
            "taylor_audio_order": (1 if use_o2_d05 else 2),
            "taylor_warmup": (max(5, eff_steps // 6) if use_o2_d05 else 3),
            "taylor_skip_interval": 2,
            "tail_full_start": (max(eff_steps - 4, 0) if use_o2_d05 else None),
            "enable_cfg_cache": enable_cfg_cache,
            "cfg_cache_warmup": max(2, eff_steps // 5),
            "cfg_cache_interval": (4 if (use_o2_d05 and enable_cfg_cache) else 2),
        }

    if preset == "quality":
        warmup = max(6, eff_steps // 5)
        return {
            "accel_preset": "quality",
            "taylor_mode": "o2_step_d05",
            "use_step_coord": True,
            "enable_taylor": True,
            "taylor_order": 2,
            "taylor_damping_o2": 0.5,
            "taylor_audio_order": 1,
            "taylor_warmup": warmup,
            "taylor_skip_interval": 2,
            "tail_full_start": max(eff_steps - 6, 0),
            "enable_cfg_cache": explicit_cfg_cache,
            "cfg_cache_warmup": warmup,
            "cfg_cache_interval": 4,
        }

    if preset == "balanced":
        warmup = max(5, eff_steps // 6)
        return {
            "accel_preset": "balanced",
            "taylor_mode": "o2_step_d05",
            "use_step_coord": True,
            "enable_taylor": True,
            "taylor_order": 2,
            "taylor_damping_o2": 0.5,
            "taylor_audio_order": 1,
            "taylor_warmup": warmup,
            "taylor_skip_interval": 2,
            "tail_full_start": max(eff_steps - 6, 0),
            "enable_cfg_cache": True,
            "cfg_cache_warmup": warmup,
            "cfg_cache_interval": 4,
        }

    # preset == "fast"
    warmup = max(4, eff_steps // 8)
    return {
        "accel_preset": "fast",
        "taylor_mode": "o2_step_d05",
        "use_step_coord": True,
        "enable_taylor": True,
        "taylor_order": 2,
        "taylor_damping_o2": 0.5,
        "taylor_audio_order": 1,
        "taylor_warmup": warmup,
        "taylor_skip_interval": 3,
        "tail_full_start": max(eff_steps - 4, 0),
        "enable_cfg_cache": True,
        "cfg_cache_warmup": warmup,
        "cfg_cache_interval": 4,
    }


def build_accel_controller(
    args_or_preset: argparse.Namespace | str,
    steps: int | None = None,
    *,
    unguided: bool = False,
) -> AccelerationController:
    """Build an `AccelerationController` from an `--accel-preset` name or CLI args."""
    cfg = resolve_accel_config(args_or_preset, steps=steps)
    return AccelerationController(
        enable_taylor=cfg["enable_taylor"],
        taylor_order=cfg["taylor_order"],
        taylor_damping_o2=cfg["taylor_damping_o2"],
        taylor_audio_order=cfg["taylor_audio_order"],
        taylor_warmup=cfg["taylor_warmup"],
        taylor_skip_interval=cfg["taylor_skip_interval"],
        tail_full_start=cfg["tail_full_start"],
        enable_cfg_cache=cfg["enable_cfg_cache"],
        cfg_cache_warmup=cfg["cfg_cache_warmup"],
        cfg_cache_interval=cfg["cfg_cache_interval"],
        audio_guard=AudioRMSDriftGuard(),
        unguided=unguided,
    )


def _resolve_wan22_vae_weights(raw_path: str) -> Path:
    """Resolve and validate Wan2.2_VAE.pth weights path with actionable errors."""
    if raw_path:
        cand = Path(raw_path)
        if not cand.is_file():
            raise FileNotFoundError(
                f"Wan 2.2 VAE weights not found at {cand}. "
                "Provide a valid --wan22-vae-weights /path/to/Wan2.2_VAE.pth."
            )
        return cand
    for cand in (
        WEIGHTS_DIR / "ckpt" / "vae" / "Wan2.2_VAE.pth",
        WEIGHTS_DIR / "Wan2.2_VAE.pth",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "--i2v-image requires Wan 2.2 VAE weights (Wan2.2_VAE.pth). "
        "Pass --wan22-vae-weights /path/to/Wan2.2_VAE.pth "
        f"(or place it at {WEIGHTS_DIR / 'ckpt' / 'vae' / 'Wan2.2_VAE.pth'})."
    )


def _encode_i2v_image_lazy(
    image_path: Path,
    vae_weights_path: Path,
    *,
    height: int,
    width: int,
) -> mx.array:
    """Lazily import magi2_vae_mlx.wan22_encoder and encode RGB image to I2V latent."""
    import gc

    if not image_path.is_file():
        raise FileNotFoundError(f"--i2v-image file not found: {image_path}")
    if not vae_weights_path.is_file():
        raise FileNotFoundError(f"--wan22-vae-weights file not found: {vae_weights_path}")
    try:
        from magi2_vae_mlx.wan22_encoder import Wan22Encoder, encode_image_to_i2v_latent
    except ImportError as exc:
        raise RuntimeError(
            "magi2_vae_mlx.wan22_encoder is not available; "
            "ensure magi2_vae_mlx/wan22_encoder.py is installed or pass --i2v-latent instead."
        ) from exc

    encoder = Wan22Encoder.from_pretrained(vae_weights_path, dtype=mx.float32, strict=True)
    try:
        lat = encode_image_to_i2v_latent(
            encoder,
            str(image_path),
            height=int(height),
            width=int(width),
            output_float32=True,
        )
        mx.eval(lat)
    finally:
        del encoder
        mx.clear_cache()
        gc.collect()
    return lat.astype(mx.float32)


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


@contextlib.contextmanager
def _mlx_wired_guard(wired_limit_gib: float):
    """Pin MLX Metal residency set up to wired_limit_gib and restore on exit."""
    max_rec_bytes = int(mx.device_info().get("max_recommended_working_set_size", 0))
    wired_bytes = (
        min(int(round(wired_limit_gib * (1024**3))), max_rec_bytes)
        if (wired_limit_gib > 0 and max_rec_bytes > 0)
        else 0
    )
    prev_wired = mx.set_wired_limit(wired_bytes) if wired_bytes > 0 else 0
    try:
        yield
    finally:
        if wired_bytes > 0:
            mx.set_wired_limit(prev_wired)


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


def cmd_verify_step0(args: argparse.Namespace) -> int:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_limit_gib = float(getattr(args, "cache_limit_gib", 12.0))
    mx.set_cache_limit(int(round(cache_limit_gib * (1024**3))))
    resolution = getattr(args, "resolution", "272p")
    router_bias = getattr(args, "router_bias", "main")
    raw_chunk = int(getattr(args, "token_chunk", -1))
    token_chunk = (8192 if resolution == "540p" else None) if raw_chunk < 0 else (None if raw_chunk == 0 else raw_chunk)
    use_chunked_adapters = bool(getattr(args, "use_chunked_adapters", False)) or (resolution == "540p")
    step0_layout = LAYOUT_540P if resolution == "540p" else LAYOUT_272P
    golden_path = STEP0_540P_GOLDEN_PATH if resolution == "540p" else STEP0_272P_GOLDEN_PATH

    swap_start_mb = _read_swap_used_mb()
    warn_counter = [0]
    raw_pressure_max = [1]
    pressure0, avail0, swap_d0 = _check_vm_pressure_ok(
        "verify-step0-start", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], pressure0)
    dit_dir = _resolve_dit_preview_dir()

    cfg = Magi2Config(moe_chunk_tokens=16384)
    audit = audit_checkpoint_dir(dit_dir, config=cfg)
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
    wired_limit_gib = float(getattr(args, "wired_limit_gib", 92.0))
    mx.reset_peak_memory()
    wd_probe = _make_watchdog_probe(
        swap_start_mb=swap_start_mb,
        max_swap_delta_mb=4096.0,
        allow_warn_avail_gib=20.0,
        raw_pressure_max=raw_pressure_max,
        warn_counter=warn_counter,
    )

    with _mlx_wired_guard(wired_limit_gib), RuntimeMemoryWatchdog(
        on_trip=_hard_abort_watchdog,
        label=f"verify-step0-{resolution}",
        min_available_gib=16.0,
        interval_s=0.5,
        probe=wd_probe,
    ) as wd:
        t_load0 = time.perf_counter()
        model = Magi2PreviewModel.empty_for_load(cfg, sparse_profile=None, dtype=mx.bfloat16)
        loader = ShardedNVFP4Loader(
            dit_dir,
            config=cfg,
            router_bias_source=router_bias,
            preserve_high_outlier_precision=True,
        )
        load_stats = loader.load_into(model, clear_cache_per_layer=True)
        t_load = time.perf_counter() - t_load0
        pressure_loaded, avail_loaded, swap_d_loaded = _check_vm_pressure_ok(
            "verify-step0-loaded", swap_start_mb=swap_start_mb, warn_counter=warn_counter
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], pressure_loaded)
        print(
            f"[verify-step0] Model loaded in {t_load:.1f}s ({resolution}, router_bias={router_bias}) "
            f"| mlx_active={mx.get_active_memory()/2**30:.2f} GiB | avail={avail_loaded:.2f} GiB | stats={load_stats}",
            flush=True,
        )

        ref = _load_st_mx(golden_path)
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
            layout=step0_layout,
            use_sparse=False,
            token_chunk=token_chunk,
            use_chunked_adapters=use_chunked_adapters,
            eval_per_layer=True,
            capture_dict=cap_cond,
            capture_layers=(0, 2, 20, 39),
            capture_tokens=384,
        )
        mx.eval(pv_c, pa_c, *cap_cond.values())
        t_fc = time.perf_counter() - t_fc0
        if trip_msg:
            raise MemoryGuardError(trip_msg[0])

        cap_uncond: dict[str, mx.array] = {}
        t_fu0 = time.perf_counter()
        pv_u, pa_u = model(
            lat_init,
            aud_init,
            txt_uncond,
            t_step=t0,
            layout=step0_layout,
            use_sparse=False,
            token_chunk=token_chunk,
            use_chunked_adapters=use_chunked_adapters,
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
        v_cfgs, a_cfgs = precalculate_cfg(v_sched.timesteps, step0_layout.num_frames_lat, cfg_conf)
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
        "resolution": resolution,
        "router_bias_source": router_bias,
        "token_chunk": token_chunk,
        "use_chunked_adapters": use_chunked_adapters,
        "checkpoint_dir": str(dit_dir),
        "cache_limit_gib": cache_limit_gib,
        "wired_limit_gib": wired_limit_gib,
        "load_s": round(t_load, 2),
        "cond_fwd_s": round(t_fc, 2),
        "uncond_fwd_s": round(t_fu, 2),
        "warm_step_est_s": round(2.0 * t_fu, 2),
        "step0_fwd_total_s": round(t_fc + t_fu, 2),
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
    out_metrics = getattr(args, "out_metrics", "")
    metrics_path = Path(out_metrics) if out_metrics else (OUTPUTS_DIR / f"verify_step0_{resolution}_metrics.json")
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
    cache_limit_gib = float(getattr(args, "cache_limit_gib", 12.0))
    mx.set_cache_limit(int(round(cache_limit_gib * (1024**3))))
    swap_start_mb = _read_swap_used_mb()
    warn_counter = [0]
    raw_pressure_max = [1]
    p0, avail0, swap_d0 = _check_vm_pressure_ok(
        "generate-start", swap_start_mb=swap_start_mb, warn_counter=warn_counter
    )
    raw_pressure_max[0] = max(raw_pressure_max[0], p0)
    dit_dir = _resolve_dit_preview_dir()
    resolution = getattr(args, "resolution", "272p")
    router_bias = getattr(args, "router_bias", "ema")
    raw_chunk = int(getattr(args, "token_chunk", -1))
    token_chunk = (8192 if resolution == "540p" else None) if raw_chunk < 0 else (None if raw_chunk == 0 else raw_chunk)
    use_chunked_adapters = bool(getattr(args, "use_chunked_adapters", False)) or (resolution == "540p")
    use_forward_pair = bool(getattr(args, "forward_pair", False))
    wired_limit_gib = float(getattr(args, "wired_limit_gib", 92.0))
    min_avail_gib = float(getattr(args, "min_avail_gib", 16.0))
    sparse_mode = getattr(args, "sparse_mode", "self_block")
    sparse_warmup_steps = int(getattr(args, "sparse_warmup_steps", 6))
    sparse_local_radius = _parse_local_radius(getattr(args, "sparse_local_radius", "0,1,1"))
    lora_adapter_path = getattr(args, "lora_adapter", "")
    lora_scale = float(getattr(args, "lora_scale", 1.0))
    lora_native_blend = float(getattr(args, "lora_native_blend", 1.0))
    profile = _build_sparse_profile(
        args.preset,
        resolution=resolution,
        sparse_mode=sparse_mode,
        warmup_steps=sparse_warmup_steps,
        total_steps=args.steps,
        local_radius=sparse_local_radius,
    )
    cfg = Magi2Config(moe_chunk_tokens=16384)
    trip_msg: list[str] = []
    wd_probe = _make_watchdog_probe(
        swap_start_mb=swap_start_mb,
        max_swap_delta_mb=4096.0,
        allow_warn_avail_gib=max(min_avail_gib + 4.0, 14.0),
        raw_pressure_max=raw_pressure_max,
        warn_counter=warn_counter,
    )

    prompt_str = getattr(args, "prompt", "")
    prompt_file_str = getattr(args, "prompt_file", "")
    save_te_str = getattr(args, "save_text_embeds", "")
    if prompt_str and prompt_file_str:
        raise ValueError("Specify at most one of --prompt or --prompt-file")
    if prompt_file_str:
        pf = Path(prompt_file_str)
        if not pf.is_file():
            raise FileNotFoundError(f"--prompt-file not found: {pf}")
        prompt_str = pf.read_text(encoding="utf-8")
    neg_prompt_str = getattr(args, "negative_prompt", "") or DEFAULT_NEGATIVE_PROMPT
    text_enc_dir = getattr(args, "text_encoder_dir", "")
    i2v_latent_path = getattr(args, "i2v_latent", "")
    i2v_image_path = getattr(args, "i2v_image", "")
    wan22_vae_weights = getattr(args, "wan22_vae_weights", "")
    i2v_normalize = bool(getattr(args, "i2v_normalize", False))
    if i2v_image_path and i2v_latent_path:
        raise ValueError("Specify at most one of --i2v-image or --i2v-latent")
    if lora_adapter_path and not Path(lora_adapter_path).is_file():
        raise FileNotFoundError(f"--lora-adapter file not found: {lora_adapter_path}")

    pre_encoded_img_lat: mx.array | None = None
    if i2v_image_path:
        vae_weights_path = _resolve_wan22_vae_weights(wan22_vae_weights)
        base_layout_pre = cfg.layouts[resolution]
        pre_encoded_img_lat = _encode_i2v_image_lazy(
            Path(i2v_image_path),
            vae_weights_path,
            height=base_layout_pre.height,
            width=base_layout_pre.width,
        )
        mx.eval(pre_encoded_img_lat)
        mx.clear_cache()
        gc.collect()

    mx.reset_peak_memory()
    with _mlx_wired_guard(wired_limit_gib), RuntimeMemoryWatchdog(
        on_trip=_hard_abort_watchdog,
        label=f"generate-{resolution}",
        min_available_gib=min_avail_gib,
        interval_s=0.5,
        probe=wd_probe,
    ) as wd:
        if prompt_str:
            if not text_enc_dir:
                raise ValueError("--prompt/--prompt-file requires --text-encoder-dir pointing to Qwen3.5 text_encoder weights")
            enc = Qwen35StreamingEncoder(text_enc_dir, window=2)
            try:
                txt_cond = enc.encode(normalize_prompt(prompt_str)).astype(mx.float32)
                txt_uncond = enc.encode(normalize_prompt(neg_prompt_str)).astype(mx.float32)
                mx.eval(txt_cond, txt_uncond)
            finally:
                enc.close()
            if save_te_str:
                save_te_path = Path(save_te_str)
                save_te_path.parent.mkdir(parents=True, exist_ok=True)
                mx.save_safetensors(
                    str(save_te_path),
                    {
                        "text_embed_cond": txt_cond[None, :, :].astype(mx.bfloat16),
                        "text_embed_uncond": txt_uncond[None, :, :].astype(mx.bfloat16),
                    },
                )
            mx.clear_cache()
        else:
            te_path = Path(getattr(args, "text_embeds", "") or TEXT_EMBEDS_PATH)
            txt = _load_st_mx(te_path, keys=["text_embed_cond", "text_embed_uncond"])
            txt_cond = txt["text_embed_cond"].astype(mx.float32)
            txt_uncond = txt["text_embed_uncond"].astype(mx.float32)

        t_load0 = time.perf_counter()
        model = Magi2PreviewModel.empty_for_load(cfg, sparse_profile=None, dtype=mx.bfloat16)
        loader = ShardedNVFP4Loader(
            dit_dir,
            config=cfg,
            router_bias_source=router_bias,
            preserve_high_outlier_precision=True,
        )
        load_stats = loader.load_into(model, clear_cache_per_layer=True)
        _install_sparse_profile(model, profile)
        adapter_handle: AppliedAdapterHandle | None = None
        if lora_adapter_path:
            adapter_handle = apply_adapter(
                model,
                lora_adapter_path,
                alpha_scale=lora_scale,
                native_blend=lora_native_blend,
                retain_base_snapshot=False,
            )
            print(f"[generate] Applied LoRA adapter: {adapter_handle.summary()}", flush=True)
        t_load = time.perf_counter() - t_load0
        p_loaded, avail_loaded, swap_d_loaded = _check_vm_pressure_ok(
            "generate-loaded",
            min_avail_gib=min_avail_gib,
            allow_warn_avail_gib=max(min_avail_gib + 4.0, 14.0),
            swap_start_mb=swap_start_mb,
            warn_counter=warn_counter,
        )
        raw_pressure_max[0] = max(raw_pressure_max[0], p_loaded)
        print(
            f"[generate] Loaded 40L NVFP4 in {t_load:.1f}s ({resolution}, router_bias={router_bias}) | preset={args.preset} "
            f"sparse_mode={sparse_mode} | steps={args.steps} | active={mx.get_active_memory()/2**30:.2f} GiB | avail={avail_loaded:.2f} GiB",
            flush=True,
        )

        # Precompute text tokens through PreAdapter once and release 5120x12288 projection (~250 MB)
        text_rows_cond = model.pre_adapter.embed_text_once(txt_cond)
        text_rows_uncond = model.pre_adapter.embed_text_once(txt_uncond)
        mx.eval(text_rows_cond, text_rows_uncond)
        model.pre_adapter.release_text_embedder()
        del txt_cond, txt_uncond
        mx.clear_cache()

        vid_lat_t = (round(args.seconds * 25.0) - 1) // 8 + 1
        aud_lat_len = round(args.seconds * 25.0)
        if vid_lat_t <= 0 or vid_lat_t > 32 or aud_lat_len <= 0 or aud_lat_len > 250:
            raise ValueError(f"--seconds {args.seconds} out of range for {resolution} golden_ref slices (T={vid_lat_t}, A={aud_lat_len})")
        base_layout = cfg.layouts[resolution]
        gen_layout = TokenLayout(
            name=f"{base_layout.name}_{args.seconds:g}s",
            width=base_layout.width,
            height=base_layout.height,
            num_frames_lat=vid_lat_t,
            lat_h=base_layout.lat_h,
            lat_w=base_layout.lat_w,
            num_audio_tokens=aud_lat_len,
            block_grid=base_layout.block_grid,
        )

        golden_path = STEP0_540P_GOLDEN_PATH if resolution == "540p" else STEP0_272P_GOLDEN_PATH
        ref = _load_st_mx(golden_path, keys=["latent_init", "audio_latent_init"])
        lat_v = ref["latent_init"][:, :, :vid_lat_t, :, :].astype(mx.float32)
        lat_a = ref["audio_latent_init"][:, :aud_lat_len, :].astype(mx.float32)

        i2v_cond: I2VConditioner | None = None
        img_lat: mx.array | None = pre_encoded_img_lat
        if i2v_latent_path:
            i2v_dict = _load_st_mx(Path(i2v_latent_path))
            lat_key = next((k for k in ("img_latent", "latent", "first_frame_latent") if k in i2v_dict), next(iter(i2v_dict)))
            img_lat = i2v_dict[lat_key].astype(mx.float32)
        if img_lat is not None:
            i2v_cond = I2VConditioner(layout=gen_layout)
            lat_v = i2v_cond.inject_first_frame_latent(lat_v, img_lat, normalize=i2v_normalize)
            mx.eval(lat_v)
        print(
            f"[generate] Geometry {gen_layout.name}: video_lat={tuple(lat_v.shape)} ({gen_layout.num_video_tokens} tok) "
            f"audio_lat={tuple(lat_a.shape)} token_chunk={token_chunk} chunked_adapters={use_chunked_adapters} i2v={i2v_cond is not None}",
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

        is_unguided = (
            abs(float(args.video_cfg) - 1.0) <= 1e-6
            and abs(float(args.audio_cfg) - 1.0) <= 1e-6
        )
        accel_cfg = resolve_accel_config(args, steps=args.steps)
        ctrl = build_accel_controller(args, steps=args.steps, unguided=is_unguided)
        use_sparse = profile is not None
        step_logs: list[dict[str, Any]] = []
        nfe_total = 0
        taylor_skipped_steps = 0
        cfg_cache_steps = 0
        aud_guard_clamped_count = 0
        aud_guard_force_refresh_count = 0
        t_gen0 = time.perf_counter()

        for s_idx in range(args.steps):
            if trip_msg:
                raise MemoryGuardError(trip_msg[0])
            ts0 = time.perf_counter()
            if isinstance(model.sparse_selector, SelfBlockSparseKVSelector):
                model.sparse_selector.set_step(s_idx, total_steps=args.steps)
            t_step = float(v_sched.timesteps[s_idx])
            t_norm = t_step / float(cfg.num_train_timesteps)
            sigma_cur = float(v_sched.sigmas[s_idx])
            plan = ctrl.plan_step(s_idx)

            v_ft_c = i2v_cond.build_frame_timesteps(vid_lat_t, t_norm, is_uncond=False) if i2v_cond is not None else None
            v_ft_u = i2v_cond.build_frame_timesteps(vid_lat_t, t_norm, is_uncond=True) if i2v_cond is not None else None

            pv_c: mx.array | None = None
            pa_c: mx.array | None = None
            pv_u: mx.array | None = None
            pa_u: mx.array | None = None
            if plan.run_cond and plan.run_uncond and use_forward_pair:
                (pv_c, pa_c), (pv_u, pa_u) = model.forward_pair(
                    lat_v,
                    lat_a,
                    precomputed_text_rows_cond=text_rows_cond,
                    precomputed_text_rows_uncond=text_rows_uncond,
                    t_step=t_step,
                    layout=gen_layout,
                    video_frame_t_norm=v_ft_c,
                    video_frame_t_norm_uncond=v_ft_u,
                    use_sparse=use_sparse,
                    token_chunk=token_chunk,
                    use_chunked_adapters=use_chunked_adapters,
                    eval_per_layer=True,
                )
                mx.eval(pv_c, pa_c, pv_u, pa_u)
            else:
                if plan.run_cond:
                    pv_c, pa_c = model(
                        lat_v,
                        lat_a,
                        None,
                        t_step=t_step,
                        layout=gen_layout,
                        use_sparse=use_sparse,
                        token_chunk=token_chunk,
                        precomputed_text_rows=text_rows_cond,
                        video_frame_t_norm=v_ft_c,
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
                        layout=gen_layout,
                        use_sparse=use_sparse,
                        token_chunk=token_chunk,
                        precomputed_text_rows=text_rows_uncond,
                        video_frame_t_norm=v_ft_u,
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
                cfg_rescale=args.cfg_rescale,
                audio_cfg_rescale=args.audio_cfg_rescale,
            )
            if aud_rep.clamped:
                aud_guard_clamped_count += 1
            if aud_rep.force_refresh:
                aud_guard_force_refresh_count += 1
            lat_v = v_sched.step(v_cfg_v, s_idx, lat_v)
            if i2v_cond is not None and img_lat is not None:
                lat_v = i2v_cond.clamp_after_step(lat_v, img_lat, lock_branch=True, normalize=i2v_normalize)
            lat_a = a_sched.step(v_cfg_a, s_idx, lat_a)
            mx.eval(lat_v, lat_a)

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
                f"step-{s_idx}",
                min_avail_gib=min_avail_gib,
                allow_warn_avail_gib=max(min_avail_gib + 4.0, 14.0),
                swap_start_mb=swap_start_mb,
                warn_counter=warn_counter,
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
                "aud_guard_force_refresh": bool(aud_rep.force_refresh),
            }
            step_logs.append(rec)
            print(
                f"[step {s_idx+1:02d}/{args.steps}] t={t_step:5.1f} mode={plan.mode:15s} dt={dt_s:5.2f}s "
                f"| v_rms={v_rms:.4f} a_rms={a_rms:.4f} | act={act_g:.1f}G peak={peak_g:.1f}G avail={avail_cur:.1f}G",
                flush=True,
            )

        t_gen = time.perf_counter() - t_gen0

    lat_v_np = np.array(lat_v.astype(mx.float32), copy=False)
    lat_a_np = np.array(lat_a.astype(mx.float32), copy=False)
    out_lat_path = Path(args.out_latents)
    out_lat_path.parent.mkdir(parents=True, exist_ok=True)
    save_safetensors_np({"video_latent": lat_v_np, "audio_latent": lat_a_np}, str(out_lat_path))

    vm_max = max([raw_pressure_max[0]] + [r["vm_pressure"] for r in step_logs])
    max_swap_d = max([swap_d0, swap_d_loaded] + [r["swap_delta_mb"] for r in step_logs])
    summary = {
        "ok": (not trip_msg) and vm_max < 4 and max_swap_d <= 4096.0 and out_lat_path.is_file(),
        "cache_limit_gib": cache_limit_gib,
        "wired_limit_gib": wired_limit_gib,
        "resolution": resolution,
        "router_bias_source": router_bias,
        "token_chunk": token_chunk,
        "use_chunked_adapters": use_chunked_adapters,
        "use_forward_pair": use_forward_pair,
        "i2v_enabled": i2v_cond is not None,
        "i2v_source": ("image" if i2v_image_path else ("latent" if i2v_latent_path else None)),
        "preset": args.preset,
        "sparse_mode": sparse_mode,
        "sparse_warmup_steps": sparse_warmup_steps,
        "sparse_local_radius": list(sparse_local_radius),
        "lora_adapter": (adapter_handle.summary() if adapter_handle is not None else None),
        "unguided": is_unguided,
        "text_embeds_source": (
            "live_prompt" if prompt_str else str(Path(getattr(args, "text_embeds", "") or TEXT_EMBEDS_PATH))
        ),
        "accel_preset": accel_cfg["accel_preset"],
        "taylor_mode": accel_cfg["taylor_mode"],
        "seconds": args.seconds,
        "num_frames_lat": vid_lat_t,
        "num_audio_tokens": aud_lat_len,
        "steps": args.steps,
        "nfe_total": nfe_total,
        "nfe_speedup_vs_full": round((2.0 * args.steps) / max(1, nfe_total), 4),
        "taylor_skipped_steps": taylor_skipped_steps,
        "cfg_cache_steps": cfg_cache_steps,
        "aud_guard_clamped_count": aud_guard_clamped_count,
        "aud_guard_force_refresh_count": aud_guard_force_refresh_count,
        "shift": args.shift,
        "video_cfg": args.video_cfg,
        "audio_cfg": args.audio_cfg,
        "cfg_rescale": args.cfg_rescale,
        "audio_cfg_rescale": (args.cfg_rescale if args.audio_cfg_rescale is None else args.audio_cfg_rescale),
        "enable_cfg_cache": bool(accel_cfg["enable_cfg_cache"]),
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
    m_path.parent.mkdir(parents=True, exist_ok=True)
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
        p_path.parent.mkdir(parents=True, exist_ok=True)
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
    wav_path.parent.mkdir(parents=True, exist_ok=True)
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
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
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
    m_path.parent.mkdir(parents=True, exist_ok=True)
    m_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[decode] MP4 saved -> {mp4_path} ({mp4_path.stat().st_size/1024:.1f} KiB) | metrics -> {m_path}", flush=True)
    return 0 if out["ok"] else 2


def _load_latent_file(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load (video_latent, optional audio_latent) from .safetensors or .npz."""
    if not path.is_file():
        raise FileNotFoundError(f"Input latent file not found: {path}")
    if path.suffix == ".npz":
        data = dict(np.load(str(path)))
    elif path.suffix == ".safetensors":
        data = load_safetensors_np(str(path))
    else:
        raise ValueError(
            f"--input-video expects a .safetensors or .npz preview latent file, got {path.suffix!r} ({path})."
        )
    v_key = next((k for k in ("video_latent", "latent", "latent_video") if k in data), None)
    if v_key is None:
        raise KeyError(f"No video_latent key found in {path}; keys={sorted(data.keys())}")
    a_key = next((k for k in ("audio_latent", "latent_audio") if k in data), None)
    return data[v_key].astype(np.float32), (data[a_key].astype(np.float32) if a_key else None)


def _save_refined_latents(path: Path, lat_v_np: np.ndarray, lat_a_np: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".npz":
        np.savez(str(path), video_latent=lat_v_np, audio_latent=lat_a_np)
    else:
        save_safetensors_np({"video_latent": lat_v_np, "audio_latent": lat_a_np}, str(path))


def cmd_refine(args: argparse.Namespace) -> int:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    mx.reset_peak_memory()
    t0 = time.perf_counter()

    if args.dry_run_synthetic:
        cfg = Magi2RefinerConfig.miniature()
        cfg = dc_replace(
            cfg,
            steps=int(args.steps),
            shift=float(args.shift),
            noise_value=int(args.noise_value),
            video_txt_guidance_scale=float(args.cfg_scale),
            audio_txt_guidance_scale=float(args.audio_cfg_scale),
        )
        model = Magi2RefinerModel(cfg, compute_dtype=mx.bfloat16)
        mx.eval(model.parameters())

        mx.random.seed(0)
        preview_lat = mx.random.normal((1, cfg.video_in_channels, 2, 4, 4), dtype=mx.float32) * 0.5
        context = mx.random.normal((1, 4, cfg.text_in_channels), dtype=mx.float32) * 0.2
        context_null = mx.random.normal((1, 4, cfg.text_in_channels), dtype=mx.float32) * 0.2
        ref_w = 8 * cfg.vae_stride[2]
        ref_h = 8 * cfg.vae_stride[1]

        t_ref0 = time.perf_counter()
        lat_v_out, lat_a_out = refine_latents(
            model,
            cfg,
            preview_lat,
            context,
            context_null,
            ref_w,
            ref_h,
            steps=args.steps,
            shift=args.shift,
            noise_value=args.noise_value,
            chunk_blocks=args.chunk_blocks,
        )
        mx.eval(lat_v_out, lat_a_out)
        t_ref = time.perf_counter() - t_ref0
        _check_finite(lat_v_out, "refine_synthetic_video")

        lat_v_np = np.array(lat_v_out.astype(mx.float32), copy=False)
        lat_a_np = np.array(lat_a_out.astype(mx.float32), copy=False)
        out_path = Path(args.output) if args.output else (OUTPUTS_DIR / "refine_synthetic_latents.safetensors")
        _save_refined_latents(out_path, lat_v_np, lat_a_np)
        peak_gib = mx.get_peak_memory() / (1024**3)
        out = {
            "ok": out_path.is_file() and peak_gib < 1.0,
            "mode": "dry_run_synthetic",
            "steps": int(args.steps),
            "cfg_scale": float(args.cfg_scale),
            "audio_cfg_scale": float(args.audio_cfg_scale),
            "shift": float(args.shift),
            "noise_value": int(args.noise_value),
            "input_shape": list(preview_lat.shape),
            "output_video_latent_shape": list(lat_v_np.shape),
            "output_audio_latent_shape": list(lat_a_np.shape),
            "refine_s": round(t_ref, 3),
            "total_s": round(time.perf_counter() - t0, 3),
            "peak_mlx_gib": round(peak_gib, 4),
            "out_path": str(out_path),
        }
        m_path = Path(args.out_metrics) if args.out_metrics else (OUTPUTS_DIR / "refine_synthetic_metrics.json")
        m_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(
            f"[refine:synthetic] steps={args.steps} out={list(lat_v_np.shape)} "
            f"refine_s={t_ref:.3f}s peak={peak_gib:.4f} GiB -> {out_path}",
            flush=True,
        )
        return 0 if out["ok"] else 2

    if not args.weights:
        raise ValueError("--weights is required unless --dry-run-synthetic is set")
    if not args.input_video:
        raise ValueError("--input-video is required unless --dry-run-synthetic is set")
    weights_dir = Path(args.weights)
    if not weights_dir.is_dir():
        raise FileNotFoundError(f"Refiner weights directory not found: {weights_dir}")

    cache_limit_gib = float(getattr(args, "cache_limit_gib", 12.0))
    wired_limit_gib = float(getattr(args, "wired_limit_gib", 92.0))
    mx.set_cache_limit(int(round(cache_limit_gib * (1024**3))))

    cfg = Magi2RefinerConfig.from_json(args.config_json) if args.config_json else Magi2RefinerConfig()
    cfg = dc_replace(
        cfg,
        steps=int(args.steps),
        shift=float(args.shift),
        noise_value=int(args.noise_value),
        video_txt_guidance_scale=float(args.cfg_scale),
        audio_txt_guidance_scale=float(args.audio_cfg_scale),
    )

    lat_v_in_np, lat_a_in_np = _load_latent_file(Path(args.input_video))
    txt_path = Path(args.text_embeds) if args.text_embeds else TEXT_EMBEDS_PATH
    txt = _load_st_mx(txt_path, keys=["text_embed_cond", "text_embed_uncond"])
    context = txt["text_embed_cond"].astype(mx.float32)
    context_null = txt["text_embed_uncond"].astype(mx.float32)

    with _mlx_wired_guard(wired_limit_gib):
        t_load0 = time.perf_counter()
        model = Magi2RefinerModel(cfg, compute_dtype=mx.bfloat16)
        load_stats = model.load_from_safetensors_dir(weights_dir, strict=True)
        t_load = time.perf_counter() - t_load0

        t_ref0 = time.perf_counter()
        lat_v_out, lat_a_out = refine_latents(
            model,
            cfg,
            mx.array(lat_v_in_np, dtype=mx.float32),
            context,
            context_null,
            int(args.width),
            int(args.height),
            latent_audio=(mx.array(lat_a_in_np, dtype=mx.float32) if lat_a_in_np is not None else None),
            steps=args.steps,
            shift=args.shift,
            noise_value=args.noise_value,
            chunk_blocks=args.chunk_blocks,
        )
        mx.eval(lat_v_out, lat_a_out)
        t_ref = time.perf_counter() - t_ref0

    _check_finite(lat_v_out, "refine_video")
    lat_v_np = np.array(lat_v_out.astype(mx.float32), copy=False)
    lat_a_np = np.array(lat_a_out.astype(mx.float32), copy=False)
    out_path = Path(args.output) if args.output else (OUTPUTS_DIR / "refine_output_latents.safetensors")
    _save_refined_latents(out_path, lat_v_np, lat_a_np)
    peak_gib = mx.get_peak_memory() / (1024**3)
    out = {
        "ok": out_path.is_file(),
        "mode": "real",
        "weights_dir": str(weights_dir),
        "load_s": round(t_load, 2),
        "refine_s": round(t_ref, 2),
        "steps": int(args.steps),
        "cfg_scale": float(args.cfg_scale),
        "audio_cfg_scale": float(args.audio_cfg_scale),
        "width": int(args.width),
        "height": int(args.height),
        "load_stats": load_stats,
        "output_video_latent_shape": list(lat_v_np.shape),
        "output_audio_latent_shape": list(lat_a_np.shape),
        "peak_mlx_gib": round(peak_gib, 3),
        "out_path": str(out_path),
    }
    m_path = Path(args.out_metrics) if args.out_metrics else (OUTPUTS_DIR / "refine_metrics.json")
    m_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[refine] Saved refined latents -> {out_path} in {t_ref:.2f}s | peak={peak_gib:.2f} GiB", flush=True)
    return 0 if out["ok"] else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="MAGI-2 Preview Local MLX MVP Runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("verify-vae", help="Gate 1: Verify TurboVAED & AudioVAE against golden_ref/vae_golden_ref.safetensors")

    p_s0 = sub.add_parser("verify-step0", help="Gate 2: Verify 40-layer NVFP4 DiT Step-0 vs golden_ref")
    p_s0.add_argument("--resolution", choices=["272p", "540p"], default="272p")
    p_s0.add_argument("--router-bias", choices=["main", "ema"], default="main")
    p_s0.add_argument("--token-chunk", type=int, default=-1, help="-1=auto (None for 272p, 8192 for 540p), 0=disabled")
    p_s0.add_argument("--use-chunked-adapters", action="store_true")
    p_s0.add_argument("--cache-limit-gib", type=float, default=12.0)
    p_s0.add_argument("--wired-limit-gib", type=float, default=92.0, help="Pin Metal residency set limit in GiB (0=disabled)")
    p_s0.add_argument("--out-metrics", default="")

    p_gen = sub.add_parser("generate", help="Gate 3a: Run multi-step denoising to latents safetensors")
    p_gen.add_argument("--resolution", choices=["272p", "540p"], default="272p")
    p_gen.add_argument("--router-bias", choices=["main", "ema"], default="ema")
    p_gen.add_argument("--token-chunk", type=int, default=-1, help="-1=auto (None for 272p, 8192 for 540p), 0=disabled")
    p_gen.add_argument("--use-chunked-adapters", action="store_true")
    p_gen.add_argument("--cache-limit-gib", type=float, default=12.0)
    p_gen.add_argument("--wired-limit-gib", type=float, default=92.0, help="Pin Metal residency set limit in GiB (0=disabled)")
    p_gen.add_argument("--min-avail-gib", type=float, default=16.0, help="Runtime watchdog minimum available RAM floor in GiB")
    p_gen.add_argument("--forward-pair", action="store_true", help="Run cond/uncond paired per layer (best for SSD streaming; sequential is faster when full-resident)")
    p_gen.add_argument("--prompt", default="", help="Live text prompt (requires --text-encoder-dir)")
    p_gen.add_argument("--prompt-file", default="", help="Path to UTF-8 text or structured JSON prompt file (requires --text-encoder-dir)")
    p_gen.add_argument("--text-embeds", default="", help="Optional .safetensors path with precomputed text_embed_cond/text_embed_uncond")
    p_gen.add_argument("--save-text-embeds", default="", help="Optional .safetensors path to save BF16 text_embed_cond/text_embed_uncond for downstream Refiner reuse")
    p_gen.add_argument("--negative-prompt", default="", help="Negative prompt (defaults to DEFAULT_NEGATIVE_PROMPT)")
    p_gen.add_argument("--text-encoder-dir", default="", help="Path to Qwen3.5 text_encoder weights dir")
    p_gen.add_argument("--i2v-latent", default="", help="Path to safetensors with pre-encoded first-frame Wan2.2 latent [1,48,1,H,W]")
    p_gen.add_argument("--i2v-image", default="", help="Path to input image for lazy Wan2.2 VAE I2V conditioning")
    p_gen.add_argument("--wan22-vae-weights", default="", help="Path to Wan2.2_VAE.pth weights (used with --i2v-image)")
    p_gen.add_argument("--i2v-normalize", action="store_true", help="Apply Wan2.2 per-channel mean/std normalization to I2V latent")
    p_gen.add_argument("--preset", choices=["dense", "quality", "balanced", "fast"], default="balanced")
    p_gen.add_argument("--sparse-mode", choices=["self_block", "legacy"], default="self_block")
    p_gen.add_argument("--sparse-warmup-steps", type=int, default=6)
    p_gen.add_argument("--sparse-local-radius", default="0,1,1", help="Comma-separated 't,h,w' mandatory local radius for self_block sparse attention")
    p_gen.add_argument("--lora-adapter", default="", help="Optional path to magi2-adapter-v1 .safetensors LoRA/native adapter")
    p_gen.add_argument("--lora-scale", type=float, default=1.0, help="Runtime LoRA multiplier (default: 1.0)")
    p_gen.add_argument("--lora-native-blend", type=float, default=1.0, help="Runtime blend factor for native parameter overrides (default: 1.0)")
    p_gen.add_argument(
        "--accel-preset",
        choices=["off", "quality", "balanced", "fast"],
        default="off",
        help="Zero-training TaylorSeer + CFG-Cache + AudioRMSDriftGuard preset",
    )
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

    p_ref = sub.add_parser("refine", help="Run 30-layer MAGI-2 Refiner super-resolution DiT (or --dry-run-synthetic)")
    p_ref.add_argument("--dry-run-synthetic", action="store_true", help="Run miniature <1 GiB synthetic 5-step refiner pass end-to-end")
    p_ref.add_argument("--weights", default="", help="Path to refiner safetensors directory")
    p_ref.add_argument("--config-json", default="", help="Optional path to magi2_refiner.json config")
    p_ref.add_argument("--input-video", default="", help="Path to preview latent .safetensors or .npz")
    p_ref.add_argument("--text-embeds", default="", help="Optional path to text_embeds.safetensors")
    p_ref.add_argument("--output", default="", help="Output refined latents path (.safetensors or .npz)")
    p_ref.add_argument("--out-metrics", default="", help="Output JSON metrics path")
    p_ref.add_argument("--steps", type=int, default=5)
    p_ref.add_argument("--cfg-scale", type=float, default=2.0, help="Video CFG guidance scale")
    p_ref.add_argument("--audio-cfg-scale", type=float, default=5.0, help="Audio CFG guidance scale")
    p_ref.add_argument("--shift", type=float, default=5.0)
    p_ref.add_argument("--noise-value", type=int, default=220)
    p_ref.add_argument("--width", type=int, default=1920)
    p_ref.add_argument("--height", type=int, default=1088)
    p_ref.add_argument("--chunk-blocks", type=int, default=16)
    p_ref.add_argument("--cache-limit-gib", type=float, default=12.0)
    p_ref.add_argument("--wired-limit-gib", type=float, default=92.0)

    args = ap.parse_args()
    if args.cmd == "verify-vae":
        return cmd_verify_vae(args)
    if args.cmd == "verify-step0":
        return cmd_verify_step0(args)
    if args.cmd == "generate":
        return cmd_generate(args)
    if args.cmd == "decode":
        return cmd_decode(args)
    if args.cmd == "refine":
        return cmd_refine(args)
    raise ValueError(f"Unsupported command {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
