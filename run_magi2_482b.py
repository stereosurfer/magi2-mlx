"""End-to-end 100% pure-MLX (zero PyTorch) MAGI-2 482B NVFP4 audio-video generator for Apple Silicon.

Supports:
  - T2V (text prompt or .json caption rendered to exact upstream Markdown)
  - I2V (--image first-frame lock at t=0 via pure-MLX Wan2.2 VAE encoder)
  - R2V (--ref-images / --ref-audios multi-asset conditioning via Wan2.2 / EAR_VAE encoders)
  - Guide audio (--guide-audio locking audio latent at sigma=0) & noise variation (--variation)
  - 6/8-step DMD2 v3 LoRA (--sampler euler, optional --lora-first-step) OR 8-step no-LoRA (--no-lora --sampler unipc2)
  - Bounded-RAM F_NOCACHE streaming (--cache-limit-gib 12.0 --resident-layers 0)
  - Pure-MLX full Wan2.2_VAE (default, ~1.85x sharper faces) or TurboVAED video decode + EAR_VAE 44.1 kHz stereo + BT.709 MP4 mux

Override default weight root via MAGI2_482B_HOME (defaults to current working directory).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps
from safetensors.numpy import load_file as load_np_safetensors
from safetensors.numpy import save_file as save_np_safetensors
from scipy.io import wavfile

from magi2_482b.ear_vae import EARVAEMLX
from magi2_482b.model import (
    SIZES,
    Magi2Model482BMLX,
    ReferencesMLX,
    denoise_482b_batch,
    latent_lengths,
)
from magi2_482b.text import encode_482b_prompt_streaming, load_prompt_text

BASE = Path(os.environ.get("MAGI2_482B_HOME", "."))
COMP = BASE / "weights_482b_companions"

IMAGE_BUCKETS = (
    (1024, 1024), (1200, 896), (896, 1200), (1248, 832), (832, 1248), (1360, 768), (768, 1360), (1440, 720),
    (720, 1440), (1568, 672), (1776, 592), (592, 1776), (2048, 512), (512, 2048),
)


def _load_image_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im.load()
        return ImageOps.exif_transpose(im).convert("RGB")


def _resizecrop(image: Image.Image, th: int, tw: int) -> Image.Image:
    w, h = image.size
    if w == tw and h == th:
        return image
    if h / w > th / tw:
        new_w, new_h = int(w), int(int(w) * th / tw)
    else:
        new_w, new_h = int(int(h) * tw / th), int(h)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def _prepare_ref_image_np(path: Path) -> np.ndarray:
    """Bucket fit + 16 px cell-aligned black pad matching upstream MAGI-2 R2V preprocessing."""
    image = _load_image_rgb(path)
    bw, bh = min(IMAGE_BUCKETS, key=lambda sz: abs(math.log(image.size[0] / image.size[1]) - math.log(sz[0] / sz[1])))
    iw, ih = image.size
    if iw / ih > bw / bh:
        fw, fh = bw, round(ih / iw * bw)
    elif iw / ih < bw / bh:
        fw, fh = round(iw / ih * bh), bh
    else:
        fw, fh = bw, bh
    pw, ph = bw - fw, bh - fh
    cp = lambda p: (p + 8) // 16 * 16
    left, right = cp(pw // 2), cp(pw - pw // 2)
    top, bottom = cp(ph // 2), cp(ph - ph // 2)
    size = (bw - left - right, bh - top - bottom)
    if min(size) < 1:
        left, top, size = pw // 2, ph // 2, (fw, fh)
    canvas = Image.new("RGB", (bw, bh), (0, 0, 0))
    canvas.paste(image.resize(size, Image.Resampling.LANCZOS), (left, top))
    return np.asarray(canvas, dtype=np.float32)


def _load_ref_audio_np(path: Path, max_s: float = 30.0) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "1", "-t", f"{max_s:g}",
        "-i", str(path), "-map", "0:a:0", "-vn", "-ac", "2", "-ar", "44100",
        "-acodec", "pcm_f32le", "-f", "f32le", "pipe:1",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    wav = np.frombuffer(raw, dtype="<f4").reshape(-1, 2).copy()
    rms = float(np.sqrt(np.mean(wav * wav)))
    if rms > 0.0:
        wav *= min(1.0, (10.0 ** (-31.0 / 20.0)) / rms)
    return wav


def encode_media_mlx(
    *,
    wan_vae_path: Path,
    ear_vae_weights: Path,
    audio_stats_path: Path,
    first_frame_path: Path | None,
    width: int,
    height: int,
    ref_images: list[Path],
    ref_audios: list[Path],
    guide_audio_path: Path | None = None,
) -> tuple[mx.array | None, ReferencesMLX, mx.array | None]:
    first_lat: mx.array | None = None
    guide_aud_lat: mx.array | None = None
    refs = ReferencesMLX()

    if first_frame_path is not None or ref_images:
        from magi2_vae_mlx.wan22_encoder import Wan22Encoder

        t0 = time.perf_counter()
        enc = Wan22Encoder.from_pretrained(wan_vae_path, dtype=mx.float32, strict=True)
        try:
            if first_frame_path is not None:
                im = _resizecrop(_load_image_rgb(first_frame_path), height, width).resize((width, height), Image.Resampling.LANCZOS)
                arr = (np.asarray(im, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None, :, None, :, :]
                lat = enc.encode(mx.array(arr), channels_first=True, normalize=True, output_float32=True)[0]
                mx.eval(lat)
                first_lat = mx.array(np.asarray(lat).copy())
                print(f"[phase2] I2V first_frame encoded {list(first_lat.shape)}", flush=True)
            for rp in ref_images:
                img_np = _prepare_ref_image_np(rp)
                arr = (img_np / 127.5 - 1.0).transpose(2, 0, 1)[None, :, None, :, :]
                lat = enc.encode(mx.array(arr), channels_first=True, normalize=True, output_float32=True)[0]
                mx.eval(lat)
                refs.images.append(mx.array(np.asarray(lat).copy()))
                print(f"[phase2] R2V image {rp.name} encoded {list(lat.shape)}", flush=True)
        finally:
            del enc
            gc.collect()
            mx.clear_cache()
        print(f"[phase2] Wan2.2 VAE encode done in {time.perf_counter() - t0:.2f}s", flush=True)

    if ref_audios or guide_audio_path is not None:
        t0 = time.perf_counter()
        sd = load_np_safetensors(str(ear_vae_weights))
        stats = load_np_safetensors(str(audio_stats_path))
        vae = EARVAEMLX(sd, mean=stats["mean"], std=stats["std"], dtype=mx.float32, load_encoder=True)
        try:
            for ap in ref_audios:
                wav = _load_ref_audio_np(ap)
                lat = vae.encode(mx.array(wav))
                mx.eval(lat)
                refs.audios.append(mx.array(np.asarray(lat).copy()))
                refs.audio_parents.append(-1)
                print(f"[phase2] R2V audio {ap.name} encoded {list(lat.shape)}", flush=True)
            if guide_audio_path is not None:
                wav = _load_ref_audio_np(guide_audio_path)
                lat = vae.encode(mx.array(wav))
                mx.eval(lat)
                guide_aud_lat = mx.array(np.asarray(lat).copy())
                print(f"[phase2] Guide audio {guide_audio_path.name} encoded {list(guide_aud_lat.shape)}", flush=True)
        finally:
            del vae, sd, stats
            gc.collect()
            mx.clear_cache()
        print(f"[phase2] EAR_VAE encode done in {time.perf_counter() - t0:.2f}s", flush=True)

    return first_lat, refs, guide_aud_lat


def decode_videos_turbo_vaed_mlx(
    video_lats: list[mx.array], turbo_vae_dir: Path, fps: float
) -> tuple[list[np.ndarray], float]:
    """Decode B [48, T, H, W] normalized video latents loading TurboVAED ONCE."""
    from magi2_vae_mlx.turbo_vaed import TurboVAED, load_turbo_vaed_weights

    t0 = time.perf_counter()
    vae = TurboVAED.from_config(turbo_vae_dir / "config.json")
    load_turbo_vaed_weights(vae, turbo_vae_dir / "model.safetensors", dtype=mx.float32, strict=True)
    frames_list: list[np.ndarray] = []
    for vl in video_lats:
        vid = vae.decode(vl[None].astype(mx.float32), channels_first=True)[0]
        mx.eval(vid)
        vid_np = np.asarray(vid.astype(mx.float32))
        frames = np.clip((vid_np * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8).transpose(1, 2, 3, 0)
        if fps == 25.0:
            frames = np.concatenate([frames, frames[-1:]], axis=0)
        frames_list.append(frames)
        del vid
    dt = time.perf_counter() - t0
    del vae
    gc.collect()
    mx.clear_cache()
    print(f"[phase4] TurboVAED MLX decoded {len(frames_list)} clip(s) {frames_list[0].shape} in {dt:.2f}s", flush=True)
    return frames_list, dt


def decode_videos_wan22_mlx(
    video_lats: list[mx.array], wan_vae_path: Path, fps: float
) -> tuple[list[np.ndarray], float]:
    """Decode B [48, T, H, W] normalized video latents loading full Wan2.2_VAE (FP32, strict=True) ONCE."""
    from magi2_482b.wan22_decoder import Wan22Decoder

    t0 = time.perf_counter()
    vae = Wan22Decoder.from_pretrained(wan_vae_path, dtype=mx.float32, strict=True)
    frames_list: list[np.ndarray] = []
    for vl in video_lats:
        vid = vae.decode(
            vl[None].astype(mx.float32),
            channels_first=True,
            denormalize=True,
            clamp=True,
            output_float32=True,
        )[0]
        mx.eval(vid)
        vid_np = np.asarray(vid.astype(mx.float32))
        frames = np.clip((vid_np * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8).transpose(1, 2, 3, 0)
        if fps == 25.0:
            frames = np.concatenate([frames, frames[-1:]], axis=0)
        frames_list.append(frames)
        del vid
    dt = time.perf_counter() - t0
    del vae
    gc.collect()
    mx.clear_cache()
    print(f"[phase4] Wan2.2_VAE MLX decoded {len(frames_list)} clip(s) {frames_list[0].shape} in {dt:.2f}s", flush=True)
    return frames_list, dt


def decode_audios_ear_vae_mlx(
    audio_lats: list[mx.array], weights_path: Path, stats_path: Path
) -> tuple[list[np.ndarray], float]:
    """Decode B [A, 64] normalized audio latents loading EAR_VAE ONCE."""
    t0 = time.perf_counter()
    sd = load_np_safetensors(str(weights_path))
    stats = load_np_safetensors(str(stats_path))
    vae = EARVAEMLX(sd, mean=stats["mean"], std=stats["std"], dtype=mx.float32, load_encoder=False)
    wavs: list[np.ndarray] = []
    for al in audio_lats:
        wav = vae.decode(al.astype(mx.float32))
        mx.eval(wav)
        wavs.append(np.asarray(wav.astype(mx.float32)).copy())
        del wav
    dt = time.perf_counter() - t0
    del vae, sd, stats
    gc.collect()
    mx.clear_cache()
    print(
        f"[phase4] EAR_VAE MLX decoded {len(wavs)} clip(s) {wavs[0].shape} ({wavs[0].shape[0]/44100:.2f}s) in {dt*1000:.1f} ms",
        flush=True,
    )
    return wavs, dt


def save_mp4(path: Path, frames: np.ndarray, fps: float, audio: np.ndarray, sr: int = 44100) -> None:
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    _, H, W, _ = frames.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / "audio.wav"
        wavfile.write(str(wav_path), sr, (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16))
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:",
            "-i", str(wav_path),
            "-vf", "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv",
            "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-bf", "0",
            "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart+write_colr",
            str(path),
        ]
        subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-MLX MAGI-2 482B NVFP4 generator (T2V / I2V / R2V)")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", type=Path, default=None)
    ap.add_argument("--prompts", nargs="*", default=None, help="Multiple prompts for shared-SSD batching")
    ap.add_argument("--prompt-files", nargs="*", type=Path, default=None, help="Multiple prompt files for shared-SSD batching")
    ap.add_argument("--text-embeds", type=Path, default=None, help="Reuse cached [L, 5120] safetensors (key 'text')")
    ap.add_argument("--batch-size", type=int, default=1, help="Clips generated together (B=1 is fastest on M5 Max 13 GiB/s SSD)")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="Explicit seed per clip (defaults to seed..seed+B-1)")
    ap.add_argument("--image", type=Path, default=None, help="First-frame image for I2V")
    ap.add_argument("--ref-images", nargs="*", type=Path, default=[], help="Reference images for R2V (slot order)")
    ap.add_argument("--ref-audios", nargs="*", type=Path, default=[], help="Standalone reference audios for R2V")
    ap.add_argument("--guide-audio", type=Path, default=None, help="Lock audio latent at sigma=0 so video follows sound")
    ap.add_argument("--variation", type=float, default=0.0, help="Noise variation mix factor [0..1]")
    ap.add_argument("--variation-seed", type=int, default=100, help="Base seed for variation noise (per-clip +i)")
    ap.add_argument("--sound-variation", type=float, default=-1.0, help="Override audio variation (-1 = same as --variation)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--save-latents", type=Path, default=None)
    ap.add_argument("--save-json", type=Path, default=None)
    ap.add_argument("--mg2l-dir", type=Path, default=BASE / "weights_482b_mg2l")
    ap.add_argument("--lora", type=Path, default=COMP / "loras" / "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors")
    ap.add_argument("--no-lora", action="store_true", help="Disable DMD2 LoRA (pair with --sampler unipc2 --steps 8 or euler 16)")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--lora-first-step", type=int, default=1, help="1-indexed step where LoRA turns on (e.g. 5 for 8-step)")
    ap.add_argument("--sampler", choices=["euler", "unipc2"], default="euler")
    ap.add_argument("--audio-sampler", choices=["same", "euler", "unipc2"], default="same", help="Audio solver override (euler avoids 2nd-order overshoot on 8-step UniPC2)")
    ap.add_argument("--unipc-schedule", choices=["logsnr", "shifted"], default="logsnr", help="Sigma schedule for UniPC2RF (logsnr or shifted)")
    ap.add_argument("--vae-decoder", choices=["wan22", "turbo"], default="wan22", help="Final video VAE decoder (wan22 gives ~1.85x sharper faces vs turbo)")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--resolution", choices=list(SIZES), default="540p")
    ap.add_argument("--aspect-ratio", default="16:9")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resident-layers", type=int, default=0)
    ap.add_argument("--cache-limit-gib", type=float, default=12.0, help="MLX Metal buffer cache limit in GiB")
    ap.add_argument("--chunk-tokens", type=int, default=16384)
    ap.add_argument("--sparse", type=float, default=0.30, help="GQA block-sparse keep frac (1.0 for dense)")
    ap.add_argument("--fast-mhc", action="store_true", help="Enable fused Metal mHC kernels (up to 9.25x mhc_post, 6.59x bit-exact mhc_mix4)")
    ap.add_argument("--mhc-proj-dtype", choices=["fp32", "bf16"], default="fp32", help="mHC pre projection dtype when --fast-mhc is enabled")
    ap.add_argument("--text-encoder", type=Path, default=COMP / "qwen35_27b_streaming_62l")
    ap.add_argument("--turbo-vae", type=Path, default=COMP / "turbo_vae")
    ap.add_argument("--wan-vae", type=Path, default=COMP / "vae" / "Wan2.2_VAE.pth")
    ap.add_argument("--ear-vae-weights", type=Path, default=COMP / "ear_vae" / "ear_vae_44k_weights.safetensors")
    ap.add_argument("--audio-stats", type=Path, default=COMP / "audio_latent_stats.safetensors")
    args = ap.parse_args()

    width, height = SIZES[args.resolution][args.aspect_ratio]
    T, A = latent_lengths(args.seconds, args.fps)
    grid = (T, height // 16, width // 16)
    lora_path = None if args.no_lora else args.lora
    if args.steps is not None:
        steps = args.steps
    elif args.sampler == "unipc2":
        steps = 8
    else:
        steps = 16 if args.no_lora else 6
    sparse_frac = None if args.sparse >= 0.99 else args.sparse

    ref_groups: list[dict[str, str]] = []
    for rp in args.ref_images:
        ref_groups.append({"image_path": str(rp)})
    for apath in args.ref_audios:
        ref_groups.append({"audio_path": str(apath)})

    prompt_list: list[str] = []
    if args.prompts:
        prompt_list.extend(args.prompts)
    if args.prompt_files:
        prompt_list.extend(load_prompt_text(None, pf) for pf in args.prompt_files)

    bsz = max(int(args.batch_size), len(prompt_list), len(args.seeds) if args.seeds else 1)
    if bsz < 1:
        raise ValueError("--batch-size must be >= 1")
    seeds = list(args.seeds) if args.seeds else [args.seed + i for i in range(bsz)]
    if len(seeds) < bsz:
        last_s = seeds[-1]
        seeds.extend(last_s + 1 + j for j in range(bsz - len(seeds)))

    t_all = time.perf_counter()
    text_feats: list[mx.array] = []
    text_stats_list: list[dict] = []

    if args.text_embeds is not None and args.text_embeds.is_file() and not prompt_list:
        te_np = load_np_safetensors(str(args.text_embeds))["text"]
        shared_feat = mx.array(te_np).astype(mx.bfloat16)
        text_feats = [shared_feat] * bsz
        te_st = {"reused_cache": str(args.text_embeds), "feature_shape": list(te_np.shape)}
        text_stats_list = [te_st] * bsz
        print(f"[phase1] reused cached text embeds {list(te_np.shape)} from {args.text_embeds} (x{bsz})", flush=True)
    else:
        if not prompt_list:
            single_p = load_prompt_text(args.prompt, args.prompt_file)
            prompt_list = [single_p] * bsz
        elif len(prompt_list) == 1 and bsz > 1:
            prompt_list = prompt_list * bsz
        elif len(prompt_list) != bsz:
            raise ValueError(f"Got {len(prompt_list)} prompts for batch_size={bsz}")

        enc_cache: dict[str, tuple[mx.array, dict]] = {}
        for p_txt in prompt_list:
            if p_txt not in enc_cache:
                feat, st_t = encode_482b_prompt_streaming(args.text_encoder, p_txt, ref_groups=ref_groups)
                enc_cache[p_txt] = (feat, st_t)
            feat, st_t = enc_cache[p_txt]
            text_feats.append(feat)
            text_stats_list.append(st_t)
        if args.text_embeds is not None and len(enc_cache) == 1:
            args.text_embeds.parent.mkdir(parents=True, exist_ok=True)
            only_feat = next(iter(enc_cache.values()))[0]
            save_np_safetensors({"text": np.asarray(only_feat.astype(mx.float32))}, str(args.text_embeds))

    first_lat, refs, guide_aud_lat = encode_media_mlx(
        wan_vae_path=args.wan_vae,
        ear_vae_weights=args.ear_vae_weights,
        audio_stats_path=args.audio_stats,
        first_frame_path=args.image,
        width=width,
        height=height,
        ref_images=args.ref_images,
        ref_audios=args.ref_audios,
        guide_audio_path=args.guide_audio,
    )

    refs_opt = refs if (refs.images or refs.audios or refs.videos) else None
    clips = [
        {
            "text_features": text_feats[i],
            "seed": seeds[i],
            "first_frame_latent": first_lat,
            "refs": refs_opt,
            "guide_audio_latent": guide_aud_lat,
            "variation": args.variation,
            "variation_seed": args.variation_seed + i if args.variation > 0.0 else None,
            "sound_variation": args.sound_variation,
        }
        for i in range(bsz)
    ]

    mx.reset_peak_memory()
    model = Magi2Model482BMLX(
        args.mg2l_dir,
        resident_moe_layers=args.resident_layers,
        lora_path=lora_path,
        lora_strength=args.lora_strength,
        sparse_keep_frac=sparse_frac,
        chunk_tokens=args.chunk_tokens,
        mlx_cache_limit_gib=args.cache_limit_gib,
        fast_mhc=args.fast_mhc,
        mhc_proj_dtype=args.mhc_proj_dtype,
    )
    try:
        t_den = time.perf_counter()
        v_lats, a_lats, step_logs = denoise_482b_batch(
            model,
            clips=clips,
            grid=grid,
            fps=args.fps,
            audio_len=A,
            steps=steps,
            sampler=args.sampler,
            audio_sampler=args.audio_sampler,
            unipc_schedule=args.unipc_schedule,
            lora_first_step=args.lora_first_step,
        )
        denoise_s = time.perf_counter() - t_den
        v_nps = [np.asarray(vl.astype(mx.float32)).copy() for vl in v_lats]
        a_nps = [np.asarray(al.astype(mx.float32)).copy() for al in a_lats]
        peak_dit_gib = round(mx.get_peak_memory() / (1024**3), 3)
        st = model.streamer.stats
        stream_stats = {
            "cache_hits": st.cache_hits,
            "disk_reads": st.disk_reads,
            "disk_gib": round(st.disk_bytes / (1024**3), 2),
            "pread_gib_s": round(st.pread_gib_per_s, 2),
            "wait_s": round(st.wait_seconds, 2),
        }
    finally:
        model.close()
        del model, text_feats
        gc.collect()
        mx.clear_cache()

    if args.save_latents is not None:
        args.save_latents.parent.mkdir(parents=True, exist_ok=True)
        if bsz == 1:
            save_np_safetensors({"video": v_nps[0], "audio": a_nps[0]}, str(args.save_latents))
        else:
            save_np_safetensors(
                {f"video_{i}": v_nps[i] for i in range(bsz)} | {f"audio_{i}": a_nps[i] for i in range(bsz)},
                str(args.save_latents),
            )

    if args.vae_decoder == "wan22":
        frames_list, vid_dec_s = decode_videos_wan22_mlx([mx.array(v) for v in v_nps], args.wan_vae, args.fps)
    else:
        frames_list, vid_dec_s = decode_videos_turbo_vaed_mlx([mx.array(v) for v in v_nps], args.turbo_vae, args.fps)
    waveforms, aud_dec_s = decode_audios_ear_vae_mlx([mx.array(a) for a in a_nps], args.ear_vae_weights, args.audio_stats)

    outputs_meta: list[dict] = []
    for i in range(bsz):
        if bsz == 1:
            mp4_out = args.output
        else:
            mp4_out = args.output.with_name(f"{args.output.stem}_b{i:02d}_s{seeds[i]}{args.output.suffix}")
        wav_out = mp4_out.with_suffix(".wav")
        save_mp4(mp4_out, frames_list[i], args.fps, waveforms[i])
        wavfile.write(str(wav_out), 44100, (np.clip(waveforms[i], -1.0, 1.0) * 32767.0).astype(np.int16))
        aud_rms = float(np.sqrt(np.mean(waveforms[i] * waveforms[i])))
        aud_db = round(20.0 * math.log10(max(aud_rms, 1e-12)), 2)
        aud_peak = round(float(np.max(np.abs(waveforms[i]))), 4)
        outputs_meta.append({
            "index": i,
            "seed": seeds[i],
            "output": str(mp4_out),
            "wav": str(wav_out),
            "audio_rms_db": aud_db,
            "audio_peak": aud_peak,
            "text_stats": text_stats_list[i],
        })

    wall_s = round(time.perf_counter() - t_all, 2)
    receipt = {
        "ok": True,
        "batch_size": bsz,
        "output": outputs_meta[0]["output"],
        "wav": outputs_meta[0]["wav"],
        "outputs": outputs_meta,
        "resolution": f"{width}x{height}",
        "fps": args.fps,
        "seconds": args.seconds,
        "grid": list(grid),
        "audio_len": A,
        "sampler": args.sampler,
        "audio_sampler": args.sampler if args.audio_sampler == "same" else args.audio_sampler,
        "unipc_schedule": args.unipc_schedule,
        "vae_decoder": args.vae_decoder,
        "fast_mhc": args.fast_mhc,
        "mhc_proj_dtype": args.mhc_proj_dtype,
        "steps": steps,
        "lora": str(lora_path) if lora_path else None,
        "lora_first_step": args.lora_first_step,
        "sparse_keep_frac": sparse_frac,
        "resident_layers": args.resident_layers,
        "cache_limit_gib": args.cache_limit_gib,
        "seed": seeds[0],
        "seeds": seeds,
        "variation": args.variation,
        "sound_variation": args.sound_variation,
        "text_stats": text_stats_list[0],
        "i2v_image": str(args.image) if args.image else None,
        "guide_audio": str(args.guide_audio) if args.guide_audio else None,
        "ref_images": [str(p) for p in args.ref_images],
        "ref_audios": [str(p) for p in args.ref_audios],
        "denoise_s": round(denoise_s, 2),
        "denoise_per_clip_s": round(denoise_s / bsz, 2),
        "vid_decode_s": round(vid_dec_s, 2),
        "aud_decode_s": round(aud_dec_s, 3),
        "wall_s": wall_s,
        "wall_per_clip_s": round(wall_s / bsz, 2),
        "peak_dit_gib": peak_dit_gib,
        "stream_stats": stream_stats,
        "audio_rms_db": outputs_meta[0]["audio_rms_db"],
        "audio_peak": outputs_meta[0]["audio_peak"],
        "step_logs": step_logs,
    }
    json_path = args.save_json or args.output.with_suffix(".json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[magi2-482b] DONE B={bsz} -> {outputs_meta[0]['output']} wall={wall_s}s "
        f"({wall_s/bsz:.1f}s/clip) denoise={denoise_s:.1f}s peak={peak_dit_gib} GiB "
        f"aud={outputs_meta[0]['audio_rms_db']} dB",
        flush=True,
    )


if __name__ == "__main__":
    main()
