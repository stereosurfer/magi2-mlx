"""3-stage 1080p video refinement pipeline (Wan22Encoder -> Magi2Refiner -> TurboVAED + ffmpeg mux).

Usage:
    python \
        -m magi2_refiner_mlx.pipeline \
        --input-mp4 preview.mp4 \
        --output-mp4 refined_1080p.mp4 \
        --refiner-weights weights/ckpt/refiner \
        --wan22-weights weights/ckpt/vae/Wan2.2_VAE.pth \
        --turbo-vae-weights weights/ckpt_mlx/turbo_vaed.safetensors \
        --turbo-vae-config weights/ckpt/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json \
        --text-embeds golden_ref/text_embeds.safetensors
"""
from __future__ import annotations

import argparse
from dataclasses import replace as dc_replace
import gc
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import mlx.core as mx
import numpy as np

from magi2_vae_mlx.turbo_vaed import (
    TurboVAED,
    TurboVAEDConfig,
    load_turbo_vaed_weights,
)
from magi2_vae_mlx.wan22_encoder import (
    Wan22Encoder,
    Wan22EncoderConfig,
)

from .config import Magi2RefinerConfig
from .model import Magi2RefinerModel
from .scheduler import refine_latents


def resolve_media_binary(name: str) -> str:
    """Resolve ``ffmpeg`` / ``ffprobe`` executable path with Homebrew fallback."""
    found = shutil.which(name)
    if found:
        return found
    hb = Path("/opt/homebrew/bin") / name
    if hb.is_file():
        return str(hb)
    raise FileNotFoundError(f"Could not find {name!r} on PATH or at {hb}")


def probe_mp4_streams(input_mp4: Path, *, ffprobe_bin: str) -> dict[str, Any]:
    """Inspect video & audio streams of an MP4 via ``ffprobe``."""
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,nb_frames,duration",
        "-of",
        "json",
        str(input_mp4),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout)
    streams = payload.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not video_streams:
        raise ValueError(f"No video stream found in {input_mp4}")
    return {
        "video": video_streams[0],
        "audio": audio_streams[0] if audio_streams else None,
        "has_audio": bool(audio_streams),
    }


def _extract_audio_wav(
    input_mp4: Path,
    wav_path: Path,
    *,
    ffmpeg_bin: str,
    sample_rate: int = 44100,
    channels: int = 2,
) -> None:
    """Extract input audio as PCM S16LE WAV at ``sample_rate`` Hz."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(input_mp4),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(int(sample_rate)),
        "-ac",
        str(int(channels)),
        str(wav_path),
        "-loglevel",
        "error",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg audio extraction failed ({proc.returncode}): "
            f"{proc.stderr.decode('utf-8', errors='replace')}"
        )


def _decode_and_resize_frames(
    input_mp4: Path,
    *,
    width: int,
    height: int,
    fps: float,
    ffmpeg_bin: str,
) -> np.ndarray:
    """Resample and upscale input MP4 frames via ``ffmpeg`` -> uint8 ``[T, H, W, 3]``."""
    vf = f"fps={fps:g},scale={width}:{height}:flags=lanczos"
    cmd = [
        ffmpeg_bin,
        "-i",
        str(input_mp4),
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-v",
        "error",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg frame decode failed ({proc.returncode}): "
            f"{proc.stderr.decode('utf-8', errors='replace')}"
        )
    frame_bytes = height * width * 3
    raw = proc.stdout
    if len(raw) == 0 or len(raw) % frame_bytes != 0:
        raise RuntimeError(
            f"Unexpected rawvideo byte count {len(raw)} for {width}x{height} rgb24"
        )
    n_frames = len(raw) // frame_bytes
    return np.frombuffer(raw, dtype=np.uint8).reshape(n_frames, height, width, 3).copy()


def _mux_rgb_frames_to_mp4(
    frames_u8: np.ndarray,
    output_mp4: Path,
    *,
    fps: float,
    wav_path: Path | None,
    ffmpeg_bin: str,
) -> None:
    """Encode RGB24 frames (and optional WAV audio) into playable ``output_mp4``."""
    t_frames, height, width, channels = frames_u8.shape
    if channels != 3 or t_frames < 1:
        raise ValueError(f"Expected [T>=1, H, W, 3] uint8 frames, got {frames_u8.shape}")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd: list[str] = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:g}",
        "-i",
        "pipe:0",
    ]
    if wav_path is not None and wav_path.is_file():
        cmd.extend(["-i", str(wav_path), "-map", "0:v:0", "-map", "1:a:0"])
    else:
        cmd.extend(["-map", "0:v:0"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            "-preset",
            "medium",
        ]
    )
    if wav_path is not None and wav_path.is_file():
        cmd.extend(["-c:a", "aac", "-b:a", "192k", "-shortest"])
    cmd.extend(["-movflags", "+faststart", str(output_mp4), "-loglevel", "error"])

    proc = subprocess.run(cmd, input=np.ascontiguousarray(frames_u8).tobytes(), capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg mp4 mux failed ({proc.returncode}): "
            f"{proc.stderr.decode('utf-8', errors='replace')}"
        )


def align_refiner_hw(width: int, height: int, cfg: Magi2RefinerConfig) -> tuple[int, int]:
    """Floor ``(width, height)`` to multiples of ``vae_stride * refiner_patch_size`` (16)."""
    stride_h = int(cfg.vae_stride[1]) * int(cfg.refiner_patch_size[1])
    stride_w = int(cfg.vae_stride[2]) * int(cfg.refiner_patch_size[2])
    lat_h = max(1, int(height) // stride_h)
    lat_w = max(1, int(width) // stride_w)
    return lat_w * stride_w, lat_h * stride_h


def _pad_frames_for_wan22(frames_u8: np.ndarray, temporal_stride: int = 4) -> tuple[np.ndarray, int]:
    """Pad trailing frame by repeat so ``(T - 1) % temporal_stride == 0``."""
    t_orig = int(frames_u8.shape[0])
    rem = (t_orig - 1) % temporal_stride
    if rem == 0:
        return frames_u8, t_orig
    pad_n = temporal_stride - rem
    tail = np.repeat(frames_u8[-1:], pad_n, axis=0)
    return np.concatenate([frames_u8, tail], axis=0), t_orig


def _resolve_text_embeddings(
    *,
    context: mx.array | None,
    context_null: mx.array | None,
    text_embeds_path: str | Path | None,
    text_encoder_dir: str | Path | None,
    prompt: str,
    negative_prompt: str,
) -> tuple[mx.array, mx.array]:
    """Load precomputed ``.safetensors`` text embeddings or run Qwen3.5 streaming encoder."""
    if context is not None and context_null is not None:
        return context.astype(mx.float32), context_null.astype(mx.float32)

    if text_embeds_path is not None:
        raw = mx.load(str(text_embeds_path))
        cond_key = next(
            (k for k in ("text_embed_cond", "context", "cond") if k in raw),
            None,
        )
        uncond_key = next(
            (k for k in ("text_embed_uncond", "context_null", "uncond") if k in raw),
            None,
        )
        if cond_key is None or uncond_key is None:
            raise KeyError(
                f"Expected ('text_embed_cond', 'text_embed_uncond') or ('context', 'context_null') "
                f"in {text_embeds_path}; found keys={sorted(raw.keys())}"
            )
        ctx = raw[cond_key].astype(mx.float32)
        ctx_null = raw[uncond_key].astype(mx.float32)
        mx.eval(ctx, ctx_null)
        return ctx, ctx_null

    if text_encoder_dir is not None:
        from magi2_mlx import (
            DEFAULT_NEGATIVE_PROMPT,
            Qwen35StreamingEncoder,
            normalize_prompt,
        )

        pos_text = prompt.strip() or "A high-resolution, sharp, detailed video."
        neg_text = negative_prompt.strip() or DEFAULT_NEGATIVE_PROMPT
        enc = Qwen35StreamingEncoder(str(text_encoder_dir), window=2)
        try:
            ctx = enc.encode(normalize_prompt(pos_text)).astype(mx.float32)
            ctx_null = enc.encode(normalize_prompt(neg_text)).astype(mx.float32)
            mx.eval(ctx, ctx_null)
        finally:
            enc.close()
            del enc
            mx.clear_cache()
            gc.collect()
        return ctx, ctx_null

    raise ValueError(
        "Provide either precomputed text_embeds_path (.safetensors), text_encoder_dir, "
        "or explicit context + context_null arrays."
    )


def _free_mlx_objects(*objs: Any) -> None:
    """Drop references and reclaim MLX metal buffer cache + Python heap."""
    for obj in objs:
        del obj
    mx.clear_cache()
    gc.collect()


def refine_video_to_1080p(
    input_mp4: str | Path,
    output_mp4: str | Path,
    *,
    refiner_weights: str | Path,
    wan22_weights: str | Path,
    turbo_vae_weights: str | Path,
    turbo_vae_config: str | Path | TurboVAEDConfig | None = None,
    wan22_config: Wan22EncoderConfig | None = None,
    refiner_config: Magi2RefinerConfig | None = None,
    refiner_config_json: str | Path | None = None,
    text_embeds_path: str | Path | None = None,
    text_encoder_dir: str | Path | None = None,
    prompt: str = "",
    negative_prompt: str = "",
    context: mx.array | None = None,
    context_null: mx.array | None = None,
    target_width: int = 1920,
    target_height: int = 1088,
    target_fps: float = 25.0,
    steps: int = 5,
    shift: float = 5.0,
    noise_value: int = 220,
    video_cfg: float = 2.0,
    audio_cfg: float = 5.0,
    chunk_blocks: int = 16,
    mlp_chunk_tokens: int = 16384,
    tile_hw: tuple[int, int] | None = None,
    tile_overlap: int = 16,
    compute_dtype: mx.Dtype = mx.bfloat16,
    vae_dtype: mx.Dtype = mx.float32,
    initial_noise: mx.array | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    """Run the sequential 3-stage 1080p super-resolution pipeline on ``input_mp4``.

    Stage 1: Extract 44.1 kHz stereo audio (if present) to temp WAV, upscale &
             resample frames to ``1080p @ 25fps`` (stride-16 aligned), encode via
             :class:`Wan22Encoder`, and immediately free encoder weights.
    Stage 2: Load :class:`Magi2RefinerModel` (from multi-shard dir or single
             ``.safetensors``), run 5-step refinement with chunked attention/MLP,
             and immediately free refiner weights.
    Stage 3: Decode via :class:`TurboVAED`, mux original audio into ``output_mp4``
             via ``ffmpeg``, and clean up temporary audio files.
    """
    in_path = Path(input_mp4)
    out_path = Path(output_mp4)
    if not in_path.is_file():
        raise FileNotFoundError(f"Input MP4 not found: {in_path}")

    ffmpeg_exe = ffmpeg_bin or resolve_media_binary("ffmpeg")
    ffprobe_exe = ffprobe_bin or resolve_media_binary("ffprobe")

    if refiner_config is not None:
        cfg = refiner_config
    elif refiner_config_json is not None:
        cfg = Magi2RefinerConfig.from_json(refiner_config_json)
    else:
        cfg = Magi2RefinerConfig()
    cfg = dc_replace(
        cfg,
        steps=int(steps),
        shift=float(shift),
        noise_value=int(noise_value),
        video_txt_guidance_scale=float(video_cfg),
        audio_txt_guidance_scale=float(audio_cfg),
        fps=float(target_fps),
    )
    aligned_w, aligned_h = align_refiner_hw(target_width, target_height, cfg)

    mx.set_cache_limit(8 * (1024**3))
    mx.reset_peak_memory()
    t_total0 = time.perf_counter()
    stream_info = probe_mp4_streams(in_path, ffprobe_bin=ffprobe_exe)

    with tempfile.TemporaryDirectory(prefix="magi2_refiner_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        wav_path: Path | None = None
        if stream_info["has_audio"]:
            wav_path = tmp_dir / "extracted_audio_44k.wav"
            _extract_audio_wav(in_path, wav_path, ffmpeg_bin=ffmpeg_exe)

        # ------------------------------------------------------------------
        # Stage 1: Video decode/resize -> Wan22Encoder -> free encoder
        # ------------------------------------------------------------------
        t_s1 = time.perf_counter()
        frames_u8 = _decode_and_resize_frames(
            in_path,
            width=aligned_w,
            height=aligned_h,
            fps=target_fps,
            ffmpeg_bin=ffmpeg_exe,
        )
        wan_cfg = wan22_config or Wan22EncoderConfig.wan2_2_vae()
        frames_padded, orig_frame_count = _pad_frames_for_wan22(
            frames_u8, temporal_stride=wan_cfg.temporal_compression_ratio
        )
        video_f32 = (frames_padded.astype(np.float32) / 127.5) - 1.0
        video_mx = mx.array(
            np.ascontiguousarray(video_f32.transpose(3, 0, 1, 2)[None]),
            dtype=mx.float32,
        )
        del frames_u8, frames_padded, video_f32

        encoder = Wan22Encoder.from_pretrained(
            wan22_weights, config=wan_cfg, dtype=vae_dtype, strict=True
        )
        latent_video = encoder.encode(
            video_mx, channels_first=True, normalize=True, output_float32=True
        )
        mx.eval(latent_video)
        encoded_shape = tuple(int(d) for d in latent_video.shape)

        del encoder, video_mx
        mx.clear_cache()
        gc.collect()
        stage1_sec = time.perf_counter() - t_s1
        print(
            f"[refiner:stage1] Wan2.2 encoded {encoded_shape} in {stage1_sec:.1f}s | peak={mx.get_peak_memory() / (1 << 30):.2f} GiB",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 2: Text embeddings + Magi2RefinerModel 5-step -> free refiner
        # ------------------------------------------------------------------
        t_s2 = time.perf_counter()
        ctx, ctx_null = _resolve_text_embeddings(
            context=context,
            context_null=context_null,
            text_embeds_path=text_embeds_path,
            text_encoder_dir=text_encoder_dir,
            prompt=prompt,
            negative_prompt=negative_prompt,
        )
        refiner = Magi2RefinerModel(cfg, compute_dtype=compute_dtype)
        load_stats = refiner.load_from_safetensors_dir(refiner_weights, strict=True)
        print(
            f"[refiner:stage2] Loaded {load_stats['tensors_loaded']} tensors | peak={mx.get_peak_memory() / (1 << 30):.2f} GiB",
            flush=True,
        )

        refined_latents, _ = refine_latents(
            refiner,
            cfg,
            latent_video,
            ctx,
            ctx_null,
            aligned_w,
            aligned_h,
            target_t=encoded_shape[2],
            steps=int(steps),
            shift=float(shift),
            noise_value=int(noise_value),
            initial_noise=initial_noise,
            chunk_blocks=int(chunk_blocks),
            mlp_chunk_tokens=int(mlp_chunk_tokens),
        )
        mx.eval(refined_latents)
        refined_shape = tuple(int(d) for d in refined_latents.shape)

        del refiner, latent_video, ctx, ctx_null
        mx.clear_cache()
        gc.collect()
        stage2_sec = time.perf_counter() - t_s2
        print(
            f"[refiner:stage2] Refined {refined_shape} in {stage2_sec:.1f}s | peak={mx.get_peak_memory() / (1 << 30):.2f} GiB",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Stage 3: TurboVAED decode -> free decoder -> mux MP4
        # ------------------------------------------------------------------
        t_s3 = time.perf_counter()
        if isinstance(turbo_vae_config, TurboVAEDConfig):
            tvae = TurboVAED(turbo_vae_config)
        elif turbo_vae_config is not None:
            tvae = TurboVAED.from_config(turbo_vae_config)
        else:
            tvae = TurboVAED(TurboVAEDConfig.tiny_shallow_7_7())
        load_turbo_vaed_weights(tvae, turbo_vae_weights, dtype=vae_dtype, strict=True)

        decoded = tvae.decode(
            refined_latents.astype(vae_dtype),
            tile_hw=tile_hw,
            tile_overlap=tile_overlap,
            channels_first=True,
        )
        mx.eval(decoded)

        del tvae, refined_latents
        mx.clear_cache()
        gc.collect()

        dec_np = np.asarray(decoded.astype(mx.float32))[0].transpose(1, 2, 3, 0)
        del decoded
        mx.clear_cache()
        dec_np = dec_np[:orig_frame_count]
        frames_out_u8 = np.clip((dec_np * 0.5 + 0.5) * 255.0, 0.0, 255.0).round().astype(np.uint8)
        del dec_np

        _mux_rgb_frames_to_mp4(
            frames_out_u8,
            out_path,
            fps=target_fps,
            wav_path=wav_path,
            ffmpeg_bin=ffmpeg_exe,
        )
        stage3_sec = time.perf_counter() - t_s3

    total_sec = time.perf_counter() - t_total0
    peak_gpu_gib = mx.get_peak_memory() / float(1 << 30)
    return {
        "ok": out_path.is_file() and out_path.stat().st_size > 0,
        "input_mp4": str(in_path),
        "output_mp4": str(out_path),
        "output_bytes": int(out_path.stat().st_size),
        "target_resolution": [aligned_w, aligned_h],
        "target_fps": float(target_fps),
        "orig_frames_at_target_fps": orig_frame_count,
        "has_audio": bool(stream_info["has_audio"]),
        "encoded_latent_shape": list(encoded_shape),
        "refined_latent_shape": list(refined_shape),
        "refiner_load_stats": load_stats,
        "stage1_encode_sec": round(stage1_sec, 3),
        "stage2_refine_sec": round(stage2_sec, 3),
        "stage3_decode_mux_sec": round(stage3_sec, 3),
        "total_sec": round(total_sec, 3),
        "peak_mlx_gpu_gib": round(peak_gpu_gib, 4),
    }


def _parse_tile_hw(raw: str) -> tuple[int, int] | None:
    s = raw.strip()
    if not s:
        return None
    parts = [int(x) for x in s.replace(",", " ").split()]
    if len(parts) != 2 or min(parts) <= 0:
        raise ValueError(f"Expected two positive ints for --tile-hw, got {raw!r}")
    return (parts[0], parts[1])


def _parse_dtype(raw: str) -> mx.Dtype:
    val = raw.strip().lower()
    if val in ("bf16", "bfloat16"):
        return mx.bfloat16
    if val in ("fp32", "float32"):
        return mx.float32
    raise ValueError(f"Unsupported dtype {raw!r}; choose 'bfloat16' or 'float32'")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MAGI-2 1080p Refiner Video-to-Video Pipeline (MLX)")
    ap.add_argument("--input-mp4", required=True, help="Input preview/source .mp4 path")
    ap.add_argument("--output-mp4", required=True, help="Output refined .mp4 path")
    ap.add_argument("--refiner-weights", required=True, help="Refiner safetensors dir or file")
    ap.add_argument("--wan22-weights", required=True, help="Wan2.2_VAE.pth or .safetensors")
    ap.add_argument("--turbo-vae-weights", required=True, help="TurboVAED .ckpt or .safetensors")
    ap.add_argument("--turbo-vae-config", default=None, help="Optional TurboVAED JSON config")
    ap.add_argument("--refiner-config-json", default=None, help="Optional magi2_refiner.json")
    ap.add_argument("--text-embeds", default=None, help="Precomputed text_embeds.safetensors")
    ap.add_argument("--text-encoder-dir", default=None, help="Optional Qwen3.5 text encoder dir")
    ap.add_argument("--prompt", default="", help="Prompt when using --text-encoder-dir")
    ap.add_argument("--negative-prompt", default="", help="Negative prompt override")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1088)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--shift", type=float, default=5.0)
    ap.add_argument("--noise-value", type=int, default=220)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--audio-cfg-scale", type=float, default=5.0)
    ap.add_argument("--chunk-blocks", type=int, default=16)
    ap.add_argument("--mlp-chunk-tokens", type=int, default=16384)
    ap.add_argument("--tile-hw", default="", help="Optional TurboVAED latent tile size 'H W'")
    ap.add_argument("--tile-overlap", type=int, default=16)
    ap.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32"))
    ap.add_argument("--vae-dtype", default="float32", choices=("float32", "bfloat16"))
    ap.add_argument("--out-metrics", default="", help="Optional path to save JSON metrics")
    args = ap.parse_args(argv)

    metrics = refine_video_to_1080p(
        args.input_mp4,
        args.output_mp4,
        refiner_weights=args.refiner_weights,
        wan22_weights=args.wan22_weights,
        turbo_vae_weights=args.turbo_vae_weights,
        turbo_vae_config=args.turbo_vae_config,
        refiner_config_json=args.refiner_config_json,
        text_embeds_path=args.text_embeds,
        text_encoder_dir=args.text_encoder_dir,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        target_width=args.width,
        target_height=args.height,
        target_fps=args.fps,
        steps=args.steps,
        shift=args.shift,
        noise_value=args.noise_value,
        video_cfg=args.cfg_scale,
        audio_cfg=args.audio_cfg_scale,
        chunk_blocks=args.chunk_blocks,
        mlp_chunk_tokens=args.mlp_chunk_tokens,
        tile_hw=_parse_tile_hw(args.tile_hw),
        tile_overlap=args.tile_overlap,
        compute_dtype=_parse_dtype(args.dtype),
        vae_dtype=_parse_dtype(args.vae_dtype),
    )
    if args.out_metrics:
        m_path = Path(args.out_metrics)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0 if metrics["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
