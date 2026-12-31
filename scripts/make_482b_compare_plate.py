"""Extract frames, compute audio/ffprobe stats, and build multi-way 2.2x comparison plates for MAGI-2 482B."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io import wavfile

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"
FFPROBE = shutil.which("ffprobe") or "ffprobe"


def ffprobe_info(mp4: Path) -> dict:
    cmd = [
        FFPROBE, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(mp4),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    v = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), {})
    return {
        "duration_s": round(float(data.get("format", {}).get("duration", 0.0)), 3),
        "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2),
        "width": v.get("width"),
        "height": v.get("height"),
        "fps": v.get("r_frame_rate"),
        "nb_frames": v.get("nb_frames"),
        "audio_sr": a.get("sample_rate"),
        "audio_ch": a.get("channels"),
    }


def extract_frames(mp4: Path, out_dir: Path, frame_indices: list[int]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fi in frame_indices:
        dst = out_dir / f"f{fi:03d}.png"
        cmd = [
            FFMPEG, "-y", "-loglevel", "error", "-i", str(mp4),
            "-vf", f"select=eq(n\\,{fi})", "-vframes", "1", str(dst),
        ]
        subprocess.run(cmd, check=True)
        if dst.is_file():
            paths.append(dst)
    return paths


def audio_stats(wav_path: Path) -> dict:
    sr, raw = wavfile.read(str(wav_path))
    if raw.dtype == np.int16:
        x = raw.astype(np.float32) / 32768.0
    elif raw.dtype == np.int32:
        x = raw.astype(np.float32) / 2147483648.0
    else:
        x = raw.astype(np.float32)
    mono = x.mean(axis=1) if x.ndim == 2 else x
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    spec = np.abs(np.fft.rfft(mono)) ** 2
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    tot = float(np.sum(spec)) + 1e-12
    b = lambda lo, hi: round(100.0 * float(np.sum(spec[(freqs >= lo) & (freqs < hi)])) / tot, 2)
    return {
        "sr": int(sr),
        "channels": int(x.shape[1]) if x.ndim == 2 else 1,
        "dur_s": round(len(mono) / sr, 3),
        "rms": round(rms, 5),
        "rms_db": round(20.0 * math.log10(max(rms, 1e-12)), 2),
        "peak": round(peak, 4),
        "energy_0_4k_pct": b(0, 4000),
        "energy_4_8k_pct": b(4000, 8000),
        "energy_8_16k_pct": b(8000, 16000),
        "energy_16k_up_pct": b(16000, 24000),
    }


def make_contact_strip(frames: list[Path], out_path: Path, title: str) -> None:
    imgs = [Image.open(p).convert("RGB") for p in frames]
    if not imgs:
        return
    w, h = imgs[0].size
    tw, th = 448, int(448 * h / w)
    header = 34
    canvas = Image.new("RGB", (tw * len(imgs), th + header), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    draw.text((12, 8), title, fill=(240, 240, 245), font=font)
    for i, im in enumerate(imgs):
        canvas.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (i * tw, header))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def make_side_by_side(panels: list[tuple[str, Path]], out_path: Path) -> None:
    """Create a horizontal full-frame + center 2.2x zoom comparison plate."""
    loaded = [(lbl, Image.open(p).convert("RGB")) for lbl, p in panels if p.is_file()]
    if not loaded:
        return
    pw, ph = 512, 292
    header = 36
    canvas = Image.new("RGB", (pw * len(loaded), header + ph * 2), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 17)
    except Exception:
        font = ImageFont.load_default()
    for i, (lbl, im) in enumerate(loaded):
        x0 = i * pw
        draw.text((x0 + 10, 9), lbl, fill=(245, 245, 250), font=font)
        canvas.paste(im.resize((pw, ph), Image.Resampling.LANCZOS), (x0, header))
        w, h = im.size
        cw, ch = int(w / 2.2), int(h / 2.2)
        cx0 = (w - cw) // 2
        cy0 = max(0, int(h * 0.08))
        cy1 = min(h, cy0 + ch)
        crop = im.crop((cx0, cy0, cx0 + cw, cy1)).resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(crop, (x0, header + ph))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect-mp4", type=Path, help="Single MP4 to inspect (ffprobe + 4 frames + strip)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--title", default="MAGI-2 482B")
    ap.add_argument("--plate", type=Path, help="Output side-by-side plate path")
    ap.add_argument("--panels", nargs="*", help="Pairs label=path for side-by-side plate")
    args = ap.parse_args()

    result: dict = {}
    if args.inspect_mp4 is not None:
        info = ffprobe_info(args.inspect_mp4)
        n_fr = int(info["nb_frames"] or 61)
        idxs = [0, min(20, n_fr - 1), min(40, n_fr - 1), min(60, n_fr - 1)]
        fr_dir = args.out_dir / "frames" / args.inspect_mp4.stem
        frames = extract_frames(args.inspect_mp4, fr_dir, idxs)
        strip = args.out_dir / f"{args.inspect_mp4.stem}_strip.png"
        make_contact_strip(frames, strip, f"{args.title} ({info['width']}x{info['height']} @ {info['fps']} fps, {info['duration_s']}s)")
        result["ffprobe"] = info
        result["frames"] = [str(p) for p in frames]
        result["strip"] = str(strip)
        wav = args.inspect_mp4.with_suffix(".wav")
        if wav.is_file():
            result["audio"] = audio_stats(wav)
        print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.plate is not None and args.panels:
        pairs = []
        for item in args.panels:
            lbl, pstr = item.split("=", 1)
            pairs.append((lbl, Path(pstr)))
        make_side_by_side(pairs, args.plate)
        print(f"SAVED PLATE: {args.plate}")


if __name__ == "__main__":
    main()
