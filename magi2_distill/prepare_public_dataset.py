#!/usr/bin/env python3
"""Curate, quality-filter, caption, and verify ~100 CC-BY audio-video clips for MAGI-2 distillation."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

BASE_DIR = Path(os.environ.get("MAGI2_MLX_HOME", str(Path(__file__).resolve().parent.parent)))
DEFAULT_SOURCES_DIR = BASE_DIR / "data" / "_sources"
DEFAULT_LIVE_SOURCES_DIR = BASE_DIR / "data" / "_sources_live"
DEFAULT_OUT_DIR = BASE_DIR / "data" / "public_raw_clips"
DEFAULT_CONTACT_SHEET = BASE_DIR / "outputs" / "public_dataset_contact_sheet.png"

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".m4v", ".webm")

BASELINE_CAPTION_MODE = "cc_by_film_context_plus_visual_audio_telemetry_baseline"

SOURCE_CATALOG: dict[str, dict[str, str]] = {
    # --- Live-action CC-BY sources (~75% target) ---
    "tears_of_steel": {
        "category": "live",
        "title": "Tears of Steel",
        "license": "CC-BY 3.0 (Blender Foundation / Mango Open Movie)",
        "url": "https://download.blender.org/demo/movies/ToS/tears_of_steel_720p.mov",
        "style": "Live-action sci-fi cinematography with human actors, VFX elements, foliage, urban rooftops, dialogue, and sci-fi sound effects.",
    },
    "amguleechaalitham": {
        "category": "live",
        "title": "Amguleechaalitham (Manipulated by Fingers)",
        "license": "CC-BY 3.0 (BrownHorse Productions / Prasanth Vijay)",
        "url": "https://archive.org/details/manipulated-by-fingers",
        "style": "Live-action contemporary drama filmed in bustling marketplaces, city streets, and residential interiors with human actors, spoken dialogue, and urban street ambience.",
    },
    "college_fees": {
        "category": "live",
        "title": "The College Fees",
        "license": "CC-BY 4.0 (Deepak Ramteke / Indie Cooperative)",
        "url": "https://archive.org/details/TheCollegeFeesShortFilm",
        "style": "Live-action social drama featuring human actors across offices, campuses, lakeside exteriors, and domestic interiors with dialogue and natural room/outdoor ambience.",
    },
    "herskedal_time_of_water": {
        "category": "live",
        "title": "Daniel Herskedal - Time of Water (Femunden National Park)",
        "license": "CC-BY 3.0 (Daniel Herskedal, Wikimedia Commons)",
        "url": "https://commons.wikimedia.org/wiki/File:Daniel_Herskedal_%E2%80%93_Time_of_Water_%E2%80%93%E2%80%93_Nature_cinematography_of_Svahken_Sijte_%28Svahken_reindeer_district%29%2C_Femunden_National_Park%2C_Norway.webm",
        "style": "Live-action nature cinematography in Femunden National Park, Norway featuring herds of reindeer, alpine rivers, lakes, forest mist, and instrumental brass/acoustic soundtrack.",
    },
    "majestics": {
        "category": "live",
        "title": "MAJESTICS - Naissance d'une photographie",
        "license": "CC-BY 3.0 (5 Elements Production / Samuel Bitton, Wikimedia Commons)",
        "url": "https://commons.wikimedia.org/wiki/File:%22MAJESTICS_-_Naissance_d%27une_photographie%22.webm",
        "style": "Live-action alpine documentary capturing landscape photography across rugged Swiss mountain peaks, snowfields, lakes, and forests with outdoor wind, narration, and documentary score.",
    },
    "nobu_restaurant": {
        "category": "live",
        "title": "24 Hours in a Celebrity Chef Restaurant: NOBU",
        "license": "CC-BY 3.0 (Wikimedia Commons)",
        "url": "https://commons.wikimedia.org/wiki/File:24_Hours_in_a_Celebrity_Chef_Restaurant-_NOBU.webm",
        "style": "Live-action culinary documentary inside a busy restaurant kitchen and dining room showing chefs preparing dishes, plated cuisine, speech, and crisp kitchen foley.",
    },
    "nature_of_australia": {
        "category": "live",
        "title": "Nature of Australia (16mm Documentary)",
        "license": "CC-BY 3.0 (ssimp.le, Wikimedia Commons)",
        "url": "https://commons.wikimedia.org/wiki/File:Kodak_16mm_film_(nature_documentary)_-_Nature_of_Australia.webm",
        "style": "Live-action 16mm film nature documentary shot in Lamington National Park featuring subtropical rainforest canopy, streams, wildlife, and field-recorded stereo ambience.",
    },
    "agroecology": {
        "category": "live",
        "title": "Agroecology for Local Food Security",
        "license": "CC-BY 3.0 (Wikimedia Commons)",
        "url": "https://commons.wikimedia.org/wiki/File:Agroecology_for_Local_Food_Security_(Fifth_Plenary_Showreel).webm",
        "style": "Live-action agricultural documentary filming farmers, rural fields, harvests, markets, and community landscapes with spoken narration and field sound.",
    },
    "mink_invasion": {
        "category": "live",
        "title": "Mink Invasion",
        "license": "CC-BY 3.0 (Wikimedia Commons)",
        "url": "https://commons.wikimedia.org/wiki/File:Mink_Invasion.webm",
        "style": "Live-action wildlife and coastal ecology documentary showing wild animals, waterways, field researchers, narration, and natural outdoor soundscapes.",
    },
    "pejuang_tol_jakarta": {
        "category": "live",
        "title": "Pejuang Tol Kebon Jeruk - Part 1",
        "license": "CC-BY 3.0 (Wikimedia Commons)",
        "url": "https://commons.wikimedia.org/wiki/File:Pejuang_Tol_Kebon_Jeruk_-_Part_1_(T11)_Poris_Plawad-Bundaran_Senayan_(short_documentary).webm",
        "style": "Live-action urban transit documentary filming city buses, highway traffic, commuters, and Jakarta street scenes with authentic traffic and vehicle sound.",
    },
    "terra_x_klimafaktoren": {
        "category": "live",
        "title": "Die wichtigsten Klimafaktoren (ZDF Terra X)",
        "license": "CC-BY 4.0 (ZDF / Terra X, Wikimedia Commons)",
        "url": "https://commons.wikimedia.org/wiki/File:Die_wichtigsten_Klimafaktoren_(ZDF,_Terra_X)_720p_50FPS.webm",
        "style": "Live-action climate science documentary featuring oceans, clouds, polar ice, forests, and atmospheric landscapes with narration and documentary music.",
    },
    # --- 3D animation / VFX CC-BY sources (~25% target) ---
    "sintel": {
        "category": "animation",
        "title": "Sintel",
        "license": "CC-BY 3.0 (Blender Foundation / Durian Open Movie)",
        "url": "https://download.blender.org/demo/movies/Sintel.2010.720p.mkv.zip",
        "style": "3D animated cinematic fantasy drama featuring snowy peaks, deserts, busy marketplaces, interior halls, dragon action, speech, and orchestral/foley audio.",
    },
    "big_buck_bunny": {
        "category": "animation",
        "title": "Big Buck Bunny",
        "license": "CC-BY 3.0 (Blender Foundation / Peach Open Movie)",
        "url": "https://download.blender.org/peach/bigbuckbunny_movies/big_buck_bunny_720p_h264.mov.zip",
        "style": "3D animated bright daylight forest and meadow nature scenes with woodland animals, rapid physical motion, and crisp acoustic foley sound effects.",
    },
    "elephants_dream": {
        "category": "animation",
        "title": "Elephants Dream",
        "license": "CC-BY 2.5 (Blender Foundation / Orange Open Movie)",
        "url": "https://download.blender.org/ED/elephantsdream-720-h264-st-aac.mov",
        "style": "3D animated industrial mechanical architecture, surreal machinery, expressive character close-ups, spoken dialogue, and mechanical sound effects.",
    },
    "caminandes": {
        "category": "animation",
        "title": "Caminandes: Gran Dillama",
        "license": "CC-BY 3.0 (Blender Foundation / Pablo Vazquez)",
        "url": "https://download.blender.org/demo/movies/caminandes_gran_dillama.mp4.zip",
        "style": "3D animated vibrant Patagonian desert landscape, expressive character animation, desert dust/road motion, and playful environmental foley audio.",
    },
}


@dataclass
class CandidateMetrics:
    source_key: str
    source_category: str
    source_title: str
    source_license: str
    source_file: str
    start_s: float
    duration_s: float
    src_width: int
    src_height: int
    sharpness: float
    motion_score: float
    luma_mean: float
    luma_std: float
    clip_pct: float
    audio_rms: float
    audio_rms_db: float
    audio_peak: float
    audio_clip_pct: float
    audio_band_desc: str
    quality_score: float
    passed: bool
    reject_reason: str = ""


def _match_source_key(filename: str) -> str:
    stem = Path(filename).stem.lower()
    if stem in SOURCE_CATALOG:
        return stem
    low = filename.lower()
    if "tears_of_steel" in low or low.startswith("tos"):
        return "tears_of_steel"
    if "sintel" in low:
        return "sintel"
    if "big_buck_bunny" in low or "bigbuckbunny" in low:
        return "big_buck_bunny"
    if "elephantsdream" in low or "elephant" in low:
        return "elephants_dream"
    if "caminandes_1" in low:
        return "caminandes_1"
    if "caminandes_2" in low or "caminandes" in low:
        return "caminandes"
    if "amguleechaalitham" in low:
        return "amguleechaalitham"
    if "college_fees" in low or "collegefees" in low:
        return "college_fees"
    if "herskedal" in low and "eagle" in low:
        return "herskedal_golden_eagle"
    if "herskedal" in low or "time_of_water" in low:
        return "herskedal_time_of_water"
    if "viridian" in low:
        return "viridian"
    if "majestics" in low:
        return "majestics"
    if "nobu" in low:
        return "nobu_restaurant"
    if "nature_of_australia" in low:
        return "nature_of_australia"
    if "agroecology" in low:
        return "agroecology"
    if "mink_invasion" in low:
        return "mink_invasion"
    if "pejuang_tol" in low or "jakarta" in low:
        return "pejuang_tol_jakarta"
    if "terra_x" in low or "klimafaktoren" in low:
        return "terra_x_klimafaktoren"
    return Path(filename).stem.lower()


def _source_category(src_key: str, from_live_dir: bool) -> str:
    if src_key in SOURCE_CATALOG and "category" in SOURCE_CATALOG[src_key]:
        return SOURCE_CATALOG[src_key]["category"]
    return "live" if from_live_dir else "animation"


def _unpack_archives(sources_dir: Path) -> list[Path]:
    if not sources_dir.exists():
        return []
    zips = sorted(sources_dir.glob("*.zip"))
    unpacked_dir = sources_dir / "_unpacked"
    if zips:
        unpacked_dir.mkdir(parents=True, exist_ok=True)
        for zp in zips:
            with zipfile.ZipFile(zp, "r") as zf:
                for member in zf.namelist():
                    if member.startswith("__MACOSX/") or member.endswith("/"):
                        continue
                    ext = Path(member).suffix.lower()
                    if ext not in VIDEO_EXTS:
                        continue
                    target = unpacked_dir / Path(member).name
                    if not target.is_file() or target.stat().st_size == 0:
                        print(f"[unpack] Extracting {member} -> {target.name}", flush=True)
                        with zf.open(member) as src, open(target, "wb") as dst:
                            while True:
                                chunk = src.read(1024 * 1024)
                                if not chunk:
                                    break
                                dst.write(chunk)

    candidates: list[Path] = sorted(sources_dir.iterdir())
    if unpacked_dir.is_dir():
        candidates.extend(sorted(unpacked_dir.iterdir()))
    seen: dict[str, Path] = {}
    for p in candidates:
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("."):
            seen.setdefault(p.name, p)
    return list(seen.values())


def _ffprobe_info(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,width,height,r_frame_rate,channels,sample_rate",
        "-of",
        "json",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    return {
        "duration": float(data["format"]["duration"]),
        "video": v_stream,
        "audio": a_stream,
    }


def _sample_candidate_frames(path: Path, start_s: float, duration_s: float, *, w: int = 320, h: int = 180) -> np.ndarray:
    """Extract 5 RGB frames evenly inside [start_s, start_s + duration_s], center-cropped to 16:9."""
    vf = (
        f"fps=5/{duration_s:.3f},"
        f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={w}:{h}"
    )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{duration_s:.3f}",
        "-i",
        str(path),
        "-an",
        "-vf",
        vf,
        "-frames:v",
        "5",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frame_bytes = w * h * 3
    n = len(raw) // frame_bytes
    if n < 3:
        return np.zeros((0, h, w, 3), dtype=np.uint8)
    return np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, h, w, 3).copy()


def _sample_candidate_audio(path: Path, start_s: float, duration_s: float, sr: int = 44100) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{duration_s:.3f}",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // 8  # 2 ch * float32
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.frombuffer(raw[: n * 8], dtype=np.float32).reshape(n, 2).copy()


def _analyze_audio(wave: np.ndarray, sr: int = 44100) -> tuple[float, float, float, float, str]:
    if wave.size == 0:
        return 0.0, -120.0, 0.0, 100.0, "silent"
    rms = float(np.sqrt(np.mean(wave * wave)))
    rms_db = float(20.0 * math.log10(max(rms, 1e-12)))
    peak = float(np.max(np.abs(wave)))
    clip_pct = float(np.mean(np.abs(wave) > 0.99) * 100.0)

    mono = np.mean(wave, axis=1)
    win = min(len(mono), sr * 4)
    spec = np.abs(np.fft.rfft(mono[:win])) ** 2
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    tot = float(np.sum(spec)) + 1e-12
    low = float(np.sum(spec[freqs < 250.0])) / tot
    mid = float(np.sum(spec[(freqs >= 250.0) & (freqs < 3000.0)])) / tot
    high = float(np.sum(spec[freqs >= 3000.0])) / tot
    tags: list[str] = []
    if mid >= 0.45:
        tags.append("dialogue/mid-rich sound")
    elif low >= 0.50:
        tags.append("deep ambient/bass audio")
    elif high >= 0.25:
        tags.append("crisp bright sound effects")
    else:
        tags.append("balanced full-spectrum soundtrack")
    if rms_db > -20.0:
        tags.append("energetic level")
    elif rms_db > -30.0:
        tags.append("moderate clear level")
    else:
        tags.append("subtle ambient level")
    return rms, rms_db, peak, clip_pct, ", ".join(tags)


def _evaluate_candidate(
    src_path: Path,
    src_key: str,
    src_category: str,
    info: dict[str, Any],
    start_s: float,
    clip_dur_s: float,
) -> CandidateMetrics:
    meta = SOURCE_CATALOG.get(
        src_key,
        {"title": src_path.stem, "license": "CC-BY", "style": "Open-licensed film clip."},
    )
    v_stream = info["video"] or {}
    a_stream = info["audio"]
    w = int(v_stream.get("width", 0))
    h = int(v_stream.get("height", 0))

    if w < 720 or w <= h or a_stream is None:
        return CandidateMetrics(
            source_key=src_key,
            source_category=src_category,
            source_title=meta["title"],
            source_license=meta["license"],
            source_file=src_path.name,
            start_s=round(start_s, 2),
            duration_s=clip_dur_s,
            src_width=w,
            src_height=h,
            sharpness=0.0,
            motion_score=0.0,
            luma_mean=0.0,
            luma_std=0.0,
            clip_pct=100.0,
            audio_rms=0.0,
            audio_rms_db=-120.0,
            audio_peak=0.0,
            audio_clip_pct=100.0,
            audio_band_desc="missing",
            quality_score=0.0,
            passed=False,
            reject_reason="geometry_or_no_audio",
        )

    frames = _sample_candidate_frames(src_path, start_s, clip_dur_s)
    wave = _sample_candidate_audio(src_path, start_s, clip_dur_s)
    rms, rms_db, peak, a_clip_pct, band_desc = _analyze_audio(wave)

    if frames.shape[0] < 3:
        return CandidateMetrics(
            source_key=src_key,
            source_category=src_category,
            source_title=meta["title"],
            source_license=meta["license"],
            source_file=src_path.name,
            start_s=round(start_s, 2),
            duration_s=clip_dur_s,
            src_width=w,
            src_height=h,
            sharpness=0.0,
            motion_score=0.0,
            luma_mean=0.0,
            luma_std=0.0,
            clip_pct=100.0,
            audio_rms=rms,
            audio_rms_db=rms_db,
            audio_peak=peak,
            audio_clip_pct=a_clip_pct,
            audio_band_desc=band_desc,
            quality_score=0.0,
            passed=False,
            reject_reason="short_decode",
        )

    gray = (
        0.299 * frames[:, :, :, 0].astype(np.float32)
        + 0.587 * frames[:, :, :, 1].astype(np.float32)
        + 0.114 * frames[:, :, :, 2].astype(np.float32)
    )
    lap = (
        4.0 * gray[:, 1:-1, 1:-1]
        - gray[:, :-2, 1:-1]
        - gray[:, 2:, 1:-1]
        - gray[:, 1:-1, :-2]
        - gray[:, 1:-1, 2:]
    )
    sharpness = float(np.mean(np.var(lap, axis=(1, 2))))
    luma_mean = float(np.mean(gray))
    luma_std = float(np.mean(np.std(gray, axis=(1, 2))))
    min_frame_luma = float(np.min(np.mean(gray, axis=(1, 2))))
    min_frame_std = float(np.min(np.std(gray, axis=(1, 2))))
    clip_pct = float(np.mean((gray < 6.0) | (gray > 250.0)) * 100.0)
    motion_score = float(np.mean(np.abs(np.diff(gray, axis=0))))

    reject = ""
    if luma_mean < 18.0 or luma_mean > 235.0 or min_frame_luma < 14.0:
        reject = "exposure_out_of_range"
    elif luma_std < 16.0 or min_frame_std < 14.0:
        reject = "low_contrast_or_title_card"
    elif clip_pct > 32.0:
        reject = "heavy_black_or_white_clip"
    elif sharpness < 14.0:
        reject = "blurry"
    elif motion_score < 2.2 or motion_score > 78.0:
        reject = "static_or_flash_cut"
    elif rms < 0.006 or rms > 0.45:
        reject = "audio_rms_out_of_range"
    elif a_clip_pct >= 2.0:
        reject = "audio_clipped"

    passed = reject == ""
    q_score = (
        math.log1p(sharpness) * math.log1p(motion_score) * min(rms / 0.02, 1.5)
        if passed
        else 0.0
    )

    return CandidateMetrics(
        source_key=src_key,
        source_category=src_category,
        source_title=meta["title"],
        source_license=meta["license"],
        source_file=src_path.name,
        start_s=round(start_s, 2),
        duration_s=clip_dur_s,
        src_width=w,
        src_height=h,
        sharpness=round(sharpness, 2),
        motion_score=round(motion_score, 2),
        luma_mean=round(luma_mean, 2),
        luma_std=round(luma_std, 2),
        clip_pct=round(clip_pct, 2),
        audio_rms=round(rms, 5),
        audio_rms_db=round(rms_db, 2),
        audio_peak=round(peak, 4),
        audio_clip_pct=round(a_clip_pct, 3),
        audio_band_desc=band_desc,
        quality_score=round(q_score, 3),
        passed=passed,
        reject_reason=reject,
    )


def _probe_omlx_vlm() -> tuple[str | None, dict[str, Any]]:
    """Probe local oMLX using env OMLX_API_KEY only (never reads ~/.omlx/settings.json)."""
    base = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8001/v1").rstrip("/")
    key = os.environ.get("OMLX_API_KEY", "").strip()
    probe_meta: dict[str, Any] = {
        "probed": True,
        "base_url": base,
        "api_key_env_present": bool(key),
        "reachable_vlm": None,
        "status": "pending",
    }
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"{base}/models", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id", "") for m in payload.get("data", []) if m.get("id")]
            for m in models:
                if any(tok in m.lower() for tok in ("vl", "vision", "qwen3.5", "qwen2.5-vl")):
                    probe_meta["reachable_vlm"] = m
                    probe_meta["status"] = "ok"
                    return m, probe_meta
            chosen = models[0] if models else None
            probe_meta["reachable_vlm"] = chosen
            probe_meta["status"] = "ok" if chosen else "no_models"
            return chosen, probe_meta
    except urllib.error.HTTPError as exc:
        probe_meta["status"] = f"http_{exc.code}"
        return None, probe_meta
    except Exception as exc:
        probe_meta["status"] = f"unreachable:{type(exc).__name__}"
        return None, probe_meta


def _build_baseline_caption(m: CandidateMetrics) -> str:
    cat = SOURCE_CATALOG.get(m.source_key, {})
    style = cat.get("style", "High-definition open-licensed scene.")
    lic_short = m.source_license.split("(")[0].strip() or "CC-BY"
    if m.luma_mean < 55:
        lighting = "dim moody lighting with strong shadow contrast"
    elif m.luma_mean < 120:
        lighting = "balanced cinematic lighting"
    else:
        lighting = "bright daylight or vivid well-lit scene"

    if m.motion_score >= 16.0:
        motion_desc = "dynamic rapid character and camera motion"
    elif m.motion_score >= 7.0:
        motion_desc = "steady fluid subject and camera movement"
    else:
        motion_desc = "subtle controlled movement and atmospheric continuity"

    return (
        f"Excerpt from {lic_short} film {m.source_title}: {style} "
        f"This segment features {lighting} and {motion_desc}, "
        f"accompanied by synchronized stereo audio ({m.audio_band_desc})."
    )


def _export_clip(src: Path, start_s: float, dur_s: float, dst_mp4: Path, thumb_png: Path) -> None:
    vf = (
        "scale=1280:720:force_original_aspect_ratio=increase:flags=lanczos,"
        "crop=1280:720,setsar=1"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{dur_s:.3f}",
        "-i",
        str(src),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True)

    cmd_t = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{dur_s * 0.5:.2f}",
        "-i",
        str(dst_mp4),
        "-frames:v",
        "1",
        "-vf",
        "scale=256:144",
        str(thumb_png),
    ]
    subprocess.run(cmd_t, check=True)


def _render_contact_sheet(items: list[tuple[str, Path]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(items)
    cols = 10
    rows = max(1, (n + cols - 1) // cols)
    tw, th = 256, 144
    banner = 20
    cw, ch = tw, th + banner
    canvas = Image.new("RGB", (cols * cw, rows * ch), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    for idx, (clip_id, thumb_p) in enumerate(items):
        r, c = divmod(idx, cols)
        x0, y0 = c * cw, r * ch
        draw.rectangle([x0, y0, x0 + cw - 1, y0 + banner - 1], fill=(24, 28, 38))
        draw.text((x0 + 6, y0 + 4), clip_id, fill=(235, 240, 248))
        with Image.open(thumb_p) as im:
            canvas.paste(im.convert("RGB"), (x0, y0 + banner))
    canvas.save(str(out_path))


def _audit_precompute_compat(mp4_path: Path, txt_path: Path) -> dict[str, Any]:
    info = _ffprobe_info(mp4_path)
    dur = float(info["duration"])
    avail = int(dur * 12.5 + 1e-6)
    usable_frames = min(125, (avail - 1) // 4 * 4 + 1) if avail >= 1 else 0
    vs = info["video"] or {}
    aus = info["audio"] or {}
    has_audio = info["audio"] is not None
    channels = int(aus.get("channels", 0) or 0)
    sample_rate = int(aus.get("sample_rate", 0) or 0)
    wave = _sample_candidate_audio(mp4_path, 0.0, min(dur, usable_frames / 12.5)) if has_audio and usable_frames >= 5 else np.zeros((0, 2), dtype=np.float32)
    out_audio_rms = float(np.sqrt(np.mean(wave * wave))) if wave.size else 0.0
    txt_ok = txt_path.is_file() and len(txt_path.read_text(encoding="utf-8").strip()) > 20
    ok = (
        int(vs.get("width", 0)) == 1280
        and int(vs.get("height", 0)) == 720
        and has_audio
        and channels == 2
        and sample_rate == 44100
        and out_audio_rms > 1e-5
        and usable_frames >= 97
        and txt_ok
    )
    return {
        "width": int(vs.get("width", 0)),
        "height": int(vs.get("height", 0)),
        "duration_s": round(dur, 2),
        "usable_12_5fps_frames": usable_frames,
        "has_audio": has_audio,
        "audio_channels": channels,
        "audio_sample_rate": sample_rate,
        "exported_audio_rms": round(out_audio_rms, 5),
        "txt_ok": txt_ok,
        "ok": ok,
    }


def _select_diverse_clips(
    by_source: dict[str, list[CandidateMetrics]],
    target_total: int,
    min_spacing_s: float = 10.0,
    max_per_source: int = 0,
) -> list[CandidateMetrics]:
    """Select up to target_total non-overlapping diverse clips balanced across sources."""
    if target_total <= 0 or not by_source:
        return []
    selected: list[CandidateMetrics] = []
    pools: dict[str, list[CandidateMetrics]] = {}
    for key, cands in by_source.items():
        passing = sorted((c for c in cands if c.passed), key=lambda c: -c.quality_score)
        kept: list[CandidateMetrics] = []
        for c in passing:
            if all(abs(c.start_s - k.start_s) >= min_spacing_s for k in kept):
                kept.append(c)
                if max_per_source > 0 and len(kept) >= max_per_source:
                    break
        if kept:
            pools[key] = kept

    active_keys = sorted(pools.keys())
    cursors = {k: 0 for k in active_keys}
    while len(selected) < target_total and active_keys:
        next_active: list[str] = []
        for k in active_keys:
            if len(selected) >= target_total:
                break
            idx = cursors[k]
            if idx < len(pools[k]):
                selected.append(pools[k][idx])
                cursors[k] = idx + 1
                if cursors[k] < len(pools[k]):
                    next_active.append(k)
        active_keys = next_active

    return sorted(selected, key=lambda c: (0 if c.source_category == "live" else 1, c.source_key, c.start_s))


def main() -> int:
    ap = argparse.ArgumentParser(description="Curate and quality-filter public CC-BY dataset for MAGI-2")
    ap.add_argument("--sources-dir", default=str(DEFAULT_SOURCES_DIR))
    ap.add_argument("--live-sources-dir", default=str(DEFAULT_LIVE_SOURCES_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--contact-sheet", default=str(DEFAULT_CONTACT_SHEET))
    ap.add_argument("--target-clips", type=int, default=100)
    ap.add_argument("--live-quota", type=int, default=80)
    ap.add_argument("--anim-quota", type=int, default=20)
    ap.add_argument("--max-clips-per-source", type=int, default=2)
    ap.add_argument("--clip-seconds", type=float, default=8.0)
    args = ap.parse_args()

    if args.live_quota + args.anim_quota != args.target_clips:
        raise SystemExit(
            f"--live-quota ({args.live_quota}) + --anim-quota ({args.anim_quota}) "
            f"must equal --target-clips ({args.target_clips})"
        )

    sources_dir = Path(args.sources_dir)
    live_sources_dir = Path(args.live_sources_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in list(out_dir.glob("*.mp4")) + list(out_dir.glob("*.txt")):
        stale.unlink(missing_ok=True)
    thumbs_dir = out_dir / "_thumbs_tmp"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    vlm_model, omlx_probe = _probe_omlx_vlm()
    # Baseline metadata+telemetry caption generator is used directly unless an explicit VLM pass is run.
    caption_mode = BASELINE_CAPTION_MODE
    print(f"[curate] omlx_probe={omlx_probe['status']} caption_mode={caption_mode}", flush=True)

    tagged_sources: list[tuple[Path, bool]] = []
    for meta_dir in (live_sources_dir, sources_dir):
        sidecar = meta_dir / "_source_catalog.json"
        if sidecar.is_file():
            try:
                extra_cat = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(extra_cat, dict):
                    SOURCE_CATALOG.update(extra_cat)
            except Exception as exc:
                print(f"[curate] Warning: failed to load {sidecar}: {exc}", flush=True)

    seen_files: set[str] = set()
    for p in _unpack_archives(live_sources_dir):
        if p.name not in seen_files:
            tagged_sources.append((p, True))
            seen_files.add(p.name)
    for p in _unpack_archives(sources_dir):
        if p.name not in seen_files:
            tagged_sources.append((p, False))
            seen_files.add(p.name)

    if not tagged_sources:
        raise SystemExit(f"No source videos found in {live_sources_dir} or {sources_dir}")
    print(f"[curate] Found {len(tagged_sources)} source movies: {[p.name for p, _ in tagged_sources]}", flush=True)

    source_map: dict[str, Path] = {p.name: p for p, _ in tagged_sources}
    live_by_source: dict[str, list[CandidateMetrics]] = {}
    anim_by_source: dict[str, list[CandidateMetrics]] = {}
    reject_counts: dict[str, int] = {}
    total_scanned = 0
    total_passed = 0

    for src, from_live_dir in tagged_sources:
        info = _ffprobe_info(src)
        dur = float(info["duration"])
        src_key = _match_source_key(src.name)
        src_cat = _source_category(src_key, from_live_dir)

        min_intro = 4.0 if dur < 120.0 else 12.0
        main_start = max(min_intro, dur * 0.08)
        main_end = min(dur - args.clip_seconds - 2.0, dur * 0.78)
        if main_end <= main_start:
            main_start = max(1.0, dur * 0.05)
            main_end = max(main_start + 1.0, dur - args.clip_seconds - 1.0)

        span = max(1.0, main_end - main_start)
        stride = max(4.0, span / 12.0) if span < 40.0 else max(8.0, span / 60.0)
        starts: list[float] = []
        t = main_start
        while t <= main_end:
            starts.append(t)
            t += stride

        cands: list[CandidateMetrics] = []
        for s in starts:
            m = _evaluate_candidate(src, src_key, src_cat, info, s, float(args.clip_seconds))
            cands.append(m)
            total_scanned += 1
            if m.passed:
                total_passed += 1
            else:
                reject_counts[m.reject_reason] = reject_counts.get(m.reject_reason, 0) + 1

        bucket = live_by_source if src_cat == "live" else anim_by_source
        bucket.setdefault(src_key, []).extend(cands)
        print(
            f"[scan:{src_cat:9s}:{src_key:26s}] dur={dur:6.1f}s scanned={len(cands):3d} passed={sum(c.passed for c in cands):3d}",
            flush=True,
        )

    max_per_src = int(args.max_clips_per_source)
    selected_live = _select_diverse_clips(
        live_by_source,
        target_total=int(args.live_quota),
        min_spacing_s=10.0,
        max_per_source=max_per_src,
    )
    selected_anim = _select_diverse_clips(
        anim_by_source,
        target_total=int(args.anim_quota),
        min_spacing_s=10.0,
        max_per_source=max_per_src,
    )
    selected = selected_live + selected_anim
    print(
        f"[select] total_scanned={total_scanned} total_passed={total_passed} "
        f"live={len(selected_live)}/{args.live_quota} anim={len(selected_anim)}/{args.anim_quota} "
        f"total={len(selected)}/{args.target_clips} max_per_source={max_per_src}",
        flush=True,
    )

    exported_records: list[dict[str, Any]] = []
    sheet_items: list[tuple[str, Path]] = []
    compat_ok = 0

    for idx, m in enumerate(selected, start=1):
        clip_id = f"{idx:03d}_{m.source_key}_{int(round(m.start_s)):04d}s"
        mp4_path = out_dir / f"{clip_id}.mp4"
        txt_path = out_dir / f"{clip_id}.txt"
        thumb_path = thumbs_dir / f"{clip_id}.png"

        src_path = source_map[m.source_file]
        _export_clip(src_path, m.start_s, m.duration_s, mp4_path, thumb_path)
        caption = _build_baseline_caption(m)
        txt_path.write_text(caption + "\n", encoding="utf-8")

        compat = _audit_precompute_compat(mp4_path, txt_path)
        if compat["ok"]:
            compat_ok += 1

        sheet_items.append((clip_id, thumb_path))
        rec = {
            "clip_id": clip_id,
            "mp4": mp4_path.name,
            "txt": txt_path.name,
            "size_bytes": mp4_path.stat().st_size,
            "caption": caption,
            **asdict(m),
            "precompute_compat": compat,
        }
        exported_records.append(rec)

    contact_sheet_path = Path(args.contact_sheet)
    _render_contact_sheet(sheet_items, contact_sheet_path)

    for _, tp in sheet_items:
        tp.unlink(missing_ok=True)
    thumbs_dir.rmdir()

    per_source_counts: dict[str, int] = {}
    per_category_counts: dict[str, int] = {"live": 0, "animation": 0}
    for rec in exported_records:
        k = rec["source_key"]
        per_source_counts[k] = per_source_counts.get(k, 0) + 1
        cat = rec["source_category"]
        per_category_counts[cat] = per_category_counts.get(cat, 0) + 1

    total_bytes = sum(r["size_bytes"] for r in exported_records)
    live_n = per_category_counts.get("live", 0)
    anim_n = per_category_counts.get("animation", 0)
    total_n = max(1, len(exported_records))

    manifest = {
        "ok": (
            len(exported_records) == int(args.target_clips)
            and live_n == int(args.live_quota)
            and anim_n == int(args.anim_quota)
            and compat_ok == len(exported_records)
        ),
        "caption_mode": caption_mode,
        "omlx_probe": omlx_probe,
        "caption_note": (
            "Captions pair verified CC-BY source scene/sound context with per-clip visual brightness/motion and stereo frequency telemetry. "
            "Ready for optional VLM caption upgrade once OMLX_API_KEY is supplied, or direct use in train_precompute.py."
        ),
        "target_clips": int(args.target_clips),
        "live_quota": int(args.live_quota),
        "anim_quota": int(args.anim_quota),
        "selected_clips": len(exported_records),
        "live_action_clips": live_n,
        "animation_clips": anim_n,
        "live_action_pct": round(100.0 * live_n / total_n, 1),
        "animation_pct": round(100.0 * anim_n / total_n, 1),
        "precompute_compat_passed": compat_ok,
        "distinct_sources": len(per_source_counts),
        "max_clips_per_source": max(per_source_counts.values()) if per_source_counts else 0,
        "max_clips_per_source_limit": max_per_src,
        "total_scanned_candidates": total_scanned,
        "total_passed_candidates": total_passed,
        "reject_counts": reject_counts,
        "per_category_counts": per_category_counts,
        "per_source_counts": per_source_counts,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "contact_sheet": str(contact_sheet_path),
        "quality_gates": {
            "geometry": "source width >= 720 and width > height, exported 1280x720 H.264 + 44.1kHz stereo AAC 8.0s",
            "non_credit_window": "8% to 78% of source duration",
            "sharpness_min": 14.0,
            "luma_mean_range": [18.0, 235.0],
            "min_frame_luma_min": 14.0,
            "luma_std_min": 16.0,
            "min_frame_std_min": 14.0,
            "clip_pct_max": 32.0,
            "motion_score_range": [2.2, 78.0],
            "audio_rms_range": [0.006, 0.45],
            "audio_clip_pct_max": 2.0,
        },
        "sources": {
            k: SOURCE_CATALOG[k]
            for k in sorted(per_source_counts.keys())
            if k in SOURCE_CATALOG
        },
        "clips": exported_records,
    }
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[curate] DONE: {len(exported_records)} clips (live={live_n}, anim={anim_n}, {manifest['total_size_mb']} MB), "
        f"compat={compat_ok}/{len(exported_records)}, contact_sheet={contact_sheet_path}",
        flush=True,
    )
    return 0 if manifest["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
