"""Resumable aria2c downloader for MAGI-2 482B companion checkpoints:
  - sand-ai/MAGI-2-TurboVAED (~428 MB)
  - Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth (~2.8 GB, I2V / R2V encoder)
  - mlx-community/Qwen3.5-27B-OptiQ-4bit (~17.3 GiB, language/tokenizer files for 62L streaming)
  - Optional: Alissonerdx/MAGI-2-ComfyUI DMD2 v3 6-step LoRA (~109 MB, --include-lora)
  - Optional: earlab/EAR_VAE ear_vae_44k.pyt (~592 MB, --include-ear-vae-raw)

Override root directory via MAGI2_482B_HOME (defaults to current working directory).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

BASE = Path(os.environ.get("MAGI2_482B_HOME", "."))
COMP_DIR = BASE / "weights_482b_companions"
ARIA2C = shutil.which("aria2c") or "aria2c"

COMPANIONS: list[tuple[str, str, Path]] = [
    (
        "https://huggingface.co/sand-ai/MAGI-2-TurboVAED/resolve/main/config.json",
        "config.json",
        COMP_DIR / "turbo_vae",
    ),
    (
        "https://huggingface.co/sand-ai/MAGI-2-TurboVAED/resolve/main/model.safetensors",
        "model.safetensors",
        COMP_DIR / "turbo_vae",
    ),
    (
        "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/resolve/main/Wan2.2_VAE.pth",
        "Wan2.2_VAE.pth",
        COMP_DIR / "vae",
    ),
    *[
        (
            f"https://huggingface.co/mlx-community/Qwen3.5-27B-OptiQ-4bit/resolve/main/{fn}",
            fn,
            COMP_DIR / "qwen35_27b_optiq_4bit",
        )
        for fn in [
            "config.json",
            "generation_config.json",
            "kv_config.json",
            "optiq_metadata.json",
            "chat_template.jinja",
            "preprocessor_config.json",
            "processor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "model.safetensors.index.json",
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
            "model-00003-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
        ]
    ],
]


def download_file(url: str, filename: str, dst_dir: Path, conns: int = 8) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    target = dst_dir / filename
    aria_ctrl = Path(f"{target}.aria2")
    if target.is_file() and not aria_ctrl.exists() and target.stat().st_size > 0:
        print(f"[companions] SKIP existing: {target} ({target.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    print(f"[companions] FETCH {filename} -> {dst_dir}", flush=True)
    cmd = [
        ARIA2C,
        "-x", str(conns),
        "-s", str(conns),
        "-c",
        "--file-allocation=none",
        "--max-tries=10",
        "--retry-wait=5",
        "--summary-interval=15",
        "-d", str(dst_dir),
        "-o", filename,
        url,
    ]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--include-lora", action="store_true", help="Also fetch DMD2 v3 4-6 step LoRA (109 MB)")
    ap.add_argument("--include-ear-vae-raw", action="store_true", help="Also fetch earlab/EAR_VAE ear_vae_44k.pyt")
    ap.add_argument("--include-vision", action="store_true", help="Also fetch optiq_vision.safetensors (921 MB)")
    args = ap.parse_args()

    items = list(COMPANIONS)
    if args.include_lora:
        items.append((
            "https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors",
            "magi2_dmd2_v3_4-6step_WIP_g0042.safetensors",
            COMP_DIR / "loras",
        ))
    if args.include_ear_vae_raw:
        items.append((
            "https://huggingface.co/earlab/EAR_VAE/resolve/main/pretrained_weight/ear_vae_44k.pyt",
            "ear_vae_44k.pyt",
            COMP_DIR / "ear_vae",
        ))
    if args.include_vision:
        items.append((
            "https://huggingface.co/mlx-community/Qwen3.5-27B-OptiQ-4bit/resolve/main/optiq_vision.safetensors",
            "optiq_vision.safetensors",
            COMP_DIR / "qwen35_27b_optiq_4bit",
        ))

    for i, (url, fn, dst) in enumerate(items, 1):
        print(f"[{i}/{len(items)}] ", end="", flush=True)
        download_file(url, fn, dst, conns=args.conns)
    print("[companions] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
