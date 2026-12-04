#!/usr/bin/env python3
"""Download real MAGI-2 Preview VAE (~6.8 GB) and NVFP4 DiT (~71.8 GB) weights locally."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

BASE_DIR = Path(os.environ.get("MAGI2_MLX_HOME", str(Path(__file__).resolve().parent)))
WEIGHTS_DIR = BASE_DIR / "weights"

PREVIEW_REPO = "sand-ai/MAGI-2-preview"
PREVIEW_REV = "2dea51b64db47ee5b4402d36fd90829a0c58913b"
NVFP4_REPO = "colinb83/MAGI-2-preview-NVFP4"


def download_part(part: str) -> None:
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import snapshot_download

    t0 = time.time()
    if part == "audio-vae":
        out_dir = WEIGHTS_DIR / "ckpt"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[download] Starting AudioVAE download into {out_dir} ...", flush=True)
        path = snapshot_download(
            repo_id=PREVIEW_REPO,
            revision=PREVIEW_REV,
            local_dir=str(out_dir),
            allow_patterns=["stable-audio-open-1.0/*"],
        )
        print(f"[download] AudioVAE ready in {time.time() - t0:.1f}s -> {path}", flush=True)
    elif part == "vae":
        out_dir = WEIGHTS_DIR / "ckpt"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[download] Starting VAE download into {out_dir} ...", flush=True)
        path = snapshot_download(
            repo_id=PREVIEW_REPO,
            revision=PREVIEW_REV,
            local_dir=str(out_dir),
            allow_patterns=["turbo_vae/*", "stable-audio-open-1.0/*"],
        )
        print(f"[download] VAE ready in {time.time() - t0:.1f}s -> {path}", flush=True)
    elif part == "dit":
        out_dir = WEIGHTS_DIR / "ckpt-nvfp4"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[download] Starting NVFP4 DiT download into {out_dir} ...", flush=True)
        path = snapshot_download(
            repo_id=NVFP4_REPO,
            local_dir=str(out_dir),
            allow_patterns=["preview/*"],
        )
        print(f"[download] NVFP4 DiT ready in {time.time() - t0:.1f}s -> {path}", flush=True)
    elif part == "all":
        for sub in ("vae", "dit"):
            download_part(sub)
    else:
        raise ValueError(f"Unknown part: {part}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download MAGI-2 Preview AudioVAE, TurboVAE, and NVFP4 DiT weights."
    )
    ap.add_argument(
        "--part",
        choices=("audio-vae", "vae", "dit", "all"),
        required=True,
    )
    args = ap.parse_args()
    download_part(args.part)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
