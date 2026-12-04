#!/usr/bin/env python3
"""Convert downloaded PyTorch TurboVAED / AudioVAE checkpoints into safetensors for MLX loading.

Intended to run via a Python environment with PyTorch and safetensors installed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

BASE_DIR = Path(os.environ.get("MAGI2_MLX_HOME", str(Path(__file__).resolve().parent)))
CKPT_DIR = BASE_DIR / "weights" / "ckpt"
MLX_CKPT_DIR = BASE_DIR / "weights" / "ckpt_mlx"


def _extract_state_dict(obj: Any) -> dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in ("ema_state_dict", "state_dict", "model_state_dict", "model", "module"):
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict state_dict, got {type(obj)}")
    out: dict[str, torch.Tensor] = {}
    for k, v in obj.items():
        if isinstance(v, torch.Tensor):
            out[str(k)] = v.detach().cpu().contiguous()
    if not out:
        raise ValueError("Extracted empty tensor state_dict")
    return out


def main() -> int:
    MLX_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    # 1. TurboVAED (.ckpt -> safetensors)
    turbo_dir = CKPT_DIR / "turbo_vae"
    turbo_files = sorted(p.name for p in turbo_dir.rglob("*") if p.is_file())
    summary["turbo_vae_files"] = turbo_files
    turbo_ckpt = turbo_dir / "checkpoint.ckpt"
    if not turbo_ckpt.is_file():
        raise FileNotFoundError(f"Missing {turbo_ckpt}")
    raw_turbo = torch.load(str(turbo_ckpt), map_location="cpu", weights_only=False)
    sd_turbo = _extract_state_dict(raw_turbo)
    out_turbo = MLX_CKPT_DIR / "turbo_vaed.safetensors"
    save_file(sd_turbo, str(out_turbo))
    summary["turbo_vaed_safetensors"] = {
        "path": str(out_turbo),
        "num_tensors": len(sd_turbo),
        "bytes": out_turbo.stat().st_size,
        "sample_keys": sorted(sd_turbo.keys())[:8],
    }
    print(f"[convert] TurboVAED -> {out_turbo} ({len(sd_turbo)} tensors, {out_turbo.stat().st_size/2**20:.1f} MiB)", flush=True)

    # 2. Stable Audio Open VAE (use existing safetensors or convert .ckpt/.pth/.pt/.bin)
    aud_dir = CKPT_DIR / "stable-audio-open-1.0"
    aud_files = sorted(str(p.relative_to(aud_dir)) for p in aud_dir.rglob("*") if p.is_file())
    summary["audio_vae_files"] = aud_files
    st_candidates = [p for p in aud_dir.rglob("*.safetensors") if p.is_file()]
    if st_candidates:
        out_aud = st_candidates[0]
        summary["audio_vae_safetensors"] = {
            "path": str(out_aud),
            "converted": False,
            "bytes": out_aud.stat().st_size,
        }
        print(f"[convert] AudioVAE already safetensors -> {out_aud} ({out_aud.stat().st_size/2**20:.1f} MiB)", flush=True)
    else:
        pt_candidates = [
            p for p in aud_dir.rglob("*")
            if p.is_file() and p.suffix in (".ckpt", ".pth", ".pt", ".bin")
        ]
        if not pt_candidates:
            raise FileNotFoundError(f"No weight file found under {aud_dir}: {aud_files}")
        raw_aud = torch.load(str(pt_candidates[0]), map_location="cpu", weights_only=False)
        sd_aud = _extract_state_dict(raw_aud)
        out_aud = MLX_CKPT_DIR / "audio_vae.safetensors"
        save_file(sd_aud, str(out_aud))
        summary["audio_vae_safetensors"] = {
            "path": str(out_aud),
            "converted": True,
            "source": str(pt_candidates[0]),
            "num_tensors": len(sd_aud),
            "bytes": out_aud.stat().st_size,
        }
        print(f"[convert] AudioVAE -> {out_aud} ({len(sd_aud)} tensors, {out_aud.stat().st_size/2**20:.1f} MiB)", flush=True)

    manifest = MLX_CKPT_DIR / "vae_manifest.json"
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[convert] Manifest saved -> {manifest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
