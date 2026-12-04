#!/usr/bin/env python3
"""Download, verify, convert, and smoke-test offline weights for MAGI-2 MLX.

Pipeline stages:
1. Download ``vae/*`` and ``refiner/*`` from ``sand-ai/MAGI-2-preview`` at pinned revision.
2. Download ``mlx-community/Qwen3.5-27B-OptiQ-4bit`` (excluding ``*mtp*``).
3. Verify ``vae`` and ``refiner`` against ``upstream_ref/scripts/verify_weights.py``.
4. Convert ``Qwen3.5-27B-OptiQ-4bit`` into 16 KiB-aligned streaming shards at
   ``weights/ckpt_mlx/text_encoder_optiq4`` via ``convert_qwen35_text_encoder``.
5. Run lightweight (< 4 GiB) real-weight smoke tests for:
   - ``Qwen35StreamingEncoder`` text encoding
   - ``Wan22Encoder`` + ``encode_image_to_i2v_latent`` I2V encoding
6. Write summary JSON to ``weights/offline_weights_report.json``.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mlx.core as mx  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from magi2_mlx.stfile import PAGE, read_header  # noqa: E402
import magi2_mlx.text_encoder as _text_encoder_mod  # noqa: E402
from magi2_mlx.text_encoder import (  # noqa: E402
    N_LAYERS_USED,
    Qwen35StreamingEncoder,
    convert_qwen35_text_encoder,
)
from magi2_vae_mlx.wan22_encoder import (  # noqa: E402
    Wan22Encoder,
    encode_image_to_i2v_latent,
)

MAGI2_REPO_ID = "sand-ai/MAGI-2-preview"
MAGI2_REVISION = "2dea51b64db47ee5b4402d36fd90829a0c58913b"
TEXT_ENCODER_REPO_ID = "mlx-community/Qwen3.5-27B-OptiQ-4bit"

DEFAULT_CKPT_DIR = REPO_ROOT / "weights" / "ckpt"
DEFAULT_TEXT_SRC_DIR = DEFAULT_CKPT_DIR / "text_encoder_optiq4"
DEFAULT_TEXT_MLX_DIR = REPO_ROOT / "weights" / "ckpt_mlx" / "text_encoder_optiq4"
DEFAULT_VERIFY_SCRIPT = REPO_ROOT / "upstream_ref" / "scripts" / "verify_weights.py"
DEFAULT_TEST_IMAGE = REPO_ROOT / "assets" / "clean40_f020.png"
DEFAULT_REPORT_PATH = REPO_ROOT / "weights" / "offline_weights_report.json"

DEFAULT_PROMPT = "A cinematic red fox walking across fresh blue snow at twilight"
EXTRA_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def download_magi2_components(ckpt_dir: Path) -> dict[str, Any]:
    """Download pinned ``vae/*`` and ``refiner/*`` components from ``sand-ai/MAGI-2-preview``."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    local = snapshot_download(
        repo_id=MAGI2_REPO_ID,
        revision=MAGI2_REVISION,
        local_dir=str(ckpt_dir),
        allow_patterns=["vae/*", "refiner/*"],
    )
    elapsed = time.perf_counter() - t0
    vae_dir = ckpt_dir / "vae"
    refiner_dir = ckpt_dir / "refiner"
    return {
        "repo_id": MAGI2_REPO_ID,
        "revision": MAGI2_REVISION,
        "local_dir": str(local),
        "elapsed_s": round(elapsed, 3),
        "vae_bytes": _dir_size_bytes(vae_dir) if vae_dir.is_dir() else 0,
        "refiner_bytes": _dir_size_bytes(refiner_dir) if refiner_dir.is_dir() else 0,
    }


def download_text_encoder(src_dir: Path) -> dict[str, Any]:
    """Download ``mlx-community/Qwen3.5-27B-OptiQ-4bit`` excluding MTP weights."""
    src_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    local = snapshot_download(
        repo_id=TEXT_ENCODER_REPO_ID,
        local_dir=str(src_dir),
        ignore_patterns=["*mtp*"],
    )
    elapsed = time.perf_counter() - t0
    return {
        "repo_id": TEXT_ENCODER_REPO_ID,
        "local_dir": str(local),
        "elapsed_s": round(elapsed, 3),
        "total_bytes": _dir_size_bytes(src_dir),
    }


def verify_magi2_components(
    ckpt_dir: Path,
    verify_script: Path,
    *,
    sha256: bool = False,
) -> dict[str, Any]:
    """Run upstream ``verify_weights.py`` for ``vae,refiner`` at the pinned revision."""
    cmd = [
        sys.executable,
        str(verify_script),
        "--ckpt",
        str(ckpt_dir),
        "--revision",
        MAGI2_REVISION,
        "--only",
        "vae,refiner",
    ]
    if sha256:
        cmd.append("--sha256")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"verify_weights.py failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return {
        "command": cmd,
        "returncode": proc.returncode,
        "sha256": sha256,
        "elapsed_s": round(elapsed, 3),
        "stdout": proc.stdout.strip(),
    }


def convert_and_validate_text_encoder(src_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Convert Qwen3.5-27B-OptiQ-4bit to 16 KiB-aligned streaming shards and verify layout."""
    t0 = time.perf_counter()
    # mlx-community/Qwen3.5-27B-OptiQ-4bit uses ``language_model.model.*`` and ``vision_tower.*``
    # prefixes; extend upstream prefix lists temporarily without modifying ``magi2_mlx/``.
    orig_checkpoint_prefixes = _text_encoder_mod._CHECKPOINT_PREFIXES
    orig_skipped_prefixes = _text_encoder_mod._SKIPPED_PREFIXES
    try:
        if "language_model.model." not in orig_checkpoint_prefixes:
            _text_encoder_mod._CHECKPOINT_PREFIXES = (
                "language_model.model.",
            ) + orig_checkpoint_prefixes
        if "vision_tower." not in orig_skipped_prefixes:
            _text_encoder_mod._SKIPPED_PREFIXES = orig_skipped_prefixes + ("vision_tower.",)
        summary = convert_qwen35_text_encoder(src_dir=src_dir, out_dir=out_dir)
    finally:
        _text_encoder_mod._CHECKPOINT_PREFIXES = orig_checkpoint_prefixes
        _text_encoder_mod._SKIPPED_PREFIXES = orig_skipped_prefixes
    elapsed = time.perf_counter() - t0

    # Ensure any extra tokenizer/chat template files are present if needed
    copied_extra: list[str] = []
    for fname in EXTRA_TOKENIZER_FILES:
        src_f = src_dir / fname
        dst_f = out_dir / fname
        if src_f.is_file() and not dst_f.is_file():
            shutil.copy2(src_f, dst_f)
            copied_extra.append(fname)

    # Verify embed_tokens + all 62 layer shards exist and are 16 KiB page-aligned
    shard_paths = [out_dir / "embed_tokens.safetensors"] + [
        out_dir / f"layer_{i:02d}.safetensors" for i in range(N_LAYERS_USED)
    ]
    unaligned: list[str] = []
    tensor_counts: list[int] = []
    for sp in shard_paths:
        if not sp.is_file():
            raise FileNotFoundError(f"Missing converted shard: {sp}")
        hdr, data_offset = read_header(sp)
        if data_offset % PAGE != 0:
            unaligned.append(f"{sp.name} (offset={data_offset})")
        tensor_counts.append(len(hdr))
    if unaligned:
        raise RuntimeError(f"Unaligned safetensors shards detected: {unaligned}")

    tok_file = out_dir / "tokenizer.json"
    if not tok_file.is_file():
        raise FileNotFoundError(f"tokenizer.json missing in {out_dir}")

    return {
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "elapsed_s": round(elapsed, 3),
        "n_layers_used": int(summary["n_layers_used"]),
        "n_layer_files": len(summary["layer_files"]),
        "all_63_shards_present": len(shard_paths) == 63,
        "all_shards_16k_aligned": True,
        "page_bytes": PAGE,
        "min_tensors_per_layer": min(tensor_counts[1:]),
        "max_tensors_per_layer": max(tensor_counts[1:]),
        "quant_spec": summary["quant_spec"],
        "tokenizer_files": sorted(set(summary["tokenizer_files"]) | set(copied_extra)),
        "total_bytes": _dir_size_bytes(out_dir),
    }


def _tensor_stats(arr: mx.array) -> dict[str, Any]:
    """Compute finite check and summary statistics in float32."""
    arr_f32 = arr.astype(mx.float32)
    is_finite = bool(mx.all(mx.isfinite(arr_f32)).item())
    return {
        "isfinite": is_finite,
        "min": float(mx.min(arr_f32).item()),
        "max": float(mx.max(arr_f32).item()),
        "mean": float(mx.mean(arr_f32).item()),
        "std": float(mx.std(arr_f32).item()),
    }


def smoke_test_text_encoder(model_dir: Path, prompt: str) -> dict[str, Any]:
    """Run live streaming encode with ``Qwen35StreamingEncoder`` under < 4 GiB peak memory."""
    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    with Qwen35StreamingEncoder(model_dir, window=2) as encoder:
        t_init = time.perf_counter() - t0
        t1 = time.perf_counter()
        out = encoder.encode(prompt)
        mx.eval(out)
        t_encode = time.perf_counter() - t1

    peak_bytes = int(mx.get_peak_memory())
    active_bytes = int(mx.get_active_memory())
    stats = _tensor_stats(out)
    shape = list(out.shape)
    dtype = str(out.dtype)

    if len(shape) != 2 or shape[0] <= 0 or shape[1] != 5120:
        raise AssertionError(f"Unexpected text encoder output shape {shape}; expected [N_tok, 5120]")
    if not stats["isfinite"]:
        raise AssertionError("Text encoder output contains non-finite values")

    del out
    mx.clear_cache()
    gc.collect()
    return {
        "model_dir": str(model_dir),
        "prompt": prompt,
        "shape": shape,
        "dtype": dtype,
        **stats,
        "init_s": round(t_init, 3),
        "encode_s": round(t_encode, 3),
        "total_s": round(t_init + t_encode, 3),
        "peak_memory_bytes": peak_bytes,
        "peak_memory_gib": round(peak_bytes / (1024**3), 4),
        "active_memory_bytes": active_bytes,
    }


def smoke_test_vae_encoder(
    vae_ckpt: Path,
    image_path: Path,
    *,
    height: int = 256,
    width: int = 448,
) -> dict[str, Any]:
    """Run live I2V encode with ``Wan22Encoder`` under < 4 GiB peak memory."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Test image not found: {image_path}")
    mx.clear_cache()
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    encoder = Wan22Encoder.from_pretrained(vae_ckpt, strict=True)
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    latent = encode_image_to_i2v_latent(encoder, image_path, height=height, width=width)
    mx.eval(latent)
    t_encode = time.perf_counter() - t1

    peak_bytes = int(mx.get_peak_memory())
    active_bytes = int(mx.get_active_memory())
    stats = _tensor_stats(latent)
    shape = list(latent.shape)
    dtype = str(latent.dtype)

    expected_shape = [1, 48, 1, height // 16, width // 16]
    if shape != expected_shape:
        raise AssertionError(f"Unexpected VAE latent shape {shape}; expected {expected_shape}")
    if not stats["isfinite"]:
        raise AssertionError("VAE latent contains non-finite values")

    del latent, encoder
    mx.clear_cache()
    gc.collect()
    return {
        "vae_ckpt": str(vae_ckpt),
        "image_path": str(image_path),
        "height": height,
        "width": width,
        "shape": shape,
        "dtype": dtype,
        **stats,
        "load_s": round(t_load, 3),
        "encode_s": round(t_encode, 3),
        "total_s": round(t_load + t_encode, 3),
        "peak_memory_bytes": peak_bytes,
        "peak_memory_gib": round(peak_bytes / (1024**3), 4),
        "active_memory_bytes": active_bytes,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--text-src-dir", type=Path, default=DEFAULT_TEXT_SRC_DIR)
    ap.add_argument("--text-mlx-dir", type=Path, default=DEFAULT_TEXT_MLX_DIR)
    ap.add_argument("--verify-script", type=Path, default=DEFAULT_VERIFY_SCRIPT)
    ap.add_argument("--test-image", type=Path, default=DEFAULT_TEST_IMAGE)
    ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    ap.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--skip-convert", action="store_true")
    ap.add_argument("--sha256", action="store_true", help="Also verify LFS SHA-256 for vae,refiner")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    report: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "magi2_repo": MAGI2_REPO_ID,
        "magi2_revision": MAGI2_REVISION,
        "text_encoder_repo": TEXT_ENCODER_REPO_ID,
    }

    if not args.skip_download:
        print("[1/5] Downloading sand-ai/MAGI-2-preview (vae/*, refiner/*)...", flush=True)
        report["download_magi2"] = download_magi2_components(args.ckpt_dir)
        print(f"      done in {report['download_magi2']['elapsed_s']}s", flush=True)

        print("[2/5] Downloading mlx-community/Qwen3.5-27B-OptiQ-4bit (excluding *mtp*)...", flush=True)
        report["download_text_encoder"] = download_text_encoder(args.text_src_dir)
        print(f"      done in {report['download_text_encoder']['elapsed_s']}s", flush=True)

    if not args.skip_verify:
        if args.verify_script.is_file():
            print("[3/5] Verifying vae,refiner against upstream_ref/scripts/verify_weights.py...", flush=True)
            report["verify_weights"] = verify_magi2_components(
                args.ckpt_dir, args.verify_script, sha256=args.sha256
            )
            print(f"      {report['verify_weights']['stdout']}", flush=True)
        else:
            print(
                f"[3/5] Skipping upstream verify_weights.py (not found at {args.verify_script}); "
                "pass --verify-script to enable.",
                flush=True,
            )
            report["verify_weights"] = {
                "skipped": True,
                "reason": "verify_script not found",
            }

    if not args.skip_convert:
        print("[4/5] Converting Qwen3.5-27B-OptiQ-4bit -> 16 KiB aligned MLX shards...", flush=True)
        report["convert_text_encoder"] = convert_and_validate_text_encoder(
            args.text_src_dir, args.text_mlx_dir
        )
        qspec = report["convert_text_encoder"]["quant_spec"]
        print(
            f"      converted {report['convert_text_encoder']['n_layers_used']} layers, "
            f"format={qspec.get('format')}, default={qspec.get('default')}, "
            f"overrides={len(qspec.get('overrides', {}))}",
            flush=True,
        )

    print("[5/5] Running lightweight (< 4 GiB) live smoke tests...", flush=True)
    t_res = smoke_test_text_encoder(args.text_mlx_dir, args.prompt)
    print(
        f"      Test 1 (Qwen3.5 OptiQ-4bit): shape={t_res['shape']} dtype={t_res['dtype']} "
        f"isfinite={t_res['isfinite']} encode={t_res['encode_s']}s peak={t_res['peak_memory_gib']} GiB",
        flush=True,
    )
    v_res = smoke_test_vae_encoder(args.ckpt_dir / "vae" / "Wan2.2_VAE.pth", args.test_image)
    print(
        f"      Test 2 (Wan2.2_VAE I2V):     shape={v_res['shape']} dtype={v_res['dtype']} "
        f"isfinite={v_res['isfinite']} encode={v_res['encode_s']}s peak={v_res['peak_memory_gib']} GiB",
        flush=True,
    )
    report["smoke_test_text_encoder"] = t_res
    report["smoke_test_vae_encoder"] = v_res

    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report written to {args.report_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
