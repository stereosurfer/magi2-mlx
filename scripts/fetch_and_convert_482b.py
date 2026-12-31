"""Resumable downloader + SHA-256 verifier + zero-PyTorch .mg2l converter for mesmertech/MAGI-2-NVFP4.

Override weight root via MAGI2_482B_HOME (defaults to current working directory).

Usage:
  # Skeleton smoke test (adapters + 4 dense layers + Layer 2 MoE):
  python scripts/fetch_and_convert_482b.py --shards 1,2,3,4,40,41 --conns 8

  # Full 41-shard download + convert (deletes raw .safetensors after SHA-256 + .mg2l header check, ~260 GiB peak):
  python scripts/fetch_and_convert_482b.py --shards 1,2,3,40,41,4-39 --conns 8 --delete-raw
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_482b.layer import MAGIC, convert_mesmertech_shard_to_mlx_bin
from magi2_482b.model import shard_filename_for_index

BASE = Path(os.environ.get("MAGI2_482B_HOME", "."))
RAW_DIR = BASE / "weights_482b_raw"
MG2L_DIR = BASE / "weights_482b_mg2l"
COMP_DIR = BASE / "weights_482b_companions"
HF_BASE_URL = "https://huggingface.co/mesmertech/MAGI-2-NVFP4/resolve/main"
ARIA2C = shutil.which("aria2c") or "aria2c"


def load_sha256_map(sha_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in sha_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def parse_shards(spec: str) -> list[int]:
    if spec.strip().lower() == "all":
        return list(range(1, 42))
    out: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            nums = range(int(lo), int(hi) + 1)
        else:
            nums = [int(part)]
        for x in nums:
            if 1 <= x <= 41 and x not in seen:
                seen.add(x)
                out.append(x)
    return out


def download_file(fname: str, dst_dir: Path, conns: int = 8) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    url = f"{HF_BASE_URL}/{fname}"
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
        "-o", fname,
        url,
    ]
    subprocess.run(cmd, check=True)
    return dst_dir / fname


def verify_mg2l_quick(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 16384:
        return False
    with path.open("rb") as f:
        return f.read(8) == MAGIC


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default="1,2,3,40,41", help="Comma/range list (e.g. 1,2,3,40,41,4-39 or all)")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=MG2L_DIR)
    ap.add_argument("--comp-dir", type=Path, default=COMP_DIR)
    ap.add_argument("--conns", type=int, default=8)
    ap.add_argument("--delete-raw", action="store_true", help="Delete raw safetensors shard after .mg2l verification")
    ap.add_argument("--skip-sha", action="store_true", help="Skip SHA-256 check (not recommended)")
    args = ap.parse_args()

    sha_file = args.raw_dir / "SHA256SUMS"
    if not args.skip_sha and not sha_file.is_file():
        print("[fetch] Fetching SHA256SUMS...", flush=True)
        download_file("SHA256SUMS", args.raw_dir, conns=1)
    stats_file = args.comp_dir / "audio_latent_stats.safetensors"
    if not stats_file.is_file():
        print("[fetch] Fetching audio_latent_stats.safetensors...", flush=True)
        download_file("audio_latent_stats.safetensors", args.comp_dir, conns=1)

    sha_map = load_sha256_map(sha_file) if sha_file.is_file() else {}
    shards = parse_shards(args.shards)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for idx, snum in enumerate(shards, 1):
        raw_name = f"model-{snum:05d}-of-00041.safetensors"
        mg2l_name = shard_filename_for_index(snum)
        dst_mg2l = args.out_dir / mg2l_name
        raw_path = args.raw_dir / raw_name

        if verify_mg2l_quick(dst_mg2l):
            print(f"[{idx}/{len(shards)}] SKIP already converted: {mg2l_name}", flush=True)
            continue

        t0 = time.perf_counter()
        print(f"[{idx}/{len(shards)}] FETCH {raw_name} -> {mg2l_name}", flush=True)
        download_file(raw_name, args.raw_dir, conns=args.conns)

        if not args.skip_sha and raw_name in sha_map:
            got = sha256_file(raw_path)
            exp = sha_map[raw_name]
            if got != exp:
                raise RuntimeError(f"SHA-256 mismatch for {raw_name}: got {got}, expected {exp}")
            print(f"  SHA-256 OK ({got[:16]}...)", flush=True)

        tmp_mg2l = dst_mg2l.with_suffix(".mg2l.tmp")
        stats = convert_mesmertech_shard_to_mlx_bin(raw_path, tmp_mg2l)
        if not verify_mg2l_quick(tmp_mg2l):
            raise RuntimeError(f"Converted .mg2l failed header check: {tmp_mg2l}")
        tmp_mg2l.replace(dst_mg2l)
        print(
            f"  CONVERTED {mg2l_name} ({stats['total_gib']} GiB) in {stats['convert_s']}s "
            f"(wall={time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

        if args.delete_raw and raw_path.is_file():
            raw_path.unlink()
            print(f"  DELETED raw {raw_name} to preserve disk space", flush=True)


if __name__ == "__main__":
    main()
