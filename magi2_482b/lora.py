"""Zero-PyTorch pure-MLX runtime LoRA loader & bypass injector for MAGI-2 482B NVFP4 (e.g. DMD2 6-step Turbo)."""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

EDGE_LAYERS = frozenset({0, 1, 38, 39})


@dataclass(frozen=True)
class LoRAAdapter:
    """Low-rank runtime bypass delta: y += ((x @ a.T) @ b.T) * scale."""

    a: mx.array  # [rank, in_features] bfloat16
    b: mx.array  # [out_features, rank] bfloat16
    scale: float
    rank: int
    alpha: float
    target: str


@dataclass
class Magi2LoRABundle:
    """Parsed MAGI-2 LoRA grouped by layer index -> submodule key (e.g. 'attention.linear_qkv')."""

    path: str
    strength: float
    metadata: dict[str, Any]
    by_layer: dict[int, dict[str, LoRAAdapter]]
    skipped_layers: list[int]

    @property
    def total_adapters(self) -> int:
        return sum(len(v) for v in self.by_layer.values())

    def for_layer(self, layer_idx: int) -> dict[str, LoRAAdapter]:
        return self.by_layer.get(layer_idx, {})


def _read_safetensors_raw(path: Path) -> tuple[dict[str, Any], dict[str, mx.array]]:
    """Read a BF16/F16/F32 safetensors file directly into MLX arrays without PyTorch."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        hdr = json.loads(os.pread(fd, hlen, 8).decode("utf-8"))
        meta = hdr.pop("__metadata__", {}) or {}
        base = 8 + hlen
        fsize = os.fstat(fd).st_size
        payload = os.pread(fd, fsize - base, base)
    finally:
        os.close(fd)

    mv = memoryview(payload)
    tensors: dict[str, mx.array] = {}
    for k, info in hdr.items():
        off0, off1 = info["data_offsets"]
        dt = info["dtype"]
        shape = tuple(info["shape"])
        seg = mv[off0:off1]
        if dt == "BF16":
            arr = mx.array(np.frombuffer(seg, dtype=np.uint16).reshape(shape)).view(mx.bfloat16)
        elif dt == "F16":
            arr = mx.array(np.frombuffer(seg, dtype=np.float16).reshape(shape))
        elif dt == "F32":
            arr = mx.array(np.frombuffer(seg, dtype=np.float32).reshape(shape))
        else:
            raise ValueError(f"Unsupported LoRA tensor dtype {dt} for {k}")
        tensors[k] = arr
    return meta, tensors


def load_magi2_lora(
    lora_path: str | Path,
    *,
    strength: float = 1.0,
    skip_edge_layers: bool = True,
    extra_skip_layers: set[int] | None = None,
) -> Magi2LoRABundle:
    """Load a MAGI-2 safetensors LoRA (e.g. magi2_dmd2_v3_4-6step_WIP_g0042.safetensors).

    Auto-skips edge layers {0, 1, 38, 39} by default to avoid colored edge artifacts per DMD2 guide.
    """
    path = Path(lora_path)
    if not path.is_file():
        raise FileNotFoundError(f"LoRA file not found: {path}")

    meta, raw = _read_safetensors_raw(path)
    default_rank = float(meta.get("lora_rank", 0) or 0)
    default_alpha = float(meta.get("lora_alpha", 0) or 0)

    skip = set(EDGE_LAYERS) if skip_edge_layers else set()
    if extra_skip_layers:
        skip.update(extra_skip_layers)

    grouped: dict[str, dict[str, mx.array]] = {}
    for k, arr in raw.items():
        if k.endswith(".lora_A.weight"):
            grouped.setdefault(k[: -len(".lora_A.weight")], {})["A"] = arr
        elif k.endswith(".lora_A"):
            grouped.setdefault(k[: -len(".lora_A")], {})["A"] = arr
        elif k.endswith(".lora_B.weight"):
            grouped.setdefault(k[: -len(".lora_B.weight")], {})["B"] = arr
        elif k.endswith(".lora_B"):
            grouped.setdefault(k[: -len(".lora_B")], {})["B"] = arr
        elif k.endswith(".alpha"):
            grouped.setdefault(k[: -len(".alpha")], {})["alpha"] = arr

    by_layer: dict[int, dict[str, LoRAAdapter]] = {}
    skipped_found: set[int] = set()
    for base_key, parts in sorted(grouped.items()):
        if "A" not in parts or "B" not in parts:
            continue
        segs = base_key.split(".")
        if len(segs) < 4 or segs[0] != "block" or segs[1] != "layers":
            continue
        layer_idx = int(segs[2])
        if layer_idx in skip:
            skipped_found.add(layer_idx)
            continue
        subpath = ".".join(segs[3:])
        a_arr = parts["A"].astype(mx.bfloat16)
        b_arr = parts["B"].astype(mx.bfloat16)
        rank = int(a_arr.shape[0]) if a_arr.shape[0] > 0 else int(default_rank)
        if "alpha" in parts:
            alpha = float(np.asarray(parts["alpha"].astype(mx.float32)).item())
        elif default_alpha > 0:
            alpha = default_alpha
        else:
            alpha = float(rank)
        scale = float(strength) * (alpha / float(rank))
        mx.eval(a_arr, b_arr)
        by_layer.setdefault(layer_idx, {})[subpath] = LoRAAdapter(
            a=a_arr,
            b=b_arr,
            scale=scale,
            rank=rank,
            alpha=alpha,
            target=base_key,
        )

    return Magi2LoRABundle(
        path=str(path),
        strength=float(strength),
        metadata=meta,
        by_layer=by_layer,
        skipped_layers=sorted(skipped_found),
    )
