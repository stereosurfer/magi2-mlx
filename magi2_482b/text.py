"""Pure-MLX 62-layer streaming Qwen3.5-27B text encoder wrapper for MAGI-2 482B.

Reuses magi2_mlx.text_encoder (which auto-detects mlx-community's pre-added +1.0 RMSNorm weights and runs in
~0.77 GiB peak GPU memory) while rendering MAGI-2 482B's exact chat template and JSON-to-Markdown captions
with zero PyTorch and zero Jinja2 dependencies.
"""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from magi2_mlx.text_encoder import Qwen35StreamingEncoder, convert_qwen35_text_encoder

RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
AUDIO_PLACEHOLDER = "[音频素材]"
MAX_PROMPT_TOKENS = 16384
MAX_HEADING_LEVEL = 6


def _drop_empty(value: Any) -> Any:
    if isinstance(value, str):
        return value if value.strip() else None
    if isinstance(value, dict):
        kept = {str(k): c for k, c in ((k, _drop_empty(c)) for k, c in value.items()) if c is not None}
        return kept or None
    if isinstance(value, list):
        kept = [c for c in map(_drop_empty, value) if c is not None]
        return kept or None
    return value


def _is_plain(value: Any) -> bool:
    return not isinstance(value, (dict, list))


def _is_one_line(value: Any) -> bool:
    return _is_plain(value) or (isinstance(value, list) and all(map(_is_plain, value)))


def _md_text(value: Any) -> str:
    if isinstance(value, str):
        return value.replace("\r\n", "\\n").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return json.dumps(value, ensure_ascii=False)


def _md_heading(level: int, title: str) -> str:
    return f"{'#' * level} {title}" if level <= MAX_HEADING_LEVEL else f"*{title}*"


def _md_render(key: str | None, value: Any, level: int, lines: list[str]) -> None:
    if _is_plain(value):
        lines.append(_md_text(value) if key is None else f"{key}:{_md_text(value)}")
    elif isinstance(value, list):
        if key is not None:
            if all(map(_is_plain, value)):
                lines.append(f"{key}:" + " | ".join(map(_md_text, value)))
                return
            lines += [_md_heading(level, key), ""]
        for idx, item in enumerate(value, start=1):
            title = f"{key}{idx}" if key else f"item{idx}"
            if _is_plain(item):
                lines.append(f"{title}:{_md_text(item)}")
            elif isinstance(item, list):
                lines += [_md_heading(level + 1, title), ""]
                _md_render(None, item, level + 2, lines)
            else:
                lines += [_md_heading(level + 1, title), ""]
                _md_render_fields(item, level + 2, lines)
                lines.append("")
    else:
        if key is not None:
            lines += [_md_heading(level, key), ""]
        _md_render_fields(value, level + (key is not None), lines)


def _md_render_fields(obj: dict[str, Any], level: int, lines: list[str]) -> None:
    pairs = sorted(obj.items(), key=lambda pair: not _is_one_line(pair[1]))
    for idx, (key, child) in enumerate(pairs):
        if idx and not _is_plain(child) and lines and lines[-1] != "":
            lines.append("")
        _md_render(key, child, level, lines)


def render_markdown(data: Any) -> str:
    """Render a MAGI-2 JSON caption (dict or JSON string) into exact upstream Markdown."""
    if isinstance(data, str):
        data = json.loads(data.strip())
    data = _drop_empty(data)
    if data is None:
        return ""
    lines: list[str] = []
    if isinstance(data, dict):
        for idx, (key, child) in enumerate(data.items()):
            if idx:
                lines.append("")
            _md_render(key, child, 1, lines)
    else:
        _md_render(None, data, 1, lines)

    out: list[str] = []
    blanks = 0
    for line in lines:
        blanks = blanks + 1 if line == "" else 0
        if blanks <= 1:
            out.append(line.rstrip())
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out) + "\n"


def load_prompt_text(prompt: str | None = None, prompt_file: str | Path | None = None) -> str:
    """Load prompt string or render a .json prompt caption into upstream Markdown."""
    if prompt_file is not None:
        pf = Path(prompt_file)
        raw = pf.read_text(encoding="utf-8").strip()
        if pf.suffix.lower() == ".json":
            return render_markdown(raw)
        return raw
    if not prompt:
        raise ValueError("Must supply --prompt or --prompt-file")
    return prompt.strip()


def build_482b_prompt_tokens(
    tokenizer_dir: str | Path,
    prompt: str,
    ref_groups: Sequence[dict[str, Any]] = (),
) -> tuple[list[int], int]:
    """Build Qwen3.5 chat-template token IDs matching upstream MAGI-2 482B text_encoder.py verbatim."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    parts: list[str] = [RULES]
    counts = {"image": 0, "video": 0, "audio": 0}
    for ordinal, group in enumerate(ref_groups, 1):
        kind = next(k for k in ("image", "video", "audio") if group.get(k + "_path"))
        counts[kind] += 1
        name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
        parts.append(f"ref_{ordinal} / {name}_{counts[kind]}: ")
        parts.append(AUDIO_PLACEHOLDER if kind == "audio" else f"[{name}_{counts[kind]}]")
        parts.append("\n")

    prefix_text = "".join(parts) + USER_PROMPT_LABEL
    prefix_ids = tok.encode("<|im_start|>user\n" + prefix_text, add_special_tokens=False)
    delimiter = tok.encode("\n", add_special_tokens=False)
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    if len(prompt_ids) > MAX_PROMPT_TOKENS:
        raise ValueError(f"Prompt exceeds MAX_PROMPT_TOKENS={MAX_PROMPT_TOKENS}: got {len(prompt_ids)}")
    suffix_ids = tok.encode("<|im_end|>\n", add_special_tokens=False)
    new_ids = prefix_ids + delimiter + prompt_ids + suffix_ids
    prompt_start = len(prefix_ids) + len(delimiter)
    return new_ids, prompt_start


def encode_482b_prompt_streaming(
    streaming_dir: str | Path,
    prompt: str,
    *,
    ref_groups: Sequence[dict[str, Any]] = (),
    window: int = 2,
) -> tuple[mx.array, dict[str, Any]]:
    """Encode prompt via 62-layer streaming pure-MLX Qwen3.5-27B (zero PyTorch, ~0.77 GiB RAM)."""
    t0 = time.perf_counter()
    token_ids, prompt_start = build_482b_prompt_tokens(streaming_dir, prompt, ref_groups=ref_groups)
    enc = Qwen35StreamingEncoder(streaming_dir, window=window)
    try:
        embeds = enc._read_embeddings(token_ids)
        hidden = embeds.astype(mx.bfloat16)[None, :, :]
        mx.eval(hidden)
        for idx, layer in enumerate(enc.layers):
            with enc._layer_source.layer(idx) as weights:
                hidden = layer(hidden, weights)
                mx.eval(hidden)
        feat = hidden[0, prompt_start:].astype(mx.bfloat16)
        mx.eval(feat)
        feat_np = np.asarray(feat.astype(mx.float32)).copy()
    finally:
        enc.close()
        del enc
        gc.collect()
        mx.clear_cache()

    if not np.isfinite(feat_np).all():
        raise RuntimeError("Qwen3.5-27B streaming encoder produced non-finite hidden states")
    rms = float(np.sqrt(np.mean(feat_np * feat_np)))
    dt = time.perf_counter() - t0
    stats = {
        "total_tokens": len(token_ids),
        "prompt_start": prompt_start,
        "feature_shape": list(feat_np.shape),
        "feature_rms": round(rms, 4),
        "encode_s": round(dt, 2),
        "source_norms_pre_added": True,
    }
    print(
        f"[text-482b] encoded {feat_np.shape} (total={len(token_ids)}, start={prompt_start}, "
        f"rms={rms:.4f}) in {dt:.2f}s",
        flush=True,
    )
    return mx.array(feat_np).astype(mx.bfloat16), stats


def ensure_streaming_qwen35(src_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Convert Qwen3.5-27B-OptiQ-4bit -> 62-layer aligned streaming dir once."""
    out = Path(out_dir)
    if (out / "manifest.json").is_file() and (out / "layer_61.safetensors").is_file():
        print(f"[text-482b] reusing converted streaming dir: {out}", flush=True)
        return {"reused": True, "out_dir": str(out)}
    t0 = time.perf_counter()
    res = convert_qwen35_text_encoder(src_dir, out, skip_layer=2)
    res["convert_s"] = round(time.perf_counter() - t0, 2)
    print(
        f"[text-482b] converted {res['n_layers_used']}L (norms_pre_added={res['source_norms_pre_added']}) "
        f"in {res['convert_s']}s -> {out}",
        flush=True,
    )
    return res
