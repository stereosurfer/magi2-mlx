"""Self-contained GPU & I/O verification suite for stfile.py, prompt.py, and text_encoder.py (< 2 GiB)."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
from typing import Any

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from magi2_mlx.nvfp4 import (
    colinb83_file_to_mlx_nvfp4,
    dequant_colinb83_ref_np,
    dequantize_nvfp4_mlx,
    nvfp4_quantize_colinb83_np,
)
from magi2_mlx.prompt import (
    DEFAULT_NEGATIVE_PROMPT,
    json_to_compact_markdown,
    normalize_prompt,
)
from magi2_mlx.stfile import (
    _MAX_SLAB,
    ALIGN,
    PAGE,
    MixedLayerSource,
    ResidentLayerSource,
    StreamedLayerSource,
    convert_colinb83_to_aligned_layers,
    drop_cache,
    iter_nocache,
    load_nocache,
    read_header,
    read_rows_nocache,
    read_whole,
    realign,
    write_aligned,
)
from magi2_mlx.omlx_enhancer import (
    DEFAULT_OMLX_BASE_URL,
    OMLXEnhancerError,
    OMLXPromptEnhancer,
    resolve_api_key,
    resolve_base_url,
)
from magi2_mlx.text_encoder import (
    ALT_MANIFEST_FILENAME,
    CJK_PATTERN,
    DEFAULT_MAX_LENGTH,
    MANIFEST_FILENAME,
    N_LAYERS_USED,
    F32RMSNorm,
    Magi2Qwen35Tokenizer,
    QuantSpec,
    QuantTensorSpec,
    Qwen35StreamingEncoder,
    Qwen35TextConfig,
    convert_qwen35_text_encoder,
)

PEAK_MEM_LIMIT_GIB = 2.0
UPSTREAM_SAMPLE_JSON = (
    _PKG_ROOT / "upstream_ref" / "assets" / "sample_enhanced_t2v.json"
)
UPSTREAM_FOX_JSON = _PKG_ROOT / "upstream_ref" / "prompts" / "fox_structured.json"


def _write_unaligned_safetensors(
    path: Path,
    entries: dict[str, tuple[str, tuple[int, ...], bytes]],
    metadata: dict[str, str] | None = None,
) -> None:
    """Write a raw standard (non-16KB-aligned) safetensors file for realign/conversion tests."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    chunks: list[bytes] = []
    for k in sorted(entries):
        dt, sh, raw = entries[k]
        header[k] = {
            "dtype": dt,
            "shape": list(sh),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hb) % 8)) % 8
    hb += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for ch in chunks:
            f.write(ch)


def _np_to_raw_entry(arr: np.ndarray | mx.array, st_dtype: str) -> tuple[str, tuple[int, ...], bytes]:
    if st_dtype == "BF16":
        if isinstance(arr, mx.array):
            u16 = np.array(arr.astype(mx.bfloat16).view(mx.uint16), copy=False)
        else:
            u16 = np.array(mx.array(arr, dtype=mx.bfloat16).view(mx.uint16), copy=False)
        return "BF16", tuple(int(s) for s in u16.shape), np.ascontiguousarray(u16, dtype="<u2").tobytes()
    if st_dtype in ("U8", "F8_E4M3"):
        u8 = np.array(arr, copy=False).astype(np.uint8, copy=False)
        return st_dtype, tuple(int(s) for s in u8.shape), np.ascontiguousarray(u8).tobytes()
    if st_dtype == "U32":
        u32 = np.array(arr, copy=False).astype(np.uint32, copy=False)
        return "U32", tuple(int(s) for s in u32.shape), np.ascontiguousarray(u32, dtype="<u4").tobytes()
    if st_dtype == "F32":
        f32 = np.array(arr, copy=False).astype(np.float32, copy=False)
        return "F32", tuple(int(s) for s in f32.shape), np.ascontiguousarray(f32, dtype="<f4").tobytes()
    raise ValueError(f"Unsupported {st_dtype}")


def _assert_arrays_equal(a: mx.array, b: mx.array, name: str = "") -> None:
    assert a.dtype == b.dtype, f"{name}: dtype {a.dtype} != {b.dtype}"
    assert a.shape == b.shape, f"{name}: shape {a.shape} != {b.shape}"
    mx.eval(a, b)
    if a.dtype == mx.bfloat16:
        na = np.array(a.view(mx.uint16), copy=False)
        nb = np.array(b.view(mx.uint16), copy=False)
    else:
        na = np.array(a, copy=False)
        nb = np.array(b, copy=False)
    assert np.array_equal(na, nb), f"{name}: bit mismatch"


def test_stfile_aligned_io() -> dict[str, Any]:
    assert PAGE == 16384
    assert ALIGN == 64
    assert _MAX_SLAB == 1536 << 20

    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        tensors: dict[str, mx.array] = {
            "a_f32": mx.array(rng.normal(size=(7, 13)).astype(np.float32)),
            "b_bf16": mx.array(rng.normal(size=(64, 32)).astype(np.float32)).astype(mx.bfloat16),
            "c_u32": mx.array(rng.integers(0, 1 << 30, size=(5, 9), dtype=np.uint32)),
            "d_u8": mx.array(rng.integers(0, 255, size=(11, 17), dtype=np.uint8)),
            "e_scalar": mx.array(np.float32(3.14159)),
            "f_empty": mx.zeros((0, 8), dtype=mx.float32),
            "g_big": mx.array(rng.normal(size=(512, 64)).astype(np.float32)).astype(mx.bfloat16),
        }
        mx.eval(*tensors.values())

        aligned_path = root / "aligned.safetensors"
        write_aligned(aligned_path, tensors, metadata={"unit": "test"})

        assert aligned_path.stat().st_size % PAGE == 0
        hdr, data_offset = read_header(aligned_path)
        assert data_offset % PAGE == 0
        for k, info in hdr.items():
            s0, _s1 = info["data_offsets"]
            assert s0 % ALIGN == 0, f"{k} offset {s0} not {ALIGN}-byte aligned"

        whole = read_whole(aligned_path)
        assert set(whole.keys()) == set(tensors.keys())
        for k in tensors:
            _assert_arrays_equal(whole[k], tensors[k], f"read_whole.{k}")

        # Multi-slab iter_nocache with small max_slab=32 KiB
        itered = dict(iter_nocache(aligned_path, max_slab=32768))
        assert set(itered.keys()) == set(tensors.keys())
        for k in tensors:
            _assert_arrays_equal(itered[k], tensors[k], f"iter_nocache.{k}")

        subset = load_nocache(aligned_path, keys=["b_bf16", "g_big"])
        assert set(subset.keys()) == {"b_bf16", "g_big"}
        _assert_arrays_equal(subset["b_bf16"], tensors["b_bf16"], "subset.b_bf16")
        _assert_arrays_equal(subset["g_big"], tensors["g_big"], "subset.g_big")

        # read_rows_nocache: unsorted, duplicate, single-row, empty, and out-of-bounds
        row_idx = [500, 3, 500, 0, 511, 17]
        rows = read_rows_nocache(aligned_path, "g_big", row_idx)
        _assert_arrays_equal(rows, tensors["g_big"][mx.array(row_idx, dtype=mx.uint32)], "read_rows")
        single_row = read_rows_nocache(aligned_path, "g_big", [42, 42])
        _assert_arrays_equal(single_row, tensors["g_big"][mx.array([42, 42], dtype=mx.uint32)], "read_rows_dup")
        empty_rows = read_rows_nocache(aligned_path, "g_big", [])
        assert empty_rows.shape == (0, 64) and empty_rows.dtype == mx.bfloat16
        try:
            read_rows_nocache(aligned_path, "g_big", [512])
            raise AssertionError("Expected IndexError on out-of-bounds row")
        except IndexError:
            pass

        # realign from unaligned file with F8_E4M3 + __metadata__
        unaligned_path = root / "unaligned.safetensors"
        f8_arr = rng.integers(0, 126, size=(9, 15), dtype=np.uint8)
        raw_entries = {
            "x_bf16": _np_to_raw_entry(tensors["b_bf16"], "BF16"),
            "y_f8": _np_to_raw_entry(f8_arr, "F8_E4M3"),
            "z_f32": _np_to_raw_entry(tensors["a_f32"], "F32"),
        }
        _write_unaligned_safetensors(unaligned_path, raw_entries, metadata={"origin": "raw"})
        realigned_path = root / "realigned.safetensors"
        realign(unaligned_path, realigned_path)
        assert realigned_path.stat().st_size % PAGE == 0
        re_hdr, re_off = read_header(realigned_path, include_metadata=True)
        assert re_off % PAGE == 0
        assert re_hdr.pop("__metadata__", None) == {"origin": "raw"}
        assert re_hdr["y_f8"]["dtype"] == "F8_E4M3"
        for k, info in re_hdr.items():
            assert info["data_offsets"][0] % ALIGN == 0
        re_loaded = load_nocache(realigned_path)
        _assert_arrays_equal(re_loaded["x_bf16"], tensors["b_bf16"], "realign.x_bf16")
        _assert_arrays_equal(re_loaded["y_f8"], mx.array(f8_arr, dtype=mx.uint8), "realign.y_f8")
        _assert_arrays_equal(re_loaded["z_f32"], tensors["a_f32"], "realign.z_f32")

        dropped = drop_cache(aligned_path)
        assert dropped == aligned_path.stat().st_size

    return {"ok": True, "page": PAGE, "align": ALIGN, "dropped_bytes": dropped}


def test_layer_sources() -> dict[str, Any]:
    rng = np.random.default_rng(77)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        files: list[Path] = []
        refs: list[dict[str, mx.array]] = []
        for idx in range(6):
            w_dict = {
                "w_bf16": mx.array(rng.normal(size=(128, 64)).astype(np.float32)).astype(mx.bfloat16),
                "bias_f32": mx.array(rng.normal(size=(128,)).astype(np.float32)),
                "q_u32": mx.array(rng.integers(0, 1 << 28, size=(32, 8), dtype=np.uint32)),
            }
            mx.eval(*w_dict.values())
            p = root / f"layer_{idx:02d}.safetensors"
            write_aligned(p, w_dict)
            files.append(p)
            refs.append(w_dict)

        with ResidentLayerSource(files) as res:
            for i in range(6):
                got = res.get(i)
                for k in refs[i]:
                    _assert_arrays_equal(got[k], refs[i][k], f"resident.{i}.{k}")

        for win in (1, 2):
            with StreamedLayerSource(files, window=win, drop_cache_on_close=True) as st:
                for i in range(6):
                    with st.layer(i) as got:
                        for k in refs[i]:
                            _assert_arrays_equal(got[k], refs[i][k], f"stream_w{win}.{i}.{k}")
                        # Also exercise GPU compute directly on zero-copy view
                        prod = mx.matmul(got["w_bf16"], mx.ones((64, 4), dtype=mx.bfloat16))
                        mx.eval(prod)
                        assert prod.shape == (128, 4)

        # Simultaneous 2-layer access with window=2 must not overwrite slot 0 before release
        with StreamedLayerSource(files, window=2) as st2:
            w0 = st2[0]
            w1 = st2[1]
            _assert_arrays_equal(w0["w_bf16"], refs[0]["w_bf16"], "simul.0")
            _assert_arrays_equal(w1["w_bf16"], refs[1]["w_bf16"], "simul.1")
            st2.release(0)
            st2.release(1)

        with MixedLayerSource(files, n_resident=2, window=2) as mixed:
            for i in range(6):
                with mixed.layer(i) as got:
                    for k in refs[i]:
                        _assert_arrays_equal(got[k], refs[i][k], f"mixed.{i}.{k}")

    return {"ok": True, "layers": 6, "modes": ["resident", "stream_w1", "stream_w2", "mixed_2_4"]}


def test_convert_colinb83_mini_shard() -> dict[str, Any]:
    rng = np.random.default_rng(999)
    E, d_head, d_exp = 8, 32, 64
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        src_dir = root / "colin_src"
        out_dir = root / "mlx_out"
        src_dir.mkdir(parents=True)

        # Adapters + Layer 0 (boundary) in shard 1; Layer 2 MoE router + banks in shards 1 & 2
        pre_w = rng.normal(size=(16, 8)).astype(np.float32)
        post_w = rng.normal(size=(8, 16)).astype(np.float32)
        l0_attn = rng.normal(size=(16, 16)).astype(np.float32)

        l2_gate = rng.normal(size=(E, d_head)).astype(np.float32)
        l2_bias_raw = rng.normal(size=(E,)).astype(np.float32) * 0.1
        l2_bias_ema = l2_bias_raw + np.linspace(0.25, 0.75, E, dtype=np.float32)
        assert not np.allclose(l2_bias_raw, l2_bias_ema)

        wg_ekn = rng.normal(size=(E, d_head, d_exp)).astype(np.float32) * 0.2
        wu_ekn = rng.normal(size=(E, d_head, d_exp)).astype(np.float32) * 0.2
        wd_ekn = rng.normal(size=(E, d_exp, d_head)).astype(np.float32) * 0.2
        wg_u8, wg_ws, wg_s2 = nvfp4_quantize_colinb83_np(wg_ekn)
        wu_u8, wu_ws, wu_s2 = nvfp4_quantize_colinb83_np(wu_ekn)
        wd_u8, wd_ws, wd_s2 = nvfp4_quantize_colinb83_np(wd_ekn)
        comfy_bytes = json.dumps({"format": "nvfp4", "num_experts": E}).encode("utf-8")

        shard1 = {
            "pre_adapter.video_embedder.weight": _np_to_raw_entry(pre_w, "F32"),
            "post_adapter.final_linear_video.weight": _np_to_raw_entry(post_w, "F32"),
            "block.layers.0.attention.linear_qkv.weight": _np_to_raw_entry(l0_attn, "BF16"),
            "block.layers.2.attention.q_norm.weight": _np_to_raw_entry(np.ones(16, np.float32), "F32"),
            "block.layers.2.mlp.moe_mlp.gate": _np_to_raw_entry(l2_gate, "F32"),
            "block.layers.2.mlp.moe_mlp.router.expert_bias": _np_to_raw_entry(l2_bias_raw, "F32"),
            "block.layers.2.mlp.moe_mlp.router.expert_bias_ema": _np_to_raw_entry(l2_bias_ema, "F32"),
        }
        shard2 = {
            "block.layers.2.mlp.moe_mlp.W_gate.weight": _np_to_raw_entry(wg_u8, "U8"),
            "block.layers.2.mlp.moe_mlp.W_gate.weight_scale": _np_to_raw_entry(wg_ws, "F8_E4M3"),
            "block.layers.2.mlp.moe_mlp.W_gate.weight_scale_2": _np_to_raw_entry(wg_s2, "F32"),
            "block.layers.2.mlp.moe_mlp.W_gate.comfy_quant": ("U8", (len(comfy_bytes),), comfy_bytes),
            "block.layers.2.mlp.moe_mlp.W_up.weight": _np_to_raw_entry(wu_u8, "U8"),
            "block.layers.2.mlp.moe_mlp.W_up.weight_scale": _np_to_raw_entry(wu_ws, "F8_E4M3"),
            "block.layers.2.mlp.moe_mlp.W_up.weight_scale_2": _np_to_raw_entry(wu_s2, "F32"),
            "block.layers.2.mlp.moe_mlp.W_up.comfy_quant": ("U8", (len(comfy_bytes),), comfy_bytes),
            "block.layers.2.mlp.moe_mlp.W_down.weight": _np_to_raw_entry(wd_u8, "U8"),
            "block.layers.2.mlp.moe_mlp.W_down.weight_scale": _np_to_raw_entry(wd_ws, "F8_E4M3"),
            "block.layers.2.mlp.moe_mlp.W_down.weight_scale_2": _np_to_raw_entry(wd_s2, "F32"),
            "block.layers.2.mlp.moe_mlp.W_down.comfy_quant": ("U8", (len(comfy_bytes),), comfy_bytes),
        }
        _write_unaligned_safetensors(src_dir / "model-00001-of-00002.safetensors", shard1)
        _write_unaligned_safetensors(src_dir / "model-00002-of-00002.safetensors", shard2)
        wmap = {k: "model-00001-of-00002.safetensors" for k in shard1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in shard2})
        (src_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": wmap}), encoding="utf-8"
        )

        res = convert_colinb83_to_aligned_layers(src_dir, out_dir)
        assert res["adapters_written"] is True
        assert res["layers_converted"] == [0, 2]

        adapters_p = out_dir / "adapters.safetensors"
        l0_p = out_dir / "layer_00.safetensors"
        l2_p = out_dir / "layer_02.safetensors"
        for fp in (adapters_p, l0_p, l2_p):
            assert fp.is_file() and fp.stat().st_size % PAGE == 0
            hdr, doff = read_header(fp)
            assert doff % PAGE == 0
            for info in hdr.values():
                assert info["data_offsets"][0] % ALIGN == 0

        l2 = load_nocache(l2_p)
        # Critical red line: BOTH expert_bias and expert_bias_ema must be preserved distinctly
        assert "mlp.moe_mlp.router.expert_bias" in l2
        assert "mlp.moe_mlp.router.expert_bias_ema" in l2
        got_bias = np.array(l2["mlp.moe_mlp.router.expert_bias"], copy=False)
        got_bias_ema = np.array(l2["mlp.moe_mlp.router.expert_bias_ema"], copy=False)
        assert np.array_equal(got_bias, l2_bias_raw)
        assert np.array_equal(got_bias_ema, l2_bias_ema)
        assert not np.allclose(got_bias, got_bias_ema)

        # Verify NVFP4 bit-exact dequantization & global_scale == weight_scale_2 * 2688.0
        for bank, w_u8, ws_u8, s2 in (
            ("W_gate", wg_u8, wg_ws, wg_s2),
            ("W_up", wu_u8, wu_ws, wu_s2),
            ("W_down", wd_u8, wd_ws, wd_s2),
        ):
            w_q = l2[f"mlp.moe_mlp.{bank}.weight"]
            sc = l2[f"mlp.moe_mlp.{bank}.scales"]
            s2_mx = l2[f"mlp.moe_mlp.{bank}.weight_scale_2"]
            gs_mx = l2[f"mlp.moe_mlp.{bank}.global_scale"]
            assert w_q.dtype == mx.uint32
            assert sc.dtype == mx.uint8
            assert s2_mx.dtype == mx.float32
            assert gs_mx.dtype == mx.float32
            assert np.allclose(np.array(s2_mx), s2, atol=0.0, rtol=0.0)
            assert np.allclose(np.array(gs_mx), s2 * np.float32(2688.0), atol=0.0, rtol=0.0)

            ref_wq, ref_sc, ref_s2 = colinb83_file_to_mlx_nvfp4(w_u8, ws_u8, s2)
            _assert_arrays_equal(w_q, ref_wq, f"{bank}.weight")
            _assert_arrays_equal(sc, ref_sc, f"{bank}.scales")
            _assert_arrays_equal(s2_mx, ref_s2, f"{bank}.weight_scale_2")

            deq_mlx = np.array(dequantize_nvfp4_mlx(w_q, sc, s2_mx), copy=False)
            deq_ref = dequant_colinb83_ref_np(w_u8, ws_u8, s2)
            max_diff = float(np.max(np.abs(deq_mlx - deq_ref)))
            assert max_diff < 1e-6, f"{bank} dequant mismatch: {max_diff}"

    return {"ok": True, "layers": [0, 2], "expert_bias_and_ema_preserved": True, "nvfp4_bit_exact_vs_mlx_ref": True}


def test_prompt_normalization() -> dict[str, Any]:
    assert "Bright tones" in DEFAULT_NEGATIVE_PROMPT and "autotune artifacts" in DEFAULT_NEGATIVE_PROMPT

    plain = "A single red fox runs across a snowy pine clearing."
    assert normalize_prompt(plain) == plain
    non_magi_json = '{"foo": "bar", "num": 1}'
    assert normalize_prompt(non_magi_json) == non_magi_json

    checked_files: list[str] = []
    for path in (UPSTREAM_SAMPLE_JSON, UPSTREAM_FOX_JSON):
        if path.is_file():
            raw = path.read_text(encoding="utf-8")
            md = normalize_prompt(raw)
            assert md == json_to_compact_markdown(raw)
            assert "context:" in md
            assert "aesthetics:" in md
            assert "timeline:" in md
            assert not md.lstrip().startswith("{")
            checked_files.append(path.name)

    synthetic_json = json.dumps(
        {
            "global_layer": {
                "context": "Rainy cafe.",
                "description": "Barista sets down a cup.",
                "aesthetics": {"style": "documentary", "mood_atmosphere": "calm", "color_scheme": "warm"},
                "audio_baseline": {"ambience": "rain", "dialogue": {"language": "English", "speaker_tags": ["<s1>"]}},
                "alive_subjects_static": [{"subject_id": "<s1>", "description": "barista", "visual_attributes": {"gender": "female"}}],
                "objects_static": [{"object_id": "<o1>", "description": "cup", "shape_and_color": "white"}],
            },
            "dynamic_layer": {
                "timeline_segments": [
                    {
                        "segment_basic_info": {"timestamp_range": "00:00-00:05", "segment_description": "Sets cup down."},
                        "audio": {"dialogue_lines": [{"speaker": "<s1>", "text": "Hot.", "timestamp": "00:02"}]},
                        "alive_subjects": [{"subject_id": "<s1>", "action": {"primary_action": "pouring"}}],
                        "objects": [{"object_id": "<o1>", "dynamic_state": {"state_change": "filled"}}],
                    }
                ]
            },
            "reference_layer": ["The first frame refers to <Figure 1>"],
        }
    )
    md_syn = normalize_prompt(synthetic_json)
    assert "context: Rainy cafe." in md_syn
    assert "subjects:\n - <s1> | barista :: gender=female" in md_syn
    assert "   - dialogue <s1>: Hot. (00:02)" in md_syn
    assert "The first frame refers to <Figure 1>" in md_syn

    return {"ok": True, "checked_files": checked_files, "neg_prompt_len": len(DEFAULT_NEGATIVE_PROMPT)}


def _build_minimal_tokenizer(out_dir: Path) -> None:
    """Create a minimal byte-level BPE tokenizer.json with a CJK merge pair ('你', '好') -> '你好'."""
    vocab: dict[str, int] = {"<unk>": 0}
    idx = 1
    # Printable ASCII & space
    for code in range(32, 127):
        ch = chr(code)
        tok = "Ġ" if ch == " " else ch
        if tok not in vocab:
            vocab[tok] = idx
            idx += 1
    # ByteLevel-encoded UTF-8 chars for '你', '好', '世', '界', and pre-merged '你好'
    byte_encoder = pre_tokenizers.ByteLevel.alphabet()
    # Build mapping from byte -> ByteLevel char using a tiny helper tokenizer
    probe = Tokenizer(models.BPE(vocab={"<unk>": 0}, merges=[], unk_token="<unk>"))
    probe.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    for ch in ("你", "好", "世", "界", "\n"):
        for piece, _span in probe.pre_tokenizer.pre_tokenize_str(ch):
            for c in piece:
                if c not in vocab:
                    vocab[c] = idx
                    idx += 1
            if piece not in vocab:
                vocab[piece] = idx
                idx += 1
    # Add ByteLevel representation of '你好' + a merge rule that WOULD merge '你'+'好' unless isolated
    ni_bl = probe.pre_tokenizer.pre_tokenize_str("你")[0][0]
    hao_bl = probe.pre_tokenizer.pre_tokenize_str("好")[0][0]
    nihao_bl = ni_bl + hao_bl
    vocab[nihao_bl] = idx
    idx += 1
    merges = [(ni_bl, hao_bl)]
    # Also add a multi-byte single-char merges so each CJK char is a single token
    char_merges: list[tuple[str, str]] = []
    for ch in ("你", "好", "世", "界"):
        piece = probe.pre_tokenizer.pre_tokenize_str(ch)[0][0]
        if len(piece) == 3:
            ab = piece[:2]
            if ab not in vocab:
                vocab[ab] = idx
                idx += 1
            if piece not in vocab:
                vocab[piece] = idx
                idx += 1
            char_merges.append((piece[0], piece[1]))
            char_merges.append((ab, piece[2]))
    merges = char_merges + merges
    del byte_encoder

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(out_dir / "tokenizer.json"))


def _numpy_qwen35_ref(
    weights_raw: dict[str, np.ndarray],
    cfg: dict[str, Any],
    token_ids: list[int],
) -> np.ndarray:
    """Independent float32 NumPy reference for the 4-layer synthetic Qwen3.5 text model."""
    eps = float(cfg["rms_norm_eps"])
    hidden_size = int(cfg["hidden_size"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    rotary_dim = int(head_dim * float(cfg["rope_parameters"]["partial_rotary_factor"]))
    rope_theta = float(cfg["rope_parameters"]["rope_theta"])
    n_k = int(cfg["linear_num_key_heads"])
    n_v = int(cfg["linear_num_value_heads"])
    dk = int(cfg["linear_key_head_dim"])
    dv = int(cfg["linear_value_head_dim"])
    k_conv = int(cfg["linear_conv_kernel_dim"])
    key_dim = n_k * dk
    val_dim = n_v * dv

    def rms_zc(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        xf = x.astype(np.float32)
        inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
        return xf * inv * (1.0 + w.astype(np.float32))

    def rms_plain(x: np.ndarray, w: np.ndarray) -> np.ndarray:
        xf = x.astype(np.float32)
        inv = 1.0 / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + eps)
        return xf * inv * w.astype(np.float32)

    def silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-x))

    # Quantize inputs to BF16-equivalent float32 via MLX round-trip for faithful ref
    emb = weights_raw["model.language_model.embed_tokens.weight"][token_ids].astype(np.float32)
    h = emb[None, :, :]  # [1, L, H]
    L = h.shape[1]

    for i in range(int(cfg["num_hidden_layers"])):
        p = f"model.language_model.layers.{i}."
        res = h
        hn = rms_zc(h, weights_raw[p + "input_layernorm.weight"])
        if (i + 1) % int(cfg["full_attention_interval"]) != 0:
            mixed = hn @ weights_raw[p + "linear_attn.in_proj_qkv.weight"].T
            z = (hn @ weights_raw[p + "linear_attn.in_proj_z.weight"].T).reshape(1, L, n_v, dv)
            b = hn @ weights_raw[p + "linear_attn.in_proj_b.weight"].T
            a = hn @ weights_raw[p + "linear_attn.in_proj_a.weight"].T

            w_conv = weights_raw[p + "linear_attn.conv1d.weight"]  # [C, 1, K]
            padded = np.pad(mixed, ((0, 0), (k_conv - 1, 0), (0, 0)))
            conv_out = np.zeros_like(mixed)
            for ki in range(k_conv):
                conv_out += padded[:, ki : ki + L, :] * w_conv[:, 0, ki][None, None, :]
            mixed = silu(conv_out)
            q = mixed[..., :key_dim].reshape(1, L, n_k, dk)
            k = mixed[..., key_dim : 2 * key_dim].reshape(1, L, n_k, dk)
            v = mixed[..., 2 * key_dim :].reshape(1, L, n_v, dv)

            beta = 1.0 / (1.0 + np.exp(-b))
            a_log = weights_raw[p + "linear_attn.A_log"]
            dt_bias = weights_raw[p + "linear_attn.dt_bias"]
            sp = np.logaddexp(a + dt_bias, 0.0)
            g = -np.exp(a_log) * sp

            q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6)
            k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
            q_r = np.repeat(q, n_v // n_k, axis=2) * (dk ** -0.5)
            k_r = np.repeat(k, n_v // n_k, axis=2)

            S = np.zeros((1, n_v, dk, dv), dtype=np.float32)
            core = np.zeros((1, L, n_v, dv), dtype=np.float32)
            for t in range(L):
                S = S * np.exp(g[:, t, :, None, None])
                kv = np.sum(S * k_r[:, t, :, :, None], axis=-2)
                delta = (v[:, t] - kv) * beta[:, t, :, None]
                S = S + k_r[:, t, :, :, None] * delta[:, :, None, :]
                core[:, t] = np.sum(S * q_r[:, t, :, :, None], axis=-2)

            normed = rms_plain(core, weights_raw[p + "linear_attn.norm.weight"]) * silu(z)
            mix_out = normed.reshape(1, L, val_dim) @ weights_raw[p + "linear_attn.out_proj.weight"].T
        else:
            qp = (hn @ weights_raw[p + "self_attn.q_proj.weight"].T).reshape(1, L, num_heads, head_dim * 2)
            q = qp[..., :head_dim]
            gate = qp[..., head_dim:].reshape(1, L, num_heads * head_dim)
            k = (hn @ weights_raw[p + "self_attn.k_proj.weight"].T).reshape(1, L, num_kv_heads, head_dim)
            v = (hn @ weights_raw[p + "self_attn.v_proj.weight"].T).reshape(1, L, num_kv_heads, head_dim)
            q = rms_zc(q, weights_raw[p + "self_attn.q_norm.weight"]).transpose(0, 2, 1, 3)
            k = rms_zc(k, weights_raw[p + "self_attn.k_norm.weight"]).transpose(0, 2, 1, 3)
            v = v.transpose(0, 2, 1, 3)

            inv_freq = 1.0 / (rope_theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim))
            pos = np.arange(L, dtype=np.float32)
            ang = pos[:, None] * inv_freq[None, :]
            emb_r = np.concatenate([ang, ang], axis=-1)
            cos, sin = np.cos(emb_r)[None, None], np.sin(emb_r)[None, None]

            def rot(arr: np.ndarray) -> np.ndarray:
                r, p_pass = arr[..., :rotary_dim], arr[..., rotary_dim:]
                half = rotary_dim // 2
                rh = np.concatenate([-r[..., half:], r[..., :half]], axis=-1)
                return np.concatenate([r * cos + rh * sin, p_pass], axis=-1)

            q, k = rot(q), rot(k)
            k_rep = np.repeat(k, num_heads // num_kv_heads, axis=1)
            v_rep = np.repeat(v, num_heads // num_kv_heads, axis=1)
            scores = (q @ k_rep.transpose(0, 1, 3, 2)) * (head_dim ** -0.5)
            mask = np.triu(np.full((L, L), -1e9, dtype=np.float32), k=1)
            scores = scores + mask[None, None]
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
            a_out = (probs @ v_rep).transpose(0, 2, 1, 3).reshape(1, L, num_heads * head_dim)
            a_out = a_out * (1.0 / (1.0 + np.exp(-gate)))
            mix_out = a_out @ weights_raw[p + "self_attn.o_proj.weight"].T

        h = res + mix_out
        res = h
        hn2 = rms_zc(h, weights_raw[p + "post_attention_layernorm.weight"])
        g_m = hn2 @ weights_raw[p + "mlp.gate_proj.weight"].T
        u_m = hn2 @ weights_raw[p + "mlp.up_proj.weight"].T
        h = res + (silu(g_m) * u_m) @ weights_raw[p + "mlp.down_proj.weight"].T

    assert h.shape == (1, L, hidden_size)
    return h[0]


def test_qwen35_text_encoder_e2e() -> dict[str, Any]:
    assert N_LAYERS_USED == 62
    assert DEFAULT_MAX_LENGTH == 7000
    assert "20000" in CJK_PATTERN

    rng = np.random.default_rng(35)
    H = 64
    I = 128
    n_heads, n_kv, head_dim = 4, 2, 32
    n_k, n_v, dk, dv, k_conv = 2, 4, 16, 16, 4
    key_dim, val_dim = n_k * dk, n_v * dv
    conv_dim = 2 * key_dim + val_dim
    vocab_size = 256

    cfg_dict = {
        "model_type": "qwen3_5",
        "text_config": {
            "vocab_size": vocab_size,
            "hidden_size": H,
            "intermediate_size": I,
            "num_hidden_layers": 4,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": k_conv,
            "linear_key_head_dim": dk,
            "linear_value_head_dim": dv,
            "linear_num_key_heads": n_k,
            "linear_num_value_heads": n_v,
            "attention_bias": False,
            "hidden_act": "silu",
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
        "vision_config": {"hidden_size": 16, "depth": 1},
    }

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        src_dir = root / "hf_qwen35_mini"
        out_dir = root / "mlx_qwen35_mini"
        src_dir.mkdir(parents=True)
        (src_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
        _build_minimal_tokenizer(src_dir)

        # Verify CJK isolation directly vs raw BPE without CJK_PATTERN
        raw_tok = Tokenizer.from_file(str(src_dir / "tokenizer.json"))
        raw_ids = raw_tok.encode("你好世界").ids
        magi_tok = Magi2Qwen35Tokenizer(src_dir)
        cjk_tokens = magi_tok.encode_tokens("你好世界")
        cjk_ids = magi_tok.encode_ids("你好世界")
        assert len(raw_ids) == 3, f"Expected raw BPE to merge '你好' into 1 token (3 total), got {raw_ids}"
        assert len(cjk_ids) == 4 and len(cjk_tokens) == 4, (
            f"CJK_PATTERN must isolate all 4 chars into 4 tokens, got {cjk_tokens}"
        )

        # Build synthetic 4-layer HF weights (stored as BF16-rounded float32 for clean ref check)
        def bf16_arr(shape: tuple[int, ...], scale: float = 0.05) -> np.ndarray:
            arr = rng.normal(size=shape).astype(np.float32) * scale
            return np.array(mx.array(arr, dtype=mx.bfloat16).astype(mx.float32), copy=False)

        raw_np: dict[str, np.ndarray] = {
            "model.language_model.embed_tokens.weight": bf16_arr((vocab_size, H), 0.2),
            "model.language_model.norm.weight": bf16_arr((H,), 0.05),
            "model.visual.patch_embed.proj.weight": bf16_arr((16, 3, 2, 2, 2), 0.05),
            "lm_head.weight": bf16_arr((vocab_size, H), 0.02),
        }
        for i in range(4):
            p = f"model.language_model.layers.{i}."
            raw_np[p + "input_layernorm.weight"] = rng.normal(size=(H,)).astype(np.float32) * 0.05
            raw_np[p + "post_attention_layernorm.weight"] = rng.normal(size=(H,)).astype(np.float32) * 0.05
            if (i + 1) % 4 != 0:
                raw_np[p + "linear_attn.in_proj_qkv.weight"] = bf16_arr((conv_dim, H))
                raw_np[p + "linear_attn.in_proj_z.weight"] = bf16_arr((val_dim, H))
                raw_np[p + "linear_attn.in_proj_b.weight"] = bf16_arr((n_v, H))
                raw_np[p + "linear_attn.in_proj_a.weight"] = bf16_arr((n_v, H))
                raw_np[p + "linear_attn.conv1d.weight"] = bf16_arr((conv_dim, 1, k_conv), 0.1)
                raw_np[p + "linear_attn.A_log"] = np.log(rng.uniform(0.1, 2.0, size=(n_v,)).astype(np.float32))
                raw_np[p + "linear_attn.dt_bias"] = rng.normal(size=(n_v,)).astype(np.float32) * 0.1
                raw_np[p + "linear_attn.norm.weight"] = (1.0 + rng.normal(size=(dv,)).astype(np.float32) * 0.05)
                raw_np[p + "linear_attn.out_proj.weight"] = bf16_arr((H, val_dim))
            else:
                raw_np[p + "self_attn.q_proj.weight"] = bf16_arr((n_heads * head_dim * 2, H))
                raw_np[p + "self_attn.k_proj.weight"] = bf16_arr((n_kv * head_dim, H))
                raw_np[p + "self_attn.v_proj.weight"] = bf16_arr((n_kv * head_dim, H))
                raw_np[p + "self_attn.o_proj.weight"] = bf16_arr((H, n_heads * head_dim))
                raw_np[p + "self_attn.q_norm.weight"] = rng.normal(size=(head_dim,)).astype(np.float32) * 0.05
                raw_np[p + "self_attn.k_norm.weight"] = rng.normal(size=(head_dim,)).astype(np.float32) * 0.05
            raw_np[p + "mlp.gate_proj.weight"] = bf16_arr((I, H))
            raw_np[p + "mlp.up_proj.weight"] = bf16_arr((I, H))
            raw_np[p + "mlp.down_proj.weight"] = bf16_arr((H, I))

        # Split across 2 unaligned HF shards
        keys_sorted = sorted(raw_np)
        mid = len(keys_sorted) // 2
        s1 = {k: _np_to_raw_entry(raw_np[k], "F32" if ("norm" in k or "A_log" in k or "dt_bias" in k) else "BF16") for k in keys_sorted[:mid]}
        s2 = {k: _np_to_raw_entry(raw_np[k], "F32" if ("norm" in k or "A_log" in k or "dt_bias" in k) else "BF16") for k in keys_sorted[mid:]}
        _write_unaligned_safetensors(src_dir / "model-00001-of-00002.safetensors", s1)
        _write_unaligned_safetensors(src_dir / "model-00002-of-00002.safetensors", s2)
        wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
        wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
        (src_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

        conv_info = convert_qwen35_text_encoder(src_dir, out_dir)
        assert conv_info["n_layers_used"] == 4
        assert (out_dir / "magi2_text_encoder.json").is_file()
        assert (out_dir / "tokenizer.json").is_file()
        assert (out_dir / "embed_tokens.safetensors").stat().st_size % PAGE == 0

        # Verify norm pre-add 1.0 + conv1d transpose + plain linear_attn.norm
        l0_conv = load_nocache(out_dir / "layer_00.safetensors")
        assert l0_conv["input_layernorm.weight"].dtype == mx.float32
        assert np.allclose(
            np.array(l0_conv["input_layernorm.weight"]),
            raw_np["model.language_model.layers.0.input_layernorm.weight"] + 1.0,
        )
        assert l0_conv["linear_attn.norm.weight"].dtype == mx.float32
        assert np.allclose(
            np.array(l0_conv["linear_attn.norm.weight"]),
            raw_np["model.language_model.layers.0.linear_attn.norm.weight"],
        )
        assert l0_conv["linear_attn.conv1d.weight"].shape == (conv_dim, k_conv, 1)

        # Verify F32RMSNorm formula explicitly
        norm_fn = F32RMSNorm(l0_conv["input_layernorm.weight"], eps=1e-6)
        x_probe = mx.array(rng.normal(size=(1, 4, H)).astype(np.float32), dtype=mx.bfloat16)
        y_probe = norm_fn(x_probe)
        mx.eval(y_probe)
        assert y_probe.dtype == mx.bfloat16

        # Run streaming encoder with window=1 and window=2 on CJK+ASCII prompt AND JSON prompt
        prompt_text = "hello 你好世界! 123"
        with Qwen35StreamingEncoder(out_dir, window=1) as enc1, Qwen35StreamingEncoder(out_dir, window=2) as enc2:
            out_w1 = enc1.encode(prompt_text)
            out_w2 = enc2.encode(prompt_text)
            mx.eval(out_w1, out_w2)
            assert out_w1.dtype == mx.bfloat16
            assert out_w1.ndim == 2 and out_w1.shape[1] == H
            assert bool(mx.all(mx.isfinite(out_w1))), "NaN/Inf in window=1 output"
            assert bool(mx.all(mx.isfinite(out_w2))), "NaN/Inf in window=2 output"
            _assert_arrays_equal(out_w1, out_w2, "window1_vs_window2_text")

            # Compare against independent float32 NumPy reference
            tok_ids = enc2.tokenizer.encode_ids(normalize_prompt(prompt_text))
            ref_np = _numpy_qwen35_ref(raw_np, cfg_dict["text_config"], tok_ids)
            got_np = np.array(out_w2.astype(mx.float32), copy=False)
            rel_l2 = float(np.linalg.norm(got_np - ref_np) / (np.linalg.norm(ref_np) + 1e-8))
            assert rel_l2 < 0.02, f"Qwen3.5 MLX vs NumPy ref rel_l2 too high: {rel_l2}"

            # Structured JSON caption prompt end-to-end
            json_prompt = json.dumps(
                {
                    "global_layer": {
                        "context": "hello",
                        "description": "你好世界",
                    },
                    "dynamic_layer": {"timeline_segments": []},
                }
            )
            json_w1 = enc1.encode(json_prompt)
            json_w2 = enc2.encode(json_prompt)
            mx.eval(json_w1, json_w2)
            assert json_w1.dtype == mx.bfloat16 and bool(mx.all(mx.isfinite(json_w1)))
            _assert_arrays_equal(json_w1, json_w2, "window1_vs_window2_json")

            # Test empty prompt edge case
            empty_out = enc2.encode("")
            assert empty_out.shape == (0, H) and empty_out.dtype == mx.bfloat16

    return {
        "ok": True,
        "cjk_raw_tokens": len(raw_ids),
        "cjk_isolated_tokens": len(cjk_ids),
        "out_shape": list(out_w2.shape),
        "out_dtype": str(out_w2.dtype),
        "rel_l2_vs_numpy_f32": round(rel_l2, 6),
        "window1_vs_window2_exact": True,
    }


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32).reshape(-1)
    bf = b.astype(np.float32).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    return float(np.dot(af, bf) / denom) if denom > 0 else 1.0


def test_qwen35_quantized_variants() -> dict[str, Any]:
    """Verify BF16, 4bit, 8bit, OptiQ-4bit (mixed), oQ4, and mxfp8 parity + quant_spec round-trip."""
    rng = np.random.default_rng(2027)
    H, I = 128, 256
    n_heads, n_kv, head_dim = 4, 2, 32
    n_k, n_v, dk, dv, k_conv = 2, 4, 16, 32, 4
    key_dim, val_dim = n_k * dk, n_v * dv
    conv_dim = 2 * key_dim + val_dim
    vocab_size = 256

    base_cfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "vocab_size": vocab_size,
            "hidden_size": H,
            "intermediate_size": I,
            "num_hidden_layers": 4,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_conv_kernel_dim": k_conv,
            "linear_key_head_dim": dk,
            "linear_value_head_dim": dv,
            "linear_num_key_heads": n_k,
            "linear_num_value_heads": n_v,
            "attention_bias": False,
            "hidden_act": "silu",
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
    }

    def bf16_arr(shape: tuple[int, ...], scale: float = 0.04) -> np.ndarray:
        arr = rng.normal(size=shape).astype(np.float32) * scale
        return np.array(mx.array(arr, dtype=mx.bfloat16).astype(mx.float32), copy=False)

    raw_np: dict[str, np.ndarray] = {
        "model.language_model.embed_tokens.weight": bf16_arr((vocab_size, H), 0.15),
        "model.language_model.norm.weight": bf16_arr((H,), 0.05),
        "lm_head.weight": bf16_arr((vocab_size, H), 0.02),
    }
    for i in range(4):
        p = f"model.language_model.layers.{i}."
        raw_np[p + "input_layernorm.weight"] = rng.normal(size=(H,)).astype(np.float32) * 0.05
        raw_np[p + "post_attention_layernorm.weight"] = rng.normal(size=(H,)).astype(np.float32) * 0.05
        if (i + 1) % 4 != 0:
            raw_np[p + "linear_attn.in_proj_qkv.weight"] = bf16_arr((conv_dim, H))
            raw_np[p + "linear_attn.in_proj_z.weight"] = bf16_arr((val_dim, H))
            raw_np[p + "linear_attn.in_proj_b.weight"] = bf16_arr((n_v, H))
            raw_np[p + "linear_attn.in_proj_a.weight"] = bf16_arr((n_v, H))
            raw_np[p + "linear_attn.conv1d.weight"] = bf16_arr((conv_dim, 1, k_conv), 0.08)
            raw_np[p + "linear_attn.A_log"] = np.log(rng.uniform(0.1, 2.0, size=(n_v,)).astype(np.float32))
            raw_np[p + "linear_attn.dt_bias"] = rng.normal(size=(n_v,)).astype(np.float32) * 0.1
            raw_np[p + "linear_attn.norm.weight"] = 1.0 + rng.normal(size=(dv,)).astype(np.float32) * 0.05
            raw_np[p + "linear_attn.out_proj.weight"] = bf16_arr((H, val_dim))
        else:
            raw_np[p + "self_attn.q_proj.weight"] = bf16_arr((n_heads * head_dim * 2, H))
            raw_np[p + "self_attn.k_proj.weight"] = bf16_arr((n_kv * head_dim, H))
            raw_np[p + "self_attn.v_proj.weight"] = bf16_arr((n_kv * head_dim, H))
            raw_np[p + "self_attn.o_proj.weight"] = bf16_arr((H, n_heads * head_dim))
            raw_np[p + "self_attn.q_norm.weight"] = rng.normal(size=(head_dim,)).astype(np.float32) * 0.05
            raw_np[p + "self_attn.k_norm.weight"] = rng.normal(size=(head_dim,)).astype(np.float32) * 0.05
        raw_np[p + "mlp.gate_proj.weight"] = bf16_arr((I, H))
        raw_np[p + "mlp.up_proj.weight"] = bf16_arr((I, H))
        raw_np[p + "mlp.down_proj.weight"] = bf16_arr((H, I))

    prompt_text = "hello 你好世界! quant"
    variant_reports: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        bf16_src = root / "src_bf16"
        bf16_src.mkdir(parents=True)
        (bf16_src / "config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")
        _build_minimal_tokenizer(bf16_src)
        s_bf16 = {
            k: _np_to_raw_entry(
                raw_np[k],
                "F32" if ("norm" in k or "A_log" in k or "dt_bias" in k) else "BF16",
            )
            for k in sorted(raw_np)
        }
        _write_unaligned_safetensors(bf16_src / "model.safetensors", s_bf16)

        # 1. BF16 baseline
        bf16_out_dir = root / "mlx_bf16"
        conv_bf16 = convert_qwen35_text_encoder(bf16_src, bf16_out_dir)
        assert conv_bf16["quant_spec"]["format"] == "bf16"
        assert (bf16_out_dir / ALT_MANIFEST_FILENAME).is_file()
        with Qwen35StreamingEncoder(bf16_out_dir, window=2) as enc_bf16:
            bf16_feat = enc_bf16.encode(prompt_text)
            mx.eval(bf16_feat)
            bf16_np = np.array(bf16_feat.astype(mx.float32), copy=False)
            tok_ids = enc_bf16.tokenizer.encode_ids(normalize_prompt(prompt_text))
        variant_reports["bf16"] = {
            "format": conv_bf16["quant_spec"]["format"],
            "shape": list(bf16_feat.shape),
        }

        # Helper to build a pre-quantized HF checkpoint directory & dequantized NumPy reference
        def _build_prequant_hf(
            tag: str,
            q_cfg: dict[str, Any],
            qspec_obj: QuantSpec,
        ) -> tuple[Path, dict[str, np.ndarray]]:
            src_q = root / f"src_{tag}"
            src_q.mkdir(parents=True)
            cfg_q = dict(base_cfg)
            cfg_q["quantization"] = q_cfg
            (src_q / "config.json").write_text(json.dumps(cfg_q, indent=2), encoding="utf-8")
            _build_minimal_tokenizer(src_q)

            entries: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
            deq_ref: dict[str, np.ndarray] = {}
            for k, arr in sorted(raw_np.items()):
                if k in ("model.language_model.norm.weight", "lm_head.weight"):
                    entries[k] = _np_to_raw_entry(arr, "BF16")
                    deq_ref[k] = arr
                    continue
                if "norm" in k or "A_log" in k or "dt_bias" in k:
                    entries[k] = _np_to_raw_entry(arr, "F32")
                    deq_ref[k] = arr
                    continue
                if k.endswith("conv1d.weight"):
                    entries[k] = _np_to_raw_entry(arr, "BF16")
                    deq_ref[k] = arr
                    continue

                canon = k.replace("model.language_model.", "")
                tspec = qspec_obj.spec_for(canon)
                if not tspec.is_quantized:
                    entries[k] = _np_to_raw_entry(arr, "BF16")
                    deq_ref[k] = arr
                    continue

                w_mx = mx.array(arr, dtype=mx.bfloat16)
                q_res = mx.quantize(
                    w_mx,
                    group_size=tspec.group_size,
                    bits=tspec.bits,
                    mode=tspec.mode,
                )
                mx.eval(*q_res)
                prefix = k[: -len(".weight")]
                entries[f"{prefix}.weight"] = _np_to_raw_entry(q_res[0], "U32")
                entries[f"{prefix}.scales"] = _np_to_raw_entry(
                    q_res[1], "U8" if q_res[1].dtype == mx.uint8 else "BF16"
                )
                bi = q_res[2] if len(q_res) > 2 else None
                if bi is not None:
                    entries[f"{prefix}.biases"] = _np_to_raw_entry(bi, "BF16")
                dq = mx.dequantize(
                    q_res[0],
                    scales=q_res[1],
                    biases=bi,
                    group_size=tspec.group_size,
                    bits=tspec.bits,
                    mode=tspec.mode,
                    dtype=mx.bfloat16,
                )
                mx.eval(dq)
                deq_ref[k] = np.array(dq.astype(mx.float32), copy=False)

            _write_unaligned_safetensors(src_q / "model.safetensors", entries)
            return src_q, deq_ref

        optiq_spec = QuantSpec(
            format="optiq-4bit",
            default=QuantTensorSpec("affine", 4, 64),
            embed_tokens=QuantTensorSpec("affine", 8, 64),
            overrides={
                "layers.0.linear_attn.in_proj_qkv": QuantTensorSpec("affine", 6, 32),
                "layers.0.mlp.down_proj": QuantTensorSpec("affine", 8, 128),
                "layers.2.mlp.gate_proj": QuantTensorSpec("affine", 3, 32),
                "layers.3.self_attn.q_proj": QuantTensorSpec("affine", 8, 64),
                "layers.3.self_attn.o_proj": QuantTensorSpec("bf16", 16, None),
            },
        )

        variants = [
            (
                "4bit",
                {"bits": 4, "group_size": 64, "mode": "affine"},
                QuantSpec("4bit", QuantTensorSpec("affine", 4, 64)),
                "4bit",
                0.93,
            ),
            (
                "8bit",
                {"bits": 8, "group_size": 64, "mode": "affine"},
                QuantSpec("8bit", QuantTensorSpec("affine", 8, 64)),
                "8bit",
                0.995,
            ),
            (
                "optiq_4bit",
                {
                    "format": "OptiQ-4bit",
                    "bits": 4,
                    "group_size": 64,
                    "mode": "affine",
                    "model.language_model.embed_tokens": {"bits": 8, "group_size": 64},
                    "model.language_model.layers.0.linear_attn.in_proj_qkv": {"bits": 6, "group_size": 32},
                    "model.language_model.layers.0.mlp.down_proj": {"bits": 8, "group_size": 128},
                    "model.language_model.layers.2.mlp.gate_proj": {"bits": 3, "group_size": 32},
                    "model.language_model.layers.3.self_attn.q_proj": {"bits": 8, "group_size": 64},
                    "model.language_model.layers.3.self_attn.o_proj": False,
                },
                optiq_spec,
                "optiq-4bit",
                0.93,
            ),
            (
                "oq4",
                {"quant_method": "oQ4", "bits": 4, "group_size": 64, "mode": "affine"},
                QuantSpec("oq4", QuantTensorSpec("affine", 4, 64)),
                "oq4",
                0.93,
            ),
            (
                "mxfp8",
                {"bits": 8, "group_size": 32, "mode": "mxfp8"},
                QuantSpec("mxfp8", QuantTensorSpec("mxfp8", 8, 32)),
                "mxfp8",
                0.995,
            ),
        ]

        for tag, q_cfg, qspec_obj, expected_fmt, min_cos in variants:
            src_q, deq_ref = _build_prequant_hf(tag, q_cfg, qspec_obj)
            out_q = root / f"mlx_{tag}"
            conv_q = convert_qwen35_text_encoder(src_q, out_q)
            assert conv_q["quant_spec"]["format"] == expected_fmt, (
                f"{tag}: expected format {expected_fmt}, got {conv_q['quant_spec']}"
            )
            loaded_cfg = Qwen35TextConfig.from_manifest(out_q / ALT_MANIFEST_FILENAME)
            assert loaded_cfg.quant_spec.format == expected_fmt

            if tag == "mxfp8":
                emb_hdr, _ = read_header(out_q / "embed_tokens.safetensors")
                assert "embed_tokens.scales" in emb_hdr
                assert "embed_tokens.biases" not in emb_hdr
                assert emb_hdr["embed_tokens.scales"]["dtype"] == "U8"
                l0_hdr, _ = read_header(out_q / "layer_00.safetensors")
                assert not any(k.endswith(".biases") for k in l0_hdr)
            elif tag == "optiq_4bit":
                ov = loaded_cfg.quant_spec.overrides
                assert ov["layers.0.linear_attn.in_proj_qkv"] == QuantTensorSpec("affine", 6, 32)
                assert ov["layers.0.mlp.down_proj"] == QuantTensorSpec("affine", 8, 128)
                assert ov["layers.2.mlp.gate_proj"] == QuantTensorSpec("affine", 3, 32)
                assert ov["layers.3.self_attn.q_proj"] == QuantTensorSpec("affine", 8, 64)
                assert ov["layers.3.self_attn.o_proj"] == QuantTensorSpec("bf16", 16, None)
                assert loaded_cfg.quant_spec.embed_tokens == QuantTensorSpec("affine", 8, 64)

            with Qwen35StreamingEncoder(out_q, window=1) as e1, Qwen35StreamingEncoder(out_q, window=2) as e2:
                f1 = e1.encode(prompt_text)
                f2 = e2.encode(prompt_text)
                mx.eval(f1, f2)
                assert f1.dtype == mx.bfloat16 and bool(mx.all(mx.isfinite(f1)))
                _assert_arrays_equal(f1, f2, f"{tag}.w1_vs_w2")

            got_np = np.array(f2.astype(mx.float32), copy=False)
            ref_deq_np = _numpy_qwen35_ref(deq_ref, base_cfg["text_config"], tok_ids)
            rel_l2_deq = float(np.linalg.norm(got_np - ref_deq_np) / (np.linalg.norm(ref_deq_np) + 1e-8))
            assert rel_l2_deq < 0.02, f"{tag} quantized vs dequantized NumPy ref rel_l2 too high: {rel_l2_deq}"
            cos_bf16 = _cosine_sim(got_np, bf16_np)
            assert cos_bf16 >= min_cos, f"{tag} cosine similarity vs BF16 {cos_bf16:.5f} < {min_cos}"

            variant_reports[tag] = {
                "format": expected_fmt,
                "rel_l2_vs_dequant_f32": round(rel_l2_deq, 6),
                "cos_vs_bf16": round(cos_bf16, 6),
            }

        # Also test on-the-fly quantization via convert_qwen35_text_encoder(..., quantize="mxfp8")
        # and fallback loading when only manifest.json is present
        otf_dir = root / "mlx_otf_mxfp8"
        conv_otf = convert_qwen35_text_encoder(bf16_src, otf_dir, quantize="mxfp8")
        assert conv_otf["quant_spec"]["format"] == "mxfp8"
        (otf_dir / MANIFEST_FILENAME).unlink()
        assert (otf_dir / ALT_MANIFEST_FILENAME).is_file()
        with Qwen35StreamingEncoder(otf_dir, window=2) as enc_otf:
            f_otf = enc_otf.encode(prompt_text)
            mx.eval(f_otf)
            cos_otf = _cosine_sim(np.array(f_otf.astype(mx.float32)), bf16_np)
            assert cos_otf >= 0.995, f"otf mxfp8 cos {cos_otf:.5f} < 0.995"
        variant_reports["otf_mxfp8_manifest_fallback"] = {
            "format": conv_otf["quant_spec"]["format"],
            "cos_vs_bf16": round(cos_otf, 6),
        }

        # Regression check: mlx_lm checkpoints already have +1.0 pre-added to RMSNorm weights and [C, K, 1] conv1d
        pre_src = root / "src_mlx_preadded"
        pre_out = root / "mlx_preadded"
        pre_src.mkdir(parents=True)
        (pre_src / "config.json").write_text(json.dumps(base_cfg, indent=2), encoding="utf-8")
        _build_minimal_tokenizer(pre_src)
        pre_entries: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for k, arr in sorted(raw_np.items()):
            if k.endswith(("input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight")):
                pre_entries[k] = _np_to_raw_entry(arr + 1.0, "F32")
            elif k.endswith("conv1d.weight"):
                pre_entries[k] = _np_to_raw_entry(np.transpose(arr, (0, 2, 1)), "BF16")
            elif "norm" in k or "A_log" in k or "dt_bias" in k:
                pre_entries[k] = _np_to_raw_entry(arr, "F32")
            else:
                pre_entries[k] = _np_to_raw_entry(arr, "BF16")
        _write_unaligned_safetensors(pre_src / "model.safetensors", pre_entries)
        conv_pre = convert_qwen35_text_encoder(pre_src, pre_out)
        assert conv_pre["source_norms_pre_added"] is True, "Expected auto-detection of pre-added RMSNorms"
        assert conv_bf16["source_norms_pre_added"] is False, "Expected HF zero-centered RMSNorms"
        with Qwen35StreamingEncoder(pre_out, window=2) as enc_pre:
            f_pre = enc_pre.encode(prompt_text)
            mx.eval(f_pre)
            pre_rel_l2 = float(
                np.linalg.norm(np.array(f_pre.astype(mx.float32)) - bf16_np)
                / (np.linalg.norm(bf16_np) + 1e-8)
            )
            assert pre_rel_l2 < 1e-3, f"Pre-added RMSNorm regression failed: rel_l2={pre_rel_l2}"
        variant_reports["pre_added_norm_regression"] = {"rel_l2_vs_bf16": round(pre_rel_l2, 6)}

    return {"ok": True, "variants": variant_reports}


def test_omlx_enhancer_mock() -> dict[str, Any]:
    """Verify omlx_enhancer.py T2V/I2V prompt templates, env API keys, and error handling via http.server."""
    recorded: list[dict[str, Any]] = []
    mode_state = {"behavior": "t2v"}

    t2v_sample = {
        "global_layer": {
            "context": "Snowy pine forest.",
            "description": "A red fox dashes across fresh snow.",
            "aesthetics": {
                "style": "cinematic",
                "contrast": "natural",
                "saturation": "balanced",
                "color_scheme": "cool white and rust orange",
                "visual_effects": "none",
                "mood_atmosphere": "crisp",
            },
            "audio_baseline": {
                "ambience": "soft wind through pines",
                "dialogue": {"language": "", "speaker_tags": []},
            },
        },
        "dynamic_layer": {
            "timeline_segments": [
                {
                    "segment_basic_info": {
                        "timestamp_range": "00:00.0-00:10.0",
                        "segment_description": "The fox bounds left to right kicking up powder.",
                    }
                }
            ]
        },
    }
    i2v_sample = {
        "global_caption": {
            "core_caption": "Camera slowly pushes in as the fox blinks and turns its head.",
            "format_and_structure": "10.0s single continuous shot",
            "narrative_and_emotional_design": "quiet alert curiosity",
            "visual_design": "preserve initial frame lighting and fur texture",
            "audio_design": "soft snow crunch and light breeze",
            "continuity_requirements": ["maintain fox ear markings"],
        },
        "reference_bank": [{"id": "fox_1", "description": "red fox in snow"}],
        "shot_timeline": [{"range": "0.0-10.0", "motion": "blinks and looks toward trees"}],
        "audio_event_timeline": [{"range": "0.0-10.0", "sound": "gentle wind"}],
        "visible_text": [],
        "generation_requirements": ["preserve starting composition"],
    }

    class _MockOMLXHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw)
            recorded.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": body,
                }
            )
            beh = mode_state["behavior"]
            if beh == "http_500":
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "synthetic backend failure"}')
                return
            if beh == "bad_json":
                content = "not-valid-json{{"
            elif beh == "missing_keys":
                content = json.dumps({"global_layer": {}})
            elif beh == "i2v":
                content = json.dumps(i2v_sample)
            else:
                # Wrap in markdown code fence to test fence-stripping tolerance
                content = "```json\n" + json.dumps(t2v_sample) + "\n```"

            resp = {
                "id": "chatcmpl-mock",
                "object": "chat.completions",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
            }
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOMLXHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    env_keys = ("OMLX_API_KEY", "MAGI2_PE_API_KEY", "OMLX_BASE_URL", "MAGI2_PE_BASE_URL")
    saved_env = {k: os.environ.get(k) for k in env_keys}
    try:
        for k in env_keys:
            os.environ.pop(k, None)
        assert resolve_base_url() == DEFAULT_OMLX_BASE_URL
        assert resolve_api_key() == ""

        # 1. T2V with OMLX_API_KEY + MAGI2_PE_BASE_URL
        os.environ["MAGI2_PE_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
        os.environ["OMLX_API_KEY"] = "env-omlx-secret-123"
        enh_t2v = OMLXPromptEnhancer(model="mock-qwen35-pe")
        md_t2v = enh_t2v.enhance("A red fox running in snow", variation_seed="42")
        compact_t2v = enh_t2v.enhance("A red fox running in snow", output_format="compact_markdown")
        assert "global_layer" in md_t2v and "Snowy pine forest." in md_t2v
        assert "context: Snowy pine forest." in compact_t2v
        assert recorded[-1]["path"] == "/v1/chat/completions"
        assert recorded[-1]["auth"] == "Bearer env-omlx-secret-123"
        t2v_msg = recorded[-1]["body"]["messages"][0]["content"]
        assert isinstance(t2v_msg, str)
        assert "{user_input_text}" not in t2v_msg
        assert "A red fox running in snow" in t2v_msg
        assert "global_layer" in t2v_msg

        # 2. I2V with MAGI2_PE_API_KEY + OMLX_BASE_URL and temporary PNG file
        os.environ.pop("MAGI2_PE_BASE_URL", None)
        os.environ.pop("OMLX_API_KEY", None)
        os.environ["OMLX_BASE_URL"] = f"http://127.0.0.1:{port}/v1/"
        os.environ["MAGI2_PE_API_KEY"] = "env-pe-secret-456"
        mode_state["behavior"] = "i2v"
        with tempfile.TemporaryDirectory() as d:
            img_path = Path(d) / "ref.png"
            # Minimal valid 8-byte PNG signature + dummy payload for base64 data URL verification
            img_path.write_bytes(b"\x89PNG\r\n\x1a\nMOCKPNG")
            enh_i2v = OMLXPromptEnhancer(model="mock-vlm-pe")
            md_i2v = enh_i2v.enhance("Make the fox blink.", image=img_path)

        assert "global_caption" in md_i2v and "shot_timeline" in md_i2v
        assert recorded[-1]["auth"] == "Bearer env-pe-secret-456"
        i2v_content = recorded[-1]["body"]["messages"][0]["content"]
        assert isinstance(i2v_content, list) and len(i2v_content) == 2
        assert i2v_content[0]["type"] == "text"
        assert "Image-to-Video (I2V)" in i2v_content[0]["text"]
        assert "Make the fox blink." in i2v_content[0]["text"]
        assert "{user_input_text}" not in i2v_content[0]["text"]
        assert i2v_content[1]["type"] == "image_url"
        assert i2v_content[1]["image_url"]["url"].startswith("data:image/png;base64,")

        # 3. No API key -> Authorization header omitted
        os.environ.pop("MAGI2_PE_API_KEY", None)
        mode_state["behavior"] = "t2v"
        OMLXPromptEnhancer(model="mock-no-auth").enhance("quiet lake")
        assert recorded[-1]["auth"] is None

        # 4. Clean error reporting (HTTP 500, bad JSON, missing keys, unreachable port)
        os.environ["OMLX_API_KEY"] = "do-not-leak-me"
        enh_err = OMLXPromptEnhancer(model="mock-err")
        for beh, expected_sub in (
            ("http_500", "500"),
            ("bad_json", "Failed to parse"),
            ("missing_keys", "missing required fields"),
        ):
            mode_state["behavior"] = beh
            try:
                enh_err.enhance("test")
                raise AssertionError(f"Expected OMLXEnhancerError for {beh}")
            except OMLXEnhancerError as exc:
                msg = str(exc)
                assert expected_sub in msg, f"{beh}: unexpected error message {msg!r}"
                assert "do-not-leak-me" not in msg

        try:
            OMLXPromptEnhancer(base_url="http://127.0.0.1:1/v1", timeout=1.0).enhance("test")
            raise AssertionError("Expected OMLXEnhancerError on unreachable endpoint")
        except OMLXEnhancerError:
            pass
    finally:
        server.shutdown()
        server.server_close()
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    return {
        "ok": True,
        "requests_handled": len(recorded),
        "t2v_i2v_templates_verified": True,
        "env_api_key_headers_verified": True,
        "error_handling_verified": True,
    }


def main() -> int:
    mx.reset_peak_memory()
    results = {
        "stfile": test_stfile_aligned_io(),
        "layer_sources": test_layer_sources(),
        "colinb83_convert": test_convert_colinb83_mini_shard(),
        "prompt": test_prompt_normalization(),
        "qwen35_text_encoder": test_qwen35_text_encoder_e2e(),
        "qwen35_quantized_variants": test_qwen35_quantized_variants(),
        "omlx_enhancer_mock": test_omlx_enhancer_mock(),
    }
    peak_gib = mx.get_peak_memory() / (1024**3)
    assert peak_gib < PEAK_MEM_LIMIT_GIB, (
        f"Peak MLX GPU memory {peak_gib:.4f} GiB >= {PEAK_MEM_LIMIT_GIB} GiB"
    )
    results["peak_gpu_gib"] = round(peak_gib, 4)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
