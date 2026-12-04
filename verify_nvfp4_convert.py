"""Part 1A & 4: Verify lossless colinb83 NVFP4 -> MLX native nvfp4 conversion.

Checks:
  1. Synthetic round-trip (--synthetic): quantizes synthetic W_gate/W_up/W_down [16, K, N]
     using Colnb83's exact NVFP4 file layout (high-nibble first, cuBLAS-tiled E4M3 scales,
     per-expert f32 scale2), converts to MLX uint32 + plain uint8 scales, and checks:
       - mx.dequantize(..., mode="nvfp4") * scale2 == colinb83 reference (max_abs_diff)
       - fused W_gate_up + scale2 + swiglu7 + W_down + scale2 via mx.gather_qmm(..., mode="nvfp4")
         matches FP32 reference (rel_l2)
  2. Real Layer 2 slice (--real-slice <safetensors>): verifies real colinb83 weights captured
     from Colab against PyTorch nvfp4_dequant_reference & PyTorch MoE forward output.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

OUT_DIR = Path(os.environ.get("MAGI2_MLX_HOME", str(Path(__file__).resolve().parent)))
BLOCK = 16
_F4_MAX = 6.0
_F8_MAX = 448.0


def _e4m3_table_np() -> np.ndarray:
    code = np.arange(127, dtype=np.int32)
    e = code >> 3
    m = (code & 7).astype(np.float32)
    vals = np.where(e == 0, (m / 8.0) * (2.0 ** -6), (1.0 + m / 8.0) * np.exp2(e.astype(np.float32) - 7.0))
    # 127 is NaN/reserved in E4M3fn; pad to 256 safely
    out = np.zeros(256, dtype=np.float32)
    out[:127] = vals
    return out


def _e2m1_table_np() -> np.ndarray:
    pos = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    return np.concatenate([pos, -pos])


_E4M3_LUT = _e4m3_table_np()
_E2M1_LUT = _e2m1_table_np()


def _e2m1_encode_np(a: np.ndarray) -> np.ndarray:
    m = np.clip(np.abs(a), 0.0, _F4_MAX)
    code = np.where(
        m < 2.0,
        np.rint(m * 2.0),
        np.where(m < 4.0, np.rint(m) + 2.0, np.rint(m * 0.5) + 4.0),
    ).astype(np.uint8)
    sign = (np.signbit(a).astype(np.uint8)) << 3
    return code | sign


def _float32_to_e4m3fn_u8_np(x: np.ndarray) -> np.ndarray:
    """Nearest finite unsigned E4M3 code (0..126) for non-negative float32 array."""
    x_clip = np.clip(x.astype(np.float32), 0.0, _F8_MAX)
    lut = _E4M3_LUT[:127]
    # Broadcast search: find closest index in 127-entry monotone table
    idx = np.searchsorted(lut, x_clip, side="left")
    idx_lo = np.clip(idx - 1, 0, 126)
    idx_hi = np.clip(idx, 0, 126)
    d_lo = np.abs(x_clip - lut[idx_lo])
    d_hi = np.abs(lut[idx_hi] - x_clip)
    # Tie-break to even code (standard IEEE/FP8 round-to-nearest-even)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    return np.where(choose_hi, idx_hi, idx_lo).astype(np.uint8)


def swizzle_block_scales_np(s: np.ndarray) -> np.ndarray:
    *lead, R, C = s.shape
    pr = ((R + 127) // 128) * 128
    pc = ((C + 3) // 4) * 4
    if (pr, pc) != (R, C):
        p = np.zeros((*lead, pr, pc), dtype=s.dtype)
        p[..., :R, :C] = s
        s = p
    t = s.reshape(-1, pr // 128, 4, 32, pc // 4, 4)
    return np.ascontiguousarray(t.transpose(0, 1, 4, 3, 2, 5).reshape(*lead, pr, pc))


def unswizzle_block_scales_np(b: np.ndarray, R: int, C: int) -> np.ndarray:
    *lead, pr, pc = b.shape
    assert (pr, pc) == (((R + 127) // 128) * 128, ((C + 3) // 4) * 4), (b.shape, R, C)
    t = b.reshape(-1, pr // 128, pc // 4, 32, 4, 4)
    return np.ascontiguousarray(t.transpose(0, 1, 4, 3, 2, 5).reshape(*lead, pr, pc)[..., :R, :C])


def nvfp4_quantize_colinb83_np(w_ekn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [E, K, N] float32/bf16 into Colnb83 file layout:
    returns (weight_u8 [E, N, K//2], weight_scale_swizzled_u8 [E, N', K/16'], scale2_f32 [E]).
    """
    E, K, N = w_ekn.shape
    assert K % BLOCK == 0 and N % 2 == 0
    x = np.transpose(w_ekn.astype(np.float32), (0, 2, 1))  # [E, N, K]
    xb = x.reshape(E, N, K // BLOCK, BLOCK)
    amax = np.max(np.abs(xb), axis=(1, 2, 3))
    scale2 = np.maximum(amax / (_F8_MAX * _F4_MAX), 1e-30).astype(np.float32)
    rel = (np.max(np.abs(xb), axis=-1) / _F4_MAX) / scale2[:, None, None]
    bcode = _float32_to_e4m3fn_u8_np(rel)
    total = scale2[:, None, None] * _E4M3_LUT[bcode]
    safe_total = np.where(total == 0.0, 1.0, total)[..., None]
    scaled = np.where(total[..., None] == 0.0, 0.0, xb / safe_total)
    codes = _e2m1_encode_np(scaled).reshape(E, N, K)
    # Pack high nibble first: element 2i in high nibble, 2i+1 in low nibble
    packed = ((codes[..., 0::2] << 4) | codes[..., 1::2]).astype(np.uint8)
    return np.ascontiguousarray(packed), swizzle_block_scales_np(bcode), scale2


def dequant_colinb83_ref_np(weight_u8: np.ndarray, weight_scale_swizzled_u8: np.ndarray, scale2_f32: np.ndarray) -> np.ndarray:
    """Reference dequantization -> [E, N, K] float32 (exact Colnb83 math)."""
    E, N, half_k = weight_u8.shape
    K = half_k * 2
    codes = np.stack((weight_u8 >> 4, weight_u8 & 0x0F), axis=-1).reshape(E, N, K)
    bcode = unswizzle_block_scales_np(weight_scale_swizzled_u8, N, K // BLOCK)
    vals = _E2M1_LUT[codes]
    total = _E4M3_LUT[bcode] * scale2_f32[:, None, None]
    return (vals.reshape(E, N, K // BLOCK, BLOCK) * total[..., None]).reshape(E, N, K)


def colinb83_file_to_mlx_nvfp4(
    weight_u8: np.ndarray,
    weight_scale_swizzled_u8: np.ndarray,
    weight_scale_2_f32: np.ndarray,
) -> tuple[mx.array, mx.array, mx.array]:
    """Zero-recalculation lossless conversion from Colnb83 NVFP4 file tensors to MLX native nvfp4.

    1. Nibble swap per byte so element 2i moves from high nibble to low nibble (MLX uint32 little-endian).
    2. View contiguous uint8 [E, N, K//2] as uint32 [E, N, K//8].
    3. Unswizzle cuBLAS-tiled E4M3 scales [E, N', K/16'] -> plain [E, N, K/16] uint8.
    """
    E, N, half_k = weight_u8.shape
    K = half_k * 2
    assert K % 8 == 0 and K % BLOCK == 0
    swapped = np.ascontiguousarray((((weight_u8 & 0x0F) << 4) | (weight_u8 >> 4)).astype(np.uint8))
    w_q = mx.array(swapped.view(np.uint32))
    scales = mx.array(unswizzle_block_scales_np(weight_scale_swizzled_u8, N, K // BLOCK))
    scale2 = mx.array(weight_scale_2_f32.astype(np.float32))
    return w_q, scales, scale2


@mx.compile
def swiglu7_split(gate: mx.array, up: mx.array) -> mx.array:
    g = mx.minimum(gate.astype(mx.float32), 7.0)
    u = mx.clip(up.astype(mx.float32), -7.0, 7.0)
    return (g * mx.sigmoid(1.702 * g) * (u + 1.0)).astype(gate.dtype)


def swiglu7_np(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g = np.minimum(gate.astype(np.float32), 7.0)
    u = np.clip(up.astype(np.float32), -7.0, 7.0)
    return g * (1.0 / (1.0 + np.exp(-1.702 * g))) * (u + 1.0)


def check_dequant_exactness(
    name: str,
    weight_u8: np.ndarray,
    wscale_u8: np.ndarray,
    scale2_f32: np.ndarray,
    external_bf16_ekn: np.ndarray | None = None,
) -> dict[str, Any]:
    ref_enk = dequant_colinb83_ref_np(weight_u8, wscale_u8, scale2_f32)
    w_q, scales, scale2 = colinb83_file_to_mlx_nvfp4(weight_u8, wscale_u8, scale2_f32)
    mx.eval(w_q, scales, scale2)
    deq_mlx = mx.dequantize(w_q, scales, biases=None, group_size=16, bits=4, mode="nvfp4", dtype=mx.float32)
    deq_mlx_scaled = deq_mlx * scale2[:, None, None]
    mx.eval(deq_mlx_scaled)
    mlx_enk = np.array(deq_mlx_scaled, copy=False)
    diff = np.abs(mlx_enk - ref_enk)
    res: dict[str, Any] = {
        "name": name,
        "w_q_shape": list(w_q.shape),
        "scales_shape": list(scales.shape),
        "max_abs_diff_vs_colinb83_f32": float(np.max(diff)),
        "mean_abs_diff_vs_colinb83_f32": float(np.mean(diff)),
    }
    if external_bf16_ekn is not None:
        ext_enk = np.transpose(external_bf16_ekn.astype(np.float32), (0, 2, 1))
        mlx_bf16_enk = np.array(deq_mlx_scaled.astype(mx.bfloat16).astype(mx.float32), copy=False)
        res["max_abs_diff_bf16_vs_torch"] = float(np.max(np.abs(mlx_bf16_enk - ext_enk)))
    return res


def check_moe_forward(
    wg_pack: tuple[np.ndarray, np.ndarray, np.ndarray],
    wu_pack: tuple[np.ndarray, np.ndarray, np.ndarray],
    wd_pack: tuple[np.ndarray, np.ndarray, np.ndarray],
    x_np: np.ndarray,
    e_idx_np: np.ndarray,
    probs_np: np.ndarray,
    y_torch_ref: np.ndarray | None = None,
) -> dict[str, Any]:
    S, d_head = x_np.shape
    _, top_k = e_idx_np.shape
    E = wg_pack[0].shape[0]
    d_exp = wg_pack[0].shape[1]

    wg_q, wg_s, wg_s2 = colinb83_file_to_mlx_nvfp4(*wg_pack)
    wu_q, wu_s, wu_s2 = colinb83_file_to_mlx_nvfp4(*wu_pack)
    wd_q, wd_s, wd_s2 = colinb83_file_to_mlx_nvfp4(*wd_pack)

    # Fuse W_gate and W_up along output dim (N = 2 * d_exp)
    wgu_q = mx.concatenate([wg_q, wu_q], axis=1)
    wgu_s = mx.concatenate([wg_s, wu_s], axis=1)
    mx.eval(wgu_q, wgu_s, wg_s2, wu_s2, wd_q, wd_s, wd_s2)

    e_flat = mx.array(e_idx_np.reshape(-1), dtype=mx.uint32)
    p_flat = mx.array(probs_np.reshape(-1), dtype=mx.float32)
    order = mx.argsort(e_flat)
    inv_order = mx.argsort(order)
    e_sorted = e_flat[order]
    tok_ids = mx.repeat(mx.arange(S, dtype=mx.uint32), top_k)[order]
    x_mx = mx.array(x_np, dtype=mx.bfloat16)
    x_g = x_mx[tok_ids][:, None, :]

    gu = mx.gather_qmm(
        x_g,
        wgu_q,
        wgu_s,
        biases=None,
        lhs_indices=None,
        rhs_indices=e_sorted,
        transpose=True,
        group_size=16,
        bits=4,
        mode="nvfp4",
        sorted_indices=True,
    )[:, 0, :]
    g_raw = gu[:, :d_exp] * wg_s2[e_sorted][:, None].astype(mx.bfloat16)
    u_raw = gu[:, d_exp:] * wu_s2[e_sorted][:, None].astype(mx.bfloat16)
    act = swiglu7_split(g_raw, u_raw)

    down = mx.gather_qmm(
        act[:, None, :],
        wd_q,
        wd_s,
        biases=None,
        lhs_indices=None,
        rhs_indices=e_sorted,
        transpose=True,
        group_size=16,
        bits=4,
        mode="nvfp4",
        sorted_indices=True,
    )[:, 0, :]
    eff_prob = (p_flat[order] * wd_s2[e_sorted]).astype(mx.bfloat16)[:, None]
    out_mlx = mx.sum((down * eff_prob)[inv_order].reshape(S, top_k, d_head), axis=1)
    mx.eval(out_mlx)
    out_np = np.array(out_mlx.astype(mx.float32), copy=False)

    # Pure FP32 reference using Colnb83 dequantized weights
    wg_f = dequant_colinb83_ref_np(*wg_pack)  # [E, d_exp, d_head]
    wu_f = dequant_colinb83_ref_np(*wu_pack)
    wd_f = dequant_colinb83_ref_np(*wd_pack)  # [E, d_head, d_exp]
    xf = x_np.astype(np.float32)
    ref_out = np.zeros((S, d_head), dtype=np.float32)
    for t in range(S):
        for k_i in range(top_k):
            e = int(e_idx_np[t, k_i])
            g_v = xf[t] @ wg_f[e].T
            u_v = xf[t] @ wu_f[e].T
            a_v = swiglu7_np(g_v, u_v)
            d_v = a_v @ wd_f[e].T
            ref_out[t] += probs_np[t, k_i] * d_v

    rel_l2 = float(np.linalg.norm(out_np - ref_out) / (np.linalg.norm(ref_out) + 1e-8))
    res = {
        "S": S,
        "E": E,
        "top_k": top_k,
        "moe_rel_l2_vs_fp32_dequant_ref": round(rel_l2, 6),
        "moe_max_abs_vs_fp32_dequant_ref": round(float(np.max(np.abs(out_np - ref_out))), 6),
    }
    if y_torch_ref is not None:
        yt = y_torch_ref.astype(np.float32)
        res["moe_rel_l2_vs_torch_ref"] = round(float(np.linalg.norm(out_np - yt) / (np.linalg.norm(yt) + 1e-8)), 6)
    return res


def run_synthetic() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    E, d_head, d_exp, S, top_k = 16, 256, 1280, 64, 6
    wg = (rng.standard_normal((E, d_head, d_exp)) * 0.05).astype(np.float32)
    wu = (rng.standard_normal((E, d_head, d_exp)) * 0.05).astype(np.float32)
    wd = (rng.standard_normal((E, d_exp, d_head)) * 0.05).astype(np.float32)

    wg_pack = nvfp4_quantize_colinb83_np(wg)
    wu_pack = nvfp4_quantize_colinb83_np(wu)
    wd_pack = nvfp4_quantize_colinb83_np(wd)

    deq_checks = [
        check_dequant_exactness("W_gate", *wg_pack),
        check_dequant_exactness("W_up", *wu_pack),
        check_dequant_exactness("W_down", *wd_pack),
    ]
    x_np = (rng.standard_normal((S, d_head)) * 0.5).astype(np.float32)
    e_idx_np = rng.integers(0, E, size=(S, top_k), dtype=np.int32)
    probs_np = rng.uniform(0.1, 1.0, size=(S, top_k)).astype(np.float32)
    probs_np /= np.sum(probs_np, axis=-1, keepdims=True)
    moe_check = check_moe_forward(wg_pack, wu_pack, wd_pack, x_np, e_idx_np, probs_np)

    out = {"mode": "synthetic", "dequant_checks": deq_checks, "moe_forward_check": moe_check}
    (OUT_DIR / "nvfp4_convert_check.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def run_real_slice(path: Path) -> dict[str, Any]:
    from safetensors import safe_open

    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="numpy") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    # Note: safetensors numpy framework reads F8_E4M3 as raw bytes or float; read raw via torch if needed or uint8
    # To avoid float8 numpy issues, check dtype:
    deq_checks = []
    packs = {}
    for name in ("W_gate", "W_up", "W_down"):
        w_u8 = tensors[f"{name}.weight"]
        ws_raw = tensors[f"{name}.weight_scale"]
        if ws_raw.dtype != np.uint8:
            ws_raw = ws_raw.view(np.uint8)
        s2 = tensors[f"{name}.weight_scale_2"].astype(np.float32).reshape(-1)
        ext_bf16 = tensors.get(f"{name}.deq_ref_f32")
        packs[name] = (w_u8, ws_raw, s2)
        deq_checks.append(check_dequant_exactness(name, w_u8, ws_raw, s2, external_bf16_ekn=ext_bf16))

    x_np = tensors["x_test_f32"].astype(np.float32)
    e_idx_np = tensors["e_idx"].astype(np.int32)
    probs_np = tensors["probs_f32"].astype(np.float32)
    y_torch_ref = tensors.get("y_ref_f32")
    moe_check = check_moe_forward(packs["W_gate"], packs["W_up"], packs["W_down"], x_np, e_idx_np, probs_np, y_torch_ref=y_torch_ref)

    out = {"mode": "real_layer2_slice", "source": str(path), "dequant_checks": deq_checks, "moe_forward_check": moe_check}
    (OUT_DIR / "nvfp4_real_slice_check.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--real-slice", type=Path, default=None)
    args = ap.parse_args()
    if args.synthetic:
        print(json.dumps(run_synthetic(), indent=2, ensure_ascii=False))
    if args.real_slice is not None:
        print(json.dumps(run_real_slice(args.real_slice), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
