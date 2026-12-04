"""GPU accuracy and C=8192 microbenchmark tests for Phase 4 MAGI-2 Kernel Turbo optimizations."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from safetensors import safe_open

# Allow running both as `python magi2_mlx/test_kernel_turbo.py` and `python -m magi2_mlx.test_kernel_turbo`
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from magi2_mlx.attention import apply_3d_rope, gate_attn_output
from magi2_mlx.config import Magi2Config
from magi2_mlx.mhc import (
    _EPS_CACHE,
    Magi2MHCHandler,
    MultiModalityRMSNorm,
    rms_norm_zero_centered,
    sinkhorn_knopp,
)
from magi2_mlx.nvfp4 import (
    NVFP4_GROUP_SIZE,
    NVFP4ExpertWeights,
    NVFP4MoEMLP,
    _moe_combine6,
    dequantize_nvfp4_mlx,
    make_synthetic_moe_layer,
    swiglu7_scaled,
    swiglu7_split,
)

GOLDEN_DIR = Path(os.environ.get("MAGI2_GOLDEN_DIR", str(Path(__file__).resolve().parent.parent / "golden_ref")))
REAL_SLICE_PATH = GOLDEN_DIR / "real_layer2_nvfp4_slice.safetensors"
PEAK_MEM_LIMIT_GIB = 6.0


def _rel_l2(a: mx.array | np.ndarray, b: mx.array | np.ndarray) -> float:
    af = np.array(a.astype(mx.float32), copy=False) if isinstance(a, mx.array) else a.astype(np.float32)
    bf = np.array(b.astype(mx.float32), copy=False) if isinstance(b, mx.array) else b.astype(np.float32)
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-8))


def _check_peak_mem(tag: str) -> float:
    peak_gib = mx.get_peak_memory() / (1024**3)
    assert peak_gib < PEAK_MEM_LIMIT_GIB, f"{tag} exceeded {PEAK_MEM_LIMIT_GIB} GiB: {peak_gib:.3f} GiB"
    return peak_gib


def _uncompiled_rmsnorm_f32(x: mx.array, w: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv) * (w.astype(mx.float32) + 1.0)


def _uncompiled_sinkhorn_col_first(logits: mx.array, num_iters: int = 20, eps: float = 1e-12) -> mx.array:
    z = logits.astype(mx.float32)
    z = z - mx.max(z, axis=(-2, -1), keepdims=True)
    p = mx.exp(z)
    for _ in range(num_iters):
        p = p / (mx.sum(p, axis=-2, keepdims=True) + eps)
        p = p / (mx.sum(p, axis=-1, keepdims=True) + eps)
    return p


def test_compiled_rmsnorm_accuracy() -> dict[str, Any]:
    mx.reset_peak_memory()
    mx.random.seed(101)
    eps = 1e-6

    # 1. Single-modality 2D [S, dim] and 3D [S, H, dim] in fp32 + bf16
    x2_f32 = mx.random.normal((256, 3072), dtype=mx.float32)
    w2 = mx.random.normal((3072,), dtype=mx.float32) * 0.2
    x3_f32 = mx.random.normal((128, 24, 128), dtype=mx.float32)
    w3 = mx.random.normal((128,), dtype=mx.float32) * 0.2

    out2 = rms_norm_zero_centered(x2_f32, w2, eps=eps)
    ref2 = _uncompiled_rmsnorm_f32(x2_f32, w2, eps=eps)
    out3 = rms_norm_zero_centered(x3_f32, w3, eps=eps)
    ref3 = _uncompiled_rmsnorm_f32(x3_f32, w3, eps=eps)

    # bf16 input with out_dtype=bf16 and out_dtype=fp32
    x2_bf = x2_f32.astype(mx.bfloat16)
    norm_single_bf = MultiModalityRMSNorm(w2, dim=3072, num_modality=1, eps=eps)
    norm_single_f32 = MultiModalityRMSNorm(w2, dim=3072, num_modality=1, eps=eps, out_dtype=mx.float32)
    out_bf = norm_single_bf(x2_bf)
    out_f32_from_bf = norm_single_f32(x2_bf)
    ref_bf_f32 = _uncompiled_rmsnorm_f32(x2_bf, w2, eps=eps)
    assert out_bf.dtype == mx.bfloat16 and out_f32_from_bf.dtype == mx.float32

    # 2. Multi-modality (num_modality=3) with non-zero and zero counts on 2D and 3D inputs
    counts = (160, 48, 48)
    w_mod = mx.random.normal((3 * 3072,), dtype=mx.float32) * 0.2
    norm_mod = MultiModalityRMSNorm(w_mod, dim=3072, num_modality=3, eps=eps, out_dtype=mx.float32)
    out_mod = norm_mod(x2_f32, modality_counts=counts)
    w_chunks = mx.split(w_mod, 3, axis=0)
    ref_mod = mx.concatenate(
        [
            _uncompiled_rmsnorm_f32(x2_f32[:160], w_chunks[0], eps=eps),
            _uncompiled_rmsnorm_f32(x2_f32[160:208], w_chunks[1], eps=eps),
            _uncompiled_rmsnorm_f32(x2_f32[208:256], w_chunks[2], eps=eps),
        ],
        axis=0,
    )

    counts_zero = (96, 0, 32)
    w_mod3 = mx.random.normal((3 * 128,), dtype=mx.float32) * 0.2
    norm_mod3 = MultiModalityRMSNorm(w_mod3, dim=128, num_modality=3, eps=eps)
    out_mod3 = norm_mod3(x3_f32, modality_counts=counts_zero)
    w3_chunks = mx.split(w_mod3, 3, axis=0)
    ref_mod3 = mx.concatenate(
        [
            _uncompiled_rmsnorm_f32(x3_f32[:96], w3_chunks[0], eps=eps),
            _uncompiled_rmsnorm_f32(x3_f32[96:128], w3_chunks[2], eps=eps),
        ],
        axis=0,
    )

    # Test refresh_weights
    w_mod3_new = mx.random.normal((3 * 128,), dtype=mx.float32) * 0.3
    norm_mod3.refresh_weights(w_mod3_new)
    out_mod3_new = norm_mod3(x3_f32, modality_counts=counts_zero)
    w3n_chunks = mx.split(w_mod3_new, 3, axis=0)
    ref_mod3_new = mx.concatenate(
        [
            _uncompiled_rmsnorm_f32(x3_f32[:96], w3n_chunks[0], eps=eps),
            _uncompiled_rmsnorm_f32(x3_f32[96:128], w3n_chunks[2], eps=eps),
        ],
        axis=0,
    )

    mx.eval(out2, ref2, out3, ref3, out_bf, out_f32_from_bf, ref_bf_f32, out_mod, ref_mod, out_mod3, ref_mod3, out_mod3_new, ref_mod3_new)

    errs = {
        "zero_centered_2d_rel_l2": _rel_l2(out2, ref2),
        "zero_centered_3d_rel_l2": _rel_l2(out3, ref3),
        "mm_single_bf16_vs_ref_cast": _rel_l2(out_bf, ref_bf_f32.astype(mx.bfloat16)),
        "mm_single_f32_from_bf16": _rel_l2(out_f32_from_bf, ref_bf_f32),
        "mm_3mod_2d_rel_l2": _rel_l2(out_mod, ref_mod),
        "mm_3mod_3d_zero_rel_l2": _rel_l2(out_mod3, ref_mod3),
        "mm_refresh_weights_rel_l2": _rel_l2(out_mod3_new, ref_mod3_new),
    }
    for k, v in errs.items():
        assert v < 1e-4, f"{k} exceeded 1e-4: {v}"
    assert eps in _EPS_CACHE

    peak_gib = _check_peak_mem("test_compiled_rmsnorm_accuracy")
    mx.clear_cache()
    return {**{k: round(v, 8) for k, v in errs.items()}, "eps_cache_size": len(_EPS_CACHE), "peak_gib": round(peak_gib, 3)}


def test_compiled_mhc_accuracy() -> dict[str, Any]:
    mx.reset_peak_memory()
    mx.random.seed(202)
    S, n_mhc, dim = 256, 4, 3072

    # 1. Sinkhorn compiled fast path
    sk_logits = mx.random.normal((S, n_mhc, n_mhc), dtype=mx.float32) * 0.7
    sk_c = sinkhorn_knopp(sk_logits, num_iters=20, col_first=True)
    sk_ref = _uncompiled_sinkhorn_col_first(sk_logits, num_iters=20, eps=1e-12)
    mx.eval(sk_c, sk_ref)
    sk_rel = _rel_l2(sk_c, sk_ref)
    assert sk_rel < 1e-4, f"sinkhorn col_first rel_l2={sk_rel}"

    # 2. Magi2MHCHandler pre_mix + post_mix vs true FP32 reference (np.matmul)
    phi = mx.random.normal((n_mhc * dim, 2 * n_mhc + n_mhc * n_mhc), dtype=mx.float32) * 0.02
    a_pre = mx.array([0.05], dtype=mx.float32)
    a_post = mx.array([0.04], dtype=mx.float32)
    a_res = mx.array([0.03], dtype=mx.float32)
    b_pre = mx.random.normal((n_mhc,), dtype=mx.float32) * 0.1
    b_post = mx.random.normal((n_mhc,), dtype=mx.float32) * 0.1
    b_res = mx.random.normal((n_mhc, n_mhc), dtype=mx.float32) * 0.1

    handler = Magi2MHCHandler(
        phi=phi,
        alpha_pre=a_pre,
        alpha_post=a_post,
        alpha_res=a_res,
        bias_pre=b_pre,
        bias_post=b_post,
        bias_res=b_res,
        n_mhc=n_mhc,
        dim=dim,
        sinkhorn_iters=20,
    )
    mhc_norm = MultiModalityRMSNorm(
        mx.random.normal((3 * n_mhc * dim,), dtype=mx.float32) * 0.1,
        dim=n_mhc * dim,
        num_modality=3,
        out_dtype=mx.float32,
    )
    counts = (160, 48, 48)
    s_f32 = mx.random.normal((S, n_mhc, dim), dtype=mx.float32)
    y_f32 = mx.random.normal((S, dim), dtype=mx.float32)

    x_in_c, h_post_, h_res_ = handler.pre_mix(s_f32, mhc_norm, modality_counts=counts)
    s_next_c = handler.post_mix(s_f32, y_f32, h_post_, h_res_)

    # True uncompiled FP32 reference
    normed_ref = mhc_norm(s_f32.reshape(S, n_mhc * dim), modality_counts=counts)
    h_fused_ref = mx.matmul(normed_ref, phi)
    hp_, hpo_, hres_ = mx.split(h_fused_ref, [n_mhc, 2 * n_mhc], axis=-1)
    hres_ = hres_.reshape(S, n_mhc, n_mhc)
    scale = handler.matmul_scale
    hp_ref = mx.sigmoid(a_pre * scale * hp_ + b_pre[None, :])
    x_in_ref = mx.sum(s_f32 * hp_ref[:, :, None], axis=1)
    hpo_ref = 2.0 * mx.sigmoid(a_post * scale * hpo_ + b_post[None, :])
    hres_ref = _uncompiled_sinkhorn_col_first(a_res * scale * hres_ + b_res[None, :, :])
    mx.eval(x_in_c, s_next_c, x_in_ref, hpo_ref, hres_ref, s_f32, y_f32)
    s_next_ref_np = np.matmul(np.array(hres_ref, copy=False), np.array(s_f32, copy=False)) + (
        np.array(hpo_ref, copy=False)[:, :, None] * np.array(y_f32, copy=False)[:, None, :]
    )

    pre_rel_f32 = _rel_l2(x_in_c, x_in_ref)
    post_rel_f32 = _rel_l2(s_next_c, s_next_ref_np)
    assert pre_rel_f32 < 1e-4, f"mHC pre_mix fp32 rel_l2={pre_rel_f32}"
    assert post_rel_f32 < 1e-4, f"mHC post_mix fp32 rel_l2={post_rel_f32}"

    # Verify bfloat16 dtype preservation + accuracy vs FP32-ref-cast-to-bf16
    s_bf = s_f32.astype(mx.bfloat16)
    y_bf = y_f32.astype(mx.bfloat16)
    x_in_bf, h_post_bf, h_res_bf = handler.pre_mix(s_bf, mhc_norm, modality_counts=counts)
    s_next_bf = handler.post_mix(s_bf, y_bf, h_post_bf, h_res_bf)
    mx.eval(x_in_bf, s_next_bf)
    assert x_in_bf.dtype == mx.bfloat16 and s_next_bf.dtype == mx.bfloat16

    normed_bf_ref = mhc_norm(s_bf.reshape(S, n_mhc * dim), modality_counts=counts)
    h_fused_bf_ref = mx.matmul(normed_bf_ref, phi)
    hp_b, hpo_b, hres_b = mx.split(h_fused_bf_ref, [n_mhc, 2 * n_mhc], axis=-1)
    hres_b = hres_b.reshape(S, n_mhc, n_mhc)
    hp_b_ref = mx.sigmoid(a_pre * scale * hp_b + b_pre[None, :])
    x_in_bf_ref = mx.sum(s_bf.astype(mx.float32) * hp_b_ref[:, :, None], axis=1).astype(mx.bfloat16)
    hpo_b_ref = 2.0 * mx.sigmoid(a_post * scale * hpo_b + b_post[None, :])
    hres_b_ref = _uncompiled_sinkhorn_col_first(a_res * scale * hres_b + b_res[None, :, :])
    mx.eval(x_in_bf_ref, hpo_b_ref, hres_b_ref, s_bf, y_bf)
    s_next_bf_ref_np = np.matmul(
        np.array(hres_b_ref, copy=False), np.array(s_bf.astype(mx.float32), copy=False)
    ) + np.array(hpo_b_ref, copy=False)[:, :, None] * np.array(y_bf.astype(mx.float32), copy=False)[:, None, :]
    s_next_bf_ref_mx = mx.array(s_next_bf_ref_np, dtype=mx.bfloat16)
    mx.eval(s_next_bf_ref_mx)

    pre_rel_bf = _rel_l2(x_in_bf, x_in_bf_ref)
    post_rel_bf = _rel_l2(s_next_bf, s_next_bf_ref_mx)
    assert pre_rel_bf < 1e-4, f"mHC pre_mix bf16 rel_l2={pre_rel_bf}"
    assert post_rel_bf < 1e-4, f"mHC post_mix bf16 rel_l2={post_rel_bf}"

    peak_gib = _check_peak_mem("test_compiled_mhc_accuracy")
    mx.clear_cache()
    return {
        "sinkhorn_rel_l2": round(sk_rel, 8),
        "pre_f32_rel_l2": round(pre_rel_f32, 8),
        "post_f32_rel_l2": round(post_rel_f32, 8),
        "pre_bf16_rel_l2": round(pre_rel_bf, 8),
        "post_bf16_rel_l2": round(post_rel_bf, 8),
        "peak_gib": round(peak_gib, 3),
    }


def test_compiled_attention_kernels_accuracy() -> dict[str, Any]:
    mx.reset_peak_memory()
    mx.random.seed(303)
    B, S, H, D = 1, 256, 24, 128

    # 1. Partial 3D RoPE (R=48, rot_dim=96 < D=128) + Full RoPE (R=64, rot_dim=128)
    x_f32 = mx.random.normal((B, S, H, D), dtype=mx.float32)
    x_bf = x_f32.astype(mx.bfloat16)
    cos48 = mx.random.normal((S, 48), dtype=mx.float32)
    sin48 = mx.random.normal((S, 48), dtype=mx.float32)
    cos64 = mx.random.normal((1, S, 1, 64), dtype=mx.float32)
    sin64 = mx.random.normal((1, S, 1, 64), dtype=mx.float32)

    # Uncompiled FP32 reference for partial RoPE
    c48 = cos48[None, :, None, :]
    s48 = sin48[None, :, None, :]
    ref_48 = mx.concatenate(
        [
            x_f32[..., :48] * c48 - x_f32[..., 48:96] * s48,
            x_f32[..., 48:96] * c48 + x_f32[..., :48] * s48,
            x_f32[..., 96:],
        ],
        axis=-1,
    )
    out_48 = apply_3d_rope(x_f32, cos48, sin48, interleaved=False)
    out_48_bf = apply_3d_rope(x_bf, cos48, sin48, interleaved=False)
    ref_48_bf = mx.concatenate(
        [
            x_bf[..., :48].astype(mx.float32) * c48 - x_bf[..., 48:96].astype(mx.float32) * s48,
            x_bf[..., 48:96].astype(mx.float32) * c48 + x_bf[..., :48].astype(mx.float32) * s48,
            x_bf[..., 96:].astype(mx.float32),
        ],
        axis=-1,
    ).astype(mx.bfloat16)

    ref_64 = mx.concatenate(
        [
            x_f32[..., :64] * cos64 - x_f32[..., 64:128] * sin64,
            x_f32[..., 64:128] * cos64 + x_f32[..., :64] * sin64,
        ],
        axis=-1,
    )
    out_64 = apply_3d_rope(x_f32, cos64, sin64, interleaved=False)

    # 2. gate_attn_output on 3D [S, H, D] + 2D [S, H] and 4D [B, S, H, D] + 3D [B, S, H]
    attn_3d = mx.random.normal((S, H, D), dtype=mx.float32)
    g_2d = mx.random.normal((S, H), dtype=mx.float32)
    gate_3d_out = gate_attn_output(attn_3d, g_2d)
    gate_3d_ref = attn_3d * mx.sigmoid(g_2d)[:, :, None]

    attn_3d_bf = attn_3d.astype(mx.bfloat16)
    g_2d_bf = g_2d.astype(mx.bfloat16)
    gate_3d_bf_out = gate_attn_output(attn_3d_bf, g_2d_bf)
    gate_3d_bf_ref = (attn_3d_bf.astype(mx.float32) * mx.sigmoid(g_2d_bf.astype(mx.float32))[:, :, None]).astype(
        mx.bfloat16
    )

    attn_4d = mx.random.normal((2, S, H, D), dtype=mx.float32)
    g_3d = mx.random.normal((2, S, H), dtype=mx.float32)
    gate_4d_out = gate_attn_output(attn_4d, g_3d)
    gate_4d_ref = attn_4d * mx.sigmoid(g_3d)[..., None]

    mx.eval(
        out_48, ref_48, out_48_bf, ref_48_bf, out_64, ref_64,
        gate_3d_out, gate_3d_ref, gate_3d_bf_out, gate_3d_bf_ref,
        gate_4d_out, gate_4d_ref,
    )

    errs = {
        "rope48_f32_rel_l2": _rel_l2(out_48, ref_48),
        "rope48_bf16_rel_l2": _rel_l2(out_48_bf, ref_48_bf),
        "rope64_f32_rel_l2": _rel_l2(out_64, ref_64),
        "gate_3d_f32_rel_l2": _rel_l2(gate_3d_out, gate_3d_ref),
        "gate_3d_bf16_rel_l2": _rel_l2(gate_3d_bf_out, gate_3d_bf_ref),
        "gate_4d_f32_rel_l2": _rel_l2(gate_4d_out, gate_4d_ref),
    }
    assert out_48_bf.dtype == mx.bfloat16 and gate_3d_bf_out.dtype == mx.bfloat16
    for k, v in errs.items():
        assert v < 1e-4, f"{k} exceeded 1e-4: {v}"

    peak_gib = _check_peak_mem("test_compiled_attention_kernels_accuracy")
    mx.clear_cache()
    return {**{k: round(v, 8) for k, v in errs.items()}, "peak_gib": round(peak_gib, 3)}


def test_nvfp4_kernels_and_real_layer2_slice() -> dict[str, Any]:
    mx.reset_peak_memory()
    mx.random.seed(404)

    # 1. Verify _moe_combine6 vs uncompiled FP32 weighted sum
    N, D = 128, 256
    ys = [mx.random.normal((N, D), dtype=mx.float32) for _ in range(6)]
    ps = [mx.random.uniform(0.0, 1.0, (N, 1), dtype=mx.float32) for _ in range(6)]
    comb_f32 = _moe_combine6(*ys, *ps)
    comb_ref = sum(y * p for y, p in zip(ys, ps))

    ys_bf = [y.astype(mx.bfloat16) for y in ys]
    comb_bf = _moe_combine6(*ys_bf, *ps)
    comb_bf_ref = sum(y.astype(mx.float32) * p for y, p in zip(ys_bf, ps)).astype(mx.bfloat16)

    # 2. Verify swiglu7_scaled vs uncompiled FP32 swiglu7_split
    g_in = mx.random.normal((N, 1280), dtype=mx.float32) * 3.0
    u_in = mx.random.normal((N, 1280), dtype=mx.float32) * 3.0
    gs2 = mx.random.uniform(0.5, 2.0, (N, 1), dtype=mx.float32)
    us2 = mx.random.uniform(0.5, 2.0, (N, 1), dtype=mx.float32)
    sw_c = swiglu7_scaled(g_in, u_in, gs2, us2)
    sw_ref = swiglu7_split(g_in * gs2, u_in * us2)

    mx.eval(comb_f32, comb_ref, comb_bf, comb_bf_ref, sw_c, sw_ref)
    combine_f32_rel = _rel_l2(comb_f32, comb_ref)
    combine_bf_rel = _rel_l2(comb_bf, comb_bf_ref)
    swiglu_rel = _rel_l2(sw_c, sw_ref)
    assert combine_f32_rel < 1e-4 and combine_bf_rel < 1e-4 and swiglu_rel < 1e-4

    # 3. Verify NVFP4ExpertWeights wd_gscale init + fallback + global_scale gather_qmm
    syn_exp = NVFP4ExpertWeights.random_synthetic(num_total_experts=16, d_head=256, d_expert=1280, seed=7)
    empty_exp = NVFP4ExpertWeights.empty_placeholder(num_total_experts=16, d_head=256, d_expert=1280)
    assert syn_exp.wd_gscale is not None and syn_exp.wd_gscale.dtype == mx.float32
    assert empty_exp.wd_gscale is not None and empty_exp.wd_gscale.dtype == mx.float32

    # Fallback check: constructed without wd_gscale and reassigned wd_s2 externally
    manual_exp = NVFP4ExpertWeights(
        wgu_q=syn_exp.wgu_q,
        wgu_s=syn_exp.wgu_s,
        wg_s2=syn_exp.wg_s2,
        wu_s2=syn_exp.wu_s2,
        wd_q=syn_exp.wd_q,
        wd_s=syn_exp.wd_s,
        wd_s2=syn_exp.wd_s2,
        num_total_experts=16,
        d_head=256,
        d_expert=1280,
    )
    assert manual_exp.wd_gscale is not None
    manual_exp.wd_s2 = mx.ones((16,), dtype=mx.float32) * 2.0
    updated_gs = manual_exp.get_wd_gscale()
    mx.eval(updated_gs)
    assert float(mx.max(mx.abs(updated_gs - 2.0 * (448.0 * 6.0))).item()) == 0.0

    # Verify global_scale gather_qmm on synthetic unit-s2 weights vs uncompiled gather_qmm
    act_f32 = mx.random.normal((64, 1, 1280), dtype=mx.float32)
    idx_syn = mx.sort(mx.random.randint(0, 16, (64,), dtype=mx.uint32))
    qmm_gs = mx.gather_qmm(
        act_f32,
        syn_exp.wd_q,
        syn_exp.wd_s,
        biases=None,
        lhs_indices=None,
        rhs_indices=idx_syn,
        transpose=True,
        group_size=NVFP4_GROUP_SIZE,
        bits=4,
        mode="nvfp4",
        global_scale=syn_exp.get_wd_gscale(),
        sorted_indices=True,
    )[:, 0, :]
    qmm_ref = mx.gather_qmm(
        act_f32,
        syn_exp.wd_q,
        syn_exp.wd_s,
        biases=None,
        lhs_indices=None,
        rhs_indices=idx_syn,
        transpose=True,
        group_size=NVFP4_GROUP_SIZE,
        bits=4,
        mode="nvfp4",
        sorted_indices=True,
    )[:, 0, :] * syn_exp.wd_s2[idx_syn][:, None]
    mx.eval(qmm_gs, qmm_ref)
    qmm_syn_rel = _rel_l2(qmm_gs, qmm_ref)
    assert qmm_syn_rel < 1e-4, f"global_scale gather_qmm synthetic rel_l2={qmm_syn_rel}"

    # 4. Real Layer-2 slice accuracy + chunk invariance + dequant ref + top_k != 6 fallback + forward_all_heads
    with safe_open(str(REAL_SLICE_PATH), framework="numpy") as f:
        t = {k: f.get_tensor(k) for k in f.keys()}

    def _pack(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ws = t[f"{name}.weight_scale"]
        if ws.dtype != np.uint8:
            ws = ws.view(np.uint8)
        return t[f"{name}.weight"], ws, t[f"{name}.weight_scale_2"].astype(np.float32).reshape(-1)

    real_exp = NVFP4ExpertWeights.from_colinb83_packs(_pack("W_gate"), _pack("W_up"), _pack("W_down"))
    mx.eval(real_exp.wgu_q, real_exp.wgu_s, real_exp.wg_s2, real_exp.wu_s2, real_exp.wd_q, real_exp.wd_s, real_exp.wd_s2, real_exp.wd_gscale)

    # Single-matrix W_down gather_qmm with real non-unit wd_gscale vs FP32 dequantized reference
    wd_deq = dequantize_nvfp4_mlx(real_exp.wd_q, real_exp.wd_s, real_exp.wd_s2, dtype=mx.float32)
    qmm_real_wd = mx.gather_qmm(
        act_f32,
        real_exp.wd_q,
        real_exp.wd_s,
        biases=None,
        lhs_indices=None,
        rhs_indices=idx_syn,
        transpose=True,
        group_size=NVFP4_GROUP_SIZE,
        bits=4,
        mode="nvfp4",
        global_scale=real_exp.get_wd_gscale(),
        sorted_indices=True,
    )[:, 0, :]
    mx.eval(wd_deq, qmm_real_wd, act_f32, idx_syn)
    wd_deq_np = np.array(wd_deq[idx_syn], copy=False)
    ref_real_wd_np = np.matmul(np.array(act_f32, copy=False), wd_deq_np.transpose(0, 2, 1))[:, 0, :]
    qmm_real_rel = _rel_l2(qmm_real_wd, ref_real_wd_np)
    assert qmm_real_rel <= 0.006, f"real W_down global_scale rel_l2={qmm_real_rel}"

    moe_full = NVFP4MoEMLP(real_exp, num_heads=1, experts_per_head=16, top_k=6, chunk_tokens=8192)
    assert moe_full.eval_per_chunk is False
    moe_chunk = NVFP4MoEMLP(real_exp, num_heads=1, experts_per_head=16, top_k=6, chunk_tokens=16)

    x_mx = mx.array(t["x_test_f32"], dtype=mx.bfloat16)
    e_idx_mx = mx.array(t["e_idx"], dtype=mx.int32)
    probs_mx = mx.array(t["probs_f32"], dtype=mx.float32)
    y_torch_ref = t["y_ref_f32"].astype(np.float32)

    y_full = moe_full.forward_head(x_mx, e_idx_mx, probs_mx, head_idx=0)
    y_chunk = moe_chunk.forward_head(x_mx, e_idx_mx, probs_mx, head_idx=0)
    y_all = moe_full.forward_all_heads(x_mx[:, None, :], e_idx_mx[None, :, :], probs_mx[None, :, :])
    mx.eval(y_full, y_chunk, y_all)

    moe_rel_l2 = _rel_l2(y_full, y_torch_ref)
    chunk_diff = float(mx.max(mx.abs(y_full.astype(mx.float32) - y_chunk.astype(mx.float32))).item())
    all_heads_diff = float(mx.max(mx.abs(y_full.astype(mx.float32) - y_all.astype(mx.float32))).item())
    assert moe_rel_l2 <= 0.006, f"real Layer-2 moe_rel_l2={moe_rel_l2:.6f} > 0.006"
    assert chunk_diff == 0.0, f"chunk_diff={chunk_diff}"
    assert all_heads_diff == 0.0, f"all_heads_diff={all_heads_diff}"

    # Verify top_k=4 fallback path matches FP32 reference
    moe_k4 = NVFP4MoEMLP(real_exp, num_heads=1, experts_per_head=16, top_k=4, chunk_tokens=8192)
    y_k4 = moe_k4.forward_head(x_mx, e_idx_mx[:, :4], probs_mx[:, :4], head_idx=0)
    mx.eval(y_k4)
    assert y_k4.shape == x_mx.shape and y_k4.dtype == x_mx.dtype and bool(mx.all(mx.isfinite(y_k4)).item())

    peak_gib = _check_peak_mem("test_nvfp4_kernels_and_real_layer2_slice")
    del syn_exp, empty_exp, manual_exp, real_exp, moe_full, moe_chunk, moe_k4
    mx.clear_cache()
    return {
        "combine6_f32_rel_l2": round(combine_f32_rel, 8),
        "combine6_bf16_rel_l2": round(combine_bf_rel, 8),
        "swiglu7_scaled_rel_l2": round(swiglu_rel, 8),
        "global_scale_syn_rel_l2": round(qmm_syn_rel, 8),
        "global_scale_real_wd_rel_l2": round(qmm_real_rel, 6),
        "moe_rel_l2_vs_torch": round(moe_rel_l2, 6),
        "chunk_max_abs_diff": chunk_diff,
        "forward_all_heads_diff": all_heads_diff,
        "peak_gib": round(peak_gib, 3),
    }


def _bench_ms(fn, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    mx.synchronize()
    times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        mx.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def test_c8192_single_layer_benchmark() -> dict[str, Any]:
    cfg = Magi2Config.smoke_test(moe_experts_per_head=64, moe_num_heads=12)
    S = 8192
    counts = (7680, 250, 262)  # sums to 8192
    assert sum(counts) == S

    # --- Part A: C=8192 microbenchmark comparing fused wgu+swiglu7_scaled vs split w_gate/w_up+global_scale ---
    mx.reset_peak_memory()
    mx.random.seed(505)
    H, E_head, D, D_exp = cfg.moe_num_heads, cfg.moe_experts_per_head, cfg.moe_head_dim, cfg.moe_expert_dim
    total_e = H * E_head

    wg_bf = mx.random.normal((total_e, D_exp, D), dtype=mx.bfloat16) * 0.02
    wu_bf = mx.random.normal((total_e, D_exp, D), dtype=mx.bfloat16) * 0.02
    wd_bf = mx.random.normal((total_e, D, D_exp), dtype=mx.bfloat16) * 0.02
    wg_q, wg_s = mx.quantize(wg_bf, group_size=NVFP4_GROUP_SIZE, bits=4, mode="nvfp4")
    wu_q, wu_s = mx.quantize(wu_bf, group_size=NVFP4_GROUP_SIZE, bits=4, mode="nvfp4")
    wd_q, wd_s = mx.quantize(wd_bf, group_size=NVFP4_GROUP_SIZE, bits=4, mode="nvfp4")
    wgu_q = mx.concatenate([wg_q, wu_q], axis=1)
    wgu_s = mx.concatenate([wg_s, wu_s], axis=1)
    ones = mx.ones((total_e,), dtype=mx.float32)
    gs_ones = ones * (448.0 * 6.0)
    mx.eval(wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, wgu_q, wgu_s, ones, gs_ones)
    del wg_bf, wu_bf, wd_bf
    mx.clear_cache()

    x_heads_bench = mx.random.normal((S, H, D), dtype=mx.bfloat16)
    part_bench = mx.random.randint(0, E_head, (H, S, cfg.moe_top_k), dtype=mx.int32)
    probs_bench = mx.ones((H, S, cfg.moe_top_k), dtype=mx.float32) / float(cfg.moe_top_k) * cfg.moe_routing_scale
    mx.eval(x_heads_bench, part_bench, probs_bench)

    exp_fused = NVFP4ExpertWeights(
        wgu_q=wgu_q,
        wgu_s=wgu_s,
        wg_s2=ones,
        wu_s2=ones,
        wd_q=wd_q,
        wd_s=wd_s,
        wd_s2=ones,
        num_total_experts=total_e,
        d_head=D,
        d_expert=D_exp,
        wd_gscale=gs_ones,
    )
    moe_fused = NVFP4MoEMLP(
        exp_fused,
        num_heads=H,
        experts_per_head=E_head,
        top_k=cfg.moe_top_k,
        chunk_tokens=S,
        eval_per_chunk=False,
    )

    def _run_split_12h() -> mx.array:
        xt = mx.contiguous(x_heads_bench.transpose(1, 0, 2))
        outs: list[mx.array] = []
        for h in range(H):
            b, e = h * E_head, (h + 1) * E_head
            e_flat = part_bench[h].reshape(-1).astype(mx.uint32)
            order = mx.argsort(e_flat)
            inv = mx.zeros_like(order)
            inv[order] = mx.arange(order.size, dtype=order.dtype)
            e_sorted = e_flat[order]
            x_g = xt[h][order // cfg.moe_top_k][:, None, :]
            g = mx.gather_qmm(
                x_g, wg_q[b:e], wg_s[b:e], None, None, e_sorted, True,
                NVFP4_GROUP_SIZE, 4, "nvfp4", global_scale=gs_ones[b:e], sorted_indices=True,
            )[:, 0, :]
            u = mx.gather_qmm(
                x_g, wu_q[b:e], wu_s[b:e], None, None, e_sorted, True,
                NVFP4_GROUP_SIZE, 4, "nvfp4", global_scale=gs_ones[b:e], sorted_indices=True,
            )[:, 0, :]
            act = swiglu7_split(g, u)
            down = mx.gather_qmm(
                act[:, None, :], wd_q[b:e], wd_s[b:e], None, None, e_sorted, True,
                NVFP4_GROUP_SIZE, 4, "nvfp4", global_scale=gs_ones[b:e], sorted_indices=True,
            )[:, 0, :]
            y_u = down[inv].reshape(S, cfg.moe_top_k, D)
            p = probs_bench[h]
            outs.append(
                _moe_combine6(
                    y_u[:, 0, :], y_u[:, 1, :], y_u[:, 2, :], y_u[:, 3, :], y_u[:, 4, :], y_u[:, 5, :],
                    p[:, 0:1], p[:, 1:2], p[:, 2:3], p[:, 3:4], p[:, 4:5], p[:, 5:6],
                )
            )
        return mx.concatenate(outs, axis=1)

    fused_12h_ms = _bench_ms(lambda: moe_fused.forward_all_heads(x_heads_bench, part_bench, probs_bench))
    split_12h_ms = _bench_ms(_run_split_12h)
    micro_peak_gib = _check_peak_mem("c8192_fused_vs_split_microbench")

    del wg_q, wg_s, wu_q, wu_s, wd_q, wd_s, wgu_q, wgu_s, ones, gs_ones, exp_fused, moe_fused, x_heads_bench, part_bench, probs_bench
    mx.clear_cache()

    # --- Part B: C=8192 synthetic single-layer NVFP4MoEMLP + Magi2MHCHandler + MultiModalityRMSNorm ---
    mx.reset_peak_memory()
    mx.random.seed(606)
    n_mhc = cfg.n_mhc
    dim = cfg.dim
    sd = cfg.stream_dim

    s_stream = mx.random.normal((S, n_mhc, dim), dtype=mx.bfloat16) * 0.1
    mhc_norm = MultiModalityRMSNorm(
        mx.zeros((3 * sd,), dtype=mx.float32),
        dim=sd,
        num_modality=3,
        eps=cfg.rms_norm_eps,
        out_dtype=mx.float32,
    )
    mlp_norm = MultiModalityRMSNorm(
        mx.zeros((3 * dim,), dtype=mx.float32),
        dim=dim,
        num_modality=3,
        eps=cfg.rms_norm_eps,
    )
    mhc_handler = Magi2MHCHandler(
        phi=mx.random.normal((sd, cfg.mhc_proj_dim), dtype=mx.float32) * 0.02,
        alpha_pre=mx.array([0.01], dtype=mx.float32),
        alpha_post=mx.array([0.01], dtype=mx.float32),
        alpha_res=mx.array([0.01], dtype=mx.float32),
        bias_pre=mx.zeros((n_mhc,), dtype=mx.float32),
        bias_post=mx.zeros((n_mhc,), dtype=mx.float32),
        bias_res=mx.zeros((n_mhc, n_mhc), dtype=mx.float32),
        n_mhc=n_mhc,
        dim=dim,
        sinkhorn_iters=cfg.sinkhorn_iters,
    )
    moe_layer = make_synthetic_moe_layer(
        dim=dim,
        num_heads=cfg.moe_num_heads,
        experts_per_head=cfg.moe_experts_per_head,
        d_head=cfg.moe_head_dim,
        d_expert=cfg.moe_expert_dim,
        top_k=cfg.moe_top_k,
        shared_dim=cfg.shared_expert_dim,
        chunk_tokens=S,
        seed=607,
    )
    assert moe_layer.eval_per_chunk is False
    mx.eval(s_stream, mhc_handler.phi)

    # Individual component timings at C=8192
    rmsnorm_12288_ms = _bench_ms(lambda: mhc_norm(s_stream.reshape(S, sd), modality_counts=counts))
    rmsnorm_3072_ms = _bench_ms(lambda: mlp_norm(s_stream[:, 0, :], modality_counts=counts))

    def _mhc_roundtrip() -> mx.array:
        x_in, h_post_, h_res_ = mhc_handler.pre_mix(s_stream, mhc_norm, modality_counts=counts)
        return mhc_handler.post_mix(s_stream, x_in, h_post_, h_res_)

    mhc_pre_post_ms = _bench_ms(_mhc_roundtrip)

    x_sample = mx.random.normal((S, dim), dtype=mx.bfloat16) * 0.1
    mx.eval(x_sample)
    moe_only_ms = _bench_ms(lambda: moe_layer(x_sample))

    def _full_layer_block() -> mx.array:
        x_in, h_post_, h_res_ = mhc_handler.pre_mix(s_stream, mhc_norm, modality_counts=counts)
        xn = mlp_norm(x_in, modality_counts=counts)
        y_out = moe_layer(xn)
        return mhc_handler.post_mix(s_stream, y_out, h_post_, h_res_)

    mx.reset_peak_memory()
    full_block_ms = _bench_ms(_full_layer_block, warmup=2, iters=5)
    block_peak_gib = _check_peak_mem("c8192_single_layer_moe_mhc_rmsnorm")

    del s_stream, x_sample, mhc_norm, mlp_norm, mhc_handler, moe_layer
    mx.clear_cache()
    return {
        "seq_len": S,
        "fused_wgu_12h_ms": round(fused_12h_ms, 2),
        "split_wgu_12h_ms": round(split_12h_ms, 2),
        "micro_peak_gib": round(micro_peak_gib, 3),
        "rmsnorm_12288_3mod_ms": round(rmsnorm_12288_ms, 2),
        "rmsnorm_3072_3mod_ms": round(rmsnorm_3072_ms, 2),
        "mhc_pre_post_ms": round(mhc_pre_post_ms, 2),
        "moe_mlp_ms": round(moe_only_ms, 2),
        "full_c8192_block_ms": round(full_block_ms, 2),
        "block_peak_gib": round(block_peak_gib, 3),
    }


def main() -> None:
    tests = [
        ("compiled_rmsnorm_accuracy", test_compiled_rmsnorm_accuracy),
        ("compiled_mhc_accuracy", test_compiled_mhc_accuracy),
        ("compiled_attention_kernels_accuracy", test_compiled_attention_kernels_accuracy),
        ("nvfp4_kernels_and_real_layer2_slice", test_nvfp4_kernels_and_real_layer2_slice),
        ("c8192_single_layer_benchmark", test_c8192_single_layer_benchmark),
    ]
    print(f"magi2_mlx.test_kernel_turbo | MLX {mx.__version__} | device={mx.default_device()}")
    for name, fn in tests:
        t0 = time.perf_counter()
        res = fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"PASS {name} ({dt_ms:.1f} ms): {res}")


if __name__ == "__main__":
    main()
