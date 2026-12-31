"""Fused Metal and compiled mHC helpers for MAGI-2 482B pure MLX (exact CPU fallbacks).

Speeds up MAGI-2's 4-stream manifold-constrained hyper-connection (mHC) blocks on Apple Silicon GPU:
  - mhc_post_metal: fused residual mix + post-gate update (bf16)
  - mhc_mix4_metal: fused 4-stream weighted sum (bit-exact bf16)
  - sinkhorn20_compiled: 20 Sinkhorn-Knopp iterations compiled into a single launch
  - mhc_pre_metal: chunked projection * inv_rms + sinkhorn20_compiled + mhc_mix4_metal
"""
from __future__ import annotations

from typing import Any

import mlx.core as mx

from .layer import mhc_post_mlx, mhc_pre_mlx

_MHC_POST_METAL_SRC = """
uint idx = thread_position_in_grid.x;
uint C = C_DIM;
uint t = idx / C;
uint c = idx - t * C;
uint s_base = t * 4u * C + c;
uint h_base = t * 4u;
uint r_base = t * 16u;
float s0 = (float)s_in[s_base];
float s1 = (float)s_in[s_base + C];
float s2 = (float)s_in[s_base + 2u * C];
float s3 = (float)s_in[s_base + 3u * C];
float ov = (float)o_in[idx];
float hp0 = (float)hp_in[h_base];
float hp1 = (float)hp_in[h_base + 1u];
float hp2 = (float)hp_in[h_base + 2u];
float hp3 = (float)hp_in[h_base + 3u];
float y0 = (float)hr_in[r_base + 0u]*s0 + (float)hr_in[r_base + 1u]*s1 + (float)hr_in[r_base + 2u]*s2 + (float)hr_in[r_base + 3u]*s3 + hp0*ov;
float y1 = (float)hr_in[r_base + 4u]*s0 + (float)hr_in[r_base + 5u]*s1 + (float)hr_in[r_base + 6u]*s2 + (float)hr_in[r_base + 7u]*s3 + hp1*ov;
float y2 = (float)hr_in[r_base + 8u]*s0 + (float)hr_in[r_base + 9u]*s1 + (float)hr_in[r_base + 10u]*s2 + (float)hr_in[r_base + 11u]*s3 + hp2*ov;
float y3 = (float)hr_in[r_base + 12u]*s0 + (float)hr_in[r_base + 13u]*s1 + (float)hr_in[r_base + 14u]*s2 + (float)hr_in[r_base + 15u]*s3 + hp3*ov;
y_out[s_base] = (bfloat16_t)y0;
y_out[s_base + C] = (bfloat16_t)y1;
y_out[s_base + 2u * C] = (bfloat16_t)y2;
y_out[s_base + 3u * C] = (bfloat16_t)y3;
"""

_MHC_MIX4_METAL_SRC = """
uint idx = thread_position_in_grid.x;
uint C = C_DIM;
uint t = idx / C;
uint c = idx - t * C;
uint s_base = t * 4u * C + c;
uint h_base = t * 4u;
float acc = (float)pw_in[h_base + 0u] * (float)s_in[s_base]
          + (float)pw_in[h_base + 1u] * (float)s_in[s_base + C]
          + (float)pw_in[h_base + 2u] * (float)s_in[s_base + 2u * C]
          + (float)pw_in[h_base + 3u] * (float)s_in[s_base + 3u * C];
y_out[idx] = (bfloat16_t)acc;
"""

_MHC_POST_KERNEL: Any = None
_MHC_MIX4_KERNEL: Any = None


def _get_mhc_post_kernel() -> Any:
    global _MHC_POST_KERNEL
    if _MHC_POST_KERNEL is None:
        _MHC_POST_KERNEL = mx.fast.metal_kernel(
            name="mhc_post_4_bf16",
            input_names=["s_in", "o_in", "hp_in", "hr_in"],
            output_names=["y_out"],
            source=_MHC_POST_METAL_SRC,
        )
    return _MHC_POST_KERNEL


def _get_mhc_mix4_kernel() -> Any:
    global _MHC_MIX4_KERNEL
    if _MHC_MIX4_KERNEL is None:
        _MHC_MIX4_KERNEL = mx.fast.metal_kernel(
            name="mhc_mix_4_bf16",
            input_names=["s_in", "pw_in"],
            output_names=["y_out"],
            source=_MHC_MIX4_METAL_SRC,
        )
    return _MHC_MIX4_KERNEL


@mx.compile
def sinkhorn20_compiled(res: mx.array) -> mx.array:
    """Collapse 20 Sinkhorn-Knopp iterations into a single compiled kernel."""
    m = mx.softmax(res, axis=-1) + 1e-12
    for _ in range(20):
        m = m / (mx.sum(m, axis=-2, keepdims=True) + 1e-12)
        m = m / (mx.sum(m, axis=-1, keepdims=True) + 1e-12)
    return m


def _rms_inv_chunk(x_flat: mx.array) -> mx.array:
    xf = x_flat.astype(mx.float32)
    return mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + 1e-6)


_rms_inv_compiled = mx.compile(_rms_inv_chunk)


def mhc_mix4_metal(s: mx.array, pre_w: mx.array) -> mx.array:
    """Fused 4-stream weighted sum on GPU with exact CPU fallback."""
    if mx.default_device() != mx.gpu or s.dtype != mx.bfloat16 or int(s.shape[1]) != 4:
        return mx.sum(pre_w.astype(mx.float32)[:, :, None] * s.astype(mx.float32), axis=1).astype(s.dtype)
    S, _, C = int(s.shape[0]), int(s.shape[1]), int(s.shape[2])
    pw = pre_w if pre_w.dtype == mx.bfloat16 else pre_w.astype(mx.bfloat16)
    return _get_mhc_mix4_kernel()(
        inputs=[mx.contiguous(s), mx.contiguous(pw)],
        template=[("C_DIM", C)],
        grid=(S * C, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S, C)],
        output_dtypes=[mx.bfloat16],
    )[0]


def mhc_post_metal(s: mx.array, out: mx.array, h_post: mx.array, h_res: mx.array) -> mx.array:
    """Fused 4-stream mHC residual post update on GPU with exact CPU fallback."""
    if mx.default_device() != mx.gpu or s.dtype != mx.bfloat16 or int(s.shape[1]) != 4:
        return mhc_post_mlx(s, out, h_post, h_res)
    S, N, C = int(s.shape[0]), int(s.shape[1]), int(s.shape[2])
    o_b = out if out.dtype == mx.bfloat16 else out.astype(mx.bfloat16)
    hp_b = h_post if h_post.dtype == mx.bfloat16 else h_post.astype(mx.bfloat16)
    hr_b = h_res if h_res.dtype == mx.bfloat16 else h_res.astype(mx.bfloat16)
    return _get_mhc_post_kernel()(
        inputs=[mx.contiguous(s), mx.contiguous(o_b), mx.contiguous(hp_b), mx.contiguous(hr_b)],
        template=[("C_DIM", C)],
        grid=(S * C, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(S, N, C)],
        output_dtypes=[mx.bfloat16],
    )[0]


def default_mhc_t_chunk(proj_dtype: str) -> int:
    """Default GPU chunk size for mHC pre projection (bf16: 2048, fp32: 4096)."""
    return 2048 if proj_dtype == "bf16" else 4096


def mhc_pre_metal(
    s: mx.array,
    proj_w: mx.array,
    bias: mx.array,
    sizes: list[int],
    num_modality: int,
    n: int = 4,
    *,
    t_chunk: int | None = None,
    proj_dtype: str = "fp32",
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused mHC pre using chunked `(x @ W^T) * inv_rms` + `sinkhorn20_compiled` + `mhc_mix4_metal`."""
    if mx.default_device() != mx.gpu or s.dtype != mx.bfloat16 or n != 4 or num_modality != 1:
        return mhc_pre_mlx(s, proj_w, bias, sizes, num_modality, n=n)

    eff_chunk = default_mhc_t_chunk(proj_dtype) if t_chunk is None else int(t_chunk)
    T = int(s.shape[0])
    s_flat = s.reshape(T, -1)
    bf = bias.astype(mx.float32)
    h_parts: list[mx.array] = []
    if proj_dtype == "bf16":
        wt = proj_w.astype(s.dtype).T
        for st in range(0, T, eff_chunk):
            sc = s_flat[st : min(st + eff_chunk, T)]
            h_parts.append(mx.matmul(sc, wt).astype(mx.float32) * _rms_inv_compiled(sc) + bf)
    else:
        wt = proj_w.astype(mx.float32).T
        for st in range(0, T, eff_chunk):
            sc = s_flat[st : min(st + eff_chunk, T)]
            h_parts.append(mx.matmul(sc.astype(mx.float32), wt) * _rms_inv_compiled(sc) + bf)
    h = h_parts[0] if len(h_parts) == 1 else mx.concatenate(h_parts, axis=0)
    pre = h[:, :n]
    post = h[:, n : 2 * n]
    res = h[:, 2 * n :].reshape(T, n, n)
    m = sinkhorn20_compiled(res)
    pre_w = mx.sigmoid(pre).astype(s.dtype)
    mixed = mhc_mix4_metal(s, pre_w)
    return (2.0 * mx.sigmoid(post)).astype(s.dtype), m.astype(s.dtype), mixed
