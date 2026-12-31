"""Pure-MLX MAGI-2 482B NVFP4 converter, checkpoint-faithful TransformerLayer, and async layer streaming."""
from __future__ import annotations

import concurrent.futures
import fcntl
import json
import math
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from safetensors import safe_open

F_NOCACHE = 48
NVFP4_GROUP_SIZE = 16
VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


def unswizzle_block_scales_np(b: np.ndarray, R: int, C: int) -> np.ndarray:
    """Untile cuBLAS-swizzled [..., R', C'] E4M3 scales back to plain [..., R, C] uint8."""
    *lead, pr, pc = b.shape
    expected = (((R + 127) // 128) * 128, ((C + 3) // 4) * 4)
    if (pr, pc) != expected:
        raise ValueError(f"Unexpected swizzled scale shape {b.shape} for (R={R}, C={C}), expected {expected}")
    t = b.reshape(-1, pr // 128, pc // 4, 32, 4, 4)
    return np.ascontiguousarray(t.transpose(0, 1, 4, 3, 2, 5).reshape(*lead, pr, pc)[..., :R, :C])


def mesmertech_nvfp4_to_mlx_np(
    weight_u8: np.ndarray,
    weight_scale_swizzled_u8: np.ndarray,
    weight_scale_2_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lossless bit-exact NumPy conversion from mesmertech NVFP4 -> MLX native nvfp4 arrays.

    Handles both 2D ordinary linears ([N, K//2], scale_2 scalar/[1]) and 3D expert banks
    ([E, N, K//2], scale_2 [E]).
    Returns (w_q_u32 [..., N, K//8], scales_u8 [..., N, K//16], scale2_f32 [E] or scalar).
    """
    if weight_u8.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D NVFP4 weight, got {weight_u8.shape}")
    *lead, N, half_k = weight_u8.shape
    K = half_k * 2
    if K % 16 != 0:
        raise ValueError(f"K={K} must be divisible by 16")
    if weight_scale_swizzled_u8.dtype != np.uint8:
        weight_scale_swizzled_u8 = weight_scale_swizzled_u8.view(np.uint8)
    # Swap nibbles: mesmertech packs even cols in high nibble; MLX expects even cols in low nibble
    swapped = np.ascontiguousarray((((weight_u8 & 0x0F) << 4) | (weight_u8 >> 4)).astype(np.uint8))
    w_q_u32 = swapped.view(np.uint32)
    scales_u8 = unswizzle_block_scales_np(weight_scale_swizzled_u8, N, K // NVFP4_GROUP_SIZE)
    scale2_f32 = np.ascontiguousarray(weight_scale_2_f32.astype(np.float32))
    return w_q_u32, scales_u8, scale2_f32


@dataclass
class NVFP4Linear:
    """2D NVFP4 quantized linear ([N, K//8] u32, [N, K//16] u8, scalar f32 scale2) for M5 NAX quantized_matmul."""

    w_q: mx.array
    scales: mx.array
    scale2: mx.array  # scalar float32
    out_features: int
    in_features: int
    num_modality: int = 1
    _w_chunks: tuple[tuple[mx.array, mx.array], ...] | None = None

    def __post_init__(self) -> None:
        if self.num_modality > 1:
            wq_s = mx.split(self.w_q, self.num_modality, axis=0)
            sc_s = mx.split(self.scales, self.num_modality, axis=0)
            self._w_chunks = tuple(zip(wq_s, sc_s))

    def __call__(self, x: mx.array, sizes: list[int] | None = None) -> mx.array:
        s2 = self.scale2.astype(x.dtype)
        if self.num_modality == 1:
            y = mx.quantized_matmul(
                x, self.w_q, self.scales, biases=None,
                transpose=True, group_size=NVFP4_GROUP_SIZE, bits=4, mode="nvfp4",
            )
            return y * s2
        assert sizes is not None and self._w_chunks is not None
        parts = []
        off = 0
        for c, (wq_m, sc_m) in zip(sizes, self._w_chunks):
            if c > 0:
                ym = mx.quantized_matmul(
                    x[off : off + c], wq_m, sc_m, biases=None,
                    transpose=True, group_size=NVFP4_GROUP_SIZE, bits=4, mode="nvfp4",
                )
                parts.append(ym * s2)
                off += c
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


@mx.compile
def swiglu7_chunk_mlx(x: mx.array) -> mx.array:
    """Official MAGI-2 482B swiglu7: split [gate | linear] along last dim (NOT interleaved)."""
    half = x.shape[-1] // 2
    g = mx.minimum(x[..., :half].astype(mx.float32), 7.0)
    u = mx.clip(x[..., half:].astype(mx.float32), -7.0, 7.0)
    return (g * mx.sigmoid(1.702 * g) * (u + 1.0)).astype(x.dtype)


@mx.compile
def swiglu7_chunk_scaled_mlx(x: mx.array, scale2_col: mx.array) -> mx.array:
    """Fused per-expert scale2 * [gate | linear] -> swiglu7 in float32."""
    half = x.shape[-1] // 2
    s2 = scale2_col.astype(mx.float32)
    g = mx.minimum(x[..., :half].astype(mx.float32) * s2, 7.0)
    u = mx.clip(x[..., half:].astype(mx.float32) * s2, -7.0, 7.0)
    return (g * mx.sigmoid(1.702 * g) * (u + 1.0)).astype(x.dtype)


def rms_norm_grouped_mlx(
    x: mx.array,
    weight: mx.array | None,
    sizes: list[int],
    eps: float = 1e-6,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Exact match to official magi2.py rms_norm (fp32 rsqrt, optional per-modality weights)."""
    dt = out_dtype or x.dtype
    xf = x.astype(mx.float32)
    t = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    if weight is None:
        return t.astype(dt)
    dim = x.shape[-1]
    wf = weight.astype(mx.float32).reshape(-1, dim)
    if wf.shape[0] == 1:
        return (t * wf[0]).astype(dt)
    parts = []
    off = 0
    for i, c in enumerate(sizes):
        if c > 0:
            w_m = wf[i]
            if x.ndim == 3:
                w_m = w_m[None, None, :]
            parts.append(t[off : off + c] * w_m)
            off += c
    out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    return out.astype(dt)


def grouped_linear_fp32_mlx(x: mx.array, weight: mx.array, sizes: list[int], num_modality: int) -> mx.array:
    if num_modality == 1:
        return mx.matmul(x, weight.T)
    chunks = mx.split(weight, num_modality, axis=0)
    parts = []
    off = 0
    for c, wm in zip(sizes, chunks):
        if c > 0:
            parts.append(mx.matmul(x[off : off + c], wm.T))
            off += c
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


def apply_rope_482b_mlx(x: mx.array, rope: mx.array) -> mx.array:
    """Rotate first rope.shape[-1] channels of x [S, H, D] by [sin | cos], returning bfloat16."""
    half = rope.shape[-1] // 2
    rf = rope.astype(mx.float32)
    sin = rf[:, None, :half]
    cos = rf[:, None, half:]
    xf = x.astype(mx.float32)
    x1 = xf[..., :half]
    x2 = xf[..., half : 2 * half]
    rest = xf[..., 2 * half :]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return mx.concatenate([o1, o2, rest], axis=-1).astype(mx.bfloat16)


def mhc_pre_mlx(
    s: mx.array,      # [T, n, c] bf16
    proj_w: mx.array, # [num_mod*(2n+n^2), n*c] f32
    bias: mx.array,   # [2n+n^2] f32
    sizes: list[int],
    num_modality: int,
    n: int = 4,
) -> tuple[mx.array, mx.array, mx.array]:
    T = s.shape[0]
    x_flat = s.reshape(T, -1).astype(mx.float32)
    x_norm = x_flat * mx.rsqrt(mx.mean(x_flat * x_flat, axis=-1, keepdims=True) + 1e-6)
    h = grouped_linear_fp32_mlx(x_norm, proj_w, sizes, num_modality) + bias
    pre = h[:, :n]
    post = h[:, n : 2 * n]
    res = h[:, 2 * n :].reshape(T, n, n)
    m = mx.softmax(res, axis=-1) + 1e-12
    for _ in range(20):
        m = m / (mx.sum(m, axis=-2, keepdims=True) + 1e-12)
        m = m / (mx.sum(m, axis=-1, keepdims=True) + 1e-12)
    pre_w = mx.sigmoid(pre).astype(s.dtype).astype(mx.float32)
    mixed = mx.sum(pre_w[:, :, None] * s.astype(mx.float32), axis=1).astype(s.dtype)
    return (2.0 * mx.sigmoid(post)).astype(s.dtype), m.astype(s.dtype), mixed


def mhc_post_mlx(s: mx.array, out: mx.array, h_post: mx.array, h_res: mx.array) -> mx.array:
    spread = h_post.astype(mx.float32)[:, :, None] * out.astype(mx.float32)[:, None, :]
    res = mx.matmul(h_res.astype(mx.float32), s.astype(mx.float32))
    return (res + spread).astype(s.dtype)


class Magi2MoELayer482BMLX:
    """Single 482B MoE TransformerLayer (layers 2..37) running entirely from converted MLX NVFP4 weights."""

    def __init__(self, tensors: dict[str, mx.array], layer_idx: int) -> None:
        p = f"block.layers.{layer_idx}"
        self.layer_idx = layer_idx
        self.num_heads_q = 64
        self.num_heads_kv = 8
        self.head_dim = 128
        self.q_size = 64 * 128
        self.kv_size = 8 * 128
        self.moe_num_heads = 16
        self.moe_experts = 256
        self.moe_head_dim = 512
        self.moe_top_k = 8
        self.moe_route_scale = 5.16

        # mHC
        self.mhc_attn_w = tensors[f"{p}.mhc_attn.proj.weight"]
        self.mhc_attn_b = tensors[f"{p}.mhc_attn.bias"]
        self.mhc_mlp_w = tensors[f"{p}.mhc_mlp.proj.weight"]
        self.mhc_mlp_b = tensors[f"{p}.mhc_mlp.bias"]

        # Attention (num_modality=1 for MoE layers 2..37)
        self.attn_pre_norm = tensors[f"{p}.attention.pre_norm.weight"]
        self.attn_g = tensors[f"{p}.attention.linear_g.weight"]
        self.attn_qkv = NVFP4Linear(
            tensors[f"{p}.attention.linear_qkv.w_q"],
            tensors[f"{p}.attention.linear_qkv.scales"],
            tensors[f"{p}.attention.linear_qkv.scale2"],
            out_features=10240, in_features=6144, num_modality=1,
        )
        self.attn_proj = NVFP4Linear(
            tensors[f"{p}.attention.linear_proj.w_q"],
            tensors[f"{p}.attention.linear_proj.scales"],
            tensors[f"{p}.attention.linear_proj.scale2"],
            out_features=6144, in_features=8192, num_modality=1,
        )
        self.q_norm = tensors[f"{p}.attention.q_norm.weight"]
        self.k_norm = tensors[f"{p}.attention.k_norm.weight"]
        self.sinks = tensors[f"{p}.attention.sinks"].astype(mx.bfloat16)

        # MLP (pre_norm has NUM_MODALITY=3; modality_* has NUM_MODALITY=3)
        self.mlp_pre_norm = tensors[f"{p}.mlp.pre_norm.weight"]
        self.split_linear = NVFP4Linear(
            tensors[f"{p}.mlp.split_linear.w_q"],
            tensors[f"{p}.mlp.split_linear.scales"],
            tensors[f"{p}.mlp.split_linear.scale2"],
            out_features=8192, in_features=6144, num_modality=1,
        )
        self.merge_linear = NVFP4Linear(
            tensors[f"{p}.mlp.merge_linear.w_q"],
            tensors[f"{p}.mlp.merge_linear.scales"],
            tensors[f"{p}.mlp.merge_linear.scale2"],
            out_features=6144, in_features=8192, num_modality=1,
        )
        self.shared_gu = NVFP4Linear(
            tensors[f"{p}.mlp.shared_gate_up_proj.w_q"],
            tensors[f"{p}.mlp.shared_gate_up_proj.scales"],
            tensors[f"{p}.mlp.shared_gate_up_proj.scale2"],
            out_features=4096, in_features=6144, num_modality=1,
        )
        self.shared_down = NVFP4Linear(
            tensors[f"{p}.mlp.shared_down_proj.w_q"],
            tensors[f"{p}.mlp.shared_down_proj.scales"],
            tensors[f"{p}.mlp.shared_down_proj.scale2"],
            out_features=6144, in_features=2048, num_modality=1,
        )
        self.mod_gu = NVFP4Linear(
            tensors[f"{p}.mlp.modality_gate_up_proj.w_q"],
            tensors[f"{p}.mlp.modality_gate_up_proj.scales"],
            tensors[f"{p}.mlp.modality_gate_up_proj.scale2"],
            out_features=4096, in_features=6144, num_modality=NUM_MODALITY,
        )
        self.mod_down = NVFP4Linear(
            tensors[f"{p}.mlp.modality_down_proj.w_q"],
            tensors[f"{p}.mlp.modality_down_proj.scales"],
            tensors[f"{p}.mlp.modality_down_proj.scale2"],
            out_features=6144, in_features=2048, num_modality=NUM_MODALITY,
        )

        # Routed Multi-Head MoE
        self.router_w = tensors[f"{p}.mlp.moe_mlp.router.weight"].astype(mx.float32).reshape(16, 256, 512)
        self.router_bias = tensors[f"{p}.mlp.moe_mlp.router.expert_bias"].astype(mx.float32).reshape(16, 1, 256)
        self.w_gu_q = tensors[f"{p}.mlp.moe_mlp.W_gate_up.w_q"]
        self.w_gu_s = tensors[f"{p}.mlp.moe_mlp.W_gate_up.scales"]
        self.w_gu_s2 = tensors[f"{p}.mlp.moe_mlp.W_gate_up.scale2"]
        self.w_d_q = tensors[f"{p}.mlp.moe_mlp.W_down.w_q"]
        self.w_d_s = tensors[f"{p}.mlp.moe_mlp.W_down.scales"]
        self.w_d_s2 = tensors[f"{p}.mlp.moe_mlp.W_down.scale2"]

    def run_attention(
        self,
        x: mx.array,
        rope: mx.array,
        sizes: list[int],
        perm: mx.array | None,
        inv_perm: mx.array | None,
    ) -> mx.array:
        rows = x.shape[0]
        xn = rms_norm_grouped_mlx(x, self.attn_pre_norm, sizes, 1e-6, mx.bfloat16)
        g = mx.matmul(xn.astype(mx.float32), self.attn_g.T)
        qkv = self.attn_qkv(xn)
        q = qkv[:, : self.q_size].reshape(rows, self.num_heads_q, self.head_dim)
        k = qkv[:, self.q_size : self.q_size + self.kv_size].reshape(rows, self.num_heads_kv, self.head_dim)
        v = qkv[:, self.q_size + self.kv_size :].reshape(rows, self.num_heads_kv, self.head_dim)

        q = rms_norm_grouped_mlx(q, self.q_norm, sizes, 1e-6, mx.float32)
        k = rms_norm_grouped_mlx(k, self.k_norm, sizes, 1e-6, mx.float32)
        if inv_perm is not None:
            q, k, v = q[inv_perm], k[inv_perm], v[inv_perm]
        q = apply_rope_482b_mlx(q, rope).transpose(1, 0, 2)[None]  # [1, 64, S, 128]
        k = apply_rope_482b_mlx(k, rope).transpose(1, 0, 2)[None]  # [1, 8, S, 128]
        v = v.transpose(1, 0, 2)[None]

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=1.0 / math.sqrt(self.head_dim), sinks=self.sinks
        )[0].transpose(1, 0, 2)  # [S, 64, 128]
        if perm is not None:
            out = out[perm]
        gate = mx.sigmoid(g).reshape(rows, self.num_heads_q, 1)
        out = (out.astype(mx.float32) * gate).reshape(rows, self.q_size).astype(mx.bfloat16)
        return self.attn_proj(out)

    def run_moe_mlp(self, x_mid: mx.array, chunk_tokens: int = 8192) -> mx.array:
        S = x_mid.shape[0]
        xh = x_mid.reshape(S, self.moe_num_heads, self.moe_head_dim)
        logits = mx.einsum("shd,hed->hse", xh.astype(mx.float32), self.router_w)
        scores = mx.sigmoid(logits)
        biased = scores + self.router_bias
        ids = mx.argpartition(-biased, kth=self.moe_top_k - 1, axis=-1)[..., : self.moe_top_k]
        top_scores = mx.take_along_axis(scores, ids, axis=-1)
        probs = top_scores / (mx.sum(top_scores, axis=-1, keepdims=True) + 1e-12) * self.moe_route_scale

        def _head_chunk(xh_h: mx.array, e_flat: mx.array, p_flat: mx.array, h: int, slen: int) -> mx.array:
            order = mx.argsort(e_flat)
            inv_order = mx.argsort(order)
            e_sorted = e_flat[order].astype(mx.uint32)
            tok_ids = mx.repeat(mx.arange(slen, dtype=mx.uint32), self.moe_top_k)[order]
            x_g = xh_h[tok_ids][:, None, :]
            base, end = h * self.moe_experts, (h + 1) * self.moe_experts

            gu = mx.gather_qmm(
                x_g,
                self.w_gu_q[base:end],
                self.w_gu_s[base:end],
                biases=None,
                lhs_indices=None,
                rhs_indices=e_sorted,
                transpose=True,
                group_size=NVFP4_GROUP_SIZE,
                bits=4,
                mode="nvfp4",
                sorted_indices=True,
            )[:, 0, :]
            gu_s2_tok = self.w_gu_s2[base:end][e_sorted][:, None]
            act = swiglu7_chunk_scaled_mlx(gu, gu_s2_tok)

            down = mx.gather_qmm(
                act[:, None, :],
                self.w_d_q[base:end],
                self.w_d_s[base:end],
                biases=None,
                lhs_indices=None,
                rhs_indices=e_sorted,
                transpose=True,
                group_size=NVFP4_GROUP_SIZE,
                bits=4,
                mode="nvfp4",
                sorted_indices=True,
            )[:, 0, :]
            # Fuse W_down per-expert scale2 directly into router probs before summing in fp32
            p_eff = (p_flat[order].astype(mx.float32) * self.w_d_s2[base:end][e_sorted])[:, None]
            weighted = down.astype(mx.float32) * p_eff
            out_h = mx.sum(weighted[inv_order].reshape(slen, self.moe_top_k, self.moe_head_dim), axis=1).astype(x_mid.dtype)
            mx.eval(out_h)
            return out_h

        head_outs = []
        for h in range(self.moe_num_heads):
            if S <= chunk_tokens:
                head_outs.append(_head_chunk(xh[:, h, :], ids[h].reshape(-1), probs[h].reshape(-1), h, S))
            else:
                parts = []
                for start in range(0, S, chunk_tokens):
                    end_s = min(start + chunk_tokens, S)
                    parts.append(_head_chunk(xh[start:end_s, h, :], ids[h, start:end_s].reshape(-1), probs[h, start:end_s].reshape(-1), h, end_s - start))
                head_outs.append(mx.concatenate(parts, axis=0))
        return mx.stack(head_outs, axis=1).reshape(S, 8192)

    def run_mlp(self, x: mx.array, sizes: list[int], chunk_tokens: int = 8192) -> mx.array:
        xn = rms_norm_grouped_mlx(x, self.mlp_pre_norm, sizes, 1e-6, mx.bfloat16)
        routed = self.merge_linear(self.run_moe_mlp(self.split_linear(xn), chunk_tokens=chunk_tokens))
        shared = self.shared_down(swiglu7_chunk_mlx(self.shared_gu(xn)))
        specific = self.mod_down(swiglu7_chunk_mlx(self.mod_gu(xn, sizes)), sizes)
        return routed + (shared + specific)

    def __call__(
        self,
        x: mx.array,
        rope: mx.array,
        sizes: list[int],
        perm: mx.array | None = None,
        inv_perm: mx.array | None = None,
        chunk_tokens: int = 8192,
    ) -> mx.array:
        s = x.reshape(x.shape[0], 4, 6144)
        h_post, h_res, inp = mhc_pre_mlx(s, self.mhc_attn_w, self.mhc_attn_b, sizes, num_modality=1)
        s = mhc_post_mlx(s, self.run_attention(inp, rope, sizes, perm, inv_perm), h_post, h_res)
        h_post, h_res, inp = mhc_pre_mlx(s, self.mhc_mlp_w, self.mhc_mlp_b, sizes, num_modality=1)
        s = mhc_post_mlx(s, self.run_mlp(inp, sizes, chunk_tokens=chunk_tokens), h_post, h_res)
        return s.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# 16 KiB-aligned binary shard writer & async F_NOCACHE preadv + MLX loader
# ---------------------------------------------------------------------------

ALIGN = 16384
MAGIC = b"MG2L0001"
_DTYPE_TO_NP = {
    "uint32": np.uint32,
    "uint8": np.uint8,
    "float32": np.float32,
    "bfloat16": np.uint16,  # stored as raw u16 bits, viewed as mx.bfloat16
}


def _read_st_header(fd: int) -> tuple[dict[str, Any], int]:
    hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
    hdr = json.loads(os.pread(fd, hdr_len, 8).decode("utf-8"))
    hdr.pop("__metadata__", None)
    return hdr, 8 + hdr_len


def _read_st_tensor_raw(fd: int, data_base: int, entry: dict[str, Any]) -> tuple[bytes, str, list[int]]:
    off0, off1 = entry["data_offsets"]
    nbytes = off1 - off0
    chunks = []
    pos = 0
    while pos < nbytes:
        sz = min(64 * 1024 * 1024, nbytes - pos)
        chunks.append(os.pread(fd, sz, data_base + off0 + pos))
        pos += sz
    raw = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    return raw, entry["dtype"], entry["shape"]


def convert_mesmertech_shard_to_mlx_bin(src_safetensors: Path, dst_bin: Path) -> dict[str, Any]:
    """Convert one mesmertech NVFP4 shard -> single 16 KiB-aligned raw MLX binary layer file (zero PyTorch dep)."""
    t0 = time.perf_counter()
    tensors_out: list[tuple[str, str, list[int], bytes]] = []
    stats: dict[str, Any] = {"src": str(src_safetensors), "dst": str(dst_bin), "nvfp4_converted": [], "raw_copied": []}

    fd_in = os.open(str(src_safetensors), os.O_RDONLY)
    try:
        fcntl.fcntl(fd_in, F_NOCACHE, 1)
        st_hdr, data_base = _read_st_header(fd_in)
        keys = sorted(st_hdr.keys())
        quant_prefixes = {k[: -len(".comfy_quant")] for k in keys if k.endswith(".comfy_quant")}

        for pref in sorted(quant_prefixes):
            cq_raw, _, _ = _read_st_tensor_raw(fd_in, data_base, st_hdr[f"{pref}.comfy_quant"])
            meta = json.loads(cq_raw.decode("utf-8"))
            if meta.get("format") != "nvfp4":
                raise ValueError(f"Unsupported format in {pref}: {meta}")
            w_raw, _, w_shape = _read_st_tensor_raw(fd_in, data_base, st_hdr[f"{pref}.weight"])
            sc_raw, _, sc_shape = _read_st_tensor_raw(fd_in, data_base, st_hdr[f"{pref}.weight_scale"])
            s2_raw, _, s2_shape = _read_st_tensor_raw(fd_in, data_base, st_hdr[f"{pref}.weight_scale_2"])

            w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(w_shape)
            sc_u8 = np.frombuffer(sc_raw, dtype=np.uint8).reshape(sc_shape)
            s2_f32 = np.frombuffer(s2_raw, dtype=np.float32).reshape(s2_shape)
            w_q, scales, s2 = mesmertech_nvfp4_to_mlx_np(w_u8, sc_u8, s2_f32)
            tensors_out.append((f"{pref}.w_q", "uint32", list(w_q.shape), w_q.tobytes()))
            tensors_out.append((f"{pref}.scales", "uint8", list(scales.shape), scales.tobytes()))
            tensors_out.append((f"{pref}.scale2", "float32", list(s2.shape), s2.tobytes()))
            stats["nvfp4_converted"].append({"prefix": pref, "w_q_shape": list(w_q.shape), "scales_shape": list(scales.shape), "s2_shape": list(s2.shape)})
            del w_raw, sc_raw, s2_raw, w_u8, sc_u8, s2_f32, w_q, scales, s2

        for k in keys:
            if any(k.startswith(pref + ".") for pref in quant_prefixes):
                continue
            raw, dt_st, shape = _read_st_tensor_raw(fd_in, data_base, st_hdr[k])
            if dt_st == "F32":
                dt_name = "float32"
            elif dt_st == "BF16":
                dt_name = "bfloat16"
            else:
                raise ValueError(f"Unexpected non-quantized dtype {dt_st} for {k}")
            tensors_out.append((k, dt_name, list(shape), raw))
            stats["raw_copied"].append({"key": k, "dtype": dt_name, "shape": list(shape)})
    finally:
        os.close(fd_in)

    # Build aligned layout: [MAGIC(8) + hdr_len(8) + json_hdr + pad_to_16K + payload]
    manifest = []
    payload_off = 0
    for name, dt_name, shape, raw in tensors_out:
        # 64-byte align each tensor inside payload so numpy .view(uint32) is always aligned
        pad = (-payload_off) & 63
        payload_off += pad
        manifest.append({"name": name, "dtype": dt_name, "shape": shape, "offset": payload_off, "nbytes": len(raw)})
        payload_off += len(raw)

    hdr_bytes = json.dumps({"tensors": manifest, "payload_bytes": payload_off}).encode("utf-8")
    hdr_total = 16 + len(hdr_bytes)
    data_start = ((hdr_total + ALIGN - 1) // ALIGN) * ALIGN

    dst_bin.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(dst_bin), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
        os.write(fd, MAGIC + struct.pack("<Q", len(hdr_bytes)) + hdr_bytes)
        os.write(fd, b"\x00" * (data_start - hdr_total))
        cur = 0
        for (_, _, _, raw), m in zip(tensors_out, manifest):
            if m["offset"] > cur:
                os.write(fd, b"\x00" * (m["offset"] - cur))
                cur = m["offset"]
            # Write in 64 MiB chunks
            mv = memoryview(raw)
            pos = 0
            while pos < len(raw):
                n = os.write(fd, mv[pos : pos + 64 * 1024 * 1024])
                pos += n
            cur += len(raw)
        os.fsync(fd)
    finally:
        os.close(fd)

    stats["data_start"] = data_start
    stats["total_gib"] = round(dst_bin.stat().st_size / (1024**3), 3)
    stats["convert_s"] = round(time.perf_counter() - t0, 2)
    return stats


def load_mlx_bin_nocache(bin_path: Path, num_threads: int = 4) -> tuple[dict[str, mx.array], dict[str, float]]:
    """Cold F_NOCACHE multi-threaded preadv + MLX array creation (designed to run in a background prefetch thread)."""
    t0 = time.perf_counter()
    fd = os.open(str(bin_path), os.O_RDONLY)
    try:
        fcntl.fcntl(fd, F_NOCACHE, 1)
        head = os.pread(fd, 16, 0)
        if head[:8] != MAGIC:
            raise ValueError(f"Bad magic in {bin_path}")
        hdr_len = struct.unpack("<Q", head[8:16])[0]
        hdr = json.loads(os.pread(fd, hdr_len, 16).decode("utf-8"))
        data_start = ((16 + hdr_len + ALIGN - 1) // ALIGN) * ALIGN
        payload_bytes = int(hdr["payload_bytes"])

        buf = np.empty(payload_bytes, dtype=np.uint8)
        stride = (payload_bytes // num_threads) & ~4095
        ranges = [(i * stride, payload_bytes if i == num_threads - 1 else (i + 1) * stride) for i in range(num_threads)]

        def _worker(seg: tuple[int, int]) -> None:
            s, e = seg
            mv = memoryview(buf)[s:e]
            pos = 0
            tot = e - s
            chunk = 32 * 1024 * 1024
            while pos < tot:
                sz = min(chunk, tot - pos)
                n = os.preadv(fd, [mv[pos : pos + sz]], data_start + s + pos)
                if n <= 0:
                    raise EOFError(f"Short read at {s + pos}/{e}")
                pos += n

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as ex:
            list(ex.map(_worker, ranges))
    finally:
        os.close(fd)
    t_read = time.perf_counter() - t0

    t1 = time.perf_counter()
    out: dict[str, mx.array] = {}
    for m in hdr["tensors"]:
        s = m["offset"]
        e = s + m["nbytes"]
        np_dt = _DTYPE_TO_NP[m["dtype"]]
        arr_np = buf[s:e].view(np_dt).reshape(m["shape"])
        arr_mx = mx.array(arr_np)
        if m["dtype"] == "bfloat16":
            arr_mx = arr_mx.view(mx.bfloat16)
        out[m["name"]] = arr_mx
    t_ingest = time.perf_counter() - t1
    del buf
    return out, {"pread_s": round(t_read, 3), "ingest_s": round(t_ingest, 3), "total_s": round(t_read + t_ingest, 3)}
