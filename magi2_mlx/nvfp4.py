"""Bit-exact Colnb83 NVFP4 <-> MLX conversion and M5 NAX Multi-Head Latent MoE MLP."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx
import numpy as np

NVFP4_GROUP_SIZE = 16
_F4_MAX = 6.0
_F8_MAX = 448.0
_NVFP4_GSCALE_MULT = _F8_MAX * _F4_MAX


def _e4m3_table_np() -> np.ndarray:
    code = np.arange(127, dtype=np.int32)
    e = code >> 3
    m = (code & 7).astype(np.float32)
    vals = np.where(
        e == 0,
        (m / 8.0) * (2.0**-6),
        (1.0 + m / 8.0) * np.exp2(e.astype(np.float32) - 7.0),
    )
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
    """Nearest finite unsigned E4M3fn code (0..126) for non-negative float32 array."""
    x_clip = np.clip(x.astype(np.float32), 0.0, _F8_MAX)
    lut = _E4M3_LUT[:127]
    idx = np.searchsorted(lut, x_clip, side="left")
    idx_lo = np.clip(idx - 1, 0, 126)
    idx_hi = np.clip(idx, 0, 126)
    d_lo = np.abs(x_clip - lut[idx_lo])
    d_hi = np.abs(lut[idx_hi] - x_clip)
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_hi & 1) == 0))
    return np.where(choose_hi, idx_hi, idx_lo).astype(np.uint8)


def swizzle_block_scales_np(s: np.ndarray) -> np.ndarray:
    """Pack plain [..., R, C] E4M3 scales into cuBLAS-tiled [..., R', C'] layout."""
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
    """Untile cuBLAS-swizzled [..., R', C'] E4M3 scales back to plain [..., R, C] uint8."""
    *lead, pr, pc = b.shape
    expected = (((R + 127) // 128) * 128, ((C + 3) // 4) * 4)
    if (pr, pc) != expected:
        raise ValueError(f"Unexpected swizzled scale shape {b.shape} for (R={R}, C={C}), expected {expected}")
    t = b.reshape(-1, pr // 128, pc // 4, 32, 4, 4)
    return np.ascontiguousarray(t.transpose(0, 1, 4, 3, 2, 5).reshape(*lead, pr, pc)[..., :R, :C])


def nvfp4_quantize_colinb83_np(w_ekn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [E, K, N] float32/bf16 into Colnb83 NVFP4 file layout.

    Returns (weight_u8 [E, N, K//2], weight_scale_swizzled_u8 [E, N', (K//16)'], scale2_f32 [E]).
    """
    E, K, N = w_ekn.shape
    if K % NVFP4_GROUP_SIZE != 0 or N % 2 != 0:
        raise ValueError(f"Incompatible NVFP4 shape [E={E}, K={K}, N={N}]")
    x = np.transpose(w_ekn.astype(np.float32), (0, 2, 1))  # [E, N, K]
    xb = x.reshape(E, N, K // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)
    amax = np.max(np.abs(xb), axis=(1, 2, 3))
    scale2 = np.maximum(amax / (_F8_MAX * _F4_MAX), 1e-30).astype(np.float32)
    rel = (np.max(np.abs(xb), axis=-1) / _F4_MAX) / scale2[:, None, None]
    bcode = _float32_to_e4m3fn_u8_np(rel)
    total = scale2[:, None, None] * _E4M3_LUT[bcode]
    safe_total = np.where(total == 0.0, 1.0, total)[..., None]
    scaled = np.where(total[..., None] == 0.0, 0.0, xb / safe_total)
    codes = _e2m1_encode_np(scaled).reshape(E, N, K)
    packed = ((codes[..., 0::2] << 4) | codes[..., 1::2]).astype(np.uint8)
    return np.ascontiguousarray(packed), swizzle_block_scales_np(bcode), scale2


def dequant_colinb83_ref_np(
    weight_u8: np.ndarray,
    weight_scale_swizzled_u8: np.ndarray,
    scale2_f32: np.ndarray,
) -> np.ndarray:
    """Exact NumPy reference dequantization of Colnb83 file tensors -> [E, N, K] float32."""
    E, N, half_k = weight_u8.shape
    K = half_k * 2
    codes = np.stack((weight_u8 >> 4, weight_u8 & 0x0F), axis=-1).reshape(E, N, K)
    bcode = unswizzle_block_scales_np(weight_scale_swizzled_u8, N, K // NVFP4_GROUP_SIZE)
    vals = _E2M1_LUT[codes]
    total = _E4M3_LUT[bcode] * scale2_f32[:, None, None]
    return (vals.reshape(E, N, K // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE) * total[..., None]).reshape(E, N, K)


def colinb83_file_to_mlx_nvfp4(
    weight_u8: np.ndarray,
    weight_scale_swizzled_u8: np.ndarray,
    weight_scale_2_f32: np.ndarray,
) -> tuple[mx.array, mx.array, mx.array]:
    """Lossless bit-exact conversion from Colnb83 NVFP4 file tensors to MLX native nvfp4.

    1. Byte-level nibble swap so element 2i moves from high nibble to low nibble.
    2. Reinterpret contiguous uint8 [E, N, K//2] as uint32 [E, N, K//8].
    3. Unswizzle cuBLAS-tiled E4M3 scales [E, N', (K//16)'] -> plain uint8 [E, N, K//16].
    """
    E, N, half_k = weight_u8.shape
    K = half_k * 2
    if K % 8 != 0 or K % NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"K={K} must be divisible by 16")
    if weight_scale_swizzled_u8.dtype != np.uint8:
        weight_scale_swizzled_u8 = weight_scale_swizzled_u8.view(np.uint8)
    swapped = np.ascontiguousarray((((weight_u8 & 0x0F) << 4) | (weight_u8 >> 4)).astype(np.uint8))
    w_q = mx.array(swapped.view(np.uint32))
    scales = mx.array(unswizzle_block_scales_np(weight_scale_swizzled_u8, N, K // NVFP4_GROUP_SIZE))
    scale2 = mx.array(weight_scale_2_f32.astype(np.float32).reshape(E))
    return w_q, scales, scale2


def dequantize_nvfp4_mlx(
    w_q: mx.array,
    scales: mx.array,
    scale2: mx.array,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Dequantize MLX native NVFP4 expert weights and apply per-expert scale2 -> [E, N, K]."""
    deq = mx.dequantize(
        w_q,
        scales,
        biases=None,
        group_size=NVFP4_GROUP_SIZE,
        bits=4,
        mode="nvfp4",
        dtype=mx.float32,
    )
    return (deq * scale2[:, None, None]).astype(dtype)


@mx.compile
def swiglu7_split(gate: mx.array, up: mx.array) -> mx.array:
    """Compiled SwiGLU-7 activation: clamp(gate, max=7) * sigmoid(1.702*g) * (clip(up, -7, 7) + 1)."""
    g = mx.minimum(gate.astype(mx.float32), 7.0)
    u = mx.clip(up.astype(mx.float32), -7.0, 7.0)
    return (g * mx.sigmoid(1.702 * g) * (u + 1.0)).astype(gate.dtype)


@mx.compile
def swiglu7_interleaved(x: mx.array) -> mx.array:
    """Compiled SwiGLU-7 on interleaved [..., 2*D] projections."""
    xr = x.reshape(x.shape[0], -1, 2)
    g = mx.minimum(xr[..., 0].astype(mx.float32), 7.0)
    u = mx.clip(xr[..., 1].astype(mx.float32), -7.0, 7.0)
    return (g * mx.sigmoid(1.702 * g) * (u + 1.0)).astype(x.dtype)


@mx.compile
def swiglu7_scaled(
    gu_gate: mx.array,
    gu_up: mx.array,
    wg_s2_tok: mx.array,
    wu_s2_tok: mx.array,
) -> mx.array:
    """Compiled SwiGLU-7 fusing per-expert scale2 multiplication before activation."""
    g = mx.minimum(gu_gate.astype(mx.float32) * wg_s2_tok.astype(mx.float32), 7.0)
    u = mx.clip(gu_up.astype(mx.float32) * wu_s2_tok.astype(mx.float32), -7.0, 7.0)
    return (g * mx.sigmoid(1.702 * g) * (u + 1.0)).astype(gu_gate.dtype)


@mx.compile
def _moe_combine6(
    y0: mx.array,
    y1: mx.array,
    y2: mx.array,
    y3: mx.array,
    y4: mx.array,
    y5: mx.array,
    p0: mx.array,
    p1: mx.array,
    p2: mx.array,
    p3: mx.array,
    p4: mx.array,
    p5: mx.array,
) -> mx.array:
    """Compiled top_k=6 expert output weighted sum in float32."""
    p0_ = p0[:, None] if p0.ndim == 1 else p0
    p1_ = p1[:, None] if p1.ndim == 1 else p1
    p2_ = p2[:, None] if p2.ndim == 1 else p2
    p3_ = p3[:, None] if p3.ndim == 1 else p3
    p4_ = p4[:, None] if p4.ndim == 1 else p4
    p5_ = p5[:, None] if p5.ndim == 1 else p5
    acc = (
        y0.astype(mx.float32) * p0_.astype(mx.float32)
        + y1.astype(mx.float32) * p1_.astype(mx.float32)
        + y2.astype(mx.float32) * p2_.astype(mx.float32)
        + y3.astype(mx.float32) * p3_.astype(mx.float32)
        + y4.astype(mx.float32) * p4_.astype(mx.float32)
        + y5.astype(mx.float32) * p5_.astype(mx.float32)
    )
    return acc if y0.dtype == mx.float32 else acc.astype(y0.dtype)


@dataclass
class NVFP4ExpertWeights:
    """Pre-packed NVFP4 expert weights for M5 NAX gather_qmm."""

    wgu_q: mx.array
    wgu_s: mx.array
    wg_s2: mx.array
    wu_s2: mx.array
    wd_q: mx.array
    wd_s: mx.array
    wd_s2: mx.array
    num_total_experts: int
    d_head: int
    d_expert: int
    wd_gscale: mx.array | None = None
    _wd_s2_src: mx.array | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.wd_gscale is None:
            self.wd_gscale = self.wd_s2.astype(mx.float32) * _NVFP4_GSCALE_MULT
        self._wd_s2_src = self.wd_s2

    def get_wd_gscale(self) -> mx.array:
        """Return float32 global_scale for W_down, recomputing if wd_s2 was reassigned."""
        if self.wd_gscale is None or self.wd_s2 is not self._wd_s2_src:
            self.wd_gscale = self.wd_s2.astype(mx.float32) * _NVFP4_GSCALE_MULT
            self._wd_s2_src = self.wd_s2
        return self.wd_gscale

    @classmethod
    def from_colinb83_packs(
        cls,
        wg_pack: tuple[np.ndarray, np.ndarray, np.ndarray],
        wu_pack: tuple[np.ndarray, np.ndarray, np.ndarray],
        wd_pack: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> "NVFP4ExpertWeights":
        wg_q, wg_s, wg_s2 = colinb83_file_to_mlx_nvfp4(*wg_pack)
        wu_q, wu_s, wu_s2 = colinb83_file_to_mlx_nvfp4(*wu_pack)
        wd_q, wd_s, wd_s2 = colinb83_file_to_mlx_nvfp4(*wd_pack)
        wgu_q = mx.concatenate([wg_q, wu_q], axis=1)
        wgu_s = mx.concatenate([wg_s, wu_s], axis=1)
        wd_gscale = wd_s2 * _NVFP4_GSCALE_MULT
        num_total_experts = wg_q.shape[0]
        d_expert = wg_q.shape[1]
        d_head = wd_q.shape[1]
        return cls(
            wgu_q=wgu_q,
            wgu_s=wgu_s,
            wg_s2=wg_s2,
            wu_s2=wu_s2,
            wd_q=wd_q,
            wd_s=wd_s,
            wd_s2=wd_s2,
            num_total_experts=num_total_experts,
            d_head=d_head,
            d_expert=d_expert,
            wd_gscale=wd_gscale,
        )

    @classmethod
    def random_synthetic(
        cls,
        *,
        num_total_experts: int,
        d_head: int,
        d_expert: int,
        seed: int = 0,
    ) -> "NVFP4ExpertWeights":
        """Create synthetic NVFP4 expert weights directly via mx.quantize (low peak RAM)."""
        mx.random.seed(seed)
        # Quantize chunkwise or directly in bf16; E*d_expert*d_head stays compact when E<=768.
        wgu_bf16 = mx.random.normal((num_total_experts, 2 * d_expert, d_head), dtype=mx.bfloat16) * 0.02
        wgu_q, wgu_s = mx.quantize(wgu_bf16, group_size=NVFP4_GROUP_SIZE, bits=4, mode="nvfp4")
        mx.eval(wgu_q, wgu_s)
        del wgu_bf16

        wd_bf16 = mx.random.normal((num_total_experts, d_head, d_expert), dtype=mx.bfloat16) * 0.02
        wd_q, wd_s = mx.quantize(wd_bf16, group_size=NVFP4_GROUP_SIZE, bits=4, mode="nvfp4")
        mx.eval(wd_q, wd_s)
        del wd_bf16

        ones = mx.ones((num_total_experts,), dtype=mx.float32)
        wd_gscale = ones * _NVFP4_GSCALE_MULT
        mx.eval(ones, wd_gscale)
        return cls(
            wgu_q=wgu_q,
            wgu_s=wgu_s,
            wg_s2=ones,
            wu_s2=ones,
            wd_q=wd_q,
            wd_s=wd_s,
            wd_s2=ones,
            num_total_experts=num_total_experts,
            d_head=d_head,
            d_expert=d_expert,
            wd_gscale=wd_gscale,
        )

    @classmethod
    def empty_placeholder(
        cls,
        *,
        num_total_experts: int,
        d_head: int,
        d_expert: int,
    ) -> "NVFP4ExpertWeights":
        """Create 0-GiB lazy placeholder NVFP4 expert weights to be overwritten by ShardedNVFP4Loader."""
        tiny_u32 = mx.zeros((1,), dtype=mx.uint32)
        tiny_f32 = mx.zeros((1,), dtype=mx.float32)
        return cls(
            wgu_q=tiny_u32,
            wgu_s=tiny_u32,
            wg_s2=tiny_f32,
            wu_s2=tiny_f32,
            wd_q=tiny_u32,
            wd_s=tiny_u32,
            wd_s2=tiny_f32,
            num_total_experts=num_total_experts,
            d_head=d_head,
            d_expert=d_expert,
            wd_gscale=tiny_f32,
        )


class NVFP4MoEMLP:
    """Multi-Head Latent MoE MLP on M5 NAX `mx.gather_qmm(..., mode='nvfp4')`.

    Supports:
      - `forward_routed(...)` on a single head slice (for Golden-Ref Layer 2 slice verification)
      - Full Multi-Head Latent MoE forward with router, `w_split`, `w_merge`, and optional shared MLP.
    """

    def __init__(
        self,
        experts: NVFP4ExpertWeights,
        *,
        num_heads: int = 12,
        experts_per_head: int | None = None,
        top_k: int = 6,
        routing_scale: float = 4.9,
        chunk_tokens: int = 8192,
        gate_w: mx.array | None = None,
        expert_bias: mx.array | None = None,
        w_split: mx.array | None = None,
        w_merge: mx.array | None = None,
        shared_weights: dict[str, mx.array] | None = None,
        eval_per_chunk: bool = False,
    ) -> None:
        self.experts = experts
        self.num_heads = num_heads
        self.experts_per_head = (
            experts_per_head if experts_per_head is not None else experts.num_total_experts // num_heads
        )
        if self.num_heads * self.experts_per_head != experts.num_total_experts:
            raise ValueError(
                f"num_heads ({num_heads}) * experts_per_head ({self.experts_per_head}) "
                f"!= num_total_experts ({experts.num_total_experts})"
            )
        self.top_k = top_k
        self.routing_scale = routing_scale
        self.chunk_tokens = chunk_tokens
        self.gate_w = gate_w
        self.expert_bias = expert_bias
        self.w_split = w_split
        self.w_merge = w_merge
        self.shared_weights = shared_weights
        self.eval_per_chunk = eval_per_chunk

    def _run_head_chunk(
        self,
        x_chunk: mx.array,
        e_idx_chunk: mx.array,
        probs_chunk: mx.array,
        head_idx: int,
    ) -> mx.array:
        slen, d_head = x_chunk.shape
        if slen == 0:
            return mx.zeros((0, d_head), dtype=x_chunk.dtype)
        top_k = e_idx_chunk.shape[1]
        d_exp = self.experts.d_expert
        base = head_idx * self.experts_per_head
        end = base + self.experts_per_head

        e_flat = e_idx_chunk.reshape(-1).astype(mx.uint32)
        order = mx.argsort(e_flat)
        inv = mx.zeros_like(order)
        inv[order] = mx.arange(order.size, dtype=order.dtype)
        e_sorted = e_flat[order]
        tok_ids = order // top_k
        x_g = x_chunk[tok_ids][:, None, :]

        wgu_q = self.experts.wgu_q[base:end]
        wgu_s = self.experts.wgu_s[base:end]
        wg_s2 = self.experts.wg_s2[base:end]
        wu_s2 = self.experts.wu_s2[base:end]
        wd_q = self.experts.wd_q[base:end]
        wd_s = self.experts.wd_s[base:end]
        wd_gscale = self.experts.get_wd_gscale()[base:end]

        gu = mx.gather_qmm(
            x_g,
            wgu_q,
            wgu_s,
            biases=None,
            lhs_indices=None,
            rhs_indices=e_sorted,
            transpose=True,
            group_size=NVFP4_GROUP_SIZE,
            bits=4,
            mode="nvfp4",
            sorted_indices=True,
        )[:, 0, :]

        act = swiglu7_scaled(
            gu[:, :d_exp],
            gu[:, d_exp:],
            wg_s2[e_sorted][:, None],
            wu_s2[e_sorted][:, None],
        )

        down = mx.gather_qmm(
            act[:, None, :],
            wd_q,
            wd_s,
            biases=None,
            lhs_indices=None,
            rhs_indices=e_sorted,
            transpose=True,
            group_size=NVFP4_GROUP_SIZE,
            bits=4,
            mode="nvfp4",
            global_scale=wd_gscale,
            sorted_indices=True,
        )[:, 0, :]

        y_unperm = down[inv].reshape(slen, top_k, d_head)
        if top_k == 6:
            p = probs_chunk.astype(mx.float32)
            out_chunk = _moe_combine6(
                y_unperm[:, 0, :],
                y_unperm[:, 1, :],
                y_unperm[:, 2, :],
                y_unperm[:, 3, :],
                y_unperm[:, 4, :],
                y_unperm[:, 5, :],
                p[:, 0:1],
                p[:, 1:2],
                p[:, 2:3],
                p[:, 3:4],
                p[:, 4:5],
                p[:, 5:6],
            )
        else:
            p = probs_chunk.astype(mx.float32)[:, :, None]
            out_chunk = mx.sum(y_unperm.astype(mx.float32) * p, axis=1).astype(x_chunk.dtype)
        if self.eval_per_chunk:
            mx.eval(out_chunk)
        return out_chunk

    def forward_head(
        self,
        x_head: mx.array,
        e_idx: mx.array,
        probs: mx.array,
        head_idx: int = 0,
    ) -> mx.array:
        """Run chunked NVFP4 MoE for a single latent head: x_head [S, d_head]."""
        S = x_head.shape[0]
        if S <= self.chunk_tokens:
            return self._run_head_chunk(x_head, e_idx, probs, head_idx)
        parts: list[mx.array] = []
        for start in range(0, S, self.chunk_tokens):
            end_s = min(start + self.chunk_tokens, S)
            parts.append(
                self._run_head_chunk(
                    x_head[start:end_s],
                    e_idx[start:end_s],
                    probs[start:end_s],
                    head_idx,
                )
            )
        return mx.concatenate(parts, axis=0)

    def forward_all_heads(
        self,
        x_heads: mx.array,
        part_idx: mx.array,
        probs: mx.array,
    ) -> mx.array:
        """Run NVFP4 MoE across all latent heads from [S, num_heads, d_head] -> [S, num_heads * d_head]."""
        xt = mx.contiguous(x_heads.transpose(1, 0, 2))
        head_outs = [
            self.forward_head(xt[h], part_idx[h], probs[h], head_idx=h)
            for h in range(self.num_heads)
        ]
        return mx.concatenate(head_outs, axis=1)

    def route(self, x_heads: mx.array) -> tuple[mx.array, mx.array]:
        """Multi-head sigmoid top-k router with optional aux-free expert_bias.

        Args:
            x_heads: [S, num_heads, d_head]
        Returns:
            (part_idx [num_heads, S, top_k], probs [num_heads, S, top_k])
        """
        if self.gate_w is None:
            raise ValueError("Router gate_w is not initialized on NVFP4MoEMLP")
        logits = mx.einsum("shd,hed->hse", x_heads.astype(mx.float32), self.gate_w)
        scores = mx.sigmoid(logits)
        topk_scores = scores
        if self.expert_bias is not None:
            bias = self.expert_bias.astype(mx.float32).reshape(
                self.num_heads, 1, self.experts_per_head
            )
            topk_scores = scores + bias
        part_idx = mx.argpartition(-topk_scores, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        top_scores = mx.take_along_axis(scores, part_idx, axis=-1)
        probs = top_scores / mx.maximum(mx.sum(top_scores, axis=-1, keepdims=True), 1e-12) * self.routing_scale
        return part_idx, probs

    def __call__(self, x: mx.array) -> mx.array:
        """Full Multi-Head Latent MoE forward on [S, dim] (plus optional shared/modality MLPs)."""
        S, dim = x.shape
        d_head = self.experts.d_head
        if self.w_split is not None:
            moe_in = mx.matmul(x, self.w_split.T)
        else:
            moe_in = x
        x_heads = moe_in.reshape(S, self.num_heads, d_head)
        part_idx, probs = self.route(x_heads)

        moe_cat = self.forward_all_heads(x_heads, part_idx, probs)
        out = mx.matmul(moe_cat, self.w_merge.T) if self.w_merge is not None else moe_cat

        if self.shared_weights is not None:
            sh = self.shared_weights
            if "w_s_fc1" in sh and "w_s_fc2" in sh:
                s1 = swiglu7_interleaved(mx.matmul(x, sh["w_s_fc1"].T))
                out = out + mx.matmul(s1, sh["w_s_fc2"].T)
            if "w_ms_fc1" in sh and "w_ms_fc2" in sh:
                s2 = swiglu7_interleaved(mx.matmul(x, sh["w_ms_fc1"].T))
                out = out + mx.matmul(s2, sh["w_ms_fc2"].T)
        return out


def make_synthetic_moe_layer(
    *,
    dim: int = 3072,
    num_heads: int = 12,
    experts_per_head: int = 64,
    d_head: int = 256,
    d_expert: int = 1280,
    top_k: int = 6,
    shared_dim: int = 1280,
    chunk_tokens: int = 8192,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 0,
) -> NVFP4MoEMLP:
    """Allocate a synthetic NVFP4 Multi-Head Latent MoE layer for smoke tests."""
    experts = NVFP4ExpertWeights.random_synthetic(
        num_total_experts=num_heads * experts_per_head,
        d_head=d_head,
        d_expert=d_expert,
        seed=seed,
    )
    mx.random.seed(seed + 1)
    gate_w = mx.random.normal((num_heads, experts_per_head, d_head), dtype=mx.float32) * 0.02
    w_split = mx.random.normal((dim, dim), dtype=dtype) * 0.02
    w_merge = mx.random.normal((dim, dim), dtype=dtype) * 0.02
    shared = {
        "w_s_fc1": mx.random.normal((2 * shared_dim, dim), dtype=dtype) * 0.02,
        "w_s_fc2": mx.random.normal((dim, shared_dim), dtype=dtype) * 0.02,
        "w_ms_fc1": mx.random.normal((2 * shared_dim, dim), dtype=dtype) * 0.02,
        "w_ms_fc2": mx.random.normal((dim, shared_dim), dtype=dtype) * 0.02,
    }
    mx.eval(gate_w, w_split, w_merge, *shared.values())
    return NVFP4MoEMLP(
        experts,
        num_heads=num_heads,
        experts_per_head=experts_per_head,
        top_k=top_k,
        chunk_tokens=chunk_tokens,
        gate_w=gate_w,
        w_split=w_split,
        w_merge=w_merge,
        shared_weights=shared,
    )
