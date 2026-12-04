"""Multi-Hyper-Connection (mHC), Sinkhorn-Knopp doubly stochastic projection, and RMSNorm/AdaLN helpers."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import mlx.core as mx


def rms_norm(
    x: mx.array,
    weight: mx.array | None = None,
    eps: float = 1e-6,
) -> mx.array:
    """Apply RMSNorm using MLX native fast kernel when weight is provided."""
    if weight is not None:
        return mx.fast.rms_norm(x, weight, eps)
    xf = x.astype(mx.float32)
    inv_rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (xf * inv_rms).astype(x.dtype)


def rms_norm_zero_centered(
    x: mx.array,
    weight: mx.array,
    eps: float = 1e-6,
    *,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Checkpoint-faithful MAGI-2 RMSNorm: fp32 rms_norm(x) * (weight + 1.0)."""
    xf = x.astype(mx.float32)
    inv_rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    out = (xf * inv_rms) * (weight.astype(mx.float32) + 1.0)
    target = x.dtype if out_dtype is None else out_dtype
    return out.astype(target)


class MultiModalityRMSNorm:
    """Checkpoint-faithful MultiModalityRMSNorm with weight_bias=1.0 and fp32 compute.

    Expects tokens grouped by modality along axis 0 when ``num_modality > 1``
    with counts ``modality_counts = (n_vid, n_aud, n_txt)``.
    """

    def __init__(
        self,
        weight: mx.array,
        *,
        dim: int,
        num_modality: int = 1,
        eps: float = 1e-6,
        out_dtype: mx.Dtype | None = None,
    ) -> None:
        expected = dim * num_modality
        if weight.shape != (expected,):
            raise ValueError(f"Expected MultiModalityRMSNorm weight shape ({expected},), got {weight.shape}")
        self.weight = weight
        self.dim = dim
        self.num_modality = num_modality
        self.eps = eps
        self.out_dtype = out_dtype
        self._chunks: tuple[mx.array, ...] | None = (
            tuple(mx.split(weight.astype(mx.float32) + 1.0, num_modality, axis=0))
            if num_modality > 1
            else None
        )
        self._w_plus_1: mx.array | None = (
            weight.astype(mx.float32) + 1.0 if num_modality == 1 else None
        )

    def refresh_weights(self, weight: mx.array) -> None:
        """Update stored norm weight and cached (weight + 1.0) slices."""
        expected = self.dim * self.num_modality
        if weight.shape != (expected,):
            raise ValueError(f"Expected weight shape ({expected},), got {weight.shape}")
        self.weight = weight
        if self.num_modality > 1:
            self._chunks = tuple(mx.split(weight.astype(mx.float32) + 1.0, self.num_modality, axis=0))
            self._w_plus_1 = None
        else:
            self._chunks = None
            self._w_plus_1 = weight.astype(mx.float32) + 1.0

    def __call__(
        self,
        x: mx.array,
        modality_counts: Sequence[int] | None = None,
    ) -> mx.array:
        xf = x.astype(mx.float32)
        inv_rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        normed = xf * inv_rms
        target_dtype = x.dtype if self.out_dtype is None else self.out_dtype

        if self.num_modality == 1:
            assert self._w_plus_1 is not None
            return (normed * self._w_plus_1).astype(target_dtype)

        if modality_counts is None:
            raise ValueError("modality_counts is required when num_modality > 1")
        if len(modality_counts) != self.num_modality:
            raise ValueError(
                f"Expected {self.num_modality} modality counts, got {len(modality_counts)}"
            )
        assert self._chunks is not None
        parts: list[mx.array] = []
        offset = 0
        for count, w_chunk in zip(modality_counts, self._chunks):
            c = int(count)
            if c > 0:
                sl = normed[offset : offset + c]
                # Broadcast [dim] across trailing axes (supports both [S, dim] and [S, H, dim])
                parts.append(sl * w_chunk)
                offset += c
        if offset != x.shape[0]:
            raise ValueError(
                f"Sum of modality_counts ({offset}) != token count ({x.shape[0]})"
            )
        out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        return out.astype(target_dtype)


def ada_ln(
    x: mx.array,
    scale: mx.array,
    shift: mx.array,
    weight: mx.array | None = None,
    eps: float = 1e-6,
) -> mx.array:
    """Adaptive Layer/RMS Normalization: rms_norm(x) * (1 + scale) + shift."""
    normed = rms_norm(x, weight=weight, eps=eps).astype(mx.float32)
    out = normed * (1.0 + scale.astype(mx.float32)) + shift.astype(mx.float32)
    return out.astype(x.dtype)


def ada_ln_gate(residual: mx.array, y: mx.array, gate: mx.array) -> mx.array:
    """Adaptive gated residual update: residual + gate * y."""
    return residual + gate.astype(y.dtype) * y


def sinkhorn_knopp(
    logits: mx.array,
    num_iters: int = 20,
    eps: float = 1e-12,
    *,
    col_first: bool = False,
) -> mx.array:
    """Project square matrices [..., n, n] onto the Birkhoff polytope (doubly stochastic).

    Computes exp(logits - max) in float32 and alternates row/column normalization.
    """
    z = logits.astype(mx.float32)
    z = z - mx.max(z, axis=(-2, -1), keepdims=True)
    p = mx.exp(z)
    for _ in range(num_iters):
        if col_first:
            p = p / (mx.sum(p, axis=-2, keepdims=True) + eps)
            p = p / (mx.sum(p, axis=-1, keepdims=True) + eps)
        else:
            p = p / (mx.sum(p, axis=-1, keepdims=True) + eps)
            p = p / (mx.sum(p, axis=-2, keepdims=True) + eps)
    return p.astype(logits.dtype)


class MHCHandler:
    """Multi-Hyper-Connection (n=4 residual streams) pre/post mixer with Sinkhorn-Knopp."""

    def __init__(
        self,
        phi: mx.array,
        *,
        n_mhc: int = 4,
        dim: int = 3072,
        sinkhorn_iters: int = 20,
        post_scale: float = 2.0,
        norm_w: mx.array | None = None,
        rms_norm_eps: float = 1e-6,
        alpha_pre: mx.array | float = 1.0,
        alpha_post: mx.array | float = 1.0,
        alpha_res: mx.array | float = 1.0,
        b_pre: mx.array | float = 0.0,
        b_post: mx.array | float = 0.0,
        b_res: mx.array | float = 0.0,
    ) -> None:
        expected_in = n_mhc * dim
        expected_out = 2 * n_mhc + n_mhc * n_mhc
        if phi.shape != (expected_in, expected_out):
            raise ValueError(f"Expected phi shape {(expected_in, expected_out)}, got {phi.shape}")
        self.phi = phi
        self.n_mhc = n_mhc
        self.dim = dim
        self.sinkhorn_iters = sinkhorn_iters
        self.post_scale = post_scale
        self.norm_w = norm_w
        self.rms_norm_eps = rms_norm_eps
        self.alpha_pre = alpha_pre
        self.alpha_post = alpha_post
        self.alpha_res = alpha_res
        self.b_pre = b_pre
        self.b_post = b_post
        self.b_res = b_res

    def pre_mix(self, s_stream: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Collapse [S, n_mhc, dim] -> layer input [S, dim] and compute (h_post, h_res)."""
        S, n_mhc, dim = s_stream.shape
        if n_mhc != self.n_mhc or dim != self.dim:
            raise ValueError(f"Expected stream shape [S, {self.n_mhc}, {self.dim}], got {s_stream.shape}")

        s_flat = s_stream.reshape(S, n_mhc * dim)
        if self.norm_w is not None:
            s_flat = rms_norm(s_flat, self.norm_w, self.rms_norm_eps)

        h = mx.matmul(s_flat, self.phi)
        h_pre = mx.sigmoid(self.alpha_pre * h[:, :n_mhc] + self.b_pre)
        h_post = self.post_scale * mx.sigmoid(self.alpha_post * h[:, n_mhc : 2 * n_mhc] + self.b_post)
        res_logits = (self.alpha_res * h[:, 2 * n_mhc :] + self.b_res).reshape(S, n_mhc, n_mhc)
        h_res = sinkhorn_knopp(res_logits, num_iters=self.sinkhorn_iters)

        x_in = mx.sum(s_stream * h_pre[:, :, None], axis=1)
        return x_in, h_post, h_res

    def post_mix(
        self,
        s_stream: mx.array,
        y_out: mx.array,
        h_post: mx.array,
        h_res: mx.array,
    ) -> mx.array:
        """Mix doubly stochastic residual streams with broadcast layer output."""
        res_mixed = mx.matmul(h_res, s_stream)
        return res_mixed + h_post[:, :, None] * y_out[:, None, :]

    def apply(self, s_stream: mx.array, sublayer_fn: Callable[[mx.array], mx.array]) -> mx.array:
        """Execute full pre-mix -> sublayer(x_in) -> post-mix residual update."""
        x_in, h_post, h_res = self.pre_mix(s_stream)
        y_out = sublayer_fn(x_in)
        return self.post_mix(s_stream, y_out, h_post, h_res)


def make_synthetic_mhc_handler(
    *,
    n_mhc: int = 4,
    dim: int = 3072,
    sinkhorn_iters: int = 20,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 0,
) -> MHCHandler:
    """Create a synthetic MHCHandler for testing."""
    mx.random.seed(seed)
    phi = mx.random.normal((n_mhc * dim, 2 * n_mhc + n_mhc * n_mhc), dtype=dtype) * 0.02
    mx.eval(phi)
    return MHCHandler(phi, n_mhc=n_mhc, dim=dim, sinkhorn_iters=sinkhorn_iters)


class Magi2MHCHandler:
    """Checkpoint-faithful mHC branch handler matching MAGI-2 Preview (1/sqrt(n*C) scaling)."""

    def __init__(
        self,
        phi: mx.array,
        alpha_pre: mx.array,
        alpha_post: mx.array,
        alpha_res: mx.array,
        bias_pre: mx.array,
        bias_post: mx.array,
        bias_res: mx.array,
        *,
        n_mhc: int = 4,
        dim: int = 3072,
        sinkhorn_iters: int = 20,
        sk_eps: float = 1e-12,
    ) -> None:
        expected_in = n_mhc * dim
        expected_out = 2 * n_mhc + n_mhc * n_mhc
        if phi.shape != (expected_in, expected_out):
            raise ValueError(f"Expected phi shape {(expected_in, expected_out)}, got {phi.shape}")
        self.n_mhc = n_mhc
        self.dim = dim
        self.sinkhorn_iters = sinkhorn_iters
        self.sk_eps = sk_eps
        self.matmul_scale = 1.0 / math.sqrt(float(n_mhc * dim))
        self.phi = phi.astype(mx.float32)
        self.alpha_pre = alpha_pre.astype(mx.float32)
        self.alpha_post = alpha_post.astype(mx.float32)
        self.alpha_res = alpha_res.astype(mx.float32)
        self.bias_pre = bias_pre.astype(mx.float32)
        self.bias_post = bias_post.astype(mx.float32)
        self.bias_res = bias_res.astype(mx.float32)

    def pre_mix(
        self,
        s_stream: mx.array,
        mhc_norm: MultiModalityRMSNorm,
        modality_counts: Sequence[int] | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Compute collapsed branch input and raw (h_post_, h_res_) projections."""
        S, n_mhc, dim = s_stream.shape
        if n_mhc != self.n_mhc or dim != self.dim:
            raise ValueError(f"Expected stream shape [S, {self.n_mhc}, {self.dim}], got {s_stream.shape}")
        normed = mhc_norm(s_stream.reshape(S, n_mhc * dim), modality_counts=modality_counts).astype(mx.float32)
        h_fused = mx.matmul(normed, self.phi)
        h_pre_, h_post_, h_res_ = mx.split(h_fused, [n_mhc, 2 * n_mhc], axis=-1)
        h_res_ = h_res_.reshape(S, n_mhc, n_mhc)

        h_pre = mx.sigmoid(self.alpha_pre * self.matmul_scale * h_pre_ + self.bias_pre[None, :]).astype(s_stream.dtype)
        x_in = mx.sum(s_stream * h_pre[:, :, None], axis=1)
        return x_in, h_post_, h_res_

    def post_mix(
        self,
        s_stream: mx.array,
        y_out: mx.array,
        h_post_: mx.array,
        h_res_: mx.array,
    ) -> mx.array:
        """Compute affine h_post / Sinkhorn h_res and update [S, n_mhc, dim] residual stream."""
        h_post = (
            2.0 * mx.sigmoid(self.alpha_post * self.matmul_scale * h_post_ + self.bias_post[None, :])
        ).astype(s_stream.dtype)
        res_logits = self.alpha_res * self.matmul_scale * h_res_ + self.bias_res[None, :, :]
        h_res = sinkhorn_knopp(
            res_logits,
            num_iters=self.sinkhorn_iters,
            eps=self.sk_eps,
            col_first=True,
        ).astype(s_stream.dtype)
        return mx.matmul(h_res, s_stream) + h_post[:, :, None] * y_out[:, None, :]
