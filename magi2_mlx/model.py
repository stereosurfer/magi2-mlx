"""Checkpoint-faithful 40-layer MAGI-2 Preview architecture for MLX 0.32.5 on Apple Silicon."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from . import attention as _attn_mod
from .attention import (
    BlockSparseKVSelector,
    BlockSparseProfile,
    apply_3d_rope,
    split_packed_rope,
)
from .config import Magi2Config, TokenLayout
from .mhc import Magi2MHCHandler, MultiModalityRMSNorm
from .nvfp4 import NVFP4ExpertWeights, NVFP4MoEMLP, swiglu7_interleaved


class Modality(IntEnum):
    """Token modality IDs matching upstream MAGI-2 Preview."""

    VIDEO = 0
    AUDIO = 1
    TEXT = 2


class ModalityDispatcher:
    """Permute tokens into contiguous (VIDEO, AUDIO, TEXT) order and back.

    Uses a zero-copy identity fast path when tokens are already ordered as
    ``[video, audio, text]`` (the standard T2VA/I2VA layout).
    """

    def __init__(
        self,
        counts: tuple[int, int, int] | None = None,
        modality_mapping: np.ndarray | mx.array | None = None,
    ) -> None:
        if modality_mapping is not None:
            mm = np.asarray(modality_mapping, dtype=np.int32).reshape(-1)
            counts_tup = (
                int(np.sum(mm == Modality.VIDEO)),
                int(np.sum(mm == Modality.AUDIO)),
                int(np.sum(mm == Modality.TEXT)),
            )
            if sum(counts_tup) != mm.shape[0]:
                raise ValueError("modality_mapping contains unknown modality IDs")
            is_sorted = bool(np.all(mm[:-1] <= mm[1:])) if mm.size > 1 else True
            self.counts = counts_tup
            self.is_identity = is_sorted
            if is_sorted:
                self.permute_idx: mx.array | None = None
                self.inv_permute_idx: mx.array | None = None
            else:
                perm = np.argsort(mm, kind="stable").astype(np.uint32)
                inv = np.argsort(perm, kind="stable").astype(np.uint32)
                self.permute_idx = mx.array(perm)
                self.inv_permute_idx = mx.array(inv)
        elif counts is not None:
            self.counts = (int(counts[0]), int(counts[1]), int(counts[2]))
            self.is_identity = True
            self.permute_idx = None
            self.inv_permute_idx = None
        else:
            raise ValueError("Either counts or modality_mapping must be provided")

    def permute(self, x: mx.array) -> mx.array:
        if self.is_identity or self.permute_idx is None:
            return x
        return x[self.permute_idx]

    def inv_permute(self, x: mx.array) -> mx.array:
        if self.is_identity or self.inv_permute_idx is None:
            return x
        return x[self.inv_permute_idx]


class GroupedLinear:
    """Modality-grouped linear layer matching CustomGroupedLinear ([num_modality*out, in])."""

    def __init__(
        self,
        weight: mx.array,
        *,
        in_features: int,
        out_features: int,
        num_modality: int = 1,
    ) -> None:
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.weight = weight
        self._w_chunks: tuple[mx.array, ...] | None = None
        self.refresh_weights(weight)

    def refresh_weights(self, weight: mx.array) -> None:
        expected = (self.num_modality * self.out_features, self.in_features)
        if weight.shape != expected:
            raise ValueError(f"Expected GroupedLinear weight shape {expected}, got {weight.shape}")
        self.weight = weight
        if self.num_modality > 1:
            self._w_chunks = tuple(mx.split(weight, self.num_modality, axis=0))
        else:
            self._w_chunks = None

    def __call__(
        self,
        x: mx.array,
        modality_counts: Sequence[int] | None = None,
    ) -> mx.array:
        if self.num_modality == 1:
            return mx.matmul(x, self.weight.T)

        if modality_counts is None or len(modality_counts) != self.num_modality:
            raise ValueError(
                f"Expected {self.num_modality} modality_counts for GroupedLinear, got {modality_counts}"
            )
        assert self._w_chunks is not None
        parts: list[mx.array] = []
        offset = 0
        for count, w_m in zip(modality_counts, self._w_chunks):
            c = int(count)
            if c > 0:
                parts.append(mx.matmul(x[offset : offset + c], w_m.T))
                offset += c
        if offset != x.shape[0]:
            raise ValueError(f"Sum of modality_counts ({offset}) != token count ({x.shape[0]})")
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


def sinusoidal_embedding_1d(dim: int, position: mx.array) -> mx.array:
    """Timestep sinusoidal embedding matching MAGI-2 Preview (position * 1000.0)."""
    pos = position.astype(mx.float32) * 1000.0
    half = dim // 2
    freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / float(half))
    args = pos[:, None] * freqs[None, :]
    emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
    if dim % 2:
        emb = mx.concatenate([emb, mx.zeros((emb.shape[0], 1), dtype=mx.float32)], axis=-1)
    return emb


def get_coords_3d(
    shape: tuple[int, int, int],
    ref_shape: tuple[int, int, int],
    offset_thw: tuple[int, int, int] = (0, 0, 0),
) -> mx.array:
    """Build [T*H*W, 9] coordinate metadata (t, h, w, T, H, W, ref_T, ref_H, ref_W)."""
    ori_t, ori_h, ori_w = shape
    ref_t, ref_h, ref_w = ref_shape
    ot, oh, ow = offset_thw
    t_rng = np.arange(ori_t, dtype=np.float32) + float(ot)
    h_rng = np.arange(ori_h, dtype=np.float32) + float(oh)
    w_rng = np.arange(ori_w, dtype=np.float32) + float(ow)
    tt, hh, ww = np.meshgrid(t_rng, h_rng, w_rng, indexing="ij")
    xyz = np.stack([tt, hh, ww], axis=-1).reshape(-1, 3)
    meta = np.broadcast_to(
        np.array([ori_t, ori_h, ori_w, ref_t, ref_h, ref_w], dtype=np.float32),
        (xyz.shape[0], 6),
    )
    return mx.array(np.concatenate([xyz, meta], axis=-1), dtype=mx.float32)


def build_coords_for_layout(
    layout: TokenLayout,
    num_text_tokens: int,
    *,
    spatial_rope_interpolation: str = "extra",
) -> mx.array:
    """Build full [S, 9] coords_mapping for [video, audio, text] matching Magi2DataProxy."""
    t_steps = layout.num_frames_lat
    h_steps = layout.lat_h
    w_steps = layout.lat_w
    if spatial_rope_interpolation == "inter":
        ref_h, ref_w = 32, 32
    else:
        ref_h, ref_w = h_steps, w_steps
    parts = [get_coords_3d((t_steps, h_steps, w_steps), (t_steps, ref_h, ref_w))]
    if layout.num_audio_tokens > 0:
        magic_audio_ref_t = (layout.num_audio_tokens - 1) // 8 + 1
        parts.append(get_coords_3d((layout.num_audio_tokens, 1, 1), (magic_audio_ref_t, 1, 1)))
    if num_text_tokens > 0:
        parts.append(
            get_coords_3d(
                (num_text_tokens, 1, 1),
                (1, 1, 1),
                offset_thw=(-num_text_tokens, 0, 0),
            )
        )
    return mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]


class ElementWiseFourierEmbed:
    """Checkpoint-faithful 3D ElementWiseFourierEmbed (bands [16] -> packed [S, 96] sin||cos)."""

    def __init__(self, bands: mx.array | None = None, head_dim: int = 128, temperature: float = 10000.0) -> None:
        num_bands = head_dim // 8
        if bands is None:
            exp = mx.arange(num_bands, dtype=mx.float32) / float(num_bands)
            self.bands = 1.0 / (temperature**exp)
        else:
            if bands.shape != (num_bands,):
                raise ValueError(f"Expected rope.bands shape ({num_bands},), got {bands.shape}")
            self.bands = bands.astype(mx.float32)

    def __call__(self, coords: mx.array) -> mx.array:
        c = coords.astype(mx.float32)
        coords_xyz = c[:, :3]
        sizes = c[:, 3:6]
        refs = c[:, 6:9]

        unit_mask = (refs == 1.0) & (sizes == 1.0)
        safe_denom = mx.where(unit_mask | (sizes == 1.0), 1.0, sizes - 1.0)
        scales = mx.where(unit_mask, 1.0, (refs - 1.0) / safe_denom)

        centers_hw = (sizes[:, 1:] - 1.0) / 2.0
        centers = mx.concatenate([mx.zeros((c.shape[0], 1), dtype=mx.float32), centers_hw], axis=-1)
        coords_centered = coords_xyz - centers

        proj = coords_centered[:, :, None] * scales[:, :, None] * self.bands[None, None, :]
        return mx.concatenate([mx.sin(proj), mx.cos(proj)], axis=1).reshape(c.shape[0], -1)


class PreAdapter:
    """MAGI-2 PreAdapter embedding video(48), audio(64), text(5120) -> 12288 + 3D RoPE."""

    def __init__(
        self,
        *,
        video_w: mx.array,
        video_b: mx.array,
        audio_w: mx.array,
        audio_b: mx.array,
        text_w: mx.array,
        text_b: mx.array,
        rope_bands: mx.array | None = None,
        head_dim: int = 128,
    ) -> None:
        self.video_w = video_w.astype(mx.float32)
        self.video_b = video_b.astype(mx.float32)
        self.audio_w = audio_w.astype(mx.float32)
        self.audio_b = audio_b.astype(mx.float32)
        self.text_w: mx.array | None = text_w.astype(mx.float32)
        self.text_b: mx.array | None = text_b.astype(mx.float32)
        self.rope = ElementWiseFourierEmbed(rope_bands, head_dim=head_dim)

    def release_text_embedder(self) -> None:
        """Release text projection weights after caching text rows via ``embed_text_once``."""
        self.text_w = None
        self.text_b = None

    def embed_text_once(
        self,
        text_tokens: mx.array,
        *,
        time_channel_dim: int = 64,
        chunk_size: int = 4096,
    ) -> mx.array:
        """Encode prompt tokens once into ``[N_txt, stream_dim]`` BF16 with ``t=0.0`` time embed."""
        toks = text_tokens[0] if (text_tokens.ndim == 3 and text_tokens.shape[0] == 1) else text_tokens
        if toks.ndim != 2:
            raise ValueError(
                f"Expected 2D [N_txt, text_dim] or 3D [1, N_txt, text_dim] text_tokens, got {text_tokens.shape}"
            )
        n_txt = int(toks.shape[0])
        stream_dim = int(self.video_w.shape[0])
        if n_txt == 0:
            return mx.zeros((0, stream_dim), dtype=mx.bfloat16)
        if self.text_w is None or self.text_b is None:
            raise RuntimeError("PreAdapter text_w/text_b have been released; pass precomputed_text_rows")

        step = max(1, int(chunk_size))
        parts: list[mx.array] = []
        for s0 in range(0, n_txt, step):
            s1 = min(s0 + step, n_txt)
            tc = mx.matmul(toks[s0:s1].astype(mx.float32), self.text_w.T) + self.text_b
            if time_channel_dim > 0:
                t_emb = sinusoidal_embedding_1d(
                    time_channel_dim, mx.zeros((s1 - s0,), dtype=mx.float32)
                )
                tc = mx.concatenate([t_emb, tc[:, time_channel_dim:]], axis=-1)
            tc_bf = tc.astype(mx.bfloat16)
            mx.eval(tc_bf)
            parts.append(tc_bf)
        out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        mx.eval(out)
        return out

    @staticmethod
    def _resolve_video_per_token_t(
        t_video_per_token: mx.array,
        n_vid: int,
    ) -> mx.array:
        tv = t_video_per_token.astype(mx.float32)
        if tv.ndim == 2 and tv.shape[0] == 1:
            tv = tv[0]
        elif tv.ndim == 2 and tv.shape[1] == 1:
            tv = tv[:, 0]
        if tv.ndim != 1:
            raise ValueError(f"Expected 1D t_video_per_token, got {t_video_per_token.shape}")
        n_t = int(tv.shape[0])
        if n_t == n_vid:
            return tv
        if n_t > 0 and n_vid % n_t == 0:
            return mx.repeat(tv, n_vid // n_t, axis=0)
        raise ValueError(f"t_video_per_token length {n_t} does not match or divide n_vid={n_vid}")

    def __call__(
        self,
        video_tokens: mx.array,
        audio_tokens: mx.array,
        text_tokens: mx.array,
        coords: mx.array,
    ) -> tuple[mx.array, mx.array]:
        rope = self.rope(coords)
        parts: list[mx.array] = []
        if video_tokens.shape[0] > 0:
            parts.append(mx.matmul(video_tokens.astype(mx.float32), self.video_w.T) + self.video_b)
        if audio_tokens.shape[0] > 0:
            parts.append(mx.matmul(audio_tokens.astype(mx.float32), self.audio_w.T) + self.audio_b)
        if text_tokens.shape[0] > 0:
            if self.text_w is None or self.text_b is None:
                raise RuntimeError("PreAdapter text_w/text_b have been released; use forward_chunked with precomputed_text_rows=True")
            parts.append(mx.matmul(text_tokens.astype(mx.float32), self.text_w.T) + self.text_b)
        out_x = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        return out_x, rope

    def forward_chunked(
        self,
        video_tokens: mx.array,
        audio_tokens: mx.array,
        text_tokens_or_rows: mx.array,
        coords: mx.array,
        *,
        t_video: float | None = None,
        t_video_per_token: mx.array | None = None,
        t_audio: float | None = 0.0,
        precomputed_text_rows: bool = False,
        chunk_size: int = 4096,
        time_channel_dim: int = 64,
        out_dtype: mx.Dtype = mx.bfloat16,
    ) -> tuple[mx.array, mx.array]:
        """Chunked PreAdapter projecting in float32 per chunk with optional per-token time embed."""
        rope = self.rope(coords)
        step = max(1, int(chunk_size))
        n_vid = int(video_tokens.shape[0])
        n_aud = int(audio_tokens.shape[0])
        txt_in = (
            text_tokens_or_rows[0]
            if (text_tokens_or_rows.ndim == 3 and text_tokens_or_rows.shape[0] == 1)
            else text_tokens_or_rows
        )
        n_txt = int(txt_in.shape[0])
        apply_time = (
            (t_video is not None)
            or (t_video_per_token is not None)
            or (t_audio is not None and float(t_audio) != 0.0)
        )

        parts: list[mx.array] = []
        if n_vid > 0:
            t_vid_tok = (
                self._resolve_video_per_token_t(t_video_per_token, n_vid)
                if t_video_per_token is not None
                else None
            )
            for s0 in range(0, n_vid, step):
                s1 = min(s0 + step, n_vid)
                vc = mx.matmul(video_tokens[s0:s1].astype(mx.float32), self.video_w.T) + self.video_b
                if time_channel_dim > 0 and (t_vid_tok is not None or t_video is not None):
                    t_vec = (
                        t_vid_tok[s0:s1]
                        if t_vid_tok is not None
                        else mx.full((s1 - s0,), float(t_video), dtype=mx.float32)  # type: ignore[arg-type]
                    )
                    t_emb = sinusoidal_embedding_1d(time_channel_dim, t_vec)
                    vc = mx.concatenate([t_emb, vc[:, time_channel_dim:]], axis=-1)
                vc_out = vc.astype(out_dtype)
                mx.eval(vc_out)
                parts.append(vc_out)

        if n_aud > 0:
            for s0 in range(0, n_aud, step):
                s1 = min(s0 + step, n_aud)
                ac = mx.matmul(audio_tokens[s0:s1].astype(mx.float32), self.audio_w.T) + self.audio_b
                if apply_time and t_audio is not None and time_channel_dim > 0:
                    t_emb = sinusoidal_embedding_1d(
                        time_channel_dim, mx.full((s1 - s0,), float(t_audio), dtype=mx.float32)
                    )
                    ac = mx.concatenate([t_emb, ac[:, time_channel_dim:]], axis=-1)
                ac_out = ac.astype(out_dtype)
                mx.eval(ac_out)
                parts.append(ac_out)

        if n_txt > 0:
            if precomputed_text_rows:
                tc_out = txt_in.astype(out_dtype) if txt_in.dtype != out_dtype else txt_in
                mx.eval(tc_out)
                parts.append(tc_out)
            else:
                if self.text_w is None or self.text_b is None:
                    raise RuntimeError(
                        "PreAdapter text_w/text_b have been released; pass precomputed_text_rows=True"
                    )
                for s0 in range(0, n_txt, step):
                    s1 = min(s0 + step, n_txt)
                    tc = mx.matmul(txt_in[s0:s1].astype(mx.float32), self.text_w.T) + self.text_b
                    if apply_time and time_channel_dim > 0:
                        t_emb = sinusoidal_embedding_1d(
                            time_channel_dim, mx.zeros((s1 - s0,), dtype=mx.float32)
                        )
                        tc = mx.concatenate([t_emb, tc[:, time_channel_dim:]], axis=-1)
                    tc_out = tc.astype(out_dtype)
                    mx.eval(tc_out)
                    parts.append(tc_out)

        out_x = (
            parts[0]
            if len(parts) == 1
            else (
                mx.concatenate(parts, axis=0)
                if parts
                else mx.zeros((0, int(self.video_w.shape[0])), dtype=out_dtype)
            )
        )
        mx.eval(out_x, rope)
        return out_x, rope

    @classmethod
    def random_synthetic(
        cls,
        config: Magi2Config,
        *,
        seed: int = 0,
        lazy_empty: bool = False,
    ) -> "PreAdapter":
        sd = config.stream_dim
        if lazy_empty:
            return cls(
                video_w=mx.zeros((sd, config.video_latent_channels), dtype=mx.float32),
                video_b=mx.zeros((sd,), dtype=mx.float32),
                audio_w=mx.zeros((sd, config.audio_latent_channels), dtype=mx.float32),
                audio_b=mx.zeros((sd,), dtype=mx.float32),
                text_w=mx.zeros((sd, config.text_dim), dtype=mx.float32),
                text_b=mx.zeros((sd,), dtype=mx.float32),
            )
        mx.random.seed(seed)
        return cls(
            video_w=mx.random.normal((sd, config.video_latent_channels), dtype=mx.float32) * 0.02,
            video_b=mx.zeros((sd,), dtype=mx.float32),
            audio_w=mx.random.normal((sd, config.audio_latent_channels), dtype=mx.float32) * 0.02,
            audio_b=mx.zeros((sd,), dtype=mx.float32),
            text_w=mx.random.normal((sd, config.text_dim), dtype=mx.float32) * 0.02,
            text_b=mx.zeros((sd,), dtype=mx.float32),
        )


class PostAdapter:
    """MAGI-2 PostAdapter projecting stream_dim=12288 -> video(48) and audio(64)."""

    def __init__(
        self,
        *,
        final_norm_video_w: mx.array,
        final_norm_audio_w: mx.array,
        final_linear_video_w: mx.array,
        final_linear_audio_w: mx.array,
        stream_dim: int = 12288,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        self.final_norm_video = MultiModalityRMSNorm(
            final_norm_video_w.astype(mx.float32),
            dim=stream_dim,
            num_modality=1,
            eps=rms_norm_eps,
            out_dtype=mx.float32,
        )
        self.final_norm_audio = MultiModalityRMSNorm(
            final_norm_audio_w.astype(mx.float32),
            dim=stream_dim,
            num_modality=1,
            eps=rms_norm_eps,
            out_dtype=mx.float32,
        )
        self.final_linear_video_w = final_linear_video_w.astype(mx.float32)
        self.final_linear_audio_w = final_linear_audio_w.astype(mx.float32)

    def __call__(
        self,
        x: mx.array,
        n_vid: int,
        n_aud: int,
    ) -> tuple[mx.array, mx.array]:
        xf = x.astype(mx.float32)
        v_in = xf[:n_vid]
        a_in = xf[n_vid : n_vid + n_aud]
        v_out = (
            mx.matmul(self.final_norm_video(v_in), self.final_linear_video_w.T)
            if n_vid > 0
            else mx.zeros((0, self.final_linear_video_w.shape[0]), dtype=mx.float32)
        )
        a_out = (
            mx.matmul(self.final_norm_audio(a_in), self.final_linear_audio_w.T)
            if n_aud > 0
            else mx.zeros((0, self.final_linear_audio_w.shape[0]), dtype=mx.float32)
        )
        return v_out, a_out

    def forward_chunked(
        self,
        x: mx.array,
        n_vid: int,
        n_aud: int,
        *,
        chunk_size: int = 4096,
    ) -> tuple[mx.array, mx.array]:
        """Chunk fp32 cast + RMSNorm to reduce activation peak, then run a single whole matmul."""
        step = max(1, int(chunk_size))
        if n_vid > 0:
            v_parts: list[mx.array] = []
            for s0 in range(0, n_vid, step):
                s1 = min(s0 + step, n_vid)
                vc = self.final_norm_video(x[s0:s1].astype(mx.float32))
                mx.eval(vc)
                v_parts.append(vc)
            v_nrm = v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=0)
            v_out = mx.matmul(v_nrm, self.final_linear_video_w.T)
        else:
            v_out = mx.zeros((0, self.final_linear_video_w.shape[0]), dtype=mx.float32)

        if n_aud > 0:
            a_parts: list[mx.array] = []
            for s0 in range(n_vid, n_vid + n_aud, step):
                s1 = min(s0 + step, n_vid + n_aud)
                ac = self.final_norm_audio(x[s0:s1].astype(mx.float32))
                mx.eval(ac)
                a_parts.append(ac)
            a_nrm = a_parts[0] if len(a_parts) == 1 else mx.concatenate(a_parts, axis=0)
            a_out = mx.matmul(a_nrm, self.final_linear_audio_w.T)
        else:
            a_out = mx.zeros((0, self.final_linear_audio_w.shape[0]), dtype=mx.float32)

        return v_out, a_out

    def forward_packed(self, x: mx.array, n_vid: int, n_aud: int) -> mx.array:
        """Return [S, 64] float32 padded token output matching upstream PostAdapter."""
        v_out, a_out = self(x, n_vid, n_aud)
        out_dim = max(v_out.shape[-1], a_out.shape[-1])
        parts: list[mx.array] = []
        if n_vid > 0:
            pad_c = out_dim - v_out.shape[-1]
            parts.append(
                mx.concatenate([v_out, mx.zeros((n_vid, pad_c), dtype=mx.float32)], axis=-1)
                if pad_c > 0
                else v_out
            )
        if n_aud > 0:
            pad_c = out_dim - a_out.shape[-1]
            parts.append(
                mx.concatenate([a_out, mx.zeros((n_aud, pad_c), dtype=mx.float32)], axis=-1)
                if pad_c > 0
                else a_out
            )
        n_rem = x.shape[0] - (n_vid + n_aud)
        if n_rem > 0:
            parts.append(mx.zeros((n_rem, out_dim), dtype=mx.float32))
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)

    @classmethod
    def random_synthetic(
        cls,
        config: Magi2Config,
        *,
        seed: int = 1,
        lazy_empty: bool = False,
    ) -> "PostAdapter":
        sd = config.stream_dim
        if lazy_empty:
            v_w = mx.zeros((config.video_latent_channels, sd), dtype=mx.float32)
            a_w = mx.zeros((config.audio_latent_channels, sd), dtype=mx.float32)
        else:
            mx.random.seed(seed)
            v_w = mx.random.normal((config.video_latent_channels, sd), dtype=mx.float32) * 0.02
            a_w = mx.random.normal((config.audio_latent_channels, sd), dtype=mx.float32) * 0.02
        return cls(
            final_norm_video_w=mx.zeros((sd,), dtype=mx.float32),
            final_norm_audio_w=mx.zeros((sd,), dtype=mx.float32),
            final_linear_video_w=v_w,
            final_linear_audio_w=a_w,
            stream_dim=sd,
            rms_norm_eps=config.rms_norm_eps,
        )


@mx.compile
def _gate_attn_output_compiled(out_perm: mx.array, g: mx.array) -> mx.array:
    """Compiled sigmoid attention gating and head flattening [S, H, D] -> [S, H*D]."""
    return (out_perm * mx.sigmoid(g)[:, :, None]).reshape(out_perm.shape[0], -1)


def _apply_attn_gate(
    attn: "Magi2CheckpointAttention",
    out_perm: mx.array,
    g: mx.array,
    out_dtype: mx.Dtype,
) -> mx.array:
    """Apply attention output sigmoid gate using attention.gate_attn_output if present."""
    expected_shape = (out_perm.shape[0], out_perm.shape[1] * out_perm.shape[2])
    fn = getattr(attn, "gate_attn_output", None)
    if fn is None:
        fn = getattr(_attn_mod, "gate_attn_output", None)
    if callable(fn):
        try:
            gated = fn(out_perm, g)
            if isinstance(gated, mx.array):
                if gated.shape == out_perm.shape:
                    gated = gated.reshape(expected_shape)
                if gated.shape == expected_shape:
                    return gated if gated.dtype == out_dtype else gated.astype(out_dtype)
        except (TypeError, ValueError):
            pass
    gated = _gate_attn_output_compiled(out_perm, g)
    return gated if gated.dtype == out_dtype else gated.astype(out_dtype)


class Magi2CheckpointAttention:
    """Checkpoint-faithful Self-Attention supporting num_modality in {1, 3} and Selected-KV sparsity."""

    def __init__(
        self,
        *,
        layer_idx: int,
        num_modality: int,
        pre_norm: MultiModalityRMSNorm,
        linear_g: GroupedLinear,
        linear_qkv: GroupedLinear,
        linear_proj: GroupedLinear,
        q_norm: MultiModalityRMSNorm,
        k_norm: MultiModalityRMSNorm,
        sinks: mx.array,
        num_heads: int = 24,
        head_dim: int = 128,
        q_tile: int | None = None,
    ) -> None:
        self.layer_idx = layer_idx
        self.num_modality = num_modality
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dim = num_heads * head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.pre_norm = pre_norm
        self.linear_g = linear_g
        self.linear_qkv = linear_qkv
        self.linear_proj = linear_proj
        self.q_norm = q_norm
        self.k_norm = k_norm
        self.q_tile = q_tile
        self.sinks_raw = sinks
        self.sinks_1d = sinks.reshape(num_heads).astype(mx.bfloat16)

    def set_sinks(self, sinks: mx.array) -> None:
        self.sinks_raw = sinks
        self.sinks_1d = sinks.reshape(self.num_heads).astype(mx.bfloat16)

    def __call__(
        self,
        x_perm: mx.array,
        rope: mx.array,
        dispatcher: ModalityDispatcher,
        *,
        sparse_selector: BlockSparseKVSelector | None = None,
        layout: TokenLayout | None = None,
        q_tile: int | None = None,
    ) -> mx.array:
        S, dim = x_perm.shape
        counts = dispatcher.counts
        xn = self.pre_norm(x_perm, modality_counts=counts)
        g = self.linear_g(xn, modality_counts=counts)  # [S, H]
        qkv = self.linear_qkv(xn, modality_counts=counts)  # [S, 3*dim]
        q, k, v = mx.split(qkv, 3, axis=-1)

        q = self.q_norm(q.reshape(S, self.num_heads, self.head_dim), modality_counts=counts)
        k = self.k_norm(k.reshape(S, self.num_heads, self.head_dim), modality_counts=counts)
        v = v.reshape(S, self.num_heads, self.head_dim)

        q = dispatcher.inv_permute(q)[None, :, :, :]
        k = dispatcher.inv_permute(k)[None, :, :, :]
        v = dispatcher.inv_permute(v)[None, :, :, :]

        cos_emb, sin_emb = split_packed_rope(rope)
        q = apply_3d_rope(q, cos_emb, sin_emb, interleaved=False).astype(mx.bfloat16)
        k = apply_3d_rope(k, cos_emb, sin_emb, interleaved=False).astype(mx.bfloat16)
        v = v.astype(mx.bfloat16)

        q_bhsd = q.transpose(0, 2, 1, 3)
        k_bhsd = k.transpose(0, 2, 1, 3)
        v_bhsd = v.transpose(0, 2, 1, 3)

        eff_q_tile = q_tile if q_tile is not None else self.q_tile
        if sparse_selector is not None and sparse_selector.profile.should_sparsify(self.layer_idx):
            attn_out = sparse_selector.run_sdpa(
                self.layer_idx,
                q_bhsd,
                k_bhsd,
                v_bhsd,
                scale=self.scale,
                sinks=self.sinks_1d,
                layout=layout,
                q_tile=eff_q_tile,
            )
        elif eff_q_tile is not None and S > eff_q_tile:
            chunks = [
                mx.fast.scaled_dot_product_attention(
                    q_bhsd[:, :, qs : min(qs + eff_q_tile, S), :],
                    k_bhsd,
                    v_bhsd,
                    scale=self.scale,
                    sinks=self.sinks_1d,
                )
                for qs in range(0, S, eff_q_tile)
            ]
            attn_out = mx.concatenate(chunks, axis=2)
        else:
            attn_out = mx.fast.scaled_dot_product_attention(
                q_bhsd, k_bhsd, v_bhsd, scale=self.scale, sinks=self.sinks_1d
            )

        out_seq = attn_out[0].transpose(1, 0, 2)  # [S, H, D]
        out_perm = dispatcher.permute(out_seq)
        out_gated = _apply_attn_gate(self, out_perm, g, x_perm.dtype)
        return self.linear_proj(out_gated, modality_counts=counts)

    @classmethod
    def random_synthetic(
        cls,
        config: Magi2Config,
        *,
        layer_idx: int,
        num_modality: int,
        dtype: mx.Dtype = mx.bfloat16,
        seed: int = 0,
        lazy_empty: bool = False,
    ) -> "Magi2CheckpointAttention":
        dim = config.dim
        H = config.num_heads
        D = config.head_dim
        pre_norm = MultiModalityRMSNorm(
            mx.zeros((num_modality * dim,), dtype=mx.float32),
            dim=dim,
            num_modality=num_modality,
            eps=config.rms_norm_eps,
        )
        if lazy_empty:
            wg = mx.zeros((num_modality * H, dim), dtype=dtype)
            wqkv = mx.zeros((num_modality * 3 * dim, dim), dtype=dtype)
            wproj = mx.zeros((num_modality * dim, dim), dtype=dtype)
            sinks = mx.zeros((1, H), dtype=mx.float32)
        else:
            mx.random.seed(seed)
            wg = mx.random.normal((num_modality * H, dim), dtype=dtype) * 0.02
            wqkv = mx.random.normal((num_modality * 3 * dim, dim), dtype=dtype) * 0.02
            wproj = mx.random.normal((num_modality * dim, dim), dtype=dtype) * 0.02
            sinks = mx.random.normal((1, H), dtype=mx.float32) * 0.5
        linear_g = GroupedLinear(
            wg,
            in_features=dim,
            out_features=H,
            num_modality=num_modality,
        )
        linear_qkv = GroupedLinear(
            wqkv,
            in_features=dim,
            out_features=3 * dim,
            num_modality=num_modality,
        )
        linear_proj = GroupedLinear(
            wproj,
            in_features=dim,
            out_features=dim,
            num_modality=num_modality,
        )
        q_norm = MultiModalityRMSNorm(
            mx.zeros((num_modality * D,), dtype=mx.float32),
            dim=D,
            num_modality=num_modality,
            eps=config.rms_norm_eps,
            out_dtype=mx.float32,
        )
        k_norm = MultiModalityRMSNorm(
            mx.zeros((num_modality * D,), dtype=mx.float32),
            dim=D,
            num_modality=num_modality,
            eps=config.rms_norm_eps,
            out_dtype=mx.float32,
        )
        if not lazy_empty:
            mx.eval(
                linear_g.weight,
                linear_qkv.weight,
                linear_proj.weight,
                sinks,
            )
        return cls(
            layer_idx=layer_idx,
            num_modality=num_modality,
            pre_norm=pre_norm,
            linear_g=linear_g,
            linear_qkv=linear_qkv,
            linear_proj=linear_proj,
            q_norm=q_norm,
            k_norm=k_norm,
            sinks=sinks,
            num_heads=H,
            head_dim=D,
        )


class Magi2DenseMLP:
    """Boundary-layer 3-modality dense SwiGLU-7 MLP for layers {0, 1, 38, 39}."""

    def __init__(
        self,
        *,
        pre_norm: MultiModalityRMSNorm,
        up_gate_proj: GroupedLinear,
        down_proj: GroupedLinear,
    ) -> None:
        self.pre_norm = pre_norm
        self.up_gate_proj = up_gate_proj
        self.down_proj = down_proj

    def __call__(self, x_perm: mx.array, dispatcher: ModalityDispatcher) -> mx.array:
        xn = self.pre_norm(x_perm, modality_counts=dispatcher.counts)
        ug = self.up_gate_proj(xn, modality_counts=dispatcher.counts)
        act = swiglu7_interleaved(ug)
        return self.down_proj(act, modality_counts=dispatcher.counts)

    @classmethod
    def random_synthetic(
        cls,
        config: Magi2Config,
        *,
        num_modality: int = 3,
        dtype: mx.Dtype = mx.bfloat16,
        seed: int = 0,
        lazy_empty: bool = False,
    ) -> "Magi2DenseMLP":
        dim = config.dim
        inter = config.dense_intermediate_dim
        pre_norm = MultiModalityRMSNorm(
            mx.zeros((num_modality * dim,), dtype=mx.float32),
            dim=dim,
            num_modality=num_modality,
            eps=config.rms_norm_eps,
        )
        if lazy_empty:
            up_w = mx.zeros((num_modality * 2 * inter, dim), dtype=dtype)
            down_w = mx.zeros((num_modality * dim, inter), dtype=dtype)
        else:
            mx.random.seed(seed)
            up_w = mx.random.normal((num_modality * 2 * inter, dim), dtype=dtype) * 0.02
            down_w = mx.random.normal((num_modality * dim, inter), dtype=dtype) * 0.02
        up_gate = GroupedLinear(
            up_w,
            in_features=dim,
            out_features=2 * inter,
            num_modality=num_modality,
        )
        down = GroupedLinear(
            down_w,
            in_features=inter,
            out_features=dim,
            num_modality=num_modality,
        )
        if not lazy_empty:
            mx.eval(up_gate.weight, down.weight)
        return cls(pre_norm=pre_norm, up_gate_proj=up_gate, down_proj=down)


class Magi2MultiHeadMoEMLP:
    """Checkpoint-faithful MultiHeadMoELayer for layers 2..37."""

    def __init__(
        self,
        *,
        pre_norm: MultiModalityRMSNorm,
        split_linear_w: mx.array,
        merge_linear_w: mx.array,
        shared_fc1_w: mx.array,
        shared_fc2_w: mx.array,
        modality_fc1: GroupedLinear,
        modality_fc2: GroupedLinear,
        moe_mlp: NVFP4MoEMLP,
        expert_bias_raw: mx.array | None = None,
        expert_bias_ema: mx.array | None = None,
    ) -> None:
        self.pre_norm = pre_norm
        self.split_linear_w = split_linear_w
        self.merge_linear_w = merge_linear_w
        self.shared_fc1_w = shared_fc1_w
        self.shared_fc2_w = shared_fc2_w
        self.modality_fc1 = modality_fc1
        self.modality_fc2 = modality_fc2
        self.moe_mlp = moe_mlp
        self.expert_bias_raw = expert_bias_raw
        self.expert_bias_ema = expert_bias_ema

    def set_router_params(
        self,
        *,
        gate_w: mx.array | None = None,
        expert_bias_raw: mx.array | None = None,
        expert_bias_ema: mx.array | None = None,
        use_ema_bias: bool = True,
    ) -> None:
        if gate_w is not None:
            self.moe_mlp.gate_w = gate_w.astype(mx.float32).reshape(
                self.moe_mlp.num_heads,
                self.moe_mlp.experts_per_head,
                self.moe_mlp.experts.d_head,
            )
        if expert_bias_raw is not None:
            self.expert_bias_raw = expert_bias_raw.astype(mx.float32)
        if expert_bias_ema is not None:
            self.expert_bias_ema = expert_bias_ema.astype(mx.float32)
        active_bias = self.expert_bias_ema if (use_ema_bias and self.expert_bias_ema is not None) else self.expert_bias_raw
        if active_bias is not None:
            self.moe_mlp.expert_bias = active_bias

    def __call__(self, x_perm: mx.array, dispatcher: ModalityDispatcher) -> mx.array:
        S, dim = x_perm.shape
        counts = dispatcher.counts
        xn = self.pre_norm(x_perm, modality_counts=counts)

        # Routed Multi-Head Latent MoE branch
        moe_in = mx.matmul(xn, self.split_linear_w.T)
        x_heads = moe_in.reshape(S, self.moe_mlp.num_heads, self.moe_mlp.experts.d_head)
        part_idx, probs = self.moe_mlp.route(x_heads)
        if hasattr(self.moe_mlp, "forward_all_heads"):
            moe_cat = self.moe_mlp.forward_all_heads(x_heads, part_idx, probs).reshape(S, dim)
        else:
            head_outs = [
                self.moe_mlp.forward_head(x_heads[:, h, :], part_idx[h], probs[h], head_idx=h)
                for h in range(self.moe_mlp.num_heads)
            ]
            moe_cat = mx.stack(head_outs, axis=1).reshape(S, dim)
        moe_out = mx.matmul(moe_cat, self.merge_linear_w.T)

        # Shared + Modality-specific SwiGLU-7 experts
        s1 = swiglu7_interleaved(mx.matmul(xn, self.shared_fc1_w.T))
        s1 = mx.matmul(s1, self.shared_fc2_w.T)
        s2 = swiglu7_interleaved(self.modality_fc1(xn, modality_counts=counts))
        s2 = self.modality_fc2(s2, modality_counts=counts)
        return moe_out + s1 + s2

    @classmethod
    def random_synthetic(
        cls,
        config: Magi2Config,
        *,
        experts: NVFP4ExpertWeights | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        seed: int = 0,
        lazy_empty: bool = False,
    ) -> "Magi2MultiHeadMoEMLP":
        dim = config.dim
        num_heads = config.moe_num_heads
        e_per_head = config.moe_experts_per_head
        d_head = config.moe_head_dim
        d_expert = config.moe_expert_dim
        shared_dim = config.shared_expert_dim
        total_e = num_heads * e_per_head

        if experts is None:
            if lazy_empty:
                experts = NVFP4ExpertWeights.empty_placeholder(
                    num_total_experts=total_e,
                    d_head=d_head,
                    d_expert=d_expert,
                )
            else:
                experts = NVFP4ExpertWeights.random_synthetic(
                    num_total_experts=total_e,
                    d_head=d_head,
                    d_expert=d_expert,
                    seed=seed + 100,
                )

        pre_norm = MultiModalityRMSNorm(
            mx.zeros((3 * dim,), dtype=mx.float32),
            dim=dim,
            num_modality=3,
            eps=config.rms_norm_eps,
        )
        if lazy_empty:
            split_w = mx.zeros((dim, dim), dtype=dtype)
            merge_w = mx.zeros((dim, dim), dtype=dtype)
            shared_fc1_w = mx.zeros((2 * shared_dim, dim), dtype=dtype)
            shared_fc2_w = mx.zeros((dim, shared_dim), dtype=dtype)
            mod_fc1_w = mx.zeros((3 * 2 * shared_dim, dim), dtype=dtype)
            mod_fc2_w = mx.zeros((3 * dim, shared_dim), dtype=dtype)
            gate_w = mx.zeros((num_heads, e_per_head, d_head), dtype=mx.float32)
        else:
            mx.random.seed(seed)
            split_w = mx.random.normal((dim, dim), dtype=dtype) * 0.02
            merge_w = mx.random.normal((dim, dim), dtype=dtype) * 0.02
            shared_fc1_w = mx.random.normal((2 * shared_dim, dim), dtype=dtype) * 0.02
            shared_fc2_w = mx.random.normal((dim, shared_dim), dtype=dtype) * 0.02
            mod_fc1_w = mx.random.normal((3 * 2 * shared_dim, dim), dtype=dtype) * 0.02
            mod_fc2_w = mx.random.normal((3 * dim, shared_dim), dtype=dtype) * 0.02
            gate_w = mx.random.normal((num_heads, e_per_head, d_head), dtype=mx.float32) * 0.02

        mod_fc1 = GroupedLinear(
            mod_fc1_w,
            in_features=dim,
            out_features=2 * shared_dim,
            num_modality=3,
        )
        mod_fc2 = GroupedLinear(
            mod_fc2_w,
            in_features=shared_dim,
            out_features=dim,
            num_modality=3,
        )
        bias_raw = mx.zeros((total_e,), dtype=mx.float32)
        bias_ema = mx.zeros((total_e,), dtype=mx.float32)
        if not lazy_empty:
            mx.eval(split_w, merge_w, shared_fc1_w, shared_fc2_w, mod_fc1.weight, mod_fc2.weight, gate_w)

        moe_mlp = NVFP4MoEMLP(
            experts,
            num_heads=num_heads,
            experts_per_head=e_per_head,
            top_k=config.moe_top_k,
            routing_scale=config.moe_routing_scale,
            chunk_tokens=config.moe_chunk_tokens,
            gate_w=gate_w,
            expert_bias=bias_ema,
        )
        return cls(
            pre_norm=pre_norm,
            split_linear_w=split_w,
            merge_linear_w=merge_w,
            shared_fc1_w=shared_fc1_w,
            shared_fc2_w=shared_fc2_w,
            modality_fc1=mod_fc1,
            modality_fc2=mod_fc2,
            moe_mlp=moe_mlp,
            expert_bias_raw=bias_raw,
            expert_bias_ema=bias_ema,
        )


def _slice_modality_counts(
    counts: Sequence[int],
    start: int,
    end: int,
) -> tuple[int, ...]:
    """Return per-modality token counts overlapping contiguous slice [start, end)."""
    out: list[int] = []
    offset = 0
    for c in counts:
        cnt = int(c)
        lo = max(start, offset)
        hi = min(end, offset + cnt)
        out.append(max(0, hi - lo))
        offset += cnt
    return tuple(out)


class _Magi2BlockBase:
    """Shared mHC + Attention + MLP residual flow for boundary and MoE layers."""

    def __init__(
        self,
        *,
        layer_idx: int,
        num_modality: int,
        attention: Magi2CheckpointAttention,
        mlp: Magi2DenseMLP | Magi2MultiHeadMoEMLP,
        mhc_norm: MultiModalityRMSNorm,
        mhc_attn: Magi2MHCHandler,
        mhc_mlp: Magi2MHCHandler,
        n_mhc: int = 4,
        dim: int = 3072,
    ) -> None:
        self.layer_idx = layer_idx
        self.num_modality = num_modality
        self.attention = attention
        self.mlp = mlp
        self.mhc_norm = mhc_norm
        self.mhc_attn = mhc_attn
        self.mhc_mlp = mhc_mlp
        self.n_mhc = n_mhc
        self.dim = dim

    def __call__(
        self,
        hidden_states: mx.array,
        rope: mx.array,
        dispatcher: ModalityDispatcher,
        *,
        sparse_selector: BlockSparseKVSelector | None = None,
        layout: TokenLayout | None = None,
        q_tile: int | None = None,
        token_chunk: int | None = None,
    ) -> mx.array:
        if token_chunk is not None and hidden_states.shape[0] > token_chunk:
            return self.forward_chunked(
                hidden_states,
                rope,
                dispatcher,
                sparse_selector=sparse_selector,
                layout=layout,
                q_tile=q_tile,
                token_chunk=token_chunk,
            )

        S = hidden_states.shape[0]
        s_stream = hidden_states.reshape(S, self.n_mhc, self.dim)
        counts = dispatcher.counts

        attn_in, h_post_a_, h_res_a_ = self.mhc_attn.pre_mix(
            s_stream, self.mhc_norm, modality_counts=counts
        )
        attn_out = self.attention(
            attn_in,
            rope,
            dispatcher,
            sparse_selector=sparse_selector,
            layout=layout,
            q_tile=q_tile,
        )
        s_mid = self.mhc_attn.post_mix(s_stream, attn_out, h_post_a_, h_res_a_)

        mlp_in, h_post_m_, h_res_m_ = self.mhc_mlp.pre_mix(
            s_mid, self.mhc_norm, modality_counts=counts
        )
        mlp_out = self.mlp(mlp_in, dispatcher)
        s_out = self.mhc_mlp.post_mix(s_mid, mlp_out, h_post_m_, h_res_m_)
        return s_out.reshape(S, self.n_mhc * self.dim)

    def forward_chunked(
        self,
        hidden_states: mx.array,
        rope: mx.array,
        dispatcher: ModalityDispatcher,
        *,
        sparse_selector: BlockSparseKVSelector | None = None,
        layout: TokenLayout | None = None,
        q_tile: int | None = None,
        token_chunk: int = 4096,
    ) -> mx.array:
        """Phase A / B / C token-chunked block execution to bound 540p peak activation memory."""
        S = int(hidden_states.shape[0])
        if token_chunk <= 0:
            raise ValueError(f"token_chunk must be positive, got {token_chunk}")
        if S <= token_chunk:
            return self(
                hidden_states,
                rope,
                dispatcher,
                sparse_selector=sparse_selector,
                layout=layout,
                q_tile=q_tile,
                token_chunk=None,
            )

        attn = self.attention
        H = attn.num_heads
        D = attn.head_dim
        s_stream = hidden_states.reshape(S, self.n_mhc, self.dim)
        counts = dispatcher.counts
        is_identity = dispatcher.is_identity
        rope_perm = rope if is_identity else dispatcher.permute(rope)

        # Phase A: Chunked pre-attention mHC + QKV + QK-Norm + 3D RoPE
        chunks_meta: list[tuple[int, int, tuple[int, ...]]] = []
        q_chunks: list[mx.array] = []
        k_chunks: list[mx.array] = []
        v_chunks: list[mx.array] = []
        g_chunks: list[mx.array] = []
        h_post_a_chunks: list[mx.array] = []
        h_res_a_chunks: list[mx.array] = []

        for c0 in range(0, S, token_chunk):
            c1 = min(c0 + token_chunk, S)
            chunk_len = c1 - c0
            sub_counts = _slice_modality_counts(counts, c0, c1)
            chunks_meta.append((c0, c1, sub_counts))

            attn_in_c, h_post_a_c, h_res_a_c = self.mhc_attn.pre_mix(
                s_stream[c0:c1], self.mhc_norm, modality_counts=sub_counts
            )
            xn_c = attn.pre_norm(attn_in_c, modality_counts=sub_counts)
            g_c = attn.linear_g(xn_c, modality_counts=sub_counts)
            qkv_c = attn.linear_qkv(xn_c, modality_counts=sub_counts)
            q_c, k_c, v_c = mx.split(qkv_c, 3, axis=-1)

            q_c = attn.q_norm(q_c.reshape(chunk_len, H, D), modality_counts=sub_counts)
            k_c = attn.k_norm(k_c.reshape(chunk_len, H, D), modality_counts=sub_counts)
            v_c = v_c.reshape(chunk_len, H, D)

            cos_c, sin_c = split_packed_rope(rope_perm[c0:c1])
            q_c = apply_3d_rope(q_c[None, :, :, :], cos_c, sin_c, interleaved=False)[0].astype(mx.bfloat16)
            k_c = apply_3d_rope(k_c[None, :, :, :], cos_c, sin_c, interleaved=False)[0].astype(mx.bfloat16)
            v_c = v_c.astype(mx.bfloat16)

            if is_identity:
                q_c = q_c.transpose(1, 0, 2)[None, :, :, :]
                k_c = k_c.transpose(1, 0, 2)[None, :, :, :]
                v_c = v_c.transpose(1, 0, 2)[None, :, :, :]

            mx.eval(q_c, k_c, v_c, g_c, h_post_a_c, h_res_a_c)
            q_chunks.append(q_c)
            k_chunks.append(k_c)
            v_chunks.append(v_c)
            g_chunks.append(g_c)
            h_post_a_chunks.append(h_post_a_c)
            h_res_a_chunks.append(h_res_a_c)

        if is_identity:
            q_bhsd = mx.concatenate(q_chunks, axis=2)
            k_bhsd = mx.concatenate(k_chunks, axis=2)
            v_bhsd = mx.concatenate(v_chunks, axis=2)
        else:
            q_perm = mx.concatenate(q_chunks, axis=0)
            k_perm = mx.concatenate(k_chunks, axis=0)
            v_perm = mx.concatenate(v_chunks, axis=0)
            q_bhsd = dispatcher.inv_permute(q_perm)[None, :, :, :].transpose(0, 2, 1, 3)
            k_bhsd = dispatcher.inv_permute(k_perm)[None, :, :, :].transpose(0, 2, 1, 3)
            v_bhsd = dispatcher.inv_permute(v_perm)[None, :, :, :].transpose(0, 2, 1, 3)
            del q_perm, k_perm, v_perm
        mx.eval(q_bhsd, k_bhsd, v_bhsd)
        del q_chunks, k_chunks, v_chunks, rope_perm

        # Phase B: Full or block-sparse Selected-KV SDPA in sequence order
        eff_q_tile = q_tile if q_tile is not None else attn.q_tile
        if sparse_selector is not None and sparse_selector.profile.should_sparsify(attn.layer_idx):
            attn_out = sparse_selector.run_sdpa(
                attn.layer_idx,
                q_bhsd,
                k_bhsd,
                v_bhsd,
                scale=attn.scale,
                sinks=attn.sinks_1d,
                layout=layout,
                q_tile=eff_q_tile,
            )
        elif eff_q_tile is not None and S > eff_q_tile:
            sdpa_chunks = [
                mx.fast.scaled_dot_product_attention(
                    q_bhsd[:, :, qs : min(qs + eff_q_tile, S), :],
                    k_bhsd,
                    v_bhsd,
                    scale=attn.scale,
                    sinks=attn.sinks_1d,
                )
                for qs in range(0, S, eff_q_tile)
            ]
            attn_out = mx.concatenate(sdpa_chunks, axis=2)
            del sdpa_chunks
        else:
            attn_out = mx.fast.scaled_dot_product_attention(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                scale=attn.scale,
                sinks=attn.sinks_1d,
            )

        out_seq = attn_out[0].transpose(1, 0, 2)
        out_perm = dispatcher.permute(out_seq)
        mx.eval(out_perm)
        del q_bhsd, k_bhsd, v_bhsd, attn_out, out_seq

        # Phase C: Chunked gate + linear_proj + mHC post_mix + mHC pre_mix + MLP + mHC post_mix
        out_chunks: list[mx.array] = []
        for idx, (c0, c1, sub_counts) in enumerate(chunks_meta):
            chunk_len = c1 - c0
            out_gated_c = _apply_attn_gate(attn, out_perm[c0:c1], g_chunks[idx], hidden_states.dtype)
            attn_out_c = attn.linear_proj(out_gated_c, modality_counts=sub_counts)
            s_mid_c = self.mhc_attn.post_mix(
                s_stream[c0:c1], attn_out_c, h_post_a_chunks[idx], h_res_a_chunks[idx]
            )
            mlp_in_c, h_post_m_c, h_res_m_c = self.mhc_mlp.pre_mix(
                s_mid_c, self.mhc_norm, modality_counts=sub_counts
            )
            sub_disp = ModalityDispatcher(counts=sub_counts)
            mlp_out_c = self.mlp(mlp_in_c, sub_disp)
            s_out_c = self.mhc_mlp.post_mix(
                s_mid_c, mlp_out_c, h_post_m_c, h_res_m_c
            ).reshape(chunk_len, self.n_mhc * self.dim)
            mx.eval(s_out_c)
            out_chunks.append(s_out_c)

        s_out = mx.concatenate(out_chunks, axis=0)
        mx.eval(s_out)
        return s_out

    @classmethod
    def _synthetic_mhc(
        cls,
        config: Magi2Config,
        *,
        num_modality: int,
        seed: int,
        lazy_empty: bool = False,
    ) -> tuple[MultiModalityRMSNorm, Magi2MHCHandler, Magi2MHCHandler]:
        if not lazy_empty:
            mx.random.seed(seed)
        n = config.n_mhc
        sd = config.stream_dim
        mhc_norm = MultiModalityRMSNorm(
            mx.zeros((num_modality * sd,), dtype=mx.float32),
            dim=sd,
            num_modality=num_modality,
            eps=config.rms_norm_eps,
            out_dtype=mx.float32,
        )
        handlers: list[Magi2MHCHandler] = []
        for _ in range(2):
            phi = (
                mx.zeros((sd, config.mhc_proj_dim), dtype=mx.float32)
                if lazy_empty
                else mx.random.normal((sd, config.mhc_proj_dim), dtype=mx.float32) * 0.02
            )
            alpha = mx.array([0.01], dtype=mx.float32)
            handlers.append(
                Magi2MHCHandler(
                    phi=phi,
                    alpha_pre=alpha,
                    alpha_post=alpha,
                    alpha_res=alpha,
                    bias_pre=mx.zeros((n,), dtype=mx.float32),
                    bias_post=mx.zeros((n,), dtype=mx.float32),
                    bias_res=mx.zeros((n, n), dtype=mx.float32),
                    n_mhc=n,
                    dim=config.dim,
                    sinkhorn_iters=config.sinkhorn_iters,
                )
            )
            if not lazy_empty:
                mx.eval(phi, alpha)
        return mhc_norm, handlers[0], handlers[1]


class Magi2BoundaryBlock(_Magi2BlockBase):
    """Multi-modality dense layer block for boundary layers {0, 1, 38, 39}."""

    @classmethod
    def random_synthetic(
        cls,
        config: Magi2Config,
        *,
        layer_idx: int = 0,
        dtype: mx.Dtype = mx.bfloat16,
        seed: int = 0,
        lazy_empty: bool = False,
    ) -> "Magi2BoundaryBlock":
        num_modality = 3
        attn = Magi2CheckpointAttention.random_synthetic(
            config,
            layer_idx=layer_idx,
            num_modality=num_modality,
            dtype=dtype,
            seed=seed,
            lazy_empty=lazy_empty,
        )
        mlp = Magi2DenseMLP.random_synthetic(
            config,
            num_modality=num_modality,
            dtype=dtype,
            seed=seed + 1,
            lazy_empty=lazy_empty,
        )
        mhc_norm, mhc_attn, mhc_mlp = cls._synthetic_mhc(
            config, num_modality=num_modality, seed=seed + 2, lazy_empty=lazy_empty
        )
        return cls(
            layer_idx=layer_idx,
            num_modality=num_modality,
            attention=attn,
            mlp=mlp,
            mhc_norm=mhc_norm,
            mhc_attn=mhc_attn,
            mhc_mlp=mhc_mlp,
            n_mhc=config.n_mhc,
            dim=config.dim,
        )


class Magi2MoEBlock(_Magi2BlockBase):
    """Multi-Head Latent MoE block for intermediate layers 2..37."""

    @classmethod
    def random_synthetic(
        cls,
        config: Magi2Config,
        *,
        layer_idx: int = 2,
        experts: NVFP4ExpertWeights | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        seed: int = 0,
        lazy_empty: bool = False,
    ) -> "Magi2MoEBlock":
        attn = Magi2CheckpointAttention.random_synthetic(
            config,
            layer_idx=layer_idx,
            num_modality=1,
            dtype=dtype,
            seed=seed,
            lazy_empty=lazy_empty,
        )
        mlp = Magi2MultiHeadMoEMLP.random_synthetic(
            config,
            experts=experts,
            dtype=dtype,
            seed=seed + 1,
            lazy_empty=lazy_empty,
        )
        mhc_norm, mhc_attn, mhc_mlp = cls._synthetic_mhc(
            config, num_modality=1, seed=seed + 2, lazy_empty=lazy_empty
        )
        return cls(
            layer_idx=layer_idx,
            num_modality=1,
            attention=attn,
            mlp=mlp,
            mhc_norm=mhc_norm,
            mhc_attn=mhc_attn,
            mhc_mlp=mhc_mlp,
            n_mhc=config.n_mhc,
            dim=config.dim,
        )


@dataclass
class TensorSpec:
    """Canonical expected tensor specification for checkpoint auditing & streaming load."""

    shape: tuple[int, ...]
    dtype: str
    group: str
    is_routed_expert: bool = False
    high_precision_outlier: bool = False


class Magi2PreviewModel:
    """Full 40-layer (or layer-subset) MAGI-2 Preview model with Pre/Post adapters & Selected-KV SDPA."""

    def __init__(
        self,
        *,
        config: Magi2Config,
        pre_adapter: PreAdapter,
        layers: dict[int, Magi2BoundaryBlock | Magi2MoEBlock],
        post_adapter: PostAdapter,
        sparse_profile: BlockSparseProfile | None = None,
        time_channel_dim: int = 64,
    ) -> None:
        self.config = config
        self.pre_adapter = pre_adapter
        self.layers = dict(sorted(layers.items()))
        self.post_adapter = post_adapter
        self.time_channel_dim = time_channel_dim
        self.sparse_profile = sparse_profile
        self.sparse_selector = (
            BlockSparseKVSelector(sparse_profile) if sparse_profile is not None else None
        )

    def set_sparse_profile(self, profile: BlockSparseProfile | None) -> None:
        self.sparse_profile = profile
        self.sparse_selector = BlockSparseKVSelector(profile) if profile is not None else None

    @staticmethod
    def patchify_video(video_latent: mx.array) -> mx.array:
        """Convert [B=1, C=48, T, H, W] video latent -> [T*H*W, 48] token sequence."""
        if video_latent.ndim != 5 or video_latent.shape[0] != 1:
            raise ValueError(f"Expected video_latent [1, C, T, H, W], got {video_latent.shape}")
        _, C, T, H, W = video_latent.shape
        return video_latent[0].transpose(1, 2, 3, 0).reshape(T * H * W, C)

    @staticmethod
    def unpatchify_video(video_tokens: mx.array, T: int, H: int, W: int) -> mx.array:
        """Convert [T*H*W, C=48] video tokens -> [1, 48, T, H, W] video latent."""
        C = video_tokens.shape[-1]
        return video_tokens.reshape(T, H, W, C).transpose(3, 0, 1, 2)[None, :, :, :, :]

    def _prepare_branch_inputs(
        self,
        video_tokens: mx.array,
        audio_tokens: mx.array,
        text_tokens: mx.array | None,
        coords: mx.array,
        *,
        t_norm: float | None = None,
        precomputed_text_rows: mx.array | None = None,
        video_frame_t_norm: mx.array | None = None,
        use_chunked_adapters: bool = False,
        adapter_chunk_size: int = 4096,
        eval_per_layer: bool = True,
    ) -> tuple[mx.array, mx.array, ModalityDispatcher, mx.array, int, int]:
        """Project tokens with PreAdapter (chunked or full) and prepare permuted block stream."""
        n_vid = int(video_tokens.shape[0])
        n_aud = int(audio_tokens.shape[0])
        if precomputed_text_rows is not None:
            txt_rows = (
                precomputed_text_rows[0]
                if (precomputed_text_rows.ndim == 3 and precomputed_text_rows.shape[0] == 1)
                else precomputed_text_rows
            )
            n_txt = int(txt_rows.shape[0])
            text_arg = txt_rows
        else:
            if text_tokens is None:
                raise ValueError("Either text_tokens or precomputed_text_rows must be provided")
            txt_rows = (
                text_tokens[0]
                if (text_tokens.ndim == 3 and text_tokens.shape[0] == 1)
                else text_tokens
            )
            n_txt = int(txt_rows.shape[0])
            text_arg = txt_rows

        if use_chunked_adapters:
            x, rope = self.pre_adapter.forward_chunked(
                video_tokens,
                audio_tokens,
                text_arg,
                coords,
                t_video=t_norm if video_frame_t_norm is None else None,
                t_video_per_token=video_frame_t_norm,
                t_audio=0.0 if t_norm is None else float(t_norm),
                precomputed_text_rows=(precomputed_text_rows is not None),
                chunk_size=adapter_chunk_size,
                time_channel_dim=self.time_channel_dim,
                out_dtype=mx.bfloat16,
            )
        else:
            if precomputed_text_rows is not None:
                empty_txt = mx.zeros((0, self.config.text_dim), dtype=mx.float32)
                if n_vid + n_aud > 0:
                    x_va, rope = self.pre_adapter(video_tokens, audio_tokens, empty_txt, coords)
                else:
                    rope = self.pre_adapter.rope(coords)
                    x_va = mx.zeros((0, self.config.stream_dim), dtype=mx.float32)
                if (t_norm is not None or video_frame_t_norm is not None) and self.time_channel_dim > 0 and n_vid + n_aud > 0:
                    t_parts: list[mx.array] = []
                    if n_vid > 0:
                        if video_frame_t_norm is not None:
                            t_parts.append(self.pre_adapter._resolve_video_per_token_t(video_frame_t_norm, n_vid))
                        else:
                            t_parts.append(mx.full((n_vid,), float(t_norm), dtype=mx.float32))  # type: ignore[arg-type]
                    if n_aud > 0:
                        aud_val = 0.0 if t_norm is None else float(t_norm)
                        t_parts.append(mx.full((n_aud,), aud_val, dtype=mx.float32))
                    raw_va_t = t_parts[0] if len(t_parts) == 1 else mx.concatenate(t_parts, axis=0)
                    t_emb = sinusoidal_embedding_1d(self.time_channel_dim, raw_va_t)
                    x_va = mx.concatenate([t_emb, x_va[:, self.time_channel_dim :]], axis=-1)
                if n_txt > 0 and n_vid + n_aud > 0:
                    x = mx.concatenate([x_va.astype(mx.bfloat16), txt_rows.astype(mx.bfloat16)], axis=0)
                elif n_txt > 0:
                    x = txt_rows.astype(mx.bfloat16)
                else:
                    x = x_va
            else:
                x, rope = self.pre_adapter(video_tokens, audio_tokens, txt_rows, coords)
                if (t_norm is not None or video_frame_t_norm is not None) and self.time_channel_dim > 0:
                    t_parts = []
                    if n_vid > 0:
                        if video_frame_t_norm is not None:
                            t_parts.append(self.pre_adapter._resolve_video_per_token_t(video_frame_t_norm, n_vid))
                        else:
                            t_parts.append(mx.full((n_vid,), float(t_norm), dtype=mx.float32))  # type: ignore[arg-type]
                    if n_aud > 0:
                        aud_val = 0.0 if t_norm is None else float(t_norm)
                        t_parts.append(mx.full((n_aud,), aud_val, dtype=mx.float32))
                    if n_txt > 0:
                        t_parts.append(mx.zeros((n_txt,), dtype=mx.float32))
                    raw_t = t_parts[0] if len(t_parts) == 1 else mx.concatenate(t_parts, axis=0)
                    t_emb = sinusoidal_embedding_1d(self.time_channel_dim, raw_t)
                    x = mx.concatenate([t_emb, x[:, self.time_channel_dim :]], axis=-1)

        dispatcher = ModalityDispatcher(counts=(n_vid, n_aud, n_txt))
        h = dispatcher.permute(x if x.dtype == mx.bfloat16 else x.astype(mx.bfloat16))
        if eval_per_layer:
            mx.eval(h, rope)
        return h, rope, dispatcher, x, n_vid, n_aud

    def _postprocess_branch(
        self,
        h: mx.array,
        dispatcher: ModalityDispatcher,
        n_vid: int,
        n_aud: int,
        *,
        use_chunked_adapters: bool = False,
        adapter_chunk_size: int = 4096,
        capture_dict: dict[str, mx.array] | None = None,
        capture_tokens: int = 384,
    ) -> tuple[mx.array, mx.array]:
        h_out = dispatcher.inv_permute(h)
        if capture_dict is not None:
            capture_dict["block_out"] = h_out[:capture_tokens]
        if use_chunked_adapters:
            return self.post_adapter.forward_chunked(
                h_out, n_vid, n_aud, chunk_size=adapter_chunk_size
            )
        return self.post_adapter(h_out, n_vid, n_aud)

    def forward_tokens(
        self,
        video_tokens: mx.array,
        audio_tokens: mx.array,
        text_tokens: mx.array | None,
        coords: mx.array,
        *,
        t_norm: float | None = None,
        layout: TokenLayout | None = None,
        use_sparse: bool = True,
        q_tile: int | None = None,
        token_chunk: int | None = None,
        precomputed_text_rows: mx.array | None = None,
        video_frame_t_norm: mx.array | None = None,
        use_chunked_adapters: bool = False,
        adapter_chunk_size: int = 4096,
        eval_per_layer: bool = True,
        capture_dict: dict[str, mx.array] | None = None,
        capture_layers: Sequence[int] = (0, 2, 20, 39),
        capture_tokens: int = 384,
    ) -> tuple[mx.array, mx.array]:
        """Run PreAdapter -> TransformerLayers -> PostAdapter on flat modality tokens."""
        h, rope, dispatcher, x_pre, n_vid, n_aud = self._prepare_branch_inputs(
            video_tokens,
            audio_tokens,
            text_tokens,
            coords,
            t_norm=t_norm,
            precomputed_text_rows=precomputed_text_rows,
            video_frame_t_norm=video_frame_t_norm,
            use_chunked_adapters=use_chunked_adapters,
            adapter_chunk_size=adapter_chunk_size,
            eval_per_layer=eval_per_layer,
        )
        if capture_dict is not None:
            capture_dict["pre_adapter_x"] = x_pre[:capture_tokens]
        del x_pre

        selector = self.sparse_selector if use_sparse else None
        cap_set = set(capture_layers)

        for layer_idx in sorted(self.layers):
            h = self.layers[layer_idx](
                h,
                rope,
                dispatcher,
                sparse_selector=selector,
                layout=layout,
                q_tile=q_tile,
                token_chunk=token_chunk,
            )
            if eval_per_layer:
                mx.eval(h)
            if capture_dict is not None and layer_idx in cap_set:
                h_unperm = dispatcher.inv_permute(h)
                capture_dict[f"layer_{layer_idx}"] = h_unperm[:capture_tokens]

        return self._postprocess_branch(
            h,
            dispatcher,
            n_vid,
            n_aud,
            use_chunked_adapters=use_chunked_adapters,
            adapter_chunk_size=adapter_chunk_size,
            capture_dict=capture_dict,
            capture_tokens=capture_tokens,
        )

    def __call__(
        self,
        video_latent: mx.array,
        audio_latent: mx.array,
        text_embeds: mx.array | None,
        *,
        t_step: float,
        layout: TokenLayout,
        use_sparse: bool = True,
        q_tile: int | None = None,
        token_chunk: int | None = None,
        precomputed_text_rows: mx.array | None = None,
        video_frame_t_norm: mx.array | None = None,
        use_chunked_adapters: bool = False,
        adapter_chunk_size: int = 4096,
        eval_per_layer: bool = True,
        capture_dict: dict[str, mx.array] | None = None,
        capture_layers: Sequence[int] = (0, 2, 20, 39),
        capture_tokens: int = 384,
    ) -> tuple[mx.array, mx.array]:
        """End-to-end DiT forward matching MAGI-2 Preview shapes:
        video_latent [1, 48, T, H, W], audio_latent [1, N_aud, 64], text_embeds [1, N_txt, 5120]
        -> (pred_video [1, 48, T, H, W], pred_audio [1, N_aud, 64]) in float32.
        """
        v_tok = self.patchify_video(video_latent)
        a_tok = audio_latent[0] if audio_latent.ndim == 3 else audio_latent
        if precomputed_text_rows is not None:
            t_rows = (
                precomputed_text_rows[0]
                if (precomputed_text_rows.ndim == 3 and precomputed_text_rows.shape[0] == 1)
                else precomputed_text_rows
            )
            n_txt = int(t_rows.shape[0])
            t_tok = None
        else:
            if text_embeds is None:
                raise ValueError("Either text_embeds or precomputed_text_rows must be provided")
            t_tok = text_embeds[0] if text_embeds.ndim == 3 else text_embeds
            n_txt = int(t_tok.shape[0])

        coords = build_coords_for_layout(layout, n_txt)
        v_out_tok, a_out_tok = self.forward_tokens(
            v_tok,
            a_tok,
            t_tok,
            coords,
            t_norm=float(t_step) / float(self.config.num_train_timesteps),
            layout=layout,
            use_sparse=use_sparse,
            q_tile=q_tile,
            token_chunk=token_chunk,
            precomputed_text_rows=precomputed_text_rows,
            video_frame_t_norm=video_frame_t_norm,
            use_chunked_adapters=use_chunked_adapters,
            adapter_chunk_size=adapter_chunk_size,
            eval_per_layer=eval_per_layer,
            capture_dict=capture_dict,
            capture_layers=capture_layers,
            capture_tokens=capture_tokens,
        )
        pred_video = self.unpatchify_video(
            v_out_tok, layout.num_frames_lat, layout.lat_h, layout.lat_w
        )
        pred_audio = a_out_tok[None, :, :]
        return pred_video, pred_audio

    def forward_pair(
        self,
        video_latent: mx.array,
        audio_latent: mx.array,
        text_embeds_cond: mx.array | None = None,
        text_embeds_uncond: mx.array | None = None,
        *,
        t_step: float,
        layout: TokenLayout,
        video_latent_uncond: mx.array | None = None,
        audio_latent_uncond: mx.array | None = None,
        precomputed_text_rows_cond: mx.array | None = None,
        precomputed_text_rows_uncond: mx.array | None = None,
        video_frame_t_norm: mx.array | None = None,
        video_frame_t_norm_uncond: mx.array | None = None,
        use_sparse: bool = True,
        q_tile: int | None = None,
        token_chunk: int | None = None,
        use_chunked_adapters: bool = False,
        adapter_chunk_size: int = 4096,
        eval_per_layer: bool = True,
    ) -> tuple[tuple[mx.array, mx.array], tuple[mx.array, mx.array]]:
        """Run (cond, uncond) layer-by-layer so weights stay hot across CFG branches.

        If ``video_frame_t_norm_uncond`` is ``None``, ``video_frame_t_norm`` is reused for the
        unconditional branch (matching I2V ``lock_uncond=True`` / ``use_ref_for_uncond=True``).
        Returns ``((pred_video_cond, pred_audio_cond), (pred_video_uncond, pred_audio_uncond))``.
        """
        t_norm = float(t_step) / float(self.config.num_train_timesteps)

        v_tok_c = self.patchify_video(video_latent)
        a_tok_c = audio_latent[0] if audio_latent.ndim == 3 else audio_latent
        if precomputed_text_rows_cond is not None:
            t_rows_c = (
                precomputed_text_rows_cond[0]
                if (precomputed_text_rows_cond.ndim == 3 and precomputed_text_rows_cond.shape[0] == 1)
                else precomputed_text_rows_cond
            )
            n_txt_c = int(t_rows_c.shape[0])
            t_tok_c = None
        else:
            if text_embeds_cond is None:
                raise ValueError("Either text_embeds_cond or precomputed_text_rows_cond must be provided")
            t_tok_c = text_embeds_cond[0] if text_embeds_cond.ndim == 3 else text_embeds_cond
            n_txt_c = int(t_tok_c.shape[0])
        coords_c = build_coords_for_layout(layout, n_txt_c)

        v_lat_u = video_latent if video_latent_uncond is None else video_latent_uncond
        a_lat_u = audio_latent if audio_latent_uncond is None else audio_latent_uncond
        v_tok_u = v_tok_c if video_latent_uncond is None else self.patchify_video(v_lat_u)
        a_tok_u = a_tok_c if audio_latent_uncond is None else (a_lat_u[0] if a_lat_u.ndim == 3 else a_lat_u)
        if precomputed_text_rows_uncond is not None:
            t_rows_u = (
                precomputed_text_rows_uncond[0]
                if (precomputed_text_rows_uncond.ndim == 3 and precomputed_text_rows_uncond.shape[0] == 1)
                else precomputed_text_rows_uncond
            )
            n_txt_u = int(t_rows_u.shape[0])
            t_tok_u = None
        else:
            if text_embeds_uncond is None:
                raise ValueError("Either text_embeds_uncond or precomputed_text_rows_uncond must be provided")
            t_tok_u = text_embeds_uncond[0] if text_embeds_uncond.ndim == 3 else text_embeds_uncond
            n_txt_u = int(t_tok_u.shape[0])
        coords_u = coords_c if n_txt_u == n_txt_c else build_coords_for_layout(layout, n_txt_u)
        v_ft_u = video_frame_t_norm if video_frame_t_norm_uncond is None else video_frame_t_norm_uncond

        h_c, rope_c, disp_c, _, n_vid_c, n_aud_c = self._prepare_branch_inputs(
            v_tok_c,
            a_tok_c,
            t_tok_c,
            coords_c,
            t_norm=t_norm,
            precomputed_text_rows=precomputed_text_rows_cond,
            video_frame_t_norm=video_frame_t_norm,
            use_chunked_adapters=use_chunked_adapters,
            adapter_chunk_size=adapter_chunk_size,
            eval_per_layer=eval_per_layer,
        )
        h_u, rope_u, disp_u, _, n_vid_u, n_aud_u = self._prepare_branch_inputs(
            v_tok_u,
            a_tok_u,
            t_tok_u,
            coords_u,
            t_norm=t_norm,
            precomputed_text_rows=precomputed_text_rows_uncond,
            video_frame_t_norm=v_ft_u,
            use_chunked_adapters=use_chunked_adapters,
            adapter_chunk_size=adapter_chunk_size,
            eval_per_layer=eval_per_layer,
        )
        if n_txt_u == n_txt_c:
            rope_u = rope_c

        selector = self.sparse_selector if use_sparse else None
        for layer_idx in sorted(self.layers):
            layer = self.layers[layer_idx]
            h_c = layer(
                h_c,
                rope_c,
                disp_c,
                sparse_selector=selector,
                layout=layout,
                q_tile=q_tile,
                token_chunk=token_chunk,
            )
            if eval_per_layer:
                mx.eval(h_c)
            h_u = layer(
                h_u,
                rope_u,
                disp_u,
                sparse_selector=selector,
                layout=layout,
                q_tile=q_tile,
                token_chunk=token_chunk,
            )
            if eval_per_layer:
                mx.eval(h_u)

        v_out_c, a_out_c = self._postprocess_branch(
            h_c,
            disp_c,
            n_vid_c,
            n_aud_c,
            use_chunked_adapters=use_chunked_adapters,
            adapter_chunk_size=adapter_chunk_size,
        )
        v_out_u, a_out_u = self._postprocess_branch(
            h_u,
            disp_u,
            n_vid_u,
            n_aud_u,
            use_chunked_adapters=use_chunked_adapters,
            adapter_chunk_size=adapter_chunk_size,
        )

        pred_video_c = self.unpatchify_video(
            v_out_c, layout.num_frames_lat, layout.lat_h, layout.lat_w
        )
        pred_video_u = self.unpatchify_video(
            v_out_u, layout.num_frames_lat, layout.lat_h, layout.lat_w
        )
        return (pred_video_c, a_out_c[None, :, :]), (pred_video_u, a_out_u[None, :, :])

    @classmethod
    def expected_checkpoint_spec(cls, config: Magi2Config | None = None) -> dict[str, TensorSpec]:
        """Return exact expected checkpoint key -> TensorSpec across all 40 layers + adapters."""
        cfg = config or Magi2Config()
        dim = cfg.dim
        sd = cfg.stream_dim
        H = cfg.num_heads
        D = cfg.head_dim
        inter = cfg.dense_intermediate_dim
        shared_dim = cfg.shared_expert_dim
        n_mhc = cfg.n_mhc
        mhc_proj = cfg.mhc_proj_dim
        total_e = cfg.moe_num_heads * cfg.moe_experts_per_head
        d_head = cfg.moe_head_dim
        d_exp = cfg.moe_expert_dim

        specs: dict[str, TensorSpec] = {
            "pre_adapter.video_embedder.weight": TensorSpec((sd, cfg.video_latent_channels), "float32", "pre_adapter"),
            "pre_adapter.video_embedder.bias": TensorSpec((sd,), "float32", "pre_adapter"),
            "pre_adapter.audio_embedder.weight": TensorSpec((sd, cfg.audio_latent_channels), "float32", "pre_adapter"),
            "pre_adapter.audio_embedder.bias": TensorSpec((sd,), "float32", "pre_adapter"),
            "pre_adapter.text_embedder.weight": TensorSpec((sd, cfg.text_dim), "float32", "pre_adapter"),
            "pre_adapter.text_embedder.bias": TensorSpec((sd,), "float32", "pre_adapter"),
            "pre_adapter.rope.bands": TensorSpec((D // 8,), "float32", "pre_adapter"),
            "post_adapter.final_norm_video.weight": TensorSpec((sd,), "float32", "norms"),
            "post_adapter.final_norm_audio.weight": TensorSpec((sd,), "float32", "norms"),
            "post_adapter.final_linear_video.weight": TensorSpec((cfg.video_latent_channels, sd), "float32", "post_adapter"),
            "post_adapter.final_linear_audio.weight": TensorSpec((cfg.audio_latent_channels, sd), "float32", "post_adapter"),
        }

        for i in range(cfg.num_layers):
            p = f"block.layers.{i}"
            is_dense = cfg.is_dense_layer(i)
            nm = 3 if is_dense else 1
            hi_prec = i in (0, cfg.num_layers - 1)

            specs[f"{p}.attention.pre_norm.weight"] = TensorSpec((nm * dim,), "float32", "norms", high_precision_outlier=hi_prec)
            specs[f"{p}.attention.linear_g.weight"] = TensorSpec((nm * H, dim), "bfloat16", "other", high_precision_outlier=hi_prec)
            specs[f"{p}.attention.linear_qkv.weight"] = TensorSpec((nm * 3 * dim, dim), "bfloat16", "other", high_precision_outlier=hi_prec)
            specs[f"{p}.attention.linear_proj.weight"] = TensorSpec((nm * dim, dim), "bfloat16", "other", high_precision_outlier=hi_prec)
            specs[f"{p}.attention.q_norm.weight"] = TensorSpec((nm * D,), "float32", "norms", high_precision_outlier=hi_prec)
            specs[f"{p}.attention.k_norm.weight"] = TensorSpec((nm * D,), "float32", "norms", high_precision_outlier=hi_prec)
            specs[f"{p}.attention.sinks"] = TensorSpec((1, H), "float32", "other", high_precision_outlier=hi_prec)

            for branch in ("attn", "mlp"):
                specs[f"{p}.mhc_alpha_pre_{branch}"] = TensorSpec((1,), "float32", "mhc_hyperconn")
                specs[f"{p}.mhc_alpha_post_{branch}"] = TensorSpec((1,), "float32", "mhc_hyperconn")
                specs[f"{p}.mhc_alpha_res_{branch}"] = TensorSpec((1,), "float32", "mhc_hyperconn")
                specs[f"{p}.mhc_bias_pre_{branch}"] = TensorSpec((n_mhc,), "float32", "mhc_hyperconn")
                specs[f"{p}.mhc_bias_post_{branch}"] = TensorSpec((n_mhc,), "float32", "mhc_hyperconn")
                specs[f"{p}.mhc_bias_res_{branch}"] = TensorSpec((n_mhc, n_mhc), "float32", "mhc_hyperconn")
                specs[f"{p}.mhc_phi_fused_{branch}"] = TensorSpec((sd, mhc_proj), "float32", "mhc_hyperconn")
            specs[f"{p}.mhc_norm.weight"] = TensorSpec((nm * sd,), "float32", "mhc_hyperconn", high_precision_outlier=hi_prec)

            if is_dense:
                specs[f"{p}.mlp.pre_norm.weight"] = TensorSpec((3 * dim,), "float32", "norms", high_precision_outlier=hi_prec)
                specs[f"{p}.mlp.up_gate_proj.weight"] = TensorSpec((3 * 2 * inter, dim), "bfloat16", "dense_mlp", high_precision_outlier=hi_prec)
                specs[f"{p}.mlp.down_proj.weight"] = TensorSpec((3 * dim, inter), "bfloat16", "dense_mlp", high_precision_outlier=hi_prec)
            else:
                specs[f"{p}.mlp.pre_norm.weight"] = TensorSpec((3 * dim,), "float32", "norms")
                specs[f"{p}.mlp.split_linear.weight"] = TensorSpec((dim, dim), "bfloat16", "other")
                specs[f"{p}.mlp.merge_linear.weight"] = TensorSpec((dim, dim), "bfloat16", "other")
                specs[f"{p}.mlp.shared_expert_fc1.weight"] = TensorSpec((2 * shared_dim, dim), "bfloat16", "dense_mlp")
                specs[f"{p}.mlp.shared_expert_fc2.weight"] = TensorSpec((dim, shared_dim), "bfloat16", "dense_mlp")
                specs[f"{p}.mlp.modality_specific_shared_expert_fc1.weight"] = TensorSpec((3 * 2 * shared_dim, dim), "bfloat16", "dense_mlp")
                specs[f"{p}.mlp.modality_specific_shared_expert_fc2.weight"] = TensorSpec((3 * dim, shared_dim), "bfloat16", "dense_mlp")
                specs[f"{p}.mlp.moe_mlp.gate"] = TensorSpec((total_e, d_head), "float32", "moe_router")
                specs[f"{p}.mlp.moe_mlp.router.expert_bias"] = TensorSpec((total_e,), "float32", "moe_router")
                specs[f"{p}.mlp.moe_mlp.router.expert_bias_ema"] = TensorSpec((total_e,), "float32", "moe_router")

                for bank, out_f, in_f in (
                    ("W_gate", d_exp, d_head),
                    ("W_up", d_exp, d_head),
                    ("W_down", d_head, d_exp),
                ):
                    pr = ((out_f + 127) // 128) * 128
                    pc = (((in_f // cfg.nvfp4_group_size) + 3) // 4) * 4
                    specs[f"{p}.mlp.moe_mlp.{bank}.weight"] = TensorSpec((total_e, out_f, in_f // 2), "uint8", "routed_expert_weight", is_routed_expert=True)
                    specs[f"{p}.mlp.moe_mlp.{bank}.weight_scale"] = TensorSpec((total_e, pr, pc), "float8_e4m3fn", "routed_expert_weight_scale", is_routed_expert=True)
                    specs[f"{p}.mlp.moe_mlp.{bank}.weight_scale_2"] = TensorSpec((total_e,), "float32", "routed_expert_weight_scale_2", is_routed_expert=True)
                    specs[f"{p}.mlp.moe_mlp.{bank}.comfy_quant"] = TensorSpec((), "uint8", "routed_expert_comfy_quant", is_routed_expert=True)

        return specs

    @classmethod
    def random_synthetic(
        cls,
        config: Magi2Config,
        *,
        layer_indices: Sequence[int] | None = None,
        sparse_profile: BlockSparseProfile | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        seed: int = 0,
        lazy_empty: bool = False,
    ) -> "Magi2PreviewModel":
        """Build synthetic Magi2PreviewModel (or subset of layers for < 6 GiB mini-stack tests)."""
        indices = list(range(config.num_layers)) if layer_indices is None else list(layer_indices)
        pre = PreAdapter.random_synthetic(config, seed=seed, lazy_empty=lazy_empty)
        post = PostAdapter.random_synthetic(config, seed=seed + 1, lazy_empty=lazy_empty)
        layers: dict[int, Magi2BoundaryBlock | Magi2MoEBlock] = {}
        for idx in indices:
            if config.is_dense_layer(idx):
                layers[idx] = Magi2BoundaryBlock.random_synthetic(
                    config,
                    layer_idx=idx,
                    dtype=dtype,
                    seed=seed + 100 + idx * 10,
                    lazy_empty=lazy_empty,
                )
            else:
                layers[idx] = Magi2MoEBlock.random_synthetic(
                    config,
                    layer_idx=idx,
                    dtype=dtype,
                    seed=seed + 100 + idx * 10,
                    lazy_empty=lazy_empty,
                )
        return cls(
            config=config,
            pre_adapter=pre,
            layers=layers,
            post_adapter=post,
            sparse_profile=sparse_profile,
        )

    @classmethod
    def empty_for_load(
        cls,
        config: Magi2Config | None = None,
        *,
        layer_indices: Sequence[int] | None = None,
        sparse_profile: BlockSparseProfile | None = None,
        dtype: mx.Dtype = mx.bfloat16,
    ) -> "Magi2PreviewModel":
        """Build 0-GiB lazy skeleton model for streaming 40-layer checkpoint loading."""
        cfg = config or Magi2Config()
        return cls.random_synthetic(
            cfg,
            layer_indices=layer_indices,
            sparse_profile=sparse_profile,
            dtype=dtype,
            lazy_empty=True,
        )
