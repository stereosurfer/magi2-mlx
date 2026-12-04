"""MAGI-2 Preview Image-to-Video (I2V) first-frame conditioning for MLX.

Verified against ``upstream_ref/inference/``:
  1. Image preprocessing (``pipeline/inference_engine.py:resizepad`` and
     ``utils/diffusers_compat.py:VideoProcessor``):
     - EXIF transpose + RGB conversion (``load_image``).
     - Aspect-preserving ``resizepad`` (Lanczos resize + centered paste onto
       white ``(255, 255, 255)`` canvas) and floor alignment to a multiple of
       spatial VAE stride ``16`` (``2 * vae_stride[1] = 32`` in ``VideoProcessor``
       when encoding ref images; underlying Wan 2.2 VAE spatial stride is ``16``).
     - Scaling ``[0, 255] -> [-1.0, 1.0]`` with shape ``[1, 3, 1, H, W]``.
  2. Wan 2.2 VAE latent normalization (``model/vae2_2.py:Wan2_2_VAE``):
     - ``(mu - WAN22_LATENT_MEAN) / WAN22_LATENT_STD`` over 48 latent channels,
       giving ``[1, 48, 1, H // 16, W // 16]``.
  3. Timestep & CFG conditioning (``pipeline/sampler.py``,
     ``pipeline/preview_data_proxy.py``, ``common/magi2_config.py``):
     - Per-token/per-frame video timesteps ``per_token_video_t`` feed
       ``sinusoidal_embedding_1d(64, ...)`` in ``PreAdapter`` channels ``0..64``.
     - Clean conditioning frame (frame 0) is pinned at ``t = 0.0`` while
       noisy generated frames ``1..T-1`` use normalized noise level ``t_norm``.
     - ``lock_uncond=True`` (matching upstream ``use_ref_for_uncond`` behavior)
       keeps the clean frame-0 conditioning in the unconditional CFG branch so
       guidance steers prompt/motion rather than dropping image fidelity.
     - After each multistep sampler update, frame 0 of the latent (and
       optionally velocity) is clamped back to clean ``img_latent`` to prevent
       UniPC predictor/corrector numerical drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

from magi2_vae_mlx.turbo_vaed import WAN22_LATENT_MEAN, WAN22_LATENT_STD

from .config import TokenLayout


def _align_floor(value: int, stride: int) -> int:
    if value < stride:
        return stride
    return value - (value % stride)


@dataclass(frozen=True)
class I2VSpec:
    """Configuration for first-frame Image-to-Video (I2V) conditioning."""

    height: int = 256
    width: int = 448
    stride: int = 16
    num_channels: int = 48
    resize_mode: Literal["resizepad", "cover_crop", "stretch"] = "resizepad"
    pad_rgb: tuple[int, int, int] = (255, 255, 255)
    lock_uncond: bool = True
    frame_idx: int = 0
    clean_t_norm: float = 0.0

    def __post_init__(self) -> None:
        if self.stride <= 0:
            raise ValueError(f"stride must be positive, got {self.stride}")
        if self.height <= 0 or self.width <= 0:
            raise ValueError(f"Expected positive height/width, got {(self.height, self.width)}")
        if self.num_channels <= 0:
            raise ValueError(f"num_channels must be positive, got {self.num_channels}")
        if self.frame_idx < 0:
            raise ValueError(f"frame_idx must be non-negative, got {self.frame_idx}")
        if self.resize_mode not in ("resizepad", "cover_crop", "stretch"):
            raise ValueError(f"Unsupported resize_mode: {self.resize_mode!r}")

    @property
    def aligned_height(self) -> int:
        return _align_floor(int(self.height), int(self.stride))

    @property
    def aligned_width(self) -> int:
        return _align_floor(int(self.width), int(self.stride))

    @property
    def lat_h(self) -> int:
        return self.aligned_height // self.stride

    @property
    def lat_w(self) -> int:
        return self.aligned_width // self.stride

    @classmethod
    def from_layout(
        cls,
        layout: TokenLayout,
        *,
        stride: int = 16,
        lock_uncond: bool = True,
        resize_mode: Literal["resizepad", "cover_crop", "stretch"] = "resizepad",
    ) -> "I2VSpec":
        """Build an ``I2VSpec`` matching a ``TokenLayout`` spatial resolution."""
        return cls(
            height=layout.lat_h * stride,
            width=layout.lat_w * stride,
            stride=stride,
            lock_uncond=lock_uncond,
            resize_mode=resize_mode,
        )


def normalize_wan22_latent(
    latent: mx.array,
    *,
    mean: Sequence[float] = WAN22_LATENT_MEAN,
    std: Sequence[float] = WAN22_LATENT_STD,
) -> mx.array:
    """Apply Wan 2.2 per-channel latent normalization ``(z - mean) / std``."""
    m = mx.array(mean, dtype=mx.float32)
    s = mx.array(std, dtype=mx.float32)
    if latent.ndim == 5:
        shape = (1, -1, 1, 1, 1)
    elif latent.ndim == 4:
        shape = (-1, 1, 1, 1)
    else:
        raise ValueError(f"Expected 4D [C,T,H,W] or 5D [B,C,T,H,W] latent, got {latent.shape}")
    out = (latent.astype(mx.float32) - m.reshape(shape)) / s.reshape(shape)
    return out if latent.dtype == mx.float32 else out.astype(latent.dtype)


def denormalize_wan22_latent(
    latent: mx.array,
    *,
    mean: Sequence[float] = WAN22_LATENT_MEAN,
    std: Sequence[float] = WAN22_LATENT_STD,
) -> mx.array:
    """Invert Wan 2.2 per-channel latent normalization ``z * std + mean``."""
    m = mx.array(mean, dtype=mx.float32)
    s = mx.array(std, dtype=mx.float32)
    if latent.ndim == 5:
        shape = (1, -1, 1, 1, 1)
    elif latent.ndim == 4:
        shape = (-1, 1, 1, 1)
    else:
        raise ValueError(f"Expected 4D [C,T,H,W] or 5D [B,C,T,H,W] latent, got {latent.shape}")
    out = latent.astype(mx.float32) * s.reshape(shape) + m.reshape(shape)
    return out if latent.dtype == mx.float32 else out.astype(latent.dtype)


def _to_pil_rgb(image: str | Path | Image.Image | np.ndarray | mx.array) -> Image.Image:
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")

    arr = np.asarray(image, dtype=np.float32) if isinstance(image, mx.array) else np.asarray(image)
    if arr.ndim == 5 and arr.shape[0] == 1 and arr.shape[2] == 1:
        arr = arr[0, :, 0, :, :].transpose(1, 2, 0)
    elif arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[1] in (1, 3, 4):
        arr = arr[0].transpose(1, 2, 0)
    elif arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    elif arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = arr.transpose(1, 2, 0)

    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"Unsupported image shape for I2V preprocessing: {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        vmin, vmax = float(arr.min()), float(arr.max())
        if vmin < 0.0:
            arr_u8 = np.clip((arr + 1.0) * 127.5, 0.0, 255.0).round().astype(np.uint8)
        elif vmax <= 1.0:
            arr_u8 = np.clip(arr * 255.0, 0.0, 255.0).round().astype(np.uint8)
        else:
            arr_u8 = np.clip(arr, 0.0, 255.0).round().astype(np.uint8)
    else:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr_u8, mode="RGB")


def _resize_pil_image(
    pil_img: Image.Image,
    th: int,
    tw: int,
    *,
    mode: Literal["resizepad", "cover_crop", "stretch"],
    pad_rgb: tuple[int, int, int],
) -> Image.Image:
    w, h = pil_img.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions {(w, h)}")
    if (w, h) == (tw, th):
        return pil_img.convert("RGB")
    rgb = pil_img.convert("RGB")
    if mode == "stretch":
        return rgb.resize((tw, th), resample=Image.Resampling.LANCZOS)
    if mode == "resizepad":
        scale = min(tw / w, th / h)
        target_w = max(1, int(round(w * scale)))
        target_h = max(1, int(round(h * scale)))
        resized = rgb.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (tw, th), pad_rgb)
        canvas.paste(resized, ((tw - target_w) // 2, (th - target_h) // 2))
        return canvas
    if mode == "cover_crop":
        scale = max(tw / w, th / h)
        target_w = max(tw, int(round(w * scale)))
        target_h = max(th, int(round(h * scale)))
        resized = rgb.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        left = (target_w - tw) // 2
        top = (target_h - th) // 2
        return resized.crop((left, top, left + tw, top + th))
    raise ValueError(f"Unsupported resize_mode: {mode!r}")


def _replace_temporal_frame(
    tensor_5d: mx.array,
    frame_5d: mx.array,
    frame_idx: int,
) -> mx.array:
    """Return a copy of ``tensor_5d`` [B, C, T, H, W] with frame ``frame_idx`` replaced."""
    T = int(tensor_5d.shape[2])
    if frame_idx < 0 or frame_idx >= T:
        raise ValueError(f"frame_idx={frame_idx} out of range for temporal length T={T}")
    if T == 1:
        return frame_5d
    parts: list[mx.array] = []
    if frame_idx > 0:
        parts.append(tensor_5d[:, :, :frame_idx, :, :])
    parts.append(frame_5d)
    if frame_idx + 1 < T:
        parts.append(tensor_5d[:, :, frame_idx + 1 :, :, :])
    return mx.concatenate(parts, axis=2)


class I2VConditioner:
    """First-frame Image-to-Video conditioner matching MAGI-2 Preview conventions."""

    def __init__(
        self,
        spec: I2VSpec | None = None,
        *,
        layout: TokenLayout | None = None,
    ) -> None:
        if spec is not None:
            self.spec = spec
        elif layout is not None:
            self.spec = I2VSpec.from_layout(layout)
        else:
            self.spec = I2VSpec()

    def prepare_first_frame_image(
        self,
        image: str | Path | Image.Image | np.ndarray | mx.array,
        *,
        target_height: int | None = None,
        target_width: int | None = None,
        resize_mode: Literal["resizepad", "cover_crop", "stretch"] | None = None,
    ) -> mx.array:
        """Prepare an RGB image into ``[1, 3, 1, H, W]`` float32 in ``[-1, 1]`` aligned to stride-16."""
        raw_h = self.spec.height if target_height is None else int(target_height)
        raw_w = self.spec.width if target_width is None else int(target_width)
        th = _align_floor(raw_h, self.spec.stride)
        tw = _align_floor(raw_w, self.spec.stride)

        # Preserve exact float [-1, 1] tensors that already match the target aligned shape.
        if isinstance(image, (mx.array, np.ndarray)):
            arr_np = np.asarray(image)
            if (
                np.issubdtype(arr_np.dtype, np.floating)
                and arr_np.shape == (1, 3, 1, th, tw)
                and float(arr_np.min()) >= -1.0001
                and float(arr_np.max()) <= 1.0001
            ):
                return mx.array(arr_np.astype(np.float32, copy=False), dtype=mx.float32)

        pil_img = _to_pil_rgb(image)
        mode = self.spec.resize_mode if resize_mode is None else resize_mode
        fitted = _resize_pil_image(pil_img, th, tw, mode=mode, pad_rgb=self.spec.pad_rgb)
        arr = np.asarray(fitted, dtype=np.float32) / 255.0  # [H, W, 3]
        tensor = 2.0 * arr.transpose(2, 0, 1)[None, :, None, :, :] - 1.0
        return mx.array(np.ascontiguousarray(tensor, dtype=np.float32), dtype=mx.float32)

    def _canonicalize_frame_latent(
        self,
        img_latent: mx.array,
        *,
        target_c: int,
        target_h: int,
        target_w: int,
        normalize: bool = False,
        target_dtype: mx.Dtype | None = None,
    ) -> mx.array:
        lat = img_latent
        if lat.ndim == 3:
            lat = lat[None, :, None, :, :]
        elif lat.ndim == 4:
            if lat.shape[1] == 1 and lat.shape[0] == target_c:
                lat = lat[None, :, :, :, :]
            else:
                lat = lat[:, :, None, :, :]
        elif lat.ndim != 5:
            raise ValueError(f"Expected 3D/4D/5D img_latent, got shape {img_latent.shape}")

        if lat.shape != (1, target_c, 1, target_h, target_w):
            raise ValueError(
                f"Expected img_latent shape {(1, target_c, 1, target_h, target_w)}, "
                f"got {lat.shape}"
            )
        if normalize:
            lat = normalize_wan22_latent(lat)
        if target_dtype is not None and lat.dtype != target_dtype:
            lat = lat.astype(target_dtype)
        return lat

    def inject_first_frame_latent(
        self,
        video_latent: mx.array,
        img_latent: mx.array,
        *,
        frame_idx: int | None = None,
        normalize: bool = False,
    ) -> mx.array:
        """Write clean encoded ``img_latent`` ``[1, 48, 1, H, W]`` into frame ``frame_idx``."""
        if video_latent.ndim != 5 or video_latent.shape[0] != 1:
            raise ValueError(f"Expected video_latent [1, C, T, H, W], got {video_latent.shape}")
        _, C, _, H, W = video_latent.shape
        idx = self.spec.frame_idx if frame_idx is None else int(frame_idx)
        frame = self._canonicalize_frame_latent(
            img_latent,
            target_c=C,
            target_h=H,
            target_w=W,
            normalize=normalize,
            target_dtype=video_latent.dtype,
        )
        return _replace_temporal_frame(video_latent, frame, idx)

    def build_frame_timesteps(
        self,
        num_frames: int,
        t_norm: float | mx.array,
        *,
        is_uncond: bool = False,
        frame_idx: int | None = None,
        dtype: mx.Dtype = mx.float32,
    ) -> mx.array:
        """Build per-frame normalized timesteps ``[T]`` with frame 0 pinned to ``0.0``."""
        T = int(num_frames)
        if T <= 0:
            raise ValueError(f"num_frames must be positive, got {num_frames}")
        t_val = float(t_norm.item()) if isinstance(t_norm, mx.array) else float(t_norm)
        arr = np.full((T,), t_val, dtype=np.float32)
        if (not is_uncond) or self.spec.lock_uncond:
            idx = self.spec.frame_idx if frame_idx is None else int(frame_idx)
            if idx < 0 or idx >= T:
                raise ValueError(f"frame_idx={idx} out of range for num_frames={T}")
            arr[idx] = float(self.spec.clean_t_norm)
        return mx.array(arr, dtype=dtype)

    def clamp_after_step(
        self,
        sample: mx.array,
        img_latent: mx.array,
        *,
        pred_velocity: mx.array | None = None,
        frame_idx: int | None = None,
        lock_branch: bool = True,
        normalize: bool = False,
    ) -> mx.array | tuple[mx.array, mx.array]:
        """Re-clamp conditioning frame after each sampler step to prevent UniPC drift."""
        if not lock_branch:
            return sample if pred_velocity is None else (sample, pred_velocity)
        clamped_sample = self.inject_first_frame_latent(
            sample,
            img_latent,
            frame_idx=frame_idx,
            normalize=normalize,
        )
        if pred_velocity is None:
            return clamped_sample
        if pred_velocity.shape != sample.shape:
            raise ValueError(
                f"Expected pred_velocity shape {sample.shape}, got {pred_velocity.shape}"
            )
        idx = self.spec.frame_idx if frame_idx is None else int(frame_idx)
        zero_frame = mx.zeros(
            (1, sample.shape[1], 1, sample.shape[3], sample.shape[4]),
            dtype=pred_velocity.dtype,
        )
        clamped_vel = _replace_temporal_frame(pred_velocity, zero_frame, idx)
        return clamped_sample, clamped_vel


__all__ = [
    "I2VSpec",
    "I2VConditioner",
    "normalize_wan22_latent",
    "denormalize_wan22_latent",
]
