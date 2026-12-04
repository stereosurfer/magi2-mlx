"""Audio post-processing for MAGI-2 on MLX: 441/512 sinc resampling, adaptive volume scaling, and 20ms crossfade."""
from __future__ import annotations

import math
from typing import Any, Sequence

import mlx.core as mx
import numpy as np


def _resample_sinc_mlx(x: mx.array, new_length: int, axis: int = 0) -> mx.array:
    """Fourier-method sinc resample in pure MLX matching scipy.signal.resample."""
    if new_length <= 0:
        raise ValueError(f"new_length must be positive, got {new_length}")

    ndim = x.ndim
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError(f"axis {axis} out of bounds for array with {ndim} dims")

    moved = x if axis == ndim - 1 else mx.moveaxis(x, axis, -1)
    n_x = int(moved.shape[-1])
    if new_length == n_x:
        out = moved.astype(mx.float32)
        return out if axis == ndim - 1 else mx.moveaxis(out, -1, axis)

    s_fac = float(n_x) / float(new_length)
    m_min = min(new_length, n_x)
    m2 = m_min // 2 + 1

    spectrum = mx.fft.rfft(moved.astype(mx.float32), axis=-1)[..., :m2]
    if m_min % 2 == 0:
        # Match scipy.signal.resample unpaired Nyquist bin handling.
        nyq_idx = m_min // 2
        nyq_mask = mx.arange(m2) == nyq_idx
        factor = 2.0 if new_length < n_x else 0.5
        spectrum = mx.where(nyq_mask, spectrum * factor, spectrum)

    out_bins = new_length // 2 + 1
    if out_bins > m2:
        pad = mx.zeros(spectrum.shape[:-1] + (out_bins - m2,), dtype=spectrum.dtype)
        spectrum = mx.concatenate([spectrum, pad], axis=-1)

    resampled = mx.fft.irfft(spectrum / s_fac, n=new_length, axis=-1)
    return resampled if axis == ndim - 1 else mx.moveaxis(resampled, -1, axis)


def resample_audio_sinc(
    audio: np.ndarray | mx.array,
    time_stretching: float = 441.0 / 512.0,
    *,
    axis: int = 0,
    backend: str = "mlx",
) -> np.ndarray | mx.array:
    """Resample audio via Fourier sinc interpolation (default 441/512 = 44.1kHz / 51.2kHz).

    Matches ``upstream_ref/inference/pipeline/audio_decoder.py:resample_audio_sinc``:
    ``new_length = int(audio.shape[axis] * time_stretching)``.
    Returns an ``mx.array`` when given an ``mx.array`` and a ``float32`` ``np.ndarray``
    when given a NumPy array.
    """
    is_mx = isinstance(audio, mx.array)
    new_length = int(audio.shape[axis] * time_stretching)

    if backend == "scipy":
        from scipy.signal import resample

        arr_np = np.array(audio, copy=False) if is_mx else np.asarray(audio)
        out_np = resample(arr_np, new_length, axis=axis).astype(np.float32, copy=False)
        return mx.array(out_np) if is_mx else out_np

    if backend != "mlx":
        raise ValueError(f"Unsupported backend {backend!r}; expected 'mlx' or 'scipy'")

    x_mx = audio if is_mx else mx.array(np.asarray(audio))
    y_mx = _resample_sinc_mlx(x_mx, new_length=new_length, axis=axis)
    if is_mx:
        return y_mx
    mx.eval(y_mx)
    return np.array(y_mx, copy=False).astype(np.float32, copy=False)


def adaptive_volume_scaling(
    audio_samples: np.ndarray | mx.array,
    target_rms_db: float = -31.0,
    max_gain_db: float = 0.0,
) -> np.ndarray | mx.array:
    """Normalize RMS down to ``target_rms_db`` (capped by ``max_gain_db``) and prevent clipping."""
    is_mx = isinstance(audio_samples, mx.array)
    if is_mx:
        xf = audio_samples.astype(mx.float32)
        rms = float(mx.sqrt(mx.mean(xf * xf)).item())
        if rms < 1e-10:
            return audio_samples
        current_rms_db = 20.0 * math.log10(rms + 1e-10)
        actual_gain_db = min(target_rms_db - current_rms_db, max_gain_db)
        scaled = xf * (10.0 ** (actual_gain_db / 20.0))
        peak = float(mx.max(mx.abs(scaled)).item())
        if peak > 1.0:
            scaled = scaled / peak
        return scaled.astype(audio_samples.dtype)

    arr = np.asarray(audio_samples, dtype=np.float32)
    rms = float(np.sqrt(np.mean(arr**2)))
    if rms < 1e-10:
        return audio_samples
    current_rms_db = 20.0 * math.log10(rms + 1e-10)
    actual_gain_db = min(target_rms_db - current_rms_db, max_gain_db)
    scaled = arr * (10.0 ** (actual_gain_db / 20.0))
    peak = float(np.max(np.abs(scaled)))
    if peak > 1.0:
        scaled = scaled / peak
    return scaled.astype(np.asarray(audio_samples).dtype, copy=False)


def expected_audio_samples(
    total_frames: int,
    fps: float = 25.0,
    sample_rate: int = 44100,
) -> int:
    """Return exact video-aligned audio sample count for ``total_frames`` at ``fps``/``sample_rate``."""
    if total_frames < 0:
        raise ValueError("total_frames must be non-negative")
    if fps <= 0 or sample_rate <= 0:
        raise ValueError("fps and sample_rate must be positive")
    return int(round((float(total_frames) / float(fps)) * float(sample_rate)))


def raised_cosine_fade(samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fade_in, fade_out)`` of shape ``[1, samples]`` using a half-period raised cosine."""
    if samples <= 0:
        raise ValueError(f"samples must be positive, got {samples}")
    t = np.linspace(0.0, 1.0, samples, dtype=np.float64)[None, :]
    fade_in = 0.5 * (1.0 - np.cos(math.pi * t))
    return fade_in, 1.0 - fade_in


def _to_numpy_video(seg: mx.array | np.ndarray) -> tuple[np.ndarray, bool, Any]:
    if isinstance(seg, mx.array):
        mx.eval(seg)
        return np.array(seg, copy=False), True, seg.dtype
    arr = np.asarray(seg)
    return arr, False, arr.dtype


def _to_numpy_audio(
    wave: mx.array | np.ndarray,
    *,
    channel_first: bool = True,
) -> tuple[np.ndarray, bool, bool, Any]:
    is_mx = isinstance(wave, mx.array)
    if is_mx:
        mx.eval(wave)
        arr = np.array(wave, copy=False)
        orig_dtype = wave.dtype
    else:
        arr = np.asarray(wave)
        orig_dtype = arr.dtype

    was_3d = arr.ndim == 3
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError(f"Expected batch=1 for 3D audio tensor, got shape {arr.shape}")
        arr = arr[0]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D audio array, got shape {arr.shape}")

    if not channel_first:
        arr = arr.T
    return arr.astype(np.float64, copy=False), is_mx, was_3d, orig_dtype


def stitch_video_segments(
    segments: Sequence[mx.array | np.ndarray],
    *,
    skip_first: bool = True,
) -> mx.array | np.ndarray:
    """Concatenate ``[F, H, W, C]`` video segments, optionally dropping frame 0 of ``segments[1:]``."""
    if not segments:
        raise ValueError("At least one video segment is required")

    np_segs: list[np.ndarray] = []
    first_is_mx = False
    first_dtype: Any = None
    ref_spatial: tuple[int, ...] | None = None

    for idx, seg in enumerate(segments):
        arr, is_mx, orig_dtype = _to_numpy_video(seg)
        if idx == 0:
            first_is_mx = is_mx
            first_dtype = orig_dtype
        if arr.ndim != 4:
            raise ValueError(f"Segment {idx} must be 4D [F, H, W, C], got shape {arr.shape}")
        if ref_spatial is None:
            ref_spatial = arr.shape[1:]
        elif arr.shape[1:] != ref_spatial:
            raise ValueError(f"Segment {idx} spatial shape {arr.shape[1:]} != {ref_spatial}")
        if idx > 0 and skip_first:
            if arr.shape[0] < 2:
                raise ValueError(f"Segment {idx} needs >= 2 frames for skip_first=True, got {arr.shape[0]}")
            arr = arr[1:]
        np_segs.append(arr)

    merged = np.concatenate(np_segs, axis=0)
    if first_is_mx:
        return mx.array(np.ascontiguousarray(merged), dtype=first_dtype)
    return merged


def stitch_audio_segments(
    waveforms: Sequence[mx.array | np.ndarray],
    segment_frame_counts: Sequence[int],
    *,
    fps: float = 25.0,
    sample_rate: int = 44100,
    crossfade_ms: float = 20.0,
    skip_first: bool = True,
    channel_first: bool = True,
) -> mx.array | np.ndarray:
    """Stitch segment audio tracks with boundary 20 ms raised-cosine crossfade and A/V sample alignment.

    Pure NumPy/MLX implementation without PyTorch.
    When ``channel_first=True``, expects ``[C, L]`` or ``[1, C, L]``; when ``channel_first=False``,
    expects ``[L, C]`` or ``[1, L, C]``.
    """
    if not waveforms:
        raise ValueError("At least one audio waveform is required")
    if len(waveforms) != len(segment_frame_counts):
        raise ValueError("waveforms and segment_frame_counts must have the same length")
    if fps <= 0 or sample_rate <= 0:
        raise ValueError("fps and sample_rate must be positive")
    if crossfade_ms < 0:
        raise ValueError("crossfade_ms must be non-negative")

    parsed = [_to_numpy_audio(w, channel_first=channel_first) for w in waveforms]
    _, first_is_mx, first_was_3d, first_dtype = parsed[0]
    channels = parsed[0][0].shape[0]
    for idx, (arr, _, _, _) in enumerate(parsed):
        if arr.shape[0] != channels:
            raise ValueError(f"Waveform {idx} channel count {arr.shape[0]} != {channels}")

    cf_target = int(round((crossfade_ms / 1000.0) * float(sample_rate)))

    if not skip_first:
        out = parsed[0][0].copy()
        for idx in range(1, len(parsed)):
            nxt = parsed[idx][0]
            cf = min(cf_target, out.shape[1], nxt.shape[1])
            if cf > 0:
                fade_in, fade_out = raised_cosine_fade(cf)
                blended = out[:, -cf:] * fade_out + nxt[:, :cf] * fade_in
                out = np.concatenate([out[:, :-cf], blended, nxt[:, cf:]], axis=1)
            else:
                out = np.concatenate([out, nxt], axis=1)
    else:
        f0 = int(segment_frame_counts[0])
        if f0 <= 0:
            raise ValueError("First segment must have > 0 frames")
        cum_frames = f0
        seg0_target = expected_audio_samples(cum_frames, fps=fps, sample_rate=sample_rate)
        seg0 = parsed[0][0]
        if seg0.shape[1] >= seg0_target:
            out = seg0[:, :seg0_target].copy()
        else:
            pad = np.zeros((channels, seg0_target - seg0.shape[1]), dtype=np.float64)
            out = np.concatenate([seg0, pad], axis=1)

        skip_samples = expected_audio_samples(1, fps=fps, sample_rate=sample_rate)
        for idx in range(1, len(parsed)):
            f_i = int(segment_frame_counts[idx])
            if f_i < 2:
                raise ValueError(f"Segment {idx} needs >= 2 frames when skip_first=True, got {f_i}")
            prev_end = expected_audio_samples(cum_frames, fps=fps, sample_rate=sample_rate)
            cum_frames += f_i - 1
            next_end = expected_audio_samples(cum_frames, fps=fps, sample_rate=sample_rate)
            new_samples = next_end - prev_end

            nxt = parsed[idx][0]
            needed_len = skip_samples + new_samples
            if nxt.shape[1] < needed_len:
                pad = np.zeros((channels, needed_len - nxt.shape[1]), dtype=np.float64)
                nxt = np.concatenate([nxt, pad], axis=1)

            cf = min(cf_target, skip_samples, out.shape[1])
            if cf > 0:
                fade_in, fade_out = raised_cosine_fade(cf)
                blended = out[:, -cf:] * fade_out + nxt[:, skip_samples - cf : skip_samples] * fade_in
                out = np.concatenate([out[:, :-cf], blended, nxt[:, skip_samples:needed_len]], axis=1)
            else:
                out = np.concatenate([out, nxt[:, skip_samples:needed_len]], axis=1)

    if not channel_first:
        out = out.T
    if first_was_3d:
        out = out[None, :, :]
    if first_is_mx:
        return mx.array(np.ascontiguousarray(out), dtype=first_dtype)
    return out.astype(first_dtype, copy=False)


def stitch_av_segments(
    video_segments: Sequence[mx.array | np.ndarray],
    audio_segments: Sequence[mx.array | np.ndarray],
    *,
    fps: float = 25.0,
    sample_rate: int = 44100,
    crossfade_ms: float = 20.0,
    skip_first: bool = True,
    channel_first: bool = True,
) -> tuple[mx.array | np.ndarray, mx.array | np.ndarray, dict[str, Any]]:
    """Stitch paired ``[F, H, W, C]`` video and audio segments and return ``(video, audio, meta)``."""
    if len(video_segments) != len(audio_segments):
        raise ValueError("video_segments and audio_segments must have the same length")

    frame_counts = [int(seg.shape[0]) for seg in video_segments]
    video = stitch_video_segments(video_segments, skip_first=skip_first)
    audio = stitch_audio_segments(
        audio_segments,
        frame_counts,
        fps=fps,
        sample_rate=sample_rate,
        crossfade_ms=crossfade_ms,
        skip_first=skip_first,
        channel_first=channel_first,
    )
    total_frames = int(video.shape[0])
    actual_samples = int(audio.shape[-1] if channel_first else audio.shape[-2])
    meta = {
        "segment_frame_counts": frame_counts,
        "skip_first": bool(skip_first),
        "total_frames": total_frames,
        "fps": float(fps),
        "sample_rate": int(sample_rate),
        "crossfade_ms": float(crossfade_ms),
        "crossfade_samples": int(round((crossfade_ms / 1000.0) * float(sample_rate))),
        "audio_samples": actual_samples,
        "expected_audio_samples": (
            expected_audio_samples(total_frames, fps=fps, sample_rate=sample_rate)
            if skip_first
            else actual_samples
        ),
    }
    return video, audio, meta
