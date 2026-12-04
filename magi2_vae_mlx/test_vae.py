"""M5 Max GPU unit tests & benchmarks for magi2_vae_mlx."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from safetensors import safe_open

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from magi2_vae_mlx import (
    AudioVAE,
    AudioVAEConfig,
    SnakeBeta,
    TurboVAED,
    TurboVAEDConfig,
    TurboVAEDCausalConv3d,
    WanResample,
    adaptive_volume_scaling,
    convert_oobleck_state_dict,
    convert_turbo_vaed_state_dict,
    expected_audio_samples,
    load_audio_vae_weights,
    load_turbo_vaed_weights,
    raised_cosine_fade,
    resample_audio_sinc,
    stitch_av_segments,
    turbo_unpatchify_ndhwc,
)

GOLDEN_DIR = Path(os.environ.get("MAGI2_GOLDEN_DIR", str(Path(__file__).resolve().parent.parent / "golden_ref")))
VAE_REF_PATH = GOLDEN_DIR / "vae_golden_ref.safetensors"
PART_C_META_PATH = GOLDEN_DIR / "part_c_meta.json"
PEAK_MEM_LIMIT_GIB = 4.0


def _check_peak_mem(tag: str) -> float:
    peak_gib = mx.get_peak_memory() / (1024**3)
    assert peak_gib < PEAK_MEM_LIMIT_GIB, (
        f"{tag} peak memory {peak_gib:.3f} GiB >= {PEAK_MEM_LIMIT_GIB} GiB"
    )
    return peak_gib


def _init_small_weights(model: nn.Module, *, scale: float = 0.02, dtype: mx.Dtype = mx.float32, seed: int = 42) -> None:
    rng = np.random.RandomState(seed)
    updates: list[tuple[str, mx.array]] = []
    for k, v in tree_flatten(model.parameters()):
        if k.endswith(".bias") or k.endswith(".alpha") or k.endswith(".beta"):
            arr = np.zeros(v.shape, dtype=np.float32)
        elif k.endswith(".weight") and v.ndim >= 2:
            fan_in = int(np.prod(v.shape[1:]))
            std = scale / np.sqrt(max(fan_in, 1))
            arr = rng.randn(*v.shape).astype(np.float32) * std
        else:
            arr = np.ones(v.shape, dtype=np.float32)
        updates.append((k, mx.array(arr, dtype=dtype)))
    model.update(tree_unflatten(updates))
    mx.eval(model.parameters())


def test_audio_resample_golden_and_crossfade() -> dict[str, object]:
    mx.reset_peak_memory()
    with PART_C_META_PATH.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    with safe_open(str(VAE_REF_PATH), framework="numpy") as f:
        wav_raw = f.get_tensor("audio_wav_raw_f16")

    assert tuple(wav_raw.shape) == (1, 2, 512000), wav_raw.shape
    aud_np_raw = wav_raw.squeeze(0).T  # [512000, 2] matching part_c_vae.py

    # SciPy reference
    resamp_scipy = resample_audio_sinc(aud_np_raw, 441.0 / 512.0, backend="scipy")
    assert tuple(resamp_scipy.shape) == (441000, 2)

    # Pure MLX GPU sinc resample (warm + timed)
    aud_mx_raw = mx.array(aud_np_raw)
    mx.eval(aud_mx_raw)
    _ = resample_audio_sinc(aud_mx_raw, 441.0 / 512.0, backend="mlx")
    mx.eval(_)
    mx.synchronize()

    t0 = time.perf_counter()
    resamp_mlx = resample_audio_sinc(aud_mx_raw, 441.0 / 512.0, backend="mlx")
    mx.eval(resamp_mlx)
    mx.synchronize()
    resample_ms = (time.perf_counter() - t0) * 1000.0

    assert tuple(resamp_mlx.shape) == (441000, 2)
    assert bool(mx.all(mx.isfinite(resamp_mlx)).item())

    resamp_mlx_np = np.array(resamp_mlx, copy=False)
    rms_mlx = float(np.sqrt(np.mean(resamp_mlx_np.astype(np.float64) ** 2)))
    rms_scipy = float(np.sqrt(np.mean(resamp_scipy.astype(np.float64) ** 2)))
    ref_rms = float(meta["audio_resampled_rms"])
    rms_err = abs(rms_mlx - ref_rms)
    max_abs_vs_scipy = float(np.max(np.abs(resamp_mlx_np - resamp_scipy)))

    assert rms_err < 1e-5, f"audio_resampled_rms {rms_mlx:.6f} vs {ref_rms:.6f} err={rms_err}"
    assert max_abs_vs_scipy < 1e-5, f"mlx vs scipy resample max_abs_diff={max_abs_vs_scipy}"

    # Adaptive volume scaling parity
    scaled_np = adaptive_volume_scaling(resamp_mlx_np, target_rms_db=-31.0, max_gain_db=0.0)
    scaled_mx = adaptive_volume_scaling(resamp_mlx, target_rms_db=-31.0, max_gain_db=0.0)
    mx.eval(scaled_mx)
    assert np.max(np.abs(np.array(scaled_mx, copy=False) - scaled_np)) < 1e-6

    # 20ms raised-cosine crossfade + A/V sample alignment
    cf_samples = int(round((20.0 / 1000.0) * 44100))
    assert cf_samples == 882
    fade_in, fade_out = raised_cosine_fade(cf_samples)
    assert fade_in.shape == (1, 882)
    assert abs(float(fade_in[0, 0]) - 0.0) < 1e-12
    assert abs(float(fade_in[0, -1]) - 1.0) < 1e-12
    assert float(np.max(np.abs(fade_in + fade_out - 1.0))) < 1e-12

    assert expected_audio_samples(250, fps=25.0, sample_rate=44100) == 441000
    assert expected_audio_samples(240, fps=24.0, sample_rate=32000) == 320000

    # Constant-level stitch test across 2 segments (125 frames each -> 249 merged frames)
    seg_frames = 125
    seg_samples = expected_audio_samples(seg_frames, fps=25.0, sample_rate=44100)
    v0 = mx.ones((seg_frames, 32, 32, 3), dtype=mx.float32) * 0.25
    v1 = mx.ones((seg_frames, 32, 32, 3), dtype=mx.float32) * 0.75
    a0 = mx.ones((1, 2, seg_samples), dtype=mx.float32) * 0.5
    a1 = mx.ones((1, 2, seg_samples), dtype=mx.float32) * 0.5
    v_stitched, a_stitched, st_meta = stitch_av_segments(
        [v0, v1], [a0, a1], fps=25.0, sample_rate=44100, crossfade_ms=20.0, skip_first=True
    )
    mx.eval(v_stitched, a_stitched)
    assert v_stitched.shape == (249, 32, 32, 3)
    assert st_meta["audio_samples"] == st_meta["expected_audio_samples"]
    assert float(mx.max(mx.abs(a_stitched - 0.5)).item()) < 1e-6

    peak_gib = _check_peak_mem("test_audio_resample_golden_and_crossfade")
    mx.clear_cache()
    return {
        "resampled_shape": list(resamp_mlx.shape),
        "audio_resampled_rms": round(rms_mlx, 6),
        "scipy_rms": round(rms_scipy, 6),
        "rms_abs_err_vs_meta": round(rms_err, 8),
        "max_abs_vs_scipy": float(f"{max_abs_vs_scipy:.3e}"),
        "mlx_resample_ms": round(resample_ms, 2),
        "stitched_frames": int(v_stitched.shape[0]),
        "stitched_audio_samples": int(st_meta["audio_samples"]),
        "crossfade_samples_44k": cf_samples,
        "peak_gib": round(peak_gib, 4),
    }


def test_turbo_vaed_math_and_forward() -> dict[str, object]:
    mx.reset_peak_memory()

    # 1. Exact unpatchify parity vs PyTorch lines 100-104 reference
    rng = np.random.RandomState(123)
    x_ncdhw = rng.randn(1, 3 * 4, 2, 4, 6).astype(np.float32)
    b, cp, f, h, w = x_ncdhw.shape
    ref_unpatch = (
        x_ncdhw.reshape(b, 3, 2, 2, f, h, w)
        .transpose(0, 1, 4, 5, 3, 6, 2)
        .reshape(b, 3, f, h * 2, w * 2)
    )
    x_ndhwc = mx.array(np.transpose(x_ncdhw, (0, 2, 3, 4, 1)))
    out_unpatch = turbo_unpatchify_ndhwc(x_ndhwc, patch_size=2)
    mx.eval(out_unpatch)
    out_ncdhw = np.transpose(np.array(out_unpatch, copy=False), (0, 4, 1, 2, 3))
    unpatch_diff = float(np.max(np.abs(out_ncdhw - ref_unpatch)))
    assert unpatch_diff == 0.0, f"unpatchify mismatch {unpatch_diff}"

    # 2. Synthetic Conv3d + WanResample PyTorch->MLX weight conversion & numerical parity
    c3 = TurboVAEDCausalConv3d(4, 6, kernel_size=(3, 3, 3), is_causal=False)
    w_pt = rng.randn(6, 4, 3, 3, 3).astype(np.float32) * 0.1
    b_pt = rng.randn(6).astype(np.float32) * 0.05
    conv_dict = convert_turbo_vaed_state_dict({"conv.weight": w_pt, "conv.bias": b_pt})
    assert tuple(conv_dict["decoder.conv.weight"].shape) == (6, 3, 3, 3, 4)
    c3.conv.weight = conv_dict["decoder.conv.weight"]
    c3.conv.bias = conv_dict["decoder.conv.bias"]

    x_t = rng.randn(1, 4, 3, 4, 4).astype(np.float32)
    y_mlx_c3 = c3(mx.array(np.transpose(x_t, (0, 2, 3, 4, 1))))
    mx.eval(y_mlx_c3)
    # NumPy exact Conv3d reference (replicate pad T by 1, zero pad HW by 1)
    x_rep = np.concatenate([x_t[:, :, :1], x_t, x_t[:, :, -1:]], axis=2)
    x_pad = np.pad(x_rep, ((0, 0), (0, 0), (0, 0), (1, 1), (1, 1)))
    y_ref_c3 = np.zeros((1, 6, 3, 4, 4), dtype=np.float32)
    for t in range(3):
        for hh in range(4):
            for ww in range(4):
                patch = x_pad[:, :, t : t + 3, hh : hh + 3, ww : ww + 3]
                y_ref_c3[:, :, t, hh, ww] = np.tensordot(patch, w_pt, axes=([1, 2, 3, 4], [1, 2, 3, 4])) + b_pt
    c3_diff = float(np.max(np.abs(np.transpose(np.array(y_mlx_c3), (0, 4, 1, 2, 3)) - y_ref_c3)))
    assert c3_diff < 1e-5, f"CausalConv3d diff={c3_diff}"

    # 2b. WanResample upsample3d parity vs exact PyTorch rearrange + nearest-2x + Conv2d reference
    wr = WanResample(dim=4, mode="upsample3d", upsample_out_dim=2)
    wt_pt = rng.randn(8, 4, 3, 1, 1).astype(np.float32) * 0.1
    bt_pt = rng.randn(8).astype(np.float32) * 0.05
    w2_pt = rng.randn(2, 4, 3, 3).astype(np.float32) * 0.1
    b2_pt = rng.randn(2).astype(np.float32) * 0.05
    wr_conv = convert_turbo_vaed_state_dict(
        {
            "time_conv.conv.weight": wt_pt,
            "time_conv.conv.bias": bt_pt,
            "resample.1.weight": w2_pt,
            "resample.1.bias": b2_pt,
        }
    )
    wr.time_conv.conv.weight = wr_conv["decoder.time_conv.conv.weight"]
    wr.time_conv.conv.bias = wr_conv["decoder.time_conv.conv.bias"]
    wr.resample[1].weight = wr_conv["decoder.resample.1.weight"]
    wr.resample[1].bias = wr_conv["decoder.resample.1.bias"]
    y_wr_mlx = wr(mx.array(np.transpose(x_t, (0, 2, 3, 4, 1))), is_first_chunk=True)
    mx.eval(y_wr_mlx)
    # NumPy exact reference
    x_rep_t = np.concatenate([x_t[:, :, :1], x_t, x_t[:, :, -1:]], axis=2)
    yt = np.zeros((1, 8, 3, 4, 4), dtype=np.float32)
    for t in range(3):
        yt[:, :, t] = (
            np.einsum("bcthw,oct->bohw", x_rep_t[:, :, t : t + 3, :, :], wt_pt[:, :, :, 0, 0])
            + bt_pt[None, :, None, None]
        )
    yt = yt.reshape(1, 2, 4, 3, 4, 4).transpose(0, 2, 3, 1, 4, 5).reshape(1, 4, 6, 4, 4)[:, :, 1:]  # [1, 4, 5, 4, 4]
    yt_up = np.repeat(np.repeat(yt, 2, axis=3), 2, axis=4)  # [1, 4, 5, 8, 8]
    yt_pad = np.pad(yt_up, ((0, 0), (0, 0), (0, 0), (1, 1), (1, 1)))
    y_wr_ref = np.zeros((1, 2, 5, 8, 8), dtype=np.float32)
    for t in range(5):
        for hh in range(8):
            for ww in range(8):
                y_wr_ref[:, :, t, hh, ww] = np.tensordot(
                    yt_pad[:, :, t, hh : hh + 3, ww : ww + 3], w2_pt, axes=([1, 2, 3], [1, 2, 3])
                ) + b2_pt
    wr_diff = float(np.max(np.abs(np.transpose(np.array(y_wr_mlx), (0, 4, 1, 2, 3)) - y_wr_ref)))
    assert wr_diff < 1e-5, f"WanResample upsample3d diff={wr_diff}"

    # 3. Full TurboVAED (TurboV3-Wan22-TinyShallow_7_7) weight-mapper roundtrip + forward on golden z_vid_f32
    cfg = TurboVAEDConfig.tiny_shallow_7_7()
    model = TurboVAED(cfg)
    _init_small_weights(model, scale=0.02, dtype=mx.bfloat16, seed=7)

    # Roundtrip every expected parameter through PyTorch layout -> MLX converter -> strict load
    pt_fake_sd: dict[str, np.ndarray] = {}
    for k, v in tree_flatten(model.parameters()):
        arr = np.array(v.astype(mx.float32), copy=False)
        if arr.ndim == 5:
            arr = np.transpose(arr, (0, 4, 1, 2, 3))  # [Cout, kT, kH, kW, Cin] -> [Cout, Cin, kT, kH, kW]
        elif arr.ndim == 4:
            arr = np.transpose(arr, (0, 3, 1, 2))  # [Cout, kH, kW, Cin] -> [Cout, Cin, kH, kW]
        pt_fake_sd[f"module.{k}"] = arr
    # Inject training-only alignment keys that must be ignored
    pt_fake_sd["module.aligned_feature_projection.0.weight"] = np.zeros((16, 16, 1, 1, 1), dtype=np.float32)

    loaded, missing, unexpected = load_turbo_vaed_weights(
        model, {"ema_state_dict": pt_fake_sd}, dtype=mx.bfloat16, strict=True
    )
    assert len(missing) == 0 and len(unexpected) == 0 and len(loaded) > 0

    with safe_open(str(VAE_REF_PATH), framework="numpy") as f:
        z_vid_np = f.get_tensor("z_vid_f32")
    assert tuple(z_vid_np.shape) == (1, 48, 3, 16, 28)
    z_vid_bf16 = mx.array(z_vid_np, dtype=mx.bfloat16)
    mx.eval(z_vid_bf16)

    # Warmup
    out_warm = model.decode(z_vid_bf16)
    mx.eval(out_warm)
    mx.synchronize()

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    vid_out = model.decode(z_vid_bf16)
    mx.eval(vid_out)
    mx.synchronize()
    turbo_ms = (time.perf_counter() - t0) * 1000.0
    turbo_peak_gib = _check_peak_mem("test_turbo_vaed_forward")

    assert tuple(vid_out.shape) == (1, 3, 9, 256, 448), vid_out.shape
    assert bool(mx.all(mx.isfinite(vid_out)).item()), "TurboVAED output contains NaN/Inf"

    # Multi-chunk sliding window check (9 latent frames -> first=7, step=7, padded=14 -> 33 pixel frames)
    z_multi = mx.random.normal((1, 48, 9, 8, 14), dtype=mx.bfloat16) * 0.2
    out_multi = model.decode(z_multi)
    mx.eval(out_multi)
    assert tuple(out_multi.shape) == (1, 3, 33, 128, 224), out_multi.shape
    assert bool(mx.all(mx.isfinite(out_multi)).item())

    # Spatial tiling parity check vs untiled (receptive field radius ~11 latent px; upstream default overlap=16)
    z_small = mx.random.normal((1, 48, 3, 16, 24), dtype=mx.bfloat16) * 0.2
    out_untiled = model.decode(z_small)
    out_tiled = model.decode(z_small, tile_hw=(8, 12), tile_overlap=12)
    mx.eval(out_untiled, out_tiled)
    tile_diff = float(
        mx.max(mx.abs(out_untiled.astype(mx.float32) - out_tiled.astype(mx.float32))).item()
    )
    assert out_untiled.shape == out_tiled.shape == (1, 3, 9, 256, 384)
    assert tile_diff < 1e-2, f"Tiled vs untiled diff={tile_diff}"

    del model, pt_fake_sd, out_warm, vid_out, out_multi, out_untiled, out_tiled
    mx.clear_cache()
    return {
        "in_shape": [1, 48, 3, 16, 28],
        "out_shape": [1, 3, 9, 256, 448],
        "dtype": "bfloat16",
        "num_params_tensors": len(loaded),
        "unpatchify_max_abs_diff": unpatch_diff,
        "conv3d_max_abs_diff": float(f"{c3_diff:.3e}"),
        "wan_resample_max_abs_diff": float(f"{wr_diff:.3e}"),
        "tiled_max_abs_diff": float(f"{tile_diff:.3e}"),
        "multi_chunk_shape": [1, 3, 33, 128, 224],
        "latency_ms": round(turbo_ms, 2),
        "peak_gib": round(turbo_peak_gib, 4),
    }


def test_audio_vae_math_and_forward() -> dict[str, object]:
    mx.reset_peak_memory()

    # 1. SnakeBeta numerical parity vs NumPy formula
    rng = np.random.RandomState(99)
    snake = SnakeBeta(8, alpha_logscale=True)
    alpha_np = rng.randn(8).astype(np.float32) * 0.5
    beta_np = rng.randn(8).astype(np.float32) * 0.5
    snake.alpha = mx.array(alpha_np)
    snake.beta = mx.array(beta_np)
    x_s_np = rng.randn(2, 16, 8).astype(np.float32)
    y_s_mx = snake(mx.array(x_s_np))
    mx.eval(y_s_mx)
    y_s_ref = x_s_np + (1.0 / (np.exp(beta_np) + 1e-9)) * (np.sin(x_s_np * np.exp(alpha_np)) ** 2)
    snake_diff = float(np.max(np.abs(np.array(y_s_mx) - y_s_ref)))
    assert snake_diff < 1e-6, f"SnakeBeta diff={snake_diff}"

    # 2. ConvTranspose1d + weight_norm fusion parity vs NumPy reference
    wg = rng.rand(4, 1, 1).astype(np.float32) + 0.5
    wv = rng.randn(4, 2, 4).astype(np.float32) * 0.2
    wb = rng.randn(2).astype(np.float32) * 0.05
    pt_ct_sd = {
        "pretransform.model.decoder.layers.1.layers.1.weight_g": wg,
        "pretransform.model.decoder.layers.1.layers.1.weight_v": wv,
        "pretransform.model.decoder.layers.1.layers.1.bias": wb,
    }
    conv_ct = convert_oobleck_state_dict(pt_ct_sd, use_nearest_upsample=False)
    assert tuple(conv_ct["decoder.layers.1.layers.1.weight"].shape) == (2, 4, 4)

    ct_layer = nn.ConvTranspose1d(4, 2, kernel_size=4, stride=2, padding=1)
    ct_layer.weight = conv_ct["decoder.layers.1.layers.1.weight"]
    ct_layer.bias = conv_ct["decoder.layers.1.layers.1.bias"]
    x_ct_np = rng.randn(1, 5, 4).astype(np.float32)  # NLC
    x_ct_mx = mx.array(x_ct_np)
    y_ct_gpu = ct_layer(x_ct_mx)
    y_ct_cpu = mx.conv_transpose1d(
        x_ct_mx, ct_layer.weight, stride=2, padding=1, stream=mx.cpu
    ) + ct_layer.bias
    mx.eval(y_ct_gpu, y_ct_cpu)

    # Exact PyTorch weight_norm + ConvTranspose1d reference
    w_pt_fused = wg * (wv / np.linalg.norm(wv, axis=(1, 2), keepdims=True))  # [Cin=4, Cout=2, K=4]
    y_ct_ref = np.zeros((1, 10, 2), dtype=np.float32)
    for i in range(5):
        for k in range(4):
            pos = i * 2 - 1 + k
            if 0 <= pos < 10:
                y_ct_ref[0, pos, :] += x_ct_np[0, i, :] @ w_pt_fused[:, :, k]
    y_ct_ref += wb[None, None, :]
    ct_cpu_diff = float(np.max(np.abs(np.array(y_ct_cpu) - y_ct_ref)))
    y_ct_gpu_np = np.array(y_ct_gpu)
    ct_gpu_rel_l2 = float(
        np.linalg.norm(y_ct_gpu_np - y_ct_ref) / (np.linalg.norm(y_ct_ref) + 1e-12)
    )
    assert ct_cpu_diff < 1e-6, f"ConvTranspose1d CPU + weight_norm diff={ct_cpu_diff}"
    assert ct_gpu_rel_l2 < 3e-3, f"ConvTranspose1d GPU rel_l2={ct_gpu_rel_l2}"

    # 3. Full AudioVAE (Stable Audio Open 1.0) weight mapper roundtrip + [250, 64] -> [1, 2, 512000]
    cfg = AudioVAEConfig.stable_audio_open_1_0()
    audio_vae = AudioVAE(cfg, include_encoder=True)
    _init_small_weights(audio_vae, scale=0.01, dtype=mx.float32, seed=13)

    # Roundtrip every parameter via Stable Audio Open `pretransform.model.*` + weight_norm format
    pt_audio_sd: dict[str, np.ndarray] = {}
    for k, v in tree_flatten(audio_vae.parameters()):
        sub_k = k[len("vae_model.") :]
        arr = np.array(v, copy=False)
        if sub_k.endswith(".weight") and arr.ndim == 3:
            if ".layers.1." in sub_k and sub_k.startswith("decoder.") and sub_k.count(".layers.") == 2:
                # MLX ConvTranspose1d [Cout, K, Cin] -> PyTorch [Cin, Cout, K]
                w_pt = np.transpose(arr, (2, 0, 1))
            else:
                # MLX Conv1d [Cout, K, Cin] -> PyTorch [Cout, Cin, K]
                w_pt = np.transpose(arr, (0, 2, 1))
            base = sub_k[: -len(".weight")]
            w_g = np.linalg.norm(w_pt, axis=(1, 2), keepdims=True).astype(np.float32)
            w_g = np.maximum(w_g, 1e-6)
            w_v = (w_pt / w_g).astype(np.float32)
            pt_audio_sd[f"pretransform.model.{base}.weight_g"] = w_g
            pt_audio_sd[f"pretransform.model.{base}.weight_v"] = w_v
        else:
            pt_audio_sd[f"pretransform.model.{sub_k}"] = arr
    # Add diffusion DiT key that audio_decoder.py ignores
    pt_audio_sd["model.diffusion_model.proj.weight"] = np.zeros((4, 4), dtype=np.float32)

    loaded, missing, unexpected = load_audio_vae_weights(
        audio_vae, pt_audio_sd, dtype=mx.float32, strict=True
    )
    assert len(missing) == 0 and len(unexpected) == 0 and len(loaded) > 0

    with safe_open(str(VAE_REF_PATH), framework="numpy") as f:
        z_aud_np = f.get_tensor("z_aud_f32")
    assert tuple(z_aud_np.shape) == (250, 64)
    z_aud_mx = mx.array(z_aud_np, dtype=mx.float32)
    mx.eval(z_aud_mx)

    # Warmup decode
    wav_warm = audio_vae.decode(z_aud_mx)
    mx.eval(wav_warm)
    mx.synchronize()

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    wav_out = audio_vae.decode(z_aud_mx)
    mx.eval(wav_out)
    mx.synchronize()
    audio_ms = (time.perf_counter() - t0) * 1000.0
    audio_peak_gib = _check_peak_mem("test_audio_vae_decode")

    assert tuple(wav_out.shape) == (1, 2, 512000), wav_out.shape
    assert bool(mx.all(mx.isfinite(wav_out)).item()), "AudioVAE output contains NaN/Inf"

    # Also verify decode_and_resample -> (441000, 2) and encode roundtrip shape
    resamp_out = audio_vae.decode_and_resample(z_aud_mx)
    assert tuple(resamp_out.shape) == (441000, 2)
    assert bool(np.all(np.isfinite(resamp_out)))

    lat_enc = audio_vae.encode(wav_out, deterministic=True)
    mx.eval(lat_enc)
    assert tuple(lat_enc.shape) == (1, 64, 250), lat_enc.shape
    assert bool(mx.all(mx.isfinite(lat_enc)).item())
    encode_peak_gib = _check_peak_mem("test_audio_vae_encode")

    del audio_vae, pt_audio_sd, wav_warm, wav_out, lat_enc
    mx.clear_cache()
    return {
        "in_shape": [250, 64],
        "out_shape": [1, 2, 512000],
        "resampled_shape": [441000, 2],
        "enc_roundtrip_shape": [1, 64, 250],
        "dtype": "float32",
        "num_params_tensors": len(loaded),
        "snake_max_abs_diff": float(f"{snake_diff:.3e}"),
        "conv_transpose_cpu_max_abs_diff": float(f"{ct_cpu_diff:.3e}"),
        "conv_transpose_gpu_rel_l2": float(f"{ct_gpu_rel_l2:.3e}"),
        "decode_latency_ms": round(audio_ms, 2),
        "decode_peak_gib": round(audio_peak_gib, 4),
        "encode_peak_gib": round(encode_peak_gib, 4),
    }


def main() -> None:
    tests = [
        ("audio_resample_golden_and_crossfade", test_audio_resample_golden_and_crossfade),
        ("turbo_vaed_math_and_forward", test_turbo_vaed_math_and_forward),
        ("audio_vae_math_and_forward", test_audio_vae_math_and_forward),
    ]
    print(f"magi2_vae_mlx.test_vae | MLX {mx.__version__} | device={mx.default_device()}")
    results: dict[str, object] = {}
    for name, fn in tests:
        t0 = time.perf_counter()
        res = fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        results[name] = res
        print(f"PASS {name} ({dt_ms:.1f} ms): {json.dumps(res)}")


if __name__ == "__main__":
    main()
