"""Unit & end-to-end <2 GiB tests for multi-shard loading, chunked execution, and ``pipeline.py``.

Usage:
    python \
        magi2_refiner_mlx/test_refiner_pipeline.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import wave

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np
from safetensors.numpy import save_file as save_safetensors_np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from magi2_refiner_mlx import (
    Magi2RefinerConfig,
    Magi2RefinerModel,
    pack_refiner_inputs,
    probe_mp4_streams,
    refine_video_to_1080p,
    unpack_refiner_outputs,
)
from magi2_refiner_mlx.model import _flatten_params
from magi2_refiner_mlx.pipeline import resolve_media_binary
from magi2_vae_mlx.turbo_vaed import TurboVAED, TurboVAEDConfig
from magi2_vae_mlx.wan22_encoder import Wan22Encoder, Wan22EncoderConfig


def _init_mini_refiner(cfg: Magi2RefinerConfig, seed: int = 7) -> Magi2RefinerModel:
    rng = np.random.RandomState(seed)
    model = Magi2RefinerModel(cfg, compute_dtype=mx.bfloat16)
    pairs: list[tuple[str, mx.array]] = []
    for k, v in _flatten_params(model.parameters()).items():
        if k == "pre_adapter.rope.bands":
            continue
        std = 0.08 if "norm" in k else 0.03
        arr = (rng.randn(*v.shape) * std).astype(np.float32)
        pairs.append((k, mx.array(arr, dtype=v.dtype)))
    model.load_weights(pairs, strict=False)
    mx.eval(model.parameters())
    return model


def _save_multi_shard_refiner(
    model: Magi2RefinerModel,
    out_dir: Path,
    *,
    num_shards: int = 3,
    include_bands_buffer: bool = True,
) -> dict[str, str]:
    """Save miniature refiner weights into 3 HF-style shards + ``model.safetensors.index.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    flat = _flatten_params(model.parameters())
    tensors: dict[str, np.ndarray] = {}
    for k, v in flat.items():
        if k == "pre_adapter.rope.bands" and not include_bands_buffer:
            continue
        # Convert bf16 to fp32/fp16? Wait: safetensors.numpy doesn't write bf16 directly,
        # while mx.save_safetensors natively writes bf16! Use mx.save_safetensors per shard.
        tensors[k] = v

    keys = sorted(tensors.keys())
    chunks = [keys[i::num_shards] for i in range(num_shards)]
    weight_map: dict[str, str] = {}
    for idx, shard_keys in enumerate(chunks, start=1):
        shard_name = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
        shard_dict = {k: tensors[k] for k in shard_keys}
        mx.save_safetensors(str(out_dir / shard_name), shard_dict)
        for k in shard_keys:
            weight_map[k] = shard_name

    index_payload = {
        "metadata": {"total_size": 0},
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(index_payload, indent=2), encoding="utf-8"
    )
    return weight_map


def _init_mini_vae_weights(model: nn.Module, *, seed: int = 13) -> None:
    rng = np.random.RandomState(seed)
    updates: list[tuple[str, mx.array]] = []
    for k, v in tree_flatten(model.parameters()):
        if k.endswith(".bias"):
            arr = np.zeros(v.shape, dtype=np.float32)
        elif k.endswith(".gamma") or k.endswith(".weight") and v.ndim == 1:
            arr = np.ones(v.shape, dtype=np.float32)
        elif v.ndim >= 2:
            fan_in = int(np.prod(v.shape[1:]))
            arr = (rng.randn(*v.shape) * (0.04 / math.sqrt(max(fan_in, 1)))).astype(np.float32)
        else:
            arr = np.ones(v.shape, dtype=np.float32)
        updates.append((k, mx.array(arr, dtype=mx.float32)))
    model.update(tree_unflatten(updates))
    mx.eval(model.parameters())


def _mlx_vae_to_pt_safetensors(model: nn.Module, out_path: Path, *, is_turbo_vaed: bool) -> None:
    """Export MLX VAE weights to PyTorch-layout ``.safetensors`` so loader layout conversion runs."""
    sd: dict[str, np.ndarray] = {}
    for k, v in tree_flatten(model.parameters()):
        arr = np.asarray(v.astype(mx.float32))
        if arr.ndim == 5:
            # MLX [Cout, kT, kH, kW, Cin] -> PyTorch [Cout, Cin, kT, kH, kW]
            arr = np.ascontiguousarray(np.transpose(arr, (0, 4, 1, 2, 3)))
        elif arr.ndim == 4 and "norm" not in k:
            # MLX [Cout, kH, kW, Cin] -> PyTorch [Cout, Cin, kH, kW]
            arr = np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))
        if is_turbo_vaed:
            k = k.replace(".depthwise_weight", ".depthwise_conv.weight")
            k = k.replace(".depthwise_bias", ".depthwise_conv.bias")
        sd[k] = arr
    save_safetensors_np(sd, str(out_path))


def _create_synthetic_mp4(
    mp4_path: Path,
    *,
    width: int = 48,
    height: int = 32,
    fps: float = 12.5,
    num_frames: int = 4,
    sample_rate: int = 44100,
    with_audio: bool = True,
) -> None:
    """Synthesize a valid H.264 MP4 (with optional 44.1 kHz stereo sine WAV muxed in)."""
    ffmpeg_bin = resolve_media_binary("ffmpeg")
    duration = float(num_frames) / float(fps)

    t_idx = np.arange(num_frames, dtype=np.float32)[:, None, None, None]
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[None, :, None, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, None, :, None]
    r = np.broadcast_to(np.clip((0.2 + 0.6 * x + 0.05 * t_idx) * 255.0, 0, 255), (num_frames, height, width, 1))
    g = np.broadcast_to(np.clip((0.2 + 0.6 * y) * 255.0, 0, 255), (num_frames, height, width, 1))
    b = np.broadcast_to(np.clip((0.5 - 0.3 * x + 0.3 * y) * 255.0, 0, 255), (num_frames, height, width, 1))
    frames = np.concatenate([r, g, b], axis=-1).astype(np.uint8)

    with tempfile.TemporaryDirectory(prefix="magi2_synth_") as tmp:
        wav_path = Path(tmp) / "sine.wav"
        cmd: list[str] = [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:g}",
            "-i",
            "pipe:0",
        ]
        if with_audio:
            n_samples = int(round(duration * sample_rate))
            t_aud = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
            left = 0.25 * np.sin(2.0 * math.pi * 440.0 * t_aud)
            right = 0.25 * np.sin(2.0 * math.pi * 660.0 * t_aud)
            stereo = np.stack([left, right], axis=-1)
            pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm.tobytes())
            cmd.extend(["-i", str(wav_path), "-map", "0:v:0", "-map", "1:a:0"])
        else:
            cmd.extend(["-map", "0:v:0"])
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        if with_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
        cmd.extend([str(mp4_path), "-loglevel", "error"])
        proc = subprocess.run(cmd, input=frames.tobytes(), capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to synthesize MP4: {proc.stderr.decode('utf-8', errors='replace')}"
            )


def test_multishard_and_singlefile_loading_and_chunked_parity() -> dict[str, object]:
    """(a) Verify 3-shard index dir loading, single-file loading, and chunked MLP/attn parity."""
    cfg = Magi2RefinerConfig.miniature(
        num_layers=3,
        hidden_size=256,
        head_dim=64,
        num_query_groups=2,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=128,
        mm_layers=(0, 2),
        block_t_size=2,
        block_size=2,
        radius=(1, 1, 1),
    )
    ref_model = _init_mini_refiner(cfg, seed=11)

    with tempfile.TemporaryDirectory(prefix="magi2_shards_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        shard_dir = tmp_dir / "refiner_3shard"
        weight_map = _save_multi_shard_refiner(ref_model, shard_dir, num_shards=3)

        loaded_multi = Magi2RefinerModel(cfg, compute_dtype=mx.bfloat16)
        stats_multi = loaded_multi.load_from_safetensors_dir(shard_dir, strict=True)
        assert stats_multi["shards_loaded"] == 3
        assert stats_multi["missing_keys"] == []
        assert stats_multi["unexpected_keys"] == []
        # Verify exact upstream key naming prefixes
        assert any(k.startswith("pre_adapter.video_embedder.") for k in weight_map)
        assert any(k.startswith("block.layers.0.attention.linear_qkv.") for k in weight_map)
        assert any(k.startswith("block.layers.1.mlp.up_gate_proj.") for k in weight_map)
        assert any(k.startswith("post_adapter.final_linear_video.") for k in weight_map)

        # Single-file safetensors loading
        single_path = tmp_dir / "refiner_single.safetensors"
        mx.save_safetensors(
            str(single_path),
            {k: v for k, v in _flatten_params(ref_model.parameters()).items()},
        )
        loaded_single = Magi2RefinerModel(cfg, compute_dtype=mx.bfloat16)
        stats_single = loaded_single.load_from_safetensors(single_path, strict=True)
        assert stats_single["shards_loaded"] == 1
        assert stats_single["missing_keys"] == []
        assert stats_single["unexpected_keys"] == []

        # Verify forward equivalence (3-shard vs reference vs small-chunked MLP/attn)
        mx.random.seed(99)
        v_lat = mx.random.normal((1, 16, 3, 4, 6), dtype=mx.float32)
        txt = mx.random.normal((1, 6, 128), dtype=mx.float32)
        packed = pack_refiner_inputs(v_lat, txt, cfg)

        out_ref = ref_model(
            packed.x,
            packed.coords_mapping,
            packed.modality_mapping,
            local_attn_handler=packed.local_attn_handler,
            chunk_blocks=8,
            mlp_chunk_tokens=16384,
        )
        out_multi = loaded_multi(
            packed.x,
            packed.coords_mapping,
            packed.modality_mapping,
            local_attn_handler=packed.local_attn_handler,
            chunk_blocks=8,
            mlp_chunk_tokens=16384,
        )
        out_chunked = loaded_multi(
            packed.x,
            packed.coords_mapping,
            packed.modality_mapping,
            local_attn_handler=packed.local_attn_handler,
            chunk_blocks=8,
            mlp_chunk_tokens=17,  # Force multiple chunks across video + text modalities
        )
        v_ref, _ = unpack_refiner_outputs(out_ref, packed)
        v_multi, _ = unpack_refiner_outputs(out_multi, packed)
        v_chunked, _ = unpack_refiner_outputs(out_chunked, packed)
        mx.eval(v_ref, v_multi, v_chunked)

        diff_multi = float(mx.max(mx.abs(v_ref - v_multi)).item())
        v_multi_np = np.asarray(v_multi.astype(mx.float32), dtype=np.float64)
        v_chunked_np = np.asarray(v_chunked.astype(mx.float32), dtype=np.float64)
        diff_chunked = float(np.max(np.abs(v_multi_np - v_chunked_np)))
        rel_l2_chunked = float(
            np.linalg.norm(v_multi_np - v_chunked_np) / max(float(np.linalg.norm(v_multi_np)), 1e-12)
        )
        cos_chunked = float(
            np.sum(v_multi_np * v_chunked_np)
            / (np.linalg.norm(v_multi_np) * np.linalg.norm(v_chunked_np) + 1e-12)
        )
        assert diff_multi == 0.0, f"Multi-shard load changed output: max_abs={diff_multi}"
        assert rel_l2_chunked < 1e-2 and cos_chunked > 0.9999, (
            f"Chunked bf16 MLP/attn mismatch: rel_l2={rel_l2_chunked}, cos={cos_chunked}"
        )

        # Also check exact float32 algebraic equivalence (zero tiling rounding)
        loaded_fp32 = Magi2RefinerModel(cfg, compute_dtype=mx.float32)
        loaded_fp32.load_from_safetensors_dir(shard_dir, strict=True)
        out_f32_full = loaded_fp32(
            packed.x,
            packed.coords_mapping,
            packed.modality_mapping,
            local_attn_handler=packed.local_attn_handler,
            chunk_blocks=8,
            mlp_chunk_tokens=16384,
        )
        out_f32_chunk = loaded_fp32(
            packed.x,
            packed.coords_mapping,
            packed.modality_mapping,
            local_attn_handler=packed.local_attn_handler,
            chunk_blocks=8,
            mlp_chunk_tokens=17,
        )
        v_f32_full, _ = unpack_refiner_outputs(out_f32_full, packed)
        v_f32_chunk, _ = unpack_refiner_outputs(out_f32_chunk, packed)
        mx.eval(v_f32_full, v_f32_chunk)
        f32_full_np = np.asarray(v_f32_full, dtype=np.float64)
        f32_chunk_np = np.asarray(v_f32_chunk, dtype=np.float64)
        rel_l2_f32 = float(
            np.linalg.norm(f32_full_np - f32_chunk_np)
            / max(float(np.linalg.norm(f32_full_np)), 1e-12)
        )
        assert rel_l2_f32 < 1e-4, f"Chunked fp32 MLP/attn mismatch: rel_l2={rel_l2_f32}"

    return {
        "shards_loaded": stats_multi["shards_loaded"],
        "tensors_loaded": stats_multi["tensors_loaded"],
        "single_file_tensors_loaded": stats_single["tensors_loaded"],
        "multi_shard_max_abs_diff": diff_multi,
        "chunked_bf16_max_abs_diff": diff_chunked,
        "chunked_bf16_rel_l2": rel_l2_chunked,
        "chunked_bf16_cos_sim": cos_chunked,
        "chunked_fp32_rel_l2": rel_l2_f32,
        "pass": True,
    }


def test_end_to_end_miniature_pipeline() -> dict[str, object]:
    """(b) End-to-end miniature ``refine_video_to_1080p`` + CLI test with ffprobe verification."""
    mx.reset_peak_memory()
    ref_cfg = Magi2RefinerConfig.miniature(
        num_layers=2,
        hidden_size=256,
        head_dim=64,
        num_query_groups=2,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=128,
        mm_layers=(0, 1),
        block_t_size=2,
        block_size=2,
        radius=(1, 1, 1),
    )
    wan_cfg = Wan22EncoderConfig(
        in_channels=3,
        z_dim=16,
        dim=16,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=1,
        attn_scales=(),
        temporal_downsample=(False, True, True),
        patch_size=2,
    )
    turbo_cfg = TurboVAEDConfig(
        in_channels=3,
        out_channels=3,
        latent_channels=16,
        decoder_block_out_channels=(16, 32, 64, 128),
        decoder_layers_per_block=(1, 1, 1, 1, 1),
        decoder_spatio_temporal_scaling=(False, True, True, True),
        patch_size=2,
        patch_size_t=1,
        decoder_is_dw_conv=(False, False, False, False, False),
        decoder_spatio_only=(False, True, False, False),
        first_chunk_size=7,
        step_size=7,
        spatial_compression_ratio=16,
        temporal_compression_ratio=4,
    )

    ref_model = _init_mini_refiner(ref_cfg, seed=21)
    wan_model = Wan22Encoder(wan_cfg)
    _init_mini_vae_weights(wan_model, seed=22)
    turbo_model = TurboVAED(turbo_cfg)
    _init_mini_vae_weights(turbo_model, seed=23)

    with tempfile.TemporaryDirectory(prefix="magi2_e2e_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        refiner_dir = tmp_dir / "refiner"
        _save_multi_shard_refiner(ref_model, refiner_dir, num_shards=3)

        wan_path = tmp_dir / "wan22_mini.safetensors"
        _mlx_vae_to_pt_safetensors(wan_model, wan_path, is_turbo_vaed=False)

        turbo_path = tmp_dir / "turbo_mini.safetensors"
        _mlx_vae_to_pt_safetensors(turbo_model, turbo_path, is_turbo_vaed=True)

        # Save miniature text embeddings
        rng = np.random.RandomState(55)
        txt_path = tmp_dir / "text_embeds.safetensors"
        save_safetensors_np(
            {
                "text_embed_cond": (rng.randn(1, 6, 128) * 0.2).astype(np.float32),
                "text_embed_uncond": (rng.randn(1, 4, 128) * 0.2).astype(np.float32),
            },
            str(txt_path),
        )

        # Free builder models before running pipeline so memory stays minimal
        del ref_model, wan_model, turbo_model
        mx.clear_cache()

        input_mp4 = tmp_dir / "input_preview.mp4"
        output_mp4 = tmp_dir / "output_refined.mp4"
        _create_synthetic_mp4(
            input_mp4,
            width=48,
            height=32,
            fps=12.5,
            num_frames=4,
            sample_rate=44100,
            with_audio=True,
        )

        metrics = refine_video_to_1080p(
            input_mp4,
            output_mp4,
            refiner_weights=refiner_dir,
            wan22_weights=wan_path,
            turbo_vae_weights=turbo_path,
            turbo_vae_config=turbo_cfg,
            wan22_config=wan_cfg,
            refiner_config=ref_cfg,
            text_embeds_path=txt_path,
            target_width=96,
            target_height=64,
            target_fps=25.0,
            steps=5,
            shift=5.0,
            noise_value=220,
            video_cfg=2.0,
            audio_cfg=5.0,
            chunk_blocks=4,
            mlp_chunk_tokens=32,
        )

        assert metrics["ok"], f"Pipeline returned ok=False: {metrics}"
        assert output_mp4.is_file() and output_mp4.stat().st_size > 0
        # Verify no leftover temp WAV files in tmp_dir
        assert not list(tmp_dir.glob("extracted_*.wav"))

        ffprobe_bin = resolve_media_binary("ffprobe")
        probed = probe_mp4_streams(output_mp4, ffprobe_bin=ffprobe_bin)
        assert probed["has_audio"], f"Output MP4 missing audio stream: {probed}"
        assert int(probed["video"]["width"]) == 96
        assert int(probed["video"]["height"]) == 64
        assert int(probed["audio"]["sample_rate"]) == 44100
        assert int(probed["audio"]["channels"]) == 2

        # Also verify video-only input MP4 (no audio stream) works cleanly
        input_noaud_mp4 = tmp_dir / "input_no_audio.mp4"
        output_noaud_mp4 = tmp_dir / "output_no_audio.mp4"
        _create_synthetic_mp4(
            input_noaud_mp4,
            width=48,
            height=32,
            fps=12.5,
            num_frames=4,
            with_audio=False,
        )
        metrics_noaud = refine_video_to_1080p(
            input_noaud_mp4,
            output_noaud_mp4,
            refiner_weights=refiner_dir,
            wan22_weights=wan_path,
            turbo_vae_weights=turbo_path,
            turbo_vae_config=turbo_cfg,
            wan22_config=wan_cfg,
            refiner_config=ref_cfg,
            text_embeds_path=txt_path,
            target_width=96,
            target_height=64,
            target_fps=25.0,
            steps=2,
            chunk_blocks=4,
            mlp_chunk_tokens=32,
        )
        assert metrics_noaud["ok"] and not metrics_noaud["has_audio"]
        probed_noaud = probe_mp4_streams(output_noaud_mp4, ffprobe_bin=ffprobe_bin)
        assert not probed_noaud["has_audio"]
        assert int(probed_noaud["video"]["width"]) == 96
        assert int(probed_noaud["video"]["height"]) == 64

    peak_gpu_gib = mx.get_peak_memory() / float(1 << 30)
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / float(1 << 30)
    assert peak_gpu_gib < 2.0, f"Peak MLX GPU memory {peak_gpu_gib:.3f} GiB >= 2.0 GiB"
    return {
        "av_metrics": metrics,
        "av_ffprobe": probed,
        "video_only_ok": metrics_noaud["ok"],
        "peak_mlx_gpu_gib": round(peak_gpu_gib, 4),
        "peak_process_rss_gib": round(peak_rss_gib, 4),
        "pass": True,
    }


def main() -> None:
    report = {
        "multishard_and_chunked": test_multishard_and_singlefile_loading_and_chunked_parity(),
        "end_to_end_pipeline": test_end_to_end_miniature_pipeline(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
