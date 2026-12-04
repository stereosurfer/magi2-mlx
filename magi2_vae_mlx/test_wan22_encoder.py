"""PyTorch-vs-MLX parity and I2V integration tests for ``magi2_vae_mlx/wan22_encoder.py``."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from magi2_mlx.i2v import I2VConditioner, I2VSpec
from magi2_vae_mlx.wan22_encoder import (
    Wan22Encoder,
    Wan22EncoderConfig,
    encode_image_to_i2v_latent,
    load_wan22_encoder_weights,
)

PYTORCH_CPU_PYTHON = Path(os.environ.get("MAGI2_TORCH_PYTHON", sys.executable))
UPSTREAM_REF_ROOT = _PKG_ROOT / "upstream_ref"
PARITY_JSON_PATH = Path(__file__).resolve().parent / "wan22_encoder_parity.json"
PEAK_MEM_LIMIT_GIB = 2.0


_STAGE1_PYTORCH_SCRIPT = r"""
import json
import os
import sys
from pathlib import Path

os.environ["MAGI2_VAE_NO_COMPILE"] = "1"
sys.path.insert(0, sys.argv[1])
out_dir = Path(sys.argv[2])

import numpy as np
import torch
from PIL import Image

from inference.model.vae2_2 import Wan2_2_VAE, WanVAE_


def resizepad(image: Image.Image, th: int, tw: int) -> Image.Image:
    w, h = image.size
    scale = min(tw / w, th / h)
    target_w = max(1, int(round(w * scale)))
    target_h = max(1, int(round(h * scale)))
    resized = image.convert("RGB").resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (255, 255, 255))
    canvas.paste(resized, ((tw - target_w) // 2, (th - target_h) // 2))
    return canvas

torch.manual_seed(42)
np.random.seed(42)

# Miniature config with full 4-stage dim_mult + temporal_downsample + AttentionBlock + z_dim=48
cfg = dict(
    dim=16,
    dec_dim=16,
    z_dim=48,
    dim_mult=[1, 2, 4, 4],
    num_res_blocks=2,
    attn_scales=[],
    temporal_downsample=[False, True, True],
    dropout=0.0,
)
vae = WanVAE_(**cfg).eval()

# Deterministic non-zero weights (including proj.weight & biases) so all blocks are non-trivial
with torch.no_grad():
    for name, p in vae.named_parameters():
        if p.ndim >= 2:
            fan_in = int(np.prod(p.shape[1:]))
            std = 0.25 / np.sqrt(max(fan_in, 1))
            p.copy_(torch.randn(p.shape, dtype=torch.float32) * std)
        elif name.endswith(".gamma"):
            p.copy_(1.0 + 0.1 * torch.randn(p.shape, dtype=torch.float32))
        else:
            p.copy_(0.02 * torch.randn(p.shape, dtype=torch.float32))

# Build official Wan2_2_VAE mean/std scale without loading a 67 GB checkpoint
vae_wrapper = Wan2_2_VAE.__new__(Wan2_2_VAE)
vae_wrapper.dtype = torch.float32
vae_wrapper.device = "cpu"
# Extract exact mean/std from Wan2_2_VAE source constants via a lightweight meta init
dummy = Wan2_2_VAE.__new__(Wan2_2_VAE)
mean_list = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
]
std_list = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]
mean_t = torch.tensor(mean_list, dtype=torch.float32)
std_t = torch.tensor(std_list, dtype=torch.float32)
scale_fp32 = [mean_t, 1.0 / std_t]

# Save full FP32 & BF16 checkpoints (including decoder.* and conv2.* keys to test filtering)
torch.save(vae.state_dict(), out_dir / "wan22_mini_fp32.pth")
bf16_sd = {k: v.to(torch.bfloat16) for k, v in vae.state_dict().items()}
torch.save(bf16_sd, out_dir / "wan22_mini_bf16.pth")

x_t1 = torch.randn(1, 3, 1, 64, 96, dtype=torch.float32)
x_t5 = torch.randn(1, 3, 5, 64, 64, dtype=torch.float32)

# Synthetic non-square RGB image for I2V resizepad reference
yy, xx = np.mgrid[0:70, 0:100]
img_np = np.stack(
    [
        np.clip((xx / 99.0) * 255.0, 0, 255),
        np.clip((yy / 69.0) * 255.0, 0, 255),
        np.clip(((xx + yy) / 168.0) * 255.0, 0, 255),
    ],
    axis=-1,
).astype(np.uint8)
img_path = out_dir / "i2v_ref.png"
Image.fromarray(img_np, mode="RGB").save(img_path)

pil_fitted = resizepad(Image.open(img_path).convert("RGB"), 64, 96)
arr_fitted = np.asarray(pil_fitted, dtype=np.float32) / 255.0
x_i2v = torch.from_numpy((2.0 * arr_fitted.transpose(2, 0, 1)[None, :, None, :, :] - 1.0).astype(np.float32))

with torch.no_grad():
    ref_t1_fp32 = vae.encode(x_t1, scale_fp32).float().numpy()
    ref_t5_fp32 = vae.encode(x_t5, scale_fp32).float().numpy()
    ref_i2v_fp32 = vae.encode(x_i2v, scale_fp32).float().numpy()

    vae_bf16 = WanVAE_(**cfg).eval()
    vae_bf16.load_state_dict(bf16_sd, assign=True)
    scale_bf16 = [mean_t.to(torch.bfloat16), (1.0 / std_t).to(torch.bfloat16)]
    ref_t1_bf16 = vae_bf16.encode(x_t1.to(torch.bfloat16), scale_bf16).float().numpy()
    ref_t5_bf16 = vae_bf16.encode(x_t5.to(torch.bfloat16), scale_bf16).float().numpy()

np.savez(
    out_dir / "refs.npz",
    x_t1=x_t1.numpy(),
    x_t5=x_t5.numpy(),
    ref_t1_fp32=ref_t1_fp32,
    ref_t5_fp32=ref_t5_fp32,
    ref_i2v_fp32=ref_i2v_fp32,
    ref_t1_bf16=ref_t1_bf16,
    ref_t5_bf16=ref_t5_bf16,
)
with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
    json.dump({"num_full_keys": len(vae.state_dict())}, f)
"""


def _error_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    pred_f64 = pred.astype(np.float64)
    ref_f64 = ref.astype(np.float64)
    diff = pred_f64 - ref_f64
    max_abs = float(np.max(np.abs(diff)))
    ref_norm = float(np.linalg.norm(ref_f64))
    rel_l2 = float(np.linalg.norm(diff) / max(ref_norm, 1e-12))
    return {"max_abs": max_abs, "rel_l2": rel_l2}


def run_parity_suite() -> dict[str, object]:
    if not PYTORCH_CPU_PYTHON.exists():
        raise FileNotFoundError(f"Missing PyTorch CPU runtime: {PYTORCH_CPU_PYTHON}")

    mini_cfg = Wan22EncoderConfig(
        in_channels=3,
        z_dim=48,
        dim=16,
        dim_mult=(1, 2, 4, 4),
        num_res_blocks=2,
        attn_scales=(),
        temporal_downsample=(False, True, True),
        patch_size=2,
        dropout=0.0,
    )

    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        stage1_py = tmpdir / "run_pt_ref.py"
        stage1_py.write_text(_STAGE1_PYTORCH_SCRIPT, encoding="utf-8")

        proc = subprocess.run(
            [str(PYTORCH_CPU_PYTHON), str(stage1_py), str(UPSTREAM_REF_ROOT), str(tmpdir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Stage 1 PyTorch reference failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        meta = json.loads((tmpdir / "meta.json").read_text(encoding="utf-8"))
        refs = np.load(tmpdir / "refs.npz")
        fp32_pth = tmpdir / "wan22_mini_fp32.pth"
        bf16_pth = tmpdir / "wan22_mini_bf16.pth"
        i2v_img_path = tmpdir / "i2v_ref.png"

        # ------------------------------------------------------------------
        # Stage 2a: FP32 .pth load + T=1 & T=5 parity
        # ------------------------------------------------------------------
        mx.reset_peak_memory()
        enc_fp32 = Wan22Encoder(mini_cfg)
        loaded_fp32, missing_fp32, unexpected_fp32 = load_wan22_encoder_weights(
            enc_fp32, fp32_pth, dtype=mx.float32, strict=True
        )
        assert not missing_fp32 and not unexpected_fp32
        assert all(k.startswith(("encoder.", "conv1.")) for k in loaded_fp32)
        assert len(loaded_fp32) < int(meta["num_full_keys"])

        x_t1_mx = mx.array(refs["x_t1"], dtype=mx.float32)
        x_t5_mx = mx.array(refs["x_t5"], dtype=mx.float32)

        t0 = time.perf_counter()
        out_t1_fp32 = enc_fp32.encode(x_t1_mx)
        mx.eval(out_t1_fp32)
        t1_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        out_t5_fp32 = enc_fp32.encode(x_t5_mx)
        mx.eval(out_t5_fp32)
        t5_ms = (time.perf_counter() - t0) * 1000.0

        out_t1_fp32_np = np.array(out_t1_fp32, copy=False)
        out_t5_fp32_np = np.array(out_t5_fp32, copy=False)
        assert tuple(out_t1_fp32_np.shape) == tuple(refs["ref_t1_fp32"].shape) == (1, 48, 1, 4, 6)
        assert tuple(out_t5_fp32_np.shape) == tuple(refs["ref_t5_fp32"].shape) == (1, 48, 2, 4, 4)

        m_t1_fp32 = _error_metrics(out_t1_fp32_np, refs["ref_t1_fp32"])
        m_t5_fp32 = _error_metrics(out_t5_fp32_np, refs["ref_t5_fp32"])
        assert m_t1_fp32["max_abs"] < 1e-4 and m_t1_fp32["rel_l2"] < 1e-4, m_t1_fp32
        assert m_t5_fp32["max_abs"] < 1e-4 and m_t5_fp32["rel_l2"] < 1e-4, m_t5_fp32

        # ------------------------------------------------------------------
        # Stage 2b: I2V encode_image_to_i2v_latent + magi2_mlx.i2v integration
        # ------------------------------------------------------------------
        spec = I2VSpec(height=64, width=96, resize_mode="resizepad")
        i2v_lat = encode_image_to_i2v_latent(enc_fp32, i2v_img_path, spec=spec)
        mx.eval(i2v_lat)
        i2v_lat_np = np.array(i2v_lat, copy=False)
        assert tuple(i2v_lat_np.shape) == (1, 48, 1, 4, 6)
        m_i2v_fp32 = _error_metrics(i2v_lat_np, refs["ref_i2v_fp32"])
        assert m_i2v_fp32["max_abs"] < 1e-4 and m_i2v_fp32["rel_l2"] < 1e-4, m_i2v_fp32

        # Verify cover_crop + numpy RGB input + I2VConditioner handoff
        rgb_np = np.asarray(Image.open(i2v_img_path).convert("RGB"))
        i2v_crop = encode_image_to_i2v_latent(
            enc_fp32, rgb_np, height=64, width=64, resize_mode="cover_crop"
        )
        mx.eval(i2v_crop)
        assert tuple(i2v_crop.shape) == (1, 48, 1, 4, 4)
        assert bool(mx.all(mx.isfinite(i2v_crop)).item())

        cond = I2VConditioner(spec)
        vid_lat = mx.zeros((1, 48, 2, 4, 6), dtype=mx.float32)
        injected = cond.inject_first_frame_latent(vid_lat, i2v_lat)
        clamped, clamped_vel = cond.clamp_after_step(
            injected, i2v_lat, pred_velocity=mx.ones_like(vid_lat)
        )
        mx.eval(clamped, clamped_vel)
        assert float(mx.max(mx.abs(clamped[:, :, :1, :, :] - i2v_lat)).item()) == 0.0
        assert float(mx.max(mx.abs(clamped_vel[:, :, :1, :, :])).item()) == 0.0

        # ------------------------------------------------------------------
        # Stage 2c: BF16 .pth load + T=1 & T=5 parity + .safetensors roundtrip
        # ------------------------------------------------------------------
        enc_bf16 = Wan22Encoder.from_pretrained(bf16_pth, config=mini_cfg, dtype=mx.bfloat16)
        out_t1_bf16 = enc_bf16.encode(x_t1_mx)
        out_t5_bf16 = enc_bf16.encode(x_t5_mx)
        mx.eval(out_t1_bf16, out_t5_bf16)

        m_t1_bf16 = _error_metrics(np.array(out_t1_bf16, copy=False), refs["ref_t1_bf16"])
        m_t5_bf16 = _error_metrics(np.array(out_t5_bf16, copy=False), refs["ref_t5_bf16"])
        assert m_t1_bf16["rel_l2"] < 2e-2, m_t1_bf16
        assert m_t5_bf16["rel_l2"] < 2e-2, m_t5_bf16

        # Test encoder-only BF16 .safetensors load in PyTorch layout (with extra ignored decoder key)
        st_path = tmpdir / "wan22_encoder_bf16.safetensors"
        from mlx.utils import tree_flatten

        st_tensors: dict[str, mx.array] = {}
        for k, v in tree_flatten(enc_bf16.parameters()):
            if v.ndim == 5:
                st_tensors[k] = v.transpose(0, 4, 1, 2, 3)
            elif v.ndim == 4:
                st_tensors[k] = v.transpose(0, 3, 1, 2)
            elif k.endswith(".gamma"):
                st_tensors[k] = v.reshape((-1, 1, 1) if "middle.1.norm" in k else (-1, 1, 1, 1))
            else:
                st_tensors[k] = v
        st_tensors["decoder.dummy.weight"] = mx.zeros((2, 2), dtype=mx.bfloat16)
        mx.save_safetensors(str(st_path), st_tensors)

        enc_st = Wan22Encoder.from_pretrained(st_path, config=mini_cfg, dtype=mx.bfloat16, strict=True)
        out_t1_st = enc_st.encode(x_t1_mx)
        mx.eval(out_t1_st)
        st_diff = float(mx.max(mx.abs(out_t1_st - out_t1_bf16)).item())
        assert st_diff == 0.0, f"safetensors BF16 reload mismatch: {st_diff}"

        # Also verify full-size Wan2_2_VAE default config instantiates cleanly with expected shapes
        full_cfg = Wan22EncoderConfig.wan2_2_vae()
        assert full_cfg.dim == 160 and full_cfg.z_dim == 48
        assert full_cfg.spatial_compression_ratio == 16
        assert full_cfg.temporal_compression_ratio == 4

        peak_gib = mx.get_peak_memory() / (1024**3)
        assert peak_gib < PEAK_MEM_LIMIT_GIB, f"Peak memory {peak_gib:.3f} GiB >= {PEAK_MEM_LIMIT_GIB} GiB"
        mx.clear_cache()

    results: dict[str, object] = {
        "config": {
            "dim": mini_cfg.dim,
            "z_dim": mini_cfg.z_dim,
            "dim_mult": list(mini_cfg.dim_mult),
            "num_res_blocks": mini_cfg.num_res_blocks,
            "temporal_downsample": list(mini_cfg.temporal_downsample),
        },
        "weights_filtering": {
            "full_pytorch_keys": int(meta["num_full_keys"]),
            "encoder_loaded_keys": len(loaded_fp32),
            "missing_keys": len(missing_fp32),
            "unexpected_keys": len(unexpected_fp32),
            "safetensors_bf16_roundtrip_max_abs": st_diff,
        },
        "fp32": {
            "t1_shape": list(out_t1_fp32_np.shape),
            "t1_max_abs": m_t1_fp32["max_abs"],
            "t1_rel_l2": m_t1_fp32["rel_l2"],
            "t1_mlx_ms": round(t1_ms, 2),
            "t5_shape": list(out_t5_fp32_np.shape),
            "t5_max_abs": m_t5_fp32["max_abs"],
            "t5_rel_l2": m_t5_fp32["rel_l2"],
            "t5_mlx_ms": round(t5_ms, 2),
            "i2v_t1_shape": list(i2v_lat_np.shape),
            "i2v_t1_max_abs": m_i2v_fp32["max_abs"],
            "i2v_t1_rel_l2": m_i2v_fp32["rel_l2"],
        },
        "bf16": {
            "t1_max_abs": m_t1_bf16["max_abs"],
            "t1_rel_l2": m_t1_bf16["rel_l2"],
            "t5_max_abs": m_t5_bf16["max_abs"],
            "t5_rel_l2": m_t5_bf16["rel_l2"],
        },
        "peak_gib": round(peak_gib, 4),
    }
    return results


def main() -> None:
    results = run_parity_suite()
    PARITY_JSON_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
