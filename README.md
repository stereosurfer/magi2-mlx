# MAGI-2 MLX

**Full-resident Apple Silicon MLX inference, M5 NAX NVFP4 MoE, Selected-KV 3D block-sparse attention, and pure-MLX VAEs for Sand.ai's MAGI-2 Preview (114B / 6B active).**

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M5%20Max%20%2F%20MLX%200.32.5-000000?logo=apple)](https://github.com/ml-explore/mlx)
[![Model](https://img.shields.io/badge/Model-MAGI--2--preview%20(114B%20MoE)-blue)](https://huggingface.co/sand-ai/MAGI-2-preview)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-green)](LICENSE)
[![Audio VAE](https://img.shields.io/badge/Audio%20VAE-Stability%20AI%20Community-orange)](THIRD_PARTY_NOTICES.md)

> **Important scope note:** This repository runs **MAGI-2 Preview** (~114B total / ~6B active parameters, Apache-2.0 open weights released August 2026) using [`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) expert checkpoints. Sand.ai has not yet released open weights for the November 2026 480B flagship model.

<details>
<summary><b>繁體中文簡介 (Traditional Chinese Overview)</b></summary>

`magi2-mlx` 是專為 Apple Silicon（M5 Max 128 GB 等高記憶體 Mac）打造的 **MAGI-2 Preview（114B 總參數 / 6B 啟用參數）純 MLX 推論與研究套件**，主打**全模型常駐統一記憶體**與**演算法級加速**（無需 PyTorch 推論依賴）：

- **M5 NAX 原生 NVFP4 MoE**：針對 `colinb83/MAGI-2-preview-NVFP4` 實作位元等價轉換（`max_abs_diff = 0.0`），並命中 MLX `0.32.5` M5 NAX 融合核心，使單層 MoE（`S=58,112`）提速 **18.7x**。
- **540p 10 秒滿長（`S=58,112`）全 40 層實測跑通**：全常駐峰值 **`70.17 GiB`**、全程 `vm_pressure = 1`、單次前向 **`83.92 s`**（較雲端 A100-40GB SSD 串流快 **2.56x**）。
- **純 MLX 3D Block-Sparse Selected-KV 注意力**：在 `attn_lab` 實測單層 540p Attention 加速 **2.71x–8.85x**（並驗證了 MLX 傳入 4D bool mask 不跳 tile、會比稠密慢 1.16x–1.30x）。
- **純 MLX `TurboVAED` ＋ `AudioVAE`**：將 `Conv3d` 拆解為時間分塊 `Conv2d` 使解碼峰值從 `10.80 GiB` 降至 **`1.64 GiB`**（`0.0` 誤差），搭配 `441/512` 純 MLX 傅立葉重採樣與雙模態 `AudioRMSDriftGuard`。

</details>

---

## Demo Output (Measured on Apple M5 Max 128 GB)

Generated end-to-end locally in pure MLX (`272p`, `448x256`, 5s / 61 frames @ 12.5 fps + 44.1 kHz stereo audio, 40 steps dense `FlowUniPC` CFG `video=5.0 / audio=7.0`, `cfg_rescale=0.35`, `shift=7.0`):

<p align="center">
  <img src="assets/fox_272p_5s_clean40.gif" alt="MAGI-2 Preview 272p 5s demo generated on Apple M5 Max MLX" width="448" />
</p>

| Frame 20 | Frame 40 | Frame 60 |
| :---: | :---: | :---: |
| <img src="assets/clean40_f020.png" width="260" alt="Frame 20" /> | <img src="assets/clean40_f040.png" width="260" alt="Frame 40" /> | <img src="assets/clean40_f060.png" width="260" alt="Frame 60" /> |

**Measured Run Telemetry (`M5 Max 128 GB`, `MLX 0.32.5`, 2026-12-04):**
- **Load**: `30.56 s` (all 40 layers resident, boundary layers `0/1/38/39` kept in `bfloat16`/`float32`)
- **Denoise (40 steps / 80 NFEs)**: `753.07 s` (`18.83 s/step`), peak MLX memory **`69.993 GiB`**, **`vm_pressure_max = 1`**, **`0.0 MB` swap**
- **Decode**: `2.34 s` (`TurboVAED`) + `2.62 s` (`AudioVAE` + `441/512` MLX sinc resample), decode peak **`1.658 GiB`**

---

## Key Features

- **Bit-Exact NVFP4 -> MLX M5 NAX Conversion (`magi2_mlx/nvfp4.py`)**: Unpacks `colinb83/MAGI-2-preview-NVFP4` high-nibble codes and cuBLAS-swizzled E4M3 scales into MLX native `mx.gather_qmm(..., mode="nvfp4")` (`0.0` dequantization error), preserving high-outlier boundary layers `0` and `39` in `bfloat16`/`float32`.
- **18.7x Faster MoE via NAX Kernel Hit**: Pre-gathers token activations (`lhs_indices=None, sorted_indices=True`) to hit MLX's fused `affine_gather_qmm_rhs_nax` kernel plus `@mx.compile` SwiGLU-7.
- **Pure-MLX Selected-KV 3D Block-Sparse Attention (`magi2_mlx/attention.py`, `attn_lab/`)**: Keeps all `N_always=1024` audio+text tokens dense and gathers per-head Top-K `2x4x4` 3D video blocks, achieving **2.71x–8.85x** faster 540p attention (`S=58,112`) with `sinks=(24,)` support.
- **Pure-MLX Video & Audio VAEs (`magi2_vae_mlx/`)**:
  - `TurboVAED` (`TurboV3-Wan22-TinyShallow_7_7`) using temporal-chunked `mx.conv2d` decomposition (`10.80 GiB -> 1.64 GiB` peak, `0.0` error vs `nn.Conv3d`).
  - Stable Audio Open 1.0 Oobleck `AudioVAE` with `@mx.compile` SnakeBeta and pure-MLX `441/512` Fourier sinc resampling (`5.36e-7` max abs diff vs SciPy).
- **Dual-Modality Step Caching & macOS Memory Watchdog (`magi2_mlx/solver.py`, `magi2_mlx/memory_guard.py`)**: `TaylorSeerForecaster`, `CFGCache`, `AudioRMSDriftGuard`, and a background `vm_pressure` / swap watchdog that aborts safely before triggering macOS swap storms.

---

## Benchmarks (Apple M5 Max 128 GB, MLX 0.32.5)

> **Measured** timings below come directly from real runs on M5 Max 128 GB; **Projected** numbers are clearly marked. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full methodology and ablation tables.

| Benchmark | Status | Result | Peak MLX Mem |
| --- | --- | ---: | ---: |
| MoE single layer (`S=58,112`, `gs=64` NAX vs naive) | **Measured** | `312.04 ms` vs `5,841.51 ms` (**18.7x**) | `5.40 GiB` (`nvfp4`) |
| 540p 10s (`S=58,112`) 40-layer forward | **Measured** | **`83.92 s`** (`vm_pressure=1`) | `70.17 GiB` |
| 540p CFG step: M5 Max resident vs A100-40GB streaming | **Measured** | `167.83 s` vs `429.85 s` (**2.56x faster**) | `70.17 GiB` |
| 272p 5s 40-step Dense CFG end-to-end (`denoise` + `decode`) | **Measured** | `753.07 s` + `4.96 s` (`18.83 s/step`) | `69.99 GiB` |
| 540p Selected-KV Sparse SDPA (`btok128_qt1024_top30`) | **Measured** | `482.94 ms/L` (**2.71x** vs Dense `1306.36 ms`) | `2.97 GiB` |
| 540p Selected-KV Sparse SDPA (`btok128_qt2048_top10`) | **Measured** | `147.53 ms/L` (**8.85x** vs Dense `1306.36 ms`) | `2.58 GiB` |
| `TurboVAED` forward (`[1,48,3,16,28] -> [1,3,9,256,448]`) | **Measured** | `419.26 ms` (vs `10.80 GiB` naive `Conv3d`) | **`1.64 GiB`** |
| `AudioVAE` Oobleck decode (`[250, 64] -> 512k stereo`) | **Measured** | `160.41 ms` (`+37.86 ms` MLX sinc resample) | `2.78 GiB` |
| 540p 10s 100-step Balanced Sparse + TaylorSeer | **Projected** | ~`75.6–104.8 min` (from `279.7 min` dense) | ~`70–75 GiB` |

---

## Hardware & Software Requirements

- **Mac**: Apple Silicon Mac with **128 GB+ unified memory** recommended for full-resident 40-layer execution (~`70 GiB` peak MLX + OS headroom).
- **OS & Python**: macOS with Python `>= 3.11` (verified on Python `3.14.10`) and `mlx >= 0.32.5`.
- **System tools**: `ffmpeg` (e.g. `brew install ffmpeg`) for final MP4 muxing.
- **Disk space**: ~`79 GB` for weights (`71.8 GB` NVFP4 preview DiT + `~6.8 GB` TurboVAE & AudioVAE).

---

## Quickstart

### 1. Install dependencies
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Optional editable install
pip install -e . --no-deps
```

### 2. Download checkpoints (~79 GB)
Downloads `turbo_vae/*` and `stable-audio-open-1.0/*` from `sand-ai/MAGI-2-preview`, and `preview/*` from `colinb83/MAGI-2-preview-NVFP4`:
```bash
python download_mvp_weights.py --part vae
python download_mvp_weights.py --part dit
```

### 3. Convert `TurboVAED` checkpoint once (`.ckpt` -> `.safetensors`)
Run inside any Python environment that has `torch` and `safetensors` installed (so runtime inference stays PyTorch-free):
```bash
python convert_vae_ckpts.py
```

### 4. Generate & decode locally
> **Note on text embeddings:** The current CLI runner reads pre-encoded `Qwen3.5-27B` prompt embeddings from `golden_ref/text_embeds.safetensors` (`text_embed_cond`, `text_embed_uncond`). See **Current Limitations** below.

```bash
# Step 4a: Denoise 272p 5s (40 steps, dense CFG + cfg_rescale=0.35)
python run_magi2_local_mvp.py generate \
  --preset dense --seconds 5 --steps 40 --cfg-rescale 0.35 \
  --out-latents outputs/magi2_272p_5s_latents.safetensors

# Step 4b: Decode video + audio in a clean isolated process and mux MP4
python run_magi2_local_mvp.py decode \
  --latents outputs/magi2_272p_5s_latents.safetensors \
  --out-mp4 outputs/magi2_272p_5s.mp4
```

You can override the workspace or golden-reference directories via `MAGI2_MLX_HOME` and `MAGI2_GOLDEN_DIR`.

### 5. Run unit & kernel tests
```bash
# Synthetic NVFP4 bit-exact roundtrip test (no large weights needed)
python verify_nvfp4_convert.py --synthetic

# Attention Lab sparse vs dense vs 4D-mask benchmark (< 6 GiB peak)
python attn_lab/bench_sparse_attn.py

# Full module suites (synthetic tests run standalone; golden-ref parity assertions require golden_ref/)
python magi2_mlx/test_core.py
python magi2_mlx/test_model.py
python magi2_vae_mlx/test_vae.py
```

---

## Repository Layout

```text
magi2-mlx/
├── magi2_mlx/               # Core 40-layer DiT, NVFP4 MoE, mHC, Selected-KV SDPA, FlowUniPC, memory guard
├── magi2_vae_mlx/           # Pure-MLX TurboVAED, Stable Audio Oobleck AudioVAE, 441/512 sinc & A/V stitch
├── attn_lab/                # Attention Lab sparse vs dense vs 4D bool mask benchmark suite
├── accel_lab/               # Calibrated per-layer 3D block-sparse schedules (quality / balanced / fast)
├── assets/                  # Measured 272p 5s GIF & keyframe PNGs
├── docs/BENCHMARKS.md       # Full measured benchmarks, outlier analysis, and kernel notes
├── run_magi2_local_mvp.py   # Subprocess-isolated local generation & decode CLI
├── download_mvp_weights.py  # Hugging Face downloader for Preview NVFP4 + VAEs
├── convert_vae_ckpts.py     # One-time PyTorch .ckpt -> .safetensors VAE converter
├── verify_nvfp4_convert.py  # Standalone bit-exact NVFP4 <-> MLX verification
├── LICENSE                  # Apache License 2.0
└── THIRD_PARTY_NOTICES.md   # Upstream model & Stability AI Audio VAE license boundaries
```

---

## Current Limitations & Roadmap

- **Memory footprint**: Full-resident execution requires a **128 GB+** Apple Silicon Mac (`~70 GiB` peak MLX). Layer-by-layer SSD streaming (`F_NOCACHE`) for 64 GB Macs is not yet wired into `run_magi2_local_mvp.py`.
- **Text encoder**: Local `Qwen3.5-27B` prompt encoding is not yet integrated into `run_magi2_local_mvp.py`; `generate` currently expects pre-computed `golden_ref/text_embeds.safetensors`.
- **Scope**: Currently supports **T2VA** at `272p` (validated end-to-end) and `540p` (40-layer forward validated). **I2V** conditioning and the **1080p Refiner** (`flex_attention` block-window sparse) are planned next.

---

## Acknowledgements & License

- **Code**: Licensed under [Apache-2.0](LICENSE).
- **Upstream Models**: Built for [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) (Apache-2.0) and [`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) (Apache-2.0), with [`Wan2.2`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) / `TurboVAED` (Apache-2.0) and [`stable-audio-open-1.0`](https://huggingface.co/stabilityai/stable-audio-open-1.0) (**Stability AI Community License**). Please review [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) before commercial use.
