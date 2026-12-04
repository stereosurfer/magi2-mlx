**Language:** [English](README.md) | [繁體中文](README.zh-TW.md)

# MAGI-2 MLX

**Full-resident Apple Silicon MLX inference, Kernel-Turbo, M5 NAX NVFP4 MoE, Self-Block 3D block-sparse attention, zero-training TaylorSeer/CFG-Cache acceleration, offline streaming Qwen3.5 text encoding, I2V, 1080p Refiner, LoRA runtime, and single-H100 distillation kit for Sand.ai's MAGI-2 Preview (114B / 6B active).**

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M5%20Max%20%2F%20MLX%200.32.5-000000?logo=apple)](https://github.com/ml-explore/mlx)
[![Model](https://img.shields.io/badge/Model-MAGI--2--preview%20(114B%20MoE)-blue)](https://huggingface.co/sand-ai/MAGI-2-preview)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-green)](LICENSE)
[![Audio VAE](https://img.shields.io/badge/Audio%20VAE-Stability%20AI%20Community-orange)](THIRD_PARTY_NOTICES.md)

> **Important scope note:** This repository targets **MAGI-2 Preview** (~114B total / ~6B active parameters, Apache-2.0 open weights released August 2026) using [`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) expert checkpoints. Sand.ai has not released open weights for the November 2026 480B flagship model.

---

## Hero Demo #1: 540p 5.0s Portrait + Live `OptiQ-4bit` Prompt + English Speech (M5 Max 128 GB)

Generated **100% locally with zero PyTorch** (`540p`, `896×512`, 5.0 s / 61 frames @ 12.5 fps + **44.1 kHz stereo English speech**, live 3,914-char structured JSON prompt encoded in-run by `Qwen3.5-27B-OptiQ-4bit`, 40 steps `sb_balanced + accel_balanced`, `51` NFEs):

<p align="center">
  <img src="assets/portrait_540p_5s.gif" alt="MAGI-2 Preview 540p 5s sunlit flower market human portrait generated on Apple M5 Max MLX" width="512" />
</p>

| Frame 20 (`portrait_540p_f020.png`) | Frame 40 (`portrait_540p_f040.png`) |
| :---: | :---: |
| <img src="assets/portrait_540p_f020.png" width="420" alt="540p portrait frame 20" /> | <img src="assets/portrait_540p_f040.png" width="420" alt="540p portrait frame 40" /> |

**Measured Run Telemetry (`M5 Max 128 GB`, `MLX 0.32.5`, 2026-12-04):**
- **Live Text Encode + 540p Denoise (40 steps / 51 NFEs)**: **`1,254.40 s` (`20.91 min`, `31.36 s/step`, `nfe_speedup = 1.569×`)** — `14` Taylor skips + `1` CFG-Cache + `12` `AudioRMSDriftGuard` refreshes.
- **Memory & Pressure**: peak MLX memory **`70.369 GiB`**, **`vm_pressure_max = 1`**, **`0.0 MB` swap**; decode **`6.21 s`** (`TurboVAED`) + **`2.52 s`** (`AudioVAE`, `5.696 GiB` peak).
- **Visual & Audio Check**: symmetrical eyes/teeth/skin texture, natural five-finger hand touching sunflower petals, vivid multi-color flower-market bokeh, and clean non-clipping speech/ambience (`audio_raw_rms = -29.92 dB`, `audio_peak = 0.1699`). *(Also confirms the earlier 540p snow-fox forelimb gap was scene snow occlusion, not a `540p` sparse-attention bug.)*

---

## Hero Demo #2: 272p 5.0s Zero-Training 2.99× Speedup A/B (12.5 min -> 4.20 min)

End-to-end pure-MLX generation (`272p`, `448×256`, 5.0 s / 61 frames @ 12.5 fps + 44.1 kHz stereo audio, 40 steps, `FlowUniPC` CFG `video=5.0 / audio=7.0`, `cfg_rescale=0.35`, `shift=7.0`) using **Kernel-Turbo + Self-Block 3D Sparse + TaylorSeer (`order=2`) + CFG-Cache + `AudioRMSDriftGuard`**:

<p align="center">
  <img src="assets/fox_272p_5s_accel_4min.gif" alt="MAGI-2 Preview 272p 5s zero-training accelerated output (4.20 min) on Apple M5 Max MLX" width="448" />
</p>

**Side-by-side comparison (`dense_off` 422.49 s vs. `sb_balanced_accel_balanced` 252.00 s):**

| Mid Frame (`fmid`) | Last Frame (`flast`) |
| :---: | :---: |
| <img src="assets/compare_272p_5s_fmid.png" width="420" alt="272p 5s Dense vs Accelerated mid frame comparison" /> | <img src="assets/compare_272p_5s_flast.png" width="420" alt="272p 5s Dense vs Accelerated last frame comparison" /> |

**Measured Run Telemetry (`M5 Max 128 GB`, `MLX 0.32.5`, 2026-12-04):**
- **`sb_balanced_accel_balanced` (40 steps / 50 NFEs — 14 Taylor skips + 2 CFG-Cache + 10 audio guard force-refreshes):**
  - **Denoise**: **`252.00 s` (`4.20 min`, `6.300 s/step`)** — **`1.677×`** faster than Kernel-Turbo `dense_off` (`422.49 s`) and **`2.99×`** faster than initial MVP Dense (`753.07 s`)
  - **Memory & Pressure**: peak MLX memory **`69.025 GiB`**, **`vm_pressure = 1`**, **`swap_delta = -132.94 MB`**
  - **Visual & Audio Check**: crisp red fox fur, snow, and pine detail with zero ghosting (`16.03 dB` pixel PSNR reflects slightly shifted sampling trajectory / fox pose rather than blur; latent PSNR **`26.08 dB`**, `cos = 0.8825`); clean non-clipping snow ambience (`raw RMS -47.65 dB` vs. `-55.50 dB` baseline, `peak = 0.01745`, waveform `cos = 0.8883`); decode **`1.645 s`** video + **`0.109 s`** audio (`1.716 GiB` peak).

<details>
<summary>Initial Baseline MVP Reference (Morning Dense Run: 753.07 s / 80 NFEs)</summary>

<p align="center">
  <img src="assets/fox_272p_5s_clean40.gif" alt="MAGI-2 Preview 272p 5s morning dense baseline on Apple M5 Max MLX" width="448" />
</p>

| Frame 20 | Frame 40 | Frame 60 |
| :---: | :---: | :---: |
| <img src="assets/clean40_f020.png" width="260" alt="Frame 20" /> | <img src="assets/clean40_f040.png" width="260" alt="Frame 40" /> | <img src="assets/clean40_f060.png" width="260" alt="Frame 60" /> |

- **Load**: `30.56 s` | **Denoise (40 steps / 80 NFEs)**: `753.07 s` (`18.83 s/step`), peak **`69.993 GiB`**, `vm_pressure_max = 1`, `0.0 MB` swap | **Decode**: `2.34 s` + `2.62 s` (`1.658 GiB` peak).

</details>

---

## Key Features (Wave 1 → Wave 3)

- **Bit-Exact NVFP4 -> MLX M5 NAX MoE (`magi2_mlx/nvfp4.py`, `18.7×` same-chip kernel fix)**: Unpacks `colinb83/MAGI-2-preview-NVFP4` weights into MLX native `mx.gather_qmm(..., mode="nvfp4")` (`0.0` dequantization error), pre-gathers token activations (`lhs_indices=None, sorted_indices=True`) to hit `affine_gather_qmm_rhs_nax` + `@mx.compile` SwiGLU-7 (`18.7×` faster than the naive `lhs_indices` + uncompiled path on M5 Max, not a cross-chip M5 vs. M1–M4 ratio), and preserves high-outlier boundary layers (`0, 1, 38, 39`) in `bfloat16`/`float32`.
- **Kernel-Turbo (`magi2_mlx/model.py`, `magi2_mlx/mhc.py`, `magi2_mlx/solver.py`)**: `ema` router-bias path, `12 GiB` cache cap + Metal wired limit pinning, sequential cond/uncond evaluation without redundant sync barriers, cutting `272p 5s` 80-NFE dense denoise from `753.07 s` down to **`422.49 s`** (`10.562 s/step`, **`1.78×`**).
- **Self-Block 3D Block-Sparse Attention (`magi2_accel_ext/self_block_sparse.py`, `magi2_mlx/attention.py`)**: Keeps all `N_always` audio+text tokens dense, enforces query self-block & local 3D neighborhood inclusion (eliminating vertical ghosting on short clips), protects layers `0, 1, 38, 39`, and delivers **`2.71×–8.85×`** single-layer attention speedup and **`1.445×`** full 540p 10s step speedup (`169.75 -> 117.44 s/step`, `pred_v cos = 0.9990`).
- **Zero-Training Dual-Modality Caching (`TaylorSeer` + `CFG-Cache` + `AudioRMSDriftGuard`)**: Combines `TaylorSeerForecaster` (`order=2`), `CFGCache`, and `AudioRMSDriftGuard` to cut `272p 5s` 40-step inference from 80 NFEs (`422.49 s`) to **50 NFEs (`252.00 s` / `4.20 min`)**.
- **Offline Pure-MLX Text & Image Conditioning (`stfile.py`, `text_encoder.py`, `i2v.py`, `wan22_encoder.py`, `omlx_enhancer.py`)**:
  - **62-Layer Streaming `Qwen3.5-27B-OptiQ-4bit`**: 16 KiB page-aligned `F_NOCACHE` safetensors streaming (`zero mlx_lm/torch deps`) with auto-detection of pre-added `+1.0` RMSNorm weights (`source_norms_pre_added=True`), matching PyTorch BF16 golden embeds at **`cos = 0.9903 / 0.9830`** (`1.969 s`, **`0.772 GiB`** peak GPU memory).
  - **Pure-MLX `Wan2.2` I2V Encoder**: `86/196` encoder tensors `strict=True`, `FP32 rel_l2 = 2.60e-5`, encoding `256×448` first-frame conditioning in **`0.251 s`**.
  - **Prompt Enhancer Client (`omlx_enhancer.py`)**: Pure-stdlib OpenAI-compatible T2V/I2V prompt expander with bundled upstream templates (`magi2_mlx/prompts/{t2v,i2v}.md`).
- **Pure-MLX `TurboVAED` & `AudioVAE` (`magi2_vae_mlx/`)**: Temporal-chunked `mx.conv2d` decomposition drops `TurboVAED` peak memory **`6.6×`** (`10.80 -> 1.64 GiB`, `0.0` error vs. `nn.Conv3d`); Stable Audio Open Oobleck `AudioVAE` + pure-MLX `441/512` Fourier sinc resampling (`5.36e-7` max abs diff vs. SciPy).
- **Pure-MLX `1080p@25fps` Refiner (`magi2_refiner_mlx/`)**: 30-layer Window-Local GQA `6.72B` Refiner (`280/280` tensors `strict=True`), with per-chunk/per-layer `mx.eval()` memory bounding locking full `1920×1088@25fps` 5-step refinement at **`46.492 GiB`** (`0` swap).
- **LoRA Runtime (`magi2_accel_ext/lora_mlx.py`) & Single-H100 Distillation Kit (`magi2_distill/`)**: Static weight merging with `0.0` error snapshot `unmerge()`/`set_strength()` hot-swapping, plus `rCM` + dual-LoRA `DMD2` distillation code with Gate G activation-checkpointing LoRA slot isolation, sequential hybrid backward, and chunked resume (`MAGI2_H100_Distillation_G1_G2.ipynb`).

---

## Benchmark Highlights (Apple M5 Max 128 GB, MLX 0.32.5)

> **Measured** runs come directly from M5 Max 128 GB telemetry; **Projected** or **In-Progress** items are labeled explicitly. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) ([繁體中文](docs/BENCHMARKS.zh-TW.md)) for full tables and engineering findings.

| Workload | Status | Result | Peak MLX Mem |
| --- | --- | ---: | ---: |
| MoE single layer on M5 Max (`S=58,112`, `gs=64`: NAX fix vs. naive `lhs_indices`) | **Measured** | `312.04 ms` vs. `5,841.51 ms` (**18.7×**) | `5.40 GiB` (`nvfp4`) |
| 540p 10s (`S=58,112`) 40-layer forward | **Measured** | **`83.92 s`** (CFG `167.83 s` vs. A100 `429.85 s`, **2.56×**) | `70.17 GiB` |
| 540p 10s Kernel-Turbo: Dense vs. Self-Block Balanced | **Measured** | `169.75 s/step` -> **`117.44 s/step`** (**1.445×**, `cos=0.9990`) | `71.99 GiB` |
| 272p 5s 40-step MVP Dense -> Kernel-Turbo `dense_off` | **Measured** | `753.07 s` -> **`422.49 s`** (**1.78×**, `10.562 s/step`) | `69.02 GiB` |
| 272p 5s 40-step `sb_balanced_accel_balanced` (50 NFEs) | **Measured** | **`252.00 s` (`4.20 min`)** (**1.677×** vs. `dense_off`, **2.99×** vs. MVP) | `69.03 GiB` |
| 540p 5s 40-step Snow Fox (`sb_balanced_accel_balanced`, 47 NFEs) | **Measured** | **`1,156.94 s` (`19.28 min`)** + `6.20 s` decode *(first 540p test: scene snow-burst occlusion & `1.0` transient; clean 540p verified below)* | `70.33 GiB` |
| 540p 5s 40-step Portrait + Speech (live `OptiQ-4bit` TE, 51 NFEs) | **Measured** | **`1,254.40 s` (`20.91 min`)** + `8.73 s` decode *(clean speech `-29.92 dB`)* | `70.37 GiB` |
| `Qwen3.5-27B-OptiQ-4bit` 62L streaming encode (`[11, 5120]`) | **Measured** | **`1.969 s`** (`cos = 0.9903 / 0.9830` vs. PyTorch BF16) | **`0.772 GiB`** |
| `Wan2.2` I2V Encoder (`256×448` -> `[1,48,1,16,28]`) | **Measured** | **`0.251 s`** (`FP32 rel_l2 = 2.60e-5`) | `2.672 GiB` |
| `1080p@25fps` Refiner (`6.72B`, `1920×1088`, 5 steps) | **Measured** *(MP4-input test)* | **`2,427.48 s`** (`Stage 2: 2,242.93 s`, `0` swap) | **`46.492 GiB`** |
| `TurboVAED` + `AudioVAE` (`441/512` sinc resample) | **Measured** | `419.26 ms` (`TurboVAED`) / `160.41 ms` (`AudioVAE`) | `1.64 GiB` / `2.78 GiB` |

---

## Hardware & Software Requirements

- **Mac**: All benchmarks are measured on **Apple M5 Max (128 GB unified memory, hardware NAX)**. Full-resident 40-layer DiT targets **128 GB+ unified memory** (`~69–72 GiB` peak MLX + OS headroom). **M1–M4 Max/Ultra Macs lack hardware NAX**, fall back to standard Metal GPU shader paths, and have not yet been benchmarked (throughput will be significantly lower than M5 Max).
- **OS & Python**: macOS with Python `>= 3.11` (verified on Python `3.14.10`) and `mlx >= 0.32.5`.
- **System tools**: `ffmpeg` (e.g. `brew install ffmpeg`) for MP4 muxing.
- **Disk space**: ~`79 GB` for 272p/540p MVP weights (`71.8 GB` NVFP4 preview DiT + `~6.8 GB` TurboVAE & AudioVAE); add ~`33 GB` if downloading the offline `Qwen3.5-27B-OptiQ-4bit` text encoder (`16.7 GB` converted shards), `Wan2.2_VAE.pth` (`2.82 GB`), and `1080p Refiner` (`13.48 GB`).

---

## Quickstart

### 1. Install dependencies
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Optional editable install
pip install -e . --no-deps
```

### 2. Download & convert weights
```bash
# 2a. Core 272p/540p Preview NVFP4 DiT + TurboVAED + AudioVAE (~79 GB)
python download_mvp_weights.py --part vae
python download_mvp_weights.py --part dit
# Or download both VAE + DiT together:
#   python download_mvp_weights.py --part all
# Or AudioVAE only (Stability AI Community License):
#   python download_mvp_weights.py --part audio-vae

# 2b. One-time PyTorch .ckpt -> .safetensors conversion for TurboVAED
# (run in an environment with torch + safetensors so inference stays PyTorch-free)
python convert_vae_ckpts.py

# 2c. Optional offline Text Encoder (OptiQ-4bit 16 KiB aligned), Wan2.2 I2V Encoder & 1080p Refiner
python scripts/download_and_verify_offline_weights.py
```

### 3. Generate & decode locally (T2VA / Zero-Training Accelerated / I2V)
```bash
# Live offline prompt encoding (--prompt or --prompt-file) + Zero-training accelerated 540p 5s
python run_magi2_local_mvp.py generate \
  --resolution 540p --seconds 5 --steps 40 \
  --preset balanced --sparse-mode self_block --sparse-warmup-steps 6 \
  --taylor-mode o2_step_d05 --enable-cfg-cache \
  --cfg-rescale 0.35 --audio-cfg-rescale 0.0 \
  --text-encoder-dir weights/ckpt_mlx/text_encoder_optiq4 \
  --prompt "A cinematic red fox walking across fresh blue snow at twilight" \
  --save-text-embeds outputs/text_embeds.safetensors \
  --out-latents outputs/magi2_540p_5s_latents.safetensors

# Tip: pass --prompt-file path/to/prompt.json for long structured prompts, and use --resolution 272p for ~4.2 min generation.
# Note: --taylor-mode o2_step_d05 --enable-cfg-cache is an approximate fast sampling path; omit them (or use --preset dense for lossless 1.78x Kernel-Turbo speedup) when strict seed reproducibility or pixel-aligned editing is required.
# Optional I2V first-frame conditioning (add to generate):
#   --i2v-image path/to/first_frame.png --wan22-vae-weights weights/ckpt/vae/Wan2.2_VAE.pth --i2v-normalize
# Optional LoRA adapter (add to generate):
#   --lora-adapter path/to/adapter.safetensors --lora-scale 1.0

# Decode video + audio in an isolated OS process and mux MP4
python run_magi2_local_mvp.py decode \
  --latents outputs/magi2_540p_5s_latents.safetensors \
  --out-mp4 outputs/magi2_540p_5s.mp4
```

> **Note:** If `--text-encoder-dir` and `--prompt` are omitted, `generate` falls back to pre-computed embeddings in `golden_ref/text_embeds.safetensors`. Override paths via `MAGI2_MLX_HOME` and `MAGI2_GOLDEN_DIR`.

### 4. Run 1080p Refiner (clean preview latent or experimental MP4 pipeline)
```bash
# Option A (recommended for clean preview latents): refine saved 540p/272p latents directly via trilinear upsampling
# (One-command --input-latent + 25fps FP32 decode/mux inside magi2_refiner_mlx.pipeline is planned next.)
python run_magi2_local_mvp.py refine \
  --weights weights/ckpt/refiner \
  --input-video outputs/magi2_540p_5s_latents.safetensors \
  --text-embeds outputs/text_embeds.safetensors \
  --output outputs/magi2_1080p_refined_latents.safetensors

# Option B (experimental V2V MP4 pipeline, defaults to --vae-dtype float32; ~40 min for 5 BF16 steps @ 1920x1088):
# Warning: avoid feeding compressed 272p @ 12.5 fps MP4s here — H.264 re-encoding + frame duplication causes low-light flicker.
python -m magi2_refiner_mlx.pipeline \
  --input-mp4 outputs/magi2_540p_5s.mp4 \
  --output-mp4 outputs/magi2_1080p_refined.mp4 \
  --refiner-weights weights/ckpt/refiner \
  --wan22-weights weights/ckpt/vae/Wan2.2_VAE.pth \
  --turbo-vae-weights weights/ckpt_mlx/turbo_vaed.safetensors \
  --turbo-vae-config weights/ckpt/turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json \
  --text-encoder-dir weights/ckpt_mlx/text_encoder_optiq4 \
  --prompt "A cinematic red fox walking across fresh blue snow at twilight"
```

### 5. Run standalone unit & synthetic verification suites (< 2 GiB, no large weights required)
```bash
python verify_nvfp4_convert.py --synthetic
python magi2_mlx/test_accel_combo.py
python magi2_mlx/test_io_and_text.py
python magi2_refiner_mlx/test_refiner_pipeline.py
python attn_lab/bench_sparse_attn.py
```

---

## Repository Layout

```text
magi2-mlx/
├── magi2_mlx/               # 40-layer DiT, NVFP4 MoE, mHC, Selected-KV SDPA, F_NOCACHE stfile, Qwen3.5 streaming TE, I2V, FlowUniPC + TaylorSeer/CFG-Cache, oMLX enhancer, bundled prompts/
├── magi2_vae_mlx/           # Pure-MLX TurboVAED, Wan2.2 I2V Encoder, Stable Audio Oobleck AudioVAE, 441/512 sinc & A/V stitch
├── magi2_accel_ext/         # Self-Block 3D sparse attention selector & LoRA runtime static-merge / hot-swap
├── magi2_refiner_mlx/       # 30-layer 1080p@25fps Refiner (Window-Local GQA, trilinear upsampler, 3-stage pipeline)
├── magi2_distill/           # Single-H100 80GB rCM + DMD2 few-step distillation suite & Colab notebook
├── attn_lab/                # Attention Lab sparse vs. dense vs. 4D bool mask benchmark suite
├── accel_lab/               # Calibrated per-layer 3D block-sparse schedules (quality / balanced / fast)
├── scripts/                 # Offline weight downloader, verifier & OptiQ-4bit 16 KiB shard converter
├── assets/                  # Measured 540p portrait & 272p demo GIFs, keyframes & comparison PNGs
├── docs/                    # Detailed bilingual benchmarks & 8 engineering findings
├── run_magi2_local_mvp.py   # Subprocess-isolated local generation, decode & refine CLI
├── benchmark_zero_train_accel.py  # Wave 3 end-to-end zero-training acceleration A/B benchmark
├── benchmark_sparse_ladder.py     # Multi-preset block-sparse ladder benchmark
├── verify_self_block_5f.py        # 5-frame & 10s Self-Block sparse verification runner
├── download_mvp_weights.py  # Hugging Face downloader for Preview NVFP4 + VAEs
├── convert_vae_ckpts.py     # One-time PyTorch .ckpt -> .safetensors VAE converter
├── verify_nvfp4_convert.py  # Standalone bit-exact NVFP4 <-> MLX verification
├── LICENSE                  # Apache License 2.0
└── THIRD_PARTY_NOTICES.md   # Upstream models, Stability AI Audio VAE & Shuttrr MIT license notices
```

---

## Current Limitations & Roadmap

- **Zero-Training Acceleration Tradeoff**: `sb_balanced + TaylorSeer + CFG-Cache` is an approximate fast sampling path validated clean on both 540p portrait speech and 272p fox, but shifts exact pixel trajectories (e.g., 272p pixel PSNR `16.03 dB` vs. latent PSNR `26.08 dB` / `cos = 0.8825`). Disable `--taylor-mode` and `--enable-cfg-cache` (or use `--preset dense`) when strict seed reproducibility or pixel-aligned editing is required.
- **1080p Refiner Workflow & Speed**: Clean-latent refinement already exists via `run_magi2_local_mvp.py refine --input-video <latents.safetensors>` (using `trilinear_upsample_latents`), whereas `magi2_refiner_mlx/pipeline.py` currently only accepts `--input-mp4` (avoid compressed `272p @ 12.5 fps` MP4 inputs, which caused low-light noise/flicker in our first test). Wiring `--input-latent` + 25fps FP32 decode/mux directly into `pipeline.py`, running end-to-end clean `540p -> 1080p` verification, and accelerating the `~40 min` (`2,427 s`) 5-step BF16 runtime are planned next.
- **Apple Silicon Generation & 64 GB Memory Boundary**: Full-resident 40-layer DiT targets **128 GB+ M5 Max** (`~69–72 GiB` peak). M1–M4 Max/Ultra lack M5 NAX and are unbenchmarked (will fall back to standard Metal shaders). `magi2_mlx/stfile.py` already implements 16 KiB `F_NOCACHE` `StreamedLayerSource` / `MixedLayerSource` primitives (currently wired to `text_encoder.py` only, **not yet wired into the 40-layer DiT loop**), so 64 GB Macs cannot run main DiT inference yet (layer streaming is planned after few-step distillation reduces NFE count).
- **Cloud Few-Step Distillation (`magi2_distill/`)**: Local `G0` mock/unit tests (including Gate G activation-checkpointing LoRA slot isolation, sequential hybrid backward, and chunked resume) pass, the curated 100-clip (65-source) CC-BY/CC0 dataset & Colab notebook are prepared, and initial cloud A100-80GB precompute testing identified and patched the Python 3.13 `torch._dynamo` VAE compile guard (`MAGI2_VAE_NO_COMPILE=1`, `TORCH_COMPILE_DISABLE=1`). Full `G1`/`G2` training has not yet completed and no distilled LoRA weights are published yet.

---

## Acknowledgements & License

- **Code**: Licensed under [Apache-2.0](LICENSE).
- **Upstream Models & Training Fork**: Built for [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) (Apache-2.0), [`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) / [`Colnb83/MAGI-2-preview-lowmem`](https://github.com/Colnb83/MAGI-2-preview-lowmem) (Apache-2.0), [`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B) / [`mlx-community/Qwen3.5-27B-OptiQ-4bit`](https://huggingface.co/mlx-community/Qwen3.5-27B-OptiQ-4bit) (Apache-2.0), [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) / `TurboVAED` (Apache-2.0), and [`stabilityai/stable-audio-open-1.0`](https://huggingface.co/stabilityai/stable-audio-open-1.0) (**Stability AI Community License**).
- **Shuttrr (MIT License)**: Streaming `F_NOCACHE` safetensors I/O (`stfile.py`), self-contained 62-layer Qwen3.5 streaming encoder architecture (`text_encoder.py`), and `ema` router-bias / Kernel-Turbo design patterns are gratefully inspired by and cross-checked against [`sarthakrawool/shuttrr`](https://github.com/sarthakrawool/shuttrr) by Sarthak Rawool (MIT License).
- Please review [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) (including the full Shuttrr MIT notice and Stability AI Audio VAE commercial thresholds) before commercial use.
