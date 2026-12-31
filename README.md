**Language:** [English](README.md) | [繁體中文](README.zh-TW.md)

# MAGI-2 MLX

**Pure-MLX (zero PyTorch) Apple Silicon inference for both Sand.ai's MAGI-2 482B flagship (`~27B` active MoE, 44.1 kHz stereo audio, zero-wait `F_NOCACHE` NVFP4 streaming) and MAGI-2 Preview (114B / 6B active full-resident), plus Kernel-Turbo, M5 NAX NVFP4 MoE, Self-Block 3D sparse attention, TaylorSeer/CFG-Cache, streaming Qwen3.5 text encoding, I2V/R2V, 1080p Refiner, LoRA runtime, and single-H100 distillation kit.**

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M5%20Max%20%2F%20MLX%200.33.0-000000?logo=apple)](https://github.com/ml-explore/mlx)
[![Model](https://img.shields.io/badge/Model-MAGI--2%20482B%20%2B%20Preview%20114B-blue)](https://huggingface.co/sand-ai/MAGI-2)
[![Status](https://img.shields.io/badge/Status-v0.5.0%20Pure--MLX%20Quality%20%26%20mHC%20Release-brightgreen)](#new-in-v050-full-wan22_vae-169-seam-fix-fused-metal-mhc--bt709)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-green)](LICENSE)
[![Audio VAE](https://img.shields.io/badge/Audio%20VAE-Stability%20AI%20%2F%20EAR__VAE-orange)](THIRD_PARTY_NOTICES.md)

> **What's New (`v0.5.0` — Full `Wan2.2_VAE`, 16:9 Seam Fix, Fused Metal mHC, `BT.709 colr` & Decoupled Audio):**
> This release upgrades **MAGI-2 482B** pure-MLX quality, correctness, and mHC kernel speed on Apple Silicon:
> - **Pure-MLX full `Wan2.2_VAE` decoder (`110/110 strict=True`, default `--vae-decoder wan22`)**: **`1.854×` sharper faces** and **`1.447×` full-frame sharpness** vs `TurboVAED` for only `+27.9 s` decode overhead (`40.27 s` vs `12.40 s`).
> - **Frame-aligned, self-block-pinned `Sparse30` (`gqa_block_sparse_sdpa`) + I2V `pin_first_frame=True`**: Cures the 16:9 ~3 s horizontal towel-rim seam tear caused by unaligned `q_tile=4096` slicing mid-row across `(1,4,4)` blocks (`w_disc` cliff `0.7076 → 0.4470`).
> - **Fused Metal mHC (`--fast-mhc`) + `fp32` scatter-add MoE**: `mhc_post_metal` **`9.25×`**, `mhc_mix4_metal` **`6.59×`** (bit-exact), `sinkhorn20_compiled` (`1.11–1.17 ms`), `mhc_pre_metal` up to **`4.44×`** (`bf16` chunk `2048`), replacing 64 `argsort`s/layer with `fp32` scatter-add (projected `~13.6 min` for 6-step 540p with full `Wan2.2_VAE` vs `16.45 min` `TurboVAED` in `v0.4.0`).
> - **Playback & Audio fixes**: Proper **`BT.709 tv` + `colr nclx`** MP4 tagging (fixes VLC/player red tint) and decoupled **`--audio-sampler euler`** (eliminates 8-step `UniPC2` double-voice overshoot).
> - **Release video previews**: The `v0.5.0` Release page attaches `magi2_482b_closeup_540p_5s.mp4` (`12m47s`, `896×512 @ 12.5 fps`, `BT.709`) and `magi2_482b_flower_market_1080p_25fps.mp4` (`1920×1088 @ 25 fps`), both rendered with our **internal StereoSurfer acceleration branch (not yet open-sourced)** — see notes below. No public technical Gist accompanies `v0.5.0`.

> **Scope & license note:** `magi2_482b/` runs **MAGI-2 482B** (`sand-ai/MAGI-2` via `mesmertech/MAGI-2-NVFP4`, MAGI Model Community License) with `EAR_VAE` 44.1 kHz stereo audio and `Wan2.2_VAE` / `TurboVAED`. The original `magi2_mlx/` package continues to run **MAGI-2 Preview (114B)** (Apache-2.0). See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## New in `v0.5.0`: Full `Wan2.2_VAE`, 16:9 Seam Fix, Fused Metal mHC & `BT.709`

### 1. Pure-MLX Full `Wan2.2_VAE` vs `TurboVAED` (`1.854×` Sharper Faces, Identical Latent)
<p align="center">
  <img src="assets/vae_ab_turbo_vs_wan22.jpg" width="960" alt="Side-by-side comparison of TurboVAED vs full pure-MLX Wan2.2_VAE decoding the exact same MAGI-2 482B latent" />
</p>

### 2. Fixing the 16:9 ~3s Top-Left Seam Tear (`f35–f37`, `y ≈ 64`)
On `896×512` (`1,792` tokens/latent frame), unaligned `q_tile = 4096` cut across frame 9 row `h=4` at `4 × 4096 = 16,384 = 9 × 1,792 + 256`, orphaning 32 tokens (`w=0..31`) in the tail of the previous tile so they missed their own spatial block. Whole-frame aligned tiles (`_aligned_q_ranges`) + guaranteed self-block pinning (`_pin_self_scores`) eliminate both the visible `t=9, h=4, w=32` tear and a hidden `t=6, h=27, w=24` seam (`3 × 4096 = 12,288`):

<p align="center">
  <img src="assets/closeup_tear_fix_compare.jpg" width="960" alt="1:1 top-left crop before and after frame-aligned self-block-pinned sparse attention across f35 to f38" />
</p>

### 3. 16:9 Large-Face Close-Up Showdown vs MiniMax H3 (`seed = 2027`, `BT.709 tv`)
<p align="center">
  <img src="assets/closeup_3way_magi2_vs_h3.jpg" width="960" alt="3-face close-up comparison across Reference, MAGI-2 482B 540p, MiniMax H3 512p, and MiniMax H3 768p at 0.00s, 2.88s, and 4.80s" />
</p>

| Metric (`896×512` unified grid unless noted, 5 s) | **MAGI-2 482B `540p`*** | **MiniMax H3 `512p`** | **MiniMax H3 `768p`** |
| --- | ---: | ---: | ---: |
| **Wall Time / FPS** | `12m47s` (`766.5 s`) / `12.5 fps` (`65 f`) | **`2m10s` (`130 s`)** / **`24 fps`** (`124 f`) | `5m38s` (`338 s`) / **`24 fps`** (`124 f`) |
| **`f0` Full / 3-Face PSNR vs Ref** | **`32.86 / 31.08 dB`** | `28.19 / 27.03 dB` | `30.25 / 29.13 dB` |
| **Color Bias `R−B` (`f0` / mid)** | **`−0.01 / +0.98`** | `+1.89 / +2.26` | `+1.24 / +2.58` |
| **Dynamic `t1+` 3-Face Sharpness (Lap)** | **`775.7`** (`2.60×` / `1.89×`) | `298.5` | `409.7` (native `173.0`) |
| **`d2` Flicker / `clip%` / Audio RMS** | `6.994` / `0.444%` / `-44.07 dB` | **`5.449`** / **`0.278%`** / `-48.02 dB` | `5.948` / `0.336%` / `-54.61 dB` |

> *`*` The `MAGI-2 482B 540p` close-up MP4 (`12m47s`) and the `1080p@25fps` flower-market MP4 attached to Release `v0.5.0` were generated using our **internal StereoSurfer acceleration branch (not yet open-sourced)**. The public `v0.5.0` codebase ships the exact full `Wan2.2_VAE`, frame-aligned self-block-pinned `Sparse30`, fused Metal mHC (`--fast-mhc`), `BT.709 colr`, and decoupled `--audio-sampler` fixes.*

---

## Previous Release (`v0.4.0`): Pure-MLX MAGI-2 482B NVFP4 on Apple M5 Max 128 GB

Exact same sunlit flower-market spoken-dialogue prompt (`896×512`, `5.0 s`), same M5 Max 128 GB, zero PyTorch:

<p align="center">
  <img src="assets/compare_482b_vs_h3_vs_preview.jpg" width="960" alt="4-way full-frame and 2.2x zoomed comparison: H3 pi-1.5 vs MAGI-2 114B Preview 40-step vs MAGI-2 482B 6-step DMD2 vs MAGI-2 482B 8-step No-LoRA UniPC2" />
</p>

| **482B 6-step DMD2 v3 LoRA (`16.45 min`, `36.99 GiB`)** | **482B 8-step No-LoRA `unipc2_bh2_logsnr` (`19.30 min`, `36.90 GiB`)** |
| :---: | :---: |
| <img src="assets/portrait_482b_6step_dmd2.gif" width="440" alt="MAGI-2 482B 6-step DMD2 v3 GIF" /> | <img src="assets/portrait_482b_8step_unipc2.gif" width="440" alt="MAGI-2 482B 8-step No-LoRA UniPC2 GIF" /> |

| Metric (Same M5 Max 128 GB, `896×512` 5s Flower-Market Prompt) | **MiniMax H3 (`pi-H3 1.5` 4s)** | **MAGI-2 114B Preview (40s)** | **482B 6-step DMD2 v3** | **482B 8-step UniPC2 (No-LoRA)** |
| --- | ---: | ---: | ---: | ---: |
| **Wall Time** | **`62.05 s`** | `20.91 min` | **`16.45 min`** (`987.2 s`) | **`19.30 min`** (`1,158.0 s`) |
| **Per-Step Time** | — | `31.36 s` | `145.5–180.8 s` | **`130.7–145.7 s`** |
| **Resolution / FPS / Frames** | `24 fps` (`124 f`) | `896×512 @ 12.5 fps` | `896×512 @ 12.5 fps` (`65 f`) | `896×512 @ 12.5 fps` (`65 f`) |
| **SSD Streamed / Throughput** | — | Resident | `1,502 GiB` @ `13.25 GiB/s` | **`2,003 GiB`** @ `13.19 GiB/s` |
| **Exposed I/O Wait** | — | — | **`0.03 s` total** | **`0.02 s` total** |
| **Peak MLX Memory** | **`~8.6 GiB`** | `70.37 GiB` | **`36.99 GiB`** | **`36.90 GiB`** |
| **Audio (SR / RMS / Peak)** | `32 kHz` / `-17.87 dB` / `0.809` | `44.1 kHz` / `-31.0 dB` / `0.170` | `44.1 kHz` / `-21.95 dB` / `0.620` | **`44.1 kHz` / `-19.96 dB` / `0.717`** |

### Key 482B Engineering Highlights & Honest Negative Result
- **Curing the `46 GiB` Compressor / `5.8 GiB` Swap Cliff (`437 s/step` -> `145 s/step`)**: Streaming 34 distinct `6.955 GiB` MoE shards without capping MLX's Metal buffer cache bloated macOS compressed memory to `46 GiB` + `5.8 GiB` swap (`5.39 GiB/s` SSD). Setting **`mx.set_cache_limit(12 GiB)`**, switching to a **single reusable staging buffer**, flushing Attention→MoE boundaries, and using **`--resident-layers 0`** locked `active` flat at **`13.10–13.20 GiB`** (`L02–L30`) and pushed SSD throughput to **`13.19–13.97 GiB/s`** with **`wait = 0.02–0.03 s`**.
- **MoE Chunk Double-Buffering (`+67%` single-layer speedup)**: Replacing lazy multi-head accumulation with `mx.async_eval` chunk double-buffering in `run_moe_mlp` cut `B=1` Layer 3–5 steady-state latency from `3.436 s` to **`2.057 s/layer`** (`[2.057, 2.334, 1.725] s`).
- **Always-Dense Edge Layers (`0, 1, 38, 39`)**: Keeps multimodal edge layers 100% dense when `--sparse 0.30` is enabled on MoE layers `2..37`, avoiding high sparse error on Layer 39.
- **Negative Result — Multi-Clip SSD Batching (`B=2/4`) Hurts on M5 Max**: Unlike RTX 5090 setups bottlenecked by slower SSDs (`3.5–11 GB/s`), M5 Max hides `89%–99%` of its `13+ GiB/s` NVMe reads behind GPU compute (`0.02–0.23 s/layer` exposed wait). While `forward_batch` passes hetero-length `B=2` parity (`cos = 0.999985`), `B=2` ran **`0.49×` slower** per clip (`4.223 s` vs `2.057 s/layer`, `47.43 GiB` peak) and `B=4` timed out under memory pressure. Keep **`--batch-size 1`** on M5 Max.

### Quickstart — MAGI-2 482B (`run_magi2_482b.py`)
```bash
# 1. Download companions (~20.5 GiB: TurboVAED, Wan2.2_VAE, Qwen3.5-27B-OptiQ-4bit, optional DMD2 v3 LoRA)
python scripts/fetch_482b_companions.py --conns 8 --include-lora

# 2. Download, verify SHA-256 & convert all 41 NVFP4 shards to 16 KiB-aligned .mg2l (~254 GiB peak with --delete-raw)
python scripts/fetch_and_convert_482b.py --shards 1,2,3,40,41,4-39 --conns 8 --delete-raw

# 3. 6-step DMD2 v3 LoRA (full Wan2.2_VAE + fused Metal mHC + BT.709 colr; ~13.6 min projected on M5 Max 128 GB)
python run_magi2_482b.py \
  --prompt-file path/to/prompt.json \
  --text-embeds outputs/portrait_text_embeds.safetensors \
  --output outputs/portrait_482b_6step_dmd2.mp4 \
  --save-latents outputs/portrait_482b_6step_dmd2_latents.safetensors \
  --sampler euler --audio-sampler euler --steps 6 --resolution 540p --aspect-ratio 16:9 --seconds 5.0 --fps 12.5 \
  --vae-decoder wan22 --fast-mhc --mhc-proj-dtype bf16 \
  --resident-layers 0 --cache-limit-gib 12.0 --sparse 0.30

# 4. 8-step No-LoRA UniPC2 video + decoupled Euler audio (cleanest texture, avoids 2nd-order audio overshoot)
python run_magi2_482b.py \
  --text-embeds outputs/portrait_text_embeds.safetensors \
  --output outputs/portrait_482b_8step_unipc2.mp4 \
  --save-latents outputs/portrait_482b_8step_unipc2_latents.safetensors \
  --no-lora --sampler unipc2 --audio-sampler euler --steps 8 --resolution 540p --aspect-ratio 16:9 --seconds 5.0 --fps 12.5 \
  --vae-decoder wan22 --fast-mhc --mhc-proj-dtype fp32 \
  --resident-layers 0 --cache-limit-gib 12.0 --sparse 0.30

# Optional flags: --image first.png (I2V), --ref-images a.png b.png (R2V), --ref-audios v.wav,
#                 --guide-audio beat.wav (lock audio latent at sigma=0), --lora-first-step 5, --variation 0.2
```

---

## Previous Milestone (`v0.3.0`): MAGI-2 Preview (114B) Showdown vs. MiniMax H3

We initially saw promising downscaled thumbnails from our `6.78 min` distilled `540p 5.0s` run (`scale=0.20`, 16 unguided steps). **Zooming in 2.2×–2.5× on moving focal ROIs (face/eyes/mouth across consecutive frames, hand-touching-sunflower motion, and knit/floral textures) and running the exact same 5-second sunlit flower-market spoken-dialogue prompt on MiniMax H3 (`pi-H3 1.5 4-step DWD` on Apple Silicon Metal4) completely changed our engineering decision:**

| Metric (Same M5 Max 128 GB, Same `896×512` 5s Flower-Market Dialogue Prompt) | **MiniMax H3 (`pi-H3 1.5 4-step DWD`)** | **MAGI-2 MLX 40-step (`sb_balanced + accel_balanced`)** | **MAGI-2 MLX 16-step Distilled (`G2 v1`, `scale=0.20`)** |
| --- | --- | --- | --- |
| **Generation Time** | **`62.05 s` (`1.03 min`)** | `1,254.40 s` (`20.91 min`) | `406.9 s` (`6.78 min`, `3.08×` faster vs. 40s) |
| **Peak GPU / Unified RAM** | **`~8.6 GiB`** (INT8 Attn Cache) | `70.37 GiB` (`0` swap) | `70.37 GiB` (`0` swap, zero LoRA overhead) |
| **Native Frame Rate / Audio** | **`24 fps`** (`124 f`) / `32 kHz` stereo | `12.5 fps` (`61 f`) / `44.1 kHz` stereo | `12.5 fps` (`61 f`) / `44.1 kHz` stereo |
| **2.2× Face & Lip-Sync** | **Winner**: natural matte skin, vivid vowel mouth shapes (`"oo"`/`"ah"`), natural blinking & acting | Ultra-sharp hair/lashes, but glossier skin & mouth nearly frozen across peak-speech consecutive frames | **Zoom exposed flaws**: persistent brown forehead speckles across frames, softer teeth/lips |
| **2.3× Hand & Bouquet Motion** | **Winner**: dynamic hand enter -> touch petals -> exit with realistic 24 fps motion blur | Razor-sharp still-frame hand/petals, but hand freezes statically once placed | Frozen waxy hand; pink peonies melt into dark-outlined purple blobs |
| **2.2× Textures & Background** | Natural knit, necklace, flowers & bokeh (slight 4-step velvet softness) | **Winner (still-frame micro-sharpness)**: DSLR-like knit, pendant, sunflower seeds & tulips | Mushy knit, turquoise pendant vanishes, background stalls melt into painterly blobs |
| **Audible Speech & High-Freq Air** | **`-17.87 dB`**, lively laugh-inhale + expressive delivery (`8–16 kHz`: `0.22%`) | `-31.0 dB`, clean studio delivery, **highest `8–16 kHz` air (`0.63%`)** | `-31.0 dB`, intelligible, but `8–16 kHz` drops `6×` (`0.10%`, duller than 32 kHz H3) |

### 2.2×–2.5× Zoomed ROI Evidence (Never Judge Video Models from Thumbnails Alone!)

| Consecutive 4-Frame Lip-Sync & Face Zoom (`showdown_roi_lipsync_consec.jpg`) | 4-Frame Hand & Sunflower Contact Zoom (`showdown_roi_hand_bouquet.jpg`) |
| :---: | :---: |
| <img src="assets/showdown_roi_lipsync_consec.jpg" width="440" alt="2.2x zoomed consecutive 4-frame face and lip-sync comparison across H3 pi-1.5, MAGI-2 40-step, and MAGI-2 16-step" /> | <img src="assets/showdown_roi_hand_bouquet.jpg" width="440" alt="2.3x zoomed 4-frame hand touching sunflower comparison across H3 pi-1.5, MAGI-2 40-step, and MAGI-2 16-step" /> |

<p align="center">
  <img src="assets/showdown_roi_textures.jpg" width="660" alt="2.2x zoomed hair, knit sweater, necklace, bouquet, and background tulip comparison" />
</p>

### Honest Engineering Takeaway
- **Why we are stopping here**: Because MAGI-2 Preview is a **114B MoE (`66.9 GiB` NVFP4 weights)**, memory bandwidth places a hard physical ceiling on local Apple Silicon speed. Even with a fixed `G2 v2` 8–12 step distillation (`~3.5–5 min`, `70 GiB`, `12.5 fps`), it still cannot match lightweight 4-step Metal engines like MiniMax H3 (`~1 min`, `~8.6 GiB`, `24 fps`) for day-to-day local video production—and its only clear visual edge (40-step static micro-sharpness) degrades sharply under aggressive few-step compression. Similarly, the `6.72B` `1080p` Refiner is bound to Wan2.2 48-channel latents (`~40 min` per 5s clip) and cannot be reused across non-Wan2.2 pipelines.
- **What this repo still delivers**: A complete, PyTorch-free, Apache-2.0 reference engineering blueprint for running 100B+ NVFP4 MoE audio-video DiTs on Apple Silicon MLX (`18.7×` NAX fix, Selected-KV / Self-Block 3D sparse attention, temporal-chunked `Conv2d` VAE, zero-RAM-overhead in-place LoRA merge, true 1-NFE unguided inference, and full cloud distillation diagnostics).

---

## Cloud Distillation Post-Mortem (`G1/G2` on A100-80GB -> Local `G3` Isolation)

We completed a full `350/400`-step fused `rCM + DMD2` distillation run on Colab `A100-SXM4-80GB` (`151.21 s/step`, `37.99 GiB` peak, Ampere SM 80 `uint8` E4M3FN Triton bit-decode `0 diff`, `val_loss = 0.5072` @ step 150 / `0.5152` @ step 350), then ran a **16-case local M5 Max isolation suite** (`272p 5s`, `272p 2s`, `540p 5s`):

<p align="center">
  <img src="assets/g3_distill_isolation_f24.jpg" width="840" alt="5-panel G3 distillation root-cause isolation on 272p snow fox" />
</p>

1. **MLX LoRA / native loader is 100% bug-free**: All `838` native tensors match base weights (`cos = 0.9999–1.0000`); `NativeOnly` (`alpha_scale=0.0, native_blend=1.0`, Panel 2) produces clean, natural video (`clip = 3.31%`).
2. **Exact root cause of `scale=1.0` over-saturation**: Even at the exact `2.0s` training duration (Panel 4, `clip = 17.09%`, `lat_a = +74.8%`), `scale=1.0` `UniPC-2` deep-fries contrast and audio. The smoking gun is in [`magi2_distill/objectives.py`](magi2_distill/objectives.py) (`grad = (x0_fake - x0_real) / mean(|x0_gen - x0_real|)`): as the student converges toward the CFG=5/7 teacher, the denominator collapses and over-amplifies gradients, compounded by unrescaled `audio_cfg = 7.0` (`audio_cfg_rescale = 0.0`) and zero-token `empty_ctx` instead of `DEFAULT_NEGATIVE_PROMPT`.
3. **Stochastic Consistency (`CM-ReNoise`) + Audio Decoupling discovery**: Running `CM-ReNoise` 8 steps (`35.8 s`, `11.8×` faster) eliminates over-saturation on video, but stochastic re-noising destroys AudioVAE phase coherence (`wav = -97.5%` silence). Decoupling **video `CM-ReNoise 8s` + audio deterministic `Euler 8s`** (Panel 5, `16.8 s` for `2.0s`) keeps crisp fur and rescues audio back to `-28.5%`.
4. **Local MLX fixes shipped in `v0.3.0`**: True 1-NFE unguided mode in `magi2_mlx/solver.py` + `run_magi2_local_mvp.py` (`--video-cfg 1.0 --audio-cfg 1.0`), plus `retain_base_snapshot=False` in-place streaming merge in `magi2_accel_ext/lora_mlx.py` (eliminating the `+13 GiB` base-snapshot RAM spike with `0.0` bit-exact parity).

---

## Open Problems — Call for Community Contributors

We are concluding our active work at `v0.3.0`, leaving clear entry points for anyone who wants to push MAGI-2 on Apple Silicon further:

1. **Fix `G2 v2` Few-Step Distillation (`magi2_distill/objectives.py`, `train_distill.py`)**: Clamp or remove the collapsing `norm_v`/`norm_a` denominator in `hybrid_student_loss` / `dmd2_generator_loss` (or run pure Guided Velocity + rCM first), replace zero-token `empty_ctx` with `DEFAULT_NEGATIVE_PROMPT`, set `audio_cfg_rescale >= 0.5`, mix 2s–5s clips, and gate checkpoints on **real 8–16 step rollout + zoomed ROI crops + decoded WAV RMS** (never single-step `sigma=0.5` loss alone).
2. **Decoupled Video/Audio Consistency Sampler (`run_magi2_local_mvp.py`)**: Expose `--sampler cm_decoupled` (stochastic `CM-ReNoise` for video latents + deterministic `Euler`/`UniPC` for audio latents) to unlock 8-step (`~35 s` @ 272p / `~3.3 min` @ 540p) generation without destroying AudioVAE coherence.
3. **64 GB Mac Support via 40-Layer DiT Streaming (`magi2_mlx/stfile.py` -> `model.py`)**: `StreamedLayerSource` and `MixedLayerSource` (16 KiB `F_NOCACHE`) are already built and verified for the 62-layer text encoder, but not yet wired into the 40-layer DiT loop.
4. **Clean-Latent `1080p@25fps` Refiner Pipeline & Speedup (`magi2_refiner_mlx/pipeline.py`)**: Wire `--input-latent` + 25 fps FP32 TurboVAED decode directly into `pipeline.py` (bypassing lossy MP4 re-encoding) and explore NVFP4/INT8 quantization or Window-Local GQA kernel fusion to bring the `~40 min` 5-step BF16 runtime down.
5. **M1–M4 Max/Ultra Benchmarks & Custom Metal Sparse SDPA**: Measure non-NAX Apple Silicon throughput and fuse Selected-KV block-sparse attention into a dedicated Metal kernel.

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
- **LoRA Runtime (`magi2_accel_ext/lora_mlx.py`) & Cloud Distillation Kit (`magi2_distill/`)**: Static weight merging with `0.0` error snapshot `unmerge()`/`set_strength()`, plus **`retain_base_snapshot=False` zero-RAM-overhead in-place merging** (avoiding `+13 GiB` duplicate base snapshots on 40-layer models) and true **1-NFE unguided inference** (`--video-cfg 1.0 --audio-cfg 1.0`, `--lora-native-blend`, `--text-embeds`), alongside fused single-forward `rCM` + dual-LoRA `DMD2` distillation code (`MAGI2_H100_Distillation_G1_G2.ipynb`).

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
| 540p 5s 16-step Unguided Distilled Portrait (`G2 v1`, `scale=0.20`, 16 NFEs) | **Measured** | **`406.9 s` (`6.78 min`, `3.08×` vs. 40s)** + `9.20 s` decode *(zoomed ROI shows forehead speckles & softer textures vs. 40s & H3)* | `70.37 GiB` |
| 272p 5s 16/12-step Unguided / 8-step `CM-ReNoise` (true 1-NFE) | **Measured** | **`72.0 s` (16s) / `64.3 s` (12s) / `35.8 s` (CM 8s, `11.8×`)** *(see G3 post-mortem)* | `69.01 GiB` |
| Reference Opponent: MiniMax H3 (`pi-H3 1.5 4-step DWD`, same M5 Max, 540p 5.17s) | **Measured** | **`62.05 s` (`1.03 min`)** @ **`24 fps`** *(won 2.2× zoomed lip-sync, hand motion & skin realism)* | **`~8.6 GiB`** |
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
# Optional LoRA adapter + true 1-NFE unguided inference (add to generate):
#   --lora-adapter path/to/adapter.safetensors --lora-scale 0.20 --lora-native-blend 0.20 --video-cfg 1.0 --audio-cfg 1.0
# Optional precomputed text embeddings (skip loading Qwen3.5):
#   --text-embeds outputs/text_embeds.safetensors

# Decode video + audio in an isolated OS process and mux MP4
python run_magi2_local_mvp.py decode \
  --latents outputs/magi2_540p_5s_latents.safetensors \
  --out-mp4 outputs/magi2_540p_5s.mp4
```

> **Note:** If `--text-encoder-dir` and `--prompt` are omitted, `generate` falls back to pre-computed embeddings in `golden_ref/text_embeds.safetensors`. Override paths via `MAGI2_MLX_HOME` and `MAGI2_GOLDEN_DIR`.

### 4. Run 1080p Refiner (clean preview latent or experimental MP4 pipeline)
```bash
# Option A (recommended for clean preview latents): refine saved 540p/272p latents directly via trilinear upsampling
# (One-command --input-latent + 25fps FP32 decode/mux inside magi2_refiner_mlx.pipeline is left as an Open Problem for contributors.)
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
├── magi2_482b/              # v0.4.0 pure-MLX MAGI-2 482B NVFP4: layer.py (.mg2l), lora.py, model.py (streaming/UniPC2/R2V), text.py, ear_vae.py
├── run_magi2_482b.py        # v0.4.0 end-to-end pure-MLX 482B CLI (T2V / I2V / R2V / guide-audio / variation)
├── magi2_mlx/               # 40-layer Preview DiT, NVFP4 MoE, mHC, Selected-KV SDPA, F_NOCACHE stfile, Qwen3.5 streaming TE, I2V, FlowUniPC
├── magi2_vae_mlx/           # Pure-MLX TurboVAED, Wan2.2 I2V Encoder, Stable Audio Oobleck AudioVAE, 441/512 sinc & A/V stitch
├── magi2_accel_ext/         # Self-Block 3D sparse attention selector & LoRA runtime static-merge / hot-swap
├── magi2_refiner_mlx/       # 30-layer 1080p@25fps Refiner (Window-Local GQA, trilinear upsampler, 3-stage pipeline)
├── magi2_distill/           # Single-H100 80GB rCM + DMD2 few-step distillation suite & Colab notebook
├── attn_lab/                # Attention Lab sparse vs. dense vs. 4D bool mask benchmark suite
├── accel_lab/               # Calibrated per-layer 3D block-sparse schedules (quality / balanced / fast)
├── scripts/                 # Offline weight downloader, verifier & OptiQ-4bit 16 KiB shard converter
├── assets/                  # Measured 540p portrait & 272p GIFs, 2.2x zoomed H3 showdown & G3 isolation plates
├── docs/                    # Detailed bilingual benchmarks, G1-G3 post-mortem, H3 showdown & 11 engineering findings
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

## Current Limitations & Handoff Status (`v0.3.0` Archival Milestone)

- **Active Development Concluded**: We are wrapping up at `v0.3.0` and will not pursue `G2 v2` retraining or `1080p` Refiner speedup ourselves (see the [Same-Prompt Showdown vs. MiniMax H3](#project-status-why-we-are-stopping-here--same-prompt-showdown-vs-minimax-h3) and [Open Problems](#open-problems--call-for-community-contributors) above for the exact evidence and engineering blueprint if you want to fork and continue).
- **Zero-Training Acceleration Tradeoff**: `sb_balanced + TaylorSeer + CFG-Cache` is an approximate fast sampling path validated clean on both 540p portrait speech and 272p fox, but shifts exact pixel trajectories (e.g., 272p pixel PSNR `16.03 dB` vs. latent PSNR `26.08 dB` / `cos = 0.8825`). Disable `--taylor-mode` and `--enable-cfg-cache` (or use `--preset dense`) when strict seed reproducibility or pixel-aligned editing is required.
- **Cloud Distillation (`G2 v1` Post-Mortem)**: We completed `350/400` fused `rCM + DMD2` steps on A100-80GB (`151.21 s/step`, `37.99 GiB` peak), verified exact MLX weight loading (`cos = 0.9999–1.0000`), and isolated why `scale=1.0` over-saturates (collapsing DMD2 denominator in `objectives.py`, unrescaled `audio_cfg=7.0`, zero-token `empty_ctx`). Because `G2 v1` failed our zoomed-ROI G3 quality gate, **no production LoRA is released on Hugging Face**; however, the raw `step 350` diagnostic checkpoint ([`debug_only_g2v1_step350_oversat_not_for_prod.safetensors`](https://github.com/stereosurfer/magi2-mlx/releases/tag/v0.3.0), `403 MB`) is attached to the `v0.3.0` GitHub Release strictly for reproducing G3 isolation or testing `--sampler cm_decoupled` locally without re-running A100 training.
- **1080p Refiner Workflow & Speed**: Clean-latent refinement exists via `run_magi2_local_mvp.py refine --input-video <latents.safetensors>`, while `magi2_refiner_mlx/pipeline.py` only accepts `--input-mp4` (avoid compressed `272p @ 12.5 fps` MP4 inputs) and takes `~40 min` (`2,427 s`) for 5 BF16 steps. Because it is locked to Wan2.2 48-channel latents, we did not invest further time optimizing it.
- **Apple Silicon Generation & 64 GB Memory Boundary**: Full-resident 40-layer DiT targets **128 GB+ M5 Max** (`~69–72 GiB` peak). M1–M4 Max/Ultra lack hardware NAX and are unbenchmarked. `magi2_mlx/stfile.py` streaming primitives are currently wired only to `text_encoder.py`, not yet into the 40-layer DiT loop.

---

## Acknowledgements & License

- **Code**: Licensed under [Apache-2.0](LICENSE).
- **Upstream Models & Training Fork**: Built for [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) (Apache-2.0), [`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) / [`Colnb83/MAGI-2-preview-lowmem`](https://github.com/Colnb83/MAGI-2-preview-lowmem) (Apache-2.0), [`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B) / [`mlx-community/Qwen3.5-27B-OptiQ-4bit`](https://huggingface.co/mlx-community/Qwen3.5-27B-OptiQ-4bit) (Apache-2.0), [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) / `TurboVAED` (Apache-2.0), and [`stabilityai/stable-audio-open-1.0`](https://huggingface.co/stabilityai/stable-audio-open-1.0) (**Stability AI Community License**).
- **Shuttrr (MIT License)**: Streaming `F_NOCACHE` safetensors I/O (`stfile.py`), self-contained 62-layer Qwen3.5 streaming encoder architecture (`text_encoder.py`), and `ema` router-bias / Kernel-Turbo design patterns are gratefully inspired by and cross-checked against [`sarthakrawool/shuttrr`](https://github.com/sarthakrawool/shuttrr) by Sarthak Rawool (MIT License).
- Please review [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) (including the full Shuttrr MIT notice and Stability AI Audio VAE commercial thresholds) before commercial use.
