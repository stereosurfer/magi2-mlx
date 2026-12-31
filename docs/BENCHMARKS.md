**Language:** [English](BENCHMARKS.md) | [繁體中文](BENCHMARKS.zh-TW.md) | [Back to README](../README.md)

# MAGI-2 MLX Benchmarks & Engineering Findings (Wave 1 → v0.3.0 Final)

- **Test Hardware**: Apple M5 Max (`applegpu_g17s`, 128 GB unified memory, hardware NAX, `max_recommended_working_set_size = 115,448,725,504 bytes` = `107.52 GiB`, `iogpu.wired_limit_mb = 0`). *(All measurements below are from M5 Max; M1–M4 Max/Ultra lack hardware NAX, fall back to standard Metal shaders, and have not been benchmarked.)*
- **Runtime**: Python `3.14.10`, `mlx 0.32.5` (`mlx-metal 0.32.5`), pure-MLX inference with zero PyTorch runtime dependency
- **Scope Boundary**: Sand.ai **MAGI-2 Preview** (~114B total / ~6B active, Apache-2.0) via `colinb83/MAGI-2-preview-NVFP4` (boundary layers `0, 1, 38, 39` kept in `bfloat16`/`float32`)
- **Methodology**: Every **Measured** timing below comes directly from real M5 Max JSON telemetry receipts; **Projected** or **In-Progress** items are explicitly marked.

---

## 1. Wave 1: Kernel & Operator Breakthroughs

| Experiment | Reference Baseline | Measured M5 Max Result | Significance |
| --- | --- | --- | --- |
| **MoE single layer M5 NAX fix** (`S=58,112`, `gs=64`, same M5 Max) | v1 passing `lhs_indices` + uncompiled SwiGLU-7: `5,841.51 ms` | **`312.04 ms`** (NVFP4 `chunk8k` **`384.39 ms`**, peak `5.396 GiB`, `rel_l2 = 0.0`) | **18.7× faster** same-chip kernel-path fix (not M5 vs. M1–M4), flipping feasibility from NO-GO to GO |
| **540p 10s 40-layer full-resident forward** (`S=58,112`) | Cloud A100-40GB SSD streaming: `429.85 s/CFG step` | **`83.92 s`** single pass (2-pass CFG `167.83 s`), peak **`70.167 GiB`**, `vm_pressure = 1` | **2.56× faster** than A100-40GB SSD streaming (`3.71×` vs. cold `622.99 s`) |
| **Selected-KV 3D Block-Sparse SDPA** (540p single layer) | Dense SDPA: `1,306.36 ms/L` (`1.330 GiB`) | `top30_qt1024`: **`482.94 ms/L`** (**2.71×**, `rel_l2=0.00234`)<br>`top10_qt2048`: **`147.53 ms/L`** (**8.85×**) | Passing 4D bool mask to MLX SDPA does not skip tiles and runs **1.16×–1.30× slower** |
| **Pure-MLX `TurboVAED` decode** (`[1,48,3,16,28] -> [1,3,9,256,448]`) | MLX `nn.Conv3d`: `10.804 GiB` peak | Temporal-chunked `Conv2d`: **`419.26 ms`**, **`1.6428 GiB`** peak, **`0.0` diff** | **6.6× lower peak memory**, `80/80` tensors strict |
| **Pure-MLX `AudioVAE` + `441/512` Fourier sinc resample** | Unchunked single graph: `6.1544 GiB` | Decode **`160.41 ms`** (`2.783 GiB` peak) + resample **`37.86 ms`** (`5.364e-7` max abs vs. SciPy) | `291/291` tensors `strict=True` + 20 ms raised-cosine crossfade |

### 540p Bottleneck Breakdown (`S=58,112`)
After fixing the same-machine M5 NAX MoE path (`18.7×` over the naive `lhs_indices` + uncompiled baseline), **Attention accounts for 74.1% of forward time**:
- **Attention × 40 layers**: `57.80 s` (`74.1%`, of which Dense SDPA is `52.25 s–52.37 s`)
- **Multi-Head MoE × 36 layers**: `13.63 s` (`17.5%`)
- **Shared + Modality Experts + Split/Merge + mHC × 36 layers**: `5.73 s` (`7.3%`)
- **Dense MLP × 4 layers**: `0.87 s` (`1.1%`)

### Attention Lab: Selected-KV 3D Block-Sparse (`S=58,112`, `B=1, H=24, D=128, bfloat16, sinks=(24,)`)

| Config (`B_tok`, `q_tile`, Top-K) | Eff. KV Tokens (%) | Median (ms/layer) | Speedup vs. Dense | Proj. 40L SDPA (s) | Peak Mem (GiB) | `rel_l2` (Peaked Q/K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `btok128_qt2048_top10` | `6,784` (11.7%) | **147.53** | **8.85×** | **5.90** | `2.575` | `0.84552` |
| `btok128_qt1024_top10` | `6,784` (11.7%) | **184.52** | **7.08×** | **7.38** | `2.575` | `0.16782` |
| `btok128_qt2048_top20` | `12,416` (21.4%) | **316.83** | **4.12×** | **12.67** | `2.769` | `0.16899` |
| `btok128_qt1024_top20` | `12,416` (21.4%) | **330.26** | **3.96×** | **13.21** | `2.769` | **`0.01761`** |
| `btok64_qt2048_top20` | `12,416` (21.4%) | **302.26** | **4.32×** | **12.09** | `2.780` | `0.16695` |
| `btok128_qt2048_top30` | `18,176` (31.3%) | **421.15** | **3.10×** | **16.85** | `2.966` | `0.07264` |
| `btok128_qt1024_top30` | `18,176` (31.3%) | **482.94** | **2.71×** | **19.32** | `2.966` | **`0.00234`** |
| `btok128_qt1024_top50` | `29,568` (50.9%) | **788.01** | **1.66×** | **31.52** | `3.357` | **`0.00197`** |

---

## 2. Wave 2: Kernel-Turbo & Self-Block 3D Sparse (`10s` Full-Length)

| Run / Geometry | Dense Step Time | Self-Block Balanced Step Time | Speedup & Output Consistency | System Telemetry |
| --- | --- | --- | --- | --- |
| **Initial Dense MVP (`272p 5s`, 40 steps, 80 NFEs)** | **`753.07 s`** (`18.83 s/step`) + `4.96 s` decode | — | First full-local `448×256` + 44.1 kHz stereo MP4 | Peak **`69.993 GiB`**, `vm_pressure_max = 1`, `0.0 MB` swap |
| **Wave 2 Kernel-Turbo (`272p 10s`, `14,336` vid tokens)** | `11.60 s` (1-NFE) / **`23.20 s/step`** | **`10.32 s`** (1-NFE) / **`20.65 s/step`** | **`1.124×`**; `pred_v cos = 0.9987`, `pred_a cos = 0.9974` | Peak `70.793 GiB`, `vm_pressure = 1`, `swap_delta = -16.0 MB` |
| **Wave 2 Kernel-Turbo (`540p 10s`, `57,344` vid tokens)** | `84.88 s` (1-NFE) / **`169.75 s/step`** | **`58.72 s`** (1-NFE) / **`117.44 s/step`** | **`1.445×`**; `pred_v rel_l2 = 0.0465, cos = 0.9990`, `pred_a rel_l2 = 0.0275, cos = 0.9996` | Peak `71.986 GiB`, `vm_pressure = 1`, `swap_delta = -24.0 MB` |
| **LoRA Static Merge & Hot-Swap (`magi2_accel_ext`)** | `13/13` target layers | FP32 `rel_l2 = 0.0`; BF16 `max_rel_l2 = 4.88e-5` | `unmerge()` & `set_strength()` diff = `0.0` | Synthetic & real-slice verified |

---

## 3. Wave 3: End-to-End Zero-Training Acceleration (`272p 5s` & `540p 5s`)

Pipeline stack: **Kernel-Turbo (`ema` router bias, `12 GiB` cache cap, no redundant syncs) + Self-Block 3D Sparse (`balanced`, warmup 6 steps, `min_sparse_blocks=64`, protected layers `0/1/38/39`) + TaylorSeer (`order=2`) + CFG-Cache + `AudioRMSDriftGuard`** across `40` denoising steps (`cfg_rescale=0.35`, `audio_cfg_rescale=0.0`):

| Mode & Resolution | NFEs (vs. 80) | Denoise Total (Mean / Step) | Speedup | Measured Quality, Audio & System Telemetry |
| --- | ---: | ---: | ---: | --- |
| Initial Dense MVP (`272p 5s`) | 80 | `753.07 s` (`18.83 s`) | `1.00×` | Peak `69.993 GiB`, `0.0 MB` swap |
| **`dense_off` (`272p 5s`)** | 80 | **`422.49 s`** (`10.562 s`) | **`1.78×`** vs. MVP | Peak **`69.024 GiB`**, `vm_pressure = 1`, `swap_delta = -84.94 MB`; `audio_raw_rms = -55.50 dB` (`peak = 0.00606`) |
| **`sb_balanced_accel_balanced` (`272p 5s`)** | **50** (`14` Taylor + `2` CFG-Cache + `10` force refresh) | **`252.00 s` (`4.20 min`, `6.300 s`)** | **`1.677×`** vs. `dense_off`<br>**`2.99×`** vs. MVP | Peak **`69.025 GiB`**, `vm_pressure = 1`, `swap_delta = -132.94 MB`; Latent PSNR **`26.08 dB`** (`cos = 0.8825`); decoded `std = 86.759` vs. `85.882`, crisp fur/pine/snow with zero ghosting; `audio_raw_rms = -47.65 dB`, `peak = 0.01745`, `cos = 0.8883` (`13` clamps / `10` force refreshes) |
| **`sb_balanced_accel_balanced` (`540p 5s`, `896×512`, Snow Fox)** | **47** (`13` Taylor + `7` CFG-Cache + `4` force refresh) | **`1,156.94 s` (`19.28 min`, `28.924 s`)** + `6.20 s` decode | `nfe_speedup = 1.702×` | Peak **`70.326 GiB`**, `vm_pressure = 1`, `swap_delta = -80.0 MB`; sharper fur & pine needles than 272p; single-scene snow-burst occlusion & `audio_peak = 1.0` transient (`raw_rms = -37.33 dB`), not a `540p` sparse bug (confirmed clean by the Portrait run below with identical settings) |
| **`sb_balanced_accel_balanced` (`540p 5s`, `896×512`, Flower-Market Portrait + Speech)** | **51** (`14` Taylor + `1` CFG-Cache + `12` force refresh) | **`1,254.40 s` (`20.91 min`, `31.36 s`)** + `8.73 s` decode | `nfe_speedup = 1.569×` | Peak **`70.369 GiB`**, `vm_pressure = 1`, `0.0 MB` swap; **Full local showcase with live `OptiQ-4bit` 3,914-char JSON prompt**: symmetrical eyes/teeth, natural 5-finger hand touching sunflower petals, vibrant colors, clean English speech `raw_rms = -29.92 dB` (`peak = 0.1699`) |

---

## 4. Wave 3: Offline Encoders & `1080p@25fps` Refiner

| Component | Checkpoint / Geometry | Measured M5 Max Performance |
| --- | --- | --- |
| **`Qwen3.5-27B-OptiQ-4bit` Streaming Text Encoder** | `16.70 GB` converted to 62 × 16 KiB-aligned shards (`207` 8-bit overrides + 8-bit embed, `source_norms_pre_added=True`) | Convert **`7.474 s`**; blind parity vs. PyTorch BF16 golden embeds: **`fox_cond cos = 0.982954`** (`rms ratio = 0.9883`), **`neg_uncond cos = 0.990323`** (`rms ratio = 0.9954`); encode `[11, 5120] bfloat16` **`1.969 s`** (`init 0.224 s` + `encode 1.744 s`), peak **`0.7719 GiB`** |
| **Pure-MLX `Wan2.2` I2V Encoder** | `Wan2.2_VAE.pth` (`2.82 GB`, `86/196` encoder keys `strict=True`) | FP32 `T=1 rel_l2 = 2.60e-5` (`T=5: 2.73e-5`); `[256×448]` load + encode **`0.251 s`** (`2.6721 GiB` peak) |
| **`1080p@25fps` Refiner (`6.72B`, 30-layer Window-Local GQA)** | `weights/ckpt/refiner` (`13.48 GB`, 3 shards, `280/280` tensors `strict=True`) | Unit parity `9/9 PASS` (`minidit bf16 rel_l2 = 0.0077`, `trilinear = 5.6e-8`); full `1920×1088@25fps` 5-step MP4 pipeline **`2,427.476 s`** (`Stage 1: 57.865 s`, `Stage 2: 2,242.931 s`, `Stage 3: 126.599 s`), peak locked at **`46.492 GiB`** (`0` swap). *(Note: first run re-encoded compressed `272p` MP4 in `bf16`, causing low-light flicker; wiring `--input-latent` + 25 fps FP32 decode directly into `pipeline.py` is left as an Open Problem for contributors.)* |

---

## 5. Cloud Distillation (`G1/G2` on A100-80GB) & 16-Case Local M5 Max `G3` Isolation

### 5.1 Cloud `G1/G2 v1` Telemetry (`Colab A100-SXM4-80GB`, `magi2_distill/`)
- **Dataset & Offline Caching**: 100 public CC-BY/CC0 clips (`65` distinct sources, `max <= 2` per source, 80% live-action / 20% animation, 272p `2.0 s` clips + manual per-clip captions), cached offline via 62-layer streaming text encoder (`anchor_max_abs_diff = 0.0`).
- **Ampere SM 80 NVFP4 Fix**: Added pure-Triton `uint8` E4M3FN bit-decode (`0 diff` bit-exact) plus `TORCH_COMPILE_DISABLE=1` guard for Python 3.13, enabling single-GPU training on A100-80GB without H100 FP8 hardware (`G1a = 40.55 GiB`, `G1c = 37.54 GiB` PASS).
- **Fused Single-Forward `rCM + DMD2` (`dmd_every=2`, `rank=16`, `alpha=16`, `344` LoRA + `838` native targets)**: Reduced step latency from `288.8 s` to **`151.21 s/step`** (`max_peak_vram = 37.99 GiB`). Completed **`350/400` steps** before clean stagnation early-stop (`195.81 CU` in G2; `227.43 CU` full campaign):
  - Best single-step validation (`sigma=0.5`): **step 150 `val_loss = 0.5072`** (`val_audio_rms_rel_diff = -3.64%`), **step 350 `val_loss = 0.5152`** (`+4.39%`, `gate_pass = True`).
  - **Key lesson**: Passing single-step `sigma=0.5` validation did **not** guarantee multi-step rollout quality—exposed immediately on local M5 Max G3 testing below.

### 5.2 Local M5 Max `G3` 16-Case Root-Cause Isolation (`272p 5s/2s` & `540p 5s`, True 1-NFE Unguided)
All local runs used our `v0.3.0` engine fixes (`magi2_mlx/solver.py` true 1-NFE unguided mode + `magi2_accel_ext/lora_mlx.py` `retain_base_snapshot=False` zero-RAM-overhead in-place merge, `0.0 MB` swap):

| Case & Geometry | Sampler / Steps (NFEs) | Adapter Settings | Denoise Time (Speedup) | Peak MLX Mem | `video_clip_pct` | `lat_a_rms` vs. 40s | Decoded WAV vs. 40s | Visual / Diagnostic Takeaway |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dense_off` Baseline (`272p 5s`)** | UniPC-2 / 40s (80 NFE) | None (CFG 5/7) | `422.49 s` (`1.00×`) | `69.02 GiB` | — | `0.00%` | `0.00%` (`-55.5 dB`) | Clean reference baseline |
| **`base_unguided_16s` (`272p 5s`)** | UniPC-2 / 16s (16 NFE) | None (CFG 1/1) | `75.63 s` (`5.59×`) | `69.01 GiB` | `2.98%` | `-10.66%` | `-29.09%` | Clean, slightly muted without CFG |
| **`step150_unguided_16s` (`272p 5s`)** | UniPC-2 / 16s (16 NFE) | `s150`, `scale=1.0`, `nat=1.0` | `72.04 s` (`5.86×`) | `69.01 GiB` | **`11.97%`** | **`+64.71%`** | `-79.28%` | Heavily over-saturated; already baked in by step 150 |
| **`step350_unguided_16s` (`272p 5s`)** | UniPC-2 / 16s (16 NFE) | `s350`, `scale=1.0`, `nat=1.0` | `86.77 s` (`4.87×`) | `69.01 GiB` | **`13.28%`** | **`+63.25%`** | `-72.11%` | Deep-fried contrast & audio latent overshoot |
| **`step350_unguided_12s` (`272p 5s`)** | UniPC-2 / 12s (12 NFE) | `s350`, `scale=1.0`, `nat=1.0` | `64.28 s` (`6.57×`) | `69.01 GiB` | **`13.20%`** | **`+58.80%`** | `-77.89%` | Same over-saturation at 12 steps |
| **`iso_nativeonly_5s` (`272p 5s`)** | UniPC-2 / 16s (16 NFE) | `s350`, `scale=0.0`, `nat=1.0` | `74.9 s` (`5.64×`) | `69.01 GiB` | **`3.31%`** | `-8.55%` | `-19.46%` | **Clean & natural** — proves MLX loader & 838 native keys (`cos=0.9999–1.0000`) are 100% bug-free |
| **`iso_sc020_5s` (`272p 5s`)** | UniPC-2 / 16s (16 NFE) | `s350`, `scale=0.20`, `nat=0.20` | `80.4 s` (`5.25×`) | `69.01 GiB` | **`4.29%`** | **`+2.79%`** | `-44.83%` | Sweet spot for `G2 v1` adapter on 272p snow fox |
| **`iso_s350_unipc16_2s` (`272p 2s`, in-dist.)** | UniPC-2 / 16s (16 NFE) | `s350`, `scale=1.0`, `nat=1.0` | `34.3 s` | `69.01 GiB` | **`17.09%`** | **`+74.79%`** | **`+490.99%`** | **Smoking gun**: even MORE deep-fried at exact `2.0 s` training length -> training objective bug, not duration extrapolation |
| **`cm_8s_sh5` (`272p 5s`)** | CM-ReNoise / 8s (8 NFE) | `s350`, `scale=1.0`, `nat=1.0` | **`35.82 s` (`11.8×`)** | `69.01 GiB` | `4.91%` | `-6.82%` | **`-97.54%`** (`-87.7 dB`) | Clean video at `f030`, cyan drift by `f060`; stochastic re-noising collapses AudioVAE to silence |
| **`iso_s350_cm8_eulaud_2s` (`272p 2s`)** | Video CM8 + Audio Euler8 (8 NFE) | `s350`, `scale=1.0`, `nat=1.0` | **`16.8 s`** | `69.01 GiB` | **`4.89%`** | `+57.87%` | **`-28.51%`** | **Decoupling breakthrough**: crisp video + rescued audio |
| **`portrait_540p_5s_sc020_16s` (`540p 5s`)** | UniPC-2 + `sb_balanced` (`warmup=4`) / 16s (16 NFE) | `s350`, `scale=0.20`, `nat=0.20` | **`406.9 s` (`6.78 min`, `3.08×` vs. 40s)** + `9.20 s` decode | **`70.37 GiB`** | `2.13%` | — | **`-3.45%`** (`raw -30.22 dB`) | Thumbnails looked clean, but `2.2×` zoomed ROI revealed forehead speckles, vanished pendant & soft textures (see Section 6) |

<p align="center">
  <img src="../assets/g3_distill_isolation_f24.jpg" width="840" alt="5-panel G3 distillation root-cause isolation on 272p snow fox" />
</p>

---

## 6. Same-Prompt `540p` Zoomed-ROI Showdown vs. MiniMax H3 & Why We Stop at `v0.3.0`

Evaluating `portrait_540p_5s_sc020_16s.mp4` (`6.78 min`) solely from downscaled full-frame thumbnails initially looked encouraging. Switching to a strict **2.2×–2.5× focal-ROI tracking inspection** (consecutive speaking frames around face/eyes/mouth, 4-frame hand-touching-sunflower motion, knit/jewelry/floral micro-textures, plus listening & FFT spectral analysis) against **MiniMax H3 (`pi-H3 1.5 4-step DWD` on Apple Silicon Metal4)** running the exact same sunlit flower-market spoken-dialogue prompt (`"Look at these colors, the whole market smells like summer!"`) on the same M5 Max 128 GB reversed the production decision:

| Metric (Same M5 Max 128 GB, `896×512` 5s Flower-Market Portrait + English Speech) | **MiniMax H3 (`pi-H3 1.5 4-step DWD`)** | **MAGI-2 MLX 40-step (`sb_balanced + accel_balanced`)** | **MAGI-2 MLX 16-step Distilled (`G2 v1`, `scale=0.20`)** |
| --- | --- | --- | --- |
| **Wall-Clock Generation** | **`62.05 s` (`1.03 min`)** | `1,254.40 s` (`20.91 min`) + `8.73 s` decode | `406.9 s` (`6.78 min`) + `9.20 s` decode |
| **Peak GPU / Unified Memory** | **`~8.6 GiB`** (INT8 Attn Cache, `9.8 GiB` peak stage) | `70.37 GiB` (`0.0 MB` swap) | `70.37 GiB` (`0.0 MB` swap, zero LoRA RAM overhead) |
| **Native Frame Rate & Audio** | **`24 fps` (`124 f`, `5.17 s`)** / `32 kHz` stereo | `12.5 fps` (`61 f`, `5.0 s`) / `44.1 kHz` stereo | `12.5 fps` (`61 f`, `5.0 s`) / `44.1 kHz` stereo |
| **Audio RMS & `8–16 kHz` Spectral Air** | **`-17.87 dB`**, expressive laugh-inhale + natural delivery (`8–16 kHz`: `0.22%`) | `-31.0 dB` (`raw -29.92 dB`), **highest `8–16 kHz` air (`0.63%`)**, flatter intonation | `-31.0 dB` (`raw -30.22 dB`), intelligible, but **`8–16 kHz` collapses `6×` to `0.10%`** (duller than 32 kHz H3) |
| **2.2× Consecutive-Frame Face & Lip-Sync** | **Winner**: matte real-camera skin, vivid `"oo"`/`"ah"` vowel shapes, natural blinking & gaze | Ultra-sharp hair/eyelashes, but glossier AI-like skin and mouth nearly frozen over 4 peak-speech frames | **Zoomed flaws exposed**: persistent brown forehead speckles across 6 frames, soft/smudged lips & teeth |
| **2.3× 4-Frame Hand & Sunflower Motion** | **Winner**: dynamic enter -> touch petals -> exit arc with realistic 24 fps motion blur | Razor-sharp still-frame hand & petals, but hand freezes statically once touching | Frozen waxy fingers; pink peonies melt into dark-outlined purple blobs |
| **2.2× Knit, Necklace & Background** | Natural yellow knit, turquoise pendant, flowers & soft bokeh (minor 4-step softness) | **Winner (still-frame micro-sharpness)**: DSLR-like knit weave, pendant, sunflower seeds & tulips | Mushy knit, **turquoise necklace disappears**, background stalls melt into painterly blobs |

| Consecutive 4-Frame Lip-Sync & Face Zoom (`showdown_roi_lipsync_consec.jpg`) | 4-Frame Hand & Sunflower Contact Zoom (`showdown_roi_hand_bouquet.jpg`) |
| :---: | :---: |
| <img src="../assets/showdown_roi_lipsync_consec.jpg" width="440" alt="2.2x zoomed consecutive 4-frame face and lip-sync comparison" /> | <img src="../assets/showdown_roi_hand_bouquet.jpg" width="440" alt="2.3x zoomed 4-frame hand touching sunflower comparison" /> |

<p align="center">
  <img src="../assets/showdown_roi_textures.jpg" width="660" alt="2.2x zoomed hair, knit sweater, necklace, bouquet, and background tulip comparison" />
</p>

### Decision Rationale & Five Open Problems for Community Contributors
Because MAGI-2 Preview carries a **`66.9 GiB` NVFP4 114B MoE weight footprint**, Apple Silicon unified-memory bandwidth caps even an ideal future `G2 v2` 8–12 step distillation at roughly `3.5–5 min` / `70 GiB` / `12.5 fps`, which cannot displace lightweight 4-step Metal engines (`~1 min`, `~8.6 GiB`, `24 fps`) for daily production, while its `6.72B` Refiner (`~40 min`) is locked to Wan2.2 48-channel latents with no cross-engine reuse. We therefore conclude active development at **`v0.3.0`** and openly hand off five concrete problems to the community:
1. **`G2 v2` Distillation Objective Fix** (`magi2_distill/objectives.py`, `train_distill.py`): clamp/remove collapsing `norm_v`/`norm_a` in `hybrid_student_loss` & `dmd2_generator_loss`, replace 0-token `empty_ctx` with `DEFAULT_NEGATIVE_PROMPT`, enable `audio_cfg_rescale >= 0.5`, mix `2s–5s` clips, and gate on real 8–16 step zoomed-ROI rollouts.
2. **Decoupled Video/Audio Consistency Sampler** (`run_magi2_local_mvp.py`): wire `--sampler cm_decoupled` (stochastic `CM-ReNoise` for video + deterministic `Euler`/`UniPC` for audio) to unlock `8`-step generation (`~35 s` @ 272p / `~3.3 min` @ 540p) without collapsing AudioVAE.
3. **64 GB Mac DiT Streaming** (`magi2_mlx/stfile.py` -> `model.py`): wire existing `StreamedLayerSource` / `MixedLayerSource` into the 40-layer DiT loop.
4. **Clean-Latent `1080p` Refiner Pipeline & Speedup** (`magi2_refiner_mlx/pipeline.py`): add `--input-latent` + 25 fps FP32 decode/mux and explore NVFP4/INT8 quantization or Window-Local GQA fusion.
5. **M1–M4 Max/Ultra Benchmarks & Custom Metal Sparse SDPA**: characterize non-NAX hardware and fuse Selected-KV block-sparse attention into a dedicated Metal kernel.

---

## 7. Eleven Key Engineering Findings

1. **The `lhs_indices` Trap (`18.7×` Same-Chip NAX Fix)**: Passing `lhs_indices=tok_ids` to `mx.gather_qmm` silently bypasses MLX's fused M5 NAX kernel (`affine_gather_qmm_rhs_nax`). Pre-gathering activations (`lhs_indices=None, sorted_indices=True`) plus `@mx.compile swiglu7` drops single-layer 540p MoE on M5 Max from `5,841.51 ms` to **`312.04 ms`** (a same-machine kernel-path fix, not a cross-chip M5 vs. M1–M4 comparison), enabling full 40-layer 540p forward (`83.92 s`) to beat A100-40GB SSD streaming (`429.85 s/CFG step`) by **`2.56×`**.
2. **4D Boolean Masks Do Not Skip Tiles in MLX SDPA**: Passing `[1, 1, S, S]` or `[1, 24, S, S]` sparse boolean masks to `mx.fast.scaled_dot_product_attention` runs **`1.16×–1.30×` slower** than dense SDPA and blows up mask memory (`5.442 GiB` at `S=15,000`). Gathering dense audio/text tokens (`N_always`) plus per-head Top-K 3D video blocks (`Selected-KV`) yields **`2.71×–8.85×`** real speedup.
3. **Temporal-Chunked `Conv2d` Eliminates MLX `Conv3d` Memory Bloat**: MLX `nn.Conv3d` materialized a `10.804 GiB` `im2col` buffer on `[1, 48, 3, 16, 28]`. Decomposing `TurboVAEDCausalConv3d` into temporal-chunked `mx.conv2d` drops peak memory **`6.6×`** to **`1.6428 GiB`** with **`0.0`** numerical difference.
4. **Short-Clip Self-Block Ghosting Fix**: On 5-frame clips with only 28 3D blocks, `q_blocks_per_tile=7` consumed the entire `k_sel=7` budget and severed cross-row attention, causing vertical ghosting. Enforcing `q_blocks_per_tile <= max(1, k_sel // 4)`, `min_sparse_blocks=64` (auto-dense on short clips), and protecting boundary layers `0, 1, 38, 39` eliminated the artifact completely.
5. **Taming Lazy Graph Growth in the 1080p Refiner (`87 GiB + 14 GiB swap -> 46.49 GiB`)**: Unbounded lazy evaluation across 30 Window-Local GQA layers × chunked attention × CFG passes accumulated ~260k tokens per step. Adding explicit `mx.eval()` at chunk and layer boundaries plus an `8 GiB` cache cap pinned peak memory at **`46.492 GiB`** with zero swap.
6. **Root Cause of First-Run 1080p Low-Light Flicker**: Inspection proved the `6.72B` Refiner weights and math were exact (`9/9` parity PASS); the flicker came from feeding a **H.264-compressed `272p @ 12.5 fps` MP4** upscaled `4.3×` with duplicated frames and `bfloat16` `Wan2.2_VAE` re-encoding (`~125×` larger quantization error than FP32: `3.3e-3` vs. `2.6e-5`). Clean preview latents can already be refined via `run_magi2_local_mvp.py refine` (which calls `trilinear_upsample_latents`); wiring `--input-latent` + 25fps FP32 decode/mux directly into `magi2_refiner_mlx/pipeline.py` and verifying clean `540p -> 1080p` end-to-end is next.
7. **Interpreting `16.03 dB` Pixel PSNR & `+146.8%` Audio RMS Delta in `272p 5s`**: Inspecting `assets/compare_272p_5s_fmid.png` confirms the accelerated 4.2-minute output is sharp with zero blur; the `16.03 dB` pixel-space PSNR comes from subtle trajectory/pose shift (fox stance and pine placement). Likewise, audio raw RMS moved from `-55.50 dB` (near-silent wind floor, `0.001679`) to `-47.65 dB` (`0.004143`, `peak = 0.01745`, waveform `cos = 0.8883`), appearing as a large relative percentage solely because the baseline denominator is close to silence. This confirms `TaylorSeer + CFG-Cache` is an approximate fast sampling path: disable `--taylor-mode` and `--enable-cfg-cache` (or use `--preset dense` / pure `self_block`) when strict seed reproduction is required.
8. **Auto-Detecting Pre-Added `+1.0` RMSNorm Weights in `mlx-community/Qwen3.5-27B-OptiQ-4bit`**: During our first live `OptiQ-4bit` 540p portrait run, adding `+1.0` to RMSNorm weights a second time (when `mlx-community` already pre-added `+1.0` during conversion, unlike zero-centered HF checkpoints) inflated 62-layer residual RMS by `2.57×` (`10.85` vs. `4.23`). Adding automatic `source_norms_pre_added` detection in `text_encoder.py` + regression coverage in `test_io_and_text.py` restored blind PyTorch BF16 parity to **`cos = 0.9903 / 0.9830`** (`RMS ratio = 0.9954 / 0.9883`) and directly produced the clean `540p` flower-market portrait speech demo.
9. **Eliminating `+13 GiB` LoRA Merge RAM Spikes & Enabling True 1-NFE Unguided Inference (`v0.3.0`)**: Loading a 40-layer adapter with `retain_base_snapshot=True` kept BF16 backups of all `344` GroupedLinear matrices (`~13 GiB`) and deferred `mx.eval` across all deltas simultaneously, tripping the macOS memory watchdog (`avail 20.6 -> 12.83 GiB`). Switching `run_magi2_local_mvp.py` to `retain_base_snapshot=False` (tensor-by-tensor in-place streaming merge with periodic `mx.clear_cache()`) achieved **`0.0` bit-exact parity** with **zero extra RAM** (`69.01–70.37 GiB`, `0.0 MB` swap). Pairing this with an explicit `"unguided"` step mode in `magi2_mlx/solver.py` cut CFG=1.0 inference from 2 NFEs/step to true **1 NFE/step**.
10. **DMD2 Collapsing-Denominator Over-Saturation Root Cause (`magi2_distill/objectives.py`)**: Our 16-case G3 isolation proved `NativeOnly` (`scale=0.0, native=1.0`) is clean (`clip = 3.31%`) while in-distribution `2.0 s` `scale=1.0` is even more deep-fried (`clip = 17.09%`, `lat_a = +74.79%`, `wav = +490.99%`). Dividing DMD2 gradients by `norm_v = mean(|x0_gen - x0_real|)` causes denominator collapse as the student approaches the teacher, compounded by unrescaled `audio_cfg = 7.0` and zero-token `empty_ctx`. Single-step `sigma=0.5` validation loss (`0.5072`) completely missed this multi-step instability.
11. **AudioVAE Stochastic Re-Noising Sensitivity & Zoomed-ROI QA Discipline**: Full `CM-ReNoise` 8-step sampling (`35.82 s`, `11.8×` faster) cleared video over-saturation on `f030` (`clip = 4.91%`) but destroyed AudioVAE phase coherence (`-97.54%` silence); decoupling video `CM-ReNoise 8s` + audio deterministic `Euler 8s` rescued WAV RMS back to `-28.51%`. Finally, comparing downscaled thumbnails against `2.2×–2.5×` zoomed focal-ROI plates exposed forehead speckles, vanished jewelry, and frozen lip-sync/hands that thumbnails hid—establishing zoomed ROI + WAV listening/FFT as a non-negotiable QA standard for video models.

---

## 8. `v0.4.0`: MAGI-2 482B NVFP4 Pure-MLX Benchmarks & Engineering Post-Mortem (`MLX 0.33.0`, 2026-12-30 → 2026-12-31)

- **Model**: `sand-ai/MAGI-2` (482B total / ~27B active, 40 layers: 4 multimodal dense `[0,1,38,39]` + 36 MoE `[2..37]`, 44.1 kHz stereo `EAR_VAE`), converted from 41 `mesmertech/MAGI-2-NVFP4` shards into `254 GiB` of 16 KiB-aligned `.mg2l` files.
- **Companion Verification (`verify_companions_and_skeleton.py`, zero PyTorch)**:
  - `EAR_VAE` FP32 decode parity: `cos = 0.9999991`, `rel_l2 = 0.002677`, `73.83 ms` (5s stereo, `1.977 GiB`); BF16 `62.62 ms` (`0.989 GiB`, `cos = 0.9999721`); encode FP32 `cos = 1.0`.
  - Layer 2 real NVFP4 vs PyTorch CPU reference: `cos = 0.999959` (`rel_l2 = 0.009098`).
  - DMD2 v3 6-step LoRA (`144` adapters, layers `2..37`, zero routed experts) runtime zero-dequant bypass vs FP32 merged: `qkv cos = 0.999999`, `proj/shared_gu/shared_down cos = 0.999998`.
  - `Qwen3.5-27B-OptiQ-4bit` 62L streaming (with pre-added `+1.0` RMSNorm fix): `8.0 s` convert, `4.63 s` full 1,260-token flower-market prompt (`rms = 4.0307`).
  - `TurboVAED` `80/80` `strict=True` (`missing=0, unexpected=0`), `Wan2.2Encoder` `strict=True`.

### A. Bottleneck Fix: Unbounded Metal Cache (`46 GiB` Compressor / `5.8 GiB` Swap) vs. `12 GiB` Cache Cap
| Run Configuration (`540p 5s @12.5fps`, `S=30,148`, `Sparse30` MoE / Dense edges) | Step Time | SSD Read Speed | Exposed `wait` | System Memory / Swap |
| --- | ---: | ---: | ---: | --- |
| Uncapped Metal cache + 2 staging bufs + `resident=2` (killed after step 2) | `368.8–437.2 s` | `5.25–5.39 GiB/s` | `0.0 s` (GPU throttled) | `46.0 GiB` compressed, **`5.8 GiB` swap** |
| **`mx.set_cache_limit(12 GiB)` + 1 staging buf + `resident=0` (6-step DMD2)** | **`145.5–180.8 s`** | **`13.25 GiB/s`** | **`0.03 s` total** | `active = 13.20 GiB` flat, `peak = 36.99 GiB` |
| **`mx.set_cache_limit(12 GiB)` + 1 staging buf + `resident=0` (8-step No-LoRA UniPC2)** | **`130.7–145.7 s`** | **`13.19–13.97 GiB/s`** | **`0.02 s` total** | `active = 13.10 GiB` flat, `peak = 36.90 GiB` |

### B. Multi-Clip Shared-SSD Batching (`B=1` vs `B=2` vs `B=4`) — Honest M5 Max NO-GO
- **Hetero-length parity (`S=256` & `S=272`, 5-shard real skeleton)**: PASS (`lora B=1 vs B=2 cos = 0.9999850 / 0.9999857`, `no-LoRA cos = 0.9999852`).
- **Real 4-shard cold-streamed Ping-Pong (`layer_02..05`, `540p 5s`, `S=29,184`, `mx.async_eval` chunk double-buffering)**:

| Batch Size | Warmup (`L02`) | Steady `L03/L04/L05` (s) | Median (s/layer) | Per-Clip (s/layer) | Speedup vs `B=1` | Avg I/O Wait | Peak MLX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B=1`** | `3.563 s` | `2.057 / 2.334 / 1.725` | **`2.057 s`** | **`2.057 s`** | **`1.00×`** | `0.229 s` | `36.42 GiB` |
| `B=2` | `21.599 s` | `10.634 / 8.447 / 5.487` | `8.447 s` | `4.223 s` | **`0.49×`** *(NO-GO)* | `0.246 s` | `47.43 GiB` |
| `B=4` | — | Cancelled (`>120 s` hang) | — | — | — | — | Memory pressure |

**Takeaway**: Unlike RTX 5090 rigs bottlenecked by slow SSDs (`3.5–11 GB/s`), M5 Max hides nearly 100% of its `13+ GiB/s` NVMe reads behind GPU compute. Future speedups on M5 Max should target **GPU compute** (Audio-Guarded First-Block Cache, 2-stage Small Steps latent upscaling, or 1-step Refiner) rather than multi-clip batching.

### C. Full 4-Way Same-Prompt Showdown (`896×512` 5s Flower-Market Portrait)
| Metric | **H3 `pi-H3 1.5` (4s)** | **MAGI-2 114B Preview (40s)** | **482B 6-step DMD2 v3** | **482B 8-step UniPC2 (No-LoRA)** |
| --- | ---: | ---: | ---: | ---: |
| Wall Time | **`62.05 s`** | `20.91 min` | **`16.45 min`** (`987.2 s`) | **`19.30 min`** (`1,158.0 s`) |
| Decode (`TurboVAED` / `EAR_VAE`) | — | `6.21 s` / `2.52 s` | `14.55 s` / `0.679 s` | `14.44 s` / `0.688 s` |
| SSD Streamed / Throughput | — | Resident | `1,502 GiB` @ `13.25 GiB/s` | `2,003 GiB` @ `13.19 GiB/s` |
| Peak MLX Memory | **`~8.6 GiB`** | `70.37 GiB` | **`36.99 GiB`** | **`36.90 GiB`** |
| Audio (`RMS` / `peak` / `0–4 kHz`) | `32 kHz` `-17.87 dB` / `0.809` / `99.11%` | `44.1 kHz` `-31.0 dB` / `0.170` / `98.89%` | `44.1 kHz` `-21.95 dB` / `0.620` / `99.69%` | **`44.1 kHz` `-19.96 dB` / `0.717` / `99.76%`** |

---

## 9. `v0.5.0`: Pure-MLX `Wan2.2_VAE`, Fused Metal mHC, 16:9 Seam Fix & Close-Up H3 Showdown (2026-12-31 → 2027-01-01)

### A. Full Pure-MLX `Wan2.2_VAE` vs `TurboVAED` (Identical Saved Latent, FP32)
| Decoder | Strict Load | Decode Time | Peak Mem | Full-Frame Lap | Face Lap | Hand/Flower Lap | Cross PSNR / SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TurboVAED` | `80/80` | `12.40 s` | `11.39 GiB` | `124.31` | `380.37` | baseline | `—` |
| **`Wan2.2_VAE` (default)** | **`110/110`** | `40.27 s` (`+27.9 s`) | `25.83 GiB` | **`179.90` (`1.447×`)** | **`705.01` (`1.854×`)** | **`1.283×`** | `35.34 dB` / `0.97685` |

### B. Fused Metal mHC Micro-Benchmarks (`layer_02`, `S = 31,948`)
| Kernel | Unfused / Baseline | Fused Metal / Compiled | Speedup / Parity |
| --- | ---: | ---: | --- |
| `mhc_post_metal` (`bf16`) | unfused `mhc_post_mlx` | **`6.70–7.16 ms`** (`493.3 GB/s`) | **`9.25×`** |
| `mhc_mix4_metal` (`bf16`) | unfused weighted sum | **`3.97–5.07 ms`** | **`6.59×`** (bit-exact `rel_l2 = 0.0`) |
| `sinkhorn20_compiled` | 20× eager iterations | **`1.11–1.17 ms`** | 1 compiled launch |
| `mhc_pre_metal` (`fp32`, `t_chunk=4096`) | `111.96 ms` | **`40.14 ms`** | **`2.79×`** |
| `mhc_pre_metal` (`bf16`, `t_chunk=2048`) | `111.96 ms` | **`25.21 ms`** | **`4.44×`** |
| MoE `fp32` scatter-add | 64× `argsort` per layer | in-place `.at[tok_ids].add` | **`-102.8 ms/layer`** (`cos = 1.00000002`) |

### C. 16:9 `896×512` Sparse Attention Seam Fix (Unaligned `q_tile=4096` → Frame-Aligned + Self-Block Pin)
| Latent Seam Coordinate | Metric | Before (`q_tile=4096` unaligned) | After (frame-aligned + self-pin) |
| --- | --- | ---: | ---: |
| `t=9, h=4, w=32` (`4×4096 = 16,384`, visible `f35–f37` `y ≈ 64` tear) | `td_left_mean` / `h_above_left` | `0.5258` / `0.7175` | **`0.4228` / `0.5446`** |
| `t=9, h=4, w=32` | `w_disc` (`ratio vs t-1`) | `0.7076` (`1.534×`) | **`0.4470` (`0.902×`)** |
| `t=6, h=27, w=24` (`3×4096 = 12,288`, hidden seam) | `td_left` vs `td_right` | `0.3476` vs `0.6612` | **`0.4486` vs `0.4529`** |
| `t=6, h=27, w=24` | `w_disc` (`ratio vs t-1`) | `0.8612` (`1.365×`) | **`0.5526` (`0.798×`)** |

### D. 16:9 Large-Face Close-Up 3-Way Comparison (`seed = 2027`, `BT.709 tv`)
| Metric (`896×512` unified grid unless noted) | **MAGI-2 482B `540p`*** | **MiniMax H3 `512p`** | **MiniMax H3 `768p`** |
| --- | ---: | ---: | ---: |
| Wall Time / FPS / Frames | `766.53 s` (`12m47s`) / `12.5 fps` (`65 f`) | **`130 s` (`2m10s`)** / **`24 fps`** (`124 f`) | `338 s` (`5m38s`) / **`24 fps`** (`124 f`) |
| `f0` Full / 3-Face PSNR vs Ref | **`32.86 / 31.08 dB`** | `28.19 / 27.03 dB` | `30.25 / 29.13 dB` |
| Color Bias `R−B` (`f0` / mid) | **`−0.01 / +0.98`** | `+1.89 / +2.26` | `+1.24 / +2.58` |
| `t1+` 3-Face Sharpness (Lap) | **`775.7`** (`2.60×` / `1.89×`) | `298.5` | `409.7` (native `173.0`) |
| `d2` Flicker / `clip%` / Audio RMS | `6.994` / `0.444%` / `-44.07 dB` | **`5.449`** / **`0.278%`** / `-48.02 dB` | `5.948` / `0.336%` / `-54.61 dB` |

> *`*` Measured on our internal StereoSurfer acceleration branch (not yet open-sourced). Public `v0.5.0` ships full `Wan2.2_VAE`, frame-aligned self-block-pinned `Sparse30`, fused Metal mHC (`--fast-mhc`), `fp32` scatter-add MoE, `BT.709 colr`, and decoupled `--audio-sampler`.*
