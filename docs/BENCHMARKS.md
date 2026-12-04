**Language:** [English](BENCHMARKS.md) | [繁體中文](BENCHMARKS.zh-TW.md) | [Back to README](../README.md)

# MAGI-2 MLX Benchmarks & Engineering Findings (Wave 1 → Wave 3)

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
| **`1080p@25fps` Refiner (`6.72B`, 30-layer Window-Local GQA)** | `weights/ckpt/refiner` (`13.48 GB`, 3 shards, `280/280` tensors `strict=True`) | Unit parity `9/9 PASS` (`minidit bf16 rel_l2 = 0.0077`, `trilinear = 5.6e-8`); full `1920×1088@25fps` 5-step MP4 pipeline **`2,427.476 s`** (`Stage 1: 57.865 s`, `Stage 2: 2,242.931 s`, `Stage 3: 126.599 s`), peak locked at **`46.492 GiB`** (`0` swap). *(Note: first run re-encoded compressed `272p` MP4 in `bf16`, causing low-light flicker; clean `540p` latent passthrough planned next.)* |

---

## 5. Eight Key Engineering Findings

1. **The `lhs_indices` Trap (`18.7×` Same-Chip NAX Fix)**: Passing `lhs_indices=tok_ids` to `mx.gather_qmm` silently bypasses MLX's fused M5 NAX kernel (`affine_gather_qmm_rhs_nax`). Pre-gathering activations (`lhs_indices=None, sorted_indices=True`) plus `@mx.compile swiglu7` drops single-layer 540p MoE on M5 Max from `5,841.51 ms` to **`312.04 ms`** (a same-machine kernel-path fix, not a cross-chip M5 vs. M1–M4 comparison), enabling full 40-layer 540p forward (`83.92 s`) to beat A100-40GB SSD streaming (`429.85 s/CFG step`) by **`2.56×`**.
2. **4D Boolean Masks Do Not Skip Tiles in MLX SDPA**: Passing `[1, 1, S, S]` or `[1, 24, S, S]` sparse boolean masks to `mx.fast.scaled_dot_product_attention` runs **`1.16×–1.30×` slower** than dense SDPA and blows up mask memory (`5.442 GiB` at `S=15,000`). Gathering dense audio/text tokens (`N_always`) plus per-head Top-K 3D video blocks (`Selected-KV`) yields **`2.71×–8.85×`** real speedup.
3. **Temporal-Chunked `Conv2d` Eliminates MLX `Conv3d` Memory Bloat**: MLX `nn.Conv3d` materialized a `10.804 GiB` `im2col` buffer on `[1, 48, 3, 16, 28]`. Decomposing `TurboVAEDCausalConv3d` into temporal-chunked `mx.conv2d` drops peak memory **`6.6×`** to **`1.6428 GiB`** with **`0.0`** numerical difference.
4. **Short-Clip Self-Block Ghosting Fix**: On 5-frame clips with only 28 3D blocks, `q_blocks_per_tile=7` consumed the entire `k_sel=7` budget and severed cross-row attention, causing vertical ghosting. Enforcing `q_blocks_per_tile <= max(1, k_sel // 4)`, `min_sparse_blocks=64` (auto-dense on short clips), and protecting boundary layers `0, 1, 38, 39` eliminated the artifact completely.
5. **Taming Lazy Graph Growth in the 1080p Refiner (`87 GiB + 14 GiB swap -> 46.49 GiB`)**: Unbounded lazy evaluation across 30 Window-Local GQA layers × chunked attention × CFG passes accumulated ~260k tokens per step. Adding explicit `mx.eval()` at chunk and layer boundaries plus an `8 GiB` cache cap pinned peak memory at **`46.492 GiB`** with zero swap.
6. **Root Cause of First-Run 1080p Low-Light Flicker**: Inspection proved the `6.72B` Refiner weights and math were exact (`9/9` parity PASS); the flicker came from feeding a **H.264-compressed `272p @ 12.5 fps` MP4** upscaled `4.3×` with duplicated frames and `bfloat16` `Wan2.2_VAE` re-encoding (`~125×` larger quantization error than FP32: `3.3e-3` vs. `2.6e-5`). Clean preview latents can already be refined via `run_magi2_local_mvp.py refine` (which calls `trilinear_upsample_latents`); wiring `--input-latent` + 25fps FP32 decode/mux directly into `magi2_refiner_mlx/pipeline.py` and verifying clean `540p -> 1080p` end-to-end is next.
7. **Interpreting `16.03 dB` Pixel PSNR & `+146.8%` Audio RMS Delta in `272p 5s`**: Inspecting `assets/compare_272p_5s_fmid.png` confirms the accelerated 4.2-minute output is sharp with zero blur; the `16.03 dB` pixel-space PSNR comes from subtle trajectory/pose shift (fox stance and pine placement). Likewise, audio raw RMS moved from `-55.50 dB` (near-silent wind floor, `0.001679`) to `-47.65 dB` (`0.004143`, `peak = 0.01745`, waveform `cos = 0.8883`), appearing as a large relative percentage solely because the baseline denominator is close to silence. This confirms `TaylorSeer + CFG-Cache` is an approximate fast sampling path: disable `--taylor-mode` and `--enable-cfg-cache` (or use `--preset dense` / pure `self_block`) when strict seed reproduction is required.
8. **Auto-Detecting Pre-Added `+1.0` RMSNorm Weights in `mlx-community/Qwen3.5-27B-OptiQ-4bit`**: During our first live `OptiQ-4bit` 540p portrait run, adding `+1.0` to RMSNorm weights a second time (when `mlx-community` already pre-added `+1.0` during conversion, unlike zero-centered HF checkpoints) inflated 62-layer residual RMS by `2.57×` (`10.85` vs. `4.23`). Adding automatic `source_norms_pre_added` detection in `text_encoder.py` + regression coverage in `test_io_and_text.py` restored blind PyTorch BF16 parity to **`cos = 0.9903 / 0.9830`** (`RMS ratio = 0.9954 / 0.9883`) and directly produced the clean `540p` flower-market portrait speech demo.
