# MAGI-2 MLX Benchmarks & Engineering Findings

- **Test Hardware**: Apple M5 Max (`applegpu_g17s`, 128 GiB unified memory, `max_recommended_working_set_size = 107.52 GiB`)
- **Runtime**: Python `3.14.10`, `mlx 0.32.5` (`mlx-metal 0.32.5`)
- **Methodology**: **Measured** M5 Max runs are explicitly separated from **modeled / projected** estimates.

---

## 1. M5 NAX NVFP4 MoE Kernel & Lossless Weight Conversion

In `magi2_mlx/nvfp4.py`, `colinb83/MAGI-2-preview-NVFP4` weights (high-nibble first `uint8`, cuBLAS-swizzled `E4M3` block scales, per-expert `f32` `scale_2`) are converted bit-exactly to MLX native `mode="nvfp4"` (`uint32` low-nibble-first codes + row-major `uint8` scales) and multiplied by `scale_2`.

### Parity vs. PyTorch Reference (`real_layer2_nvfp4_slice`, Experts 0..15)
- `W_gate` / `W_up` / `W_down` dequantization (`mx.dequantize(..., mode="nvfp4") * scale2`): **`max_abs_diff = 0.0`** (bit-exact vs. PyTorch & NumPy reference).
- Full M5 NAX `mx.gather_qmm(..., mode="nvfp4", lhs_indices=None, sorted_indices=True)` + `@mx.compile swiglu7` forward:
  - `moe_rel_l2_vs_torch_ref = 0.005651`
  - `moe_rel_l2_vs_fp32_dequant_ref = 0.005133`

### Hitting the M5 NAX Fast Path (`18.7x` Speedup, Measured at `S=58,112`)
Passing `lhs_indices=tok_ids` to `mx.gather_qmm` bypasses MLX's fused M5 NAX kernel (`affine_gather_qmm_rhs_nax`) and falls back to a slow path. Pre-gathering `x_g = x_chunk[tok_ids][:, None, :]` and passing `lhs_indices=None, sorted_indices=True` hits NAX directly:

| Single-Layer Component (`S=58,112`, 540p 10s) | Naive Path | M5 NAX Fast Path | Speedup |
| --- | ---: | ---: | ---: |
| MoE layer (`gs=64` affine 4-bit) | `5,841.51 ms` | **`312.04 ms`** (`chunk8k`: `375.18 ms`) | **18.7x** |
| MoE layer (`gs=128` affine 4-bit) | `5,867.60 ms` | **`328.79 ms`** (`chunk8k`: `378.54 ms`) | **15.5x–17.8x** |
| MoE layer (`nvfp4`, `chunk8k`) | — | **`384.39 ms`** (peak `5.396 GiB`) | Native `rel_l2 = 0.0` |
| Boundary Dense MLP (`d_inter=8192`) | `262.24 ms` | **`218.30 ms`** (peak `3.798 GiB`) | `@mx.compile swiglu7` |

---

## 2. Full 40-Layer Resident Forward (Measured: 272p & 540p)

Tested in full-resident mode on Apple M5 Max 128 GB (all 40 layers in unified memory, `vm_pressure = 1`, `0 MB` swap):

| Workload | Resolution & Length | Measured Time | Peak MLX Mem | Notes |
| --- | --- | ---: | ---: | --- |
| **40-layer forward (1 pass)** | 272p (`S=15,000`, `gs=128`) | **`10.09 s`** | `62.962 GiB` | `vm_pressure = 1` |
| **40-layer forward (1 pass)** | 540p 10s (`S=58,112`, `gs=128`) | **`83.92 s`** | `70.167 GiB` | `55.22 GiB` free RAM remaining |
| **End-to-end 40-step Dense CFG** | 272p 5s (`448x256`, 61 frames + stereo audio) | **`753.07 s`** (`18.83 s/step`) | **`69.993 GiB`** | `load_s = 30.56 s`, `vm_pressure_max = 1`, `swap_delta = 0.0 MB` |
| **Reference comparison (540p CFG step)** | M5 Max resident vs. A100-40GB SSD streaming | `167.83 s` vs. `429.85 s` | `70.17 GiB` vs. `29.76 GiB` | **M5 Max is `2.56x` faster** per warm step (`3.71x` vs cold `622.99 s`) |

### Bottleneck Breakdown at 540p (`S=58,112`)
With M5 NAX accelerating MoE by 18.7x, **Attention becomes 74.1% of forward time**:
- **Attention x 40 layers**: `57.80 s` (`74.1%`, of which pure Dense SDPA is `52.25 s–52.37 s`)
- **Multi-Head MoE x 36 layers**: `13.63 s` (`17.5%`)
- **Shared + Modality Experts + Split/Merge + mHC x 36 layers**: `5.73 s` (`7.3%`)
- **Dense MLP x 4 layers**: `0.87 s` (`1.1%`)

---

## 3. Attention Lab: Pure-MLX Selected-KV 3D Block-Sparse SDPA (Measured)

Benchmarked in [`attn_lab/bench_sparse_attn.py`](../attn_lab/bench_sparse_attn.py) (`B=1, H=24, D=128, bfloat16, sinks=(24,)`):

### Why Gathered Selected-KV Instead of 4D Boolean Masks
Measured at `S=15,000` (`bfloat16`, `sinks=(24,)`):
- Unmasked Dense SDPA: **`66.01 ms/layer`** (`0.343 GiB`)
- Gathered Selected-KV (`btok128_qt2048_top10`, 16.4% KV): **`14.81 ms/layer`** (**4.46x faster**, `0.753 GiB`)
- `mx.fast.scaled_dot_product_attention(..., mask=bool)` (`[1, 1, 15000, 15000]`, 16.5% active): **`76.79 ms/layer`** (`1.16x` **slower** than dense, `5.19x` slower than gathered)
- `mx.fast.scaled_dot_product_attention(..., mask=bool)` (`[1, 24, 15000, 15000]`, 16.1% active): **`81.15 ms/layer`**, **`5.442 GiB`** mask overhead (`> 75 GiB` at 540p)

MLX native SDPA does **not** skip masked tiles when passed a 4D boolean mask on M5 Max. Gathering `N_always=1024` dense audio/text tokens plus per-head Top-K 3D video blocks (`2t x 4h x 4w`) via `mx.take_along_axis` and calling unmasked `scaled_dot_product_attention(..., sinks=sinks)` achieves real tile-skipping speedups:

### 540p (`S=58,112`, Dense Baseline = `1,306.36 ms/layer`, 40L = `52.25 s`)

| Config (`B_tok`, `q_tile`, Top-K) | Eff. KV Tokens (%) | Median (ms/layer) | Speedup vs Dense | Proj. 40L SDPA (s) | Peak Mem (GiB) | `rel_l2` (Peaked Q/K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `btok128_qt2048_top10` | `6,784` (11.7%) | **147.53** | **8.85x** | **5.90** | `2.575` | `0.84552` |
| `btok128_qt1024_top10` | `6,784` (11.7%) | **184.52** | **7.08x** | **7.38** | `2.575` | `0.16782` |
| `btok128_qt2048_top20` | `12,416` (21.4%) | **316.83** | **4.12x** | **12.67** | `2.769` | `0.16899` |
| `btok128_qt1024_top20` | `12,416` (21.4%) | **330.26** | **3.96x** | **13.21** | `2.769` | **`0.01761`** |
| `btok64_qt2048_top20` | `12,416` (21.4%) | **302.26** | **4.32x** | **12.09** | `2.780` | `0.16695` |
| `btok128_qt2048_top30` | `18,176` (31.3%) | **421.15** | **3.10x** | **16.85** | `2.966` | `0.07264` |
| `btok128_qt1024_top30` | `18,176` (31.3%) | **482.94** | **2.71x** | **19.32** | `2.966` | **`0.00234`** |
| `btok128_qt1024_top50` | `29,568` (50.9%) | **788.01** | **1.66x** | **31.52** | `3.357` | **`0.00197`** |

Hybrid per-layer schedules calibrated against real A100 3D attention sparsity profiles (`attn_sparsity_profile.json`, keeping boundary layers `0, 1, 38, 39` dense or high-recall) are stored in [`accel_lab/accel_presets.json`](../accel_lab/accel_presets.json) (`quality`, `balanced`, `fast`).

---

## 4. Pure-MLX `TurboVAED` & `AudioVAE` (Measured)

### Video `TurboVAED` (`TurboV3-Wan22-TinyShallow_7_7`, `bfloat16`)
- **Temporal Conv2d Decomposition**: MLX `0.32.5` `nn.Conv3d` materializes a large 3D `im2col` buffer (`10.804 GiB` peak on `[1, 48, 3, 16, 28]`). Decomposing `TurboVAEDCausalConv3d` into temporal-chunked `mx.conv2d` slices reduces peak GPU memory by **6.6x** (`10.804 GiB -> 1.643 GiB`) with **`0.0` `max_abs_diff`** vs. `nn.Conv3d`.
- **Synthetic unit benchmark** (`[1, 48, 3, 16, 28] -> [1, 3, 9, 256, 448]`): **`419.26 ms`** warm forward, `1.643 GiB` peak.
- **Real 5s 272p decode (`61 x 256 x 448`)**: **`2.34 s`** end-to-end.

### Audio `AudioVAE` (Stable Audio Open 1.0 Oobleck, `float32`) + Fourier Sinc Resample
- **Targeted `mx.eval` boundaries + `@mx.compile SnakeBeta`**: Reduces Oobleck decode peak from `6.154 GiB` to **`2.783 GiB`** (`160.41 ms` warm decode on `[250, 64] -> [1, 2, 512000]`).
- **Pure-MLX `441/512` Fourier Sinc Resample (`51.2 kHz -> 44.1 kHz`)**: **`37.86 ms`** on M5 Max GPU, **`5.364e-7` `max_abs_diff`** vs. `scipy.signal.resample`.
- **Real 5s 272p decode (`220,500 x 2` @ 44.1 kHz)**: **`2.62 s`** end-to-end (`1.658 GiB` combined decode stage peak).

---

## 5. Outlier Protection & Dual-Modality Caching

Scanning all 39 `colinb83/MAGI-2-preview-NVFP4` shards revealed extreme weight outliers (`max_abs / rms`) concentrated in boundary layers `0` and `39`:
1. `block.layers.39.mlp.down_proj.weight`: **`141.592x`**
2. `block.layers.0.attention.linear_proj.weight`: **`67.200x`**
3. `block.layers.0.attention.linear_qkv.weight`: **`55.092x`**

`ShardedNVFP4Loader` keeps all non-expert tensors (especially boundary layers `0, 1, 38, 39`) in native `bfloat16`/`float32` rather than quantizing them.

For step-caching (`TaylorSeerForecaster`, `CFGCache`), calibrated trajectory audits show video and audio branches evolve at different rates and can move anti-correlatedly (`audio_cfg=7.0` amplifies small audio deltas by `4.5x–6.5x`). `AudioRMSDriftGuard` in `magi2_mlx/solver.py` prevents audio energy collapse during cached runs.
