**語言切換：** [English](BENCHMARKS.md) | [繁體中文](BENCHMARKS.zh-TW.md) | [返回首頁](../README.zh-TW.md)

# MAGI-2 MLX 實測基準與工程發現（Wave 1 → v0.3.0 研究完結）

- **測試硬體**：Apple M5 Max（`applegpu_g17s`、128 GB 統一記憶體、具備硬體 NAX、`max_recommended_working_set_size = 115,448,725,504 bytes` = `107.52 GiB`、`iogpu.wired_limit_mb = 0`）。*（以下數據皆實測於 M5 Max；M1–M4 Max／Ultra 不具硬體 NAX，會退回一般 Metal shader 路徑且尚未實測。）*
- **執行環境**：Python `3.14.10`、`mlx 0.32.5`（`mlx-metal 0.32.5`），推論期純 MLX、零 PyTorch 執行依賴
- **模型邊界**：Sand.ai **MAGI-2 Preview**（約 114B 總參數 / 約 6B 活化參數、Apache-2.0），使用 `colinb83/MAGI-2-preview-NVFP4` 專家權重（邊界層 `0, 1, 38, 39` 保留 `bfloat16`/`float32`）
- **方法論**：以下標註**實測**之數據均直接取自 M5 Max 實驗 JSON 收據；**預估**與**調優中**項目均明確區分。

---

## 一、Wave 1：算子級突破與可行性驗證

| 實驗項目 | 對照基準 | M5 Max 本機實測結果 | 關鍵意義 |
| --- | --- | --- | --- |
| **單層 MoE 命中 M5 NAX 修正**（`S=58,112`, `gs=64`，同台 M5 Max） | v1 誤傳 `lhs_indices`＋未編譯 SwiGLU-7：`5,841.51 ms` | **`312.04 ms`**（NVFP4 `chunk8k` **`384.39 ms`**、峰值 `5.396 GiB`、`rel_l2 = 0.0`） | **快 `18.7×`** 的同機算子路徑修正（非 M5 對 M1–M4 倍率），將可行性從 NO-GO 翻盤為 GO |
| **540p 10s 全 40 層全常駐前向**（`S=58,112`） | 雲端 A100-40GB SSD 串流：`429.85 s/CFG step` | 單次前向 **`83.92 s`**（雙 pass CFG `167.83 s`）、峰值 **`70.167 GiB`**、`vm_pressure = 1` | 較 A100-40GB SSD 串流快 **`2.56×`**（較冷啟 `622.99 s` 快 `3.71×`） |
| **Selected-KV 3D Block-Sparse 注意力**（540p 單層） | Dense SDPA：`1,306.36 ms/L`（`1.330 GiB`） | `top30_qt1024`：**`482.94 ms/L`**（**2.71×**、`rel_l2=0.00234`）<br>`top10_qt2048`：**`147.53 ms/L`**（**8.85×**） | 直接傳 MLX 4D bool mask 不會跳 tile，反而**慢 `1.16×–1.30×`** |
| **純 MLX `TurboVAED` 解碼**（`[1,48,3,16,28] -> [1,3,9,256,448]`） | MLX `nn.Conv3d` 爆衝：`10.804 GiB` | 時間分塊 `Conv2d`：**`419.26 ms`**、峰值 **`1.6428 GiB`**、誤差 **`0.0`** | 記憶體降 **`6.6×`**，80/80 tensors `strict=True` |
| **純 MLX `AudioVAE` ＋ `441/512` 傅立葉重採樣** | 單圖未切割：`6.1544 GiB` | 解碼 **`160.41 ms`**（峰值 `2.783 GiB`）＋重採樣 **`37.86 ms`**（與 SciPy 差 `5.364e-7`） | `291/291` tensors `strict=True`，含 20 ms 交叉淡化對齊 |

### 540p（`S=58,112`）前向耗時瓶頸拆解
同台 M5 Max 修正 NAX MoE 路徑（較誤傳 `lhs_indices`＋未編譯基準快 `18.7×`）後，**Attention 成為全模型 74.1% 的時間瓶頸**：
- **Attention × 40 層**：`57.80 s`（`74.1%`，其中純 Dense SDPA 佔 `52.25 s–52.37 s`）
- **Multi-Head MoE × 36 層**：`13.63 s`（`17.5%`）
- **Shared + Modality Experts + Split/Merge + mHC × 36 層**：`5.73 s`（`7.3%`）
- **Dense MLP × 4 層**：`0.87 s`（`1.1%`）

### Attention Lab：540p Selected-KV 3D Block-Sparse（`S=58,112`, `B=1, H=24, D=128, bfloat16, sinks=(24,)`）

| 設定（`B_tok`, `q_tile`, Top-K） | 有效 KV Token（比例） | 中位數 (ms/層) | 相對 Dense 加速 | 預估 40 層 SDPA (s) | 峰值記憶體 (GiB) | `rel_l2`（Peaked Q/K） |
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

## 二、Wave 2：Kernel-Turbo ＋ Self-Block 3D Sparse（`10s` 滿長實測）

| 版本／幾何規格 | Dense 耗時 / 單步 | Self-Block Balanced 耗時 / 單步 | 加速倍率 & 輸出一致性 | 系統資源狀態 |
| --- | --- | --- | --- | --- |
| **初版 Dense MVP（`272p 5s`, 40 步, 80 NFE）** | **`753.07 s`**（`18.83 s/step`）＋ `4.96 s` 解碼 | — | 首支全本地 `448×256` + 44.1 kHz 立體聲雪地紅狐 MP4 | 峰值 **`69.993 GiB`**、`vm_pressure_max = 1`、`0.0 MB` swap |
| **Wave 2 Kernel-Turbo（`272p 10s`, `14,336` 視訊 token）** | `11.60 s`（1-NFE）/ **`23.20 s/step`** | **`10.32 s`**（1-NFE）/ **`20.65 s/step`** | **`1.124×`**；`pred_v cos = 0.9987`, `pred_a cos = 0.9974` | 峰值 `70.793 GiB`、`vm_pressure = 1`、`swap_delta = -16.0 MB` |
| **Wave 2 Kernel-Turbo（`540p 10s`, `57,344` 視訊 token）** | `84.88 s`（1-NFE）/ **`169.75 s/step`** | **`58.72 s`**（1-NFE）/ **`117.44 s/step`** | **`1.445×`**；`pred_v rel_l2 = 0.0465, cos = 0.9990`, `pred_a rel_l2 = 0.0275, cos = 0.9996` | 峰值 `71.986 GiB`、`vm_pressure = 1`、`swap_delta = -24.0 MB` |
| **LoRA 數學與熱抽換驗證（`magi2_accel_ext`）** | `13/13` 目標層 | FP32 `rel_l2 = 0.0`；BF16 `max_rel_l2 = 4.88e-5` | `unmerge()` & `set_strength()` 誤差均為 `0.0` | 合成與真實張量切片通過 |

---

## 三、Wave 3：端到端零訓練雙重加速實測（`272p 5s` 與 `540p 5s`）

串接 **Kernel-Turbo（`ema` router bias、`12 GiB` cache 上限、無冗餘同步）＋ Self-Block 3D Sparse（`balanced`、warmup 6 步、`min_sparse_blocks=64`、保護 `0/1/38/39` 層）＋ TaylorSeer（`order=2`）＋ CFG-Cache ＋ `AudioRMSDriftGuard`** 實跑 `40` 步（`cfg_rescale=0.35`, `audio_cfg_rescale=0.0`）：

| 模式與解析度 | NFE 數（vs. 80） | Denoise 總耗時（單步均時） | 相對加速 | 實測品質、音訊與系統狀態 |
| --- | ---: | ---: | ---: | --- |
| 初版 Dense MVP（`272p 5s`） | 80 | `753.07 s`（`18.83 s`） | `1.00×` | 峰值 `69.993 GiB`、`0.0 MB` swap |
| **`dense_off`（`272p 5s`）** | 80 | **`422.49 s`**（`10.562 s`） | **`1.78×`** vs. MVP | 峰值 **`69.024 GiB`**、`vm_pressure = 1`、`swap_delta = -84.94 MB`；音訊 raw RMS `-55.50 dB`（`peak = 0.00606`） |
| **`sb_balanced_accel_balanced`（`272p 5s`）** | **50**（`14` Taylor + `2` CFG-Cache + `10` force refresh） | **`252.00 s`（`4.20 分鐘`，`6.300 s`）** | **`1.677×`** vs. `dense_off`<br>**`2.99×`** vs. MVP | 峰值 **`69.025 GiB`**、`vm_pressure = 1`、`swap_delta = -132.94 MB`；Latent PSNR **`26.08 dB`**（`cos = 0.8825`）；解碼 pixel `std = 86.759` vs. `85.882`，狐狸毛髮／雪地／松樹銳利無鬼影；音訊 raw RMS **`-47.65 dB`**（`peak = 0.01745`、`cos = 0.8883`、`13` 次 clamp / `10` 次強制刷新） |
| **`sb_balanced_accel_balanced`（`540p 5s`, `896×512`, 雪狐 Milestone 3）** | **47**（`13` Taylor + `7` CFG-Cache + `4` force refresh） | **`1,156.94 s`（`19.28 分鐘`，`28.924 s`）** ＋ `6.20 s` 解碼 | `nfe_speedup = 1.702×` | 峰值 **`70.326 GiB`**、`vm_pressure = 1`、`swap_delta = -80.0 MB`；松針／毛髮銳利度大幅優於 272p，單一雪球噴濺場景造成視覺前肢遮擋與 `audio_peak = 1.0`（`raw_rms = -37.33 dB`），並非 `540p` 稀疏異常（已由下方同設定之人像實測驗證） |
| **`sb_balanced_accel_balanced`（`540p 5s`, `896×512`, 多彩花市人像＋英語對話）** | **51**（`14` Taylor + `1` CFG-Cache + `12` force refresh） | **`1,254.40 s`（`20.91 分鐘`，`31.36 s`）** ＋ `8.73 s` 解碼 | `nfe_speedup = 1.569×` | 峰值 **`70.369 GiB`**、`vm_pressure = 1`、`0.0 MB` swap；**全程本地即時 `OptiQ-4bit` 3,914 字 JSON 編碼代表作**：五官對稱、五指輕觸向日葵自然、色彩飽滿、英語語音 `raw_rms = -29.92 dB`（`peak = 0.1699` 零破音） |

---

## 四、Wave 3：全離線組件與 `1080p@25fps` Refiner 實測

| 組件 | 權重／規格 | 本機實測表現 |
| --- | --- | --- |
| **`Qwen3.5-27B-OptiQ-4bit` 串流 Text Encoder** | `16.70 GB` 轉為 62 層 16 KiB 對齊分片（`207` 個 8-bit 投影覆寫 + 8-bit embed，`source_norms_pre_added=True`） | 修正預加 `+1.0` 重複加權後轉檔 **`7.474 s`**；盲測對齊上游 BF16 黃金向量：**`fox_cond cos = 0.982954`**（`rms ratio = 0.9883`）、**`neg_uncond cos = 0.990323`**（`rms ratio = 0.9954`）；實編碼 `[11, 5120] bfloat16` **`1.969 s`**（init `0.224 s` + encode `1.744 s`），峰值僅 **`0.7719 GiB`** |
| **純 MLX `Wan2.2` I2V Encoder** | `Wan2.2_VAE.pth`（`2.82 GB`，`86/196` encoder keys `strict=True`） | FP32 `T=1 rel_l2 = 2.60e-5`（`T=5: 2.73e-5`）；`[256×448]` 載入＋編碼 **`0.251 s`**（峰值 `2.6721 GiB`） |
| **`1080p@25fps` Refiner（`6.72B` 30 層 Window-Local GQA）** | `weights/ckpt/refiner`（`13.48 GB`、3 shards、`280/280` tensors `strict=True`） | 單元對齊 `9/9 PASS`（`minidit bf16 rel_l2 = 0.0077`, `trilinear = 5.6e-8`）；`1920×1088@25fps` 5 步 MP4 管線 **`2,427.476 s`**（Stage 1 `57.865 s` / Stage 2 `2,242.931 s` / Stage 3 `126.599 s`），峰值鎖定在 **`46.492 GiB`**（`0` swap）。*(註：首測直接拿壓縮過的 272p MP4 以 `bf16` 重編碼造成低光閃爍；於 `pipeline.py` 補上 `--input-latent` ＋ 25fps FP32 解碼封裝留待社群接手。)* |

---

## 五、雲端蒸餾（A100-80GB `G1/G2`）與本機 M5 Max 16 組 `G3` 隔離覆盤

### 5.1 雲端 `G1/G2 v1` 訓練數據（`Colab A100-SXM4-80GB`, `magi2_distill/`）
- **資料集與離線快取**：精選 `100` 支 CC-BY/CC0 公開片段（`65` 個獨立來源、單源 `<= 2` 支、80% 實拍 / 20% 動畫、272p `2.0 s` 片段搭配人工逐片標註），以 62 層串流文字編碼器離線快取完成（`anchor_max_abs_diff = 0.0`）。
- **Ampere SM 80 NVFP4 補丁**：補上純 Triton `uint8` E4M3FN 位元解碼（`0 diff` 位元等價）與 Python 3.13 `TORCH_COMPILE_DISABLE=1` 守衛，讓無硬體 FP8 的 A100-80GB 順利跑過單卡訓練（`G1a = 40.55 GiB`、`G1c = 37.54 GiB` PASS）。
- **單前向融合 `rCM + DMD2`（`dmd_every=2`, `rank=16`, `alpha=16`, `344` 個 LoRA + `838` 個原生張量）**：單步耗時自 `288.8 s` 壓至 **`151.21 s/step`**（峰值 VRAM `37.99 GiB`），穩跑 **`350/400` 步**後因驗證停滯自動收尾（G2 實耗 `195.81 CU`，整場活動合計 `227.43 CU`）：
  - 單步驗證（`sigma=0.5`）：最佳 **step 150 `val_loss = 0.5072`**（`val_audio_rms_rel_diff = -3.64%`），**step 350 `val_loss = 0.5152`**（`+4.39%`、`gate_pass = True`）。
  - **核心教訓**：單步 `sigma=0.5` 驗證過關**完全不代表**多步真實採樣品質過關——一回到 M5 Max 本機實機展開即現形（見下表）。

### 5.2 本機 M5 Max `G3` 16 組根因隔離實測（`272p 5s/2s` 與 `540p 5s`，真 1-NFE 無 CFG）
以下全數採用 `v0.3.0` 本機修復（`magi2_mlx/solver.py` 真 1-NFE 無 CFG ＋ `magi2_accel_ext/lora_mlx.py` `retain_base_snapshot=False` 零額外記憶體原地合併、`0.0 MB` swap）：

| 測試組與幾何規格 | 採樣器 / 步數（NFE） | 適配器參數 | 降噪耗時（加速倍率） | 峰值 MLX 記憶體 | `video_clip_pct` | `lat_a_rms` vs. 40 步 | 音訊 WAV vs. 40 步 | 視覺與診斷結論 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dense_off` 基準（`272p 5s`）** | UniPC-2 / 40s（80 NFE） | 無（CFG 5/7） | `422.49 s`（`1.00×`） | `69.02 GiB` | — | `0.00%` | `0.00%`（`-55.5 dB`） | 乾淨參考基準 |
| **`base_unguided_16s`（`272p 5s`）** | UniPC-2 / 16s（16 NFE） | 無（CFG 1/1） | `75.63 s`（`5.59×`） | `69.01 GiB` | `2.98%` | `-10.66%` | `-29.09%` | 乾淨無失真，未加 CFG 偏柔 |
| **`step150_unguided_16s`（`272p 5s`）** | UniPC-2 / 16s（16 NFE） | `s150`, `scale=1.0`, `nat=1.0` | `72.04 s`（`5.86×`） | `69.01 GiB` | **`11.97%`** | **`+64.71%`** | `-79.28%` | 嚴重過飽和；第 150 步前就已烤糊 |
| **`step350_unguided_16s`（`272p 5s`）** | UniPC-2 / 16s（16 NFE） | `s350`, `scale=1.0`, `nat=1.0` | `86.77 s`（`4.87×`） | `69.01 GiB` | **`13.28%`** | **`+63.25%`** | `-72.11%` | 嚴重對比過衝與音訊潛空間暴衝 |
| **`step350_unguided_12s`（`272p 5s`）** | UniPC-2 / 12s（12 NFE） | `s350`, `scale=1.0`, `nat=1.0` | `64.28 s`（`6.57×`） | `69.01 GiB` | **`13.20%`** | **`+58.80%`** | `-77.89%` | 12 步過飽和現象完全相同 |
| **`iso_nativeonly_5s`（`272p 5s`）** | UniPC-2 / 16s（16 NFE） | `s350`, `scale=0.0`, `nat=1.0` | `74.9 s`（`5.64×`） | `69.01 GiB` | **`3.31%`** | `-8.55%` | `-19.46%` | **完全乾淨自然**——證實 MLX 載入與 838 組原生鍵（`cos=0.9999–1.0000`）100% 無錯 |
| **`iso_sc020_5s`（`272p 5s`）** | UniPC-2 / 16s（16 NFE） | `s350`, `scale=0.20`, `nat=0.20` | `80.4 s`（`5.25×`） | `69.01 GiB` | **`4.29%`** | **`+2.79%`** | `-44.83%` | `G2 v1` 在 272p 雪狐上的唯一自然甜蜜點 |
| **`iso_s350_unipc16_2s`（`272p 2s`, 訓練同長）** | UniPC-2 / 16s（16 NFE） | `s350`, `scale=1.0`, `nat=1.0` | `34.3 s` | `69.01 GiB` | **`17.09%`** | **`+74.79%`** | **`+490.99%`** | **鐵證一槍斃命**：退回完全同長的 `2.0 s` 反而更糊更爆，證實元兇是訓練 Loss 而非時長外推 |
| **`cm_8s_sh5`（`272p 5s`）** | CM-ReNoise / 8s（8 NFE） | `s350`, `scale=1.0`, `nat=1.0` | **`35.82 s`（`11.8×`）** | `69.01 GiB` | `4.91%` | `-6.82%` | **`-97.54%`**（`-87.7 dB`） | `f030` 乾淨不糊，但 `f060` 偏青且隨機重加噪使 AudioVAE 塌成靜音 |
| **`iso_s350_cm8_eulaud_2s`（`272p 2s`）** | 視訊 CM8 + 音訊 Euler8（8 NFE） | `s350`, `scale=1.0`, `nat=1.0` | **`16.8 s`** | `69.01 GiB` | **`4.89%`** | `+57.87%` | **`-28.51%`** | **解耦突破**：保留清晰視訊同時把音訊救回正常響度 |
| **`portrait_540p_5s_sc020_16s`（`540p 5s`）** | UniPC-2 + `sb_balanced`（`warmup=4`）/ 16s（16 NFE） | `s350`, `scale=0.20`, `nat=0.20` | **`406.9 s`（`6.78 分`, 比 40 步快 `3.08×`）** ＋ `9.20 s` 解碼 | **`70.37 GiB`** | `2.13%` | — | **`-3.45%`**（`raw -30.22 dB`） | 縮圖看似自然，但 2.2× 局部放大暴露額頭噪點斑、項鍊消失與紋理糊化（見第六節） |

<p align="center">
  <img src="../assets/g3_distill_isolation_f24.jpg" width="840" alt="272p 雪狐 G3 蒸餾 5 格根因隔離對照圖" />
</p>

---

## 六、同題 `540p` 局部追蹤放大三方對打（vs. MiniMax H3）與止步 `v0.3.0` 決策

最初單看 `portrait_540p_5s_sc020_16s.mp4`（`6.78 分鐘`）的整圖縮圖時，我們一度以為跨解析度蒸餾已經非常成功。直到改用嚴格的 **2.2×–2.5× 重點區域追蹤放大圖**（說話高峰連續 4 幀臉眼嘴、手部觸碰向日葵 4 幀、針織／項鍊／花瓣與背景高頻紋理，並搭配實聽與 FFT 頻譜分析），並拿完全相同的 5 秒花市人像英語對白題目（`"Look at these colors, the whole market smells like summer!"`）在同台 M5 Max 128 GB 上與 **MiniMax H3（`pi-H3 1.5 4-step DWD` on Apple Silicon Metal4）** 正面對打後，結果徹底翻轉了原本的投入評估：

| 實測指標（同台 M5 Max 128 GB、`896×512` 5 秒花市人像英語對白） | **MiniMax H3（`pi-H3 1.5 4-step DWD`）** | **MAGI-2 MLX 40 步（`sb_balanced + accel_balanced`）** | **MAGI-2 MLX 16 步蒸餾（`G2 v1`, `scale=0.20`）** |
| --- | --- | --- | --- |
| **端到端生成耗時** | **`62.05 s`（`1.03 分`）** | `1,254.40 s`（`20.91 分`）＋ `8.73 s` 解碼 | `406.9 s`（`6.78 分`）＋ `9.20 s` 解碼 |
| **峰值 GPU / 統一記憶體** | **`~8.6 GiB`**（INT8 Attn 快取，階段峰值 `9.8 GiB`） | `70.37 GiB`（`0.0 MB` swap） | `70.37 GiB`（`0.0 MB` swap，零額外 LoRA 記憶體） |
| **原生幀率與音訊格式** | **`24 fps`（`124` 幀、`5.17 s`）** / `32 kHz` 立體聲 | `12.5 fps`（`61` 幀、`5.0 s`） / `44.1 kHz` 立體聲 | `12.5 fps`（`61` 幀、`5.0 s`） / `44.1 kHz` 立體聲 |
| **音訊響度與 `8–16 kHz` 高頻空氣感** | **`-17.87 dB`**，開頭自然輕笑吸氣＋語氣生動有感染力（`8–16 kHz`：`0.22%`） | `-31.0 dB`（`raw -29.92 dB`），**`8–16 kHz` 空氣感最高（`0.63%`）**，語氣偏平 | `-31.0 dB`（`raw -30.22 dB`），聽得懂但 **`8–16 kHz` 崩降 `6×` 僅剩 `0.10%`**（比 32 kHz H3 更悶） |
| **2.2× 連續 4 幀臉部與嘴型** | **勝出**：啞光實拍膚質、說話「oo／ah」圓唇與自然眨眼眼神演繹到位 | 單幀髮絲睫毛極銳利，但膚質偏 AI 亮面感且說話高峰連 4 幀嘴角幾乎定格 | **放大現形**：額頭中央 6 幀固定出現褐色噪點斑、唇齒邊界糊化 |
| **2.3× 4 幀手部觸花追蹤** | **勝出**：右手自然伸入 → 輕觸花瓣 → 流暢收回出鏡（帶 24 fps 動態模糊） | 手指與花蕊單幀如單眼照，但手摸上去後像雕像定格 | 手指蠟化定格；粉紅牡丹融成深色邊緣紫紅蠟塊 |
| **2.2× 針織、項鍊與背景紋理** | 黃色針織、綠松石項鍊、花束與散景自然（略帶 4 步微柔焦） | **勝出（靜態微銳度王）**：針織紋、項鍊、向日葵籽與背景鬱金香全如單眼照 | 針織變糊塊、**綠松石項鍊消失**、背景花籃融成油畫色塊 |

| 說話高峰連續 4 幀臉眼嘴放大（`showdown_roi_lipsync_consec.jpg`） | 手部觸碰向日葵 4 幀追蹤放大（`showdown_roi_hand_bouquet.jpg`） |
| :---: | :---: |
| <img src="../assets/showdown_roi_lipsync_consec.jpg" width="440" alt="2.2倍放大連續4幀臉部與嘴型三方對照" /> | <img src="../assets/showdown_roi_hand_bouquet.jpg" width="440" alt="2.3倍放大4幀手部觸碰向日葵三方對照" /> |

<p align="center">
  <img src="../assets/showdown_roi_textures.jpg" width="660" alt="2.2倍放大髮絲、黃色針織、綠松石項鍊、花束與背景鬱金香三方對照" />
</p>

### 決策理由與留給社群的五個明確缺口
由於 MAGI-2 Preview 背負 **`66.9 GiB` NVFP4 114B MoE 權重體量**，Apple Silicon 統一記憶體頻寬直接鎖死了本機加速上限——就算修好 `G2 v2` 壓到 8–12 步，也仍需約 `3.5–5 分鐘`、`70 GiB`、`12.5 fps`，在日常影音產製上無法取代輕量 4 步原生 Metal 引擎（`~1 分鐘`、`~8.6 GiB`、`24 fps`）；而 `6.72B` Refiner（`~40 分鐘`）綁死於 Wan2.2 48 通道潛空間，也無法外溢給其他引擎共用。因此我們選擇在 **`v0.3.0`** 完整收尾，並把剩下的五個洞交棒給有興趣的社群朋友：
1. **修好 `G2 v2` 少步蒸餾目標函數**（`magi2_distill/objectives.py`, `train_distill.py`）：限幅或移除 `hybrid_student_loss`／`dmd2_generator_loss` 中會塌縮的 `norm_v`／`norm_a` 分母、將 0-token `empty_ctx` 換成 `DEFAULT_NEGATIVE_PROMPT`、加上 `audio_cfg_rescale >= 0.5`、混訓 `2s–5s`，並以真實 8–16 步局部放大展開取代單步驗證。
2. **實作「視訊／音訊解耦」一致性採樣器**（`run_magi2_local_mvp.py`）：將 `--sampler cm_decoupled`（視訊 `CM-ReNoise` ＋ 音訊確定性 `Euler`/`UniPC`）接進 CLI，釋放 `8` 步（`272p ~35 s` / `540p ~3.3 分`）且不讓 AudioVAE 靜音。
3. **64 GB Mac 的 40 層 DiT 串流載入**（`magi2_mlx/stfile.py` -> `model.py`）：把已驗證於 62 層文字編碼器的 `StreamedLayerSource`／`MixedLayerSource` 接進 40 層 DiT 主迴圈。
4. **乾淨潛空間 `1080p` Refiner 管線與加速**（`magi2_refiner_mlx/pipeline.py`）：補上 `--input-latent` ＋ 25 fps FP32 解碼封裝，並探索 NVFP4/INT8 量化或 Window-Local GQA 算子融合。
5. **M1–M4 Max／Ultra 實測與專用 Metal 稀疏注意力核心**：補齊非 NAX 世代機型實測，並將 Selected-KV 區塊稀疏融合為專屬 Metal kernel。

---

## 七、十一個關鍵工程踩坑與技術轉折

1. **從 NO-GO 到 18.7× 暴衝的「參數傳法陷阱」（同機算子修正）**：v1 測試傳入 `lhs_indices=tok_ids` 時，MLX 悄悄略過 M5 NAX 融合核心 `affine_gather_qmm_rhs_nax` 退回慢路徑。改為先 gather 活化、傳 `lhs_indices=None, sorted_indices=True` 並搭配 `@mx.compile swiglu7` 後，M5 Max 同機單層 MoE 從 `5,841.51 ms` 掉到 **`312.04 ms`**（屬於同機算子路徑修正，非跨世代晶片 M5 vs. M1–M4 對比），540p 10 秒 40 層全常駐跑出 **`83.92 s`**（反超 A100-40GB SSD 串流 `2.56×`）。
2. **MLX SDPA 傳入 4D bool mask 不跳 tile 反而變慢**：實測傳入 `[1, 1, S, S]` 或 `[1, 24, S, S]` 稀疏遮罩非但不加速，反而**慢 `1.16×–1.30×`** 且暴增記憶體（`5.442 GiB` 起跳）。改為保留音訊／文字全稠密、只 Gather Top-K 3D 影像區塊的純 MLX **Selected-KV Sparse**，單層實測加速 **`2.71×–8.85×`**。
3. **時間分塊 `Conv2d` 化解 MLX `Conv3d` 的 10.8 GiB 記憶體炸彈**：MLX `nn.Conv3d` 會在 `[1, 48, 3, 16, 28]` 展開巨大 `im2col` 暫存（`10.804 GiB`）。將因果 3D 卷積拆成時間滑動分塊 `mx.conv2d` 相加後，峰值驟降 **`6.6×`** 至 **`1.6428 GiB`** 且誤差為 **`0.0`**。
4. **5 幀短片抓出 Self-Block 垂直鬼影 Bug**：在只有 28 個 3D 區塊的極短片上，原本 `q_blocks_per_tile=7` 把 `k_sel=7` 配額吃光、切斷跨列注意力造成垂直鬼影；加上 `q_blocks_per_tile <= max(1, k_sel // 4)`、`min_sparse_blocks=64`（短片自動退回全稠密）與強制保護 `0/1/38/39` 邊界層後徹底根除。
5. **`1080p Refiner` 從 `87 GiB + 14 GiB swap` 壓平到 `46.49 GiB`**：原本 30 層 × chunk 迴圈 × CFG 雙路完全懶惰求值，把 60 層共約 26 萬 token 同時堆進圖中；在每個 chunk 與每層邊界加上 `mx.eval()` 並限制 `8 GiB` cache 後，5 步精修穩穩停在 **`46.492 GiB`**、`0` swap。
6. **拆解 1080p 低光噪點與閃爍的雙重元兇**：9/9 單元對齊證實 `6.72B` Refiner 權重與數學無誤；低光閃爍來自誤拿 **H.264 壓縮過之 `272p @ 12.5 fps` MP4** 經幀複製與硬放大 `4.3×`，再以 **`bfloat16` `Wan2.2_VAE` 重編碼**（量化誤差約為 FP32 的 `125×`：`3.3e-3` vs. `2.6e-5`）。乾淨預覽潛空間目前可先透過 `run_magi2_local_mvp.py refine`（內建 `trilinear_upsample_latents`）精修；下一步將於 `magi2_refiner_mlx/pipeline.py` 補齊 `--input-latent` ＋ 25fps FP32 解碼封裝，並完成乾淨 `540p -> 1080p` 端到端實測。
7. **272p 5s 加速版 `16.03 dB` PSNR 與 `+146.8%` 音量差的判讀**：打開 [`assets/compare_272p_5s_fmid.png`](../assets/compare_272p_5s_fmid.png) 可見加速版（4.20 分鐘）紅狐與松樹細節銳利無模糊，低 pixel PSNR 純粹來自不同取樣路徑造成狐狸站姿與樹位微幅平移；音訊 raw RMS 從 `-55.50 dB`（極安靜雪地底噪 `0.001679`）變為 `-47.65 dB`（`0.004143`、`peak = 0.01745`、波形餘弦相似度 `0.8883`），只因基準分母接近靜音才顯成高百分比。這也確認 `TaylorSeer + CFG-Cache` 屬近似快速採樣路徑，需要嚴格 Seed 復現時請關閉 `--taylor-mode` 與 `--enable-cfg-cache`（或改用 `--preset dense`／純 `self_block`）。
8. **靠換新主題測試活逮 `OptiQ-4bit` 隱性 RMSNorm 重複 `+1.0` Bug**：首度以自家花市人像 JSON 提示詞進行實戰編碼時，因 `mlx-community/Qwen3.5-27B-OptiQ-4bit` 在轉檔時已預加 `+1.0`（不同於 HuggingFace 零中心權重），重複再加一次 `+1.0` 導致 62 層殘差振幅暴衝 `2.57×`（`RMS 10.85 vs 4.23`）。在 `text_encoder.py` 補上 `source_norms_pre_added` 自動偵測並於 `test_io_and_text.py` 加入回歸測試後，盲測對齊上游 PyTorch BF16 達 **`cos = 0.9903 / 0.9830`**（`RMS ratio = 0.9954 / 0.9883`），隨即一次跑出乾淨的 `540p` 花市人像英語開口示範片。
9. **消滅 `+13 GiB` LoRA 合併記憶體尖峰與補齊真 1-NFE 無 CFG 推理（`v0.3.0`）**：40 層全模型掛載 LoRA 時若採 `retain_base_snapshot=True`，會複製全部 `344` 個 GroupedLinear BF16 基準快照（`~13 GiB`）且延遲至迴圈結束才一次 `mx.eval`，直接觸發 macOS 記憶體看門狗（`avail 20.6 -> 12.83 GiB`）。在 `run_magi2_local_mvp.py` 改用 `retain_base_snapshot=False` 逐張量原地串流合併並週期性 `mx.clear_cache()` 後，達成 **`0.0` 位元等價**且**零額外記憶體開銷**（`69.01–70.37 GiB`、`0.0 MB` swap）；同時在 `magi2_mlx/solver.py` 補齊 `"unguided"` 模式，使 `CFG=1.0` 真正只跑 **1 NFE/步**。
10. **活逮 `G2 v1` 過飽和元兇：DMD2 塌縮分母（`magi2_distill/objectives.py`）**：16 組本機隔離實驗證明 `NativeOnly`（`scale=0.0, native=1.0`）完全乾淨（`clip = 3.31%`），反倒是完全同長的 `2.0 s` `scale=1.0` 過飽和與爆音更嚴重（`clip = 17.09%`、`lat_a = +74.79%`、`wav = +490.99%`）。問題根源是 DMD2 梯度除以 `norm_v = mean(|x0_gen - x0_real|)` 在學生收斂時分母塌縮造成梯度過度放大，再疊加未做 rescale 的 `audio_cfg = 7.0` 與 0-token `empty_ctx`；而單步 `sigma=0.5` 驗證（`0.5072`）完全沒測出這個多步失真。
11. **AudioVAE 隨機重加噪敏感性與「局部放大驗收」紀律**：8 步 `CM-ReNoise`（`35.82 s`、`11.8×`）能消掉 `f030` 視訊過飽和（`clip = 4.91%`），但隨機重加噪會破壞 AudioVAE 相位使音訊跌成 `-97.54%` 靜音；改採「視訊 `CM-ReNoise 8s` ＋ 音訊確定性 `Euler 8s`」即可將音訊救回 `-28.51%`。最後，從「只看縮圖」改為「`2.2×–2.5×` 重點區域追蹤放大＋實聽頻譜」立刻抓出縮圖掩蓋的額頭斑點、項鍊消失與定格嘴型，確認這應成為一切影片模型驗收的鐵律。

---

## 8. `v0.4.0`：MAGI-2 482B NVFP4 純 MLX 實測基準與除錯覆盤（`MLX 0.33.0`，2026-12-30 → 2026-12-31）

- **模型**：`sand-ai/MAGI-2`（482B 總參數 / `~27B` 活化，40 層：4 層多模態 Dense `[0,1,38,39]` + 36 層 MoE `[2..37]`，44.1 kHz 立體聲 `EAR_VAE`），由 41 片 `mesmertech/MAGI-2-NVFP4` 轉檔為 `254 GiB` 16 KiB 對齊 `.mg2l`。
- **配套驗證（`verify_companions_and_skeleton.py`，零 PyTorch）**：
  - `EAR_VAE` FP32 解碼一致性：`cos = 0.9999991`、`rel_l2 = 0.002677`、`73.83 ms`（5s 立體聲、`1.977 GiB`）；BF16 `62.62 ms`（`0.989 GiB`、`cos = 0.9999721`）；FP32 編碼 `cos = 1.0`。
  - 真實 Layer 2 NVFP4 對照 PyTorch CPU：`cos = 0.999959`（`rel_l2 = 0.009098`）。
  - DMD2 v3 6 步 LoRA（144 個 adapter、層 `2..37`、無 routed expert）免反量化旁路對照 FP32 合併：`qkv cos = 0.999999`，其餘三組皆 `0.999998`。
  - `Qwen3.5-27B-OptiQ-4bit` 62 層串流（含預加 `+1.0` RMSNorm 修正）：轉檔 `8.0 s`，1,260 token 花市 prompt 編碼 `4.63 s`（`rms = 4.0307`）。
  - `TurboVAED` `80/80` `strict=True`（`missing=0, unexpected=0`），`Wan2.2Encoder` `strict=True`。

### A. 瓶頸排除：無上限 Metal 快取（`46 GiB` 壓縮／`5.8 GiB` swap）vs `12 GiB` 上限
| 設定（`540p 5s @12.5fps`, `S=30,148`, MoE `Sparse30`／邊緣 Dense） | 單步耗時 | SSD 讀取速度 | 暴露 `wait` | 記憶體／Swap |
| --- | ---: | ---: | ---: | --- |
| 無上限快取 + 雙 staging buffer + `resident=2`（step 2 後中止） | `368.8–437.2 s` | `5.25–5.39 GiB/s` | `0.0 s`（GPU 遭拖慢） | `46.0 GiB` 壓縮、**`5.8 GiB` swap** |
| **`mx.set_cache_limit(12 GiB)` + 單 staging buffer + `resident=0`（6 步 DMD2）** | **`145.5–180.8 s`** | **`13.25 GiB/s`** | **`0.03 s` 總計** | `active = 13.20 GiB` 持平、`peak = 36.99 GiB` |
| **`mx.set_cache_limit(12 GiB)` + 單 staging buffer + `resident=0`（8 步無 LoRA UniPC2）** | **`130.7–145.7 s`** | **`13.19–13.97 GiB/s`** | **`0.02 s` 總計** | `active = 13.10 GiB` 持平、`peak = 36.90 GiB` |

### B. 多片共用 SSD 批次（`B=1` vs `B=2` vs `B=4`）— M5 Max 負面實測（NO-GO）
- **異長一致性（`S=256` & `S=272`，真實 5 片骨架）**：PASS（LoRA `B=1 vs B=2 cos = 0.9999850 / 0.9999857`、無 LoRA `0.9999852`）。
- **真實 4 片冷串流 Ping-Pong（`layer_02..05`, `540p 5s`, `S=29,184`, `mx.async_eval` 雙緩衝）**：

| 批次 | 預熱 (`L02`) | 穩態 `L03/L04/L05` (s) | 中位數 (s/層) | 每支攤提 (s/層) | 相對 `B=1` | 平均 I/O 等待 | 峰值 MLX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B=1`** | `3.563 s` | `2.057 / 2.334 / 1.725` | **`2.057 s`** | **`2.057 s`** | **`1.00×`** | `0.229 s` | `36.42 GiB` |
| `B=2` | `21.599 s` | `10.634 / 8.447 / 5.487` | `8.447 s` | `4.223 s` | **`0.49×`** *(NO-GO)* | `0.246 s` | `47.43 GiB` |
| `B=4` | — | 中止（`>120 s` 逾時） | — | — | — | — | 記憶體壓力 |

**結論**：RTX 5090 多卡／單卡常受限於較慢 SSD（3.5–11 GB/s），故批次能攤提讀碟；M5 Max `13+ GiB/s` SSD 讀取幾乎完全藏在 GPU 計算後面。後續 M5 Max 加速應聚焦 **GPU 算力**（Audio-Guarded First-Block Cache、兩階段 Small Steps、1-step Refiner），而非多片批次。

### C. 四方同 Prompt 完整對照（`896×512` 5s 花市人像）
| 指標 | **H3 `pi-H3 1.5` (4步)** | **MAGI-2 114B Preview (40步)** | **482B 6 步 DMD2 v3** | **482B 8 步 UniPC2 (無LoRA)** |
| --- | ---: | ---: | ---: | ---: |
| 總耗時（wall） | **`62.05 s`** | `20.91 min` | **`16.45 min`** (`987.2 s`) | **`19.30 min`** (`1,158.0 s`) |
| 解碼（`TurboVAED` / `EAR_VAE`） | — | `6.21 s` / `2.52 s` | `14.55 s` / `0.679 s` | `14.44 s` / `0.688 s` |
| 累計 SSD 讀取／速度 | — | 常駐 | `1,502 GiB` @ `13.25 GiB/s` | `2,003 GiB` @ `13.19 GiB/s` |
| 峰值 MLX 記憶體 | **`~8.6 GiB`** | `70.37 GiB` | **`36.99 GiB`** | **`36.90 GiB`** |
| 音訊（`RMS` / `peak` / `0–4 kHz`） | `32 kHz` `-17.87 dB` / `0.809` / `99.11%` | `44.1 kHz` `-31.0 dB` / `0.170` / `98.89%` | `44.1 kHz` `-21.95 dB` / `0.620` / `99.69%` | **`44.1 kHz` `-19.96 dB` / `0.717` / `99.76%`** |

---

## 9. `v0.5.0`：純 MLX `Wan2.2_VAE`、Fused Metal mHC、16:9 撕裂根治與特寫 H3 對照（2026-12-31 → 2027-01-01）

### A. 完整純 MLX `Wan2.2_VAE` vs `TurboVAED`（同顆潛空間、FP32）
| 解碼器 | Strict 載入 | 解碼耗時 | 峰值記憶體 | 全圖銳度 Lap | 人臉銳度 Lap | 手／花銳度 | 交叉 PSNR / SSIM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `TurboVAED` | `80/80` | `12.40 s` | `11.39 GiB` | `124.31` | `380.37` | 基準 | `—` |
| **`Wan2.2_VAE`（預設）** | **`110/110`** | `40.27 s`（`+27.9 s`） | `25.83 GiB` | **`179.90`（`1.447×`）** | **`705.01`（`1.854×`）** | **`1.283×`** | `35.34 dB` / `0.97685` |

### B. Fused Metal mHC 微基準（`layer_02`, `S = 31,948`）
| 算子 | 未融合／基準 | 融合 Metal／編譯 | 加速倍率／一致性 |
| --- | ---: | ---: | --- |
| `mhc_post_metal`（`bf16`） | 未融合 `mhc_post_mlx` | **`6.70–7.16 ms`**（`493.3 GB/s`） | **`9.25×`** |
| `mhc_mix4_metal`（`bf16`） | 未融合加權求和 | **`3.97–5.07 ms`** | **`6.59×`**（bit-exact `rel_l2 = 0.0`） |
| `sinkhorn20_compiled` | 20 次 eager 迴圈 | **`1.11–1.17 ms`** | 單次編譯派發 |
| `mhc_pre_metal`（`fp32`, `t_chunk=4096`） | `111.96 ms` | **`40.14 ms`** | **`2.79×`** |
| `mhc_pre_metal`（`bf16`, `t_chunk=2048`） | `111.96 ms` | **`25.21 ms`** | **`4.44×`** |
| MoE `fp32` scatter-add | 每層 64 次 `argsort` | 原地 `.at[tok_ids].add` | **`-102.8 ms/層`**（`cos = 1.00000002`） |

### C. 16:9 `896×512` 稀疏注意力接縫修復（未對齊 `q_tile=4096` → 影格對齊＋自塊釘選）
| 潛空間接縫座標 | 指標 | 修復前（未對齊 `q_tile=4096`） | 修復後（影格對齊＋自塊釘選） |
| --- | --- | ---: | ---: |
| `t=9, h=4, w=32`（`4×4096 = 16,384`，顯性 `f35–f37` `y ≈ 64` 撕裂） | `td_left_mean` / `h_above_left` | `0.5258` / `0.7175` | **`0.4228` / `0.5446`** |
| `t=9, h=4, w=32` | `w_disc`（相對 `t-1` 比值） | `0.7076`（`1.534×`） | **`0.4470`（`0.902×`）** |
| `t=6, h=27, w=24`（`3×4096 = 12,288`，隱藏接縫） | `td_left` vs `td_right` | `0.3476` vs `0.6612` | **`0.4486` vs `0.4529`** |
| `t=6, h=27, w=24` | `w_disc`（相對 `t-1` 比值） | `0.8612`（`1.365×`） | **`0.5526`（`0.798×`）** |

### D. 16:9 大臉特寫三方公平對照（`seed = 2027`, `BT.709 tv`）
| 指標（除註明外均統一 `896×512` 網格） | **MAGI-2 482B `540p`*** | **MiniMax H3 `512p`** | **MiniMax H3 `768p`** |
| --- | ---: | ---: | ---: |
| 總耗時／幀率／幀數 | `766.53 s`（`12m47s`）/ `12.5 fps`（`65 f`） | **`130 s`（`2m10s`）** / **`24 fps`**（`124 f`） | `338 s`（`5m38s`）/ **`24 fps`**（`124 f`） |
| `f0` 全圖／3 臉 PSNR vs Ref | **`32.86 / 31.08 dB`** | `28.19 / 27.03 dB` | `30.25 / 29.13 dB` |
| 色偏 `R−B`（`f0`／中段） | **`−0.01 / +0.98`** | `+1.89 / +2.26` | `+1.24 / +2.58` |
| 動態 `t1+` 3 臉銳度（Lap） | **`775.7`**（`2.60×` / `1.89×`） | `298.5` | `409.7`（原生 `173.0`） |
| `d2` 閃爍／`clip%`／音訊 RMS | `6.994` / `0.444%` / `-44.07 dB` | **`5.449`** / **`0.278%`** / `-48.02 dB` | `5.948` / `0.336%` / `-54.61 dB` |

> *`*` 數據測於 StereoSurfer 內部加速分支（尚未開源）。公開版 `v0.5.0` 完整提供 `Wan2.2_VAE`、影格對齊自塊釘選 `Sparse30`、Fused Metal mHC（`--fast-mhc`）、`fp32` scatter-add MoE、`BT.709 colr` 與解耦 `--audio-sampler`。*
