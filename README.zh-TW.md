**語言切換：** [English](README.md) | [繁體中文](README.zh-TW.md)

# MAGI-2 MLX

**專為 Apple Silicon（M5 Max 128 GB 等高記憶體 Mac）打造的純 MLX（零 PyTorch）MAGI-2 全系列推論套件：支援旗艦版 Sand.ai MAGI-2 482B（`~27B` 活化 MoE、44.1 kHz 立體聲、零等待 `F_NOCACHE` NVFP4 串流）與 MAGI-2 Preview 114B（全常駐），涵蓋 Kernel-Turbo、M5 NAX NVFP4 MoE、Self-Block 3D 稀疏注意力、TaylorSeer／CFG-Cache、離線串流 Qwen3.5、I2V／R2V、1080p Refiner、LoRA 與單卡 H100 蒸餾工具組。**

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M5%20Max%20%2F%20MLX%200.33.0-000000?logo=apple)](https://github.com/ml-explore/mlx)
[![Model](https://img.shields.io/badge/Model-MAGI--2%20482B%20%2B%20Preview%20114B-blue)](https://huggingface.co/sand-ai/MAGI-2)
[![Status](https://img.shields.io/badge/Status-v0.5.0%20純MLX畫質修復與mHC融合版-brightgreen)](#v050-更新完整-wan22_vae169-撕裂根治metal-mhc-融合與-bt709)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-green)](LICENSE)
[![Audio VAE](https://img.shields.io/badge/Audio%20VAE-Stability%20AI%20%2F%20EAR__VAE-orange)](THIRD_PARTY_NOTICES.md)

> **`v0.5.0` 最新進展（完整 `Wan2.2_VAE`、16:9 撕裂根治、Fused Metal mHC、`BT.709 colr` 與音訊解耦）：**
> 本版針對 **MAGI-2 482B** 純 MLX 推論堆疊進行品質、正確性與 mHC 算子全面升級：
> - **純 MLX 完整 `Wan2.2_VAE` 解碼器（`110/110 strict=True`，預設 `--vae-decoder wan22`）**：同顆潛空間對比 `TurboVAED`，**人臉銳利度 `1.854×`**、全圖 `1.447×`，解碼僅多 `+27.9 s`（`40.27 s` vs `12.40 s`）。
> - **影格對齊＋自有空間塊釘選 `Sparse30`（`gqa_block_sparse_sdpa`）＋ I2V `pin_first_frame=True`**：根治 16:9 約 3 秒處頭巾下緣橫向撕裂（修正前未對齊 `q_tile=4096` 切裂空間塊，修正後 `w_disc` 斷崖 `0.7076 → 0.4470`）。
> - **Fused Metal mHC（`--fast-mhc`）＋ `fp32` scatter-add MoE**：`mhc_post_metal` **`9.25×`**、`mhc_mix4_metal` **`6.59×`**（bit-exact）、`sinkhorn20_compiled`（`1.11–1.17 ms`）、`mhc_pre_metal` 最高 **`4.44×`**（`bf16` chunk `2048`），以 `fp32` scatter-add 取代每層 64 次 `argsort`（推估 6 步 540p 搭完整 `Wan2.2_VAE` 約 `~13.6 min`，較 `v0.4.0` `16.45 min` 更快更銳）。
> - **色彩與音訊修正**：補齊 **`BT.709 tv` + `colr nclx`** MP4 標記（根治 VLC 等播放器偏紅），並新增 **`--audio-sampler euler`** 解耦音訊採樣（消滅 8 步 `UniPC2` 雙聲過衝）。
> - **Release 附件說明**：`v0.5.0` Release 所附 `magi2_482b_closeup_540p_5s.mp4`（`12m47s`, `896×512 @ 12.5 fps`, `BT.709`）與 `magi2_482b_flower_market_1080p_25fps.mp4`（`1920×1088 @ 25 fps`）係以**StereoSurfer 內部加速分支（尚未開源）**算成，詳見下方說明；本版不另發佈公開技術長文 Gist。

> **範圍與授權說明：** `magi2_482b/` 執行 **MAGI-2 482B**（`sand-ai/MAGI-2`／`mesmertech/MAGI-2-NVFP4`，MAGI Model Community License），搭配 `EAR_VAE` 44.1 kHz 立體聲與 `Wan2.2_VAE`／`TurboVAED`。既有 `magi2_mlx/` 持續支援 **MAGI-2 Preview 114B**（Apache-2.0），詳見 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

---

## `v0.5.0` 更新：完整 `Wan2.2_VAE`、16:9 撕裂根治、Metal mHC 融合與 `BT.709`

### 一、純 MLX 完整 `Wan2.2_VAE` vs `TurboVAED`（同顆潛空間、人臉銳度 `1.854×`）
<p align="center">
  <img src="assets/vae_ab_turbo_vs_wan22.jpg" width="960" alt="同一顆 MAGI-2 482B 潛空間之 TurboVAED 與完整純 MLX Wan2.2_VAE 解碼對照" />
</p>

### 二、根治 16:9 約 3 秒左上角橫向撕裂（`f35–f37`, `y ≈ 64`）
在 `896×512`（每潛空間幀 `1,792` token）下，原本未對齊的 `q_tile = 4096` 在 `4 × 4096 = 16,384 = 9 × 1,792 + 256` 橫切 `(t=9, h=4, w=32)`，把 32 個孤立 token 留在上一分塊尾端、搶不到自身空間塊。改為完整影格對齊（`_aligned_q_ranges`）＋強制釘選自有空間塊（`_pin_self_scores`）後，同時消除顯性 `t=9, h=4, w=32` 撕裂與隱藏的 `t=6, h=27, w=24` 接縫（`3 × 4096 = 12,288`）：

<p align="center">
  <img src="assets/closeup_tear_fix_compare.jpg" width="960" alt="f35 至 f38 左上角 1:1 裁切：修復前未對齊撕裂 vs 修復後影格對齊加自塊釘選" />
</p>

### 三、16:9 大臉特寫三方公平對照 vs MiniMax H3（`seed = 2027`, `BT.709 tv`）
<p align="center">
  <img src="assets/closeup_3way_magi2_vs_h3.jpg" width="960" alt="三人特寫三方對照（Ref、MAGI-2 482B 540p、MiniMax H3 512p、MiniMax H3 768p，0.00s / 2.88s / 4.80s）" />
</p>

| 實測指標（除註明外均統一 `896×512` 網格，5 s） | **MAGI-2 482B `540p`*** | **MiniMax H3 `512p`** | **MiniMax H3 `768p`** |
| --- | ---: | ---: | ---: |
| **總耗時／幀率** | `12m47s`（`766.5 s`）/ `12.5 fps`（`65 f`） | **`2m10s`（`130 s`）** / **`24 fps`**（`124 f`） | `5m38s`（`338 s`）/ **`24 fps`**（`124 f`） |
| **`f0` 全圖／3 臉 PSNR vs Ref** | **`32.86 / 31.08 dB`** | `28.19 / 27.03 dB` | `30.25 / 29.13 dB` |
| **色偏 `R−B`（`f0`／中段）** | **`−0.01 / +0.98`** | `+1.89 / +2.26` | `+1.24 / +2.58` |
| **動態 `t1+` 3 臉銳利度（Lap）** | **`775.7`**（`2.60×` / `1.89×`） | `298.5` | `409.7`（原生 `173.0`） |
| **`d2` 閃爍／`clip%`／音訊 RMS** | `6.994` / `0.444%` / `-44.07 dB` | **`5.449`** / **`0.278%`** / `-48.02 dB` | `5.948` / `0.336%` / `-54.61 dB` |

> *`*` Release `v0.5.0` 所附之 `MAGI-2 482B 540p` 特寫 MP4（`12m47s`）與 `1080p@25fps` 花市 MP4 係以 **StereoSurfer 內部加速分支（尚未開源）** 生成。公開版 `v0.5.0` 完整提供 `Wan2.2_VAE`、影格對齊自塊釘選 `Sparse30`、Fused Metal mHC（`--fast-mhc`）、`BT.709 colr` 與解耦 `--audio-sampler` 修復。*

---

## 前期版本（`v0.4.0`）：純 MLX MAGI-2 482B NVFP4 實機跑通 M5 Max 128 GB

完全相同的陽光花市人像英語對白提示詞（`896×512`, `5.0 s`），同機 M5 Max 128 GB、零 PyTorch：

<p align="center">
  <img src="assets/compare_482b_vs_h3_vs_preview.jpg" width="960" alt="四方全幅與 2.2 倍放大對照：H3 pi-1.5 vs MAGI-2 114B Preview 40步 vs MAGI-2 482B 6步 DMD2 vs MAGI-2 482B 8步無 LoRA UniPC2" />
</p>

| **482B 6 步 DMD2 v3 LoRA（`16.45 分`, `36.99 GiB`）** | **482B 8 步無 LoRA `unipc2_bh2_logsnr`（`19.30 分`, `36.90 GiB`）** |
| :---: | :---: |
| <img src="assets/portrait_482b_6step_dmd2.gif" width="440" alt="MAGI-2 482B 6步 DMD2 v3 GIF" /> | <img src="assets/portrait_482b_8step_unipc2.gif" width="440" alt="MAGI-2 482B 8步無 LoRA UniPC2 GIF" /> |

| 實測指標（同機 M5 Max 128 GB、`896×512` 5s 花市人像） | **MiniMax H3（`pi-H3 1.5` 4步）** | **MAGI-2 114B Preview (40步)** | **482B 6 步 DMD2 v3** | **482B 8 步 UniPC2 (無LoRA)** |
| --- | ---: | ---: | ---: | ---: |
| **總耗時（wall）** | **`62.05 s`** | `20.91 min` | **`16.45 min`** (`987.2 s`) | **`19.30 min`** (`1,158.0 s`) |
| **單步耗時** | — | `31.36 s` | `145.5–180.8 s` | **`130.7–145.7 s`** |
| **解析度／幀率／幀數** | `24 fps` (`124 f`) | `896×512 @ 12.5 fps` | `896×512 @ 12.5 fps` (`65 f`) | `896×512 @ 12.5 fps` (`65 f`) |
| **累計 SSD 讀取／速度** | — | 常駐 | `1,502 GiB` @ `13.25 GiB/s` | **`2,003 GiB`** @ `13.19 GiB/s` |
| **暴露 I/O 等待（`wait`）** | — | — | **`0.03 s`** | **`0.02 s`** |
| **峰值 MLX 記憶體** | **`~8.6 GiB`** | `70.37 GiB` | **`36.99 GiB`** | **`36.90 GiB`** |
| **音訊（取樣率／RMS／peak）** | `32 kHz` / `-17.87 dB` / `0.809` | `44.1 kHz` / `-31.0 dB` / `0.170` | `44.1 kHz` / `-21.95 dB` / `0.620` | **`44.1 kHz` / `-19.96 dB` / `0.717`** |

### 關鍵工程突破與負面實測（不報喜不報憂）
- **根治 `46 GiB` 壓縮記憶體／`5.8 GiB` swap 懸崖（`437 s/步` → `145 s/步`）**：串流 34 片不同 `6.955 GiB` MoE 權重若未限制 MLX Metal 快取上限，會使壓縮記憶體飆升至 `46 GiB`、`swap 5.8 GiB`、SSD 掉至 `5.39 GiB/s`。加上 **`mx.set_cache_limit(12 GiB)`**、改為**單份可重用 staging buffer**、Attention→MoE 邊界釋放與 **`--resident-layers 0`** 後，全程 `active` 穩定在 **`13.10–13.20 GiB`**，SSD 飆回 **`13.19–13.97 GiB/s`** 且 **`wait = 0.02–0.03 s`**。
- **MoE chunk 雙緩衝（單層提速 `+67%`）**：將 `run_moe_mlp` 延遲累積改為 `mx.async_eval` 雙緩衝後，`B=1` 跨片穩態由 `3.436 s` 降至 **`2.057 s/層`**（`[2.057, 2.334, 1.725] s`）。
- **邊緣 4 層（`0, 1, 38, 39`）強制 100% Dense**：避開 Layer 39 稀疏注意力誤差飆高問題，僅在 MoE 層 `2..37` 啟用 `--sparse 0.30`。
- **負面結果：多片共用 SSD 批次（`B=2/4`）在 M5 Max 反而變慢**：不同於受限於慢 SSD（3.5–11 GB/s）的 RTX 5090，M5 Max `13+ GiB/s` SSD 讀取 89%–99% 已被藏在 GPU 計算後面（`wait = 0.02–0.23 s/層`）。雖然 `forward_batch` 異長 `B=2` 一致性通過（`cos = 0.999985`），但實測 `B=2` 反而只有 **`0.49×`**（每支 `4.223 s` vs `2.057 s/層`，峰值升至 `47.43 GiB`），`B=4` 觸發記憶體壓力逾時。M5 Max 實戰請維持 **`--batch-size 1`**。

### 快速開始 — MAGI-2 482B（`run_magi2_482b.py`）
```bash
# 1. 下載配套權重（約 20.5 GiB：TurboVAED、Wan2.2_VAE、Qwen3.5-27B-OptiQ-4bit 與選配 DMD2 v3 LoRA）
python scripts/fetch_482b_companions.py --conns 8 --include-lora

# 2. 下載、驗 SHA-256 並轉檔全 41 片 NVFP4 為 16 KiB 對齊 .mg2l（加 --delete-raw 約佔 254 GiB）
python scripts/fetch_and_convert_482b.py --shards 1,2,3,40,41,4-39 --conns 8 --delete-raw

# 3. 6 步 DMD2 v3 LoRA（完整 Wan2.2_VAE + Metal mHC 融合 + BT.709 colr；M5 Max 128 GB 推估約 ~13.6 分）
python run_magi2_482b.py \
  --prompt-file path/to/prompt.json \
  --text-embeds outputs/portrait_text_embeds.safetensors \
  --output outputs/portrait_482b_6step_dmd2.mp4 \
  --save-latents outputs/portrait_482b_6step_dmd2_latents.safetensors \
  --sampler euler --audio-sampler euler --steps 6 --resolution 540p --aspect-ratio 16:9 --seconds 5.0 --fps 12.5 \
  --vae-decoder wan22 --fast-mhc --mhc-proj-dtype bf16 \
  --resident-layers 0 --cache-limit-gib 12.0 --sparse 0.30

# 4. 8 步無 LoRA UniPC2 視訊＋解耦 Euler 音訊（材質乾淨、消除二階音訊過衝）
python run_magi2_482b.py \
  --text-embeds outputs/portrait_text_embeds.safetensors \
  --output outputs/portrait_482b_8step_unipc2.mp4 \
  --save-latents outputs/portrait_482b_8step_unipc2_latents.safetensors \
  --no-lora --sampler unipc2 --audio-sampler euler --steps 8 --resolution 540p --aspect-ratio 16:9 --seconds 5.0 --fps 12.5 \
  --vae-decoder wan22 --fast-mhc --mhc-proj-dtype fp32 \
  --resident-layers 0 --cache-limit-gib 12.0 --sparse 0.30
```

---

## 前期里程碑（`v0.3.0`）：MAGI-2 Preview 114B 與 MiniMax H3 對打

我們一開始看 `6.78 分鐘` 蒸餾版（`scale=0.20`、16 步無 CFG）的 `540p` 整圖縮圖時曾以為非常驚豔。**但當我們放棄只看縮圖，改做「2.2×–2.5× 重點區域（連續 4 幀臉眼嘴、手部觸花動態、針織／花瓣高頻紋理）局部追蹤放大圖」，並拿完全相同的 5 秒花市人像英語對白題目在同台 M5 Max 上跑 MiniMax H3（`pi-H3 1.5 4-step DWD` on Apple Silicon Metal4）正面對打後，結果徹底改寫了我們的決策：**

| 實測指標（同台 M5 Max 128 GB、同為 `896×512` 5 秒花市人像英語對白題目） | **MiniMax H3（`pi-H3 1.5 4-step DWD`）** | **MAGI-2 MLX 40 步（`sb_balanced + accel_balanced`）** | **MAGI-2 MLX 16 步蒸餾（`G2 v1`, `scale=0.20`）** |
| --- | --- | --- | --- |
| **生成耗時** | **`62.05 s`（`1.03 分`）** | `1,254.40 s`（`20.91 分`） | `406.9 s`（`6.78 分`，較 40 步快 `3.08×`） |
| **峰值 GPU / 統一記憶體** | **`~8.6 GiB`**（INT8 Attn 快取） | `70.37 GiB`（`0` swap） | `70.37 GiB`（`0` swap，零額外 LoRA 記憶體） |
| **原生幀率 / 音訊取樣率** | **`24 fps`**（`124` 幀） / `32 kHz` 立體聲 | `12.5 fps`（`61` 幀） / `44.1 kHz` 立體聲 | `12.5 fps`（`61` 幀） / `44.1 kHz` 立體聲 |
| **2.2× 臉部與連續幀嘴型** | **勝出**：自然啞光實拍膚質、說話圓唇「oo／ah」與自然眨眼演技生動 | 單幀髮絲睫毛極銳利，但膚質偏 AI 亮面感且說話高峰連 4 幀嘴角幾乎定格 | **放大現形**：額頭中央 6 幀固定出現褐色噪點斑、唇齒邊界偏糊 |
| **2.3× 手部觸花 4 幀追蹤** | **勝出**：右手自然伸入 → 輕觸向日葵 → 流暢收回出鏡（帶 24fps 真實動態模糊） | 手指與花蕊靜態如單眼照，但摸上去後定格像雕像幾乎不動 | 同樣定格、手指偏蠟化，且粉紅牡丹融成深邊紫紅蠟塊 |
| **2.2× 高頻紋理與背景** | 黃色針織、綠松石項鍊、花束與散景自然（略帶 4 步柔焦） | **勝出（靜態微銳度王）**：針織紋、項鍊、向日葵籽與背景鬱金香全如單眼照 | 針織變糊塊、**綠松石項鍊消失**、背景花籃融成油畫色塊 |
| **實聽人聲與高頻頻譜** | **`-17.87 dB`**，開頭自然輕笑吸氣＋語氣生動有感染力（`8–16 kHz` 佔 `0.22%`） | `-31.0 dB`，咬字清晰、**高頻空氣感最高（`8–16 kHz` 佔 `0.63%`）**，語氣較平 | `-31.0 dB`，聽得懂但高頻驟降 6 倍（`8–16 kHz` 僅 **`0.10%`**，比 32kHz H3 更悶） |

### 2.2×–2.5× 重點區域追蹤放大實證（絕不要只看縮圖評測影片模型！）

| 說話高峰連續 4 幀臉眼嘴放大（`showdown_roi_lipsync_consec.jpg`） | 手部觸碰向日葵 4 幀追蹤放大（`showdown_roi_hand_bouquet.jpg`） |
| :---: | :---: |
| <img src="assets/showdown_roi_lipsync_consec.jpg" width="440" alt="2.2倍放大連續4幀臉部與嘴型三方對照：H3 pi-1.5 vs MAGI-2 40步 vs MAGI-2 16步" /> | <img src="assets/showdown_roi_hand_bouquet.jpg" width="440" alt="2.3倍放大4幀手部觸碰向日葵三方對照：H3 pi-1.5 vs MAGI-2 40步 vs MAGI-2 16步" /> |

<p align="center">
  <img src="assets/showdown_roi_textures.jpg" width="660" alt="2.2倍放大髮絲、黃色針織、綠松石項鍊、花束與背景鬱金香三方對照" />
</p>

### 誠實的工程決策總結
- **為什麼我們只做到這裡**：MAGI-2 Preview 本質上是 **114B MoE（NVFP4 仍重 `66.9 GiB`）**，統一記憶體頻寬決定了它在 Mac 本機的物理速度上限。即使再投入算力修好 `G2 v2` 壓到 8–12 步（估 `3.5–5 分鐘`、`70 GiB`、`12.5 fps`），在日常影音產製上仍打不過輕量 4 步原生 Metal 引擎（如 MiniMax H3 僅 `1 分鐘`、`8.6 GiB`、`24 fps`）；而 MAGI-2 唯一勝出的「40 步靜態微銳度」一壓縮步數就會大幅折損。同樣地，`6.72B` `1080p` Refiner 綁死在 Wan2.2 48 通道潛空間（跑 5 秒需約 40 分鐘），無法外溢給非 Wan2.2 引擎使用，因此我們選擇到此收官。
- **這個倉庫依然留下的真實價值**：一套零 PyTorch、全 Apache-2.0、完整實測驗證過的 Apple Silicon MLX 百億級 NVFP4 MoE 視聽模型工程實作範本（含 `18.7×` NAX 修正、Selected-KV／Self-Block 3D 稀疏注意力、時間分塊 `Conv2d` VAE、零額外記憶體原地 LoRA 合併、真 1-NFE 無 CFG 推理，以及完整的雲端蒸餾除錯紀錄）。

---

## 雲端蒸餾覆盤（A100-80GB `G1/G2` 350 步 → 本機 `G3` 16 組根因隔離）

我們於 Colab `A100-SXM4-80GB` 完成 `350/400` 步單前向融合 `rCM + DMD2` 蒸餾（實作 Ampere SM 80 `uint8` E4M3FN 位元解碼 Triton 補丁達 `0 diff`、單步 `151.21 s`、峰值 `37.99 GiB`、`step 150` `val_loss=0.5072` / `step 350` `0.5152`），拉回 M5 Max 實跑 **16 組隔離實驗**（`272p 5s`、`272p 2s`、`540p 5s`）：

<p align="center">
  <img src="assets/g3_distill_isolation_f24.jpg" width="840" alt="272p 雪狐 G3 蒸餾五組根因隔離對照圖" />
</p>

1. **排除 MLX 載入與 `native` 綁定問題**：838 組 native 權重與底模 `cos = 0.9999–1.0000`；純 `NativeOnly`（`alpha_scale=0.0, native_blend=1.0`，圖二）畫面完全自然乾淨（`clip = 3.31%`）。
2. **鎖定 `scale=1.0` 過飽和元兇**：即使縮回與訓練完全等長的 `2.0s`（圖四，`clip = 17.09%`, `lat_a = +74.8%`），`scale=1.0` `UniPC-2` 反而更嚴重過曝。根因在 [`magi2_distill/objectives.py`](magi2_distill/objectives.py) 的 DMD2 梯度 `grad = (x0_fake - x0_real) / mean(|x0_gen - x0_real|)`：當學生逼近 CFG=5/7 老師時分母塌縮導致過度推升對比，加上未 rescale 的 `audio_cfg = 7.0`（`audio_cfg_rescale = 0.0`）與用 0 token 空張量 `empty_ctx` 取代 `DEFAULT_NEGATIVE_PROMPT`。
3. **一致性採樣（`CM-ReNoise`）與音訊解耦發現**：改用 8 步 `CM-ReNoise`（`35.8 s`, `11.8×`）能立刻解除視訊過飽和，但隨機重加噪會摧毀 AudioVAE 相位連貫性（變 `-97.5%` 靜音）；改採 **視訊 `CM-ReNoise 8s` ＋ 音訊確定性 `Euler 8s` 解耦**（圖五，`2.0s` 僅 `16.8 s`）即可同時保住自然毛髮並將音訊救回 `-28.5%`。
4. **`v0.3.0` 同步修好的兩項本機 MLX 引擎升級**：`magi2_mlx/solver.py`＋`run_magi2_local_mvp.py` 補齊真 1-NFE 無 CFG 路徑（`--video-cfg 1.0 --audio-cfg 1.0`）；`magi2_accel_ext/lora_mlx.py` 補齊 `retain_base_snapshot=False` 逐層原地合併（消除掛載 40 層 LoRA 時原本 `+13 GiB` 的舊權重快照記憶體尖峰，位元誤差 `0.0`）。

---

## 剩下的洞——歡迎有興趣的社群朋友接手攻克！

我們停在 `v0.3.0` 這個完整里程碑，以下 5 個明確的待解缺口與對應檔案位置直接留給想繼續挑戰的開發者：

1. **修正 `G2 v2` 少步蒸餾（`magi2_distill/objectives.py`、`train_distill.py`）**：將 `hybrid_student_loss` / `dmd2_generator_loss` 裡會塌縮的 `norm_v`／`norm_a` 分母改為安全限幅或固定尺標（或先跑純 Guided Velocity + rCM）、把 `empty_ctx` 換成真正的 `DEFAULT_NEGATIVE_PROMPT`、加上 `audio_cfg_rescale >= 0.5`、混訓 2–5 秒片段，並用 **實跑 8–16 步解碼＋局部放大圖＋實測 WAV RMS** 當驗收閘門（切勿只看單步 `sigma=0.5` loss）。
2. **加入視訊／音訊解耦一致性採樣器（`run_magi2_local_mvp.py`）**：實作視訊走隨機 `CM-ReNoise`、音訊走確定性 `Euler`/`UniPC` 的解耦選項，讓 8 步（`272p ~35 s`／`540p ~3.3 分`）不再把 AudioVAE 變成靜音。
3. **打通 64 GB Mac 的 40 層 DiT 串流（`magi2_mlx/stfile.py` → `model.py`）**：`StreamedLayerSource` 與 `MixedLayerSource`（16 KiB `F_NOCACHE`）已經在 62 層文字編碼器驗證完畢，但尚未接進 40 層 DiT 主迴圈。
4. **`1080p@25fps` Refiner 乾淨潛空間直通與加速（`magi2_refiner_mlx/pipeline.py`）**：將 `--input-latent` 與 25 fps FP32 解碼封裝直接接進 `pipeline.py`（避開 MP4 重編碼噪點），並嘗試對 30 層 Window-Local GQA Refiner 做量化或核心融合以壓低目前約 `40 分鐘` 的 5 步耗時。
5. **M1–M4 Max／Ultra 實測與自訂 Metal 稀疏注意力核心**：補測非 NAX 世代 Apple Silicon 效能，或將 Selected-KV 區塊稀疏注意力融合為原生 Metal Kernel。

---

## 主打成果展示 #1：全本地 `540p 5.0s` 花市人像＋即時 `OptiQ-4bit` 編碼＋英語開口對話（M5 Max 128 GB）

全程**全本地、零 PyTorch 推論依賴**實機產出（`540p`、`896×512`、5.0 秒 / 61 幀 @ 12.5 fps ＋ **44.1 kHz 立體聲英語語音**，由 `Qwen3.5-27B-OptiQ-4bit` 現場編碼 3,914 字元結構化 JSON 提示詞，40 步 `sb_balanced + accel_balanced`、`51` NFE）：

<p align="center">
  <img src="assets/portrait_540p_5s.gif" alt="MAGI-2 Preview 540p 5s 陽光花果市集人像與英語對話 M5 Max MLX 實機輸出" width="512" />
</p>

| 第 20 幀（`portrait_540p_f020.png`） | 第 40 幀（`portrait_540p_f040.png`） |
| :---: | :---: |
| <img src="assets/portrait_540p_f020.png" width="420" alt="540p 人像第 20 幀" /> | <img src="assets/portrait_540p_f040.png" width="420" alt="540p 人像第 40 幀" /> |

**實機遙測數據（`M5 Max 128 GB`、`MLX 0.32.5`、2026-12-04）：**
- **即時文字編碼＋540p Denoise（40 步 / 51 NFE）**：**`1,254.40 s`（`20.91 分鐘`，`31.36 s/step`，`nfe_speedup = 1.569×`）** — 含 `14` 步 Taylor 跳步 ＋ `1` 次 CFG-Cache ＋ `12` 次 `AudioRMSDriftGuard` 刷新。
- **記憶體與系統壓力**：MLX 峰值 **`70.369 GiB`**、**`vm_pressure_max = 1`**、**`0.0 MB` swap**；解碼 **`6.21 s`**（`TurboVAED`）＋ **`2.52 s`**（`AudioVAE`，峰值 `5.696 GiB`）。
- **視聽品質檢查**：五官對稱自然（眼神光、眉鼻與笑齒）、右手五指輕觸向日葵花瓣手部解剖精準、花市色彩層次豐富，英語語音與環境音飽滿不破音（`audio_raw_rms = -29.92 dB`、`audio_peak = 0.1699`）。*(同時證實先前 `540p` 雪狐前肢缺失為雪球噴濺劇情遮擋，非 `540p` 稀疏異常。)*

---

## 主打成果展示 #2：`272p 5.0s` 零訓練 2.99× 加速對比（12.5 分鐘 → 4.20 分鐘）

全本機純 MLX 端到端生成（`272p`、`448×256`、5.0 秒 / 61 幀 @ 12.5 fps ＋ 44.1 kHz 立體聲音訊，40 步 `FlowUniPC` CFG `video=5.0 / audio=7.0`、`cfg_rescale=0.35`、`shift=7.0`），啟用 **Kernel-Turbo ＋ Self-Block 3D Sparse ＋ TaylorSeer（`order=2`）＋ CFG-Cache ＋ `AudioRMSDriftGuard`**：

<p align="center">
  <img src="assets/fox_272p_5s_accel_4min.gif" alt="MAGI-2 Preview 272p 5s 零訓練加速版（4.20 分鐘）M5 Max MLX 實機輸出" width="448" />
</p>

**並排畫質對比（`dense_off` 422.49 秒 vs. `sb_balanced_accel_balanced` 252.00 秒）：**

| 中段影格（`fmid`） | 末段影格（`flast`） |
| :---: | :---: |
| <img src="assets/compare_272p_5s_fmid.png" width="420" alt="272p 5s Dense 與零訓練加速版中段影格對比" /> | <img src="assets/compare_272p_5s_flast.png" width="420" alt="272p 5s Dense 與零訓練加速版末段影格對比" /> |

**實機遙測數據（`M5 Max 128 GB`、`MLX 0.32.5`、2026-12-04）：**
- **`sb_balanced_accel_balanced`（40 步 / 50 NFE — 跳過 14 步 Taylor ＋ 2 次 CFG-Cache ＋ 10 次音訊守衛強制刷新）：**
  - **Denoise 耗時**：**`252.00 s`（`4.20 分鐘`，`6.300 s/step`）** — 較 Kernel-Turbo `dense_off`（`422.49 s`）再快 **`1.677×`**，較初版 Dense MVP（`753.07 s`）總加速 **`2.99×`**。
  - **記憶體與系統壓力**：MLX 峰值 **`69.025 GiB`**、全程 **`vm_pressure = 1`**、**`swap_delta = -132.94 MB`**。
  - **視聽品質檢查**：紅狐毛髮、雪地與松樹細節銳利無鬼影（pixel PSNR `16.03 dB` 為不同取樣路徑造成狐狸站姿與樹位微調，非模糊；Latent PSNR **`26.08 dB`**、`cos = 0.8825`）；音訊為乾淨未破音之雪地環境音（raw RMS **`-47.65 dB`** vs. 基準 `-55.50 dB`、峰值 `0.01745`、波形餘弦相似度 `cos = 0.8883`）；解碼僅 **`1.645 s`**（視訊）＋ **`0.109 s`**（音訊），解碼峰值 **`1.716 GiB`**。

<details>
<summary>初版 Dense MVP 基準參照（晨間基準：753.07 s / 80 NFE）</summary>

<p align="center">
  <img src="assets/fox_272p_5s_clean40.gif" alt="MAGI-2 Preview 272p 5s 初版 Dense 基準" width="448" />
</p>

| 第 20 幀 | 第 40 幀 | 第 60 幀 |
| :---: | :---: | :---: |
| <img src="assets/clean40_f020.png" width="260" alt="Frame 20" /> | <img src="assets/clean40_f040.png" width="260" alt="Frame 40" /> | <img src="assets/clean40_f060.png" width="260" alt="Frame 60" /> |

- **載入**：`30.56 s` ｜ **Denoise（40 步 / 80 NFE）**：`753.07 s`（`18.83 s/step`），峰值 **`69.993 GiB`**、`vm_pressure_max = 1`、`0.0 MB` swap ｜ **解碼**：`2.34 s` + `2.62 s`（`1.658 GiB` 峰值）。

</details>

---

## 核心特色（Wave 1 → Wave 3）

- **位元無損 NVFP4 -> MLX M5 NAX MoE（`magi2_mlx/nvfp4.py`，同機 M5 算子路徑修正 `18.7×`）**：將 `colinb83/MAGI-2-preview-NVFP4` 位元等價轉為 MLX 原生 `mx.gather_qmm(..., mode="nvfp4")`（反量化誤差 `0.0`），預先 gather token 活化並傳入 `lhs_indices=None, sorted_indices=True` 命中 `affine_gather_qmm_rhs_nax` ＋ `@mx.compile` SwiGLU-7（較 M5 Max 同機未編譯且誤傳 `lhs_indices` 之慢路徑快 `18.7×`，非跨晶片 M5 與 M1–M4 之倍率），並將高離群邊界層（`0, 1, 38, 39`）保留為 `bfloat16`/`float32`。
- **Kernel-Turbo（`magi2_mlx/model.py`、`mhc.py`、`solver.py`）**：改用 `ema` router bias、固定 `12 GiB` cache 上限與 Metal wired residency 限制、順序化 cond/uncond 並移除冗餘同步，將 `272p 5s` 80-NFE Dense Denoise 從 `753.07 s` 壓低至 **`422.49 s`**（`10.562 s/step`，**`1.78×`**）。
- **Self-Block 3D 區塊稀疏注意力（`magi2_accel_ext/self_block_sparse.py`、`magi2_mlx/attention.py`）**：音訊與文字 token 維持全稠密，強制保留查詢自區塊（self-block）與局部 3D 鄰域（徹底解決短片垂直鬼影），並保護 `0, 1, 38, 39` 邊界層；單層注意力達 **`2.71×–8.85×`**，完整 540p 10 秒 40 層單步達 **`1.445×`**（`169.75 -> 117.44 s/step`，`pred_v cos = 0.9990`）。
- **零訓練雙模態加速（`TaylorSeer` ＋ `CFG-Cache` ＋ `AudioRMSDriftGuard`）**：在 40 步擴散上把 `272p 5s` NFE 從 80 降至 **50 NFE**（**`252.00 s` / `4.20 分鐘`**），同時守住音訊能量不塌陷。
- **全離線純 MLX 文字與圖像條件編碼（`stfile.py`、`text_encoder.py`、`i2v.py`、`wan22_encoder.py`、`omlx_enhancer.py`）**：
  - **62 層串流 `Qwen3.5-27B-OptiQ-4bit`**：透過 16 KiB 對齊 `F_NOCACHE` safetensors 串流（零 `mlx_lm`/`torch` 依賴），並自動偵測 `mlx-community` 預加 `+1.0` RMSNorm 權重（`source_norms_pre_added=True`），與上游 PyTorch BF16 黃金標準對齊達 **`cos = 0.9903 / 0.9830`**，完整編碼僅 **`1.969 s`**、峰值僅 **`0.772 GiB`**。
  - **純 MLX `Wan2.2` I2V Encoder**：`86/196` 權重鍵 `strict=True`、`FP32 rel_l2 = 2.60e-5`，首幀 `256×448` 編碼僅 **`0.251 s`**。
  - **提示詞擴寫用戶端（`omlx_enhancer.py`）**：純標準庫 OpenAI 相容介面，內附原廠 T2V／I2V 提示詞範本（`magi2_mlx/prompts/{t2v,i2v}.md`）。
- **純 MLX `TurboVAED` ＋ `AudioVAE`（`magi2_vae_mlx/`）**：時間分塊 `mx.conv2d` 拆解讓 `TurboVAED` 解碼峰值狂降 **`6.6×`**（`10.80 -> 1.64 GiB`，與 `nn.Conv3d` 誤差 `0.0`）；搭配 Oobleck `AudioVAE` 與純 MLX `441/512` 傅立葉重採樣（與 SciPy 差 `5.36e-7`）。
- **純 MLX `1080p@25fps` Refiner（`magi2_refiner_mlx/`）**：30 層 Window-Local GQA `6.72B` 模型（`280/280` tensors `strict=True`），透過 chunk/layer 邊界 `mx.eval()` 將 `1920×1088@25fps` 5 步精修峰值鎖定在 **`46.492 GiB`**（`0` swap）。
- **LoRA 靜態融合／原地低記憶體合併（`magi2_accel_ext/lora_mlx.py`）與雲端蒸餾套件（`magi2_distill/`）**：支援零額外延遲合併、`0.0` 誤差快照還原，以及 **`retain_base_snapshot=False` 逐層原地合併**（消除 40 層全模型掛載 LoRA 時 `+13 GiB` 舊權重快照尖峰）與真 **1-NFE 無 CFG 推理**（`--video-cfg 1.0 --audio-cfg 1.0`、`--lora-native-blend`、`--text-embeds`），並附單前向融合 `rCM` ＋ 雙 LoRA `DMD2` 蒸餾程式與 Colab 筆記本（`MAGI2_H100_Distillation_G1_G2.ipynb`）。

---

## 實測效能總覽（Apple M5 Max 128 GB，MLX 0.32.5）

> 以下**實測**數值均直接取自 M5 Max 128 GB 實驗 JSON 收據；**預估**或**調優中**項目均明確標註。完整數據表與 8 個工程踩坑詳見 [`docs/BENCHMARKS.zh-TW.md`](docs/BENCHMARKS.zh-TW.md)（[English](docs/BENCHMARKS.md)）。

| 測試項目 | 狀態 | 實測結果 | 峰值 MLX 記憶體 |
| --- | --- | ---: | ---: |
| 單層 MoE（M5 Max, `S=58,112`, `gs=64`：NAX 修正 vs. 誤傳 `lhs_indices`） | **實測** | `312.04 ms` vs. `5,841.51 ms`（**18.7×**） | `5.40 GiB` (`nvfp4`) |
| 540p 10s（`S=58,112`）40 層單次前向 | **實測** | **`83.92 s`**（雙 pass `167.83 s` vs. A100 `429.85 s`，**2.56×**） | `70.17 GiB` |
| 540p 10s Kernel-Turbo：Dense vs. Self-Block Balanced | **實測** | `169.75 s/step` -> **`117.44 s/step`**（**1.445×**，`cos=0.9990`） | `71.99 GiB` |
| 272p 5s 40 步 MVP Dense -> Kernel-Turbo `dense_off` | **實測** | `753.07 s` -> **`422.49 s`**（**1.78×**，`10.562 s/step`） | `69.02 GiB` |
| 272p 5s 40 步 `sb_balanced_accel_balanced`（50 NFE） | **實測** | **`252.00 s`（`4.20 分鐘`）**（較 `dense_off` **1.677×**、較 MVP **2.99×**） | `69.03 GiB` |
| 540p 5s 40 步雪狐（`sb_balanced_accel_balanced`, 47 NFE） | **實測** | **`1,156.94 s`（`19.28 分鐘`）** + `6.20 s` 解碼 *(首支 540p 測試：單一雪球遮擋與 `1.0` 瞬態；乾淨 540p 品質已由下方人像實證)* | `70.33 GiB` |
| 540p 5s 40 步花市人像＋英語對話（即時 `OptiQ-4bit`, 51 NFE） | **實測** | **`1,254.40 s`（`20.91 分鐘`）** + `8.73 s` 解碼 *(語音 `-29.92 dB` 零破音)* | `70.37 GiB` |
| 540p 5s 16 步無 CFG 蒸餾花市人像（`G2 v1`, `scale=0.20`, 16 NFE） | **實測** | **`406.9 s`（`6.78 分鐘`，較 40 步快 `3.08×`）** + `9.20 s` 解碼 *(2.2× 放大檢出額頭斑點與材質糊化)* | `70.37 GiB` |
| 272p 5s 16／12 步無 CFG ／ 8 步 `CM-ReNoise`（真 1-NFE） | **實測** | **`72.0 s`（16 步）／ `64.3 s`（12 步）／ `35.8 s`（CM 8 步，`11.8×`）** *(詳見 G3 覆盤)* | `69.01 GiB` |
| 同題實測對照：MiniMax H3（`pi-H3 1.5 4-step DWD`, 同台 M5 Max, 540p 5.17s） | **實測** | **`62.05 s`（`1.03 分鐘`）** @ **`24 fps`** *(2.2× 放大下於嘴型、手部動態、自然膚質全勝)* | **`~8.6 GiB`** |
| `Qwen3.5-27B-OptiQ-4bit` 62 層串流編碼（`[11, 5120]`） | **實測** | **`1.969 s`**（對齊上游 BF16 **`cos = 0.9903 / 0.9830`**） | **`0.772 GiB`** |
| `Wan2.2` I2V Encoder（`256×448` -> `[1,48,1,16,28]`） | **實測** | **`0.251 s`**（`FP32 rel_l2 = 2.60e-5`） | `2.672 GiB` |
| `1080p@25fps` Refiner（`6.72B`, `1920×1088`, 5 步） | **實測** *(MP4 輸入測試)* | **`2,427.48 s`**（Stage 2 `2,242.93 s`，`0` swap） | **`46.492 GiB`** |
| `TurboVAED` ＋ `AudioVAE`（`441/512` 重採樣） | **實測** | `419.26 ms`（`TurboVAED`） / `160.41 ms`（`AudioVAE`） | `1.64 GiB` / `2.78 GiB` |

---

## 硬體與軟體需求

- **Mac 機型**：所有基準數據皆實測於 **Apple M5 Max（128 GB 統一記憶體、具備硬體 NAX）**；全常駐 40 層 DiT 推論建議使用 **128 GB 以上統一記憶體**（MLX 峰值約 `69–72 GiB` 加上 macOS 緩衝空間）。**M1–M4 Max／Ultra 機型不具備硬體 NAX**，會退回一般 Metal GPU shader 路徑且尚未實測（吞吐將顯著低於 M5 Max）。
- **作業系統與 Python**：macOS、Python `>= 3.11`（實測 `3.14.10`）、`mlx >= 0.32.5`。
- **系統工具**：`ffmpeg`（例如 `brew install ffmpeg`）供最終 MP4 影音封裝。
- **磁碟空間**：核心 272p/540p MVP 權重約 `79 GB`（`71.8 GB` NVFP4 DiT ＋ `~6.8 GB` TurboVAE & AudioVAE）；若額外下載離線 `Qwen3.5-27B-OptiQ-4bit`（轉換後 `16.7 GB`）、`Wan2.2_VAE.pth`（`2.82 GB`）與 `1080p Refiner`（`13.48 GB`）需再預留約 `33 GB`。

---

## 快速開始（Quickstart）

### 1. 安裝套件
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# 選用：以 editable 模式安裝套件
pip install -e . --no-deps
```

### 2. 下載與一次性權重轉換
```bash
# 2a. 核心 272p/540p Preview NVFP4 DiT + TurboVAED + AudioVAE（約 79 GB）
python download_mvp_weights.py --part vae
python download_mvp_weights.py --part dit
# 或一次下載 VAE + DiT：
#   python download_mvp_weights.py --part all
# 或僅下載 AudioVAE（Stability AI Community License）：
#   python download_mvp_weights.py --part audio-vae

# 2b. 一次性將 TurboVAED .ckpt 轉為 .safetensors（可在有 torch 的環境跑，推論期免 PyTorch）
python convert_vae_ckpts.py

# 2c. 選用：下載並轉檔離線 Text Encoder（OptiQ-4bit 16 KiB 對齊）、Wan2.2 I2V VAE 與 1080p Refiner
python scripts/download_and_verify_offline_weights.py
```

### 3. 本地生成與解碼（T2VA / 零訓練加速 / I2V）
```bash
# 離線文字編碼（--prompt 或 --prompt-file）＋ 零訓練加速 540p 5 秒
python run_magi2_local_mvp.py generate \
  --resolution 540p --seconds 5 --steps 40 \
  --preset balanced --sparse-mode self_block --sparse-warmup-steps 6 \
  --taylor-mode o2_step_d05 --enable-cfg-cache \
  --cfg-rescale 0.35 --audio-cfg-rescale 0.0 \
  --text-encoder-dir weights/ckpt_mlx/text_encoder_optiq4 \
  --prompt "A cinematic red fox walking across fresh blue snow at twilight" \
  --save-text-embeds outputs/text_embeds.safetensors \
  --out-latents outputs/magi2_540p_5s_latents.safetensors

# 提示：長篇結構化 JSON 提示詞可改用 --prompt-file path/to/prompt.json；改 --resolution 272p 約 4.2 分鐘完成。
# 註：--taylor-mode o2_step_d05 --enable-cfg-cache 屬近似快速採樣路徑；若需嚴格 Seed 復現或像素對齊編輯，請拿掉這兩個旗標（或改用無損 1.78× Kernel-Turbo 之 --preset dense）。
# 選用 I2V 首幀條件（加在 generate 後面）：
#   --i2v-image path/to/first_frame.png --wan22-vae-weights weights/ckpt/vae/Wan2.2_VAE.pth --i2v-normalize
# 選用 LoRA 適配器＋真 1-NFE 無 CFG 推理（加在 generate 後面）：
#   --lora-adapter path/to/adapter.safetensors --lora-scale 0.20 --lora-native-blend 0.20 --video-cfg 1.0 --audio-cfg 1.0
# 選用已預先編碼的文字向量（跳過載入 Qwen3.5）：
#   --text-embeds outputs/text_embeds.safetensors

# 在獨立乾淨 OS 程序中解碼並封裝 MP4（自動釋放 DiT 記憶體）
python run_magi2_local_mvp.py decode \
  --latents outputs/magi2_540p_5s_latents.safetensors \
  --out-mp4 outputs/magi2_540p_5s.mp4
```

> **提示：** 若未傳入 `--text-encoder-dir` 與 `--prompt`，`generate` 會改讀 `golden_ref/text_embeds.safetensors` 預先編碼之張量。可透過環境變數 `MAGI2_MLX_HOME` 與 `MAGI2_GOLDEN_DIR` 覆寫目錄路徑。

### 4. 執行 1080p Refiner（乾淨潛空間直通或實驗性 MP4 管線）
```bash
# 方案 A（推薦用於乾淨預覽潛空間）：直接對已保存的 540p/272p latent 進行三線性上採樣與 1080p 精修
# （magi2_refiner_mlx.pipeline 單指令 --input-latent ＋ 25fps FP32 解碼封裝留待社群接手補齊。）
python run_magi2_local_mvp.py refine \
  --weights weights/ckpt/refiner \
  --input-video outputs/magi2_540p_5s_latents.safetensors \
  --text-embeds outputs/text_embeds.safetensors \
  --output outputs/magi2_1080p_refined_latents.safetensors

# 方案 B（實驗性 V2V MP4 管線，預設 --vae-dtype float32；1920×1088 5 步 BF16 約耗時 40 分鐘）：
# 警告：請勿直接餵入經 H.264 壓縮之 272p @ 12.5 fps MP4，幀複製與重編碼會造成低光噪點與閃爍。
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

### 5. 執行獨立單元與合成測試（峰值 < 2 GiB，免下載大模型權重）
```bash
python verify_nvfp4_convert.py --synthetic
python magi2_mlx/test_accel_combo.py
python magi2_mlx/test_io_and_text.py
python magi2_refiner_mlx/test_refiner_pipeline.py
python attn_lab/bench_sparse_attn.py
```

---

## 倉庫目錄結構

```text
magi2-mlx/
├── magi2_mlx/               # 核心 40 層 DiT、NVFP4 MoE、mHC、Selected-KV SDPA、F_NOCACHE stfile、Qwen3.5 串流 TE、I2V、FlowUniPC+TaylorSeer、oMLX 擴寫與 prompts/
├── magi2_vae_mlx/           # 純 MLX TurboVAED、Wan2.2 I2V Encoder、Stable Audio Oobleck AudioVAE、441/512 重採樣與剪輯拼接
├── magi2_accel_ext/         # Self-Block 3D 稀疏注意力選擇器與 LoRA 靜態融合／熱抽換擴充
├── magi2_refiner_mlx/       # 30 層 1080p@25fps Refiner（Window-Local GQA、三線性上採樣與三階段管線）
├── magi2_distill/           # 單卡 H100 80GB rCM + DMD2 少步蒸餾訓練套件與 Colab 筆記本
├── attn_lab/                # Attention Lab：稀疏 vs. 稠密 vs. 4D bool mask 實測套件
├── accel_lab/               # 各層校準之 3D block-sparse 排程檔（quality / balanced / fast）
├── scripts/                 # 離線權重下載、校驗與 OptiQ-4bit 16 KiB 分片轉換腳本
├── assets/                  # 實測 540p 人像與 272p 示範 GIF、2.2× 局部放大三方對打與 G3 隔離診斷圖
├── docs/                    # 完整雙語基準數據、G1–G3 蒸餾覆盤、H3 對打與 11 個工程技術轉折報告
├── run_magi2_local_mvp.py   # 子程序記憶體隔離的本機生成／解碼／精修 CLI
├── benchmark_zero_train_accel.py  # Wave 3 端到端零訓練加速 A/B 基準腳本
├── benchmark_sparse_ladder.py     # 多檔位區塊稀疏對照基準腳本
├── verify_self_block_5f.py        # 5 幀短片與 10 秒 Self-Block 稀疏驗證腳本
├── download_mvp_weights.py  # Preview NVFP4 + VAE Hugging Face 下載器
├── convert_vae_ckpts.py     # 一次性 PyTorch .ckpt -> .safetensors VAE 轉檔工具
├── verify_nvfp4_convert.py  # 獨立位元等價 NVFP4 <-> MLX 轉換驗證
├── LICENSE                  # Apache License 2.0
└── THIRD_PARTY_NOTICES.md   # 上游模型、Stability AI Audio VAE 與 Shuttrr MIT 授權宣告
```

---

## 目前限制與封存交接狀態（`v0.3.0` 研究完結）

- **主動開發止步於 `v0.3.0`**：基於上方與 [MiniMax H3 同題 2.2× 局部放大對打](#專案狀態我們只做到這裡的真實理由與-minimax-h3-同題對打) 的實測證據，我們決定不再繼續投入點數與時間做 `G2 v2` 重訓或 `1080p Refiner` 加速；歡迎任何有興趣的開發者依 [剩下的洞](#剩下的洞歡迎有興趣的社群朋友接手攻克) 接手推進。
- **零訓練加速的軌跡取捨**：`sb_balanced + TaylorSeer + CFG-Cache` 已於 540p 人像對話與 272p 雪狐驗證畫質與音訊穩定，但屬近似快速採樣路徑，精確像素軌跡會與 Dense 版略有偏移（例如 272p 像素級 PSNR `16.03 dB`、Latent PSNR `26.08 dB` / `cos = 0.8825`）。若需嚴格 Seed 復現或像素對齊局部重繪，請關閉 `--taylor-mode` 與 `--enable-cfg-cache`（或改用 `--preset dense`）。
- **雲端少步蒸餾（`G2 v1` 覆盤）**：已在 A100-80GB 跑完 `350/400` 步融合 `rCM + DMD2`（`151.21 s/step`、`37.99 GiB`），並透過本機 16 組隔離實驗證實 MLX 載入無誤且抓出 `scale=1.0` 過飽和元兇（`objectives.py` DMD2 分母塌縮、無 rescale `audio_cfg=7.0`、0-token `empty_ctx`）。因 `G2 v1` 未通過局部放大 G3 品質門檻，**不另開 Hugging Face 成品倉庫**；僅將第 `350` 步原始除錯權重（[`debug_only_g2v1_step350_oversat_not_for_prod.safetensors`](https://github.com/stereosurfer/magi2-mlx/releases/tag/v0.3.0)，`403 MB`）附掛於 GitHub Release `v0.3.0`，專供社群不重燒 A100 即可本地重現 G3 隔離實驗或測試視訊／音訊解耦採樣器。
- **1080p Refiner 介面與速度瓶頸**：乾淨潛空間精修已可透過 `run_magi2_local_mvp.py refine --input-video <latents.safetensors>` 執行；`magi2_refiner_mlx/pipeline.py` 目前僅接受 `--input-mp4`（切勿餵入經 H.264 壓縮之 `272p @ 12.5 fps` MP4），且 5 步 BF16 耗時約 `40 分鐘`（`2,427 s`），又鎖死於 Wan2.2 48 通道潛空間，故我們未再繼續優化。
- **跨世代晶片與 64 GB 記憶體邊界**：40 層 DiT 全常駐鎖定 **128 GB 以上 M5 Max**（峰值約 `69–72 GiB`）；M1–M4 Max／Ultra 不具硬體 NAX 且尚未實測。`magi2_mlx/stfile.py` 16 KiB `F_NOCACHE` 串流元件目前僅接通 `text_encoder.py`，尚未接進 40 層 DiT 主迴圈。

---

## 致謝與授權

- **程式碼授權**：採用 [Apache-2.0](LICENSE) 授權。
- **上游模型與低顯存訓練底座**：感謝 [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview)（Apache-2.0）、[`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) ／ [`Colnb83/MAGI-2-preview-lowmem`](https://github.com/Colnb83/MAGI-2-preview-lowmem)（Apache-2.0）、[`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B) ／ [`mlx-community/Qwen3.5-27B-OptiQ-4bit`](https://huggingface.co/mlx-community/Qwen3.5-27B-OptiQ-4bit)（Apache-2.0）、[`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) ／ `TurboVAED`（Apache-2.0），以及 [`stabilityai/stable-audio-open-1.0`](https://huggingface.co/stabilityai/stable-audio-open-1.0)（**Stability AI Community License**）。
- **Shuttrr（MIT 授權）**：本專案中的 16 KiB `F_NOCACHE` safetensors 串流 I/O（`stfile.py`）、獨立 62 層 Qwen3.5 串流編碼器架構（`text_encoder.py`）及 `ema` router-bias／Kernel-Turbo 設計靈感與交叉核對，特別致謝 Sarthak Rawool 開發之 [`sarthakrawool/shuttrr`](https://github.com/sarthakrawool/shuttrr)（MIT License）。
- 商用前請務必詳閱 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)（內含完整 Shuttrr MIT 授權全文與 Stability AI Audio VAE 商用營收門檻說明）。
