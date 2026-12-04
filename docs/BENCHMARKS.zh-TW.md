**語言切換：** [English](BENCHMARKS.md) | [繁體中文](BENCHMARKS.zh-TW.md) | [返回首頁](../README.zh-TW.md)

# MAGI-2 MLX 實測基準與工程發現（Wave 1 → Wave 3）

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
| **`1080p@25fps` Refiner（`6.72B` 30 層 Window-Local GQA）** | `weights/ckpt/refiner`（`13.48 GB`、3 shards、`280/280` tensors `strict=True`） | 單元對齊 `9/9 PASS`（`minidit bf16 rel_l2 = 0.0077`, `trilinear = 5.6e-8`）；`1920×1088@25fps` 5 步 MP4 管線 **`2,427.476 s`**（Stage 1 `57.865 s` / Stage 2 `2,242.931 s` / Stage 3 `126.599 s`），峰值鎖定在 **`46.492 GiB`**（`0` swap）。*(註：首測直接拿壓縮過的 272p MP4 以 `bf16` 重編碼造成低光閃爍，待改接 clean `540p` latent 直通。)* |

---

## 五、八個關鍵工程踩坑與技術轉折

1. **從 NO-GO 到 18.7× 暴衝的「參數傳法陷阱」（同機算子修正）**：v1 測試傳入 `lhs_indices=tok_ids` 時，MLX 悄悄略過 M5 NAX 融合核心 `affine_gather_qmm_rhs_nax` 退回慢路徑。改為先 gather 活化、傳 `lhs_indices=None, sorted_indices=True` 並搭配 `@mx.compile swiglu7` 後，M5 Max 同機單層 MoE 從 `5,841.51 ms` 掉到 **`312.04 ms`**（屬於同機算子路徑修正，非跨世代晶片 M5 vs. M1–M4 對比），540p 10 秒 40 層全常駐跑出 **`83.92 s`**（反超 A100-40GB SSD 串流 `2.56×`）。
2. **MLX SDPA 傳入 4D bool mask 不跳 tile 反而變慢**：實測傳入 `[1, 1, S, S]` 或 `[1, 24, S, S]` 稀疏遮罩非但不加速，反而**慢 `1.16×–1.30×`** 且暴增記憶體（`5.442 GiB` 起跳）。改為保留音訊／文字全稠密、只 Gather Top-K 3D 影像區塊的純 MLX **Selected-KV Sparse**，單層實測加速 **`2.71×–8.85×`**。
3. **時間分塊 `Conv2d` 化解 MLX `Conv3d` 的 10.8 GiB 記憶體炸彈**：MLX `nn.Conv3d` 會在 `[1, 48, 3, 16, 28]` 展開巨大 `im2col` 暫存（`10.804 GiB`）。將因果 3D 卷積拆成時間滑動分塊 `mx.conv2d` 相加後，峰值驟降 **`6.6×`** 至 **`1.6428 GiB`** 且誤差為 **`0.0`**。
4. **5 幀短片抓出 Self-Block 垂直鬼影 Bug**：在只有 28 個 3D 區塊的極短片上，原本 `q_blocks_per_tile=7` 把 `k_sel=7` 配額吃光、切斷跨列注意力造成垂直鬼影；加上 `q_blocks_per_tile <= max(1, k_sel // 4)`、`min_sparse_blocks=64`（短片自動退回全稠密）與強制保護 `0/1/38/39` 邊界層後徹底根除。
5. **`1080p Refiner` 從 `87 GiB + 14 GiB swap` 壓平到 `46.49 GiB`**：原本 30 層 × chunk 迴圈 × CFG 雙路完全懶惰求值，把 60 層共約 26 萬 token 同時堆進圖中；在每個 chunk 與每層邊界加上 `mx.eval()` 並限制 `8 GiB` cache 後，5 步精修穩穩停在 **`46.492 GiB`**、`0` swap。
6. **拆解 1080p 低光噪點與閃爍的雙重元兇**：9/9 單元對齊證實 `6.72B` Refiner 權重與數學無誤；低光閃爍來自誤拿 **H.264 壓縮過之 `272p @ 12.5 fps` MP4** 經幀複製與硬放大 `4.3×`，再以 **`bfloat16` `Wan2.2_VAE` 重編碼**（量化誤差約為 FP32 的 `125×`：`3.3e-3` vs. `2.6e-5`）。乾淨預覽潛空間目前可先透過 `run_magi2_local_mvp.py refine`（內建 `trilinear_upsample_latents`）精修；下一步將於 `magi2_refiner_mlx/pipeline.py` 補齊 `--input-latent` ＋ 25fps FP32 解碼封裝，並完成乾淨 `540p -> 1080p` 端到端實測。
7. **272p 5s 加速版 `16.03 dB` PSNR 與 `+146.8%` 音量差的判讀**：打開 [`assets/compare_272p_5s_fmid.png`](../assets/compare_272p_5s_fmid.png) 可見加速版（4.20 分鐘）紅狐與松樹細節銳利無模糊，低 pixel PSNR 純粹來自不同取樣路徑造成狐狸站姿與樹位微幅平移；音訊 raw RMS 從 `-55.50 dB`（極安靜雪地底噪 `0.001679`）變為 `-47.65 dB`（`0.004143`、`peak = 0.01745`、波形餘弦相似度 `0.8883`），只因基準分母接近靜音才顯成高百分比。這也確認 `TaylorSeer + CFG-Cache` 屬近似快速採樣路徑，需要嚴格 Seed 復現時請關閉 `--taylor-mode` 與 `--enable-cfg-cache`（或改用 `--preset dense`／純 `self_block`）。
8. **靠換新主題測試活逮 `OptiQ-4bit` 隱性 RMSNorm 重複 `+1.0` Bug**：首度以自家花市人像 JSON 提示詞進行實戰編碼時，因 `mlx-community/Qwen3.5-27B-OptiQ-4bit` 在轉檔時已預加 `+1.0`（不同於 HuggingFace 零中心權重），重複再加一次 `+1.0` 導致 62 層殘差振幅暴衝 `2.57×`（`RMS 10.85 vs 4.23`）。在 `text_encoder.py` 補上 `source_norms_pre_added` 自動偵測並於 `test_io_and_text.py` 加入回歸測試後，盲測對齊上游 PyTorch BF16 達 **`cos = 0.9903 / 0.9830`**（`RMS ratio = 0.9954 / 0.9883`），隨即一次跑出乾淨的 `540p` 花市人像英語開口示範片。
