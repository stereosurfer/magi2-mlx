**語言切換：** [English](README.md) | [繁體中文](README.zh-TW.md)

# MAGI-2 MLX

**專為 Apple Silicon（M5 Max 128 GB 等高記憶體 Mac）打造的 Sand.ai MAGI-2 Preview（114B 總參數 / 6B 活化參數）純 MLX 全常駐推論與研究套件：涵蓋 Kernel-Turbo、M5 NAX NVFP4 MoE、Self-Block 3D 稀疏注意力、零訓練 TaylorSeer／CFG-Cache 雙模態加速、離線串流 Qwen3.5 文字編碼器、I2V、1080p Refiner、LoRA 熱抽換與單卡 H100 蒸餾工具組。**

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M5%20Max%20%2F%20MLX%200.32.5-000000?logo=apple)](https://github.com/ml-explore/mlx)
[![Model](https://img.shields.io/badge/Model-MAGI--2--preview%20(114B%20MoE)-blue)](https://huggingface.co/sand-ai/MAGI-2-preview)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-green)](LICENSE)
[![Audio VAE](https://img.shields.io/badge/Audio%20VAE-Stability%20AI%20Community-orange)](THIRD_PARTY_NOTICES.md)

> **重要範圍與授權說明：** 本倉庫執行的是 **MAGI-2 Preview**（約 114B 總參數 / 約 6B 活化參數，2026 年 8 月開源、Apache-2.0），搭配 [`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) 量化專家權重；**不是**尚未開源權重的 480B 旗艦版。音訊解碼器採用 `stable-audio-open-1.0`（**Stability AI Community License**，詳見 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)）。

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
- **LoRA 靜態融合／熱抽換（`magi2_accel_ext/lora_mlx.py`）與單卡 H100 蒸餾套件（`magi2_distill/`）**：支援零額外延遲合併與 `0.0` 誤差快照還原，並提供 `rCM` ＋ 雙 LoRA `DMD2` 蒸餾程式（含 Gate G activation-checkpointing LoRA 槽位隔離、順序化 hybrid 反向傳播與分段斷點續訓）與 Colab 筆記本（`MAGI2_H100_Distillation_G1_G2.ipynb`）。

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
# 選用 LoRA 適配器（加在 generate 後面）：
#   --lora-adapter path/to/adapter.safetensors --lora-scale 1.0

# 在獨立乾淨 OS 程序中解碼並封裝 MP4（自動釋放 DiT 記憶體）
python run_magi2_local_mvp.py decode \
  --latents outputs/magi2_540p_5s_latents.safetensors \
  --out-mp4 outputs/magi2_540p_5s.mp4
```

> **提示：** 若未傳入 `--text-encoder-dir` 與 `--prompt`，`generate` 會改讀 `golden_ref/text_embeds.safetensors` 預先編碼之張量。可透過環境變數 `MAGI2_MLX_HOME` 與 `MAGI2_GOLDEN_DIR` 覆寫目錄路徑。

### 4. 執行 1080p Refiner（乾淨潛空間直通或實驗性 MP4 管線）
```bash
# 方案 A（推薦用於乾淨預覽潛空間）：直接對已保存的 540p/272p latent 進行三線性上採樣與 1080p 精修
# （magi2_refiner_mlx.pipeline 單指令 --input-latent ＋ 25fps FP32 解碼封裝將於後續補齊。）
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
├── assets/                  # 實測 540p 人像與 272p 示範 GIF、關鍵幀與對比圖
├── docs/                    # 完整雙語基準測試數據與 8 個工程技術轉折報告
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

## 目前限制與後續計畫

- **零訓練加速的軌跡取捨**：`sb_balanced + TaylorSeer + CFG-Cache` 已於 540p 人像對話與 272p 雪狐驗證畫質與音訊穩定，但屬近似快速採樣路徑，精確像素軌跡會與 Dense 版略有偏移（例如 272p 像素級 PSNR `16.03 dB`、Latent PSNR `26.08 dB` / `cos = 0.8825`）。若需嚴格 Seed 復現或像素對齊局部重繪，請關閉 `--taylor-mode` 與 `--enable-cfg-cache`（或改用 `--preset dense`）。
- **1080p Refiner 介面與速度瓶頸**：乾淨潛空間精修已可透過 `run_magi2_local_mvp.py refine --input-video <latents.safetensors>`（內建 `trilinear_upsample_latents`）執行，而 `magi2_refiner_mlx/pipeline.py` 目前僅接受 `--input-mp4`（首次測試誤餵經 H.264 壓縮之 `272p @ 12.5 fps` MP4 曾導致低光噪點與閃爍，應避免使用）。後續規劃於 `pipeline.py` 補上 `--input-latent` 與 25fps FP32 解碼封裝、實測乾淨 `540p -> 1080p` 端到端成品，並加速目前約 `40 分鐘`（`2,427 s`）的 5 步 BF16 推論。
- **跨世代晶片與 64 GB 記憶體邊界**：40 層 DiT 全常駐仍鎖定 **128 GB 以上 M5 Max**（峰值約 `69–72 GiB`）；M1–M4 Max／Ultra 不具硬體 NAX 且尚未實測（會退回一般 Metal shader）。`magi2_mlx/stfile.py` 已實作 16 KiB `F_NOCACHE` `StreamedLayerSource` / `MixedLayerSource` 元件（目前僅接通 `text_encoder.py`，**尚未串接至 40 層 DiT 主迴圈**），故 64 GB Mac 尚無法執行主模型推論（預計待少步蒸餾降低 NFE 後再行串接）。
- **雲端少步蒸餾（`magi2_distill/`）**：本機 `G0` mock 與單元測試（含 Gate G activation-checkpointing LoRA 槽位隔離、順序化 hybrid 反向傳播與分段續訓）皆已通過，100 支（65 來源）CC-BY/CC0 資料集與 Colab 筆記本亦已備妥，且已透過雲端 A100-80GB 初次 precompute 實測捉出並修補 Python 3.13 `torch._dynamo` VAE 編譯錯誤（`MAGI2_VAE_NO_COMPILE=1`、`TORCH_COMPILE_DISABLE=1`）；完整 `G1`/`G2` 訓練尚未跑完，本倉庫亦未內含蒸餾 LoRA 權重。

---

## 致謝與授權

- **程式碼授權**：採用 [Apache-2.0](LICENSE) 授權。
- **上游模型與低顯存訓練底座**：感謝 [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview)（Apache-2.0）、[`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) ／ [`Colnb83/MAGI-2-preview-lowmem`](https://github.com/Colnb83/MAGI-2-preview-lowmem)（Apache-2.0）、[`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B) ／ [`mlx-community/Qwen3.5-27B-OptiQ-4bit`](https://huggingface.co/mlx-community/Qwen3.5-27B-OptiQ-4bit)（Apache-2.0）、[`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) ／ `TurboVAED`（Apache-2.0），以及 [`stabilityai/stable-audio-open-1.0`](https://huggingface.co/stabilityai/stable-audio-open-1.0)（**Stability AI Community License**）。
- **Shuttrr（MIT 授權）**：本專案中的 16 KiB `F_NOCACHE` safetensors 串流 I/O（`stfile.py`）、獨立 62 層 Qwen3.5 串流編碼器架構（`text_encoder.py`）及 `ema` router-bias／Kernel-Turbo 設計靈感與交叉核對，特別致謝 Sarthak Rawool 開發之 [`sarthakrawool/shuttrr`](https://github.com/sarthakrawool/shuttrr)（MIT License）。
- 商用前請務必詳閱 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)（內含完整 Shuttrr MIT 授權全文與 Stability AI Audio VAE 商用營收門檻說明）。
