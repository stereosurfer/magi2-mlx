# MAGI-2 Few-Step Distillation — Colab H100 Dataset Prep & Launch Guide

> **Dataset Mix**: `100` open-licensed (CC-BY / CC0 / Public-Domain) audio-video clips (`~80%` real live-action + `~20%` animation/VFX across `65` distinct source films, hard cap `<= 2` clips per source), `1280x720` H.264, `8.0s`, `44.1 kHz` stereo AAC, `train_precompute.py` compat `100/100`, multimodal visually inspected captions.
> **One-Click Notebook**: `MAGI2-Distill/MAGI2_H100_Distillation_G1_G2.ipynb` (Open in Google Colab -> Runtime: H100 80GB -> Run All).
> **Drive Root**: `MAGI2-Distill/` (`MAGI2_H100_Distillation_G1_G2.ipynb`, `magi2_distill_code.tar.gz`, `raw_clips/public_raw_clips_100.tar`, `dataset_manifest.json`, `public_dataset_contact_sheet.png`, `cache_272p/`, `checkpoints/`).

---

## 1. Mount Google Drive & Unpack Code + Dataset on Colab NVMe

Run on Colab H100 (`80 GB`):

```python
from google.colab import drive
drive.mount('/content/drive')
```

Clone the single-GPU low-mem training fork (`Colnb83/MAGI-2-preview-lowmem`), unpack `magi2_distill_code.tar.gz` alongside it, and unpack `public_raw_clips_100.tar` onto fast local NVMe (`/content/raw_clips`) so `ffmpeg` decoding during precomputation does not stall on Google Drive FUSE reads:

```bash
git clone --depth 1 https://github.com/Colnb83/MAGI-2-preview-lowmem.git /content/MAGI2-preview
tar -xzf /content/drive/MyDrive/MAGI2-Distill/magi2_distill_code.tar.gz -C /content/MAGI2-preview
mkdir -p /content/raw_clips /content/cache_272p /content/runs
tar -xf /content/drive/MyDrive/MAGI2-Distill/raw_clips/public_raw_clips_100.tar -C /content/raw_clips
ls /content/raw_clips/*.mp4 | wc -l   # expects 100
ls /content/raw_clips/*.txt | wc -l   # expects 100
```

---

## 2. Configure H100 Single-GPU Environment & Download Pinned Weights

```bash
cd /content/MAGI2-preview
export PYTHONPATH=/content/MAGI2-preview
export MAGI2_CKPT_ROOT=/content/weights   # contains preview/, vae/Wan2.2_VAE.pth, stable-audio-open-1.0/, text_encoder/
export MAGI2_MOE_AUTOGRAD=1
export MAGI2_LAYER_CHECKPOINT=1
export MAGI2_NO_DIST=1
export MAGI2_NO_MAGI_COMPILER=1
export MAGI2_MOE_QUANT=nvfp4
export MAGI2_MOE_CPU_OFFLOAD=1
export MAGI2_MOE_PREFETCH=1
export MAGI2_ATTN_BACKEND=sdpa
export MAGI2_VAE_NO_COMPILE=1
export TORCH_COMPILE_DISABLE=1

bash scripts/download_weights.sh --dest "$MAGI2_CKPT_ROOT" --only preview,vae,stable-audio-open-1.0,text_encoder
```

---

## 3. Precompute 272p Latents (`scripts/train_precompute.py`)

Each `8.0s` clip yields `97` video frames at `12.5 fps` (`[48, 25, 16, 28]` at `448x256`) and `194` Stable Audio Open latents (`[194, 64]`) with `has_audio=True` and Qwen3.5 `hidden_states[-3]` text features (`--text-device cuda` runs the 52 GB text encoder on H100 GPU; switch to `--text-device cpu` if needed):

```bash
python scripts/train_precompute.py \
  --data /content/raw_clips \
  --out /content/cache_272p \
  --size 448x256 \
  --ckpt-root "$MAGI2_CKPT_ROOT" \
  --device cuda \
  --text-device cuda
```

Back up cached `.pt` samples to Google Drive so interrupted Colab sessions can resume immediately (`train_precompute.py` skips existing `.pt` outputs):

```bash
cp -n /content/cache_272p/*.pt /content/drive/MyDrive/MAGI2-Distill/cache_272p/
```

---

## 4. `G1` Pre-Flight Probe & `G2` Distillation Pilot (`magi2_distill/train_distill.py`)

### `G1` Sanity Checks (measure actual `CU/hr` and peak VRAM `<= 50 GiB`)

```bash
python scripts/train_probe.py \
  --config configs/local/1gpu_preview.json \
  --frames 32 --height 16 --width 28 \
  --lora all --rank 16 --native router,sinks,norms,mhc --steps 2

python scripts/train_loss_probe.py \
  --config configs/local/1gpu_preview.json \
  --cache /content/cache_272p --limit 8
```

Verify `own-caption MSE << other-caption MSE << zero-pred MSE` and zero NaN/Inf gradients before launching `G2`.

### `G2` 272p Hybrid Distillation Pilot (`400` steps)

Replace `<measured_cu_hr>` with the observed Colab H100 compute-unit burn rate:

```bash
python magi2_distill/train_distill.py \
  --mode hybrid \
  --steps 400 \
  --cache /content/cache_272p \
  --out /content/runs/g2_272p_hybrid \
  --lora all --rank 16 \
  --native router,sinks,norms,mhc \
  --video-cfg 5.0 --video-cfg-rescale 0.35 \
  --audio-cfg 7.0 --audio-cfg-rescale 0.0 \
  --audio-rms-weight 0.5 \
  --ema-decay 0.9995 \
  --eval-every 50 --save-every 100 --last-every 25 \
  --max-cu-budget 350.0 --cu-rate <measured_cu_hr>
```

Sync checkpoints back to Drive for `G3` / M5 Max MLX transfer:

```bash
cp -v /content/runs/g2_272p_hybrid/adapter_last.safetensors /content/drive/MyDrive/MAGI2-Distill/checkpoints/
```
