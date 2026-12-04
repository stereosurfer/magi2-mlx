# MAGI-2 Few-Step Distillation — Colab H100 80GB Campaign Spec (`G1`–`G3`)

> **Scope**: Single-H100-80GB (`MAGI2_MOE_CPU_OFFLOAD=1`) distillation campaign compressing 100-step CFG inference (`200 NFEs`) into `12–16` unguided steps (`12–16 NFEs`) via zero-JVP `rCM` + dual-LoRA `DMD2` + EMA + AudioRMSDriftGuard.
> **Prerequisite**: `G0_local_engineering` passing (`test_g0_distill.py` + `train_distill.py --dry-run-mock`).

---

## 1. H100 Environment & VRAM Envelope

Mandatory environment flags (do **not** modify `upstream_ref/`):

```bash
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
```

Projected single-H100 VRAM envelopes (estimated from layer/activation footprint modeling):

| Config | Peak Est | 80 GB Fit | Notes |
|---|---:|:---:|---|
| `resident_272p_10s_rcm` | `92.3 GiB` | NO (OOM) | Never run without `MAGI2_MOE_CPU_OFFLOAD=1` |
| `cpu_offload_272p_10s_rcm` | `39.5 GiB` | YES | Primary G1/G2 `rCM` envelope |
| `cpu_offload_272p_10s_dmd2` | `40.4 GiB` | YES | Primary G2 dual-LoRA `DMD2`/`hybrid` envelope |
| `cpu_offload_540p_10s_gpu_ckpt` | `82.3 GiB` | NO (OOM) | Avoid 10s 540p GPU activation checkpointing |
| `cpu_offload_540p_5s_clip` | `54.1 GiB` | YES | Safe G3 540p polish |
| `cpu_offload_540p_10s_cpu_ckpt` | `30.7 GiB` | YES | Safe G3 540p 10s with CPU activation offload |

---

## 2. Gate Sequence (`G1` -> `G2` -> `G3`)

### `G1_h100_probe` (Sanity & CU Rate Calibration)
1. Run upstream probe on 272p (`--frames 32 --height 16 --width 28`) with CPU offload + prefetch enabled.
2. **Pass Criteria**:
   - Peak VRAM `<= 50 GiB`.
   - Zero NaN/Inf gradients; non-zero gradients on all LoRA (`all` preset incl. `up_gate_proj` & `down_proj`) and router (`moe_mlp.gate`) tensors.
   - `train_loss_probe.py` on cached clips confirms `own-caption MSE << other-caption MSE << zero-pred MSE`.
   - Measure and record actual Colab H100 `CU/hr` rate before starting G2.

### `G2_272p_pilot_400_steps` (Few-Step Distillation Pilot)
Command template:

```bash
python magi2_distill/train_distill.py \
  --mode hybrid \
  --steps 400 \
  --cache <precomputed_272p_cache_dir> \
  --out <run_dir>/g2_272p_hybrid \
  --lora all --rank 16 \
  --native router,sinks,norms,mhc \
  --video-cfg 5.0 --video-cfg-rescale 0.35 \
  --audio-cfg 7.0 --audio-cfg-rescale 0.0 \
  --audio-rms-weight 0.5 \
  --ema-decay 0.9995 \
  --eval-every 50 --save-every 100 --last-every 25 \
  --max-cu-budget 350.0 --cu-rate <measured_cu_hr>
```

**Pass Criteria**:
- 12–16 step EMA-exported student (`adapter_last.safetensors`) produces finite outputs & non-collapsed motion vs 100-step CFG teacher on held-out prompts.
- **AudioRMSDriftGuard**: `|audio_rms_rel_diff_vs_100step| <= 2.0%` on every validation clip.
  - **Remediation if `> 2.0%`**: Abort pilot extension, raise `--audio-rms-weight` (e.g. `0.5 -> 1.5`) or increase `--audio-weight` / audio-stream LoRA lr, and re-verify on 100 steps before resuming.

### `G3_540p_transfer_to_m5max` (540p Polish & M5 Max MLX Transfer)
1. Optional 540p continuation (`--resume <g2_dir>/adapter_last.safetensors`, using `5s` clips or CPU activation checkpointing so VRAM stays `<= 54.1 GiB`).
2. Transfer canonical `adapter_last.safetensors` (`lora.<mod>.A`, `lora.<mod>.B`, `native.<param>`, `"meta"` JSON with `router_bias_source="ema"`) to M5 Max `magi2_mlx` (NVFP4 experts + Balanced sparse attention).
3. **Pass Criteria**:
   - Zero NaN/Inf on M5 Max MLX forward.
   - `|audio_rms_rel_diff| <= 2.0%` at 12–16 steps.
   - End-to-end 540p 10s generation `<= 10–14 min` (projected `8.3–11.1 min` Stage A / `10.0–13.3 min` Stage B).

---

## 3. Colab CU Budget & Hard Abort Thresholds

- **Recommended Colab Budget**: Provision `>= 350 CU` for full G1 + G2 pilot headroom (`--max-cu-budget 350.0`).
- **Parametric Campaign Cost (`9.7–15.5 H100 hrs`)**:
  - `@ 12 CU/hr`: `116.4–186.0 CU`
  - `@ 15 CU/hr`: `145.5–232.5 CU`
  - `@ 20 CU/hr`: `194.0–310.0 CU`
- **Hard Abort Guard (`CUBudgetGuard` in `train_distill.py`)**:
  - **Absolute CU Cap**: `--max-cu-budget 350.0` (writes emergency `adapter_last.safetensors` + `train_state.pt` and exits cleanly).
  - **Stagnation Cap**: Aborts if validation loss fails to improve by `>= 1e-4` across `--stagnation-evals 4` consecutive evaluations once `cumulative_cu >= 0.5 * max_cu_budget` (`175.0 CU`).
  - **Manual Stop Trigger**: If measured G1 H100 rate exceeds `25 CU/hr` or G1 peak VRAM exceeds `50 GiB`, stop immediately before G2.
