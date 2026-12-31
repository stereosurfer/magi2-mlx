# Third-Party Notices & Model License Boundaries

This repository (`magi2-mlx`) is original Apple Silicon / MLX inference and research code licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). **No model weights are bundled in this repository.**

When you download checkpoints using `download_mvp_weights.py`, `scripts/download_and_verify_offline_weights.py`, or manually from Hugging Face, and when you use bundled third-party components or design inspirations, the following upstream licenses and terms apply:

| Component | Upstream Source | License | Notes |
| --- | --- | --- | --- |
| **MAGI-2 (482B Flagship)** (reference code, architecture, prompt Markdown renderer) | [`sand-ai/MAGI-2`](https://huggingface.co/sand-ai/MAGI-2) / [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) | **MAGI Model Community License** | Copyright (c) Sand.ai. Used by `magi2_482b/` (40-layer 482B total / ~27B active MoE with native 44.1 kHz stereo audio). |
| **MAGI-2 NVFP4 Shards** | [`mesmertech/MAGI-2-NVFP4`](https://huggingface.co/mesmertech/MAGI-2-NVFP4) | **MAGI Model Community License** | 41-shard NVFP4 weights converted into 16 KiB-aligned `.mg2l` files by `scripts/fetch_and_convert_482b.py`. |
| **MAGI-2 ComfyUI DMD2 v3 LoRA & UniPC2 LogSNR Solver** | [`Alissonerdx/MAGI-2-ComfyUI`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI) / [`alisson-anjos/MAGI-2-ComfyUI`](https://github.com/alisson-anjos/MAGI-2-ComfyUI) | **MAGI Model Community License** | Source of the optional 6-step `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors` LoRA and design reference for `unipc2_schedule` / `UniPC2RF` (`magi2_482b/model.py`). |
| **MAGI-2 TurboVAED** | [`sand-ai/MAGI-2-TurboVAED`](https://huggingface.co/sand-ai/MAGI-2-TurboVAED) | **MAGI Model Community License** | Fast video decoder loaded via `magi2_vae_mlx/turbo_vaed.py`. |
| **EAR_VAE** (44.1 kHz Stereo Audio VAE for MAGI-2 482B) | [`earlab/EAR_VAE`](https://huggingface.co/earlab/EAR_VAE) | **Upstream EAR_VAE License** | Pure-MLX implementation in `magi2_482b/ear_vae.py`. |
| **MAGI-2 Preview** (114B DiT, 1080p Refiner, reference code, prompt templates) | [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) (rev `2dea51b64db47ee5b4402d36fd90829a0c58913b`) / [`SandAI-org/MAGI-2-preview`](https://github.com/SandAI-org/MAGI-2-preview) | **Apache 2.0** | Copyright (c) Sand.ai. Runs the August 2026 114B Preview release (~6B active). Bundled prompt templates in `magi2_mlx/prompts/{t2v,i2v}.md` originate from upstream `inference/prompt_enhancement/prompts/`. |
| **MAGI-2 Preview NVFP4 Experts & Low-Mem Training Fork** | [`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) / [`Colnb83/MAGI-2-preview-lowmem`](https://github.com/Colnb83/MAGI-2-preview-lowmem) | **Apache 2.0** | Quantized NVFP4 expert derivative (`preview/` shards) and single-GPU low-memory training base referenced by `magi2_distill/`. |
| **Shuttrr** (Streaming Safetensors I/O, Qwen3.5 Streaming Text Encoder, & Kernel-Turbo Patterns) | [`sarthakrawool/shuttrr`](https://github.com/sarthakrawool/shuttrr) | **MIT License** | Design inspiration and architectural cross-check for 16 KiB page-aligned `F_NOCACHE` safetensors streaming I/O (`magi2_mlx/stfile.py`), self-contained 62-layer streaming Qwen3.5 text encoder (`magi2_mlx/text_encoder.py`), and `ema` router-bias / Kernel-Turbo optimization patterns. See the full MIT notice below. |
| **Text Encoder** (`Qwen3.5-27B` / `OptiQ-4bit`) | [`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B) / [`mlx-community/Qwen3.5-27B-OptiQ-4bit`](https://huggingface.co/mlx-community/Qwen3.5-27B-OptiQ-4bit) | **Apache 2.0** | Used for offline prompt text embeddings (`hidden_states[-3]`). |
| **Video VAE & TurboVAED** (`Wan2.2_VAE`, `TurboV3-Wan22-TinyShallow_7_7`) | [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) / [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) | **Apache 2.0** | Redistributed by Sand.ai inside `vae/` and `turbo_vae/`. |
| **Audio VAE** (`stable-audio-open-1.0` Oobleck) | [`stabilityai/stable-audio-open-1.0`](https://huggingface.co/stabilityai/stable-audio-open-1.0) | **Stability AI Community License** (**NOT Apache 2.0**) | **Important:** Free for non-commercial, research, and commercial use with under USD 1M annual revenue; an Enterprise License from Stability AI (`https://stability.ai/license`) is required above that threshold. |

This project is an independent Apple Silicon MLX implementation and is not affiliated with or endorsed by Sand.ai, Stability AI, Alibaba / Qwen, Wan-AI, colinb83 / Colnb83, or Sarthak Rawool / Shuttrr.

---

## MIT License Notice — Shuttrr

Portions of the streaming I/O (`F_NOCACHE`), self-contained Qwen3.5 text encoder architecture, and Kernel-Turbo optimization design in `magi2-mlx` are inspired by and cross-checked against **Shuttrr** (`sarthakrawool/shuttrr`), which is distributed under the MIT License:

```text
MIT License

Copyright (c) 2026 Sarthak Rawool

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
