# Third-Party Notices & Model License Boundaries

This repository (`magi2-mlx`) is original Apple Silicon / MLX inference and research code licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). **No model weights are bundled in this repository.**

When you download checkpoints using `download_mvp_weights.py` or manually from Hugging Face, the following upstream licenses and terms apply to each component:

| Component | Upstream Source | License | Notes |
| --- | --- | --- | --- |
| **MAGI-2 Preview** (114B DiT, reference code, config) | [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) (rev `2dea51b64db47ee5b4402d36fd90829a0c58913b`) / [`SandAI-org/MAGI-2-preview`](https://github.com/SandAI-org/MAGI-2-preview) | **Apache 2.0** | Copyright (c) Sand.ai. Note: this is the August 2026 114B Preview release, not the unreleased 480B flagship. |
| **MAGI-2 Preview NVFP4 Experts** | [`colinb83/MAGI-2-preview-NVFP4`](https://huggingface.co/colinb83/MAGI-2-preview-NVFP4) | **Apache 2.0** | Quantized derivative of `sand-ai/MAGI-2-preview` (`preview/` shards). |
| **Video VAE & TurboVAED** (`Wan2.2_VAE`, `TurboV3-Wan22-TinyShallow_7_7`) | [`Wan-AI/Wan2.2-TI2V-5B`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) / [`sand-ai/MAGI-2-preview`](https://huggingface.co/sand-ai/MAGI-2-preview) | **Apache 2.0** | Redistributed by Sand.ai inside `vae/` and `turbo_vae/`. |
| **Text Encoder** (`Qwen3.5-27B`) | [`Qwen/Qwen3.5-27B`](https://huggingface.co/Qwen/Qwen3.5-27B) / `sand-ai/MAGI-2-preview` | **Apache 2.0** | Used for prompt text embeddings (`hidden_states[-3]`). |
| **Audio VAE** (`stable-audio-open-1.0` Oobleck) | [`stabilityai/stable-audio-open-1.0`](https://huggingface.co/stabilityai/stable-audio-open-1.0) | **Stability AI Community License** (**NOT Apache 2.0**) | **Important:** Free for non-commercial, research, and commercial use with under USD 1M annual revenue; an Enterprise License from Stability AI (`https://stability.ai/license`) is required above that threshold. |

This project is an independent Apple Silicon MLX implementation and is not affiliated with or endorsed by Sand.ai, Stability AI, Alibaba / Qwen, Wan-AI, or colinb83.
