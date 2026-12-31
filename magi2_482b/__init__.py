"""Pure-MLX (zero PyTorch) MAGI-2 482B NVFP4 streaming inference package for Apple Silicon."""
from .ear_vae import EARVAEMLX
from .lora import LoRAAdapter, Magi2LoRABundle, load_magi2_lora
from .model import (
    SIZES,
    Magi2DenseLayer482BMLX,
    Magi2Model482BMLX,
    Magi2MoELayer482BFullMLX,
    PingPongMG2LStreamer,
    ReferencesMLX,
    UniPC2RF,
    build_4axis_coords,
    denoise_482b,
    denoise_482b_batch,
    latent_lengths,
    shifted_sigmas,
    unipc2_schedule,
)
from .text import encode_482b_prompt_streaming, ensure_streaming_qwen35, load_prompt_text, render_markdown

__all__ = [
    "EARVAEMLX",
    "LoRAAdapter",
    "Magi2DenseLayer482BMLX",
    "Magi2LoRABundle",
    "Magi2Model482BMLX",
    "Magi2MoELayer482BFullMLX",
    "PingPongMG2LStreamer",
    "ReferencesMLX",
    "SIZES",
    "UniPC2RF",
    "build_4axis_coords",
    "denoise_482b",
    "denoise_482b_batch",
    "encode_482b_prompt_streaming",
    "ensure_streaming_qwen35",
    "latent_lengths",
    "load_magi2_lora",
    "load_prompt_text",
    "render_markdown",
    "shifted_sigmas",
    "unipc2_schedule",
]
