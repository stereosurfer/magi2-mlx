"""Pure-MLX (zero PyTorch) MAGI-2 482B NVFP4 streaming inference package for Apple Silicon."""
from .ear_vae import EARVAEMLX
from .lora import LoRAAdapter, Magi2LoRABundle, load_magi2_lora
from .mhc_metal import (
    default_mhc_t_chunk,
    mhc_mix4_metal,
    mhc_post_metal,
    mhc_pre_metal,
    sinkhorn20_compiled,
)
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
from .wan22_decoder import Wan22Decoder, Wan22DecoderConfig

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
    "Wan22Decoder",
    "Wan22DecoderConfig",
    "build_4axis_coords",
    "default_mhc_t_chunk",
    "denoise_482b",
    "denoise_482b_batch",
    "encode_482b_prompt_streaming",
    "ensure_streaming_qwen35",
    "latent_lengths",
    "load_magi2_lora",
    "load_prompt_text",
    "mhc_mix4_metal",
    "mhc_post_metal",
    "mhc_pre_metal",
    "render_markdown",
    "shifted_sigmas",
    "sinkhorn20_compiled",
    "unipc2_schedule",
]
