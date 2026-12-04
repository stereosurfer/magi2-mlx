"""MLX port of the 30-layer MAGI-2 Refiner super-resolution DiT."""
from __future__ import annotations

from .config import (
    Magi2RefinerConfig,
    compute_swiglu_intermediate_size,
    estimate_m5_max_memory,
    estimate_param_counts,
)
from .model import (
    ElementWiseFourierEmbed,
    GroupedLinear,
    Magi2RefinerModel,
    MultiModalityRMSNorm,
    RefinerAdapter,
    RefinerAttention,
    RefinerBlock,
    RefinerLayer,
    RefinerMLP,
    RefinerPostAdapter,
    apply_rotary_emb,
    swiglu7,
)
from .scheduler import (
    FlowUniPCMultistepScheduler,
    ZeroSNRDDPMDiscretization,
    mix_refiner_initial_noise,
    refine_latents,
    trilinear_upsample_latents,
)
from .window_attn import (
    Modality,
    PackedRefinerInputs,
    WindowAttentionPlan,
    WindowLocalAttnHandler,
    build_block_grid_ranges,
    build_block_order,
    build_block_scan_ranges,
    build_coords_mapping,
    build_frame_window_ranges,
    build_video_block_ranges,
    build_window_local_attn_handler,
    calc_local_qk_range,
    dense_gqa_attention,
    get_coords,
    pack_refiner_inputs,
    unpack_refiner_outputs,
    window_local_gqa_attention,
)

__all__ = [
    "ElementWiseFourierEmbed",
    "FlowUniPCMultistepScheduler",
    "GroupedLinear",
    "Magi2RefinerConfig",
    "Magi2RefinerModel",
    "Modality",
    "MultiModalityRMSNorm",
    "PackedRefinerInputs",
    "RefinerAdapter",
    "RefinerAttention",
    "RefinerBlock",
    "RefinerLayer",
    "RefinerMLP",
    "RefinerPostAdapter",
    "WindowAttentionPlan",
    "WindowLocalAttnHandler",
    "ZeroSNRDDPMDiscretization",
    "align_refiner_hw",
    "apply_rotary_emb",
    "build_block_grid_ranges",
    "build_block_order",
    "build_block_scan_ranges",
    "build_coords_mapping",
    "build_frame_window_ranges",
    "build_video_block_ranges",
    "build_window_local_attn_handler",
    "calc_local_qk_range",
    "compute_swiglu_intermediate_size",
    "dense_gqa_attention",
    "estimate_m5_max_memory",
    "estimate_param_counts",
    "get_coords",
    "mix_refiner_initial_noise",
    "pack_refiner_inputs",
    "probe_mp4_streams",
    "refine_latents",
    "refine_video_to_1080p",
    "swiglu7",
    "trilinear_upsample_latents",
    "unpack_refiner_outputs",
    "window_local_gqa_attention",
]


def __getattr__(name: str):
    if name in ("align_refiner_hw", "probe_mp4_streams", "refine_video_to_1080p"):
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
