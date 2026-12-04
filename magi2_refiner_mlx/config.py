"""MAGI-2 Refiner (super-resolution DiT) configuration and M5 Max memory estimator."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any


def compute_swiglu_intermediate_size(hidden_size: int) -> int:
    """Upstream MAGI-2 Refiner SwiGLU intermediate width: floor4(int(H * 8 / 3))."""
    return (int(hidden_size * 4 * 2 / 3) // 4) * 4


@dataclass(frozen=True)
class Magi2RefinerConfig:
    """Configuration for the 30-layer MAGI-2 Refiner super-resolution DiT.

    Defaults match ``upstream_ref/configs/magi2_refiner.json``.
    """

    # Backbone architecture
    num_layers: int = 30
    hidden_size: int = 4096
    head_dim: int = 128
    num_heads: int = 32
    num_query_groups: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    mm_layers: tuple[int, ...] = (0, 1, 28, 29)
    local_attn_layers: tuple[int, ...] = tuple(range(30))
    post_norm_layers: tuple[int, ...] = ()
    enable_attn_gating: bool = True
    activation_type: str = "swiglu7"
    intermediate_size: int | None = None
    rms_norm_eps: float = 1e-6
    params_dtype: str = "bfloat16"

    # Data proxy & 3D window attention
    attn_mode: str = "window"
    window_level: str = "block"
    window_block_mode: str = "grid"
    block_t_size: int = 8
    block_size: int = 4
    radius: tuple[int, int, int] = (2, 2, 2)
    win_size: int = 384
    frame_receptive_field: int = 11
    t_patch_size: int = 1
    patch_size: int = 1
    spatial_rope_interpolation: str = "extra"
    coords_style: str = "v1"
    text_offset: int = 0
    auto_range_merge: bool = True
    sparse_load: bool = False

    # Evaluation / scheduler defaults
    steps: int = 5
    shift: float = 5.0
    noise_value: int = 220
    vae_stride: tuple[int, int, int] = (4, 16, 16)
    refiner_patch_size: tuple[int, int, int] = (1, 1, 1)
    video_txt_guidance_scale: float = 2.0
    audio_txt_guidance_scale: float = 5.0
    audio_noise_scale: float = -1.0
    fps: float = 25.0

    def __post_init__(self) -> None:
        if self.num_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"num_heads ({self.num_heads}) * head_dim ({self.head_dim}) "
                f"must equal hidden_size ({self.hidden_size})"
            )
        if self.num_heads % self.num_query_groups != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"num_query_groups ({self.num_query_groups})"
            )
        if self.head_dim % 8 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be divisible by 8 for 3D RoPE")
        if self.activation_type != "swiglu7":
            raise ValueError(f"Unsupported activation_type: {self.activation_type!r}")

    @property
    def num_heads_q(self) -> int:
        return self.num_heads

    @property
    def num_heads_kv(self) -> int:
        return self.num_query_groups

    @property
    def gqa_ratio(self) -> int:
        return self.num_heads // self.num_query_groups

    @property
    def mlp_intermediate_size(self) -> int:
        if self.intermediate_size is not None:
            return int(self.intermediate_size)
        return compute_swiglu_intermediate_size(self.hidden_size)

    @property
    def block_sizes(self) -> tuple[int, int, int]:
        return (self.block_t_size, self.block_size, self.block_size)

    @classmethod
    def from_json(cls, path: str | Path) -> "Magi2RefinerConfig":
        """Load config from an upstream ``magi2_refiner.json`` file."""
        with Path(path).open("r", encoding="utf-8") as f:
            raw = json.load(f)
        arch = raw.get("magi2_refiner_arch_config", {})
        ev = raw.get("evaluation_config", {})
        dp = ev.get("magi2_refiner_data_proxy_config", {})
        attn = dp.get("attn_config", {})
        win = attn.get("window", {})

        hidden_size = int(arch.get("hidden_size", 4096))
        head_dim = int(arch.get("head_dim", 128))
        return cls(
            num_layers=int(arch.get("num_layers", 30)),
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=hidden_size // head_dim,
            num_query_groups=int(arch.get("num_query_groups", 8)),
            video_in_channels=int(arch.get("video_in_channels", 48)),
            audio_in_channels=int(arch.get("audio_in_channels", 64)),
            text_in_channels=int(arch.get("text_in_channels", 5120)),
            mm_layers=tuple(int(i) for i in arch.get("mm_layers", (0, 1, 28, 29))),
            local_attn_layers=tuple(
                int(i) for i in arch.get("local_attn_layers", range(int(arch.get("num_layers", 30))))
            ),
            post_norm_layers=tuple(int(i) for i in arch.get("post_norm_layers", ())),
            enable_attn_gating=bool(arch.get("enable_attn_gating", True)),
            activation_type=str(arch.get("activation_type", "swiglu7")),
            params_dtype=str(arch.get("params_dtype", "bfloat16")),
            attn_mode=str(attn.get("mode", "window")),
            window_level=str(win.get("level", "block")),
            window_block_mode=str(win.get("block_mode", "grid")),
            block_t_size=int(attn.get("block_t_size", 8)),
            block_size=int(attn.get("block_size", 4)),
            radius=(
                int(win.get("block_t_radius", 2)),
                int(win.get("block_h_radius", 2)),
                int(win.get("block_w_radius", 2)),
            ),
            win_size=int(win.get("win_size", 384)),
            frame_receptive_field=int(dp.get("frame_receptive_field", 11)),
            t_patch_size=int(dp.get("t_patch_size", 1)),
            patch_size=int(dp.get("patch_size", 1)),
            spatial_rope_interpolation=str(dp.get("spatial_rope_interpolation", "extra")),
            coords_style=str(dp.get("coords_style", "v1")),
            text_offset=int(dp.get("text_offset", 0)),
            auto_range_merge=bool(win.get("auto_range_merge", True)),
            sparse_load=bool(win.get("sparse_load", False)),
            steps=int(ev.get("magi2_refiner_num_inference_steps", 5)),
            shift=float(ev.get("magi2_refiner_shift", 5.0)),
            noise_value=int(ev.get("magi2_refiner_noise_value", 220)),
            vae_stride=tuple(int(v) for v in ev.get("magi2_refiner_vae_stride", (4, 16, 16))),
            refiner_patch_size=tuple(int(v) for v in ev.get("magi2_refiner_patch_size", (1, 1, 1))),
            video_txt_guidance_scale=float(ev.get("magi2_refiner_video_txt_guidance_scale", 2.0)),
            audio_txt_guidance_scale=float(ev.get("magi2_refiner_audio_txt_guidance_scale", 5.0)),
            audio_noise_scale=float(ev.get("magi2_refiner_audio_noise_scale", -1.0)),
        )

    @classmethod
    def miniature(
        cls,
        *,
        num_layers: int = 2,
        hidden_size: int = 256,
        head_dim: int = 64,
        num_query_groups: int = 2,
        video_in_channels: int = 16,
        audio_in_channels: int = 16,
        text_in_channels: int = 128,
        mm_layers: tuple[int, ...] = (0, 1),
        block_t_size: int = 2,
        block_size: int = 2,
        radius: tuple[int, int, int] = (1, 1, 1),
    ) -> "Magi2RefinerConfig":
        """Small synthetic config (< 50 MB) for CPU/GPU parity and smoke tests."""
        return cls(
            num_layers=num_layers,
            hidden_size=hidden_size,
            head_dim=head_dim,
            num_heads=hidden_size // head_dim,
            num_query_groups=num_query_groups,
            video_in_channels=video_in_channels,
            audio_in_channels=audio_in_channels,
            text_in_channels=text_in_channels,
            mm_layers=mm_layers,
            local_attn_layers=tuple(range(num_layers)),
            block_t_size=block_t_size,
            block_size=block_size,
            radius=radius,
            win_size=8,
        )


def estimate_param_counts(cfg: Magi2RefinerConfig) -> dict[str, Any]:
    """Return exact parameter counts broken down by module and precision role."""
    h = cfg.hidden_size
    hq = cfg.num_heads_q
    hkv = cfg.num_heads_kv
    hd = cfg.head_dim
    inter = cfg.mlp_intermediate_size

    # Pre-adapter (float32 linear layers with bias)
    pre_adapter_linear = (
        (cfg.video_in_channels * h + h)
        + (cfg.text_in_channels * h + h)
        + (cfg.audio_in_channels * h + h)
    )

    # Per-expert layer linear vs norm counts
    qkv_out = hq * hd + 2 * hkv * hd
    attn_linear_per_expert = qkv_out * h + (hq * h if cfg.enable_attn_gating else 0) + (hq * hd) * h
    attn_norm_per_expert = h + hd + hd  # pre_norm + q_norm + k_norm

    mlp_linear_per_expert = (2 * inter) * h + h * inter  # up_gate_proj + down_proj
    mlp_norm_per_expert = h  # pre_norm

    mm_set = set(cfg.mm_layers)
    post_set = set(cfg.post_norm_layers)

    layer_linear_params = 0
    layer_norm_params = 0
    mm_layer_params = 0
    single_layer_params = 0

    for idx in range(cfg.num_layers):
        m = 3 if idx in mm_set else 1
        lin = m * (attn_linear_per_expert + mlp_linear_per_expert)
        nrm = m * (attn_norm_per_expert + mlp_norm_per_expert)
        if idx in post_set:
            nrm += m * (2 * h)
        layer_linear_params += lin
        layer_norm_params += nrm
        if idx in mm_set:
            mm_layer_params += lin + nrm
        else:
            single_layer_params += lin + nrm

    # Post-adapter (float32 norms + bias-free linear projections)
    post_adapter_norm = 2 * h  # final_norm_video + final_norm_audio
    post_adapter_linear = h * cfg.video_in_channels + h * cfg.audio_in_channels

    total_params = (
        pre_adapter_linear
        + layer_linear_params
        + layer_norm_params
        + post_adapter_norm
        + post_adapter_linear
    )
    return {
        "pre_adapter_params": pre_adapter_linear,
        "mm_layers_count": len(mm_set),
        "mm_layers_params": mm_layer_params,
        "single_layers_count": cfg.num_layers - len(mm_set),
        "single_layers_params": single_layer_params,
        "layer_linear_params": layer_linear_params,
        "layer_norm_params": layer_norm_params,
        "post_adapter_params": post_adapter_norm + post_adapter_linear,
        "total_params": total_params,
        "total_params_billions": total_params / 1e9,
    }


def _quant_weight_bytes(
    layer_linear_params: int,
    high_prec_params: int,
    quant: str,
    group_size: int = 16,
) -> int:
    """Estimate storage bytes for weights under bf16, int8, or nvfp4."""
    q = quant.lower()
    if q == "bf16":
        # Adapters & norms in fp32 (or bf16 checkpoint); upstream stores norms/adapters in fp32,
        # transformer linears in bf16.
        return layer_linear_params * 2 + high_prec_params * 4
    if q == "int8":
        # 1 byte/param + 2 bytes fp16 scale per 64-element group
        scale_bytes = math.ceil(layer_linear_params / 64) * 2
        return layer_linear_params + scale_bytes + high_prec_params * 4
    if q == "nvfp4":
        # 0.5 byte/param + 1 byte E4M3 scale per 16-element group
        data_bytes = (layer_linear_params + 1) // 2
        scale_bytes = math.ceil(layer_linear_params / group_size)
        return data_bytes + scale_bytes + high_prec_params * 4
    raise ValueError(f"Unsupported quant mode: {quant!r}")


def estimate_m5_max_memory(
    cfg: Magi2RefinerConfig,
    *,
    width: int = 1920,
    height: int = 1088,
    fps: float = 25.0,
    num_latent_frames: int = 63,
    text_tokens: int = 128,
    audio_tokens: int = 0,
    window_chunk_blocks: int = 16,
    mlp_chunk_tokens: int = 16384,
    system_ram_gib: float = 128.0,
) -> dict[str, Any]:
    """Estimate 1080p Refiner parameter, weight, and activation footprint on M5 Max 128 GB.

    Default ``num_latent_frames=63`` corresponds to a 5.04s 25fps 1080p clip
    (``(250 - 1) // 4 + 1 = 63`` refiner latent frames, or ``32 * 2 - 1 = 63``
    trilinearly upsampled preview latent frames -> ``514,080`` video tokens).
    """
    params = estimate_param_counts(cfg)
    layer_lin = params["layer_linear_params"]
    high_prec = params["pre_adapter_params"] + params["layer_norm_params"] + params["post_adapter_params"]

    lat_h = height // cfg.vae_stride[1] // cfg.patch_size
    lat_w = width // cfg.vae_stride[2] // cfg.patch_size
    lat_t = num_latent_frames // cfg.t_patch_size
    num_video_tokens = lat_t * lat_h * lat_w
    tail_tokens = text_tokens + audio_tokens
    total_tokens = num_video_tokens + tail_tokens

    bt, bh, bw = cfg.block_sizes
    nt = math.ceil(lat_t / bt)
    nh = math.ceil(lat_h / bh)
    nw = math.ceil(lat_w / bw)
    num_blocks = nt * nh * nw
    max_blk_tokens = bt * bh * bw
    rt, rh, rw = cfg.radius
    max_win_blocks = min(nt, 2 * rt + 1) * min(nh, 2 * rh + 1) * min(nw, 2 * rw + 1)
    max_win_kv_tokens = max_win_blocks * max_blk_tokens + tail_tokens

    # Activation memory (low-mem chunked MLX execution, matching refiner_lowmem.py + chunked SDPA)
    # 1) Residual stream in fp32 (upstream promotes after layer 0 MLP): S * H * 4
    residual_fp32_bytes = total_tokens * cfg.hidden_size * 4
    # 2) Q (bf16), K (bf16), V (bf16), gate (fp32), RoPE (cos+sin fp32)
    q_bytes = total_tokens * cfg.num_heads_q * cfg.head_dim * 2
    kv_bytes = 2 * total_tokens * cfg.num_heads_kv * cfg.head_dim * 2
    gate_bytes = total_tokens * cfg.num_heads_q * 4 if cfg.enable_attn_gating else 0
    rope_bytes = total_tokens * (cfg.head_dim // 8 * 6) * 4
    # 3) Windowed SDPA gather buffer (window_chunk_blocks blocks of KV + Q) - NO O(S^2) matrix!
    sdpa_win_kv_bytes = window_chunk_blocks * 2 * cfg.num_heads_kv * max_win_kv_tokens * cfg.head_dim * 2
    sdpa_win_q_bytes = window_chunk_blocks * cfg.num_heads_q * max_blk_tokens * cfg.head_dim * 2
    # 4) Chunked MLP intermediate (up_gate_proj in fp32 for mlp_chunk_tokens)
    mlp_chunk_bytes = mlp_chunk_tokens * (2 * cfg.mlp_intermediate_size) * 4

    peak_attn_act_bytes = (
        residual_fp32_bytes + q_bytes + kv_bytes + gate_bytes + rope_bytes + sdpa_win_kv_bytes + sdpa_win_q_bytes
    )
    peak_mlp_act_bytes = residual_fp32_bytes + rope_bytes + mlp_chunk_bytes
    peak_act_bytes = max(peak_attn_act_bytes, peak_mlp_act_bytes)
    naive_dense_attn_matrix_bytes = total_tokens * total_tokens * cfg.num_heads_q * 4

    gib = float(1 << 30)
    gb = 1e9
    weight_breakdown = {}
    for mode in ("bf16", "int8", "nvfp4"):
        w_bytes = _quant_weight_bytes(layer_lin, high_prec, mode)
        tot_bytes = w_bytes + peak_act_bytes
        weight_breakdown[mode] = {
            "weights_gb": w_bytes / gb,
            "weights_gib": w_bytes / gib,
            "total_gib": tot_bytes / gib,
            "headroom_gib": system_ram_gib - (tot_bytes / gib),
            "fits_m5_max_128gb": (tot_bytes / gib) < system_ram_gib,
        }

    return {
        "resolution": f"{width}x{height}@{fps}fps",
        "latent_shape_thw": (lat_t, lat_h, lat_w),
        "num_video_tokens": num_video_tokens,
        "tail_tokens": tail_tokens,
        "total_tokens": total_tokens,
        "block_grid_thw": (nt, nh, nw),
        "num_video_blocks": num_blocks,
        "max_window_kv_tokens": max_win_kv_tokens,
        "dense_attention_vs_window_kv_ratio": total_tokens / max(1, max_win_kv_tokens),
        "naive_dense_attn_scores_tb": naive_dense_attn_matrix_bytes / 1e12,
        "params": params,
        "activations": {
            "residual_fp32_gib": residual_fp32_bytes / gib,
            "q_bf16_gib": q_bytes / gib,
            "kv_bf16_gib": kv_bytes / gib,
            "gate_fp32_gib": gate_bytes / gib,
            "rope_fp32_gib": rope_bytes / gib,
            "sdpa_window_chunk_gib": (sdpa_win_kv_bytes + sdpa_win_q_bytes) / gib,
            "mlp_chunk_gib": mlp_chunk_bytes / gib,
            "peak_activation_gib": peak_act_bytes / gib,
        },
        "m5_max_128gb": weight_breakdown,
    }
