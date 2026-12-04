"""MAGI-2 Preview hyperparameters and token layout configuration for MLX."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class TokenLayout:
    """3D video + audio + text multimodal token layout for a target resolution."""

    name: str
    width: int
    height: int
    num_frames_lat: int
    lat_h: int
    lat_w: int
    num_audio_tokens: int = 250
    block_grid: tuple[int, int, int] = (2, 4, 4)

    @property
    def num_video_tokens(self) -> int:
        return self.num_frames_lat * self.lat_h * self.lat_w

    @property
    def num_video_blocks(self) -> int:
        bt, bh, bw = self.block_grid
        return (self.num_frames_lat // bt) * (self.lat_h // bh) * (self.lat_w // bw)

    @property
    def tokens_per_block(self) -> int:
        bt, bh, bw = self.block_grid
        return bt * bh * bw

    def total_tokens(self, num_text_tokens: int) -> int:
        return self.num_video_tokens + self.num_audio_tokens + num_text_tokens

    def modality_slices(self, num_text_tokens: int) -> dict[str, slice]:
        v_end = self.num_video_tokens
        a_end = v_end + self.num_audio_tokens
        t_end = a_end + num_text_tokens
        return {
            "video": slice(0, v_end),
            "audio": slice(v_end, a_end),
            "text": slice(a_end, t_end),
        }


LAYOUT_272P = TokenLayout(
    name="272p",
    width=448,
    height=256,
    num_frames_lat=32,
    lat_h=16,
    lat_w=28,
    num_audio_tokens=250,
    block_grid=(2, 4, 4),
)

LAYOUT_540P = TokenLayout(
    name="540p",
    width=896,
    height=512,
    num_frames_lat=32,
    lat_h=32,
    lat_w=56,
    num_audio_tokens=250,
    block_grid=(2, 4, 4),
)


@dataclass(frozen=True)
class Magi2Config:
    """MAGI-2 Preview (40-layer hybrid Dense + Multi-Head Latent MoE) config.

    Notes on MoE expert count:
      - In the full 114B MAGI-2 Preview checkpoint, each of the 36 MoE layers has
        ``moe_num_heads=12`` heads of width ``moe_head_dim=256`` with
        ``moe_experts_per_head=256`` (3,072 experts/layer total) and ``top_k=6``.
      - For lightweight single-layer smoke tests (< 6 GiB peak memory),
        ``Magi2Config.smoke_test()`` sets ``moe_experts_per_head=64``.
    """

    # Transformer backbone
    num_layers: int = 40
    dense_layer_indices: tuple[int, ...] = (0, 1, 38, 39)
    num_heads: int = 24
    head_dim: int = 128
    dim: int = 3072
    dense_intermediate_dim: int = 8192
    rms_norm_eps: float = 1e-6
    rope_dim: int = 96
    rope_theta: float = 10000.0

    # Multi-Head Latent MoE
    moe_num_heads: int = 12
    moe_head_dim: int = 256
    moe_experts_per_head: int = 256
    moe_expert_dim: int = 1280
    moe_top_k: int = 6
    moe_routing_scale: float = 4.9
    shared_expert_dim: int = 1280
    nvfp4_group_size: int = 16
    moe_chunk_tokens: int = 8192

    # Multi-Hyper-Connection (mHC)
    n_mhc: int = 4
    sinkhorn_iters: int = 20

    # Modalities
    text_dim: int = 5120
    video_latent_channels: int = 48
    audio_latent_channels: int = 64

    # Sampler / CFG defaults (verified vs step0_golden_ref)
    num_train_timesteps: int = 1000
    default_num_steps: int = 100
    flow_shift: float = 7.0
    video_cfg_scale: float = 5.0
    audio_cfg_scale: float = 7.0
    cfg_rescale: float = 0.0

    # Token layouts
    layouts: dict[str, TokenLayout] = field(
        default_factory=lambda: {"272p": LAYOUT_272P, "540p": LAYOUT_540P}
    )

    @property
    def num_dense_layers(self) -> int:
        return len(self.dense_layer_indices)

    @property
    def num_moe_layers(self) -> int:
        return self.num_layers - len(self.dense_layer_indices)

    @property
    def stream_dim(self) -> int:
        return self.n_mhc * self.dim

    @property
    def mhc_proj_dim(self) -> int:
        return self.n_mhc + self.n_mhc + self.n_mhc * self.n_mhc

    def is_dense_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.dense_layer_indices

    @classmethod
    def smoke_test(
        cls,
        *,
        moe_experts_per_head: int = 64,
        moe_num_heads: int = 12,
    ) -> "Magi2Config":
        """Lightweight preset keeping single-layer weights & activations well below 6 GiB."""
        return cls(
            moe_num_heads=moe_num_heads,
            moe_experts_per_head=moe_experts_per_head,
        )
