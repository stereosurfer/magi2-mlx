"""MAGI-2 MLX acceleration & adapter extensions (LoRA runtime + self-block-sparse SDPA)."""
from __future__ import annotations

from .lora_mlx import (
    AppliedAdapterHandle,
    LoRAAdapterData,
    apply_adapter,
    load_adapter_safetensors,
    resolve_target,
)
from .self_block_sparse import (
    SelfBlockSparseKVSelector,
    SelfBlockSparseProfile,
    StepAwareSparseSchedule,
    self_block_sparse_sdpa,
)

__all__ = [
    "AppliedAdapterHandle",
    "LoRAAdapterData",
    "SelfBlockSparseKVSelector",
    "SelfBlockSparseProfile",
    "StepAwareSparseSchedule",
    "apply_adapter",
    "load_adapter_safetensors",
    "resolve_target",
    "self_block_sparse_sdpa",
]
