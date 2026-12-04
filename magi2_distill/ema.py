# Copyright (c) 2026 SandAI / MAGI-2 Distillation Lab.
# Apache-2.0.
"""Exponential Moving Average (EMA) shadow tracker for MAGI-2 LoRA & native weights."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Mapping

import torch
import torch.nn as nn

from .lora_fixed import (
    MultiSlotLoRAParametrization,
    build_adapter_header,
)


class EMALoRATracker:
    """Maintains FP32 EMA shadow tensors for trainable LoRA and native parameters.

    Shadow keys use the canonical safetensors naming convention:
    ``lora.<module_path>.A``, ``lora.<module_path>.B``, and ``native.<param_name>``.
    """

    def __init__(
        self,
        adapters: Mapping[str, MultiSlotLoRAParametrization],
        native: Mapping[str, nn.Parameter],
        decay: float = 0.9995,
        slot: str = "student",
        warmup_divisor: float = 10.0,
        min_decay: float = 0.0,
        device: torch.device | str | None = None,
    ) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        if warmup_divisor <= 0.0:
            raise ValueError(f"warmup_divisor must be > 0, got {warmup_divisor}")
        self.decay = float(decay)
        self.slot = slot
        self.warmup_divisor = float(warmup_divisor)
        self.min_decay = float(min_decay)
        self.step = 0
        self._live_params: dict[str, nn.Parameter] = {}
        self.shadows: dict[str, torch.Tensor] = {}

        for mod_name, adapter in adapters.items():
            slot_mod = adapter.slot(slot)
            self._register(f"lora.{mod_name}.A", slot_mod.lora_A, device)
            self._register(f"lora.{mod_name}.B", slot_mod.lora_B, device)
        for param_name, param in native.items():
            self._register(f"native.{param_name}", param, device)

    def _register(
        self,
        key: str,
        param: nn.Parameter,
        device: torch.device | str | None,
    ) -> None:
        target_dev = param.device if device is None else torch.device(device)
        self._live_params[key] = param
        self.shadows[key] = param.detach().to(device=target_dev, dtype=torch.float32).clone()

    def decay_for_step(self, step: int) -> float:
        warmed = (1.0 + float(step)) / (self.warmup_divisor + float(step))
        return min(self.decay, max(self.min_decay, warmed))

    @property
    def current_decay(self) -> float:
        return self.decay_for_step(max(0, self.step - 1))

    @torch.no_grad()
    def update(self, step: int | None = None) -> float:
        """Update FP32 EMA shadows from the current live trainable parameters."""
        if step is None:
            cur_step = self.step
            self.step += 1
        else:
            cur_step = int(step)
            self.step = cur_step + 1

        d = self.decay_for_step(cur_step)
        one_minus_d = 1.0 - d
        for key, param in self._live_params.items():
            shadow = self.shadows[key]
            src = param.detach().to(device=shadow.device, dtype=torch.float32)
            shadow.mul_(d).add_(src, alpha=one_minus_d)
        return d

    @contextmanager
    def apply_shadow(self):
        """Temporarily swap EMA shadows into live parameters (for eval/teacher)."""
        backup: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for key, param in self._live_params.items():
                backup[key] = param.detach().clone()
                shadow = self.shadows[key]
                param.data.copy_(shadow.to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for key, param in self._live_params.items():
                    param.data.copy_(backup[key])

    def state_dict(self) -> dict:
        return {
            "step": self.step,
            "decay": self.decay,
            "warmup_divisor": self.warmup_divisor,
            "min_decay": self.min_decay,
            "slot": self.slot,
            "shadows": {k: v.detach().cpu().clone() for k, v in self.shadows.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.step = int(state["step"])
        self.decay = float(state.get("decay", self.decay))
        self.warmup_divisor = float(state.get("warmup_divisor", self.warmup_divisor))
        self.min_decay = float(state.get("min_decay", self.min_decay))
        saved_shadows = state["shadows"]
        missing = [k for k in self.shadows if k not in saved_shadows]
        if missing:
            raise KeyError(f"EMA state_dict missing keys: {missing[:5]}")
        with torch.no_grad():
            for key, shadow in self.shadows.items():
                shadow.copy_(saved_shadows[key].to(device=shadow.device, dtype=torch.float32))

    def export_ema_safetensors(self, path: str, meta: dict) -> None:
        """Export EMA shadow weights in canonical ``magi2-adapter-v1`` safetensors format."""
        from safetensors.torch import save_file

        tensors = {
            key: shadow.detach().to(device="cpu", dtype=torch.float32)
            for key, shadow in self.shadows.items()
        }
        full_meta = {
            **meta,
            "ema_step": self.step,
            "ema_decay": self.decay,
            "router_bias_source": meta.get("router_bias_source", "ema"),
        }
        save_file(tensors, path, metadata=build_adapter_header(full_meta))
