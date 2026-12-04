# Copyright (c) 2026 SandAI / MAGI-2 Distillation Lab.
# Apache-2.0.
"""Fixed multi-slot grouped-linear LoRA and native parameter utilities for MAGI-2.

Key improvements over ``upstream_ref/inference/train/lora.py``:
1. Fixes the ``'all'`` LoRA preset regex (``lora.py#L41``) from
   ``r"\\.mlp\\.\\w*(linear|fc)\\w*$"`` to ``r"\\.mlp\\.\\w*(linear|fc|proj)\\w*$"``
   so ``up_gate_proj`` and ``down_proj`` on multi-modality layers are matched.
2. Supports multi-slot dual-LoRA toggling (``"student"``, ``"critic"``, or ``None``
   for the frozen base teacher with zero duplicate base weights in memory).
3. Standalone grouped-linear detection that works with upstream
   ``GroupedLinearBase`` as well as duck-typed grouped-linear modules on CPU.
4. Canonical safetensors save/load (``lora.<module_path>.A``,
   ``lora.<module_path>.B``, ``native.<param_name>``) with a ``"meta"`` JSON
   header recording ``rank``, ``alpha``, ``preset``, ``router_bias_source``,
   and ``distill_mode``.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import math
import re
from typing import Iterable

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

UPSTREAM_BUGGY_ALL_PATTERNS = [
    r"\.attention\.linear_\w+$",
    r"\.mlp\.\w*(linear|fc)\w*$",
]

LORA_PRESETS: dict[str, list[str]] = {
    "attn": [r"\.attention\.linear_(qkv|proj)$"],
    "attn+mlp": [
        r"\.attention\.linear_(qkv|proj)$",
        r"\.mlp\.(split_linear|merge_linear)$",
        r"\.mlp\.(shared_expert|modality_specific_shared_expert)_fc[12]$",
        r"\.mlp\.(up_gate_proj|down_proj)$",
    ],
    "all": [
        r"\.attention\.linear_\w+$",
        r"\.mlp\.\w*(linear|fc|proj)\w*$",
    ],
}

NATIVE_GROUPS: dict[str, list[str]] = {
    "router": [r"\.moe_mlp\.(?:router\.)?gate$"],
    "sinks": [r"\.attention\.sinks$"],
    "norms": [
        r"\.(pre_norm|q_norm|k_norm|mhc_norm)\.weight$",
        r"post_adapter\.final_norm_\w+\.weight$",
    ],
    "mhc": [r"\.mhc_(alpha|bias|phi_fused)_\w+$"],
    "adapters": [r"^(pre_adapter|post_adapter)\.\w+\.(weight|bias)$"],
}


def _resolve_upstream_grouped_linear():
    try:
        from inference.model.magi2_preview import GroupedLinearBase  # type: ignore

        return GroupedLinearBase
    except Exception:
        return None


def is_grouped_linear(module: nn.Module) -> bool:
    """Return True if ``module`` is an upstream or duck-typed GroupedLinearBase."""
    upstream_cls = _resolve_upstream_grouped_linear()
    if upstream_cls is not None and isinstance(module, upstream_cls):
        return True
    if not (
        hasattr(module, "weight")
        and hasattr(module, "in_features")
        and hasattr(module, "out_features")
        and (hasattr(module, "num_experts") or hasattr(module, "groups"))
    ):
        return False
    weight = getattr(module, "weight")
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return False
    groups = int(getattr(module, "num_experts", getattr(module, "groups", 1)))
    out_f = int(module.out_features)
    in_f = int(module.in_features)
    return weight.shape == (groups * out_f, in_f)


def _group_count(module: nn.Module) -> int:
    return int(getattr(module, "num_experts", getattr(module, "groups", 1)))


def _matches(name: str, patterns: Iterable[str]) -> bool:
    return any(re.search(p, name) for p in patterns)


def _resolve_patterns(preset_or_regex: str) -> list[str]:
    if preset_or_regex in LORA_PRESETS:
        return LORA_PRESETS[preset_or_regex]
    return [preset_or_regex]


class _LoRASlot(nn.Module):
    """Single low-rank adapter slot ``B @ A`` for one grouped linear module."""

    def __init__(
        self,
        groups: int,
        out_features: int,
        in_features: int,
        rank: int,
        alpha: float,
    ) -> None:
        super().__init__()
        self.groups = int(groups)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank
        self.lora_A = nn.Parameter(
            torch.empty(self.groups, self.rank, self.in_features, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(self.groups, self.out_features, self.rank, dtype=torch.float32)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for g in range(self.groups):
            nn.init.kaiming_uniform_(self.lora_A[g], a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def delta(self) -> torch.Tensor:
        return torch.bmm(self.lora_B, self.lora_A) * self.scale


class MultiSlotLoRAParametrization(nn.Module):
    """Parametrization holding named LoRA slots (e.g. ``student``, ``critic``).

    Setting ``active_slot = None`` (or ``enabled = False``) bypasses all LoRA
    deltas and returns the frozen base weight untouched (zero duplicate base
    weight memory for the frozen teacher).
    """

    def __init__(
        self,
        groups: int,
        out_features: int,
        in_features: int,
        rank: int,
        alpha: float,
        slots: Iterable[str] = ("student",),
        active_slot: str | None = "student",
    ) -> None:
        super().__init__()
        slot_names = tuple(slots)
        if not slot_names:
            raise ValueError("MultiSlotLoRAParametrization requires at least one slot")
        self.groups = int(groups)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.slots = nn.ModuleDict(
            {
                name: _LoRASlot(
                    self.groups,
                    self.out_features,
                    self.in_features,
                    self.rank,
                    self.alpha,
                )
                for name in slot_names
            }
        )
        self.enabled: bool = True
        self._active_slot: str | None = None
        self.active_slot = active_slot

    @property
    def active_slot(self) -> str | None:
        return self._active_slot

    @active_slot.setter
    def active_slot(self, value: str | None) -> None:
        if value is not None and value not in self.slots:
            raise KeyError(
                f"Unknown LoRA slot {value!r}; available slots: {list(self.slots.keys())}"
            )
        self._active_slot = value

    def slot(self, name: str | None = None) -> _LoRASlot:
        key = name if name is not None else (self._active_slot or next(iter(self.slots.keys())))
        return self.slots[key]  # type: ignore[return-value]

    @property
    def lora_A(self) -> nn.Parameter:
        return self.slot().lora_A

    @property
    def lora_B(self) -> nn.Parameter:
        return self.slot().lora_B

    @property
    def scale(self) -> float:
        return self.slot().scale

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self._active_slot is None:
            return weight
        slot_mod = self.slots[self._active_slot]
        delta = slot_mod.delta().reshape(weight.shape)
        return weight + delta.to(device=weight.device, dtype=weight.dtype)


def find_lora_targets(
    model: nn.Module,
    preset: str = "all",
    layers: range | list[int] | set[int] | None = None,
) -> list[tuple[str, nn.Module]]:
    """Return ``(module_name, module)`` pairs matching ``preset`` and ``layers``."""
    patterns = _resolve_patterns(preset)
    wanted = None if layers is None else set(layers)
    matched: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if not is_grouped_linear(module) or not _matches("." + name, patterns):
            continue
        if wanted is not None:
            m = re.search(r"layers\.(\d+)\.", name)
            if m is None or int(m.group(1)) not in wanted:
                continue
        matched.append((name, module))
    return matched


def add_lora(
    model: nn.Module,
    preset: str = "all",
    rank: int = 16,
    alpha: float | None = None,
    layers: range | list[int] | set[int] | None = None,
    slots: Iterable[str] = ("student",),
    active_slot: str | None = "student",
) -> dict[str, MultiSlotLoRAParametrization]:
    """Attach multi-slot LoRA to every grouped linear module matching ``preset``."""
    alpha_val = float(rank) if alpha is None else float(alpha)
    adapters: dict[str, MultiSlotLoRAParametrization] = {}
    for name, module in find_lora_targets(model, preset=preset, layers=layers):
        groups = _group_count(module)
        adapter = MultiSlotLoRAParametrization(
            groups=groups,
            out_features=int(module.out_features),
            in_features=int(module.in_features),
            rank=rank,
            alpha=alpha_val,
            slots=slots,
            active_slot=active_slot,
        )
        adapter.to(module.weight.device)
        parametrize.register_parametrization(module, "weight", adapter)
        module.parametrizations.weight.original.requires_grad_(False)
        adapters[name] = adapter
    return adapters


def set_active_slot(
    adapters: dict[str, MultiSlotLoRAParametrization],
    slot: str | None,
) -> None:
    """Switch all adapters to ``slot`` (or ``None`` for frozen base teacher)."""
    for adapter in adapters.values():
        adapter.active_slot = slot


@contextmanager
def use_lora_slot(
    adapters: dict[str, MultiSlotLoRAParametrization],
    slot: str | None,
):
    """Temporarily activate ``slot`` (or ``None`` for teacher) and restore prior state."""
    prev = {name: adapter.active_slot for name, adapter in adapters.items()}
    set_active_slot(adapters, slot)
    try:
        yield
    finally:
        for name, adapter in adapters.items():
            adapter.active_slot = prev[name]


def slot_parameters(
    adapters: dict[str, MultiSlotLoRAParametrization],
    slot: str = "student",
) -> list[nn.Parameter]:
    """Return ``[lora_A, lora_B, ...]`` parameters belonging to ``slot``."""
    params: list[nn.Parameter] = []
    for adapter in adapters.values():
        slot_mod = adapter.slot(slot)
        params.append(slot_mod.lora_A)
        params.append(slot_mod.lora_B)
    return params


def set_slot_requires_grad(
    adapters: dict[str, MultiSlotLoRAParametrization],
    slot: str,
    requires_grad: bool,
) -> None:
    """Toggle ``requires_grad`` on a specific LoRA slot across all adapters."""
    for p in slot_parameters(adapters, slot):
        p.requires_grad_(requires_grad)


def enable_native(model: nn.Module, groups: Iterable[str]) -> dict[str, nn.Parameter]:
    """Make named native parameter groups trainable, promoting bf16/fp16 -> fp32."""
    group_list = list(groups)
    for g in group_list:
        if g not in NATIVE_GROUPS:
            raise KeyError(f"Unknown native group {g!r}; expected one of {list(NATIVE_GROUPS)}")
    patterns = [p for g in group_list for p in NATIVE_GROUPS[g]]
    out: dict[str, nn.Parameter] = {}
    for name, param in model.named_parameters():
        if "parametrizations" in name:
            continue
        match_name = name if name.startswith(("pre_adapter.", "post_adapter.")) else "." + name
        if not _matches(match_name, patterns):
            continue
        if not param.is_floating_point():
            continue
        if param.dtype != torch.float32:
            param.data = param.data.float()
        param.requires_grad_(True)
        out[name] = param
    return out


def trainable_state(
    adapters: dict[str, MultiSlotLoRAParametrization],
    native: dict[str, nn.Parameter],
    slot: str = "student",
) -> dict[str, torch.Tensor]:
    """Collect canonical CPU FP32 tensors for one LoRA slot and native parameters."""
    state: dict[str, torch.Tensor] = {}
    for name, adapter in adapters.items():
        slot_mod = adapter.slot(slot)
        state[f"lora.{name}.A"] = slot_mod.lora_A.detach().to(device="cpu", dtype=torch.float32)
        state[f"lora.{name}.B"] = slot_mod.lora_B.detach().to(device="cpu", dtype=torch.float32)
    for name, param in native.items():
        state[f"native.{name}"] = param.detach().to(device="cpu", dtype=torch.float32)
    return state


def build_adapter_header(meta: dict) -> dict[str, str]:
    """Build safetensors header containing canonical ``meta`` JSON + flat keys."""
    canonical = {
        "rank": meta.get("rank", 16),
        "alpha": meta.get("alpha", meta.get("rank", 16)),
        "preset": meta.get("preset", meta.get("lora", "all")),
        "router_bias_source": meta.get("router_bias_source", "ema"),
        "distill_mode": meta.get("distill_mode", "rcm"),
    }
    for k, v in meta.items():
        if k not in canonical:
            canonical[k] = v

    header = {
        k: (v if isinstance(v, str) else json.dumps(v))
        for k, v in canonical.items()
    }
    header["format"] = "magi2-adapter-v1"
    header["meta"] = json.dumps(canonical)
    return header


def save_adapter(
    path: str,
    adapters: dict[str, MultiSlotLoRAParametrization],
    native: dict[str, nn.Parameter],
    meta: dict,
    slot: str = "student",
) -> None:
    """Save canonical ``lora.<mod>.A/B`` + ``native.<param>`` safetensors checkpoint."""
    from safetensors.torch import save_file

    header = build_adapter_header(meta)
    save_file(trainable_state(adapters, native, slot=slot), path, metadata=header)


def parse_adapter_metadata(raw_meta: dict[str, str] | None) -> dict:
    """Decode metadata saved by ``save_adapter`` or ``export_ema_safetensors``."""
    raw = raw_meta or {}
    parsed: dict = {}
    if "meta" in raw:
        parsed.update(json.loads(raw["meta"]))
    for k, v in raw.items():
        if k in ("meta", "format"):
            continue
        if k not in parsed:
            try:
                parsed[k] = json.loads(v)
            except Exception:
                parsed[k] = v
    if "format" in raw:
        parsed["format"] = raw["format"]
    return parsed


def load_adapter(
    model: nn.Module,
    path: str,
    slot: str = "student",
    slots: Iterable[str] | None = None,
    active_slot: str | None = None,
) -> dict:
    """Attach or populate a saved canonical adapter onto ``model``."""
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        raw_meta = f.metadata() or {}
        tensors = {k: f.get_tensor(k) for k in f.keys()}

    meta = parse_adapter_metadata(raw_meta)
    rank = int(meta["rank"])
    alpha = float(meta["alpha"])
    slot_tuple = tuple(slots) if slots is not None else (slot,)
    if slot not in slot_tuple:
        slot_tuple = (slot, *slot_tuple)
    target_active = slot if active_slot is None else active_slot

    modules = dict(model.named_modules())
    params = dict(model.named_parameters())
    names = sorted({k[len("lora.") : -2] for k in tensors if k.startswith("lora.") and k.endswith(".A")})
    for name in names:
        module = modules[name]
        if parametrize.is_parametrized(module, "weight"):
            adapter = module.parametrizations.weight[0]
            if not isinstance(adapter, MultiSlotLoRAParametrization):
                raise TypeError(f"Existing parametrization on {name} is not MultiSlotLoRAParametrization")
        else:
            adapter = MultiSlotLoRAParametrization(
                groups=_group_count(module),
                out_features=int(module.out_features),
                in_features=int(module.in_features),
                rank=rank,
                alpha=alpha,
                slots=slot_tuple,
                active_slot=target_active,
            )
            adapter.to(module.weight.device)
            parametrize.register_parametrization(module, "weight", adapter)
            module.parametrizations.weight.original.requires_grad_(False)
        slot_mod = adapter.slot(slot)
        slot_mod.lora_A.data.copy_(tensors[f"lora.{name}.A"].to(device=slot_mod.lora_A.device, dtype=torch.float32))
        slot_mod.lora_B.data.copy_(tensors[f"lora.{name}.B"].to(device=slot_mod.lora_B.device, dtype=torch.float32))

    for key, value in tensors.items():
        if key.startswith("native."):
            param = params[key[len("native.") :]]
            param.data = value.to(device=param.device, dtype=torch.float32)

    return meta
