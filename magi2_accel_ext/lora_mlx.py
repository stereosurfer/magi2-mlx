"""Standalone MLX LoRA + native-parameter adapter loader and static weight merger for MAGI-2 Preview.

Supports zero-overhead static weight merging into ``Magi2PreviewModel`` (and compatible
synthetic blocks) without modifying ``magi2_mlx/model.py``, plus exact snapshot-based
``unmerge()`` (``max_abs == 0.0``) and ``set_strength()`` hot-swapping.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx


@dataclass(frozen=True)
class _TargetBinding:
    """Read/write binding to an array or module parameter inside a MAGI-2 model."""

    name: str
    getter: Callable[[], mx.array]
    setter: Callable[[mx.array], None]
    expected_ndim: int | None = None


@dataclass
class _MergedLoRAEntry:
    """Bookkeeping for a single merged LoRA weight matrix."""

    path: str
    binding: _TargetBinding
    orig_weight: mx.array
    lora_a: mx.array  # [groups, r, in] float32
    lora_b: mx.array  # [groups, out, r] float32
    base_scale: float  # alpha / rank


@dataclass
class _MergedNativeEntry:
    """Bookkeeping for a single overridden native parameter."""

    path: str
    binding: _TargetBinding
    orig_value: mx.array
    adapter_value: mx.array


@dataclass(frozen=True)
class LoRAAdapterData:
    """Parsed canonical ``magi2-adapter-v1`` safetensors payload."""

    path: str
    metadata: dict[str, Any]
    rank: int
    alpha: float
    lora_pairs: dict[str, tuple[mx.array, mx.array]]
    native_params: dict[str, mx.array]


def _decode_metadata(raw_meta: dict[str, str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not raw_meta:
        return out
    for k, v in raw_meta.items():
        if not isinstance(v, str):
            out[k] = v
            continue
        try:
            out[k] = json.loads(v)
        except (ValueError, TypeError):
            out[k] = v
    return out


def load_adapter_safetensors(path: str | Path) -> LoRAAdapterData:
    """Load canonical ``magi2-adapter-v1`` safetensors file into MLX arrays."""
    adapter_path = Path(path)
    tensors, raw_meta = mx.load(str(adapter_path), format="safetensors", return_metadata=True)
    meta = _decode_metadata(raw_meta)

    a_tensors: dict[str, mx.array] = {}
    b_tensors: dict[str, mx.array] = {}
    native_params: dict[str, mx.array] = {}

    for key, val in tensors.items():
        if key.startswith("lora.") and key.endswith(".A"):
            mod_path = key[len("lora.") : -len(".A")]
            a_tensors[mod_path] = val
        elif key.startswith("lora.") and key.endswith(".B"):
            mod_path = key[len("lora.") : -len(".B")]
            b_tensors[mod_path] = val
        elif key.startswith("native."):
            param_path = key[len("native.") :]
            native_params[param_path] = val
        else:
            raise ValueError(f"Unrecognized adapter tensor key '{key}' in {adapter_path}")

    if set(a_tensors.keys()) != set(b_tensors.keys()):
        missing_b = sorted(set(a_tensors.keys()) - set(b_tensors.keys()))
        missing_a = sorted(set(b_tensors.keys()) - set(a_tensors.keys()))
        raise ValueError(f"Mismatched LoRA A/B keys: missing_B={missing_b}, missing_A={missing_a}")

    lora_pairs: dict[str, tuple[mx.array, mx.array]] = {}
    inferred_rank: int | None = None
    for mod_path in sorted(a_tensors.keys()):
        a_arr = a_tensors[mod_path]
        b_arr = b_tensors[mod_path]
        if a_arr.ndim != 3 or b_arr.ndim != 3:
            raise ValueError(
                f"Expected 3D LoRA tensors for '{mod_path}', got A={a_arr.shape}, B={b_arr.shape}"
            )
        if a_arr.shape[0] != b_arr.shape[0] or a_arr.shape[1] != b_arr.shape[2]:
            raise ValueError(
                f"Incompatible LoRA shapes for '{mod_path}': A={a_arr.shape}, B={b_arr.shape}"
            )
        inferred_rank = int(a_arr.shape[1]) if inferred_rank is None else inferred_rank
        lora_pairs[mod_path] = (a_arr, b_arr)

    rank = int(meta["rank"]) if "rank" in meta else (inferred_rank or 16)
    alpha = float(meta["alpha"]) if "alpha" in meta else float(rank)

    return LoRAAdapterData(
        path=str(adapter_path),
        metadata=meta,
        rank=rank,
        alpha=alpha,
        lora_pairs=lora_pairs,
        native_params=native_params,
    )


def _grouped_linear_binding(name: str, mod: Any) -> _TargetBinding:
    def _getter() -> mx.array:
        return mod.weight

    def _setter(w: mx.array) -> None:
        mod.refresh_weights(w)

    return _TargetBinding(name=name, getter=_getter, setter=_setter, expected_ndim=2)


def _norm_binding(name: str, norm_mod: Any) -> _TargetBinding:
    def _getter() -> mx.array:
        return norm_mod.weight

    def _setter(w: mx.array) -> None:
        norm_mod.refresh_weights(w)

    return _TargetBinding(name=name, getter=_getter, setter=_setter, expected_ndim=1)


def _attr_binding(name: str, obj: Any, attr: str) -> _TargetBinding:
    def _getter() -> mx.array:
        return getattr(obj, attr)

    def _setter(w: mx.array) -> None:
        setattr(obj, attr, w)

    return _TargetBinding(name=name, getter=_getter, setter=_setter)


def _sinks_binding(name: str, attn: Any) -> _TargetBinding:
    def _getter() -> mx.array:
        return attn.sinks_raw

    def _setter(w: mx.array) -> None:
        target = w.reshape(attn.sinks_raw.shape) if hasattr(attn, "sinks_raw") else w
        attn.set_sinks(target)

    return _TargetBinding(name=name, getter=_getter, setter=_setter)


def _router_gate_binding(name: str, mlp: Any) -> _TargetBinding:
    def _getter() -> mx.array:
        return mlp.moe_mlp.gate_w

    def _setter(w: mx.array) -> None:
        mlp.set_router_params(gate_w=w)

    return _TargetBinding(name=name, getter=_getter, setter=_setter)


def _router_bias_binding(name: str, mlp: Any, field_name: str) -> _TargetBinding:
    def _getter() -> mx.array:
        val = getattr(mlp, field_name)
        if val is None:
            raise ValueError(f"{name}: '{field_name}' is None on target MoE MLP")
        return val

    def _setter(w: mx.array) -> None:
        mlp.set_router_params(**{field_name: w})

    return _TargetBinding(name=name, getter=_getter, setter=_setter)


def _get_layer_obj(model: Any, layer_idx: int) -> Any:
    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "block"):
        layers = getattr(model.block, "layers", None)
    if layers is None:
        raise KeyError(f"Model has no 'layers' container while resolving layer {layer_idx}")
    if isinstance(layers, dict):
        if layer_idx not in layers:
            raise KeyError(f"Layer index {layer_idx} not found in model.layers")
        return layers[layer_idx]
    return layers[layer_idx]


def _resolve_pre_adapter(pre: Any, sub: str, full_path: str) -> _TargetBinding:
    mapping = {
        "video_embedder.weight": "video_w",
        "video_embedder": "video_w",
        "video_w": "video_w",
        "video_embedder.bias": "video_b",
        "video_b": "video_b",
        "audio_embedder.weight": "audio_w",
        "audio_embedder": "audio_w",
        "audio_w": "audio_w",
        "audio_embedder.bias": "audio_b",
        "audio_b": "audio_b",
        "text_embedder.weight": "text_w",
        "text_embedder": "text_w",
        "text_w": "text_w",
        "text_embedder.bias": "text_b",
        "text_b": "text_b",
    }
    if sub in mapping:
        attr = mapping[sub]
        val = getattr(pre, attr, None)
        if val is None:
            raise ValueError(f"PreAdapter attribute '{attr}' is None for '{full_path}'")
        return _attr_binding(full_path, pre, attr)
    if sub == "rope.bands":
        return _attr_binding(full_path, pre.rope, "bands")
    raise KeyError(f"Unknown PreAdapter target '{full_path}'")


def _resolve_post_adapter(post: Any, sub: str, full_path: str) -> _TargetBinding:
    if sub in ("final_norm_video.weight", "final_norm_video"):
        return _norm_binding(full_path, post.final_norm_video)
    if sub in ("final_norm_audio.weight", "final_norm_audio"):
        return _norm_binding(full_path, post.final_norm_audio)
    mapping = {
        "final_linear_video.weight": "final_linear_video_w",
        "final_linear_video": "final_linear_video_w",
        "final_linear_video_w": "final_linear_video_w",
        "final_linear_audio.weight": "final_linear_audio_w",
        "final_linear_audio": "final_linear_audio_w",
        "final_linear_audio_w": "final_linear_audio_w",
    }
    if sub in mapping:
        return _attr_binding(full_path, post, mapping[sub])
    raise KeyError(f"Unknown PostAdapter target '{full_path}'")


def _resolve_attention(attn: Any, sub: str, full_path: str) -> _TargetBinding:
    for gl_name in ("linear_g", "linear_qkv", "linear_proj"):
        if sub in (gl_name, f"{gl_name}.weight"):
            mod = getattr(attn, gl_name)
            if hasattr(mod, "refresh_weights"):
                return _grouped_linear_binding(full_path, mod)
            return _attr_binding(full_path, mod, "weight")
    for norm_name in ("pre_norm", "q_norm", "k_norm"):
        if sub in (norm_name, f"{norm_name}.weight"):
            return _norm_binding(full_path, getattr(attn, norm_name))
    if sub == "sinks":
        if hasattr(attn, "set_sinks"):
            return _sinks_binding(full_path, attn)
        return _attr_binding(full_path, attn, "sinks")
    raise KeyError(f"Unknown attention target '{full_path}'")


def _resolve_mlp(mlp: Any, sub: str, full_path: str) -> _TargetBinding:
    if sub in ("pre_norm", "pre_norm.weight"):
        return _norm_binding(full_path, mlp.pre_norm)

    # Boundary Dense MLP (layers {0, 1, 38, 39})
    for gl_name in ("up_gate_proj", "down_proj"):
        if sub in (gl_name, f"{gl_name}.weight") and hasattr(mlp, gl_name):
            mod = getattr(mlp, gl_name)
            return _grouped_linear_binding(full_path, mod) if hasattr(mod, "refresh_weights") else _attr_binding(full_path, mod, "weight")

    # MoE MLP raw matrices (groups=1 in upstream GroupedLinearBase)
    raw_map = {
        "split_linear": "split_linear_w",
        "split_linear.weight": "split_linear_w",
        "split_linear_w": "split_linear_w",
        "merge_linear": "merge_linear_w",
        "merge_linear.weight": "merge_linear_w",
        "merge_linear_w": "merge_linear_w",
        "shared_expert_fc1": "shared_fc1_w",
        "shared_expert_fc1.weight": "shared_fc1_w",
        "shared_fc1_w": "shared_fc1_w",
        "shared_expert_fc2": "shared_fc2_w",
        "shared_expert_fc2.weight": "shared_fc2_w",
        "shared_fc2_w": "shared_fc2_w",
    }
    if sub in raw_map and hasattr(mlp, raw_map[sub]):
        return _attr_binding(full_path, mlp, raw_map[sub])

    # MoE MLP modality-specific GroupedLinears (groups=3)
    mod_map = {
        "modality_specific_shared_expert_fc1": "modality_fc1",
        "modality_specific_shared_expert_fc1.weight": "modality_fc1",
        "modality_fc1": "modality_fc1",
        "modality_specific_shared_expert_fc2": "modality_fc2",
        "modality_specific_shared_expert_fc2.weight": "modality_fc2",
        "modality_fc2": "modality_fc2",
    }
    if sub in mod_map and hasattr(mlp, mod_map[sub]):
        mod = getattr(mlp, mod_map[sub])
        return _grouped_linear_binding(full_path, mod) if hasattr(mod, "refresh_weights") else _attr_binding(full_path, mod, "weight")

    # Router gate & biases
    if sub in ("moe_mlp.gate", "router.gate", "moe_mlp.gate_w"):
        if hasattr(mlp, "set_router_params"):
            return _router_gate_binding(full_path, mlp)
    if sub in ("moe_mlp.router.expert_bias", "router.expert_bias", "expert_bias_raw"):
        return _router_bias_binding(full_path, mlp, "expert_bias_raw")
    if sub in ("moe_mlp.router.expert_bias_ema", "router.expert_bias_ema", "expert_bias_ema"):
        return _router_bias_binding(full_path, mlp, "expert_bias_ema")

    raise KeyError(f"Unknown MLP target '{full_path}'")


def _resolve_mhc(layer: Any, sub: str, full_path: str) -> _TargetBinding:
    if sub in ("mhc_norm", "mhc_norm.weight"):
        return _norm_binding(full_path, layer.mhc_norm)

    for branch in ("attn", "mlp"):
        handler = getattr(layer, f"mhc_{branch}")
        upstream_map = {
            f"mhc_alpha_pre_{branch}": "alpha_pre",
            f"mhc_alpha_post_{branch}": "alpha_post",
            f"mhc_alpha_res_{branch}": "alpha_res",
            f"mhc_bias_pre_{branch}": "bias_pre",
            f"mhc_bias_post_{branch}": "bias_post",
            f"mhc_bias_res_{branch}": "bias_res",
            f"mhc_phi_fused_{branch}": "phi",
            f"mhc_{branch}.alpha_pre": "alpha_pre",
            f"mhc_{branch}.alpha_post": "alpha_post",
            f"mhc_{branch}.alpha_res": "alpha_res",
            f"mhc_{branch}.bias_pre": "bias_pre",
            f"mhc_{branch}.bias_post": "bias_post",
            f"mhc_{branch}.bias_res": "bias_res",
            f"mhc_{branch}.phi": "phi",
        }
        if sub in upstream_map:
            return _attr_binding(full_path, handler, upstream_map[sub])

    raise KeyError(f"Unknown mHC target '{full_path}'")


def resolve_target(model: Any, path: str) -> _TargetBinding:
    """Resolve an upstream PyTorch OR native MLX module/parameter path onto ``model``."""
    norm_path = path[len("block.") :] if path.startswith("block.") else path

    if norm_path.startswith("pre_adapter."):
        return _resolve_pre_adapter(model.pre_adapter, norm_path[len("pre_adapter.") :], path)
    if norm_path.startswith("post_adapter."):
        return _resolve_post_adapter(model.post_adapter, norm_path[len("post_adapter.") :], path)

    if norm_path.startswith("layers."):
        rest = norm_path[len("layers.") :]
        idx_str, _, sub = rest.partition(".")
        layer = _get_layer_obj(model, int(idx_str))
        if sub.startswith("attention."):
            return _resolve_attention(layer.attention, sub[len("attention.") :], path)
        if sub.startswith("mlp."):
            return _resolve_mlp(layer.mlp, sub[len("mlp.") :], path)
        if sub.startswith("mhc"):
            return _resolve_mhc(layer, sub, path)
        raise KeyError(f"Unsupported layer subpath '{sub}' in '{path}'")

    # Single-block or standalone attention/mlp fallback
    if norm_path.startswith("attention.") and hasattr(model, "attention"):
        return _resolve_attention(model.attention, norm_path[len("attention.") :], path)
    if norm_path.startswith("mlp.") and hasattr(model, "mlp"):
        return _resolve_mlp(model.mlp, norm_path[len("mlp.") :], path)
    if norm_path.startswith("mhc") and hasattr(model, "mhc_attn"):
        return _resolve_mhc(model, norm_path, path)

    # Generic GroupedLinear / attribute traversal fallback for minimal synthetic harnesses
    cur = model
    parts = norm_path.split(".")
    for part in parts[:-1]:
        if part.isdigit() and isinstance(cur, (dict, list, tuple)):
            cur = cur[int(part)]
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            cur = getattr(cur, part)
    leaf = parts[-1]
    target = cur[leaf] if isinstance(cur, dict) else getattr(cur, leaf)
    if hasattr(target, "refresh_weights") and hasattr(target, "weight"):
        return _grouped_linear_binding(path, target)
    return _attr_binding(path, cur, leaf)


def _compute_lora_merged_weight(
    orig: mx.array,
    lora_a: mx.array,
    lora_b: mx.array,
    eff_scale: float,
) -> mx.array:
    """Compute ``orig + (eff_scale * (B @ A)).astype(orig.dtype)`` matching PyTorch LoRA.

    Uses ``stream=mx.cpu`` for the one-time low-rank ``B @ A`` product so M5 GPU NAX
    mantissa truncation does not introduce ~1e-3 error into fp32 merged weights.
    """
    delta = mx.matmul(
        lora_b.astype(mx.float32), lora_a.astype(mx.float32), stream=mx.cpu
    ) * float(eff_scale)
    delta_reshaped = delta.reshape(orig.shape).astype(orig.dtype)
    return orig + delta_reshaped


class AppliedAdapterHandle:
    """Handle to a statically merged LoRA + native adapter enabling exact unmerge & strength control."""

    def __init__(
        self,
        *,
        adapter_data: LoRAAdapterData,
        lora_entries: list[_MergedLoRAEntry],
        native_entries: list[_MergedNativeEntry],
        alpha_scale: float,
        native_blend: float = 1.0,
        retain_base_snapshot: bool = True,
        lora_target_count: int | None = None,
        native_target_count: int | None = None,
    ) -> None:
        self.adapter_data = adapter_data
        self._lora_entries = lora_entries
        self._native_entries = native_entries
        self.alpha_scale = float(alpha_scale)
        self.native_blend = float(native_blend)
        self.retain_base_snapshot = bool(retain_base_snapshot)
        self._lora_target_count = len(lora_entries) if lora_target_count is None else int(lora_target_count)
        self._native_target_count = len(native_entries) if native_target_count is None else int(native_target_count)
        self.is_merged = True

    def set_strength(
        self,
        alpha_scale: float,
        *,
        native_blend: float | None = None,
    ) -> None:
        """Re-apply LoRA deltas at ``alpha_scale`` from saved base snapshots without drift."""
        if not self.retain_base_snapshot:
            raise RuntimeError(
                "Cannot call set_strength() when retain_base_snapshot=False (in-place low-RAM merge)."
            )
        self.alpha_scale = float(alpha_scale)
        if native_blend is not None:
            self.native_blend = float(native_blend)

        for idx, entry in enumerate(self._lora_entries):
            eff_scale = self.alpha_scale * entry.base_scale
            if eff_scale == 0.0:
                merged = entry.orig_weight
            else:
                merged = _compute_lora_merged_weight(
                    entry.orig_weight, entry.lora_a, entry.lora_b, eff_scale
                )
            entry.binding.setter(merged)
            mx.eval(entry.binding.getter())
            del merged
            if (idx + 1) % 16 == 0:
                mx.clear_cache()

        for idx, entry in enumerate(self._native_entries):
            b = self.native_blend
            if b <= 0.0:
                val = entry.orig_value
            elif b >= 1.0:
                val = entry.adapter_value.reshape(entry.orig_value.shape).astype(entry.orig_value.dtype)
            else:
                tgt = entry.adapter_value.reshape(entry.orig_value.shape).astype(mx.float32)
                val = ((1.0 - b) * entry.orig_value.astype(mx.float32) + b * tgt).astype(
                    entry.orig_value.dtype
                )
            entry.binding.setter(val)
            mx.eval(entry.binding.getter())
            del val
            if (idx + 1) % 64 == 0:
                mx.clear_cache()

        mx.clear_cache()
        self.is_merged = True

    def unmerge(self) -> None:
        """Restore every modified parameter to its exact saved base snapshot (``max_abs == 0.0``)."""
        if not self.is_merged:
            return
        if not self.retain_base_snapshot:
            raise RuntimeError(
                "Cannot call unmerge() when retain_base_snapshot=False (in-place low-RAM merge)."
            )
        for idx, entry in enumerate(self._lora_entries):
            entry.binding.setter(entry.orig_weight)
            mx.eval(entry.binding.getter())
            if (idx + 1) % 32 == 0:
                mx.clear_cache()
        for entry in self._native_entries:
            entry.binding.setter(entry.orig_value)
            mx.eval(entry.binding.getter())
        mx.clear_cache()
        self.is_merged = False

    def merge(
        self,
        alpha_scale: float | None = None,
        *,
        native_blend: float | None = None,
    ) -> None:
        """Re-apply the adapter after ``unmerge()``."""
        scale = self.alpha_scale if alpha_scale is None else float(alpha_scale)
        self.set_strength(scale, native_blend=native_blend)

    def summary(self) -> dict[str, Any]:
        return {
            "path": self.adapter_data.path,
            "format": self.adapter_data.metadata.get("format", "unknown"),
            "rank": self.adapter_data.rank,
            "alpha": self.adapter_data.alpha,
            "alpha_scale": self.alpha_scale,
            "native_blend": self.native_blend,
            "lora_targets": self._lora_target_count,
            "native_targets": self._native_target_count,
            "retain_base_snapshot": self.retain_base_snapshot,
            "is_merged": self.is_merged,
        }


def apply_adapter(
    model: Any,
    safetensors_path: str | Path,
    *,
    alpha_scale: float = 1.0,
    native_blend: float = 1.0,
    strict: bool = True,
    retain_base_snapshot: bool = True,
) -> AppliedAdapterHandle:
    """Load canonical ``magi2-adapter-v1`` safetensors and statically merge into ``model``.

    Parameters
    ----------
    model:
        A ``Magi2PreviewModel`` (or compatible synthetic block/model).
    safetensors_path:
        Path to canonical adapter ``.safetensors`` file.
    alpha_scale:
        Runtime LoRA strength multiplier (``1.0`` matches training ``alpha / r``).
    native_blend:
        Blend factor for native parameter overrides (``1.0`` replaces, ``0.0`` keeps base).
    strict:
        If ``True``, raise if any adapter key cannot be resolved onto ``model``.
    retain_base_snapshot:
        If ``True`` (default), keep base-weight snapshots so ``unmerge()`` and
        ``set_strength()`` remain available. Set ``False`` for full 40-layer
        inference to merge in-place tensor-by-tensor with near-zero extra RAM
        (avoids retaining ~13 GiB of duplicate BF16 base weights).
    """
    data = load_adapter_safetensors(safetensors_path)
    base_scale = float(data.alpha) / float(max(1, data.rank))

    if not retain_base_snapshot:
        eff_scale = float(alpha_scale) * base_scale
        lora_count = 0
        for idx, (mod_path, (lora_a, lora_b)) in enumerate(data.lora_pairs.items()):
            try:
                binding = resolve_target(model, mod_path)
            except (KeyError, AttributeError, IndexError, ValueError):
                if strict:
                    raise
                continue
            orig = binding.getter()
            expected_elems = int(lora_b.shape[0]) * int(lora_b.shape[1]) * int(lora_a.shape[2])
            actual_elems = 1
            for d in orig.shape:
                actual_elems *= int(d)
            if expected_elems != actual_elems:
                raise ValueError(
                    f"LoRA shape mismatch for '{mod_path}': A={lora_a.shape}, B={lora_b.shape} "
                    f"({expected_elems} elems) vs target {orig.shape} ({actual_elems} elems)"
                )
            if eff_scale != 0.0:
                merged = _compute_lora_merged_weight(
                    orig, lora_a.astype(mx.float32), lora_b.astype(mx.float32), eff_scale
                )
                binding.setter(merged)
                mx.eval(binding.getter())
                del merged
            del orig
            lora_count += 1
            if (idx + 1) % 16 == 0:
                mx.clear_cache()

        b = float(native_blend)
        native_count = 0
        for idx, (param_path, val) in enumerate(data.native_params.items()):
            try:
                binding = resolve_target(model, param_path)
            except (KeyError, AttributeError, IndexError, ValueError):
                if strict:
                    raise
                continue
            orig = binding.getter()
            if val.size != orig.size:
                raise ValueError(
                    f"Native parameter size mismatch for '{param_path}': "
                    f"adapter={val.shape} vs target={orig.shape}"
                )
            if b > 0.0:
                if b >= 1.0:
                    new_val = val.reshape(orig.shape).astype(orig.dtype)
                else:
                    tgt = val.reshape(orig.shape).astype(mx.float32)
                    new_val = ((1.0 - b) * orig.astype(mx.float32) + b * tgt).astype(orig.dtype)
                binding.setter(new_val)
                mx.eval(binding.getter())
                del new_val
            del orig
            native_count += 1
            if (idx + 1) % 64 == 0:
                mx.clear_cache()

        # Drop raw loaded adapter tensors from memory immediately after in-place merge
        slim_data = LoRAAdapterData(
            path=data.path,
            metadata=data.metadata,
            rank=data.rank,
            alpha=data.alpha,
            lora_pairs={},
            native_params={},
        )
        del data
        mx.clear_cache()
        gc.collect()
        return AppliedAdapterHandle(
            adapter_data=slim_data,
            lora_entries=[],
            native_entries=[],
            alpha_scale=alpha_scale,
            native_blend=native_blend,
            retain_base_snapshot=False,
            lora_target_count=lora_count,
            native_target_count=native_count,
        )

    lora_entries: list[_MergedLoRAEntry] = []
    for mod_path, (lora_a, lora_b) in data.lora_pairs.items():
        try:
            binding = resolve_target(model, mod_path)
        except (KeyError, AttributeError, IndexError, ValueError):
            if strict:
                raise
            continue
        orig = binding.getter()
        mx.eval(orig)
        expected_elems = int(lora_b.shape[0]) * int(lora_b.shape[1]) * int(lora_a.shape[2])
        actual_elems = 1
        for d in orig.shape:
            actual_elems *= int(d)
        if expected_elems != actual_elems:
            raise ValueError(
                f"LoRA shape mismatch for '{mod_path}': A={lora_a.shape}, B={lora_b.shape} "
                f"({expected_elems} elems) vs target {orig.shape} ({actual_elems} elems)"
            )
        lora_entries.append(
            _MergedLoRAEntry(
                path=mod_path,
                binding=binding,
                orig_weight=orig,
                lora_a=lora_a.astype(mx.float32),
                lora_b=lora_b.astype(mx.float32),
                base_scale=base_scale,
            )
        )

    native_entries: list[_MergedNativeEntry] = []
    for param_path, val in data.native_params.items():
        try:
            binding = resolve_target(model, param_path)
        except (KeyError, AttributeError, IndexError, ValueError):
            if strict:
                raise
            continue
        orig = binding.getter()
        mx.eval(orig)
        if val.size != orig.size:
            raise ValueError(
                f"Native parameter size mismatch for '{param_path}': "
                f"adapter={val.shape} vs target={orig.shape}"
            )
        native_entries.append(
            _MergedNativeEntry(
                path=param_path,
                binding=binding,
                orig_value=orig,
                adapter_value=val,
            )
        )

    handle = AppliedAdapterHandle(
        adapter_data=data,
        lora_entries=lora_entries,
        native_entries=native_entries,
        alpha_scale=alpha_scale,
        native_blend=native_blend,
    )
    handle.set_strength(alpha_scale, native_blend=native_blend)
    return handle
