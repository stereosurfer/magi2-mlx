"""Self-contained pure-MLX 62-layer streaming Qwen3.5-27B text encoder (zero mlx_lm/torch deps)."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import gc
import json
from pathlib import Path
import shutil
from typing import Any

import mlx.core as mx
import numpy as np
from tokenizers import Regex, Tokenizer, pre_tokenizers

from .prompt import normalize_prompt
from .stfile import (
    StreamedLayerSource,
    load_nocache,
    read_header,
    read_rows_nocache,
    write_aligned,
)

N_LAYERS_USED = 62
DEFAULT_MAX_LENGTH = 7000
CJK_PATTERN = (
    r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF\uF900-\uFAFF\uFE30-\uFE4F"
    r"\uFF65-\uFFDC\U00020000-\U0002FFFF])"
)

_CHECKPOINT_PREFIXES = ("model.language_model.", "language_model.model.", "language_model.", "model.")
_SKIPPED_PREFIXES = ("visual.", "model.visual.", "vision_tower.", "lm_head.", "mtp.")
_ZERO_CENTERED_NORM_KEYS = frozenset(
    {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    }
)
_PLAIN_F32_KEYS = frozenset(
    {
        "linear_attn.norm.weight",
        "linear_attn.A_log",
        "linear_attn.dt_bias",
    }
)
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
)
MANIFEST_FILENAME = "magi2_text_encoder.json"
ALT_MANIFEST_FILENAME = "manifest.json"
_QUANT_CONFIG_META_KEYS = frozenset(
    {"group_size", "bits", "mode", "quant_method", "format", "quant_algo"}
)


def _normalize_quant_format(raw_fmt: str | None, default: "QuantTensorSpec", has_mixed: bool) -> str:
    if raw_fmt:
        fmt = raw_fmt.strip().lower().replace("_", "-")
        if "optiq" in fmt:
            return "optiq-4bit" if default.bits == 4 else fmt
        if fmt in ("oq4", "oq-4", "oq4bit"):
            return "oq4"
        if fmt in ("mxfp8", "mxfp4", "nvfp4", "bf16", "4bit", "8bit", "mixed"):
            return fmt
    if default.mode == "bf16":
        return "bf16"
    if default.mode in ("mxfp8", "mxfp4", "nvfp4"):
        return default.mode if not has_mixed else "mixed"
    if has_mixed:
        return "optiq-4bit" if default.bits == 4 else "mixed"
    return f"{default.bits}bit"


@dataclass(frozen=True)
class QuantTensorSpec:
    """Per-tensor quantization specification (BF16 or MLX quantized)."""

    mode: str = "bf16"
    bits: int = 16
    group_size: int | None = None

    @property
    def is_quantized(self) -> bool:
        return self.mode != "bf16"

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "bits": int(self.bits),
            "group_size": None if self.group_size is None else int(self.group_size),
        }

    @classmethod
    def from_any(
        cls,
        raw: Any,
        *,
        fallback: "QuantTensorSpec | None" = None,
    ) -> "QuantTensorSpec":
        if isinstance(raw, cls):
            return raw
        if raw is False:
            return cls(mode="bf16", bits=16, group_size=None)
        if raw is None:
            return fallback if fallback is not None else cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"Invalid quant tensor spec: {raw!r}")
        base_mode = fallback.mode if (fallback is not None and fallback.is_quantized) else "affine"
        mode = str(raw.get("mode", base_mode)).lower()
        if mode in ("bf16", "none", "unquantized"):
            return cls(mode="bf16", bits=16, group_size=None)
        if mode == "mxfp8":
            return cls(
                mode="mxfp8",
                bits=int(raw.get("bits", 8)),
                group_size=int(raw.get("group_size", 32)),
            )
        if mode == "mxfp4":
            return cls(
                mode="mxfp4",
                bits=int(raw.get("bits", 4)),
                group_size=int(raw.get("group_size", 32)),
            )
        if mode == "nvfp4":
            return cls(
                mode="nvfp4",
                bits=int(raw.get("bits", 4)),
                group_size=int(raw.get("group_size", 16)),
            )
        if mode == "affine":
            def_bits = fallback.bits if (fallback is not None and fallback.is_quantized) else 4
            def_gs = (
                fallback.group_size
                if (fallback is not None and fallback.is_quantized and fallback.group_size is not None)
                else 64
            )
            return cls(
                mode="affine",
                bits=int(raw.get("bits", def_bits)),
                group_size=int(raw.get("group_size", def_gs)),
            )
        raise ValueError(f"Unsupported quantization mode: {mode!r}")


@dataclass
class QuantSpec:
    """Checkpoint-wide quantization specification stored as ``quant_spec`` in manifest."""

    format: str = "bf16"
    default: QuantTensorSpec = field(default_factory=QuantTensorSpec)
    embed_tokens: QuantTensorSpec | None = None
    overrides: dict[str, QuantTensorSpec] = field(default_factory=dict)

    def spec_for(self, key: str) -> QuantTensorSpec:
        clean = key[:-7] if key.endswith(".weight") else key
        if clean == "embed_tokens":
            return self.embed_tokens if self.embed_tokens is not None else self.default
        if clean in self.overrides:
            return self.overrides[clean]
        return self.default

    def layer_specs(self, layer_idx: int) -> dict[str, QuantTensorSpec]:
        prefix = f"layers.{layer_idx}."
        out: dict[str, QuantTensorSpec] = {}
        for k, v in self.overrides.items():
            if k.startswith(prefix):
                out[k[len(prefix) :]] = v
        return out

    def to_dict(self) -> dict[str, Any]:
        emb = self.embed_tokens if self.embed_tokens is not None else self.default
        return {
            "format": self.format,
            "default": self.default.to_dict(),
            "embed_tokens": emb.to_dict(),
            "overrides": {k: v.to_dict() for k, v in sorted(self.overrides.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "QuantSpec":
        if not data:
            return cls()
        default = QuantTensorSpec.from_any(data.get("default"))
        embed_raw = data.get("embed_tokens")
        embed = QuantTensorSpec.from_any(embed_raw, fallback=default) if embed_raw is not None else None
        raw_ov = data.get("overrides") or {}
        overrides = {
            str(k): QuantTensorSpec.from_any(v, fallback=default)
            for k, v in raw_ov.items()
        }
        fmt = _normalize_quant_format(
            data.get("format"),
            default,
            any(v != default for v in overrides.values()),
        )
        return cls(format=fmt, default=default, embed_tokens=embed, overrides=overrides)

    @classmethod
    def from_hf_config(
        cls,
        raw_cfg: Mapping[str, Any],
        *,
        n_layers_used: int | None = None,
    ) -> "QuantSpec":
        text_cfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), Mapping) else {}
        raw_q = (
            raw_cfg.get("quant_spec")
            or raw_cfg.get("quantization")
            or raw_cfg.get("quantization_config")
            or text_cfg.get("quantization")
            or text_cfg.get("quantization_config")
        )
        if not isinstance(raw_q, Mapping):
            return cls()
        if "default" in raw_q and isinstance(raw_q.get("default"), Mapping):
            return cls.from_dict(raw_q)

        mode_hint = str(raw_q.get("mode", "")).lower()
        fmt_hint = str(raw_q.get("format") or raw_q.get("quant_method") or raw_q.get("quant_algo") or "")
        if not mode_hint and fmt_hint.lower() in ("mxfp8", "mxfp4", "nvfp4"):
            mode_hint = fmt_hint.lower()
        if not mode_hint:
            mode_hint = "affine" if ("bits" in raw_q or "group_size" in raw_q or fmt_hint) else "bf16"

        default = QuantTensorSpec.from_any(
            {
                "mode": mode_hint,
                "bits": raw_q.get("bits", 8 if mode_hint == "mxfp8" else 4),
                "group_size": raw_q.get("group_size", 32 if mode_hint in ("mxfp8", "mxfp4") else 64),
            }
        )
        embed: QuantTensorSpec | None = None
        overrides: dict[str, QuantTensorSpec] = {}
        for key, val in raw_q.items():
            if key in _QUANT_CONFIG_META_KEYS:
                continue
            if not isinstance(val, (Mapping, bool)):
                continue
            canonical = _strip_text_prefix(str(key))
            if canonical is None:
                continue
            if canonical.endswith(".weight"):
                canonical = canonical[:-7]
            spec = QuantTensorSpec.from_any(val, fallback=default)
            if canonical == "embed_tokens":
                embed = spec
            elif canonical.startswith("layers."):
                if n_layers_used is not None:
                    parts = canonical.split(".", 2)
                    if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) >= n_layers_used:
                        continue
                overrides[canonical] = spec
            else:
                overrides[canonical] = spec

        has_mixed = any(v != default for v in overrides.values()) or (
            embed is not None and embed != default
        )
        fmt = _normalize_quant_format(fmt_hint or None, default, has_mixed)
        return cls(format=fmt, default=default, embed_tokens=embed, overrides=overrides)


def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


def _softplus(x: mx.array) -> mx.array:
    return mx.maximum(x, 0.0) + mx.log1p(mx.exp(-mx.abs(x)))


def _l2norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    xf = x.astype(mx.float32)
    return xf * mx.rsqrt(mx.sum(xf * xf, axis=-1, keepdims=True) + eps)


@dataclass
class Qwen35TextConfig:
    """Configuration for the Qwen3.5 text tower (27B defaults, overridable by config.json)."""

    vocab_size: int = 248320
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_hidden_layers: int = 64
    n_layers_used: int = N_LAYERS_USED
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    full_attention_interval: int = 4
    layer_types: list[str] | None = None
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25
    attention_bias: bool = False
    hidden_act: str = "silu"
    max_length: int = DEFAULT_MAX_LENGTH
    quant_spec: QuantSpec = field(default_factory=QuantSpec)

    def resolved_layer_types(self) -> list[str]:
        if self.layer_types is not None:
            if len(self.layer_types) < self.n_layers_used:
                raise ValueError(
                    f"layer_types length {len(self.layer_types)} < n_layers_used {self.n_layers_used}"
                )
            return list(self.layer_types[: self.n_layers_used])
        interval = max(1, int(self.full_attention_interval))
        return [
            "linear_attention" if (i + 1) % interval else "full_attention"
            for i in range(self.n_layers_used)
        ]

    @classmethod
    def from_hf_dict(
        cls,
        raw_cfg: Mapping[str, Any],
        *,
        skip_layer: int | None = None,
    ) -> "Qwen35TextConfig":
        text_cfg = raw_cfg.get("text_config", raw_cfg)
        num_layers_src = int(text_cfg.get("num_hidden_layers", 64))
        if skip_layer is None:
            n_used = N_LAYERS_USED if num_layers_src > N_LAYERS_USED else num_layers_src
        else:
            n_used = num_layers_src - int(skip_layer)
        if n_used <= 0 or n_used > num_layers_src:
            raise ValueError(
                f"Invalid n_layers_used={n_used} for num_hidden_layers={num_layers_src}"
            )

        rope_params = dict(
            text_cfg.get("rope_scaling") or text_cfg.get("rope_parameters") or {}
        )
        rope_theta = float(
            rope_params.get("rope_theta", text_cfg.get("rope_theta", 10000000.0))
        )
        partial_rotary_factor = float(
            rope_params.get(
                "partial_rotary_factor", text_cfg.get("partial_rotary_factor", 0.25)
            )
        )
        interval = int(text_cfg.get("full_attention_interval", 4))
        raw_types = text_cfg.get("layer_types")
        if raw_types is not None:
            layer_types = list(raw_types[:n_used])
        else:
            layer_types = [
                "linear_attention" if (i + 1) % interval else "full_attention"
                for i in range(n_used)
            ]

        return cls(
            vocab_size=int(text_cfg.get("vocab_size", 248320)),
            hidden_size=int(text_cfg.get("hidden_size", 5120)),
            intermediate_size=int(text_cfg.get("intermediate_size", 17408)),
            num_hidden_layers=num_layers_src,
            n_layers_used=n_used,
            num_attention_heads=int(text_cfg.get("num_attention_heads", 24)),
            num_key_value_heads=int(text_cfg.get("num_key_value_heads", 4)),
            head_dim=int(text_cfg.get("head_dim", 256)),
            rms_norm_eps=float(text_cfg.get("rms_norm_eps", 1e-6)),
            full_attention_interval=interval,
            layer_types=layer_types,
            linear_conv_kernel_dim=int(text_cfg.get("linear_conv_kernel_dim", 4)),
            linear_key_head_dim=int(text_cfg.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(text_cfg.get("linear_value_head_dim", 128)),
            linear_num_key_heads=int(text_cfg.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(text_cfg.get("linear_num_value_heads", 48)),
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            attention_bias=bool(text_cfg.get("attention_bias", False)),
            hidden_act=str(text_cfg.get("hidden_act", "silu")),
            max_length=int(text_cfg.get("max_length", DEFAULT_MAX_LENGTH)),
            quant_spec=QuantSpec.from_hf_config(raw_cfg, n_layers_used=n_used),
        )

    @classmethod
    def from_manifest(cls, path: str | Path) -> "Qwen35TextConfig":
        p = Path(path)
        if p.is_dir():
            cand = p / MANIFEST_FILENAME
            p = cand if cand.is_file() else (p / ALT_MANIFEST_FILENAME)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            vocab_size=int(data["vocab_size"]),
            hidden_size=int(data["hidden_size"]),
            intermediate_size=int(data["intermediate_size"]),
            num_hidden_layers=int(data["num_hidden_layers"]),
            n_layers_used=int(data["n_layers_used"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data["num_key_value_heads"]),
            head_dim=int(data["head_dim"]),
            rms_norm_eps=float(data["rms_norm_eps"]),
            full_attention_interval=int(data["full_attention_interval"]),
            layer_types=list(data["layer_types"]),
            linear_conv_kernel_dim=int(data["linear_conv_kernel_dim"]),
            linear_key_head_dim=int(data["linear_key_head_dim"]),
            linear_value_head_dim=int(data["linear_value_head_dim"]),
            linear_num_key_heads=int(data["linear_num_key_heads"]),
            linear_num_value_heads=int(data["linear_num_value_heads"]),
            rope_theta=float(data["rope_theta"]),
            partial_rotary_factor=float(data["partial_rotary_factor"]),
            attention_bias=bool(data.get("attention_bias", False)),
            hidden_act=str(data.get("hidden_act", "silu")),
            max_length=int(data.get("max_length", DEFAULT_MAX_LENGTH)),
            quant_spec=QuantSpec.from_dict(data.get("quant_spec")),
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layer_types"] = self.resolved_layer_types()
        d["quant_spec"] = self.quant_spec.to_dict()
        d["norm_pre_added_one"] = True
        d["conv1d_transposed"] = True
        d["final_norm_applied"] = False
        return d


class Magi2Qwen35Tokenizer:
    """Pure `tokenizers.Tokenizer` wrapper with upstream MAGI-2 CJK isolation pre-tokenizer."""

    def __init__(
        self,
        tokenizer_path: str | Path,
        *,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        p = Path(tokenizer_path)
        tok_file = p / "tokenizer.json" if p.is_dir() else p
        if not tok_file.is_file():
            raise FileNotFoundError(f"tokenizer.json not found at {tok_file}")

        self.tokenizer_file = tok_file
        self.max_length = int(max_length)
        self.backend: Tokenizer = Tokenizer.from_file(str(tok_file))

        cjk_split = pre_tokenizers.Split(
            pattern=Regex(CJK_PATTERN),
            behavior="isolated",
        )
        orig_pre = self.backend.pre_tokenizer
        if orig_pre is None:
            self.backend.pre_tokenizer = cjk_split
        else:
            self.backend.pre_tokenizer = pre_tokenizers.Sequence([cjk_split, orig_pre])

        self.backend.enable_truncation(max_length=self.max_length)

    def encode_ids(self, text: str) -> list[int]:
        return list(self.backend.encode(text, add_special_tokens=True).ids)

    def encode_tokens(self, text: str) -> list[str]:
        return list(self.backend.encode(text, add_special_tokens=True).tokens)

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.backend.encode(text, add_special_tokens=True)
        return list(enc.ids), [(int(s), int(e)) for s, e in enc.offsets]

    def get_target_token_indices(
        self,
        prompt: str,
        target_str: str | None,
    ) -> list[int] | None:
        if not target_str:
            return None
        norm = normalize_prompt(prompt)
        start_char_idx = norm.find(target_str)
        if start_char_idx == -1:
            return None
        end_char_idx = start_char_idx + len(target_str)
        _ids, offsets = self.encode_with_offsets(norm)
        indices: list[int] = []
        for idx, (start, end) in enumerate(offsets):
            if start == 0 and end == 0 and idx != 0:
                continue
            if max(start, start_char_idx) < min(end, end_char_idx):
                indices.append(idx)
        return indices


class F32RMSNorm:
    """Float32-accumulated RMSNorm using pre-added (weight + 1.0) F32 scale."""

    def __init__(self, weight: mx.array | None = None, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.weight: mx.array | None = (
            weight if (weight is None or weight.dtype == mx.float32) else weight.astype(mx.float32)
        )

    def __call__(self, x: mx.array, weight: mx.array | None = None) -> mx.array:
        w = weight if weight is not None else self.weight
        if w is None:
            raise ValueError("F32RMSNorm requires a weight tensor")
        w_plus_1_f32 = w if w.dtype == mx.float32 else w.astype(mx.float32)
        return mx.fast.rms_norm(x.astype(mx.float32), w_plus_1_f32, self.eps).astype(x.dtype)


def _lookup_weight(
    weights: Mapping[str, mx.array],
    prefix: str,
    name: str,
) -> mx.array:
    full = f"{prefix}.{name}" if prefix else name
    if full in weights:
        return weights[full]
    if name in weights:
        return weights[name]
    raise KeyError(f"Missing weight {full!r} (or {name!r}) in layer weights")


def _maybe_weight(
    weights: Mapping[str, mx.array],
    prefix: str,
    name: str,
) -> mx.array | None:
    full = f"{prefix}.{name}" if prefix else name
    if full in weights:
        return weights[full]
    return weights.get(name)


def _infer_quant_spec_from_shapes(
    weight_shape: Sequence[int],
    scales_shape: Sequence[int],
    scales_st_dtype: str,
    has_biases: bool,
    *,
    in_features: int | None = None,
    fallback: QuantTensorSpec | None = None,
) -> QuantTensorSpec:
    """Infer exact (mode, bits, group_size) from quantized weight/scales shapes and dtype."""
    packed_cols = int(weight_shape[-1])
    n_groups = int(scales_shape[-1])
    is_mx_scale = scales_st_dtype in ("U8", "uint8")

    if in_features is not None and in_features > 0 and n_groups > 0:
        if (packed_cols * 32) % in_features == 0 and in_features % n_groups == 0:
            bits = (packed_cols * 32) // in_features
            group_size = in_features // n_groups
            if not has_biases and is_mx_scale:
                if bits == 8 and group_size == 32:
                    return QuantTensorSpec(mode="mxfp8", bits=8, group_size=32)
                if bits == 4 and group_size == 32:
                    return QuantTensorSpec(mode="mxfp4", bits=4, group_size=32)
                if bits == 4 and group_size == 16:
                    return QuantTensorSpec(mode="nvfp4", bits=4, group_size=16)
            if has_biases:
                return QuantTensorSpec(mode="affine", bits=bits, group_size=group_size)

    if fallback is not None and fallback.is_quantized:
        return fallback
    if not has_biases and is_mx_scale:
        if fallback is not None and fallback.mode in ("mxfp8", "mxfp4", "nvfp4"):
            return fallback
        return QuantTensorSpec(mode="mxfp8", bits=8, group_size=32)
    return QuantTensorSpec(mode="affine", bits=4, group_size=64)


def _infer_quant_spec_from_tensors(
    w: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    *,
    in_features: int | None = None,
    fallback: QuantTensorSpec | None = None,
) -> QuantTensorSpec:
    st_dtype = "U8" if scales.dtype == mx.uint8 else str(scales.dtype)
    return _infer_quant_spec_from_shapes(
        w.shape,
        scales.shape,
        st_dtype,
        biases is not None,
        in_features=in_features,
        fallback=fallback,
    )


def _linear_proj(
    x: mx.array,
    weights: Mapping[str, mx.array],
    prefix: str,
    proj_name: str,
    layer_qspecs: Mapping[str, QuantTensorSpec] | None = None,
    default_qspec: QuantTensorSpec | None = None,
) -> mx.array:
    """Apply BF16 ``mx.matmul`` or quantized ``mx.quantized_matmul`` for ``{prefix}.{proj_name}``."""
    w = _lookup_weight(weights, prefix, f"{proj_name}.weight")
    scales = _maybe_weight(weights, prefix, f"{proj_name}.scales")
    if scales is None:
        return mx.matmul(x, w.T)

    biases = _maybe_weight(weights, prefix, f"{proj_name}.biases")
    full_key = f"{prefix}.{proj_name}" if prefix else proj_name
    spec = layer_qspecs.get(full_key) if layer_qspecs is not None else None
    if spec is None or not spec.is_quantized:
        spec = _infer_quant_spec_from_tensors(
            w,
            scales,
            biases,
            in_features=int(x.shape[-1]),
            fallback=default_qspec,
        )
    out = mx.quantized_matmul(
        x,
        w,
        scales=scales,
        biases=biases,
        transpose=True,
        group_size=spec.group_size,
        bits=spec.bits,
        mode=spec.mode,
    )
    return out if out.dtype == x.dtype else out.astype(x.dtype)


class Qwen35GatedDeltaNet:
    """Pure-MLX Gated DeltaNet linear attention layer using mx.conv1d + mx.fast.gated_delta_update."""

    def __init__(
        self,
        config: Qwen35TextConfig,
        weights: Mapping[str, mx.array] | None = None,
        *,
        layer_idx: int | None = None,
    ) -> None:
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        if self.num_v_heads % self.num_k_heads != 0:
            raise ValueError(
                f"linear_num_value_heads ({self.num_v_heads}) must be a multiple of "
                f"linear_num_key_heads ({self.num_k_heads})"
            )
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.rms_norm_eps = config.rms_norm_eps
        self.q_scale = self.head_k_dim ** -0.5
        self.weights = weights
        self.default_qspec = config.quant_spec.default
        self.layer_qspecs = config.quant_spec.layer_specs(layer_idx) if layer_idx is not None else {}

    def __call__(
        self,
        hidden_states: mx.array,
        weights: Mapping[str, mx.array] | None = None,
    ) -> mx.array:
        w = weights if weights is not None else self.weights
        if w is None:
            raise ValueError("Qwen35GatedDeltaNet requires weights")
        B, L, _ = hidden_states.shape

        mixed_qkv = _linear_proj(
            hidden_states, w, "linear_attn", "in_proj_qkv", self.layer_qspecs, self.default_qspec
        )
        z = _linear_proj(
            hidden_states, w, "linear_attn", "in_proj_z", self.layer_qspecs, self.default_qspec
        ).reshape(B, L, self.num_v_heads, self.head_v_dim)
        b = _linear_proj(
            hidden_states, w, "linear_attn", "in_proj_b", self.layer_qspecs, self.default_qspec
        )
        a = _linear_proj(
            hidden_states, w, "linear_attn", "in_proj_a", self.layer_qspecs, self.default_qspec
        )

        conv_w = _lookup_weight(w, "linear_attn", "conv1d.weight")
        if conv_w.ndim == 3 and conv_w.shape[1] == 1 and conv_w.shape[2] == self.conv_kernel_size and self.conv_kernel_size != 1:
            conv_w = conv_w.transpose(0, 2, 1)
        padded = mx.pad(mixed_qkv, [(0, 0), (self.conv_kernel_size - 1, 0), (0, 0)])
        conv_out = mx.conv1d(padded.astype(conv_w.dtype), conv_w, groups=self.conv_dim)
        conv_b = _maybe_weight(w, "linear_attn", "conv1d.bias")
        if conv_b is not None:
            conv_out = conv_out + conv_b
        mixed_qkv = _silu(conv_out.astype(mx.float32)).astype(hidden_states.dtype)

        query, key, value = mx.split(mixed_qkv, [self.key_dim, 2 * self.key_dim], axis=-1)
        query = query.reshape(B, L, self.num_k_heads, self.head_k_dim)
        key = key.reshape(B, L, self.num_k_heads, self.head_k_dim)
        value = value.reshape(B, L, self.num_v_heads, self.head_v_dim)

        beta = mx.sigmoid(b.astype(mx.float32)).astype(hidden_states.dtype)
        a_log = _lookup_weight(w, "linear_attn", "A_log").astype(mx.float32)
        dt_bias = _lookup_weight(w, "linear_attn", "dt_bias").astype(mx.float32)
        g = -mx.exp(a_log) * _softplus(a.astype(mx.float32) + dt_bias)
        gamma = mx.exp(g)

        query = (_l2norm(query) * self.q_scale).astype(hidden_states.dtype)
        key = _l2norm(key).astype(hidden_states.dtype)

        core_out, _ = mx.fast.gated_delta_update(query, key, value, gamma, beta)

        # Qwen3_5RMSNormGated uses plain (non-zero-centered) weight followed by SiLU(z)
        norm_w = _lookup_weight(w, "linear_attn", "norm.weight").astype(mx.float32)
        normed = mx.fast.rms_norm(core_out.astype(mx.float32), norm_w, self.rms_norm_eps)
        gated = (normed * _silu(z.astype(mx.float32))).astype(hidden_states.dtype)

        return _linear_proj(
            gated.reshape(B, L, self.value_dim),
            w,
            "linear_attn",
            "out_proj",
            self.layer_qspecs,
            self.default_qspec,
        )


class Qwen35FullAttention:
    """Pure-MLX gated full attention with QK-Norm, partial RoPE, GQA, and causal SDPA."""

    def __init__(
        self,
        config: Qwen35TextConfig,
        weights: Mapping[str, mx.array] | None = None,
        *,
        layer_idx: int | None = None,
    ) -> None:
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_heads}) must be a multiple of "
                f"num_key_value_heads ({self.num_kv_heads})"
            )
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.rope_theta = float(config.rope_theta)
        self.rotary_dim = int(self.head_dim * float(config.partial_rotary_factor))
        self.q_norm = F32RMSNorm(eps=config.rms_norm_eps)
        self.k_norm = F32RMSNorm(eps=config.rms_norm_eps)
        self.weights = weights
        self.default_qspec = config.quant_spec.default
        self.layer_qspecs = config.quant_spec.layer_specs(layer_idx) if layer_idx is not None else {}

    def _apply_partial_rope(self, x: mx.array) -> mx.array:
        if self.rotary_dim <= 0:
            return x
        if self.rotary_dim >= self.head_dim:
            return mx.fast.rope(
                x,
                self.head_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=0,
            )
        x_rot = mx.fast.rope(
            x[..., : self.rotary_dim],
            self.rotary_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=0,
        )
        return mx.concatenate([x_rot, x[..., self.rotary_dim :]], axis=-1)

    def __call__(
        self,
        hidden_states: mx.array,
        weights: Mapping[str, mx.array] | None = None,
    ) -> mx.array:
        w = weights if weights is not None else self.weights
        if w is None:
            raise ValueError("Qwen35FullAttention requires weights")
        B, L, _ = hidden_states.shape

        q_packed = _linear_proj(
            hidden_states, w, "self_attn", "q_proj", self.layer_qspecs, self.default_qspec
        )
        q_bias = _maybe_weight(w, "self_attn", "q_proj.bias")
        if q_bias is not None:
            q_packed = q_packed + q_bias
        query, gate = mx.split(
            q_packed.reshape(B, L, self.num_heads, self.head_dim * 2), 2, axis=-1
        )
        gate = gate.reshape(B, L, self.num_heads * self.head_dim)

        key = _linear_proj(
            hidden_states, w, "self_attn", "k_proj", self.layer_qspecs, self.default_qspec
        )
        k_bias = _maybe_weight(w, "self_attn", "k_proj.bias")
        if k_bias is not None:
            key = key + k_bias
        key = key.reshape(B, L, self.num_kv_heads, self.head_dim)

        value = _linear_proj(
            hidden_states, w, "self_attn", "v_proj", self.layer_qspecs, self.default_qspec
        )
        v_bias = _maybe_weight(w, "self_attn", "v_proj.bias")
        if v_bias is not None:
            value = value + v_bias
        value = value.reshape(B, L, self.num_kv_heads, self.head_dim)

        query = self.q_norm(query, _lookup_weight(w, "self_attn", "q_norm.weight")).transpose(0, 2, 1, 3)
        key = self.k_norm(key, _lookup_weight(w, "self_attn", "k_norm.weight")).transpose(0, 2, 1, 3)
        value = value.transpose(0, 2, 1, 3)

        query = self._apply_partial_rope(query)
        key = self._apply_partial_rope(key)

        attn_out = mx.fast.scaled_dot_product_attention(
            query,
            key,
            value,
            scale=self.scaling,
            mask="causal" if L > 1 else None,
        )
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(B, L, self.num_heads * self.head_dim)
        attn_out = attn_out * mx.sigmoid(gate.astype(mx.float32)).astype(attn_out.dtype)

        out = _linear_proj(
            attn_out, w, "self_attn", "o_proj", self.layer_qspecs, self.default_qspec
        )
        o_bias = _maybe_weight(w, "self_attn", "o_proj.bias")
        if o_bias is not None:
            out = out + o_bias
        return out


class Qwen35MLP:
    """SwiGLU feed-forward network for Qwen3.5 decoder layers."""

    def __init__(
        self,
        weights: Mapping[str, mx.array] | None = None,
        *,
        layer_qspecs: Mapping[str, QuantTensorSpec] | None = None,
        default_qspec: QuantTensorSpec | None = None,
    ) -> None:
        self.weights = weights
        self.layer_qspecs = dict(layer_qspecs) if layer_qspecs is not None else {}
        self.default_qspec = default_qspec

    def __call__(
        self,
        x: mx.array,
        weights: Mapping[str, mx.array] | None = None,
    ) -> mx.array:
        w = weights if weights is not None else self.weights
        if w is None:
            raise ValueError("Qwen35MLP requires weights")
        gate = _linear_proj(x, w, "mlp", "gate_proj", self.layer_qspecs, self.default_qspec)
        up = _linear_proj(x, w, "mlp", "up_proj", self.layer_qspecs, self.default_qspec)
        act = _silu(gate.astype(mx.float32)).astype(x.dtype) * up
        return _linear_proj(act, w, "mlp", "down_proj", self.layer_qspecs, self.default_qspec)


class Qwen35DecoderLayer:
    """Single Qwen3.5 decoder layer (either linear_attention or full_attention + MLP)."""

    def __init__(
        self,
        config: Qwen35TextConfig,
        layer_type: str,
        weights: Mapping[str, mx.array] | None = None,
        *,
        layer_idx: int | None = None,
    ) -> None:
        if layer_type not in ("linear_attention", "full_attention"):
            raise ValueError(f"Unsupported layer_type: {layer_type!r}")
        self.layer_type = layer_type
        self.layer_idx = layer_idx
        self.input_layernorm = F32RMSNorm(eps=config.rms_norm_eps)
        self.post_attention_layernorm = F32RMSNorm(eps=config.rms_norm_eps)
        if layer_type == "linear_attention":
            self.token_mixer: Qwen35GatedDeltaNet | Qwen35FullAttention = Qwen35GatedDeltaNet(
                config, layer_idx=layer_idx
            )
        else:
            self.token_mixer = Qwen35FullAttention(config, layer_idx=layer_idx)
        layer_qspecs = config.quant_spec.layer_specs(layer_idx) if layer_idx is not None else {}
        self.mlp = Qwen35MLP(
            layer_qspecs=layer_qspecs,
            default_qspec=config.quant_spec.default,
        )
        self.weights = weights

    def __call__(
        self,
        hidden_states: mx.array,
        weights: Mapping[str, mx.array] | None = None,
    ) -> mx.array:
        w = weights if weights is not None else self.weights
        if w is None:
            raise ValueError("Qwen35DecoderLayer requires weights")

        residual = hidden_states
        h = self.input_layernorm(hidden_states, w["input_layernorm.weight"])
        h = self.token_mixer(h, w)
        hidden_states = residual + h

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states, w["post_attention_layernorm.weight"])
        h = self.mlp(h, w)
        return residual + h


def _discover_hf_weight_map(src_dir: Path) -> dict[str, Path]:
    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return {k: src_dir / rel for k, rel in data["weight_map"].items()}
    single = src_dir / "model.safetensors"
    if single.is_file():
        hdr, _ = read_header(single)
        return {k: single for k in hdr}
    shards = sorted(src_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No model.safetensors.index.json or *.safetensors found in {src_dir}")
    wmap: dict[str, Path] = {}
    for sp in shards:
        hdr, _ = read_header(sp)
        for k in hdr:
            wmap[k] = sp
    return wmap


def _strip_text_prefix(key: str) -> str | None:
    if key.startswith(_SKIPPED_PREFIXES) or "rotary_emb.inv_freq" in key:
        return None
    stripped = key
    for prefix in _CHECKPOINT_PREFIXES:
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :]
            break
    if stripped.startswith(_SKIPPED_PREFIXES) or stripped == "norm.weight":
        return None
    return stripped


def _expected_in_features(cfg: Qwen35TextConfig, proj_key: str) -> int | None:
    if proj_key == "embed_tokens":
        return cfg.hidden_size
    if proj_key.endswith("linear_attn.out_proj"):
        return cfg.linear_num_value_heads * cfg.linear_value_head_dim
    if proj_key.endswith("self_attn.o_proj"):
        return cfg.num_attention_heads * cfg.head_dim
    if proj_key.endswith("mlp.down_proj"):
        return cfg.intermediate_size
    if proj_key.endswith(
        (
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.in_proj_b",
            "linear_attn.in_proj_a",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
        )
    ):
        return cfg.hidden_size
    return None


def _preserve_scale_or_bias(arr: mx.array) -> mx.array:
    if arr.dtype in (mx.uint8, mx.float16, mx.bfloat16):
        return arr
    return arr.astype(mx.bfloat16)


def _resolve_quantize_arg(quantize: str | Mapping[str, Any] | QuantSpec | None) -> QuantSpec | None:
    if quantize is None:
        return None
    if isinstance(quantize, QuantSpec):
        return quantize
    if isinstance(quantize, Mapping):
        if "default" in quantize:
            return QuantSpec.from_dict(quantize)
        return QuantSpec.from_hf_config({"quantization": dict(quantize)})
    key = str(quantize).strip().lower().replace("_", "-")
    if key in ("bf16", "none", "unquantized"):
        return QuantSpec(format="bf16", default=QuantTensorSpec("bf16", 16, None))
    if key in ("4bit", "q4"):
        return QuantSpec(format="4bit", default=QuantTensorSpec("affine", 4, 64))
    if key in ("8bit", "q8"):
        return QuantSpec(format="8bit", default=QuantTensorSpec("affine", 8, 64))
    if key in ("oq4", "oq-4", "oq4bit"):
        return QuantSpec(format="oq4", default=QuantTensorSpec("affine", 4, 64))
    if key in ("optiq-4bit", "optiq"):
        return QuantSpec(format="optiq-4bit", default=QuantTensorSpec("affine", 4, 64))
    if key == "mxfp8":
        return QuantSpec(format="mxfp8", default=QuantTensorSpec("mxfp8", 8, 32))
    if key == "mxfp4":
        return QuantSpec(format="mxfp4", default=QuantTensorSpec("mxfp4", 4, 32))
    raise ValueError(f"Unsupported quantize preset: {quantize!r}")


def _quantize_or_store_weight(
    val: mx.array,
    proj: str,
    spec: QuantTensorSpec,
    dst: dict[str, mx.array],
) -> None:
    w_bf16 = val.astype(mx.bfloat16)
    if not spec.is_quantized:
        dst[f"{proj}.weight"] = w_bf16
        return
    q_res = mx.quantize(
        w_bf16,
        group_size=spec.group_size,
        bits=spec.bits,
        mode=spec.mode,
    )
    dst[f"{proj}.weight"] = q_res[0]
    dst[f"{proj}.scales"] = q_res[1]
    if len(q_res) > 2:
        dst[f"{proj}.biases"] = q_res[2]


def convert_qwen35_text_encoder(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    skip_layer: int | None = None,
    quantize: str | Mapping[str, Any] | QuantSpec | None = None,
    norms_pre_added: bool | None = None,
) -> dict[str, Any]:
    """Convert HF/MLX Qwen3.5 checkpoint into aligned embed_tokens + layer_00..61 + manifest + tokenizer.

    Supports BF16 as well as MLX quantized checkpoints (4bit, 8bit, OptiQ-4bit mixed
    precision, oQ4, and mxfp8), or quantizing a BF16 source checkpoint via ``quantize``.
    Skips vision tower, layers >= n_layers_used (e.g. 62-63), final norm, and lm_head.
    Auto-detects whether RMSNorm weights already have +1.0 pre-added (mlx_lm checkpoints)
    vs zero-centered HF checkpoints unless ``norms_pre_added`` is explicitly passed.
    Transposes depthwise conv1d weights from [C, 1, K] to MLX [C, K, 1].
    """
    src = Path(src_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg_path = src / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config.json not found in {src}")
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg = Qwen35TextConfig.from_hf_dict(raw_cfg, skip_layer=skip_layer)
    src_qspec = cfg.quant_spec
    target_qspec = _resolve_quantize_arg(quantize)

    wmap = _discover_hf_weight_map(src)
    embed_src_pairs: list[tuple[str, str]] = []
    by_layer: dict[int, list[tuple[str, str]]] = defaultdict(list)

    for full_key in sorted(wmap):
        canonical = _strip_text_prefix(full_key)
        if canonical is None:
            continue
        if canonical.startswith("embed_tokens."):
            embed_src_pairs.append((full_key, canonical))
        elif canonical.startswith("layers."):
            parts = canonical.split(".", 2)
            l_idx = int(parts[1])
            if 0 <= l_idx < cfg.n_layers_used:
                by_layer[l_idx].append((full_key, parts[2]))

    if not any(canon == "embed_tokens.weight" for _, canon in embed_src_pairs):
        raise KeyError(f"embed_tokens.weight not found in {src}")

    def _read_keys(keys: Sequence[str]) -> dict[str, mx.array]:
        by_shard: dict[Path, list[str]] = defaultdict(list)
        for k in keys:
            by_shard[wmap[k]].append(k)
        loaded: dict[str, mx.array] = {}
        for shard_path in sorted(by_shard):
            loaded.update(load_nocache(shard_path, keys=by_shard[shard_path]))
        return loaded

    # 1. Embed tokens (BF16 or quantized)
    embed_raw_full = _read_keys([fk for fk, _ in embed_src_pairs])
    embed_raw = {canon: embed_raw_full[fk] for fk, canon in embed_src_pairs}
    embed_tensors: dict[str, mx.array] = {}
    if "embed_tokens.scales" in embed_raw:
        if target_qspec is not None and target_qspec.spec_for("embed_tokens").is_quantized:
            raise ValueError("Source embed_tokens is already quantized; cannot re-quantize")
        w_q = embed_raw["embed_tokens.weight"]
        sc = _preserve_scale_or_bias(embed_raw["embed_tokens.scales"])
        bi = embed_raw.get("embed_tokens.biases")
        embed_spec = _infer_quant_spec_from_tensors(
            w_q,
            sc,
            bi,
            in_features=cfg.hidden_size,
            fallback=src_qspec.spec_for("embed_tokens"),
        )
        embed_tensors["embed_tokens.weight"] = w_q
        embed_tensors["embed_tokens.scales"] = sc
        if bi is not None:
            embed_tensors["embed_tokens.biases"] = _preserve_scale_or_bias(bi)
    else:
        req_emb = target_qspec.spec_for("embed_tokens") if target_qspec is not None else QuantTensorSpec()
        _quantize_or_store_weight(embed_raw["embed_tokens.weight"], "embed_tokens", req_emb, embed_tensors)
        embed_spec = req_emb

    mx.eval(*embed_tensors.values())
    embed_path = out / "embed_tokens.safetensors"
    write_aligned(
        embed_path,
        embed_tensors,
        metadata={"format": "magi2_qwen35_mlx", "role": "embed_tokens"},
    )
    del embed_raw_full, embed_raw, embed_tensors
    mx.clear_cache()
    gc.collect()

    # 2. Layers 0 .. n_layers_used - 1
    layer_paths: list[str] = []
    observed_specs: dict[str, QuantTensorSpec] = {}
    source_norms_pre_added: bool | None = None if norms_pre_added is None else bool(norms_pre_added)
    for l_idx in range(cfg.n_layers_used):
        pairs = by_layer.get(l_idx)
        if not pairs:
            raise KeyError(f"Layer {l_idx} tensors missing in {src}")
        raw_layer = _read_keys([fk for fk, _ in pairs])
        by_subkey = {subkey: raw_layer[full_key] for full_key, subkey in pairs}
        if source_norms_pre_added is None:
            ln0 = by_subkey.get("input_layernorm.weight")
            conv0 = by_subkey.get("linear_attn.conv1d.weight")
            if ln0 is not None:
                source_norms_pre_added = float(mx.mean(ln0.astype(mx.float32)).item()) > 0.5
            else:
                source_norms_pre_added = bool(
                    conv0 is not None and conv0.ndim == 3 and conv0.shape[2] == 1 and conv0.shape[1] > 1
                )
        converted: dict[str, mx.array] = {}

        prequant_projs = {
            subkey[: -len(".scales")]
            for subkey in by_subkey
            if subkey.endswith(".scales")
        }
        consumed: set[str] = set()
        for proj in sorted(prequant_projs):
            if target_qspec is not None and target_qspec.default.is_quantized:
                raise ValueError(f"Layer {l_idx} {proj} is already quantized; cannot re-quantize")
            w_key, s_key, b_key = f"{proj}.weight", f"{proj}.scales", f"{proj}.biases"
            if w_key not in by_subkey:
                raise KeyError(f"Missing quantized weight {w_key!r} for layer {l_idx}")
            w_q = by_subkey[w_key]
            sc = _preserve_scale_or_bias(by_subkey[s_key])
            bi_raw = by_subkey.get(b_key)
            bi = _preserve_scale_or_bias(bi_raw) if bi_raw is not None else None

            full_proj = f"layers.{l_idx}.{proj}"
            proj_spec = _infer_quant_spec_from_tensors(
                w_q,
                sc,
                bi,
                in_features=_expected_in_features(cfg, proj),
                fallback=src_qspec.spec_for(full_proj),
            )
            observed_specs[full_proj] = proj_spec
            converted[w_key] = w_q
            converted[s_key] = sc
            consumed.update((w_key, s_key))
            if bi is not None:
                converted[b_key] = bi
                consumed.add(b_key)

        for subkey, val in by_subkey.items():
            if subkey in consumed:
                continue
            if subkey in _ZERO_CENTERED_NORM_KEYS:
                converted[subkey] = (
                    val.astype(mx.float32)
                    if source_norms_pre_added
                    else (val.astype(mx.float32) + 1.0)
                )
            elif subkey in _PLAIN_F32_KEYS:
                converted[subkey] = val.astype(mx.float32)
            elif subkey == "linear_attn.conv1d.weight":
                if val.ndim == 3 and val.shape[1] == 1:
                    val = val.transpose(0, 2, 1)
                converted[subkey] = val.astype(mx.bfloat16)
            elif subkey == "linear_attn.conv1d.bias" or subkey.endswith(".bias"):
                converted[subkey] = val.astype(mx.bfloat16)
            elif subkey.endswith(".weight"):
                proj = subkey[: -len(".weight")]
                full_proj = f"layers.{l_idx}.{proj}"
                req_spec = (
                    target_qspec.spec_for(full_proj)
                    if target_qspec is not None
                    else QuantTensorSpec()
                )
                _quantize_or_store_weight(val, proj, req_spec, converted)
                observed_specs[full_proj] = req_spec
            else:
                converted[subkey] = val.astype(mx.bfloat16)

        mx.eval(*converted.values())
        l_path = out / f"layer_{l_idx:02d}.safetensors"
        write_aligned(
            l_path,
            converted,
            metadata={"format": "magi2_qwen35_mlx", "layer_idx": str(l_idx)},
        )
        layer_paths.append(str(l_path))
        del raw_layer, by_subkey, converted
        mx.clear_cache()
        gc.collect()

    # 3. Resolve clean quant_spec & persist manifest + tokenizer files
    base_qspec = target_qspec if target_qspec is not None else src_qspec
    default_spec = base_qspec.default
    if not default_spec.is_quantized:
        quant_vals = [s for s in observed_specs.values() if s.is_quantized]
        if quant_vals:
            counts: dict[QuantTensorSpec, int] = defaultdict(int)
            for s in quant_vals:
                counts[s] += 1
            default_spec = max(counts, key=lambda s: counts[s])
    overrides = {k: v for k, v in observed_specs.items() if v != default_spec}
    has_mixed = bool(overrides) or (embed_spec != default_spec)
    fmt_hint = base_qspec.format if base_qspec.format != "bf16" else None
    resolved_fmt = _normalize_quant_format(fmt_hint, default_spec, has_mixed)
    cfg.quant_spec = QuantSpec(
        format=resolved_fmt,
        default=default_spec,
        embed_tokens=embed_spec,
        overrides=overrides,
    )

    manifest_dict = cfg.to_manifest_dict()
    manifest_dict["source_norms_pre_added"] = bool(source_norms_pre_added)
    manifest_json = json.dumps(manifest_dict, indent=2)
    manifest_path = out / MANIFEST_FILENAME
    alt_manifest_path = out / ALT_MANIFEST_FILENAME
    manifest_path.write_text(manifest_json, encoding="utf-8")
    alt_manifest_path.write_text(manifest_json, encoding="utf-8")

    copied_tok: list[str] = []
    for fname in _TOKENIZER_FILES:
        src_tok = src / fname
        if src_tok.is_file():
            dst_tok = out / fname
            shutil.copy2(src_tok, dst_tok)
            copied_tok.append(fname)

    return {
        "src_dir": str(src),
        "out_dir": str(out),
        "n_layers_used": cfg.n_layers_used,
        "embed_path": str(embed_path),
        "manifest_path": str(manifest_path),
        "manifest_files": [str(manifest_path), str(alt_manifest_path)],
        "quant_spec": cfg.quant_spec.to_dict(),
        "source_norms_pre_added": bool(source_norms_pre_added),
        "layer_files": layer_paths,
        "tokenizer_files": copied_tok,
    }


class Qwen35StreamingEncoder:
    """Streaming pure-MLX Qwen3.5 text encoder reading only prompt embedding rows + streamed layers."""

    def __init__(
        self,
        model_dir: str | Path,
        window: int = 2,
        *,
        max_length: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        manifest_path = self.model_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            manifest_path = self.model_dir / ALT_MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Neither {MANIFEST_FILENAME} nor {ALT_MANIFEST_FILENAME} found in {self.model_dir}"
            )
        self.config = Qwen35TextConfig.from_manifest(manifest_path)

        eff_max_len = int(max_length) if max_length is not None else self.config.max_length
        self.tokenizer = Magi2Qwen35Tokenizer(self.model_dir, max_length=eff_max_len)
        self.embed_path = self.model_dir / "embed_tokens.safetensors"
        if not self.embed_path.is_file():
            raise FileNotFoundError(f"embed_tokens.safetensors not found in {self.model_dir}")

        embed_hdr, _ = read_header(self.embed_path)
        self._embed_quantized = "embed_tokens.scales" in embed_hdr
        self._embed_has_biases = "embed_tokens.biases" in embed_hdr
        if self._embed_quantized:
            spec = self.config.quant_spec.spec_for("embed_tokens")
            if not spec.is_quantized:
                spec = _infer_quant_spec_from_shapes(
                    embed_hdr["embed_tokens.weight"]["shape"],
                    embed_hdr["embed_tokens.scales"]["shape"],
                    str(embed_hdr["embed_tokens.scales"]["dtype"]),
                    self._embed_has_biases,
                    in_features=self.config.hidden_size,
                    fallback=self.config.quant_spec.default,
                )
            self._embed_qspec = spec
        else:
            self._embed_qspec = QuantTensorSpec()

        layer_types = self.config.resolved_layer_types()
        self.layer_files: list[Path] = []
        self.layers: list[Qwen35DecoderLayer] = []
        for idx, l_type in enumerate(layer_types):
            lp = self.model_dir / f"layer_{idx:02d}.safetensors"
            if not lp.is_file():
                raise FileNotFoundError(f"Missing layer checkpoint {lp}")
            self.layer_files.append(lp)
            self.layers.append(Qwen35DecoderLayer(self.config, l_type, layer_idx=idx))

        self.window = max(1, int(window))
        self._layer_source = StreamedLayerSource(self.layer_files, window=self.window)

    def _read_embeddings(self, token_ids: Sequence[int]) -> mx.array:
        if not self._embed_quantized:
            return read_rows_nocache(self.embed_path, "embed_tokens.weight", token_ids).astype(
                mx.bfloat16
            )
        w_rows = read_rows_nocache(self.embed_path, "embed_tokens.weight", token_ids)
        s_rows = read_rows_nocache(self.embed_path, "embed_tokens.scales", token_ids)
        b_rows = (
            read_rows_nocache(self.embed_path, "embed_tokens.biases", token_ids)
            if self._embed_has_biases
            else None
        )
        return mx.dequantize(
            w_rows,
            scales=s_rows,
            biases=b_rows,
            group_size=self._embed_qspec.group_size,
            bits=self._embed_qspec.bits,
            mode=self._embed_qspec.mode,
            dtype=mx.bfloat16,
        )

    def encode(self, prompt: str | dict[str, Any]) -> mx.array:
        """Encode prompt -> ``[L, hidden_size]`` BF16 hidden state (output of final used layer)."""
        norm_prompt = normalize_prompt(prompt)
        token_ids = self.tokenizer.encode_ids(norm_prompt)
        if not token_ids:
            return mx.zeros((0, self.config.hidden_size), dtype=mx.bfloat16)

        embeds = self._read_embeddings(token_ids)
        hidden_states = embeds.astype(mx.bfloat16)[None, :, :]
        mx.eval(hidden_states)

        for idx, layer in enumerate(self.layers):
            with self._layer_source.layer(idx) as weights:
                hidden_states = layer(hidden_states, weights)
                mx.eval(hidden_states)

        out = hidden_states[0].astype(mx.bfloat16)
        mx.eval(out)
        return out

    def get_special_token(
        self,
        prompt: str,
        target_strs: Sequence[str],
        text_feature: mx.array,
    ) -> mx.array:
        feat = text_feature[0] if text_feature.ndim == 3 else text_feature
        pooled: list[mx.array] = []
        for target_str in target_strs:
            indices = self.tokenizer.get_target_token_indices(prompt, target_str)
            if indices:
                idx_arr = mx.array(indices, dtype=mx.uint32)
                pooled.append(mx.mean(feat[idx_arr], axis=0))
            else:
                pooled.append(mx.zeros((self.config.hidden_size,), dtype=feat.dtype))
        return mx.stack(pooled, axis=0) if pooled else mx.zeros((0, self.config.hidden_size), dtype=feat.dtype)

    def close(self) -> None:
        self._layer_source.close()

    def __enter__(self) -> "Qwen35StreamingEncoder":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "ALT_MANIFEST_FILENAME",
    "CJK_PATTERN",
    "DEFAULT_MAX_LENGTH",
    "MANIFEST_FILENAME",
    "N_LAYERS_USED",
    "F32RMSNorm",
    "Magi2Qwen35Tokenizer",
    "QuantSpec",
    "QuantTensorSpec",
    "Qwen35DecoderLayer",
    "Qwen35FullAttention",
    "Qwen35GatedDeltaNet",
    "Qwen35MLP",
    "Qwen35StreamingEncoder",
    "Qwen35TextConfig",
    "convert_qwen35_text_encoder",
]
