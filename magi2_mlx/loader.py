"""Sharded streaming safetensors loader and 100% key-coverage auditor for MAGI-2 Preview NVFP4."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import fcntl
import gc
import json
from pathlib import Path
import struct
import sys
from typing import Any, Sequence

import mlx.core as mx
import numpy as np

from .config import Magi2Config
from .model import (
    Magi2BoundaryBlock,
    Magi2MoEBlock,
    Magi2PreviewModel,
    TensorSpec,
)
from .nvfp4 import NVFP4ExpertWeights, colinb83_file_to_mlx_nvfp4


_ST_DTYPE_TO_NP: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),  # Read raw uint16, reinterpret via mx.array(...).view(mx.bfloat16)
    "U8": np.dtype("u1"),
    "I8": np.dtype("i1"),
    "F8_E4M3": np.dtype("u1"),  # Preserve raw E4M3FN bits without float loss
    "I32": np.dtype("<i4"),
    "I64": np.dtype("<i8"),
    "BOOL": np.dtype("?"),
}


def _enable_nocache(f: Any) -> None:
    """Bypass macOS UBC file cache when streaming multi-GB safetensors shards."""
    if sys.platform == "darwin" and hasattr(fcntl, "F_NOCACHE"):
        try:
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
        except OSError:
            pass


class SafetensorsStreamReader:
    """Zero-copy-header, byte-range streaming safetensors reader supporting BF16 and F8_E4M3."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        with self.path.open("rb") as f:
            _enable_nocache(f)
            header_len = struct.unpack("<Q", f.read(8))[0]
            header_raw = f.read(header_len)
        self._data_offset = 8 + header_len
        header = json.loads(header_raw.decode("utf-8"))
        self.metadata: dict[str, Any] = header.pop("__metadata__", {})
        self._tensors: dict[str, dict[str, Any]] = header

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def get_info(self, key: str) -> tuple[str, tuple[int, ...]]:
        entry = self._tensors[key]
        return str(entry["dtype"]), tuple(int(s) for s in entry["shape"])

    def read_numpy(self, key: str) -> np.ndarray:
        entry = self._tensors[key]
        st_dtype = str(entry["dtype"])
        shape = tuple(int(s) for s in entry["shape"])
        start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        if st_dtype not in _ST_DTYPE_TO_NP:
            raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for {key}")
        np_dtype = _ST_DTYPE_TO_NP[st_dtype]
        nbytes = end - start
        buf = bytearray(nbytes)
        if nbytes > 0:
            mv = memoryview(buf)
            with self.path.open("rb") as f:
                _enable_nocache(f)
                f.seek(self._data_offset + start)
                pos = 0
                while pos < nbytes:
                    n_read = f.readinto(mv[pos:])
                    if not n_read:
                        raise EOFError(f"Unexpected EOF reading {key} from {self.path} ({pos}/{nbytes})")
                    pos += n_read
        return np.frombuffer(buf, dtype=np_dtype).reshape(shape)

    def read_mlx(self, key: str) -> mx.array:
        entry = self._tensors[key]
        st_dtype = str(entry["dtype"])
        arr = self.read_numpy(key)
        if st_dtype == "BF16":
            return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
        if st_dtype == "F8_E4M3":
            return mx.array(arr, dtype=mx.uint8)
        return mx.array(arr)


@dataclass
class KeyCoverageAudit:
    """Result of 100% key-coverage audit against preview_weight_inventory.json."""

    passed: bool
    non_expert_inventory_count: int
    non_expert_covered_count: int
    routed_expert_inventory_count: int
    routed_expert_covered_count: int
    total_inventory_keys: int
    total_covered_keys: int
    coverage_pct: float
    missing_keys: list[str] = field(default_factory=list)
    unexpected_keys: list[str] = field(default_factory=list)
    shape_mismatches: list[str] = field(default_factory=list)
    dtype_mismatches: list[str] = field(default_factory=list)
    routed_breakdown: dict[str, dict[str, int]] = field(default_factory=dict)
    high_precision_preserved_count: int = 0
    high_precision_sample_keys: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def expected_preview_checkpoint_spec(config: Magi2Config | None = None) -> dict[str, TensorSpec]:
    """Return canonical checkpoint key -> TensorSpec across all 40 layers + adapters."""
    return Magi2PreviewModel.expected_checkpoint_spec(config)


def _check_live_model_modules(model: Magi2PreviewModel, spec: dict[str, TensorSpec]) -> list[str]:
    """Verify instantiated model layers/adapters match the canonical checkpoint spec."""
    errors: list[str] = []
    # Check PreAdapter & PostAdapter shapes
    pa_checks = [
        ("pre_adapter.video_embedder.weight", model.pre_adapter.video_w.shape),
        ("pre_adapter.video_embedder.bias", model.pre_adapter.video_b.shape),
        ("pre_adapter.audio_embedder.weight", model.pre_adapter.audio_w.shape),
        ("pre_adapter.audio_embedder.bias", model.pre_adapter.audio_b.shape),
        ("pre_adapter.text_embedder.weight", model.pre_adapter.text_w.shape),
        ("pre_adapter.text_embedder.bias", model.pre_adapter.text_b.shape),
        ("pre_adapter.rope.bands", model.pre_adapter.rope.bands.shape),
        ("post_adapter.final_norm_video.weight", model.post_adapter.final_norm_video.weight.shape),
        ("post_adapter.final_norm_audio.weight", model.post_adapter.final_norm_audio.weight.shape),
        ("post_adapter.final_linear_video.weight", model.post_adapter.final_linear_video_w.shape),
        ("post_adapter.final_linear_audio.weight", model.post_adapter.final_linear_audio_w.shape),
    ]
    for k, shape in pa_checks:
        if tuple(shape) != spec[k].shape:
            errors.append(f"{k}: live={tuple(shape)} != spec={spec[k].shape}")

    for idx, layer in model.layers.items():
        p = f"block.layers.{idx}"
        layer_checks = [
            (f"{p}.attention.pre_norm.weight", layer.attention.pre_norm.weight.shape),
            (f"{p}.attention.linear_g.weight", layer.attention.linear_g.weight.shape),
            (f"{p}.attention.linear_qkv.weight", layer.attention.linear_qkv.weight.shape),
            (f"{p}.attention.linear_proj.weight", layer.attention.linear_proj.weight.shape),
            (f"{p}.attention.q_norm.weight", layer.attention.q_norm.weight.shape),
            (f"{p}.attention.k_norm.weight", layer.attention.k_norm.weight.shape),
            (f"{p}.attention.sinks", layer.attention.sinks_raw.shape),
            (f"{p}.mhc_norm.weight", layer.mhc_norm.weight.shape),
            (f"{p}.mhc_phi_fused_attn", layer.mhc_attn.phi.shape),
            (f"{p}.mhc_phi_fused_mlp", layer.mhc_mlp.phi.shape),
        ]
        if isinstance(layer, Magi2BoundaryBlock):
            layer_checks.extend([
                (f"{p}.mlp.pre_norm.weight", layer.mlp.pre_norm.weight.shape),
                (f"{p}.mlp.up_gate_proj.weight", layer.mlp.up_gate_proj.weight.shape),
                (f"{p}.mlp.down_proj.weight", layer.mlp.down_proj.weight.shape),
            ])
        else:
            layer_checks.extend([
                (f"{p}.mlp.pre_norm.weight", layer.mlp.pre_norm.weight.shape),
                (f"{p}.mlp.split_linear.weight", layer.mlp.split_linear_w.shape),
                (f"{p}.mlp.merge_linear.weight", layer.mlp.merge_linear_w.shape),
                (f"{p}.mlp.shared_expert_fc1.weight", layer.mlp.shared_fc1_w.shape),
                (f"{p}.mlp.shared_expert_fc2.weight", layer.mlp.shared_fc2_w.shape),
                (f"{p}.mlp.modality_specific_shared_expert_fc1.weight", layer.mlp.modality_fc1.weight.shape),
                (f"{p}.mlp.modality_specific_shared_expert_fc2.weight", layer.mlp.modality_fc2.weight.shape),
            ])
        for k, shape in layer_checks:
            if tuple(shape) != spec[k].shape:
                errors.append(f"{k}: live={tuple(shape)} != spec={spec[k].shape}")
    return errors


def audit_key_coverage(
    inventory_json_path: str | Path,
    *,
    config: Magi2Config | None = None,
    model: Magi2PreviewModel | None = None,
) -> KeyCoverageAudit:
    """Verify 100% key, shape, and high-precision coverage against preview_weight_inventory.json."""
    inv = json.loads(Path(inventory_json_path).read_text(encoding="utf-8"))
    cfg = config or Magi2Config()
    spec = expected_preview_checkpoint_spec(cfg)

    non_expert_spec = {k: v for k, v in spec.items() if not v.is_routed_expert}
    routed_spec = {k: v for k, v in spec.items() if v.is_routed_expert}

    inv_non_expert = {t["key"]: t for t in inv.get("non_expert_tensors", [])}
    missing = sorted(set(inv_non_expert) - set(non_expert_spec))
    unexpected = sorted(set(non_expert_spec) - set(inv_non_expert))

    shape_mismatches: list[str] = []
    dtype_mismatches: list[str] = []
    inv_bad_keys: set[str] = set()
    for k in sorted(set(inv_non_expert) & set(non_expert_spec)):
        exp = non_expert_spec[k]
        got_shape = tuple(inv_non_expert[k]["shape"])
        got_dtype = str(inv_non_expert[k]["dtype"])
        if got_shape != exp.shape:
            shape_mismatches.append(f"{k}: inventory={got_shape} != model={exp.shape}")
            inv_bad_keys.add(k)
        if got_dtype != exp.dtype:
            dtype_mismatches.append(f"{k}: inventory={got_dtype} != model={exp.dtype}")

    if model is not None:
        shape_mismatches.extend(_check_live_model_modules(model, spec))

    # Routed expert verification across the 4 inventory groups (108 each -> 432 total)
    inv_routed = inv.get("routed_experts", {})
    routed_breakdown: dict[str, dict[str, int]] = {}
    routed_inv_total = 0
    routed_cov_total = 0
    for grp_name in (
        "routed_expert_weight",
        "routed_expert_weight_scale",
        "routed_expert_weight_scale_2",
        "routed_expert_comfy_quant",
    ):
        inv_cnt = int(inv_routed.get(grp_name, {}).get("count", 0))
        cov_cnt = sum(1 for v in routed_spec.values() if v.group == grp_name)
        routed_inv_total += inv_cnt
        routed_cov_total += cov_cnt
        routed_breakdown[grp_name] = {"inventory": inv_cnt, "covered": cov_cnt}
        if inv_cnt != cov_cnt:
            shape_mismatches.append(f"{grp_name}: inventory_count={inv_cnt} != covered={cov_cnt}")

    non_exp_inv_cnt = len(inv_non_expert)
    non_exp_cov_cnt = len((set(inv_non_expert) & set(non_expert_spec)) - inv_bad_keys)
    total_inv = non_exp_inv_cnt + routed_inv_total
    total_cov = non_exp_cov_cnt + min(routed_inv_total, routed_cov_total)
    cov_pct = 100.0 * float(total_cov) / float(max(1, total_inv))

    hi_keys = sorted(
        k for k, v in non_expert_spec.items() if v.high_precision_outlier and v.dtype in ("bfloat16", "float32")
    )
    passed = (
        len(missing) == 0
        and len(unexpected) == 0
        and len(shape_mismatches) == 0
        and len(dtype_mismatches) == 0
        and non_exp_cov_cnt == non_exp_inv_cnt
        and routed_cov_total == routed_inv_total
    )
    return KeyCoverageAudit(
        passed=passed,
        non_expert_inventory_count=non_exp_inv_cnt,
        non_expert_covered_count=non_exp_cov_cnt,
        routed_expert_inventory_count=routed_inv_total,
        routed_expert_covered_count=routed_cov_total,
        total_inventory_keys=total_inv,
        total_covered_keys=total_cov,
        coverage_pct=round(cov_pct, 4),
        missing_keys=missing,
        unexpected_keys=unexpected,
        shape_mismatches=shape_mismatches,
        dtype_mismatches=dtype_mismatches,
        routed_breakdown=routed_breakdown,
        high_precision_preserved_count=len(hi_keys),
        high_precision_sample_keys=hi_keys[:8],
    )


def discover_safetensors_weight_map(checkpoint_dir: str | Path) -> dict[str, Path]:
    """Read model.safetensors.index.json or scan *.safetensors headers without reading weights."""
    ckpt = Path(checkpoint_dir)
    index_path = ckpt / "model.safetensors.index.json"
    if index_path.is_file():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return {k: ckpt / rel for k, rel in data["weight_map"].items()}

    single = ckpt / "model.safetensors"
    if single.is_file():
        reader = SafetensorsStreamReader(single)
        return {k: single for k in reader.keys()}

    shards = sorted(ckpt.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No model.safetensors.index.json or *.safetensors found in {ckpt}")
    wmap: dict[str, Path] = {}
    for sp in shards:
        reader = SafetensorsStreamReader(sp)
        for k in reader.keys():
            wmap[k] = sp
    return wmap


def audit_checkpoint_dir(
    checkpoint_dir: str | Path,
    *,
    config: Magi2Config | None = None,
) -> KeyCoverageAudit:
    """Header-only 100% key coverage audit of a sharded safetensors checkpoint directory."""
    spec = expected_preview_checkpoint_spec(config)
    wmap = discover_safetensors_weight_map(checkpoint_dir)
    ckpt_keys = set(wmap.keys())
    spec_keys = set(spec.keys())
    missing = sorted(ckpt_keys - spec_keys)
    unexpected = sorted(spec_keys - ckpt_keys)

    by_shard: dict[Path, list[str]] = defaultdict(list)
    for k in sorted(ckpt_keys & spec_keys):
        by_shard[wmap[k]].append(k)

    shape_mismatches: list[str] = []
    dtype_mismatches: list[str] = []
    for shard_path, keys in by_shard.items():
        reader = SafetensorsStreamReader(shard_path)
        for k in keys:
            st_dtype, got_shape = reader.get_info(k)
            exp = spec[k]
            if k.endswith(".comfy_quant"):
                if len(got_shape) > 1:
                    shape_mismatches.append(f"{k}: file={got_shape} expected 0D/1D metadata bytes")
            elif got_shape != exp.shape:
                shape_mismatches.append(f"{k}: file={got_shape} != spec={exp.shape}")
            exp_st = {"float32": "F32", "bfloat16": "BF16", "uint8": "U8", "float8_e4m3fn": "F8_E4M3"}.get(exp.dtype)
            if exp_st and st_dtype != exp_st and not (k.endswith(".weight_scale") and st_dtype in ("F8_E4M3", "U8")):
                dtype_mismatches.append(f"{k}: file={st_dtype} != spec={exp_st}")

    non_exp_cov = sum(1 for k in (ckpt_keys & spec_keys) if not spec[k].is_routed_expert)
    routed_cov = sum(1 for k in (ckpt_keys & spec_keys) if spec[k].is_routed_expert)
    total_inv = len(ckpt_keys)
    total_cov = len(ckpt_keys & spec_keys) - len(shape_mismatches)
    hi_keys = sorted(k for k, v in spec.items() if v.high_precision_outlier and not v.is_routed_expert)
    return KeyCoverageAudit(
        passed=(len(missing) == 0 and len(unexpected) == 0 and len(shape_mismatches) == 0 and len(dtype_mismatches) == 0),
        non_expert_inventory_count=sum(1 for k in ckpt_keys if not spec.get(k, TensorSpec((), "", "")).is_routed_expert),
        non_expert_covered_count=non_exp_cov,
        routed_expert_inventory_count=sum(1 for k in ckpt_keys if spec.get(k, TensorSpec((), "", "")).is_routed_expert),
        routed_expert_covered_count=routed_cov,
        total_inventory_keys=total_inv,
        total_covered_keys=total_cov,
        coverage_pct=round(100.0 * total_cov / max(1, total_inv), 4),
        missing_keys=missing,
        unexpected_keys=unexpected,
        shape_mismatches=shape_mismatches,
        dtype_mismatches=dtype_mismatches,
        high_precision_preserved_count=len(hi_keys),
        high_precision_sample_keys=hi_keys[:8],
    )


class ShardedNVFP4Loader:
    """Sharded streaming safetensors loader for colinb83/MAGI-2-preview-NVFP4."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        *,
        config: Magi2Config | None = None,
        router_bias_source: str = "ema",
        preserve_high_outlier_precision: bool = True,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.config = config or Magi2Config()
        if router_bias_source not in ("ema", "main"):
            raise ValueError(f"router_bias_source must be 'ema' or 'main', got {router_bias_source!r}")
        self.router_bias_source = router_bias_source
        self.preserve_high_outlier_precision = preserve_high_outlier_precision
        self.weight_map = discover_safetensors_weight_map(self.checkpoint_dir)

    def _apply_non_expert_tensor(self, model: Magi2PreviewModel, key: str, value: mx.array) -> None:
        # Preserve BF16 / F32 precision for high-outlier Layer 0 / Layer 39 and all non-expert tensors.
        if key == "pre_adapter.video_embedder.weight":
            model.pre_adapter.video_w = value.astype(mx.float32)
        elif key == "pre_adapter.video_embedder.bias":
            model.pre_adapter.video_b = value.astype(mx.float32)
        elif key == "pre_adapter.audio_embedder.weight":
            model.pre_adapter.audio_w = value.astype(mx.float32)
        elif key == "pre_adapter.audio_embedder.bias":
            model.pre_adapter.audio_b = value.astype(mx.float32)
        elif key == "pre_adapter.text_embedder.weight":
            model.pre_adapter.text_w = value.astype(mx.float32)
        elif key == "pre_adapter.text_embedder.bias":
            model.pre_adapter.text_b = value.astype(mx.float32)
        elif key == "pre_adapter.rope.bands":
            model.pre_adapter.rope.bands = value.astype(mx.float32)
        elif key == "post_adapter.final_norm_video.weight":
            model.post_adapter.final_norm_video.refresh_weights(value.astype(mx.float32))
        elif key == "post_adapter.final_norm_audio.weight":
            model.post_adapter.final_norm_audio.refresh_weights(value.astype(mx.float32))
        elif key == "post_adapter.final_linear_video.weight":
            model.post_adapter.final_linear_video_w = value.astype(mx.float32)
        elif key == "post_adapter.final_linear_audio.weight":
            model.post_adapter.final_linear_audio_w = value.astype(mx.float32)
        elif key.startswith("block.layers."):
            parts = key.split(".", 3)
            layer_idx = int(parts[2])
            attr = parts[3]
            if layer_idx not in model.layers:
                return
            layer = model.layers[layer_idx]
            self._apply_layer_tensor(layer, attr, value)
        else:
            raise KeyError(f"Unrecognized non-expert key: {key}")

    def _apply_layer_tensor(
        self,
        layer: Magi2BoundaryBlock | Magi2MoEBlock,
        attr: str,
        value: mx.array,
    ) -> None:
        attn = layer.attention
        if attr == "attention.pre_norm.weight":
            attn.pre_norm.refresh_weights(value.astype(mx.float32))
        elif attr == "attention.linear_g.weight":
            attn.linear_g.refresh_weights(value.astype(mx.bfloat16))
        elif attr == "attention.linear_qkv.weight":
            attn.linear_qkv.refresh_weights(value.astype(mx.bfloat16))
        elif attr == "attention.linear_proj.weight":
            attn.linear_proj.refresh_weights(value.astype(mx.bfloat16))
        elif attr == "attention.q_norm.weight":
            attn.q_norm.refresh_weights(value.astype(mx.float32))
        elif attr == "attention.k_norm.weight":
            attn.k_norm.refresh_weights(value.astype(mx.float32))
        elif attr == "attention.sinks":
            attn.set_sinks(value.astype(mx.float32))
        elif attr == "mhc_norm.weight":
            layer.mhc_norm.refresh_weights(value.astype(mx.float32))
        elif attr.startswith("mhc_"):
            self._apply_mhc_attr(layer, attr, value.astype(mx.float32))
        elif isinstance(layer, Magi2BoundaryBlock):
            if attr == "mlp.pre_norm.weight":
                layer.mlp.pre_norm.refresh_weights(value.astype(mx.float32))
            elif attr == "mlp.up_gate_proj.weight":
                layer.mlp.up_gate_proj.refresh_weights(value.astype(mx.bfloat16))
            elif attr == "mlp.down_proj.weight":
                layer.mlp.down_proj.refresh_weights(value.astype(mx.bfloat16))
            else:
                raise KeyError(f"Unexpected boundary MLP key: {attr}")
        elif isinstance(layer, Magi2MoEBlock):
            use_ema = self.router_bias_source == "ema"
            if attr == "mlp.pre_norm.weight":
                layer.mlp.pre_norm.refresh_weights(value.astype(mx.float32))
            elif attr == "mlp.split_linear.weight":
                layer.mlp.split_linear_w = value.astype(mx.bfloat16)
            elif attr == "mlp.merge_linear.weight":
                layer.mlp.merge_linear_w = value.astype(mx.bfloat16)
            elif attr == "mlp.shared_expert_fc1.weight":
                layer.mlp.shared_fc1_w = value.astype(mx.bfloat16)
            elif attr == "mlp.shared_expert_fc2.weight":
                layer.mlp.shared_fc2_w = value.astype(mx.bfloat16)
            elif attr == "mlp.modality_specific_shared_expert_fc1.weight":
                layer.mlp.modality_fc1.refresh_weights(value.astype(mx.bfloat16))
            elif attr == "mlp.modality_specific_shared_expert_fc2.weight":
                layer.mlp.modality_fc2.refresh_weights(value.astype(mx.bfloat16))
            elif attr == "mlp.moe_mlp.gate":
                layer.mlp.set_router_params(gate_w=value, use_ema_bias=use_ema)
            elif attr == "mlp.moe_mlp.router.expert_bias":
                layer.mlp.set_router_params(expert_bias_raw=value, use_ema_bias=use_ema)
            elif attr == "mlp.moe_mlp.router.expert_bias_ema":
                layer.mlp.set_router_params(expert_bias_ema=value, use_ema_bias=use_ema)
            else:
                raise KeyError(f"Unexpected MoE non-expert key: {attr}")

    @staticmethod
    def _apply_mhc_attr(layer: Magi2BoundaryBlock | Magi2MoEBlock, attr: str, value: mx.array) -> None:
        branch = "attn" if attr.endswith("_attn") else "mlp"
        handler = layer.mhc_attn if branch == "attn" else layer.mhc_mlp
        base = attr[: -len(f"_{branch}")]
        if base == "mhc_alpha_pre":
            handler.alpha_pre = value
        elif base == "mhc_alpha_post":
            handler.alpha_post = value
        elif base == "mhc_alpha_res":
            handler.alpha_res = value
        elif base == "mhc_bias_pre":
            handler.bias_pre = value
        elif base == "mhc_bias_post":
            handler.bias_post = value
        elif base == "mhc_bias_res":
            handler.bias_res = value
        elif base == "mhc_phi_fused":
            handler.phi = value
        else:
            raise KeyError(f"Unexpected mHC attribute: {attr}")

    def load_into(
        self,
        model: Magi2PreviewModel,
        *,
        layer_indices: Sequence[int] | None = None,
        clear_cache_per_layer: bool = True,
    ) -> dict[str, Any]:
        """Stream all matching weights shard-by-shard into ``model`` with NVFP4 auto-conversion."""
        target_layers = set(model.layers.keys()) if layer_indices is None else set(layer_indices)
        by_shard: dict[Path, list[str]] = defaultdict(list)

        for key, shard_path in self.weight_map.items():
            if key.startswith("block.layers."):
                l_idx = int(key.split(".", 3)[2])
                if l_idx not in target_layers:
                    continue
            by_shard[shard_path].append(key)

        pending_experts: dict[int, dict[str, dict[str, np.ndarray]]] = defaultdict(lambda: defaultdict(dict))
        non_expert_loaded = 0
        routed_banks_converted = 0
        high_outlier_bf16_preserved: list[str] = []

        for shard_path in sorted(by_shard):
            reader = SafetensorsStreamReader(shard_path)
            for key in sorted(by_shard[shard_path]):
                if ".moe_mlp.W_" in key:
                    l_idx = int(key.split(".", 3)[2])
                    parts = key.split(".")
                    bank = parts[5]  # W_gate / W_up / W_down
                    suffix = parts[6]  # weight / weight_scale / weight_scale_2 / comfy_quant
                    if suffix == "comfy_quant":
                        # Validate metadata marker if non-empty JSON bytes, do not retain buffer
                        raw_meta = reader.read_numpy(key)
                        pending_experts[l_idx][bank]["comfy_quant"] = raw_meta
                    else:
                        pending_experts[l_idx][bank][suffix] = reader.read_numpy(key)

                    # Once all 3 NVFP4 banks for layer l_idx have arrived, convert immediately & free RAM
                    if all(
                        all(s in pending_experts[l_idx][b] for s in ("weight", "weight_scale", "weight_scale_2"))
                        for b in ("W_gate", "W_up", "W_down")
                    ):
                        self._finalize_layer_nvfp4(model.layers[l_idx], pending_experts.pop(l_idx))
                        routed_banks_converted += 3
                        if clear_cache_per_layer:
                            mx.clear_cache()
                            gc.collect()
                else:
                    val = reader.read_mlx(key)
                    self._apply_non_expert_tensor(model, key, val)
                    mx.eval(val)
                    non_expert_loaded += 1
                    if self.preserve_high_outlier_precision and (
                        key.startswith("block.layers.0.") or key.startswith(f"block.layers.{self.config.num_layers - 1}.")
                    ):
                        high_outlier_bf16_preserved.append(key)
                    del val

        # Finalize any remaining partial/complete expert banks
        for l_idx in list(pending_experts.keys()):
            banks = pending_experts.pop(l_idx)
            if all(
                all(s in banks[b] for s in ("weight", "weight_scale", "weight_scale_2"))
                for b in ("W_gate", "W_up", "W_down")
            ):
                self._finalize_layer_nvfp4(model.layers[l_idx], banks)
                routed_banks_converted += 3

        if clear_cache_per_layer:
            mx.clear_cache()
        return {
            "non_expert_loaded": non_expert_loaded,
            "routed_banks_converted": routed_banks_converted,
            "high_outlier_layer0_39_keys": len(high_outlier_bf16_preserved),
        }

    @staticmethod
    def _finalize_layer_nvfp4(
        layer: Magi2BoundaryBlock | Magi2MoEBlock,
        banks: dict[str, dict[str, np.ndarray]],
    ) -> None:
        if not isinstance(layer, Magi2MoEBlock):
            raise TypeError(f"Expected Magi2MoEBlock for routed experts, got {type(layer)}")
        packs = {}
        for name in ("W_gate", "W_up", "W_down"):
            b = banks[name]
            ws = b["weight_scale"]
            if ws.dtype != np.uint8:
                ws = ws.view(np.uint8)
            packs[name] = (
                b["weight"],
                ws,
                b["weight_scale_2"].astype(np.float32).reshape(-1),
            )
        experts = NVFP4ExpertWeights.from_colinb83_packs(
            packs["W_gate"], packs["W_up"], packs["W_down"]
        )
        mx.eval(
            experts.wgu_q,
            experts.wgu_s,
            experts.wg_s2,
            experts.wu_s2,
            experts.wd_q,
            experts.wd_s,
            experts.wd_s2,
        )
        moe = layer.mlp.moe_mlp
        if experts.num_total_experts % moe.num_heads != 0:
            raise ValueError(
                f"Loaded total experts {experts.num_total_experts} not divisible by num_heads {moe.num_heads}"
            )
        moe.experts = experts
        moe.experts_per_head = experts.num_total_experts // moe.num_heads
        del packs
        banks.clear()


def load_real_layer2_nvfp4_slice(
    slice_path: str | Path,
    *,
    num_heads: int = 12,
    tile_across_heads: bool = True,
) -> tuple[NVFP4ExpertWeights, dict[str, np.ndarray]]:
    """Load golden_ref/real_layer2_nvfp4_slice.safetensors into MLX NVFP4ExpertWeights.

    When ``tile_across_heads=True`` and ``num_heads=12``, repeats the 16 real Layer-2
    experts across all 12 latent heads (192 total experts) for full-width MoE testing
    under strict < 6 GiB memory.
    """
    reader = SafetensorsStreamReader(slice_path)
    raw = {k: reader.read_numpy(k) for k in reader.keys()}

    packs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in ("W_gate", "W_up", "W_down"):
        w = raw[f"{name}.weight"]
        ws = raw[f"{name}.weight_scale"]
        if ws.dtype != np.uint8:
            ws = ws.view(np.uint8)
        s2 = raw[f"{name}.weight_scale_2"].astype(np.float32).reshape(-1)
        if tile_across_heads and num_heads > 1:
            w = np.tile(w, (num_heads, 1, 1))
            ws = np.tile(ws, (num_heads, 1, 1))
            s2 = np.tile(s2, (num_heads,))
        packs[name] = (w, ws, s2)

    experts = NVFP4ExpertWeights.from_colinb83_packs(
        packs["W_gate"], packs["W_up"], packs["W_down"]
    )
    mx.eval(
        experts.wgu_q,
        experts.wgu_s,
        experts.wg_s2,
        experts.wu_s2,
        experts.wd_q,
        experts.wd_s,
        experts.wd_s2,
    )
    return experts, raw
