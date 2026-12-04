"""Verification & benchmark suite for magi2_accel_ext (LoRA runtime + Self-Block-Sparse SDPA).

Usage:
    # Stage 1 (PyTorch CPU):
    python test_accel_ext.py --stage 1
    # Stage 2 (MLX GPU):
    python test_accel_ext.py --stage 2
    # Or run both stages from MLX venv:
    python test_accel_ext.py --stage all
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

EXT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXT_DIR.parent
ARTIFACTS_DIR = EXT_DIR / "_test_artifacts"
REPORT_PATH = EXT_DIR / "verify_report.json"

PT_PYTHON = Path(os.environ.get("MAGI2_TORCH_PYTHON", sys.executable))


def _rel_l2_np(a: "np.ndarray", b: "np.ndarray") -> float:
    import numpy as np

    af = np.asarray(a, dtype=np.float32)
    bf = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(bf))
    if denom == 0.0:
        return float(np.linalg.norm(af - bf))
    return float(np.linalg.norm(af - bf) / denom)


def _max_abs_np(a: "np.ndarray", b: "np.ndarray") -> float:
    import numpy as np

    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


# ---------------------------------------------------------------------------
# Stage 1: PyTorch CPU reference generation
# ---------------------------------------------------------------------------
def run_stage1() -> None:
    import numpy as np
    from safetensors.torch import save_file
    import torch
    import torch.nn.functional as F

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)

    # Miniature checkpoint-faithful config shapes (kept << 10 MiB total)
    dim = 256
    num_heads = 2
    head_dim = 128
    dense_inter = 256
    shared_dim = 96
    moe_num_heads = 4
    moe_e_per_head = 8
    moe_d_head = 64
    n_mhc = 4
    stream_dim = n_mhc * dim
    mhc_proj = 2 * n_mhc + n_mhc * n_mhc
    vid_c = 48
    aud_c = 64
    txt_c = 64
    rank = 8
    alpha = 16.0
    scale = alpha / rank

    def pt_grouped_linear(x: torch.Tensor, w: torch.Tensor, counts: tuple[int, ...] | None) -> torch.Tensor:
        if counts is None or len(counts) == 1:
            return F.linear(x, w)
        groups = len(counts)
        out_f = w.shape[0] // groups
        chunks = w.view(groups, out_f, w.shape[1])
        parts = []
        off = 0
        for c, wc in zip(counts, chunks):
            if c > 0:
                parts.append(F.linear(x[off : off + c], wc))
                off += c
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def make_pair(groups: int, out_f: int, in_f: int, seed_offset: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(1000 + seed_offset)
        w = (torch.randn(groups * out_f, in_f, generator=g, dtype=torch.float32) * 0.05)
        a = (torch.randn(groups, rank, in_f, generator=g, dtype=torch.float32) * 0.1)
        b = (torch.randn(groups, out_f, rank, generator=g, dtype=torch.float32) * 0.1)
        return w, a, b

    # Targets covering BOTH boundary layer 0 (groups=3) and MoE layer 2 (groups=1 & groups=3)
    target_specs: list[tuple[str, int, int, int, tuple[int, ...] | None]] = [
        ("block.layers.0.attention.linear_qkv", 3, 3 * dim, dim, (7, 3, 5)),
        ("block.layers.0.attention.linear_g", 3, num_heads, dim, (7, 3, 5)),
        ("block.layers.0.attention.linear_proj", 3, dim, dim, (7, 3, 5)),
        ("block.layers.0.mlp.up_gate_proj", 3, 2 * dense_inter, dim, (7, 3, 5)),
        ("block.layers.0.mlp.down_proj", 3, dim, dense_inter, (7, 3, 5)),
        ("layers.2.attention.linear_qkv", 1, 3 * dim, dim, None),
        ("layers.2.attention.linear_proj", 1, dim, dim, None),
        ("layers.2.mlp.split_linear", 1, dim, dim, None),
        ("layers.2.mlp.merge_linear", 1, dim, dim, None),
        ("layers.2.mlp.shared_expert_fc1", 1, 2 * shared_dim, dim, None),
        ("layers.2.mlp.shared_expert_fc2", 1, dim, shared_dim, None),
        ("layers.2.mlp.modality_specific_shared_expert_fc1", 3, 2 * shared_dim, dim, (7, 3, 5)),
        ("layers.2.mlp.modality_specific_shared_expert_fc2", 3, dim, shared_dim, (7, 3, 5)),
    ]

    adapter_tensors: dict[str, torch.Tensor] = {}
    adapter_tensors_v2: dict[str, torch.Tensor] = {}
    base_tensors: dict[str, torch.Tensor] = {}
    ref_tensors: dict[str, torch.Tensor] = {}

    for idx, (path, groups, out_f, in_f, counts) in enumerate(target_specs):
        w, a, b = make_pair(groups, out_f, in_f, idx)
        # Input tensor [15, in_f]
        gx = torch.Generator().manual_seed(5000 + idx)
        x = torch.randn(15, in_f, generator=gx, dtype=torch.float32) * 0.3

        adapter_tensors[f"lora.{path}.A"] = a
        adapter_tensors[f"lora.{path}.B"] = b
        # Second adapter for hot-swap test
        adapter_tensors_v2[f"lora.{path}.A"] = a * 0.5
        adapter_tensors_v2[f"lora.{path}.B"] = -b * 0.75

        base_tensors[f"base.{path}.w"] = w
        base_tensors[f"in.{path}.x"] = x

        delta_fp32 = torch.bmm(b, a) * scale
        w_fp32_merged = w + delta_fp32.reshape(w.shape)
        w_fp32_half = w + (delta_fp32 * 0.5).reshape(w.shape)

        y_fp32_base = pt_grouped_linear(x, w, counts)
        y_fp32_merged = pt_grouped_linear(x, w_fp32_merged, counts)
        y_fp32_half = pt_grouped_linear(x, w_fp32_half, counts)

        w_bf16 = w.to(torch.bfloat16)
        x_bf16 = x.to(torch.bfloat16)
        w_bf16_merged = w_bf16 + delta_fp32.reshape(w.shape).to(torch.bfloat16)
        y_bf16_merged = pt_grouped_linear(x_bf16, w_bf16_merged, counts).to(torch.float32)

        ref_tensors[f"ref_w_fp32_s10.{path}"] = w_fp32_merged
        ref_tensors[f"ref_w_fp32_s05.{path}"] = w_fp32_half
        ref_tensors[f"ref_w_bf16_s10.{path}"] = w_bf16_merged.to(torch.float32)
        ref_tensors[f"ref_fp32_base.{path}"] = y_fp32_base
        ref_tensors[f"ref_fp32_s10.{path}"] = y_fp32_merged
        ref_tensors[f"ref_fp32_s05.{path}"] = y_fp32_half
        ref_tensors[f"ref_bf16_s10.{path}"] = y_bf16_merged

    # Native parameters (norms, sinks, router, mhc, pre/post adapters)
    native_specs: dict[str, torch.Tensor] = {
        "block.layers.0.attention.sinks": torch.randn(1, num_heads, dtype=torch.float32) * 0.4,
        "block.layers.0.attention.pre_norm.weight": torch.randn(3 * dim, dtype=torch.float32) * 0.1,
        "block.layers.0.attention.q_norm.weight": torch.randn(3 * head_dim, dtype=torch.float32) * 0.1,
        "block.layers.0.attention.k_norm.weight": torch.randn(3 * head_dim, dtype=torch.float32) * 0.1,
        "block.layers.0.mhc_norm.weight": torch.randn(3 * stream_dim, dtype=torch.float32) * 0.1,
        "block.layers.0.mhc_alpha_pre_attn": torch.tensor([0.25], dtype=torch.float32),
        "block.layers.0.mhc_bias_res_mlp": torch.randn(n_mhc, n_mhc, dtype=torch.float32) * 0.05,
        "block.layers.0.mhc_phi_fused_attn": torch.randn(stream_dim, mhc_proj, dtype=torch.float32) * 0.02,
        "layers.2.mlp.moe_mlp.gate": torch.randn(moe_num_heads * moe_e_per_head, moe_d_head, dtype=torch.float32) * 0.1,
        "layers.2.mlp.router.expert_bias": torch.randn(moe_num_heads * moe_e_per_head, dtype=torch.float32) * 0.05,
        "pre_adapter.video_embedder.weight": torch.randn(stream_dim, vid_c, dtype=torch.float32) * 0.05,
        "post_adapter.final_norm_video.weight": torch.randn(stream_dim, dtype=torch.float32) * 0.1,
        "post_adapter.final_linear_video.weight": torch.randn(vid_c, stream_dim, dtype=torch.float32) * 0.05,
    }
    for k, v in native_specs.items():
        adapter_tensors[f"native.{k}"] = v
        adapter_tensors_v2[f"native.{k}"] = v * 0.5

    meta_v1 = {
        "format": "magi2-adapter-v1",
        "rank": json.dumps(rank),
        "alpha": json.dumps(alpha),
        "preset": "all+native",
    }
    meta_v2 = {
        "format": "magi2-adapter-v1",
        "rank": json.dumps(rank),
        "alpha": json.dumps(alpha),
        "preset": "swap-v2",
    }
    save_file(adapter_tensors, str(ARTIFACTS_DIR / "test_adapter.safetensors"), metadata=meta_v1)
    save_file(adapter_tensors_v2, str(ARTIFACTS_DIR / "test_adapter_v2.safetensors"), metadata=meta_v2)
    save_file({**base_tensors, **ref_tensors}, str(ARTIFACTS_DIR / "pt_parity_refs.safetensors"))

    manifest = {
        "dim": dim,
        "num_heads": num_heads,
        "head_dim": head_dim,
        "dense_inter": dense_inter,
        "shared_dim": shared_dim,
        "moe_num_heads": moe_num_heads,
        "moe_e_per_head": moe_e_per_head,
        "moe_d_head": moe_d_head,
        "vid_c": vid_c,
        "aud_c": aud_c,
        "txt_c": txt_c,
        "rank": rank,
        "alpha": alpha,
        "targets": [t[0] for t in target_specs],
        "native_keys": sorted(native_specs.keys()),
    }
    (ARTIFACTS_DIR / "stage1_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Stage 1] Saved {len(adapter_tensors)} adapter tensors & {len(ref_tensors)} PT refs to {ARTIFACTS_DIR}")


# ---------------------------------------------------------------------------
# Stage 2: MLX verification & sparse attention benchmark
# ---------------------------------------------------------------------------
def _make_mini_config(manifest: dict[str, Any]) -> Any:
    from magi2_mlx.config import Magi2Config

    return Magi2Config(
        num_layers=4,
        dense_layer_indices=(0, 1, 38, 39),
        num_heads=manifest["num_heads"],
        head_dim=manifest["head_dim"],
        dim=manifest["dim"],
        dense_intermediate_dim=manifest["dense_inter"],
        moe_num_heads=manifest["moe_num_heads"],
        moe_head_dim=manifest["moe_d_head"],
        moe_experts_per_head=manifest["moe_e_per_head"],
        moe_expert_dim=64,
        moe_top_k=4,
        shared_expert_dim=manifest["shared_dim"],
        text_dim=manifest["txt_c"],
        video_latent_channels=manifest["vid_c"],
        audio_latent_channels=manifest["aud_c"],
    )


def _populate_base_weights(model: Any, base_tensors: dict[str, Any], dtype: Any) -> None:
    import mlx.core as mx
    from magi2_accel_ext.lora_mlx import resolve_target

    for key, arr in base_tensors.items():
        if key.startswith("base.") and key.endswith(".w"):
            path = key[len("base.") : -len(".w")]
            binding = resolve_target(model, path)
            binding.setter(arr.astype(dtype))


def _run_lora_verification() -> dict[str, Any]:
    import mlx.core as mx
    import numpy as np

    from magi2_mlx.config import TokenLayout
    from magi2_mlx.model import Magi2PreviewModel, ModalityDispatcher
    from magi2_accel_ext.lora_mlx import apply_adapter, resolve_target
    from magi2_accel_ext.self_block_sparse import (
        SelfBlockSparseKVSelector,
        SelfBlockSparseProfile,
        StepAwareSparseSchedule,
    )

    manifest = json.loads((ARTIFACTS_DIR / "stage1_manifest.json").read_text(encoding="utf-8"))
    pt_refs, _ = mx.load(str(ARTIFACTS_DIR / "pt_parity_refs.safetensors"), format="safetensors", return_metadata=True)
    adapter_v1 = ARTIFACTS_DIR / "test_adapter.safetensors"
    adapter_v2 = ARTIFACTS_DIR / "test_adapter_v2.safetensors"

    cfg = _make_mini_config(manifest)
    counts = (7, 3, 5)
    targets: list[str] = manifest["targets"]
    native_keys: list[str] = manifest["native_keys"]

    def eval_target_forward(model: Any, path: str, x: mx.array) -> mx.array:
        binding = resolve_target(model, path)
        norm_p = path[len("block.") :] if path.startswith("block.") else path
        _, _, rest = norm_p.partition(".")
        idx_str, _, sub = rest.partition(".")
        layer = model.layers[int(idx_str)]
        if sub.startswith("attention."):
            gl_name = sub.split(".")[1]
            mod = getattr(layer.attention, gl_name)
            return mod(x, modality_counts=counts if mod.num_modality > 1 else None)
        if sub in ("mlp.up_gate_proj", "mlp.down_proj"):
            mod = getattr(layer.mlp, sub.split(".")[1])
            return mod(x, modality_counts=counts)
        if sub == "mlp.modality_specific_shared_expert_fc1":
            return layer.mlp.modality_fc1(x, modality_counts=counts)
        if sub == "mlp.modality_specific_shared_expert_fc2":
            return layer.mlp.modality_fc2(x, modality_counts=counts)
        w = binding.getter()
        return mx.matmul(x, w.T)

    results: dict[str, Any] = {}

    for dtype_name, dtype, tol in (("fp32", mx.float32, 1e-4), ("bf16", mx.bfloat16, 5e-3)):
        model = Magi2PreviewModel.random_synthetic(cfg, layer_indices=(0, 2), dtype=dtype, seed=42)
        _populate_base_weights(model, pt_refs, dtype)

        # Snapshot all base values before adapter merge
        all_paths = targets + native_keys
        orig_snapshots = {p: np.array(resolve_target(model, p).getter().astype(mx.float32), copy=True) for p in all_paths}

        # Synthetic E2E input for full-model forward check
        layout = TokenLayout(name="mini", width=64, height=64, num_frames_lat=2, lat_h=4, lat_w=4, num_audio_tokens=4)
        mx.random.seed(99)
        v_lat = mx.random.normal((1, cfg.video_latent_channels, 2, 4, 4), dtype=mx.float32) * 0.2
        a_lat = mx.random.normal((1, 4, cfg.audio_latent_channels), dtype=mx.float32) * 0.2
        t_emb = mx.random.normal((1, 6, cfg.text_dim), dtype=mx.float32) * 0.2
        base_pv, base_pa = model(v_lat, a_lat, t_emb, t_step=500.0, layout=layout, use_sparse=False)
        mx.eval(base_pv, base_pa)
        base_pv_np = np.array(base_pv, copy=True)
        base_pa_np = np.array(base_pa, copy=True)

        handle = apply_adapter(model, adapter_v1, alpha_scale=1.0)
        max_w_rel_s10 = 0.0
        max_rel_s10 = 0.0
        max_rel_s10_gpu_fp32 = 0.0
        per_target_s10: dict[str, float] = {}
        for p in targets:
            w_merged = np.array(resolve_target(model, p).getter().astype(mx.float32))
            w_rel = _rel_l2_np(w_merged, np.array(pt_refs[f"ref_w_{dtype_name}_s10.{p}"]))
            max_w_rel_s10 = max(max_w_rel_s10, w_rel)
            assert w_rel < tol, f"[{dtype_name}] weight {p} s=1.0 rel_l2={w_rel} >= {tol}"

            x = pt_refs[f"in.{p}.x"].astype(dtype)
            if dtype_name == "fp32":
                # IEEE-exact fp32 check on mx.cpu (M5 GPU NAX uses reduced-precision fp32 matmul ~1e-3)
                with mx.stream(mx.cpu):
                    y_cpu = eval_target_forward(model, p, x)
                    mx.eval(y_cpu)
                rel = _rel_l2_np(np.array(y_cpu.astype(mx.float32)), np.array(pt_refs[f"ref_fp32_s10.{p}"]))
                y_gpu = eval_target_forward(model, p, x)
                mx.eval(y_gpu)
                rel_gpu = _rel_l2_np(np.array(y_gpu.astype(mx.float32)), np.array(pt_refs[f"ref_fp32_s10.{p}"]))
                max_rel_s10_gpu_fp32 = max(max_rel_s10_gpu_fp32, rel_gpu)
            else:
                y = eval_target_forward(model, p, x)
                mx.eval(y)
                rel = _rel_l2_np(np.array(y.astype(mx.float32)), np.array(pt_refs[f"ref_{dtype_name}_s10.{p}"]))
            per_target_s10[p] = rel
            max_rel_s10 = max(max_rel_s10, rel)
            assert rel < tol, f"[{dtype_name}] {p} s=1.0 rel_l2={rel} >= {tol}"

        # Check set_strength(0.5)
        handle.set_strength(0.5)
        max_rel_s05 = 0.0
        if dtype_name == "fp32":
            for p in targets:
                x = pt_refs[f"in.{p}.x"].astype(dtype)
                with mx.stream(mx.cpu):
                    y = eval_target_forward(model, p, x)
                    mx.eval(y)
                rel = _rel_l2_np(np.array(y.astype(mx.float32)), np.array(pt_refs[f"ref_fp32_s05.{p}"]))
                max_rel_s05 = max(max_rel_s05, rel)
                assert rel < tol, f"[{dtype_name}] {p} s=0.5 rel_l2={rel} >= {tol}"

        # Verify forward changes when merged
        merged_pv, merged_pa = model(v_lat, a_lat, t_emb, t_step=500.0, layout=layout, use_sparse=False)
        mx.eval(merged_pv, merged_pa)
        assert _max_abs_np(np.array(merged_pv), base_pv_np) > 1e-4

        # Unmerge -> exact base restoration (max_abs == 0.0)
        handle.unmerge()
        max_abs_unmerge_params = 0.0
        for p in all_paths:
            cur = np.array(resolve_target(model, p).getter().astype(mx.float32))
            max_abs_unmerge_params = max(max_abs_unmerge_params, _max_abs_np(cur, orig_snapshots[p]))
        assert max_abs_unmerge_params == 0.0, f"[{dtype_name}] unmerge param drift={max_abs_unmerge_params}"

        unmerged_pv, unmerged_pa = model(v_lat, a_lat, t_emb, t_step=500.0, layout=layout, use_sparse=False)
        mx.eval(unmerged_pv, unmerged_pa)
        max_abs_unmerge_fwd = max(
            _max_abs_np(np.array(unmerged_pv), base_pv_np),
            _max_abs_np(np.array(unmerged_pa), base_pa_np),
        )
        assert max_abs_unmerge_fwd == 0.0, f"[{dtype_name}] unmerge fwd drift={max_abs_unmerge_fwd}"

        # Hot-swap to adapter_v2 -> unmerge -> exact base restoration
        handle2 = apply_adapter(model, adapter_v2, alpha_scale=1.0)
        handle2.unmerge()
        max_abs_hotswap = 0.0
        for p in all_paths:
            cur = np.array(resolve_target(model, p).getter().astype(mx.float32))
            max_abs_hotswap = max(max_abs_hotswap, _max_abs_np(cur, orig_snapshots[p]))
        assert max_abs_hotswap == 0.0, f"[{dtype_name}] hotswap unmerge drift={max_abs_hotswap}"

        # Verify StepAwareSparseSchedule + SelfBlockSparseKVSelector drop-in on Magi2PreviewModel
        if dtype_name == "bf16":
            sched = StepAwareSparseSchedule(warmup_dense_steps=2, final_dense_steps=1, total_steps=10)
            s_prof = SelfBlockSparseProfile(
                block_grid=(2, 2, 2),
                keep_video_block_frac=0.5,
                local_radius_thw=(0, 0, 0),
                dense_layers=(0, 1, 38, 39),
                q_tile=16,
                schedule=sched,
            )
            sel = SelfBlockSparseKVSelector(s_prof, schedule=sched)
            model.sparse_selector = sel
            sel.set_step(0, total_steps=10)
            assert not s_prof.should_sparsify(2)
            w_pv, w_pa = model(v_lat, a_lat, t_emb, t_step=500.0, layout=layout, use_sparse=True)
            mx.eval(w_pv, w_pa)
            assert _max_abs_np(np.array(w_pv), base_pv_np) == 0.0
            sel.set_step(2, total_steps=10)
            assert s_prof.should_sparsify(2)
            sp_pv, sp_pa = model(v_lat, a_lat, t_step=500.0, text_embeds=t_emb, layout=layout, use_sparse=True)
            mx.eval(sp_pv, sp_pa)
            assert np.isfinite(np.array(sp_pv)).all()

        results[dtype_name] = {
            "max_weight_rel_l2_s10": round(max_w_rel_s10, 8),
            "max_rel_l2_s10": round(max_rel_s10, 8),
            "max_rel_l2_s10_gpu_fp32_note": round(max_rel_s10_gpu_fp32, 8) if dtype_name == "fp32" else None,
            "max_rel_l2_s05": round(max_rel_s05, 8) if dtype_name == "fp32" else None,
            "tol": tol,
            "unmerge_params_max_abs": max_abs_unmerge_params,
            "unmerge_fwd_max_abs": max_abs_unmerge_fwd,
            "hotswap_unmerge_max_abs": max_abs_hotswap,
            "targets_checked": len(targets),
            "native_params_checked": len(native_keys),
            "per_target_rel_l2_s10": {k: round(v, 8) for k, v in per_target_s10.items()},
        }
        del model
        gc.collect()
        mx.clear_cache()

    return results


def _make_correlated_rope_qkv(
    layout: Any,
    num_text_tokens: int,
    *,
    num_heads: int = 24,
    head_dim: int = 128,
    seed: int = 7,
) -> tuple[Any, Any, Any, Any, Any]:
    """Build [1, 24, S, 128] bfloat16 Q, K, V with 3D RoPE + smooth 3D local correlation."""
    import mlx.core as mx
    import numpy as np

    from magi2_mlx.attention import apply_3d_rope, build_3d_rope_freqs

    T = layout.num_frames_lat
    H_lat = layout.lat_h
    W_lat = layout.lat_w
    n_vid = layout.num_video_tokens
    n_aud = layout.num_audio_tokens
    S = layout.total_tokens(num_text_tokens)

    rng = np.random.default_rng(seed)
    # Smooth 3D latent field across (T, H_lat, W_lat) so neighboring 3D tokens share strong semantic correlation
    bt, bh, bw = layout.block_grid
    gt, gh, gw = T // bt, H_lat // bh, W_lat // bw
    coarse_field = rng.normal(0.0, 1.0, size=(num_heads, gt, gh, gw, head_dim)).astype(np.float32)
    vid_base = np.repeat(np.repeat(np.repeat(coarse_field, bt, axis=1), bh, axis=2), bw, axis=3)
    vid_base = vid_base.reshape(num_heads, n_vid, head_dim)

    q_vid = vid_base + 0.12 * rng.normal(0.0, 1.0, size=vid_base.shape).astype(np.float32)
    k_vid = vid_base + 0.12 * rng.normal(0.0, 1.0, size=vid_base.shape).astype(np.float32)
    v_vid = rng.normal(0.0, 0.5, size=vid_base.shape).astype(np.float32)

    q_alw = rng.normal(0.0, 0.8, size=(num_heads, n_aud + num_text_tokens, head_dim)).astype(np.float32)
    k_alw = rng.normal(0.0, 0.8, size=(num_heads, n_aud + num_text_tokens, head_dim)).astype(np.float32)
    v_alw = rng.normal(0.0, 0.5, size=(num_heads, n_aud + num_text_tokens, head_dim)).astype(np.float32)

    q_np = np.concatenate([q_vid, q_alw], axis=1)  # [H, S, D]
    k_np = np.concatenate([k_vid, k_alw], axis=1)
    v_np = np.concatenate([v_vid, v_alw], axis=1)

    # RMSNorm along D so Q/K magnitudes match post-QK-norm scale (~1.0 per element)
    def _norm(x: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        return x / rms

    q_mx = mx.array(_norm(q_np).transpose(1, 0, 2)[None, :, :, :], dtype=mx.float32)  # [1, S, H, D]
    k_mx = mx.array(_norm(k_np).transpose(1, 0, 2)[None, :, :, :], dtype=mx.float32)
    v_mx = mx.array(v_np.transpose(1, 0, 2)[None, :, :, :], dtype=mx.bfloat16)

    cos_f, sin_f = build_3d_rope_freqs(
        T, H_lat, W_lat, num_audio_tokens=n_aud, num_text_tokens=num_text_tokens
    )
    q_rot = apply_3d_rope(q_mx, cos_f, sin_f, interleaved=False).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    k_rot = apply_3d_rope(k_mx, cos_f, sin_f, interleaved=False).astype(mx.bfloat16).transpose(0, 2, 1, 3)
    v_bhsd = v_mx.transpose(0, 2, 1, 3)
    sinks = (mx.array(rng.normal(0.0, 0.25, size=(num_heads,)), dtype=mx.float32)).astype(mx.bfloat16)
    mx.eval(q_rot, k_rot, v_bhsd, sinks)
    return q_rot, k_rot, v_bhsd, sinks, 1.0 / float(head_dim**0.5)


def _compute_272p_attention_recall(
    q: Any,
    k: Any,
    *,
    scale: float,
    layout: Any,
    old_q_tile: int,
    keep_frac: float,
    self_selector: Any,
    layer_idx: int = 2,
) -> dict[str, Any]:
    """Compute exact dense softmax attention mass recall for old q_tile=1024 vs SelfBlockSparse."""
    import mlx.core as mx
    import numpy as np

    from magi2_mlx.attention import BlockSparseProfile, _pack_video_blocks

    # Exact dense attention probabilities [H, S, S] in float32 (S=1368 fits easily in <200 MB)
    qf = q[0].astype(mx.float32)
    kf = k[0].astype(mx.float32)
    logits = mx.matmul(qf, kf.transpose(0, 2, 1)) * scale
    probs = mx.softmax(logits, axis=-1)
    mx.eval(probs)
    probs_np = np.array(probs, copy=False)  # [H, S, S]

    H = q.shape[1]
    S = q.shape[2]
    n_vid = layout.num_video_tokens
    bt, bh, bw = layout.block_grid
    blk_sz = bt * bh * bw
    gt, gh, gw = layout.num_frames_lat // bt, layout.lat_h // bh, layout.lat_w // bw
    n_blk = gt * gh * gw
    k_sel = max(1, min(n_blk, int(round(keep_frac * n_blk))))

    # Block membership map: block_id -> flat video token indices
    idx_3d = np.arange(n_vid, dtype=np.int32).reshape(gt, bt, gh, bh, gw, bw)
    blk_to_toks = idx_3d.transpose(0, 2, 4, 1, 3, 5).reshape(n_blk, blk_sz)

    # 1. Old BlockSparseKVSelector(q_tile=1024) recall
    old_prof = BlockSparseProfile(keep_video_block_frac=keep_frac, q_tile=old_q_tile, q_sub_blk=128)
    k_blk, _, _, _, _ = _pack_video_blocks(k, k, layout, old_prof)  # type: ignore[misc]
    k_mean = mx.mean(k_blk[0], axis=2)  # [H, n_blk, D]
    q_sub_blk = min(128, old_q_tile, S)
    n_sub = (S + q_sub_blk - 1) // q_sub_blk
    pad_l = n_sub * q_sub_blk - S
    qp = mx.concatenate([q[0], mx.zeros((H, pad_l, q.shape[3]), dtype=q.dtype)], axis=1) if pad_l > 0 else q[0]
    q_sub_mean = mx.mean(qp.reshape(H, n_sub, q_sub_blk, q.shape[3]), axis=2)
    coarse = mx.matmul(q_sub_mean, k_mean.transpose(0, 2, 1)) * scale

    old_recalls = []
    old_self_hit = 0
    old_self_total = 0
    for start in range(0, S, old_q_tile):
        end = min(start + old_q_tile, S)
        s0 = start // q_sub_blk
        s1 = max(s0 + 1, (end + q_sub_blk - 1) // q_sub_blk)
        ts = mx.max(coarse[:, s0:s1, :], axis=1)
        top_idx = np.array(mx.argpartition(-ts, kth=k_sel - 1, axis=-1)[:, :k_sel])  # [H, k_sel]
        for h in range(H):
            sel_toks = blk_to_toks[top_idx[h]].reshape(-1)
            kv_keep = np.concatenate([sel_toks, np.arange(n_vid, S, dtype=np.int32)])
            q_end_vid = min(end, n_vid)
            if q_end_vid > start:
                q_sl = probs_np[h, start:q_end_vid, :]
                vid_mass = np.sum(q_sl[:, :n_vid], axis=-1) + 1e-12
                kept_vid_mass = np.sum(q_sl[:, sel_toks], axis=-1)
                old_recalls.append(float(np.mean(kept_vid_mass / vid_mass)))
                # Check how many query video blocks in this tile retained their own self-block
                sel_set = set(top_idx[h].tolist())
                for tok_i in range(start, q_end_vid):
                    t_i = tok_i // (layout.lat_h * layout.lat_w)
                    rem = tok_i % (layout.lat_h * layout.lat_w)
                    h_i = rem // layout.lat_w
                    w_i = rem % layout.lat_w
                    blk_id = (t_i // bt) * (gh * gw) + (h_i // bh) * gw + (w_i // bw)
                    old_self_total += 1
                    if blk_id in sel_set:
                        old_self_hit += 1

    # 2. SelfBlockSparseKVSelector recall + deduplication + self-block assertion
    sel_indices, mandatory_mask = self_selector.select_indices_for_tile(
        q, k, scale=scale, layer_idx=layer_idx, layout=layout
    )
    sel_np = np.array(sel_indices)  # [H, n_tiles, k_sel]
    mand_np = np.array(mandatory_mask)  # [n_tiles, n_blk]
    q_blocks_per_tile = max(1, min(n_blk, self_selector.profile.q_tile // blk_sz, k_sel))

    new_recalls = []
    new_self_hit = 0
    new_self_total = 0
    for t_idx in range(sel_np.shape[1]):
        b0 = t_idx * q_blocks_per_tile
        b1 = min(b0 + q_blocks_per_tile, n_blk)
        q_toks = blk_to_toks[b0:b1].reshape(-1)
        mand_set = set(np.flatnonzero(mand_np[t_idx]).tolist())
        for h in range(H):
            chosen = sel_np[h, t_idx].tolist()
            assert len(chosen) == len(set(chosen)), "Duplicate KV block selected!"
            assert mand_set.issubset(set(chosen)), "Mandatory local/self block omitted!"
            sel_toks = blk_to_toks[sel_np[h, t_idx]].reshape(-1)
            q_sl = probs_np[h, q_toks, :]
            vid_mass = np.sum(q_sl[:, :n_vid], axis=-1) + 1e-12
            kept_vid_mass = np.sum(q_sl[:, sel_toks], axis=-1)
            new_recalls.append(float(np.mean(kept_vid_mass / vid_mass)))
            for b in range(b0, b1):
                new_self_total += 1
                if b in chosen:
                    new_self_hit += 1

    return {
        "old_q1024_video_attn_recall": round(float(np.mean(old_recalls)), 4),
        "old_q1024_self_block_hit_rate": round(old_self_hit / max(1, old_self_total), 4),
        "self_block_video_attn_recall": round(float(np.mean(new_recalls)), 4),
        "self_block_hit_rate": round(new_self_hit / max(1, new_self_total), 4),
        "dedup_verified": True,
    }


def _bench_sdpa_fn(fn: Any, *, warmup: int = 1, iters: int = 3) -> tuple[Any, float, float]:
    import mlx.core as mx

    for _ in range(warmup):
        y = fn()
        mx.eval(y)
        del y
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()
    times: list[float] = []
    out = None
    for _ in range(iters):
        if out is not None:
            del out
            out = None
            gc.collect()
            mx.clear_cache()
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        times.append(time.perf_counter() - t0)
    peak_gib = mx.get_peak_memory() / (1024.0**3)
    return out, float(sum(times) / len(times)) * 1000.0, peak_gib


def _run_sparse_benchmarks() -> dict[str, Any]:
    import mlx.core as mx
    import numpy as np

    from magi2_mlx.attention import BlockSparseKVSelector, BlockSparseProfile
    from magi2_mlx.config import TokenLayout
    from magi2_accel_ext.self_block_sparse import (
        SelfBlockSparseKVSelector,
        SelfBlockSparseProfile,
    )

    out_report: dict[str, Any] = {}

    # 1. 272p_t2 comparison (896 vid + 16 aud + 456 txt = 1368)
    layout_272 = TokenLayout(
        name="272p_t2", width=448, height=256, num_frames_lat=2, lat_h=16, lat_w=28, num_audio_tokens=16
    )
    q, k, v, sinks, scale = _make_correlated_rope_qkv(layout_272, num_text_tokens=456, seed=11)
    y_dense = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)
    mx.eval(y_dense)
    y_dense_np = np.array(y_dense.astype(mx.float32), copy=True)
    n_vid_272 = layout_272.num_video_tokens

    old_sel = BlockSparseKVSelector(
        BlockSparseProfile(keep_video_block_frac=0.30, q_tile=1024, q_sub_blk=128)
    )
    y_old = old_sel.run_sdpa(2, q, k, v, scale=scale, sinks=sinks, layout=layout_272, q_tile=1024)
    mx.eval(y_old)
    y_old_np = np.array(y_old.astype(mx.float32), copy=True)

    new_sel_rad = SelfBlockSparseKVSelector(
        SelfBlockSparseProfile(
            keep_video_block_frac=0.30,
            local_radius_thw=(0, 1, 1),
            q_tile=128,
            eval_batch_tiles=4,
        )
    )
    y_new_rad = new_sel_rad.run_sdpa(2, q, k, v, scale=scale, sinks=sinks, layout=layout_272, q_tile=128)
    mx.eval(y_new_rad)
    y_new_rad_np = np.array(y_new_rad.astype(mx.float32), copy=True)

    new_sel_self = SelfBlockSparseKVSelector(
        SelfBlockSparseProfile(
            keep_video_block_frac=0.30,
            local_radius_thw=(0, 0, 0),
            q_tile=128,
            eval_batch_tiles=4,
        )
    )
    y_new_self = new_sel_self.run_sdpa(2, q, k, v, scale=scale, sinks=sinks, layout=layout_272, q_tile=128)
    mx.eval(y_new_self)
    y_new_self_np = np.array(y_new_self.astype(mx.float32), copy=True)

    recall_stats = _compute_272p_attention_recall(
        q, k, scale=scale, layout=layout_272, old_q_tile=1024, keep_frac=0.30, self_selector=new_sel_rad
    )

    old_rel_all = _rel_l2_np(y_old_np, y_dense_np)
    old_rel_vid = _rel_l2_np(y_old_np[:, :, :n_vid_272, :], y_dense_np[:, :, :n_vid_272, :])
    rad_rel_all = _rel_l2_np(y_new_rad_np, y_dense_np)
    rad_rel_vid = _rel_l2_np(y_new_rad_np[:, :, :n_vid_272, :], y_dense_np[:, :, :n_vid_272, :])
    self_rel_all = _rel_l2_np(y_new_self_np, y_dense_np)
    self_rel_vid = _rel_l2_np(y_new_self_np[:, :, :n_vid_272, :], y_dense_np[:, :, :n_vid_272, :])

    assert rad_rel_vid < old_rel_vid, f"Expected SelfBlockSparse vid rel_l2 ({rad_rel_vid}) < old ({old_rel_vid})"
    assert recall_stats["self_block_video_attn_recall"] > recall_stats["old_q1024_video_attn_recall"]
    assert recall_stats["self_block_hit_rate"] == 1.0

    out_report["272p_t2"] = {
        "tokens": {"vid": n_vid_272, "aud": 16, "txt": 456, "total": int(q.shape[2])},
        "keep_frac": 0.30,
        "old_q1024_rel_l2_all": round(old_rel_all, 6),
        "old_q1024_rel_l2_vid": round(old_rel_vid, 6),
        "self_block_rad011_q128_rel_l2_all": round(rad_rel_all, 6),
        "self_block_rad011_q128_rel_l2_vid": round(rad_rel_vid, 6),
        "self_block_rad000_q128_rel_l2_all": round(self_rel_all, 6),
        "self_block_rad000_q128_rel_l2_vid": round(self_rel_vid, 6),
        **recall_stats,
    }
    del q, k, v, sinks, y_dense, y_dense_np, y_old, y_new_rad, y_new_self
    gc.collect()
    mx.clear_cache()

    # 2. 540p_5s & 540p_10s 1-layer SDPA latency, speedup, peak mem, rel_l2 at 40%, 30%, 20%
    geom_specs = [
        (
            "540p_5s",
            TokenLayout(
                name="540p_5s", width=896, height=512, num_frames_lat=16, lat_h=32, lat_w=56, num_audio_tokens=125
            ),
            456,
        ),
        (
            "540p_10s",
            TokenLayout(
                name="540p_10s", width=896, height=512, num_frames_lat=32, lat_h=32, lat_w=56, num_audio_tokens=250
            ),
            456,
        ),
    ]

    for geom_name, layout, n_txt in geom_specs:
        q, k, v, sinks, scale = _make_correlated_rope_qkv(layout, num_text_tokens=n_txt, seed=23)
        gc.collect()
        mx.clear_cache()
        n_vid = layout.num_video_tokens
        S = int(q.shape[2])

        y_dense, dense_ms, dense_peak = _bench_sdpa_fn(
            lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks),
            warmup=1,
            iters=3,
        )
        assert dense_peak < 3.0, f"{geom_name} dense peak {dense_peak:.3f} GiB >= 3.0 GiB"
        # Save dense reference as float16/bfloat16 numpy to avoid holding extra GPU array during sparse benches
        y_dense_np = np.array(y_dense.astype(mx.float32), copy=True)
        del y_dense
        gc.collect()
        mx.clear_cache()

        geom_res: dict[str, Any] = {
            "tokens": {"vid": n_vid, "aud": layout.num_audio_tokens, "txt": n_txt, "total": S},
            "dense_bf16_ms": round(dense_ms, 2),
            "dense_peak_gib": round(dense_peak, 4),
            "keep_ratios": {},
        }

        # Reference comparison vs old BlockSparseKVSelector(q_tile=1024) at 30%
        old_540 = BlockSparseKVSelector(
            BlockSparseProfile(keep_video_block_frac=0.30, q_tile=1024, q_sub_blk=128)
        )
        y_old_540, old_540_ms, old_540_peak = _bench_sdpa_fn(
            lambda: old_540.run_sdpa(2, q, k, v, scale=scale, sinks=sinks, layout=layout, q_tile=1024),
            warmup=1,
            iters=2,
        )
        old_540_rel = _rel_l2_np(np.array(y_old_540.astype(mx.float32)), y_dense_np)
        del y_old_540
        gc.collect()
        mx.clear_cache()
        geom_res["old_q1024_30pct"] = {
            "ms": round(old_540_ms, 2),
            "speedup_vs_dense": round(dense_ms / old_540_ms, 3),
            "peak_gib": round(old_540_peak, 4),
            "rel_l2_all": round(old_540_rel, 6),
        }

        for keep_frac in (0.40, 0.30, 0.20):
            qt_540 = 512
            sel = SelfBlockSparseKVSelector(
                SelfBlockSparseProfile(
                    keep_video_block_frac=keep_frac,
                    local_radius_thw=(0, 1, 1),
                    q_tile=qt_540,
                    eval_batch_tiles=1,
                )
            )
            y_sp, sp_ms, sp_peak = _bench_sdpa_fn(
                lambda s=sel, qt=qt_540: s.run_sdpa(
                    2, q, k, v, scale=scale, sinks=sinks, layout=layout, q_tile=qt
                ),
                warmup=1,
                iters=3,
            )
            assert sp_peak < 3.0, f"{geom_name} keep={keep_frac} peak {sp_peak:.3f} GiB >= 3.0 GiB"
            y_sp_np = np.array(y_sp.astype(mx.float32), copy=True)
            del y_sp
            rel_all = _rel_l2_np(y_sp_np, y_dense_np)
            rel_vid = _rel_l2_np(y_sp_np[:, :, :n_vid, :], y_dense_np[:, :, :n_vid, :])
            del y_sp_np
            geom_res["keep_ratios"][f"{int(round(keep_frac * 100))}%"] = {
                "keep_frac": keep_frac,
                "q_tile": qt_540,
                "ms": round(sp_ms, 2),
                "speedup_vs_dense": round(dense_ms / sp_ms, 3),
                "peak_gib": round(sp_peak, 4),
                "rel_l2_all": round(rel_all, 6),
                "rel_l2_vid": round(rel_vid, 6),
            }
            gc.collect()
            mx.clear_cache()

        out_report[geom_name] = geom_res
        del q, k, v, sinks, y_dense_np
        gc.collect()
        mx.clear_cache()

    return out_report


def run_stage2() -> None:
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    import mlx.core as mx

    mx.reset_peak_memory()
    lora_res = _run_lora_verification()
    sparse_res = _run_sparse_benchmarks()

    report = {
        "ok": True,
        "mlx_device": str(mx.default_device()),
        "lora_verification": lora_res,
        "sparse_benchmarks": sparse_res,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"[Stage 2] Report written to {REPORT_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify & benchmark magi2_accel_ext.")
    parser.add_argument("--stage", choices=("1", "2", "all"), default="all")
    args = parser.parse_args()

    if args.stage == "1":
        run_stage1()
    elif args.stage == "2":
        run_stage2()
    else:
        subprocess.run([str(PT_PYTHON), str(Path(__file__).resolve()), "--stage", "1"], check=True)
        run_stage2()


if __name__ == "__main__":
    main()
