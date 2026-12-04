"""M5 Max GPU end-to-end architecture, loader, sparse attention, and memory-guard tests (< 6 GiB)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
from typing import Any

import mlx.core as mx
import numpy as np

# Allow running both as `python magi2_mlx/test_model.py` and `python -m magi2_mlx.test_model`
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from magi2_mlx import (
    EXTRAPOLATION_EXTRA_MARGIN_GIB,
    LAYOUT_540P,
    BlockSparseProfile,
    CFGConfig,
    FlowUniPCMultistepScheduler,
    Magi2Config,
    Magi2PreviewModel,
    MemoryGuardError,
    Modality,
    ModalityDispatcher,
    RuntimeMemoryWatchdog,
    ShardedNVFP4Loader,
    TokenLayout,
    audit_checkpoint_dir,
    audit_key_coverage,
    block_sparse_selected_kv_sdpa,
    combine_cfg_pair,
    dequantize_nvfp4_mlx,
    estimate_magi2_memory,
    load_real_layer2_nvfp4_slice,
    precalculate_cfg,
    preflight_check,
    read_available_gib,
    read_vm_pressure,
)

GOLDEN_DIR = Path(os.environ.get("MAGI2_GOLDEN_DIR", str(Path(__file__).resolve().parent.parent / "golden_ref")))
INVENTORY_PATH = GOLDEN_DIR / "preview_weight_inventory.json"
ATTN_PROFILE_PATH = GOLDEN_DIR / "attn_sparsity_profile.json"
REAL_SLICE_PATH = GOLDEN_DIR / "real_layer2_nvfp4_slice.safetensors"
STEP0_REF_PATH = GOLDEN_DIR / "step0_golden_ref.safetensors"
TEXT_EMBEDS_PATH = GOLDEN_DIR / "text_embeds.safetensors"
PEAK_MEM_LIMIT_GIB = 6.0


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-8))


def _check_peak_mem(tag: str) -> float:
    peak_gib = mx.get_peak_memory() / (1024**3)
    assert peak_gib < PEAK_MEM_LIMIT_GIB, f"{tag} exceeded {PEAK_MEM_LIMIT_GIB} GiB: {peak_gib:.3f} GiB"
    return peak_gib


def _write_safetensors_raw(path: Path, entries: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    """Write a raw safetensors shard supporting BF16, F32, F8_E4M3, and U8 tensors."""
    header: dict[str, Any] = {}
    offset = 0
    chunks: list[bytes] = []
    for key in sorted(entries):
        st_dtype, shape, raw_bytes = entries[key]
        header[key] = {
            "dtype": st_dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw_bytes)],
        }
        chunks.append(raw_bytes)
        offset += len(raw_bytes)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hbytes) % 8)) % 8
    hbytes = hbytes + (b" " * pad)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for chunk in chunks:
            f.write(chunk)


def _tensor_to_st_entry(arr: mx.array | np.ndarray, st_dtype: str) -> tuple[str, tuple[int, ...], bytes]:
    if st_dtype == "BF16":
        if isinstance(arr, mx.array):
            u16 = np.array(arr.astype(mx.bfloat16).view(mx.uint16), copy=False)
        else:
            u16 = np.array(mx.array(arr, dtype=mx.bfloat16).view(mx.uint16), copy=False)
        return "BF16", tuple(int(s) for s in u16.shape), np.ascontiguousarray(u16, dtype="<u2").tobytes()
    if st_dtype in ("U8", "F8_E4M3"):
        u8 = np.array(arr, copy=False).astype(np.uint8, copy=False)
        return st_dtype, tuple(int(s) for s in u8.shape), np.ascontiguousarray(u8).tobytes()
    if st_dtype == "F32":
        f32 = np.array(arr, copy=False).astype(np.float32, copy=False)
        return "F32", tuple(int(s) for s in f32.shape), np.ascontiguousarray(f32, dtype="<f4").tobytes()
    raise ValueError(f"Unsupported st_dtype {st_dtype}")


def test_audit_key_coverage_full_40_layers() -> dict[str, Any]:
    audit = audit_key_coverage(INVENTORY_PATH)
    assert audit.passed, f"Key coverage audit failed: {audit.as_dict()}"
    assert audit.missing_keys == [], f"Missing keys: {audit.missing_keys[:5]}"
    assert audit.unexpected_keys == [], f"Unexpected keys: {audit.unexpected_keys[:5]}"
    assert audit.shape_mismatches == [], f"Shape mismatches: {audit.shape_mismatches[:5]}"
    assert audit.dtype_mismatches == [], f"Dtype mismatches: {audit.dtype_mismatches[:5]}"
    assert audit.non_expert_inventory_count == 1263
    assert audit.non_expert_covered_count == 1263
    assert audit.routed_expert_inventory_count == 432
    assert audit.routed_expert_covered_count == 432
    assert audit.total_inventory_keys == 1695
    assert audit.total_covered_keys == 1695
    assert audit.coverage_pct == 100.0
    assert audit.high_precision_preserved_count > 0

    # Verify spec explicitly preserves BF16/F32 on Layer 0 & Layer 39 outlier keys
    spec = Magi2PreviewModel.expected_checkpoint_spec(Magi2Config())
    assert spec["block.layers.39.mlp.down_proj.weight"].dtype == "bfloat16"
    assert spec["block.layers.39.mlp.down_proj.weight"].high_precision_outlier
    assert spec["block.layers.0.attention.linear_proj.weight"].dtype == "bfloat16"
    assert spec["block.layers.0.attention.linear_qkv.weight"].dtype == "bfloat16"

    return {
        "non_expert": f"{audit.non_expert_covered_count}/{audit.non_expert_inventory_count}",
        "routed_expert": f"{audit.routed_expert_covered_count}/{audit.routed_expert_inventory_count}",
        "total": f"{audit.total_covered_keys}/{audit.total_inventory_keys}",
        "coverage_pct": audit.coverage_pct,
        "missing": len(audit.missing_keys),
        "unexpected": len(audit.unexpected_keys),
        "hi_prec_l0_l39": audit.high_precision_preserved_count,
    }


def test_block_sparse_profile_and_selected_kv_sdpa() -> dict[str, Any]:
    mx.reset_peak_memory()
    profile = BlockSparseProfile.from_json(ATTN_PROFILE_PATH, target_video_recall=0.85)

    for dense_idx in (0, 1, 38, 39):
        assert not profile.should_sparsify(dense_idx)
        assert profile.keep_frac_for_layer(dense_idx) == 1.0
    for moe_idx in range(2, 38):
        assert profile.should_sparsify(moe_idx)
        assert 0.15 <= profile.keep_frac_for_layer(moe_idx) <= 0.50

    assert profile.keep_frac_for_layer(2) == 0.20
    assert profile.keep_frac_for_layer(10) == 0.20
    assert profile.keep_frac_for_layer(20) == 0.20
    assert profile.keep_frac_for_layer(30) == 0.40

    # Build a 3D peaked Q/K/V matching MAGI-2 token layout: [video (N_vid), audio (N_aud), text (N_txt)]
    layout = TokenLayout(
        name="sparse_3d_test",
        width=256,
        height=128,
        num_frames_lat=8,
        lat_h=8,
        lat_w=16,
        num_audio_tokens=250,
        block_grid=(2, 4, 4),
    )
    n_vid = layout.num_video_tokens  # 1024 -> 32 blocks of 32 tokens
    n_aud = layout.num_audio_tokens  # 250
    n_txt = 64
    S = layout.total_tokens(n_txt)     # 1338 (N_always = 314)
    H, D = 24, 128
    scale = 1.0 / np.sqrt(D)

    mx.random.seed(123)
    q = mx.random.normal((1, H, S, D), dtype=mx.float32) * 0.25
    k = mx.random.normal((1, H, S, D), dtype=mx.float32) * 0.25
    v = mx.random.normal((1, H, S, D), dtype=mx.float32)
    sinks = (mx.random.normal((H,), dtype=mx.float32) * 1.0).astype(mx.bfloat16)

    # Strong signal on dims 0:16 for N_always (audio+text at [n_vid:S]) + 3 active 3D blocks per head
    alw_dir = mx.ones((1, H, 1, 16), dtype=mx.float32) * 2.5
    q_alw = mx.broadcast_to(alw_dir, (1, H, S, 16))
    k_alw = mx.broadcast_to(alw_dir, (1, H, S - n_vid, 16))

    # Build 3D block directions for video tokens
    bt, bh, bw = layout.block_grid
    gt, gh, gw = 8 // bt, 8 // bh, 16 // bw  # 4, 2, 4 -> 32 blocks
    n_blk = gt * gh * gw
    active_dir = mx.zeros((1, H, n_blk, 1, 16), dtype=mx.float32)
    # Mark blocks 1, 7, 19 strongly aligned with dims 16:32
    blk_mask_np = np.zeros((1, H, n_blk, 1, 16), dtype=np.float32)
    blk_mask_np[:, :, 1, :, :] = 10.0
    blk_mask_np[:, :, 7, :, :] = 8.5
    blk_mask_np[:, :, 19, :, :] = 7.0
    # Unpack block grid order back into [gt, bt, gh, bh, gw, bw] -> flat [n_vid]
    k_blk_sig = mx.broadcast_to(mx.array(blk_mask_np), (1, H, n_blk, bt * bh * bw, 16))
    k_vid_sig = (
        k_blk_sig.reshape(1, H, gt, gh, gw, bt, bh, bw, 16)
        .transpose(0, 1, 2, 5, 3, 6, 4, 7, 8)
        .reshape(1, H, n_vid, 16)
    )
    q_vid_sig = mx.broadcast_to(mx.ones((1, H, 1, 16), dtype=mx.float32) * 10.0, (1, H, S, 16))

    q_bf = mx.concatenate([q[:, :, :, :16] + q_alw, q[:, :, :, 16:32] + q_vid_sig, q[:, :, :, 32:]], axis=-1).astype(mx.bfloat16)
    k_ch0 = mx.concatenate([k[:, :, :n_vid, :16], k[:, :, n_vid:, :16] + k_alw], axis=2)
    k_ch1 = mx.concatenate([k[:, :, :n_vid, 16:32] + k_vid_sig, k[:, :, n_vid:, 16:32]], axis=2)
    k_bf = mx.concatenate([k_ch0, k_ch1, k[:, :, :, 32:]], axis=-1).astype(mx.bfloat16)
    v_bf = v.astype(mx.bfloat16)
    mx.eval(q_bf, k_bf, v_bf, sinks)

    ref_dense = mx.fast.scaled_dot_product_attention(q_bf, k_bf, v_bf, scale=scale, sinks=sinks)
    out_l0 = block_sparse_selected_kv_sdpa(
        q_bf, k_bf, v_bf, scale=scale, sinks=sinks, profile=profile, layer_idx=0, layout=layout, q_tile=256
    )
    out_l2 = block_sparse_selected_kv_sdpa(
        q_bf, k_bf, v_bf, scale=scale, sinks=sinks, profile=profile, layer_idx=2, layout=layout, q_tile=256
    )
    mx.eval(ref_dense, out_l0, out_l2)

    l0_diff = float(mx.max(mx.abs(out_l0.astype(mx.float32) - ref_dense.astype(mx.float32))).item())
    l2_rel = _rel_l2(np.array(out_l2.astype(mx.float32), copy=False), np.array(ref_dense.astype(mx.float32), copy=False))
    assert l0_diff == 0.0, f"Dense Layer 0 mismatch: {l0_diff}"
    assert l2_rel < 0.03, f"Selected-KV sparse Layer 2 rel_l2={l2_rel:.5f} >= 0.03"

    peak_gib = _check_peak_mem("test_block_sparse_profile_and_selected_kv_sdpa")
    mx.clear_cache()
    return {
        "l2_frac": profile.keep_frac_for_layer(2),
        "l30_frac": profile.keep_frac_for_layer(30),
        "l0_dense_max_diff": l0_diff,
        "l2_sparse_rel_l2": round(l2_rel, 6),
        "peak_gib": round(peak_gib, 3),
    }


def test_sharded_nvfp4_loader_roundtrip() -> dict[str, Any]:
    mx.reset_peak_memory()
    cfg = Magi2Config.smoke_test(moe_experts_per_head=16, moe_num_heads=12)
    subset_layers = [0, 2, 39]
    with tempfile.TemporaryDirectory() as tmpdir:
        from magi2_mlx import SafetensorsStreamReader

        reader = SafetensorsStreamReader(REAL_SLICE_PATH)
        slice_raw = {k: reader.read_numpy(k) for k in reader.keys()}

        spec = Magi2PreviewModel.expected_checkpoint_spec(cfg)
        shard0: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        shard1: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        shard2: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

        rng = np.random.default_rng(99)
        for key, tspec in spec.items():
            if key.startswith("block.layers."):
                l_idx = int(key.split(".", 3)[2])
                if l_idx not in subset_layers:
                    continue
            if tspec.is_routed_expert:
                bank = key.split(".")[5]
                suffix = key.split(".")[6]
                if suffix == "comfy_quant":
                    payload = np.frombuffer(b'{"format":"nvfp4"}', dtype=np.uint8)
                    shard2[key] = _tensor_to_st_entry(payload, "U8")
                elif suffix == "weight":
                    arr = np.tile(slice_raw[f"{bank}.weight"], (cfg.moe_num_heads, 1, 1))
                    shard1[key] = _tensor_to_st_entry(arr, "U8")
                elif suffix == "weight_scale":
                    arr = np.tile(slice_raw[f"{bank}.weight_scale"], (cfg.moe_num_heads, 1, 1))
                    shard2[key] = _tensor_to_st_entry(arr, "F8_E4M3")
                elif suffix == "weight_scale_2":
                    arr = np.tile(slice_raw[f"{bank}.weight_scale_2"], (cfg.moe_num_heads,))
                    shard2[key] = _tensor_to_st_entry(arr, "F32")
                continue

            if tspec.dtype == "bfloat16":
                val = rng.standard_normal(tspec.shape, dtype=np.float32) * 0.02
                entry = _tensor_to_st_entry(val, "BF16")
            else:
                val = rng.standard_normal(tspec.shape, dtype=np.float32) * 0.05
                entry = _tensor_to_st_entry(val, "F32")

            if key == "block.layers.39.mlp.down_proj.weight":
                l39_down_ref = val
            elif key == "block.layers.2.mlp.moe_mlp.router.expert_bias_ema":
                ema_bias_ref = val

            if key.startswith(("pre_adapter.", "post_adapter.", "block.layers.0.")):
                shard0[key] = entry
            elif key.startswith("block.layers.2."):
                shard1[key] = entry
            else:
                shard2[key] = entry

        ckpt_dir = Path(tmpdir)
        shard_files = {
            "model-00001-of-00003.safetensors": shard0,
            "model-00002-of-00003.safetensors": shard1,
            "model-00003-of-00003.safetensors": shard2,
        }
        weight_map: dict[str, str] = {}
        for fname, entries in shard_files.items():
            _write_safetensors_raw(ckpt_dir / fname, entries)
            for k in entries:
                weight_map[k] = fname
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"format": "nvfp4"}, "weight_map": weight_map}),
            encoding="utf-8",
        )
        del shard0, shard1, shard2

        # Header-only shard directory audit (expecting only subset_layers missing vs full 40L spec)
        dir_audit = audit_checkpoint_dir(ckpt_dir, config=cfg)
        assert dir_audit.shape_mismatches == [] and dir_audit.dtype_mismatches == []
        assert dir_audit.missing_keys == []
        assert dir_audit.routed_expert_covered_count == 12

        # Stream into fresh model
        target_model = Magi2PreviewModel.random_synthetic(cfg, layer_indices=subset_layers, seed=1)
        loader = ShardedNVFP4Loader(ckpt_dir, config=cfg, router_bias_source="ema")
        stats = loader.load_into(target_model, layer_indices=subset_layers)

        assert stats["routed_banks_converted"] == 3
        assert stats["high_outlier_layer0_39_keys"] == 50

        # Verify live model non-expert shapes pass audit_key_coverage
        live_audit = audit_key_coverage(INVENTORY_PATH, model=target_model)
        assert live_audit.passed and live_audit.shape_mismatches == []

        # Verify BF16 preservation on Layer 0 & Layer 39 high-outlier weights
        l39_loaded = target_model.layers[39].mlp.down_proj.weight
        l0_loaded = target_model.layers[0].attention.linear_qkv.weight
        assert l39_loaded.dtype == mx.bfloat16 and l0_loaded.dtype == mx.bfloat16
        l39_ref_bf16 = np.array(mx.array(l39_down_ref, dtype=mx.bfloat16).astype(mx.float32), copy=False)
        l39_got_bf16 = np.array(l39_loaded.astype(mx.float32), copy=False)
        assert float(np.max(np.abs(l39_got_bf16 - l39_ref_bf16))) == 0.0

        # Verify EMA bias took precedence over raw expert_bias
        got_bias = np.array(target_model.layers[2].mlp.moe_mlp.expert_bias, copy=False)
        assert float(np.max(np.abs(got_bias - ema_bias_ref))) == 0.0

        # Verify loaded Layer 2 NVFP4 experts match real_layer2_nvfp4_slice bit-for-bit & forward y_ref_f32
        loaded_exp = target_model.layers[2].mlp.moe_mlp.experts
        deq_wgu = dequantize_nvfp4_mlx(
            loaded_exp.wgu_q[:16, : cfg.moe_expert_dim, :],
            loaded_exp.wgu_s[:16, : cfg.moe_expert_dim, :],
            loaded_exp.wg_s2[:16],
            dtype=mx.float32,
        )
        mx.eval(deq_wgu)
        ref_wgate_np = np.transpose(slice_raw["W_gate.deq_ref_f32"], (0, 2, 1))
        deq_diff = float(np.max(np.abs(np.array(deq_wgu.astype(mx.bfloat16).astype(mx.float32), copy=False) - ref_wgate_np)))
        assert deq_diff == 0.0, f"Sharded NVFP4 dequant diff={deq_diff}"

        x_mx = mx.array(slice_raw["x_test_f32"], dtype=mx.bfloat16)
        e_idx_mx = mx.array(slice_raw["e_idx"], dtype=mx.int32)
        probs_mx = mx.array(slice_raw["probs_f32"], dtype=mx.float32)
        y_head = target_model.layers[2].mlp.moe_mlp.forward_head(x_mx, e_idx_mx, probs_mx, head_idx=0)
        mx.eval(y_head)
        moe_rel_l2 = _rel_l2(np.array(y_head.astype(mx.float32), copy=False), slice_raw["y_ref_f32"])
        assert moe_rel_l2 < 0.006, f"Sharded Layer 2 MoE rel_l2={moe_rel_l2:.6f}"

    del target_model, slice_raw
    mx.clear_cache()
    peak_gib = _check_peak_mem("test_sharded_nvfp4_loader_roundtrip")
    return {
        "non_expert_loaded": stats["non_expert_loaded"],
        "routed_banks_converted": stats["routed_banks_converted"],
        "l39_bf16_max_diff": 0.0,
        "l2_dequant_max_diff": deq_diff,
        "l2_moe_rel_l2": round(moe_rel_l2, 6),
        "peak_gib": round(peak_gib, 3),
    }


def test_end_to_end_ministack_dense_and_sparse() -> dict[str, Any]:
    mx.reset_peak_memory()
    # 1. Verify PreAdapter 3D RoPE matches 540p golden_ref exactly
    cfg = Magi2Config.smoke_test(moe_experts_per_head=16, moe_num_heads=12)
    step0_ref = mx.load(str(STEP0_REF_PATH))
    rope_ref = np.array(step0_ref["b0_pre_adapter_rope"], dtype=np.float32)

    from magi2_mlx.model import build_coords_for_layout

    coords_540p = build_coords_for_layout(LAYOUT_540P, 456)
    n_vid_540 = LAYOUT_540P.num_video_tokens  # 57344
    n_aud_540 = LAYOUT_540P.num_audio_tokens  # 250
    slice_ids = list(range(256)) + list(range(n_vid_540, n_vid_540 + 64)) + list(range(n_vid_540 + n_aud_540, n_vid_540 + n_aud_540 + 64))
    pre_test = Magi2PreviewModel.random_synthetic(cfg, layer_indices=[0], seed=0).pre_adapter
    rope_calc = np.array(pre_test.rope(coords_540p[mx.array(slice_ids, dtype=mx.uint32)]), copy=False)
    rope_max_diff = float(np.max(np.abs(rope_calc - rope_ref)))
    assert rope_max_diff < 1e-6, f"PreAdapter RoPE mismatch vs golden_ref: {rope_max_diff}"
    del step0_ref, coords_540p, pre_test
    mx.clear_cache()

    # 2. Build mini-stack: PreAdapter -> Boundary Layer 0 -> MoE Layer 2 (real Layer 2 NVFP4 slice) -> PostAdapter
    profile = BlockSparseProfile.from_json(ATTN_PROFILE_PATH, target_video_recall=0.85)
    model = Magi2PreviewModel.random_synthetic(
        cfg,
        layer_indices=[0, 2],
        sparse_profile=profile,
        seed=42,
    )
    experts_l2, _ = load_real_layer2_nvfp4_slice(
        REAL_SLICE_PATH, num_heads=cfg.moe_num_heads, tile_across_heads=True
    )
    model.layers[2].mlp.moe_mlp.experts = experts_l2

    mini_layout = TokenLayout(
        name="mini_stack_3d",
        width=192,
        height=128,
        num_frames_lat=4,
        lat_h=8,
        lat_w=12,
        num_audio_tokens=32,
        block_grid=(2, 4, 4),
    )
    txt_embeds_all = mx.load(str(TEXT_EMBEDS_PATH))
    n_txt = 16
    txt_cond = txt_embeds_all["text_embed_cond"][:, :n_txt, :]
    txt_uncond = txt_embeds_all["text_embed_uncond"][:, :n_txt, :]

    mx.random.seed(42)
    vid_lat = mx.random.normal((1, cfg.video_latent_channels, mini_layout.num_frames_lat, mini_layout.lat_h, mini_layout.lat_w), dtype=mx.float32)
    aud_lat = mx.random.normal((1, mini_layout.num_audio_tokens, cfg.audio_latent_channels), dtype=mx.float32)
    mx.eval(vid_lat, aud_lat, txt_cond, txt_uncond)

    sched_v = FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps)
    sched_a = FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps)
    sched_v.set_timesteps(cfg.default_num_steps, shift=cfg.flow_shift)
    sched_a.set_timesteps(cfg.default_num_steps, shift=cfg.flow_shift)
    t0_step = float(sched_v.timesteps[0])
    cfg_conf = CFGConfig(
        video_txt_guidance_scale=cfg.video_cfg_scale,
        audio_txt_guidance_scale=cfg.audio_cfg_scale,
    )
    v_cfgs, a_cfgs = precalculate_cfg(sched_v.timesteps, mini_layout.num_frames_lat, cfg_conf)

    # Warm up both dense and sparse Metal paths once before timing
    for warm_sparse in (False, True):
        wv, wa = model(
            vid_lat, aud_lat, txt_cond, t_step=t0_step, layout=mini_layout, use_sparse=warm_sparse, q_tile=128
        )
        mx.eval(wv, wa)
    mx.synchronize()

    timings_ms: dict[str, float] = {}
    outputs: dict[str, tuple[mx.array, mx.array]] = {}
    for mode_name, use_sparse in (("dense", False), ("sparse", True)):
        t_start = time.perf_counter()
        pv_cond, pa_cond = model(
            vid_lat, aud_lat, txt_cond, t_step=t0_step, layout=mini_layout, use_sparse=use_sparse, q_tile=128
        )
        pv_uncond, pa_uncond = model(
            vid_lat, aud_lat, txt_uncond, t_step=t0_step, layout=mini_layout, use_sparse=use_sparse, q_tile=128
        )
        v_cfg_v, v_cfg_a = combine_cfg_pair(
            mx.concatenate([pv_cond, pv_uncond], axis=0),
            mx.concatenate([pa_cond, pa_uncond], axis=0),
            v_cfgs[0],
            a_cfgs[0],
        )
        sched_v.reset()
        sched_a.reset()
        next_v = sched_v.step(v_cfg_v, 0, vid_lat)
        next_a = sched_a.step(v_cfg_a, 0, aud_lat)
        mx.eval(next_v, next_a)
        mx.synchronize()
        timings_ms[mode_name] = round((time.perf_counter() - t_start) * 1000.0, 2)

        assert next_v.shape == vid_lat.shape and next_v.dtype == mx.float32
        assert next_a.shape == aud_lat.shape and next_a.dtype == mx.float32
        assert bool(mx.all(mx.isfinite(next_v)).item())
        assert bool(mx.all(mx.isfinite(next_a)).item())
        outputs[mode_name] = (next_v, next_a)

    # Also test non-monotonic ModalityDispatcher permutation roundtrip
    mm = np.array([Modality.VIDEO, Modality.TEXT, Modality.AUDIO, Modality.VIDEO], dtype=np.int32)
    disp = ModalityDispatcher(modality_mapping=mm)
    assert not disp.is_identity and disp.counts == (2, 1, 1)
    probe_tok = mx.arange(12, dtype=mx.float32).reshape(4, 3)
    roundtrip_tok = disp.inv_permute(disp.permute(probe_tok))
    assert float(mx.max(mx.abs(roundtrip_tok - probe_tok)).item()) == 0.0

    dense_v_rms = float(mx.sqrt(mx.mean(mx.square(outputs["dense"][0]))).item())
    sparse_v_rms = float(mx.sqrt(mx.mean(mx.square(outputs["sparse"][0]))).item())
    peak_gib = _check_peak_mem("test_end_to_end_ministack_dense_and_sparse")
    del model, experts_l2, txt_embeds_all, outputs
    mx.clear_cache()
    return {
        "rope_540p_max_diff": rope_max_diff,
        "dense_step0_ms": timings_ms["dense"],
        "sparse_step0_ms": timings_ms["sparse"],
        "dense_v_rms": round(dense_v_rms, 5),
        "sparse_v_rms": round(sparse_v_rms, 5),
        "peak_gib": round(peak_gib, 3),
    }


def test_memory_guard_stages_and_watchdog() -> dict[str, Any]:
    est_540p_sparse = estimate_magi2_memory(layout=LAYOUT_540P, dit_quant="nvfp4", sparse_attn=True)
    est_540p_dense = estimate_magi2_memory(layout=LAYOUT_540P, dit_quant="gs128", sparse_attn=False)
    est_1080p = estimate_magi2_memory(width=1920, height=1088, num_frames_lat=32, dit_quant="nvfp4", sparse_attn=True)

    assert len(est_540p_sparse.stages) == 3
    stage_names = [s.stage for s in est_540p_sparse.stages]
    assert stage_names == ["qwen35_text_encode", "preview_dit", "vae_decode"]
    assert est_540p_sparse.calibration_status == "calibrated"
    assert est_540p_sparse.peak_stage == "preview_dit"
    # Verify non-additive staged peak (max stage, NOT sum of all 3 stages)
    assert est_540p_sparse.gpu_peak_gib == max(s.gpu_peak_gib for s in est_540p_sparse.stages)
    assert est_540p_sparse.gpu_peak_gib < sum(s.gpu_peak_gib for s in est_540p_sparse.stages)
    assert 60.0 < est_540p_dense.stages[1].weights_gib < 61.0  # 60.167 GiB gs128
    assert 66.5 < est_540p_sparse.stages[1].weights_gib < 67.2  # 66.896 GiB nvfp4

    assert est_1080p.calibration_status == "extrapolated"
    assert est_1080p.os_safety_margin_gib == est_540p_sparse.os_safety_margin_gib + EXTRAPOLATION_EXTRA_MARGIN_GIB

    # Live macOS sysctl/vm_stat check
    live_pressure = read_vm_pressure()
    live_avail = read_available_gib()
    assert live_pressure in (1, 2, 4)
    pf = preflight_check(required_gib=1.0, label="test_model_probe")
    assert pf["pressure"] == 1

    # Simulated pressure=2 and low-memory preflight rejections
    try:
        preflight_check(required_gib=10.0, label="sim_p2", probe=lambda: (2, 80.0))
        raise AssertionError("Expected MemoryGuardError for pressure=2")
    except MemoryGuardError:
        pass
    try:
        preflight_check(required_gib=90.0, label="sim_low_mem", probe=lambda: (1, 50.0))
        raise AssertionError("Expected MemoryGuardError for low available memory")
    except MemoryGuardError:
        pass

    # Background watchdog: single transient breach must NOT trip; 2 consecutive breaches MUST trip
    seq_single = iter([(2, 80.0), (1, 80.0), (1, 80.0), (1, 80.0)])
    tripped_evt = threading.Event()
    wd1 = RuntimeMemoryWatchdog(
        on_trip=lambda _r: tripped_evt.set(),
        label="transient",
        min_available_gib=12.0,
        interval_s=0.02,
        consecutive_limit=2,
        probe=lambda: next(seq_single, (1, 80.0)),
    )
    with wd1:
        time.sleep(0.10)
    assert not wd1.tripped and not tripped_evt.is_set()

    seq_breach = iter([(1, 80.0), (2, 70.0), (2, 65.0), (2, 60.0)])
    reasons: list[str] = []
    wd2 = RuntimeMemoryWatchdog(
        on_trip=lambda r: (reasons.append(r), tripped_evt.set()),
        label="breach",
        min_available_gib=12.0,
        interval_s=0.02,
        consecutive_limit=2,
        probe=lambda: next(seq_breach, (2, 60.0)),
    )
    wd2.start()
    assert tripped_evt.wait(timeout=1.0), "Watchdog failed to trip on 2 consecutive breaches"
    wd2.stop()
    assert wd2.tripped and len(reasons) == 1 and wd2.max_pressure_seen == 2

    return {
        "live_pressure": live_pressure,
        "live_avail_gib": round(live_avail, 2),
        "540p_nvfp4_sparse_gpu_peak_gib": round(est_540p_sparse.gpu_peak_gib, 2),
        "540p_gs128_dense_gpu_peak_gib": round(est_540p_dense.gpu_peak_gib, 2),
        "1080p_margin_gib": est_1080p.os_safety_margin_gib,
        "watchdog_tripped_ok": wd2.tripped,
    }


def main() -> None:
    tests = [
        ("audit_key_coverage_full_40_layers", test_audit_key_coverage_full_40_layers),
        ("block_sparse_profile_and_selected_kv_sdpa", test_block_sparse_profile_and_selected_kv_sdpa),
        ("sharded_nvfp4_loader_roundtrip", test_sharded_nvfp4_loader_roundtrip),
        ("end_to_end_ministack_dense_and_sparse", test_end_to_end_ministack_dense_and_sparse),
        ("memory_guard_stages_and_watchdog", test_memory_guard_stages_and_watchdog),
    ]
    print(f"magi2_mlx.test_model | MLX {mx.__version__} | device={mx.default_device()}")
    for name, fn in tests:
        t0 = time.perf_counter()
        res = fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"PASS {name} ({dt_ms:.1f} ms): {res}")


if __name__ == "__main__":
    main()
