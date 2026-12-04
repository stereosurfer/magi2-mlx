"""Comprehensive M5 Max GPU unit tests for Phase 2 magi2_mlx core library."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors import safe_open

# Allow running both as `python magi2_mlx/test_core.py` and `python -m magi2_mlx.test_core`
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from magi2_mlx import (
    LAYOUT_272P,
    LAYOUT_540P,
    AccelerationController,
    AudioRMSDriftGuard,
    BlockSparseKVSelector,
    BlockSparseProfile,
    CFGConfig,
    FlowUniPCMultistepScheduler,
    MHCHandler,
    Magi2Config,
    Magi2SelfAttention,
    NVFP4ExpertWeights,
    NVFP4MoEMLP,
    TaylorSeerForecaster,
    TokenLayout,
    ada_ln,
    ada_ln_gate,
    apply_3d_rope,
    build_3d_rope_freqs,
    colinb83_file_to_mlx_nvfp4,
    combine_cfg_pair,
    dequant_colinb83_ref_np,
    dequantize_nvfp4_mlx,
    make_synthetic_attention,
    make_synthetic_mhc_handler,
    make_synthetic_moe_layer,
    precalculate_cfg,
    rms_norm,
    sinkhorn_knopp,
    split_packed_rope,
    swiglu7_interleaved,
)

GOLDEN_DIR = Path(os.environ.get("MAGI2_GOLDEN_DIR", str(Path(__file__).resolve().parent.parent / "golden_ref")))
REAL_SLICE_PATH = GOLDEN_DIR / "real_layer2_nvfp4_slice.safetensors"
STEP0_REF_PATH = GOLDEN_DIR / "step0_golden_ref.safetensors"
PEAK_MEM_LIMIT_GIB = 6.0


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-8))


def _check_peak_mem(tag: str) -> float:
    peak_gib = mx.get_peak_memory() / (1024**3)
    assert peak_gib < PEAK_MEM_LIMIT_GIB, f"{tag} exceeded {PEAK_MEM_LIMIT_GIB} GiB: {peak_gib:.3f} GiB"
    return peak_gib


def test_config_and_layouts() -> dict[str, object]:
    cfg = Magi2Config()
    assert cfg.num_layers == 40
    assert cfg.num_dense_layers == 4
    assert cfg.num_moe_layers == 36
    assert cfg.num_heads == 24
    assert cfg.head_dim == 128
    assert cfg.dim == 3072
    assert cfg.moe_top_k == 6
    assert cfg.n_mhc == 4
    assert cfg.stream_dim == 12288
    assert cfg.text_dim == 5120

    smoke_cfg = Magi2Config.smoke_test()
    assert smoke_cfg.moe_experts_per_head == 64

    assert LAYOUT_272P.num_video_tokens == 14336
    assert LAYOUT_272P.num_video_blocks == 448
    assert LAYOUT_540P.num_video_tokens == 57344
    assert LAYOUT_540P.num_video_blocks == 1792
    assert LAYOUT_540P.total_tokens(456) == 58050
    assert LAYOUT_540P.total_tokens(429) == 58023
    return {"ok": True, "s540p_cond": LAYOUT_540P.total_tokens(456)}


def test_nvfp4_real_layer2_slice() -> dict[str, object]:
    mx.reset_peak_memory()
    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(REAL_SLICE_PATH), framework="numpy") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    deq_diffs: dict[str, dict[str, float]] = {}
    packs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for name in ("W_gate", "W_up", "W_down"):
        w_u8 = tensors[f"{name}.weight"]
        ws_u8 = tensors[f"{name}.weight_scale"]
        if ws_u8.dtype != np.uint8:
            ws_u8 = ws_u8.view(np.uint8)
        s2 = tensors[f"{name}.weight_scale_2"].astype(np.float32).reshape(-1)
        packs[name] = (w_u8, ws_u8, s2)

        ref_f32 = dequant_colinb83_ref_np(w_u8, ws_u8, s2)
        w_q, scales, scale2 = colinb83_file_to_mlx_nvfp4(w_u8, ws_u8, s2)
        deq_mlx = dequantize_nvfp4_mlx(w_q, scales, scale2, dtype=mx.float32)
        mx.eval(deq_mlx)
        max_abs_f32 = float(np.max(np.abs(np.array(deq_mlx, copy=False) - ref_f32)))
        assert max_abs_f32 == 0.0, f"{name} dequant max_abs_diff={max_abs_f32} != 0.0"

        ext_bf16 = np.transpose(tensors[f"{name}.deq_ref_f32"].astype(np.float32), (0, 2, 1))
        deq_bf16 = np.array(deq_mlx.astype(mx.bfloat16).astype(mx.float32), copy=False)
        max_abs_bf16 = float(np.max(np.abs(deq_bf16 - ext_bf16)))
        assert max_abs_bf16 == 0.0, f"{name} bf16 vs torch max_abs_diff={max_abs_bf16} != 0.0"
        deq_diffs[name] = {"max_abs_f32": max_abs_f32, "max_abs_bf16_vs_torch": max_abs_bf16}

    experts = NVFP4ExpertWeights.from_colinb83_packs(packs["W_gate"], packs["W_up"], packs["W_down"])
    mx.eval(experts.wgu_q, experts.wgu_s, experts.wg_s2, experts.wu_s2, experts.wd_q, experts.wd_s, experts.wd_s2)

    moe = NVFP4MoEMLP(experts, num_heads=1, experts_per_head=16, top_k=6, chunk_tokens=8192)
    moe_chunked = NVFP4MoEMLP(experts, num_heads=1, experts_per_head=16, top_k=6, chunk_tokens=16)

    x_mx = mx.array(tensors["x_test_f32"], dtype=mx.bfloat16)
    e_idx_mx = mx.array(tensors["e_idx"], dtype=mx.int32)
    probs_mx = mx.array(tensors["probs_f32"], dtype=mx.float32)
    mx.eval(x_mx, e_idx_mx, probs_mx)

    y_mlx = moe.forward_head(x_mx, e_idx_mx, probs_mx, head_idx=0)
    y_chunk = moe_chunked.forward_head(x_mx, e_idx_mx, probs_mx, head_idx=0)
    mx.eval(y_mlx, y_chunk)

    y_np = np.array(y_mlx.astype(mx.float32), copy=False)
    y_chunk_np = np.array(y_chunk.astype(mx.float32), copy=False)
    y_torch_ref = tensors["y_ref_f32"].astype(np.float32)

    rel_l2_torch = _rel_l2(y_np, y_torch_ref)
    chunk_diff = float(np.max(np.abs(y_np - y_chunk_np)))
    assert rel_l2_torch < 0.006, f"MoE rel_l2_vs_torch={rel_l2_torch:.6f} >= 0.006"
    assert chunk_diff == 0.0, f"Chunked MoE mismatch: {chunk_diff}"

    peak_gib = _check_peak_mem("test_nvfp4_real_layer2_slice")
    mx.clear_cache()
    return {
        "dequant": deq_diffs,
        "moe_rel_l2_vs_torch": round(rel_l2_torch, 6),
        "chunk_max_abs_diff": chunk_diff,
        "peak_gib": round(peak_gib, 3),
    }


def test_solver_step0_and_acceleration() -> dict[str, object]:
    mx.reset_peak_memory()
    with safe_open(str(STEP0_REF_PATH), framework="numpy") as f:
        lat_init = f.get_tensor("latent_init")
        aud_init = f.get_tensor("audio_latent_init")
        pred_v = f.get_tensor("pred_video_cond_uncond")
        pred_a = f.get_tensor("pred_audio_cond_uncond")
        v_cfg_v_ref = f.get_tensor("v_cfg_video")
        v_cfg_a_ref = f.get_tensor("v_cfg_audio")
        lat_step0_ref = f.get_tensor("latent_after_step0")
        aud_step0_ref = f.get_tensor("audio_after_step0")
        t0_ref = float(f.get_tensor("timestep_0")[0])

    cfg = Magi2Config()
    v_sched = FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps)
    a_sched = FlowUniPCMultistepScheduler(num_train_timesteps=cfg.num_train_timesteps)
    v_sched.set_timesteps(cfg.default_num_steps, shift=cfg.flow_shift)
    a_sched.set_timesteps(cfg.default_num_steps, shift=cfg.flow_shift)
    assert float(v_sched.timesteps[0]) == t0_ref, f"t0 mismatch: {v_sched.timesteps[0]} != {t0_ref}"

    cfg_conf = CFGConfig(
        video_txt_guidance_scale=cfg.video_cfg_scale,
        audio_txt_guidance_scale=cfg.audio_cfg_scale,
    )
    video_cfgs, audio_cfgs = precalculate_cfg(v_sched.timesteps, lat_init.shape[2], cfg_conf)

    v_cfg_v, v_cfg_a = combine_cfg_pair(
        mx.array(pred_v),
        mx.array(pred_a),
        video_cfgs[0],
        audio_cfgs[0],
    )
    lat_next = v_sched.step(v_cfg_v, 0, mx.array(lat_init))
    aud_next = a_sched.step(v_cfg_a, 0, mx.array(aud_init))
    mx.eval(v_cfg_v, v_cfg_a, lat_next, aud_next)

    err_vv = _rel_l2(np.array(v_cfg_v, copy=False), v_cfg_v_ref)
    err_va = _rel_l2(np.array(v_cfg_a, copy=False), v_cfg_a_ref)
    err_lat = _rel_l2(np.array(lat_next, copy=False), lat_step0_ref)
    err_aud = _rel_l2(np.array(aud_next, copy=False), aud_step0_ref)
    assert max(err_vv, err_va, err_lat, err_aud) < 1e-3, (err_vv, err_va, err_lat, err_aud)

    # TaylorSeer quadratic trajectory test
    ts = TaylorSeerForecaster(order=2)
    for t_val in (1.0, 0.85, 0.65):
        y_t = mx.array([2.0 * t_val * t_val - 3.0 * t_val + 1.5], dtype=mx.float32)
        ts.observe(t_val, y_t)
    pred_t = ts.predict(0.40)
    mx.eval(pred_t)
    expected_t = 2.0 * 0.40 * 0.40 - 3.0 * 0.40 + 1.5
    taylor_err = abs(float(pred_t.item()) - expected_t)
    assert taylor_err < 1e-5, f"TaylorSeer quadratic error {taylor_err}"

    # AccelerationController + CFG-Cache + AudioRMSDriftGuard test
    ctrl = AccelerationController(
        enable_taylor=False,
        enable_cfg_cache=True,
        cfg_cache_warmup=1,
        cfg_cache_interval=2,
        audio_guard=AudioRMSDriftGuard(min_rms_ratio=0.7, max_rms_ratio=1.4),
    )
    p0 = ctrl.plan_step(0)
    assert p0.mode == "full_cfg"
    _, _, rep0 = ctrl.resolve_velocities(
        p0,
        t_coord=float(v_sched.sigmas[0]),
        pred_video_cond=mx.array(pred_v[0:1]),
        pred_video_uncond=mx.array(pred_v[1:2]),
        pred_audio_cond=mx.array(pred_a[0:1]),
        pred_audio_uncond=mx.array(pred_a[1:2]),
        video_cfg_scale=5.0,
        audio_cfg_scale=7.0,
    )
    assert not rep0.clamped

    # Step 1 uses CFG-Cache; inject an anomalous 3x audio spike to verify guard clamps & flags refresh
    p1 = ctrl.plan_step(1)
    assert p1.mode == "cfg_cache"
    v_v1, v_a1, rep1 = ctrl.resolve_velocities(
        p1,
        t_coord=float(v_sched.sigmas[1]),
        pred_video_cond=mx.array(pred_v[0:1]),
        pred_audio_cond=mx.array(pred_a[0:1]) * 3.0,
        video_cfg_scale=5.0,
        audio_cfg_scale=7.0,
    )
    mx.eval(v_v1, v_a1)
    assert rep1.clamped and rep1.force_refresh
    p2 = ctrl.plan_step(2)
    assert p2.mode == "full_cfg"

    peak_gib = _check_peak_mem("test_solver_step0_and_acceleration")
    mx.clear_cache()
    return {
        "v_cfg_video_rel_l2": err_vv,
        "v_cfg_audio_rel_l2": err_va,
        "latent_step0_rel_l2": err_lat,
        "audio_step0_rel_l2": err_aud,
        "taylor_quad_err": taylor_err,
        "guard_scale_applied": round(rep1.scale_applied, 4),
        "peak_gib": round(peak_gib, 3),
    }


def test_attention_sinks_rope_qtile_sparse() -> dict[str, object]:
    mx.reset_peak_memory()
    # 1. Verify native 1D (24,) bfloat16 sinks against FP32 manual attention
    B, H, S, D = 1, 24, 64, 128
    mx.random.seed(7)
    q = mx.random.normal((B, H, S, D), dtype=mx.bfloat16)
    k = mx.random.normal((B, H, S, D), dtype=mx.bfloat16)
    v = mx.random.normal((B, H, S, D), dtype=mx.bfloat16)
    sinks_bf16 = (mx.random.normal((H,), dtype=mx.float32) * 2.0).astype(mx.bfloat16)
    scale = 1.0 / np.sqrt(D)
    mx.eval(q, k, v, sinks_bf16)

    out_mlx = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks_bf16)
    qf, kf, vf = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    logits = mx.matmul(qf, kf.transpose(0, 1, 3, 2)) * scale
    sink_col = mx.broadcast_to(sinks_bf16.astype(mx.float32)[None, :, None, None], (B, H, S, 1))
    probs = mx.softmax(mx.concatenate([logits, sink_col], axis=-1), axis=-1)[..., :S]
    ref_out = mx.matmul(probs, vf)
    mx.eval(out_mlx, ref_out)
    sinks_max_abs = float(mx.max(mx.abs(out_mlx.astype(mx.float32) - ref_out)).item())
    assert sinks_max_abs < 0.015, f"SDPA sinks max_abs={sinks_max_abs}"

    # 2. Verify golden_ref packed 3D RoPE compatibility (S=384, 96 -> 48 pairs rotated, 32 tail preserved)
    with safe_open(str(STEP0_REF_PATH), framework="numpy") as f:
        rope_ref = mx.array(f.get_tensor("b0_pre_adapter_rope"), dtype=mx.float32)
    rcos, rsin = split_packed_rope(rope_ref)
    assert rcos.shape == (384, 48) and rsin.shape == (384, 48)
    x_rope_test = mx.random.normal((1, 384, H, D), dtype=mx.bfloat16)
    x_rotated = apply_3d_rope(x_rope_test, rcos, rsin)
    mx.eval(x_rotated)
    tail_diff = float(mx.max(mx.abs(x_rotated[..., 96:].astype(mx.float32) - x_rope_test[..., 96:].astype(mx.float32))).item())
    assert tail_diff == 0.0, f"Unrotated tail dims altered: {tail_diff}"

    # 3. Verify Magi2SelfAttention Q-tile chunking & BlockSparseKVSelector
    attn = make_synthetic_attention(num_heads=24, head_dim=128, use_sinks=True, seed=11)
    layout = TokenLayout(
        name="tiny3d",
        width=64,
        height=64,
        num_frames_lat=4,
        lat_h=4,
        lat_w=4,
        num_audio_tokens=10,
        block_grid=(2, 2, 2),
    )
    n_txt = 8
    S_test = layout.total_tokens(n_txt)  # 64 + 10 + 8 = 82
    x_in = mx.random.normal((S_test, 3072), dtype=mx.bfloat16)
    c3d, s3d = build_3d_rope_freqs(4, 4, 4, num_audio_tokens=10, num_text_tokens=n_txt)
    mx.eval(x_in, c3d, s3d)

    y_full = attn(x_in, rope_cos=c3d, rope_sin=s3d)
    y_tile = attn(x_in, rope_cos=c3d, rope_sin=s3d, q_tile=32)
    mx.eval(y_full, y_tile)
    qtile_rel = _rel_l2(np.array(y_tile.astype(mx.float32), copy=False), np.array(y_full.astype(mx.float32), copy=False))
    assert qtile_rel < 1e-3, f"Q-tile mismatch rel_l2={qtile_rel}"

    profile = BlockSparseProfile(block_grid=(2, 2, 2), keep_video_block_frac=0.5, dense_layers=(0, 1, 38, 39))
    sparse_hook = BlockSparseKVSelector(profile)
    attn_l2 = make_synthetic_attention(num_heads=24, head_dim=128, use_sinks=True, layer_idx=2, seed=11)
    y_sparse = attn_l2(x_in, rope_cos=c3d, rope_sin=s3d, q_tile=32, kv_hook=sparse_hook, layout=layout, num_text_tokens=n_txt)
    mx.eval(y_sparse)
    assert y_sparse.shape == (S_test, 3072) and y_sparse.dtype == mx.bfloat16

    peak_gib = _check_peak_mem("test_attention_sinks_rope_qtile_sparse")
    mx.clear_cache()
    return {
        "sinks_max_abs_vs_fp32": round(sinks_max_abs, 6),
        "qtile_rel_l2": round(qtile_rel, 7),
        "sparse_shape": list(y_sparse.shape),
        "peak_gib": round(peak_gib, 3),
    }


def test_mhc_sinkhorn_and_adaln() -> dict[str, object]:
    mx.reset_peak_memory()
    logits = mx.random.normal((64, 4, 4), dtype=mx.float32) * 0.5
    ds = sinkhorn_knopp(logits, num_iters=20)
    mx.eval(ds)
    ds_np = np.array(ds, copy=False)
    row_err = float(np.max(np.abs(ds_np.sum(axis=-1) - 1.0)))
    col_err = float(np.max(np.abs(ds_np.sum(axis=-2) - 1.0)))
    assert np.min(ds_np) >= 0.0
    assert row_err < 1e-5 and col_err < 1e-5, (row_err, col_err)

    mhc = make_synthetic_mhc_handler(n_mhc=4, dim=3072, sinkhorn_iters=20, seed=5)
    s_stream = mx.random.normal((32, 4, 3072), dtype=mx.bfloat16)
    x_in, h_post, h_res = mhc.pre_mix(s_stream)
    y_out = ada_ln(x_in, mx.ones((32, 3072), dtype=mx.bfloat16) * 0.1, mx.zeros((32, 3072), dtype=mx.bfloat16))
    s_next = mhc.post_mix(s_stream, ada_ln_gate(x_in, y_out, mx.ones((32, 3072), dtype=mx.bfloat16)), h_post, h_res)
    mx.eval(s_next)
    assert s_next.shape == (32, 4, 3072) and s_next.dtype == mx.bfloat16

    peak_gib = _check_peak_mem("test_mhc_sinkhorn_and_adaln")
    mx.clear_cache()
    return {"row_sum_err": row_err, "col_sum_err": col_err, "peak_gib": round(peak_gib, 3)}


def test_synthetic_1layer_dense_and_moe_smoke() -> dict[str, object]:
    cfg = Magi2Config.smoke_test(moe_experts_per_head=64, moe_num_heads=12)
    S = 512
    c_rope, s_rope = build_3d_rope_freqs(4, 8, 16, num_audio_tokens=0, num_text_tokens=0)  # 4*8*16 = 512
    mx.eval(c_rope, s_rope)

    # --- 1. Dense Layer Smoke Test (layer 0) ---
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    s_stream = mx.random.normal((S, cfg.n_mhc, cfg.dim), dtype=mx.bfloat16) * 0.1
    mhc_a = make_synthetic_mhc_handler(n_mhc=cfg.n_mhc, dim=cfg.dim, sinkhorn_iters=cfg.sinkhorn_iters, seed=10)
    attn_d = make_synthetic_attention(num_heads=cfg.num_heads, head_dim=cfg.head_dim, q_tile=256, layer_idx=0, seed=11)
    mhc_m = make_synthetic_mhc_handler(n_mhc=cfg.n_mhc, dim=cfg.dim, sinkhorn_iters=cfg.sinkhorn_iters, seed=12)
    dense_norm = mx.ones((cfg.dim,), dtype=mx.bfloat16)
    dense_ug = mx.random.normal((2 * cfg.dense_intermediate_dim, cfg.dim), dtype=mx.bfloat16) * 0.02
    dense_down = mx.random.normal((cfg.dim, cfg.dense_intermediate_dim), dtype=mx.bfloat16) * 0.02
    mx.eval(s_stream, dense_norm, dense_ug, dense_down)

    s_mid = mhc_a.apply(s_stream, lambda x: attn_d(x, rope_cos=c_rope, rope_sin=s_rope))
    s_dense_out = mhc_m.apply(
        s_mid,
        lambda x: mx.matmul(
            swiglu7_interleaved(mx.matmul(rms_norm(x, dense_norm, cfg.rms_norm_eps), dense_ug.T)),
            dense_down.T,
        ),
    )
    mx.eval(s_dense_out)
    mx.synchronize()
    dense_ms = (time.perf_counter() - t0) * 1000.0
    dense_peak_gib = _check_peak_mem("dense_layer_smoke")
    assert s_dense_out.shape == (S, cfg.n_mhc, cfg.dim) and s_dense_out.dtype == mx.bfloat16
    assert bool(mx.all(mx.isfinite(s_dense_out)).item())

    del mhc_a, attn_d, mhc_m, dense_norm, dense_ug, dense_down, s_mid, s_dense_out
    mx.clear_cache()

    # --- 2. MoE Layer Smoke Test (layer 2, E=64 per head, 12 heads, NVFP4) ---
    mx.reset_peak_memory()
    t1 = time.perf_counter()
    mhc_a2 = make_synthetic_mhc_handler(n_mhc=cfg.n_mhc, dim=cfg.dim, sinkhorn_iters=cfg.sinkhorn_iters, seed=20)
    attn_m = make_synthetic_attention(num_heads=cfg.num_heads, head_dim=cfg.head_dim, q_tile=256, layer_idx=2, seed=21)
    mhc_m2 = make_synthetic_mhc_handler(n_mhc=cfg.n_mhc, dim=cfg.dim, sinkhorn_iters=cfg.sinkhorn_iters, seed=22)
    moe_norm = mx.ones((cfg.dim,), dtype=mx.bfloat16)
    moe_mlp = make_synthetic_moe_layer(
        dim=cfg.dim,
        num_heads=cfg.moe_num_heads,
        experts_per_head=cfg.moe_experts_per_head,
        d_head=cfg.moe_head_dim,
        d_expert=cfg.moe_expert_dim,
        top_k=cfg.moe_top_k,
        shared_dim=cfg.shared_expert_dim,
        chunk_tokens=cfg.moe_chunk_tokens,
        seed=23,
    )
    mx.eval(moe_norm)

    s_mid2 = mhc_a2.apply(s_stream, lambda x: attn_m(x, rope_cos=c_rope, rope_sin=s_rope))
    s_moe_out = mhc_m2.apply(s_mid2, lambda x: moe_mlp(rms_norm(x, moe_norm, cfg.rms_norm_eps)))
    mx.eval(s_moe_out)
    mx.synchronize()
    moe_ms = (time.perf_counter() - t1) * 1000.0
    moe_peak_gib = _check_peak_mem("moe_layer_smoke")
    assert s_moe_out.shape == (S, cfg.n_mhc, cfg.dim) and s_moe_out.dtype == mx.bfloat16
    assert bool(mx.all(mx.isfinite(s_moe_out)).item())

    del mhc_a2, attn_m, mhc_m2, moe_norm, moe_mlp, s_mid2, s_moe_out, s_stream
    mx.clear_cache()

    return {
        "seq_len": S,
        "dense_ms": round(dense_ms, 2),
        "dense_peak_gib": round(dense_peak_gib, 3),
        "moe_ms": round(moe_ms, 2),
        "moe_peak_gib": round(moe_peak_gib, 3),
    }


def main() -> None:
    tests = [
        ("config_and_layouts", test_config_and_layouts),
        ("nvfp4_real_layer2_slice", test_nvfp4_real_layer2_slice),
        ("solver_step0_and_acceleration", test_solver_step0_and_acceleration),
        ("attention_sinks_rope_qtile_sparse", test_attention_sinks_rope_qtile_sparse),
        ("mhc_sinkhorn_and_adaln", test_mhc_sinkhorn_and_adaln),
        ("synthetic_1layer_dense_and_moe_smoke", test_synthetic_1layer_dense_and_moe_smoke),
    ]
    print(f"magi2_mlx.test_core | MLX {mx.__version__} | device={mx.default_device()}")
    for name, fn in tests:
        t0 = time.perf_counter()
        res = fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"PASS {name} ({dt_ms:.1f} ms): {res}")


if __name__ == "__main__":
    main()
