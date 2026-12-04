"""Tests for 540p chunked DiT execution, Pre/Post adapters, I2V conditioning, and AudioVAE sliding-window decode."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from PIL import Image
from safetensors import safe_open

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from magi2_mlx.attention import BlockSparseKVSelector, BlockSparseProfile
from magi2_mlx.config import LAYOUT_272P, Magi2Config, TokenLayout
from magi2_mlx.i2v import (
    I2VConditioner,
    I2VSpec,
    denormalize_wan22_latent,
    normalize_wan22_latent,
)
from magi2_mlx.model import (
    Magi2BoundaryBlock,
    Magi2MoEBlock,
    Magi2PreviewModel,
    Modality,
    ModalityDispatcher,
    PostAdapter,
    PreAdapter,
    build_coords_for_layout,
    sinusoidal_embedding_1d,
)
from magi2_mlx.solver import FlowUniPCMultistepScheduler, combine_cfg
from magi2_vae_mlx.audio_vae import AudioVAE, AudioVAEConfig

GOLDEN_DIR = Path(os.environ.get("MAGI2_GOLDEN_DIR", str(Path(__file__).resolve().parent.parent / "golden_ref")))
ATTN_PROFILE_PATH = GOLDEN_DIR / "attn_sparsity_profile.json"
VAE_REF_PATH = GOLDEN_DIR / "vae_golden_ref.safetensors"
PART_C_META_PATH = GOLDEN_DIR / "part_c_meta.json"
PEAK_MEM_LIMIT_GIB = 6.0


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-8))


def _check_peak_mem(tag: str) -> float:
    peak_gib = mx.get_peak_memory() / (1024**3)
    assert peak_gib < PEAK_MEM_LIMIT_GIB, f"{tag} exceeded {PEAK_MEM_LIMIT_GIB} GiB: {peak_gib:.3f} GiB"
    return peak_gib


def _init_small_audio_weights(model: nn.Module, *, scale: float = 0.02, seed: int = 42) -> None:
    rng = np.random.RandomState(seed)
    updates: list[tuple[str, mx.array]] = []
    for k, v in tree_flatten(model.parameters()):
        if k.endswith(".bias") or k.endswith(".alpha") or k.endswith(".beta"):
            arr = np.zeros(v.shape, dtype=np.float32)
        elif k.endswith(".weight") and v.ndim >= 2:
            fan_in = int(np.prod(v.shape[1:]))
            std = scale / np.sqrt(max(fan_in, 1))
            arr = rng.randn(*v.shape).astype(np.float32) * std
        else:
            arr = np.ones(v.shape, dtype=np.float32)
        updates.append((k, mx.array(arr, dtype=mx.float32)))
    model.update(tree_unflatten(updates))
    mx.eval(model.parameters())


def test_pre_adapter_chunked_and_text_once() -> dict[str, Any]:
    mx.reset_peak_memory()
    cfg = Magi2Config.smoke_test(moe_experts_per_head=16, moe_num_heads=12)
    pre = PreAdapter.random_synthetic(cfg, seed=11)

    layout = TokenLayout(
        name="mini_pre",
        width=128,
        height=64,
        num_frames_lat=4,
        lat_h=4,
        lat_w=8,
        num_audio_tokens=250,
        block_grid=(2, 2, 4),
    )
    n_vid = layout.num_video_tokens  # 128
    n_aud = layout.num_audio_tokens  # 250
    n_txt = 64

    mx.random.seed(12)
    v_tok = mx.random.normal((n_vid, cfg.video_latent_channels), dtype=mx.float32) * 0.5
    a_tok = mx.random.normal((n_aud, cfg.audio_latent_channels), dtype=mx.float32) * 0.5
    t_tok = mx.random.normal((n_txt, cfg.text_dim), dtype=mx.float32) * 0.1
    coords = build_coords_for_layout(layout, n_txt)
    mx.eval(v_tok, a_tok, t_tok, coords)

    # 1. Exact fp32 parity against PreAdapter.__call__ + scalar timestep overwrite
    x_ref, rope_ref = pre(v_tok, a_tok, t_tok, coords)
    raw_t_scalar = np.concatenate(
        [
            np.full((n_vid,), 0.6, dtype=np.float32),
            np.full((n_aud,), 0.4, dtype=np.float32),
            np.zeros((n_txt,), dtype=np.float32),
        ]
    )
    t_emb_ref = sinusoidal_embedding_1d(64, mx.array(raw_t_scalar, dtype=mx.float32))
    x_ref_t = mx.concatenate([t_emb_ref, x_ref[:, 64:]], axis=-1)

    x_chunk_f32, rope_chunk = pre.forward_chunked(
        v_tok,
        a_tok,
        t_tok,
        coords,
        t_video=0.6,
        t_audio=0.4,
        chunk_size=128,
        out_dtype=mx.float32,
    )
    mx.eval(x_ref_t, rope_ref, x_chunk_f32, rope_chunk)
    f32_diff = float(mx.max(mx.abs(x_chunk_f32 - x_ref_t)).item())
    rope_diff = float(mx.max(mx.abs(rope_chunk - rope_ref)).item())
    assert f32_diff < 1e-5, f"PreAdapter forward_chunked fp32 diff={f32_diff}"
    assert rope_diff < 1e-6, f"PreAdapter rope diff={rope_diff}"

    # 2. Per-frame timestep + embed_text_once + release_text_embedder in BF16
    frame_t = mx.array([0.0, 0.25, 0.5, 0.75], dtype=mx.float32)
    raw_t_i2v = np.concatenate(
        [
            np.repeat(np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float32), n_vid // 4),
            np.full((n_aud,), 0.6, dtype=np.float32),
            np.zeros((n_txt,), dtype=np.float32),
        ]
    )
    t_emb_i2v = sinusoidal_embedding_1d(64, mx.array(raw_t_i2v, dtype=mx.float32))
    x_i2v_ref_bf16 = mx.concatenate([t_emb_i2v, x_ref[:, 64:]], axis=-1).astype(mx.bfloat16)

    text_rows = pre.embed_text_once(t_tok, chunk_size=32)
    assert text_rows.shape == (n_txt, cfg.stream_dim)
    assert text_rows.dtype == mx.bfloat16
    t0_ref = sinusoidal_embedding_1d(64, mx.zeros((n_txt,), dtype=mx.float32)).astype(mx.bfloat16)
    txt_t0_diff = float(mx.max(mx.abs(text_rows[:, :64].astype(mx.float32) - t0_ref.astype(mx.float32))).item())
    assert txt_t0_diff == 0.0, f"embed_text_once channels 0..64 diff={txt_t0_diff}"

    pre.release_text_embedder()
    assert pre.text_w is None and pre.text_b is None
    try:
        pre(v_tok, a_tok, t_tok, coords)
        raise AssertionError("Expected RuntimeError when calling PreAdapter after release_text_embedder")
    except RuntimeError:
        pass

    x_i2v_chunk, _ = pre.forward_chunked(
        v_tok,
        a_tok,
        text_rows,
        coords,
        t_video_per_token=frame_t,
        t_audio=0.6,
        precomputed_text_rows=True,
        chunk_size=128,
    )
    mx.eval(x_i2v_ref_bf16, x_i2v_chunk)
    assert x_i2v_chunk.dtype == mx.bfloat16
    bf16_diff = float(
        mx.max(mx.abs(x_i2v_chunk.astype(mx.float32) - x_i2v_ref_bf16.astype(mx.float32))).item()
    )
    assert bf16_diff < 1e-5, f"PreAdapter embed_text_once + per-frame t diff={bf16_diff}"

    peak_gib = _check_peak_mem("test_pre_adapter_chunked_and_text_once")
    mx.clear_cache()
    return {
        "fp32_max_abs_diff": f32_diff,
        "i2v_bf16_max_abs_diff": bf16_diff,
        "rope_max_abs_diff": rope_diff,
        "peak_gib": round(peak_gib, 4),
    }


def test_post_adapter_chunked() -> dict[str, Any]:
    mx.reset_peak_memory()
    cfg = Magi2Config.smoke_test(moe_experts_per_head=16, moe_num_heads=12)
    post = PostAdapter.random_synthetic(cfg, seed=17)

    n_vid, n_aud, n_txt = 512, 250, 64
    S = n_vid + n_aud + n_txt
    mx.random.seed(18)
    x = mx.random.normal((S, cfg.stream_dim), dtype=mx.bfloat16)
    mx.eval(x)

    v_ref, a_ref = post(x, n_vid, n_aud)
    v_chk, a_chk = post.forward_chunked(x, n_vid, n_aud, chunk_size=128)
    mx.eval(v_ref, a_ref, v_chk, a_chk)

    v_diff = float(mx.max(mx.abs(v_chk - v_ref)).item())
    a_diff = float(mx.max(mx.abs(a_chk - a_ref)).item())
    assert v_diff < 1e-5, f"PostAdapter video chunked diff={v_diff}"
    assert a_diff < 1e-5, f"PostAdapter audio chunked diff={a_diff}"

    peak_gib = _check_peak_mem("test_post_adapter_chunked")
    mx.clear_cache()
    return {
        "video_max_abs_diff": v_diff,
        "audio_max_abs_diff": a_diff,
        "peak_gib": round(peak_gib, 4),
    }


def test_block_token_chunked_boundary_and_moe() -> dict[str, Any]:
    mx.reset_peak_memory()
    cfg = Magi2Config.smoke_test(moe_experts_per_head=16, moe_num_heads=12)
    profile = BlockSparseProfile.from_json(ATTN_PROFILE_PATH, target_video_recall=0.85)
    selector = BlockSparseKVSelector(profile)

    layout = TokenLayout(
        name="mini_block",
        width=128,
        height=64,
        num_frames_lat=4,
        lat_h=8,
        lat_w=8,
        num_audio_tokens=112,
        block_grid=(2, 4, 4),
    )
    n_vid = layout.num_video_tokens  # 256
    n_aud = layout.num_audio_tokens  # 112
    n_txt = 16
    S = n_vid + n_aud + n_txt  # 384 (3 * 128)

    pre = PreAdapter.random_synthetic(cfg, seed=21)
    coords = build_coords_for_layout(layout, n_txt)
    rope = pre.rope(coords)

    mx.random.seed(22)
    h_in_bf = (mx.random.normal((S, cfg.stream_dim), dtype=mx.float32) * 0.25).astype(mx.bfloat16)
    mx.eval(h_in_bf, rope)

    # 1. Boundary dense block (layer 0, BF16), dense SDPA, token_chunk=128 vs None
    disp_id = ModalityDispatcher(counts=(n_vid, n_aud, n_txt))
    blk0_bf = Magi2BoundaryBlock.random_synthetic(cfg, layer_idx=0, dtype=mx.bfloat16, seed=23)
    out0_full = blk0_bf(h_in_bf, rope, disp_id, sparse_selector=None, layout=layout, token_chunk=None)
    out0_chk = blk0_bf(h_in_bf, rope, disp_id, sparse_selector=None, layout=layout, token_chunk=128)
    mx.eval(out0_full, out0_chk)
    l0_rel = _rel_l2(
        np.array(out0_chk.astype(mx.float32), copy=False),
        np.array(out0_full.astype(mx.float32), copy=False),
    )
    assert l0_rel < 1e-5, f"Boundary block token_chunk=128 rel_l2={l0_rel}"

    # 2. MoE block (layer 2, BF16) with Selected-KV BlockSparseKVSelector, token_chunk=128 vs None
    blk2_bf = Magi2MoEBlock.random_synthetic(cfg, layer_idx=2, dtype=mx.bfloat16, seed=24)
    assert profile.should_sparsify(2)
    out2_full = blk2_bf(h_in_bf, rope, disp_id, sparse_selector=selector, layout=layout, token_chunk=None)
    out2_chk = blk2_bf(h_in_bf, rope, disp_id, sparse_selector=selector, layout=layout, token_chunk=128)
    mx.eval(out2_full, out2_chk)
    l2_sparse_rel = _rel_l2(
        np.array(out2_chk.astype(mx.float32), copy=False),
        np.array(out2_full.astype(mx.float32), copy=False),
    )
    assert l2_sparse_rel < 1e-5, f"MoE sparse block (BF16) token_chunk=128 rel_l2={l2_sparse_rel}"

    # 3. Arbitrary non-128-multiple tail + NVFP4 MoE + BlockSparse SDPA (fp32 dense weights eliminate Metal BF16 M-tile drift)
    layout_tail = TokenLayout(
        name="mini_tail",
        width=128,
        height=64,
        num_frames_lat=4,
        lat_h=8,
        lat_w=8,
        num_audio_tokens=32,
        block_grid=(2, 4, 4),
    )
    S_tail = layout_tail.total_tokens(16)  # 256 + 32 + 16 = 304
    rope_tail = pre.rope(build_coords_for_layout(layout_tail, 16))
    disp_tail = ModalityDispatcher(counts=(256, 32, 16))
    h_tail_f32 = h_in_bf[:S_tail].astype(mx.float32)
    blk2_f32 = Magi2MoEBlock.random_synthetic(cfg, layer_idx=2, dtype=mx.float32, seed=24)
    out2_tail_full = blk2_f32(h_tail_f32, rope_tail, disp_tail, sparse_selector=selector, layout=layout_tail, token_chunk=None)
    out2_tail_chk = blk2_f32(h_tail_f32, rope_tail, disp_tail, sparse_selector=selector, layout=layout_tail, token_chunk=128)
    mx.eval(out2_tail_full, out2_tail_chk)
    l2_tail_rel = _rel_l2(np.array(out2_tail_chk), np.array(out2_tail_full))
    assert l2_tail_rel < 1e-5, f"MoE sparse tail block (fp32 dense + NVFP4) token_chunk=128 rel_l2={l2_tail_rel}"

    # 4. Non-monotonic interleaved ModalityDispatcher with token_chunk=128
    rng = np.random.default_rng(25)
    mapping_np = np.concatenate(
        [
            np.full((n_vid,), int(Modality.VIDEO), dtype=np.int32),
            np.full((n_aud,), int(Modality.AUDIO), dtype=np.int32),
            np.full((n_txt,), int(Modality.TEXT), dtype=np.int32),
        ]
    )
    rng.shuffle(mapping_np)
    disp_non_id = ModalityDispatcher(modality_mapping=mapping_np)
    assert not disp_non_id.is_identity
    h_perm_bf = disp_non_id.permute(h_in_bf)
    out_ni_full = blk0_bf(h_perm_bf, rope, disp_non_id, sparse_selector=None, layout=layout, token_chunk=None)
    out_ni_chk = blk0_bf(h_perm_bf, rope, disp_non_id, sparse_selector=None, layout=layout, token_chunk=128)
    mx.eval(out_ni_full, out_ni_chk)
    ni_rel = _rel_l2(
        np.array(out_ni_chk.astype(mx.float32), copy=False),
        np.array(out_ni_full.astype(mx.float32), copy=False),
    )
    assert ni_rel < 1e-5, f"Non-identity dispatcher token_chunk=128 rel_l2={ni_rel}"

    del blk0_bf, blk2_bf, blk2_f32, out0_full, out0_chk, out2_full, out2_chk, out2_tail_full, out2_tail_chk, out_ni_full, out_ni_chk
    peak_gib = _check_peak_mem("test_block_token_chunked_boundary_and_moe")
    mx.clear_cache()
    return {
        "boundary_dense_rel_l2": round(l0_rel, 8),
        "moe_sparse_bf16_rel_l2": round(l2_sparse_rel, 8),
        "moe_sparse_tail_nvfp4_rel_l2": round(l2_tail_rel, 8),
        "non_identity_rel_l2": round(ni_rel, 8),
        "peak_gib": round(peak_gib, 4),
    }


def test_model_forward_pair_and_upgraded_options() -> dict[str, Any]:
    mx.reset_peak_memory()
    cfg = Magi2Config.smoke_test(moe_experts_per_head=16, moe_num_heads=12)
    profile = BlockSparseProfile.from_json(ATTN_PROFILE_PATH, target_video_recall=0.85)
    model = Magi2PreviewModel.random_synthetic(
        cfg,
        layer_indices=[0, 2, 39],
        sparse_profile=profile,
        seed=31,
    )

    layout = TokenLayout(
        name="mini_pair",
        width=128,
        height=64,
        num_frames_lat=4,
        lat_h=8,
        lat_w=8,
        num_audio_tokens=112,
        block_grid=(2, 4, 4),
    )
    mx.random.seed(32)
    vid_c = mx.random.normal((1, cfg.video_latent_channels, 4, 8, 8), dtype=mx.float32) * 0.3
    vid_u = mx.random.normal((1, cfg.video_latent_channels, 4, 8, 8), dtype=mx.float32) * 0.3
    aud = mx.random.normal((1, layout.num_audio_tokens, cfg.audio_latent_channels), dtype=mx.float32) * 0.3
    txt_c = mx.random.normal((1, 16, cfg.text_dim), dtype=mx.float32) * 0.1
    txt_u = mx.random.normal((1, 14, cfg.text_dim), dtype=mx.float32) * 0.1
    frame_t_c = mx.array([0.0, 0.5, 0.5, 0.5], dtype=mx.float32)
    frame_t_u = mx.array([0.5, 0.5, 0.5, 0.5], dtype=mx.float32)
    mx.eval(vid_c, vid_u, aud, txt_c, txt_u, frame_t_c, frame_t_u)

    # 1. Standard forward_pair vs two independent __call__ invocations
    pv_ref_c, pa_ref_c = model(vid_c, aud, txt_c, t_step=500.0, layout=layout, use_sparse=True)
    pv_ref_u, pa_ref_u = model(vid_c, aud, txt_u, t_step=500.0, layout=layout, use_sparse=True)
    (pv_p_c, pa_p_c), (pv_p_u, pa_p_u) = model.forward_pair(
        vid_c, aud, txt_c, txt_u, t_step=500.0, layout=layout, use_sparse=True
    )
    mx.eval(pv_ref_c, pa_ref_c, pv_ref_u, pa_ref_u, pv_p_c, pa_p_c, pv_p_u, pa_p_u)
    pair_std_rel = max(
        _rel_l2(np.array(pv_p_c), np.array(pv_ref_c)),
        _rel_l2(np.array(pa_p_c), np.array(pa_ref_c)),
        _rel_l2(np.array(pv_p_u), np.array(pv_ref_u)),
        _rel_l2(np.array(pa_p_u), np.array(pa_ref_u)),
    )
    assert pair_std_rel < 1e-5, f"forward_pair standard rel_l2={pair_std_rel}"

    # 2. Upgraded options (precomputed_text_rows, video_frame_t_norm, chunked adapters, token_chunk)
    rows_c = model.pre_adapter.embed_text_once(txt_c, chunk_size=16)
    rows_u = model.pre_adapter.embed_text_once(txt_u, chunk_size=16)

    pv_up_c, pa_up_c = model(
        vid_c,
        aud,
        None,
        t_step=500.0,
        layout=layout,
        use_sparse=True,
        q_tile=64,
        token_chunk=128,
        precomputed_text_rows=rows_c,
        video_frame_t_norm=frame_t_c,
        use_chunked_adapters=True,
        adapter_chunk_size=128,
    )
    pv_up_u, pa_up_u = model(
        vid_u,
        aud,
        None,
        t_step=500.0,
        layout=layout,
        use_sparse=True,
        q_tile=64,
        token_chunk=128,
        precomputed_text_rows=rows_u,
        video_frame_t_norm=frame_t_u,
        use_chunked_adapters=True,
        adapter_chunk_size=128,
    )
    (pv_pu_c, pa_pu_c), (pv_pu_u, pa_pu_u) = model.forward_pair(
        vid_c,
        aud,
        None,
        None,
        t_step=500.0,
        layout=layout,
        video_latent_uncond=vid_u,
        precomputed_text_rows_cond=rows_c,
        precomputed_text_rows_uncond=rows_u,
        video_frame_t_norm=frame_t_c,
        video_frame_t_norm_uncond=frame_t_u,
        use_sparse=True,
        q_tile=64,
        token_chunk=128,
        use_chunked_adapters=True,
        adapter_chunk_size=128,
    )
    mx.eval(pv_up_c, pa_up_c, pv_up_u, pa_up_u, pv_pu_c, pa_pu_c, pv_pu_u, pa_pu_u)
    pair_up_rel = max(
        _rel_l2(np.array(pv_pu_c), np.array(pv_up_c)),
        _rel_l2(np.array(pa_pu_c), np.array(pa_up_c)),
        _rel_l2(np.array(pv_pu_u), np.array(pv_up_u)),
        _rel_l2(np.array(pa_pu_u), np.array(pa_up_u)),
    )
    assert pair_up_rel < 1e-5, f"forward_pair upgraded rel_l2={pair_up_rel}"

    # 3. Upgraded chunked path vs non-chunked reference on shared cond inputs
    pv_leg_c, pa_leg_c = model(
        vid_c,
        aud,
        txt_c,
        t_step=500.0,
        layout=layout,
        use_sparse=True,
        q_tile=64,
        video_frame_t_norm=frame_t_c,
        use_chunked_adapters=False,
        token_chunk=None,
    )
    mx.eval(pv_leg_c, pa_leg_c)
    chunk_vs_legacy_rel = max(
        _rel_l2(np.array(pv_up_c), np.array(pv_leg_c)),
        _rel_l2(np.array(pa_up_c), np.array(pa_leg_c)),
    )
    assert chunk_vs_legacy_rel < 1e-5, f"chunked e2e vs legacy rel_l2={chunk_vs_legacy_rel}"

    del model
    peak_gib = _check_peak_mem("test_model_forward_pair_and_upgraded_options")
    mx.clear_cache()
    return {
        "pair_standard_rel_l2": round(pair_std_rel, 8),
        "pair_upgraded_rel_l2": round(pair_up_rel, 8),
        "chunked_vs_legacy_rel_l2": round(chunk_vs_legacy_rel, 8),
        "peak_gib": round(peak_gib, 4),
    }


def test_i2v_conditioner_and_golden_ref() -> dict[str, Any]:
    mx.reset_peak_memory()
    with PART_C_META_PATH.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    with safe_open(str(VAE_REF_PATH), framework="numpy") as f:
        golden_img = f.get_tensor("i2v_img_f32")
        golden_lat = f.get_tensor("i2v_latent_f32")

    assert tuple(golden_img.shape) == tuple(meta["i2v_img_shape"]) == (1, 3, 1, 256, 448)
    assert tuple(golden_lat.shape) == tuple(meta["i2v_latent_shape"]) == (1, 48, 1, 16, 28)

    spec_272 = I2VSpec.from_layout(LAYOUT_272P)
    assert (spec_272.aligned_height, spec_272.aligned_width) == (256, 448)
    assert (spec_272.lat_h, spec_272.lat_w) == (16, 28)

    # Stride-16 floor alignment verification
    spec_unaligned = I2VSpec(height=263, width=455, stride=16)
    assert (spec_unaligned.aligned_height, spec_unaligned.aligned_width) == (256, 448)

    cond = I2VConditioner(spec_272)

    # 1. Golden image check & PIL resize/pad check
    prep_golden = cond.prepare_first_frame_image(golden_img)
    mx.eval(prep_golden)
    assert tuple(prep_golden.shape) == (1, 3, 1, 256, 448)
    assert prep_golden.dtype == mx.float32
    assert float(mx.max(mx.abs(prep_golden - mx.array(golden_img))).item()) == 0.0

    # Non-aligned PIL image -> resizepad with white padding onto stride-16 (256, 448)
    pil_raw = Image.new("RGB", (300, 200), (40, 120, 200))
    prep_pil = cond.prepare_first_frame_image(pil_raw)
    mx.eval(prep_pil)
    assert tuple(prep_pil.shape) == (1, 3, 1, 256, 448)
    prep_pil_np = np.array(prep_pil, copy=False)
    assert prep_pil_np.min() >= -1.0 - 1e-6 and prep_pil_np.max() <= 1.0 + 1e-6
    # White letterbox borders (leftmost column should be white=+1.0 for 300x200 in 448x256)
    assert float(prep_pil_np[0, 0, 0, 128, 0]) > 0.99

    # 2. Wan2.2 latent normalization roundtrip + golden latent check
    img_lat_mx = mx.array(golden_lat, dtype=mx.float32)
    raw_lat = denormalize_wan22_latent(img_lat_mx)
    renorm_lat = normalize_wan22_latent(raw_lat)
    mx.eval(raw_lat, renorm_lat)
    norm_rt_diff = float(mx.max(mx.abs(renorm_lat - img_lat_mx)).item())
    assert norm_rt_diff < 1e-5, f"Wan2.2 latent norm roundtrip diff={norm_rt_diff}"

    # 3. Injection & per-frame timesteps (lock_uncond=True vs False)
    mx.random.seed(41)
    T_lat = 4
    noise_lat = mx.random.normal((1, 48, T_lat, 16, 28), dtype=mx.float32)
    injected = cond.inject_first_frame_latent(noise_lat, img_lat_mx)
    mx.eval(injected)
    f0_diff = float(mx.max(mx.abs(injected[:, :, :1, :, :] - img_lat_mx)).item())
    tail_diff = float(mx.max(mx.abs(injected[:, :, 1:, :, :] - noise_lat[:, :, 1:, :, :])).item())
    assert f0_diff == 0.0 and tail_diff == 0.0

    t_cond = cond.build_frame_timesteps(T_lat, 0.75, is_uncond=False)
    t_unc_locked = cond.build_frame_timesteps(T_lat, 0.75, is_uncond=True)
    mx.eval(t_cond, t_unc_locked)
    assert np.allclose(np.array(t_cond), [0.0, 0.75, 0.75, 0.75])
    assert np.allclose(np.array(t_unc_locked), [0.0, 0.75, 0.75, 0.75])

    cond_unlocked = I2VConditioner(I2VSpec.from_layout(LAYOUT_272P, lock_uncond=False))
    t_unc_free = cond_unlocked.build_frame_timesteps(T_lat, 0.75, is_uncond=True)
    mx.eval(t_unc_free)
    assert np.allclose(np.array(t_unc_free), [0.75, 0.75, 0.75, 0.75])

    # 4. Multi-step UniPC + clamp_after_step stability
    sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000)
    sched.set_timesteps(4, shift=7.0)
    sample = injected
    for step_idx, _ in enumerate(sched.timesteps):
        pred_c = mx.ones_like(sample) * 0.2
        pred_u = mx.zeros_like(sample)
        v_cfg = combine_cfg(pred_c, pred_u, 5.0)
        sample = sched.step(v_cfg, step_idx, sample)
        sample = cond.clamp_after_step(sample, img_lat_mx)
        mx.eval(sample)

    clamp_f0_diff = float(mx.max(mx.abs(sample[:, :, :1, :, :] - img_lat_mx)).item())
    tail_moved = float(mx.max(mx.abs(sample[:, :, 1:, :, :] - injected[:, :, 1:, :, :])).item())
    assert clamp_f0_diff == 0.0, f"clamp_after_step frame 0 drifted: {clamp_f0_diff}"
    assert tail_moved > 0.01, "Expected frames 1..T-1 to advance during sampler steps"

    peak_gib = _check_peak_mem("test_i2v_conditioner_and_golden_ref")
    mx.clear_cache()
    return {
        "golden_img_mean": round(float(golden_img.mean()), 6),
        "golden_img_std": round(float(golden_img.std()), 6),
        "golden_lat_mean": round(float(golden_lat.mean()), 6),
        "golden_lat_std": round(float(golden_lat.std()), 6),
        "norm_roundtrip_diff": norm_rt_diff,
        "clamp_frame0_max_diff": clamp_f0_diff,
        "peak_gib": round(peak_gib, 4),
    }


def test_audio_vae_decode_chunked() -> dict[str, Any]:
    mx.reset_peak_memory()
    cfg = AudioVAEConfig.stable_audio_open_1_0()
    audio_vae = AudioVAE(cfg, include_encoder=False)
    _init_small_audio_weights(audio_vae, scale=0.02, seed=53)

    with safe_open(str(VAE_REF_PATH), framework="numpy") as f:
        if "z_aud_f32" in f.keys():
            z_np = f.get_tensor("z_aud_f32")
        else:
            rng = np.random.default_rng(54)
            z_np = rng.standard_normal((250, 64), dtype=np.float32) * 0.5
    assert tuple(z_np.shape) == (250, 64)
    z_mx = mx.array(z_np, dtype=mx.float32)
    mx.eval(z_mx)

    t0 = time.perf_counter()
    wav_full = audio_vae.decode(z_mx)
    mx.eval(wav_full)
    full_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    wav_chunk = audio_vae.decode_chunked(z_mx, chunk=64, halo=24)
    mx.eval(wav_chunk)
    chunk_ms = (time.perf_counter() - t1) * 1000.0

    assert tuple(wav_full.shape) == (1, 2, 512000)
    assert tuple(wav_chunk.shape) == (1, 2, 512000)
    wav_diff = float(mx.max(mx.abs(wav_chunk - wav_full)).item())
    wav_rel = _rel_l2(np.array(wav_chunk, copy=False), np.array(wav_full, copy=False))
    assert wav_diff < 1e-5, f"AudioVAE.decode_chunked max_abs_diff={wav_diff} >= 1e-5"

    # Also check decode_and_resample(..., chunk=64) parity vs chunk=0
    resamp_full = audio_vae.decode_and_resample(z_mx, chunk=0)
    resamp_chunk = audio_vae.decode_and_resample(z_mx, chunk=64, halo=24)
    assert resamp_full.shape == (441000, 2) and resamp_chunk.shape == (441000, 2)
    resamp_diff = float(np.max(np.abs(resamp_chunk - resamp_full)))
    assert resamp_diff < 1e-5, f"decode_and_resample(chunk=64) max_abs_diff={resamp_diff}"

    del audio_vae, wav_full, wav_chunk
    peak_gib = _check_peak_mem("test_audio_vae_decode_chunked")
    mx.clear_cache()
    return {
        "decode_max_abs_diff": wav_diff,
        "decode_rel_l2": round(wav_rel, 9),
        "resample_max_abs_diff": resamp_diff,
        "full_ms": round(full_ms, 2),
        "chunk_ms": round(chunk_ms, 2),
        "peak_gib": round(peak_gib, 4),
    }


def main() -> None:
    report = {
        "device": str(mx.default_device()),
        "pre_adapter_chunked": test_pre_adapter_chunked_and_text_once(),
        "post_adapter_chunked": test_post_adapter_chunked(),
        "block_token_chunked": test_block_token_chunked_boundary_and_moe(),
        "model_forward_pair": test_model_forward_pair_and_upgraded_options(),
        "i2v_conditioner": test_i2v_conditioner_and_golden_ref(),
        "audio_vae_decode_chunked": test_audio_vae_decode_chunked(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
