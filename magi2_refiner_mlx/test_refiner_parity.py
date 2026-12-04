"""Two-stage CPU PyTorch vs MLX GPU parity suite for MAGI-2 Refiner.

Usage:
    python \
        magi2_refiner_mlx/test_refiner_parity.py
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = Path(__file__).resolve().parent
UPSTREAM_REF = REPO_ROOT / "upstream_ref"
TORCH_PYTHON = Path(os.environ.get("MAGI2_TORCH_PYTHON", sys.executable))

TMP_NPZ = PKG_DIR / ".tmp_refiner_parity_ref.npz"
TMP_ST_BF16 = PKG_DIR / ".tmp_refiner_mini_bf16.safetensors"
TMP_ST_FP32 = PKG_DIR / ".tmp_refiner_mini_fp32.safetensors"
REPORT_PATH = PKG_DIR / "parity_report.json"


# =============================================================================
# Stage 1: Upstream PyTorch CPU Reference Generator
# =============================================================================


def _load_upstream_class(rel_path: str, class_name: str, extra_ns: dict[str, Any]):
    """Load a single class AST from an upstream file without triggering CUDA/triton imports."""
    src_path = UPSTREAM_REF / rel_path
    src_text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src_text, filename=str(src_path))
    class_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name]
    if not class_nodes:
        raise RuntimeError(f"Class {class_name!r} not found in {src_path}")
    mod = ast.Module(body=class_nodes, type_ignores=[])
    ns = dict(extra_ns)
    exec(compile(mod, filename=str(src_path), mode="exec"), ns)
    return ns[class_name]


def run_pytorch_stage(npz_path: Path, st_bf16_path: Path, st_fp32_path: Path) -> None:
    """Run upstream PyTorch Refiner reference ops on CPU and save reference tensors."""
    os.environ["MAGI2_NO_MAGI_COMPILER"] = "1"
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    if str(UPSTREAM_REF) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_REF))

    import math
    from typing import Any as _Any, List, Optional, Tuple, Union

    import numpy as np
    from safetensors.torch import save_file
    import torch
    import torch.nn.functional as F

    from inference.common.magi2_config import (
        Magi2RefinerDataProxyConfig,
        Magi2RefinerModelConfig,
    )
    import inference.model.magi2_refiner as R
    from inference.pipeline.refiner_data_proxy import (
        Magi2RefinerDataProxy,
        SingleData,
    )
    from inference.utils.diffusers_compat import (
        ConfigMixin,
        KarrasDiffusionSchedulers,
        SchedulerMixin,
        SchedulerOutput,
        deprecate,
        randn_tensor,
        register_to_config,
    )

    ZeroSNRDDPMDiscretization = _load_upstream_class(
        "inference/pipeline/inference_engine.py",
        "ZeroSNRDDPMDiscretization",
        {"np": np, "torch": torch},
    )
    FlowUniPCMultistepScheduler = _load_upstream_class(
        "inference/pipeline/sampler.py",
        "FlowUniPCMultistepScheduler",
        {
            "Any": _Any,
            "ConfigMixin": ConfigMixin,
            "F": F,
            "KarrasDiffusionSchedulers": KarrasDiffusionSchedulers,
            "List": List,
            "Optional": Optional,
            "SchedulerMixin": SchedulerMixin,
            "SchedulerOutput": SchedulerOutput,
            "Tuple": Tuple,
            "Union": Union,
            "deprecate": deprecate,
            "math": math,
            "np": np,
            "randn_tensor": randn_tensor,
            "register_to_config": register_to_config,
            "torch": torch,
        },
    )

    torch.manual_seed(42)
    np.random.seed(42)
    ref: dict[str, np.ndarray] = {}

    # 1. ZeroSNRDDPMDiscretization
    disc_default = ZeroSNRDDPMDiscretization()
    ref["sigmas_1000_flip"] = disc_default(1000, do_append_zero=False, flip=True).numpy()
    disc_shift5 = ZeroSNRDDPMDiscretization(shift_scale=5.0, post_shift=False)
    ref["sigmas_5_shift5"] = disc_shift5(5, do_append_zero=True, flip=False).numpy()
    disc_post5 = ZeroSNRDDPMDiscretization(shift_scale=5.0, post_shift=True)
    ref["sigmas_5_postshift"] = disc_post5(5, do_append_zero=True, flip=False).numpy()

    # 2. FlowUniPCMultistepScheduler 5-step trajectory
    unipc = FlowUniPCMultistepScheduler()
    unipc.set_timesteps(5, device="cpu", shift=5.0)
    ref["unipc_sigmas"] = unipc.sigmas.numpy()
    ref["unipc_timesteps"] = unipc.timesteps.numpy()
    unipc_x = torch.randn(1, 16, 4, 4, 4, dtype=torch.float32)
    unipc_preds = torch.randn(5, 1, 16, 4, 4, 4, dtype=torch.float32)
    ref["unipc_x0"] = unipc_x.numpy()
    ref["unipc_preds"] = unipc_preds.numpy()
    traj = []
    cur = unipc_x.clone()
    for i, t in enumerate(unipc.timesteps):
        cur = unipc.step(unipc_preds[i], t, cur, return_dict=False)[0]
        traj.append(cur.numpy())
    ref["unipc_traj"] = np.stack(traj, axis=0)

    # 3. Trilinear upsampling (align_corners=True)
    tri_in = torch.randn(1, 16, 4, 4, 6, dtype=torch.float32)
    tri_out = F.interpolate(tri_in, size=(7, 8, 12), mode="trilinear", align_corners=True)
    ref["tri_in"] = tri_in.numpy()
    ref["tri_out"] = tri_out.numpy()

    # 4. swiglu7
    sw_in = torch.randn(64, 512, dtype=torch.float32) * 3.5
    ref["swiglu7_in"] = sw_in.numpy()
    ref["swiglu7_out_fp32"] = R.swiglu7(sw_in).numpy()

    # 5. MultiModalityRMSNorm (1-expert and 3-expert)
    rms1 = R.MultiModalityRMSNorm(256, eps=1e-6, num_modality=1)
    with torch.no_grad():
        rms1.weight.copy_(torch.randn_like(rms1.weight) * 0.2)
    rms1_x = torch.randn(32, 256, dtype=torch.float32)
    ref["rms1_w"] = rms1.weight.detach().numpy()
    ref["rms1_x"] = rms1_x.numpy()
    ref["rms1_out"] = rms1(rms1_x).detach().numpy()

    rms3 = R.MultiModalityRMSNorm(256, eps=1e-6, num_modality=3)
    with torch.no_grad():
        rms3.weight.copy_(torch.randn_like(rms3.weight) * 0.2)
    rms3_x = torch.randn(48, 256, dtype=torch.float32)
    mod_map_rms = torch.cat([
        torch.zeros(20, dtype=torch.int64),
        torch.ones(12, dtype=torch.int64),
        torch.full((16,), 2, dtype=torch.int64),
    ])
    disp3 = R.ModalityDispatcher(mod_map_rms, 3)
    ref["rms3_w"] = rms3.weight.detach().numpy()
    ref["rms3_x"] = rms3_x.numpy()
    ref["rms3_mod"] = mod_map_rms.numpy()
    ref["rms3_out"] = rms3(rms3_x, disp3).detach().numpy()

    # 6. ElementWiseFourierEmbed + apply_rotary_emb (head_dim=64 and head_dim=128)
    t_lat, h_lat, w_lat = 5, 5, 6
    n_a, n_t = 6, 8
    v_lat = torch.randn(1, 16, t_lat, h_lat, w_lat, dtype=torch.float32)
    a_lat = torch.randn(1, n_a, 16, dtype=torch.float32)
    txt_lat = torch.randn(1, n_t, 128, dtype=torch.float32)

    sd_obj = SingleData(
        video_x_t=v_lat[0].permute(1, 2, 3, 0).reshape(-1, 16),
        audio_x_t=a_lat[0],
        audio_feat_len=n_a,
        ref_audio_feat=torch.zeros(0, 16),
        ref_audio_feat_len=0,
        ref_video_feat=torch.zeros(0, 16),
        ref_video_feat_len=0,
        txt_feat=txt_lat[0],
        txt_feat_len=n_t,
        t=t_lat,
        h=h_lat,
        w=w_lat,
        patch_size=1,
        t_patch_size=1,
        spatial_rope_interpolation="extra",
        text_offset=0,
    )
    coords_raw = sd_obj.coords_mapping
    ref["coords_raw"] = coords_raw.numpy()

    fourier64 = R.ElementWiseFourierEmbed(64, in_pixels=False, learnable=False)
    rope64 = fourier64(coords_raw)
    ref["rope64"] = rope64.numpy()
    fourier128 = R.ElementWiseFourierEmbed(128, in_pixels=False, learnable=False)
    ref["rope128"] = fourier128(coords_raw).numpy()

    q_rope_in = torch.randn(1, coords_raw.shape[0], 4, 64, dtype=torch.float32)
    sin64, cos64 = rope64.tensor_split(2, -1)
    q_rope_out = R.apply_rotary_emb(q_rope_in, cos64, sin64)
    ref["q_rope_in"] = q_rope_in.squeeze(0).numpy()
    ref["q_rope_out"] = q_rope_out.squeeze(0).numpy()

    # 7. WindowLocalAttnHandler range parity & Exact PyTorch range-masked GQA Attention
    dp_cfg_grid = Magi2RefinerDataProxyConfig(
        t_patch_size=1,
        patch_size=1,
        frame_receptive_field=11,
        spatial_rope_interpolation="extra",
        text_offset=0,
        attn_config={
            "mode": "window",
            "block_t_size": 2,
            "block_size": 2,
            "window": {
                "level": "block",
                "block_mode": "grid",
                "block_t_radius": 1,
                "block_h_radius": 1,
                "block_w_radius": 1,
                "win_size": 8,
            },
        },
    )
    dp_grid = Magi2RefinerDataProxy(dp_cfg_grid)
    total_tok = sd_obj.total_token_num
    handler_grid = dp_grid._build_window_local_attn_handler(sd_obj, total_tok, torch.device("cpu"))
    tok_order, tok_restore, _, _ = dp_grid._build_block_order(
        patch_nums=(t_lat, h_lat, w_lat),
        block_sizes=(2, 2, 2),
        valid_token_num=total_tok,
        device=torch.device("cpu"),
    )
    ref["grid_q_ranges"] = handler_grid.q_ranges.numpy()
    ref["grid_k_ranges"] = handler_grid.k_ranges.numpy()
    ref["grid_token_order"] = tok_order.numpy()
    ref["grid_token_restore"] = tok_restore.numpy()

    dp_cfg_scan = Magi2RefinerDataProxyConfig(
        t_patch_size=1,
        patch_size=1,
        attn_config={
            "mode": "window",
            "block_t_size": 2,
            "block_size": 2,
            "window": {"level": "block", "block_mode": "scan", "win_size": 5},
        },
    )
    handler_scan = Magi2RefinerDataProxy(dp_cfg_scan)._build_window_local_attn_handler(
        sd_obj, total_tok, torch.device("cpu")
    )
    ref["scan_q_ranges"] = handler_scan.q_ranges.numpy()
    ref["scan_k_ranges"] = handler_scan.k_ranges.numpy()

    dp_cfg_frame = Magi2RefinerDataProxyConfig(
        t_patch_size=1,
        patch_size=1,
        frame_receptive_field=1,
        attn_config={"mode": "window", "window": {"level": "frame", "frame_receptive_field": 1}},
    )
    handler_frame = Magi2RefinerDataProxy(dp_cfg_frame)._build_window_local_attn_handler(
        sd_obj, total_tok, torch.device("cpu")
    )
    ref["frame_q_ranges"] = handler_frame.q_ranges.numpy()
    ref["frame_k_ranges"] = handler_frame.k_ranges.numpy()

    def build_dense_mask(q_ranges: torch.Tensor, k_ranges: torch.Tensor, seqlen: int) -> torch.Tensor:
        mask = torch.zeros((seqlen, seqlen), dtype=torch.bool)
        for (qs, qe), (ks, ke) in zip(q_ranges.tolist(), k_ranges.tolist()):
            mask[qs:qe, ks:ke] = True
        return mask

    def exact_range_gqa_sdpa(
        q: torch.Tensor,  # [S, Hq, D]
        k: torch.Tensor,  # [S, Hkv, D]
        v: torch.Tensor,  # [S, Hkv, D]
        q_ranges: torch.Tensor,
        k_ranges: torch.Tensor,
    ) -> torch.Tensor:
        seqlen, hq, _ = q.shape
        hkv = k.shape[1]
        ratio = hq // hkv
        k_exp = k.repeat_interleave(ratio, dim=1)
        v_exp = v.repeat_interleave(ratio, dim=1)
        mask = build_dense_mask(q_ranges, k_ranges, seqlen)
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k_exp.transpose(0, 1).unsqueeze(0),
            v_exp.transpose(0, 1).unsqueeze(0),
            attn_mask=mask.unsqueeze(0).unsqueeze(0),
        )
        return out.squeeze(0).transpose(0, 1).contiguous()

    attn_q = torch.randn(total_tok, 4, 64, dtype=torch.float32)
    attn_k = torch.randn(total_tok, 2, 64, dtype=torch.float32)
    attn_v = torch.randn(total_tok, 2, 64, dtype=torch.float32)
    ref["attn_q"] = attn_q.numpy()
    ref["attn_k"] = attn_k.numpy()
    ref["attn_v"] = attn_v.numpy()
    ref["attn_out_fp32"] = exact_range_gqa_sdpa(
        attn_q, attn_k, attn_v, handler_grid.q_ranges, handler_grid.k_ranges
    ).numpy()
    ref["attn_out_bf16"] = exact_range_gqa_sdpa(
        attn_q.bfloat16(),
        attn_k.bfloat16(),
        attn_v.bfloat16(),
        handler_grid.q_ranges,
        handler_grid.k_ranges,
    ).float().numpy()

    # 8. Miniature 2-layer Transformer end-to-end parity
    mcfg = Magi2RefinerModelConfig(
        num_layers=2,
        hidden_size=256,
        head_dim=64,
        num_query_groups=2,
        num_heads_q=4,
        num_heads_kv=2,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=128,
        params_dtype=torch.bfloat16,
        mm_layers=[0, 1],
        local_attn_layers=[0, 1],
        enable_attn_gating=True,
        activation_type="swiglu7",
    )
    model = R.Transformer(mcfg)
    with torch.no_grad():
        for name, param in model.named_parameters():
            param.copy_(torch.randn_like(param) * (0.1 if "norm" in name else 0.04))
    model.eval()
    save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()}, str(st_bf16_path))

    # 8a. BFloat16 shipping path
    def cpu_flex_flash_attn_bf16(
        q, k, v, q_ranges, k_ranges, attn_type_map, max_seqlen_q, auto_range_merge, sparse_load, cp_split_sizes
    ):
        return exact_range_gqa_sdpa(
            q.to(torch.bfloat16).squeeze(0),
            k.to(torch.bfloat16).squeeze(0),
            v.to(torch.bfloat16).squeeze(0),
            q_ranges,
            k_ranges,
        )

    R.flex_flash_attn_with_cp = cpu_flex_flash_attn_bf16

    x_seq = sd_obj.token_sequence[tok_order]
    coords_ord = coords_raw[tok_order]
    mod_ord = sd_obj.modality_mapping[tok_order]
    varlen = R.VarlenHandler(
        cu_seqlens_q=torch.tensor([0, total_tok], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, total_tok], dtype=torch.int32),
        max_seqlen_q=total_tok,
        max_seqlen_k=total_tok,
    )
    with torch.no_grad():
        out_seq = model(x_seq, coords_ord, mod_ord, varlen, handler_grid)
    v_out, a_out = sd_obj.depack_token_sequence(out_seq[tok_restore])

    ref["caseA_video_in"] = v_lat.numpy()
    ref["caseA_audio_in"] = a_lat.numpy()
    ref["caseA_txt_in"] = txt_lat.numpy()
    ref["caseA_video_out_bf16"] = v_out.unsqueeze(0).numpy()
    ref["caseA_audio_out_bf16"] = a_out.unsqueeze(0).numpy()

    # Case B: shipping video + text only (audio_feat_len = 0)
    sd_b = SingleData(
        video_x_t=v_lat[0].permute(1, 2, 3, 0).reshape(-1, 16),
        audio_x_t=torch.zeros(0, 16),
        audio_feat_len=0,
        ref_audio_feat=torch.zeros(0, 16),
        ref_audio_feat_len=0,
        ref_video_feat=torch.zeros(0, 16),
        ref_video_feat_len=0,
        txt_feat=txt_lat[0],
        txt_feat_len=n_t,
        t=t_lat,
        h=h_lat,
        w=w_lat,
        patch_size=1,
        t_patch_size=1,
        spatial_rope_interpolation="extra",
        text_offset=0,
    )
    tot_b = sd_b.total_token_num
    handler_b = dp_grid._build_window_local_attn_handler(sd_b, tot_b, torch.device("cpu"))
    ord_b, rest_b, _, _ = dp_grid._build_block_order(
        patch_nums=(t_lat, h_lat, w_lat),
        block_sizes=(2, 2, 2),
        valid_token_num=tot_b,
        device=torch.device("cpu"),
    )
    varlen_b = R.VarlenHandler(
        cu_seqlens_q=torch.tensor([0, tot_b], dtype=torch.int32),
        cu_seqlens_k=torch.tensor([0, tot_b], dtype=torch.int32),
        max_seqlen_q=tot_b,
        max_seqlen_k=tot_b,
    )
    with torch.no_grad():
        out_b = model(sd_b.token_sequence[ord_b], sd_b.coords_mapping[ord_b], sd_b.modality_mapping[ord_b], varlen_b, handler_b)
    v_out_b, _ = sd_b.depack_token_sequence(out_b[rest_b])
    ref["caseB_video_out_bf16"] = v_out_b.unsqueeze(0).numpy()

    # 8b. Exact FP32 reference using the exact same weights cast to float32
    mcfg_f32 = Magi2RefinerModelConfig(
        num_layers=2,
        hidden_size=256,
        head_dim=64,
        num_query_groups=2,
        num_heads_q=4,
        num_heads_kv=2,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=128,
        params_dtype=torch.float32,
        mm_layers=[0, 1],
        local_attn_layers=[0, 1],
        enable_attn_gating=True,
        activation_type="swiglu7",
    )
    model_f32 = R.Transformer(mcfg_f32)
    f32_sd = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
    model_f32.load_state_dict(f32_sd, strict=True)
    model_f32.eval()
    save_file(f32_sd, str(st_fp32_path))

    R._bf16_compute_linear = (
        lambda inp, w, b, out_dt, compute_dtype=None: torch.matmul(inp.float(), w.float().t()).to(
            out_dt if out_dt is not None else torch.float32
        )
    )
    R.flex_flash_attn_with_cp = (
        lambda q, k, v, qr, kr, *a: exact_range_gqa_sdpa(
            q.float().squeeze(0), k.float().squeeze(0), v.float().squeeze(0), qr, kr
        )
    )
    orig_to = torch.Tensor.to

    def _fp32_to(self, *args, **kwargs):
        if args and args[0] is torch.bfloat16:
            args = (torch.float32,) + args[1:]
        if kwargs.get("dtype") is torch.bfloat16:
            kwargs["dtype"] = torch.float32
        return orig_to(self, *args, **kwargs)

    torch.Tensor.to = _fp32_to
    try:
        with torch.no_grad():
            out_f32 = model_f32(x_seq, coords_ord, mod_ord, varlen, handler_grid)
        v_f32, a_f32 = sd_obj.depack_token_sequence(out_f32[tok_restore])
        ref["caseA_video_out_fp32"] = v_f32.unsqueeze(0).numpy()
        ref["caseA_audio_out_fp32"] = a_f32.unsqueeze(0).numpy()
    finally:
        torch.Tensor.to = orig_to

    np.savez(npz_path, **ref)
    print(f"[pytorch-stage] Saved {len(ref)} reference arrays to {npz_path.name}")


# =============================================================================
# Stage 2: MLX Verification & Benchmark Suite
# =============================================================================


def _metrics(actual: Any, expected: Any) -> dict[str, float]:
    import numpy as np

    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    diff = a - e
    max_abs = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
    denom = float(np.linalg.norm(e))
    rel_l2 = float(np.linalg.norm(diff) / denom) if denom > 0 else max_abs
    cos_sim = (
        float(np.sum(a * e) / (np.linalg.norm(a) * denom))
        if (np.linalg.norm(a) > 0 and denom > 0)
        else 1.0
    )
    return {"max_abs": max_abs, "rel_l2": rel_l2, "cos_sim": cos_sim}


def _load_single_safetensors_file(model: Any, st_path: Path) -> dict[str, Any]:
    """Use the streaming shard loader on a temporary subdirectory or single-file helper."""
    import gc
    import mlx.core as mx
    from magi2_refiner_mlx.model import _flatten_params

    expected = _flatten_params(model.parameters())
    raw = mx.load(str(st_path))
    pairs = []
    loaded_keys = set()
    for k, v in raw.items():
        if k in expected:
            arr = v if v.dtype == expected[k].dtype else v.astype(expected[k].dtype)
            pairs.append((k, arr))
            loaded_keys.add(k)
    model.load_weights(pairs, strict=False)
    mx.eval([p[1] for p in pairs])
    del raw, pairs
    gc.collect()
    missing = sorted(set(expected.keys()) - loaded_keys)
    return {"tensors_loaded": len(loaded_keys), "missing_keys": missing}


def run_mlx_stage(npz_path: Path, st_bf16_path: Path, st_fp32_path: Path) -> dict[str, Any]:
    """Verify MLX implementations against PyTorch references and run smoke tests."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    import tempfile
    import shutil
    import mlx.core as mx
    import numpy as np

    from magi2_refiner_mlx import (
        ElementWiseFourierEmbed,
        FlowUniPCMultistepScheduler,
        Magi2RefinerConfig,
        Magi2RefinerModel,
        MultiModalityRMSNorm,
        WindowLocalAttnHandler,
        ZeroSNRDDPMDiscretization,
        apply_rotary_emb,
        build_window_local_attn_handler,
        calc_local_qk_range,
        estimate_m5_max_memory,
        estimate_param_counts,
        pack_refiner_inputs,
        refine_latents,
        swiglu7,
        trilinear_upsample_latents,
        unpack_refiner_outputs,
        window_local_gqa_attention,
    )

    ref = np.load(npz_path)
    results: dict[str, Any] = {"checks": {}, "device_info": mx.device_info()}

    # 1. ZeroSNRDDPMDiscretization
    s_1000 = np.asarray(ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True))
    s_5_s5 = np.asarray(ZeroSNRDDPMDiscretization(shift_scale=5.0, post_shift=False)(5, do_append_zero=True, flip=False))
    s_5_p5 = np.asarray(ZeroSNRDDPMDiscretization(shift_scale=5.0, post_shift=True)(5, do_append_zero=True, flip=False))
    m_s1000 = _metrics(s_1000, ref["sigmas_1000_flip"])
    m_s5 = _metrics(s_5_s5, ref["sigmas_5_shift5"])
    m_sp5 = _metrics(s_5_p5, ref["sigmas_5_postshift"])
    assert m_s1000["max_abs"] < 1e-6, f"sigmas_1000_flip failed: {m_s1000}"
    assert m_s5["max_abs"] < 1e-6, f"sigmas_5_shift5 failed: {m_s5}"
    assert m_sp5["max_abs"] < 1e-6, f"sigmas_5_postshift failed: {m_sp5}"
    results["checks"]["zero_snr_ddpm"] = {
        "sigmas_1000_flip": m_s1000,
        "sigmas_5_shift5": m_s5,
        "sigmas_5_postshift": m_sp5,
        "pass": True,
    }

    # 2. FlowUniPCMultistepScheduler
    sched = FlowUniPCMultistepScheduler()
    sched.set_timesteps(5, shift=5.0)
    assert np.max(np.abs(sched.sigmas - ref["unipc_sigmas"])) < 1e-6
    assert np.array_equal(sched.timesteps, ref["unipc_timesteps"])
    cur = mx.array(ref["unipc_x0"])
    preds = mx.array(ref["unipc_preds"])
    mlx_traj = []
    for i, t in enumerate(sched.timesteps.tolist()):
        cur = sched.step(preds[i], t, cur)
        mx.eval(cur)
        mlx_traj.append(np.asarray(cur))
    m_unipc = _metrics(np.stack(mlx_traj, axis=0), ref["unipc_traj"])
    assert m_unipc["max_abs"] < 1e-5, f"FlowUniPC failed: {m_unipc}"
    results["checks"]["flow_unipc_5step"] = {**m_unipc, "pass": True}

    # 3. Trilinear upsampling
    tri_out = trilinear_upsample_latents(mx.array(ref["tri_in"]), 7, 8, 12)
    mx.eval(tri_out)
    m_tri = _metrics(np.asarray(tri_out), ref["tri_out"])
    assert m_tri["max_abs"] < 1e-5, f"Trilinear failed: {m_tri}"
    results["checks"]["trilinear_upsample"] = {**m_tri, "pass": True}

    # 4. swiglu7
    sw_out = swiglu7(mx.array(ref["swiglu7_in"]))
    mx.eval(sw_out)
    m_sw = _metrics(np.asarray(sw_out), ref["swiglu7_out_fp32"])
    assert m_sw["rel_l2"] < 1e-5, f"swiglu7 failed: {m_sw}"
    results["checks"]["swiglu7_fp32"] = {**m_sw, "pass": True}

    # 5. MultiModalityRMSNorm
    rms1 = MultiModalityRMSNorm(256, eps=1e-6, num_modality=1)
    rms1.weight = mx.array(ref["rms1_w"])
    rms1_out = rms1(mx.array(ref["rms1_x"]))
    mx.eval(rms1_out)
    m_rms1 = _metrics(np.asarray(rms1_out), ref["rms1_out"])
    assert m_rms1["rel_l2"] < 1e-5, f"RMSNorm 1-expert failed: {m_rms1}"

    rms3 = MultiModalityRMSNorm(256, eps=1e-6, num_modality=3)
    rms3.weight = mx.array(ref["rms3_w"])
    mod3 = ref["rms3_mod"]
    c3 = np.bincount(mod3, minlength=3)
    slices3 = ((0, int(c3[0])), (int(c3[0]), int(c3[0] + c3[1])), (int(c3[0] + c3[1]), int(c3.sum())))
    rms3_out = rms3(mx.array(ref["rms3_x"]), modality_slices=slices3)
    mx.eval(rms3_out)
    m_rms3 = _metrics(np.asarray(rms3_out), ref["rms3_out"])
    assert m_rms3["rel_l2"] < 1e-5, f"RMSNorm 3-expert failed: {m_rms3}"
    results["checks"]["multi_modality_rms_norm"] = {
        "single_expert": m_rms1,
        "three_expert": m_rms3,
        "pass": True,
    }

    # 6. ElementWiseFourierEmbed + 3D RoPE
    f64 = ElementWiseFourierEmbed(64)
    rope64 = f64(mx.array(ref["coords_raw"]))
    f128 = ElementWiseFourierEmbed(128)
    rope128 = f128(mx.array(ref["coords_raw"]))
    half = rope64.shape[-1] // 2
    q_rot = apply_rotary_emb(mx.array(ref["q_rope_in"]), rope64[..., half:], rope64[..., :half])
    mx.eval(rope64, rope128, q_rot)
    m_r64 = _metrics(np.asarray(rope64), ref["rope64"])
    m_r128 = _metrics(np.asarray(rope128), ref["rope128"])
    m_qrot = _metrics(np.asarray(q_rot), ref["q_rope_out"])
    assert m_r64["rel_l2"] < 1e-5 and m_r128["rel_l2"] < 1e-5 and m_qrot["rel_l2"] < 1e-5
    results["checks"]["elementwise_fourier_rope"] = {
        "rope_dim64": m_r64,
        "rope_dim128": m_r128,
        "apply_rotary_emb": m_qrot,
        "pass": True,
    }

    # 7. WindowLocalAttnHandler range parity & 3D Window GQA Attention
    cfg_mini = Magi2RefinerConfig.miniature(
        num_layers=2,
        hidden_size=256,
        head_dim=64,
        num_query_groups=2,
        video_in_channels=16,
        audio_in_channels=16,
        text_in_channels=128,
        mm_layers=(0, 1),
        block_t_size=2,
        block_size=2,
        radius=(1, 1, 1),
    )
    packed_check = pack_refiner_inputs(
        mx.array(ref["caseA_video_in"]),
        mx.array(ref["caseA_txt_in"]),
        cfg_mini,
        audio_latent=mx.array(ref["caseA_audio_in"]),
    )
    assert packed_check.local_attn_handler is not None
    assert np.array_equal(packed_check.local_attn_handler.q_ranges, ref["grid_q_ranges"])
    assert np.array_equal(packed_check.local_attn_handler.k_ranges, ref["grid_k_ranges"])
    assert np.array_equal(packed_check.token_restore_order, ref["grid_token_restore"])

    cfg_scan = Magi2RefinerConfig(
        window_level="block", window_block_mode="scan", block_t_size=2, block_size=2, win_size=5
    )
    h_scan = build_window_local_attn_handler((5, 5, 6), 5 * 5 * 6 + 14, cfg_scan)
    assert np.array_equal(h_scan.q_ranges, ref["scan_q_ranges"])
    assert np.array_equal(h_scan.k_ranges, ref["scan_k_ranges"])

    cfg_frame = Magi2RefinerConfig(window_level="frame", frame_receptive_field=1)
    h_frame = build_window_local_attn_handler((5, 5, 6), 5 * 5 * 6 + 14, cfg_frame)
    assert np.array_equal(h_frame.q_ranges, ref["frame_q_ranges"])
    assert np.array_equal(h_frame.k_ranges, ref["frame_k_ranges"])

    # Also verify calc_local_qk_range matches frame-level handler semantics
    cq, ck = calc_local_qk_range(150, 14, 5, 1)
    assert cq.shape == (7, 2) and ck.shape == (7, 2)
    assert tuple(cq[-1].tolist()) == (150, 164) and tuple(ck[-1].tolist()) == (0, 164)

    handler_ref = WindowLocalAttnHandler(
        q_ranges=ref["grid_q_ranges"],
        k_ranges=ref["grid_k_ranges"],
        max_seqlen_q=int((ref["grid_q_ranges"][:, 1] - ref["grid_q_ranges"][:, 0]).max()),
        max_seqlen_k=ref["attn_q"].shape[0],
        attn_type_map=np.zeros((ref["grid_q_ranges"].shape[0],), dtype=np.int32),
    )
    attn_fp32 = window_local_gqa_attention(
        mx.array(ref["attn_q"]), mx.array(ref["attn_k"]), mx.array(ref["attn_v"]),
        handler_ref, chunk_blocks=8,
    )
    attn_bf16 = window_local_gqa_attention(
        mx.array(ref["attn_q"]).astype(mx.bfloat16),
        mx.array(ref["attn_k"]).astype(mx.bfloat16),
        mx.array(ref["attn_v"]).astype(mx.bfloat16),
        handler_ref, chunk_blocks=8,
    )
    mx.eval(attn_fp32, attn_bf16)
    m_attn_fp32 = _metrics(np.asarray(attn_fp32), ref["attn_out_fp32"])
    m_attn_bf16 = _metrics(np.asarray(attn_bf16.astype(mx.float32)), ref["attn_out_bf16"])
    assert m_attn_fp32["rel_l2"] < 1e-3, f"Window GQA fp32 failed: {m_attn_fp32}"
    assert m_attn_bf16["rel_l2"] < 5e-3, f"Window GQA bf16 failed: {m_attn_bf16}"
    results["checks"]["window_local_gqa_attn"] = {
        "range_builders_exact": True,
        "fp32": m_attn_fp32,
        "bf16": m_attn_bf16,
        "pass": True,
    }

    # 8. Miniature 2-layer Magi2RefinerModel safetensors streaming load + forward parity
    # Test streaming dir loader via an isolated temp folder inside PKG_DIR
    shard_dir = PKG_DIR / ".tmp_st_dir"
    shard_dir.mkdir(exist_ok=True)
    try:
        shutil.copy2(st_bf16_path, shard_dir / "model-00001-of-00001.safetensors")
        model_bf16 = Magi2RefinerModel(cfg_mini, compute_dtype=mx.bfloat16)
        load_info = model_bf16.load_from_safetensors_dir(shard_dir, strict=True)
    finally:
        shutil.rmtree(shard_dir, ignore_errors=True)
    assert load_info["missing_keys"] == [] and load_info["unexpected_keys"] == []

    # 8a. BFloat16 on M5 Max GPU
    out_a = model_bf16(
        packed_check.x,
        packed_check.coords_mapping,
        packed_check.modality_mapping,
        local_attn_handler=packed_check.local_attn_handler,
        chunk_blocks=8,
    )
    v_a, a_a = unpack_refiner_outputs(out_a, packed_check)
    mx.eval(v_a, a_a)
    m_caseA_v_bf16 = _metrics(np.asarray(v_a.astype(mx.float32)), ref["caseA_video_out_bf16"])
    m_caseA_a_bf16 = _metrics(np.asarray(a_a.astype(mx.float32)), ref["caseA_audio_out_bf16"])
    assert m_caseA_v_bf16["rel_l2"] < 1e-2 and m_caseA_v_bf16["cos_sim"] > 0.9999
    assert m_caseA_a_bf16["rel_l2"] < 1e-2 and m_caseA_a_bf16["cos_sim"] > 0.9999

    packed_b = pack_refiner_inputs(
        mx.array(ref["caseA_video_in"]),
        mx.array(ref["caseA_txt_in"]),
        cfg_mini,
    )
    out_b = model_bf16(
        packed_b.x,
        packed_b.coords_mapping,
        packed_b.modality_mapping,
        local_attn_handler=packed_b.local_attn_handler,
        chunk_blocks=8,
    )
    v_b, _ = unpack_refiner_outputs(out_b, packed_b)
    mx.eval(v_b)
    m_caseB_v_bf16 = _metrics(np.asarray(v_b.astype(mx.float32)), ref["caseB_video_out_bf16"])
    assert m_caseB_v_bf16["rel_l2"] < 1e-2 and m_caseB_v_bf16["cos_sim"] > 0.9999

    # 8b. Float32 algebraic parity (on MLX GPU AND MLX CPU)
    model_fp32 = Magi2RefinerModel(cfg_mini, compute_dtype=mx.float32)
    load_fp32_info = _load_single_safetensors_file(model_fp32, st_fp32_path)
    assert load_fp32_info["missing_keys"] == []

    out_a_gpu_fp32 = model_fp32(
        packed_check.x,
        packed_check.coords_mapping,
        packed_check.modality_mapping,
        local_attn_handler=packed_check.local_attn_handler,
        chunk_blocks=8,
    )
    v_gpu_f32, a_gpu_f32 = unpack_refiner_outputs(out_a_gpu_fp32, packed_check)
    mx.eval(v_gpu_f32, a_gpu_f32)
    m_caseA_v_gpu_f32 = _metrics(np.asarray(v_gpu_f32), ref["caseA_video_out_fp32"])
    m_caseA_a_gpu_f32 = _metrics(np.asarray(a_gpu_f32), ref["caseA_audio_out_fp32"])
    assert m_caseA_v_gpu_f32["rel_l2"] < 2e-3 and m_caseA_v_gpu_f32["cos_sim"] > 0.99999
    assert m_caseA_a_gpu_f32["rel_l2"] < 2e-3 and m_caseA_a_gpu_f32["cos_sim"] > 0.99999

    # Exact CPU stream check (verifies zero algebraic mismatch without Metal 4 NAX fp32 truncation)
    with mx.stream(mx.cpu):
        out_a_cpu_fp32 = model_fp32(
            packed_check.x,
            packed_check.coords_mapping,
            packed_check.modality_mapping,
            local_attn_handler=packed_check.local_attn_handler,
            chunk_blocks=8,
        )
        v_cpu_f32, a_cpu_f32 = unpack_refiner_outputs(out_a_cpu_fp32, packed_check)
        mx.eval(v_cpu_f32, a_cpu_f32)
    m_caseA_v_cpu_f32 = _metrics(np.asarray(v_cpu_f32), ref["caseA_video_out_fp32"])
    m_caseA_a_cpu_f32 = _metrics(np.asarray(a_cpu_f32), ref["caseA_audio_out_fp32"])
    assert m_caseA_v_cpu_f32["rel_l2"] < 1e-5
    assert m_caseA_a_cpu_f32["rel_l2"] < 1e-5

    results["checks"]["miniature_2layer_model"] = {
        "safetensors_load": load_info,
        "fp32_cpu_video": m_caseA_v_cpu_f32,
        "fp32_cpu_audio": m_caseA_a_cpu_f32,
        "fp32_gpu_video": m_caseA_v_gpu_f32,
        "fp32_gpu_audio": m_caseA_a_gpu_f32,
        "bf16_gpu_caseA_video": m_caseA_v_bf16,
        "bf16_gpu_caseA_audio": m_caseA_a_bf16,
        "bf16_gpu_caseB_video_no_audio": m_caseB_v_bf16,
        "pass": True,
    }

    # 9. 5-step synthetic denoising smoke test (< 2 GiB)
    t0 = time.perf_counter()
    preview_lat = mx.random.normal((1, 16, 3, 3, 4), dtype=mx.float32)
    ctx_cond = mx.random.normal((1, 8, 128), dtype=mx.float32)
    ctx_null = mx.zeros((1, 4, 128), dtype=mx.float32)
    refined_v, refined_a = refine_latents(
        model_bf16,
        cfg_mini,
        preview_lat,
        ctx_cond,
        ctx_null,
        refiner_width=4 * cfg_mini.vae_stride[2],
        refiner_height=5 * cfg_mini.vae_stride[1],
        steps=5,
        shift=5.0,
        noise_value=220,
        chunk_blocks=8,
    )
    mx.eval(refined_v, refined_a)
    smoke_sec = time.perf_counter() - t0
    assert refined_v.shape == (1, 16, 5, 5, 4)
    assert np.all(np.isfinite(np.asarray(refined_v)))
    peak_gpu_gib = mx.get_peak_memory() / float(1 << 30)
    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / float(1 << 30)
    assert peak_gpu_gib < 2.0, f"Peak MLX GPU memory {peak_gpu_gib:.3f} GiB >= 2.0 GiB"
    results["checks"]["refine_5step_smoke"] = {
        "output_shape": list(refined_v.shape),
        "elapsed_sec": smoke_sec,
        "peak_mlx_gpu_gib": peak_gpu_gib,
        "peak_process_rss_gib": peak_rss_gib,
        "pass": True,
    }

    # 10. Full 30-layer 1080p param count & M5 Max 128 GB footprint
    json_path = UPSTREAM_REF / "configs" / "magi2_refiner.json"
    full_cfg = Magi2RefinerConfig.from_json(json_path)
    full_mem = estimate_m5_max_memory(full_cfg)
    results["full_model_1080p_estimate"] = full_mem
    results["all_passed"] = True
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="MAGI-2 Refiner PyTorch vs MLX parity suite")
    parser.add_argument("--pytorch-stage", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.pytorch_stage:
        run_pytorch_stage(TMP_NPZ, TMP_ST_BF16, TMP_ST_FP32)
        return

    try:
        cmd = [str(TORCH_PYTHON), str(Path(__file__).resolve()), "--pytorch-stage"]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"PyTorch stage failed (exit {proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        print(proc.stdout.strip())

        report = run_mlx_stage(TMP_NPZ, TMP_ST_BF16, TMP_ST_FP32)
        with REPORT_PATH.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        print("\n=== MAGI-2 Refiner MLX Parity Summary ===")
        for name, info in report["checks"].items():
            print(f"  [PASS] {name}: {json.dumps(info)}")
        est = report["full_model_1080p_estimate"]
        p = est["params"]
        print(
            f"\n=== Full 30-Layer Refiner (1080p {est['resolution']}, "
            f"latent={est['latent_shape_thw']}, video_tokens={est['num_video_tokens']:,}) ==="
        )
        print(
            f"  Total params: {p['total_params']:,} ({p['total_params_billions']:.4f} B) | "
            f"mm_layers={p['mm_layers_count']} ({p['mm_layers_params']:,}) | "
            f"single_layers={p['single_layers_count']} ({p['single_layers_params']:,})"
        )
        print(
            f"  Peak activations (chunked window SDPA): {est['activations']['peak_activation_gib']:.2f} GiB "
            f"(naive dense O(S^2) scores would be {est['naive_dense_attn_scores_tb']:.2f} TB; "
            f"window KV ratio={est['dense_attention_vs_window_kv_ratio']:.1f}x smaller)"
        )
        for qmode, mem in est["m5_max_128gb"].items():
            print(
                f"  M5 Max 128 GB [{qmode}]: weights={mem['weights_gb']:.2f} GB ({mem['weights_gib']:.2f} GiB) | "
                f"total={mem['total_gib']:.2f} GiB | headroom={mem['headroom_gib']:.2f} GiB"
            )
        print(f"\nSaved parity report to {REPORT_PATH}")
    finally:
        for tmp in (TMP_NPZ, TMP_ST_BF16, TMP_ST_FP32):
            if tmp.exists():
                tmp.unlink()


if __name__ == "__main__":
    main()
