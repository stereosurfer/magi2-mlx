"""Self-contained unit tests for MAGI-2 482B pure-MLX v0.5.0 features."""
from __future__ import annotations

import ast
import json
import math
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from magi2_482b.layer import mhc_post_mlx, mhc_pre_mlx
from magi2_482b.mhc_metal import (
    default_mhc_t_chunk,
    mhc_mix4_metal,
    mhc_post_metal,
    mhc_pre_metal,
    sinkhorn20_compiled,
)
from magi2_482b.model import (
    UniPC2RF,
    _aligned_q_ranges,
    _pin_self_scores,
    denoise_482b_batch,
    gqa_block_sparse_sdpa,
)
from magi2_482b.wan22_decoder import Wan22DecoderConfig, unpatchify_ndhwc


def _rel_l2(a: mx.array, b: mx.array) -> float:
    af = np.asarray(a.astype(mx.float32))
    bf = np.asarray(b.astype(mx.float32))
    return float(np.linalg.norm(af - bf) / max(float(np.linalg.norm(bf)), 1e-12))


def test_compile_and_zero_torch_no_local_paths() -> None:
    targets = sorted((ROOT / "magi2_482b").glob("*.py")) + [ROOT / "run_magi2_482b.py"]
    assert len(targets) >= 7
    for p in targets:
        py_compile.compile(str(p), doraise=True)
        src = p.read_text(encoding="utf-8")
        bad_pfx = "/" + "Users/"
        assert bad_pfx not in src, f"Hardcoded local path in {p}"
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), f"torch import in {p}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "torch" and not node.module.startswith("torch."), f"torch import in {p}"
    print(f"[PASS] py_compile + zero torch imports + zero local home paths ({len(targets)} files)")


def test_mhc_metal_parity_gpu_and_cpu() -> None:
    assert default_mhc_t_chunk("bf16") == 2048
    assert default_mhc_t_chunk("fp32") == 4096
    rng = np.random.default_rng(123)
    T, N, C = 16, 4, 64
    s = mx.array(rng.standard_normal((T, N, C)).astype(np.float32)).astype(mx.bfloat16)
    out = mx.array(rng.standard_normal((T, C)).astype(np.float32)).astype(mx.bfloat16)
    pw = mx.array(rng.standard_normal((24, N * C)).astype(np.float32) * 0.1)
    pb = mx.array(rng.standard_normal((24,)).astype(np.float32) * 0.05)

    hp_ref, hr_ref, mix_ref = mhc_pre_mlx(s, pw, pb, [T, 0, 0], num_modality=1, n=N)
    post_ref = mhc_post_mlx(s, out, hp_ref, hr_ref)
    pre_w = mx.sigmoid(mx.array(rng.standard_normal((T, N)).astype(np.float32))).astype(mx.bfloat16)
    mix4_ref = mx.sum(pre_w.astype(mx.float32)[:, :, None] * s.astype(mx.float32), axis=1).astype(mx.bfloat16)
    mx.eval(hp_ref, hr_ref, mix_ref, post_ref, mix4_ref)

    # Default device (GPU when available on macOS)
    hp_g, hr_g, mix_g = mhc_pre_metal(s, pw, pb, [T, 0, 0], num_modality=1, n=N, proj_dtype="fp32")
    hp_gb, hr_gb, mix_gb = mhc_pre_metal(s, pw, pb, [T, 0, 0], num_modality=1, n=N, proj_dtype="bf16")
    post_g = mhc_post_metal(s, out, hp_ref, hr_ref)
    mix4_g = mhc_mix4_metal(s, pre_w)
    # Multi-modality dense-layer fallback check
    pw_m3 = mx.array(rng.standard_normal((3 * 24, N * C)).astype(np.float32) * 0.1)
    hp_m3, hr_m3, mix_m3 = mhc_pre_metal(s, pw_m3, pb, [8, 4, 4], num_modality=3, n=N)
    sk_g = sinkhorn20_compiled(mx.array(rng.standard_normal((T, N, N)).astype(np.float32)))
    mx.eval(hp_g, hr_g, mix_g, hp_gb, hr_gb, mix_gb, post_g, mix4_g, hp_m3, hr_m3, mix_m3, sk_g)

    assert _rel_l2(hp_g, hp_ref) < 1e-2 and _rel_l2(hr_g, hr_ref) < 1e-2 and _rel_l2(mix_g, mix_ref) < 1e-2
    assert _rel_l2(hp_gb, hp_ref) < 2e-2 and _rel_l2(hr_gb, hr_ref) < 2e-2 and _rel_l2(mix_gb, mix_ref) < 2e-2
    assert _rel_l2(post_g, post_ref) < 1e-2
    assert _rel_l2(mix4_g, mix4_ref) < 1e-3
    assert bool(mx.all(mx.isfinite(sk_g)).item())

    # CPU fallback check (compare against CPU reference on same stream for bit-exactness)
    with mx.stream(mx.cpu):
        old_dev = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            hp_cr, hr_cr, mix_cr = mhc_pre_mlx(s, pw, pb, [T, 0, 0], num_modality=1, n=N)
            post_cr = mhc_post_mlx(s, out, hp_cr, hr_cr)
            mix4_cr = mx.sum(pre_w.astype(mx.float32)[:, :, None] * s.astype(mx.float32), axis=1).astype(mx.bfloat16)
            hp_c, hr_c, mix_c = mhc_pre_metal(s, pw, pb, [T, 0, 0], num_modality=1, n=N)
            post_c = mhc_post_metal(s, out, hp_cr, hr_cr)
            mix4_c = mhc_mix4_metal(s, pre_w)
            mx.eval(hp_cr, hr_cr, mix_cr, post_cr, mix4_cr, hp_c, hr_c, mix_c, post_c, mix4_c)
            assert _rel_l2(hp_c, hp_cr) == 0.0 and _rel_l2(hr_c, hr_cr) == 0.0 and _rel_l2(mix_c, mix_cr) == 0.0
            assert _rel_l2(post_c, post_cr) == 0.0 and _rel_l2(mix4_c, mix4_cr) == 0.0
        finally:
            mx.set_default_device(old_dev)
    print(f"[PASS] mhc_metal parity (GPU fp32 mix={_rel_l2(mix_g, mix_ref):.2e}, post={_rel_l2(post_g, post_ref):.2e}, mix4={_rel_l2(mix4_g, mix4_ref):.2e}, CPU exact=0)")


def test_scatter_add_moe_parity() -> None:
    rng = np.random.default_rng(7)
    slen, top_k, dim, n_exp = 64, 8, 32, 16
    e_flat = mx.array(np.concatenate([rng.choice(n_exp, size=top_k, replace=False) for _ in range(slen)]).astype(np.int32))
    weighted = mx.array(rng.standard_normal((slen * top_k, dim)).astype(np.float32))
    order = mx.argsort(e_flat)
    inv_order = mx.argsort(order)
    tok_ids = (order // top_k).astype(mx.uint32)
    ref = mx.sum(weighted[inv_order].reshape(slen, top_k, dim), axis=1)
    acc = mx.zeros((slen, dim), dtype=mx.float32).at[tok_ids].add(weighted)
    mx.eval(ref, acc)
    rl2 = _rel_l2(acc, ref)
    assert rl2 < 1e-4, f"scatter-add mismatch rel_l2={rl2}"
    print(f"[PASS] fp32 scatter-add vs argsort parity (rel_l2={rl2:.2e})")


def test_sparse_frame_alignment_and_self_blocks() -> None:
    # 16:9 540p: frame_toks=1792, q_tile=4096 must NEVER split at 12288 or 16384
    r540 = _aligned_q_ranges(30464, 31948, 1792, 4096, pin_first_frame=True, bt=2, nh_nw=112, nt=8, keep_frac=0.30)
    assert r540[0] == (0, 1792, 0, 0) and r540[-1] == (30464, 31948, 0, 0)
    assert [r[0] for r in r540[1:]] == [r[1] for r in r540[:-1]]
    for st, en, sb0, sb1 in r540[1:-1]:
        assert (st - 1792) % 1792 == 0 and (en - 1792) % 1792 == 0
        assert st not in (12288, 16384) and en not in (12288, 16384)
        assert 0 < (sb1 - sb0) <= int(round(0.30 * 8 * 112))

    # Adversarial self-block pinning (-100 self vs +10 foreign)
    n_blk, sb0, sb1, ks = 16, 4, 8, 6
    adv = mx.full((2, n_blk), 10.0, dtype=mx.float32)
    adv[:, sb0:sb1] = -100.0
    pinned = _pin_self_scores(adv, sb0, sb1, n_blk)
    top_idx = mx.argpartition(-pinned, kth=ks - 1, axis=-1)[:, :ks]
    mx.eval(top_idx)
    for h in range(2):
        assert set(range(sb0, sb1)).issubset(set(np.asarray(top_idx[h]).tolist()))

    # Non-divisible q_tile=256 smoke test with pin_first_frame=True
    rng = np.random.default_rng(77)
    lt, lh, lw, ne, hq, hkv, d = 5, 16, 24, 24, 4, 2, 16
    nv = lt * lh * lw
    q = mx.array(rng.standard_normal((1, hq, nv + ne, d), dtype=np.float32)).astype(mx.bfloat16)
    k = mx.array(rng.standard_normal((1, hkv, nv + ne, d), dtype=np.float32)).astype(mx.bfloat16)
    v = mx.array(rng.standard_normal((1, hkv, nv + ne, d), dtype=np.float32)).astype(mx.bfloat16)
    s = mx.zeros((hq,), dtype=mx.bfloat16)
    out = gqa_block_sparse_sdpa(q, k, v, s, 1.0 / math.sqrt(d), n_vid=nv, lat_shape=(lt, lh, lw), keep_frac=0.30, q_tile=256, pin_first_frame=True)
    mx.eval(out)
    assert out.shape == q.shape and bool(mx.all(mx.isfinite(out)).item())
    print(f"[PASS] gqa_block_sparse_sdpa frame alignment ({len(r540)} tiles on 540p) + self-block pin + I2V f0 smoke")


def test_decoupled_audio_sampler_and_pin_first_frame() -> None:
    class _FakeStats:
        pread_gib_per_s = 0.0
        wait_seconds = 0.0

    class _FakeStreamer:
        stats = _FakeStats()

    class _FakeModel:
        lora = None
        streamer = _FakeStreamer()

        def __init__(self) -> None:
            self.seen_pin: list[bool] = []

        def forward_batch(self, items: list[dict[str, Any]], *, use_lora: bool = True, log_layers: bool = False) -> list[mx.array]:
            _ = (use_lora, log_layers)
            outs = []
            for it in items:
                self.seen_pin.append(bool(it.get("pin_first_frame", False)))
                outs.append(mx.zeros((int(it["x"].shape[0]), 64), dtype=mx.float32) + mx.array(0.05, dtype=mx.float32))
            return outs

    orig_adv = UniPC2RF.advance
    adv_shapes: list[tuple[int, ...]] = []

    def _tracked_adv(self: UniPC2RF, x: mx.array, *a: Any, **kw: Any) -> mx.array:
        adv_shapes.append(tuple(x.shape))
        return orig_adv(self, x, *a, **kw)

    UniPC2RF.advance = _tracked_adv  # type: ignore[method-assign]
    try:
        fm = _FakeModel()
        v, a, logs = denoise_482b_batch(
            fm,  # type: ignore[arg-type]
            clips=[{
                "text_features": mx.zeros((4, 8), dtype=mx.bfloat16),
                "seed": 42,
                "first_frame_latent": mx.zeros((48, 1, 4, 6), dtype=mx.float32),
            }],
            grid=(2, 4, 6),
            fps=12.5,
            audio_len=4,
            steps=4,
            sampler="unipc2",
            audio_sampler="euler",
            unipc_schedule="shifted",
        )
        assert tuple(v[0].shape) == (48, 2, 4, 6) and tuple(a[0].shape) == (4, 64) and len(logs) == 4
        assert fm.seen_pin == [True] * 4
        assert all(sh == (48, 2, 4, 6) for sh in adv_shapes) and len(adv_shapes) == 4
    finally:
        UniPC2RF.advance = orig_adv  # type: ignore[method-assign]
    print("[PASS] decoupled audio_sampler=euler + video unipc2 + unipc_schedule=shifted + I2V pin_first_frame=True")


def test_wan22_unpatchify_and_bt709_mp4() -> None:
    cfg = Wan22DecoderConfig.wan2_2_vae()
    assert cfg.z_dim == 48 and cfg.spatial_compression_ratio == 16 and cfg.temporal_compression_ratio == 4
    x = mx.array(np.arange(1 * 2 * 3 * 4 * 12, dtype=np.float32).reshape(1, 2, 3, 4, 12))
    y = unpatchify_ndhwc(x, patch_size=2)
    mx.eval(y)
    assert tuple(y.shape) == (1, 2, 6, 8, 3)

    from run_magi2_482b import save_mp4

    with tempfile.TemporaryDirectory() as tmp:
        mp4 = Path(tmp) / "bt709_check.mp4"
        frames = np.full((6, 64, 64, 3), [220, 170, 145], dtype=np.uint8)
        audio = np.zeros((22050, 2), dtype=np.float32)
        save_mp4(mp4, frames, 12.5, audio, sr=44100)
        assert b"colrnclx" in mp4.read_bytes(), "Missing colr nclx atom"
        probe = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(mp4)],
                text=True,
            )
        )["streams"][0]
        assert probe.get("color_space") == "bt709"
        assert probe.get("color_primaries") == "bt709"
        assert probe.get("color_transfer") == "bt709"
        assert probe.get("color_range") == "tv"
    print("[PASS] Wan22DecoderConfig + unpatchify_ndhwc + BT.709 tv colr nclx MP4 mux")


def main() -> None:
    test_compile_and_zero_torch_no_local_paths()
    test_mhc_metal_parity_gpu_and_cpu()
    test_scatter_add_moe_parity()
    test_sparse_frame_alignment_and_self_blocks()
    test_decoupled_audio_sampler_and_pin_first_frame()
    test_wan22_unpatchify_and_bt709_mp4()
    print("=== ALL v0.5.0 UNIT TESTS PASSED ===")


if __name__ == "__main__":
    main()
