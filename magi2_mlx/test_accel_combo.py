"""Synthetic <1 GiB verification suite for TaylorSeer + CFG-Cache + AudioRMSDriftGuard."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

# Allow running both as `python magi2_mlx/test_accel_combo.py` and `python -m magi2_mlx.test_accel_combo`
_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from magi2_mlx import (
    AccelerationController,
    AudioRMSDriftGuard,
    CFGConfig,
    FlowUniPCMultistepScheduler,
    precalculate_cfg,
)
from run_magi2_local_mvp import build_accel_controller, resolve_accel_config

PEAK_MEM_LIMIT_GIB = 1.0


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32).reshape(-1)
    bf = b.astype(np.float32).reshape(-1)
    return float(np.linalg.norm(af - bf) / (np.linalg.norm(bf) + 1e-8))


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float32).reshape(-1)
    bf = b.astype(np.float32).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


def _synthetic_velocities(
    lat_v: mx.array,
    lat_a: mx.array,
    sigma: float,
    *,
    v_dir: mx.array,
    a_dir: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Smooth synthetic cond/uncond velocity fields mimicking flow-matching denoising."""
    s = float(sigma)
    # Smoothly varying directional target + gentle state coupling
    pv_u = (0.35 + 0.25 * s) * v_dir + 0.10 * lat_v
    pv_c = pv_u + (0.18 + 0.08 * np.cos(1.5 * s)) * v_dir
    pa_u = (0.30 + 0.20 * s) * a_dir + 0.08 * lat_a
    pa_c = pa_u + (0.14 + 0.06 * np.sin(1.8 * s)) * a_dir
    return pv_c, pv_u, pa_c, pa_u


def _run_synthetic_trajectory(
    preset_or_args: str | argparse.Namespace,
    *,
    steps: int = 40,
) -> dict[str, object]:
    """Run a synthetic 40-step UniPC trajectory under a given accel preset."""
    mx.random.seed(42)
    lat_v = mx.random.normal((1, 16, 2, 4, 4), dtype=mx.float32)
    lat_a = mx.random.normal((1, 16, 8), dtype=mx.float32)
    v_dir = mx.random.normal((1, 16, 2, 4, 4), dtype=mx.float32) * 0.5
    a_dir = mx.random.normal((1, 16, 8), dtype=mx.float32) * 0.5
    mx.eval(lat_v, lat_a, v_dir, a_dir)

    v_sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, solver_order=2, lower_order_final=True)
    a_sched = FlowUniPCMultistepScheduler(num_train_timesteps=1000, solver_order=2, lower_order_final=True)
    v_sched.set_timesteps(steps, shift=7.0)
    a_sched.set_timesteps(steps, shift=7.0)

    cfg_conf = CFGConfig(video_txt_guidance_scale=5.0, audio_txt_guidance_scale=7.0, cfg_rescale=0.35)
    v_cfgs, a_cfgs = precalculate_cfg(v_sched.timesteps, lat_v.shape[2], cfg_conf)

    accel_cfg = resolve_accel_config(preset_or_args, steps=steps)
    ctrl = build_accel_controller(preset_or_args, steps=steps)

    modes: list[str] = []
    nfe_total = 0
    taylor_skipped = 0
    cfg_cache_steps = 0
    clamped_count = 0
    force_refresh_count = 0

    for s_idx in range(steps):
        sigma_cur = float(v_sched.sigmas[s_idx])
        plan = ctrl.plan_step(s_idx)
        modes.append(plan.mode)
        nfe_total += int(plan.run_cond) + int(plan.run_uncond)
        if plan.mode == "taylor_forecast":
            taylor_skipped += 1
        elif plan.mode == "cfg_cache":
            cfg_cache_steps += 1

        pv_c = pv_u = pa_c = pa_u = None
        if plan.run_cond or plan.run_uncond:
            c_v, u_v, c_a, u_a = _synthetic_velocities(lat_v, lat_a, sigma_cur, v_dir=v_dir, a_dir=a_dir)
            if plan.run_cond:
                pv_c, pa_c = c_v, c_a
            if plan.run_uncond:
                pv_u, pa_u = u_v, u_a

        v_cfg_v, v_cfg_a, aud_rep = ctrl.resolve_velocities(
            plan,
            t_coord=(float(s_idx) if accel_cfg["use_step_coord"] else sigma_cur),
            pred_video_cond=pv_c,
            pred_video_uncond=pv_u,
            pred_audio_cond=pa_c,
            pred_audio_uncond=pa_u,
            video_cfg_scale=v_cfgs[s_idx],
            audio_cfg_scale=a_cfgs[s_idx],
            cfg_rescale=0.35,
            audio_cfg_rescale=0.0,
        )
        if aud_rep.clamped:
            clamped_count += 1
        if aud_rep.force_refresh:
            force_refresh_count += 1

        lat_v = v_sched.step(v_cfg_v, s_idx, lat_v)
        lat_a = a_sched.step(v_cfg_a, s_idx, lat_a)
        mx.eval(lat_v, lat_a)

    return {
        "modes": modes,
        "nfe_total": nfe_total,
        "nfe_speedup": round((2.0 * steps) / max(1, nfe_total), 4),
        "taylor_skipped_steps": taylor_skipped,
        "cfg_cache_steps": cfg_cache_steps,
        "clamped_count": clamped_count,
        "force_refresh_count": force_refresh_count,
        "lat_v": np.array(lat_v, copy=False),
        "lat_a": np.array(lat_a, copy=False),
    }


def test_presets_nfe_and_trajectory() -> dict[str, object]:
    mx.reset_peak_memory()
    base = _run_synthetic_trajectory("off", steps=40)
    assert base["nfe_total"] == 80, f"Expected 80 NFEs for off, got {base['nfe_total']}"
    assert base["taylor_skipped_steps"] == 0
    assert base["cfg_cache_steps"] == 0

    qual = _run_synthetic_trajectory("quality", steps=40)
    assert qual["nfe_total"] == 54, f"Expected 54 NFEs for quality, got {qual['nfe_total']}"
    assert qual["taylor_skipped_steps"] == 13
    assert qual["cfg_cache_steps"] == 0

    bal = _run_synthetic_trajectory("balanced", steps=40)
    assert 40 <= int(bal["nfe_total"]) <= 46, f"Unexpected balanced NFEs: {bal['nfe_total']}"
    assert int(bal["taylor_skipped_steps"]) > 0 and int(bal["cfg_cache_steps"]) > 0
    # Verify exact 4-step Taylor+CFG-Cache cycle after 6 warmup steps:
    # step 5=full_cfg -> 6=taylor_forecast -> 7=cfg_cache -> 8=taylor_forecast -> 9=full_cfg
    assert bal["modes"][5:10] == [
        "full_cfg",
        "taylor_forecast",
        "cfg_cache",
        "taylor_forecast",
        "full_cfg",
    ], f"Unexpected balanced cycle: {bal['modes'][5:10]}"

    fast = _run_synthetic_trajectory("fast", steps=40)
    assert 32 <= int(fast["nfe_total"]) <= 36, f"Unexpected fast NFEs: {fast['nfe_total']}"
    assert int(fast["taylor_skipped_steps"]) > 0 and int(fast["cfg_cache_steps"]) > 0

    # Verify explicit --accel-preset off + --taylor-mode o2_step_d05 + --enable-cfg-cache composes cleanly
    explicit_ns = argparse.Namespace(
        accel_preset="off",
        taylor_mode="o2_step_d05",
        enable_cfg_cache=True,
        steps=40,
    )
    combo = _run_synthetic_trajectory(explicit_ns, steps=40)
    assert int(combo["taylor_skipped_steps"]) > 0 and int(combo["cfg_cache_steps"]) > 0
    assert int(combo["nfe_total"]) < 54

    summary: dict[str, object] = {}
    for name, res, max_rel_err in (
        ("off", base, 0.0),
        ("quality", qual, 0.05),
        ("balanced", bal, 0.05),
        ("fast", fast, 0.10),
    ):
        lv = res["lat_v"]
        la = res["lat_a"]
        assert isinstance(lv, np.ndarray) and isinstance(la, np.ndarray)
        assert np.all(np.isfinite(lv)) and np.all(np.isfinite(la))
        v_rel = _rel_l2(lv, base["lat_v"])  # type: ignore[arg-type]
        a_rel = _rel_l2(la, base["lat_a"])  # type: ignore[arg-type]
        v_cos = _cos_sim(lv, base["lat_v"])  # type: ignore[arg-type]
        a_cos = _cos_sim(la, base["lat_a"])  # type: ignore[arg-type]
        assert v_rel <= max_rel_err and a_rel <= max_rel_err, (name, v_rel, a_rel)
        assert v_cos > 0.99 and a_cos > 0.99, (name, v_cos, a_cos)
        summary[name] = {
            "nfe_total": res["nfe_total"],
            "speedup": res["nfe_speedup"],
            "taylor_skipped": res["taylor_skipped_steps"],
            "cfg_cache_steps": res["cfg_cache_steps"],
            "v_rel_l2": round(v_rel, 5),
            "a_rel_l2": round(a_rel, 5),
            "v_cos": round(v_cos, 6),
            "a_cos": round(a_cos, 6),
        }

    peak_gib = mx.get_peak_memory() / (1024**3)
    assert peak_gib < PEAK_MEM_LIMIT_GIB, f"Peak memory {peak_gib:.3f} GiB >= {PEAK_MEM_LIMIT_GIB} GiB"
    summary["peak_gib"] = round(peak_gib, 4)
    return summary


def test_audio_rms_drift_guard_combo_stress() -> dict[str, object]:
    """Verify >15% audio RMS jump on cfg_cache or taylor_forecast forces full_cfg and avoids Taylor poisoning."""
    mx.reset_peak_memory()
    ctrl = build_accel_controller("balanced", steps=40)
    mx.random.seed(7)
    v_base = mx.random.normal((1, 16, 2, 4, 4), dtype=mx.float32)
    a_base = mx.random.normal((1, 16, 8), dtype=mx.float32)
    mx.eval(v_base, a_base)

    # Warmup steps 0..5 (full_cfg)
    for s_idx in range(6):
        plan = ctrl.plan_step(s_idx)
        assert plan.mode == "full_cfg"
        scale = 1.0 - 0.01 * s_idx
        _, _, rep = ctrl.resolve_velocities(
            plan,
            t_coord=float(s_idx),
            pred_video_cond=v_base * scale,
            pred_video_uncond=v_base * (scale * 0.9),
            pred_audio_cond=a_base * scale,
            pred_audio_uncond=a_base * (scale * 0.9),
            video_cfg_scale=5.0,
            audio_cfg_scale=7.0,
            cfg_rescale=0.35,
            audio_cfg_rescale=0.0,
        )
        assert not rep.force_refresh

    # Step 6: Taylor forecast (clean)
    p6 = ctrl.plan_step(6)
    assert p6.mode == "taylor_forecast"
    _, _, rep6 = ctrl.resolve_velocities(p6, t_coord=6.0, video_cfg_scale=5.0, audio_cfg_scale=7.0)
    assert not rep6.force_refresh

    # Step 7: CFG-Cache with a +25% (>15%) audio spike
    p7 = ctrl.plan_step(7)
    assert p7.mode == "cfg_cache"
    hist_len_before = len(ctrl.audio_taylor._history)
    _, _, rep7 = ctrl.resolve_velocities(
        p7,
        t_coord=7.0,
        pred_video_cond=v_base * 0.93,
        pred_audio_cond=a_base * 1.25,
        video_cfg_scale=5.0,
        audio_cfg_scale=7.0,
        cfg_rescale=0.35,
        audio_cfg_rescale=0.0,
    )
    assert rep7.clamped and rep7.force_refresh, f"Expected clamp + force_refresh on +25% spike, got {rep7}"
    # Guard must prevent poisoned observation and avoid advancing _last_full_taylor_step
    assert ctrl._last_full_taylor_step == 5, f"Expected _last_full_taylor_step==5, got {ctrl._last_full_taylor_step}"
    assert len(ctrl.audio_taylor._history) == hist_len_before

    # Step 8 must fall back to full_cfg instead of Taylor extrapolating from poisoned state
    p8 = ctrl.plan_step(8)
    assert p8.mode == "full_cfg", f"Expected full_cfg fallback at step 8, got {p8.mode}"
    _, _, rep8 = ctrl.resolve_velocities(
        p8,
        t_coord=8.0,
        pred_video_cond=v_base * 0.92,
        pred_video_uncond=v_base * 0.83,
        pred_audio_cond=a_base * 0.92,
        pred_audio_uncond=a_base * 0.83,
        video_cfg_scale=5.0,
        audio_cfg_scale=7.0,
        cfg_rescale=0.35,
        audio_cfg_rescale=0.0,
    )
    assert not rep8.force_refresh
    assert ctrl._last_full_taylor_step == 8

    # Also verify >15% drop directly on a Taylor-forecast step triggers full_cfg fallback
    ctrl_t = AccelerationController(
        enable_taylor=True,
        taylor_order=2,
        taylor_damping_o2=0.5,
        taylor_audio_order=1,
        taylor_warmup=3,
        taylor_skip_interval=2,
        enable_cfg_cache=False,
        audio_guard=AudioRMSDriftGuard(),
    )
    for s_idx, amp in ((0, 1.0), (1, 0.95), (2, 0.70)):
        p = ctrl_t.plan_step(s_idx)
        assert p.mode == "full_cfg"
        ctrl_t.resolve_velocities(
            p,
            t_coord=float(s_idx),
            pred_video_cond=v_base * amp,
            pred_video_uncond=v_base * (amp * 0.9),
            pred_audio_cond=a_base * amp,
            pred_audio_uncond=a_base * (amp * 0.9),
        )
    # Linear extrapolation from (1, 0.95) -> (2, 0.70) predicts ~0.45 at step 3 (>15% drop vs EMA baseline)
    p_drop = ctrl_t.plan_step(3)
    assert p_drop.mode == "taylor_forecast"
    _, _, rep_drop = ctrl_t.resolve_velocities(p_drop, t_coord=3.0)
    assert rep_drop.force_refresh, f"Expected force_refresh on >15% Taylor drop, got {rep_drop}"
    p_recover = ctrl_t.plan_step(4)
    assert p_recover.mode == "full_cfg", f"Expected full_cfg recovery, got {p_recover.mode}"

    peak_gib = mx.get_peak_memory() / (1024**3)
    assert peak_gib < PEAK_MEM_LIMIT_GIB
    return {
        "cfg_cache_spike_ratio": round(rep7.rms_ratio, 4),
        "cfg_cache_fallback_mode": p8.mode,
        "taylor_drop_ratio": round(rep_drop.rms_ratio, 4),
        "taylor_fallback_mode": p_recover.mode,
        "peak_gib": round(peak_gib, 4),
    }


def main() -> None:
    tests = [
        ("presets_nfe_and_trajectory", test_presets_nfe_and_trajectory),
        ("audio_rms_drift_guard_combo_stress", test_audio_rms_drift_guard_combo_stress),
    ]
    print(f"magi2_mlx.test_accel_combo | MLX {mx.__version__} | device={mx.default_device()}")
    for name, fn in tests:
        t0 = time.perf_counter()
        res = fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"PASS {name} ({dt_ms:.1f} ms): {res}")


if __name__ == "__main__":
    main()
