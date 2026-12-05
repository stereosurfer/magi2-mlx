"""MAGI-2 CFG combination, FlowUniPCMultistepScheduler (Step-0 exact), and Acceleration Controller."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

import mlx.core as mx
import numpy as np


@dataclass
class CFGConfig:
    """Classifier-Free Guidance configuration matching MAGI-2 Preview."""

    video_txt_guidance_scale: float = 5.0
    audio_txt_guidance_scale: float = 7.0
    cfg_rescale: float = 0.0
    use_dynamic_cfg: bool = False
    dynamic_cfg_start_t: float = 500.0
    dynamic_cfg_cutoff_value: float = 1.0
    use_cfg_trick: bool = False
    cfg_trick_start_frame: int = 0
    cfg_trick_value: float = 1.0


def precalculate_cfg(
    timesteps: np.ndarray | mx.array,
    num_frames_lat: int,
    cfg_config: CFGConfig,
) -> tuple[list[mx.array], list[float]]:
    """Precalculate per-step (video_cfg [num_frames_lat], audio_cfg float) schedules."""
    ts = np.asarray(timesteps, dtype=np.float32).reshape(-1)
    video_cfgs: list[mx.array] = []
    audio_cfgs: list[float] = []

    for t in ts:
        v_scale = cfg_config.video_txt_guidance_scale
        a_scale = cfg_config.audio_txt_guidance_scale
        if cfg_config.use_dynamic_cfg and float(t) <= cfg_config.dynamic_cfg_start_t:
            v_scale = cfg_config.dynamic_cfg_cutoff_value
            a_scale = cfg_config.dynamic_cfg_cutoff_value

        v_arr = np.full((num_frames_lat,), float(v_scale), dtype=np.float32)
        if cfg_config.use_cfg_trick and cfg_config.cfg_trick_start_frame < num_frames_lat:
            v_arr[cfg_config.cfg_trick_start_frame :] = float(cfg_config.cfg_trick_value)

        video_cfgs.append(mx.array(v_arr, dtype=mx.float32))
        audio_cfgs.append(float(a_scale))
    return video_cfgs, audio_cfgs


def _cfg_rescale_axes(ndim: int) -> tuple[int, ...]:
    if ndim <= 1:
        return ()
    if ndim in (2, 3):
        return (1,)
    return tuple(range(2, ndim))


def _rescale_cfg(v_cfg: mx.array, pred_cond: mx.array, cfg_rescale: float) -> mx.array:
    if cfg_rescale <= 0.0 or v_cfg.size == 0:
        return v_cfg
    axes = _cfg_rescale_axes(v_cfg.ndim)
    if not axes:
        return v_cfg
    std_cond = mx.sqrt(mx.var(pred_cond.astype(mx.float32), axis=axes, keepdims=True))
    std_cfg = mx.maximum(
        mx.sqrt(mx.var(v_cfg.astype(mx.float32), axis=axes, keepdims=True)),
        1e-6,
    )
    factor = cfg_rescale * (std_cond / std_cfg) + (1.0 - cfg_rescale)
    return (v_cfg.astype(mx.float32) * factor).astype(v_cfg.dtype)


def combine_cfg(
    pred_cond: mx.array,
    pred_uncond: mx.array,
    guidance_scale: float | mx.array,
    *,
    cfg_rescale: float = 0.0,
) -> mx.array:
    """Exact MAGI-2 CFG velocity combination in float32.

    For 5D video `[B, C, T, H, W]`, `guidance_scale` may be a scalar or 1D `[T]` tensor.
    """
    pc = pred_cond.astype(mx.float32)
    pu = pred_uncond.astype(mx.float32)
    if isinstance(guidance_scale, mx.array) and guidance_scale.ndim == 1 and pc.ndim == 5:
        scale = guidance_scale.astype(mx.float32)[None, None, :, None, None]
    elif isinstance(guidance_scale, mx.array):
        scale = guidance_scale.astype(mx.float32)
    else:
        scale = float(guidance_scale)
    v_cfg = pu + scale * (pc - pu)
    return _rescale_cfg(v_cfg, pc, cfg_rescale)


def combine_cfg_pair(
    pred_video_cond_uncond: mx.array,
    pred_audio_cond_uncond: mx.array,
    video_cfg_scale: float | mx.array = 5.0,
    audio_cfg_scale: float | mx.array = 7.0,
    *,
    cfg_rescale: float = 0.0,
) -> tuple[mx.array, mx.array]:
    """Compute `(v_cfg_video, v_cfg_audio)` from batched `[2, ...]` cond/uncond predictions."""
    v_cfg_video = combine_cfg(
        pred_video_cond_uncond[0:1],
        pred_video_cond_uncond[1:2],
        video_cfg_scale,
        cfg_rescale=cfg_rescale,
    )
    v_cfg_audio = combine_cfg(
        pred_audio_cond_uncond[0:1],
        pred_audio_cond_uncond[1:2],
        audio_cfg_scale,
        cfg_rescale=cfg_rescale,
    )
    return v_cfg_video, v_cfg_audio


class FlowUniPCMultistepScheduler:
    """Flow-Matching UniPC-2 Multistep Scheduler (`bh2`, `predict_x0=True`) in pure MLX / NumPy.

    Matches `upstream_ref/inference/pipeline/sampler.py:FlowUniPCMultistepScheduler`
    with MAGI-2 Preview's shifted schedule (`num_train_timesteps=1000`, `shift=7.0`),
    exact Euler Step-0 update, UniC corrector, and safe `sigma_t == 0` final-step limit.
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        solver_order: int = 2,
        *,
        lower_order_final: bool = True,
    ) -> None:
        if solver_order < 1 or solver_order > 2:
            raise ValueError(f"Supported solver_order in {{1, 2}}, got {solver_order}")
        self.num_train_timesteps = num_train_timesteps
        self.solver_order = solver_order
        self.lower_order_final = lower_order_final
        self.sigmas: np.ndarray = np.array([], dtype=np.float32)
        self.timesteps: np.ndarray = np.array([], dtype=np.float32)
        self._model_outputs: list[mx.array] = []
        self._sigma_history: list[float] = []
        self._last_sample: mx.array | None = None
        self._lower_order_nums: int = 0
        self._this_order: int = 1
        self._step_index: int = 0

    def set_timesteps(
        self,
        num_inference_steps: int = 100,
        *,
        shift: float = 7.0,
    ) -> None:
        sigma_max = 1.0 - 1.0 / float(self.num_train_timesteps)
        s_lin = np.linspace(sigma_max, 0.0, num_inference_steps + 1, dtype=np.float64)
        sigmas = shift * s_lin / (1.0 + (shift - 1.0) * s_lin)
        self.sigmas = sigmas.astype(np.float32)
        self.timesteps = np.floor(sigmas[:-1] * float(self.num_train_timesteps)).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        self._model_outputs.clear()
        self._sigma_history.clear()
        self._last_sample = None
        self._lower_order_nums = 0
        self._this_order = 1
        self._step_index = 0

    @staticmethod
    def _sigma_to_lambda(sigma: float) -> float:
        alpha = 1.0 - sigma
        return math.log(alpha) - math.log(sigma)

    def _multistep_uni_c_bh2(
        self,
        model_t: mx.array,
        last_sample: mx.array,
        this_sample: mx.array,
        *,
        order: int,
        idx: int,
    ) -> mx.array:
        m0 = self._model_outputs[-1]
        sigma_t = float(self.sigmas[idx])
        sigma_s0 = float(self.sigmas[idx - 1])
        alpha_t = 1.0 - sigma_t
        lambda_t = self._sigma_to_lambda(sigma_t)
        lambda_s0 = self._sigma_to_lambda(sigma_s0)
        h = lambda_t - lambda_s0
        hh = -h
        h_phi_1 = math.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0
        B_h = math.expm1(hh)

        if order <= 1 or len(self._model_outputs) < 2:
            corr_res = 0.0
            rho_last = 0.5
        else:
            si = idx - 2
            sigma_si = float(self.sigmas[si])
            lambda_si = self._sigma_to_lambda(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            d1_s = (self._model_outputs[-2] - m0) / rk

            rks = np.array([rk, 1.0], dtype=np.float64)
            R = np.zeros((2, 2), dtype=np.float64)
            b = np.zeros((2,), dtype=np.float64)
            fact = 1.0
            hk = h_phi_k
            for row in range(2):
                R[row, :] = rks ** row
                b[row] = hk * fact / B_h
                fact *= row + 2
                hk = hk / hh - 1.0 / fact
            rhos_c = np.linalg.solve(R, b)
            corr_res = float(rhos_c[0]) * d1_s
            rho_last = float(rhos_c[1])

        x_t_ = (sigma_t / sigma_s0) * last_sample - alpha_t * h_phi_1 * m0
        d1_t = model_t - m0
        return x_t_ - alpha_t * B_h * (corr_res + rho_last * d1_t)

    def _multistep_uni_p_bh2(
        self,
        sample: mx.array,
        *,
        order: int,
        idx: int,
    ) -> mx.array:
        m0 = self._model_outputs[-1]
        sigma_t = float(self.sigmas[idx + 1])
        sigma_s0 = float(self.sigmas[idx])
        if sigma_t <= 1e-12:
            # Exact limit as sigma_t -> 0+ with lower_order_final=True (x0_pred = x - sigma_s0 * v)
            return m0

        alpha_t = 1.0 - sigma_t
        lambda_t = self._sigma_to_lambda(sigma_t)
        lambda_s0 = self._sigma_to_lambda(sigma_s0)
        h = lambda_t - lambda_s0
        hh = -h
        h_phi_1 = math.expm1(hh)
        B_h = math.expm1(hh)

        x_t_ = (sigma_t / sigma_s0) * sample - alpha_t * h_phi_1 * m0
        if order >= 2 and len(self._model_outputs) >= 2:
            sigma_s1 = float(self.sigmas[idx - 1])
            lambda_s1 = self._sigma_to_lambda(sigma_s1)
            rk = (lambda_s1 - lambda_s0) / h
            d1 = (self._model_outputs[-2] - m0) / rk
            return x_t_ - alpha_t * B_h * (0.5 * d1)
        return x_t_

    def step(
        self,
        model_output: mx.array,
        step_index: int | None,
        sample: mx.array,
    ) -> mx.array:
        """Advance flow state using UniPC-2 (`predict_x0=True`, `bh2`) in float32."""
        idx = self._step_index if step_index is None else int(step_index)
        sigma_curr = float(self.sigmas[idx])
        v = model_output.astype(mx.float32)
        x = sample.astype(mx.float32)
        x0_pred = x - sigma_curr * v

        if idx > 0 and self._last_sample is not None:
            x = self._multistep_uni_c_bh2(
                x0_pred,
                self._last_sample,
                x,
                order=self._this_order,
                idx=idx,
            )

        self._model_outputs.append(x0_pred)
        self._sigma_history.append(sigma_curr)
        if len(self._model_outputs) > self.solver_order:
            self._model_outputs.pop(0)
            self._sigma_history.pop(0)

        n_steps = len(self.timesteps)
        this_order = min(self.solver_order, max(1, n_steps - idx)) if self.lower_order_final else self.solver_order
        self._this_order = min(this_order, self._lower_order_nums + 1)
        self._last_sample = x

        next_sample = self._multistep_uni_p_bh2(x, order=self._this_order, idx=idx)
        if self._lower_order_nums < self.solver_order:
            self._lower_order_nums += 1
        self._step_index = idx + 1
        return next_sample


# ---------------------------------------------------------------------------
# Pluggable Acceleration Controller Scaffolding
# ---------------------------------------------------------------------------


class TaylorSeerForecaster:
    """Finite-difference Taylor series feature/velocity forecaster.

    Supports variable step sizes (divided differences) up to `order <= 3` and
    damped order-2 extrapolation (`damping_o2` in [0, 1], e.g. 0.5 for `o2_step_d05`).
    """

    def __init__(self, order: int = 2, *, damping_o2: float = 1.0) -> None:
        if order < 0 or order > 3:
            raise ValueError(f"TaylorSeerForecaster order must be in [0, 3], got {order}")
        if not (0.0 <= damping_o2 <= 1.0):
            raise ValueError(f"damping_o2 must be in [0.0, 1.0], got {damping_o2}")
        self.order = order
        self.damping_o2 = float(damping_o2)
        self._history: list[tuple[float, mx.array]] = []

    def reset(self) -> None:
        self._history.clear()

    def observe(self, t_coord: float, value: mx.array) -> None:
        self._history.append((float(t_coord), value.astype(mx.float32)))
        max_keep = self.order + 1
        if len(self._history) > max_keep:
            self._history.pop(0)

    def can_predict(self) -> bool:
        return len(self._history) >= 1

    def predict(self, t_target: float) -> mx.array:
        """Extrapolate to `t_target` via (optionally damped) Newton divided-difference Taylor polynomial."""
        if not self._history:
            raise RuntimeError("TaylorSeerForecaster has no observed points")
        n = min(len(self._history), self.order + 1)
        pts = self._history[-n:]

        if self.order == 2 and n == 3 and self.damping_o2 < 1.0:
            x0, y0 = pts[0]
            x1, y1 = pts[1]
            x2, y2 = pts[2]
            x = float(t_target)
            dx01 = x1 - x0
            dx12 = x2 - x1
            dx02 = x2 - x0
            if abs(dx12) < 1e-12:
                return y2
            if abs(dx01) < 1e-12 or abs(dx02) < 1e-12:
                a = (x - x2) / dx12
                return y2 + a * (y2 - y1)
            a = (x - x2) / dx12
            b = self.damping_o2 * ((x - x2) * (x - x1)) / dx02
            w0 = b / dx01
            w1 = -a - (b / dx12) - (b / dx01)
            w2 = 1.0 + a + (b / dx12)
            return w0 * y0 + w1 * y1 + w2 * y2

        ts = [p[0] for p in pts]
        # Newton divided differences table column-by-column
        dd: list[mx.array] = [p[1] for p in pts]
        coeffs: list[mx.array] = [dd[0]]
        for k in range(1, n):
            next_dd: list[mx.array] = []
            for i in range(n - k):
                denom = ts[i + k] - ts[i]
                if abs(denom) < 1e-12:
                    next_dd.append(mx.zeros_like(dd[i]))
                else:
                    next_dd.append((dd[i + 1] - dd[i]) / denom)
            dd = next_dd
            coeffs.append(dd[0])

        # Evaluate Newton polynomial at t_target
        result = coeffs[0]
        basis = 1.0
        for k in range(1, n):
            basis = basis * (float(t_target) - ts[k - 1])
            result = result + basis * coeffs[k]
        return result


class CFGCache:
    """Caches conditional-unconditional difference `(v_cond - v_uncond)` across steps."""

    def __init__(
        self,
        *,
        warmup_steps: int = 2,
        refresh_interval: int = 2,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.refresh_interval = max(1, refresh_interval)
        self._cached_delta: mx.array | None = None
        self._last_refresh_step: int = -1

    def reset(self) -> None:
        self._cached_delta = None
        self._last_refresh_step = -1

    def should_use_cache(self, step_idx: int) -> bool:
        if self._cached_delta is None or step_idx < self.warmup_steps:
            return False
        return (step_idx - self._last_refresh_step) < self.refresh_interval

    def update(self, step_idx: int, pred_cond: mx.array, pred_uncond: mx.array) -> None:
        self._cached_delta = (pred_cond.astype(mx.float32) - pred_uncond.astype(mx.float32))
        self._last_refresh_step = step_idx

    def combine(
        self,
        pred_cond: mx.array,
        guidance_scale: float | mx.array,
        *,
        cfg_rescale: float = 0.0,
    ) -> mx.array:
        if self._cached_delta is None:
            raise RuntimeError("CFGCache.combine called before update()")
        pc = pred_cond.astype(mx.float32)
        if isinstance(guidance_scale, mx.array) and guidance_scale.ndim == 1 and pc.ndim == 5:
            scale = guidance_scale.astype(mx.float32)[None, None, :, None, None]
        elif isinstance(guidance_scale, mx.array):
            scale = guidance_scale.astype(mx.float32)
        else:
            scale = float(guidance_scale)
        # uncond + scale*(cond - uncond) == cond + (scale - 1)*(cond - uncond)
        v_cfg = pc + (scale - 1.0) * self._cached_delta
        return _rescale_cfg(v_cfg, pc, cfg_rescale)


@dataclass
class AudioDriftReport:
    """Diagnostic output from AudioRMSDriftGuard."""

    curr_rms: float
    baseline_rms: float
    rms_ratio: float
    rel_l2_vs_prev: float | None
    clamped: bool
    force_refresh: bool
    scale_applied: float


class AudioRMSDriftGuard:
    """Monitors audio velocity RMS & step-to-step drift to guard TaylorSeer / CFG-Cache."""

    def __init__(
        self,
        *,
        min_rms_ratio: float = 0.96,
        max_rms_ratio: float = 1.04,
        hard_refresh_min_ratio: float = 0.85,
        hard_refresh_max_ratio: float = 1.15,
        max_rel_l2_jump: float = 0.35,
        ema_decay: float = 0.85,
    ) -> None:
        self.min_rms_ratio = min_rms_ratio
        self.max_rms_ratio = max_rms_ratio
        self.hard_refresh_min_ratio = hard_refresh_min_ratio
        self.hard_refresh_max_ratio = hard_refresh_max_ratio
        self.max_rel_l2_jump = max_rel_l2_jump
        self.ema_decay = ema_decay
        self._baseline_rms: float | None = None
        self._prev_v_audio: mx.array | None = None

    def reset(self) -> None:
        self._baseline_rms = None
        self._prev_v_audio = None

    @staticmethod
    def _rms(x: mx.array) -> float:
        return float(mx.sqrt(mx.mean(mx.square(x.astype(mx.float32)))).item())

    def check_and_guard(
        self,
        v_audio: mx.array,
        *,
        is_accelerated_step: bool,
    ) -> tuple[mx.array, AudioDriftReport]:
        va = v_audio.astype(mx.float32)
        curr_rms = self._rms(va)

        rel_l2: float | None = None
        if self._prev_v_audio is not None:
            diff_norm = float(mx.sqrt(mx.sum(mx.square(va - self._prev_v_audio))).item())
            prev_norm = float(mx.sqrt(mx.sum(mx.square(self._prev_v_audio))).item())
            rel_l2 = diff_norm / (prev_norm + 1e-8)

        if self._baseline_rms is None:
            self._baseline_rms = curr_rms
            self._prev_v_audio = va
            return va, AudioDriftReport(
                curr_rms=curr_rms,
                baseline_rms=curr_rms,
                rms_ratio=1.0,
                rel_l2_vs_prev=rel_l2,
                clamped=False,
                force_refresh=False,
                scale_applied=1.0,
            )

        ratio = curr_rms / (self._baseline_rms + 1e-8)
        clamped = False
        force_refresh = False
        scale_applied = 1.0

        if is_accelerated_step:
            if ratio < self.hard_refresh_min_ratio or ratio > self.hard_refresh_max_ratio:
                force_refresh = True
            if rel_l2 is not None and rel_l2 > self.max_rel_l2_jump:
                force_refresh = True

            if ratio < self.min_rms_ratio and curr_rms > 1e-8:
                scale_applied = self.min_rms_ratio / ratio
                va = va * scale_applied
                clamped = True
            elif ratio > self.max_rms_ratio:
                scale_applied = self.max_rms_ratio / ratio
                va = va * scale_applied
                clamped = True
        else:
            self._baseline_rms = self.ema_decay * self._baseline_rms + (1.0 - self.ema_decay) * curr_rms

        self._prev_v_audio = va
        return va, AudioDriftReport(
            curr_rms=curr_rms,
            baseline_rms=self._baseline_rms,
            rms_ratio=ratio,
            rel_l2_vs_prev=rel_l2,
            clamped=clamped,
            force_refresh=force_refresh,
            scale_applied=scale_applied,
        )


@dataclass
class StepPlan:
    """Execution plan emitted by AccelerationController for a denoising step."""

    step_idx: int
    mode: Literal["full_cfg", "cfg_cache", "taylor_forecast", "unguided"]
    run_cond: bool
    run_uncond: bool
    use_taylor_video: bool
    use_taylor_audio: bool


class AccelerationController:
    """Unified pluggable controller combining TaylorSeer, CFG-Cache, and AudioRMSDriftGuard."""

    def __init__(
        self,
        *,
        enable_taylor: bool = False,
        taylor_order: int = 2,
        taylor_damping_o2: float = 1.0,
        taylor_audio_order: int | None = None,
        taylor_warmup: int = 3,
        taylor_skip_interval: int = 2,
        tail_full_start: int | None = None,
        enable_cfg_cache: bool = False,
        cfg_cache_warmup: int = 2,
        cfg_cache_interval: int = 2,
        audio_guard: AudioRMSDriftGuard | None = None,
        unguided: bool = False,
    ) -> None:
        self.enable_taylor = enable_taylor
        self.taylor_warmup = taylor_warmup
        self.taylor_skip_interval = max(1, taylor_skip_interval)
        self.tail_full_start = tail_full_start
        self.enable_cfg_cache = enable_cfg_cache
        self.unguided = bool(unguided)

        audio_order = taylor_order if taylor_audio_order is None else int(taylor_audio_order)
        self.video_taylor = TaylorSeerForecaster(order=taylor_order, damping_o2=taylor_damping_o2)
        self.audio_taylor = TaylorSeerForecaster(order=audio_order, damping_o2=taylor_damping_o2)
        self.video_cfg_cache = CFGCache(warmup_steps=cfg_cache_warmup, refresh_interval=cfg_cache_interval)
        self.audio_cfg_cache = CFGCache(warmup_steps=cfg_cache_warmup, refresh_interval=cfg_cache_interval)
        self.audio_guard = audio_guard if audio_guard is not None else AudioRMSDriftGuard()
        self._last_full_taylor_step: int = -1
        self._force_next_full: bool = False

    def reset(self) -> None:
        self.video_taylor.reset()
        self.audio_taylor.reset()
        self.video_cfg_cache.reset()
        self.audio_cfg_cache.reset()
        self.audio_guard.reset()
        self._last_full_taylor_step = -1
        self._force_next_full = False

    def plan_step(self, step_idx: int) -> StepPlan:
        full_mode: Literal["full_cfg", "unguided"] = "unguided" if self.unguided else "full_cfg"
        need_uncond = not self.unguided

        if self.tail_full_start is not None and step_idx >= self.tail_full_start:
            self._force_next_full = False
            return StepPlan(
                step_idx=step_idx,
                mode=full_mode,
                run_cond=True,
                run_uncond=need_uncond,
                use_taylor_video=False,
                use_taylor_audio=False,
            )

        if self._force_next_full:
            self._force_next_full = False
            return StepPlan(
                step_idx=step_idx,
                mode=full_mode,
                run_cond=True,
                run_uncond=need_uncond,
                use_taylor_video=False,
                use_taylor_audio=False,
            )

        if (
            self.enable_taylor
            and step_idx >= self.taylor_warmup
            and self.video_taylor.can_predict()
            and self.audio_taylor.can_predict()
            and (step_idx - self._last_full_taylor_step) < self.taylor_skip_interval
        ):
            return StepPlan(
                step_idx=step_idx,
                mode="taylor_forecast",
                run_cond=False,
                run_uncond=False,
                use_taylor_video=True,
                use_taylor_audio=True,
            )

        if (
            not self.unguided
            and self.enable_cfg_cache
            and self.video_cfg_cache.should_use_cache(step_idx)
            and self.audio_cfg_cache.should_use_cache(step_idx)
        ):
            return StepPlan(
                step_idx=step_idx,
                mode="cfg_cache",
                run_cond=True,
                run_uncond=False,
                use_taylor_video=False,
                use_taylor_audio=False,
            )

        return StepPlan(
            step_idx=step_idx,
            mode=full_mode,
            run_cond=True,
            run_uncond=need_uncond,
            use_taylor_video=False,
            use_taylor_audio=False,
        )

    def resolve_velocities(
        self,
        plan: StepPlan,
        *,
        t_coord: float,
        pred_video_cond: mx.array | None = None,
        pred_video_uncond: mx.array | None = None,
        pred_audio_cond: mx.array | None = None,
        pred_audio_uncond: mx.array | None = None,
        video_cfg_scale: float | mx.array = 5.0,
        audio_cfg_scale: float | mx.array = 7.0,
        cfg_rescale: float = 0.0,
        audio_cfg_rescale: float | None = None,
    ) -> tuple[mx.array, mx.array, AudioDriftReport]:
        """Produce `(v_cfg_video, v_cfg_audio, audio_report)` according to `plan`."""
        eff_aud_rescale = cfg_rescale if audio_cfg_rescale is None else float(audio_cfg_rescale)

        if plan.mode == "taylor_forecast":
            v_cfg_video = self.video_taylor.predict(t_coord)
            v_cfg_audio = self.audio_taylor.predict(t_coord)
            v_cfg_audio, audio_report = self.audio_guard.check_and_guard(
                v_cfg_audio, is_accelerated_step=True
            )
            if audio_report.force_refresh:
                self._force_next_full = True
        elif plan.mode == "cfg_cache":
            if pred_video_cond is None or pred_audio_cond is None:
                raise ValueError("cfg_cache mode requires pred_video_cond and pred_audio_cond")
            v_cfg_video = self.video_cfg_cache.combine(
                pred_video_cond, video_cfg_scale, cfg_rescale=cfg_rescale
            )
            v_cfg_audio = self.audio_cfg_cache.combine(
                pred_audio_cond, audio_cfg_scale, cfg_rescale=eff_aud_rescale
            )
            # Guard before Taylor observation so drifted velocities never poison Taylor history.
            v_cfg_audio, audio_report = self.audio_guard.check_and_guard(
                v_cfg_audio, is_accelerated_step=True
            )
            if audio_report.force_refresh:
                self._force_next_full = True
            else:
                self.video_taylor.observe(t_coord, v_cfg_video)
                self.audio_taylor.observe(t_coord, v_cfg_audio)
                self._last_full_taylor_step = plan.step_idx
        elif plan.mode == "unguided":
            if pred_video_cond is None or pred_audio_cond is None:
                raise ValueError("unguided mode requires pred_video_cond and pred_audio_cond")
            v_cfg_video = pred_video_cond.astype(mx.float32)
            v_cfg_audio = pred_audio_cond.astype(mx.float32)
            v_cfg_audio, audio_report = self.audio_guard.check_and_guard(
                v_cfg_audio, is_accelerated_step=False
            )
            self.video_taylor.observe(t_coord, v_cfg_video)
            self.audio_taylor.observe(t_coord, v_cfg_audio)
            self._last_full_taylor_step = plan.step_idx
            if audio_report.force_refresh:
                self._force_next_full = True
        else:
            if (
                pred_video_cond is None
                or pred_video_uncond is None
                or pred_audio_cond is None
                or pred_audio_uncond is None
            ):
                raise ValueError("full_cfg mode requires both cond and uncond predictions")
            v_cfg_video = combine_cfg(
                pred_video_cond, pred_video_uncond, video_cfg_scale, cfg_rescale=cfg_rescale
            )
            v_cfg_audio = combine_cfg(
                pred_audio_cond, pred_audio_uncond, audio_cfg_scale, cfg_rescale=eff_aud_rescale
            )
            self.video_cfg_cache.update(plan.step_idx, pred_video_cond, pred_video_uncond)
            self.audio_cfg_cache.update(plan.step_idx, pred_audio_cond, pred_audio_uncond)
            v_cfg_audio, audio_report = self.audio_guard.check_and_guard(
                v_cfg_audio, is_accelerated_step=False
            )
            self.video_taylor.observe(t_coord, v_cfg_video)
            self.audio_taylor.observe(t_coord, v_cfg_audio)
            self._last_full_taylor_step = plan.step_idx
            if audio_report.force_refresh:
                self._force_next_full = True

        return v_cfg_video, v_cfg_audio, audio_report
