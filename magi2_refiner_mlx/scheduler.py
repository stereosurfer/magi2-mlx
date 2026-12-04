"""Refiner noise schedule (ZeroSNRDDPMDiscretization), FlowUniPC scheduler, and 5-step refinement loop."""
from __future__ import annotations

import math
from typing import Sequence

import mlx.core as mx
import numpy as np

from .config import Magi2RefinerConfig
from .model import Magi2RefinerModel
from .window_attn import pack_refiner_inputs, unpack_refiner_outputs


class ZeroSNRDDPMDiscretization:
    """Exact MLX/NumPy port of ``ZeroSNRDDPMDiscretization`` from ``inference_engine.py:993-1062``."""

    def __init__(
        self,
        linear_start: float = 0.00085,
        linear_end: float = 0.0120,
        num_timesteps: int = 1000,
        shift_scale: float = 1.0,
        keep_start: bool = False,
        post_shift: bool = False,
    ) -> None:
        if keep_start and not post_shift:
            linear_start = linear_start / (shift_scale + (1.0 - shift_scale) * linear_start)
        self.num_timesteps = int(num_timesteps)
        betas = (
            np.linspace(linear_start ** 0.5, linear_end ** 0.5, self.num_timesteps, dtype=np.float64)
            ** 2
        )
        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        if not post_shift:
            self.alphas_cumprod = self.alphas_cumprod / (
                shift_scale + (1.0 - shift_scale) * self.alphas_cumprod
            )
        self.post_shift = bool(post_shift)
        self.shift_scale = float(shift_scale)

    def get_sigmas(self, n: int) -> mx.array:
        if n < self.num_timesteps:
            timesteps = np.linspace(
                self.num_timesteps - 1, 0, n, endpoint=False
            ).astype(int)[::-1]
            alphas_cumprod = self.alphas_cumprod[timesteps]
        elif n == self.num_timesteps:
            alphas_cumprod = self.alphas_cumprod
        else:
            raise ValueError(f"n must be <= {self.num_timesteps}, got {n}")

        ac = mx.array(alphas_cumprod.astype(np.float32), dtype=mx.float32)
        ac_sqrt = mx.sqrt(ac)
        ac_sqrt_0 = ac_sqrt[0]
        ac_sqrt_t = ac_sqrt[-1]
        ac_sqrt = (ac_sqrt - ac_sqrt_t) * (ac_sqrt_0 / (ac_sqrt_0 - ac_sqrt_t))
        if self.post_shift:
            ac_sq = ac_sqrt * ac_sqrt
            ac_sqrt = mx.sqrt(ac_sq / (self.shift_scale + (1.0 - self.shift_scale) * ac_sq))
        return ac_sqrt[::-1]

    def __call__(
        self,
        n: int,
        do_append_zero: bool = True,
        flip: bool = False,
    ) -> mx.array:
        sigmas = self.get_sigmas(n)
        if do_append_zero:
            sigmas = mx.concatenate([sigmas, mx.zeros((1,), dtype=mx.float32)], axis=0)
        return sigmas[::-1] if flip else sigmas


class FlowUniPCMultistepScheduler:
    """Exact MLX/NumPy port of ``FlowUniPCMultistepScheduler`` from ``sampler.py:526-1232``."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        solver_order: int = 2,
        prediction_type: str = "flow_prediction",
        shift: float = 1.0,
        predict_x0: bool = True,
        solver_type: str = "bh2",
        lower_order_final: bool = True,
        disable_corrector: Sequence[int] = (),
        final_sigmas_type: str = "zero",
    ) -> None:
        if solver_type not in ("bh1", "bh2"):
            raise NotImplementedError(f"Unsupported solver_type: {solver_type!r}")
        if prediction_type != "flow_prediction":
            raise ValueError(f"Unsupported prediction_type: {prediction_type!r}")

        self.num_train_timesteps = int(num_train_timesteps)
        self.solver_order = int(solver_order)
        self.prediction_type = prediction_type
        self.shift = float(shift)
        self.predict_x0 = bool(predict_x0)
        self.solver_type = solver_type
        self.lower_order_final = bool(lower_order_final)
        self.disable_corrector = set(disable_corrector)
        self.final_sigmas_type = final_sigmas_type

        alphas = np.linspace(1.0, 1.0 / self.num_train_timesteps, self.num_train_timesteps)[::-1].copy()
        sigmas = (1.0 - alphas).astype(np.float32)
        sigmas = (self.shift * sigmas / (1.0 + (self.shift - 1.0) * sigmas)).astype(np.float32)

        self.sigmas = sigmas
        self.timesteps = sigmas * self.num_train_timesteps
        self.sigma_min = float(sigmas[-1])
        self.sigma_max = float(sigmas[0])

        self.num_inference_steps: int | None = None
        self.model_outputs: list[mx.array | None] = [None] * self.solver_order
        self.timestep_list: list[int | None] = [None] * self.solver_order
        self.lower_order_nums = 0
        self.last_sample: mx.array | None = None
        self._step_index: int | None = None
        self._begin_index: int | None = None
        self.this_order = 1

    def set_timesteps(
        self,
        num_inference_steps: int,
        shift: float | None = None,
    ) -> None:
        s_val = self.shift if shift is None else float(shift)
        sigmas = np.linspace(self.sigma_max, self.sigma_min, num_inference_steps + 1).copy()[:-1]
        sigmas = s_val * sigmas / (1.0 + (s_val - 1.0) * sigmas)

        if self.final_sigmas_type == "zero":
            sigma_last = 0.0
        else:
            raise ValueError(f"Unsupported final_sigmas_type: {self.final_sigmas_type!r}")

        timesteps = (sigmas * self.num_train_timesteps).astype(np.int64)
        self.sigmas = np.concatenate([sigmas, [sigma_last]]).astype(np.float32)
        self.timesteps = timesteps
        self.num_inference_steps = int(len(timesteps))

        self.model_outputs = [None] * self.solver_order
        self.timestep_list = [None] * self.solver_order
        self.lower_order_nums = 0
        self.last_sample = None
        self._step_index = None
        self._begin_index = None

    @staticmethod
    def _sigma_to_alpha_sigma_t(sigma: float) -> tuple[float, float]:
        return 1.0 - sigma, sigma

    def _init_step_index(self, timestep: int) -> None:
        if self._begin_index is not None:
            self._step_index = self._begin_index
            return
        indices = np.nonzero(self.timesteps == int(timestep))[0]
        pos = 1 if len(indices) > 1 else 0
        self._step_index = int(indices[pos])

    def _convert_model_output(self, model_output: mx.array, sample: mx.array) -> mx.array:
        assert self._step_index is not None
        sigma_t = float(self.sigmas[self._step_index])
        if self.predict_x0:
            return sample - sigma_t * model_output
        return sample - (1.0 - sigma_t) * model_output

    def _uni_p_bh_update(self, sample: mx.array, order: int) -> mx.array:
        assert self._step_index is not None
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = sample

        sigma_t = float(self.sigmas[self._step_index + 1])
        sigma_s0 = float(self.sigmas[self._step_index])
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)

        with np.errstate(divide="ignore", invalid="ignore"):
            lambda_t = math.log(alpha_t) - (math.log(sigma_t) if sigma_t > 0.0 else -math.inf)
            lambda_s0 = math.log(alpha_s0) - math.log(sigma_s0)
            h = lambda_t - lambda_s0

            rks: list[float] = []
            d1s: list[mx.array] = []
            for i in range(1, order):
                si = self._step_index - i
                mi = self.model_outputs[-(i + 1)]
                assert mi is not None
                alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(float(self.sigmas[si]))
                lambda_si = math.log(alpha_si) - math.log(sigma_si)
                rk = (lambda_si - lambda_s0) / h
                rks.append(rk)
                d1s.append((mi - m0) / rk)

            rks.append(1.0)
            rks_np = np.array(rks, dtype=np.float64)

            hh = -h if self.predict_x0 else h
            h_phi_1 = math.expm1(hh)
            h_phi_k = h_phi_1 / hh - 1.0 if math.isfinite(hh) else -1.0
            b_h = hh if self.solver_type == "bh1" else math.expm1(hh)

            r_rows = []
            b_vec = []
            factorial_i = 1
            for i in range(1, order + 1):
                r_rows.append(np.power(rks_np, i - 1))
                b_vec.append(h_phi_k * factorial_i / b_h)
                factorial_i *= i + 1
                h_phi_k = (h_phi_k / hh - 1.0 / factorial_i) if math.isfinite(hh) else (-1.0 / factorial_i)

        if d1s:
            if order == 2:
                rhos_p = np.array([0.5], dtype=np.float32)
            else:
                r_mat = np.stack(r_rows, axis=0)[:-1, :-1]
                rhos_p = np.linalg.solve(r_mat, np.array(b_vec[:-1], dtype=np.float64)).astype(np.float32)
            pred_res = mx.zeros_like(m0)
            for rho, d1 in zip(rhos_p.tolist(), d1s):
                pred_res = pred_res + float(rho) * d1
        else:
            pred_res = None

        if self.predict_x0:
            x_t_ = (sigma_t / sigma_s0) * x - (alpha_t * h_phi_1) * m0
            x_t = x_t_ if pred_res is None else (x_t_ - (alpha_t * b_h) * pred_res)
        else:
            x_t_ = (alpha_t / alpha_s0) * x - (sigma_t * h_phi_1) * m0
            x_t = x_t_ if pred_res is None else (x_t_ - (sigma_t * b_h) * pred_res)

        return x_t.astype(x.dtype)

    def _uni_c_bh_update(
        self,
        this_model_output: mx.array,
        last_sample: mx.array,
        this_sample: mx.array,
        order: int,
    ) -> mx.array:
        assert self._step_index is not None
        m0 = self.model_outputs[-1]
        assert m0 is not None
        x = last_sample

        sigma_t = float(self.sigmas[self._step_index])
        sigma_s0 = float(self.sigmas[self._step_index - 1])
        alpha_t, sigma_t = self._sigma_to_alpha_sigma_t(sigma_t)
        alpha_s0, sigma_s0 = self._sigma_to_alpha_sigma_t(sigma_s0)

        lambda_t = math.log(alpha_t) - math.log(sigma_t)
        lambda_s0 = math.log(alpha_s0) - math.log(sigma_s0)
        h = lambda_t - lambda_s0

        rks: list[float] = []
        d1s: list[mx.array] = []
        for i in range(1, order):
            si = self._step_index - (i + 1)
            mi = self.model_outputs[-(i + 1)]
            assert mi is not None
            alpha_si, sigma_si = self._sigma_to_alpha_sigma_t(float(self.sigmas[si]))
            lambda_si = math.log(alpha_si) - math.log(sigma_si)
            rk = (lambda_si - lambda_s0) / h
            rks.append(rk)
            d1s.append((mi - m0) / rk)

        rks.append(1.0)
        rks_np = np.array(rks, dtype=np.float64)

        hh = -h if self.predict_x0 else h
        h_phi_1 = math.expm1(hh)
        h_phi_k = h_phi_1 / hh - 1.0
        b_h = hh if self.solver_type == "bh1" else math.expm1(hh)

        r_rows = []
        b_vec = []
        factorial_i = 1
        for i in range(1, order + 1):
            r_rows.append(np.power(rks_np, i - 1))
            b_vec.append(h_phi_k * factorial_i / b_h)
            factorial_i *= i + 1
            h_phi_k = h_phi_k / hh - 1.0 / factorial_i

        if order == 1:
            rhos_c = np.array([0.5], dtype=np.float32)
        else:
            r_mat = np.stack(r_rows, axis=0)
            rhos_c = np.linalg.solve(r_mat, np.array(b_vec, dtype=np.float64)).astype(np.float32)

        corr_res = mx.zeros_like(m0)
        for rho, d1 in zip(rhos_c[:-1].tolist(), d1s):
            corr_res = corr_res + float(rho) * d1
        d1_t = this_model_output - m0
        total_corr = corr_res + float(rhos_c[-1]) * d1_t

        if self.predict_x0:
            x_t_ = (sigma_t / sigma_s0) * x - (alpha_t * h_phi_1) * m0
            x_t = x_t_ - (alpha_t * b_h) * total_corr
        else:
            x_t_ = (alpha_t / alpha_s0) * x - (sigma_t * h_phi_1) * m0
            x_t = x_t_ - (sigma_t * b_h) * total_corr
        return x_t.astype(x.dtype)

    def step(
        self,
        model_output: mx.array,
        timestep: int,
        sample: mx.array,
    ) -> mx.array:
        if self.num_inference_steps is None:
            raise ValueError("Must call set_timesteps() before step()")
        if self._step_index is None:
            self._init_step_index(int(timestep))
        assert self._step_index is not None

        use_corrector = (
            self._step_index > 0
            and (self._step_index - 1) not in self.disable_corrector
            and self.last_sample is not None
        )

        model_output_convert = self._convert_model_output(model_output, sample)
        if use_corrector:
            assert self.last_sample is not None
            sample = self._uni_c_bh_update(
                this_model_output=model_output_convert,
                last_sample=self.last_sample,
                this_sample=sample,
                order=self.this_order,
            )

        for i in range(self.solver_order - 1):
            self.model_outputs[i] = self.model_outputs[i + 1]
            self.timestep_list[i] = self.timestep_list[i + 1]

        self.model_outputs[-1] = model_output_convert
        self.timestep_list[-1] = int(timestep)

        if self.lower_order_final:
            this_order = min(self.solver_order, len(self.timesteps) - self._step_index)
        else:
            this_order = self.solver_order

        self.this_order = min(this_order, self.lower_order_nums + 1)
        self.last_sample = sample
        prev_sample = self._uni_p_bh_update(sample=sample, order=self.this_order)

        if self.lower_order_nums < self.solver_order:
            self.lower_order_nums += 1
        self._step_index += 1
        return prev_sample


def _linear_interp_axis(x: mx.array, axis: int, out_size: int) -> mx.array:
    """Separable 1D linear interpolation with ``align_corners=True``."""
    in_size = x.shape[axis]
    if in_size == out_size:
        return x
    if out_size == 1:
        slices = [slice(None)] * x.ndim
        slices[axis] = slice(0, 1)
        return x[tuple(slices)]

    pos = (
        mx.arange(out_size, dtype=mx.float32) * (float(in_size - 1) / float(out_size - 1))
        if in_size > 1
        else mx.zeros((out_size,), dtype=mx.float32)
    )
    i0 = mx.floor(pos).astype(mx.int32)
    i1 = mx.minimum(i0 + 1, in_size - 1)
    w1 = pos - i0.astype(mx.float32)
    w0 = 1.0 - w1

    shape = [1] * x.ndim
    shape[axis] = out_size
    w0 = w0.reshape(shape)
    w1 = w1.reshape(shape)

    x0 = mx.take(x, i0, axis=axis).astype(mx.float32)
    x1 = mx.take(x, i1, axis=axis).astype(mx.float32)
    return (w0 * x0 + w1 * x1).astype(x.dtype)


def trilinear_upsample_latents(
    latent_video: mx.array,  # [B, C, T, H, W]
    target_t: int,
    target_h: int,
    target_w: int,
) -> mx.array:
    """Match ``torch.nn.functional.interpolate(..., mode='trilinear', align_corners=True)``."""
    out = _linear_interp_axis(latent_video, axis=2, out_size=target_t)
    out = _linear_interp_axis(out, axis=3, out_size=target_h)
    out = _linear_interp_axis(out, axis=4, out_size=target_w)
    return out


def mix_refiner_initial_noise(
    latent_video: mx.array,
    sigmas: mx.array,
    noise_value: int,
    noise: mx.array | None = None,
) -> mx.array:
    """Apply initial ZeroSNRDDPM noise mixing: ``x * sigma + eps * sqrt(1 - sigma^2)``."""
    if noise_value == 0:
        return latent_video
    sigma = float(sigmas[int(noise_value)].item())
    if noise is None:
        noise = mx.random.normal(latent_video.shape, dtype=mx.float32).astype(latent_video.dtype)
    return latent_video * sigma + noise * math.sqrt(max(0.0, 1.0 - sigma * sigma))


def refine_latents(
    model: Magi2RefinerModel,
    cfg: Magi2RefinerConfig,
    preview_latent_video: mx.array,  # [1, C_v, T_prev, H_prev, W_prev]
    context: mx.array,  # [1, L_txt, C_txt]
    context_null: mx.array,  # [1, L_null, C_txt]
    refiner_width: int,
    refiner_height: int,
    *,
    latent_audio: mx.array | None = None,
    initial_noise: mx.array | None = None,
    steps: int | None = None,
    shift: float | None = None,
    noise_value: int | None = None,
    target_t: int | None = None,
    chunk_blocks: int = 16,
    mlp_chunk_tokens: int = 16384,
) -> tuple[mx.array, mx.array]:
    """Run the 5-step MAGI-2 Refiner denoising loop in MLX.

    Mirrors ``Magi2InferenceEngine.evaluate_magi2_refiner_with_latent``
    (``inference_engine.py:702-838``). When ``target_t`` is ``None``, defaults to
    ``preview_latent_video.shape[2] * 2 - 1`` (upsampling 12.5fps preview latents
    to 25fps); pass ``target_t=preview_latent_video.shape[2]`` when refining
    already-25fps encoded video latents.
    """
    num_steps = cfg.steps if steps is None else int(steps)
    shift_val = cfg.shift if shift is None else float(shift)
    n_val = cfg.noise_value if noise_value is None else int(noise_value)

    lat_h = (refiner_height // cfg.vae_stride[1] // cfg.refiner_patch_size[1]) * cfg.refiner_patch_size[1]
    lat_w = (refiner_width // cfg.vae_stride[2] // cfg.refiner_patch_size[2]) * cfg.refiner_patch_size[2]
    resolved_t = preview_latent_video.shape[2] * 2 - 1 if target_t is None else int(target_t)

    if (resolved_t, lat_h, lat_w) == tuple(int(d) for d in preview_latent_video.shape[2:]):
        latent_video = preview_latent_video.astype(mx.float32)
    else:
        latent_video = trilinear_upsample_latents(
            preview_latent_video, resolved_t, lat_h, lat_w
        ).astype(mx.float32)
    sigmas = ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True)
    latent_video = mix_refiner_initial_noise(latent_video, sigmas, n_val, noise=initial_noise)

    audio_noise_scale = cfg.audio_noise_scale
    if audio_noise_scale < 0 or latent_audio is None:
        audio_latent = mx.zeros((1, 0, cfg.audio_in_channels), dtype=mx.float32)
    elif latent_audio.shape[1] > 0 and audio_noise_scale > 0:
        a_noise = mx.random.normal(latent_audio.shape, dtype=mx.float32)
        audio_latent = a_noise * audio_noise_scale + latent_audio.astype(mx.float32) * (1.0 - audio_noise_scale)
    else:
        audio_latent = latent_audio.astype(mx.float32)

    ref_audio_feat = mx.zeros((1, 0, cfg.audio_in_channels), dtype=mx.float32)
    video_scheduler = FlowUniPCMultistepScheduler()
    video_scheduler.set_timesteps(num_steps, shift=shift_val)
    audio_scheduler = FlowUniPCMultistepScheduler()
    audio_scheduler.set_timesteps(num_steps, shift=shift_val)

    video_cfg = cfg.video_txt_guidance_scale
    audio_cfg = cfg.audio_txt_guidance_scale
    use_uncond_only = video_cfg == 0.0

    def _forward_one(txt: mx.array, v_lat: mx.array, a_lat: mx.array) -> tuple[mx.array, mx.array]:
        packed = pack_refiner_inputs(
            v_lat,
            txt,
            cfg,
            audio_latent=a_lat,
            ref_audio_feat=ref_audio_feat,
        )
        out = model(
            packed.x,
            packed.coords_mapping,
            packed.modality_mapping,
            local_attn_handler=packed.local_attn_handler,
            chunk_blocks=chunk_blocks,
            mlp_chunk_tokens=mlp_chunk_tokens,
        )
        return unpack_refiner_outputs(out, packed)

    import time as _time

    timesteps_list = video_scheduler.timesteps.tolist()
    for step_i, t in enumerate(timesteps_list):
        ts0 = _time.perf_counter()
        if use_uncond_only:
            v_pred, a_pred = _forward_one(context_null, latent_video, audio_latent)
            mx.eval(v_pred, a_pred)
        else:
            v_cond, a_cond = _forward_one(context, latent_video, audio_latent)
            mx.eval(v_cond, a_cond)
            v_uncond, a_uncond = _forward_one(context_null, latent_video, audio_latent)
            mx.eval(v_uncond, a_uncond)
            v_pred = v_uncond + video_cfg * (v_cond - v_uncond)
            a_pred = a_uncond + audio_cfg * (a_cond - a_uncond)

        latent_video = video_scheduler.step(v_pred, t, latent_video)
        if a_pred.size > 0 and audio_noise_scale > 0:
            audio_latent = audio_scheduler.step(a_pred, t, audio_latent)
        mx.eval(latent_video, audio_latent)
        dt = _time.perf_counter() - ts0
        peak_gib = mx.get_peak_memory() / float(1 << 30)
        print(
            f"[refiner] step {step_i + 1}/{num_steps} t={t} dt={dt:.1f}s peak={peak_gib:.2f} GiB",
            flush=True,
        )

    return latent_video, audio_latent
