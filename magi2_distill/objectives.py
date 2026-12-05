# Copyright (c) 2026 SandAI / MAGI-2 Distillation Lab.
# Apache-2.0.
"""Distillation objectives for MAGI-2: CFG teacher, zero-JVP rCM, DMD2, and Audio RMS.

Design constraints:
- Never calls ``torch.func.jvp`` so upstream ``MoEFunction`` custom autograd
  works cleanly without a forward-mode JVP rule.
- Shares one frozen base model in memory across teacher (``active_slot=None``),
  ``"student"``, and ``"critic"`` via ``MultiSlotLoRAParametrization``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ema import EMALoRATracker
from .lora_fixed import MultiSlotLoRAParametrization, use_lora_slot

ForwardFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]


@dataclass(frozen=True)
class CFGTeacherConfig:
    video_cfg: float = 5.0
    video_cfg_rescale: float = 0.35
    audio_cfg: float = 7.0
    audio_cfg_rescale: float = 0.0


def make_velocity_fn(model: nn.Module, data_proxy=None) -> ForwardFn:
    """Wrap either an upstream ``(model, data_proxy)`` pair or a direct mock model."""
    if data_proxy is not None:
        from inference.train.batch import predict_velocity  # type: ignore

        def _upstream_forward(
            video_t: torch.Tensor,
            audio_t: torch.Tensor,
            context: torch.Tensor,
            sigma: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return predict_velocity(model, data_proxy, video_t, audio_t, context, sigma)

        return _upstream_forward

    def _direct_forward(
        video_t: torch.Tensor,
        audio_t: torch.Tensor,
        context: torch.Tensor,
        sigma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        v_vid, v_aud = model(video_t, audio_t, context, sigma)
        return v_vid.float(), v_aud.float()

    return _direct_forward


def _cfg_rescale_dims(tensor: torch.Tensor) -> tuple[int, ...]:
    """Spatial/sequence dims for per-channel std calculation (matches sampler.py)."""
    if tensor.ndim <= 1:
        return ()
    if tensor.ndim in (2, 3):
        return (1,)
    return tuple(range(2, tensor.ndim))


def apply_cfg_rescale(
    pos: torch.Tensor,
    cfg: torch.Tensor,
    cfg_rescale: float,
) -> torch.Tensor:
    """Per-channel standard-deviation rescaling matching upstream ``sampler.py``."""
    if cfg_rescale <= 0.0 or cfg.numel() == 0:
        return cfg
    dims = _cfg_rescale_dims(cfg)
    if not dims:
        return cfg
    pos_std = pos.float().std(dim=dims, keepdim=True, unbiased=False)
    cfg_std = cfg.float().std(dim=dims, keepdim=True, unbiased=False).clamp_min(1e-6)
    factor = cfg_rescale * (pos_std / cfg_std) + (1.0 - cfg_rescale)
    return cfg * factor.to(device=cfg.device, dtype=cfg.dtype)


@torch.no_grad()
def compute_cfg_teacher_velocity(
    forward_fn: ForwardFn,
    adapters: dict[str, MultiSlotLoRAParametrization],
    video_t: torch.Tensor,
    audio_t: torch.Tensor,
    cond_context: torch.Tensor,
    uncond_context: torch.Tensor,
    sigma: torch.Tensor,
    cfg_config: CFGTeacherConfig = CFGTeacherConfig(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate frozen base teacher (``active_slot=None``) with video/audio CFG."""
    with use_lora_slot(adapters, None):
        v_cond_v, v_cond_a = forward_fn(video_t, audio_t, cond_context, sigma)
        if cfg_config.video_cfg == 1.0 and cfg_config.audio_cfg == 1.0:
            return v_cond_v.float(), v_cond_a.float()
        v_uncond_v, v_uncond_a = forward_fn(video_t, audio_t, uncond_context, sigma)

    v_cfg_v = v_uncond_v.float() + cfg_config.video_cfg * (
        v_cond_v.float() - v_uncond_v.float()
    )
    v_cfg_v = apply_cfg_rescale(v_cond_v.float(), v_cfg_v, cfg_config.video_cfg_rescale)

    if audio_t.numel() > 0:
        v_cfg_a = v_uncond_a.float() + cfg_config.audio_cfg * (
            v_cond_a.float() - v_uncond_a.float()
        )
        v_cfg_a = apply_cfg_rescale(
            v_cond_a.float(), v_cfg_a, cfg_config.audio_cfg_rescale
        )
    else:
        v_cfg_a = v_cond_a.float()
    return v_cfg_v, v_cfg_a


def pseudo_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    c: float = 1e-3,
) -> torch.Tensor:
    """Smooth Pseudo-Huber loss ``sqrt((pred - target)^2 + c^2) - c``."""
    diff = pred.float() - target.float()
    return torch.mean(torch.sqrt(diff * diff + c * c) - c)


def audio_rms_loss(
    x0_hat_audio: torch.Tensor,
    x0_audio: torch.Tensor,
    per_channel_weight: float = 0.5,
) -> torch.Tensor:
    """Explicit audio latent std matching: sample-level L1 + per-channel std L1."""
    if x0_audio.numel() == 0 or x0_hat_audio.numel() == 0:
        return torch.zeros((), device=x0_hat_audio.device, dtype=torch.float32)
    hat = x0_hat_audio.float()
    ref = x0_audio.float()
    sample_dims = tuple(range(1, hat.ndim))
    sample_std_hat = hat.std(dim=sample_dims, unbiased=False)
    sample_std_ref = ref.std(dim=sample_dims, unbiased=False)
    loss = F.l1_loss(sample_std_hat, sample_std_ref)
    if per_channel_weight > 0.0 and hat.ndim >= 3:
        chan_std_hat = hat.std(dim=1, unbiased=False)
        chan_std_ref = ref.std(dim=1, unbiased=False)
        loss = loss + per_channel_weight * F.l1_loss(chan_std_hat, chan_std_ref)
    return loss


class AudioRMSLoss(nn.Module):
    """Module wrapper for explicit audio RMS/std preservation during distillation."""

    def __init__(self, per_channel_weight: float = 0.5) -> None:
        super().__init__()
        self.per_channel_weight = float(per_channel_weight)

    def forward(self, x0_hat_audio: torch.Tensor, x0_audio: torch.Tensor) -> torch.Tensor:
        return audio_rms_loss(
            x0_hat_audio, x0_audio, per_channel_weight=self.per_channel_weight
        )


def compute_audio_rms_rel_diff(
    pred_audio: torch.Tensor,
    ref_audio: torch.Tensor,
    eps: float = 1e-8,
) -> float:
    """Signed relative RMS difference ``(rms(pred) - rms(ref)) / rms(ref)``."""
    ref_rms = float(torch.sqrt(torch.mean(ref_audio.float() ** 2) + eps).item())
    pred_rms = float(torch.sqrt(torch.mean(pred_audio.float() ** 2) + eps).item())
    return (pred_rms - ref_rms) / max(ref_rms, eps)


def check_audio_rms_gate(
    pred_audio: torch.Tensor | Iterable[torch.Tensor],
    ref_audio: torch.Tensor | Iterable[torch.Tensor],
    max_rel_diff: float = 0.02,
) -> tuple[bool, float]:
    """Check ``|audio_rms_rel_diff| <= 2.0%`` on a tensor or sequence of clips."""
    if isinstance(pred_audio, torch.Tensor) and isinstance(ref_audio, torch.Tensor):
        rel = compute_audio_rms_rel_diff(pred_audio, ref_audio)
        return abs(rel) <= max_rel_diff, rel

    worst_rel = 0.0
    passed = True
    for p, r in zip(pred_audio, ref_audio):
        if r.numel() == 0:
            continue
        rel = compute_audio_rms_rel_diff(p, r)
        if abs(rel) > abs(worst_rel):
            worst_rel = rel
        if abs(rel) > max_rel_diff:
            passed = False
    return passed, worst_rel


def _noise_inputs(
    video0: torch.Tensor,
    audio0: torch.Tensor,
    sigma: torch.Tensor,
    noise_video: torch.Tensor | None,
    noise_audio: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    nv = torch.randn_like(video0) if noise_video is None else noise_video
    na = torch.randn_like(audio0) if noise_audio is None else noise_audio
    s = sigma.to(device=video0.device, dtype=torch.float32)
    video_t = ((1.0 - s) * video0.float() + s * nv.float()).to(video0.dtype)
    audio_t = ((1.0 - s) * audio0.float() + s * na.float()).to(audio0.dtype)
    return video_t, audio_t, nv, na


def rcm_consistency_loss(
    forward_fn: ForwardFn,
    adapters: dict[str, MultiSlotLoRAParametrization],
    video0: torch.Tensor,
    audio0: torch.Tensor,
    cond_context: torch.Tensor,
    uncond_context: torch.Tensor,
    sigma_t: torch.Tensor,
    sigma_r: torch.Tensor | None = None,
    dt: float = 0.1,
    noise_video: torch.Tensor | None = None,
    noise_audio: torch.Tensor | None = None,
    teacher_cfg: CFGTeacherConfig = CFGTeacherConfig(),
    ema_tracker: EMALoRATracker | None = None,
    audio_weight: float = 1.0,
    audio_rms_weight: float = 0.5,
    fd_weight: float = 0.1,
    fd_eps: float = 0.02,
    huber_c: float = 1e-3,
    student_slot: str = "student",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Zero-JVP discrete-interval MeanFlow / finite-difference rCM consistency loss."""
    s_t = sigma_t.to(device=video0.device, dtype=torch.float32).clamp(1e-3, 0.999)
    s_r = (
        (s_t - dt).clamp_min(0.0)
        if sigma_r is None
        else sigma_r.to(device=video0.device, dtype=torch.float32).clamp(0.0, float(s_t.item()))
    )
    video_t, audio_t, _, _ = _noise_inputs(video0, audio0, s_t, noise_video, noise_audio)
    has_audio = audio0.numel() > 0 and audio_weight > 0.0

    with torch.no_grad():
        v_cfg_v, v_cfg_a = compute_cfg_teacher_velocity(
            forward_fn,
            adapters,
            video_t,
            audio_t,
            cond_context,
            uncond_context,
            s_t,
            cfg_config=teacher_cfg,
        )
        ds = s_t - s_r
        video_r = (video_t.float() - ds * v_cfg_v).to(video0.dtype)
        audio_r = (audio_t.float() - ds * v_cfg_a).to(audio0.dtype) if has_audio else audio_t

        if float(s_r.item()) > 1e-6:
            with use_lora_slot(adapters, student_slot):
                if ema_tracker is not None:
                    with ema_tracker.apply_shadow():
                        v_r_v, v_r_a = forward_fn(video_r, audio_r, cond_context, s_r)
                else:
                    v_r_v, v_r_a = forward_fn(video_r, audio_r, cond_context, s_r)
            x0_target_v = video_r.float() - s_r * v_r_v.float()
            x0_target_a = audio_r.float() - s_r * v_r_a.float() if has_audio else audio_r.float()
        else:
            x0_target_v = video_r.float()
            x0_target_a = audio_r.float()

        v_mf_target_v = (video_t.float() - x0_target_v) / s_t.clamp_min(1e-4)
        v_mf_target_a = (
            (audio_t.float() - x0_target_a) / s_t.clamp_min(1e-4)
            if has_audio
            else audio_t.float()
        )

        # Optional finite-difference tangent consistency target (zero torch.func.jvp)
        use_fd = fd_weight > 0.0 and float(s_t.item()) > fd_eps
        if use_fd:
            s_h = (s_t - fd_eps).clamp_min(0.0)
            dh = s_t - s_h
            video_h = (video_t.float() - dh * v_cfg_v).to(video0.dtype)
            audio_h = (audio_t.float() - dh * v_cfg_a).to(audio0.dtype) if has_audio else audio_t
            with use_lora_slot(adapters, student_slot):
                v_h_v, v_h_a = forward_fn(video_h, audio_h, cond_context, s_h)
            x0_fd_v = video_h.float() - s_h * v_h_v.float()
            x0_fd_a = audio_h.float() - s_h * v_h_a.float() if has_audio else audio_h.float()

    with use_lora_slot(adapters, student_slot):
        v_stu_v, v_stu_a = forward_fn(video_t, audio_t, cond_context, s_t)

    x0_hat_v = video_t.float() - s_t * v_stu_v.float()
    loss_v = pseudo_huber_loss(v_stu_v, v_mf_target_v, c=huber_c)
    if use_fd:
        loss_v = loss_v + fd_weight * pseudo_huber_loss(x0_hat_v, x0_fd_v, c=huber_c)

    metrics: dict[str, float] = {"rcm_video_loss": float(loss_v.detach().item())}
    total_loss = loss_v

    if has_audio:
        x0_hat_a = audio_t.float() - s_t * v_stu_a.float()
        loss_a = pseudo_huber_loss(v_stu_a, v_mf_target_a, c=huber_c)
        if use_fd:
            loss_a = loss_a + fd_weight * pseudo_huber_loss(x0_hat_a, x0_fd_a, c=huber_c)
        rms_reg = audio_rms_loss(x0_hat_a, audio0)
        total_loss = total_loss + audio_weight * loss_a + audio_rms_weight * rms_reg
        metrics["rcm_audio_loss"] = float(loss_a.detach().item())
        metrics["audio_rms_loss"] = float(rms_reg.detach().item())
        metrics["audio_rms_rel_diff"] = compute_audio_rms_rel_diff(x0_hat_a.detach(), audio0)
    else:
        metrics["rcm_audio_loss"] = float("nan")
        metrics["audio_rms_loss"] = 0.0
        metrics["audio_rms_rel_diff"] = 0.0

    metrics["total_loss"] = float(total_loss.detach().item())
    return total_loss, metrics


def dmd2_critic_loss(
    forward_fn: ForwardFn,
    adapters: dict[str, MultiSlotLoRAParametrization],
    video0: torch.Tensor,
    audio0: torch.Tensor,
    cond_context: torch.Tensor,
    sigma_gen: torch.Tensor,
    sigma_critic: torch.Tensor,
    noise_gen_v: torch.Tensor | None = None,
    noise_gen_a: torch.Tensor | None = None,
    noise_critic_v: torch.Tensor | None = None,
    noise_critic_a: torch.Tensor | None = None,
    audio_weight: float = 1.0,
    student_slot: str = "student",
    critic_slot: str = "critic",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fake-score denoising regression loss updating only the ``critic`` LoRA slot."""
    s_g = sigma_gen.to(device=video0.device, dtype=torch.float32).clamp(1e-3, 0.999)
    s_c = sigma_critic.to(device=video0.device, dtype=torch.float32).clamp(1e-3, 0.999)
    video_t, audio_t, _, _ = _noise_inputs(video0, audio0, s_g, noise_gen_v, noise_gen_a)
    has_audio = audio0.numel() > 0 and audio_weight > 0.0

    with torch.no_grad():
        with use_lora_slot(adapters, student_slot):
            v_stu_v, v_stu_a = forward_fn(video_t, audio_t, cond_context, s_g)
        x0_fake_v = video_t.float() - s_g * v_stu_v.float()
        x0_fake_a = audio_t.float() - s_g * v_stu_a.float() if has_audio else audio0.float()

        eps_v = torch.randn_like(x0_fake_v) if noise_critic_v is None else noise_critic_v.float()
        eps_a = torch.randn_like(x0_fake_a) if noise_critic_a is None else noise_critic_a.float()
        video_c = ((1.0 - s_c) * x0_fake_v + s_c * eps_v).to(video0.dtype)
        audio_c = ((1.0 - s_c) * x0_fake_a + s_c * eps_a).to(audio0.dtype) if has_audio else audio0
        target_v = eps_v - x0_fake_v
        target_a = eps_a - x0_fake_a

    with use_lora_slot(adapters, critic_slot):
        v_crit_v, v_crit_a = forward_fn(video_c, audio_c, cond_context, s_c)

    loss_v = F.mse_loss(v_crit_v.float(), target_v)
    metrics: dict[str, float] = {"critic_video_loss": float(loss_v.detach().item())}
    total_loss = loss_v

    if has_audio:
        loss_a = F.mse_loss(v_crit_a.float(), target_a)
        total_loss = total_loss + audio_weight * loss_a
        metrics["critic_audio_loss"] = float(loss_a.detach().item())
    else:
        metrics["critic_audio_loss"] = float("nan")

    metrics["critic_total_loss"] = float(total_loss.detach().item())
    return total_loss, metrics


def dmd2_generator_loss(
    forward_fn: ForwardFn,
    adapters: dict[str, MultiSlotLoRAParametrization],
    video0: torch.Tensor,
    audio0: torch.Tensor,
    cond_context: torch.Tensor,
    uncond_context: torch.Tensor,
    sigma_gen: torch.Tensor,
    sigma_dmd: torch.Tensor,
    noise_gen_v: torch.Tensor | None = None,
    noise_gen_a: torch.Tensor | None = None,
    noise_dmd_v: torch.Tensor | None = None,
    noise_dmd_a: torch.Tensor | None = None,
    teacher_cfg: CFGTeacherConfig = CFGTeacherConfig(),
    audio_weight: float = 1.0,
    audio_rms_weight: float = 0.5,
    student_slot: str = "student",
    critic_slot: str = "critic",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Distribution-matching generator objective using shared frozen teacher + critic slot."""
    s_g = sigma_gen.to(device=video0.device, dtype=torch.float32).clamp(1e-3, 0.999)
    s_d = sigma_dmd.to(device=video0.device, dtype=torch.float32).clamp(1e-3, 0.999)
    video_t, audio_t, _, _ = _noise_inputs(video0, audio0, s_g, noise_gen_v, noise_gen_a)
    has_audio = audio0.numel() > 0 and audio_weight > 0.0

    with use_lora_slot(adapters, student_slot):
        v_stu_v, v_stu_a = forward_fn(video_t, audio_t, cond_context, s_g)

    x0_gen_v = video_t.float() - s_g * v_stu_v.float()
    x0_gen_a = audio_t.float() - s_g * v_stu_a.float() if has_audio else audio0.float()

    with torch.no_grad():
        eps_v = torch.randn_like(x0_gen_v) if noise_dmd_v is None else noise_dmd_v.float()
        eps_a = torch.randn_like(x0_gen_a) if noise_dmd_a is None else noise_dmd_a.float()
        x0_v_det = x0_gen_v.detach()
        x0_a_det = x0_gen_a.detach()
        video_d = ((1.0 - s_d) * x0_v_det + s_d * eps_v).to(video0.dtype)
        audio_d = ((1.0 - s_d) * x0_a_det + s_d * eps_a).to(audio0.dtype) if has_audio else audio0

        v_real_v, v_real_a = compute_cfg_teacher_velocity(
            forward_fn,
            adapters,
            video_d,
            audio_d,
            cond_context,
            uncond_context,
            s_d,
            cfg_config=teacher_cfg,
        )
        with use_lora_slot(adapters, critic_slot):
            v_fake_v, v_fake_a = forward_fn(video_d, audio_d, cond_context, s_d)

        x0_real_v = video_d.float() - s_d * v_real_v.float()
        x0_fake_v = video_d.float() - s_d * v_fake_v.float()
        norm_v = (x0_v_det - x0_real_v).abs().mean().clamp_min(1e-4)
        grad_v = (x0_fake_v - x0_real_v) / norm_v
        target_v = (x0_v_det - grad_v).detach()

        if has_audio:
            x0_real_a = audio_d.float() - s_d * v_real_a.float()
            x0_fake_a = audio_d.float() - s_d * v_fake_a.float()
            norm_a = (x0_a_det - x0_real_a).abs().mean().clamp_min(1e-4)
            grad_a = (x0_fake_a - x0_real_a) / norm_a
            target_a = (x0_a_det - grad_a).detach()

    loss_v = 0.5 * F.mse_loss(x0_gen_v, target_v)
    metrics: dict[str, float] = {"dmd_video_loss": float(loss_v.detach().item())}
    total_loss = loss_v

    if has_audio:
        loss_a = 0.5 * F.mse_loss(x0_gen_a, target_a)
        rms_reg = audio_rms_loss(x0_gen_a, audio0)
        total_loss = total_loss + audio_weight * loss_a + audio_rms_weight * rms_reg
        metrics["dmd_audio_loss"] = float(loss_a.detach().item())
        metrics["audio_rms_loss"] = float(rms_reg.detach().item())
        metrics["audio_rms_rel_diff"] = compute_audio_rms_rel_diff(x0_gen_a.detach(), audio0)
    else:
        metrics["dmd_audio_loss"] = float("nan")
        metrics["audio_rms_loss"] = 0.0
        metrics["audio_rms_rel_diff"] = 0.0

    metrics["dmd_total_loss"] = float(total_loss.detach().item())
    return total_loss, metrics


def dmd2_critic_loss_from_fake(
    forward_fn: ForwardFn,
    adapters: dict[str, MultiSlotLoRAParametrization],
    x0_fake_v: torch.Tensor,
    x0_fake_a: torch.Tensor,
    cond_context: torch.Tensor,
    sigma_critic: torch.Tensor,
    noise_critic_v: torch.Tensor | None = None,
    noise_critic_a: torch.Tensor | None = None,
    audio_weight: float = 1.0,
    critic_slot: str = "critic",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Fake-score denoising regression reusing precomputed detached ``x0_fake``."""
    s_c = sigma_critic.to(device=x0_fake_v.device, dtype=torch.float32).clamp(1e-3, 0.999)
    has_audio = x0_fake_a.numel() > 0 and audio_weight > 0.0

    with torch.no_grad():
        x0_v = x0_fake_v.detach().float()
        x0_a = x0_fake_a.detach().float()
        eps_v = torch.randn_like(x0_v) if noise_critic_v is None else noise_critic_v.float()
        eps_a = torch.randn_like(x0_a) if noise_critic_a is None else noise_critic_a.float()
        video_c = ((1.0 - s_c) * x0_v + s_c * eps_v).to(x0_fake_v.dtype)
        audio_c = ((1.0 - s_c) * x0_a + s_c * eps_a).to(x0_fake_a.dtype) if has_audio else x0_fake_a
        target_v = eps_v - x0_v
        target_a = eps_a - x0_a

    with use_lora_slot(adapters, critic_slot):
        v_crit_v, v_crit_a = forward_fn(video_c, audio_c, cond_context, s_c)

    loss_v = F.mse_loss(v_crit_v.float(), target_v)
    metrics: dict[str, float] = {"critic_video_loss": float(loss_v.detach().item())}
    total_loss = loss_v

    if has_audio:
        loss_a = F.mse_loss(v_crit_a.float(), target_a)
        total_loss = total_loss + audio_weight * loss_a
        metrics["critic_audio_loss"] = float(loss_a.detach().item())
    else:
        metrics["critic_audio_loss"] = float("nan")

    metrics["critic_total_loss"] = float(total_loss.detach().item())
    return total_loss, metrics


def hybrid_student_loss(
    forward_fn: ForwardFn,
    adapters: dict[str, MultiSlotLoRAParametrization],
    video0: torch.Tensor,
    audio0: torch.Tensor,
    cond_context: torch.Tensor,
    uncond_context: torch.Tensor,
    sigma_t: torch.Tensor,
    sigma_dmd: torch.Tensor | None = None,
    dt: float = 0.1,
    noise_video: torch.Tensor | None = None,
    noise_audio: torch.Tensor | None = None,
    noise_dmd_v: torch.Tensor | None = None,
    noise_dmd_a: torch.Tensor | None = None,
    teacher_cfg: CFGTeacherConfig = CFGTeacherConfig(),
    ema_tracker: EMALoRATracker | None = None,
    audio_weight: float = 1.0,
    audio_rms_weight: float = 0.5,
    fd_weight: float = 0.0,
    fd_eps: float = 0.02,
    huber_c: float = 1e-3,
    rcm_weight: float = 1.0,
    dmd_weight: float = 0.5,
    run_dmd: bool = True,
    student_slot: str = "student",
    critic_slot: str = "critic",
) -> tuple[torch.Tensor, dict[str, float], tuple[torch.Tensor, torch.Tensor]]:
    """Fused single-student-forward hybrid loss (rCM + optional DMD2) returning detached x0_hat."""
    s_t = sigma_t.to(device=video0.device, dtype=torch.float32).clamp(1e-3, 0.999)
    s_r = (s_t - dt).clamp_min(0.0)
    video_t, audio_t, _, _ = _noise_inputs(video0, audio0, s_t, noise_video, noise_audio)
    has_audio = audio0.numel() > 0 and audio_weight > 0.0

    with torch.no_grad():
        v_cfg_v, v_cfg_a = compute_cfg_teacher_velocity(
            forward_fn,
            adapters,
            video_t,
            audio_t,
            cond_context,
            uncond_context,
            s_t,
            cfg_config=teacher_cfg,
        )
        ds = s_t - s_r
        video_r = (video_t.float() - ds * v_cfg_v).to(video0.dtype)
        audio_r = (audio_t.float() - ds * v_cfg_a).to(audio0.dtype) if has_audio else audio_t

        if float(s_r.item()) > 1e-6:
            with use_lora_slot(adapters, student_slot):
                if ema_tracker is not None:
                    with ema_tracker.apply_shadow():
                        v_r_v, v_r_a = forward_fn(video_r, audio_r, cond_context, s_r)
                else:
                    v_r_v, v_r_a = forward_fn(video_r, audio_r, cond_context, s_r)
            x0_target_v = video_r.float() - s_r * v_r_v.float()
            x0_target_a = audio_r.float() - s_r * v_r_a.float() if has_audio else audio_r.float()
        else:
            x0_target_v = video_r.float()
            x0_target_a = audio_r.float()

        v_mf_target_v = (video_t.float() - x0_target_v) / s_t.clamp_min(1e-4)
        v_mf_target_a = (
            (audio_t.float() - x0_target_a) / s_t.clamp_min(1e-4)
            if has_audio
            else audio_t.float()
        )

        use_fd = fd_weight > 0.0 and float(s_t.item()) > fd_eps
        if use_fd:
            s_h = (s_t - fd_eps).clamp_min(0.0)
            dh = s_t - s_h
            video_h = (video_t.float() - dh * v_cfg_v).to(video0.dtype)
            audio_h = (audio_t.float() - dh * v_cfg_a).to(audio0.dtype) if has_audio else audio_t
            with use_lora_slot(adapters, student_slot):
                v_h_v, v_h_a = forward_fn(video_h, audio_h, cond_context, s_h)
            x0_fd_v = video_h.float() - s_h * v_h_v.float()
            x0_fd_a = audio_h.float() - s_h * v_h_a.float() if has_audio else audio_h.float()

    with use_lora_slot(adapters, student_slot):
        v_stu_v, v_stu_a = forward_fn(video_t, audio_t, cond_context, s_t)

    x0_hat_v = video_t.float() - s_t * v_stu_v.float()
    x0_hat_a = audio_t.float() - s_t * v_stu_a.float() if has_audio else audio0.float()

    rcm_v = pseudo_huber_loss(v_stu_v, v_mf_target_v, c=huber_c)
    if use_fd:
        rcm_v = rcm_v + fd_weight * pseudo_huber_loss(x0_hat_v, x0_fd_v, c=huber_c)
    rcm_loss = rcm_v
    metrics: dict[str, float] = {"rcm_video_loss": float(rcm_v.detach().item())}

    if has_audio:
        rcm_a = pseudo_huber_loss(v_stu_a, v_mf_target_a, c=huber_c)
        if use_fd:
            rcm_a = rcm_a + fd_weight * pseudo_huber_loss(x0_hat_a, x0_fd_a, c=huber_c)
        rms_reg = audio_rms_loss(x0_hat_a, audio0)
        rcm_loss = rcm_loss + audio_weight * rcm_a + audio_rms_weight * rms_reg
        metrics["rcm_audio_loss"] = float(rcm_a.detach().item())
        metrics["audio_rms_loss"] = float(rms_reg.detach().item())
        metrics["audio_rms_rel_diff"] = compute_audio_rms_rel_diff(x0_hat_a.detach(), audio0)
    else:
        metrics["rcm_audio_loss"] = float("nan")
        metrics["audio_rms_loss"] = 0.0
        metrics["audio_rms_rel_diff"] = 0.0

    total_loss = rcm_weight * rcm_loss

    if run_dmd and dmd_weight > 0.0:
        s_d = (
            sigma_dmd.to(device=video0.device, dtype=torch.float32).clamp(1e-3, 0.999)
            if sigma_dmd is not None
            else s_t
        )
        with torch.no_grad():
            x0_v_det = x0_hat_v.detach()
            x0_a_det = x0_hat_a.detach()
            eps_v = torch.randn_like(x0_v_det) if noise_dmd_v is None else noise_dmd_v.float()
            eps_a = torch.randn_like(x0_a_det) if noise_dmd_a is None else noise_dmd_a.float()
            video_d = ((1.0 - s_d) * x0_v_det + s_d * eps_v).to(video0.dtype)
            audio_d = ((1.0 - s_d) * x0_a_det + s_d * eps_a).to(audio0.dtype) if has_audio else audio0

            v_real_v, v_real_a = compute_cfg_teacher_velocity(
                forward_fn,
                adapters,
                video_d,
                audio_d,
                cond_context,
                uncond_context,
                s_d,
                cfg_config=teacher_cfg,
            )
            with use_lora_slot(adapters, critic_slot):
                v_fake_v, v_fake_a = forward_fn(video_d, audio_d, cond_context, s_d)

            # KNOWN ISSUE (G2 v1 post-mortem — see README / docs/BENCHMARKS.md):
            # Dividing (x0_fake - x0_real) by mean(|x0_v_det - x0_real_v|) collapses the
            # denominator as the student approaches the CFG teacher, over-amplifying DMD2
            # gradients into severe contrast over-saturation & +63%..+75% audio latent RMS
            # overshoot at scale=1.0. For G2 v2, clamp/replace norm_v/norm_a, use
            # DEFAULT_NEGATIVE_PROMPT for uncond_context, and set audio_cfg_rescale >= 0.5.
            x0_real_v = video_d.float() - s_d * v_real_v.float()
            x0_fake_v = video_d.float() - s_d * v_fake_v.float()
            norm_v = (x0_v_det - x0_real_v).abs().mean().clamp_min(1e-4)
            grad_v = (x0_fake_v - x0_real_v) / norm_v
            target_v = (x0_v_det - grad_v).detach()

            if has_audio:
                x0_real_a = audio_d.float() - s_d * v_real_a.float()
                x0_fake_a = audio_d.float() - s_d * v_fake_a.float()
                norm_a = (x0_a_det - x0_real_a).abs().mean().clamp_min(1e-4)
                grad_a = (x0_fake_a - x0_real_a) / norm_a
                target_a = (x0_a_det - grad_a).detach()

        dmd_v = 0.5 * F.mse_loss(x0_hat_v, target_v)
        dmd_loss = dmd_v
        metrics["dmd_video_loss"] = float(dmd_v.detach().item())
        if has_audio:
            dmd_a = 0.5 * F.mse_loss(x0_hat_a, target_a)
            dmd_loss = dmd_loss + audio_weight * dmd_a
            metrics["dmd_audio_loss"] = float(dmd_a.detach().item())
        else:
            metrics["dmd_audio_loss"] = float("nan")
        metrics["dmd_total_loss"] = float(dmd_loss.detach().item())
        total_loss = total_loss + dmd_weight * dmd_loss

    metrics["total_loss"] = float(total_loss.detach().item())
    return total_loss, metrics, (x0_hat_v.detach(), x0_hat_a.detach())
