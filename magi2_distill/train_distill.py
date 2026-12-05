#!/usr/bin/env python3
# Copyright (c) 2026 SandAI / MAGI-2 Distillation Lab.
# Apache-2.0.
"""Single-H100-80GB few-step distillation entrypoint for MAGI-2 (rCM / DMD2 / Hybrid).

Designed for Colab H100 ``MAGI2_MOE_CPU_OFFLOAD=1`` without modifying ``upstream_ref/``.
Supports ``--dry-run-mock`` on CPU for full local end-to-end verification.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import math
import os
import random
import shutil
import sys
import time
from typing import Any

import torch

if __package__ in (None, ""):
    _PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PKG_PARENT not in sys.path:
        sys.path.insert(0, _PKG_PARENT)

from magi2_distill.ema import EMALoRATracker
from magi2_distill.lora_fixed import (
    MultiSlotLoRAParametrization,
    add_lora,
    enable_native,
    load_adapter,
    save_adapter,
    set_slot_requires_grad,
    slot_parameters,
    use_lora_slot,
)
from magi2_distill.mock_magi2 import MockMagi2Model, make_synthetic_batch
from magi2_distill.objectives import (
    CFGTeacherConfig,
    check_audio_rms_gate,
    dmd2_critic_loss,
    dmd2_critic_loss_from_fake,
    dmd2_generator_loss,
    hybrid_student_loss,
    make_velocity_fn,
    rcm_consistency_loss,
)


def sample_sigma(kind: str, shift: float) -> float:
    """Sample noise level ``sigma`` matching upstream ``scripts/train.py``."""
    if kind == "logit_normal":
        u = 1.0 / (1.0 + math.exp(-random.gauss(0.0, 1.0)))
    else:
        u = random.random()
    u = min(max(u, 1e-3), 0.999)
    return shift * u / (1.0 + (shift - 1.0) * u)


def configure_h100_env() -> None:
    """Set single-H100 NVFP4 CPU-offload environment defaults."""
    defaults = {
        "MAGI2_MOE_AUTOGRAD": "1",
        "MAGI2_LAYER_CHECKPOINT": "1",
        "MAGI2_NO_DIST": "1",
        "MAGI2_NO_MAGI_COMPILER": "1",
        "MAGI2_MOE_QUANT": "nvfp4",
        "MAGI2_MOE_CPU_OFFLOAD": "1",
        "MAGI2_MOE_PREFETCH": "1",
        "MAGI2_ATTN_BACKEND": "sdpa",
        "MAGI2_VAE_NO_COMPILE": "1",
        "TORCH_COMPILE_DISABLE": "1",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


@dataclass
class CUBudgetGuard:
    """Hard Colab Compute Unit (CU) abort and validation stagnation guard."""

    max_cu_budget: float = 350.0
    cu_rate: float = 15.0
    initial_cu: float = 0.0
    stagnation_evals: int = 4
    min_delta: float = 1e-4
    best_val_loss: float = float("inf")
    no_improve_count: int = 0

    def cumulative_cu(self, elapsed_seconds: float) -> float:
        return self.initial_cu + (max(0.0, elapsed_seconds) / 3600.0) * self.cu_rate

    def check_budget(self, elapsed_seconds: float) -> tuple[bool, float, str]:
        total_cu = self.cumulative_cu(elapsed_seconds)
        if total_cu >= self.max_cu_budget:
            return (
                True,
                total_cu,
                f"CU budget exceeded ({total_cu:.2f} >= {self.max_cu_budget:.2f})",
            )
        return False, total_cu, ""

    def record_eval(self, val_loss: float, elapsed_seconds: float) -> tuple[bool, float, str]:
        abort, total_cu, reason = self.check_budget(elapsed_seconds)
        if abort:
            return True, total_cu, reason
        if val_loss < self.best_val_loss - self.min_delta:
            self.best_val_loss = val_loss
            self.no_improve_count = 0
        else:
            self.no_improve_count += 1
        if (
            self.stagnation_evals > 0
            and self.no_improve_count >= self.stagnation_evals
            and total_cu >= 0.5 * self.max_cu_budget
        ):
            return (
                True,
                total_cu,
                f"Validation stagnated for {self.no_improve_count} evals at {total_cu:.2f} CU",
            )
        return False, total_cu, ""

    def state_dict(self, elapsed_seconds: float) -> dict[str, Any]:
        return {
            "cumulative_cu": self.cumulative_cu(elapsed_seconds),
            "best_val_loss": self.best_val_loss,
            "no_improve_count": self.no_improve_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.initial_cu = float(state.get("cumulative_cu", self.initial_cu))
        self.best_val_loss = float(state.get("best_val_loss", float("inf")))
        self.no_improve_count = int(state.get("no_improve_count", 0))


@torch.no_grad()
def evaluate_validation(
    forward_fn,
    adapters: dict[str, MultiSlotLoRAParametrization],
    ema_tracker: EMALoRATracker,
    val_samples: list[dict[str, torch.Tensor]],
    device: torch.device,
    eval_sigma: float = 0.5,
) -> dict[str, float]:
    """Evaluate student EMA velocity MSE and AudioRMSDriftGuard on validation clips."""
    if not val_samples:
        return {"val_loss": float("nan"), "val_audio_rms_rel_diff": 0.0, "val_audio_rms_pass": 1.0}

    losses: list[float] = []
    pred_audios: list[torch.Tensor] = []
    ref_audios: list[torch.Tensor] = []
    sigma = torch.tensor(eval_sigma, device=device, dtype=torch.float32)

    with torch.no_grad():
        for idx, s in enumerate(val_samples):
            v0 = s["video"].to(device)
            a0 = s["audio"].to(device)
            ctx = s["text"].to(device)
            if v0.ndim == 4:
                v0 = v0.unsqueeze(0)
            if a0.ndim == 2:
                a0 = a0.unsqueeze(0)
            if ctx.ndim == 2:
                ctx = ctx.unsqueeze(0)
            g = torch.Generator(device="cpu").manual_seed(10_000 + idx)
            nv = torch.randn(v0.shape, generator=g, dtype=torch.float32).to(device)
            na = torch.randn(a0.shape, generator=g, dtype=torch.float32).to(device)
            vt = ((1.0 - sigma) * v0.float() + sigma * nv).to(v0.dtype)
            at = ((1.0 - sigma) * a0.float() + sigma * na).to(a0.dtype)
            with ema_tracker.apply_shadow(), use_lora_slot(adapters, "student"):
                pv, pa = forward_fn(vt, at, ctx, sigma)
            x0_hat_v = vt.float() - sigma * pv.float()
            loss_v = torch.mean((x0_hat_v - v0.float()) ** 2)
            if a0.numel() > 0:
                x0_hat_a = at.float() - sigma * pa.float()
                loss_a = torch.mean((x0_hat_a - a0.float()) ** 2)
                losses.append(float((loss_v + loss_a).item()))
                pred_audios.append(x0_hat_a.detach().cpu())
                ref_audios.append(a0.detach().float().cpu())
            else:
                losses.append(float(loss_v.item()))

    rms_pass, worst_rel = check_audio_rms_gate(pred_audios, ref_audios, max_rel_diff=0.05)
    return {
        "val_loss": sum(losses) / max(1, len(losses)),
        "val_audio_rms_rel_diff": worst_rel,
        "val_audio_rms_pass": 1.0 if rms_pass else 0.0,
    }


def _set_native_requires_grad(native: dict[str, torch.nn.Parameter], flag: bool) -> None:
    for p in native.values():
        p.requires_grad_(flag)


def _ensure_batched_sample(s: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v0 = s["video"].to(device)
    a0 = s["audio"].to(device)
    ctx = s["text"].to(device)
    if v0.ndim == 4:
        v0 = v0.unsqueeze(0)
    if a0.ndim == 2:
        a0 = a0.unsqueeze(0)
    if ctx.ndim == 2:
        ctx = ctx.unsqueeze(0)
    return v0, a0, ctx


def run_distill_loop(
    model: torch.nn.Module,
    forward_fn,
    train_samples: list[dict[str, torch.Tensor]],
    val_samples: list[dict[str, torch.Tensor]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Shared distillation loop for both real H100 runs and ``--dry-run-mock``."""
    os.makedirs(args.out, exist_ok=True)
    model.requires_grad_(False)

    need_critic = args.mode in ("dmd2", "hybrid")
    slots = ("student", "critic") if need_critic else ("student",)
    native_groups = [g for g in args.native.split(",") if g]
    layers = None
    if args.layers:
        a, b = args.layers.split(":")
        layers = range(int(a), int(b))

    start_step = 0
    if args.resume:
        meta = load_adapter(model, args.resume, slot="student", slots=slots, active_slot="student")
        from torch.nn.utils import parametrize

        adapters = {
            n: m.parametrizations.weight[0]
            for n, m in model.named_modules()
            if parametrize.is_parametrized(m, "weight")
        }
        critic_ckpt = os.path.join(args.out, "adapter_critic_last.safetensors")
        if need_critic and os.path.isfile(critic_ckpt):
            load_adapter(model, critic_ckpt, slot="critic", slots=slots, active_slot="student")
        native = enable_native(model, native_groups) if native_groups else {}
        start_step = int(meta.get("step", 0))
    else:
        adapters = add_lora(
            model,
            preset=args.lora,
            rank=args.rank,
            alpha=args.alpha,
            layers=layers,
            slots=slots,
            active_slot="student",
        )
        native = enable_native(model, native_groups) if native_groups else {}

    student_lora_params = slot_parameters(adapters, "student")
    native_params = list(native.values())
    if not student_lora_params and not native_params:
        raise ValueError("Nothing to train: no LoRA modules matched and no native groups enabled")

    student_groups = []
    if student_lora_params:
        student_groups.append({"params": student_lora_params, "lr": args.lr})
    if native_params:
        student_groups.append({"params": native_params, "lr": args.native_lr})
    student_opt = torch.optim.AdamW(student_groups, betas=(0.9, 0.99), weight_decay=args.weight_decay)
    base_student_lrs = [g["lr"] for g in student_groups]

    critic_params = slot_parameters(adapters, "critic") if need_critic else []
    critic_opt = (
        torch.optim.AdamW(critic_params, lr=args.critic_lr, betas=(0.9, 0.99), weight_decay=args.weight_decay)
        if need_critic
        else None
    )

    ema_tracker = EMALoRATracker(
        adapters,
        native,
        decay=args.ema_decay,
        slot="student",
    )
    cu_guard = CUBudgetGuard(
        max_cu_budget=args.max_cu_budget,
        cu_rate=args.cu_rate,
        stagnation_evals=args.stagnation_evals,
    )

    state_path = os.path.join(args.out, "train_state.pt")
    if args.resume and os.path.isfile(state_path):
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if int(state.get("step", -1)) == start_step:
            student_opt.load_state_dict(state["student_optimizer"])
            if critic_opt is not None and "critic_optimizer" in state:
                critic_opt.load_state_dict(state["critic_optimizer"])
            if "ema" in state:
                ema_tracker.load_state_dict(state["ema"])
            if "cu_guard" in state:
                cu_guard.load_state_dict(state["cu_guard"])
            random.setstate(state["python_rng"])
            torch.set_rng_state(state["torch_rng"])

    alpha_val = float(args.rank) if args.alpha is None else float(args.alpha)
    meta_base = {
        "rank": args.rank,
        "alpha": alpha_val,
        "preset": args.lora,
        "native": native_groups,
        "router_bias_source": "ema",
        "distill_mode": args.mode,
        "video_cfg": args.video_cfg,
        "video_cfg_rescale": args.video_cfg_rescale,
        "audio_cfg": args.audio_cfg,
        "audio_cfg_rescale": args.audio_cfg_rescale,
    }

    txt_dim = train_samples[0]["text"].shape[-1]
    empty_ctx = torch.zeros(1, 0, txt_dim, dtype=train_samples[0]["text"].dtype, device=device)
    teacher_cfg = CFGTeacherConfig(
        video_cfg=args.video_cfg,
        video_cfg_rescale=args.video_cfg_rescale,
        audio_cfg=args.audio_cfg,
        audio_cfg_rescale=args.audio_cfg_rescale,
    )

    t_start = time.monotonic()
    loss_history: list[float] = []
    step_times: list[float] = []
    max_peak_vram_gib = 0.0
    aborted = False
    abort_reason = ""
    last_val: dict[str, float] = {}
    last_step = start_step

    def _write_run_summary(
        step_done: int,
        aborted_flag: bool,
        abort_msg: str,
        last_val_dict: dict[str, float],
    ) -> tuple[dict[str, Any], str]:
        mean_s = (sum(step_times) / len(step_times)) if step_times else 0.0
        cum_cu = cu_guard.cumulative_cu(time.monotonic() - t_start)
        payload = {
            "steps_completed": step_done,
            "aborted": aborted_flag,
            "abort_reason": abort_msg,
            "final_eval": last_val_dict,
            "cumulative_cu": cum_cu,
            "max_peak_vram_gib": max_peak_vram_gib,
            "mean_step_s": mean_s,
            "loss_tail": loss_history[-10:],
        }
        s_path = os.path.join(args.out, "run_summary.json")
        with open(s_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        os.replace(s_path + ".tmp", s_path)
        return payload, s_path

    def _mirror_to_drive(step: int, tag: str, fnames: list[str]) -> None:
        drive_dir = getattr(args, "drive_sync_dir", "")
        if not drive_dir:
            return
        parent = os.path.dirname(drive_dir.rstrip("/"))
        if not parent or not os.path.isdir(parent):
            return
        try:
            os.makedirs(drive_dir, exist_ok=True)
            for fname in fnames:
                src = os.path.join(args.out, fname)
                if os.path.isfile(src):
                    dst = os.path.join(drive_dir, fname)
                    tmp = dst + ".tmp"
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
            if hasattr(os, "sync"):
                os.sync()
            print(f"[drive-sync] synced tag={tag} step={step} -> {drive_dir}", flush=True)
        except Exception as sync_exc:
            print(f"[drive-sync:warn] failed syncing tag={tag} step={step}: {sync_exc}", flush=True)

    def save_checkpoint(step: int, tag: str) -> None:
        synced_files: list[str] = []
        ema_name = f"adapter_{tag}.safetensors"
        ema_path = os.path.join(args.out, ema_name)
        ema_tracker.export_ema_safetensors(ema_path + ".tmp", {**meta_base, "step": step})
        os.replace(ema_path + ".tmp", ema_path)
        synced_files.append(ema_name)

        stu_name = f"adapter_student_{tag}.safetensors"
        stu_path = os.path.join(args.out, stu_name)
        save_adapter(stu_path + ".tmp", adapters, native, {**meta_base, "step": step}, slot="student")
        os.replace(stu_path + ".tmp", stu_path)
        synced_files.append(stu_name)

        if need_critic:
            crit_name = f"adapter_critic_{tag}.safetensors"
            crit_path = os.path.join(args.out, crit_name)
            save_adapter(crit_path + ".tmp", adapters, {}, {**meta_base, "step": step}, slot="critic")
            os.replace(crit_path + ".tmp", crit_path)
            synced_files.append(crit_name)

        if tag == "last":
            payload = {
                "step": step,
                "student_optimizer": student_opt.state_dict(),
                "ema": ema_tracker.state_dict(),
                "cu_guard": cu_guard.state_dict(time.monotonic() - t_start),
                "python_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
            }
            if critic_opt is not None:
                payload["critic_optimizer"] = critic_opt.state_dict()
            torch.save(payload, state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
            _write_run_summary(step, aborted, abort_reason, last_val)
            synced_files.extend(["train_state.pt", "run_summary.json"])

        _mirror_to_drive(step, tag, synced_files)

    for step in range(start_step, args.steps):
        t_step_start = time.monotonic()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        elapsed = time.monotonic() - t_start
        abort, total_cu, reason = cu_guard.check_budget(elapsed)
        if abort:
            aborted = True
            abort_reason = reason
            save_checkpoint(step, "last")
            print(f"[distill] ABORT at step {step}: {reason}", flush=True)
            break

        lr_scale = min(1.0, (step + 1) / max(1, args.warmup))
        for grp, base_lr in zip(student_opt.param_groups, base_student_lrs):
            grp["lr"] = base_lr * lr_scale

        # Student & Critic updates
        do_dmd = args.mode == "dmd2" or (args.mode == "hybrid" and (step % max(1, args.dmd_every)) == 0)
        critic_loss_val = float("nan")
        if args.mode == "dmd2" and need_critic and critic_opt is not None:
            set_slot_requires_grad(adapters, "student", False)
            set_slot_requires_grad(adapters, "critic", True)
            _set_native_requires_grad(native, False)
            for _ in range(args.critic_steps):
                sample_c = random.choice(train_samples)
                v0_c, a0_c, ctx_c = _ensure_batched_sample(sample_c, device)
                sig_g = torch.tensor(sample_sigma(args.sigma, args.shift), device=device)
                sig_c = torch.tensor(sample_sigma(args.sigma, args.shift), device=device)
                critic_opt.zero_grad(set_to_none=True)
                c_loss, c_metrics = dmd2_critic_loss(
                    forward_fn,
                    adapters,
                    v0_c,
                    a0_c,
                    ctx_c,
                    sig_g,
                    sig_c,
                    audio_weight=args.audio_weight,
                )
                with use_lora_slot(adapters, "critic"):
                    c_loss.backward()
                c_gn = torch.nn.utils.clip_grad_norm_(
                    critic_params, args.clip if args.clip > 0 else float("inf")
                )
                if torch.isfinite(c_gn):
                    critic_opt.step()
                    critic_loss_val = c_metrics["critic_total_loss"]

        # Student update
        set_slot_requires_grad(adapters, "student", True)
        if need_critic:
            set_slot_requires_grad(adapters, "critic", False)
        _set_native_requires_grad(native, True)

        student_opt.zero_grad(set_to_none=True)
        step_loss_accum = 0.0
        step_metrics: dict[str, float] = {}
        last_fake_pair: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None = None
        for _ in range(args.accum):
            s = random.choice(train_samples)
            v0, a0, ctx = _ensure_batched_sample(s, device)
            has_audio = bool(s.get("has_audio", True)) and a0.numel() > 0
            a_w = args.audio_weight if has_audio else 0.0
            a_rms_w = args.audio_rms_weight if has_audio else 0.0
            sig_t = torch.tensor(sample_sigma(args.sigma, args.shift), device=device)

            if args.mode == "rcm":
                loss, m = rcm_consistency_loss(
                    forward_fn,
                    adapters,
                    v0,
                    a0,
                    ctx,
                    empty_ctx,
                    sig_t,
                    dt=args.dt,
                    teacher_cfg=teacher_cfg,
                    ema_tracker=ema_tracker,
                    audio_weight=a_w,
                    audio_rms_weight=a_rms_w,
                    fd_weight=args.fd_weight,
                )
                with use_lora_slot(adapters, "student"):
                    (loss / args.accum).backward()
                step_loss_accum += float(loss.detach().item()) / args.accum
                step_metrics = m
                del loss
            elif args.mode == "dmd2":
                sig_d = torch.tensor(sample_sigma(args.sigma, args.shift), device=device)
                loss, m = dmd2_generator_loss(
                    forward_fn,
                    adapters,
                    v0,
                    a0,
                    ctx,
                    empty_ctx,
                    sig_t,
                    sig_d,
                    teacher_cfg=teacher_cfg,
                    audio_weight=a_w,
                    audio_rms_weight=a_rms_w,
                )
                with use_lora_slot(adapters, "student"):
                    (loss / args.accum).backward()
                step_loss_accum += float(loss.detach().item()) / args.accum
                step_metrics = m
                del loss
            else:  # fused single-forward hybrid
                sig_d = torch.tensor(sample_sigma(args.sigma, args.shift), device=device)
                loss, m, (x0_fake_v, x0_fake_a) = hybrid_student_loss(
                    forward_fn,
                    adapters,
                    v0,
                    a0,
                    ctx,
                    empty_ctx,
                    sig_t,
                    sigma_dmd=sig_d,
                    dt=args.dt,
                    teacher_cfg=teacher_cfg,
                    ema_tracker=ema_tracker,
                    audio_weight=a_w,
                    audio_rms_weight=a_rms_w,
                    fd_weight=args.fd_weight,
                    rcm_weight=args.rcm_weight,
                    dmd_weight=args.dmd_weight,
                    run_dmd=do_dmd,
                )
                with use_lora_slot(adapters, "student"):
                    (loss / args.accum).backward()
                step_loss_accum += float(loss.detach().item()) / args.accum
                step_metrics = m
                last_fake_pair = (x0_fake_v, x0_fake_a, ctx, a_w)
                del loss

        all_student_params = student_lora_params + native_params
        grad_norm = torch.nn.utils.clip_grad_norm_(
            all_student_params, args.clip if args.clip > 0 else float("inf")
        )
        if not torch.isfinite(grad_norm):
            print(f"[distill] step {step + 1}: non-finite gradient, skipped", flush=True)
            continue

        student_opt.step()

        # Hybrid critic update after student step, reusing detached x0_fake on first substep
        if args.mode == "hybrid" and do_dmd and need_critic and critic_opt is not None and last_fake_pair is not None:
            set_slot_requires_grad(adapters, "student", False)
            set_slot_requires_grad(adapters, "critic", True)
            _set_native_requires_grad(native, False)
            x0_fv, x0_fa, fake_ctx, fake_aw = last_fake_pair
            for c_idx in range(args.critic_steps):
                sig_c = torch.tensor(sample_sigma(args.sigma, args.shift), device=device)
                critic_opt.zero_grad(set_to_none=True)
                if c_idx == 0:
                    c_loss, c_metrics = dmd2_critic_loss_from_fake(
                        forward_fn,
                        adapters,
                        x0_fv,
                        x0_fa,
                        fake_ctx,
                        sig_c,
                        audio_weight=fake_aw,
                    )
                else:
                    sample_c = random.choice(train_samples)
                    v0_c, a0_c, ctx_c = _ensure_batched_sample(sample_c, device)
                    sig_g = torch.tensor(sample_sigma(args.sigma, args.shift), device=device)
                    c_loss, c_metrics = dmd2_critic_loss(
                        forward_fn,
                        adapters,
                        v0_c,
                        a0_c,
                        ctx_c,
                        sig_g,
                        sig_c,
                        audio_weight=args.audio_weight,
                    )
                with use_lora_slot(adapters, "critic"):
                    c_loss.backward()
                c_gn = torch.nn.utils.clip_grad_norm_(
                    critic_params, args.clip if args.clip > 0 else float("inf")
                )
                if torch.isfinite(c_gn):
                    critic_opt.step()
                    critic_loss_val = c_metrics["critic_total_loss"]
                del c_loss
        ema_decay_now = ema_tracker.update(step)
        loss_history.append(step_loss_accum)
        last_step = step + 1
        step_elapsed = time.monotonic() - t_step_start
        step_times.append(step_elapsed)
        peak_vram_gib = (
            torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
        )
        if peak_vram_gib > max_peak_vram_gib:
            max_peak_vram_gib = peak_vram_gib

        if (step + 1) % args.log_every == 0 or step == start_step:
            vram_str = f" peak_vram={peak_vram_gib:.2f}GiB" if device.type == "cuda" else ""
            print(
                f"[distill:{args.mode}] step {step + 1}/{args.steps} loss={step_loss_accum:.4f} "
                f"critic={critic_loss_val:.4f} rms_diff={step_metrics.get('audio_rms_rel_diff', 0.0):+.4f} "
                f"ema_d={ema_decay_now:.4f} cu={total_cu:.2f}/{args.max_cu_budget:.1f} "
                f"step_s={step_elapsed:.1f}s{vram_str}",
                flush=True,
            )

        if args.eval_every > 0 and (step + 1) % args.eval_every == 0:
            last_val = evaluate_validation(forward_fn, adapters, ema_tracker, val_samples, device)
            abort, total_cu, reason = cu_guard.record_eval(last_val["val_loss"], time.monotonic() - t_start)
            print(
                f"[distill:eval] step {step + 1} val_loss={last_val['val_loss']:.4f} "
                f"val_audio_rms_rel_diff={last_val['val_audio_rms_rel_diff']:+.4f} "
                f"gate_pass={bool(last_val['val_audio_rms_pass'])}",
                flush=True,
            )
            if abort:
                aborted = True
                abort_reason = reason
                save_checkpoint(step + 1, "last")
                print(f"[distill] ABORT after eval at step {step + 1}: {reason}", flush=True)
                break

        if args.save_every > 0 and (step + 1) % args.save_every == 0:
            save_checkpoint(step + 1, f"{step + 1:06d}")
        if args.last_every > 0 and ((step + 1) % args.last_every == 0 or (args.save_every > 0 and (step + 1) % args.save_every == 0)):
            save_checkpoint(step + 1, "last")

    if not last_val and val_samples:
        last_val = evaluate_validation(forward_fn, adapters, ema_tracker, val_samples, device)
    save_checkpoint(last_step, "last")
    run_summary_payload, summary_path = _write_run_summary(last_step, aborted, abort_reason, last_val)

    return {
        **run_summary_payload,
        "loss_history": loss_history,
        "adapter_last_path": os.path.join(args.out, "adapter_last.safetensors"),
        "summary_path": summary_path,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MAGI-2 single-H100 few-step distillation")
    ap.add_argument("--mode", default="hybrid", choices=["rcm", "dmd2", "hybrid"])
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--max-cu-budget", type=float, default=350.0)
    ap.add_argument("--cu-rate", type=float, default=15.0)
    ap.add_argument("--stagnation-evals", type=int, default=4)
    ap.add_argument("--dry-run-mock", action="store_true")
    ap.add_argument("--cache", nargs="*", default=[])
    ap.add_argument("--out", default="")
    ap.add_argument("--config", default="configs/local/1gpu_preview.json")
    ap.add_argument("--lora", default="all")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--layers", default="")
    ap.add_argument("--native", default="router,sinks,norms,mhc")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--native-lr", type=float, default=1e-5)
    ap.add_argument("--critic-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--sigma", default="logit_normal", choices=["uniform", "logit_normal"])
    ap.add_argument("--shift", type=float, default=7.0)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--ema-decay", type=float, default=0.9995)
    ap.add_argument("--critic-steps", type=int, default=1)
    ap.add_argument("--rcm-weight", type=float, default=1.0)
    ap.add_argument("--dmd-weight", type=float, default=0.5)
    ap.add_argument("--dmd-every", type=int, default=1)
    ap.add_argument("--fd-weight", type=float, default=0.1)
    ap.add_argument("--audio-weight", type=float, default=1.0)
    ap.add_argument("--audio-rms-weight", type=float, default=0.5)
    ap.add_argument("--video-cfg", type=float, default=5.0)
    ap.add_argument("--video-cfg-rescale", type=float, default=0.35)
    ap.add_argument("--audio-cfg", type=float, default=7.0)
    ap.add_argument("--audio-cfg-rescale", type=float, default=0.0)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--last-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--val-count", type=int, default=4)
    ap.add_argument("--drive-sync-dir", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.dry_run_mock:
        if not args.out:
            args.out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_mock_run_out")
        if args.steps == 400 and argv is None and "--steps" not in sys.argv:
            args.steps = 10
        args.rank = min(args.rank, 4)
        args.log_every = min(args.log_every, 2)
        args.eval_every = min(args.eval_every, 5)
        args.last_every = min(args.last_every, 5)
        args.save_every = 0
        args.warmup = min(args.warmup, 2)

        dev = torch.device("cpu")
        model = MockMagi2Model(dtype=torch.bfloat16)
        forward_fn = make_velocity_fn(model, data_proxy=None)
        all_samples = [make_synthetic_batch(seed=100 + i) for i in range(6)]
        train_samples = all_samples[:4]
        val_samples = all_samples[4:]
        result = run_distill_loop(model, forward_fn, train_samples, val_samples, args, dev)
        print(
            f"[distill:dry-run-mock] completed={result['steps_completed']} "
            f"out={result['adapter_last_path']} cu={result['cumulative_cu']:.4f}",
            flush=True,
        )
        return result

    if not args.cache or not args.out:
        raise SystemExit("--cache and --out are required unless --dry-run-mock is set")

    configure_h100_env()
    from inference.infra.checkpoint.load_checkpoint import load_magi2_model  # type: ignore
    from inference.pipeline.entry import build_config  # type: ignore
    from inference.pipeline.preview_data_proxy import Magi2DataProxy  # type: ignore

    files = sorted(f for c in args.cache for f in glob.glob(os.path.join(c, "*.pt")))
    if not files:
        raise SystemExit(f"No .pt samples found in {args.cache}")
    samples = [torch.load(f, map_location="cpu", weights_only=False) for f in files]
    n_val = min(args.val_count, max(1, len(samples) // 10)) if len(samples) > 1 else 0
    val_samples = samples[-n_val:] if n_val > 0 else []
    train_samples = samples[:-n_val] if n_val > 0 else samples

    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    config = build_config(args.config, seed=args.seed)
    model = load_magi2_model(config)
    proxy = Magi2DataProxy(config.evaluation_config.data_proxy_config)
    forward_fn = make_velocity_fn(model, data_proxy=proxy)
    return run_distill_loop(model, forward_fn, train_samples, val_samples, args, dev)


if __name__ == "__main__":
    main()
