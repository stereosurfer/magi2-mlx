#!/usr/bin/env python3
# Copyright (c) 2026 SandAI / MAGI-2 Distillation Lab.
# Apache-2.0.
"""Comprehensive CPU G0 validation suite for MAGI-2 few-step distillation."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import sys
import unittest

import torch
from safetensors import safe_open

if __package__ in (None, ""):
    _PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PKG_PARENT not in sys.path:
        sys.path.insert(0, _PKG_PARENT)

from magi2_distill.ema import EMALoRATracker
from magi2_distill.lora_fixed import (
    LORA_PRESETS,
    UPSTREAM_BUGGY_ALL_PATTERNS,
    add_lora,
    enable_native,
    find_lora_targets,
    is_grouped_linear,
    load_adapter,
    parse_adapter_metadata,
    set_active_slot,
    set_slot_requires_grad,
    slot_parameters,
)
from magi2_distill.mock_magi2 import MockMagi2Model, make_synthetic_batch
from magi2_distill.objectives import (
    AudioRMSLoss,
    CFGTeacherConfig,
    check_audio_rms_gate,
    compute_cfg_teacher_velocity,
    dmd2_critic_loss,
    dmd2_generator_loss,
    make_velocity_fn,
    rcm_consistency_loss,
)
from magi2_distill.train_distill import CUBudgetGuard, main as train_main


class TestG0Distill(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.tmp_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "_test_g0_artifacts"
        )
        os.makedirs(self.tmp_dir, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_a_fixed_all_regex_hits_up_gate_and_down_proj(self) -> None:
        model = MockMagi2Model(dtype=torch.bfloat16)
        fixed_names = {name for name, _ in find_lora_targets(model, preset="all")}

        buggy_names = {
            name
            for name, mod in model.named_modules()
            if is_grouped_linear(mod)
            and any(re.search(p, "." + name) for p in UPSTREAM_BUGGY_ALL_PATTERNS)
        }

        expected_mm = {
            "layers.0.attention.linear_g",
            "layers.0.attention.linear_qkv",
            "layers.0.attention.linear_proj",
            "layers.0.mlp.up_gate_proj",
            "layers.0.mlp.down_proj",
            "layers.1.attention.linear_g",
            "layers.1.attention.linear_qkv",
            "layers.1.attention.linear_proj",
            "layers.1.mlp.up_gate_proj",
            "layers.1.mlp.down_proj",
        }
        expected_moe = {
            "layers.2.attention.linear_g",
            "layers.2.attention.linear_qkv",
            "layers.2.attention.linear_proj",
            "layers.2.mlp.split_linear",
            "layers.2.mlp.merge_linear",
            "layers.2.mlp.shared_expert_fc1",
            "layers.2.mlp.shared_expert_fc2",
            "layers.2.mlp.modality_specific_shared_expert_fc1",
            "layers.2.mlp.modality_specific_shared_expert_fc2",
        }
        expected_all = expected_mm | expected_moe

        self.assertEqual(fixed_names, expected_all)
        missed_by_upstream = fixed_names - buggy_names
        self.assertEqual(
            missed_by_upstream,
            {
                "layers.0.mlp.up_gate_proj",
                "layers.0.mlp.down_proj",
                "layers.1.mlp.up_gate_proj",
                "layers.1.mlp.down_proj",
            },
        )
        print(
            f"[Gate A] fixed_all={len(fixed_names)} modules, "
            f"upstream_buggy={len(buggy_names)} modules, "
            f"recovered={sorted(missed_by_upstream)}"
        )

    def test_b_frozen_teacher_zero_rel_l2_vs_base(self) -> None:
        base_model = MockMagi2Model(dtype=torch.bfloat16)
        adapted_model = copy.deepcopy(base_model)
        adapters = add_lora(
            adapted_model,
            preset="all",
            rank=4,
            slots=("student", "critic"),
            active_slot="student",
        )
        # Perturb both slots so active LoRA changes outputs noticeably.
        with torch.no_grad():
            for adapter in adapters.values():
                for slot_name in ("student", "critic"):
                    adapter.slot(slot_name).lora_B.normal_(std=0.2)

        batch = make_synthetic_batch(seed=7)
        sigma = torch.tensor(0.6, dtype=torch.float32)

        with torch.no_grad():
            base_v, base_a = base_model(
                batch["video"], batch["audio"], batch["text"], sigma
            )
            set_active_slot(adapters, "student")
            stu_v, stu_a = adapted_model(
                batch["video"], batch["audio"], batch["text"], sigma
            )
            set_active_slot(adapters, None)
            tea_v, tea_a = adapted_model(
                batch["video"], batch["audio"], batch["text"], sigma
            )

        rel_l2_v = float(
            torch.linalg.norm(tea_v - base_v) / torch.linalg.norm(base_v).clamp_min(1e-12)
        )
        rel_l2_a = float(
            torch.linalg.norm(tea_a - base_a) / torch.linalg.norm(base_a).clamp_min(1e-12)
        )
        stu_diff_v = float(torch.linalg.norm(stu_v - base_v))
        self.assertGreater(stu_diff_v, 1e-3)
        self.assertEqual(rel_l2_v, 0.0)
        self.assertEqual(rel_l2_a, 0.0)
        print(
            f"[Gate B] frozen_teacher rel_l2_v={rel_l2_v:.1f}, "
            f"rel_l2_a={rel_l2_a:.1f}, active_student_delta={stu_diff_v:.4f}"
        )

    def test_c_dual_lora_student_critic_gradient_isolation(self) -> None:
        model = MockMagi2Model(dtype=torch.bfloat16)
        model.requires_grad_(False)
        adapters = add_lora(
            model,
            preset="all",
            rank=4,
            slots=("student", "critic"),
            active_slot="student",
        )
        batch = make_synthetic_batch(seed=11)
        sigma = torch.tensor(0.5, dtype=torch.float32)

        stu_params = slot_parameters(adapters, "student")
        crit_params = slot_parameters(adapters, "critic")
        crit_snapshot = [p.detach().clone() for p in crit_params]
        stu_opt = torch.optim.SGD(stu_params, lr=0.1)
        crit_opt = torch.optim.SGD(crit_params, lr=0.1)

        # Student step: critic grads must remain None and weights identical.
        set_active_slot(adapters, "student")
        set_slot_requires_grad(adapters, "student", True)
        set_slot_requires_grad(adapters, "critic", False)
        stu_opt.zero_grad()
        v, a = model(batch["video"], batch["audio"], batch["text"], sigma)
        (v.pow(2).mean() + a.pow(2).mean()).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in stu_params))
        self.assertTrue(all(p.grad is None for p in crit_params))
        stu_opt.step()
        for p, snap in zip(crit_params, crit_snapshot):
            self.assertTrue(torch.equal(p, snap))

        # Critic step: student grads must remain None and weights identical.
        stu_snapshot = [p.detach().clone() for p in stu_params]
        stu_opt.zero_grad(set_to_none=True)
        set_active_slot(adapters, "critic")
        set_slot_requires_grad(adapters, "student", False)
        set_slot_requires_grad(adapters, "critic", True)
        crit_opt.zero_grad()
        v2, a2 = model(batch["video"], batch["audio"], batch["text"], sigma)
        (v2.pow(2).mean() + a2.pow(2).mean()).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in crit_params))
        self.assertTrue(all(p.grad is None for p in stu_params))
        crit_opt.step()
        for p, snap in zip(stu_params, stu_snapshot):
            self.assertTrue(torch.equal(p, snap))
        print("[Gate C] student <-> critic gradient and weight isolation verified")

    def test_d_ema_tracker_roundtrip_and_canonical_safetensors(self) -> None:
        model = MockMagi2Model(dtype=torch.bfloat16)
        model.requires_grad_(False)
        adapters = add_lora(model, preset="all", rank=4, slots=("student",), active_slot="student")
        native = enable_native(model, ["router", "sinks", "norms", "mhc", "adapters"])

        # Verify bf16 -> fp32 promotion on native parameters.
        for name, param in native.items():
            self.assertEqual(param.dtype, torch.float32, f"Expected fp32 for {name}")

        ema = EMALoRATracker(adapters, native, decay=0.9995, slot="student")
        live_b_key = "lora.layers.0.mlp.up_gate_proj.B"
        orig_live = adapters["layers.0.mlp.up_gate_proj"].slot("student").lora_B.detach().clone()

        with torch.no_grad():
            for adapter in adapters.values():
                adapter.slot("student").lora_B.add_(0.25)
            for param in native.values():
                param.add_(0.05)

        decay_used = ema.update(step=0)
        self.assertGreater(decay_used, 0.0)
        self.assertLess(decay_used, 0.9995)
        self.assertGreater(float(ema.shadows[live_b_key].abs().mean()), 0.0)
        self.assertLess(
            float(ema.shadows[live_b_key].abs().mean()),
            float(adapters["layers.0.mlp.up_gate_proj"].slot("student").lora_B.detach().abs().mean()),
        )

        # apply_shadow() swaps in shadow and restores live on exit.
        live_before = adapters["layers.0.mlp.up_gate_proj"].slot("student").lora_B.detach().clone()
        with ema.apply_shadow():
            swapped = adapters["layers.0.mlp.up_gate_proj"].slot("student").lora_B.detach().clone()
            self.assertTrue(torch.allclose(swapped, ema.shadows[live_b_key]))
        live_after = adapters["layers.0.mlp.up_gate_proj"].slot("student").lora_B.detach().clone()
        self.assertTrue(torch.equal(live_before, live_after))
        self.assertFalse(torch.equal(orig_live, live_after))

        # state_dict / load_state_dict roundtrip
        saved_state = ema.state_dict()
        ema2 = EMALoRATracker(adapters, native, decay=0.9995, slot="student")
        ema2.load_state_dict(saved_state)
        self.assertEqual(ema2.step, ema.step)
        for k in ema.shadows:
            self.assertTrue(torch.equal(ema.shadows[k], ema2.shadows[k]))

        # Canonical safetensors export + reload
        sf_path = os.path.join(self.tmp_dir, "adapter_ema_test.safetensors")
        ema.export_ema_safetensors(
            sf_path,
            {
                "rank": 4,
                "alpha": 4.0,
                "preset": "all",
                "router_bias_source": "ema",
                "distill_mode": "hybrid",
            },
        )
        with safe_open(sf_path, framework="pt") as f:
            keys = set(f.keys())
            raw_meta = f.metadata()
        self.assertIn("lora.layers.0.mlp.up_gate_proj.A", keys)
        self.assertIn("lora.layers.0.mlp.up_gate_proj.B", keys)
        self.assertIn("lora.layers.0.mlp.down_proj.A", keys)
        self.assertIn("native.layers.2.mlp.moe_mlp.gate", keys)
        parsed = parse_adapter_metadata(raw_meta)
        self.assertEqual(parsed["rank"], 4)
        self.assertEqual(parsed["preset"], "all")
        self.assertEqual(parsed["router_bias_source"], "ema")
        self.assertEqual(parsed["distill_mode"], "hybrid")
        meta_json = json.loads(raw_meta["meta"])
        self.assertEqual(meta_json["router_bias_source"], "ema")

        reloaded_model = MockMagi2Model(dtype=torch.bfloat16)
        loaded_meta = load_adapter(reloaded_model, sf_path, slot="student")
        self.assertEqual(loaded_meta["distill_mode"], "hybrid")
        print(
            f"[Gate D] EMA decay_step0={decay_used:.4f}, "
            f"safetensors_keys={len(keys)}, meta_verified=True"
        )

    def test_e_objectives_zero_jvp_rcm_dmd2_and_audio_rms_gradients(self) -> None:
        model = MockMagi2Model(dtype=torch.bfloat16)
        model.requires_grad_(False)
        adapters = add_lora(
            model,
            preset="all",
            rank=4,
            slots=("student", "critic"),
            active_slot="student",
        )
        native = enable_native(model, ["router", "sinks", "norms", "mhc", "adapters"])
        ema = EMALoRATracker(adapters, native, decay=0.999, slot="student")
        fwd = make_velocity_fn(model)
        batch = make_synthetic_batch(seed=21)
        t_cfg = CFGTeacherConfig(
            video_cfg=5.0, video_cfg_rescale=0.35, audio_cfg=7.0, audio_cfg_rescale=0.0
        )

        # Verify CFG teacher target runs cleanly with active_slot=None.
        v_cfg_v, v_cfg_a = compute_cfg_teacher_velocity(
            fwd,
            adapters,
            batch["video"],
            batch["audio"],
            batch["text"],
            batch["empty_text"],
            torch.tensor(0.5),
            cfg_config=t_cfg,
        )
        self.assertTrue(torch.isfinite(v_cfg_v).all())
        self.assertTrue(torch.isfinite(v_cfg_a).all())

        # 1) Zero-JVP rCM consistency loss (passes through custom autograd _MockMoEFunction)
        stu_params = slot_parameters(adapters, "student")
        native_params = list(native.values())
        for p in stu_params + native_params:
            p.grad = None
        rcm_loss, rcm_m = rcm_consistency_loss(
            fwd,
            adapters,
            batch["video"],
            batch["audio"],
            batch["text"],
            batch["empty_text"],
            torch.tensor(0.6),
            dt=0.15,
            teacher_cfg=t_cfg,
            ema_tracker=ema,
            audio_rms_weight=0.5,
        )
        rcm_loss.backward()
        self.assertTrue(torch.isfinite(rcm_loss))
        nonzero_stu = sum(1 for p in stu_params if p.grad is not None and p.grad.abs().sum() > 0)
        nonzero_nat = sum(1 for p in native_params if p.grad is not None and p.grad.abs().sum() > 0)
        self.assertGreater(nonzero_stu, 0)
        self.assertEqual(nonzero_nat, len(native_params))
        self.assertIsNotNone(native["layers.2.mlp.moe_mlp.gate"].grad)
        self.assertGreater(float(native["layers.2.mlp.moe_mlp.gate"].grad.abs().sum()), 0.0)
        for p in stu_params + native_params:
            self.assertTrue(p.grad is None or torch.isfinite(p.grad).all())

        # Step once on student so lora_B becomes non-zero, then verify 100% of lora_A + lora_B get grads.
        with torch.no_grad():
            for p in stu_params:
                if p.grad is not None:
                    p.sub_(1e-2 * p.grad)
        for p in stu_params + native_params:
            p.grad = None
        rcm_loss2, _ = rcm_consistency_loss(
            fwd,
            adapters,
            batch["video"],
            batch["audio"],
            batch["text"],
            batch["empty_text"],
            torch.tensor(0.6),
            dt=0.15,
            teacher_cfg=t_cfg,
            ema_tracker=ema,
            audio_rms_weight=0.5,
        )
        rcm_loss2.backward()
        nonzero_stu_step1 = sum(
            1 for p in stu_params if p.grad is not None and p.grad.abs().sum() > 0
        )
        self.assertEqual(nonzero_stu_step1, len(stu_params))

        # 2) DMD2 Critic loss (updates critic only)
        crit_params = slot_parameters(adapters, "critic")
        set_slot_requires_grad(adapters, "student", False)
        set_slot_requires_grad(adapters, "critic", True)
        for p in crit_params:
            p.grad = None
        c_loss, _ = dmd2_critic_loss(
            fwd,
            adapters,
            batch["video"],
            batch["audio"],
            batch["text"],
            torch.tensor(0.5),
            torch.tensor(0.4),
        )
        c_loss.backward()
        self.assertTrue(torch.isfinite(c_loss))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in crit_params))

        # 3) DMD2 Generator loss (updates student + native)
        set_slot_requires_grad(adapters, "student", True)
        set_slot_requires_grad(adapters, "critic", False)
        for p in stu_params + native_params:
            p.grad = None
        g_loss, _ = dmd2_generator_loss(
            fwd,
            adapters,
            batch["video"],
            batch["audio"],
            batch["text"],
            batch["empty_text"],
            torch.tensor(0.5),
            torch.tensor(0.4),
            teacher_cfg=t_cfg,
            audio_rms_weight=0.5,
        )
        g_loss.backward()
        self.assertTrue(torch.isfinite(g_loss))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in stu_params))

        # 4) Standalone AudioRMSLoss & gate
        rms_mod = AudioRMSLoss(per_channel_weight=0.5)
        hat = batch["audio"] * 1.01
        rms_val = rms_mod(hat, batch["audio"])
        self.assertGreater(float(rms_val), 0.0)
        passed, rel_diff = check_audio_rms_gate(hat, batch["audio"], max_rel_diff=0.02)
        self.assertTrue(passed)
        self.assertLessEqual(abs(rel_diff), 0.02)
        print(
            f"[Gate E] rcm={float(rcm_loss.detach()):.4f} critic={float(c_loss.detach()):.4f} "
            f"dmd_gen={float(g_loss.detach()):.4f} nonzero_stu_step0={nonzero_stu}/{len(stu_params)} "
            f"nonzero_stu_step1={nonzero_stu_step1}/{len(stu_params)} "
            f"nonzero_nat={nonzero_nat}/{len(native_params)} rcm_rms_diff={rcm_m['audio_rms_rel_diff']:+.4f}"
        )

    def test_f_mock_training_monotonic_loss_and_audio_rms_gate_plus_cli_dry_run(self) -> None:
        # Part 1: Deterministic fixed-noise rCM+AudioRMS loop proving monotonic descent & <=2% RMS gate
        torch.manual_seed(123)
        model = MockMagi2Model(dtype=torch.bfloat16)
        model.requires_grad_(False)
        adapters = add_lora(model, preset="all", rank=4, slots=("student",), active_slot="student")
        native = enable_native(model, ["router", "sinks", "norms", "mhc", "adapters"])
        ema = EMALoRATracker(adapters, native, decay=0.95, warmup_divisor=2.0, slot="student")
        fwd = make_velocity_fn(model)
        batch = make_synthetic_batch(seed=99)
        sigma_t = torch.tensor(0.5, dtype=torch.float32)
        nv = torch.randn_like(batch["video"])
        na = torch.randn_like(batch["audio"])
        opt = torch.optim.AdamW(
            [
                {"params": slot_parameters(adapters, "student"), "lr": 3e-3},
                {"params": list(native.values()), "lr": 1e-3},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-4)

        losses: list[float] = []
        last_rel_diff = 1.0
        for step in range(30):
            opt.zero_grad()
            loss, m = rcm_consistency_loss(
                fwd,
                adapters,
                batch["video"],
                batch["audio"],
                batch["text"],
                batch["empty_text"],
                sigma_t,
                dt=0.5,  # r=0 anchor -> exact CFG+AudioRMS target for deterministic check
                noise_video=nv,
                noise_audio=na,
                ema_tracker=ema,
                audio_rms_weight=2.0,
                fd_weight=0.0,
            )
            loss.backward()
            opt.step()
            sched.step()
            ema.update(step)
            losses.append(float(loss.detach().item()))
            last_rel_diff = m["audio_rms_rel_diff"]

        self.assertLess(losses[-1], losses[0] * 0.5)
        for idx in range(1, len(losses)):
            self.assertLessEqual(losses[idx], losses[idx - 1] + 5e-3)
        self.assertLessEqual(abs(last_rel_diff), 0.02)

        # Part 2: Full train_distill.py --dry-run-mock hybrid CLI entrypoint
        dry_out = os.path.join(self.tmp_dir, "cli_dry_run")
        result = train_main(
            [
                "--dry-run-mock",
                "--mode",
                "hybrid",
                "--steps",
                "8",
                "--out",
                dry_out,
                "--eval-every",
                "4",
                "--log-every",
                "4",
                "--last-every",
                "4",
            ]
        )
        self.assertFalse(result["aborted"])
        self.assertEqual(result["steps_completed"], 8)
        self.assertTrue(os.path.isfile(result["adapter_last_path"]))
        self.assertTrue(os.path.isfile(os.path.join(dry_out, "adapter_critic_last.safetensors")))
        self.assertTrue(os.path.isfile(os.path.join(dry_out, "train_state.pt")))

        # Part 3: CUBudgetGuard abort threshold check
        guard = CUBudgetGuard(max_cu_budget=350.0, cu_rate=15.0)
        abort_ok, cu_ok, _ = guard.check_budget(elapsed_seconds=3600.0)
        self.assertFalse(abort_ok)
        self.assertAlmostEqual(cu_ok, 15.0, places=3)
        abort_hi, cu_hi, reason = guard.check_budget(elapsed_seconds=24.0 * 3600.0)
        self.assertTrue(abort_hi)
        self.assertGreaterEqual(cu_hi, 350.0)
        self.assertIn("CU budget exceeded", reason)

        print(
            f"[Gate F] loss {losses[0]:.4f} -> {losses[-1]:.4f}, "
            f"audio_rms_rel_diff={last_rel_diff:+.4f}, cli_dry_run_steps={result['steps_completed']}"
        )

    def test_g_layer_checkpoint_critic_slot_and_chunked_resume(self) -> None:
        from torch.utils.checkpoint import checkpoint as torch_ckpt
        from magi2_distill.lora_fixed import use_lora_slot

        model = MockMagi2Model(dtype=torch.bfloat16)
        model.requires_grad_(False)
        adapters = add_lora(
            model,
            preset="all",
            rank=4,
            slots=("student", "critic"),
            active_slot="student",
        )
        batch = make_synthetic_batch(seed=77)
        stu_params = slot_parameters(adapters, "student")
        crit_params = slot_parameters(adapters, "critic")

        def ckpt_fwd(v, a, ctx, sig):
            # Need at least one tensor with requires_grad=True for non-reentrant checkpointing
            v_req = v.detach().requires_grad_(True)
            return torch_ckpt(lambda vx: model(vx, a, ctx, sig), v_req, use_reentrant=False)

        set_slot_requires_grad(adapters, "student", False)
        set_slot_requires_grad(adapters, "critic", True)
        for p in stu_params + crit_params:
            p.grad = None

        c_loss, _ = dmd2_critic_loss(
            ckpt_fwd,
            adapters,
            batch["video"],
            batch["audio"],
            batch["text"],
            torch.tensor(0.5),
            torch.tensor(0.4),
        )
        # Reproduces MAGI2_LAYER_CHECKPOINT=1: backward MUST happen with critic slot active!
        with use_lora_slot(adapters, "critic"):
            c_loss.backward()

        self.assertTrue(torch.isfinite(c_loss))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in crit_params))
        self.assertTrue(all(p.grad is None for p in stu_params))

        # Verify chunked resume: 4 steps -> resume to 8 steps + valid run_summary.json
        resume_out = os.path.join(self.tmp_dir, "chunked_resume")
        res1 = train_main(
            [
                "--dry-run-mock",
                "--mode",
                "hybrid",
                "--steps",
                "4",
                "--out",
                resume_out,
                "--eval-every",
                "2",
                "--last-every",
                "2",
                "--log-every",
                "2",
            ]
        )
        self.assertEqual(res1["steps_completed"], 4)
        stu_ckpt = os.path.join(resume_out, "adapter_student_last.safetensors")
        self.assertTrue(os.path.isfile(stu_ckpt))

        res2 = train_main(
            [
                "--dry-run-mock",
                "--mode",
                "hybrid",
                "--steps",
                "8",
                "--out",
                resume_out,
                "--resume",
                stu_ckpt,
                "--eval-every",
                "4",
                "--last-every",
                "2",
                "--log-every",
                "2",
            ]
        )
        self.assertEqual(res2["steps_completed"], 8)
        self.assertFalse(res2["aborted"])
        self.assertTrue(all(math.isfinite(x) for x in res2["loss_tail"]))
        summary_file = os.path.join(resume_out, "run_summary.json")
        self.assertTrue(os.path.isfile(summary_file))
        summary_disk = json.loads(open(summary_file, encoding="utf-8").read())
        self.assertEqual(summary_disk["steps_completed"], 8)
        self.assertGreater(len(summary_disk["loss_tail"]), 0)
        print(
            f"[Gate G] ckpt critic slot isolated grads verified; "
            f"chunked resume 4->8 steps_completed={summary_disk['steps_completed']}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
