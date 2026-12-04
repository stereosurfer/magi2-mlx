# Copyright (c) 2026 SandAI / MAGI-2 Distillation Lab.
# Apache-2.0.
"""Miniature MAGI-2 mock model & synthetic dataset for CPU G0 validation."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MockGroupedLinear(nn.Module):
    """Duck-typed GroupedLinearBase matching upstream ``[groups * out, in]`` layout."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int = 1,
        bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.weight = nn.Parameter(
            torch.empty(num_experts * out_features, in_features, dtype=dtype)
        )
        nn.init.normal_(self.weight, mean=0.0, std=0.05)
        if bias:
            self.bias = nn.Parameter(torch.zeros(num_experts * out_features, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor, group_idx: int = 0) -> torch.Tensor:
        w = self.weight.view(self.num_experts, self.out_features, self.in_features)[group_idx]
        b = (
            None
            if self.bias is None
            else self.bias.view(self.num_experts, self.out_features)[group_idx]
        )
        return F.linear(x.to(w.dtype), w, b).to(x.dtype)


class _MockMoEFunction(torch.autograd.Function):
    """Custom autograd MoE stand-in with ``backward()`` and NO ``jvp()``."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        probs: torch.Tensor,
        expert_idx: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
    ) -> torch.Tensor:
        # x: [S, H, D], probs: [S, H, K], expert_idx: [S, H, K]
        # w_gate/w_up: [H, E, D, W], w_down: [H, E, W, D]
        S, H, D = x.shape
        K = probs.shape[-1]
        out = torch.zeros_like(x, dtype=torch.float32)
        xf = x.float()
        wg_f, wu_f, wd_f = w_gate.float(), w_up.float(), w_down.float()
        for h in range(H):
            for k in range(K):
                e = expert_idx[:, h, k]  # [S]
                g = torch.bmm(xf[:, h : h + 1, :], wg_f[h, e]).squeeze(1).clamp(max=7.0)
                u = torch.bmm(xf[:, h : h + 1, :], wu_f[h, e]).squeeze(1).clamp(-7.0, 7.0)
                hid = g * torch.sigmoid(1.702 * g) * (u + 1.0)
                y = torch.bmm(hid.unsqueeze(1), wd_f[h, e]).squeeze(1)
                out[:, h, :] = out[:, h, :] + probs[:, h, k : k + 1].float() * y
        ctx.save_for_backward(x, probs, expert_idx, w_gate, w_up, w_down)
        return out.to(x.dtype)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, probs, expert_idx, w_gate, w_up, w_down = ctx.saved_tensors
        S, H, D = x.shape
        K = probs.shape[-1]
        grad_x = torch.zeros_like(x, dtype=torch.float32)
        grad_probs = torch.zeros_like(probs, dtype=torch.float32)
        xf = x.float()
        gy = grad_y.float()
        wg_f, wu_f, wd_f = w_gate.float(), w_up.float(), w_down.float()
        for h in range(H):
            for k in range(K):
                e = expert_idx[:, h, k]
                g_raw = torch.bmm(xf[:, h : h + 1, :], wg_f[h, e]).squeeze(1)
                u_raw = torch.bmm(xf[:, h : h + 1, :], wu_f[h, e]).squeeze(1)
                g = g_raw.clamp(max=7.0)
                u = u_raw.clamp(-7.0, 7.0)
                sig = torch.sigmoid(1.702 * g)
                glu = g * sig
                hid = glu * (u + 1.0)
                y = torch.bmm(hid.unsqueeze(1), wd_f[h, e]).squeeze(1)
                grad_probs[:, h, k] = (gy[:, h, :] * y).sum(dim=-1)

                g_out = gy[:, h, :] * probs[:, h, k : k + 1].float()
                g_hid = torch.bmm(g_out.unsqueeze(1), wd_f[h, e].transpose(1, 2)).squeeze(1)
                d_g = g_hid * (u + 1.0) * (sig + 1.702 * g * sig * (1.0 - sig)) * (g_raw <= 7.0)
                d_u = g_hid * glu * ((u_raw >= -7.0) & (u_raw <= 7.0))
                gx_k = torch.bmm(d_g.unsqueeze(1), wg_f[h, e].transpose(1, 2)).squeeze(1)
                gx_k = gx_k + torch.bmm(d_u.unsqueeze(1), wu_f[h, e].transpose(1, 2)).squeeze(1)
                grad_x[:, h, :] = grad_x[:, h, :] + gx_k
        return grad_x.to(x.dtype), grad_probs.to(probs.dtype), None, None, None, None


class MockNorm(nn.Module):
    def __init__(self, dim: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (xf * rms * self.weight.float()).to(x.dtype)


class MockAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_modalities: int = 1,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.pre_norm = MockNorm(hidden_size, dtype=dtype)
        self.linear_g = MockGroupedLinear(hidden_size, hidden_size, num_modalities, dtype=dtype)
        self.linear_qkv = MockGroupedLinear(hidden_size, 3 * hidden_size, num_modalities, dtype=dtype)
        self.linear_proj = MockGroupedLinear(hidden_size, hidden_size, num_modalities, dtype=dtype)
        self.sinks = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        self.q_norm = MockNorm(self.head_dim, dtype=dtype)
        self.k_norm = MockNorm(self.head_dim, dtype=dtype)

    def forward(self, x_vid: torch.Tensor, x_aud: torch.Tensor, x_txt: torch.Tensor):
        seqs = [self.pre_norm(x_vid), self.pre_norm(x_aud), self.pre_norm(x_txt)]
        is_mm = self.linear_qkv.num_experts == 3
        qs, ks, vs, gs = [], [], [], []
        for idx, seq in enumerate(seqs):
            g_idx = idx if is_mm else 0
            qkv = self.linear_qkv(seq, group_idx=g_idx)
            q, k, v = qkv.chunk(3, dim=-1)
            q = self.q_norm(q.view(*q.shape[:-1], self.num_heads, self.head_dim))
            k = self.k_norm(k.view(*k.shape[:-1], self.num_heads, self.head_dim))
            v = v.view(*v.shape[:-1], self.num_heads, self.head_dim)
            g = torch.sigmoid(self.linear_g(seq, group_idx=g_idx).float())
            qs.append(q)
            ks.append(k)
            vs.append(v)
            gs.append(g)

        q_all = torch.cat(qs, dim=1).float()
        k_all = torch.cat(ks, dim=1).float()
        v_all = torch.cat(vs, dim=1).float()
        scores = torch.einsum("bshd,bthd->bhst", q_all, k_all) / math.sqrt(self.head_dim)
        # Include sink logit per head so sinks receive gradients
        sink_logits = self.sinks.view(1, self.num_heads, 1, 1).expand(
            scores.shape[0], -1, scores.shape[2], 1
        )
        attn = torch.softmax(torch.cat([scores, sink_logits], dim=-1), dim=-1)[..., :-1]
        ctx = torch.einsum("bhst,bthd->bshd", attn, v_all).reshape(
            q_all.shape[0], q_all.shape[1], self.hidden_size
        )

        nv, na = x_vid.shape[1], x_aud.shape[1]
        parts = [ctx[:, :nv], ctx[:, nv : nv + na], ctx[:, nv + na :]]
        outs = []
        for idx, (part, gate) in enumerate(zip(parts, gs)):
            g_idx = idx if is_mm else 0
            outs.append(self.linear_proj(part * gate, group_idx=g_idx))
        return outs[0], outs[1], outs[2]


class MockDenseMLP(nn.Module):
    """Multi-modality dense MLP with ``up_gate_proj`` and ``down_proj``."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_modalities: int = 3,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.pre_norm = MockNorm(hidden_size, dtype=dtype)
        self.up_gate_proj = MockGroupedLinear(
            hidden_size, 2 * intermediate_size, num_modalities, dtype=dtype
        )
        self.down_proj = MockGroupedLinear(
            intermediate_size, hidden_size, num_modalities, dtype=dtype
        )

    def forward(self, x_vid: torch.Tensor, x_aud: torch.Tensor, x_txt: torch.Tensor):
        outs = []
        for idx, seq in enumerate((x_vid, x_aud, x_txt)):
            ug = self.up_gate_proj(self.pre_norm(seq), group_idx=idx)
            u, g = ug.chunk(2, dim=-1)
            outs.append(self.down_proj(F.silu(g) * u, group_idx=idx))
        return outs[0], outs[1], outs[2]


class MockCoreMultiHeadMoE(nn.Module):
    """Miniature MoE matching upstream ``moe_mlp.gate`` + ``router`` + ``MoEFunction``."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 2,
        num_experts: int = 4,
        top_k: int = 2,
        d_expert: int = 16,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.top_k = top_k
        self.d_head = hidden_size // num_heads
        self.gate = nn.Parameter(
            torch.randn(num_heads * num_experts, self.d_head, dtype=torch.float32) * 0.05
        )
        self.router = nn.Module()
        self.router.register_buffer(
            "expert_bias", torch.zeros(num_heads, num_experts, dtype=torch.float32)
        )
        self.router.register_buffer(
            "expert_bias_ema", torch.zeros(num_heads, num_experts, dtype=torch.float32)
        )
        self.register_buffer(
            "W_gate",
            torch.randn(num_heads, num_experts, self.d_head, d_expert, dtype=dtype) * 0.05,
        )
        self.register_buffer(
            "W_up",
            torch.randn(num_heads, num_experts, self.d_head, d_expert, dtype=dtype) * 0.05,
        )
        self.register_buffer(
            "W_down",
            torch.randn(num_heads, num_experts, d_expert, self.d_head, dtype=dtype) * 0.05,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, hidden]
        B, S, _ = x.shape
        x_flat = x.reshape(B * S, self.num_heads, self.d_head)
        gate_w = self.gate.view(self.num_heads, self.num_experts, self.d_head).float()
        logits = torch.einsum("shd,hed->she", x_flat.float(), gate_w)
        logits_biased = logits + self.router.expert_bias.unsqueeze(0)
        topk_idx = torch.topk(logits_biased, k=self.top_k, dim=-1).indices
        probs_all = torch.softmax(logits, dim=-1)
        probs = torch.gather(probs_all, dim=-1, index=topk_idx)
        out = _MockMoEFunction.apply(
            x_flat, probs, topk_idx, self.W_gate, self.W_up, self.W_down
        )
        return out.reshape(B, S, -1)


class MockMoEMLP(nn.Module):
    """MoE + shared experts + modality-specific shared experts matching MAGI-2."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int = 2,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.pre_norm = MockNorm(hidden_size, dtype=dtype)
        self.split_linear = MockGroupedLinear(hidden_size, hidden_size, 1, dtype=dtype)
        self.merge_linear = MockGroupedLinear(hidden_size, hidden_size, 1, dtype=dtype)
        self.shared_expert_fc1 = MockGroupedLinear(
            hidden_size, intermediate_size, 1, dtype=dtype
        )
        self.shared_expert_fc2 = MockGroupedLinear(
            intermediate_size, hidden_size, 1, dtype=dtype
        )
        self.modality_specific_shared_expert_fc1 = MockGroupedLinear(
            hidden_size, intermediate_size, 1, dtype=dtype
        )
        self.modality_specific_shared_expert_fc2 = MockGroupedLinear(
            intermediate_size, hidden_size, 1, dtype=dtype
        )
        self.moe_mlp = MockCoreMultiHeadMoE(
            hidden_size=hidden_size, num_heads=num_heads, dtype=dtype
        )

    def forward(self, x_vid: torch.Tensor, x_aud: torch.Tensor, x_txt: torch.Tensor):
        nv, na = x_vid.shape[1], x_aud.shape[1]
        x_cat = self.pre_norm(torch.cat([x_vid, x_aud, x_txt], dim=1))
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x_cat)))
        shared = self.shared_expert_fc2(F.silu(self.shared_expert_fc1(x_cat)))
        mod_spec = self.modality_specific_shared_expert_fc2(
            F.silu(self.modality_specific_shared_expert_fc1(x_cat))
        )
        out = routed + shared + mod_spec
        return out[:, :nv], out[:, nv : nv + na], out[:, nv + na :]


class MockTransformerLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        is_mm: bool,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        num_modalities = 3 if is_mm else 1
        self.mhc_norm = MockNorm(hidden_size, dtype=dtype)
        self.mhc_alpha_pre_attn = nn.Parameter(torch.ones(1, dtype=dtype))
        self.mhc_alpha_post_attn = nn.Parameter(torch.ones(1, dtype=dtype))
        self.mhc_alpha_res_attn = nn.Parameter(torch.ones(1, dtype=dtype))
        self.mhc_alpha_pre_mlp = nn.Parameter(torch.ones(1, dtype=dtype))
        self.mhc_alpha_post_mlp = nn.Parameter(torch.ones(1, dtype=dtype))
        self.mhc_alpha_res_mlp = nn.Parameter(torch.ones(1, dtype=dtype))
        self.mhc_bias_pre_attn = nn.Parameter(torch.zeros(2, dtype=dtype))
        self.mhc_bias_post_attn = nn.Parameter(torch.zeros(2, dtype=dtype))
        self.mhc_bias_pre_mlp = nn.Parameter(torch.zeros(2, dtype=dtype))
        self.mhc_bias_post_mlp = nn.Parameter(torch.zeros(2, dtype=dtype))
        self.mhc_bias_res_attn = nn.Parameter(torch.zeros(2, 2, dtype=dtype))
        self.mhc_bias_res_mlp = nn.Parameter(torch.zeros(2, 2, dtype=dtype))
        self.mhc_phi_fused_attn = nn.Parameter(torch.randn(hidden_size, 2, dtype=dtype) * 0.02)
        self.mhc_phi_fused_mlp = nn.Parameter(torch.randn(hidden_size, 2, dtype=dtype) * 0.02)

        self.attention = MockAttention(
            hidden_size, num_heads, num_modalities=num_modalities, dtype=dtype
        )
        if is_mm:
            self.mlp = MockDenseMLP(
                hidden_size, intermediate_size, num_modalities=3, dtype=dtype
            )
        else:
            self.mlp = MockMoEMLP(
                hidden_size, intermediate_size, num_heads=num_heads, dtype=dtype
            )

    def _mhc_scale(self, x: torch.Tensor, alpha: nn.Parameter, bias: nn.Parameter, phi: nn.Parameter):
        n_x = self.mhc_norm(x).float()
        gate = 1.0 + 0.05 * torch.tanh(
            alpha.float().mean() + bias.float().mean() + (n_x @ phi.float()).mean(dim=-1, keepdim=True)
        )
        return (x.float() * gate).to(x.dtype)

    def forward(self, x_vid: torch.Tensor, x_aud: torch.Tensor, x_txt: torch.Tensor):
        v_in = self._mhc_scale(
            x_vid, self.mhc_alpha_pre_attn, self.mhc_bias_pre_attn, self.mhc_phi_fused_attn
        )
        a_in = self._mhc_scale(
            x_aud, self.mhc_alpha_pre_attn, self.mhc_bias_pre_attn, self.mhc_phi_fused_attn
        )
        t_in = self._mhc_scale(
            x_txt, self.mhc_alpha_pre_attn, self.mhc_bias_pre_attn, self.mhc_phi_fused_attn
        )
        av, aa, at = self.attention(v_in, a_in, t_in)
        res_v = self.mhc_alpha_res_attn.float() * x_vid.float() + self.mhc_alpha_post_attn.float() * av.float()
        res_a = self.mhc_alpha_res_attn.float() * x_aud.float() + self.mhc_alpha_post_attn.float() * aa.float()
        res_t = self.mhc_alpha_res_attn.float() * x_txt.float() + self.mhc_alpha_post_attn.float() * at.float()
        res_v = res_v + 0.01 * self.mhc_bias_res_attn.float().mean() + 0.01 * self.mhc_bias_post_attn.float().mean()

        mv_in = self._mhc_scale(
            res_v.to(x_vid.dtype), self.mhc_alpha_pre_mlp, self.mhc_bias_pre_mlp, self.mhc_phi_fused_mlp
        )
        ma_in = self._mhc_scale(
            res_a.to(x_aud.dtype), self.mhc_alpha_pre_mlp, self.mhc_bias_pre_mlp, self.mhc_phi_fused_mlp
        )
        mt_in = self._mhc_scale(
            res_t.to(x_txt.dtype), self.mhc_alpha_pre_mlp, self.mhc_bias_pre_mlp, self.mhc_phi_fused_mlp
        )
        mv, ma, mt = self.mlp(mv_in, ma_in, mt_in)
        out_v = self.mhc_alpha_res_mlp.float() * res_v + self.mhc_alpha_post_mlp.float() * mv.float()
        out_a = self.mhc_alpha_res_mlp.float() * res_a + self.mhc_alpha_post_mlp.float() * ma.float()
        out_t = self.mhc_alpha_res_mlp.float() * res_t + self.mhc_alpha_post_mlp.float() * mt.float()
        out_v = out_v + 0.01 * self.mhc_bias_res_mlp.float().mean() + 0.01 * self.mhc_bias_post_mlp.float().mean()
        return out_v.to(x_vid.dtype), out_a.to(x_aud.dtype), out_txt_cast(out_t, x_txt.dtype)


def out_txt_cast(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return t.to(dtype)


class MockPreAdapter(nn.Module):
    def __init__(
        self,
        video_ch: int,
        audio_ch: int,
        txt_dim: int,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.video_proj = nn.Linear(video_ch, hidden_size, dtype=dtype)
        self.audio_proj = nn.Linear(audio_ch, hidden_size, dtype=dtype)
        self.txt_proj = nn.Linear(txt_dim, hidden_size, dtype=dtype)
        self.time_proj = nn.Linear(1, hidden_size, dtype=dtype)

    def forward(
        self,
        video_t: torch.Tensor,
        audio_t: torch.Tensor,
        context: torch.Tensor,
        sigma: torch.Tensor,
    ):
        B, C, T, H, W = video_t.shape
        v_seq = video_t.permute(0, 2, 3, 4, 1).reshape(B, T * H * W, C)
        t_emb = self.time_proj(sigma.reshape(1, 1, 1).to(self.time_proj.weight.dtype))
        xv = self.video_proj(v_seq.to(self.video_proj.weight.dtype)) + t_emb
        xa = self.audio_proj(audio_t.to(self.audio_proj.weight.dtype)) + t_emb
        if context.shape[1] == 0:
            xt = torch.zeros(B, 1, xv.shape[-1], dtype=xv.dtype, device=xv.device)
        else:
            xt = self.txt_proj(context.to(self.txt_proj.weight.dtype))
        return xv, xa, xt


class MockPostAdapter(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        video_ch: int,
        audio_ch: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.final_norm_video = MockNorm(hidden_size, dtype=dtype)
        self.final_norm_audio = MockNorm(hidden_size, dtype=dtype)
        self.final_linear_video = nn.Linear(hidden_size, video_ch, dtype=dtype)
        self.final_linear_audio = nn.Linear(hidden_size, audio_ch, dtype=dtype)

    def forward(self, xv: torch.Tensor, xa: torch.Tensor, video_shape: tuple[int, ...]):
        B, C, T, H, W = video_shape
        v_out = self.final_linear_video(self.final_norm_video(xv).to(self.final_linear_video.weight.dtype))
        v_out = v_out.reshape(B, T, H, W, C).permute(0, 4, 1, 2, 3).contiguous()
        a_out = self.final_linear_audio(self.final_norm_audio(xa).to(self.final_linear_audio.weight.dtype))
        return v_out.float(), a_out.float()


class MockMagi2Model(nn.Module):
    """Realistic miniature MAGI-2 denoiser (2 mm_layers + 1 MoE layer)."""

    def __init__(
        self,
        hidden_size: int = 32,
        num_heads: int = 2,
        intermediate_size: int = 48,
        video_channels: int = 4,
        audio_channels: int = 8,
        txt_dim: int = 16,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.video_channels = video_channels
        self.audio_channels = audio_channels
        self.txt_dim = txt_dim
        self.pre_adapter = MockPreAdapter(
            video_channels, audio_channels, txt_dim, hidden_size, dtype=dtype
        )
        self.layers = nn.ModuleList(
            [
                MockTransformerLayer(hidden_size, num_heads, intermediate_size, is_mm=True, dtype=dtype),
                MockTransformerLayer(hidden_size, num_heads, intermediate_size, is_mm=True, dtype=dtype),
                MockTransformerLayer(hidden_size, num_heads, intermediate_size, is_mm=False, dtype=dtype),
            ]
        )
        self.post_adapter = MockPostAdapter(
            hidden_size, video_channels, audio_channels, dtype=dtype
        )

    def forward(
        self,
        video_t: torch.Tensor,
        audio_t: torch.Tensor,
        context: torch.Tensor,
        sigma: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xv, xa, xt = self.pre_adapter(video_t, audio_t, context, sigma)
        for layer in self.layers:
            xv, xa, xt = layer(xv, xa, xt)
        return self.post_adapter(xv, xa, video_t.shape)


def make_synthetic_batch(
    video_channels: int = 4,
    audio_channels: int = 8,
    txt_dim: int = 16,
    frames: int = 2,
    height: int = 2,
    width: int = 2,
    audio_len: int = 6,
    txt_len: int = 4,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "video": torch.randn(1, video_channels, frames, height, width, generator=g, dtype=torch.float32),
        "audio": torch.randn(1, audio_len, audio_channels, generator=g, dtype=torch.float32),
        "text": torch.randn(1, txt_len, txt_dim, generator=g, dtype=torch.float32),
        "empty_text": torch.zeros(1, 0, txt_dim, dtype=torch.float32),
    }
