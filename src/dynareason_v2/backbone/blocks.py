"""Pure-functional ORLM-compatible Qwen3.5/Core-v2 GatedDeltaNet, Full-Attention, and SwiGLU blocks (0 class)."""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F


def rmsnorm_qwen35(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-centered RMSNorm matching ORLM & Qwen3.5: (1 + weight) * x / sqrt(mean(x^2) + eps)."""
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    out = x_f * inv_rms * (1.0 + weight.to(device=x.device, dtype=torch.float32))
    return out.to(dtype=x.dtype)


def rmsnorm_gated(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standard RMSNormGated matching ORLM linear_attn.norm (NO +1.0): w * rmsnorm(x) * silu(z)."""
    x_f = x.float()
    z_f = z.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    out = x_f * inv_rms * weight.to(device=x.device, dtype=torch.float32) * F.silu(z_f)
    return out.to(dtype=x.dtype)


def swiglu_mlp(
    h: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Pure SwiGLU MLP: down(silu(gate(h)) * up(h))."""
    dt = h.dtype
    gate = F.linear(h, w_gate.to(device=h.device, dtype=dt))
    up = F.linear(h, w_up.to(device=h.device, dtype=dt))
    return F.linear(F.silu(gate) * up, w_down.to(device=h.device, dtype=dt))


def apply_partial_rope_neox(
    x: torch.Tensor,
    pos_ids: torch.Tensor,
    *,
    rot_dim: int,
    theta: float = 10000000.0,
) -> torch.Tensor:
    """Apply NeoX split-half partial RoPE over x[..., :rot_dim] matching ORLM mrope_3d.cu."""
    # x: [B, T, H, D], pos_ids: [B, T]
    if rot_dim <= 0:
        return x
    half = rot_dim // 2
    x_f = x.float()
    x_rot = x_f[..., :rot_dim]
    x_pass = x_f[..., rot_dim:]

    j = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = float(theta) ** (-2.0 * j / float(rot_dim))
    angles = pos_ids.to(device=x.device, dtype=torch.float32).unsqueeze(-1) * inv_freq  # [B, T, half]
    cos = torch.cos(angles).unsqueeze(2)  # [B, T, 1, half]
    sin = torch.sin(angles).unsqueeze(2)

    x0 = x_rot[..., :half]
    x1 = x_rot[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return torch.cat([y0, y1, x_pass], dim=-1).to(dtype=x.dtype)


def init_gdn_layer_params(
    cfg: Mapping[str, Any],
    *,
    layer_idx: int,
    seed: int = 0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize pure parameter dict for one GatedDeltaNet (linear_attention) layer."""
    g = torch.Generator(device="cpu").manual_seed(seed + layer_idx * 97 + 11)
    d = int(cfg["hidden_size"])
    ff = int(cfg["intermediate_size"])
    hk, hv = int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"])
    dk, dv = int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"])
    ks = int(cfg["linear_conv_kernel_dim"])
    qkv_dim = 2 * hk * dk + hv * dv
    v_dim = hv * dv

    def _mat(rows: int, cols: int, scale_mul: float = 1.0) -> torch.Tensor:
        s = (0.02 * scale_mul)
        return (torch.randn((rows, cols), generator=g, dtype=torch.float32) * s).to(device=device, dtype=dtype)

    return {
        "input_layernorm.weight": torch.zeros(d, device=device, dtype=torch.float32),
        "post_attention_layernorm.weight": torch.zeros(d, device=device, dtype=torch.float32),
        "linear_attn.in_proj_qkv.weight": _mat(qkv_dim, d),
        "linear_attn.in_proj_z.weight": _mat(v_dim, d),
        "linear_attn.in_proj_a.weight": _mat(hv, d),
        "linear_attn.in_proj_b.weight": _mat(hv, d),
        "linear_attn.conv1d.weight": (torch.randn((qkv_dim, 1, ks), generator=g, dtype=torch.float32) * 0.1).to(device=device, dtype=torch.float32),
        "linear_attn.dt_bias": torch.zeros(hv, device=device, dtype=torch.float32),
        "linear_attn.A_log": torch.full((hv,), -1.0, device=device, dtype=torch.float32),
        "linear_attn.norm.weight": torch.ones(dv, device=device, dtype=torch.float32),
        "linear_attn.out_proj.weight": _mat(d, v_dim, scale_mul=1.0 / math.sqrt(max(int(cfg["num_hidden_layers"]), 1))),
        "mlp.gate_proj.weight": _mat(ff, d),
        "mlp.up_proj.weight": _mat(ff, d),
        "mlp.down_proj.weight": _mat(d, ff, scale_mul=1.0 / math.sqrt(max(int(cfg["num_hidden_layers"]), 1))),
    }


def init_full_attn_layer_params(
    cfg: Mapping[str, Any],
    *,
    layer_idx: int,
    seed: int = 0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize pure parameter dict for one Full-Attention (GQA + QK-Norm + OutputGate) layer."""
    g = torch.Generator(device="cpu").manual_seed(seed + layer_idx * 97 + 23)
    d = int(cfg["hidden_size"])
    ff = int(cfg["intermediate_size"])
    ha, hkv, hd = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])

    def _mat(rows: int, cols: int, scale_mul: float = 1.0) -> torch.Tensor:
        return (torch.randn((rows, cols), generator=g, dtype=torch.float32) * (0.02 * scale_mul)).to(device=device, dtype=dtype)

    res_scale = 1.0 / math.sqrt(max(int(cfg["num_hidden_layers"]), 1))
    return {
        "input_layernorm.weight": torch.zeros(d, device=device, dtype=torch.float32),
        "post_attention_layernorm.weight": torch.zeros(d, device=device, dtype=torch.float32),
        "self_attn.q_proj.weight": _mat(ha * hd * 2, d),
        "self_attn.k_proj.weight": _mat(hkv * hd, d),
        "self_attn.v_proj.weight": _mat(hkv * hd, d),
        "self_attn.o_proj.weight": _mat(d, ha * hd, scale_mul=res_scale),
        "self_attn.q_norm.weight": torch.zeros(hd, device=device, dtype=torch.float32),
        "self_attn.k_norm.weight": torch.zeros(hd, device=device, dtype=torch.float32),
        "mlp.gate_proj.weight": _mat(ff, d),
        "mlp.up_proj.weight": _mat(ff, d),
        "mlp.down_proj.weight": _mat(d, ff, scale_mul=res_scale),
    }


def forward_gdn_token_mixer(
    h_norm: torch.Tensor,
    lw: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
) -> torch.Tensor:
    """Exact GatedDeltaNet token mixer matching ORLM cuda/deltanet/ (supports autograd)."""
    bsz, seq_len, _ = h_norm.shape
    dev, dt = h_norm.device, h_norm.dtype
    hk, hv = int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"])
    dk, dv = int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"])
    ks = int(cfg["linear_conv_kernel_dim"])
    eps = float(cfg["rms_norm_eps"])

    qkv = F.linear(h_norm, lw["linear_attn.in_proj_qkv.weight"].to(device=dev, dtype=dt))
    z = F.linear(h_norm, lw["linear_attn.in_proj_z.weight"].to(device=dev, dtype=dt))
    a_raw = F.linear(h_norm.float(), lw["linear_attn.in_proj_a.weight"].to(device=dev, dtype=torch.float32))
    b_raw = F.linear(h_norm.float(), lw["linear_attn.in_proj_b.weight"].to(device=dev, dtype=torch.float32))

    # Causal depthwise conv1d + SiLU matching decode.cu:93-95
    conv_w = lw["linear_attn.conv1d.weight"].to(device=dev, dtype=torch.float32)
    qkv_t = F.pad(qkv.float().transpose(1, 2), (ks - 1, 0))
    qkv_conv = F.silu(F.conv1d(qkv_t, conv_w, groups=conv_w.shape[0])).transpose(1, 2)

    kd = hk * dk
    q = qkv_conv[..., :kd].reshape(bsz, seq_len, hk, dk)
    k = qkv_conv[..., kd : 2 * kd].reshape(bsz, seq_len, hk, dk)
    v = qkv_conv[..., 2 * kd :].reshape(bsz, seq_len, hv, dv)

    # L2 normalize q and k + scale q by 1/sqrt(dk)
    q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(float(dk)))
    k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    if hv != hk:
        rep = hv // hk
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    dt_bias = lw["linear_attn.dt_bias"].to(device=dev, dtype=torch.float32)
    a_neg_exp = -torch.exp(lw["linear_attn.A_log"].to(device=dev, dtype=torch.float32))
    decay = torch.exp(a_neg_exp.view(1, 1, hv) * F.softplus(a_raw + dt_bias.view(1, 1, hv)))
    beta = torch.sigmoid(b_raw)

    # Exact recurrent Gated Delta Rule: S_t = decay_t * S_{t-1} + beta_t * (v_t - S_{t-1} @ k_t) k_t^T
    state = torch.zeros((bsz, hv, dv, dk), device=dev, dtype=torch.float32)
    outs: list[torch.Tensor] = []
    for t in range(seq_len):
        kt = k[:, t]  # [B, Hv, Dk]
        qt = q[:, t]
        vt = v[:, t]
        gt = decay[:, t].unsqueeze(-1).unsqueeze(-1)
        bt = beta[:, t].unsqueeze(-1)
        state = state * gt
        kv_mem = torch.einsum("bhvk,bhk->bhv", state, kt)
        delta = (vt - kv_mem) * bt
        state = state + torch.einsum("bhv,bhk->bhvk", delta, kt)
        ot = torch.einsum("bhvk,bhk->bhv", state, qt)
        outs.append(ot)

    o_seq = torch.stack(outs, dim=1)  # [B, T, Hv, Dv]
    z_seq = z.reshape(bsz, seq_len, hv, dv)
    o_gated = rmsnorm_gated(o_seq, z_seq, lw["linear_attn.norm.weight"], eps=eps).reshape(bsz, seq_len, hv * dv)
    return F.linear(o_gated.to(dtype=dt), lw["linear_attn.out_proj.weight"].to(device=dev, dtype=dt))


def quantize_fp8_e4m3_per_head(x: torch.Tensor) -> torch.Tensor:
    """Simulate ORLM k_qk_norm_rope_fp8_kv_write per-head E4M3FN KV quantization."""
    xf = x.float()
    scale = torch.clamp(xf.abs().amax(dim=-1, keepdim=True) / 448.0, min=1e-7).to(torch.float16).float()
    return (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale


def forward_full_attn_token_mixer(
    h_norm: torch.Tensor,
    lw: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    pos_ids: torch.Tensor,
    *,
    simulate_orlm_fp8_kv: bool = False,
) -> torch.Tensor:
    """Exact GQA + QK-Norm + OutputGate + NeoX partial RoPE matching ORLM self_attn."""
    bsz, seq_len, _ = h_norm.shape
    dev, dt = h_norm.device, h_norm.dtype
    ha, hkv, hd = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
    eps = float(cfg["rms_norm_eps"])

    qg = F.linear(h_norm, lw["self_attn.q_proj.weight"].to(device=dev, dtype=dt)).reshape(bsz, seq_len, ha, 2 * hd)
    q_raw, gate = qg[..., :hd], qg[..., hd:]
    k_raw = F.linear(h_norm, lw["self_attn.k_proj.weight"].to(device=dev, dtype=dt)).reshape(bsz, seq_len, hkv, hd)
    v = F.linear(h_norm, lw["self_attn.v_proj.weight"].to(device=dev, dtype=dt)).reshape(bsz, seq_len, hkv, hd)

    q = rmsnorm_qwen35(q_raw, lw["self_attn.q_norm.weight"], eps=eps)
    k = rmsnorm_qwen35(k_raw, lw["self_attn.k_norm.weight"], eps=eps)
    q = apply_partial_rope_neox(q, pos_ids, rot_dim=int(cfg["rotary_dim"]), theta=float(cfg["rope_theta"]))
    k = apply_partial_rope_neox(k, pos_ids, rot_dim=int(cfg["rotary_dim"]), theta=float(cfg["rope_theta"]))

    if simulate_orlm_fp8_kv:
        k = quantize_fp8_e4m3_per_head(k)
        v = quantize_fp8_e4m3_per_head(v)
    if ha != hkv:
        rep = ha // hkv
        k = k.repeat_interleave(rep, dim=2)
        v = v.repeat_interleave(rep, dim=2)

    attn_out = F.scaled_dot_product_attention(
        q.float().transpose(1, 2),
        k.float().transpose(1, 2),
        v.float().transpose(1, 2),
        is_causal=True,
    ).transpose(1, 2)  # [B, T, Ha, Hd]

    gated = (attn_out * torch.sigmoid(gate.float())).reshape(bsz, seq_len, ha * hd).to(dtype=dt)
    return F.linear(gated, lw["self_attn.o_proj.weight"].to(device=dev, dtype=dt))
