"""Pure-functional exact WY chunkwise-parallel GatedDeltaNet kernel in pure PyTorch (0 class, 1e-5 parity)."""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from dynareason_v2.backbone.blocks import rmsnorm_gated


def chunkwise_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact WY chunkwise-parallel Gated Delta Rule matching recurrent S_t = g_t S_{t-1} + b_t(v_t - g_t S_{t-1} k_t)k_t^T.

    Shapes: q/k [B, H, T, Dk], v [B, H, T, Dv], log_decay/beta [B, H, T] (log_decay <= 0).
    Returns: o [B, H, T, Dv] in float32.
    """
    bsz, n_h, seq_len, dk = q.shape
    dv = int(v.shape[-1])
    cs = max(1, min(int(chunk_size), seq_len))
    pad_len = (cs - (seq_len % cs)) % cs

    q_f, k_f, v_f = q.float(), k.float(), v.float()
    lg_f, b_f = log_decay.float(), beta.float()
    if pad_len > 0:
        q_f = F.pad(q_f, (0, 0, 0, pad_len))
        k_f = F.pad(k_f, (0, 0, 0, pad_len))
        v_f = F.pad(v_f, (0, 0, 0, pad_len))
        lg_f = F.pad(lg_f, (0, pad_len))
        b_f = F.pad(b_f, (0, pad_len))

    t_pad = seq_len + pad_len
    n_c = t_pad // cs
    qc = q_f.reshape(bsz, n_h, n_c, cs, dk)
    kc = k_f.reshape(bsz, n_h, n_c, cs, dk)
    vc = v_f.reshape(bsz, n_h, n_c, cs, dv)
    lgc = lg_f.reshape(bsz, n_h, n_c, cs)
    bc = b_f.reshape(bsz, n_h, n_c, cs)

    # Cumulative log-decay G_i <= 0 inside each chunk; G_i - G_j <= 0 for all i >= j -> bounded exp in (0, 1]
    g_cum = lgc.cumsum(dim=-1)  # [B, H, Nc, C]
    g_exp = torch.exp(g_cum).unsqueeze(-1)  # [B, H, Nc, C, 1]
    dev = q.device
    tril_incl = torch.tril(torch.ones((cs, cs), device=dev, dtype=torch.bool), diagonal=0)
    tril_strict = torch.tril(torch.ones((cs, cs), device=dev, dtype=torch.bool), diagonal=-1)
    diff_g = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
    decay_mat_incl = torch.where(tril_incl, torch.exp(diff_g), torch.zeros_like(diff_g))
    decay_mat_strict = torch.where(tril_strict, torch.exp(diff_g), torch.zeros_like(diff_g))

    # Build unit lower-triangular WY system (I + M) where M_{i,j} = 1_{i>j} * beta_i * exp(G_i - G_j) * <k_i, k_j>
    kk = torch.matmul(kc, kc.transpose(-1, -2))  # [B, H, Nc, C, C]
    eye_c = torch.eye(cs, device=dev, dtype=torch.float32)
    a_mat = eye_c + bc.unsqueeze(-1) * decay_mat_strict * kk

    # Solve (I + M) [U_base, W] = [beta * V, beta * exp(G) * K] across ALL chunks in one batched triangular solve
    rhs_v = bc.unsqueeze(-1) * vc
    rhs_k = (bc.unsqueeze(-1) * g_exp) * kc
    sol = torch.linalg.solve_triangular(a_mat, torch.cat([rhs_v, rhs_k], dim=-1), upper=False, unitriangular=True)
    u_base = sol[..., :dv]  # [B, H, Nc, C, Dv]
    w_mat = sol[..., dv:]   # [B, H, Nc, C, Dk]

    # Precompute intra-chunk QK decay matrix P = tril(exp(G_i - G_j) * <q_i, k_j>) and inter-chunk scaled Q/K
    p_mat = decay_mat_incl * torch.matmul(qc, kc.transpose(-1, -2))  # [B, H, Nc, C, C]
    q_scaled = qc * g_exp  # [B, H, Nc, C, Dk]
    g_end = g_cum[..., -1:]  # [B, H, Nc, 1]
    k_to_end = kc * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)  # [B, H, Nc, C, Dk]
    chunk_decay = torch.exp(g_end).unsqueeze(-1)  # [B, H, Nc, 1, 1]

    # Use FP16/BF16 Tensor Cores for large chunk matmuls when running under CUDA autocast while keeping state/solve FP32
    mm_dt = torch.get_autocast_gpu_dtype() if (dev.type == "cuda" and torch.is_autocast_enabled()) else torch.float32
    w_mm, p_mm, q_mm, k_mm = w_mat.to(mm_dt), p_mat.to(mm_dt), q_scaled.to(mm_dt), k_to_end.to(mm_dt)
    state = torch.zeros((bsz, n_h, dv, dk), device=dev, dtype=torch.float32)
    out_chunks: list[torch.Tensor] = []
    for ci in range(n_c):
        st_t = state.transpose(-1, -2).to(mm_dt)  # [B, H, Dk, Dv]
        u_corr = u_base[:, :, ci] - torch.matmul(w_mm[:, :, ci], st_t).float()
        u_mm = u_corr.to(mm_dt)
        o_c = torch.matmul(q_mm[:, :, ci], st_t).float() + torch.matmul(p_mm[:, :, ci], u_mm).float()
        out_chunks.append(o_c)
        state = state * chunk_decay[:, :, ci] + torch.matmul(u_mm.transpose(-1, -2), k_mm[:, :, ci]).float()

    out = torch.cat(out_chunks, dim=2)  # [B, H, T_pad, Dv]
    return out[:, :, :seq_len, :]


def forward_gdn_token_mixer_chunked(
    h_norm: torch.Tensor,
    lw: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Exact chunkwise-parallel GatedDeltaNet token mixer matching ORLM & blocks.forward_gdn_token_mixer."""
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

    conv_w = lw["linear_attn.conv1d.weight"].to(device=dev, dtype=torch.float32)
    qkv_t = F.pad(qkv.float().transpose(1, 2), (ks - 1, 0))
    qkv_conv = F.silu(F.conv1d(qkv_t, conv_w, groups=conv_w.shape[0])).transpose(1, 2)

    kd = hk * dk
    q = qkv_conv[..., :kd].reshape(bsz, seq_len, hk, dk)
    k = qkv_conv[..., kd : 2 * kd].reshape(bsz, seq_len, hk, dk)
    v = qkv_conv[..., 2 * kd :].reshape(bsz, seq_len, hv, dv)

    q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(float(dk)))
    k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    if hv != hk:
        rep = hv // hk
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    dt_bias = lw["linear_attn.dt_bias"].to(device=dev, dtype=torch.float32)
    a_neg_exp = -torch.exp(lw["linear_attn.A_log"].to(device=dev, dtype=torch.float32))
    log_decay = (a_neg_exp.view(1, 1, hv) * F.softplus(a_raw + dt_bias.view(1, 1, hv))).transpose(1, 2)
    beta = torch.sigmoid(b_raw).transpose(1, 2)

    o_bh = chunkwise_gated_delta_rule(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), log_decay, beta, chunk_size=chunk_size
    )
    o_seq = o_bh.transpose(1, 2)
    z_seq = z.reshape(bsz, seq_len, hv, dv)
    o_gated = rmsnorm_gated(o_seq, z_seq, lw["linear_attn.norm.weight"], eps=eps).reshape(bsz, seq_len, hv * dv)
    return F.linear(o_gated.to(dtype=dt), lw["linear_attn.out_proj.weight"].to(device=dev, dtype=dt))
