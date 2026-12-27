"""Pure-functional exact chunked-WY prefill + KV/GDN recurrent cache for 20x faster Core-v3 greedy decode (0 class)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from .blocks import apply_partial_rope_neox, rmsnorm_gated, rmsnorm_qwen35, swiglu_mlp
from .core_v3_loop import apply_mrope_3d_neox, build_core_v3_mrope_positions, inject_vision_embeddings


def _chunked_gdn_with_final_state(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, log_decay: torch.Tensor, beta: torch.Tensor, chunk_size: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, n_h, seq_len, dk = q.shape
    dv = int(v.shape[-1])
    cs = max(1, min(int(chunk_size), seq_len))
    pad = (cs - (seq_len % cs)) % cs
    q_f, k_f, v_f, lg_f, b_f = q.float(), k.float(), v.float(), log_decay.float(), beta.float()
    if pad > 0:
        q_f, k_f, v_f = F.pad(q_f, (0, 0, 0, pad)), F.pad(k_f, (0, 0, 0, pad)), F.pad(v_f, (0, 0, 0, pad))
        lg_f, b_f = F.pad(lg_f, (0, pad)), F.pad(b_f, (0, pad))
    n_c = (seq_len + pad) // cs
    qc, kc, vc = q_f.reshape(bsz, n_h, n_c, cs, dk), k_f.reshape(bsz, n_h, n_c, cs, dk), v_f.reshape(bsz, n_h, n_c, cs, dv)
    lgc, bc = lg_f.reshape(bsz, n_h, n_c, cs), b_f.reshape(bsz, n_h, n_c, cs)
    g_cum = lgc.cumsum(dim=-1)
    g_exp = torch.exp(g_cum).unsqueeze(-1)
    dev = q.device
    tril_i = torch.tril(torch.ones((cs, cs), device=dev, dtype=torch.bool), diagonal=0)
    tril_s = torch.tril(torch.ones((cs, cs), device=dev, dtype=torch.bool), diagonal=-1)
    diff_g = (g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)).clamp(max=0.0)
    d_incl, d_strict = torch.where(tril_i, torch.exp(diff_g), torch.zeros_like(diff_g)), torch.where(tril_s, torch.exp(diff_g), torch.zeros_like(diff_g))
    a_mat = torch.eye(cs, device=dev, dtype=torch.float32) + bc.unsqueeze(-1) * d_strict * torch.matmul(kc, kc.transpose(-1, -2))
    sol = torch.linalg.solve_triangular(a_mat, torch.cat([bc.unsqueeze(-1) * vc, (bc.unsqueeze(-1) * g_exp) * kc], dim=-1), upper=False, unitriangular=True)
    u_base, w_mat = sol[..., :dv], sol[..., dv:]
    p_mat = d_incl * torch.matmul(qc, kc.transpose(-1, -2))
    q_sc = qc * g_exp
    g_end = g_cum[..., -1:]
    k_end = kc * torch.exp((g_end - g_cum).clamp(max=0.0)).unsqueeze(-1)
    c_dec = torch.exp(g_end).unsqueeze(-1)
    mm_dt = torch.get_autocast_gpu_dtype() if (dev.type == "cuda" and torch.is_autocast_enabled()) else torch.float32
    w_mm, p_mm, q_mm, k_mm = w_mat.to(mm_dt), p_mat.to(mm_dt), q_sc.to(mm_dt), k_end.to(mm_dt)
    state = torch.zeros((bsz, n_h, dv, dk), device=dev, dtype=torch.float32)
    outs: list[torch.Tensor] = []
    for ci in range(n_c):
        st_t = state.transpose(-1, -2).to(mm_dt)
        u_mm = (u_base[:, :, ci] - torch.matmul(w_mm[:, :, ci], st_t).float()).to(mm_dt)
        outs.append(torch.matmul(q_mm[:, :, ci], st_t).float() + torch.matmul(p_mm[:, :, ci], u_mm).float())
        state = state * c_dec[:, :, ci] + torch.matmul(u_mm.transpose(-1, -2), k_mm[:, :, ci]).float()
    return torch.cat(outs, dim=2)[:, :, :seq_len, :], state


def _gdn_prefill_with_state(h_norm: torch.Tensor, lw: Mapping[str, torch.Tensor], cfg: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    bsz, seq_len, _ = h_norm.shape
    dev, dt = h_norm.device, h_norm.dtype
    hk, hv, dk, dv, ks = int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"]), int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"]), int(cfg["linear_conv_kernel_dim"])
    qkv = F.linear(h_norm, lw["linear_attn.in_proj_qkv.weight"].to(device=dev, dtype=dt))
    z = F.linear(h_norm, lw["linear_attn.in_proj_z.weight"].to(device=dev, dtype=dt))
    a_raw = F.linear(h_norm.float(), lw["linear_attn.in_proj_a.weight"].to(device=dev, dtype=torch.float32))
    b_raw = F.linear(h_norm.float(), lw["linear_attn.in_proj_b.weight"].to(device=dev, dtype=torch.float32))
    conv_w = lw["linear_attn.conv1d.weight"].to(device=dev, dtype=torch.float32)
    qkv_f = qkv.float().transpose(1, 2)
    conv_buf = qkv_f[:, :, -(ks - 1) :].contiguous() if seq_len >= ks - 1 else F.pad(qkv_f, (ks - 1 - seq_len, 0)).contiguous()
    qkv_conv = F.silu(F.conv1d(F.pad(qkv_f, (ks - 1, 0)), conv_w, groups=conv_w.shape[0])).transpose(1, 2)
    kd = hk * dk
    q, k, v = qkv_conv[..., :kd].reshape(bsz, seq_len, hk, dk), qkv_conv[..., kd : 2 * kd].reshape(bsz, seq_len, hk, dk), qkv_conv[..., 2 * kd :].reshape(bsz, seq_len, hv, dv)
    q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(float(dk)))
    k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    if hv != hk:
        q, k = q.repeat_interleave(hv // hk, dim=2), k.repeat_interleave(hv // hk, dim=2)
    dt_bias = lw["linear_attn.dt_bias"].to(device=dev, dtype=torch.float32)
    log_decay = ((-torch.exp(lw["linear_attn.A_log"].to(device=dev, dtype=torch.float32))).view(1, 1, hv) * F.softplus(a_raw + dt_bias.view(1, 1, hv))).transpose(1, 2)
    beta = torch.sigmoid(b_raw).transpose(1, 2)
    o_bh, state = _chunked_gdn_with_final_state(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), log_decay, beta)
    o_gated = rmsnorm_gated(o_bh.transpose(1, 2), z.reshape(bsz, seq_len, hv, dv), lw["linear_attn.norm.weight"], eps=float(cfg["rms_norm_eps"])).reshape(bsz, seq_len, hv * dv)
    return F.linear(o_gated.to(dtype=dt), lw["linear_attn.out_proj.weight"].to(device=dev, dtype=dt)), {"conv": conv_buf, "state": state}


def _gdn_step_with_state(h_norm: torch.Tensor, lw: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], st: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    bsz, dev, dt = int(h_norm.shape[0]), h_norm.device, h_norm.dtype
    hk, hv, dk, dv = int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"]), int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"])
    qkv = F.linear(h_norm, lw["linear_attn.in_proj_qkv.weight"].to(device=dev, dtype=dt))
    z = F.linear(h_norm, lw["linear_attn.in_proj_z.weight"].to(device=dev, dtype=dt))
    a_raw = F.linear(h_norm.float(), lw["linear_attn.in_proj_a.weight"].to(device=dev, dtype=torch.float32))
    b_raw = F.linear(h_norm.float(), lw["linear_attn.in_proj_b.weight"].to(device=dev, dtype=torch.float32))
    conv_w = lw["linear_attn.conv1d.weight"].to(device=dev, dtype=torch.float32).squeeze(1)
    win = torch.cat([st["conv"], qkv.float().transpose(1, 2)], dim=2)
    qkv_c = F.silu((win * conv_w.unsqueeze(0)).sum(dim=-1))
    kd = hk * dk
    q, k, v = qkv_c[:, :kd].reshape(bsz, hk, dk), qkv_c[:, kd : 2 * kd].reshape(bsz, hk, dk), qkv_c[:, 2 * kd :].reshape(bsz, hv, dv)
    q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(float(dk)))
    k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    if hv != hk:
        q, k = q.repeat_interleave(hv // hk, dim=1), k.repeat_interleave(hv // hk, dim=1)
    dt_bias = lw["linear_attn.dt_bias"].to(device=dev, dtype=torch.float32)
    decay = torch.exp((-torch.exp(lw["linear_attn.A_log"].to(device=dev, dtype=torch.float32))).view(1, hv) * F.softplus(a_raw[:, 0] + dt_bias.view(1, hv)))
    beta = torch.sigmoid(b_raw[:, 0])
    state = st["state"] * decay.unsqueeze(-1).unsqueeze(-1)
    delta = (v - torch.einsum("bhvk,bhk->bhv", state, k)) * beta.unsqueeze(-1)
    state = state + torch.einsum("bhv,bhk->bhvk", delta, k)
    ot = torch.einsum("bhvk,bhk->bhv", state, q).unsqueeze(1)
    o_gated = rmsnorm_gated(ot, z.reshape(bsz, 1, hv, dv), lw["linear_attn.norm.weight"], eps=float(cfg["rms_norm_eps"])).reshape(bsz, 1, hv * dv)
    return F.linear(o_gated.to(dtype=dt), lw["linear_attn.out_proj.weight"].to(device=dev, dtype=dt)), {"conv": win[:, :, 1:].contiguous(), "state": state}


def prefill_core_v3_cache(
    input_ids: torch.Tensor, params: Mapping[str, Any], cfg: Mapping[str, Any],
    *, vision_embeds: torch.Tensor | None = None, image_grid_thw: Sequence[tuple[int, int, int]] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run one chunked-WY prefill pass returning last-token logits `[B, V]` and pure-functional cache dict."""
    dev, ew = input_ids.device, params["embed_tokens.weight"].to(device=input_ids.device)
    x = inject_vision_embeddings(F.embedding(input_ids, ew), input_ids, vision_embeds, image_pad_id=int(cfg["special_tokens"]["<image_pad>"]))
    use_mrope = bool(image_grid_thw)
    pos_3d, mrope_delta = build_core_v3_mrope_positions(input_ids, cfg, image_grid_thw=image_grid_thw)
    eps, ha, hkv, hd = float(cfg["rms_norm_eps"]), int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
    layer_caches: list[dict[str, torch.Tensor]] = []
    for il, ltype in enumerate(cfg["layer_types"]):
        lw = params["layers"][il]
        h_in = rmsnorm_qwen35(x, lw["input_layernorm.weight"], eps=eps)
        if ltype == "linear_attention":
            attn_out, lc = _gdn_prefill_with_state(h_in, lw, cfg)
        else:
            bsz, slen, _ = h_in.shape
            qg = F.linear(h_in, lw["self_attn.q_proj.weight"].to(device=dev, dtype=h_in.dtype)).reshape(bsz, slen, ha, 2 * hd)
            q_r, gate = qg[..., :hd], qg[..., hd:]
            k_r = F.linear(h_in, lw["self_attn.k_proj.weight"].to(device=dev, dtype=h_in.dtype)).reshape(bsz, slen, hkv, hd)
            v = F.linear(h_in, lw["self_attn.v_proj.weight"].to(device=dev, dtype=h_in.dtype)).reshape(bsz, slen, hkv, hd)
            qn, kn = rmsnorm_qwen35(q_r, lw["self_attn.q_norm.weight"], eps=eps), rmsnorm_qwen35(k_r, lw["self_attn.k_norm.weight"], eps=eps)
            q = apply_mrope_3d_neox(qn, pos_3d, rot_dim=int(cfg["rotary_dim"]), mrope_section=tuple(cfg["mrope_section"]), theta=float(cfg["rope_theta"])) if use_mrope else apply_partial_rope_neox(qn, pos_3d[0], rot_dim=int(cfg["rotary_dim"]), theta=float(cfg["rope_theta"]))
            k = apply_mrope_3d_neox(kn, pos_3d, rot_dim=int(cfg["rotary_dim"]), mrope_section=tuple(cfg["mrope_section"]), theta=float(cfg["rope_theta"])) if use_mrope else apply_partial_rope_neox(kn, pos_3d[0], rot_dim=int(cfg["rotary_dim"]), theta=float(cfg["rope_theta"]))
            lc = {"k": k, "v": v}
            ke, ve = (k.repeat_interleave(ha // hkv, dim=2), v.repeat_interleave(ha // hkv, dim=2)) if ha != hkv else (k, v)
            ao = F.scaled_dot_product_attention(q.float().transpose(1, 2), ke.float().transpose(1, 2), ve.float().transpose(1, 2), is_causal=True).transpose(1, 2)
            attn_out = F.linear((ao * torch.sigmoid(gate.float())).reshape(bsz, slen, ha * hd).to(dtype=h_in.dtype), lw["self_attn.o_proj.weight"].to(device=dev, dtype=h_in.dtype))
        layer_caches.append(lc)
        x_p = x + attn_out
        x = x_p + swiglu_mlp(rmsnorm_qwen35(x_p, lw["post_attention_layernorm.weight"], eps=eps), lw["mlp.gate_proj.weight"], lw["mlp.up_proj.weight"], lw["mlp.down_proj.weight"])
    h_last = rmsnorm_qwen35(x[:, -1:, :], params["norm.weight"], eps=eps)
    return F.linear(h_last.to(dtype=ew.dtype), ew).float()[:, 0, :], {"layers": layer_caches, "seq_len": int(input_ids.shape[1]), "mrope_delta": int(mrope_delta), "use_mrope": use_mrope}


def step_core_v3_cache(token_ids: torch.Tensor, cache: Mapping[str, Any], params: Mapping[str, Any], cfg: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run one exact cached 1-token autoregressive decode step returning logits `[B, V]` and updated cache."""
    dev, ew = token_ids.device, params["embed_tokens.weight"].to(device=token_ids.device)
    x, bsz = F.embedding(token_ids, ew), int(token_ids.shape[0])
    pos_1d = torch.full((bsz, 1), int(cache["seq_len"]) + int(cache["mrope_delta"]), device=dev, dtype=torch.long)
    pos_3d = torch.stack([pos_1d, pos_1d, pos_1d], dim=0)
    eps, ha, hkv, hd = float(cfg["rms_norm_eps"]), int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
    next_caches: list[dict[str, torch.Tensor]] = []
    for il, ltype in enumerate(cfg["layer_types"]):
        lw, lc_old = params["layers"][il], cache["layers"][il]
        h_in = rmsnorm_qwen35(x, lw["input_layernorm.weight"], eps=eps)
        if ltype == "linear_attention":
            attn_out, lc = _gdn_step_with_state(h_in, lw, cfg, lc_old)
        else:
            qg = F.linear(h_in, lw["self_attn.q_proj.weight"].to(device=dev, dtype=h_in.dtype)).reshape(bsz, 1, ha, 2 * hd)
            q_r, gate = qg[..., :hd], qg[..., hd:]
            k_r = F.linear(h_in, lw["self_attn.k_proj.weight"].to(device=dev, dtype=h_in.dtype)).reshape(bsz, 1, hkv, hd)
            v_new = F.linear(h_in, lw["self_attn.v_proj.weight"].to(device=dev, dtype=h_in.dtype)).reshape(bsz, 1, hkv, hd)
            qn, kn = rmsnorm_qwen35(q_r, lw["self_attn.q_norm.weight"], eps=eps), rmsnorm_qwen35(k_r, lw["self_attn.k_norm.weight"], eps=eps)
            q = apply_mrope_3d_neox(qn, pos_3d, rot_dim=int(cfg["rotary_dim"]), mrope_section=tuple(cfg["mrope_section"]), theta=float(cfg["rope_theta"])) if cache["use_mrope"] else apply_partial_rope_neox(qn, pos_1d, rot_dim=int(cfg["rotary_dim"]), theta=float(cfg["rope_theta"]))
            k_new = apply_mrope_3d_neox(kn, pos_3d, rot_dim=int(cfg["rotary_dim"]), mrope_section=tuple(cfg["mrope_section"]), theta=float(cfg["rope_theta"])) if cache["use_mrope"] else apply_partial_rope_neox(kn, pos_1d, rot_dim=int(cfg["rotary_dim"]), theta=float(cfg["rope_theta"]))
            k_all, v_all = torch.cat([lc_old["k"], k_new], dim=1), torch.cat([lc_old["v"], v_new], dim=1)
            lc = {"k": k_all, "v": v_all}
            ke, ve = (k_all.repeat_interleave(ha // hkv, dim=2), v_all.repeat_interleave(ha // hkv, dim=2)) if ha != hkv else (k_all, v_all)
            ao = F.scaled_dot_product_attention(q.float().transpose(1, 2), ke.float().transpose(1, 2), ve.float().transpose(1, 2), is_causal=False).transpose(1, 2)
            attn_out = F.linear((ao * torch.sigmoid(gate.float())).reshape(bsz, 1, ha * hd).to(dtype=h_in.dtype), lw["self_attn.o_proj.weight"].to(device=dev, dtype=h_in.dtype))
        next_caches.append(lc)
        x_p = x + attn_out
        x = x_p + swiglu_mlp(rmsnorm_qwen35(x_p, lw["post_attention_layernorm.weight"], eps=eps), lw["mlp.gate_proj.weight"], lw["mlp.up_proj.weight"], lw["mlp.down_proj.weight"])
    h_last = rmsnorm_qwen35(x, params["norm.weight"], eps=eps)
    return F.linear(h_last.to(dtype=ew.dtype), ew).float()[:, 0, :], {"layers": next_caches, "seq_len": int(cache["seq_len"]) + 1, "mrope_delta": int(cache["mrope_delta"]), "use_mrope": cache["use_mrope"]}


def greedy_decode_core_v3_fast(
    prompt_ids: Sequence[int], params: Mapping[str, Any], cfg: Mapping[str, Any],
    *, device: torch.device, max_new_tokens: int = 48,
    vision_embeds: torch.Tensor | None = None, image_grid_thw: Sequence[tuple[int, int, int]] | None = None,
) -> list[int]:
    """Exact cached greedy decode (1 chunked-WY prefill + cached 1-token steps -> ~15-20x speedup)."""
    eos_id = int(cfg["special_tokens"]["<|im_end|>"])
    gen: list[int] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        logits, cache = prefill_core_v3_cache(torch.tensor([list(prompt_ids)], dtype=torch.long, device=device), params, cfg, vision_embeds=vision_embeds, image_grid_thw=image_grid_thw)
        nxt = int(logits[0].argmax(dim=-1).item())
        for _ in range(max_new_tokens):
            if nxt == eos_id:
                break
            gen.append(nxt)
            logits, cache = step_core_v3_cache(torch.tensor([[nxt]], dtype=torch.long, device=device), cache, params, cfg)
            nxt = int(logits[0].argmax(dim=-1).item())
    return gen
