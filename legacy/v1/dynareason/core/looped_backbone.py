"""Pure-functional Tier-0 Looped Reasoning Transformer Backbone (2M-8M).

Zero classes; strictly <= 400 lines.
Executes weight-shared recurrent reasoning over T=1..12 steps with:
  - Per-step gated Input Injection (prevents vanishing gradients & state drift);
  - M=8..16 persistent Working Memory Scratchpad Slots with gated writes;
  - Pre-RMSNorm + Q/K RMSNorm + LayerScale for deep-loop stability (T=1..12);
  - Native Tier-1 Dynamic FFN (sparse Top-K KB lookup), Tier-1 HyperLoRA Delta W_l,
    and Tier-2 Delta-Rule episode fast-weight read hooks at every recurrent step;
  - Differentiable PonderNet / ACT Adaptive Halting + fast inference early exit.
"""

import math

import torch
import torch.nn.functional as F

from dynareason.compiler.hyper_lora import apply_hyperlora_layer


def rms_norm(x, weight, eps=1e-6):
    """Pure-functional RMSNorm using native fused PyTorch kernel when available."""
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (int(x.shape[-1]),), weight, float(eps))
    rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (x * rms) * weight


def _joint_self_attention(x, params, pre, n_heads, sdpa_mask=None):
    """Multi-head self-attention with Q/K RMSNorm over [slots, tokens]."""
    bsz, seq_len, d = x.shape
    d_head = d // int(n_heads)
    h = rms_norm(x, params[pre + "norm_attn.w"])
    qkv = F.linear(h, params[pre + "qkv.w"]).view(bsz, seq_len, 3, int(n_heads), d_head)
    q, k, v = qkv.unbind(dim=2)
    q = rms_norm(q, params[pre + "q_norm.w"]).transpose(1, 2)
    k = rms_norm(k, params[pre + "k_norm.w"]).transpose(1, 2)
    v = v.transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
    out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d)
    return F.linear(out, params[pre + "o.w"])


def _tier1_dynffn_slot_read(slots, params, pre, tier1_ffn, top_k=8):
    """Sparse Top-K Tier-1 Dynamic FFN lookup driven by working-memory slots.

    Supports both unbatched compiled KB dicts ([N_kb, d_kb], optional cand_slots)
    and batched differentiable procedural KB dicts ([B, N_kb, d_kb]).
    """
    bsz, n_slots, _ = slots.shape
    if tier1_ffn is None:
        return torch.zeros_like(slots), None
    w_k = tier1_ffn["W_k_dyn"]
    w_v = tier1_ffn["W_v_dyn"]
    b_d = tier1_ffn["b_dyn"]
    if int(w_k.shape[-2]) == 0:
        return torch.zeros_like(slots), None

    h = rms_norm(slots, params[pre + "norm_kb.w"])
    q = F.normalize(F.linear(h, params[pre + "kb_q.w"]), dim=-1, eps=1e-6)
    tau = (F.softplus(params[pre + "kb_log_tau"]) + 1.0).squeeze()
    active_mask = tier1_ffn.get("active_mask")

    if w_k.ndim == 2:
        cand_slots = tier1_ffn.get("cand_slots")
        cand_mask = tier1_ffn.get("cand_mask")
        if cand_slots is not None:
            cap = int(cand_slots.shape[1])
            if cap == 0:
                return torch.zeros_like(slots), None
            k_c = w_k[cand_slots]
            b_c = b_d[cand_slots]
            scores = torch.einsum("bmd,bcd->bmc", q, k_c) * tau + b_c.unsqueeze(1)
            valid = active_mask[cand_slots] if active_mask is not None else torch.ones(
                (bsz, cap), dtype=torch.bool, device=slots.device,
            )
            if cand_mask is not None:
                valid = valid & cand_mask
            scores = scores.masked_fill(~valid.unsqueeze(1), -1e9)
            k_act = min(int(top_k), cap)
            top_s, local_idx = torch.topk(scores, k=k_act, dim=-1)
            top_idx = cand_slots.unsqueeze(1).expand(-1, n_slots, -1).gather(2, local_idx)
            valid_top = valid.unsqueeze(1).expand(-1, n_slots, -1).gather(2, local_idx)
            v_top = w_v[top_idx]
        else:
            n_kb = int(w_k.shape[0])
            scores = torch.matmul(q, w_k.transpose(0, 1)) * tau + b_d.view(1, 1, n_kb)
            if active_mask is not None:
                scores = scores.masked_fill(~active_mask.view(1, 1, n_kb), -1e9)
            k_act = min(int(top_k), n_kb)
            top_s, top_idx = torch.topk(scores, k=k_act, dim=-1)
            valid_top = (
                active_mask[top_idx] if active_mask is not None
                else torch.ones_like(top_idx, dtype=torch.bool)
            )
            v_top = w_v[top_idx]
    elif w_k.ndim == 3:
        n_kb = int(w_k.shape[1])
        scores = torch.einsum("bmd,bnd->bmn", q, w_k) * tau + b_d.unsqueeze(1)
        if active_mask is not None:
            scores = scores.masked_fill(~active_mask.unsqueeze(1), -1e9)
        k_act = min(int(top_k), n_kb)
        top_s, top_idx = torch.topk(scores, k=k_act, dim=-1)
        valid_top = (
            active_mask.unsqueeze(1).expand(-1, n_slots, -1).gather(2, top_idx)
            if active_mask is not None else torch.ones_like(top_idx, dtype=torch.bool)
        )
        d_kb = int(w_v.shape[-1])
        flat_idx = top_idx.reshape(bsz, n_slots * k_act)
        v_top = w_v.gather(1, flat_idx.unsqueeze(-1).expand(-1, -1, d_kb)).view(
            bsz, n_slots, k_act, d_kb,
        )
    else:
        raise ValueError("tier1_ffn W_k_dyn must be 2D or 3D, got %dD" % w_k.ndim)

    safe_s = top_s.masked_fill(~valid_top, -1e9)
    gates = F.softmax(safe_s, dim=-1) * torch.sigmoid(top_s) * valid_top.to(slots.dtype)
    agg = (gates.unsqueeze(-1) * v_top).sum(dim=2)
    out = F.linear(agg, params[pre + "kb_out.w"])
    return out, {"top_slots": top_idx, "top_weights": gates}


def _apply_tier1_lora(h, tier1_lora, layer_idx):
    """Apply Tier-1 HyperLoRA Delta W_l (supports unbatched [L, r] or batched [B, L, r])."""
    if tier1_lora is None or int(layer_idx) >= int(tier1_lora["U"].shape[0]):
        return None
    gates = tier1_lora["gates"]
    if gates.ndim == 2:
        return apply_hyperlora_layer(h, tier1_lora, layer_idx)
    if gates.ndim == 3:
        u = tier1_lora["U"][layer_idx]
        v = tier1_lora["V"][layer_idx]
        g = gates[:, layer_idx, :]
        alpha = tier1_lora["alpha"][layer_idx]
        scale = torch.tanh(alpha) if isinstance(alpha, torch.Tensor) else math.tanh(float(alpha))
        proj = torch.matmul(h, v) * g.unsqueeze(1)
        return torch.matmul(proj, u.transpose(0, 1)) * scale
    raise ValueError("tier1_lora gates must be 2D or 3D, got %dD" % gates.ndim)


def _swiglu_ffn(x, params, pre, tier1_lora=None, layer_idx=0):
    """Pre-RMSNorm fused SwiGLU FFN with optional Tier-1 HyperLoRA modulation."""
    h = rms_norm(x, params[pre + "norm_ffn.w"])
    gate, up = F.linear(h, params[pre + "ffn_gate_up.w"]).chunk(2, dim=-1)
    out = F.linear(F.silu(gate) * up, params[pre + "ffn_down.w"])
    if tier1_lora is not None:
        delta = _apply_tier1_lora(h, tier1_lora, layer_idx)
        if delta is not None:
            out = out + delta
    return out


def _tier2_fast_weight_slot_read(slots, params, cfg, tier2_fast_weights):
    """Read Tier-2 Delta-Rule episode fast weights S_t into working-memory slots."""
    if tier2_fast_weights is None:
        return torch.zeros_like(slots)
    s_mat = tier2_fast_weights["S"] if isinstance(tier2_fast_weights, dict) else tier2_fast_weights
    bsz, n_slots, _ = slots.shape
    h_fw, d_k, d_v = int(cfg["fw_heads"]), int(cfg["fw_dk"]), int(cfg["fw_dv"])
    q = F.linear(rms_norm(slots, params["fw.norm.w"]), params["fw.q.w"]).view(bsz, n_slots, h_fw, d_k)
    q_hat = F.normalize(q, dim=-1, eps=1e-6)
    if s_mat.ndim == 3:
        v_hat = torch.einsum("hvk,bmhk->bmhv", s_mat, q_hat)
    elif s_mat.ndim == 4:
        v_hat = torch.einsum("bhvk,bmhk->bmhv", s_mat, q_hat)
    else:
        raise ValueError("tier2 S must be 3D or 4D, got %dD" % s_mat.ndim)
    return F.linear(v_hat.reshape(bsz, n_slots, h_fw * d_v), params["fw.out.w"])


def compute_ponder_kl_loss(halt_probs, halt_prior=0.20, eps=1e-8):
    """KL(p_halt || Geometric(halt_prior)) encouraging adaptive early halting."""
    steps = int(halt_probs.shape[1])
    p_prior = float(halt_prior)
    idx = torch.arange(steps, dtype=halt_probs.dtype, device=halt_probs.device)
    geom = ((1.0 - p_prior) ** idx) * p_prior
    geom = geom / geom.sum().clamp_min(eps)
    p_safe = halt_probs.clamp_min(eps)
    kl = (p_safe * (p_safe.log() - geom.unsqueeze(0).clamp_min(eps).log())).sum(dim=-1)
    return kl.mean()


def looped_backbone_step(tokens, slots, tokens_init, step_idx, params, cfg,
                         token_mask=None, tier1_ffn=None, tier1_lora=None,
                         tier2_fast_weights=None, inj_src=None, sdpa_mask=None,
                         compute_halt=True):
    """Execute one recurrent reasoning iteration (input injection -> L unique blocks -> slot write)."""
    bsz, n_slots, d_model = slots.shape
    step_e = params["step_emb"][min(int(step_idx), int(params["step_emb"].shape[0]) - 1)]

    if int(step_idx) > 0:
        if inj_src is None:
            inj_src = F.linear(tokens_init, params["inj.proj.w"]) if steps > 1 else None
        inj_gate = torch.sigmoid(F.linear(
            torch.cat((tokens, inj_src), dim=-1), params["inj.gate.w"], params["inj.gate.b"],
        ))
        cur_tokens = tokens + inj_gate * inj_src + step_e.view(1, 1, d_model)
    else:
        cur_tokens = tokens + step_e.view(1, 1, d_model)
    cur_slots = slots + step_e.view(1, 1, d_model)

    if sdpa_mask is None and token_mask is not None:
        slot_mask = torch.ones((bsz, n_slots), dtype=torch.bool, device=tokens.device)
        sdpa_mask = torch.cat((slot_mask, token_mask.to(torch.bool)), dim=1)[:, None, None, :]

    step_kb_reads = []
    n_layers = int(cfg["n_unique_layers"])
    n_heads = int(cfg["n_heads"])
    top_k = int(cfg["kb_top_k"])
    joint = torch.cat((cur_slots, cur_tokens), dim=1)

    for l in range(n_layers):
        pre = "layer%d." % l
        attn_out = _joint_self_attention(joint, params, pre, n_heads, sdpa_mask=sdpa_mask)
        joint = joint + params[pre + "ls_attn"] * attn_out

        if tier1_ffn is not None:
            j_slots = joint[:, :n_slots, :]
            j_toks = joint[:, n_slots:, :]
            kb_out, kb_meta = _tier1_dynffn_slot_read(j_slots, params, pre, tier1_ffn, top_k=top_k)
            j_slots = j_slots + params[pre + "ls_kb"] * kb_out
            joint = torch.cat((j_slots, j_toks), dim=1)
            if kb_meta is not None:
                step_kb_reads.append(kb_meta)

        ffn_out = _swiglu_ffn(joint, params, pre, tier1_lora=tier1_lora, layer_idx=l)
        joint = joint + params[pre + "ls_ffn"] * ffn_out

    cur_slots = joint[:, :n_slots, :]
    cur_tokens = joint[:, n_slots:, :]

    if tier2_fast_weights is not None:
        fw_out = _tier2_fast_weight_slot_read(cur_slots, params, cfg, tier2_fast_weights)
        cur_slots = cur_slots + params["fw.ls"] * fw_out

    cand_slots = F.linear(cur_slots, params["slot_upd.val.w"])
    z_gate = torch.sigmoid(F.linear(
        torch.cat((slots, cand_slots), dim=-1), params["slot_upd.gate.w"], params["slot_upd.gate.b"],
    ))
    next_slots = (1.0 - z_gate) * slots + z_gate * cand_slots

    if token_mask is not None:
        cur_tokens = cur_tokens * token_mask.to(cur_tokens.dtype).unsqueeze(-1)

    halt_lambda = None
    if compute_halt:
        slot_pool = rms_norm(next_slots.mean(dim=1), params["halt.norm.w"])
        hh = F.silu(F.linear(slot_pool, params["halt.w1"], params["halt.b1"]))
        halt_lambda = torch.sigmoid(F.linear(hh, params["halt.w2"], params["halt.b2"]).squeeze(-1))
    return cur_tokens, next_slots, halt_lambda, step_kb_reads


def looped_backbone_forward(tokens, params, cfg, num_steps=None, token_mask=None,
                            tier1_ffn=None, tier1_lora=None, tier2_fast_weights=None,
                            early_exit=False, halt_threshold=None, min_steps=None,
                            return_trajectory=False):
    """Run T-step weight-shared recurrent reasoning with PonderNet / ACT halting."""
    bsz = int(tokens.shape[0])
    max_s = int(cfg["max_steps"])
    steps = int(cfg["default_steps"] if num_steps is None else num_steps)
    if steps < 1 or steps > max_s:
        raise ValueError("num_steps (%d) must be in [1, %d]" % (steps, max_s))
    h_thresh = float(cfg["halt_threshold"] if halt_threshold is None else halt_threshold)
    min_s = min(int(cfg["min_steps"] if min_steps is None else min_steps), steps)

    tokens_init = tokens * token_mask.to(tokens.dtype).unsqueeze(-1) if token_mask is not None else tokens
    inj_src = F.linear(tokens_init, params["inj.proj.w"]) if steps > 1 else None
    cur_tokens = tokens_init
    cur_slots = params["slot_init"].unsqueeze(0).expand(bsz, -1, -1).contiguous()
    sdpa_mask = None
    if token_mask is not None:
        slot_mask = torch.ones((bsz, int(cur_slots.shape[1])), dtype=torch.bool, device=tokens.device)
        sdpa_mask = torch.cat((slot_mask, token_mask.to(torch.bool)), dim=1)[:, None, None, :]

    rem_prob = torch.ones((bsz,), dtype=tokens.dtype, device=tokens.device)
    cum_halt = torch.zeros((bsz,), dtype=tokens.dtype, device=tokens.device)
    acc_tokens = None
    acc_slots = None
    halt_probs = []
    traj_slots = []
    kb_reads = []
    steps_executed = 0

    for t in range(steps):
        need_halt = (t < steps - 1) if not early_exit else (t + 1 >= min_s)
        cur_tokens, cur_slots, lam_t, step_kb = looped_backbone_step(
            cur_tokens, cur_slots, tokens_init, t, params, cfg,
            token_mask=token_mask, tier1_ffn=tier1_ffn,
            tier1_lora=tier1_lora, tier2_fast_weights=tier2_fast_weights,
            inj_src=inj_src, sdpa_mask=sdpa_mask, compute_halt=need_halt,
        )
        steps_executed = t + 1
        is_last = (t == steps - 1)
        if early_exit and steps_executed >= min_s:
            cand_cum = cum_halt + rem_prob * lam_t
            if bool((cand_cum >= h_thresh).all().item()):
                is_last = True

        if is_last:
            p_t = rem_prob
        elif lam_t is None:
            p_t = torch.zeros_like(rem_prob)
        else:
            p_t = rem_prob * lam_t
        if is_last:
            rem_prob = torch.zeros_like(rem_prob)
        elif lam_t is not None:
            rem_prob = rem_prob * (1.0 - lam_t)
        cum_halt = cum_halt + p_t
        halt_probs.append(p_t)
        w_t = p_t.view(bsz, 1, 1)
        acc_tokens = (w_t * cur_tokens) if acc_tokens is None else (acc_tokens + w_t * cur_tokens)
        acc_slots = (w_t * cur_slots) if acc_slots is None else (acc_slots + w_t * cur_slots)
        if return_trajectory:
            traj_slots.append(cur_slots)
            kb_reads.append(step_kb)
        if is_last:
            break

    halt_mat = torch.stack(halt_probs, dim=1)
    step_idx_vec = torch.arange(1, steps_executed + 1, dtype=tokens.dtype, device=tokens.device)
    expected_steps = (halt_mat * step_idx_vec.unsqueeze(0)).sum(dim=-1)
    out_tokens = rms_norm(acc_tokens, params["out_norm.w"])
    out_slots = rms_norm(acc_slots, params["out_norm.w"])
    if token_mask is not None:
        out_tokens = out_tokens * token_mask.to(out_tokens.dtype).unsqueeze(-1)
    ponder_kl = (
        compute_ponder_kl_loss(halt_mat, halt_prior=cfg["halt_prior"])
        if torch.is_grad_enabled() or not early_exit else torch.zeros((), dtype=tokens.dtype, device=tokens.device)
    )

    res = {
        "tokens": out_tokens,
        "slots": out_slots,
        "pooled": out_slots.mean(dim=1),
        "halt_probs": halt_mat,
        "expected_steps": expected_steps,
        "steps_executed": steps_executed,
        "ponder_kl": ponder_kl,
    }
    if return_trajectory:
        res["trajectory_slots"] = traj_slots
        res["kb_reads"] = kb_reads
    return res
