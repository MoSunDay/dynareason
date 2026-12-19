"""Dynamic legal-candidate Pointer head, 10-unit coordination, CTDE value & mechanics aux heads.

Pure functional module (zero classes; strictly <= 400 lines).
Completely invariant to catalog_size (16 / 77 / 180 / 320 / ...) and entity
count (6 / 10 / 20 / ...): scores any dynamic set of legal (actor, card, target)
tuples via Q/K-normed bilinear Pointer dot + log-difference-preserving residual
MLP, supports 10-unit autoregressive team coordination, CTDE V(s), and mechanics
auxiliary heads (speed order, damage bracket, lethal kill, counter trigger).
"""

import math

import torch
import torch.nn.functional as F

from dynareason.core.looped_backbone import rms_norm


def default_decision_head_config(d_model=256, d_ptr=128, d_op=0, num_dmg_bins=5):
    return {
        "d_model": int(d_model),
        "d_ptr": int(d_ptr),
        "d_op": int(d_op),
        "num_dmg_bins": int(num_dmg_bins),
    }


def _w(out_d, in_d, gen, device, scale=1.0, requires_grad=True):
    std = math.sqrt(2.0 / max(in_d + out_d, 1)) * float(scale)
    w = torch.randn((int(out_d), int(in_d)), generator=gen, dtype=torch.float32) * std
    return w.to(device).requires_grad_(requires_grad)


def _b(dim, device, fill=0.0, requires_grad=True):
    return torch.full((int(dim),), float(fill), dtype=torch.float32, device=device).requires_grad_(requires_grad)


def init_decision_head_params(cfg=None, d_model=256, d_ptr=128, d_op=0,
                              seed=1234, device="cpu", requires_grad=True):
    """Initialize pure-functional parameter dict for Pointer, Coord, CTDE Value & Aux heads."""
    if cfg is None:
        cfg = default_decision_head_config(d_model=d_model, d_ptr=d_ptr, d_op=d_op)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    d = int(cfg["d_model"])
    dp = int(cfg["d_ptr"])
    dop = int(cfg["d_op"])
    nb = int(cfg["num_dmg_bins"])

    p = {}
    # Autoregressive team coordination GRU-style context updater (10-unit synergy)
    p["coord.init"] = _b(d, device, fill=0.0, requires_grad=requires_grad)
    p["coord.act_proj.w"] = _w(d, 3 * d, gen, device, scale=0.7, requires_grad=requires_grad)
    p["coord.act_proj.b"] = _b(d, device, requires_grad=requires_grad)
    p["coord.gate.w"] = _w(d, 2 * d, gen, device, scale=0.6, requires_grad=requires_grad)
    p["coord.gate.b"] = _b(d, device, requires_grad=requires_grad)
    p["coord.norm"] = _b(d, device, fill=1.0, requires_grad=requires_grad)

    # Dynamic Pointer (actor, card, target) scorer: Q/K-normed bilinear + log-diff preserving MLP
    p["ptr.q.w"] = _w(dp, 3 * d, gen, device, requires_grad=requires_grad)
    p["ptr.q.b"] = _b(dp, device, requires_grad=requires_grad)
    p["ptr.q_norm"] = _b(dp, device, fill=1.0, requires_grad=requires_grad)
    p["ptr.k.w"] = _w(dp, 3 * d, gen, device, requires_grad=requires_grad)
    p["ptr.k.b"] = _b(dp, device, requires_grad=requires_grad)
    p["ptr.k_norm"] = _b(dp, device, fill=1.0, requires_grad=requires_grad)
    cand_pair_in = 4 * d + dp + dop + 1
    p["ptr.mlp1.w"] = _w(dp, cand_pair_in, gen, device, requires_grad=requires_grad)
    p["ptr.mlp1.b"] = _b(dp, device, requires_grad=requires_grad)
    p["ptr.mlp_res.w"] = _w(dp, dp, gen, device, scale=0.6, requires_grad=requires_grad)
    p["ptr.mlp_res.b"] = _b(dp, device, requires_grad=requires_grad)
    p["ptr.mlp2.w"] = _w(1, dp, gen, device, scale=0.5, requires_grad=requires_grad)
    p["ptr.mlp2.b"] = _b(1, device, requires_grad=requires_grad)

    # CTDE Value Head V(s)
    p["val.norm"] = _b(d, device, fill=1.0, requires_grad=requires_grad)
    p["val.w1"] = _w(dp, 3 * d, gen, device, requires_grad=requires_grad)
    p["val.b1"] = _b(dp, device, requires_grad=requires_grad)
    p["val.w2"] = _w(1, dp, gen, device, scale=0.5, requires_grad=requires_grad)
    p["val.b2"] = _b(1, device, requires_grad=requires_grad)

    # Training-time Mechanics Auxiliary Heads (zero runtime cost when skipped at inference)
    p["aux.spd_q.w"] = _w(dp, d, gen, device, requires_grad=requires_grad)
    p["aux.spd_q.b"] = _b(dp, device, requires_grad=requires_grad)
    p["aux.spd_mlp1.w"] = _w(dp // 2, 2 * dp, gen, device, requires_grad=requires_grad)
    p["aux.spd_mlp1.b"] = _b(dp // 2, device, requires_grad=requires_grad)
    p["aux.spd_mlp2.w"] = _w(1, dp // 2, gen, device, scale=0.5, requires_grad=requires_grad)
    p["aux.spd_mlp2.b"] = _b(1, device, requires_grad=requires_grad)

    p["aux.dmg.w"] = _w(nb, dp, gen, device, scale=0.5, requires_grad=requires_grad)
    p["aux.dmg.b"] = _b(nb, device, requires_grad=requires_grad)
    p["aux.lethal1.w"] = _w(dp, dp, gen, device, requires_grad=requires_grad)
    p["aux.lethal1.b"] = _b(dp, device, requires_grad=requires_grad)
    p["aux.lethal2.w"] = _w(1, dp, gen, device, scale=0.5, requires_grad=requires_grad)
    p["aux.lethal2.b"] = _b(1, device, requires_grad=requires_grad)
    p["aux.counter.w"] = _w(1, dp, gen, device, scale=0.5, requires_grad=requires_grad)
    p["aux.counter.b"] = _b(1, device, requires_grad=requires_grad)
    return p, cfg


def freeze_decision_head_params(params):
    return {k: v.detach().requires_grad_(False) for k, v in params.items()}


def init_coordination_context(batch_size, params):
    """Create initial [B, d_model] coordination context before any ally commits."""
    return params["coord.init"].unsqueeze(0).expand(int(batch_size), -1).contiguous()


def update_coordination_context(coord_ctx, actor_h, card_h, target_h, params):
    """Pure-functional gated update of team coordination context after one ally commits."""
    act_feat = F.gelu(F.linear(
        torch.cat((actor_h, card_h, target_h), dim=-1),
        params["coord.act_proj.w"], params["coord.act_proj.b"],
    ))
    z = torch.sigmoid(F.linear(
        torch.cat((coord_ctx, act_feat), dim=-1),
        params["coord.gate.w"], params["coord.gate.b"],
    ))
    next_ctx = (1.0 - z) * coord_ctx + z * act_feat
    return rms_norm(next_ctx, params["coord.norm"])


def _gather_3d(src, idx):
    """Gather src [B, S, D] at indices idx [B, K] -> [B, K, D]."""
    d = int(src.shape[-1])
    return src.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))


def _build_candidate_repr(entity_h, slots_pooled, card_h, cand_actor_idx,
                          cand_card_idx, cand_target_idx, params, cfg,
                          coord_ctx=None, skill_op_delta=None):
    """Compute bounded Q/K-normed Pointer dot + log-difference preserving candidate repr."""
    bsz, k_len = cand_actor_idx.shape
    ctx = slots_pooled if coord_ctx is None else (slots_pooled + coord_ctx)
    ctx_exp = ctx.unsqueeze(1).expand(-1, k_len, -1)

    h_act = _gather_3d(entity_h, cand_actor_idx)
    h_crd = _gather_3d(card_h, cand_card_idx)
    h_tgt = _gather_3d(entity_h, cand_target_idx)
    h_diff = h_tgt - h_act

    q_act = rms_norm(
        F.linear(torch.cat((h_act, ctx_exp, h_tgt), dim=-1), params["ptr.q.w"], params["ptr.q.b"]),
        params["ptr.q_norm"],
    )
    k_crd = rms_norm(
        F.linear(torch.cat((h_crd, h_diff, h_act + h_crd), dim=-1), params["ptr.k.w"], params["ptr.k.b"]),
        params["ptr.k_norm"],
    )
    dp = int(cfg["d_ptr"])
    qk_prod = q_act * k_crd
    dot = qk_prod.sum(dim=-1, keepdim=True) / math.sqrt(max(dp, 1))
    parts = [h_act, h_tgt, h_diff, h_crd, qk_prod, dot]
    if int(cfg["d_op"]) > 0:
        if skill_op_delta is not None:
            parts.append(skill_op_delta)
        else:
            parts.append(torch.zeros((bsz, k_len, int(cfg["d_op"])), dtype=entity_h.dtype, device=entity_h.device))
    pair_in = torch.cat(parts, dim=-1)
    pair_h = F.gelu(F.linear(pair_in, params["ptr.mlp1.w"], params["ptr.mlp1.b"]))
    pair_h = pair_h + F.gelu(F.linear(pair_h, params["ptr.mlp_res.w"], params["ptr.mlp_res.b"]))
    return pair_h, dot.squeeze(-1)


def score_legal_candidates(entity_h, slots_pooled, card_h, cand_actor_idx,
                           cand_card_idx, cand_target_idx, cand_mask, params, cfg,
                           coord_ctx=None, skill_op_delta=None, return_pair_h=False):
    """Score arbitrary-size legal (actor, card, target) candidate sets via Pointer head."""
    pair_h, dot = _build_candidate_repr(
        entity_h, slots_pooled, card_h, cand_actor_idx, cand_card_idx, cand_target_idx,
        params, cfg, coord_ctx=coord_ctx, skill_op_delta=skill_op_delta,
    )
    raw_logits = dot + F.linear(pair_h, params["ptr.mlp2.w"], params["ptr.mlp2.b"]).squeeze(-1)
    mask_b = cand_mask.to(torch.bool)
    masked_logits = raw_logits.masked_fill(~mask_b, -1e9)
    probs = F.softmax(masked_logits, dim=-1) * mask_b.to(raw_logits.dtype)
    denom = probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    probs = torch.where(mask_b.any(dim=-1, keepdim=True), probs / denom, torch.zeros_like(probs))
    out = {"logits": masked_logits, "raw_logits": raw_logits, "probs": probs}
    if return_pair_h:
        out["pair_h"] = pair_h
    return out


def autoregressive_team_decode(entity_h, slots_pooled, card_h, unit_candidates,
                               params, cfg, greedy=True):
    """Sequentially pick coordinated actions across 1..10 allied units (hero + pet synergy)."""
    bsz = int(entity_h.shape[0])
    coord_ctx = init_coordination_context(bsz, params)
    chosen = []
    logits_list = []
    for uc in unit_candidates:
        res = score_legal_candidates(
            entity_h, slots_pooled, card_h,
            uc["actor_idx"], uc["card_idx"], uc["target_idx"], uc["mask"],
            params, cfg, coord_ctx=coord_ctx, skill_op_delta=uc.get("skill_op_delta"),
        )
        logits_list.append(res["logits"])
        if greedy:
            pick = res["logits"].argmax(dim=-1)
        else:
            pick = torch.multinomial(res["probs"].clamp_min(1e-8), 1).squeeze(-1)
        chosen.append(pick)
        p_idx = pick.unsqueeze(1)
        a_id = uc["actor_idx"].gather(1, p_idx)
        c_id = uc["card_idx"].gather(1, p_idx)
        t_id = uc["target_idx"].gather(1, p_idx)
        coord_ctx = update_coordination_context(
            coord_ctx,
            _gather_3d(entity_h, a_id).squeeze(1),
            _gather_3d(card_h, c_id).squeeze(1),
            _gather_3d(entity_h, t_id).squeeze(1),
            params,
        )
    return {"chosen": chosen, "logits": logits_list, "final_coord_ctx": coord_ctx}


def predict_ctde_value(entity_h, slots_pooled, params, entity_mask=None):
    """CTDE value head V(s) in [-1, 1] over variable entity count N."""
    if entity_mask is not None:
        m = entity_mask.to(entity_h.dtype).unsqueeze(-1)
        mean_e = (entity_h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        max_e = entity_h.masked_fill(~entity_mask.to(torch.bool).unsqueeze(-1), -1e4).max(dim=1).values
    else:
        mean_e = entity_h.mean(dim=1)
        max_e = entity_h.max(dim=1).values
    feat = torch.cat((
        rms_norm(slots_pooled, params["val.norm"]),
        rms_norm(mean_e, params["val.norm"]),
        rms_norm(max_e, params["val.norm"]),
    ), dim=-1)
    h = F.gelu(F.linear(feat, params["val.w1"], params["val.b1"]))
    raw = F.linear(h, params["val.w2"], params["val.b2"]).squeeze(-1)
    return {"value": torch.tanh(raw), "value_logit": raw}


def predict_mechanics_aux(entity_h, pair_h, params):
    """Training-time mechanics auxiliary heads: speed order, damage bins, lethal, counter."""
    s_rep = F.gelu(F.linear(entity_h, params["aux.spd_q.w"], params["aux.spd_q.b"]))
    s_i = s_rep.unsqueeze(2)
    s_j = s_rep.unsqueeze(1)
    pair_spd = torch.cat((s_i - s_j, s_i * s_j), dim=-1)
    sh = F.gelu(F.linear(pair_spd, params["aux.spd_mlp1.w"], params["aux.spd_mlp1.b"]))
    raw_spd = F.linear(sh, params["aux.spd_mlp2.w"], params["aux.spd_mlp2.b"]).squeeze(-1)
    speed_order_logits = 0.5 * (raw_spd - raw_spd.transpose(1, 2))

    dmg_logits = F.linear(pair_h, params["aux.dmg.w"], params["aux.dmg.b"])
    lh = F.gelu(F.linear(pair_h, params["aux.lethal1.w"], params["aux.lethal1.b"]))
    lethal_logits = F.linear(lh, params["aux.lethal2.w"], params["aux.lethal2.b"]).squeeze(-1)
    counter_logits = F.linear(pair_h, params["aux.counter.w"], params["aux.counter.b"]).squeeze(-1)
    return {
        "speed_order_logits": speed_order_logits,
        "damage_band_logits": dmg_logits,
        "lethal_logits": lethal_logits,
        "counter_logits": counter_logits,
    }
