"""Four controlled pure-functional compiler variants for TODO #08 ablation.

Zero classes; strictly <= 400 lines. All 4 variants share the same small
2-hop multi-slot reasoning core with matched parameter budget (~190K-215K, << 4M):
  - V0-KV:      Passive Dense Cross-Attention KV Memory (M0-M2 baseline)
  - V1-DynFFN:  Sparse Top-K Dynamic FFN weights (W_k_dyn, W_v_dyn, b_dyn)
  - V2-HyperOp: Global HyperLoRA Delta W_l + Bilinear SkillOp M_op(card)
  - V3-Hybrid:  DynFFN (local facts) + HyperLoRA (global rules) + SkillOp M_op
"""

import math

import torch
import torch.nn.functional as F

from dynareason.compiler.ablation_worlds import (
    D_CARD, D_FACT_ROW, D_META, D_RULE, D_STATE, D_SYM,
)

VARIANTS = ("V0-KV", "V1-DynFFN", "V2-HyperOp", "V3-Hybrid")
D_KEY = 2 * D_SYM


def _lin(out_d, in_d, gen, device, scale=1.0):
    w = torch.randn((out_d, in_d), generator=gen, dtype=torch.float32)
    w = w * (math.sqrt(2.0 / max(in_d, 1)) * scale)
    b = torch.zeros(out_d, dtype=torch.float32)
    return w.to(device).requires_grad_(True), b.to(device).requires_grad_(True)


def init_ablation_params(variant, d_model=128, lora_rank=12, op_rank=8,
                         seed=101, device="cpu"):
    """Initialize pure-functional parameter dict for one ablation variant."""
    if variant not in VARIANTS:
        raise ValueError("unknown variant: %s" % variant)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    p = {}
    ctx_in = 4 + 2 * D_STATE + D_RULE
    p["ctx.w1"], p["ctx.b1"] = _lin(d_model, ctx_in, gen, device)
    p["ctx.w2"], p["ctx.b2"] = _lin(d_model, d_model, gen, device)

    # 2 reasoning hops with separate working-memory slots (slot_0, slot_1)
    for l in (0, 1):
        pool_n = 3 if l == 0 else 4
        p["l%d.w1" % l], p["l%d.b1" % l] = _lin(d_model, d_model, gen, device)
        p["l%d.w2" % l], p["l%d.b2" % l] = _lin(d_model, d_model, gen, device, scale=0.5)
        p["l%d.r_s.w" % l], p["l%d.r_s.b" % l] = _lin(pool_n, d_model, gen, device, scale=0.5)
        p["l%d.r_r.w" % l], p["l%d.r_r.b" % l] = _lin(pool_n, d_model, gen, device, scale=0.5)
        p["l%d.mem_out.w" % l], p["l%d.mem_out.b" % l] = _lin(d_model, d_model, gen, device, scale=0.4)

    # Local KB compiler parameters per variant
    if variant in ("V0-KV", "V1-DynFFN", "V3-Hybrid"):
        p["fk_res.w"], p["fk_res.b"] = _lin(D_KEY, D_KEY + D_META, gen, device, scale=0.1)
        p["fv_sym.w"], p["fv_sym.b"] = _lin(D_SYM, D_SYM, gen, device, scale=0.1)
        p["fv_ctx.w"], p["fv_ctx.b"] = _lin(d_model, D_META, gen, device)
        p["log_tau"] = torch.tensor([1.6], dtype=torch.float32, device=device, requires_grad=True)
        if variant in ("V1-DynFFN", "V3-Hybrid"):
            p["fb1.w"], p["fb1.b"] = _lin(32, D_META, gen, device)
            p["fb2.w"], p["fb2.b"] = _lin(1, 32, gen, device, scale=0.5)
    else:
        p["coarse_e.w"], p["coarse_e.b"] = _lin(D_SYM, D_FACT_ROW, gen, device, scale=0.3)
        p["coarse_c.w"], p["coarse_c.b"] = _lin(d_model, D_FACT_ROW, gen, device)

    # Global HyperLoRA + Bilinear SkillOp M_op (V2-HyperOp & V3-Hybrid)
    if variant in ("V2-HyperOp", "V3-Hybrid"):
        p["lora_enc.w1"], p["lora_enc.b1"] = _lin(64, D_RULE, gen, device)
        p["lora_gate.w"], p["lora_gate.b"] = _lin(2 * lora_rank, 64, gen, device, scale=0.5)
        u = torch.randn((2, d_model, lora_rank), generator=gen) / math.sqrt(d_model)
        v = torch.randn((2, d_model, lora_rank), generator=gen) / math.sqrt(d_model)
        p["lora.U"] = u.to(device).requires_grad_(True)
        p["lora.V"] = v.to(device).requires_grad_(True)
        p["lora.alpha"] = torch.full((2,), 0.25, dtype=torch.float32, device=device, requires_grad=True)

        op_in = D_CARD + D_RULE + 4
        op_h = 96
        d_uv = 2 * D_STATE
        p["op_enc.w1"], p["op_enc.b1"] = _lin(op_h, op_in, gen, device)
        p["op_enc.w2"], p["op_enc.b2"] = _lin(op_h, op_h, gen, device)
        p["op_A.w"], p["op_A.b"] = _lin(op_rank * d_uv, op_h, gen, device, scale=0.35)
        p["op_B.w"], p["op_B.b"] = _lin(D_STATE * op_rank, op_h, gen, device, scale=0.35)
        p["op_c.w"], p["op_c.b"] = _lin(D_STATE, op_h, gen, device, scale=0.35)

    # Candidate scorer head (wider for V0/V1 to strictly match total param budget)
    cand_in = d_model + D_CARD + 2 * D_STATE + D_RULE + 4
    if variant in ("V2-HyperOp", "V3-Hybrid"):
        cand_in += D_STATE
        sc_h = 96
    else:
        sc_h = 192
    p["score.w1"], p["score.b1"] = _lin(sc_h, cand_in, gen, device)
    p["score.w2"], p["score.b2"] = _lin(sc_h, sc_h, gen, device)
    p["score.w3"], p["score.b3"] = _lin(1, sc_h, gen, device, scale=0.5)
    return p


def param_count(params):
    return int(sum(v.numel() for v in params.values()))


def _compile_fact_weights(variant, facts, params):
    """Compile batch of local fact records [B, M, D_FACT_ROW] into dynamic weights."""
    if variant == "V2-HyperOp":
        ce = F.linear(facts, params["coarse_e.w"], params["coarse_e.b"]).mean(dim=1)
        cc = F.gelu(F.linear(facts, params["coarse_c.w"], params["coarse_c.b"])).mean(dim=1)
        return {"coarse_e": ce, "coarse_c": cc}
    sr = facts[..., :D_KEY]
    obj = facts[..., D_KEY:D_KEY + D_SYM]
    meta = facts[..., D_KEY + D_SYM:]
    k_raw = sr + F.linear(torch.cat((sr, meta), dim=-1), params["fk_res.w"], params["fk_res.b"])
    k = F.normalize(k_raw, dim=-1)
    v_sym = obj + F.linear(obj, params["fv_sym.w"], params["fv_sym.b"])
    v_ctx = F.gelu(F.linear(meta, params["fv_ctx.w"], params["fv_ctx.b"]))
    if variant == "V0-KV":
        return {"K": k, "V_sym": v_sym, "V_ctx": v_ctx}
    bh = F.gelu(F.linear(meta, params["fb1.w"], params["fb1.b"]))
    b_dyn = F.linear(bh, params["fb2.w"], params["fb2.b"]).squeeze(-1)
    return {"W_k": k, "W_v_sym": v_sym, "W_v_ctx": v_ctx, "b": b_dyn}


def _compile_lora_gates(global_rules, params):
    h = F.gelu(F.linear(global_rules, params["lora_enc.w1"], params["lora_enc.b1"]))
    g = torch.tanh(F.linear(h, params["lora_gate.w"], params["lora_gate.b"]))
    return g.view(global_rules.shape[0], 2, -1)


def _apply_skill_ops_batch(cards, global_rules, sim_feats, h_u, h_v, params):
    """Compile M_op for all 4 candidate cards [B, 4, D_CARD] and apply Delta h_v."""
    bsz, n_c, _ = cards.shape
    rules_exp = global_rules.unsqueeze(1).expand(-1, n_c, -1)
    inp = torch.cat((cards, rules_exp, sim_feats), dim=-1)
    h = F.gelu(F.linear(inp, params["op_enc.w1"], params["op_enc.b1"]))
    h = F.gelu(F.linear(h, params["op_enc.w2"], params["op_enc.b2"]))
    op_rank = int(params["op_B.w"].shape[0]) // D_STATE
    a_m = F.linear(h, params["op_A.w"], params["op_A.b"]).view(bsz, n_c, op_rank, 2 * D_STATE)
    b_m = F.linear(h, params["op_B.w"], params["op_B.b"]).view(bsz, n_c, D_STATE, op_rank)
    c_v = F.linear(h, params["op_c.w"], params["op_c.b"]).view(bsz, n_c, D_STATE)
    uv = torch.cat((h_u, h_v), dim=-1).unsqueeze(1).expand(-1, n_c, -1)
    z = torch.einsum("bcri,bci->bcr", a_m, uv)
    return torch.einsum("bcdr,bcr->bcd", b_m, z) + c_v


def forward_ablation(variant, batch, params, top_k=4):
    """Forward pass returning 4-way candidate logits [B, 4] for one variant."""
    ctx_in = torch.cat((
        batch["task_oh"], batch["h_u"], batch["h_v"], batch["global_rules"],
    ), dim=-1)
    h = F.gelu(F.linear(ctx_in, params["ctx.w1"], params["ctx.b1"]))
    h = h + F.gelu(F.linear(h, params["ctx.w2"], params["ctx.b2"]))
    d_model = int(h.shape[1])

    q_sym = batch["q_sym"]
    s0 = q_sym[:, :D_SYM]
    r1 = q_sym[:, D_SYM:2 * D_SYM]
    r2 = q_sym[:, 2 * D_SYM:3 * D_SYM]

    fact_w = _compile_fact_weights(variant, batch["facts"], params)
    lora_g = _compile_lora_gates(batch["global_rules"], params) if variant in ("V2-HyperOp", "V3-Hybrid") else None
    tau = (F.softplus(params["log_tau"]) + 1.0).squeeze() if "log_tau" in params else None

    slots = []
    for l in (0, 1):
        # Core FFN (+ optional HyperLoRA Delta W_l)
        ffn_h = F.gelu(F.linear(h, params["l%d.w1" % l], params["l%d.b1" % l]))
        ffn_out = F.linear(ffn_h, params["l%d.w2" % l], params["l%d.b2" % l])
        if lora_g is not None:
            u_l, v_l = params["lora.U"][l], params["lora.V"][l]
            scale = torch.tanh(params["lora.alpha"][l])
            proj = torch.matmul(h, v_l) * lora_g[:, l, :]
            ffn_out = ffn_out + scale * torch.matmul(proj, u_l.transpose(0, 1))
        h = F.layer_norm(h + ffn_out, (d_model,))

        # Learned register routing over input symbols (+ unit-norm slot_0 at hop 1)
        if l == 0:
            pool = torch.stack((s0, r1, r2), dim=1)
        else:
            slot0_unit = F.normalize(slots[0], dim=-1, eps=1e-6)
            pool = torch.stack((s0, r1, r2, slot0_unit), dim=1)
        ws = F.softmax(F.linear(h, params["l%d.r_s.w" % l], params["l%d.r_s.b" % l]), dim=-1)
        wr = F.softmax(F.linear(h, params["l%d.r_r.w" % l], params["l%d.r_r.b" % l]), dim=-1)
        q_s = torch.einsum("bk,bkd->bd", ws, pool)
        q_r = torch.einsum("bk,bkd->bd", wr, pool)
        q_key = F.normalize(torch.cat((q_s, q_r), dim=-1), dim=-1)

        # Controlled memory read per variant
        if variant == "V0-KV":
            scores = torch.einsum("bd,bmd->bm", q_key, fact_w["K"]) * tau
            attn = F.softmax(scores, dim=-1)
            read_e = torch.einsum("bm,bmd->bd", attn, fact_w["V_sym"])
            read_c = torch.einsum("bm,bmd->bd", attn, fact_w["V_ctx"])
        elif variant in ("V1-DynFFN", "V3-Hybrid"):
            scores = torch.einsum("bd,bmd->bm", q_key, fact_w["W_k"]) * tau + fact_w["b"]
            k_act = min(int(top_k), int(scores.shape[1]))
            top_s, top_i = torch.topk(scores, k=k_act, dim=-1)
            gates = F.softmax(top_s, dim=-1) * torch.sigmoid(top_s)
            vs_top = fact_w["W_v_sym"].gather(1, top_i.unsqueeze(-1).expand(-1, -1, D_SYM))
            vc_top = fact_w["W_v_ctx"].gather(1, top_i.unsqueeze(-1).expand(-1, -1, d_model))
            read_e = (gates.unsqueeze(-1) * vs_top).sum(dim=1)
            read_c = (gates.unsqueeze(-1) * vc_top).sum(dim=1)
        else:
            read_e = fact_w["coarse_e"]
            read_c = fact_w["coarse_c"]

        slots.append(read_e)
        h = F.layer_norm(h + F.linear(read_c, params["l%d.mem_out.w" % l], params["l%d.mem_out.b" % l]), (d_model,))

    # Candidate scoring using both working-memory slots (slot_0, slot_1)
    s0_r = (slots[0].unsqueeze(1) * batch["cand_vecs"]).sum(dim=-1, keepdim=True)
    s0_n = (F.normalize(slots[0], dim=-1, eps=1e-6).unsqueeze(1) * batch["cand_vecs"]).sum(dim=-1, keepdim=True)
    s1_r = (slots[1].unsqueeze(1) * batch["cand_vecs"]).sum(dim=-1, keepdim=True)
    s1_n = (F.normalize(slots[1], dim=-1, eps=1e-6).unsqueeze(1) * batch["cand_vecs"]).sum(dim=-1, keepdim=True)
    sim_feats = torch.cat((s0_r, s0_n, s1_r, s1_n), dim=-1)

    h_exp = h.unsqueeze(1).expand(-1, 4, -1)
    uv_exp = torch.cat((batch["h_u"], batch["h_v"]), dim=-1).unsqueeze(1).expand(-1, 4, -1)
    r_exp = batch["global_rules"].unsqueeze(1).expand(-1, 4, -1)
    parts = [h_exp, batch["cards"], uv_exp, r_exp, sim_feats]
    if variant in ("V2-HyperOp", "V3-Hybrid"):
        op_delta = _apply_skill_ops_batch(
            batch["cards"], batch["global_rules"], sim_feats, batch["h_u"], batch["h_v"], params,
        )
        parts.append(op_delta)
    cand_feat = torch.cat(parts, dim=-1)
    sh = F.gelu(F.linear(cand_feat, params["score.w1"], params["score.b1"]))
    sh = sh + F.gelu(F.linear(sh, params["score.w2"], params["score.b2"]))
    return F.linear(sh, params["score.w3"], params["score.b3"]).squeeze(-1)
