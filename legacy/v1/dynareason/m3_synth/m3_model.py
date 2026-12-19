"""Unified M3 Tier-0 Looped Core + Hybrid Encoder + V3-Hybrid Compiler + Pointer Head.

Pure functional module (zero classes; strictly <= 400 lines).
Combines our verified dynareason.core modules (~2.4M frozen parameters in the
2M-8M target band) with V3-Hybrid Tier-1 dynamic weights (Sparse Top-K DynFFN +
HyperLoRA + Bilinear SkillOp M_op) looped T steps (T=2, 4, 8, ...).
"""

import math

import torch
import torch.nn.functional as F

from dynareason.core.backbone_presets import (
    backbone_param_summary, freeze_backbone_params, init_looped_backbone_params,
)
from dynareason.core.decision_heads import (
    default_decision_head_config, init_decision_head_params, score_legal_candidates,
)
from dynareason.core.hybrid_encoder import (
    default_hybrid_encoder_config, encode_entity_tokens,
    encode_global_context_token, encode_skill_cards, init_hybrid_encoder_params,
)
from dynareason.core.looped_backbone import (
    compute_ponder_kl_loss, looped_backbone_step, rms_norm,
)
from dynareason.m3_synth.primitives import (
    D_CARD_NUM, D_ENT_NUM, D_META, D_RULE, D_SYM, MAX_HOPS, N_CARDS,
)

D_KEY = 2 * D_SYM


def _w(out_d, in_d, gen, device, scale=1.0):
    std = math.sqrt(2.0 / max(in_d + out_d, 1)) * float(scale)
    return (torch.randn((int(out_d), int(in_d)), generator=gen, dtype=torch.float32) * std).to(device).requires_grad_(True)


def _b(dim, device, fill=0.0):
    return torch.full((int(dim),), float(fill), dtype=torch.float32, device=device).requires_grad_(True)


def init_m3_system(seed=101, device="cpu", d_model=256, n_heads=8, n_slots=8, lora_rank=12, op_rank=8):
    """Initialize unified pure-functional ~2.5M M3 system parameter dict & config."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bb_p, bb_cfg = init_looped_backbone_params(
        "small", seed=seed, device=device,
        overrides={"d_model": int(d_model), "n_heads": int(n_heads),
                   "n_unique_layers": 1, "d_ff": int(d_model * 3), "n_slots": int(n_slots),
                   "d_kb": int(d_model), "max_steps": 12, "default_steps": 8},
    )
    enc_cfg = default_hybrid_encoder_config(
        d_model=d_model, sym_dim=D_SYM,
        entity_num_fields=D_ENT_NUM, card_num_fields=D_CARD_NUM, global_num_fields=D_RULE + 4,
    )
    enc_p, enc_cfg = init_hybrid_encoder_params(cfg=enc_cfg, seed=seed + 1, device=device)
    d_op = 16
    head_cfg = default_decision_head_config(d_model=d_model, d_ptr=128, d_op=d_op)
    head_p, head_cfg = init_decision_head_params(cfg=head_cfg, seed=seed + 2, device=device)

    params = {}
    for k, v in bb_p.items():
        params["bb." + k] = v
    for k, v in enc_p.items():
        params["enc." + k] = v
    for k, v in head_p.items():
        params["hd." + k] = v

    # Tier-1 V3-Hybrid Compiler parameters:
    # 1. Sparse Top-K Dynamic FFN (W_k_dyn, W_v_dyn, b_dyn) over local KB facts
    params["t1.fk.w"] = _w(D_KEY, D_KEY, gen, device, scale=0.05)
    params["t1.fk.b"] = _b(D_KEY, device)
    params["t1.fv.w"] = _w(D_SYM, D_SYM, gen, device, scale=0.05)
    params["t1.fv.b"] = _b(D_SYM, device)
    params["t1.fb1.w"] = _w(48, D_META, gen, device)
    params["t1.fb1.b"] = _b(48, device)
    params["t1.fb2.w"] = _w(1, 48, gen, device, scale=0.5)
    params["t1.fb2.b"] = _b(1, device)
    params["t1.log_tau"] = torch.tensor([5.0], dtype=torch.float32, device=device, requires_grad=True)

    # Loop-step symbolic register bridge (injects hop read into slots & controls hop advance)
    params["t1.ent_to_slot.w"] = _w(d_model, D_SYM + D_META, gen, device, scale=0.5)
    params["t1.ent_to_slot.b"] = _b(d_model, device)
    params["t1.hop_gate.w"] = _w(1, d_model + 1, gen, device, scale=0.4)
    params["t1.hop_gate.b"] = _b(1, device, fill=2.5)

    # 2. Tier-1 HyperLoRA Delta W_0(global_rules) modulating looped SwiGLU FFN
    params["t1.lora_enc.w1"] = _w(64, D_RULE + 4, gen, device)
    params["t1.lora_enc.b1"] = _b(64, device)
    params["t1.lora_gate.w"] = _w(lora_rank, 64, gen, device, scale=0.5)
    params["t1.lora_gate.b"] = _b(lora_rank, device)
    params["t1.lora.U"] = (torch.randn((1, d_model, lora_rank), generator=gen) / math.sqrt(d_model)).to(device).requires_grad_(True)
    params["t1.lora.V"] = (torch.randn((1, d_model, lora_rank), generator=gen) / math.sqrt(d_model)).to(device).requires_grad_(True)
    params["t1.lora.alpha"] = torch.tensor([0.25], dtype=torch.float32, device=device, requires_grad=True)

    # 3. Tier-1 Bilinear SkillOp M_op(card, global_rules, sim) -> (A_card, B_card, c_card)
    d_uv = 2 * D_ENT_NUM
    op_in = D_CARD_NUM + D_RULE + 4 + 2
    op_h = 128
    params["t1.op.w1"] = _w(op_h, op_in, gen, device)
    params["t1.op.b1"] = _b(op_h, device)
    params["t1.op.w2"] = _w(op_h, op_h, gen, device)
    params["t1.op.b2"] = _b(op_h, device)
    params["t1.op.A.w"] = _w(op_rank * d_uv, op_h, gen, device, scale=0.35)
    params["t1.op.A.b"] = _b(op_rank * d_uv, device)
    params["t1.op.B.w"] = _w(d_op * op_rank, op_h, gen, device, scale=0.35)
    params["t1.op.B.b"] = _b(d_op * op_rank, device)
    params["t1.op.c.w"] = _w(d_op, op_h, gen, device, scale=0.35)
    params["t1.op.c.b"] = _b(d_op, device)

    # Card similarity injection + symbolic match boost into pointer score
    params["hd.sim_to_card.w"] = _w(d_model, 2, gen, device, scale=0.4)
    params["hd.sim_to_card.b"] = _b(d_model, device)
    params["hd.sym_gate.w"] = _w(2, d_model + 4, gen, device, scale=0.5)
    params["hd.sym_gate.b"] = _b(2, device)
    params["hd.aux_legal.w"] = _w(1, 128, gen, device, scale=0.5)
    params["hd.aux_legal.b"] = _b(1, device)
    params["hd.aux_mech1.w"] = _w(128, 128, gen, device)
    params["hd.aux_mech1.b"] = _b(128, device)
    params["hd.aux_mech2.w"] = _w(4, 128, gen, device, scale=0.5)
    params["hd.aux_mech2.b"] = _b(4, device)
    params["hd.mech_mix.w"] = _w(4, d_model + 4, gen, device, scale=0.3)
    params["hd.mech_mix.b"] = _b(4, device)

    cfg = {
        "bb": bb_cfg, "enc": enc_cfg, "hd": head_cfg,
        "d_model": int(d_model), "lora_rank": int(lora_rank),
        "op_rank": int(op_rank), "d_op": d_op, "top_k": 4,
    }
    return params, cfg


def freeze_m3_params(params):
    return freeze_backbone_params(params)


def _sub(params, prefix):
    n = len(prefix)
    return {k[n:]: v for k, v in params.items() if k.startswith(prefix)}


def _compile_m3_tier1(facts, global_ctx, params):
    """Compile batched M3 local KB facts -> Sparse DynFFN weights & global rules -> HyperLoRA."""
    sr = facts[..., :D_KEY]
    obj = facts[..., D_KEY:D_KEY + D_SYM]
    meta = facts[..., D_KEY + D_SYM:]
    w_k = F.normalize(sr + F.linear(sr, params["t1.fk.w"], params["t1.fk.b"]), dim=-1, eps=1e-6)
    w_v = obj + F.linear(obj, params["t1.fv.w"], params["t1.fv.b"])
    bh = F.gelu(F.linear(meta, params["t1.fb1.w"], params["t1.fb1.b"]))
    b_dyn = 3.0 * F.linear(bh, params["t1.fb2.w"], params["t1.fb2.b"]).squeeze(-1)

    lh = F.gelu(F.linear(global_ctx, params["t1.lora_enc.w1"], params["t1.lora_enc.b1"]))
    l_gates = torch.tanh(F.linear(lh, params["t1.lora_gate.w"], params["t1.lora_gate.b"])).unsqueeze(1)
    lora = {
        "U": params["t1.lora.U"], "V": params["t1.lora.V"],
        "gates": l_gates, "alpha": params["t1.lora.alpha"],
    }
    return {"W_k": w_k, "W_v": w_v, "meta": meta, "b": b_dyn}, lora


def _compile_apply_skill_ops(cards, global_ctx, sim_feats, ent_nums, params, cfg):
    """Compile bilinear SkillOp M_op(card, rules, sim) and apply to log-scaled [u; v]."""
    bsz, n_c, _ = cards.shape
    g_exp = global_ctx.unsqueeze(1).expand(-1, n_c, -1)
    cards_s = torch.sign(cards) * torch.log1p(cards.abs()) * 0.125
    inp = torch.cat((cards_s, g_exp, sim_feats), dim=-1)
    h = F.gelu(F.linear(inp, params["t1.op.w1"], params["t1.op.b1"]))
    h = F.gelu(F.linear(h, params["t1.op.w2"], params["t1.op.b2"]))
    r = int(cfg["op_rank"])
    d_op = int(cfg["d_op"])
    d_uv = 2 * D_ENT_NUM
    a_m = F.linear(h, params["t1.op.A.w"], params["t1.op.A.b"]).view(bsz, n_c, r, d_uv)
    b_m = F.linear(h, params["t1.op.B.w"], params["t1.op.B.b"]).view(bsz, n_c, d_op, r)
    c_v = F.linear(h, params["t1.op.c.w"], params["t1.op.c.b"]).view(bsz, n_c, d_op)
    uv_raw = ent_nums.reshape(bsz, d_uv)
    uv = torch.sign(uv_raw) * torch.log1p(uv_raw.abs()) * 0.125
    uv_exp = uv.unsqueeze(1).expand(-1, n_c, -1)
    z = torch.einsum("bcri,bci->bcr", a_m, uv_exp)
    return torch.einsum("bcdr,bcr->bcd", b_m, z) + c_v


def forward_m3(batch, params, cfg, num_steps=8, return_trace=False, kb_slot_mask=None):
    """Execute T-step weight-shared M3 reasoning with Tier-1 V3-Hybrid dynamic weights."""
    bsz = int(batch["prim_oh"].shape[0])
    device = batch["prim_oh"].device
    bb_p = _sub(params, "bb.")
    enc_p = _sub(params, "enc.")
    hd_p = _sub(params, "hd.")
    bb_cfg, enc_cfg, hd_cfg = cfg["bb"], cfg["enc"], cfg["hd"]

    global_ctx = torch.cat((batch["global_rules"], batch["prim_oh"]), dim=-1)  # [B, 12]
    dyn_ffn, tier1_lora = _compile_m3_tier1(batch["facts"], global_ctx, params)
    tau = (F.softplus(params["t1.log_tau"]) + 4.0).squeeze()

    # Encode entities (actor, target), cards (4 candidates), and global context (zero vocab!)
    z_ent_sym = torch.zeros((bsz, 2, D_SYM), dtype=torch.float32, device=device)
    z_ent_sym[:, 0] = batch["start_vec"]
    ent_toks = encode_entity_tokens(z_ent_sym, torch.zeros_like(z_ent_sym), batch["ent_nums"], enc_p, enc_cfg)
    crd_toks = encode_skill_cards(
        batch["cand_vecs"], torch.zeros_like(batch["cand_vecs"]), batch["cards"], enc_p, enc_cfg,
    )
    glb_tok = encode_global_context_token(batch["start_vec"], global_ctx, enc_p, enc_cfg)
    tokens_init = torch.cat((glb_tok, ent_toks, crd_toks), dim=1)  # [B, 7, d_model]

    cur_tokens = tokens_init
    cur_slots = bb_p["slot_init"].unsqueeze(0).expand(bsz, -1, -1).contiguous()
    inj_src = F.linear(tokens_init, bb_p["inj.proj.w"]) if int(num_steps) > 1 else None
    cur_ent = batch["start_vec"]

    hop_ent_preds = []
    kb_trace = []
    top_k = int(cfg["top_k"])
    rem_prob = torch.ones((bsz,), dtype=tokens_init.dtype, device=device)
    halt_probs = []
    acc_tokens = None
    acc_slots = None

    for t in range(int(num_steps)):
        # 1. Execute ONE Sparse Top-K Tier-1 DynFFN symbolic hop when hop_mask[t] == 1
        if t < MAX_HOPS:
            rel_t = batch["hop_rels"][:, t, :]
            hmask_t = batch["hop_mask"][:, t:t + 1]  # [B, 1]
            q_key = F.normalize(torch.cat((F.normalize(cur_ent, dim=-1, eps=1e-6), rel_t), dim=-1), dim=-1, eps=1e-6)
            scores = torch.einsum("bd,bmd->bm", q_key, dyn_ffn["W_k"]) * tau + dyn_ffn["b"]
            if kb_slot_mask is not None:
                scores = scores.masked_fill(~kb_slot_mask, -1e9)
            k_act = min(top_k, int(scores.shape[1]))
            top_s, top_i = torch.topk(scores, k=k_act, dim=-1)
            gates = F.softmax(top_s, dim=-1) * torch.sigmoid(top_s)
            v_top = dyn_ffn["W_v"].gather(1, top_i.unsqueeze(-1).expand(-1, -1, D_SYM))
            m_top = dyn_ffn["meta"].gather(1, top_i.unsqueeze(-1).expand(-1, -1, D_META))
            read_ent = (gates.unsqueeze(-1) * v_top).sum(dim=1)
            read_meta = (gates.unsqueeze(-1) * m_top).sum(dim=1)

            slot_p = cur_slots.mean(dim=1)
            adv_gate = torch.sigmoid(F.linear(
                torch.cat((slot_p, hmask_t), dim=-1), params["t1.hop_gate.w"], params["t1.hop_gate.b"],
            )) * hmask_t
            cur_ent = (1.0 - adv_gate) * cur_ent + adv_gate * read_ent
            slot_inj = F.linear(torch.cat((cur_ent, read_meta), dim=-1),
                                params["t1.ent_to_slot.w"], params["t1.ent_to_slot.b"])
            cur_slots = cur_slots + (0.25 * hmask_t).unsqueeze(-1) * slot_inj.unsqueeze(1)
            hop_ent_preds.append(cur_ent)
            if return_trace:
                kb_trace.append({"step": t, "top_slots": top_i, "top_weights": gates})

        # 2. Execute ONE weight-shared Looped Backbone iteration (+ Tier-1 HyperLoRA)
        cur_tokens, cur_slots, lam_t, _ = looped_backbone_step(
            cur_tokens, cur_slots, tokens_init, t, bb_p, bb_cfg,
            tier1_lora=tier1_lora, inj_src=inj_src, compute_halt=(t < int(num_steps) - 1),
        )
        is_last = (t == int(num_steps) - 1)
        p_t = rem_prob if is_last else (rem_prob * lam_t)
        rem_prob = torch.zeros_like(rem_prob) if is_last else (rem_prob * (1.0 - lam_t))
        halt_probs.append(p_t)
        wt = p_t.view(bsz, 1, 1)
        acc_tokens = (wt * cur_tokens) if acc_tokens is None else (acc_tokens + wt * cur_tokens)
        acc_slots = (wt * cur_slots) if acc_slots is None else (acc_slots + wt * cur_slots)

    out_tokens = rms_norm(acc_tokens, bb_p["out_norm.w"])
    out_slots = rms_norm(acc_slots, bb_p["out_norm.w"])
    pooled = out_slots.mean(dim=1)
    halt_mat = torch.stack(halt_probs, dim=1)
    ponder_kl = compute_ponder_kl_loss(halt_mat, halt_prior=bb_cfg["halt_prior"])

    # Candidate entity match features + Bilinear SkillOp M_op + Pointer Head
    sim_raw = (cur_ent.unsqueeze(1) * batch["cand_vecs"]).sum(dim=-1, keepdim=True)
    sim_norm = (F.normalize(cur_ent, dim=-1, eps=1e-6).unsqueeze(1) * batch["cand_vecs"]).sum(dim=-1, keepdim=True)
    sim_feats = torch.cat((sim_raw, sim_norm), dim=-1)  # [B, 4, 2]

    op_delta = _compile_apply_skill_ops(
        batch["cards"], global_ctx, sim_feats, batch["ent_nums"], params, cfg,
    )
    ent_h = out_tokens[:, 1:3, :] + ent_toks
    card_h = out_tokens[:, 3:7, :] + crd_toks + F.linear(sim_feats, params["hd.sim_to_card.w"], params["hd.sim_to_card.b"])
    a_idx = torch.zeros((bsz, N_CARDS), dtype=torch.long, device=device)
    c_idx = torch.arange(N_CARDS, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)
    t_idx = torch.ones((bsz, N_CARDS), dtype=torch.long, device=device)
    # Deliberately NO oracle legal_mask: model learns MP/CD/med-cap legality from stats & rules!
    all_open = torch.ones((bsz, N_CARDS), dtype=torch.bool, device=device)
    dec = score_legal_candidates(
        ent_h, pooled, card_h, a_idx, c_idx, t_idx, all_open, hd_p, hd_cfg,
        skill_op_delta=op_delta, return_pair_h=True,
    )
    pair_h = dec["pair_h"]
    aux_legal = F.linear(pair_h, params["hd.aux_legal.w"], params["hd.aux_legal.b"]).squeeze(-1)
    mh = F.gelu(F.linear(pair_h, params["hd.aux_mech1.w"], params["hd.aux_mech1.b"]))
    mech_out = F.linear(mh, params["hd.aux_mech2.w"], params["hd.aux_mech2.b"])  # [B, 4, 4]
    aux_lethal, aux_first, aux_ldmg, aux_val = mech_out.unbind(dim=-1)
    mech_feats = torch.stack((torch.sigmoid(aux_lethal), torch.sigmoid(aux_first), aux_ldmg, aux_val), dim=-1)
    ctx_p = torch.cat((pooled, batch["prim_oh"]), dim=-1)
    sg = F.linear(ctx_p, params["hd.sym_gate.w"], params["hd.sym_gate.b"])
    mw = F.linear(ctx_p, params["hd.mech_mix.w"], params["hd.mech_mix.b"])
    # Self-predicted legality suppression (100% learned, ZERO oracle at test time!)
    leg_pen = F.softplus(-aux_legal) * 4.0
    logits = dec["raw_logits"] + (sg.unsqueeze(1) * sim_feats).sum(dim=-1) + (mw.unsqueeze(1) * mech_feats).sum(dim=-1) - leg_pen

    res = {
        "logits": logits, "probs": F.softmax(logits, dim=-1),
        "cur_ent": cur_ent, "hop_ent_preds": hop_ent_preds,
        "halt_probs": halt_mat, "ponder_kl": ponder_kl, "aux_legal_logits": aux_legal,
        "aux_lethal": aux_lethal, "aux_first": aux_first, "aux_ldmg": aux_ldmg, "aux_val": aux_val,
    }
    if return_trace:
        res["kb_trace"] = kb_trace
    return res
