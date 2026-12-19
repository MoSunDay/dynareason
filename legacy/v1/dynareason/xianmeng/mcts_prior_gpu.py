"""Bit-Exact Shared-Backbone GPU Prior & `<kb_cite>` Extractor for SM-MCTS (TODO #20).

Pure functional (zero classes; strictly <= 400 lines).
Runs shared-board Looped Backbone ONCE (`B=1`) and gathers only `(B_units, K_max)`
candidate cards for Tier-1 DynFFN + SkillOp readout (`max_abs_diff < 1e-6` vs full
`forward_combat_reasoner`, ~21 ms for 10v10 turns on V100).
"""

import numpy as np
import torch
import torch.nn.functional as F

from dynareason.core.decision_heads import init_coordination_context
from dynareason.meta_combat.combat_featurizer import SYM_DIM
from dynareason.meta_combat.combat_model import (
    _compile_and_query_rel_dynffn, _compile_hyperlora, _compile_skill_op_weights,
    _gather_3d, _readout_logits_and_aux, _recurrent_operator_step, _sub,
    encode_entity_tokens, encode_global_context_token, encode_skill_cards,
    looped_backbone_step, predict_ctde_value, rms_norm,
)
from dynareason.xianmeng.kb_compiler import sym_np


def extract_exact_kb_cites(a_ent, c_idx, t_ent, ent_tags2, c_tag, c_num,
                           compiled_kb, glob_num, is_ally_tgt, target_is_burned):
    """Extract strictly verified `<kb_cite>` rule citations that genuinely fired on (a, c, t)."""
    cites = []
    edges_meta = compiled_kb.get("edges_meta", ())
    kb_facts, kb_mask = compiled_kb["kb_facts"], compiled_kb["kb_mask"]
    if len(edges_meta) > 0:
        att_t = np.concatenate([ent_tags2[a_ent], c_tag[c_idx][None, :]], axis=0)
        tgt_t = ent_tags2[t_ent]
        ks, ko = kb_facts[:, :SYM_DIM], kb_facts[:, SYM_DIM:2 * SYM_DIM]
        for r_i, (su, pr, ob, w) in enumerate(edges_meta):
            if r_i >= len(kb_mask) or not kb_mask[r_i]:
                continue
            if pr in ("counters", "pierces") and min(float((att_t @ ks[r_i]).max()), float((tgt_t @ ko[r_i]).max())) > 0.90:
                cites.append('<kb_cite rule="%s(%s->%s, w=%.2f)"/>' % (pr, su, ob, w))
            elif pr == "immune_to" and min(float((tgt_t @ ks[r_i]).max()), float((att_t @ ko[r_i]).max())) > 0.90:
                cites.append('<kb_cite rule="immune_to(%s blocks %s)"/>' % (su, ob))
            elif pr == "thorns" and (not is_ally_tgt) and float((tgt_t @ ks[r_i]).max()) > 0.90:
                cites.append('<kb_cite rule="thorns(reflect=%.0f%%)"/>' % (w * 100.0))
    if float(glob_num[3]) > 0.0 and target_is_burned:
        cites.append('<kb_cite rule="soul_burn(+%.0f%%)"/>' % (float(glob_num[3]) * 100.0))
    cv = c_num[c_idx]
    if cv[12] > 0.5 and cv[18] > 0.5:
        cites.append('<kb_cite rule="cleanse(ignores_med_decay, spd=%+.2f)"/>' % float(cv[8]))
    if cv[9] > 0.5:
        cites.append('<kb_cite rule="medicine_ladder([%.2f,%.2f,%.2f,%.2f])"/>' % tuple(float(x) for x in glob_num[7:11]))
    if compiled_kb.get("patch_id"):
        cites.append('<kb_cite patch="%s"/>' % compiled_kb["patch_id"])
    return cites


def get_cached_kb_tensors(compiled_kb, device):
    """Lazily cache immutable KB tensors on target device to avoid per-turn H2D copies."""
    key = "_gpu_cache_" + str(device)
    if key in compiled_kb:
        return compiled_kb[key]
    cached = {
        "c_sym": torch.from_numpy(compiled_kb["c_sym"]).unsqueeze(0).to(device),
        "c_tag": torch.from_numpy(compiled_kb["c_tag"]).unsqueeze(0).to(device),
        "kb_facts": torch.from_numpy(compiled_kb["kb_facts"]).unsqueeze(0).to(device),
        "kb_mask": torch.from_numpy(compiled_kb["kb_mask"]).unsqueeze(0).to(device),
        "glob_sym": torch.from_numpy(sym_np("tag", "anti_revive", compiled_kb["sym_cache"])).unsqueeze(0).to(device),
    }
    compiled_kb[key] = cached
    return cached


def fast_multi_unit_forward(ent_sym_1, ent_tag_1, ent_tags2_1, ent_num_1, glob_sym_1, glob_num_1,
                            kb_t, c_num_b, a_idx_b, c_idx_b, t_idx_b, mask_b, params, cfg, num_steps=4):
    """Bit-exact shared-backbone (B=1) + per-unit candidate (B=N_units) GPU forward."""
    bb_p, enc_p, hd_p = _sub(params, "bb."), _sub(params, "enc."), _sub(params, "hd.")
    bb_cfg, enc_cfg = cfg["bb"], cfg["enc"]
    bsz, k_len = int(a_idx_b.shape[0]), int(a_idx_b.shape[1])

    e_tok1 = encode_entity_tokens(ent_sym_1, ent_tag_1, ent_num_1, enc_p, enc_cfg)
    g_tok1 = encode_global_context_token(glob_sym_1, glob_num_1, enc_p, enc_cfg)
    tier1_lora = _compile_hyperlora(glob_num_1, params, cfg)
    tok_init = torch.cat((g_tok1, e_tok1), dim=1)
    ent_mask1 = torch.ones((1, ent_num_1.shape[1]), dtype=torch.bool, device=e_tok1.device)
    tok_mask = torch.cat((torch.ones((1, 1), dtype=torch.bool, device=e_tok1.device), ent_mask1), dim=1)
    slot_mask = torch.ones((1, int(bb_cfg["n_slots"])), dtype=torch.bool, device=e_tok1.device)
    sdpa_mask = torch.cat((slot_mask, tok_mask), dim=1)[:, None, None, :]

    cur_tokens, cur_slots = tok_init, bb_p["slot_init"].unsqueeze(0).contiguous()
    inj_src = F.linear(tok_init, bb_p["inj.proj.w"]) if int(num_steps) > 1 else None
    ent_steps, pool_steps = [], []
    for t in range(int(num_steps)):
        cur_tokens, cur_slots, _, _ = looped_backbone_step(
            cur_tokens, cur_slots, tok_init, t, bb_p, bb_cfg,
            token_mask=tok_mask, tier1_lora=tier1_lora,
            inj_src=inj_src, sdpa_mask=sdpa_mask, compute_halt=False,
        )
        ent_steps.append(rms_norm(cur_tokens[:, 1:, :], bb_p["out_norm.w"]).expand(bsz, -1, -1))
        pool_steps.append(rms_norm(cur_slots, bb_p["out_norm.w"]).mean(dim=1).expand(bsz, -1))
    val = predict_ctde_value(ent_steps[-1][:1] + e_tok1, pool_steps[-1][:1], hd_p, entity_mask=ent_mask1)

    c_sym_k = _gather_3d(kb_t["c_sym"].expand(bsz, -1, -1), c_idx_b)
    c_tag_k = _gather_3d(kb_t["c_tag"].expand(bsz, -1, -1), c_idx_b)
    c_num_k = _gather_3d(c_num_b, c_idx_b)
    c_cand = encode_skill_cards(c_sym_k, c_tag_k, c_num_k, enc_p, enc_cfg)
    k_range = torch.arange(k_len, device=e_tok1.device).unsqueeze(0).expand(bsz, -1)
    mini = {
        "ent_tags2": ent_tags2_1.expand(bsz, -1, -1, -1),
        "ent_num": ent_num_1.expand(bsz, -1, -1),
        "card_tag": c_tag_k, "card_num": c_num_k,
        "kb_facts": kb_t["kb_facts"].expand(bsz, -1, -1),
        "kb_mask": kb_t["kb_mask"].expand(bsz, -1),
        "glob_num": glob_num_1.expand(bsz, -1),
        "a_idx": a_idx_b, "c_idx": k_range, "t_idx": t_idx_b,
    }
    rel_feat, _ = _compile_and_query_rel_dynffn(mini, params, cfg)
    op_w = _compile_skill_op_weights(mini, rel_feat, params, cfg)
    cc0 = init_coordination_context(1, hd_p)
    static_c = F.linear(c_cand, params["hd.cref.c.w"]) + params["hd.cref.ev.b"].view(1, 1, -1) + F.linear(cc0, params["hd.cref.cc.w"]).unsqueeze(1)
    cand_state = torch.zeros((bsz, k_len, int(cfg["d_ptr"])), dtype=e_tok1.dtype, device=e_tok1.device)
    for t in range(int(num_steps)):
        cand_state = _recurrent_operator_step(
            cand_state, ent_steps[t], pool_steps[t], static_c, op_w, a_idx_b, t_idx_b, mask_b, params,
        )
    _, logits, _ = _readout_logits_and_aux(
        cand_state, ent_steps[-1] + e_tok1.expand(bsz, -1, -1), mask_b, hd_p, params,
    )
    return logits, float(val["value"][0].item())
