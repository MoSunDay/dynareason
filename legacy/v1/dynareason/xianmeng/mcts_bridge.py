"""Dynamic-Weight Neural-Guided SM-MCTS Bridge & Exact <kb_cite> Trace Extractor (TODO #20).

Pure functional (zero classes; strictly <= 400 lines).
Binds frozen DynaReason-v2-MetaRL + hot-compiled `W_kb_patch` (`optimizer_steps == 0`)
via bit-exact shared-backbone (`B=1`) + per-unit candidate (`B=N_units`) GPU forward
returning Neural Prior P(a|s), Value V(s), and exact DynFFN `<kb_cite>` provenance.
"""

import math
import time

import numpy as np
import torch

from dynareason.meta_combat.combat_featurizer import SYM_DIM
from dynareason.xianmeng.kb_bridge import _build_entity_arrays
from dynareason.xianmeng.mcts_prior_gpu import (
    extract_exact_kb_cites as _extract_exact_kb_cites,
    fast_multi_unit_forward as _fast_multi_unit_forward,
    get_cached_kb_tensors as _get_cached_kb_tensors,
)


def _prefilter_unit_actions(acts, slot, a_ent, ent_num, slot_to_idx, cards_meta, can_team_cleanse):
    """Pre-filter strictly redundant actions (revive-on-alive, full-HP medicine, unreachable pre-cleanse)."""
    out = []
    for a in acts:
        if a.get("requires_pre_cleanse") and (not can_team_cleanse): continue
        cm = cards_meta.get(str(a["card_id"]), {})
        t_is_ally, t_slot = bool(a["target_is_ally"]), int(a["target_slot"])
        t_ent = slot_to_idx[(True, slot + 5)] if (a.get("kind") == "summon_pet" and (True, slot + 5) in slot_to_idx) else slot_to_idx.get((t_is_ally, t_slot), a_ent)
        if cm.get("is_revive") and cm.get("target_count", 1) == 1 and ent_num[t_ent, 9] > 0.5: continue
        if a.get("kind") == "medicine" and cm.get("is_cleanse") and t_is_ally and ent_num[t_ent, 12] < 0.5: continue
        if a.get("kind") == "medicine" and t_is_ally and (not cm.get("is_revive")) and (not cm.get("is_cleanse")) and ent_num[t_ent, 2] >= (0.30 if ent_num[t_ent, 11] > 0.5 else 0.88): continue
        out.append(a)
    return out if out else [a for a in acts if not a.get("requires_pre_cleanse")] or list(acts)


def _coordinate_greedy_choices(unit_entries, per_unit_map, ent_num, slot_to_idx, compiled_kb, allies, enemies, glob_num):
    """KB-exact tiered greedy coordination matching kb_bridge (mass-revive, pre-cleanse, medicine ladder, overkill)."""
    cards_meta, c_map, c_num = compiled_kb["cards"], compiled_kb["card_id_to_idx"], compiled_kb["c_num"]
    dead_allies = sum(1 for u in allies if not bool(u.get("alive", False)))
    has_sealed = any(ent_num[ue["a_ent"], 12] > 0.5 for ue in unit_entries)

    def _tier_key(ue):
        ae = ue["a_ent"]
        is_s = ent_num[ae, 12] > 0.5
        has_mr = (dead_allies >= 2) and (not is_s) and any(
            cards_meta.get(p["card_id"], {}).get("is_revive") and cards_meta.get(p["card_id"], {}).get("target_count", 1) >= 2
            for p in per_unit_map[ue["slot"]] if not p.get("requires_pre_cleanse")
        )
        can_cl = has_sealed and (not is_s) and any(
            cards_meta.get(p["card_id"], {}).get("is_cleanse") and p["target_is_ally"]
            for p in per_unit_map[ue["slot"]] if not p.get("requires_pre_cleanse")
        )
        tier = 0 if has_mr else (1 if can_cl else (3 if is_s else 2))
        return (tier, -float(ent_num[ae, 6]), ue["slot"])

    revived_allies, cleansed_allies, pre_cleansed, doomed_enemies = set(), set(), set(), set()
    committed_dmg, attackers_on = {}, {}
    med_left = int(round(float(glob_num[13])))
    med_taken = {i: int(round(float(ent_num[i, 15]))) for i in range(ent_num.shape[0])}
    live_enemy_ents = [slot_to_idx[(False, int(e["unit_ref"]["slot"]))] for e in enemies if e.get("alive", False)]
    choices = []
    for ue in sorted(unit_entries, key=_tier_key):
        slot, ae, priors, picked = ue["slot"], ue["a_ent"], per_unit_map[ue["slot"]], None
        undoomed = [e for e in live_enemy_ents if e not in doomed_enemies]
        for pe in priors:
            if pe.get("requires_pre_cleanse") and (slot not in pre_cleansed): continue
            cm = cards_meta.get(pe["card_id"], {})
            t_is_ally = bool(pe["target_is_ally"])
            t_ent = slot_to_idx[(True, slot + 5)] if (pe.get("kind") == "summon_pet" and (True, slot + 5) in slot_to_idx) else slot_to_idx.get((t_is_ally, int(pe["target_slot"])), ae)
            if cm.get("is_revive") and cm.get("target_count", 1) == 1 and (t_ent in revived_allies or ent_num[t_ent, 9] > 0.5): continue
            if cm.get("is_cleanse") and t_is_ally and t_ent in cleansed_allies: continue
            if (not t_is_ally) and cm.get("target_count", 1) == 1 and (t_ent in doomed_enemies) and undoomed: continue
            if pe.get("kind") == "medicine" and med_left <= 0: continue
            picked = pe
            break
        picked = picked or next((p for p in priors if not p.get("requires_pre_cleanse")), priors[0])
        choices.append({"slot": slot, "action_idx": int(picked["action_idx"]), "score": float(picked["logit"])})
        cm_p = cards_meta.get(picked["card_id"], {})
        t_ent_p = slot_to_idx.get((bool(picked["target_is_ally"]), int(picked["target_slot"])), ae)
        if picked.get("kind") == "medicine":
            med_left = max(0, med_left - 1)
            med_taken[t_ent_p] = med_taken.get(t_ent_p, 0) + 1
        if cm_p.get("is_cleanse") and picked["target_is_ally"]:
            cleansed_allies.add(t_ent_p); pre_cleansed.add(int(picked["target_slot"]))
        if cm_p.get("is_revive") and picked["target_is_ally"]:
            if cm_p.get("target_count", 1) >= 2:
                for u_al in allies:
                    if not u_al.get("alive", False):
                        revived_allies.add(slot_to_idx[(True, int(u_al["unit_ref"]["slot"]))])
            else:
                revived_allies.add(t_ent_p)
        cv = c_num[c_map.get(picked["card_id"], c_map["core:basic_attack"])]
        if cv[0] >= 0.25 and (not picked["target_is_ally"]):
            t_def = float(ent_num[t_ent_p, 5]) * (1.0 - float(cv[6])) * float(glob_num[1])
            est_d = max(1.0, (float(ent_num[ae, 4]) * float(cv[0]) - t_def) * float(glob_num[0]))
            committed_dmg[t_ent_p] = committed_dmg.get(t_ent_p, 0.0) + est_d
            attackers_on[t_ent_p] = attackers_on.get(t_ent_p, 0) + 1
            if committed_dmg[t_ent_p] >= 1.15 * (float(ent_num[t_ent_p, 0]) + float(ent_num[t_ent_p, 7])) and attackers_on[t_ent_p] >= 2:
                doomed_enemies.add(t_ent_p)
    choices.sort(key=lambda c: c["slot"])
    return choices


def evaluate_prior_value_trace(turn_req, compiled_kb, frozen_params, cfg,
                               num_steps=4, device="cuda:1", fast_wire=False):
    """Single-pass shared-backbone GPU evaluation of P(a|s), V(s), and `<kb_cite>`."""
    t0 = time.perf_counter()
    ent_sym, ent_tag, ent_tags2, ent_num, slot_to_idx, ally_ratios = _build_entity_arrays(turn_req, compiled_kb)
    allies, enemies, turn = turn_req.get("ally_units", []), turn_req.get("enemy_units", []), int(turn_req.get("turn", 1))
    alive_enemies = sum(1 for u in enemies if u.get("alive", False))
    med_used_team = sum(int(u.get("medicines_used", 0)) for u in allies)
    burned_ents = {
        slot_to_idx[(is_al, int(u["unit_ref"]["slot"]))]
        for is_al, grp in ((True, allies), (False, enemies))
        for u in grp
        if u.get("soul_burned", False) or any("soul_burn" in str(s.get("key", "")).lower() for s in (u.get("statuses") or []))
    }

    glob_num = compiled_kb["glob_base"].copy()
    glob_num[11], glob_num[12], glob_num[13] = float(turn), float(alive_enemies), max(0.0, glob_num[6] - float(med_used_team))
    c_map, cards_meta, card_ids = compiled_kb["card_id_to_idx"], compiled_kb["cards"], compiled_kb["card_ids"]
    unit_legal = turn_req.get("unit_legal", [])
    injured_allies = sum(
        1 for u_a in allies
        if ent_num[slot_to_idx[(True, int(u_a["unit_ref"]["slot"]))], 9] > 0.5
        and ent_num[slot_to_idx[(True, int(u_a["unit_ref"]["slot"]))], 2] < 0.82
    )
    can_team_cleanse = any(
        ent_num[slot_to_idx[(True, int(ul["slot"]))], 12] < 0.5
        and any(cards_meta.get(str(a["card_id"]), {}).get("is_cleanse") and a.get("target_is_ally")
                for a in ul.get("actions", []) if not a.get("requires_pre_cleanse"))
        for ul in unit_legal if (True, int(ul["slot"])) in slot_to_idx
    )

    c_num_base = compiled_kb["c_num"].copy()
    phys_mask = np.array([cards_meta[cid].get("dmg_stat") == "phys" and c_num_base[i, 0] > 0.0 for i, cid in enumerate(card_ids)], dtype=bool)
    magic_mask = np.array([cards_meta[cid].get("dmg_stat") == "magic" and c_num_base[i, 0] > 0.0 for i, cid in enumerate(card_ids)], dtype=bool)
    for ci_k, cid_k in enumerate(card_ids):
        cm_k = cards_meta[cid_k]
        if c_num_base[ci_k, 1] > 0.0 and (not cm_k.get("is_revive")) and (not cm_k.get("is_cleanse")):
            if injured_allies == 0: c_num_base[ci_k, 1] *= 0.05
            elif cm_k.get("target_count", 1) > 1:
                eff_h_n = max(1, min(int(cm_k["target_count"]), injured_allies))
                c_num_base[ci_k, 1] = min(2.4, c_num_base[ci_k, 1] * (1.0 + 0.65 * (eff_h_n - 1)))

    unit_entries = []
    for ul in unit_legal:
        slot = int(ul["slot"])
        a_ent = slot_to_idx.get((True, slot))
        raw_acts = list(ul.get("actions") or [])
        if a_ent is None or not raw_acts: continue
        acts = _prefilter_unit_actions(raw_acts, slot, a_ent, ent_num, slot_to_idx, cards_meta, can_team_cleanse)
        p_rat, m_rat = ally_ratios.get(slot, (1.0, 1.0))
        cn_u = c_num_base.copy()
        if phys_mask.any(): cn_u[phys_mask, 0] *= p_rat
        if magic_mask.any(): cn_u[magic_mask, 0] *= m_rat
        rows = []
        for a in acts:
            ci = c_map.get(str(a["card_id"]), c_map["core:basic_attack"])
            t_is_ally, t_slot = bool(a["target_is_ally"]), int(a["target_slot"])
            t_ent = slot_to_idx[(True, slot + 5)] if (a.get("kind") == "summon_pet" and (True, slot + 5) in slot_to_idx) else slot_to_idx.get((t_is_ally, t_slot), a_ent)
            rows.append((a, ci, t_ent))
        unit_entries.append({"slot": slot, "a_ent": a_ent, "c_num": cn_u, "rows": rows})

    if not unit_entries:
        return {"choices": [], "per_unit": [], "value_estimate": 0.0, "kb_cites": [], "elapsed_ms": 0.0}

    B, K = len(unit_entries), max(len(u["rows"]) for u in unit_entries)
    a_np, c_np, t_np = np.zeros((B, K), dtype=np.int64), np.zeros((B, K), dtype=np.int64), np.zeros((B, K), dtype=np.int64)
    m_np, c_num_np = np.zeros((B, K), dtype=bool), np.stack([u["c_num"] for u in unit_entries], axis=0)
    for b, ue in enumerate(unit_entries):
        for k, (_a, ci, te) in enumerate(ue["rows"]):
            a_np[b, k], c_np[b, k], t_np[b, k], m_np[b, k] = ue["a_ent"], ci, te, True

    kb_t = _get_cached_kb_tensors(compiled_kb, device)
    with torch.inference_mode():
        logits_t, val_est = _fast_multi_unit_forward(
            torch.from_numpy(ent_sym).unsqueeze(0).to(device),
            torch.from_numpy(ent_tag).unsqueeze(0).to(device),
            torch.from_numpy(ent_tags2).unsqueeze(0).to(device),
            torch.from_numpy(ent_num).unsqueeze(0).to(device),
            kb_t["glob_sym"],
            torch.from_numpy(glob_num).unsqueeze(0).to(device),
            kb_t, torch.from_numpy(c_num_np).to(device),
            torch.from_numpy(a_np).to(device), torch.from_numpy(c_np).to(device),
            torch.from_numpy(t_np).to(device), torch.from_numpy(m_np).to(device),
            frozen_params, cfg, num_steps=int(num_steps),
        )
        logits_np = logits_t.detach().cpu().numpy()

    per_unit, per_unit_map, turn_cites = [], {}, []
    cite_k, wire_k = (1, 20) if fast_wire else (4, 64)
    for b, ue in enumerate(unit_entries):
        n_acts = len(ue["rows"])
        raw_sc = logits_np[b, :n_acts].astype(np.float64)
        mx = float(raw_sc.max())
        ex = np.exp(np.clip((raw_sc - mx) / 0.85, -30.0, 0.0))
        probs = ex / max(float(ex.sum()), 1e-12)
        order = np.argsort(-raw_sc)[:wire_k]
        u_prior = []
        for rank_i, loc_i in enumerate(order):
            act, ci, te = ue["rows"][int(loc_i)]
            cites = _extract_exact_kb_cites(
                ue["a_ent"], ci, te, ent_tags2, compiled_kb["c_tag"], ue["c_num"], compiled_kb,
                glob_num, bool(act["target_is_ally"]), (te in burned_ents),
            ) if rank_i < cite_k else []
            item = {
                "action_idx": int(act["idx"]), "card_id": str(act["card_id"]), "kind": str(act.get("kind", "")),
                "requires_pre_cleanse": bool(act.get("requires_pre_cleanse", False)),
                "target_is_ally": bool(act["target_is_ally"]), "target_slot": int(act["target_slot"]),
                "logit": round(float(raw_sc[loc_i]), 4), "prob": round(float(probs[loc_i]), 4),
            }
            if cites: item["kb_cites"] = cites
            u_prior.append(item)
        for ct in u_prior[0].get("kb_cites", ()):
            if ct not in turn_cites: turn_cites.append(ct)
        per_unit.append({"slot": ue["slot"], "prior": u_prior})
        per_unit_map[ue["slot"]] = u_prior

    choices = _coordinate_greedy_choices(unit_entries, per_unit_map, ent_num, slot_to_idx, compiled_kb, allies, enemies, glob_num)
    return {
        "choices": choices, "per_unit": per_unit, "value_estimate": round(val_est, 4),
        "kb_cites": turn_cites[:8], "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "ent_num": ent_num, "ent_tags2": ent_tags2, "slot_to_idx": slot_to_idx,
        "glob_num": glob_num, "c_num": c_num_base, "burned_ents": burned_ents,
    }


def _sim_plan_value(plan, opp_plan, pv, compiled_kb):
    """Fast KB-exact simultaneous 1-ply combat transition evaluator for Decoupled-PUCT MCTS."""
    ent, ent_tags2, slot_to_idx = pv["ent_num"].copy(), pv["ent_tags2"], pv["slot_to_idx"]
    glob_num, c_num = pv["glob_num"], pv["c_num"]
    c_map, c_tag = compiled_kb["card_id_to_idx"], compiled_kb["c_tag"]
    kb_facts, kb_mask, edges_meta = compiled_kb["kb_facts"], compiled_kb["kb_mask"], compiled_kb.get("edges_meta", ())

    def _rel_bonus(ae, ci, te, is_ally_t):
        if len(edges_meta) == 0: return 0.0, 1.0, 0.0
        att_t, tgt_t = np.concatenate([ent_tags2[ae], c_tag[ci][None, :]], axis=0), ent_tags2[te]
        ks, ko = kb_facts[:, :SYM_DIM], kb_facts[:, SYM_DIM:2 * SYM_DIM]
        c_mult, shd_ign, refl = 1.0, 0.0, 0.0
        for r_i, (_su, pr, _ob, w) in enumerate(edges_meta):
            if r_i >= len(kb_mask) or not kb_mask[r_i]: continue
            if pr == "counters" and min(float((att_t @ ks[r_i]).max()), float((tgt_t @ ko[r_i]).max())) > 0.90:
                c_mult = max(c_mult, 1.0 + 0.55 * w)
            elif pr == "pierces" and min(float((att_t @ ks[r_i]).max()), float((tgt_t @ ko[r_i]).max())) > 0.90:
                shd_ign = max(shd_ign, w)
            elif pr == "immune_to" and min(float((tgt_t @ ks[r_i]).max()), float((att_t @ ko[r_i]).max())) > 0.90:
                c_mult = 0.0
            elif pr == "thorns" and not is_ally_t and float((tgt_t @ ks[r_i]).max()) > 0.90:
                refl = max(refl, w)
        if c_mult > 1.05: refl = 0.0
        return shd_ign, c_mult, refl

    score = 0.0
    for slot, act in plan:
        ae = slot_to_idx.get((True, slot))
        if ae is None or ent[ae, 9] < 0.5: continue
        ci = c_map.get(act["card_id"], c_map["core:basic_attack"])
        cv, te = c_num[ci], slot_to_idx.get((act["target_is_ally"], act["target_slot"]), ae)
        if act["target_is_ally"]:
            if cv[12] > 0.5 and ent[te, 12] > 0.5:
                ent[te, 12] = 0.0; score += 0.34 + 0.08 * float(cv[8]) - 0.08 * float(cv[9])
            if cv[13] > 0.5 and ent[te, 9] < 0.5:
                ent[te, 9], ent[te, 0] = 1.0, 0.35 * ent[te, 1]; score += 0.42
            if cv[1] > 0.0 and ent[te, 9] > 0.5:
                dec = 1.0 if (cv[18] > 0.5 or cv[9] < 0.5) else float(glob_num[7 + min(3, int(ent[te, 15]))])
                healed = min(max(0.0, ent[te, 1] - ent[te, 0]), float(cv[1]) * dec * ent[te, 1])
                ent[te, 0] += healed; score += 0.48 * (healed / max(ent[te, 1], 1e-3)) - 0.03 * float(cv[9])
            if cv[2] > 0.0 and ent[te, 9] > 0.5:
                ent[te, 7] += float(cv[2]) * ent[te, 1]
                score += 0.34 * float(cv[2]) * (1.35 - 0.65 * (ent[te, 0] / max(ent[te, 1], 1e-3)))
        elif ent[te, 9] >= 0.5:
            if cv[11] > 0.5 and ent[te, 12] < 0.5: ent[te, 12] = 1.0; score += 0.24
            if cv[14] > 0.5: score += 0.22 * min(1.0, float(ent[te, 8]) / 100.0)
            if cv[0] > 0.0:
                shd_ign, c_mult, refl = _rel_bonus(ae, ci, te, False)
                t_def = float(ent[te, 5]) * (1.0 - float(cv[6])) * float(glob_num[1])
                raw_d = max(1.0, (float(ent[ae, 4]) * float(cv[0]) - t_def) * float(glob_num[0])) * c_mult
                hp_dmg = max(0.0, raw_d - float(ent[te, 7]) * (1.0 - max(float(cv[7]), shd_ign)))
                ent[te, 0] = max(0.0, float(ent[te, 0]) - hp_dmg)
                aoe_k = 1.0 + 0.35 * max(0.0, float(cv[3]) - 1.0)
                score += (0.55 * (hp_dmg / max(ent[te, 1], 1e-3)) * aoe_k + (0.28 if ent[te, 0] <= 1.0 else 0.0)) - 0.45 * refl
    return float(math.tanh(score - 0.12 * (1.0 + 0.25 * float(opp_plan)) + 0.35 * pv["value_estimate"]))


def run_neural_sm_mcts_python(turn_req, compiled_kb, frozen_params, cfg,
                              sims=48, num_steps=4, device="cuda:1", c_puct=1.40):
    """Lightweight (48-sim < 80ms) or Deep (256-sim) Neural-Guided Decoupled-PUCT SM-MCTS."""
    t0 = time.perf_counter()
    pv = evaluate_prior_value_trace(turn_req, compiled_kb, frozen_params, cfg, num_steps=num_steps, device=device)
    t_prior = pv["elapsed_ms"]
    if not pv["per_unit"]:
        return {"choices": [], "top_plans": [], "value_estimate": 0.0, "kb_cites": [], "sims": sims, "elapsed_ms": t_prior}

    max_k = 8 if sims <= 64 else 12
    base_plan = [(u["slot"], u["prior"][0]) for u in pv["per_unit"]]
    plans, plan_logp = [base_plan], [sum(math.log(max(u["prior"][0]["prob"], 1e-4)) for u in pv["per_unit"])]
    for ui, u in enumerate(pv["per_unit"]):
        for alt in u["prior"][1:5]:
            cand = list(base_plan); cand[ui] = (u["slot"], alt)
            plans.append(cand)
            plan_logp.append(plan_logp[0] - math.log(max(u["prior"][0]["prob"], 1e-4)) + math.log(max(alt["prob"], 1e-4)))
    order = sorted(range(len(plans)), key=lambda i: -plan_logp[i])[:max_k]
    plans = [plans[i] for i in order]
    lps = np.array([plan_logp[i] for i in order], dtype=np.float64)
    lps -= lps.max()
    priors = np.exp(lps) / max(float(np.exp(lps).sum()), 1e-12)

    k_a, k_b = len(plans), 3
    n_a, w_a = np.zeros(k_a, dtype=np.float64), np.zeros(k_a, dtype=np.float64)
    n_b, w_b = np.zeros(k_b, dtype=np.float64), np.zeros(k_b, dtype=np.float64)
    p_b = np.array([0.45, 0.35, 0.20], dtype=np.float64)
    ts0 = time.perf_counter()
    for sim_i in range(max(1, int(sims))):
        sq = math.sqrt(sim_i + 1.0)
        ia = int(np.argmax(np.where(n_a > 0, w_a / np.maximum(n_a, 1.0), 0.0) + c_puct * priors * sq / (1.0 + n_a)))
        ib = int(np.argmax(np.where(n_b > 0, w_b / np.maximum(n_b, 1.0), 0.0) + c_puct * p_b * sq / (1.0 + n_b)))
        v_blend = 0.45 * _sim_plan_value(plans[ia], ib, pv, compiled_kb) + 0.55 * math.tanh(0.35 * (plan_logp[order[ia]] - plan_logp[order[0]] + 1.5))
        n_a[ia] += 1.0; w_a[ia] += v_blend; n_b[ib] += 1.0; w_b[ib] -= v_blend
    t_search = round((time.perf_counter() - ts0) * 1000.0, 3)

    q_final = w_a / np.maximum(n_a, 1.0)
    rank_idx = sorted(range(k_a), key=lambda i: (-n_a[i], -q_final[i]))
    best_i = rank_idx[0]
    choices = [{"slot": sl, "action_idx": act["action_idx"], "score": round(float(q_final[best_i]), 4)} for sl, act in plans[best_i]]
    top_plans = []
    for ri in rank_idx[:3]:
        cites = []
        for _sl, act in plans[ri]:
            for ct in act.get("kb_cites", ()):
                if ct not in cites: cites.append(ct)
        top_plans.append({
            "visits": int(n_a[ri]), "q_value": round(float(q_final[ri]), 4), "prior_prob": round(float(priors[ri]), 4),
            "actions": [{"slot": sl, "card_id": act["card_id"], "target_slot": act["target_slot"], "target_is_ally": act["target_is_ally"]} for sl, act in plans[ri]],
            "kb_cites": cites[:6],
        })
    return {
        "choices": choices, "top_plans": top_plans, "value_estimate": round(float(q_final[best_i]), 4),
        "kb_cites": top_plans[0]["kb_cites"] if top_plans else pv["kb_cites"],
        "sims": int(sims), "prior_ms": t_prior, "search_ms": t_search,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
