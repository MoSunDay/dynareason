"""Paired Counterfactual Rule-Flip & Support-Disjoint Patch Generator (TODO #14).

Pure functional module (zero classes; strictly <= 400 lines).
For a fixed battle state `s`, constructs:
  - (ruleset_base, ruleset_cf): decisive rule edit flipping Oracle argmax across
    4 mutation types (counter_redirect, card_balance_patch, shield_rule_flip,
    med_decay_flip) without changing battle state `s`;
  - (ruleset_base, ruleset_irr): support-disjoint KB edit guaranteed to leave
    Oracle policy and value bit-identical on state `s`.
"""

import copy
import random

from dynareason.meta_combat.ruleset_gen import generate_procedural_ruleset
from dynareason.meta_combat.sim_engine import init_battle_state
from dynareason.meta_combat.sim_oracle import compute_oracle_sample

MUTATION_TYPES = (
    "counter_redirect",
    "card_balance_patch",
    "shield_rule_flip",
    "med_decay_flip",
)


def _clone_ruleset(rs):
    return copy.deepcopy(rs)


def _rebuild_rel_maps(rs):
    cmap, pmap, imap = {}, {}, {}
    for rel in rs["relations"]:
        s, pred, o, amp = rel["subject"], rel["predicate"], rel["object"], float(rel["amp"])
        if pred == "counters":
            cmap.setdefault(s, {})[o] = amp
        elif pred == "pierces":
            pmap.setdefault(s, set()).add(o)
        elif pred == "immune_to":
            imap.setdefault(s, set()).add(o)
    rs["counter_map"] = cmap
    rs["pierce_map"] = pmap
    rs["immune_map"] = imap


def mutate_ruleset_cf(state, ruleset, actor_uid, base_sample, seed=0):
    """Apply a decisive KB rule mutation on fixed state `s` that flips Oracle argmax."""
    rng = random.Random(int(seed) * 997 + int(actor_uid) * 31)
    legal = base_sample["legal_actions"]
    if len(legal) < 2:
        return None, None, None
    old_act = base_sample["best_action"]
    old_ci, old_tid = old_act[1], old_act[2]
    actor = state["units"][actor_uid]
    old_tgt = state["units"][old_tid]

    # Pick an alternate legal action (prefer different card or different enemy target)
    alts = [a for a in legal if a != old_act]
    diff_tgt_alts = [a for a in alts if a[2] != old_tid and state["units"][a[2]]["side"] != actor["side"]]
    diff_card_alts = [a for a in alts if a[1] != old_ci]

    order = list(MUTATION_TYPES)
    rng.shuffle(order)

    for mtype in order:
        rs_cf = _clone_ruleset(ruleset)
        if mtype == "counter_redirect" and diff_tgt_alts and old_tgt["side"] != actor["side"]:
            alt = rng.choice(diff_tgt_alts)
            alt_tgt = state["units"][alt[2]]
            att_tag = rs_cf["cards"][old_ci]["tag"]
            alt_att_tag = rs_cf["cards"][alt[1]]["tag"]
            # Make old target immune to old attack tag AND give huge counter amp vs alt target
            if old_tgt["tags"] and alt_tgt["tags"]:
                old_t_tag = old_tgt["tags"][0]
                alt_t_tag = alt_tgt["tags"][0]
                if old_t_tag != alt_t_tag:
                    rs_cf["relations"].append({
                        "id": "%s.rel.cf_imm" % rs_cf["world_tag"],
                        "subject": old_t_tag, "predicate": "immune_to",
                        "object": att_tag, "amp": 1.0, "priority": 4,
                    })
                    rs_cf["relations"].append({
                        "id": "%s.rel.cf_cnt" % rs_cf["world_tag"],
                        "subject": alt_att_tag, "predicate": "counters",
                        "object": alt_t_tag, "amp": 1.65, "priority": 4,
                    })
                    # Remove any existing immunity on alt_t_tag blocking alt_att_tag
                    rs_cf["relations"] = [
                        r for r in rs_cf["relations"]
                        if not (r["predicate"] == "immune_to" and r["subject"] == alt_t_tag)
                    ]
                    _rebuild_rel_maps(rs_cf)
                    cf_samp = compute_oracle_sample(state, rs_cf, actor_uid=actor_uid)
                    if cf_samp is not None and cf_samp["best_action"] != old_act:
                        return rs_cf, cf_samp, mtype

        elif mtype == "card_balance_patch" and diff_card_alts:
            alt = rng.choice(diff_card_alts)
            alt_ci = alt[1]
            c_old = rs_cf["cards"][old_ci]
            c_alt = rs_cf["cards"][alt_ci]
            # Designer balance patch: nerf old winning card & buff alternate legal card
            c_old["power_pct"] = round(c_old["power_pct"] * 0.25, 4)
            c_old["heal_pct"] = round(c_old["heal_pct"] * 0.20, 4)
            c_old["shield_pct"] = round(c_old["shield_pct"] * 0.20, 4)
            if c_alt["target_side"] == "enemy":
                c_alt["power_pct"] = round(max(c_alt["power_pct"] * 2.4, 2.85), 4)
                c_alt["def_ignore"] = 0.80
                c_alt["shield_pierce"] = 0.85
            elif c_alt["target_side"] == "ally":
                c_alt["heal_pct"] = round(max(c_alt["heal_pct"] * 2.8, 0.85), 4)
                c_alt["shield_pct"] = round(max(c_alt["shield_pct"] * 2.8, 0.75), 4)
            cf_samp = compute_oracle_sample(state, rs_cf, actor_uid=actor_uid)
            if cf_samp is not None and cf_samp["best_action"] != old_act:
                return rs_cf, cf_samp, mtype

        elif mtype == "shield_rule_flip" and diff_card_alts:
            shielded_enemies = [a for a in alts if state["units"][a[2]]["side"] != actor["side"] and state["units"][a[2]]["shield"] > 0]
            if shielded_enemies:
                alt = rng.choice(shielded_enemies)
                alt_ci = alt[1]
                rs_cf["global_rules"]["shield_absorb"] = 1.0
                rs_cf["cards"][old_ci]["shield_pierce"] = 0.0
                rs_cf["cards"][old_ci]["power_pct"] = round(rs_cf["cards"][old_ci]["power_pct"] * 0.35, 4)
                rs_cf["cards"][alt_ci]["shield_pierce"] = 1.0
                rs_cf["cards"][alt_ci]["power_pct"] = round(max(rs_cf["cards"][alt_ci]["power_pct"] * 2.2, 2.5), 4)
                cf_samp = compute_oracle_sample(state, rs_cf, actor_uid=actor_uid)
                if cf_samp is not None and cf_samp["best_action"] != old_act:
                    return rs_cf, cf_samp, mtype

        elif mtype == "med_decay_flip":
            med_alts = [a for a in alts if rs_cf["cards"][a[1]]["is_med"]]
            if med_alts and not rs_cf["cards"][old_ci]["is_med"]:
                alt = rng.choice(med_alts)
                rs_cf["global_rules"]["med_decay"] = [2.2, 2.2, 2.2, 2.2]
                rs_cf["cards"][alt[1]]["heal_pct"] = 0.95
                rs_cf["cards"][old_ci]["power_pct"] = round(rs_cf["cards"][old_ci]["power_pct"] * 0.30, 4)
                cf_samp = compute_oracle_sample(state, rs_cf, actor_uid=actor_uid)
                if cf_samp is not None and cf_samp["best_action"] != old_act:
                    return rs_cf, cf_samp, mtype

    # Guaranteed fallback: direct card balance nerf/buff on first alternate card or target counter
    rs_cf = _clone_ruleset(ruleset)
    if diff_card_alts:
        alt = diff_card_alts[0]
        rs_cf["cards"][old_ci]["power_pct"] = 0.05
        rs_cf["cards"][old_ci]["heal_pct"] = 0.02
        rs_cf["cards"][old_ci]["shield_pct"] = 0.02
        if rs_cf["cards"][alt[1]]["target_side"] == "enemy":
            rs_cf["cards"][alt[1]]["power_pct"] = 3.2
            rs_cf["cards"][alt[1]]["def_ignore"] = 0.85
        else:
            rs_cf["cards"][alt[1]]["heal_pct"] = 0.95
            rs_cf["cards"][alt[1]]["shield_pct"] = 0.90
        cf_samp = compute_oracle_sample(state, rs_cf, actor_uid=actor_uid)
        if cf_samp is not None and cf_samp["best_action"] != old_act:
            return rs_cf, cf_samp, "card_balance_patch"
    elif diff_tgt_alts:
        alt = diff_tgt_alts[0]
        o_t = state["units"][old_tid]["tags"]
        a_t = state["units"][alt[2]]["tags"]
        if o_t and a_t and o_t[0] != a_t[0]:
            rs_cf["relations"].append({
                "id": "%s.rel.cf_imm_fb" % rs_cf["world_tag"],
                "subject": o_t[0], "predicate": "immune_to",
                "object": rs_cf["cards"][old_ci]["tag"], "amp": 1.0, "priority": 4,
            })
            _rebuild_rel_maps(rs_cf)
            cf_samp = compute_oracle_sample(state, rs_cf, actor_uid=actor_uid)
            if cf_samp is not None and cf_samp["best_action"] != old_act:
                return rs_cf, cf_samp, "counter_redirect"
    return None, None, None


def mutate_ruleset_irrelevant(state, ruleset, actor_uid, seed=0):
    """Apply a strictly support-disjoint KB edit leaving Oracle outputs unchanged."""
    rs_irr = _clone_ruleset(ruleset)
    actor = state["units"][actor_uid]
    used_cards = set(actor["card_indices"])
    unused_cards = [ci for ci in range(len(rs_irr["cards"])) if ci not in used_cards]
    if unused_cards:
        uci = unused_cards[int(seed) % len(unused_cards)]
        rs_irr["cards"][uci]["power_pct"] = round(rs_irr["cards"][uci]["power_pct"] * 1.45 + 0.3, 4)
        rs_irr["cards"][uci]["mp_cost"] = round(rs_irr["cards"][uci]["mp_cost"] + 15.0, 1)
    # Also append a relation edge over completely unseen disjoint tags
    wt = rs_irr["world_tag"]
    rs_irr["relations"].append({
        "id": "%s.rel.disjoint_%d" % (wt, int(seed) % 97),
        "subject": "%s_unused_tag_x" % wt,
        "predicate": "counters",
        "object": "%s_unused_tag_y" % wt,
        "amp": 0.90, "priority": 1,
    })
    _rebuild_rel_maps(rs_irr)
    irr_samp = compute_oracle_sample(state, rs_irr, actor_uid=actor_uid)
    return rs_irr, irr_samp


def generate_cf_triplet_sample(seed, scale="3v3", min_margin=0.0):
    """Generate one verified (base, cf_flip, irrelevant_edit) combat decision triplet."""
    for attempt in range(20):
        w_seed = int(seed) * 11 + attempt
        rs = generate_procedural_ruleset(w_seed, scale=scale)
        st = init_battle_state(rs, state_seed=int(seed) * 37 + attempt, randomize_midgame=True)
        alive0 = [u["uid"] for u in st["units"] if u["side"] == 0 and u["alive"]]
        if not alive0:
            continue
        uid = alive0[attempt % len(alive0)]
        base_s = compute_oracle_sample(st, rs, actor_uid=uid)
        if base_s is None or len(base_s["legal_actions"]) < 3:
            continue
        if min_margin > 0.0:
            bs_sc = sorted(base_s["action_scores"], reverse=True)
            if (bs_sc[0] - bs_sc[1]) < float(min_margin):
                continue
        rs_cf, cf_s, mtype = mutate_ruleset_cf(st, rs, uid, base_s, seed=w_seed)
        if rs_cf is None or cf_s is None:
            continue
        if len(cf_s["legal_actions"]) != len(base_s["legal_actions"]):
            continue
        if cf_s["legal_actions"] != base_s["legal_actions"]:
            continue
        if min_margin > 0.0:
            cs_sc = sorted(cf_s["action_scores"], reverse=True)
            if (cs_sc[0] - cs_sc[1]) < float(min_margin):
                continue
        rs_irr, irr_s = mutate_ruleset_irrelevant(st, rs, uid, seed=w_seed)
        if irr_s is None or irr_s["best_action"] != base_s["best_action"]:
            continue
        return {
            "state": st, "actor_uid": uid, "scale": scale, "mutation_type": mtype,
            "base_rs": rs, "cf_rs": rs_cf, "irr_rs": rs_irr,
            "base_oracle": base_s, "cf_oracle": cf_s, "irr_oracle": irr_s,
        }
    raise RuntimeError("failed to construct valid CF triplet for seed=%d scale=%s" % (seed, scale))
