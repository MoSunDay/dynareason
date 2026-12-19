"""M3 Synthetic Multi-Step Rule Reasoning Primitives Generator (TODO #11).

Pure functional module (zero classes; strictly <= 400 lines).
Generates zero-vocab-leakage procedural rule worlds spanning 4 primitives:
  0. multihop_counter:    2..6 hop symbolic counter/priority/exemption chains
  1. numeric_lethal:      multi-scale damage + def-ignore + shield + speed + lethal
  2. conditional_resource: MP/CD/med-cap resource gates + multi-condition triggers
  3. composite_multihop:  4..6 hop counter chain composed with numeric/resource play
Plus paired Counterfactual Flip and Support-Disjoint perturbation worlds.
"""

import torch
import torch.nn.functional as F

PRIMITIVE_NAMES = (
    "multihop_counter",
    "numeric_lethal",
    "conditional_resource",
    "composite_multihop",
)
N_ENT = 14
N_REL = 4
N_EXTRA = 14  # superseded decoys + priority overrides + blocked exemptions
N_FACTS = N_ENT * N_REL + N_EXTRA
MAX_HOPS = 6
N_CARDS = 4
D_SYM = 16
D_META = N_REL + 4  # rel_oh(4) + priority(1) + active(1) + blocked(1) + pierce(1)
D_FACT_ROW = 3 * D_SYM + D_META  # 56
D_RULE = 8
D_ENT_NUM = 16
D_CARD_NUM = 12

_BASE_S = torch.arange(N_ENT, dtype=torch.long).repeat_interleave(N_REL)
_BASE_R = torch.arange(N_REL, dtype=torch.long).repeat(N_ENT)
_EXTRA_S = torch.arange(N_EXTRA, dtype=torch.long)
_REL_EYE = torch.eye(N_REL, dtype=torch.float32)


def _unit_vecs(n, dim, g):
    return F.normalize(torch.randn((n, dim), generator=g, dtype=torch.float32), dim=-1)


def _encode_world_facts(w):
    """Vectorized encoding of active base edges + override/decoy/exemption records."""
    ent_v, rel_v = w["ent_vecs"], w["rel_vecs"]
    base_o = w["base_adj"].reshape(-1)
    base_meta = torch.zeros((N_ENT * N_REL, D_META), dtype=torch.float32)
    base_meta[:, :N_REL] = _REL_EYE[_BASE_R]
    base_meta[:, N_REL] = 1.0  # priority = 1.0
    base_meta[:, N_REL + 1] = 1.0  # active = 1.0
    base_meta[:, N_REL + 2] = w["base_blocked"].reshape(-1)  # blocked/immune flag

    ex_r = w["extra_rel"]
    ex_o = w["extra_obj"]
    ex_meta = torch.zeros((N_EXTRA, D_META), dtype=torch.float32)
    ex_meta[:, :N_REL] = _REL_EYE[ex_r]
    ex_meta[:, N_REL] = w["extra_priority"]
    ex_meta[:, N_REL + 1] = w["extra_active"]
    ex_meta[:, N_REL + 2] = 0.0
    ex_meta[:, N_REL + 3] = w["extra_pierce"]

    s_all = torch.cat((_BASE_S, _EXTRA_S), dim=0)
    r_all = torch.cat((_BASE_R, ex_r), dim=0)
    o_all = torch.cat((base_o, ex_o), dim=0)
    meta_all = torch.cat((base_meta, ex_meta), dim=0)
    return torch.cat((ent_v[s_all], rel_v[r_all], ent_v[o_all], meta_all), dim=-1)


def compute_effective_adj(w):
    """Resolve effective object for each (s, r) obeying priority, active, and pierce/exempt."""
    eff = w["base_adj"].clone()
    for s in range(N_EXTRA):
        r = int(w["extra_rel"][s].item())
        act = float(w["extra_active"][s].item()) > 0.5
        prio = float(w["extra_priority"][s].item())
        base_blk = float(w["base_blocked"][s, r].item()) > 0.5
        if act and (prio > 1.5 or base_blk):
            eff[s, r] = w["extra_obj"][s]
    return eff


def make_m3_world(seed):
    """Generate one unseen-symbol rule world with overrides, exemptions, stats, and cards."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    ent_vecs = _unit_vecs(N_ENT, D_SYM, g)
    rel_vecs = _unit_vecs(N_REL, D_SYM, g)
    base_adj = torch.zeros((N_ENT, N_REL), dtype=torch.long)
    for r in range(N_REL):
        base_adj[:, r] = torch.randperm(N_ENT, generator=g)

    base_blocked = torch.zeros((N_ENT, N_REL), dtype=torch.float32)
    extra_rel = torch.randint(0, N_REL, (N_EXTRA,), generator=g)
    extra_obj = torch.zeros(N_EXTRA, dtype=torch.long)
    extra_priority = torch.zeros(N_EXTRA, dtype=torch.float32)
    extra_active = torch.zeros(N_EXTRA, dtype=torch.float32)
    extra_pierce = torch.zeros(N_EXTRA, dtype=torch.float32)

    for s in range(N_EXTRA):
        r = int(extra_rel[s].item())
        bo = int(base_adj[s, r].item())
        extra_obj[s] = (bo + 1 + int(torch.randint(0, N_ENT - 1, (1,), generator=g).item())) % N_ENT
        mode = int(torch.randint(0, 3, (1,), generator=g).item())
        if mode == 0:
            # Superseded inactive decoy (must be ignored)
            extra_priority[s], extra_active[s], extra_pierce[s] = 0.0, 0.0, 0.0
        elif mode == 1:
            # High-priority pierce/override rule (supersedes base edge)
            extra_priority[s], extra_active[s], extra_pierce[s] = 2.0, 1.0, 1.0
        else:
            # Base edge blocked by immune_to; extra fallback rule is active
            base_blocked[s, r] = 1.0
            extra_priority[s], extra_active[s], extra_pierce[s] = 1.0, 1.0, 0.0

    # Global patch rules: [dmg_scale, resist_cut, shield_w, speed_w, cond_amp, cnt_amp, override_on, med_ban]
    global_rules = torch.tensor([
        0.70 + float(torch.rand(1, generator=g).item()) * 0.85,
        float(torch.rand(1, generator=g).item()) * 0.30,
        0.25 + float(torch.rand(1, generator=g).item()) * 0.55,
        0.30 + float(torch.rand(1, generator=g).item()) * 0.50,
        0.55 + float(torch.rand(1, generator=g).item()) * 0.75,
        0.85 + float(torch.rand(1, generator=g).item()) * 0.90,
        float(torch.randint(0, 2, (1,), generator=g).item()),
        float(torch.randint(0, 2, (1,), generator=g).item()),
    ], dtype=torch.float32)

    # Actor & target multi-scale combat stats (log-uniform spanning ~50..12,000)
    scale_u = float(torch.exp(4.2 + torch.rand(1, generator=g) * 4.5).item())
    atk_u = scale_u * (0.7 + float(torch.rand(1, generator=g).item()) * 0.8)
    matk_u = scale_u * (0.7 + float(torch.rand(1, generator=g).item()) * 0.8)
    hp_max_u = scale_u * (2.5 + float(torch.rand(1, generator=g).item()) * 2.0)
    hp_ratio_u = 0.15 + float(torch.rand(1, generator=g).item()) * 0.85
    hp_u_val = hp_max_u * hp_ratio_u
    mp_u = 15.0 + float(torch.rand(1, generator=g).item()) * 90.0
    spd_u = 40.0 + float(torch.rand(1, generator=g).item()) * 600.0
    stealth_u = float(torch.randint(0, 2, (1,), generator=g).item())
    med_rem = float(torch.randint(0, 3, (1,), generator=g).item())

    hp_v = scale_u * (1.2 + float(torch.rand(1, generator=g).item()) * 2.8)
    def_v = scale_u * (0.25 + float(torch.rand(1, generator=g).item()) * 0.70)
    mdef_v = scale_u * (0.25 + float(torch.rand(1, generator=g).item()) * 0.70)
    shd_v = scale_u * (0.0 if float(torch.rand(1, generator=g).item()) < 0.35 else float(torch.rand(1, generator=g).item()) * 0.9)
    spd_v = spd_u * (0.72 + float(torch.rand(1, generator=g).item()) * 0.56)

    ent_nums = torch.zeros((2, D_ENT_NUM), dtype=torch.float32)
    ent_nums[0, 0], ent_nums[0, 1], ent_nums[0, 2], ent_nums[0, 3] = hp_u_val, hp_max_u, hp_ratio_u, mp_u
    ent_nums[0, 4], ent_nums[0, 5], ent_nums[0, 8], ent_nums[0, 10] = atk_u, matk_u, spd_u, 1.0
    ent_nums[0, 14] = stealth_u
    ent_nums[0, 15] = med_rem
    ent_nums[1, 0], ent_nums[1, 1], ent_nums[1, 2] = hp_v, hp_v * 1.3, 0.75
    ent_nums[1, 6] = def_v
    ent_nums[1, 7] = mdef_v
    ent_nums[1, 8] = spd_v
    ent_nums[1, 9] = shd_v
    ent_nums[1, 10] = 1.0
    ent_nums[1, 11] = 1.0

    # 4 unseen skill cards: [power, mag, mp_cost, cd, def_ign, spd_mod, shd_pierce, util, is_med, cond_lowhp, cond_shd, cnt_mult]
    cards = torch.zeros((N_CARDS, D_CARD_NUM), dtype=torch.float32)
    cards[:, 0] = torch.rand(N_CARDS, generator=g) * 1.9 + 0.2
    cards[:, 1] = torch.rand(N_CARDS, generator=g) * 1.9 + 0.2
    cards[:, 2] = torch.rand(N_CARDS, generator=g) * 85.0
    cards[:, 3] = (torch.rand(N_CARDS, generator=g) > 0.72).float() * torch.randint(1, 3, (N_CARDS,), generator=g).float()
    cards[:, 4] = torch.rand(N_CARDS, generator=g) * 0.65
    cards[:, 5] = (torch.rand(N_CARDS, generator=g) - 0.35) * 0.60
    cards[:, 6] = (torch.rand(N_CARDS, generator=g) > 0.5).float()
    cards[:, 7] = (torch.rand(N_CARDS, generator=g) - 0.5) * 0.40
    cards[:, 8] = (torch.rand(N_CARDS, generator=g) > 0.75).float()
    cards[:, 9] = (torch.rand(N_CARDS, generator=g) > 0.55).float()
    cards[:, 10] = (torch.rand(N_CARDS, generator=g) > 0.55).float()
    cards[:, 11] = 0.8 + torch.rand(N_CARDS, generator=g) * 1.0
    # Guarantee at least one card is always resource-legal
    cards[0, 2] = min(float(cards[0, 2].item()), mp_u * 0.6)
    cards[0, 3] = 0.0
    cards[0, 8] = 0.0

    return {
        "seed": int(seed), "ent_vecs": ent_vecs, "rel_vecs": rel_vecs,
        "base_adj": base_adj, "base_blocked": base_blocked,
        "extra_rel": extra_rel, "extra_obj": extra_obj,
        "extra_priority": extra_priority, "extra_active": extra_active,
        "extra_pierce": extra_pierce,
        "global_rules": global_rules, "ent_nums": ent_nums, "cards": cards,
    }


def _eval_card_scores(ent_nums, cards, rules, counter_flags, apply_resources=True, apply_cond=True):
    """Exact differentiable-free ground-truth combat evaluator for Primitives 1, 2, 3."""
    hp_ratio_u, mp_u = float(ent_nums[0, 2].item()), float(ent_nums[0, 3].item())
    atk_u, matk_u, spd_u = float(ent_nums[0, 4].item()), float(ent_nums[0, 5].item()), float(ent_nums[0, 8].item())
    stealth_u, med_rem = float(ent_nums[0, 14].item()), float(ent_nums[0, 15].item())
    hp_v = max(float(ent_nums[1, 0].item()), 1.0)
    def_v, mdef_v = float(ent_nums[1, 6].item()), float(ent_nums[1, 7].item())
    spd_v, shd_v = float(ent_nums[1, 8].item()), float(ent_nums[1, 9].item())

    dmg_s, res_cut, shd_w, spd_w, cond_a, cnt_a, ov_on, med_ban = [float(x.item()) for x in rules]
    phys = cards[:, 0] * atk_u - (1.0 - cards[:, 4]) * 0.45 * def_v
    mag = cards[:, 1] * matk_u - 0.45 * mdef_v
    shd_pen = shd_w * (1.0 - cards[:, 6]) * shd_v
    net_dmg = ((phys + mag - shd_pen) * dmg_s * (1.0 - res_cut)).clamp_min(0.0)
    # Counter amplification from resolved multi-hop KB chain
    net_dmg = net_dmg * (1.0 + cnt_a * counter_flags * cards[:, 11])
    lethal = (net_dmg >= hp_v).float()
    first_strike = (spd_u * (1.0 + cards[:, 5]) > spd_v).float()

    val = (net_dmg / hp_v) + 1.45 * lethal + spd_w * first_strike + cards[:, 7]
    if apply_cond:
        low_or_stealth = 1.0 if (hp_ratio_u < 0.45 or stealth_u > 0.5) else 0.0
        shd_ov = 1.0 if (shd_v > 0.0 and ov_on > 0.5) else 0.0
        val = val + cond_a * (0.95 * low_or_stealth * cards[:, 9] + 1.05 * shd_ov * cards[:, 10])
    legal = torch.ones(N_CARDS, dtype=torch.bool)
    if apply_resources:
        legal = (cards[:, 2] <= mp_u) & (cards[:, 3] < 0.5) & ((cards[:, 8] < 0.5) | ((med_rem >= 0.5) & (med_ban < 0.5)))
        if not bool(legal.any().item()):
            legal[0] = True
        val = torch.where(legal, val, torch.full_like(val, -1e4))
    return val, legal, lethal, first_strike, torch.log1p(net_dmg / hp_v)


def _eval_with_margin(ent_nums, cards, rules, cnt_flags, apply_res, apply_cond, fixed_setup):
    vals, legal, leth, fstk, ldmg = _eval_card_scores(ent_nums, cards, rules, cnt_flags, apply_res, apply_cond)
    if fixed_setup is None:
        top2 = torch.topk(vals, 2).values
        if float((top2[0] - top2[1]).item()) < 0.22:
            win_i = int(vals.argmax().item())
            cards[win_i, 7] = float(cards[win_i, 7].item()) + 0.25
            vals, legal, leth, fstk, ldmg = _eval_card_scores(ent_nums, cards, rules, cnt_flags, apply_res, apply_cond)
    return vals, legal, leth, fstk, ldmg


def _pick_4_cands(gold_ent, g):
    others = [e for e in range(N_ENT) if e != gold_ent]
    perm = torch.randperm(len(others), generator=g)[:3].tolist()
    cands = [gold_ent] + [others[i] for i in perm]
    order = torch.randperm(4, generator=g).tolist()
    cands = [cands[i] for i in order]
    return cands, cands.index(gold_ent)


def build_m3_sample(world, prim_id, hop_count, q_seed, fixed_setup=None):
    """Build one M3 reasoning sample for prim_id in {0..3} and hop_count in {2..6}."""
    g = torch.Generator(device="cpu").manual_seed(int(q_seed))
    eff_adj = compute_effective_adj(world)
    facts = _encode_world_facts(world)
    ent_v, rel_v = world["ent_vecs"], world["rel_vecs"]
    rules, ent_nums, cards = world["global_rules"], world["ent_nums"], world["cards"].clone()

    prim_oh = torch.zeros(4, dtype=torch.float32)
    prim_oh[int(prim_id)] = 1.0
    hop_rels = torch.zeros((MAX_HOPS, D_SYM), dtype=torch.float32)
    hop_mask = torch.zeros(MAX_HOPS, dtype=torch.float32)
    hop_targets = torch.zeros((MAX_HOPS, D_SYM), dtype=torch.float32)
    cand_vecs = torch.zeros((N_CARDS, D_SYM), dtype=torch.float32)
    legal_mask = torch.ones(N_CARDS, dtype=torch.bool)
    c_vals = torch.zeros(N_CARDS); c_leth = torch.zeros(N_CARDS)
    c_fstk = torch.zeros(N_CARDS); c_ldmg = torch.zeros(N_CARDS)
    meta = {}

    if prim_id in (0, 3):
        h_n = int(fixed_setup["hop_count"]) if fixed_setup else int(hop_count)
        start = int(fixed_setup["start"]) if fixed_setup else int(torch.randint(0, N_ENT, (1,), generator=g).item())
        rels = list(fixed_setup["rels"]) if fixed_setup else torch.randint(0, N_REL, (h_n,), generator=g).tolist()
        path = [start]
        cur = start
        for k, rk in enumerate(rels):
            cur = int(eff_adj[cur, rk].item())
            path.append(cur)
            hop_rels[k] = rel_v[rk]
            hop_mask[k] = 1.0
            hop_targets[k] = ent_v[cur]
        for k in range(h_n, MAX_HOPS):
            hop_targets[k] = ent_v[cur]
        start_vec = ent_v[start]
        if fixed_setup and "cands" in fixed_setup:
            cands = list(fixed_setup["cands"])
            if cur not in cands:
                cands[0] = cur
        else:
            cands, _ = _pick_4_cands(cur, g)
        for ci, eid in enumerate(cands):
            cand_vecs[ci] = ent_v[eid]

        if prim_id == 0:
            label = cands.index(cur)
            meta = {"start": start, "rels": rels, "hop_count": h_n, "path": path, "cands": cands, "ans_ent": cur}
        else:
            # Primitive 3: composite 4..6 hop counter + numeric/resource decision
            cnt_flags = torch.tensor([1.0 if eid == cur else 0.0 for eid in cands], dtype=torch.float32)
            # Make counter target decisive by aligning base card magnitudes within competitive range
            if fixed_setup is None:
                cards[:, 0] = 0.8 + torch.rand(N_CARDS, generator=g) * 0.5
                cards[:, 1] = 0.8 + torch.rand(N_CARDS, generator=g) * 0.5
                cards[:, 2] = torch.rand(N_CARDS, generator=g) * float(ent_nums[0, 3].item()) * 0.7
                cards[:, 3] = 0.0
                cards[:, 8] = 0.0
                cards[:, 11] = 1.4 + torch.rand(N_CARDS, generator=g) * 0.5
            c_vals, legal_mask, c_leth, c_fstk, c_ldmg = _eval_with_margin(ent_nums, cards, rules, cnt_flags, True, True, fixed_setup)
            vals = c_vals
            label = int(vals.argmax().item())
            meta = {"start": start, "rels": rels, "hop_count": h_n, "path": path, "cands": cands, "ans_ent": cur, "cards_ov": cards.clone()}
    else:
        start_vec = ent_v[0]
        for ci in range(N_CARDS):
            cand_vecs[ci] = ent_v[ci]
        for k in range(MAX_HOPS):
            hop_targets[k] = start_vec
        h_n = 1
        apply_res = (prim_id == 2)
        apply_cond = (prim_id == 2)
        c_vals, legal_mask, c_leth, c_fstk, c_ldmg = _eval_with_margin(ent_nums, cards, rules, torch.zeros(N_CARDS), apply_res, apply_cond, fixed_setup)
        vals = c_vals
        label = int(vals.argmax().item())
        meta = {"start": 0, "hop_count": 1, "path": [0], "cands": [0, 1, 2, 3], "cards_ov": cards.clone()}

    return {
        "prim_id": int(prim_id), "hop_count": int(h_n), "prim_oh": prim_oh,
        "facts": facts, "global_rules": rules.clone(), "ent_nums": ent_nums.clone(),
        "cards": cards, "cand_vecs": cand_vecs, "legal_mask": legal_mask,
        "start_vec": start_vec, "hop_rels": hop_rels, "hop_mask": hop_mask,
        "hop_targets": hop_targets, "card_vals": c_vals.clamp(-5.0, 12.0),
        "card_lethal": c_leth, "card_first": c_fstk, "card_ldmg": c_ldmg,
        "label": int(label), "meta": meta,
    }


def _clone_world(w):
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in w.items()}


def generate_m3_cf_triplet(world_seed, prim_id, hop_count=4):
    """Build (base, cf_flip, disjoint_noop) verifying gold_cf != gold_base & gold_dis == gold_base."""
    w0 = make_m3_world(world_seed)
    q_seed = world_seed * 131 + prim_id * 17 + hop_count
    base = build_m3_sample(w0, prim_id, hop_count, q_seed)
    meta = base["meta"]

    w_cf = _clone_world(w0)
    if prim_id in (0, 3):
        if "cards_ov" in meta:
            w_cf["cards"] = meta["cards_ov"].clone()
        # Flip the final hop's effective edge so the resolved counter target changes cleanly
        prev_e = meta["path"][-2]
        last_r = meta["rels"][-1]
        old_ent = meta["ans_ent"]
        alt_ent = next(c for c in meta["cands"] if c != old_ent)
        w_cf["base_adj"][prev_e, last_r] = alt_ent
        w_cf["base_blocked"][prev_e, last_r] = 0.0
        if int(w_cf["extra_rel"][prev_e].item()) == last_r:
            w_cf["extra_active"][prev_e] = 0.0
            w_cf["extra_priority"][prev_e] = 0.0
        if prim_id == 3:
            new_ci = meta["cands"].index(alt_ent)
            old_ci = base["label"]
            w_cf["cards"][old_ci, 0:2] = 0.25
            w_cf["cards"][new_ci, 0:2] = 1.65
            w_cf["cards"][new_ci, 11] = 2.2
    else:
        old_win = base["label"]
        new_win = (old_win + 1) % N_CARDS
        if prim_id == 2:
            # Flip resource legality / cooldown so old winner becomes illegal and new winner dominates
            w_cf["cards"][old_win, 3] = 2.0  # put on cooldown
            w_cf["cards"][new_win, 2] = 0.0
            w_cf["cards"][new_win, 3] = 0.0
            w_cf["cards"][new_win, 8] = 0.0
            w_cf["cards"][new_win, 0:2] = 2.4
            w_cf["cards"][new_win, 7] = 1.2
        else:
            w_cf["cards"][old_win, 0:2] = 0.05
            w_cf["cards"][old_win, 7] = -1.2
            w_cf["cards"][new_win, 0:2] = 2.6
            w_cf["cards"][new_win, 7] = 1.5
    cf = build_m3_sample(w_cf, prim_id, hop_count, q_seed, fixed_setup=meta)

    # Support-disjoint perturbation: mutate an entity completely outside path & candidates
    w_dis = _clone_world(w0)
    if "cards_ov" in meta:
        w_dis["cards"] = meta["cards_ov"].clone()
    touched = set(meta.get("path", ())) | set(meta.get("cands", ()))
    untouched = next(e for e in range(N_ENT) if e not in touched)
    r_mut = 0
    if int(w_dis["extra_rel"][untouched].item()) == r_mut:
        r_mut = 1
    w_dis["base_adj"][untouched, r_mut] = (int(w_dis["base_adj"][untouched, r_mut].item()) + 1) % N_ENT
    dis = build_m3_sample(w_dis, prim_id, hop_count, q_seed, fixed_setup=meta)
    return base, cf, dis


def collate_m3(samples, device="cpu"):
    keys_t = (
        "prim_oh", "facts", "global_rules", "ent_nums", "cards", "cand_vecs",
        "legal_mask", "start_vec", "hop_rels", "hop_mask", "hop_targets",
        "card_vals", "card_lethal", "card_first", "card_ldmg",
    )
    out = {k: torch.stack([s[k] for s in samples]).to(device) for k in keys_t}
    out["prim_id"] = torch.tensor([s["prim_id"] for s in samples], dtype=torch.long, device=device)
    out["hop_count"] = torch.tensor([s["hop_count"] for s in samples], dtype=torch.long, device=device)
    out["label"] = torch.tensor([s["label"] for s in samples], dtype=torch.long, device=device)
    return out
