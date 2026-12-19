"""Controlled procedural rule-reasoning worlds for 4-variant compiler ablation.

Pure functional module (zero classes; strictly <= 400 lines).
Generates unseen-symbol worlds spanning 4 distinct task families:
  0. multi_hop_counter: 2-hop counter-chain resolution over local KB edges (+ inactive decoys)
  1. conditional_override: global-rule override x local condition x edge lookup
  2. numeric_threshold: bilinear skill-card damage + lethal HP threshold under global rules
  3. composite_stacking: 1-hop counter check + bilinear skill damage + lethal threshold
Plus paired Counterfactual Flip and Support-Disjoint perturbation worlds.
"""

import torch
import torch.nn.functional as F

TASK_NAMES = (
    "multi_hop_counter",
    "conditional_override",
    "numeric_threshold",
    "composite_stacking",
)
N_ENT = 12
N_REL = 4
N_DECOY = 12
N_FACTS = N_ENT * N_REL + N_DECOY
N_CARDS = 4
D_SYM = 16
D_STATE = 8
D_CARD = 8
D_RULE = 6
D_META = N_REL + 1  # rel one-hot (4) + active_flag (1)
D_FACT_ROW = 3 * D_SYM + D_META


def _unit_vectors(count, dim, gen):
    raw = torch.randn((count, dim), generator=gen, dtype=torch.float32)
    return F.normalize(raw, dim=-1)


def _card_outcome(h_u, h_v, card_feats, global_rules, counter_flag):
    """Exact bilinear combat effectiveness + lethal HP threshold under world global rules."""
    dmg_scale = global_rules[0]
    burn_bonus = global_rules[2]
    resist_cut = global_rules[3]
    shd_w = global_rules[4]
    cnt_amp = global_rules[5]

    phys = card_feats[:, 0] * h_u[0] - (1.0 - card_feats[:, 2]) * 0.45 * h_v[1]
    mag = card_feats[:, 1] * h_u[1] - (1.0 - card_feats[:, 3]) * 0.45 * h_v[2]
    burn_term = burn_bonus * h_u[4] * (card_feats[:, 0] + card_feats[:, 1])
    shd_pen = shd_w * (1.0 - card_feats[:, 6]) * h_v[3]
    cnt_term = cnt_amp * counter_flag * card_feats[:, 4] * (0.65 + h_v[4] + h_v[5])
    net_dmg = (phys + mag + burn_term + cnt_term - shd_pen) * dmg_scale * (1.0 - resist_cut)
    lethal_bonus = (net_dmg >= h_v[0]).float() * 1.15
    return net_dmg + lethal_bonus + card_feats[:, 5]


_ACTIVE_S = torch.arange(N_ENT, dtype=torch.long).repeat_interleave(N_REL)
_ACTIVE_R = torch.arange(N_REL, dtype=torch.long).repeat(N_ENT)
_DECOY_S = torch.arange(N_DECOY, dtype=torch.long)
_REL_EYE = torch.eye(N_REL, dtype=torch.float32)


def _encode_facts(ent_vecs, rel_vecs, adj, decoy_rel, decoy_obj):
    """Vectorized encoding of active KB edges (active=1) + superseded decoy edges (active=0)."""
    s_all = torch.cat((_ACTIVE_S, _DECOY_S), dim=0)
    r_all = torch.cat((_ACTIVE_R, decoy_rel), dim=0)
    o_all = torch.cat((adj.reshape(-1), decoy_obj), dim=0)
    act = torch.cat((torch.ones(N_ENT * N_REL, 1), torch.zeros(N_DECOY, 1)), dim=0)
    return torch.cat((ent_vecs[s_all], rel_vecs[r_all], ent_vecs[o_all], _REL_EYE[r_all], act), dim=-1)


def _make_world_core(seed):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    ent_vecs = _unit_vectors(N_ENT, D_SYM, g)
    rel_vecs = _unit_vectors(N_REL, D_SYM, g)
    adj = torch.zeros((N_ENT, N_REL), dtype=torch.long)
    for r in range(N_REL):
        adj[:, r] = torch.randperm(N_ENT, generator=g)
    decoy_rel = torch.randint(0, N_REL, (N_DECOY,), generator=g)
    decoy_obj = torch.zeros(N_DECOY, dtype=torch.long)
    for s in range(N_DECOY):
        live_o = int(adj[s, int(decoy_rel[s].item())].item())
        decoy_obj[s] = (live_o + 1 + int(torch.randint(0, N_ENT - 1, (1,), generator=g).item())) % N_ENT

    dmg_scale = 0.65 + float(torch.rand(1, generator=g).item()) * 0.90
    override_active = float(torch.randint(0, 2, (1,), generator=g).item())
    burn_bonus = 0.0 if float(torch.rand(1, generator=g).item()) < 0.5 else 0.35
    resist_cut = float(torch.rand(1, generator=g).item()) * 0.35
    shd_w = 0.2 + float(torch.rand(1, generator=g).item()) * 0.5
    cnt_amp = 0.6 + float(torch.rand(1, generator=g).item()) * 0.9
    global_rules = torch.tensor(
        [dmg_scale, override_active, burn_bonus, resist_cut, shd_w, cnt_amp],
        dtype=torch.float32,
    )

    cards = torch.zeros((N_CARDS, D_CARD), dtype=torch.float32)
    cards[:, 0] = torch.rand(N_CARDS, generator=g) * 1.8
    cards[:, 1] = torch.rand(N_CARDS, generator=g) * 1.8
    cards[:, 2] = torch.rand(N_CARDS, generator=g) * 0.6
    cards[:, 3] = torch.rand(N_CARDS, generator=g) * 0.6
    cards[:, 4] = torch.rand(N_CARDS, generator=g) * 1.4
    cards[:, 5] = (torch.rand(N_CARDS, generator=g) - 0.5) * 0.4
    cards[:, 6] = (torch.rand(N_CARDS, generator=g) > 0.5).float()
    cards[:, 7] = (torch.rand(N_CARDS, generator=g) > 0.5).float()

    h_u = torch.rand(D_STATE, generator=g) * 1.4 + 0.2
    h_u[3] = float(torch.rand(1, generator=g).item())
    h_u[4] = float(torch.randint(0, 2, (1,), generator=g).item())
    h_v = torch.rand(D_STATE, generator=g) * 1.4 + 0.2
    h_v[0] = 0.8 + float(torch.rand(1, generator=g).item()) * 2.0  # lethal HP threshold
    h_v[4] = float(torch.randint(0, 2, (1,), generator=g).item())
    h_v[5] = float(torch.randint(0, 2, (1,), generator=g).item())

    return {
        "seed": int(seed), "ent_vecs": ent_vecs, "rel_vecs": rel_vecs, "adj": adj,
        "decoy_rel": decoy_rel, "decoy_obj": decoy_obj,
        "global_rules": global_rules, "cards": cards, "h_u": h_u, "h_v": h_v,
    }


def _sample_4_candidates(gold_idx, g):
    others = [i for i in range(N_ENT) if i != gold_idx]
    perm = torch.randperm(len(others), generator=g)[:3].tolist()
    cands = [gold_idx] + [others[i] for i in perm]
    order = torch.randperm(4, generator=g).tolist()
    cands = [cands[i] for i in order]
    return cands, cands.index(gold_idx)


def build_task_sample(world, task_id, q_seed, fixed_setup=None):
    """Build one 4-way decision sample for task_id in {0, 1, 2, 3}."""
    g = torch.Generator(device="cpu").manual_seed(int(q_seed))
    ent_vecs, rel_vecs, adj = world["ent_vecs"], world["rel_vecs"], world["adj"]
    rules, cards = world["global_rules"], world["cards"]
    h_u, h_v = world["h_u"], world["h_v"]
    facts = _encode_facts(ent_vecs, rel_vecs, adj, world["decoy_rel"], world["decoy_obj"])

    task_oh = torch.zeros(4, dtype=torch.float32)
    task_oh[task_id] = 1.0
    cand_vecs = torch.zeros((4, D_SYM), dtype=torch.float32)
    cand_cards = cards.clone()
    meta = {}

    if task_id == 0:
        start = int(fixed_setup["start"]) if fixed_setup else int(torch.randint(0, N_ENT, (1,), generator=g).item())
        r1 = int(fixed_setup["r1"]) if fixed_setup else int(torch.randint(0, N_REL, (1,), generator=g).item())
        r2 = int(fixed_setup["r2"]) if fixed_setup else int(torch.randint(0, N_REL, (1,), generator=g).item())
        mid = int(adj[start, r1].item())
        ans = int(adj[mid, r2].item())
        if fixed_setup and "cands" in fixed_setup:
            cands = list(fixed_setup["cands"])
            if ans not in cands:
                cands[0] = ans
            label = cands.index(ans)
        else:
            cands, label = _sample_4_candidates(ans, g)
        for ci, eid in enumerate(cands):
            cand_vecs[ci] = ent_vecs[eid]
        q_sym = torch.cat((ent_vecs[start], rel_vecs[r1], rel_vecs[r2]), dim=0)
        meta = {"start": start, "r1": r1, "r2": r2, "mid": mid, "ans": ans, "cands": cands}
    elif task_id == 1:
        start = int(fixed_setup["start"]) if fixed_setup else int(torch.randint(0, N_ENT, (1,), generator=g).item())
        r_base = int(fixed_setup["r_base"]) if fixed_setup else int(torch.randint(0, 2, (1,), generator=g).item())
        r_ov = int(fixed_setup["r_ov"]) if fixed_setup else int(torch.randint(2, 4, (1,), generator=g).item())
        use_ov = (rules[1].item() > 0.5) and (h_u[3].item() < 0.5)
        ans = int(adj[start, r_ov if use_ov else r_base].item())
        if fixed_setup and "cands" in fixed_setup:
            cands = list(fixed_setup["cands"])
            if ans not in cands:
                cands[0] = ans
            label = cands.index(ans)
        else:
            cands, label = _sample_4_candidates(ans, g)
        for ci, eid in enumerate(cands):
            cand_vecs[ci] = ent_vecs[eid]
        q_sym = torch.cat((ent_vecs[start], rel_vecs[r_base], rel_vecs[r_ov]), dim=0)
        meta = {"start": start, "r_base": r_base, "r_ov": r_ov, "ans": ans, "cands": cands}
    elif task_id == 2:
        scores = _card_outcome(h_u, h_v, cards, rules, torch.zeros(N_CARDS))
        label = int(scores.argmax().item())
        q_sym = torch.cat((ent_vecs[0], rel_vecs[0], rel_vecs[1]), dim=0)
        for ci in range(4):
            cand_vecs[ci] = ent_vecs[ci]
        meta = {"start": 0, "scores": scores.tolist(), "ans": label}
    else:
        start = int(fixed_setup["start"]) if fixed_setup else int(torch.randint(0, N_ENT, (1,), generator=g).item())
        r_cnt = int(fixed_setup["r_cnt"]) if fixed_setup else int(torch.randint(0, N_REL, (1,), generator=g).item())
        countered_ent = int(adj[start, r_cnt].item())
        if fixed_setup and "cands" in fixed_setup:
            cands = list(fixed_setup["cands"])
        else:
            cands, _ = _sample_4_candidates(countered_ent, g)
        cnt_flags = torch.tensor([1.0 if eid == countered_ent else 0.0 for eid in cands], dtype=torch.float32)
        scores = _card_outcome(h_u, h_v, cards, rules, cnt_flags)
        label = int(scores.argmax().item())
        for ci, eid in enumerate(cands):
            cand_vecs[ci] = ent_vecs[eid]
        q_sym = torch.cat((ent_vecs[start], rel_vecs[r_cnt], rel_vecs[(r_cnt + 1) % N_REL]), dim=0)
        meta = {"start": start, "r_cnt": r_cnt, "cands": cands, "ans": label}

    return {
        "task_id": int(task_id), "task_oh": task_oh, "facts": facts,
        "global_rules": rules.clone(), "cards": cand_cards, "cand_vecs": cand_vecs,
        "q_sym": q_sym, "h_u": h_u.clone(), "h_v": h_v.clone(),
        "label": int(label), "meta": meta,
    }


def collate_samples(samples, device="cpu"):
    return {
        "task_id": torch.tensor([s["task_id"] for s in samples], dtype=torch.long, device=device),
        "task_oh": torch.stack([s["task_oh"] for s in samples]).to(device),
        "facts": torch.stack([s["facts"] for s in samples]).to(device),
        "global_rules": torch.stack([s["global_rules"] for s in samples]).to(device),
        "cards": torch.stack([s["cards"] for s in samples]).to(device),
        "cand_vecs": torch.stack([s["cand_vecs"] for s in samples]).to(device),
        "q_sym": torch.stack([s["q_sym"] for s in samples]).to(device),
        "h_u": torch.stack([s["h_u"] for s in samples]).to(device),
        "h_v": torch.stack([s["h_v"] for s in samples]).to(device),
        "label": torch.tensor([s["label"] for s in samples], dtype=torch.long, device=device),
    }


def make_batch(world_seeds, task_ids, device="cpu"):
    samples = []
    for i, (ws, tid) in enumerate(zip(world_seeds, task_ids)):
        w = _make_world_core(ws)
        samples.append(build_task_sample(w, int(tid), ws * 131 + i + 7))
    return collate_samples(samples, device)


def make_paired_cf_and_disjoint(world_seed, task_id):
    """Create (base_sample, cf_edited_sample, disjoint_edited_sample) for a world."""
    w0 = _make_world_core(world_seed)
    if task_id == 1:
        w0["h_u"][3] = 0.25
    q_seed = world_seed * 131 + task_id + 7
    base = build_task_sample(w0, task_id, q_seed)
    meta = base["meta"]

    w_cf = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in w0.items()}
    if task_id == 0:
        old_ans = meta["ans"]
        alt_ans = next(c for c in meta["cands"] if c != old_ans)
        w_cf["adj"][meta["mid"], meta["r2"]] = alt_ans
    elif task_id == 1:
        w_cf["global_rules"][1] = 1.0 - w_cf["global_rules"][1]
        rb, ro = meta["r_base"], meta["r_ov"]
        if w_cf["adj"][meta["start"], rb] == w_cf["adj"][meta["start"], ro]:
            alt = next(c for c in meta["cands"] if c != int(w_cf["adj"][meta["start"], rb].item()))
            w_cf["adj"][meta["start"], ro] = alt
    elif task_id == 2:
        old_win = base["label"]
        new_win = (old_win + 1) % 4
        w_cf["cards"][old_win, 0:2] = 0.05
        w_cf["cards"][old_win, 5] = -1.5
        w_cf["cards"][new_win, 0:2] = 2.5
        w_cf["cards"][new_win, 5] = 1.5
    else:
        old_win = base["label"]
        new_win = (old_win + 1) % 4
        w_cf["adj"][meta["start"], meta["r_cnt"]] = meta["cands"][new_win]
        w_cf["cards"][old_win, 0:2] = 0.05
        w_cf["cards"][old_win, 5] = -1.2
        w_cf["cards"][new_win, 0:2] = 2.2
        w_cf["cards"][new_win, 4] = 2.0
        w_cf["cards"][new_win, 5] = 1.2
    cf_sample = build_task_sample(w_cf, task_id, q_seed, fixed_setup=meta)

    w_dis = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in w0.items()}
    touched = {int(meta["start"])} if "start" in meta else set()
    if "mid" in meta:
        touched.add(int(meta["mid"]))
    if "cands" in meta:
        for c in meta["cands"]:
            touched.add(int(c))
    untouched = next(e for e in range(N_ENT) if e not in touched)
    w_dis["adj"][untouched, 0] = (int(w_dis["adj"][untouched, 0].item()) + 1) % N_ENT
    dis_sample = build_task_sample(w_dis, task_id, q_seed, fixed_setup=meta)
    return base, cf_sample, dis_sample
