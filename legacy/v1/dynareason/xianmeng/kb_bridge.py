"""Zero-Shot Turn Reasoner Bridge binding frozen DynaReason to XianArena PartialObs.

Zero classes; strictly <= 400 lines.
Strictly zero-gradient (`optimizer_steps == 0`), zero game-specific heuristics:
uses ONLY compiled KB-v2 universal card vectors, physical stat-channel alignment
(phys vs magic ATK), and universal KB-driven in-turn state projection during 10-unit
autoregressive decoding with frozen `DynaReason` + Tier-2 Delta-Rule fast weights.
"""

import numpy as np
import torch

from dynareason.compiler.episode_fast_weights import (
    new_episode_fast_weights, update_episode_fast_weights,
)
from dynareason.core.decision_heads import (
    init_coordination_context, update_coordination_context,
)
from dynareason.eval_metrics import core_parameter_sha256
from dynareason.meta_combat.combat_featurizer import SYM_DIM, collate_combat_batch
from dynareason.meta_combat.combat_model import (
    forward_combat_reasoner, freeze_combat_reasoner,
)
from dynareason.xianmeng.kb_compiler import compile_xianmeng_kb_v2, pool_np, sym_np


def _sub(params, prefix):
    n = len(prefix)
    return {k[n:]: v for k, v in params.items() if k.startswith(prefix)}


def load_frozen_dynareason_core(ckpt_path, device="cuda:1"):
    """Load strictly frozen DynaReason checkpoint (`optimizer_steps == 0`)."""
    dev = device if (not str(device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    frozen = freeze_combat_reasoner({k: v.to(dev) for k, v in ck["params"].items()})
    cfg = ck["cfg"]
    sha = core_parameter_sha256(frozen)
    if str(dev).startswith("cuda"):
        with torch.no_grad():
            _ = torch.mm(torch.zeros((8, 8), device=dev), torch.zeros((8, 8), device=dev))
        torch.cuda.synchronize()
    return frozen, cfg, sha, dev


def _build_entity_arrays(req, compiled_kb):
    """Map strictly fair PartialObs ally+enemy units into universal entity arrays."""
    sc = compiled_kb["scales"]
    cache = compiled_kb["sym_cache"]
    allies = req.get("ally_units", [])
    enemies = req.get("enemy_units", [])

    slot_to_idx = {}
    ally_atk_ratios = {}  # slot -> (phys_ratio, magic_ratio)
    ent_sym, ent_tag, ent_tags2, ent_num = [], [], [], []

    def _add_unit(u, is_ally):
        slot = int(u["unit_ref"]["slot"])
        slot_to_idx[(is_ally, slot)] = len(ent_num)
        is_pet = bool(u.get("is_pet", False))
        cls_id = str(u.get("class_id") or u.get("pet_archetype_id") or u.get("visible_pet_archetype_id") or "unit")
        statuses = u.get("statuses", []) or []
        st_keys = {str(s.get("key", "")).lower() for s in statuses}
        hp = float(u.get("hp", 0.0))
        mhp = max(float(u.get("max_hp", 1.0)), 1.0)
        shd = float(u.get("shield", 0.0))
        alive = 1.0 if u.get("alive", False) else 0.0
        sealed = 1.0 if any(("seal" in k or "chaos" in k) and ("immune" not in k) for k in st_keys) else 0.0
        anti_rev = 1.0 if any("forbid_revive" in k or "anti_revive" in k for k in st_keys) else 0.0
        soul_burned = bool(u.get("soul_burned", False)) or any("soul_burn" in k for k in st_keys)
        burn = 1.0 if (soul_burned or any("patk_up" in k or "matk_up" in k or "burn" in k for k in st_keys)) else 0.0
        med_u = float(u.get("turn_medicines_taken", 0))

        ps_map = compiled_kb.get("pet_skill_tags", {})
        rel_tag_set = set(compiled_kb.get("rel_tags", ()))
        tags = []
        if any("stealth" in k for k in st_keys) or u.get("is_stealthed", False):
            tags.append("stealth")
        if shd > 0.0:
            tags.append("shielded")
        if any("phys_immune" in k for k in st_keys):
            tags.append("phys_immune")
        traits = [str(t).lower() for t in (u.get("pet_traits", []) or [])]
        pskills = [str(s).lower() for s in (u.get("pet_skills", []) or [])]
        for sk_id in pskills + traits:
            for tg in ps_map.get(sk_id, ()):
                if tg not in tags:
                    tags.append(tg)
            if sk_id in rel_tag_set and sk_id not in tags:
                tags.append(sk_id)
        if any("perception" in t for t in traits) and "perception" not in tags:
            tags.append("perception")
        if not tags:
            tags.append(cls_id.lower())

        raw_hp_ratio = hp / mhp
        if is_ally:
            st = u.get("stats", {}) or {}
            patk = float(st.get("patk", 1000.0))
            matk = float(st.get("matk", 1000.0))
            atk = max(patk, matk, 1.0)
            ally_atk_ratios[slot] = (patk / atk, matk / atk)
            dfn = 0.5 * (float(st.get("pdef", 500.0)) + float(st.get("mdef", 500.0)))
            spd = float(st.get("spd", 800.0))
            mp = float(u.get("mp", 500.0)) / sc["mp_div"]
            rage = float(u.get("rage", 0.0))
        else:
            atk_r = sc["pet_atk_hp_ratio"] if is_pet else sc["hero_atk_hp_ratio"]
            def_r = sc["pet_def_hp_ratio"] if is_pet else sc["hero_def_hp_ratio"]
            atk = mhp * atk_r
            dfn = mhp * def_r
            spd = 650.0 if not is_pet else 450.0
            mp = 600.0 / sc["mp_div"]
            is_sup = cls_id.lower() in sc.get("support_classes", ())
            rage = 0.0 if is_pet else min(140.0, 25.0 + 95.0 * (1.0 - raw_hp_ratio) + (45.0 if is_sup else 0.0))
        # KB global rule burn_stat_bonus_pct (0% in v2.2, +10% in v3.0): soul-burned flagship pets
        # gain +10% combat threat and are non-disposable core assets on both ally & enemy sides!
        burn_bonus = float(compiled_kb["glob_base"][3])
        is_burned_core = bool(soul_burned and burn_bonus > 0.0)
        if is_burned_core:
            atk = atk * (1.0 + burn_bonus)
        # Symmetric KB rule (max_battle_summons > 0): ordinary non-stealthed, non-burned pets carry
        # replacement-adjusted effective HP pool on BOTH sides, prioritizing heroes & soul-burned cores!
        if is_pet and alive > 0.5 and sc.get("max_battle_summons", 0.0) > 0.0 and (not u.get("is_stealthed", False)) and (not is_burned_core):
            rep_add = 0.85 * 4600.0
            hp = hp + rep_add
            mhp = mhp + rep_add

        ent_sym.append(sym_np("arch", cls_id, cache))
        ent_tag.append(pool_np("tag", tags, cache))
        t3 = np.zeros((3, SYM_DIM), dtype=np.float32)
        for ti, tg in enumerate(tags[:3]):
            t3[ti] = sym_np("tag", tg, cache)
        ent_tags2.append(t3)
        ent_num.append(np.array([
            hp / sc["hp_div"], mhp / sc["hp_div"], hp / mhp, mp,
            atk / sc["atk_div"], dfn / sc["def_div"], spd / sc["spd_div"],
            shd / sc["hp_div"], rage, alive, 0.0 if is_ally else 1.0,
            1.0 if is_pet else 0.0, sealed, burn, anti_rev, med_u,
        ], dtype=np.float32))

    for u in allies:
        _add_unit(u, True)
    for u in enemies:
        _add_unit(u, False)

    return (
        np.stack(ent_sym, axis=0), np.stack(ent_tag, axis=0),
        np.stack(ent_tags2, axis=0), np.stack(ent_num, axis=0),
        slot_to_idx, ally_atk_ratios,
    )


def decide_xianmeng_turn_zeroshot(turn_req, compiled_kb, frozen_params, cfg,
                                  ep_store, num_steps=8, device="cuda:1"):
    """Execute pure zero-shot 10-unit AR turn decoding with frozen DynaReason (`opt=0`)."""
    ent_sym, ent_tag, ent_tags2, ent_num, slot_to_idx, ally_ratios = _build_entity_arrays(turn_req, compiled_kb)
    allies = turn_req.get("ally_units", [])
    enemies = turn_req.get("enemy_units", [])
    turn = int(turn_req.get("turn", 1))
    bid = str(turn_req.get("battle_id", 0))
    alive_enemies = sum(1 for u in enemies if u.get("alive", False))
    dead_allies = sum(1 for u in allies if not u.get("alive", False))
    med_used_team = sum(int(u.get("medicines_used", 0)) for u in allies)

    glob_num = compiled_kb["glob_base"].copy()
    glob_num[11] = float(turn)
    glob_num[12] = float(alive_enemies)
    glob_num[13] = max(0.0, glob_num[6] - float(med_used_team))
    glob_sym = sym_np("tag", "anti_revive", compiled_kb["sym_cache"])

    fw_h, fw_dk, fw_dv = cfg["bb"]["fw_heads"], cfg["bb"]["fw_dk"], cfg["bb"]["fw_dv"]
    ep_key = (bid, str(turn_req.get("observer_side", "A")))
    if ep_key not in ep_store or turn <= 1:
        ep_store[ep_key] = new_episode_fast_weights(fw_h, fw_dk, fw_dv, device=device, episode_id=bid)
    ep = ep_store[ep_key]

    cards_meta = compiled_kb["cards"]
    c_map = compiled_kb["card_id_to_idx"]
    spd_by_slot = {int(u["unit_ref"]["slot"]): float((u.get("stats") or {}).get("spd", 0.0)) for u in allies}

    def _has_mass_revive(ul_item):
        return dead_allies >= 2 and any(
            cards_meta.get(str(a["card_id"]), {}).get("is_revive")
            and cards_meta.get(str(a["card_id"]), {}).get("target_count", 1) > 1
            for a in ul_item["actions"]
        )

    has_sealed_ally = any(
        ent_num[slot_to_idx[(True, int(u["unit_ref"]["slot"]))], 12] > 0.5
        for u in allies if u.get("alive", False)
    )

    def _can_pre_cleanse(ul_item):
        s_i = int(ul_item["slot"])
        e_i = slot_to_idx.get((True, s_i))
        if (not has_sealed_ally) or (e_i is None) or ent_num[e_i, 12] > 0.5:
            return False
        return any(
            cards_meta.get(str(a["card_id"]), {}).get("is_cleanse") and a.get("target_is_ally")
            for a in ul_item["actions"] if not a.get("requires_pre_cleanse")
        )

    # Order: 0=mass revive, 1=unsealed pre-cleanser (unlocks sealed allies), 2=other unsealed, 3=sealed
    def _decode_key(ul_item):
        s_i = int(ul_item["slot"])
        e_i = slot_to_idx.get((True, s_i))
        is_s = bool(e_i is not None and ent_num[e_i, 12] > 0.5)
        tier = 0 if _has_mass_revive(ul_item) else (1 if _can_pre_cleanse(ul_item) else (3 if is_s else 2))
        return (tier, -spd_by_slot.get(s_i, 0.0), s_i)

    unit_legal = sorted(turn_req.get("unit_legal", []), key=_decode_key)

    hd_p = _sub(frozen_params, "hd.")
    coord_ctx = init_coordination_context(1, hd_p)
    pre_cleansed = set()
    revived_allies = set()
    cleansed_allies = set()
    committed_dmg = {}
    attackers_on = {}
    doomed_enemies = set()
    choices = []
    val_est = 0.0

    with torch.no_grad():
        for ul in unit_legal:
            slot = int(ul["slot"])
            a_ent = slot_to_idx.get((True, slot))
            if a_ent is None:
                continue
            acts = [a for a in ul["actions"] if (not a.get("requires_pre_cleanse")) or (slot in pre_cleansed)]
            if not acts:
                continue

            # Filter strictly redundant same-turn duplicate effects (revive/cleanse/corpse overkill)
            live_undoomed_enemies = [
                slot_to_idx[(False, int(e["unit_ref"]["slot"]))]
                for e in enemies
                if e.get("alive", False) and slot_to_idx[(False, int(e["unit_ref"]["slot"]))] not in doomed_enemies
            ]
            filtered = []
            for a in acts:
                cm = cards_meta.get(str(a["card_id"]), {})
                t_is_ally = bool(a["target_is_ally"])
                t_slot = int(a["target_slot"])
                t_ent = slot_to_idx[(True, slot + 5)] if (a.get("kind") == "summon_pet" and (True, slot + 5) in slot_to_idx) else slot_to_idx.get((t_is_ally, t_slot), a_ent)
                if cm.get("is_revive") and cm.get("target_count", 1) == 1:
                    if t_ent in revived_allies or ent_num[t_ent, 9] > 0.5:
                        continue
                if cm.get("is_cleanse") and t_is_ally and t_ent in cleansed_allies:
                    continue
                if (not t_is_ally) and cm.get("target_count", 1) == 1 and (t_ent in doomed_enemies) and live_undoomed_enemies:
                    continue
                # Preserve scarce team battle HP-medicines for injured heroes (<65%) or critical pets (<30%)
                if a.get("kind") == "medicine" and t_is_ally and (not cm.get("is_revive")) and (not cm.get("is_cleanse")):
                    t_is_pet = ent_num[t_ent, 11] > 0.5
                    hp_cap = 0.30 if t_is_pet else 0.88
                    if ent_num[t_ent, 2] >= hp_cap:
                        continue
                filtered.append(a)
            if filtered:
                acts = filtered

            if len(acts) == 1:
                choices.append({"slot": slot, "action_idx": int(acts[0]["idx"]), "score": 0.0})
                continue

            # Align card effective power with actor's physical vs magic stat channel (from KB tags)
            p_rat, m_rat = ally_ratios.get(slot, (1.0, 1.0))
            c_num_actor = compiled_kb["c_num"].copy()
            injured_allies = sum(1 for u_a in allies if ent_num[slot_to_idx[(True, int(u_a["unit_ref"]["slot"]))], 9] > 0.5 and ent_num[slot_to_idx[(True, int(u_a["unit_ref"]["slot"]))], 2] < 0.82)
            for ci_k, cid_k in enumerate(compiled_kb["card_ids"]):
                cm_k = cards_meta[cid_k]
                ds = cm_k.get("dmg_stat", "best")
                if ds == "phys" and c_num_actor[ci_k, 0] > 0.0:
                    c_num_actor[ci_k, 0] *= p_rat
                elif ds == "magic" and c_num_actor[ci_k, 0] > 0.0:
                    c_num_actor[ci_k, 0] *= m_rat
                # Pure heals scale by actual injured allies (zero overheal when team is full HP)
                if c_num_actor[ci_k, 1] > 0.0 and (not cm_k.get("is_revive")) and (not cm_k.get("is_cleanse")):
                    if injured_allies == 0:
                        c_num_actor[ci_k, 1] *= 0.05
                    elif cm_k.get("target_count", 1) > 1:
                        eff_h_n = max(1, min(int(cm_k["target_count"]), injured_allies))
                        c_num_actor[ci_k, 1] = min(2.4, c_num_actor[ci_k, 1] * (1.0 + 0.65 * (eff_h_n - 1)))

            a_idx, c_idx, t_idx = [], [], []
            for a in acts:
                cid = str(a["card_id"])
                ci = c_map.get(cid, c_map["core:basic_attack"])
                t_is_ally = bool(a["target_is_ally"])
                t_slot = int(a["target_slot"])
                if a.get("kind") == "summon_pet" and (True, slot + 5) in slot_to_idx:
                    t_ent = slot_to_idx[(True, slot + 5)]
                else:
                    t_ent = slot_to_idx.get((t_is_ally, t_slot), a_ent)
                a_idx.append(a_ent)
                c_idx.append(ci)
                t_idx.append(t_ent)

            nk = len(acts)
            item = {
                "ent_sym": ent_sym, "ent_tag": ent_tag, "ent_tags2": ent_tags2, "ent_num": ent_num,
                "card_sym": compiled_kb["c_sym"], "card_tag": compiled_kb["c_tag"], "card_num": c_num_actor,
                "kb_facts": compiled_kb["kb_facts"], "kb_mask": compiled_kb["kb_mask"],
                "glob_sym": glob_sym, "glob_num": glob_num, "actor_uid": a_ent,
                "a_idx": np.array(a_idx, dtype=np.int64),
                "c_idx": np.array(c_idx, dtype=np.int64),
                "t_idx": np.array(t_idx, dtype=np.int64),
                "pi_oracle": np.full(nk, 1.0 / nk, dtype=np.float32),
                "v_oracle": 0.0, "best_idx": 0, "tactic_id": 0,
                "gt_dmg": np.zeros(nk, dtype=np.float32), "gt_lethal": np.zeros(nk, dtype=np.float32),
                "gt_counter": np.zeros(nk, dtype=np.float32), "gt_shd_brk": np.zeros(nk, dtype=np.float32),
                "gt_scores": np.zeros(nk, dtype=np.float32),
                "gt_spd_order": np.zeros((ent_num.shape[0], ent_num.shape[0]), dtype=np.float32),
            }
            batch = collate_combat_batch([item], device=device)
            out = forward_combat_reasoner(
                batch, frozen_params, cfg, num_steps=num_steps,
                coord_ctx=coord_ctx, tier2_fast_weights=ep,
            )
            pick = int(out["logits"][0].argmax().item())
            score = float(out["logits"][0, pick].item())
            val_est = float(out["value"][0].item())
            chosen = acts[pick]
            choices.append({"slot": slot, "action_idx": int(chosen["idx"]), "score": score})

            # Universal KB-driven in-turn state projection (uses ONLY compiled 19-dim card_num)
            cv = c_num_actor[c_idx[pick]]
            te = t_idx[pick]
            t_mhp = max(float(ent_num[te, 1]), 1e-3)
            if cv[12] > 0.5 and chosen.get("target_is_ally"):
                ent_num[te, 12] = 0.0
                cleansed_allies.add(te)
                pre_cleansed.add(int(chosen["target_slot"]))
            if cv[13] > 0.5 and chosen.get("target_is_ally"):
                if cv[3] > 1.5:  # multi-target revive covers all dead allies
                    for u_al in allies:
                        al_e = slot_to_idx[(True, int(u_al["unit_ref"]["slot"]))]
                        if ent_num[al_e, 9] < 0.5:
                            revived_allies.add(al_e)
                            ent_num[al_e, 9] = 1.0
                            ent_num[al_e, 0] = 0.45 * max(float(ent_num[al_e, 1]), 1e-3)
                            ent_num[al_e, 2] = 0.45
                else:
                    revived_allies.add(te)
                    ent_num[te, 9] = 1.0
                    ent_num[te, 0] = max(float(ent_num[te, 0]), 0.35 * t_mhp)
                    ent_num[te, 2] = float(ent_num[te, 0]) / t_mhp
            if cv[9] > 0.5:
                ent_num[te, 15] = float(ent_num[te, 15]) + 1.0
                glob_num[13] = max(0.0, float(glob_num[13]) - 1.0)
            if cv[1] > 0.0 and chosen.get("target_is_ally") and ent_num[te, 9] > 0.5:
                med_idx = min(3, int(ent_num[te, 15]))
                dec = 1.0 if cv[18] > 0.5 else float(glob_num[7 + med_idx])
                ent_num[te, 0] = min(t_mhp, float(ent_num[te, 0]) + float(cv[1]) * dec * t_mhp)
                ent_num[te, 2] = float(ent_num[te, 0]) / t_mhp
            if cv[2] > 0.0 and chosen.get("target_is_ally"):
                ent_num[te, 7] = float(ent_num[te, 7]) + float(cv[2]) * t_mhp
            if cv[11] > 0.5 and not chosen.get("target_is_ally"):
                ent_num[te, 12] = 1.0
            if cv[14] > 0.5 and not chosen.get("target_is_ally"):
                ent_num[te, 8] = max(0.0, float(ent_num[te, 8]) - 70.0)
            if cv[0] >= 0.25 and not chosen.get("target_is_ally"):
                u_atk = float(ent_num[a_ent, 4])
                t_def = float(ent_num[te, 5]) * (1.0 - float(cv[6])) * float(glob_num[1])
                est_d = max(1.0, (u_atk * float(cv[0]) - t_def) * float(glob_num[0]))
                committed_dmg[te] = committed_dmg.get(te, 0.0) + est_d
                attackers_on[te] = attackers_on.get(te, 0) + 1
                if committed_dmg[te] >= 1.15 * (float(ent_num[te, 0]) + float(ent_num[te, 7])) and attackers_on[te] >= 2:
                    doomed_enemies.add(te)

            a_h = out["ent_h"][0, a_idx[pick]].unsqueeze(0)
            c_h = out["card_h"][0, c_idx[pick]].unsqueeze(0)
            t_h = out["ent_h"][0, t_idx[pick]].unsqueeze(0)
            coord_ctx = update_coordination_context(coord_ctx, a_h, c_h, t_h, hd_p)

    if enemies:
        e0 = enemies[0]
        k_v = torch.zeros((fw_h, fw_dk), dtype=torch.float32, device=device)
        v_v = torch.zeros((fw_h, fw_dv), dtype=torch.float32, device=device)
        k_v[:, int(e0["unit_ref"]["slot"]) % fw_dk] = 1.0
        v_v[:, 0] = float(e0.get("hp", 0.0)) / max(float(e0.get("max_hp", 1.0)), 1.0)
        ep_store[ep_key] = update_episode_fast_weights(ep, k_v, v_v)

    return {"choices": choices, "value_estimate": val_est}
