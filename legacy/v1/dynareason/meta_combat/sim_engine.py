"""Pure-functional deterministic turn-based combat engine (3v3 / 5v5 / 10v10).

Zero classes; strictly <= 400 lines.
Directly executes procedural rulesets (and KB-v2-reconstructed rulesets) with
bit-exact deterministic replay: speed-ordered resolution, directed counter /
pierce / immune_to graphs, seal/cleanse, shield absorb & pierce, stepwise
medicine resistance, revive & anti-revive, stealth/anti-stealth, thorns,
rage drain, and self-burn buffs.
"""

import hashlib
import json
import random


def _clone_unit(u):
    return {
        "uid": u["uid"], "side": u["side"], "slot": u["slot"], "is_pet": u["is_pet"],
        "arch_id": u["arch_id"], "hp": u["hp"], "max_hp": u["max_hp"],
        "mp": u["mp"], "max_mp": u["max_mp"], "atk": u["atk"], "def": u["def"],
        "spd": u["spd"], "shield": u["shield"], "rage": u["rage"],
        "alive": u["alive"], "sealed": u["sealed"], "stealth": u["stealth"],
        "anti_revive": u["anti_revive"], "burn_turns": u["burn_turns"],
        "med_used": u["med_used"], "tags": list(u["tags"]),
        "card_indices": list(u["card_indices"]), "cds": dict(u["cds"]),
    }


def clone_battle_state(state):
    return {
        "turn": state["turn"], "scale": state["scale"], "side_units": state["side_units"],
        "units": [_clone_unit(u) for u in state["units"]],
        "team_med_used": [state["team_med_used"][0], state["team_med_used"][1]],
        "winner": state["winner"],
    }


def init_battle_state(ruleset, state_seed=0, randomize_midgame=False, mirrored=False):
    """Initialize a fresh (or midgame tactical snapshot) battle state for 3v3/5v5/10v10."""
    rng = random.Random(int(state_seed) * 65537 + int(ruleset["seed"]) * 31)
    side_u = int(ruleset["side_units"])
    heroes_ps = int(ruleset["heroes_per_side"])
    archs = ruleset["archetypes"]
    hero_archs = [a for a in archs if not a["is_pet"]] or archs
    pet_archs = [a for a in archs if a["is_pet"]] or archs
    gr = ruleset["global_rules"]

    units = []
    for side in ((0,) if mirrored else (0, 1)):
        for slot in range(side_u):
            is_pet = slot >= heroes_ps
            arch = rng.choice(pet_archs if is_pet else hero_archs)
            hp_jit = rng.uniform(0.92, 1.08)
            max_hp = round(arch["max_hp"] * hp_jit, 1)
            max_mp = arch["max_mp"]
            hp = max_hp
            mp = max_mp
            shield = 0.0
            rage = round(rng.uniform(0.0, 40.0), 1)
            alive = True
            sealed = 0
            stealth = 0
            anti_rev = 0
            burn_t = 0
            med_u = 0
            cds = {}

            if randomize_midgame:
                r_alive = rng.random()
                if r_alive < 0.14 and slot > 0:
                    alive = False
                    hp = 0.0
                    anti_rev = 1 if rng.random() < 0.35 else 0
                else:
                    hp = round(max_hp * rng.uniform(0.12, 1.0), 1)
                    mp = round(max_mp * rng.uniform(0.10, 1.0), 1)
                    if rng.random() < 0.30:
                        shield = round(max_hp * rng.uniform(0.08, 0.35), 1)
                    if rng.random() < 0.18:
                        sealed = 1
                    if rng.random() < 0.14:
                        stealth = 1
                    if rng.random() < 0.16:
                        burn_t = 1
                    med_u = rng.randint(0, 2)
                    rage = round(rng.uniform(0.0, 95.0), 1)
                    for ci in arch["card_indices"]:
                        if ci > 0 and rng.random() < 0.22:
                            cds[ci] = 1

            tags = list(arch["innate_tags"])
            if stealth and gr["stealth_tag"] not in tags:
                tags.append(gr["stealth_tag"])
            units.append({
                "uid": side * side_u + slot, "side": side, "slot": slot, "is_pet": is_pet,
                "arch_id": arch["id"], "hp": hp, "max_hp": max_hp, "mp": mp, "max_mp": max_mp,
                "atk": round(arch["atk"] * rng.uniform(0.94, 1.06), 1),
                "def": round(arch["def"] * rng.uniform(0.94, 1.06), 1),
                "spd": round(arch["spd"] * rng.uniform(0.92, 1.08), 1),
                "shield": shield, "rage": rage, "alive": alive,
                "sealed": sealed, "stealth": stealth, "anti_revive": anti_rev,
                "burn_turns": burn_t, "med_used": med_u, "tags": tags,
                "card_indices": list(arch["card_indices"]), "cds": cds,
            })

    if mirrored:
        for u0 in list(units):
            u1 = _clone_unit(u0)
            u1["uid"] = side_u + u0["slot"]
            u1["side"] = 1
            units.append(u1)

    # Ensure both sides have >= 1 alive unit
    for side in (0, 1):
        s_units = [u for u in units if u["side"] == side]
        if not any(u["alive"] for u in s_units):
            s_units[0]["alive"] = True
            s_units[0]["hp"] = round(s_units[0]["max_hp"] * 0.5, 1)

    t_med = [rng.randint(0, max(gr["med_battle_cap"] - 1, 0)) if randomize_midgame else 0 for _ in (0, 1)]
    return {
        "turn": rng.randint(1, 8) if randomize_midgame else 1,
        "scale": ruleset["scale"], "side_units": side_u,
        "units": units, "team_med_used": t_med, "winner": None,
    }


def _check_counter_and_immune(actor, card, target, ruleset):
    """Evaluate directed counter / pierce / immune_to subgraphs in ruleset."""
    att_tags = set(actor["tags"])
    att_tags.add(card["tag"])
    tgt_tags = set(target["tags"])
    # Check defender immunity
    imm = ruleset["immune_map"]
    for tt in tgt_tags:
        blocked = imm.get(tt)
        if blocked and (att_tags & blocked):
            return 0.0, False, True
    # Check directed counter amp & shield pierce
    cnt_amp = 0.0
    cmap = ruleset["counter_map"]
    for at in att_tags:
        victims = cmap.get(at)
        if victims:
            for tt in tgt_tags:
                if tt in victims and victims[tt] > cnt_amp:
                    cnt_amp = victims[tt]
    pmap = ruleset["pierce_map"]
    extra_pierce = False
    for at in att_tags:
        pt = pmap.get(at)
        if pt and (tgt_tags & pt):
            extra_pierce = True
            break
    return cnt_amp, extra_pierce, False


def legal_actions_for_unit(state, ruleset, uid):
    """Return list of legal (uid, card_idx, target_uid) tuples for unit uid."""
    u = state["units"][uid]
    if not u["alive"]:
        return []
    cards = ruleset["cards"]
    gr = ruleset["global_rules"]
    med_cap = int(gr["med_battle_cap"])
    anti_stealth = gr["anti_stealth_tag"] in u["tags"]

    allies_alive = [x["uid"] for x in state["units"] if x["side"] == u["side"] and x["alive"]]
    allies_dead = [x["uid"] for x in state["units"] if x["side"] == u["side"] and not x["alive"]]
    enemies_alive = [
        x["uid"] for x in state["units"]
        if x["side"] != u["side"] and x["alive"] and (not x["stealth"] or anti_stealth)
    ]
    if not enemies_alive:
        enemies_alive = [x["uid"] for x in state["units"] if x["side"] != u["side"] and x["alive"]]

    actions = []
    for ci in u["card_indices"]:
        c = cards[ci]
        if u["sealed"] > 0 and ci != 0 and c["archetype"] != "cleanse_unseal":
            continue
        if u["cds"].get(ci, 0) > 0:
            continue
        if u["mp"] < c["mp_cost"] or u["rage"] < c["rage_cost"]:
            continue
        if c["is_med"] and state["team_med_used"][u["side"]] >= med_cap:
            continue

        tside = c["target_side"]
        if tside == "enemy":
            for tid in enemies_alive:
                actions.append((uid, ci, tid))
        elif tside == "ally":
            for tid in allies_alive:
                actions.append((uid, ci, tid))
        elif tside == "ally_dead":
            for tid in allies_dead:
                actions.append((uid, ci, tid))
    if not actions and enemies_alive:
        actions.append((uid, 0, enemies_alive[0]))
    return actions


def estimate_action_mechanics(state, ruleset, action):
    """Pure-functional deterministic single-action outcome & mechanics GT without mutating state."""
    uid, ci, tid = action
    u = state["units"][uid]
    t = state["units"][tid]
    c = ruleset["cards"][ci]
    gr = ruleset["global_rules"]
    arch = c["archetype"]

    eff_spd = u["spd"] * (1.0 + c["speed_mod"])
    cnt_amp, extra_prc, immune = _check_counter_and_immune(u, c, t, ruleset)
    burn_mult = (1.0 + gr["burn_dmg_bonus"]) if (u["burn_turns"] > 0 or arch == "self_burn_buff") else 1.0
    dmg = 0.0
    heal = 0.0
    shd_add = 0.0
    lethal = False
    shd_broken = False
    tactic = "lethal_burst"

    if c["power_pct"] > 0.0 and t["alive"] and t["side"] != u["side"]:
        if immune:
            raw = 0.0
        else:
            eff_def = t["def"] * (1.0 - c["def_ignore"]) * gr["def_coeff"]
            raw = max(1.0, (u["atk"] * c["power_pct"] - eff_def) * gr["dmg_scale"] * burn_mult)
            raw *= (1.0 + cnt_amp)
        prc = min(1.0, c["shield_pierce"] + (0.45 if extra_prc else 0.0))
        shd_hit = min(t["shield"], raw * (1.0 - prc) * gr["shield_absorb"])
        hp_hit = max(0.0, raw - shd_hit)
        dmg = hp_hit + shd_hit
        shd_broken = (t["shield"] > 0.0 and shd_hit >= t["shield"] - 1e-6)
        lethal = (hp_hit >= t["hp"] - 1e-6)
        if cnt_amp > 0.0:
            tactic = "counter_chain"
        elif shd_broken or (t["shield"] > 0.0 and prc > 0.35):
            tactic = "shield_break"
        elif arch == "seal_control":
            tactic = "cleanse_control"
    elif arch == "revive_ally":
        tactic = "corpse_revive"
        if not t["alive"] and not t["anti_revive"]:
            heal = t["max_hp"] * gr["revive_hp_ratio"]
    elif c["heal_pct"] > 0.0 and t["alive"]:
        decay_tbl = gr["med_decay"]
        mult = 1.0 if c["ignores_med_decay"] else decay_tbl[min(t["med_used"], len(decay_tbl) - 1)]
        heal = min(t["max_hp"] - t["hp"], t["max_hp"] * c["heal_pct"] * mult)
        tactic = "cleanse_control" if (arch == "cleanse_unseal" and t["sealed"] > 0) else "resource_med"
    elif c["shield_pct"] > 0.0 and t["alive"]:
        shd_add = t["max_hp"] * c["shield_pct"]
        tactic = "shield_break"

    return {
        "eff_spd": eff_spd, "damage": dmg, "heal": heal, "shield_add": shd_add,
        "lethal": lethal, "counter_triggered": cnt_amp > 0.0,
        "shield_broken": shd_broken, "immune": immune, "tactic_family": tactic,
    }


def _apply_one_action(st, ruleset, action):
    uid, ci, tid = action
    u = st["units"][uid]
    if not u["alive"]:
        return
    c = ruleset["cards"][ci]
    gr = ruleset["global_rules"]
    arch = c["archetype"]
    u["mp"] = max(0.0, u["mp"] - c["mp_cost"])
    u["rage"] = min(gr["rage_max"], max(0.0, u["rage"] - c["rage_cost"] + 15.0))
    if c["cooldown"] > 0:
        u["cds"][ci] = c["cooldown"] + 1
    if c["is_med"]:
        st["team_med_used"][u["side"]] += 1

    if arch == "self_burn_buff":
        u["hp"] = max(1.0, u["hp"] - u["max_hp"] * gr["burn_hp_cost"])
        u["burn_turns"] = 2
    elif arch == "swap_stance":
        u["stealth"] = 1

    # Gather target list (multi-target for AoE)
    targets = [st["units"][tid]]
    if c["target_count"] > 1 and c["target_side"] == "enemy":
        extras = [
            x for x in st["units"]
            if x["side"] != u["side"] and x["alive"] and x["uid"] != tid
        ]
        targets.extend(extras[:c["target_count"] - 1])

    for t in targets:
        mech = estimate_action_mechanics(st, ruleset, (uid, ci, t["uid"]))
        if c["power_pct"] > 0.0 and t["alive"] and t["side"] != u["side"]:
            cnt_amp, extra_prc, immune = _check_counter_and_immune(u, c, t, ruleset)
            if not immune:
                prc = min(1.0, c["shield_pierce"] + (0.45 if extra_prc else 0.0))
                raw = mech["damage"]
                shd_hit = min(t["shield"], raw * (1.0 - prc) * gr["shield_absorb"])
                hp_hit = max(0.0, raw - shd_hit)
                t["shield"] = max(0.0, t["shield"] - shd_hit)
                t["hp"] = max(0.0, t["hp"] - hp_hit)
                t["rage"] = min(gr["rage_max"], t["rage"] + 10.0)
                if t["hp"] <= 0.0:
                    t["alive"] = False
                    if gr["anti_revive_tag"] in u["tags"] or c["tag"] == gr["anti_revive_tag"]:
                        t["anti_revive"] = 1
                if gr["thorns_tag"] in t["tags"] and not extra_prc:
                    u["hp"] = max(0.0, u["hp"] - hp_hit * gr["thorns_reflect"])
                    if u["hp"] <= 0.0:
                        u["alive"] = False
                if arch == "seal_control" and t["alive"]:
                    t["sealed"] = 1
                elif arch == "rage_drain" and t["alive"]:
                    t["rage"] = max(0.0, t["rage"] - 35.0)
                    t["mp"] = max(0.0, t["mp"] - 25.0)
        elif arch == "revive_ally" and not t["alive"] and not t["anti_revive"]:
            t["alive"] = True
            t["hp"] = round(t["max_hp"] * gr["revive_hp_ratio"], 1)
        elif c["heal_pct"] > 0.0 and t["alive"]:
            t["hp"] = min(t["max_hp"], t["hp"] + mech["heal"])
            if c["is_med"]:
                t["med_used"] += 1
            if arch == "cleanse_unseal":
                t["sealed"] = 0
        elif c["shield_pct"] > 0.0 and t["alive"]:
            t["shield"] = min(t["max_hp"] * 0.8, t["shield"] + mech["shield_add"])


def resolve_turn(state, ruleset, joint_actions):
    """Pure-functional deterministic simultaneous turn resolution -> new battle state."""
    st = clone_battle_state(state)
    cards = ruleset["cards"]

    def _order_key(act):
        uid, ci, _ = act
        u = st["units"][uid]
        eff_spd = u["spd"] * (1.0 + cards[ci]["speed_mod"])
        return (-round(eff_spd, 4), uid)

    for act in sorted(joint_actions, key=_order_key):
        _apply_one_action(st, ruleset, act)

    # End-of-turn status/cooldown tick
    for u in st["units"]:
        for ci in list(u["cds"].keys()):
            nv = u["cds"][ci] - 1
            if nv <= 0:
                del u["cds"][ci]
            else:
                u["cds"][ci] = nv
        if u["burn_turns"] > 0:
            u["burn_turns"] -= 1
        if u["stealth"] > 0:
            u["stealth"] -= 1
        if u["alive"]:
            u["mp"] = min(u["max_mp"], u["mp"] + 12.0)

    st["turn"] += 1
    alive0 = any(u["alive"] for u in st["units"] if u["side"] == 0)
    alive1 = any(u["alive"] for u in st["units"] if u["side"] == 1)
    if alive0 and not alive1:
        st["winner"] = 0
    elif alive1 and not alive0:
        st["winner"] = 1
    elif not alive0 and not alive1:
        st["winner"] = -1
    return st


def evaluate_state_value(state, side=0):
    """Fast scalar tactical board value V(s) in [-1, 1] from perspective of `side`."""
    if state["winner"] is not None:
        if state["winner"] == side:
            return 1.0
        return -1.0 if state["winner"] == (1 - side) else 0.0
    score = 0.0
    denom = max(float(state["side_units"]), 1.0)
    for u in state["units"]:
        sign = 1.0 if u["side"] == side else -1.0
        if u["alive"]:
            hp_r = u["hp"] / max(u["max_hp"], 1.0)
            shd_r = u["shield"] / max(u["max_hp"], 1.0)
            u_val = 0.55 + 0.45 * hp_r + 0.25 * shd_r - (0.20 if u["sealed"] > 0 else 0.0)
            score += sign * u_val
        elif u["anti_revive"]:
            score -= sign * 0.12
    raw = score / (denom * 0.85)
    return max(-0.98, min(0.98, raw))


def battle_state_hash(state):
    """Canonical SHA-256 hash of battle state for exact replay verification."""
    blob = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
