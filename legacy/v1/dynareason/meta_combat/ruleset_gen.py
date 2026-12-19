"""Procedural Combat Ruleset Generator (3v3 -> 5v5 -> 10v10) with Typed Rule-KB v2 export.

Pure functional module (zero classes; strictly <= 400 lines).
Generates completely isolated procedural turn-based combat worlds (`proc.*`
namespace, guaranteed 0 symbol overlap with Xianmeng v2.2/v3.0 TOML/KB):
  - 10 tactical card archetypes (single/aoe/seal/cleanse/shield/heal_med/
    revive/rage_drain/swap_stance/self_burn_buff);
  - Random directed counter/pierce/block/immune subgraphs over abstract tags;
  - Random numeric multipliers, speed mods, MP/CD costs, stepwise medicine
    resistance curves, and global team rules;
  - Lossless bidirectional conversion with Typed Rule-KB v2.
"""

import random

from dynareason.kb_replay import active_records
from dynareason.kb_schema import (
    make_effect_card, make_entity_attr, make_global_rule, make_relation_edge,
)
from dynareason.kb_store import bulk_insert_records, new_kb_state

SCALE_CONFIGS = {
    "3v3": {"scale": "3v3", "side_units": 3, "heroes_per_side": 3, "pets_per_side": 0, "cards_per_world": 14},
    "5v5": {"scale": "5v5", "side_units": 5, "heroes_per_side": 5, "pets_per_side": 0, "cards_per_world": 20},
    "10v10": {"scale": "10v10", "side_units": 10, "heroes_per_side": 5, "pets_per_side": 5, "cards_per_world": 28},
}

CARD_ARCHETYPES = (
    "single_strike",
    "aoe_blast",
    "seal_control",
    "cleanse_unseal",
    "shield_guard",
    "heal_med",
    "revive_ally",
    "rage_drain",
    "swap_stance",
    "self_burn_buff",
)

TACTIC_FAMILIES = ("lethal_burst", "counter_chain", "cleanse_control", "corpse_revive", "resource_med", "shield_break")

_TAG_BASES = (
    "proc_tag_aegis", "proc_tag_veil", "proc_tag_hex", "proc_tag_thorn",
    "proc_tag_soul", "proc_tag_fury", "proc_tag_ward", "proc_tag_echo",
)


def _rfloat(rng, lo, hi, digits=4):
    return round(lo + rng.random() * (hi - lo), digits)


def generate_procedural_ruleset(seed, scale="5v5"):
    """Sample a fresh isolated procedural combat ruleset for scale in {3v3, 5v5, 10v10}."""
    if scale not in SCALE_CONFIGS:
        raise ValueError("unknown scale %r (expected 3v3|5v5|10v10)" % (scale,))
    sc = SCALE_CONFIGS[scale]
    scale_off = {"3v3": 11, "5v5": 23, "10v10": 47}[scale]
    rng = random.Random(int(seed) * 1000003 + scale_off)
    world_tag = "proc_w%d" % int(seed)
    tags = ["%s_%s" % (world_tag, tb) for tb in _TAG_BASES]

    # Random directed counter / pierce / anti-revive / anti-stealth topology
    # Guarantees non-trivial tactical counter chains without memorizing fixed IDs.
    perm = list(tags)
    rng.shuffle(perm)
    relations = []
    counter_map = {}   # attacker_tag -> set(victim_tag)
    pierce_map = {}    # attacker_tag -> set(shield_or_ward_tag)
    immune_map = {}    # defender_tag -> set(blocked_tag)

    for i in range(4):
        src, dst = perm[i], perm[(i + 1) % 8]
        amp = _rfloat(rng, 0.35, 0.95)
        relations.append({
            "id": "%s.rel.cnt_%d" % (world_tag, i),
            "subject": src, "predicate": "counters", "object": dst,
            "amp": amp, "priority": 2,
        })
        counter_map.setdefault(src, {})[dst] = amp

    for i in range(2):
        src, dst = perm[4 + i], perm[(i + 2) % 8]
        relations.append({
            "id": "%s.rel.prc_%d" % (world_tag, i),
            "subject": src, "predicate": "pierces", "object": dst,
            "amp": _rfloat(rng, 0.45, 0.90), "priority": 2,
        })
        pierce_map.setdefault(src, set()).add(dst)

    for i in range(2):
        src, dst = perm[6 + i], perm[i]
        relations.append({
            "id": "%s.rel.imm_%d" % (world_tag, i),
            "subject": src, "predicate": "immune_to", "object": dst,
            "amp": 1.0, "priority": 3,
        })
        immune_map.setdefault(src, set()).add(dst)

    # Global mechanics rules (randomized per world)
    step1 = _rfloat(rng, 0.68, 0.88)
    step2 = _rfloat(rng, 0.40, min(step1 - 0.12, 0.65))
    step3 = _rfloat(rng, 0.15, min(step2 - 0.10, 0.38))
    global_rules = {
        "dmg_scale": _rfloat(rng, 0.72, 1.48),
        "def_coeff": _rfloat(rng, 0.32, 0.58),
        "shield_absorb": _rfloat(rng, 0.55, 1.00),
        "burn_dmg_bonus": _rfloat(rng, 0.08, 0.28),
        "burn_hp_cost": _rfloat(rng, 0.05, 0.15),
        "revive_hp_ratio": _rfloat(rng, 0.22, 0.50),
        "thorns_reflect": _rfloat(rng, 0.12, 0.32),
        "speed_variance": 0.0,  # deterministic turn order for exact replay
        "med_decay": [1.0, step1, step2, step3],
        "med_battle_cap": rng.randint(2, 6),
        "rage_max": 100.0,
        "anti_revive_tag": perm[0],
        "stealth_tag": perm[1],
        "anti_stealth_tag": perm[2],
        "thorns_tag": perm[3],
        "soul_tag": perm[4],
        "anti_soul_tag": perm[5],
    }

    # Procedural skill / effect card pool covering all 10 archetypes
    n_cards = int(sc["cards_per_world"])
    cards = []
    for ci in range(n_cards):
        arch = CARD_ARCHETYPES[ci] if ci < len(CARD_ARCHETYPES) else rng.choice(CARD_ARCHETYPES)
        cid = "%s.card.%02d_%s" % (world_tag, ci, arch)
        card_tag = rng.choice(tags)
        power = 0.0
        heal_pct = 0.0
        shield_pct = 0.0
        target_cnt = 1
        mp_cost = round(rng.uniform(0.0, 45.0), 1)
        cd = rng.choice((0, 0, 1, 2))
        def_ign = 0.0
        shd_prc = 0.0
        spd_mod = _rfloat(rng, -0.25, 0.35)
        is_med = False
        target_side = "enemy"

        if arch == "single_strike":
            power = _rfloat(rng, 1.15, 2.25)
            def_ign = _rfloat(rng, 0.0, 0.45)
            shd_prc = _rfloat(rng, 0.0, 0.65)
            card_tag = perm[ci % 6]
        elif arch == "aoe_blast":
            power = _rfloat(rng, 0.72, 1.35)
            target_cnt = min(3, int(sc["side_units"]))
            mp_cost = round(rng.uniform(22.0, 55.0), 1)
            cd = rng.choice((1, 2))
        elif arch == "seal_control":
            power = _rfloat(rng, 0.25, 0.55)
            mp_cost = round(rng.uniform(18.0, 40.0), 1)
            cd = rng.choice((1, 2))
            spd_mod = _rfloat(rng, 0.05, 0.35)
        elif arch == "cleanse_unseal":
            heal_pct = _rfloat(rng, 0.08, 0.22)
            target_side = "ally"
            spd_mod = _rfloat(rng, 0.10, 0.40)
        elif arch == "shield_guard":
            shield_pct = _rfloat(rng, 0.22, 0.48)
            target_side = "ally"
            spd_mod = _rfloat(rng, 0.05, 0.30)
        elif arch == "heal_med":
            heal_pct = _rfloat(rng, 0.28, 0.60)
            target_side = "ally"
            is_med = True
            mp_cost = 0.0
            cd = 0
        elif arch == "revive_ally":
            heal_pct = global_rules["revive_hp_ratio"]
            target_side = "ally_dead"
            mp_cost = round(rng.uniform(20.0, 45.0), 1)
            cd = rng.choice((1, 2))
        elif arch == "rage_drain":
            power = _rfloat(rng, 0.55, 1.05)
            spd_mod = _rfloat(rng, 0.0, 0.25)
        elif arch == "swap_stance":
            power = _rfloat(rng, 0.45, 0.90)
            spd_mod = _rfloat(rng, 0.15, 0.45)
            card_tag = global_rules["stealth_tag"]
        elif arch == "self_burn_buff":
            power = _rfloat(rng, 1.35, 2.35)
            def_ign = _rfloat(rng, 0.15, 0.50)
            cd = rng.choice((1, 2))

        cards.append({
            "id": cid, "archetype": arch, "target_side": target_side,
            "tag": card_tag, "power_pct": power, "heal_pct": heal_pct,
            "shield_pct": shield_pct, "target_count": target_cnt,
            "mp_cost": mp_cost, "cooldown": int(cd), "def_ignore": def_ign,
            "shield_pierce": shd_prc, "speed_mod": spd_mod, "is_med": is_med,
            "rage_cost": 40.0 if (arch == "self_burn_buff" and ci % 2 == 1) else 0.0,
            "ignores_med_decay": bool(arch == "cleanse_unseal"),
        })

    # Ensure card 0 is always a zero-cost zero-CD basic strike so every alive unit has >=1 legal action
    cards[0]["mp_cost"] = 0.0
    cards[0]["cooldown"] = 0
    cards[0]["rage_cost"] = 0.0

    # Procedural unit archetype templates (strictly proc.* symbols)
    archetypes = []
    for ai in range(6):
        is_pet = (ai >= 4)
        base_hp = round(rng.uniform(1800.0, 4800.0) * (0.78 if is_pet else 1.0), 1)
        archetypes.append({
            "id": "%s.arch.%02d" % (world_tag, ai),
            "is_pet": is_pet,
            "max_hp": base_hp,
            "max_mp": round(rng.uniform(110.0, 220.0), 1),
            "atk": round(rng.uniform(420.0, 1280.0) * (0.88 if is_pet else 1.0), 1),
            "def": round(rng.uniform(180.0, 620.0) * (0.85 if is_pet else 1.0), 1),
            "spd": round(rng.uniform(110.0, 380.0), 1),
            "innate_tags": sorted([perm[(ai + k) % 8] for k in range(2)]),
            "card_indices": sorted(set([0] + [rng.randrange(1, n_cards) for _ in range(min(5, n_cards - 1))])),
        })

    return {
        "seed": int(seed), "world_tag": world_tag, "scale": scale,
        "side_units": int(sc["side_units"]),
        "heroes_per_side": int(sc["heroes_per_side"]),
        "pets_per_side": int(sc["pets_per_side"]),
        "tags": tags, "relations": relations,
        "counter_map": counter_map, "pierce_map": pierce_map, "immune_map": immune_map,
        "global_rules": global_rules, "cards": cards, "archetypes": archetypes,
    }


def ruleset_to_kb_v2(ruleset):
    """Materialize a procedural ruleset into a schema-validated Typed Rule-KB v2 state."""
    records = []
    wt = ruleset["world_tag"]
    gr = ruleset["global_rules"]
    g_table = {
        "scale": ruleset["scale"], "side_units": ruleset["side_units"],
        "heroes_per_side": ruleset["heroes_per_side"], "pets_per_side": ruleset["pets_per_side"],
        **gr,
    }
    records.append(make_global_rule(
        "%s.rule.combat_global" % wt, "%s_combat_global" % wt,
        "enum_map", "battle", g_table, source=wt,
    ))
    for rel in ruleset["relations"]:
        records.append(make_relation_edge(
            rel["id"], rel["subject"], rel["predicate"], rel["object"],
            weight=float(rel["amp"]), modifiers={"priority": int(rel["priority"])}, source=wt,
        ))
    for idx, c in enumerate(ruleset["cards"]):
        records.append(make_effect_card(
            c["id"], c["id"], wt, ("medicine" if c["is_med"] else "skill"),
            target_filter={"side": c["target_side"], "count": int(c["target_count"])},
            primary_multiplier=float(c["power_pct"]),
            secondary_multiplier=float(c["heal_pct"] if c["heal_pct"] > 0 else c["shield_pct"]),
            costs={"mp": float(c["mp_cost"]), "cooldown": int(c["cooldown"]), "rage": float(c["rage_cost"])},
            restrictions={
                "card_idx": idx, "archetype": c["archetype"], "tag": c["tag"], "def_ignore": float(c["def_ignore"]),
                "shield_pierce": float(c["shield_pierce"]), "speed_mod": float(c["speed_mod"]),
                "is_med": bool(c["is_med"]), "ignores_med_decay": bool(c["ignores_med_decay"]),
                "heal_pct": float(c["heal_pct"]), "shield_pct": float(c["shield_pct"]),
            },
            tags=(c["tag"], c["archetype"]), source=wt,
        ))
    for idx, a in enumerate(ruleset["archetypes"]):
        for attr_k, attr_v, vtype in (
            ("max_hp", a["max_hp"], "float"), ("max_mp", a["max_mp"], "float"),
            ("atk", a["atk"], "float"), ("def", a["def"], "float"), ("spd", a["spd"], "float"),
            ("is_pet", a["is_pet"], "bool"), ("arch_idx", idx, "int"),
            ("card_indices", ",".join(str(x) for x in a["card_indices"]), "str"),
        ):
            records.append(make_entity_attr(
                "%s.%s" % (a["id"], attr_k), a["id"], attr_k, attr_v, value_type=vtype,
                tags=tuple(a["innate_tags"]), source=wt,
            ))
    res = bulk_insert_records(new_kb_state(), records, operation_id="%s-init" % wt)
    assert res["ok"], "KB v2 bulk insert failed: %s" % res
    return res["state"]


def kb_v2_to_ruleset(kb_state, seed=0):
    """Reconstruct executable ruleset directly from a Typed Rule-KB v2 state."""
    g_recs = active_records(kb_state, kind="global_rule")
    if not g_recs:
        raise ValueError("KB state missing combat_global rule")
    gp = dict(g_recs[0]["payload"]["table"])
    wt = g_recs[0]["record_id"].split(".rule.")[0]
    scale = gp.pop("scale")
    side_units = int(gp.pop("side_units"))
    heroes_ps = int(gp.pop("heroes_per_side"))
    pets_ps = int(gp.pop("pets_per_side"))

    relations, counter_map, pierce_map, immune_map = [], {}, {}, {}
    for rec in active_records(kb_state, kind="relation_edge"):
        p = rec["payload"]
        s, pred, o, amp = p["subject"], p["relation"], p["object"], float(p["weight"])
        prio = int(p.get("modifiers", {}).get("priority", 1))
        relations.append({"id": rec["record_id"], "subject": s, "predicate": pred, "object": o,
                          "amp": amp, "priority": prio})
        if pred == "counters":
            counter_map.setdefault(s, {})[o] = amp
        elif pred == "pierces":
            pierce_map.setdefault(s, set()).add(o)
        elif pred == "immune_to":
            immune_map.setdefault(s, set()).add(o)

    c_recs = sorted(active_records(kb_state, kind="effect_card"),
                    key=lambda r: int(r["payload"]["restrictions"]["card_idx"]))
    cards = []
    for rec in c_recs:
        p = rec["payload"]
        rst, cst, tf = p["restrictions"], p["costs"], p["target_filter"]
        cards.append({
            "id": rec["record_id"], "archetype": rst["archetype"],
            "target_side": tf["side"], "tag": rst["tag"],
            "power_pct": float(p["primary_multiplier"]),
            "heal_pct": float(rst["heal_pct"]), "shield_pct": float(rst["shield_pct"]),
            "target_count": int(tf["count"]), "mp_cost": float(cst["mp"]),
            "cooldown": int(cst["cooldown"]), "def_ignore": float(rst["def_ignore"]),
            "shield_pierce": float(rst["shield_pierce"]), "speed_mod": float(rst["speed_mod"]),
            "is_med": bool(rst["is_med"]), "rage_cost": float(cst["rage"]),
            "ignores_med_decay": bool(rst["ignores_med_decay"]),
        })

    by_ent = {}
    for rec in active_records(kb_state, kind="entity_attr"):
        p = rec["payload"]
        ent = by_ent.setdefault(p["entity"], {"id": p["entity"], "innate_tags": list(p["tags"])})
        ent[p["attr"]] = p["value"]
    archetypes = []
    for ent in sorted(by_ent.values(), key=lambda x: int(x["arch_idx"])):
        c_idx = [int(x) for x in str(ent["card_indices"]).split(",") if x]
        archetypes.append({
            "id": ent["id"], "is_pet": bool(ent["is_pet"]),
            "max_hp": float(ent["max_hp"]), "max_mp": float(ent["max_mp"]),
            "atk": float(ent["atk"]), "def": float(ent["def"]), "spd": float(ent["spd"]),
            "innate_tags": list(ent["innate_tags"]), "card_indices": c_idx,
        })

    tags = sorted({t for a in archetypes for t in a["innate_tags"]} | {c["tag"] for c in cards})
    return {
        "seed": int(seed), "world_tag": wt, "scale": scale,
        "side_units": side_units, "heroes_per_side": heroes_ps, "pets_per_side": pets_ps,
        "tags": tags, "relations": relations,
        "counter_map": counter_map, "pierce_map": pierce_map, "immune_map": immune_map,
        "global_rules": gp, "cards": cards, "archetypes": archetypes,
    }


def extract_ruleset_symbols(ruleset):
    """Return all symbol strings (IDs, tags, relation names) for zero-leakage audit."""
    syms = set(ruleset["tags"])
    for rel in ruleset["relations"]:
        syms.update((rel["id"], rel["subject"], rel["object"]))
    for c in ruleset["cards"]:
        syms.update((c["id"], c["tag"]))
    for a in ruleset["archetypes"]:
        syms.add(a["id"])
        syms.update(a["innate_tags"])
    return syms
