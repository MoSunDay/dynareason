"""Pure-functional TOML extractors for Xianmeng classes, pets, and pet skills.

Zero classes; strictly <= 400 lines. Losslessly encodes every class, passive,
active skill, talent, pet archetype, general pet skill (38 low/high pairs),
special pet skill (10), and semantic counter-chain relation edge into KB v2.
"""

from dynareason.kb_schema import (
    make_effect_card, make_entity_attr, make_global_rule, make_relation_edge,
)

_TARGET_MAP = {
    "enemy_single": ("enemy", "single"),
    "enemy_multi": ("enemy", "multi"),
    "enemy_all": ("enemy", "all"),
    "ally_single": ("ally", "single"),
    "ally_multi": ("ally", "multi"),
    "ally_all": ("ally", "all"),
    "ally_dead_single": ("ally", "single"),
    "self": ("self", "single"),
}

_KIND_TO_EFFECT = {
    "phys_single": "damage", "phys_multi": "damage", "phys_aoe": "damage",
    "magic_single": "damage", "magic_multi": "damage", "magic_aoe": "damage",
    "heal": "heal", "revive": "revive", "cleanse": "dispel",
    "seal": "apply_status", "buff": "apply_status", "debuff": "apply_status",
    "shield": "shield", "utility": "custom",
}

_COUNTER_TAG_RULES = (
    ("anti_revive", "blessed_revive", "counters"),
    ("anti_revive", "survive_one_hp", "counters"),
    ("anti_ghost", "undying_ghost", "counters"),
    ("anti_stealth", "stealth", "counters"),
    ("anti_counter", "counter", "counters"),
    ("anti_thorns", "thorns", "counters"),
    ("anti_crit", "crit_up", "counters"),
    ("anti_might", "phys_offense", "counters"),
    ("break_combo", "combo", "blocks"),
    ("medicine_resistance_bypass", "medicine_resistance", "ignores"),
)


def _target_filter(target_str, max_targets=1):
    side, scope = _TARGET_MAP.get(target_str, ("enemy", "single"))
    tags = ("dead",) if "dead" in str(target_str) else ("alive",)
    return {"side": side, "scope": scope, "count": int(max_targets), "tags": tags}


def _skill_condition(mp_cost=0, required_talent=None):
    clauses = []
    if mp_cost and mp_cost > 0:
        clauses.append({"op": "cmp", "lhs": "caster.mp", "cmp": "ge", "rhs": int(mp_cost)})
    if required_talent:
        clauses.append({"op": "has_tag", "target": "caster", "value": "talent:" + required_talent})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"op": "and", "args": clauses}


def _build_active_effects(sk):
    kind = sk.get("kind", "utility")
    eff_kind = _KIND_TO_EFFECT.get(kind, "custom")
    params = {
        "skill_kind": kind,
        "hits": int(sk.get("hits", 1)),
        "power_pct": float(sk.get("power_pct", 0.0)),
        "speed_factor": float(sk.get("speed_factor", 1.0)),
        "ignore_def_pct": float(sk.get("ignore_def_pct", 0.0)),
    }
    if sk.get("name"):
        params["name"] = sk["name"]
    if sk.get("description"):
        params["description"] = sk["description"]
    if sk.get("vfx_asset_id"):
        params["vfx_asset_id"] = sk["vfx_asset_id"]
    effects = [{"kind": eff_kind, "params": params}]
    status = sk.get("status_effect")
    if status and status != "none":
        effects.append({
            "kind": "apply_status",
            "params": {"status": status, "turns": int(sk.get("status_turns", 0))},
        })
    return tuple(effects)


def extract_classes(data, source="classes.toml", valid_time=0):
    """Extract all 4 classes, base stat constants, passives, 24 skills, and talents."""
    records = [
        make_global_rule(
            "rule.classes.base_stat_constants", "classes_base_stat_constants",
            "enum_map", "character_stats", dict(data["base_stat_constants"]),
            description="Character aptitude-to-stat conversion constants",
            source=source, valid_time=valid_time,
        ),
        make_global_rule(
            "rule.classes.defaults", "classes_defaults", "enum_map", "character_stats",
            {
                "character_base_aptitude": int(data["character_base_aptitude"]),
                "default_skill_rank": int(data["default_skill_rank"]),
                "bonus_skill_points": int(data["bonus_skill_points"]),
            },
            source=source, valid_time=valid_time,
        ),
    ]
    for cls in data["classes"]:
        cid = "class:" + cls["id"]
        for field in ("name", "role_label", "hero_asset_id"):
            records.append(make_entity_attr(
                "class.%s.%s" % (cls["id"], field), cid, field, cls[field],
                "str", source=source, valid_time=valid_time,
            ))
        for stat, weight in sorted(cls["stat_weights"].items()):
            records.append(make_entity_attr(
                "class.%s.weight.%s" % (cls["id"], stat), cid, "stat_weight_" + stat,
                float(weight), "float", "ratio", source=source, valid_time=valid_time,
            ))
        pas = cls["passive"]
        pas_params = {k: v for k, v in sorted(pas.items()) if k != "id"}
        records.append(make_effect_card(
            "card.passive.%s" % pas["id"], pas["id"], cid, "passive", trigger="passive",
            target_filter={"side": "self", "scope": "single", "count": 1},
            effects=({"kind": "modify_attr", "params": pas_params},),
            tags=(cls["id"], "class_passive"), source=source, valid_time=valid_time,
        ))
        for sk in cls["skills"]:
            mp = int(sk.get("mp_cost", 0))
            req_tal = sk.get("required_talent")
            restr = {"rest_after_use": bool(sk.get("rest_after_use", False))}
            if req_tal:
                restr["required_talent"] = req_tal
            records.append(make_effect_card(
                "card.hero_skill.%s" % sk["id"], sk["id"], cid, "skill", trigger="active",
                target_filter=_target_filter(sk["target"], sk.get("max_targets", 1)),
                condition=_skill_condition(mp, req_tal),
                primary_multiplier=round(float(sk.get("power_pct", 0.0)) / 100.0, 6),
                secondary_multiplier=round(float(sk.get("ignore_def_pct", 0.0)) / 100.0, 6),
                effects=_build_active_effects(sk),
                costs={"mp": float(mp), "speed_factor": float(sk.get("speed_factor", 1.0))},
                restrictions=restr, tags=(cls["id"], sk["kind"]),
                source=source, valid_time=valid_time,
            ))
        for tal in cls.get("talents", ()):
            t_params = {
                "name": tal["name"], "branch": tal["branch"],
                "max_rank": int(tal["max_rank"]), "description": tal["description"],
            }
            if tal.get("unlocks_skill"):
                t_params["unlocks_skill"] = tal["unlocks_skill"]
                records.append(make_relation_edge(
                    "edge.talent_unlock.%s.%s" % (tal["id"], tal["unlocks_skill"]),
                    "talent:" + tal["id"], "triggers_on", "card:" + tal["unlocks_skill"],
                    source=source, valid_time=valid_time,
                ))
            for ex in tal.get("exclusive_with", ()):
                records.append(make_relation_edge(
                    "edge.talent_excl.%s.%s" % (tal["id"], ex),
                    "talent:" + tal["id"], "blocks", "talent:" + ex,
                    source=source, valid_time=valid_time,
                ))
            records.append(make_effect_card(
                "card.talent.%s" % tal["id"], tal["id"], cid, "trait", trigger="passive",
                target_filter={"side": "self", "scope": "single", "count": 1},
                effects=({"kind": "custom", "params": t_params},),
                restrictions={"max_rank": int(tal["max_rank"]), "branch": tal["branch"]},
                tags=(cls["id"], "talent", tal["branch"]),
                source=source, valid_time=valid_time,
            ))
    return tuple(records)


def extract_pets(pets_data, offense_data, support_data, include_v30=True, valid_time=0, v30_time=None):
    v30_vt = valid_time if v30_time is None else v30_time
    """Extract pet global constants and 5 (v2.2) or 32 (v3.0) pet archetypes."""
    records = [
        make_global_rule(
            "rule.pets.stat_constants", "pet_stat_constants", "enum_map", "pet_stats",
            dict(pets_data["stat_constants"]), source="pets.toml", valid_time=valid_time,
        ),
        make_global_rule(
            "rule.pets.loadout_limits", "pet_loadout_limits", "enum_map", "pet_stats",
            {
                "max_loadout_slots": int(pets_data["max_loadout_slots"]),
                "max_battle_summons": int(pets_data["max_battle_summons"]),
                "max_ratio_vs_geared_human": float(pets_data["max_ratio_vs_geared_human"]),
                "min_archetypes": int(pets_data["min_archetypes"]),
                "burn_stat_bonus_pct": float(pets_data["burn_stat_bonus_pct"]) if include_v30 else 0.0,
                "burn_allow_jade_extension": bool(pets_data["burn_allow_jade_extension"]),
            },
            source="pets.toml", valid_time=v30_vt if include_v30 else valid_time,
        ),
        make_global_rule(
            "rule.pets.rating_formula", "pet_rating_formula", "enum_map", "pet_rating",
            dict(pets_data["rating_formula"]), source="pets.toml", valid_time=valid_time,
        ),
    ]
    sources = [("pets.toml", pets_data["archetypes"])]
    if include_v30:
        sources.append(("pets_offense.toml", offense_data["archetypes"]))
        sources.append(("pets_support.toml", support_data["archetypes"]))
    for src_name, archetypes in sources:
        pet_vt = valid_time if src_name == "pets.toml" else v30_vt
        for pet in archetypes:
            pid = "pet:" + pet["id"]
            for field in ("name", "role", "asset_id", "skeleton_family", "lore"):
                records.append(make_entity_attr(
                    "pet.%s.%s" % (pet["id"], field), pid, field, pet[field],
                    "str", source=src_name, valid_time=pet_vt,
                ))
            if pet.get("planned_asset_id"):
                records.append(make_entity_attr(
                    "pet.%s.planned_asset_id" % pet["id"], pid, "planned_asset_id",
                    pet["planned_asset_id"], "str", source=src_name, valid_time=pet_vt,
                ))
            for list_field in ("source_maps", "source_activities", "traits"):
                vals = pet.get(list_field, ())
                records.append(make_entity_attr(
                    "pet.%s.%s" % (pet["id"], list_field), pid, list_field,
                    ",".join(vals) if vals else "none", "str",
                    tags=tuple(vals), source=src_name, valid_time=pet_vt,
                ))
            for stat, rng in sorted(pet["aptitude_ranges"].items()):
                records.append(make_entity_attr(
                    "pet.%s.apt.%s.min" % (pet["id"], stat), pid, "apt_%s_min" % stat,
                    int(rng["min"]), "int", "aptitude", source=src_name, valid_time=pet_vt,
                ))
                records.append(make_entity_attr(
                    "pet.%s.apt.%s.max" % (pet["id"], stat), pid, "apt_%s_max" % stat,
                    int(rng["max"]), "int", "aptitude", source=src_name, valid_time=pet_vt,
                ))
            for stat, mult in sorted(pet["role_multipliers"].items()):
                records.append(make_entity_attr(
                    "pet.%s.mult.%s" % (pet["id"], stat), pid, "role_mult_" + stat,
                    float(mult), "float", "ratio", source=src_name, valid_time=pet_vt,
                ))
            for sk in pet.get("active_skills", ()):
                mp = int(sk.get("mp_cost", 0))
                records.append(make_effect_card(
                    "card.pet_active.%s" % sk["id"], sk["id"], pid, "pet_skill",
                    trigger="active",
                    target_filter=_target_filter(sk["target"], sk.get("max_targets", 1)),
                    condition=_skill_condition(mp),
                    primary_multiplier=round(float(sk.get("power_pct", 0.0)) / 100.0, 6),
                    secondary_multiplier=round(float(sk.get("ignore_def_pct", 0.0)) / 100.0, 6),
                    effects=_build_active_effects(sk),
                    costs={"mp": float(mp), "cooldown": float(sk.get("cooldown_turns", 0)),
                           "speed_factor": float(sk.get("speed_factor", 1.0))},
                    tags=tuple(sk.get("semantic_tags", ())) + (pet["id"], sk["kind"]),
                    source=src_name, valid_time=pet_vt,
                ))
            if include_v30:
                if pet.get("innate_special_skill"):
                    records.append(make_relation_edge(
                        "edge.pet_special.%s.%s" % (pet["id"], pet["innate_special_skill"]),
                        pid, "inherits_from", "pet_skill:" + pet["innate_special_skill"],
                        source=src_name, valid_time=pet_vt,
                    ))
                for fam in pet.get("innate_general_pool", ()):
                    records.append(make_relation_edge(
                        "edge.pet_pool.%s.%s" % (pet["id"], fam),
                        pid, "synergizes_with", "pet_family:" + fam,
                        source=src_name, valid_time=pet_vt,
                    ))
    return tuple(records)


def extract_pet_skills(general_data, special_data, valid_time=0):
    """Extract 38 general skill families (76 cards), 10 special skills, and counter chains."""
    records = [
        make_global_rule(
            "rule.pet_skills.limits", "pet_skill_limits", "enum_map", "pet_skills",
            {
                "max_skills_per_pet": int(general_data["max_skills_per_pet"]),
                "max_special_skills_per_pet": int(general_data["max_special_skills_per_pet"]),
            },
            source="pet_skills_general.toml", valid_time=valid_time,
        ),
    ]
    tag_to_entities = {}

    def _register(entity_id, tags):
        for tag in tags:
            tag_to_entities.setdefault(tag, []).append(entity_id)

    for fam in general_data["general_families"]:
        fid = fam["family_id"]
        sem_tags = tuple(fam.get("semantic_tags", ()))
        _register("pet_family:" + fid, sem_tags)
        for tier in ("low", "high"):
            spec = fam[tier]
            act = spec.get("active")
            params = {
                "family_id": fid, "tier": tier, "name": spec["name"],
                "category": fam["category"], "description": spec["description"],
                "primary_pct": float(spec.get("primary_pct", 0.0)),
                "secondary_pct": float(spec.get("secondary_pct", 0.0)),
                "chance_pct": float(spec.get("chance_pct", 100.0)),
                "turns": int(spec.get("turns", 0)),
                "vfx_asset_id": fam["vfx_asset_id"],
                "legacy_traits": tuple(fam.get("legacy_traits", ())),
            }
            effects = ({"kind": "custom", "params": params},)
            tf = {"side": "self", "scope": "single", "count": 1}
            costs = {}
            cond = None
            if act:
                tf = _target_filter(act["target"], act.get("max_targets", 1))
                mp = int(act.get("mp_cost", 0))
                cond = _skill_condition(mp)
                costs = {"mp": float(mp), "cooldown": float(act.get("cooldown_turns", 0)),
                         "speed_factor": float(act.get("speed_factor", 1.0))}
                effects = effects + _build_active_effects(act)
            records.append(make_effect_card(
                "card.pet_general.%s" % spec["id"], spec["id"], "pet_family:" + fid,
                "pet_skill", trigger=fam["trigger"], target_filter=tf, condition=cond,
                primary_multiplier=round(float(spec.get("primary_pct", 0.0)) / 100.0, 6),
                secondary_multiplier=round(float(spec.get("secondary_pct", 0.0)) / 100.0, 6),
                effects=effects, costs=costs,
                restrictions={"tier": tier, "family_id": fid},
                tags=sem_tags + (tier, fam["category"]),
                source="pet_skills_general.toml", valid_time=valid_time,
            ))
        records.append(make_relation_edge(
            "edge.tier_upgrade.%s" % fid, "pet_skill:" + fam["high"]["id"],
            "inherits_from", "pet_skill:" + fam["low"]["id"],
            weight=2.0, source="pet_skills_general.toml", valid_time=valid_time,
        ))

    for sp in special_data["special_skills"]:
        sid = sp["id"]
        sem_tags = tuple(sp.get("semantic_tags", ()))
        _register("pet_skill:" + sid, sem_tags)
        act = sp.get("active")
        params = {
            "name": sp["name"], "category": sp["category"], "description": sp["description"],
            "primary_pct": float(sp.get("primary_pct", 0.0)),
            "secondary_pct": float(sp.get("secondary_pct", 0.0)),
            "chance_pct": float(sp.get("chance_pct", 100.0)),
            "turns": int(sp.get("turns", 0)),
            "vfx_asset_id": sp["vfx_asset_id"],
            "native_archetypes": tuple(sp.get("native_archetypes", ())),
        }
        effects = ({"kind": "custom", "params": params},)
        tf = {"side": "self", "scope": "single", "count": 1}
        costs, cond = {}, None
        if act:
            tf = _target_filter(act["target"], act.get("max_targets", 1))
            mp = int(act.get("mp_cost", 0))
            cond = _skill_condition(mp)
            costs = {"mp": float(mp), "cooldown": float(act.get("cooldown_turns", 0)),
                     "speed_factor": float(act.get("speed_factor", 1.0))}
            effects = effects + _build_active_effects(act)
        records.append(make_effect_card(
            "card.pet_special.%s" % sid, sid, "pet_special:" + sid, "pet_skill",
            trigger=sp["trigger"], target_filter=tf, condition=cond,
            primary_multiplier=round(float(sp.get("primary_pct", 0.0)) / 100.0, 6),
            secondary_multiplier=round(float(sp.get("secondary_pct", 0.0)) / 100.0, 6),
            effects=effects, costs=costs,
            restrictions={"special": True, "category": sp["category"]},
            tags=sem_tags + ("special_innate",),
            source="pet_skills_special.toml", valid_time=valid_time,
        ))

    seen_edges = set()
    for src_tag, dst_tag, rel in _COUNTER_TAG_RULES:
        srcs = sorted(set(tag_to_entities.get(src_tag, ())))
        dsts = sorted(set(tag_to_entities.get(dst_tag, ())))
        if dst_tag == "medicine_resistance":
            dsts = ["rule:medicine_resistance"]
        for s_ent in srcs:
            for d_ent in dsts:
                if s_ent == d_ent:
                    continue
                key = (s_ent, rel, d_ent)
                if key in seen_edges:
                    continue
                seen_edges.add(key)
                eid = "edge.counter.%s.%s.%s" % (
                    s_ent.replace(":", "_"), rel, d_ent.replace(":", "_"),
                )
                records.append(make_relation_edge(
                    eid, s_ent, rel, d_ent, weight=1.0,
                    modifiers={"src_tag": src_tag, "dst_tag": dst_tag},
                    source="pet_skills_general.toml", valid_time=valid_time,
                ))
    return tuple(records)
