"""Pure-functional TOML extractors for Xianmeng artifacts, enlightenment,
medicines, formations, equipment, and gems.

Zero classes; strictly <= 400 lines.
"""

from dynareason.kb_schema import (
    make_effect_card, make_entity_attr, make_global_rule, make_relation_edge,
)

_GRADES = ("wu", "ding", "bing", "yi", "jia")
_TARGET_MAP = {
    "enemy_single": ("enemy", "single"), "enemy_multi": ("enemy", "multi"),
    "enemy_all": ("enemy", "all"), "ally_single": ("ally", "single"),
    "ally_multi": ("ally", "multi"), "ally_all": ("ally", "all"),
    "ally_dead_single": ("ally", "single"), "self": ("self", "single"),
}


def extract_artifacts(data, source="artifacts.toml", valid_time=0):
    """Extract artifact global limits, grade recharge curve, and all 24 artifacts."""
    records = [
        make_global_rule(
            "rule.artifacts.limits", "artifact_limits", "enum_map", "artifacts",
            {
                "max_equipped": int(data["max_equipped"]),
                "max_charges": int(data["max_charges"]),
                "pvp_charge_cost_per_cast": int(data["pvp_charge_cost_per_cast"]),
                "pve_charge_cost_per_cast": int(data["pve_charge_cost_per_cast"]),
            },
            source=source, valid_time=valid_time,
        ),
        make_global_rule(
            "rule.artifacts.recharge_by_grade", "artifact_recharge_by_grade",
            "enum_map", "artifacts", dict(data["recharge_by_grade"]),
            source=source, valid_time=valid_time,
        ),
    ]
    for art in data["artifacts"]:
        aid = art["id"]
        side, scope = _TARGET_MAP.get(art["target"], ("ally", "all"))
        rage = int(art["rage_cost"])
        cond = {"op": "cmp", "lhs": "caster.rage", "cmp": "ge", "rhs": rage} if rage > 0 else None
        params = {
            "name": art["name"], "tactic_role": art["tactic_role"],
            "category": art["category"], "effect_key": art["effect_key"],
            "power_pct": float(art["power_pct"]), "duration_turns": int(art["duration_turns"]),
            "speed_factor": float(art["speed_factor"]),
            "min_grade": art["min_grade"], "max_grade": art["max_grade"],
            "asset_id": art["asset_id"],
            "source_maps": tuple(art.get("source_maps", ())),
            "source_activities": tuple(art.get("source_activities", ())),
        }
        records.append(make_effect_card(
            "card.artifact.%s" % aid, aid, "artifact:" + aid, "artifact", trigger="active",
            target_filter={"side": side, "scope": scope, "count": 5 if scope == "all" else 1},
            condition=cond,
            primary_multiplier=round(float(art["power_pct"]) / 100.0, 6),
            effects=({"kind": "custom", "params": params},),
            costs={"rage": float(rage), "speed_factor": float(art["speed_factor"])},
            restrictions={"min_grade": art["min_grade"], "max_grade": art["max_grade"],
                          "duration_turns": int(art["duration_turns"])},
            tags=(art["category"], art["effect_key"]),
            source=source, valid_time=valid_time,
        ))
    return tuple(records)


def extract_enlightenment(data, source="enlightenment.toml", valid_time=0):
    """Extract all 4 enlightenment schools, 5-grade ranges, and 2/4/6 resonances."""
    records = [
        make_global_rule(
            "rule.enlightenment.meta", "enlightenment_meta", "enum_map", "enlightenment",
            {"stone_asset_id": data["stone_asset_id"]}, source=source, valid_time=valid_time,
        ),
    ]
    for sch in data["schools"]:
        sid = sch["school"]
        ent = "enlightenment:" + sid
        for field in ("id", "name", "primary_stat"):
            records.append(make_entity_attr(
                "enlighten.%s.%s" % (sid, field), ent, field, sch[field],
                "str", source=source, valid_time=valid_time,
            ))
        for list_field in ("source_maps", "source_activities"):
            vals = sch.get(list_field, ())
            records.append(make_entity_attr(
                "enlighten.%s.%s" % (sid, list_field), ent, list_field,
                ",".join(vals) if vals else "none", "str", tags=tuple(vals),
                source=source, valid_time=valid_time,
            ))
        for grade in _GRADES:
            rng = sch["ranges"][grade]
            records.append(make_entity_attr(
                "enlighten.%s.range.%s.min" % (sid, grade), ent, "range_%s_min" % grade,
                int(rng["min"]), "int", sch["primary_stat"], source=source, valid_time=valid_time,
            ))
            records.append(make_entity_attr(
                "enlighten.%s.range.%s.max" % (sid, grade), ent, "range_%s_max" % grade,
                int(rng["max"]), "int", sch["primary_stat"], source=source, valid_time=valid_time,
            ))
        for res in sch["resonances"]:
            pcs = int(res["pieces"])
            records.append(make_effect_card(
                "card.enlighten.%s.res_%d" % (sid, pcs), "%s_res_%d" % (sid, pcs),
                ent, "enlightenment", trigger="passive",
                target_filter={"side": "self", "scope": "single", "count": 1},
                condition={"op": "cmp", "lhs": "caster.enlighten_%s_pieces" % sid,
                           "cmp": "ge", "rhs": pcs},
                primary_multiplier=float(res["bonus_value"]),
                effects=({"kind": "modify_attr", "params": {
                    "pieces": pcs, "stat": res["stat"], "bonus_value": int(res["bonus_value"]),
                }},),
                restrictions={"pieces": pcs}, tags=(sid, res["stat"]),
                source=source, valid_time=valid_time,
            ))
    return tuple(records)


def extract_medicines(data, source="medicines.toml", valid_time=0):
    """Extract stepped medicine-resistance curve and all 9 medicine cards."""
    ladder = [round(float(x) / 100.0, 6) for x in data["same_turn_reduction_pct"]]
    records = [
        make_global_rule(
            "rule.medicines.resistance_ladder", "medicine_resistance_ladder",
            "piecewise_table", "medicine_resistance",
            {"breakpoints": list(range(len(ladder))), "values": ladder},
            description="Same-turn stepped medicine resistance attenuation curve",
            source=source, valid_time=valid_time,
        ),
        make_global_rule(
            "rule.medicines.limits", "medicine_limits", "enum_map", "medicine_resistance",
            {
                "max_uses_per_battle": int(data["max_per_battle"]),
                "same_turn_free_uses": int(data["same_turn_free_uses"]),
            },
            source=source, valid_time=valid_time,
        ),
    ]
    for med in data["medicines"]:
        mid = med["id"]
        eff_kind = "revive" if med["can_revive"] else (
            "dispel" if "cleanse" in med["category"] else (
                "mana" if "mp" in med["category"] else "heal"
            )
        )
        params = {
            "name": med["name"], "category": med["category"], "grade": med["grade"],
            "base_value": int(med["base_value"]), "can_revive": bool(med["can_revive"]),
            "asset_id": med["asset_id"],
            "source_maps": tuple(med.get("source_maps", ())),
            "source_activities": tuple(med.get("source_activities", ())),
        }
        records.append(make_effect_card(
            "card.medicine.%s" % mid, mid, "medicine:" + mid, "medicine", trigger="active",
            target_filter={"side": "ally", "scope": "single", "count": 1,
                           "tags": ("dead",) if med["can_revive"] else ("alive",)},
            condition={"op": "cmp", "lhs": "caster.medicine_uses",
                       "cmp": "lt", "rhs": int(data["max_per_battle"])},
            primary_multiplier=float(med["base_value"]),
            effects=({"kind": eff_kind, "params": params},),
            restrictions={"grade": med["grade"], "can_revive": bool(med["can_revive"])},
            tags=(med["category"], med["grade"]),
            source=source, valid_time=valid_time,
        ))
    return tuple(records)


def extract_formations(data, source="party_formation.toml", valid_time=0):
    """Extract formation runtime rules, 5 effects, 6 presets, and trade-off edges."""
    scalar_keys = (
        "max_party_size", "grid_cols", "grid_rows", "trail_capacity",
        "follow_step_gap", "disconnect_grace_secs", "speed_jitter_pct",
        "row_spacing", "pet_forward_offset", "default_effect",
        "default_preset_id", "allow_duplicate_effects", "applies_to_pets",
    )
    records = [
        make_global_rule(
            "rule.formation.constants", "formation_constants", "enum_map", "formation",
            {k: data[k] for k in scalar_keys}, source=source, valid_time=valid_time,
        ),
    ]
    effects_list = data["effects"]
    matrix = {}
    for ef in effects_list:
        fid = ef["id"]
        ent = "formation:" + fid
        records.append(make_effect_card(
            "card.formation.%s" % fid, fid, ent, "formation", trigger="passive",
            target_filter={"side": "ally", "scope": "all", "count": int(data["max_party_size"])},
            primary_multiplier=round(1.0 + float(ef["dmg_dealt_pct"]) / 100.0, 6),
            secondary_multiplier=round(1.0 + float(ef["spd_pct"]) / 100.0, 6),
            effects=({"kind": "modify_attr", "params": {
                "name": ef["name"], "short_tag": ef["short_tag"],
                "color_hex": ef["color_hex"], "description": ef["description"],
                "dmg_dealt_pct": int(ef["dmg_dealt_pct"]),
                "dmg_taken_pct": int(ef["dmg_taken_pct"]),
                "spd_pct": int(ef["spd_pct"]), "hp_pct": int(ef["hp_pct"]),
            }},),
            restrictions={"applies_to_pets": bool(data["applies_to_pets"])},
            tags=("formation", fid), source=source, valid_time=valid_time,
        ))
        matrix[ent] = {
            "formation:" + other["id"]: round(
                (float(ef["dmg_dealt_pct"]) + float(other["dmg_taken_pct"])
                 + 0.5 * (float(ef["spd_pct"]) - float(other["spd_pct"]))) / 100.0, 6
            )
            for other in effects_list
        }
    records.append(make_global_rule(
        "rule.formation.advantage_matrix", "formation_advantage_matrix", "matrix",
        "formation", matrix, description="Pairwise net damage+speed advantage matrix",
        source=source, valid_time=valid_time,
    ))
    for preset in data["presets"]:
        pos_encoded = tuple("%d,%d" % (int(p["col"]), int(p["row"])) for p in preset["positions"])
        records.append(make_global_rule(
            "rule.formation.preset.%s" % preset["id"], "preset_" + preset["id"],
            "enum_map", "formation",
            {"id": preset["id"], "name": preset["name"],
             "description": preset["description"], "positions": pos_encoded},
            source=source, valid_time=valid_time,
        ))
    return tuple(records)


def extract_equipment_and_gems(equip_data, gems_data, include_v30=True, valid_time=0, v30_time=None):
    v30_vt = valid_time if v30_time is None else v30_time
    """Extract equipment 6 slots (5 grades), 10 affixes, 10 materials, burn & gems/potential."""
    burn = dict(equip_data["burn_rules"])
    if not include_v30:
        burn["burn_stat_bonus_pct"] = 0.0
    records = [
        make_global_rule(
            "rule.equip.craft_rules", "equip_craft_rules", "enum_map", "equipment",
            dict(equip_data["craft_rules"], no_equip_level=bool(equip_data["no_equip_level"])),
            source="equipment.toml", valid_time=valid_time,
        ),
        make_global_rule(
            "rule.equip.grade_affix_counts", "equip_grade_affix_counts", "enum_map",
            "equipment", dict(equip_data["grade_affix_counts"]),
            source="equipment.toml", valid_time=valid_time,
        ),
        make_global_rule(
            "rule.equip.burn_rules", "equip_burn_rules", "enum_map", "soul_burn",
            burn, description="Equipment soul-burn +10% stat bonus and renewal elixir rule",
            source="equipment.toml", valid_time=v30_vt if include_v30 else valid_time,
        ),
        make_global_rule(
            "rule.gems.limits", "gems_limits", "enum_map", "gems",
            {
                "max_safe_level": int(gems_data["max_safe_level"]),
                "max_potential_level": int(gems_data["max_potential_level"]),
                "synth_ratio": int(gems_data["synth_ratio"]),
                "tradable_min_level": int(gems_data["tradable_min_level"]),
            },
            source="gems.toml", valid_time=valid_time,
        ),
        make_global_rule(
            "rule.gems.potential_bonus", "gems_potential_bonus", "piecewise_table", "potential",
            {
                "breakpoints": [int(r["gem_level"]) for r in gems_data["potential_bonus_pct_by_level"]],
                "values": [float(r["extra_main_stat_pct"]) for r in gems_data["potential_bonus_pct_by_level"]],
            },
            description="Potential Lv7-10 extra main stat percentage curve",
            source="gems.toml", valid_time=valid_time,
        ),
        make_global_rule(
            "rule.gems.spirit_anchor_jade", "spirit_anchor_jade", "enum_map", "potential",
            dict(gems_data["spirit_anchor_jade"]), source="gems.toml", valid_time=valid_time,
        ),
    ]
    grades_to_use = _GRADES if include_v30 else ("ding", "bing", "yi", "jia")
    for slot in equip_data["slots"]:
        sid = slot["slot"]
        ent = "equip_slot:" + sid
        for field in ("name", "asset_id", "primary_stat", "secondary_stat"):
            records.append(make_entity_attr(
                "equip.%s.%s" % (sid, field), ent, field, slot[field], "str",
                source="equipment.toml", valid_time=valid_time,
            ))
        for kind_key, prefix in (("primary_ranges", "primary"), ("secondary_ranges", "secondary")):
            stat_unit = slot[prefix + "_stat"]
            for g in grades_to_use:
                rng = slot[kind_key][g]
                records.append(make_entity_attr(
                    "equip.%s.%s.%s.min" % (sid, prefix, g), ent, "%s_%s_min" % (prefix, g),
                    int(rng["min"]), "int", stat_unit, source="equipment.toml", valid_time=valid_time,
                ))
                records.append(make_entity_attr(
                    "equip.%s.%s.%s.max" % (sid, prefix, g), ent, "%s_%s_max" % (prefix, g),
                    int(rng["max"]), "int", stat_unit, source="equipment.toml", valid_time=valid_time,
                ))
    for afx in equip_data["affix_pool"]:
        aid = afx["id"]
        ent = "affix:" + aid
        records.append(make_entity_attr(
            "affix.%s.name" % aid, ent, "name", afx["name"], "str",
            source="equipment.toml", valid_time=valid_time,
        ))
        records.append(make_entity_attr(
            "affix.%s.stat" % aid, ent, "stat", afx["stat"], "str",
            source="equipment.toml", valid_time=valid_time,
        ))
        for g in grades_to_use:
            rng = afx["ranges"][g]
            records.append(make_entity_attr(
                "affix.%s.%s.min" % (aid, g), ent, "range_%s_min" % g, int(rng["min"]),
                "int", afx["stat"], source="equipment.toml", valid_time=v30_vt if g == "wu" else valid_time,
            ))
            records.append(make_entity_attr(
                "affix.%s.%s.max" % (aid, g), ent, "range_%s_max" % g, int(rng["max"]),
                "int", afx["stat"], source="equipment.toml", valid_time=v30_vt if g == "wu" else valid_time,
            ))
    for mat in equip_data["crafting_materials"]:
        mid = mat["id"]
        ent = "material:" + mid
        for field in ("name", "description"):
            records.append(make_entity_attr(
                "mat.%s.%s" % (mid, field), ent, field, mat[field], "str",
                tags=tuple(mat.get("source_maps", ())) + tuple(mat.get("source_activities", ())),
                source="equipment.toml", valid_time=valid_time,
            ))
    for gem in gems_data["gems"]:
        gk = gem["kind"]
        ent = "gem:" + gk
        for field in ("id", "name", "stat", "asset_id"):
            records.append(make_entity_attr(
                "gem.%s.%s" % (gk, field), ent, field, gem[field], "str",
                tags=tuple(gem.get("allowed_slots", ())), source="gems.toml", valid_time=valid_time,
            ))
        records.append(make_entity_attr(
            "gem.%s.value_per_level" % gk, ent, "value_per_level", int(gem["value_per_level"]),
            "int", gem["stat"], tags=tuple(gem.get("allowed_slots", ())),
            source="gems.toml", valid_time=valid_time,
        ))
        for slot_name in gem["allowed_slots"]:
            records.append(make_relation_edge(
                "edge.gem_slot.%s.%s" % (gk, slot_name), ent, "synergizes_with",
                "equip_slot:" + slot_name, source="gems.toml", valid_time=valid_time,
            ))
    return tuple(records)
