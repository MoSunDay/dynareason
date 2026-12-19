"""Compile XianArena BalancePatch (TOML/JSON) into Typed Rule-KB v2 Overlay Patches.

Pure functional module (zero classes). Mirrors crates/xianarena/src/balance/patch.rs
across all 9 patch sections: equipment_slots, affixes, gems, potential_levels,
enlightenments, hero_skills, pet_skills, artifacts, and pets.
"""

import copy
import json
import os
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from dynareason.kb_diff import make_overlay_patch
from dynareason.kb_replay import get_record

_GRADES = ("wu", "ding", "bing", "yi", "jia")
_GRADE_ALIAS = {
    "wu": "wu", "Wu": "wu", "ding": "ding", "Ding": "ding",
    "bing": "bing", "Bing": "bing", "yi": "yi", "Yi": "yi",
    "jia": "jia", "Jia": "jia",
}


def load_balance_patch(path_or_dict):
    """Load a XianArena BalancePatch from a dict, .toml file, or .json file."""
    if isinstance(path_or_dict, dict):
        return copy.deepcopy(path_or_dict)
    path = str(path_or_dict)
    with open(path, "rb") as handle:
        raw = handle.read()
    if path.lower().endswith(".json"):
        return json.loads(raw.decode("utf-8"))
    return tomllib.loads(raw.decode("utf-8"))


def _scale_int_pair(min_val, max_val, mult=None, add=None):
    m = 1.0 if mult is None else float(mult)
    a = 0 if add is None else int(add)
    n_min = max(1, int(round(min_val * m)) + a)
    n_max = max(n_min, int(round(max_val * m)) + a)
    return n_min, n_max


def _bump_attr(base_state, rid, new_val, valid_time, source):
    rec = get_record(base_state, rid)
    if rec is None:
        raise KeyError("BalancePatch target record not found: %s" % rid)
    nxt = copy.deepcopy(rec)
    nxt["payload"]["value"] = new_val
    nxt["valid_time"] = valid_time
    nxt["source"] = source
    return {"action": "upsert", "record": nxt}


def _scale_grade_attrs(base_state, prefix_fmt, grade, mult, add, valid_time, source, ops):
    grades = (_GRADE_ALIAS[grade],) if grade is not None else _GRADES
    for g in grades:
        rid_min = prefix_fmt % (g, "min")
        rid_max = prefix_fmt % (g, "max")
        r_min = get_record(base_state, rid_min)
        r_max = get_record(base_state, rid_max)
        if r_min is None or r_max is None:
            if grade is None and g == "wu":
                continue
            raise KeyError("BalancePatch grade range not found: %s" % rid_min)
        n_min, n_max = _scale_int_pair(
            r_min["payload"]["value"], r_max["payload"]["value"], mult, add
        )
        ops[rid_min] = _bump_attr(base_state, rid_min, n_min, valid_time, source)
        ops[rid_max] = _bump_attr(base_state, rid_max, n_max, valid_time, source)


def _patch_skill_card(base_state, rid, sp, valid_time, source):
    rec = get_record(base_state, rid)
    if rec is None:
        return None
    nxt = copy.deepcopy(rec)
    eff0 = nxt["payload"]["effects"][0]["params"]
    pow_pct = float(eff0.get("power_pct", nxt["payload"]["primary_multiplier"] * 100.0))
    if sp.get("power_pct") is not None:
        pow_pct = max(0.0, float(sp["power_pct"]))
    if sp.get("power_mult") is not None:
        pow_pct = max(0.0, pow_pct * float(sp["power_mult"]))
    eff0["power_pct"] = round(pow_pct, 6)
    nxt["payload"]["primary_multiplier"] = round(pow_pct / 100.0, 6)
    if sp.get("mp_cost") is not None:
        mp = int(sp["mp_cost"])
        nxt["payload"]["costs"]["mp"] = float(mp)
    if sp.get("speed_factor") is not None:
        sf = max(0.1, float(sp["speed_factor"]))
        eff0["speed_factor"] = sf
        nxt["payload"]["costs"]["speed_factor"] = sf
    if sp.get("ignore_def_pct") is not None:
        ig = min(100.0, max(0.0, float(sp["ignore_def_pct"])))
        eff0["ignore_def_pct"] = ig
        nxt["payload"]["secondary_multiplier"] = round(ig / 100.0, 6)
    nxt["valid_time"] = valid_time
    nxt["source"] = source
    return {"action": "upsert", "record": nxt}


def compile_balance_patch_to_overlay(base_state, patch_or_path, valid_time=100):
    """Compile a XianArena BalancePatch into an atomic KB v2 Overlay Patch."""
    patch = load_balance_patch(patch_or_path)
    patch_id = str(patch.get("id") or "balance_patch")
    source = "balance_patch:" + patch_id
    ops = {}

    for ep in patch.get("equipment_slots", ()):
        slot = str(ep["slot"]).lower()
        if ep.get("primary_mult") is not None or ep.get("primary_add") is not None:
            _scale_grade_attrs(
                base_state, "equip.%s.primary.%%s.%%s" % slot,
                ep.get("grade"), ep.get("primary_mult"), ep.get("primary_add"),
                valid_time, source, ops,
            )
        if ep.get("secondary_mult") is not None or ep.get("secondary_add") is not None:
            _scale_grade_attrs(
                base_state, "equip.%s.secondary.%%s.%%s" % slot,
                ep.get("grade"), ep.get("secondary_mult"), ep.get("secondary_add"),
                valid_time, source, ops,
            )

    for ap in patch.get("affixes", ()):
        _scale_grade_attrs(
            base_state, "affix.%s.%%s.%%s" % ap["affix_id"],
            ap.get("grade"), ap.get("mult"), ap.get("add"),
            valid_time, source, ops,
        )

    for gp in patch.get("gems", ()):
        gk = str(gp["kind"]).lower()
        rid = "gem.%s.value_per_level" % gk
        rec = get_record(base_state, rid)
        if rec is None:
            raise KeyError("BalancePatch gem not found: %s" % gk)
        val = float(gp["value_per_level"]) if gp.get("value_per_level") is not None else float(rec["payload"]["value"])
        if gp.get("value_mult") is not None:
            val *= float(gp["value_mult"])
        if gp.get("value_add") is not None:
            val += float(gp["value_add"])
        ops[rid] = _bump_attr(base_state, rid, max(1, int(round(val))), valid_time, source)

    pot_patches = patch.get("potential_levels", ())
    if pot_patches:
        rid = "rule.gems.potential_bonus"
        rec = get_record(base_state, rid)
        if rec is None:
            raise KeyError("BalancePatch target rule not found: %s" % rid)
        nxt = copy.deepcopy(rec)
        bps = list(nxt["payload"]["table"]["breakpoints"])
        vals = list(nxt["payload"]["table"]["values"])
        for pp in pot_patches:
            lv = int(pp["gem_level"])
            if lv not in bps:
                raise KeyError("BalancePatch potential_level not found: %d" % lv)
            vals[bps.index(lv)] = max(0.0, float(pp["extra_main_stat_pct"]))
        nxt["payload"]["table"] = {"breakpoints": bps, "values": vals}
        nxt["valid_time"] = valid_time
        nxt["source"] = source
        ops[rid] = {"action": "upsert", "record": nxt}

    for enp in patch.get("enlightenments", ()):
        sch = str(enp["school"]).lower()
        if enp.get("range_mult") is not None:
            _scale_grade_attrs(
                base_state, "enlighten.%s.range.%%s.%%s" % sch,
                None, enp["range_mult"], None, valid_time, source, ops,
            )
        for pcs, key in ((2, "resonance_2_val"), (4, "resonance_4_val"), (6, "resonance_6_val")):
            if enp.get(key) is not None:
                rid = "card.enlighten.%s.res_%d" % (sch, pcs)
                rec = get_record(base_state, rid)
                if rec is None:
                    raise KeyError("BalancePatch enlightenment resonance not found: %s" % rid)
                nxt = copy.deepcopy(rec)
                val = int(enp[key])
                nxt["payload"]["primary_multiplier"] = float(val)
                nxt["payload"]["effects"][0]["params"]["bonus_value"] = val
                nxt["valid_time"] = valid_time
                nxt["source"] = source
                ops[rid] = {"action": "upsert", "record": nxt}

    for sp in patch.get("hero_skills", ()):
        rid = "card.hero_skill.%s" % sp["skill_id"]
        op = _patch_skill_card(base_state, rid, sp, valid_time, source)
        if op is None:
            raise KeyError("BalancePatch hero_skill not found: %s" % sp["skill_id"])
        ops[rid] = op

    for sp in patch.get("pet_skills", ()):
        sid = sp["skill_id"]
        matched = None
        for prefix in ("card.pet_active.", "card.pet_general.", "card.pet_special."):
            rid = prefix + sid
            op = _patch_skill_card(base_state, rid, sp, valid_time, source)
            if op is not None:
                matched = (rid, op)
                break
        if matched is None:
            raise KeyError("BalancePatch pet_skill not found: %s" % sid)
        ops[matched[0]] = matched[1]

    for ap in patch.get("artifacts", ()):
        rid = "card.artifact.%s" % ap["artifact_id"]
        rec = get_record(base_state, rid)
        if rec is None:
            raise KeyError("BalancePatch artifact not found: %s" % ap["artifact_id"])
        nxt = copy.deepcopy(rec)
        eff0 = nxt["payload"]["effects"][0]["params"]
        pow_pct = float(eff0["power_pct"])
        if ap.get("power_pct") is not None:
            pow_pct = max(0.0, float(ap["power_pct"]))
        if ap.get("power_mult") is not None:
            pow_pct = max(0.0, pow_pct * float(ap["power_mult"]))
        eff0["power_pct"] = round(pow_pct, 6)
        nxt["payload"]["primary_multiplier"] = round(pow_pct / 100.0, 6)
        if ap.get("rage_cost") is not None:
            rage = int(ap["rage_cost"])
            nxt["payload"]["costs"]["rage"] = float(rage)
            nxt["payload"]["condition"] = (
                {"op": "cmp", "lhs": "caster.rage", "cmp": "ge", "rhs": rage} if rage > 0 else None
            )
        nxt["valid_time"] = valid_time
        nxt["source"] = source
        ops[rid] = {"action": "upsert", "record": nxt}

    for pp in patch.get("pets", ()):
        aid = pp["archetype_id"]
        for stat in ("hp", "mp", "patk", "pdef", "matk", "mdef", "spd"):
            key = stat + "_mult"
            if pp.get(key) is not None:
                rid = "pet.%s.mult.%s" % (aid, stat)
                rec = get_record(base_state, rid)
                if rec is None:
                    raise KeyError("BalancePatch pet multiplier not found: %s" % rid)
                new_val = round(float(rec["payload"]["value"]) * float(pp[key]), 6)
                ops[rid] = _bump_attr(base_state, rid, new_val, valid_time, source)

    return make_overlay_patch(
        patch_id,
        [ops[k] for k in sorted(ops)],
        metadata={"name": patch.get("name", patch_id), "description": patch.get("description", "")},
    )
