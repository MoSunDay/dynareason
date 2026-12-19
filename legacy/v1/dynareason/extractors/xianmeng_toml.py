"""Xianmeng TOML -> Typed Rule-KB v2 compiler, v2.2/v3.0 builder, and 100% coverage auditor.

Pure functional module (zero classes; strictly <= 400 lines).
"""

import argparse
import hashlib
import json
import os
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from dynareason.kb_diff import diff_states
from dynareason.kb_replay import active_records, export_kb_snapshot, get_record
from dynareason.kb_schema import canonical_json
from dynareason.kb_store import bulk_insert_records, create_kb_snapshot, new_kb_state

from dynareason.extractors.xianmeng_combat import extract_classes, extract_pet_skills, extract_pets
from dynareason.extractors.xianmeng_patch import compile_balance_patch_to_overlay, load_balance_patch
from dynareason.extractors.xianmeng_systems import (
    extract_artifacts, extract_enlightenment, extract_equipment_and_gems,
    extract_formations, extract_medicines,
)

REQUIRED_TOMLS = (
    "classes.toml", "pets.toml", "pets_offense.toml", "pets_support.toml",
    "pet_skills_general.toml", "pet_skills_special.toml", "artifacts.toml",
    "enlightenment.toml", "medicines.toml", "party_formation.toml",
    "equipment.toml", "gems.toml",
)


def load_xianmeng_tomls(data_dir):
    """Load all 12 combat/system TOML tables plus a SHA-256 source manifest."""
    tables, manifest = {}, {}
    for fname in REQUIRED_TOMLS:
        path = os.path.join(data_dir, fname)
        with open(path, "rb") as handle:
            raw = handle.read()
        manifest[fname] = hashlib.sha256(raw).hexdigest()
        tables[fname] = tomllib.loads(raw.decode("utf-8"))
    return tables, manifest


def compile_xianmeng_kb(data_dir, release="v3.0"):
    """Compile Xianmeng TOML tables into a versioned Typed Rule-KB v2 state."""
    if release not in ("v2.2", "v3.0"):
        raise ValueError("release must be v2.2 or v3.0")
    include_v30 = release == "v3.0"
    valid_time = 22
    v30_time = 30 if include_v30 else 22
    tables, manifest = load_xianmeng_tomls(data_dir)
    records = []
    records.extend(extract_classes(tables["classes.toml"], valid_time=valid_time))
    records.extend(extract_pets(
        tables["pets.toml"], tables["pets_offense.toml"], tables["pets_support.toml"],
        include_v30=include_v30, valid_time=valid_time, v30_time=v30_time,
    ))
    if include_v30:
        records.extend(extract_pet_skills(
            tables["pet_skills_general.toml"], tables["pet_skills_special.toml"],
            valid_time=v30_time,
        ))
    records.extend(extract_artifacts(tables["artifacts.toml"], valid_time=valid_time))
    records.extend(extract_enlightenment(tables["enlightenment.toml"], valid_time=valid_time))
    records.extend(extract_medicines(tables["medicines.toml"], valid_time=valid_time))
    records.extend(extract_formations(tables["party_formation.toml"], valid_time=valid_time))
    records.extend(extract_equipment_and_gems(
        tables["equipment.toml"], tables["gems.toml"],
        include_v30=include_v30, valid_time=valid_time, v30_time=v30_time,
    ))
    records = tuple(sorted(records, key=lambda r: r["record_id"]))
    st = new_kb_state()
    res = bulk_insert_records(st, records, "compile-xianmeng-" + release)
    if not res["ok"]:
        raise RuntimeError("failed to bulk-insert Xianmeng KB %s: %s" % (release, res["error"]))
    snap_res = create_kb_snapshot(res["state"], release, "snapshot-" + release)
    if not snap_res["ok"]:
        raise RuntimeError("failed to snapshot Xianmeng KB %s" % release)
    state = snap_res["state"]
    by_kind = {}
    for rec in active_records(state):
        by_kind[rec["kind"]] = by_kind.get(rec["kind"], 0) + 1
    snapshot = export_kb_snapshot(state, metadata={
        "game": "xianmeng-wendao", "release": release,
        "source_manifest": manifest, "counts_by_kind": by_kind,
    })
    return {
        "release": release, "state": state, "snapshot": snapshot,
        "records": records, "counts_by_kind": by_kind, "source_manifest": manifest,
    }


def _check_present(kb_state, expected_ids, category, missing):
    for rid in expected_ids:
        if get_record(kb_state, rid) is None:
            missing.append("%s:%s" % (category, rid))


def audit_xianmeng_coverage(data_dir, kb_state):
    """Verify 100% zero-omission coverage of every v3.0 TOML entity, skill, and rule."""
    tables, _ = load_xianmeng_tomls(data_dir)
    missing = []
    checked = {}

    # 1. Classes: 4 classes, 4 passives, 24 active skills, all talents + stat weights
    cls_ids = []
    for cls in tables["classes.toml"]["classes"]:
        cls_ids.append("class.%s.name" % cls["id"])
        cls_ids.append("card.passive.%s" % cls["passive"]["id"])
        for stat in cls["stat_weights"]:
            cls_ids.append("class.%s.weight.%s" % (cls["id"], stat))
        for sk in cls["skills"]:
            rid = "card.hero_skill.%s" % sk["id"]
            cls_ids.append(rid)
            rec = get_record(kb_state, rid)
            if rec is not None:
                eff0 = rec["payload"]["effects"][0]["params"]
                if abs(float(eff0["power_pct"]) - float(sk["power_pct"])) > 1e-4:
                    missing.append("hero_skill_power_mismatch:%s" % sk["id"])
        for tal in cls.get("talents", ()):
            cls_ids.append("card.talent.%s" % tal["id"])
    _check_present(kb_state, cls_ids, "classes", missing)
    checked["classes_items"] = len(cls_ids)

    # 2. Pets: 32 archetypes + active skills + aptitudes + multipliers
    pet_ids = []
    all_pets = (
        tables["pets.toml"]["archetypes"]
        + tables["pets_offense.toml"]["archetypes"]
        + tables["pets_support.toml"]["archetypes"]
    )
    for pet in all_pets:
        pet_ids.append("pet.%s.name" % pet["id"])
        for stat in pet["aptitude_ranges"]:
            pet_ids.append("pet.%s.apt.%s.min" % (pet["id"], stat))
            pet_ids.append("pet.%s.apt.%s.max" % (pet["id"], stat))
        for stat in pet["role_multipliers"]:
            pet_ids.append("pet.%s.mult.%s" % (pet["id"], stat))
        for sk in pet.get("active_skills", ()):
            pet_ids.append("card.pet_active.%s" % sk["id"])
    _check_present(kb_state, pet_ids, "pets", missing)
    checked["pet_archetypes"] = len(all_pets)
    checked["pet_items"] = len(pet_ids)

    # 3. Pet skills: 38 general families x 2 tiers (76) + 10 special skills
    gen_ids = [
        "card.pet_general.%s" % fam[t]["id"]
        for fam in tables["pet_skills_general.toml"]["general_families"]
        for t in ("low", "high")
    ]
    sp_ids = ["card.pet_special.%s" % sp["id"] for sp in tables["pet_skills_special.toml"]["special_skills"]]
    _check_present(kb_state, gen_ids, "pet_general", missing)
    _check_present(kb_state, sp_ids, "pet_special", missing)
    checked["pet_general_cards"] = len(gen_ids)
    checked["pet_special_cards"] = len(sp_ids)

    # 4. Artifacts (24), Enlightenment (4 schools + resonances), Medicines (9 + ladder)
    art_ids = ["card.artifact.%s" % a["id"] for a in tables["artifacts.toml"]["artifacts"]]
    enl_ids = []
    for sch in tables["enlightenment.toml"]["schools"]:
        enl_ids.append("enlighten.%s.name" % sch["school"])
        for g in ("wu", "ding", "bing", "yi", "jia"):
            enl_ids.append("enlighten.%s.range.%s.min" % (sch["school"], g))
            enl_ids.append("enlighten.%s.range.%s.max" % (sch["school"], g))
        for res in sch["resonances"]:
            enl_ids.append("card.enlighten.%s.res_%d" % (sch["school"], int(res["pieces"])))
    med_ids = ["rule.medicines.resistance_ladder"] + [
        "card.medicine.%s" % m["id"] for m in tables["medicines.toml"]["medicines"]
    ]
    form_ids = ["rule.formation.advantage_matrix"] + [
        "card.formation.%s" % e["id"] for e in tables["party_formation.toml"]["effects"]
    ] + [
        "rule.formation.preset.%s" % p["id"] for p in tables["party_formation.toml"]["presets"]
    ]
    eq_ids = ["rule.equip.burn_rules", "rule.gems.potential_bonus", "rule.gems.spirit_anchor_jade"]
    for slot in tables["equipment.toml"]["slots"]:
        for pfx in ("primary", "secondary"):
            for g in ("wu", "ding", "bing", "yi", "jia"):
                eq_ids.append("equip.%s.%s.%s.min" % (slot["slot"], pfx, g))
                eq_ids.append("equip.%s.%s.%s.max" % (slot["slot"], pfx, g))
    for afx in tables["equipment.toml"]["affix_pool"]:
        for g in ("wu", "ding", "bing", "yi", "jia"):
            eq_ids.append("affix.%s.%s.min" % (afx["id"], g))
    for mat in tables["equipment.toml"]["crafting_materials"]:
        eq_ids.append("mat.%s.name" % mat["id"])
    for gem in tables["gems.toml"]["gems"]:
        eq_ids.append("gem.%s.value_per_level" % gem["kind"])

    for cat, ids in (
        ("artifacts", art_ids), ("enlightenment", enl_ids),
        ("medicines", med_ids), ("formations", form_ids), ("equipment_gems", eq_ids),
    ):
        _check_present(kb_state, ids, cat, missing)
        checked[cat] = len(ids)

    total_checked = sum(v for k, v in checked.items() if k != "pet_archetypes")
    return {
        "passed": len(missing) == 0,
        "coverage_pct": 100.0 if not missing else round(100.0 * (total_checked - len(missing)) / max(total_checked, 1), 4),
        "total_checked_items": total_checked,
        "missing_count": len(missing),
        "missing": tuple(missing),
        "breakdown": checked,
    }


def build_v22_and_v30_bundle(data_dir, output_dir=None):
    """Build v2.2 & v3.0 KB snapshots plus structured diff and 100% coverage audit."""
    kb_v22 = compile_xianmeng_kb(data_dir, release="v2.2")
    kb_v30 = compile_xianmeng_kb(data_dir, release="v3.0")
    diff = diff_states(kb_v22["state"], kb_v30["state"])
    coverage = audit_xianmeng_coverage(data_dir, kb_v30["state"])
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        for fname, obj in (
            ("xianmeng_kb_v22.json", kb_v22["snapshot"]),
            ("xianmeng_kb_v30.json", kb_v30["snapshot"]),
            ("xianmeng_v22_to_v30_diff.json", diff),
        ):
            with open(os.path.join(output_dir, fname), "w", encoding="utf-8") as handle:
                handle.write(canonical_json(obj) + "\n")
    return {"v22": kb_v22, "v30": kb_v30, "diff": diff, "coverage": coverage}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    bundle = build_v22_and_v30_bundle(args.data_dir, args.output_dir)
    print(json.dumps({
        "v22_records": bundle["v22"]["snapshot"]["record_count"],
        "v22_records_hash": bundle["v22"]["state"]["records_hash"],
        "v30_records": bundle["v30"]["snapshot"]["record_count"],
        "v30_records_hash": bundle["v30"]["state"]["records_hash"],
        "v30_counts_by_kind": bundle["v30"]["counts_by_kind"],
        "diff_added": len(bundle["diff"]["added_ids"]),
        "diff_updated": len(bundle["diff"]["updated_ids"]),
        "diff_removed": len(bundle["diff"]["removed_ids"]),
        "coverage": bundle["coverage"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
