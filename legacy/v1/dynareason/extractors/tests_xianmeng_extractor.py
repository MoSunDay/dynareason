"""Verification suite for XianmengKB Extractor, v22->v30 diff, and BalancePatch overlays."""

import hashlib
import os
import tempfile

from dynareason import (
    active_records, apply_overlay_patch, canonical_json, create_kb_snapshot,
    get_record, load_kb_snapshot, rebuild_kb_state, rollback_kb,
)
from dynareason.extractors import (
    audit_xianmeng_coverage, build_v22_and_v30_bundle,
    compile_balance_patch_to_overlay, compile_xianmeng_kb,
)

TOML_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "xianmeng_toml")
PATCH_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "xianmeng_patches")


def test_100_percent_coverage_and_counts():
    kb_v30 = compile_xianmeng_kb(TOML_DIR, release="v3.0")
    cov = audit_xianmeng_coverage(TOML_DIR, kb_v30["state"])
    assert cov["passed"] and cov["missing_count"] == 0 and cov["coverage_pct"] == 100.0, cov
    assert cov["breakdown"]["pet_archetypes"] == 32
    assert cov["breakdown"]["pet_general_cards"] == 76
    assert cov["breakdown"]["pet_special_cards"] == 10
    assert cov["breakdown"]["artifacts"] == 24
    # Verify stepped medicine resistance ladder matches [0, 0, 0.25, 0.50, 0.75, 1.0]
    med_rule = get_record(kb_v30["state"], "rule.medicines.resistance_ladder")
    assert med_rule["payload"]["table"]["values"] == (0.0, 0.0, 0.25, 0.5, 0.75, 1.0)
    # Verify key v3.0 counter chains exist
    edges = active_records(kb_v30["state"], kind="relation_edge")
    edge_pairs = {(e["payload"]["subject"], e["payload"]["relation"], e["payload"]["object"]) for e in edges}
    assert ("pet_family:p_judgment", "counters", "pet_family:p_revive_lotus") in edge_pairs
    assert ("pet_family:p_exorcism", "counters", "pet_family:p_undying_wraith") in edge_pairs
    assert ("pet_family:p_perception", "counters", "pet_family:p_stealth") in edge_pairs
    assert ("pet_family:p_ambush", "counters", "pet_family:p_thorns") in edge_pairs
    assert ("pet_skill:sp_elixir_echo", "ignores", "rule:medicine_resistance") in edge_pairs


def test_byte_identical_sha256_repeatability():
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        b1 = build_v22_and_v30_bundle(TOML_DIR, d1)
        b2 = build_v22_and_v30_bundle(TOML_DIR, d2)
        for fname in ("xianmeng_kb_v22.json", "xianmeng_kb_v30.json", "xianmeng_v22_to_v30_diff.json"):
            raw1 = open(os.path.join(d1, fname), "rb").read()
            raw2 = open(os.path.join(d2, fname), "rb").read()
            h1 = hashlib.sha256(raw1).hexdigest()
            h2 = hashlib.sha256(raw2).hexdigest()
            assert h1 == h2 and raw1 == raw2, "SHA-256 mismatch for %s" % fname
        # Roundtrip load_kb_snapshot preserves all records and event replay succeeds
        reloaded = load_kb_snapshot(b1["v30"]["snapshot"])
        assert len(active_records(reloaded)) == len(active_records(b1["v30"]["state"]))
        rebuilt = rebuild_kb_state(b1["v30"]["state"]["events"])
        assert rebuilt["state_hash"] == b1["v30"]["state"]["state_hash"]


def test_v22_to_v30_structured_diff():
    bundle = build_v22_and_v30_bundle(TOML_DIR)
    v22, v30, diff = bundle["v22"], bundle["v30"], bundle["diff"]
    assert v30["snapshot"]["record_count"] > v22["snapshot"]["record_count"]
    # v2.2 has burn=0.0, v3.0 has burn=10.0
    assert get_record(v22["state"], "rule.equip.burn_rules")["payload"]["table"]["burn_stat_bonus_pct"] == 0.0
    assert get_record(v30["state"], "rule.equip.burn_rules")["payload"]["table"]["burn_stat_bonus_pct"] == 10.0
    assert get_record(v22["state"], "card.pet_special.sp_ninefold_flare") is None
    assert get_record(v30["state"], "card.pet_special.sp_ninefold_flare") is not None
    assert "sp_ninefold_flare" in diff["affected_cards"]
    assert "sp_gale_purify" in diff["affected_cards"]
    assert "p_judgment_high" in diff["affected_cards"]
    assert "soul_burn" in diff["affected_rules"]
    assert len(diff["added_ids"]) >= 400
    assert set(diff["updated_ids"]) == {"rule.equip.burn_rules", "rule.pets.loadout_limits"}


def test_xianarena_real_balance_patches_and_rollback():
    kb = compile_xianmeng_kb(TOML_DIR, release="v3.0")
    st0 = kb["state"]
    base_hash = st0["records_hash"]

    # 1. liufeng_speed_nerf.toml: gem.liufeng 15->12, boots primary *0.90
    ov1 = compile_balance_patch_to_overlay(st0, os.path.join(PATCH_DIR, "liufeng_speed_nerf.toml"))
    res1 = apply_overlay_patch(st0, ov1, "apply-liufeng")
    assert res1["ok"] and res1["applied"]
    st1 = res1["state"]
    assert get_record(st1, "gem.liufeng.value_per_level")["payload"]["value"] == 12
    assert "gem:liufeng" in res1["diff"]["affected_entities"]
    assert "equip_slot:boots" in res1["diff"]["affected_entities"]

    # 2. mdef_and_hp_buff.toml: changsheng->110, biyu->28, armor secondary *1.12
    ov2 = compile_balance_patch_to_overlay(st0, os.path.join(PATCH_DIR, "mdef_and_hp_buff.toml"))
    res2 = apply_overlay_patch(st0, ov2, "apply-mdef-hp")
    assert res2["ok"]
    assert get_record(res2["state"], "gem.changsheng.value_per_level")["payload"]["value"] == 110
    assert get_record(res2["state"], "gem.biyu.value_per_level")["payload"]["value"] == 28

    # 3. pot8_nerf_to_15pct.toml: potential Lv8 -> 15.0%
    ov3 = compile_balance_patch_to_overlay(st0, os.path.join(PATCH_DIR, "pot8_nerf_to_15pct.toml"))
    res3 = apply_overlay_patch(st0, ov3, "apply-pot8")
    assert res3["ok"]
    tbl = get_record(res3["state"], "rule.gems.potential_bonus")["payload"]["table"]
    assert tbl["values"][tbl["breakpoints"].index(8)] == 15.0

    # 4. Multi-section synthetic patch (hero_skills, pet_skills, artifacts, enlightenments, affixes, pets)
    synth = {
        "id": "synthetic_all_sections",
        "name": "Full 9-section BalancePatch coverage test",
        "affixes": [{"affix_id": "affix_hp", "grade": "Jia", "mult": 1.1}],
        "enlightenments": [{"school": "yanyang", "range_mult": 1.05, "resonance_2_val": 42}],
        "hero_skills": [{"skill_id": "lingxu_fengshen_seal", "mp_cost": 110, "speed_factor": 1.0}],
        "pet_skills": [{"skill_id": "pet_yunling_swift_cleanse", "mp_cost": 75}],
        "artifacts": [{"artifact_id": "art_taiqing_vase", "rage_cost": 135, "power_pct": 18.0}],
        "pets": [{"archetype_id": "pet_yunling", "spd_mult": 0.95}],
    }
    ov4 = compile_balance_patch_to_overlay(st0, synth, valid_time=120)
    res4 = apply_overlay_patch(st0, ov4, "apply-synth")
    assert res4["ok"]
    st4 = res4["state"]
    assert get_record(st4, "card.enlighten.yanyang.res_2")["payload"]["primary_multiplier"] == 42.0
    assert get_record(st4, "card.hero_skill.lingxu_fengshen_seal")["payload"]["costs"]["mp"] == 110.0
    assert get_record(st4, "card.artifact.art_taiqing_vase")["payload"]["costs"]["rage"] == 135.0
    assert "art_taiqing_vase" in res4["diff"]["affected_cards"]

    # Rollback to v3.0 snapshot restores exact base records_hash
    rb = rollback_kb(st4, "v3.0", "rb-after-synth")
    assert rb["ok"] and rb["state"]["records_hash"] == base_hash


def main():
    tests = (
        test_100_percent_coverage_and_counts,
        test_byte_identical_sha256_repeatability,
        test_v22_to_v30_structured_diff,
        test_xianarena_real_balance_patches_and_rollback,
    )
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("All %d XianmengKB Extractor tests passed." % len(tests))


if __name__ == "__main__":
    main()
