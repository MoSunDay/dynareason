"""Categories 3, 4 & 5 of the 34-Patch Counterfactual Balance Suite + Manifest Exporter.

Pure functional (zero classes; strictly <= 400 lines).
  - Category 3 (special_trigger_defense_rewrite, 6): special-skill defense/shield/cleanse rewrites
  - Category 4 (global_rule_shift, 6): medicine resistance ladder, soul-burn, def/dmg globals
  - Category 5 (disjoint_unrelated, 10): support-disjoint off-board patches (0% drift check)
"""

import json
import pathlib

from dynareason.xianmeng.cf_patches_cases import (
    build_relation_counter_cases, build_skill_mult_cases, make_cf_case,
)
from dynareason.xianmeng.v30_puzzles import _atk_actions, _hero, _pet


def build_special_defense_cases():
    out = []
    # 1. Pre-emptive ward at 82% HP: nerf sp_bastion_oath intercept shield & buff pet_turtle_bastion_shell
    r1 = {
        "battle_id": 43001, "turn": 2, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 2, "xuanlei", 0.82, mhp=4400), _pet("TeamA", 8, "pet_baize_deer", 0.94, grade="jia", patk=340, matk=320, spd=340)],
        "enemy_units": [_hero("TeamB", 1, "tianjian", 0.90)],
        "unit_legal": [{"slot": 8, "actions": [
            {"idx": 0, "kind": "pet_skill", "card_id": "sp_bastion_oath", "target_is_ally": True, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "pet_skill", "card_id": "pet_turtle_bastion_shell", "target_is_ally": True, "target_slot": 2, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SD-01", "special_trigger_defense_rewrite", "特殊技触发/防御条件改写",
        "Nerf 玄甲誓守 shield 0.72->0.08 & buff pet_turtle_bastion_shell shield->0.75", r1, 8,
        {"cards": ["sp_bastion_oath"], "targets": [2]},
        {"cards": ["pet_turtle_bastion_shell"], "targets": [2]},
        {"id": "CF-SD-01", "card_ops": [
            {"card_id": "sp_bastion_oath", "shield_set": 0.08},
            {"card_id": "pet_turtle_bastion_shell", "shield_set": 0.75, "heal_mult": 1.5},
        ]},
    ))
    # 2. Nerf sp_bastion_oath & buff sp_jade_aegis team shield
    r2 = {
        "battle_id": 43002, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 2, "xuanlei", 0.36, mhp=4400), _pet("TeamA", 8, "pet_baize_deer", 0.92, grade="jia", patk=340, matk=320, spd=340)],
        "enemy_units": [_hero("TeamB", 1, "tianjian", 0.88)],
        "unit_legal": [{"slot": 8, "actions": [
            {"idx": 0, "kind": "pet_skill", "card_id": "sp_bastion_oath", "target_is_ally": True, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "pet_skill", "card_id": "sp_jade_aegis", "target_is_ally": True, "target_slot": 2, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SD-02", "special_trigger_defense_rewrite", "特殊技触发/防御条件改写",
        "Nerf 玄甲誓守 shield->0.10 & buff 墨玉共振 shield->0.85", r2, 8,
        {"cards": ["sp_bastion_oath"], "targets": [2]},
        {"cards": ["sp_jade_aegis"], "targets": [2]},
        {"id": "CF-SD-02", "card_ops": [
            {"card_id": "sp_bastion_oath", "shield_set": 0.10},
            {"card_id": "sp_jade_aegis", "shield_set": 0.85},
        ]},
    ))
    # 3. Strip cleanse dispel trigger from sp_gale_purify -> flips speed pet to med_cleanse_seal_a
    r3 = {
        "battle_id": 43003, "turn": 4, "observer_side": "TeamA",
        "ally_units": [
            _hero("TeamA", 1, "tianjian", 0.80, statuses=[{"key": "seal_magic_and_shred", "turns": 2}]),
            _pet("TeamA", 5, "pet_qingluan_finch", 0.92, grade="jia", patk=400, matk=450, spd=960, stealthed=True),
        ],
        "enemy_units": [_hero("TeamB", 1, "tianjian", 0.85)],
        "unit_legal": [{"slot": 5, "actions": [
            {"idx": 0, "kind": "pet_skill", "card_id": "sp_gale_purify", "target_is_ally": True, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "medicine", "card_id": "med_cleanse_seal_a", "target_is_ally": True, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SD-03", "special_trigger_defense_rewrite", "特殊技触发/防御条件改写",
        "Strip dispel trigger from 御风净灵 (sp_gale_purify -> speed buff only)", r3, 5,
        {"cards": ["sp_gale_purify"], "targets": [1]},
        {"cards": ["med_cleanse_seal_a"], "targets": [1]},
        {"id": "CF-SD-03", "card_ops": [{"card_id": "sp_gale_purify", "strip_cleanse": True}]},
    ))
    # 4. Pre-emptive ward at 88% HP: nerf jishi_phys_ward immunity shield & buff jishi_shield_heal
    r4 = {
        "battle_id": 43004, "turn": 2, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 1, "tianjian", 0.88, mhp=4600), _hero("TeamA", 3, "jishi", 0.94, mhp=6200, matk=1380)],
        "enemy_units": [_hero("TeamB", 1, "tianjian", 0.88)],
        "unit_legal": [{"slot": 3, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "jishi_phys_ward", "target_is_ally": True, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "jishi_shield_heal", "target_is_ally": True, "target_slot": 1, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SD-04", "special_trigger_defense_rewrite", "特殊技触发/防御条件改写",
        "Nerf jishi_phys_ward shield 0.85->0.10 & buff jishi_shield_heal shield->0.75", r4, 3,
        {"cards": ["jishi_phys_ward"], "targets": [1]},
        {"cards": ["jishi_shield_heal"], "targets": [1]},
        {"id": "CF-SD-04", "card_ops": [
            {"card_id": "jishi_phys_ward", "shield_set": 0.10},
            {"card_id": "jishi_shield_heal", "heal_mult": 1.45, "shield_set": 0.75},
        ]},
    ))
    # 5. 4-enemy AoE board: strip AoE & nerf sp_ninefold_flare, buff pet_fox_soul_sear
    r5 = {
        "battle_id": 43005, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_pet("TeamA", 7, "pet_chiyu_phoenix", 0.90, grade="jia", patk=380, matk=1360, spd=540)],
        "enemy_units": [
            _hero("TeamB", 2, "xuanlei", 0.68, mhp=4400), _hero("TeamB", 1, "tianjian", 0.74, mhp=4600),
            _hero("TeamB", 3, "jishi", 0.84, mhp=6200), _hero("TeamB", 0, "lingxu", 0.76, mhp=4600),
        ],
        "unit_legal": [{"slot": 7, "actions": [
            {"idx": 0, "kind": "pet_skill", "card_id": "sp_ninefold_flare", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "pet_skill", "card_id": "pet_fox_soul_sear", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SD-05", "special_trigger_defense_rewrite", "特殊技触发/防御条件改写",
        "Strip AoE from 九尾灵焰 & power*0.45, buff pet_fox_soul_sear +45%", r5, 7,
        {"cards": ["sp_ninefold_flare"], "targets": [2]},
        {"cards": ["pet_fox_soul_sear"], "targets": [2]},
        {"id": "CF-SD-05", "card_ops": [
            {"card_id": "sp_ninefold_flare", "strip_aoe": True, "power_mult": 0.45},
            {"card_id": "pet_fox_soul_sear", "power_mult": 1.45},
        ]},
    ))
    # 6. Nerf sp_karma_duality & buff sp_soul_siphon_strike
    r6 = {
        "battle_id": 43006, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_pet("TeamA", 5, "pet_chizong_lion", 0.90, grade="jia", patk=1340, matk=700, spd=620)],
        "enemy_units": [_hero("TeamB", 2, "xuanlei", 0.56, mhp=4400)],
        "unit_legal": [{"slot": 5, "actions": [
            {"idx": 0, "kind": "pet_skill", "card_id": "sp_karma_duality", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "pet_skill", "card_id": "sp_soul_siphon_strike", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SD-06", "special_trigger_defense_rewrite", "特殊技触发/防御条件改写",
        "Nerf 阴阳判生 -48% & buff 噬意破法 +45% + def_ign=0.45", r6, 5,
        {"cards": ["sp_karma_duality"], "targets": [2]},
        {"cards": ["sp_soul_siphon_strike"], "targets": [2]},
        {"id": "CF-SD-06", "card_ops": [
            {"card_id": "sp_karma_duality", "power_mult": 0.52},
            {"card_id": "sp_soul_siphon_strike", "power_mult": 1.45, "def_ign_set": 0.45},
        ]},
    ))
    return out


def build_global_rule_cases():
    out = []
    # 1. Harsh medicine resistance ladder [0,0,0,0] -> [0,95,99,100] flips support on turn_med=2 ally from med_heal_a -> basic_attack
    r1 = {
        "battle_id": 44001, "turn": 4, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 1, "tianjian", 0.28, turn_med=2), _pet("TeamA", 5, "pet_yunling", 0.90, grade="jia", patk=400, matk=400, spd=780)],
        "enemy_units": [_hero("TeamB", 3, "jishi", 0.92, mhp=6200)],
        "unit_legal": [{"slot": 5, "actions": [
            {"idx": 0, "kind": "medicine", "card_id": "med_heal_a", "target_is_ally": True, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 3, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-GR-01", "global_rule_shift", "全局规则调整(药抗/燃魂/攻防阵法)",
        "Harsh medicine resistance ladder [0,0,0,0]->[0,95,99,100] kills 3rd medicine -> flips med_heal_a -> core:basic_attack",
        r1, 5,
        {"cards": ["med_heal_a"], "targets": [1]},
        {"cards": ["core:basic_attack"], "targets": [3]},
        {"id": "CF-GR-01", "global_ops": {"medicine_resistance_ladder": [0.0, 95.0, 99.0, 100.0]}},
        pre_delta={"id": "CF-GR-01-pre", "global_ops": {"medicine_resistance_ladder": [0.0, 0.0, 0.0, 0.0]},
                   "card_ops": [{"card_id": "med_heal_a", "heal_set": 0.64, "mp_cost": 0.0}]},
    ))
    # 2. Relax harsh medicine ladder [0,95,99,100] -> [0,0,0,0] restores 3rd med_heal_a viability
    r2 = {
        "battle_id": 44002, "turn": 5, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 1, "tianjian", 0.28, turn_med=2), _pet("TeamA", 5, "pet_yunling", 0.90, grade="jia", patk=400, matk=400, spd=780)],
        "enemy_units": [_hero("TeamB", 3, "jishi", 0.92, mhp=6200)],
        "unit_legal": [{"slot": 5, "actions": [
            {"idx": 0, "kind": "medicine", "card_id": "med_heal_a", "target_is_ally": True, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 3, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-GR-02", "global_rule_shift", "全局规则调整(药抗/燃魂/攻防阵法)",
        "Relax medicine resistance ladder [0,95,99,100] -> [0,0,0,0] restores 3rd med_heal_a viability",
        r2, 5,
        {"cards": ["core:basic_attack"], "targets": [3]},
        {"cards": ["med_heal_a"], "targets": [1]},
        {"id": "CF-GR-02", "global_ops": {"medicine_resistance_ladder": [0.0, 0.0, 0.0, 0.0]},
         "card_ops": [{"card_id": "med_heal_a", "mp_cost": 0.0, "heal_set": 0.85}]},
        pre_delta={"id": "CF-GR-02-pre", "global_ops": {"medicine_resistance_ladder": [0.0, 95.0, 99.0, 100.0]}},
    ))
    # 3. Soul-burn bonus 0% -> +20% flips focus fire onto enemy burned flagship pet (slot6 -> slot5)
    r3 = {
        "battle_id": 44003, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 1, "tianjian", 0.88, patk=1800, spd=620)],
        "enemy_units": [
            _pet("TeamB", 5, "pet_jianzhong_spirit", 0.62, grade="jia", soul_burned=True),
            _pet("TeamB", 6, "pet_jianzhong_spirit", 0.56, grade="jia", soul_burned=False),
        ],
        "unit_legal": [{"slot": 1, "actions": _atk_actions("tianjian_pierce_star", (5, 6))}],
    }
    out.append(make_cf_case(
        "CF-GR-03", "global_rule_shift", "全局规则调整(药抗/燃魂/攻防阵法)",
        "Soul-burn bonus 0% -> +20% flips focus onto enemy soul-burned flagship pet (slot6 -> slot5)",
        r3, 1,
        {"cards": ["tianjian_pierce_star"], "targets": [6]},
        {"cards": ["tianjian_pierce_star"], "targets": [5]},
        {"id": "CF-GR-03", "global_ops": {"burn_stat_bonus_pct": 20.0}},
        pre_delta={"id": "CF-GR-03-pre", "global_ops": {"burn_stat_bonus_pct": 0.0}},
    ))
    # 4. Soul-burn bonus +15% -> 0% flips Jishi ward from burned pet (slot5, 48% HP) to injured hero (slot1, 56% HP)
    r4 = {
        "battle_id": 44004, "turn": 3, "observer_side": "TeamA",
        "ally_units": [
            _hero("TeamA", 3, "jishi", 0.94, mhp=6200, matk=1380),
            _pet("TeamA", 5, "pet_jianzhong_spirit", 0.44, grade="jia", patk=1360, soul_burned=True),
            _hero("TeamA", 1, "tianjian", 0.56, mhp=4600, patk=1750),
        ],
        "enemy_units": [_hero("TeamB", 1, "tianjian", 0.90)],
        "unit_legal": [{"slot": 3, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "jishi_phys_ward", "target_is_ally": True, "target_slot": 5, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "jishi_phys_ward", "target_is_ally": True, "target_slot": 1, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-GR-04", "global_rule_shift", "全局规则调整(药抗/燃魂/攻防阵法)",
        "Soul-burn bonus +15% -> 0% flips Jishi ward from burned pet (slot5) to hero (slot1)",
        r4, 3,
        {"cards": ["jishi_phys_ward"], "targets": [5]},
        {"cards": ["jishi_phys_ward"], "targets": [1]},
        {"id": "CF-GR-04", "global_ops": {"burn_stat_bonus_pct": 0.0}},
        pre_delta={"id": "CF-GR-04-pre", "global_ops": {"burn_stat_bonus_pct": 15.0}},
    ))
    # 5. Global def_scale 0.15 -> 1.65 (tank armor meta) flips Tianjian from 0%-pierce antiheal_blade -> 75%-pierce pierce_star
    r5 = {
        "battle_id": 44005, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 1, "tianjian", 0.90, patk=1600, spd=620)],
        "enemy_units": [_hero("TeamB", 3, "jishi", 0.42, mhp=6200)],
        "unit_legal": [{"slot": 1, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "tianjian_antiheal_blade", "target_is_ally": False, "target_slot": 3, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "tianjian_pierce_star", "target_is_ally": False, "target_slot": 3, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-GR-05", "global_rule_shift", "全局规则调整(药抗/燃魂/攻防阵法)",
        "Global def_scale 0.15 -> 1.65 tank meta flips Tianjian from raw-power blade -> armor-piercing pierce_star",
        r5, 1,
        {"cards": ["tianjian_antiheal_blade"], "targets": [3]},
        {"cards": ["tianjian_pierce_star"], "targets": [3]},
        {"id": "CF-GR-05", "global_ops": {"def_scale": 1.65}},
        pre_delta={"id": "CF-GR-05-pre", "global_ops": {"def_scale": 0.15},
                   "card_ops": [{"card_id": "tianjian_antiheal_blade", "power_set": 1.58, "def_ign_set": 0.0, "mp_cost": 22.0},
                                {"card_id": "tianjian_pierce_star", "power_set": 1.34, "def_ign_set": 0.80, "mp_cost": 22.0}]},
    ))
    # 6. Global formation offense surge (dmg_scale 0.55 -> 2.10) unlocks exact lethal -> flips heal to finisher
    r6 = {
        "battle_id": 44006, "turn": 4, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 2, "xuanlei", 0.34, matk=1950, spd=650)],
        "enemy_units": [_hero("TeamB", 1, "tianjian", 0.42, mhp=4600)],
        "unit_legal": [{"slot": 2, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "xuanlei_chiyang_lotus", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "medicine", "card_id": "med_heal_a", "target_is_ally": True, "target_slot": 2, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-GR-06", "global_rule_shift", "全局规则调整(药抗/燃魂/攻防阵法)",
        "Formation offense surge dmg_scale 0.55 -> 2.10 unlocks exact lethal -> flips heal to finisher",
        r6, 2,
        {"cards": ["med_heal_a"], "targets": [2]},
        {"cards": ["xuanlei_chiyang_lotus"], "targets": [1]},
        {"id": "CF-GR-06", "global_ops": {"dmg_scale": 2.10}},
        pre_delta={"id": "CF-GR-06-pre", "global_ops": {"dmg_scale": 0.55},
                   "card_ops": [{"card_id": "med_heal_a", "mp_cost": 0.0, "heal_set": 0.85}]},
    ))
    return out


def build_disjoint_unrelated_cases():
    base_req = {
        "battle_id": 45000, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 1, "tianjian", 0.86, patk=1800, spd=620)],
        "enemy_units": [_hero("TeamB", 2, "xuanlei", 0.58, mhp=4400), _hero("TeamB", 3, "jishi", 0.90, mhp=6200)],
        "unit_legal": [{"slot": 1, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "tianjian_triple_slash", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "tianjian_pierce_star", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "skill", "card_id": "tianjian_antiheal_blade", "target_is_ally": False, "target_slot": 3, "requires_pre_cleanse": False},
        ]}],
    }
    disjoint_deltas = [
        ("CF-DJ-01", "Mutate off-board lingxu_shigu_mark", {"card_ops": [{"card_id": "lingxu_shigu_mark", "power_set": 2.5}]}),
        ("CF-DJ-02", "Mutate off-board jishi_qiming_buff", {"card_ops": [{"card_id": "jishi_qiming_buff", "shield_set": 0.95}]}),
        ("CF-DJ-03", "Mutate off-board art_fuyao_flag", {"card_ops": [{"card_id": "art_fuyao_flag", "shield_set": 0.90}]}),
        ("CF-DJ-04", "Mutate off-board sp_nirvana_ember", {"card_ops": [{"card_id": "sp_nirvana_ember", "power_set": 2.8}]}),
        ("CF-DJ-05", "Mutate off-board p_agile_evade_high", {"card_ops": [{"card_id": "p_agile_evade_high", "speed_factor": 1.8}]}),
        ("CF-DJ-06", "Mutate off-board xuanlei_mana_drain_bolt", {"card_ops": [{"card_id": "xuanlei_mana_drain_bolt", "power_mult": 1.8}]}),
        ("CF-DJ-07", "Mutate off-board pet_golem_quake_counter", {"card_ops": [{"card_id": "pet_golem_quake_counter", "power_mult": 2.0}]}),
        ("CF-DJ-08", "Mutate off-board art_jinglei_drum", {"card_ops": [{"card_id": "art_jinglei_drum", "power_set": 1.9}]}),
        ("CF-DJ-09", "Add unrelated relation_edge (unused_gem -> unused_slot)", {"relation_ops": [{"action": "upsert", "subject": "unused_gem_biyu", "relation": "counters", "object": "unused_slot_belt", "weight": 1.0}]}),
        ("CF-DJ-10", "Mutate off-board qinglian_res_6 & art_xuanjia_shield", {"card_ops": [{"card_id": "qinglian_res_6", "heal_set": 2.2}, {"card_id": "art_xuanjia_shield", "shield_set": 0.95}]}),
    ]
    out = []
    for i, (pid, desc, d) in enumerate(disjoint_deltas):
        d_full = dict(d)
        d_full["id"] = pid
        req_i = dict(base_req)
        req_i["battle_id"] = 45001 + i
        out.append(make_cf_case(
            pid, "disjoint_unrelated", "支持集无关补丁(零漂移检验)", desc, req_i, 1,
            {"cards": ["tianjian_triple_slash"], "targets": [2]},
            {"cards": ["tianjian_triple_slash"], "targets": [2]},
            d_full, is_disjoint=True,
        ))
    return out


def build_cf_patch_suite():
    """Return all 34 counterfactual patches (24 decisive + 10 support-disjoint)."""
    return (
        build_skill_mult_cases()
        + build_relation_counter_cases()
        + build_special_defense_cases()
        + build_global_rule_cases()
        + build_disjoint_unrelated_cases()
    )


def export_cf_patch_manifest(out_path="benchmarks/xianmeng_cf_patches/manifest.json"):
    cases = build_cf_patch_suite()
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "version": "cf-patches-v1",
        "decisive_count": sum(1 for c in cases if not c["is_disjoint"]),
        "disjoint_count": sum(1 for c in cases if c["is_disjoint"]),
        "cases": cases,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cases
