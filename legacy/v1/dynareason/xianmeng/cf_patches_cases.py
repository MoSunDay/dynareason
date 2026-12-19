"""Categories 1 & 2 of the 34-Patch Counterfactual Balance Suite (12 decisive patches).

Pure functional (zero classes; strictly <= 400 lines).
  - Category 1 (skill_mult_shift, 6): +/-25%~50% skill multiplier adjustments
  - Category 2 (relation_counter_rewrite, 6): counter/immunity/pierce edge rewrites
"""

from dynareason.xianmeng.v30_puzzles import _atk_actions, _hero, _pet


def make_cf_case(pid, cat, label, desc, req, actor_slot, base_exp, patch_exp,
                 delta, pre_delta=None, is_disjoint=False):
    return {
        "patch_id": pid, "category": cat, "label": label, "description": desc,
        "is_disjoint": bool(is_disjoint), "actor_slot": int(actor_slot),
        "request": req, "pre_delta": pre_delta, "delta": delta,
        "base_expected": base_exp, "patched_expected": patch_exp,
    }


def build_skill_mult_cases():
    out = []
    # 1. tianjian_triple_slash -45% & tianjian_pierce_star +45%
    r1 = {
        "battle_id": 41001, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 1, "tianjian", 0.88, patk=1800, spd=620)],
        "enemy_units": [_hero("TeamB", 2, "xuanlei", 0.62, mhp=4400), _hero("TeamB", 3, "jishi", 0.90, mhp=6200)],
        "unit_legal": [{"slot": 1, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "tianjian_triple_slash", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "tianjian_pierce_star", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SM-01", "skill_mult_shift", "技能倍率调整(±25%~50%)",
        "tianjian_triple_slash -45%, tianjian_pierce_star +45%", r1, 1,
        {"cards": ["tianjian_triple_slash"], "targets": [2]},
        {"cards": ["tianjian_pierce_star"], "targets": [2]},
        {"id": "CF-SM-01", "card_ops": [
            {"card_id": "tianjian_triple_slash", "power_mult": 0.55},
            {"card_id": "tianjian_pierce_star", "power_mult": 1.45},
        ]},
    ))
    # 2. xuanlei_sky_thunder -48% & xuanlei_chiyang_lotus +45%
    r2 = {
        "battle_id": 41002, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 2, "xuanlei", 0.86, matk=1950, spd=560)],
        "enemy_units": [_hero("TeamB", 1, "tianjian", 0.52, mhp=4600), _hero("TeamB", 2, "xuanlei", 0.78, mhp=4400), _hero("TeamB", 3, "jishi", 0.90, mhp=6200)],
        "unit_legal": [{"slot": 2, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "xuanlei_sky_thunder", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "xuanlei_chiyang_lotus", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SM-02", "skill_mult_shift", "技能倍率调整(±25%~50%)",
        "xuanlei_sky_thunder -48%, xuanlei_chiyang_lotus +45%", r2, 2,
        {"cards": ["xuanlei_sky_thunder"], "targets": [1]},
        {"cards": ["xuanlei_chiyang_lotus"], "targets": [1]},
        {"id": "CF-SM-02", "card_ops": [
            {"card_id": "xuanlei_sky_thunder", "power_mult": 0.52},
            {"card_id": "xuanlei_chiyang_lotus", "power_mult": 1.45},
        ]},
    ))
    # 3. xuanlei_chiyang_lotus -45% & xuanlei_karma_flame +50%
    r3 = {
        "battle_id": 41003, "turn": 4, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 2, "xuanlei", 0.84, matk=1950, spd=560)],
        "enemy_units": [_hero("TeamB", 1, "tianjian", 0.44, mhp=4600), _hero("TeamB", 2, "xuanlei", 0.80, mhp=4400), _hero("TeamB", 3, "jishi", 0.88, mhp=6200)],
        "unit_legal": [{"slot": 2, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "xuanlei_chiyang_lotus", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "xuanlei_karma_flame", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SM-03", "skill_mult_shift", "技能倍率调整(±25%~50%)",
        "xuanlei_chiyang_lotus -45%, xuanlei_karma_flame +50%", r3, 2,
        {"cards": ["xuanlei_chiyang_lotus"], "targets": [1]},
        {"cards": ["xuanlei_karma_flame"], "targets": [1]},
        {"id": "CF-SM-03", "card_ops": [
            {"card_id": "xuanlei_chiyang_lotus", "power_mult": 0.55},
            {"card_id": "xuanlei_karma_flame", "power_mult": 1.50},
        ]},
    ))
    # 4. pet_chi_dragon_frenzy -45% & pet_chi_rend_fang +45%
    r4 = {
        "battle_id": 41004, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_pet("TeamA", 6, "pet_cangyuan_chi", 0.90, grade="jia", patk=1320, spd=620)],
        "enemy_units": [_hero("TeamB", 2, "xuanlei", 0.56, mhp=4400), _hero("TeamB", 3, "jishi", 0.90, mhp=6200)],
        "unit_legal": [{"slot": 6, "actions": [
            {"idx": 0, "kind": "pet_skill", "card_id": "pet_chi_dragon_frenzy", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "pet_skill", "card_id": "pet_chi_rend_fang", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SM-04", "skill_mult_shift", "技能倍率调整(±25%~50%)",
        "pet_chi_dragon_frenzy -45%, pet_chi_rend_fang +45%", r4, 6,
        {"cards": ["pet_chi_dragon_frenzy"], "targets": [2]},
        {"cards": ["pet_chi_rend_fang"], "targets": [2]},
        {"id": "CF-SM-04", "card_ops": [
            {"card_id": "pet_chi_dragon_frenzy", "power_mult": 0.55},
            {"card_id": "pet_chi_rend_fang", "power_mult": 1.45},
        ]},
    ))
    # 5. art_pojun_sword -45% & art_guanri_cone +45%
    r5 = {
        "battle_id": 41005, "turn": 2, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 1, "tianjian", 0.90, patk=1800, rage=90, spd=620)],
        "enemy_units": [_hero("TeamB", 2, "xuanlei", 0.60, mhp=4400), _hero("TeamB", 3, "jishi", 0.92, mhp=6200)],
        "unit_legal": [{"slot": 1, "actions": [
            {"idx": 0, "kind": "artifact", "card_id": "art_pojun_sword", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "artifact", "card_id": "art_guanri_cone", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SM-05", "skill_mult_shift", "技能倍率调整(±25%~50%)",
        "art_pojun_sword -45%, art_guanri_cone +45%", r5, 1,
        {"cards": ["art_pojun_sword"], "targets": [2]},
        {"cards": ["art_guanri_cone"], "targets": [2]},
        {"id": "CF-SM-05", "card_ops": [
            {"card_id": "art_pojun_sword", "power_mult": 0.55},
            {"card_id": "art_guanri_cone", "power_mult": 1.45},
        ]},
    ))
    # 6. sp_dragon_rend -48% & sp_blade_tempest +50%
    r6 = {
        "battle_id": 41006, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_pet("TeamA", 5, "pet_jianzhong_spirit", 0.90, grade="jia", patk=1350, spd=680)],
        "enemy_units": [_hero("TeamB", 1, "tianjian", 0.58, mhp=4600), _hero("TeamB", 2, "xuanlei", 0.72, mhp=4400), _hero("TeamB", 3, "jishi", 0.85, mhp=6200)],
        "unit_legal": [{"slot": 5, "actions": [
            {"idx": 0, "kind": "pet_skill", "card_id": "sp_dragon_rend", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "pet_skill", "card_id": "sp_blade_tempest", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-SM-06", "skill_mult_shift", "技能倍率调整(±25%~50%)",
        "sp_dragon_rend -48%, sp_blade_tempest +50%", r6, 5,
        {"cards": ["sp_dragon_rend"], "targets": [1]},
        {"cards": ["sp_blade_tempest"], "targets": [1]},
        {"id": "CF-SM-06", "card_ops": [
            {"card_id": "sp_dragon_rend", "power_mult": 0.52},
            {"card_id": "sp_blade_tempest", "power_mult": 1.50},
        ]},
    ))
    return out


def build_relation_counter_cases():
    out = []

    def _mk_rel_req(bid, a_sk, e5_sk, e6_sk, card="sp_dragon_rend", e5_hp=0.56, e6_hp=0.56):
        a_p = _pet("TeamA", 5, "pet_jianzhong_spirit", 0.90, grade="jia", patk=1320, matk=1320, spd=740, skills=a_sk)
        e5 = _pet("TeamB", 5, "pet_baize_deer", e5_hp, grade="jia", skills=e5_sk)
        e6 = _pet("TeamB", 6, "pet_mozhu_bear", e6_hp, grade="jia", skills=e6_sk)
        return {
            "battle_id": bid, "turn": 4, "observer_side": "TeamA",
            "ally_units": [a_p], "enemy_units": [e5, e6],
            "unit_legal": [{"slot": 5, "actions": _atk_actions(card, (5, 6))}],
        }

    out.append(make_cf_case(
        "CF-RC-01", "relation_counter_rewrite", "机制克制边改写",
        "Redirect 断生 (anti_revive) counter edge from survive_one_hp (slot5) -> anti_might (slot6)",
        _mk_rel_req(42001, ["p_judgment_high"], ["p_last_stand_high"], ["p_iron_guard_high"]), 5,
        {"cards": ["sp_dragon_rend"], "targets": [5]},
        {"cards": ["sp_dragon_rend"], "targets": [6]},
        {"id": "CF-RC-01", "relation_ops": [
            {"action": "remove", "subject": "anti_revive", "relation": "counters", "object": "survive_one_hp"},
            {"action": "upsert", "subject": "anti_revive", "relation": "counters", "object": "anti_might", "weight": 1.0},
        ]},
    ))
    # 2. Remove shield_break -> shielded pierce edge (slot5 heavily shielded low-HP vs full-HP slot6)
    e5_sh = _hero("TeamB", 5, "jishi", 0.30, mhp=4600)
    e5_sh["shield"] = 2200
    e6_un = _hero("TeamB", 6, "xuanlei", 0.78, mhp=4400)
    r_rc2 = {
        "battle_id": 42002, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 2, "xuanlei", 0.88, matk=1950, spd=560)],
        "enemy_units": [e5_sh, e6_un],
        "unit_legal": [{"slot": 2, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "xuanlei_shield_breaker", "target_is_ally": False, "target_slot": 5, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "xuanlei_chiyang_lotus", "target_is_ally": False, "target_slot": 6, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-RC-02", "relation_counter_rewrite", "机制克制边改写",
        "Remove shield_break -> shielded pierce edge & shield_pierce on xuanlei_shield_breaker", r_rc2, 2,
        {"cards": ["xuanlei_shield_breaker"], "targets": [5]},
        {"cards": ["xuanlei_chiyang_lotus"], "targets": [6]},
        {"id": "CF-RC-02", "relation_ops": [
            {"action": "remove", "subject": "shield_break", "relation": "pierces", "object": "shielded"},
        ], "card_ops": [
            {"card_id": "xuanlei_shield_breaker", "shd_prc_set": 0.0, "primary_tag": "neutral", "power_mult": 0.65},
        ]},
    ))
    out.append(make_cf_case(
        "CF-RC-03", "relation_counter_rewrite", "机制克制边改写",
        "Redirect 镇邪 (anti_ghost) counter edge from undying_ghost (slot5) -> anti_might (slot6)",
        _mk_rel_req(42003, ["p_exorcism_high"], ["p_undying_wraith_high"], ["p_iron_guard_high"]), 5,
        {"cards": ["sp_dragon_rend"], "targets": [5]},
        {"cards": ["sp_dragon_rend"], "targets": [6]},
        {"id": "CF-RC-03", "relation_ops": [
            {"action": "remove", "subject": "anti_ghost", "relation": "counters", "object": "undying_ghost"},
            {"action": "upsert", "subject": "anti_ghost", "relation": "counters", "object": "anti_might", "weight": 1.0},
        ]},
    ))
    out.append(make_cf_case(
        "CF-RC-04", "relation_counter_rewrite", "机制克制边改写",
        "Redirect 潜袭 (anti_counter) counter edge from counter (slot5 thorns) -> anti_might (slot6)",
        _mk_rel_req(42004, ["p_ambush_high"], ["p_thorns_high"], ["p_iron_guard_high"]), 5,
        {"cards": ["sp_dragon_rend"], "targets": [5]},
        {"cards": ["sp_dragon_rend"], "targets": [6]},
        {"id": "CF-RC-04", "relation_ops": [
            {"action": "remove", "subject": "anti_counter", "relation": "counters", "object": "counter"},
            {"action": "upsert", "subject": "anti_counter", "relation": "counters", "object": "anti_might", "weight": 1.0},
        ]},
    ))
    e5_pi = _hero("TeamB", 5, "xuanlei", 0.34, mhp=4400, statuses=[{"key": "phys_immune", "turns": 1}])
    e6_nm = _hero("TeamB", 6, "tianjian", 0.62, mhp=4600)
    r_rc5 = {
        "battle_id": 42005, "turn": 3, "observer_side": "TeamA",
        "ally_units": [_hero("TeamA", 1, "tianjian", 0.88, patk=1800, spd=620)],
        "enemy_units": [e5_pi, e6_nm],
        "unit_legal": [{"slot": 1, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "tianjian_pierce_star", "target_is_ally": False, "target_slot": 5, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "tianjian_pierce_star", "target_is_ally": False, "target_slot": 6, "requires_pre_cleanse": False},
        ]}],
    }
    out.append(make_cf_case(
        "CF-RC-05", "relation_counter_rewrite", "机制克制边改写",
        "Remove phys_immune -> immune_to physical_attack edge (flips Tianjian slot6 -> low-HP slot5)", r_rc5, 1,
        {"cards": ["tianjian_pierce_star"], "targets": [6]},
        {"cards": ["tianjian_pierce_star"], "targets": [5]},
        {"id": "CF-RC-05", "relation_ops": [
            {"action": "remove", "subject": "phys_immune", "relation": "immune_to", "object": "physical_attack"},
        ]},
    ))
    out.append(make_cf_case(
        "CF-RC-06", "relation_counter_rewrite", "机制克制边改写",
        "Redirect 洞虚 (anti_stealth) from stealth (slot5) -> undying_ghost (slot6)",
        _mk_rel_req(42006, ["p_perception_high"], ["p_stealth_high"], ["p_undying_wraith_high"], e5_hp=0.64, e6_hp=0.48), 5,
        {"cards": ["sp_dragon_rend"], "targets": [5]},
        {"cards": ["sp_dragon_rend"], "targets": [6]},
        {"id": "CF-RC-06", "relation_ops": [
            {"action": "remove", "subject": "anti_stealth", "relation": "counters", "object": "stealth"},
            {"action": "upsert", "subject": "anti_stealth", "relation": "counters", "object": "undying_ghost", "weight": 1.0},
        ]},
    ))
    return out
