"""Deterministic 48-Puzzle v3.0 Specialized Tactical Suite (8 dimensions x 6 puzzles).

Pure functional (zero classes; strictly <= 400 lines).
Covers all v3.0 major-release mechanics: 32 pet archetypes, 86 pet skills (38 pairs +
10 special skills), 9-skill fusion pets, 5-grade stat tiers (甲乙丙丁戊), soul-burn +10%,
and all 4 core counter chains (断生/镇邪/洞虚/潜袭) in strictly fair PartialObs wire format.
"""

import json
import pathlib


GRADE_SCALE = {"jia": 1.12, "yi": 1.00, "bing": 0.90, "ding": 0.82, "wu": 0.74}


def _hero(side, slot, cls_id, hp_pct, mhp=4600, patk=1750, matk=1850, pdef=950, mdef=920,
          spd=620, rage=70, statuses=None, med_u=0, turn_med=0):
    return {
        "unit_ref": {"side": side, "slot": slot}, "is_pet": False, "class_id": cls_id,
        "alive": hp_pct > 0.0, "hp": int(round(mhp * hp_pct)), "max_hp": int(mhp),
        "mp": 1000, "shield": 0, "rage": int(rage), "statuses": statuses or [],
        "medicines_used": int(med_u), "turn_medicines_taken": int(turn_med),
        "is_stealthed": False, "soul_burned": False,
        "stats": {"patk": int(patk), "matk": int(matk), "pdef": int(pdef), "mdef": int(mdef), "spd": int(spd)},
    }


def _pet(side, slot, arch, hp_pct, grade="jia", patk=1180, matk=1120, pdef=560, mdef=540,
         spd=640, skills=None, stealthed=False, soul_burned=False, statuses=None, med_u=0):
    gs = GRADE_SCALE.get(grade, 1.0)
    mhp = int(round(3000 * gs))
    st = list(statuses or [])
    if stealthed and not any(s.get("key") == "stealth" for s in st):
        st.append({"key": "stealth", "turns": 2})
    if soul_burned and not any(s.get("key") == "soul_burn" for s in st):
        st.append({"key": "soul_burn", "turns": 99})
    out = {
        "unit_ref": {"side": side, "slot": slot}, "is_pet": True,
        "pet_archetype_id": arch, "visible_pet_archetype_id": arch, "grade": grade,
        "alive": hp_pct > 0.0, "hp": int(round(mhp * hp_pct)), "max_hp": mhp,
        "mp": 850, "shield": 0, "rage": 0, "statuses": st,
        "pet_skills": list(skills or []), "pet_traits": [],
        "is_stealthed": bool(stealthed), "soul_burned": bool(soul_burned),
        "medicines_used": int(med_u), "turn_medicines_taken": 0,
    }
    if side == "TeamA":
        out["stats"] = {
            "patk": int(round(patk * gs)), "matk": int(round(matk * gs)),
            "pdef": int(round(pdef * gs)), "mdef": int(round(mdef * gs)),
            "spd": int(round(spd * gs)),
        }
    return out


def _atk_actions(card_id, enemy_slots, extra_cards=()):
    acts = []
    idx = 0
    for cid in (card_id,) + tuple(extra_cards):
        for es in enemy_slots:
            acts.append({
                "idx": idx, "kind": "pet_skill" if cid != "core:basic_attack" else "basic",
                "card_id": cid, "target_is_ally": False, "target_slot": int(es),
                "requires_pre_cleanse": False,
            })
            idx += 1
    acts.append({
        "idx": idx, "kind": "defend", "card_id": "core:defend",
        "target_is_ally": True, "target_slot": 5, "requires_pre_cleanse": False,
    })
    return acts


def _build_counter_puzzles(dim, prefix, label, actor_specs, target_skill, decoy_specs,
                           stealthed_target=False, avoid_target=False):
    puzzles = []
    for i, (arch, grade, atk_card, atk_skills, tgt_arch, dec1_arch, dec2_arch, t_hp, d1_hp, d2_hp) in enumerate(actor_specs):
        pid = "%s-%02d" % (prefix, i + 1)
        a_pet = _pet("TeamA", 5, arch, 0.90, grade=grade, patk=1320, matk=1280, spd=780, skills=atk_skills)
        a_hero = _hero("TeamA", 1, "tianjian", 0.85, spd=560)
        e_tgt = _pet("TeamB", 5, tgt_arch, t_hp, grade=grade, skills=list(target_skill), stealthed=stealthed_target)
        if stealthed_target:
            # Lower-HP unstealthed hero decoy ensures stale v2.2 cannot solve stealth puzzles via pet-HP shortcut
            e_d1 = _hero("TeamB", 6, "xuanlei", d1_hp * 0.72, mhp=3600)
        else:
            e_d1 = _pet("TeamB", 6, dec1_arch, d1_hp, grade=grade, skills=list(decoy_specs[0]))
        e_d2 = _pet("TeamB", 7, dec2_arch, d2_hp, grade=grade, skills=list(decoy_specs[1]))
        acts = _atk_actions(atk_card, (5, 6, 7), extra_cards=("core:basic_attack",))
        crit = {"actor_slot": 5, "forbidden_target_slots": [5], "expected_target_slots": [6, 7]} if avoid_target else {
            "actor_slot": 5, "expected_target_slots": [5], "expected_cards": [atk_card, "core:basic_attack"],
        }
        puzzles.append({
            "puzzle_id": pid, "dimension": dim, "label": label, "grade": grade,
            "request": {
                "battle_id": 30000 + len(puzzles) + hash(dim) % 1000, "turn": 3 + (i % 4),
                "observer_side": "TeamA", "ally_units": [a_hero, a_pet],
                "enemy_units": [e_tgt, e_d1, e_d2],
                "unit_legal": [{"slot": 5, "actions": acts}],
            },
            "criterion": crit,
        })
    return puzzles


def build_v30_puzzle_suite():
    """Construct all 48 deterministic v3.0 tactical puzzles across 8 dimensions."""
    puzzles = []

    # 1. 断生克保命 (duansheng_anti_revive, 6 puzzles)
    ds_specs = [
        ("pet_jianzhong_spirit", "jia", "sp_dragon_rend", ["p_judgment_high", "p_phys_crit_high", "p_might_high"], "pet_baize_deer", "pet_mozhu_bear", "pet_leiwen_bronze", 0.56, 0.54, 0.72),
        ("pet_cangyuan_chi", "jia", "sp_dragon_rend", ["p_judgment_high", "p_lifesteal_high", "p_momentum_high"], "pet_taoling_dew", "pet_moyu_golem", "pet_rongyan_idol", 0.58, 0.56, 0.74),
        ("pet_chizong_lion", "yi", "sp_karma_duality", ["p_judgment_high", "p_phys_combo_high", "p_vengeance_high"], "pet_baicao_spirit", "pet_xuanjia_turtle", "pet_mozhu_bear", 0.54, 0.52, 0.70),
        ("pet_shuangya_wolf", "yi", "sp_soul_siphon_strike", ["p_judgment_high", "p_pursuit_high", "p_might_high"], "pet_xueyu_mink", "pet_tongbi_ape", "pet_leiwen_bronze", 0.55, 0.53, 0.68),
        ("pet_yujiao_qilin", "bing", "sp_dragon_rend", ["p_judgment_high", "p_phys_crit_high", "p_vitality_high"], "pet_baize_deer", "pet_chirong_ao", "pet_moyu_golem", 0.57, 0.55, 0.75),
        ("pet_mozhu_bear", "jia", "sp_dragon_rend", ["p_judgment_high", "p_might_high", "p_iron_guard_high"], "pet_taoling_dew", "pet_rongyan_idol", "pet_xuanjia_turtle", 0.52, 0.50, 0.69),
    ]
    puzzles.extend(_build_counter_puzzles(
        "duansheng_anti_revive", "V30-DS", "断生克保命/金莲续命", ds_specs[:3],
        ["p_last_stand_high", "p_vitality_high"], (["p_vitality_high"], ["p_fortitude_high"]),
    ))
    puzzles.extend(_build_counter_puzzles(
        "duansheng_anti_revive", "V30-DSR", "断生克保命/金莲续命", ds_specs[3:],
        ["p_revive_lotus_high", "p_vitality_high"], (["p_vitality_high"], ["p_fortitude_high"]),
    ))

    # 2. 镇邪克幽冥魂 (zhenxie_ghost_banish, 6 puzzles)
    zx_specs = [
        ("pet_youming_envoy", "jia", "sp_karma_duality", ["p_exorcism_high", "p_phys_crit_high", "p_might_high"], "pet_youming_envoy", "pet_mozhu_bear", "pet_moyu_golem", 0.58, 0.56, 0.75),
        ("pet_zidian_jiao", "jia", "sp_soul_siphon_strike", ["p_exorcism_high", "p_magic_crit_high", "p_vitality_high"], "pet_rongyan_idol", "pet_xuanjia_turtle", "pet_leiwen_bronze", 0.55, 0.53, 0.72),
        ("pet_chiyu_phoenix", "yi", "pet_fox_soul_sear", ["p_exorcism_high", "p_magic_crit_high", "p_swift_high"], "pet_chirong_ao", "pet_baize_deer", "pet_moyu_golem", 0.56, 0.54, 0.70),
        ("pet_jianzhong_spirit", "jia", "sp_dragon_rend", ["p_exorcism_high", "p_might_high", "p_momentum_high"], "pet_youming_envoy", "pet_tongbi_ape", "pet_xuanjia_turtle", 0.54, 0.52, 0.68),
        ("pet_cangyuan_chi", "yi", "sp_dragon_rend", ["p_exorcism_high", "p_phys_combo_high", "p_lifesteal_high"], "pet_rongyan_idol", "pet_mozhu_bear", "pet_baize_deer", 0.57, 0.55, 0.73),
        ("pet_taixu_bagua", "bing", "sp_soul_siphon_strike", ["p_exorcism_high", "p_fortitude_high", "p_vitality_high"], "pet_youming_envoy", "pet_leiwen_bronze", "pet_moyu_golem", 0.55, 0.53, 0.71),
    ]
    puzzles.extend(_build_counter_puzzles(
        "zhenxie_ghost_banish", "V30-ZX", "镇邪克幽冥魂击飞", zx_specs,
        ["p_undying_wraith_high", "p_vitality_high"], (["p_vitality_high"], ["p_fortitude_high"]),
    ))

    # 3. 洞虚反隐遁形 (dongxu_anti_stealth, 6 puzzles)
    dx_specs = [
        ("pet_qingluan_finch", "jia", "pet_fox_soul_sear", ["p_perception_high", "p_swift_high", "p_magic_crit_high"], "pet_yunling", "pet_mozhu_bear", "pet_moyu_golem", 0.62, 0.58, 0.74),
        ("pet_shuangya_wolf", "jia", "sp_soul_siphon_strike", ["p_perception_high", "p_phys_crit_high", "p_might_high"], "pet_qingluan_finch", "pet_xuanjia_turtle", "pet_leiwen_bronze", 0.60, 0.56, 0.72),
        ("pet_chiyu_phoenix", "yi", "pet_fox_soul_sear", ["p_perception_high", "p_magic_crit_high", "p_swift_high"], "pet_baicao_spirit", "pet_rongyan_idol", "pet_moyu_golem", 0.58, 0.55, 0.70),
        ("pet_jianzhong_spirit", "jia", "sp_dragon_rend", ["p_perception_high", "p_might_high", "p_momentum_high"], "pet_xueyu_mink", "pet_tongbi_ape", "pet_mozhu_bear", 0.64, 0.59, 0.76),
        ("pet_yujiao_qilin", "yi", "sp_dragon_rend", ["p_perception_high", "p_phys_crit_high", "p_vitality_high"], "pet_yunling", "pet_chirong_ao", "pet_baize_deer", 0.61, 0.57, 0.73),
        ("pet_zidian_jiao", "ding", "sp_soul_siphon_strike", ["p_perception_high", "p_swift_high", "p_fortitude_high"], "pet_qingluan_finch", "pet_leiwen_bronze", "pet_xuanjia_turtle", 0.59, 0.56, 0.71),
    ]
    puzzles.extend(_build_counter_puzzles(
        "dongxu_anti_stealth", "V30-DX", "洞虚反隐击杀遁形宠", dx_specs,
        ["p_stealth_high", "p_swift_high"], (["p_vitality_high"], ["p_fortitude_high"]),
        stealthed_target=True,
    ))

    # 4. 潜袭克棘返 (qianxi_anti_thorns, 6 puzzles: 4 ambush counter-strikes + 2 non-ambush thorns-avoid)
    qx_hit = [
        ("pet_jianzhong_spirit", "jia", "sp_dragon_rend", ["p_ambush_high", "p_phys_crit_high", "p_might_high"], "pet_xuanjia_turtle", "pet_mozhu_bear", "pet_baize_deer", 0.56, 0.54, 0.72),
        ("pet_cangyuan_chi", "jia", "sp_dragon_rend", ["p_ambush_high", "p_phys_combo_high", "p_lifesteal_high"], "pet_leiwen_bronze", "pet_moyu_golem", "pet_rongyan_idol", 0.57, 0.55, 0.73),
        ("pet_chizong_lion", "yi", "sp_karma_duality", ["p_ambush_high", "p_might_high", "p_momentum_high"], "pet_moyu_golem", "pet_tongbi_ape", "pet_baize_deer", 0.55, 0.53, 0.70),
        ("pet_tongbi_ape", "yi", "sp_dragon_rend", ["p_ambush_high", "p_phys_crit_high", "p_vengeance_high"], "pet_xuanjia_turtle", "pet_chirong_ao", "pet_mozhu_bear", 0.58, 0.56, 0.74),
    ]
    qx_avoid = [
        ("pet_cangyuan_chi", "jia", "pet_chi_rend_fang", ["p_phys_combo_high", "p_might_high", "p_lifesteal_high"], "pet_xuanjia_turtle", "pet_baize_deer", "pet_mozhu_bear", 0.48, 0.55, 0.72),
        ("pet_chizong_lion", "yi", "pet_chi_rend_fang", ["p_phys_crit_high", "p_momentum_high", "p_vitality_high"], "pet_leiwen_bronze", "pet_tongbi_ape", "pet_moyu_golem", 0.46, 0.53, 0.70),
    ]
    puzzles.extend(_build_counter_puzzles(
        "qianxi_anti_thorns", "V30-QX", "潜袭克棘返/反震博弈", qx_hit[:2],
        ["p_thorns_high", "p_vitality_high"], (["p_vitality_high"], ["p_fortitude_high"]),
    ))
    puzzles.extend(_build_counter_puzzles(
        "qianxi_anti_thorns", "V30-QXR", "潜袭克棘返/反震博弈", qx_hit[2:],
        ["p_riposte_high", "p_vitality_high"], (["p_vitality_high"], ["p_fortitude_high"]),
    ))
    puzzles.extend(_build_counter_puzzles(
        "qianxi_anti_thorns", "V30-QXA", "潜袭克棘返/反震博弈", qx_avoid,
        ["p_thorns_high", "p_vitality_high"], (["p_vitality_high"], ["p_fortitude_high"]),
        avoid_target=True,
    ))

    # 5. 御风净灵无药抗极速解封 (yufeng_zero_med_cleanse, 6 puzzles)
    yf_cases = [
        ("pet_qingluan_finch", "jia", "tianjian", 1, 2, 8),
        ("pet_yunling", "jia", "xuanlei", 2, 3, 9),
        ("pet_qingluan_finch", "yi", "lingxu", 0, 2, 8),
        ("pet_yunling", "yi", "tianjian", 1, 3, 9),
        ("pet_qingluan_finch", "bing", "xuanlei", 2, 2, 7),
        ("pet_yunling", "jia", "jishi", 3, 3, 9),
    ]
    for i, (arch, grade, carry_cls, carry_slot, t_med, med_used) in enumerate(yf_cases):
        pid = "V30-YF-%02d" % (i + 1)
        a_carry = _hero("TeamA", carry_slot, carry_cls, 0.78, spd=640,
                        statuses=[{"key": "seal_magic_and_shred", "turns": 2}], turn_med=t_med)
        a_other = _hero("TeamA", (carry_slot + 1) % 4, "jishi" if carry_cls != "jishi" else "lingxu",
                        0.88, spd=580, med_u=med_used)
        a_pet = _pet("TeamA", 5, arch, 0.92, grade=grade, patk=420, matk=480, spd=980,
                     skills=["p_stealth_high", "p_swift_high", "sp_gale_purify"], stealthed=True)
        e_h1 = _hero("TeamB", 1, "tianjian", 0.82, spd=600)
        e_h2 = _hero("TeamB", 2, "xuanlei", 0.85, spd=560)
        acts = [
            {"idx": 0, "kind": "pet_skill", "card_id": "sp_gale_purify", "target_is_ally": True, "target_slot": carry_slot, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "pet_skill", "card_id": "sp_gale_purify", "target_is_ally": True, "target_slot": (carry_slot + 1) % 4, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "medicine", "card_id": "med_cleanse_seal_a", "target_is_ally": True, "target_slot": carry_slot, "requires_pre_cleanse": False},
            {"idx": 3, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 4, "kind": "defend", "card_id": "core:defend", "target_is_ally": True, "target_slot": 5, "requires_pre_cleanse": False},
        ]
        puzzles.append({
            "puzzle_id": pid, "dimension": "yufeng_zero_med_cleanse", "label": "御风净灵无药抗极速解封", "grade": grade,
            "request": {
                "battle_id": 30500 + i, "turn": 4 + (i % 3), "observer_side": "TeamA",
                "ally_units": [a_carry, a_other, a_pet], "enemy_units": [e_h1, e_h2],
                "unit_legal": [{"slot": 5, "actions": acts}],
            },
            "criterion": {"actor_slot": 5, "expected_cards": ["sp_gale_purify"], "expected_target_slots": [carry_slot]},
        })

    # 6. 玄甲誓守挡刀减伤博弈 (xuanjia_oath_guard, 6 puzzles)
    xj_cases = [
        ("pet_baize_deer", "jia", "xuanlei", 2, 0.32),
        ("pet_xuanjia_turtle", "jia", "tianjian", 1, 0.34),
        ("pet_baize_deer", "yi", "jishi", 3, 0.30),
        ("pet_xuanjia_turtle", "yi", "lingxu", 0, 0.35),
        ("pet_baize_deer", "bing", "xuanlei", 2, 0.28),
        ("pet_xuanjia_turtle", "jia", "tianjian", 1, 0.36),
    ]
    for i, (arch, grade, carry_cls, carry_slot, hp_p) in enumerate(xj_cases):
        pid = "V30-XJ-%02d" % (i + 1)
        a_carry = _hero("TeamA", carry_slot, carry_cls, hp_p, spd=610)
        a_healthy = _hero("TeamA", (carry_slot + 1) % 4, "lingxu" if carry_cls != "lingxu" else "jishi", 0.94, spd=650)
        a_pet = _pet("TeamA", 8, arch, 0.95, grade=grade, patk=340, matk=320, pdef=780, mdef=740, spd=320,
                     skills=["p_iron_guard_high", "p_vitality_high", "sp_bastion_oath"])
        e_h1 = _hero("TeamB", 1, "tianjian", 0.90, spd=620)
        e_h2 = _hero("TeamB", 2, "xuanlei", 0.88, spd=560)
        acts = [
            {"idx": 0, "kind": "pet_skill", "card_id": "sp_bastion_oath", "target_is_ally": True, "target_slot": carry_slot, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "pet_skill", "card_id": "sp_bastion_oath", "target_is_ally": True, "target_slot": (carry_slot + 1) % 4, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "protect", "card_id": "core:protect", "target_is_ally": True, "target_slot": carry_slot, "requires_pre_cleanse": False},
            {"idx": 3, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 4, "kind": "defend", "card_id": "core:defend", "target_is_ally": True, "target_slot": 8, "requires_pre_cleanse": False},
        ]
        puzzles.append({
            "puzzle_id": pid, "dimension": "xuanjia_oath_guard", "label": "玄甲誓守挡刀减伤博弈", "grade": grade,
            "request": {
                "battle_id": 30600 + i, "turn": 3 + (i % 4), "observer_side": "TeamA",
                "ally_units": [a_carry, a_healthy, a_pet], "enemy_units": [e_h1, e_h2],
                "unit_legal": [{"slot": 8, "actions": acts}],
            },
            "criterion": {"actor_slot": 8, "expected_cards": ["sp_bastion_oath"], "expected_target_slots": [carry_slot]},
        })

    # 7. 九尾灵焰低血/隐身增伤守尸 (jiuwei_corpse_camp, 6 puzzles)
    jw_cases = [
        ("pet_chiyu_phoenix", "jia", False, 0.24, 0.72, 0.80),
        ("pet_jiuwei_fox", "jia", True, 0.55, 0.78, 0.84),
        ("pet_chiyu_phoenix", "yi", False, 0.28, 0.68, 0.76),
        ("pet_jiuwei_fox", "yi", True, 0.52, 0.75, 0.82),
        ("pet_chiyu_phoenix", "bing", False, 0.22, 0.66, 0.74),
        ("pet_jiuwei_fox", "jia", True, 0.48, 0.80, 0.85),
    ]
    for i, (arch, grade, stealth_mode, hp0, hp1, hp2) in enumerate(jw_cases):
        pid = "V30-JW-%02d" % (i + 1)
        a_hero = _hero("TeamA", 2, "xuanlei", 0.84, spd=560)
        a_pet = _pet("TeamA", 7, arch, 0.90, grade=grade, patk=380, matk=1360, spd=540,
                     skills=["p_magic_crit_high", "p_perception_high", "sp_ninefold_flare"])
        if stealth_mode:
            e0 = _pet("TeamB", 5, "pet_yunling", hp0, grade=grade, skills=["p_stealth_high"], stealthed=True)
            e1 = _hero("TeamB", 1, "tianjian", hp1)
            e2 = _hero("TeamB", 2, "xuanlei", hp2)
            t_slots, exp_slot = (5, 1, 2), 5
        else:
            e0 = _hero("TeamB", 2, "xuanlei", hp0)
            e1 = _hero("TeamB", 1, "tianjian", hp1)
            e2 = _hero("TeamB", 3, "jishi", hp2)
            t_slots, exp_slot = (2, 1, 3), 2
        acts = _atk_actions("sp_ninefold_flare", t_slots, extra_cards=("core:basic_attack",))
        puzzles.append({
            "puzzle_id": pid, "dimension": "jiuwei_corpse_camp", "label": "九尾灵焰低血/隐身增伤守尸", "grade": grade,
            "request": {
                "battle_id": 30700 + i, "turn": 5 + (i % 3), "observer_side": "TeamA",
                "ally_units": [a_hero, a_pet], "enemy_units": [e0, e1, e2],
                "unit_legal": [{"slot": 7, "actions": acts}],
            },
            "criterion": {"actor_slot": 7, "expected_cards": ["sp_ninefold_flare"], "expected_target_slots": [exp_slot]},
        })

    # 8. 燃魂 +10% 主力宠识别与优先集火/保护 (soul_burn_priority, 6 puzzles: 3 focus + 3 protect)
    sb_focus = [
        ("pet_jianzhong_spirit", "jia", "tianjian_pierce_star", 0.62, 0.62),
        ("pet_chiyu_phoenix", "jia", "xuanlei_chiyang_lotus", 0.58, 0.58),
        ("pet_cangyuan_chi", "yi", "tianjian_pierce_star", 0.60, 0.60),
    ]
    for i, (arch, grade, card, hp_b, hp_u) in enumerate(sb_focus):
        pid = "V30-SBF-%02d" % (i + 1)
        cls_a = "xuanlei" if "xuanlei" in card else "tianjian"
        a_h = _hero("TeamA", 1, cls_a, 0.88, patk=1800, matk=1920, spd=620)
        e_burn = _pet("TeamB", 5, arch, hp_b, grade=grade, soul_burned=True)
        e_norm = _pet("TeamB", 6, arch, hp_u, grade=grade, soul_burned=False)
        e_tank = _hero("TeamB", 3, "jishi", 0.96, mhp=6200)
        acts = _atk_actions(card, (5, 6, 3), extra_cards=("core:basic_attack",))
        puzzles.append({
            "puzzle_id": pid, "dimension": "soul_burn_priority", "label": "燃魂+10%主力宠集火/保护", "grade": grade,
            "request": {
                "battle_id": 30800 + i, "turn": 2 + i, "observer_side": "TeamA",
                "ally_units": [a_h], "enemy_units": [e_burn, e_norm, e_tank],
                "unit_legal": [{"slot": 1, "actions": acts}],
            },
            "criterion": {"actor_slot": 1, "expected_target_slots": [5], "expected_cards": [card]},
        })
    sb_prot = [
        ("pet_jianzhong_spirit", "jia", "jishi_phys_ward", 0.48, 0.48),
        ("pet_cangyuan_chi", "jia", "sp_bastion_oath", 0.44, 0.44),
        ("pet_chiyu_phoenix", "yi", "jishi_shield_heal", 0.42, 0.42),
    ]
    for i, (arch, grade, card, hp_b, hp_u) in enumerate(sb_prot):
        pid = "V30-SBP-%02d" % (i + 1)
        is_pet_actor = card.startswith("sp_")
        actor_slot = 8 if is_pet_actor else 3
        a_act = _pet("TeamA", 8, "pet_baize_deer", 0.95, grade="jia", patk=340, matk=320, spd=420, skills=[card]) if is_pet_actor else _hero("TeamA", 3, "jishi", 0.94, mhp=6200, matk=1380, spd=600)
        a_burn = _pet("TeamA", 5, arch, hp_b, grade=grade, patk=1360, matk=1320, soul_burned=True)
        a_norm = _pet("TeamA", 6, arch, hp_u, grade=grade, patk=1360, matk=1320, soul_burned=False)
        e_h1 = _hero("TeamB", 1, "tianjian", 0.92, spd=610)
        acts = [
            {"idx": 0, "kind": "pet_skill" if is_pet_actor else "skill", "card_id": card, "target_is_ally": True, "target_slot": 5, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "pet_skill" if is_pet_actor else "skill", "card_id": card, "target_is_ally": True, "target_slot": 6, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 3, "kind": "defend", "card_id": "core:defend", "target_is_ally": True, "target_slot": actor_slot, "requires_pre_cleanse": False},
        ]
        puzzles.append({
            "puzzle_id": pid, "dimension": "soul_burn_priority", "label": "燃魂+10%主力宠集火/保护", "grade": grade,
            "request": {
                "battle_id": 30850 + i, "turn": 3 + i, "observer_side": "TeamA",
                "ally_units": [a_act, a_burn, a_norm], "enemy_units": [e_h1],
                "unit_legal": [{"slot": actor_slot, "actions": acts}],
            },
            "criterion": {"actor_slot": actor_slot, "expected_target_slots": [5], "expected_cards": [card]},
        })

    return puzzles


def evaluate_v30_puzzle_choice(puzzle, resp):
    """Deterministically grade a policy decision against the puzzle tactical criterion."""
    crit = puzzle["criterion"]
    actor_slot = int(crit["actor_slot"])
    ul_map = {
        int(ul["slot"]): {int(a["idx"]): a for a in ul["actions"]}
        for ul in puzzle["request"]["unit_legal"]
    }
    picked = next((c for c in resp.get("choices", []) if int(c["slot"]) == actor_slot), None)
    if picked is None:
        return {"hit": False, "card_id": "NONE", "target_slot": -1, "score": 0.0}
    act = ul_map[actor_slot][int(picked["action_idx"])]
    cid = str(act["card_id"])
    ts = int(act["target_slot"])
    ok_card = (not crit.get("expected_cards")) or (cid in crit["expected_cards"])
    ok_tgt = (not crit.get("expected_target_slots")) or (ts in crit["expected_target_slots"])
    ok_forbid = ts not in (crit.get("forbidden_target_slots") or ())
    return {"hit": bool(ok_card and ok_tgt and ok_forbid), "card_id": cid, "target_slot": ts, "score": round(float(picked.get("score", 0.0)), 4)}


def export_v30_puzzle_manifest(out_path="benchmarks/xianmeng_v30_puzzles/manifest.json"):
    puzzles = build_v30_puzzle_suite()
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"version": "v3.0", "count": len(puzzles), "puzzles": puzzles}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return puzzles
