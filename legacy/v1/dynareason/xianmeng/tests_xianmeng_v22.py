"""Unit tests for 《仙盟问道》 v2.2 zero-shot KB compilation and turn bridge (TODO #17).

Zero classes; strictly <= 400 lines. Runs on CPU without disturbing GPU workloads.
"""

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.xianmeng.eval_v22 import render_v22_zeroshot_report
from dynareason.xianmeng.kb_bridge import (
    decide_xianmeng_turn_zeroshot, load_frozen_dynareason_core,
)
from dynareason.xianmeng.kb_compiler import compile_xianmeng_kb_v2


def _make_sample_partial_obs():
    ally_units = [
        {
            "unit_ref": {"side": "TeamA", "slot": 0}, "is_pet": False, "class_id": "lingxu",
            "alive": True, "hp": 3600, "max_hp": 4627, "mp": 1000, "shield": 0, "rage": 80,
            "statuses": [{"key": "seal_immune", "turns": 2}],
            "stats": {"patk": 813, "matk": 1257, "pdef": 1072, "mdef": 893, "spd": 998},
        },
        {
            "unit_ref": {"side": "TeamA", "slot": 1}, "is_pet": False, "class_id": "tianjian",
            "alive": True, "hp": 4200, "max_hp": 4627, "mp": 800, "shield": 0, "rage": 85,
            "statuses": [{"key": "seal_magic_and_shred", "turns": 2}],
            "stats": {"patk": 1785, "matk": 964, "pdef": 958, "mdef": 839, "spd": 591},
        },
        {
            "unit_ref": {"side": "TeamA", "slot": 5}, "is_pet": True, "pet_archetype_id": "pet_yunling",
            "alive": True, "hp": 3000, "max_hp": 3112, "mp": 700, "shield": 0, "rage": 0,
            "statuses": [], "pet_traits": ["perception"],
            "stats": {"patk": 408, "matk": 408, "pdef": 513, "mdef": 542, "spd": 720},
        },
    ]
    enemy_units = [
        {
            "unit_ref": {"side": "TeamB", "slot": 2}, "is_pet": False, "class_id": "xuanlei",
            "alive": True, "hp": 2200, "max_hp": 4427, "shield": 0, "statuses": [],
            "is_stealthed": False,
        },
        {
            "unit_ref": {"side": "TeamB", "slot": 5}, "is_pet": True, "visible_pet_archetype_id": "pet_yunling",
            "alive": True, "hp": 2100, "max_hp": 3112, "shield": 0, "statuses": [{"key": "stealth", "turns": 2}],
            "is_stealthed": True,
        },
    ]
    unit_legal = [
        {"slot": 0, "actions": [
            {"idx": 0, "kind": "skill", "card_id": "lingxu_fengshen_seal", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "lingxu_chengxin_cleanse", "target_is_ally": True, "target_slot": 0, "requires_pre_cleanse": False},
            {"idx": 2, "kind": "skill", "card_id": "lingxu_taiyi_thunder", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
        ]},
        {"slot": 1, "actions": [
            {"idx": 0, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "skill", "card_id": "tianjian_triple_slash", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": True},
        ]},
        {"slot": 5, "actions": [
            {"idx": 0, "kind": "pet_skill", "card_id": "pet_yunling_swift_cleanse", "target_is_ally": True, "target_slot": 1, "requires_pre_cleanse": False},
            {"idx": 1, "kind": "basic", "card_id": "core:basic_attack", "target_is_ally": False, "target_slot": 2, "requires_pre_cleanse": False},
        ]},
    ]
    return {
        "battle_id": 42, "turn": 2, "observer_side": "TeamA",
        "ally_units": ally_units, "enemy_units": enemy_units, "unit_legal": unit_legal,
    }


def run_all_tests():
    ckpt = "dynareason/meta_combat/dynareason_v2_metarl.pt"
    kb = "dynareason/data/compiled/xianmeng_kb_v22.json"
    frozen, cfg, sha_before, dev = load_frozen_dynareason_core(ckpt, device="cpu")
    assert dev == "cpu"
    assert all(not v.requires_grad for v in frozen.values())

    ckb = compile_xianmeng_kb_v2(kb, frozen, cfg, device="cpu")
    assert ckb["active_records"] == 647, ckb["active_records"]
    assert ckb["num_cards"] >= 100, ckb["num_cards"]
    # Verify medicine_resistance_ladder ascending penalty -> effectiveness [1.0, 1.0, 0.75, 0.50]
    med_eff = ckb["glob_base"][7:11].tolist()
    assert med_eff == [1.0, 1.0, 0.75, 0.5], f"bad med_decay: {med_eff}"
    # Verify charge_up & counter_stance do not masquerade as instant attacks
    assert float(ckb["cards"]["tianjian_cangfeng_strike"]["num"][0]) == 0.0
    assert float(ckb["cards"]["tianjian_counter_guard"]["num"][0]) == 0.0
    assert float(ckb["cards"]["art_suohun_bell"]["num"][0]) <= 0.10
    assert float(ckb["cards"]["jishi_phys_ward"]["num"][2]) >= 0.80
    assert "jishi" in ckb["scales"]["support_classes"]

    # Zero-shot turn decision & byte-exact SHA lock
    ep_store = {}
    req = _make_sample_partial_obs()
    out = decide_xianmeng_turn_zeroshot(req, ckb, frozen, cfg, ep_store, num_steps=4, device="cpu")
    by_slot = {c["slot"]: c["action_idx"] for c in out["choices"]}
    assert set(by_slot.keys()) == {0, 1, 5}
    # Slot 0 has seal_immune (NOT sealed) -> should NOT self-cleanse (action_idx != 1)
    assert by_slot[0] != 1, f"seal_immune false positive triggered self-cleanse: {out}"
    # Slot 5 should pre-cleanse sealed slot 1 -> unlocking slot 1 triple_slash
    assert by_slot[5] == 0, f"expected pre-cleanse on sealed slot 1: {out}"
    assert core_parameter_sha256(frozen) == sha_before

    # Smoke test report renderer
    md = render_v22_zeroshot_report({
        "source_tree_sha256": "abc", "server_stats": {
            "total_params": 5157132, "core_sha256_before": sha_before,
            "active_records": 647, "num_cards": ckb["num_cards"],
            "compile_ms": 9.1, "compiled_weight_kb": 117.2,
        },
        "puzzles_zeroshot": {
            "top1_hit_rate_pct": 100.0, "top1_hits": 60, "total_puzzles": 60,
            "criterion_hit_rate_pct": 91.67, "mean_q_loss": 0.0978, "avg_latency_ms": 420.0,
            "categories": [], "items": [],
        },
        "h2h_crn": {"vs_legacy": {
            "battles": 40, "model_a_wins": 32.0, "model_a_winrate_pct": 80.0,
            "elo_delta": 240.8, "avg_turns": 6.5, "avg_turn_us_a": 420000,
        }},
        "baselines_puzzles": [],
        "gates": {
            "frozen_sha_unchanged": True, "compile_lt_50ms": True,
            "puzzles_top1_ge_80pct": True, "h2h_vs_legacy_ge_60pct": True,
        },
    })
    assert "PASS" in md and "optimizer_steps == 0" in md
    print("ALL_XIANMENG_V22_TESTS_PASSED", {
        "cpu_compile_ms": ckb["compile_ms"], "sha16": sha_before[:16], "choices": by_slot,
    })


if __name__ == "__main__":
    run_all_tests()
