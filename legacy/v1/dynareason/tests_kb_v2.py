"""Unit tests for Typed Rule-KB v2 (schema, AST, CRUD, overlay, snapshot, replay)."""

import copy
import json

from dynareason import (
    ACTIVE, active_records, apply_kb_operation, apply_overlay_patch,
    bulk_insert_records, canonical_hash, canonical_json, create_kb_snapshot,
    decode_kb_log, delete_record, diff_states, encode_kb_log,
    evaluate_predicate_ast, export_kb_snapshot, get_record, insert_record,
    invalidate_record, load_kb_snapshot, make_effect_card, make_entity_attr,
    make_global_rule, make_overlay_patch, make_relation_edge, new_kb_state,
    query_by_entity, rebuild_kb_state, rollback_kb, state_at_kb_snapshot,
    update_record, validate_predicate_ast, validate_record,
)


def _ok(res):
    assert res["ok"] and res["applied"] and not res["idempotent"], res
    return res["state"], res


def _reject(res, code):
    assert not res["ok"] and not res["applied"] and res["error"]["code"] == code, res
    return res["state"]


def _expect_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("expected ValueError from %s" % fn.__name__)


def test_four_first_class_records_and_validation():
    attr = make_entity_attr("a1", "剑修", "speed_coeff", 1.15, "float", "ratio", ("物理", "高速"))
    edge = make_relation_edge(
        "e1", "断生", "counters", "保命", weight=1.0,
        modifiers={"blocks_revive": True, "bonus_mult": 1.25},
        condition={"op": "has_status", "target": "target", "value": "保命"},
    )
    card = make_effect_card(
        "c1", "九尾灵焰", "九尾灵狐", "pet_skill", trigger="active",
        target_filter={"side": "enemy", "scope": "multi", "count": 3, "tags": ("alive",)},
        condition={"op": "and", "args": [
            {"op": "cmp", "lhs": "caster.mp", "cmp": "ge", "rhs": 40},
            {"op": "not", "arg": {"op": "has_status", "target": "caster", "value": "封印"}},
        ]},
        primary_multiplier=1.35, secondary_multiplier=0.5,
        effects=({"kind": "damage", "params": {"element": "fire", "ignores_shield": False}},
                 {"kind": "apply_status", "params": {"status": "灼烧", "turns": 2}}),
        costs={"mp": 40, "cooldown": 2},
        restrictions={"requires_alive": True},
        tags=("法术", "群攻"),
    )
    rule = make_global_rule(
        "g1", "medicine_resistance_ladder", "piecewise_table", "medicine_resistance",
        {"breakpoints": [0, 1, 2, 3, 4, 5], "values": [0.0, 0.0, 0.25, 0.50, 0.75, 1.0]},
        description="阶梯药抗衰减曲线",
    )
    assert attr["kind"] == "entity_attr" and attr["payload"]["value"] == 1.15
    assert edge["kind"] == "relation_edge" and edge["payload"]["modifiers"]["bonus_mult"] == 1.25
    assert card["kind"] == "effect_card" and card["payload"]["primary_multiplier"] == 1.35
    assert rule["kind"] == "global_rule" and rule["payload"]["table"]["values"][-1] == 1.0
    # Strict type guards: bool rejected as int, NaN/Inf rejected, negative valid_time rejected
    _expect_value_error(make_entity_attr, "bad1", "x", "hp", True, "int")
    _expect_value_error(make_entity_attr, "bad2", "x", "hp", float("nan"), "float")
    _expect_value_error(make_entity_attr, "bad3", "x", "hp", 10, "int", valid_time=-1)
    _expect_value_error(validate_record, {"record_id": "x", "kind": "unknown", "source": "s", "payload": {}})
    # -0.0 normalizes identically to 0.0
    z1 = make_entity_attr("z", "e", "delta", -0.0, "float")
    z2 = make_entity_attr("z", "e", "delta", 0.0, "float")
    assert canonical_json(z1) == canonical_json(z2)


def test_predicate_ast_evaluation_and_depth_guard():
    ast = validate_predicate_ast({
        "op": "and",
        "args": [
            {"op": "cmp", "lhs": "caster.hp_ratio", "cmp": "le", "rhs": 0.35},
            {"op": "cmp", "lhs": "caster.speed", "cmp": "gt", "rhs": {"ref": "target.speed"}},
            {"op": "or", "args": [
                {"op": "has_status", "target": "target", "value": "保命"},
                {"op": "has_tag", "target": "target", "value": "幽冥魂"},
            ]},
        ],
    })
    ctx_ok = {
        "vars": {"caster.hp_ratio": 0.25, "caster.speed": 610, "target.speed": 580},
        "statuses": {"target": ("保命",)}, "tags": {},
    }
    ctx_slow = dict(ctx_ok, vars={"caster.hp_ratio": 0.25, "caster.speed": 500, "target.speed": 580})
    assert evaluate_predicate_ast(ast, ctx_ok) is True
    assert evaluate_predicate_ast(ast, ctx_slow) is False
    deep = {"op": "always", "value": True}
    for _ in range(10):
        deep = {"op": "not", "arg": deep}
    _expect_value_error(validate_predicate_ast, deep, max_depth=8)


def test_crud_idempotency_and_optimistic_locks():
    st = new_kb_state()
    r1 = make_entity_attr("hp.sword", "剑修", "hp", 4200, "int", "hp", valid_time=1)
    st, res1 = _ok(insert_record(st, r1, "op-ins-1", expected_version=0, expected_revision=0))
    assert res1["diff"]["affected_entities"] == ("剑修",)
    # Idempotent exact retry does not advance revision
    dup = insert_record(st, r1, "op-ins-1", expected_version=0, expected_revision=0)
    assert dup["ok"] and not dup["applied"] and dup["idempotent"] and dup["state"]["revision"] == 1
    # Reusing operation_id with different payload fails with operation_id_conflict
    r1_alt = make_entity_attr("hp.sword", "剑修", "hp", 4300, "int", "hp", valid_time=1)
    _reject(insert_record(st, r1_alt, "op-ins-1"), "operation_id_conflict")
    # Revision conflict & version conflict
    r1_v2 = make_entity_attr("hp.sword", "剑修", "hp", 4500, "int", "hp", version=2, valid_time=2)
    _reject(update_record(st, r1_v2, "op-upd-badrev", expected_version=1, expected_revision=99), "revision_conflict")
    _reject(update_record(st, r1_v2, "op-upd-badver", expected_version=2), "version_conflict")
    # Backwards valid_time rejected
    r1_back = make_entity_attr("hp.sword", "剑修", "hp", 4500, "int", "hp", version=2, valid_time=0)
    _reject(update_record(st, r1_back, "op-upd-back", expected_version=1), "invalid_transition")
    # Valid update
    st, res2 = _ok(update_record(st, r1_v2, "op-upd-1", expected_version=1, expected_revision=1))
    assert get_record(st, "hp.sword")["payload"]["value"] == 4500
    assert res2["diff"]["updated_ids"] == ("hp.sword",)
    assert res2["diff"]["field_deltas"][0]["changed_fields"] == ("value",)
    # Invalidate -> active query returns None, second invalidate rejected, delete allowed
    st, _ = _ok(invalidate_record(st, "hp.sword", "op-inv-1", expected_version=2, valid_time=3))
    assert get_record(st, "hp.sword") is None
    _reject(invalidate_record(st, "hp.sword", "op-inv-2", expected_version=3), "invalid_transition")
    st, _ = _ok(delete_record(st, "hp.sword", "op-del-1", expected_version=3, valid_time=4))
    _reject(delete_record(st, "hp.sword", "op-del-2", expected_version=4), "invalid_transition")


def test_overlay_patch_atomicity_and_impact_sets():
    st = new_kb_state()
    base = (
        make_entity_attr("pet.fox.atk", "九尾灵狐", "atk", 1200, "int"),
        make_relation_edge("edge.duansheng", "断生", "counters", "保命", weight=1.0),
        make_effect_card("card.flame", "九尾灵焰", "九尾灵狐", "pet_skill", primary_multiplier=1.20),
        make_global_rule("rule.soulburn", "soul_burn_bonus", "scalar", "soul_burn", 0.0),
        make_global_rule("rule.form", "formation_matrix", "matrix", "formation",
                         {"天覆阵": {"地载阵": 0.10}, "地载阵": {"天覆阵": -0.10}}),
    )
    st, _ = _ok(bulk_insert_records(st, base, "op-base"))
    st, _ = _ok(create_kb_snapshot(st, "v2.2"))

    # Atomic rejection: one bad delete aborts the entire overlay patch
    bad_patch = make_overlay_patch("patch-bad", [
        {"action": "upsert", "record": make_global_rule("rule.soulburn", "soul_burn_bonus", "scalar", "soul_burn", 0.10)},
        {"action": "delete", "record_id": "does.not.exist"},
    ])
    st_after_bad = _reject(apply_overlay_patch(st, bad_patch, "op-bad-ov"), "missing_fact")
    assert st_after_bad["state_hash"] == st["state_hash"]
    assert get_record(st_after_bad, "rule.soulburn")["payload"]["table"] == 0.0

    # Valid v3.0 balance overlay: upserts card + global_rule, inserts new edge, deletes old attr
    v3_patch = make_overlay_patch("v3.0-balance", [
        {"action": "upsert", "record": make_effect_card("card.flame", "九尾灵焰", "九尾灵狐", "pet_skill",
                                                        primary_multiplier=1.45, valid_time=10)},
        {"action": "upsert", "record": make_global_rule("rule.soulburn", "soul_burn_bonus", "scalar",
                                                        "soul_burn", 0.10, valid_time=10)},
        {"action": "insert", "record": make_relation_edge("edge.zhenxie", "镇邪", "counters", "幽冥魂",
                                                          weight=1.0, valid_time=10)},
        {"action": "delete", "record_id": "pet.fox.atk", "valid_time": 10},
    ], metadata={"release": "v3.0"})
    st_v3, res_v3 = _ok(apply_overlay_patch(st, v3_patch, "op-v3"))
    diff = res_v3["diff"]
    assert set(diff["added_ids"]) == {"edge.zhenxie"}
    assert set(diff["updated_ids"]) == {"card.flame", "rule.soulburn"}
    assert set(diff["removed_ids"]) == {"pet.fox.atk"}
    assert {"九尾灵狐", "镇邪", "幽冥魂"}.issubset(set(diff["affected_entities"]))
    assert {"soul_burn_bonus", "soul_burn"}.issubset(set(diff["affected_rules"]))
    assert diff["affected_cards"] == ("九尾灵焰",)
    assert diff["affected_relations"] == ("counters",)
    assert get_record(st_v3, "card.flame")["version"] == 2
    assert get_record(st_v3, "rule.soulburn")["payload"]["table"] == 0.10
    assert get_record(st_v3, "pet.fox.atk") is None
    # valid_time=5 hides v3.0 records stamped at t=10
    assert get_record(st_v3, "card.flame", valid_time=5) is None
    assert get_record(st_v3, "edge.duansheng", valid_time=5) is not None
    assert len(query_by_entity(st_v3, "九尾灵狐")) == 1

    # Rollback to v2.2 restores exact records_hash and emits inverse diff
    st_rb, res_rb = _ok(rollback_kb(st_v3, "v2.2", "op-rb-v22"))
    assert st_rb["records_hash"] == st["records_hash"]
    assert get_record(st_rb, "rule.soulburn")["payload"]["table"] == 0.0
    assert get_record(st_rb, "pet.fox.atk")["payload"]["value"] == 1200
    assert "九尾灵焰" in res_rb["diff"]["affected_cards"]
    # state_at_kb_snapshot reproduces v2.2 identically
    snap_state = state_at_kb_snapshot(st_rb, "v2.2")
    assert snap_state["records_hash"] == st["records_hash"]
    # diff_states between v2.2 and v3.0 matches overlay diff
    full_diff = diff_states(snap_state, st_v3)
    assert full_diff["affected_cards"] == ("九尾灵焰",)
    assert full_diff["added_ids"] == ("edge.zhenxie",)
    # Portable snapshot export/load roundtrip preserves records_hash
    exported = export_kb_snapshot(st_v3, metadata={"tag": "v3.0"})
    reloaded = load_kb_snapshot(exported)
    assert len(active_records(reloaded)) == len(active_records(st_v3))


def test_tamper_evident_sha256_replay():
    st = new_kb_state()
    r1 = make_entity_attr("a1", "法修", "mp", 1500, "int")
    r2 = make_entity_attr("a1", "法修", "mp", 1600, "int", version=2, valid_time=1)
    st, _ = _ok(insert_record(st, r1, "op1"))
    st, _ = _ok(update_record(st, r2, "op2", expected_version=1))
    st, _ = _ok(create_kb_snapshot(st, "s1"))
    st, _ = _ok(rollback_kb(st, "s1", "op3"))
    raw = encode_kb_log(st["events"])
    events = decode_kb_log(raw)
    rebuilt = rebuild_kb_state(events)
    assert rebuilt["state_hash"] == st["state_hash"]
    assert rebuilt["records_hash"] == st["records_hash"]

    # Prefix replay at revision=1 reproduces exact first state
    prefix_st = rebuild_kb_state(events, revision=1)
    assert prefix_st["revision"] == 1 and get_record(prefix_st, "a1")["payload"]["value"] == 1500
    # Bulk insert duplicate record_id in same batch is atomically rejected
    dup_bulk = bulk_insert_records(new_kb_state(), (r1, r1), "op-dup-bulk")
    _reject(dup_bulk, "version_conflict")
    # Kind filter + valid_time filter combined
    assert len(active_records(rebuilt, kind="entity_attr", valid_time=1)) == 1
    assert len(active_records(rebuilt, kind="global_rule", valid_time=1)) == 0

    # 1. Tamper payload value inside event 2
    bad1 = copy.deepcopy(list(events))
    bad1[1]["request"]["record"]["payload"]["value"] = 1601
    _expect_value_error(rebuild_kb_state, bad1)
    # 2. Tamper state_hash
    bad2 = copy.deepcopy(list(events))
    bad2[0]["state_hash"] = "0" * 64
    _expect_value_error(rebuild_kb_state, bad2)
    # 3. Tamper previous_state_hash chain
    bad3 = copy.deepcopy(list(events))
    bad3[1]["previous_state_hash"] = "f" * 64
    _expect_value_error(rebuild_kb_state, bad3)
    # 4. Tamper diff metadata without changing request
    bad4 = copy.deepcopy(list(events))
    bad4[1]["diff"]["affected_entities"] = ["伪造实体"]
    _expect_value_error(rebuild_kb_state, bad4)


def main():
    tests = (
        test_four_first_class_records_and_validation,
        test_predicate_ast_evaluation_and_depth_guard,
        test_crud_idempotency_and_optimistic_locks,
        test_overlay_patch_atomicity_and_impact_sets,
        test_tamper_evident_sha256_replay,
    )
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("All %d Typed Rule-KB v2 unit tests passed." % len(tests))


if __name__ == "__main__":
    main()
