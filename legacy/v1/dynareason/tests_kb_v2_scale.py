"""10,000-mixed-record determinism and full SHA-256 replay verification for Typed Rule-KB v2."""

import time

from dynareason import (
    active_records, apply_overlay_patch, bulk_insert_records, canonical_hash,
    canonical_json, create_kb_snapshot, decode_kb_log, delete_record,
    encode_kb_log, make_effect_card, make_entity_attr, make_global_rule,
    make_overlay_patch, make_relation_edge, new_kb_state, rebuild_kb_state,
    rollback_kb, update_record,
)


def build_10k_mixed_records(per_kind=2500):
    """Build 10,000 deterministic mixed records across all four KB v2 kinds."""
    records = []
    relations = ("counters", "triggers_on", "blocks", "ignores", "inherits_from", "synergizes_with")
    for i in range(per_kind):
        records.append(make_entity_attr(
            "attr.%04d" % i, "unit_%04d" % (i % 500), "stat_%d" % (i % 5),
            round(100.0 + i * 0.25, 4), "float", "pts", ("tier_%d" % (i % 5),),
            source="scale-gen", valid_time=i % 10,
        ))
        records.append(make_relation_edge(
            "edge.%04d" % i, "mech_%04d" % (i % 400), relations[i % len(relations)],
            "mech_%04d" % ((i * 7 + 3) % 400), weight=round(0.5 + (i % 10) * 0.1, 4),
            modifiers={"priority": i % 4, "ratio": round(1.0 + (i % 5) * 0.05, 4)},
            condition={"op": "cmp", "lhs": "caster.hp_ratio", "cmp": "ge", "rhs": 0.2}
            if i % 3 == 0 else None,
            source="scale-gen", valid_time=i % 10,
        ))
        records.append(make_effect_card(
            "card.%04d" % i, "skill_%04d" % i, "unit_%04d" % (i % 500),
            "pet_skill" if i % 2 == 0 else "skill",
            trigger="active" if i % 4 else "on_hit",
            target_filter={"side": "enemy", "scope": "multi" if i % 3 == 0 else "single",
                           "count": 1 + (i % 3)},
            condition={"op": "cmp", "lhs": "caster.mp", "cmp": "ge", "rhs": 20 + (i % 5) * 10},
            primary_multiplier=round(0.8 + (i % 15) * 0.05, 4),
            secondary_multiplier=round((i % 4) * 0.1, 4),
            effects=({"kind": "damage", "params": {"scale": round(1.0 + (i % 5) * 0.1, 4)}},),
            costs={"mp": 20 + (i % 5) * 10, "cooldown": i % 4},
            source="scale-gen", valid_time=i % 10,
        ))
        records.append(make_global_rule(
            "rule.%04d" % i, "global_rule_%04d" % i,
            "piecewise_table" if i % 2 == 0 else "scalar",
            "scope_%d" % (i % 20),
            {"breakpoints": [0, 1, 2, 3], "values": [0.0, 0.25, 0.5, round(0.75 + (i % 5) * 0.05, 4)]}
            if i % 2 == 0 else round(0.05 + (i % 20) * 0.01, 4),
            source="scale-gen", valid_time=i % 10,
        ))
    assert len(records) == 4 * per_kind
    return tuple(records)


def _run_scenario(records, label):
    t0 = time.perf_counter()
    st = new_kb_state()
    res = bulk_insert_records(st, records, "bulk-10k")
    assert res["ok"] and res["applied"]
    st = res["state"]
    t_bulk = (time.perf_counter() - t0) * 1000.0

    res = create_kb_snapshot(st, "snap-10k")
    assert res["ok"]
    st_snap = res["state"]

    # Incremental update + delete + overlay patch
    t1 = time.perf_counter()
    upd = make_entity_attr("attr.0000", "unit_0000", "stat_0", 999.5, "float", "pts",
                           ("tier_0",), source="scale-gen", version=2, valid_time=20)
    res_u = update_record(st_snap, upd, "upd-0", expected_version=1)
    assert res_u["ok"] and res_u["diff"]["affected_entities"] == ("unit_0000",)
    t_upd = (time.perf_counter() - t1) * 1000.0

    res_d = delete_record(res_u["state"], "edge.0001", "del-1", expected_version=1, valid_time=21)
    assert res_d["ok"]

    patch = make_overlay_patch("ov-10k", [
        {"action": "upsert", "record": make_effect_card(
            "card.0010", "skill_0010", "unit_0010", "pet_skill",
            primary_multiplier=2.25, valid_time=22,
        )},
        {"action": "upsert", "record": make_global_rule(
            "rule.0005", "global_rule_0005", "scalar", "scope_5", 0.42, valid_time=22,
        )},
    ])
    t2 = time.perf_counter()
    res_ov = apply_overlay_patch(res_d["state"], patch, "ov-1")
    assert res_ov["ok"] and res_ov["diff"]["affected_cards"] == ("skill_0010",)
    t_ov = (time.perf_counter() - t2) * 1000.0

    # Full JSON event log encode -> decode -> anti-tamper replay
    t3 = time.perf_counter()
    encoded = encode_kb_log(res_ov["state"]["events"])
    decoded = decode_kb_log(encoded)
    rebuilt = rebuild_kb_state(decoded)
    t_replay = (time.perf_counter() - t3) * 1000.0

    # Rollback to snap-10k
    res_rb = rollback_kb(rebuilt, "snap-10k", "rb-10k")
    assert res_rb["ok"] and res_rb["state"]["records_hash"] == st_snap["records_hash"]

    print(
        "%s: records=%d bulk=%.1fms upd=%.2fms overlay=%.2fms replay=%.1fms state_hash=%s"
        % (label, len(records), t_bulk, t_upd, t_ov, t_replay, res_ov["state"]["state_hash"][:16])
    )
    return res_ov["state"], rebuilt, st_snap


def test_10k_mixed_determinism_and_zero_error_replay():
    recs_fwd = build_10k_mixed_records(2500)
    recs_rev = tuple(reversed(recs_fwd))
    st_a, rebuilt_a, snap_a = _run_scenario(recs_fwd, "run-forward")
    st_b, rebuilt_b, snap_b = _run_scenario(recs_rev, "run-reversed")

    # Zero-error replay on identical event log
    assert st_a["state_hash"] == rebuilt_a["state_hash"]
    assert st_a["records_hash"] == rebuilt_a["records_hash"]
    assert canonical_json(active_records(st_a)) == canonical_json(active_records(rebuilt_a))

    # Order-independent canonical records hash across forward vs reversed 10,000-record ingestion
    assert snap_a["records_hash"] == snap_b["records_hash"]
    assert st_a["records_hash"] == st_b["records_hash"]
    assert canonical_hash(active_records(st_a)) == canonical_hash(active_records(st_b))
    assert len(active_records(st_a)) == 9999  # 10,000 minus 1 deleted edge
    print("PASS test_10k_mixed_determinism_and_zero_error_replay (0 byte diff across 10,000 records)")


if __name__ == "__main__":
    test_10k_mixed_determinism_and_zero_error_replay()
