"""M2 core schema, CRUD, snapshot, rollback, and replay tests."""

import json

import torch

from common import parameter_sha256
from model import init_params
from versioned_facts import (
    active_facts, apply_operation, create_snapshot, decode_event_log, delete_fact,
    encode_event_log, get_fact, insert_fact, invalidate_fact, new_fact_state,
    rebuild_state, rollback, state_at_snapshot, update_fact, version_trace,
)
from versioned_runtime import (
    apply_runtime_update, cached_query, compare_query_responses, compile_fact_memory,
    make_runtime, read_query, rebuild_runtime,
)
from versioned_schema import make_fact, validate_fact


def _fact(fact_id="f1", subject="alice", relation="knows", object="bob",
          version=1, valid_time=0, confidence=1.0, source="test"):
    return make_fact(fact_id, subject, relation, object, source, version,
                     valid_time, confidence)


def _ok(result):
    assert result["ok"] and result["applied"] and not result["idempotent"], result
    return result["state"]


def _reject(result, code):
    assert not result["ok"] and result["error"]["code"] == code, result
    assert not result["applied"]
    return result["state"]


def _reject_rebuild(events, message=None):
    try:
        rebuild_state(events)
    except ValueError as exc:
        if message is not None:
            assert message in str(exc), exc
        return
    raise AssertionError("semantically tampered event log was accepted")


def _params():
    return init_params(dim=8, hidden=12, seed=71, device="cpu")


def _runtime(facts=()):
    state = new_fact_state()
    for index, fact in enumerate(facts):
        state = _ok(insert_fact(state, fact, "seed-%d" % index))
    return make_runtime(_params(), state)


def test_schema_validation():
    fact = _fact(confidence=0.25, valid_time=2.5)
    assert tuple(fact) == (
        "fact_id", "subject", "relation", "object", "source", "version",
        "valid_time", "confidence",
    )
    assert validate_fact(dict(fact)) == fact
    bad_values = [
        ("version", 0), ("version", True), ("confidence", -0.1),
        ("confidence", 1.1), ("confidence", float("nan")),
        ("confidence", True), ("valid_time", -1),
        ("valid_time", float("inf")), ("source", ""), ("subject", " "),
    ]
    for field, value in bad_values:
        bad = dict(fact)
        bad[field] = value
        try:
            validate_fact(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted invalid %s=%r" % (field, value))
    for bad in (dict(fact, extra=1), {k: v for k, v in fact.items() if k != "source"}):
        try:
            validate_fact(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted non-unified fact schema")


def test_unicode_facts_compile_query_and_replay():
    fact = _fact(
        "事实-一", subject="爱丽丝🌍", relation="认识", object="鲍勃",
        source="来源-δ", confidence=0.75,
    )
    state = _ok(insert_fact(new_fact_state(), fact, "插入-1"))
    runtime = make_runtime(_params(), state)
    response = read_query(runtime, "爱丽丝🌍", "认识")
    assert response["found"] and response["objects"] == ("鲍勃",)
    assert response["fact_ids"] == ("事实-一",)
    assert ("爱丽丝🌍", 8, "cpu") in runtime["symbol_cache"]
    repeated = compile_fact_memory((fact,), runtime["params"], runtime["symbol_cache"])
    assert torch.equal(repeated["keys"], runtime["memory"]["keys"])
    assert torch.equal(repeated["values"], runtime["memory"]["values"])
    rebuilt = rebuild_state(decode_event_log(encode_event_log(state["events"])))
    assert rebuilt["records"] == state["records"]
    assert rebuilt["state_hash"] == state["state_hash"]


def test_crud_idempotency_conflicts_and_trace():
    state = new_fact_state()
    state = _ok(insert_fact(state, _fact(), "i1", expected_revision=0))
    events = state["events"]
    retry = insert_fact(state, _fact(), "i1", expected_revision=0)
    assert retry["ok"] and retry["idempotent"] and not retry["applied"]
    assert retry["state"] is state and state["events"] is events
    _reject(insert_fact(state, _fact(object="mallory"), "i1"), "operation_id_conflict")
    _reject(insert_fact(state, _fact(fact_id="other"), "bad-rev",
                        expected_revision=0), "revision_conflict")
    _reject(insert_fact(state, _fact(), "duplicate"), "version_conflict")
    updated = _fact(object="carol", version=2, valid_time=3, confidence=0.8)
    state = _ok(update_fact(state, updated, "u2", expected_version=1))
    assert get_fact(state, "f1") == updated
    retry = update_fact(state, updated, "u2", expected_version=1)
    assert retry["idempotent"] and retry["state"] is state
    _reject(update_fact(state, updated, "u2-new-id", expected_version=2),
            "version_conflict")
    _reject(update_fact(state, updated, "u2-wrong-version", expected_version=1),
            "version_conflict")
    _reject(update_fact(state, updated, "u2-wrong-revision", expected_version=2,
                        expected_revision=0), "revision_conflict")
    assert update_fact(state, updated, "u2", expected_version=1)["idempotent"]
    _reject(update_fact(state, _fact(version=3), "stale", expected_version=1),
            "version_conflict")
    _reject(update_fact(state, _fact(version=4), "skip", expected_version=2),
            "version_conflict")
    _reject(update_fact(state, _fact(version=3, valid_time=2), "time-back",
                        expected_version=2), "invalid_transition")
    state = _ok(invalidate_fact(state, "f1", "x3", expected_version=2, valid_time=4))
    assert get_fact(state, "f1") is None and active_facts(state) == ()
    reactivated = _fact(object="dave", version=4, valid_time=4)
    state = _ok(update_fact(state, reactivated, "u4", expected_version=3))
    state = _ok(delete_fact(state, "f1", "d5", expected_version=4, valid_time=5))
    assert get_fact(state, "f1") is None
    _reject(update_fact(state, _fact(version=6), "deleted-update"), "invalid_transition")
    _reject(delete_fact(state, "f1", "deleted-delete"), "invalid_transition")
    _reject(invalidate_fact(state, "f1", "deleted-invalidate"), "invalid_transition")
    _reject(insert_fact(state, _fact(), "deleted-insert"), "invalid_transition")
    _reject(delete_fact(state, "missing", "missing-delete"), "missing_fact")
    trace = version_trace(state, "f1")
    assert [row["operation"] for row in trace] == [
        "insert", "update", "invalidate", "update", "delete",
    ]
    assert [row["to_version"] for row in trace] == [1, 2, 3, 4, 5]
    assert len(trace) == len(state["events"])


def test_general_sparse_update_has_no_donor_swap():
    first = _fact("f1", "a", "r", "b")
    second = _fact("f2", "donor", "r", "c")
    third = _fact("f3", "a", "r", "d")  # Multiple objects per edge are supported.
    state = new_fact_state()
    for index, fact in enumerate((first, second, third)):
        state = _ok(insert_fact(state, fact, "i%d" % index))
    state = _ok(update_fact(state, _fact("f1", "a", "r", "c", version=2), "u1", 1))
    assert get_fact(state, "f2") == second and get_fact(state, "f3") == third
    state = _ok(delete_fact(state, "f1", "d1", expected_version=2))
    assert get_fact(state, "f2") == second and get_fact(state, "f3") == third
    memory = compile_fact_memory(active_facts(state), _params(), {})
    assert memory["stored_triples"] == 2
    assert int(memory["mask"].sum()) == 2
    assert read_query({"memory": memory}, "donor", "r")["objects"] == ("c",)
    assert read_query({"memory": memory}, "nobody", "r")["found"] is False


def test_snapshot_rollback_and_complete_replay():
    state = new_fact_state()
    state = _ok(insert_fact(state, _fact("f1"), "i1"))
    state = _ok(insert_fact(state, _fact("f2", "x", "r", "y"), "i2"))
    state = _ok(create_snapshot(state, "base"))
    snapshot_state = state_at_snapshot(state, "base")
    original_records = snapshot_state["records"]
    original_hash = snapshot_state["state_hash"]
    state = _ok(update_fact(state, _fact("f1", object="z", version=2), "u1", 1))
    state = _ok(delete_fact(state, "f2", "d2", expected_version=1))
    state = _ok(insert_fact(state, _fact("f3", "p", "q", "r"), "i3"))
    prefix = state["events"]
    for revision in range(len(prefix) + 1):
        rebuilt = rebuild_state(prefix, revision)
        reference = prefix[:revision]
        assert rebuilt["events"] == reference
        assert rebuilt["state_hash"] == rebuild_state(reference)["state_hash"]
    assert state_at_snapshot(state, "base")["records"] == original_records
    state = _ok(rollback(state, "base", "rollback-1"))
    assert state["events"][:len(prefix)] == prefix  # Append-only: no log truncation.
    assert len(state["events"]) == len(prefix) + 1
    assert state["records"] == original_records
    rebuilt = rebuild_state(state["events"])
    assert rebuilt["state_hash"] == state["state_hash"]
    assert rebuilt["records"] == state["records"]
    assert rebuilt["snapshots"] == state["snapshots"]
    assert rebuilt["trace"] == state["trace"]
    rollback_trace = version_trace(state, "f1")[-1]
    assert rollback_trace["operation"] == "rollback"
    assert {row["fact_id"] for row in rollback_trace["changes"]} == {"f1", "f2", "f3"}
    assert state_at_snapshot(state, "base")["state_hash"] == original_hash
    _reject(create_snapshot(state, "base", "other-snapshot-op"), "snapshot_conflict")
    _reject(rollback(state, "missing", "rollback-missing"), "missing_snapshot")

    rollback_revision = state["revision"]
    rolled_back_events = state["events"]
    state = _ok(update_fact(
        state, _fact("f1", object="branch", version=2), "branch-update", 1,
    ))
    state = _ok(insert_fact(state, _fact("f4", "new", "branch", "✓"), "branch-insert"))
    state = _ok(create_snapshot(state, "branch", "branch-snapshot"))
    assert state["events"][:rollback_revision] == rolled_back_events
    assert get_fact(state, "f1")["object"] == "branch"
    assert get_fact(state, "f3") is None  # The abandoned branch stays only in the log.
    assert [row["operation"] for row in version_trace(state, "f1")][-2:] == [
        "rollback", "update",
    ]
    for revision in range(rollback_revision, len(state["events"]) + 1):
        assert rebuild_state(state["events"], revision)["state_hash"] == rebuild_state(
            state["events"][:revision]
        )["state_hash"]

    wire = encode_event_log(state["events"])
    decoded = decode_event_log(wire)
    assert isinstance(decoded, tuple)
    rollback_event = decoded[rollback_revision - 1]
    assert isinstance(rollback_event["trace"]["changes"], tuple)
    assert isinstance(rollback_event["records"], tuple)
    for replayed in (rebuild_state(decoded), rebuild_state(json.loads(wire))):
        for field in ("events", "records", "snapshots", "revision", "trace", "state_hash"):
            assert replayed[field] == state[field], field

    tampered = list(state["events"])
    tampered[-1] = dict(tampered[-1], state_hash="0" * 64)
    try:
        rebuild_state(tampered)
    except ValueError as exc:
        assert "hash" in str(exc)
    else:
        raise AssertionError("tampered event chain was accepted")


def test_replay_rejects_semantic_and_materialized_tampering():
    state = new_fact_state()
    state = _ok(insert_fact(state, _fact(), "i1"))
    state = _ok(create_snapshot(state, "base", "s1"))
    state = _ok(update_fact(state, _fact(object="v2", version=2), "u1", 1))
    state = _ok(rollback(state, "base", "r1"))
    state = _ok(insert_fact(state, _fact("f2", "x", "r", "y"), "post"))
    original = state["events"]

    bad = list(original)
    request = dict(bad[2]["request"], expected_version=99)
    bad[2] = dict(bad[2], request=request)
    _reject_rebuild(bad, "version_conflict")

    bad = list(original)
    request = dict(bad[2]["request"], expected_revision=0)
    bad[2] = dict(bad[2], request=request)
    _reject_rebuild(bad, "revision_conflict")

    bad = list(original)
    record = dict(bad[2]["record"])
    record["fact"] = dict(record["fact"], object="materialized-tamper")
    bad[2] = dict(bad[2], record=record)
    _reject_rebuild(bad, "mismatch")

    bad = list(original)
    trace = dict(bad[2]["trace"], to_version=99)
    bad[2] = dict(bad[2], trace=trace)
    _reject_rebuild(bad, "mismatch")

    bad = list(original)
    snapshot = dict(bad[1]["snapshot"], records=())
    bad[1] = dict(bad[1], snapshot=snapshot)
    _reject_rebuild(bad, "mismatch")

    bad = list(original)
    request = dict(bad[3]["request"], snapshot_id="missing")
    bad[3] = dict(bad[3], request=request)
    _reject_rebuild(bad, "missing_snapshot")

    bad = list(original)
    rollback_records = list(bad[3]["records"])
    first = dict(rollback_records[0])
    first["version"] = 99
    rollback_records[0] = first
    bad[3] = dict(bad[3], records=tuple(rollback_records))
    _reject_rebuild(bad, "mismatch")

    bad = list(original)
    duplicate = dict(bad[-1], sequence=len(bad) + 1,
                     previous_state_hash=state["state_hash"])
    bad.append(duplicate)
    _reject_rebuild(bad, "duplicate")

    bad = list(original)
    duplicate_snapshot = dict(bad[1], sequence=3,
                              previous_state_hash=bad[1]["state_hash"],
                              operation_id="different-snapshot-operation")
    duplicate_snapshot["request"] = dict(
        duplicate_snapshot["request"], operation_id="different-snapshot-operation",
    )
    bad.insert(2, duplicate_snapshot)
    _reject_rebuild(bad, "snapshot_conflict")
    _reject(create_snapshot(state, "base", "yet-another-operation"), "snapshot_conflict")

    # Plain json.loads produces lists throughout; semantic replay accepts those
    # without ever accepting a duplicate snapshot or a forged materialized row.
    assert rebuild_state(json.loads(encode_event_log(original)))["records"] == state["records"]


def test_snapshot_rebuild_tensor_determinism():
    runtime = _runtime((_fact("f1"), _fact("f2", "x", "r", "y")))
    result = apply_runtime_update(runtime, {
        "operation": "snapshot", "snapshot_id": "base", "operation_id": "snap",
    })
    assert result["ok"]
    runtime = result["state"]
    runtime = apply_runtime_update(runtime, {
        "operation": "update", "operation_id": "u1", "expected_version": 1,
        "fact": _fact("f1", object="new", version=2),
    })["state"]
    restored = rebuild_runtime(runtime, snapshot_id="base")
    expected = compile_fact_memory(active_facts(restored["fact_state"]), _params(), {})
    for key in ("keys", "values", "object_ids", "mask", "entity_vectors"):
        assert torch.equal(restored["memory"][key], expected[key]), key
    assert restored["memory"]["facts_hash"] == expected["facts_hash"]
    assert restored["memory"]["index"] == expected["index"]
    assert restored["query_cache"] == {} and restored["query_generations"] == {}
    full = rebuild_runtime(runtime)
    assert full["fact_state"]["state_hash"] == runtime["fact_state"]["state_hash"]
    assert torch.equal(full["memory"]["keys"], runtime["memory"]["keys"])
    assert torch.equal(full["memory"]["values"], runtime["memory"]["values"])
    assert full["memory"]["facts_hash"] == runtime["memory"]["facts_hash"]



CORE_TESTS = (
    test_schema_validation,
    test_unicode_facts_compile_query_and_replay,
    test_crud_idempotency_conflicts_and_trace,
    test_general_sparse_update_has_no_donor_swap,
    test_snapshot_rollback_and_complete_replay,
    test_replay_rejects_semantic_and_materialized_tampering,
    test_snapshot_rebuild_tensor_determinism,
)
