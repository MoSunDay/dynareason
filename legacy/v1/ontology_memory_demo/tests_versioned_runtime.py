"""M2 runtime cache invalidation, audit, and valid_time tests."""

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


def test_cache_invalidation_and_stale_stable_reporting():
    runtime = _runtime((_fact("f1", "a", "r", "b"), _fact("f2", "x", "r", "y")))
    hit = cached_query(runtime, "a", "r")
    runtime = hit["state"]
    assert not hit["cache_hit"] and hit["response"]["objects"] == ("b",)
    hit = cached_query(runtime, "x", "r")
    runtime = hit["state"]
    assert not hit["cache_hit"]
    assert cached_query(runtime, "a", "r")["cache_hit"]
    previous = runtime
    previous_cache_keys = set(previous["symbol_cache"])
    result = apply_runtime_update(runtime, {
        "operation": "update", "operation_id": "u1", "expected_version": 1,
        "fact": _fact("f1", "a", "r", "c", version=2),
    }, queries=(("a", "r"), ("x", "r"), ("missing", "r")))
    assert result["ok"] and result["parameter_hash_unchanged"]
    runtime = result["state"]
    assert set(previous["symbol_cache"]) == previous_cache_keys
    assert read_query(previous, "a", "r")["objects"] == ("b",)
    assert result["cache_invalidated"] == (("a", "r"),)
    assert ("a", "r") not in runtime["query_cache"]
    assert ("x", "r") in runtime["query_cache"]
    report = result["query_report"]
    assert report["affected_no_stale"] and report["unaffected_stable"]
    assert len(report["affected_queries"]) == 1
    assert len(report["unaffected_queries"]) == 2
    assert report["affected_queries"][0]["before"]["objects"] == ("b",)
    assert report["affected_queries"][0]["after"]["objects"] == ("c",)
    assert report["affected_queries"][0]["observed_after"]["objects"] == ("c",)
    assert report["affected_queries"][0]["changed"]
    assert not report["affected_queries"][0]["stale"]
    assert report["affected_queries"][0]["fresh_before"] == report["affected_queries"][0]["before"]
    assert not cached_query(runtime, "a", "r")["cache_hit"]
    stable = cached_query(runtime, "x", "r")
    assert stable["cache_hit"] and stable["response"]["objects"] == ("y",)


def test_compare_observed_after_detects_deliberately_poisoned_cache():
    before = _runtime((_fact("f1", "a", "r", "b"),))
    receipt = apply_runtime_update(before, {
        "operation": "update", "operation_id": "u1", "expected_version": 1,
        "fact": _fact("f1", "a", "r", "c", version=2),
    }, queries=(("a", "r"),))
    after = receipt["state"]
    key = ("a", "r")
    poisoned_response = dict(read_query(after, *key), objects=("mallory",))
    cache = dict(after["query_cache"])
    cache[key] = {
        "generation": after["query_generations"][key],
        "response": poisoned_response,
    }
    poisoned = dict(after, query_cache=cache)
    report = compare_query_responses(
        before, poisoned, receipt["cache_invalidated"], queries=(key,),
    )
    row = report["queries"][0]
    assert row["fresh_before"]["objects"] == ("b",)
    assert row["fresh_after"]["objects"] == ("c",)
    assert row["observed_after"]["objects"] == ("mallory",)
    assert row["cache_hit"] and row["changed"] and row["stale"]
    assert not report["affected_no_stale"] and not report["no_stale"]

    # Staleness is observed != fresh after, even when there was no semantic edit.
    unchanged = compare_query_responses(poisoned, poisoned, (), queries=(key,))
    unchanged_row = unchanged["queries"][0]
    assert not unchanged_row["changed"] and unchanged_row["stale"]
    assert unchanged_row["observed_after"] != unchanged_row["fresh_after"]
    assert unchanged["stale_queries"] == (unchanged_row,)


def test_cache_observations_across_crud_moves_and_rollback():
    runtime = _runtime((
        _fact("f1", "a", "r", "b"), _fact("stable", "s", "r", "same"),
    ))
    runtime = apply_runtime_update(runtime, {
        "operation": "snapshot", "operation_id": "base-op", "snapshot_id": "base",
    })["state"]
    queries = (("a", "r"), ("moved", "q"), ("s", "r"))
    cases = (
        ({"operation": "update", "operation_id": "u2", "expected_version": 1,
          "fact": _fact("f1", "a", "r", "c", version=2)}, {("a", "r")}),
        ({"operation": "invalidate", "operation_id": "x3", "fact_id": "f1",
          "expected_version": 2}, {("a", "r")}),
        ({"operation": "update", "operation_id": "u4", "expected_version": 3,
          "fact": _fact("f1", "a", "r", "reactivated", version=4)}, {("a", "r")}),
        ({"operation": "update", "operation_id": "move5", "expected_version": 4,
          "fact": _fact("f1", "moved", "q", "new-object", version=5)},
         {("a", "r"), ("moved", "q")}),
        ({"operation": "delete", "operation_id": "d6", "fact_id": "f1",
          "expected_version": 5}, {("moved", "q")}),
        ({"operation": "rollback", "operation_id": "rollback7", "snapshot_id": "base"},
         {("a", "r")}),
    )
    baseline = parameter_sha256(runtime["params"])
    for operation, expected_edges in cases:
        for key in queries:
            runtime = cached_query(runtime, *key)["state"]
        before = {key: read_query(runtime, *key) for key in queries}
        receipt = apply_runtime_update(runtime, operation, queries=queries)
        assert receipt["ok"] and receipt["applied"]
        assert receipt["optimizer_steps"] == 0
        assert receipt["parameter_hash"] == baseline
        assert receipt["parameter_hash_unchanged"]
        assert set(receipt["cache_invalidated"]) == expected_edges
        runtime = receipt["state"]
        assert parameter_sha256(runtime["params"]) == baseline
        assert runtime["audit"][-1]["optimizer_steps"] == 0
        assert runtime["audit"][-1]["parameter_hash"] == baseline
        for edge in expected_edges:
            assert edge not in runtime["query_cache"]
        report = receipt["query_report"]
        assert report["affected_no_stale"] and report["no_stale"]
        assert report["unaffected_stable"]
        for row in report["queries"]:
            key = (row["subject"], row["relation"])
            fresh = read_query(runtime, *key)
            assert row["fresh_before"] == before[key]
            assert row["fresh_after"] == fresh == row["observed_after"]
            assert row["changed"] == (before[key] != fresh)
            assert not row["stale"]
    assert get_fact(runtime["fact_state"], "f1")["version"] == 1


def test_runtime_hash_optimizer_and_audit_on_every_update():
    runtime = _runtime()
    baseline = parameter_sha256(runtime["params"])
    operations = [
        {"operation": "insert", "operation_id": "i1", "fact": _fact()},
        {"operation": "update", "operation_id": "u2", "expected_version": 1,
         "fact": _fact(object="c", version=2)},
        {"operation": "snapshot", "operation_id": "s3", "snapshot_id": "v2"},
        {"operation": "invalidate", "operation_id": "x4", "fact_id": "f1",
         "expected_version": 2},
        {"operation": "update", "operation_id": "u5", "expected_version": 3,
         "fact": _fact(object="d", version=4)},
        {"operation": "delete", "operation_id": "d6", "fact_id": "f1",
         "expected_version": 4},
        {"operation": "rollback", "operation_id": "r7", "snapshot_id": "v2"},
    ]
    for operation in operations:
        old_audit = len(runtime["audit"])
        receipt = apply_runtime_update(runtime, operation, queries=(("alice", "knows"),))
        assert receipt["ok"] and receipt["applied"]
        assert receipt["assertions"] == {
            "parameter_hash_unchanged": True, "optimizer_steps_zero": True,
        }
        assert receipt["parameter_hash"] == baseline == parameter_sha256(runtime["params"])
        assert receipt["optimizer_steps"] == 0
        assert receipt["query_report"]["affected_no_stale"]
        assert receipt["query_report"]["unaffected_stable"]
        runtime = receipt["state"]
        assert len(runtime["audit"]) == old_audit + 1
        assert runtime["audit"][-1]["parameter_hash"] == baseline
        assert runtime["audit"][-1]["optimizer_steps"] == 0
    retry = apply_runtime_update(runtime, operations[-1])
    assert retry["idempotent"] and retry["parameter_hash_unchanged"]
    conflict = apply_runtime_update(runtime, {
        "operation": "delete", "operation_id": "conflict", "fact_id": "f1",
        "expected_version": 99,
    })
    assert not conflict["ok"] and conflict["parameter_hash_unchanged"]
    try:
        apply_runtime_update(runtime, {
            "operation": "insert", "operation_id": "trained",
            "fact": _fact("illegal"),
        }, optimizer_steps=1)
    except AssertionError as exc:
        assert "optimizer_steps" in str(exc)
    else:
        raise AssertionError("nonzero optimizer step was accepted")
    assert parameter_sha256(runtime["params"]) == baseline


def test_before_hash_mismatch_and_nonapplied_call_immutability():
    runtime = _runtime((_fact(),))
    runtime = cached_query(runtime, "alice", "knows")["state"]
    baseline = parameter_sha256(runtime["params"])
    references = {
        key: runtime[key] for key in (
            "fact_state", "memory", "query_cache", "query_generations", "audit",
        )
    }

    def assert_immutable(receipt):
        assert receipt["state"] is runtime and receipt["runtime"] is runtime
        assert receipt["fact_state"] is runtime["fact_state"]
        assert receipt["optimizer_steps"] == 0
        assert receipt["parameter_hash"] == baseline
        assert receipt["parameter_hash_unchanged"]
        for key, value in references.items():
            assert runtime[key] is value, key
        assert parameter_sha256(runtime["params"]) == baseline

    retry_request = runtime["fact_state"]["events"][0]["request"]
    retry = apply_runtime_update(runtime, retry_request, queries=(("alice", "knows"),))
    assert retry["ok"] and retry["idempotent"] and not retry["applied"]
    assert_immutable(retry)

    rejected = apply_runtime_update(runtime, {
        "operation": "update", "operation_id": "wrong-version", "expected_version": 99,
        "fact": _fact(object="new", version=2),
    }, queries=(("alice", "knows"),))
    assert not rejected["ok"] and rejected["error"]["code"] == "version_conflict"
    assert_immutable(rejected)

    nonincrementing = apply_runtime_update(runtime, {
        "operation": "update", "operation_id": "same-content", "expected_version": 1,
        "fact": _fact(),
    })
    assert not nonincrementing["ok"]
    assert nonincrementing["error"]["code"] == "version_conflict"
    assert_immutable(nonincrementing)

    corrupted = dict(runtime, parameter_hash="0" * 64)
    corrupted_events = corrupted["fact_state"]["events"]
    try:
        apply_runtime_update(corrupted, {
            "operation": "update", "operation_id": "must-not-run", "expected_version": 1,
            "fact": _fact(object="new", version=2),
        })
    except AssertionError as exc:
        assert "parameters" in str(exc)
    else:
        raise AssertionError("before-update parameter hash mismatch was accepted")
    assert corrupted["fact_state"]["events"] is corrupted_events
    assert len(corrupted["fact_state"]["events"]) == 1
    assert corrupted["audit"] == ()
    assert parameter_sha256(runtime["params"]) == baseline


def test_valid_time_filter_and_empty_rebuild():
    state = new_fact_state()
    state = _ok(insert_fact(state, _fact("future", valid_time=10), "i1"))
    state = _ok(insert_fact(state, _fact("past", "x", "r", "y", valid_time=2), "i2"))
    assert [fact["fact_id"] for fact in active_facts(state, valid_time=3)] == ["past"]
    empty = make_runtime(_params())
    assert empty["memory"]["stored_triples"] == 0
    assert empty["memory"]["keys"].shape == (0, 1, 8)
    assert not read_query(empty, "a", "r")["found"]
    rebuilt = rebuild_runtime(empty, revision=0)
    assert rebuilt["fact_state"]["revision"] == 0



RUNTIME_TESTS = (
    test_cache_invalidation_and_stale_stable_reporting,
    test_compare_observed_after_detects_deliberately_poisoned_cache,
    test_cache_observations_across_crud_moves_and_rollback,
    test_runtime_hash_optimizer_and_audit_on_every_update,
    test_before_hash_mismatch_and_nonapplied_call_immutability,
    test_valid_time_filter_and_empty_rebuild,
)
