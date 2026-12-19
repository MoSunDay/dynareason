"""Emit deterministic JSON evidence for the M2 versioned-fact runtime.

This is an engineering graph smoke demonstration, not an M3/M4, natural
language, path-planning, model-quality, or benchmark result.  It performs no
training and uses fixed CPU parameters solely to exercise the compiled memory.
"""

import argparse
import json
import os
import tempfile

try:
    from .model import init_params
    from .versioned_facts import (
        active_facts, insert_fact, new_fact_state, state_at_snapshot, version_trace,
    )
    from .versioned_runtime import (
        apply_runtime_update, cached_query, compare_query_responses, make_runtime,
        parameter_sha256, read_query, rebuild_runtime,
    )
    from .versioned_schema import canonical_hash, make_fact, normalize_wire
except ImportError:  # Direct execution from the demo directory.
    from model import init_params
    from versioned_facts import (
        active_facts, insert_fact, new_fact_state, state_at_snapshot, version_trace,
    )
    from versioned_runtime import (
        apply_runtime_update, cached_query, compare_query_responses, make_runtime,
        parameter_sha256, read_query, rebuild_runtime,
    )
    from versioned_schema import canonical_hash, make_fact, normalize_wire


QUERIES = (
    ("service.api", "runs_on"),
    ("service.api", "depends_on"),
    ("service.worker", "runs_on"),
    ("service.worker", "depends_on"),
)
MEMORY_TENSORS = (
    "keys", "values", "object_ids", "mask", "entity_vectors", "relation_vectors",
)


def _fact(fact_id, subject, relation, object_name, version=1, valid_time=0):
    return make_fact(
        fact_id, subject, relation, object_name, "versioned-demo", version,
        valid_time, 1.0,
    )


def _initial_facts():
    return (
        _fact("api-host", "service.api", "runs_on", "host.a"),
        _fact("api-parser", "service.api", "depends_on", "library.parser"),
        _fact("worker-host", "service.worker", "runs_on", "host.a"),
        _fact("worker-parser", "service.worker", "depends_on", "library.parser"),
    )


def _applied(runtime, operation, queries=()):
    receipt = apply_runtime_update(runtime, operation, queries=queries)
    if not receipt["ok"] or not receipt["applied"] or receipt["idempotent"]:
        raise AssertionError("M2 demo operation was not applied: %s" % operation)
    if not receipt["parameter_hash_unchanged"] or receipt["optimizer_steps"] != 0:
        raise AssertionError("M2 demo changed parameters or used an optimizer")
    return receipt


def _memory_tensor_hash(runtime):
    tensors = {name: runtime["memory"][name] for name in MEMORY_TENSORS}
    return parameter_sha256(tensors)


def _snapshot(state, snapshot_id):
    snapshot = state["snapshots"][snapshot_id]
    return {
        "snapshot_id": snapshot_id,
        "revision": snapshot["revision"],
        "records_hash": snapshot["records_hash"],
        "state_hash": state["events"][snapshot["revision"] - 1]["state_hash"],
        "records": snapshot["records"],
    }


def _query_row(row):
    """Keep the evidence readable by omitting duplicate fresh/before aliases."""
    return {
        "subject": row["subject"], "relation": row["relation"],
        "affected": row["affected"], "changed": row["changed"],
        "stale": row["stale"], "stable": row["stable"],
        "observed_after_cache_hit": row["cache_hit"],
        "fresh_before": row["fresh_before"],
        "fresh_after": row["fresh_after"],
        "observed_after": row["observed_after"],
    }


def _query_report(report):
    return {
        "affected_no_stale": report["affected_no_stale"],
        "no_stale": report["no_stale"],
        "unaffected_stable": report["unaffected_stable"],
        "affected_queries": [_query_row(row) for row in report["affected_queries"]],
        "unaffected_queries": [_query_row(row) for row in report["unaffected_queries"]],
    }


def _cache_queries(runtime):
    rows = []
    for subject, relation in QUERIES:
        first = cached_query(runtime, subject, relation)
        runtime = first["state"]
        second = cached_query(runtime, subject, relation)
        runtime = second["state"]
        if first["cache_hit"] or not second["cache_hit"]:
            raise AssertionError("initial query cache did not miss then hit")
        if first["response"] != second["response"]:
            raise AssertionError("cached query changed a stable response")
        rows.append({
            "subject": subject, "relation": relation,
            "first": {"cache_hit": first["cache_hit"], "response": first["response"]},
            "repeat": {"cache_hit": second["cache_hit"], "response": second["response"]},
        })
    return runtime, rows


def build_evidence():
    """Run the fixed scenario and return only JSON-shaped deterministic data."""
    params = init_params(dim=8, hidden=12, seed=71, device="cpu")
    initial_parameter_hash = parameter_sha256(params)
    state = new_fact_state()
    for index, fact in enumerate(_initial_facts()):
        result = insert_fact(state, fact, "v1-insert-%d" % index)
        if not result["ok"] or not result["applied"]:
            raise AssertionError("could not initialize versioned demo facts")
        state = result["state"]
    initial_facts = active_facts(state)
    runtime = make_runtime(params, state, optimizer_steps=0)
    snapshot_v1_receipt = _applied(runtime, {
        "operation": "snapshot", "operation_id": "snapshot-v1", "snapshot_id": "v1",
    })
    v1_runtime = snapshot_v1_receipt["state"]
    v1_snapshot_state = state_at_snapshot(v1_runtime["fact_state"], "v1")
    v1_runtime, cached_rows = _cache_queries(v1_runtime)
    initial_memory_hash = _memory_tensor_hash(v1_runtime)

    patch = (
        {
            "operation": "update", "operation_id": "v2-update-api-host",
            "expected_version": 1,
            "fact": _fact(
                "api-host", "service.api", "runs_on", "host.b", version=2, valid_time=1,
            ),
        },
        {
            "operation": "insert", "operation_id": "v2-insert-api-metrics",
            "expected_version": 0,
            "fact": _fact(
                "api-metrics", "service.api", "depends_on", "library.metrics", valid_time=1,
            ),
        },
    )
    patch_rows = []
    affected_edges = set()
    for operation in patch:
        receipt = _applied(v1_runtime if not patch_rows else runtime, operation, QUERIES)
        runtime = receipt["state"]
        affected_edges.update(receipt["cache_invalidated"])
        report = receipt["query_report"]
        if not report["affected_no_stale"] or not report["unaffected_stable"]:
            raise AssertionError("M2 patch produced stale or unstable query evidence")
        patch_rows.append({
            "operation": operation,
            "trace": receipt["trace"],
            "cache_invalidated": receipt["cache_invalidated"],
            "cache_keys_after": sorted(runtime["query_cache"]),
            "query_report": _query_report(report),
            "parameter_sha256": receipt["parameter_hash"],
            "optimizer_steps": receipt["optimizer_steps"],
        })

    snapshot_v2_receipt = _applied(runtime, {
        "operation": "snapshot", "operation_id": "snapshot-v2", "snapshot_id": "v2",
    })
    v2_runtime = snapshot_v2_receipt["state"]
    end_to_end_report = compare_query_responses(
        v1_runtime, v2_runtime, affected_edges, QUERIES,
    )
    if not end_to_end_report["no_stale"] or not end_to_end_report["unaffected_stable"]:
        raise AssertionError("M2 end-to-end query validation failed")

    cache_observations = []
    for key in QUERIES:
        observed = cached_query(v2_runtime, *key)
        v2_runtime = observed["state"]
        fresh = read_query(v2_runtime, *key)
        expected_hit = key not in affected_edges
        if observed["cache_hit"] != expected_hit or observed["response"] != fresh:
            raise AssertionError("M2 cache invalidation or freshness check failed")
        cache_observations.append({
            "subject": key[0], "relation": key[1],
            "cache_hit_after_patch": observed["cache_hit"],
            "expected_cache_hit": expected_hit,
            "response": observed["response"], "fresh_response": fresh,
        })

    v2_facts = active_facts(v2_runtime["fact_state"])
    v2_memory_hash = _memory_tensor_hash(v2_runtime)
    rebuilt_v2 = rebuild_runtime(v2_runtime)
    deterministic_v2 = (
        rebuilt_v2["fact_state"]["state_hash"] == v2_runtime["fact_state"]["state_hash"]
        and _memory_tensor_hash(rebuilt_v2) == v2_memory_hash
        and rebuilt_v2["fact_state"]["events"] == v2_runtime["fact_state"]["events"]
    )
    if not deterministic_v2:
        raise AssertionError("full event-log rebuild was not deterministic")

    rollback_receipt = _applied(v2_runtime, {
        "operation": "rollback", "operation_id": "rollback-to-v1", "snapshot_id": "v1",
    }, QUERIES)
    rolled_back = rollback_receipt["state"]
    if not rollback_receipt["query_report"]["no_stale"]:
        raise AssertionError("rollback served a stale query")
    rebuilt_v1 = rebuild_runtime(rolled_back, snapshot_id="v1")
    rebuilt_v1_again = rebuild_runtime(rolled_back, snapshot_id="v1")
    rollback_facts_match = active_facts(rolled_back["fact_state"]) == initial_facts
    rollback_records_match = rolled_back["fact_state"]["records"] == v1_snapshot_state["records"]
    rollback_memory_match = _memory_tensor_hash(rolled_back) == initial_memory_hash
    rebuild_v1_match = (
        rebuilt_v1["fact_state"]["state_hash"] == v1_snapshot_state["state_hash"]
        and active_facts(rebuilt_v1["fact_state"]) == initial_facts
        and _memory_tensor_hash(rebuilt_v1) == initial_memory_hash
    )
    deterministic_v1 = (
        _memory_tensor_hash(rebuilt_v1_again) == _memory_tensor_hash(rebuilt_v1)
        and rebuilt_v1_again["fact_state"]["events"] == rebuilt_v1["fact_state"]["events"]
        and rebuilt_v1_again["fact_state"]["state_hash"] == rebuilt_v1["fact_state"]["state_hash"]
    )
    if not all((rollback_facts_match, rollback_records_match, rollback_memory_match,
                rebuild_v1_match, deterministic_v1)):
        raise AssertionError("rollback or reproducible v1 rebuild failed")

    final_parameter_hash = parameter_sha256(params)
    receipts = (snapshot_v1_receipt, snapshot_v2_receipt, rollback_receipt)
    all_receipts_frozen = all(
        receipt["parameter_hash"] == initial_parameter_hash
        and receipt["optimizer_steps"] == 0 for receipt in receipts
    ) and all(row["parameter_sha256"] == initial_parameter_hash and
              row["optimizer_steps"] == 0 for row in patch_rows)
    parameter_unchanged = final_parameter_hash == initial_parameter_hash and all_receipts_frozen
    if not parameter_unchanged:
        raise AssertionError("parameter hash changed during M2 scenario")

    evidence = {
        "schema_version": 1,
        "scope": "M2 deterministic structured versioned-fact smoke evidence",
        "not_claimed": ["M3", "M4", "natural language", "path planning", "model quality"],
        "configuration": {"device": "cpu", "parameter_seed": 71, "dim": 8, "hidden": 12},
        "optimizer_steps": 0,
        "parameter_sha256": initial_parameter_hash,
        "parameter_hash_unchanged": parameter_unchanged,
        "initial_v1": {
            "facts": initial_facts,
            "snapshot": _snapshot(v1_runtime["fact_state"], "v1"),
            "parameter_sha256": initial_parameter_hash,
            "memory_facts_hash": v1_runtime["memory"]["facts_hash"],
            "memory_tensor_sha256": initial_memory_hash,
        },
        "cached_queries": cached_rows,
        "v2_patch": patch_rows,
        "v2": {
            "facts": v2_facts,
            "snapshot": _snapshot(v2_runtime["fact_state"], "v2"),
            "fact_version_traces": {
                fact_id: version_trace(v2_runtime["fact_state"], fact_id)
                for fact_id in sorted(v2_runtime["fact_state"]["records"])
            },
            "event_log_sha256": canonical_hash(v2_runtime["fact_state"]["events"]),
            "memory_facts_hash": v2_runtime["memory"]["facts_hash"],
            "memory_tensor_sha256": v2_memory_hash,
        },
        "query_validation": _query_report(end_to_end_report),
        "cache_invalidation": {
            "affected_edges": sorted(affected_edges),
            "observations_after_patch": cache_observations,
        },
        "rollback": {
            "trace": rollback_receipt["trace"],
            "cache_invalidated": rollback_receipt["cache_invalidated"],
            "query_report": _query_report(rollback_receipt["query_report"]),
            "facts": active_facts(rolled_back["fact_state"]),
            "facts_match_v1": rollback_facts_match,
            "records_match_v1": rollback_records_match,
            "memory_matches_v1": rollback_memory_match,
        },
        "rebuild": {
            "v1_state_hash": rebuilt_v1["fact_state"]["state_hash"],
            "v1_memory_tensor_sha256": _memory_tensor_hash(rebuilt_v1),
            "v1_reproduces_snapshot": rebuild_v1_match,
            "v1_deterministic": deterministic_v1,
            "v2_deterministic": deterministic_v2,
        },
        "frozen_parameters": {
            "optimizer_steps": 0,
            "initial_sha256": initial_parameter_hash,
            "final_sha256": final_parameter_hash,
            "unchanged": parameter_unchanged,
        },
    }
    return normalize_wire(evidence)


def render_evidence(evidence):
    return json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def write_output(payload, output):
    """Write stdout, or atomically replace a file after creating its parents."""
    if output is None or output == "-":
        print(payload, end="")
        return
    destination = os.path.abspath(output)
    parent = os.path.dirname(destination)
    os.makedirs(parent, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".versioned-demo-", dir=parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii", newline="\n") as handle:
            handle.write(payload)
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=None,
                        help="JSON destination; default or '-' writes stdout")
    args = parser.parse_args(argv)
    write_output(render_evidence(build_evidence()), args.output)


if __name__ == "__main__":
    main()
