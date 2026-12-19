"""Multi-scale M2 versioned runtime benchmark (N=64..4096) with frozen-weight audit."""

import argparse
import json
import statistics
import time

import torch

from common import load_checkpoint, resolve_device, source_tree_sha256, write_json
from model import init_params
from versioned_demo import build_evidence
from versioned_facts import bulk_insert_facts, new_fact_state
from versioned_runtime import (
    apply_runtime_update, cached_query, make_runtime, parameter_sha256,
    read_query, rebuild_runtime,
)
from versioned_schema import make_fact


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _stats_ms(samples):
    return {
        "median_ms": float(statistics.median(samples)),
        "min_ms": float(min(samples)),
        "max_ms": float(max(samples)),
        "repeats": len(samples),
        "raw_ms": [round(float(x), 4) for x in samples],
    }


def _build_scale_facts(n_entities, relations=8):
    return tuple(
        make_fact(
            "f-%d-%d" % (i, r), "e%d" % i, "r%d" % r,
            "e%d" % ((i + r + 1) % n_entities), "m2-bench", 1, 0, 1.0,
        )
        for i in range(n_entities) for r in range(relations)
    )


def _assert_receipt(receipt, expected_hash, op_name):
    if not receipt["ok"] or not receipt["applied"] or receipt["idempotent"]:
        raise AssertionError("operation %s was not applied: %s" % (op_name, receipt.get("error")))
    if receipt["optimizer_steps"] != 0 or not receipt["parameter_hash_unchanged"]:
        raise AssertionError("operation %s violated frozen invariant" % op_name)
    if receipt["parameter_hash"] != expected_hash:
        raise AssertionError("operation %s parameter_hash mismatch" % op_name)


def benchmark_scale(params, device, n_entities, relations=8, repeats=3):
    """Benchmark build, sparse CRUD, snapshot, rollback, and edge-cache invalidation."""
    expected_hash = parameter_sha256(params)
    facts = _build_scale_facts(n_entities, relations)
    timings = {
        "bulk_build": [], "snapshot": [], "insert": [],
        "update": [], "delete": [], "rollback": [], "rebuild_snapshot": [],
    }
    probes = (("e0", "r0"), ("e1", "r1"), ("e2", "r2"), ("e0", "r_new"))
    last_checks = None
    for rep in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        state0 = new_fact_state()
        res0 = bulk_insert_facts(state0, facts, "bulk-%d" % rep)
        assert res0["ok"] and res0["applied"]
        rt = make_runtime(params, res0["state"])
        _sync(device)
        timings["bulk_build"].append((time.perf_counter() - t0) * 1000.0)

        # Warm query cache on affected and unaffected edges
        for subj, rel in probes[:3]:
            hit = cached_query(rt, subj, rel)
            assert not hit["cache_hit"]
            rt = hit["state"]
        assert cached_query(rt, "e0", "r0")["cache_hit"]
        assert cached_query(rt, "e2", "r2")["cache_hit"]

        # Snapshot v1
        _sync(device)
        t0 = time.perf_counter()
        r_snap = apply_runtime_update(
            rt, {"operation": "snapshot", "snapshot_id": "v1", "operation_id": "snap-%d" % rep},
            queries=probes[:3],
        )
        _sync(device)
        timings["snapshot"].append((time.perf_counter() - t0) * 1000.0)
        _assert_receipt(r_snap, expected_hash, "snapshot")
        rt_v1 = r_snap["runtime"]

        # Sparse insert new edge (e0, r_new)
        new_fact = make_fact("f-extra", "e0", "r_new", "e3", "m2-bench", 1, 1, 1.0)
        _sync(device)
        t0 = time.perf_counter()
        r_ins = apply_runtime_update(
            rt_v1, {"operation": "insert", "operation_id": "ins-%d" % rep, "fact": new_fact},
            queries=probes,
        )
        _sync(device)
        timings["insert"].append((time.perf_counter() - t0) * 1000.0)
        _assert_receipt(r_ins, expected_hash, "insert")
        rt = r_ins["runtime"]
        assert r_ins["cache_invalidated"] == (("e0", "r_new"),)
        assert cached_query(rt, "e2", "r2")["cache_hit"]

        # Sparse update existing edge (e0, r0)
        upd_fact = make_fact("f-0-0", "e0", "r0", "e%d" % (n_entities - 1), "m2-bench", 2, 2, 1.0)
        _sync(device)
        t0 = time.perf_counter()
        r_upd = apply_runtime_update(
            rt, {"operation": "update", "operation_id": "upd-%d" % rep,
                 "expected_version": 1, "fact": upd_fact},
            queries=probes,
        )
        _sync(device)
        timings["update"].append((time.perf_counter() - t0) * 1000.0)
        _assert_receipt(r_upd, expected_hash, "update")
        rt = r_upd["runtime"]
        assert r_upd["cache_invalidated"] == (("e0", "r0"),)
        assert r_upd["query_report"]["affected_no_stale"]
        assert r_upd["query_report"]["unaffected_stable"]
        assert not cached_query(rt, "e0", "r0")["cache_hit"]
        assert cached_query(rt, "e2", "r2")["cache_hit"]

        # Sparse delete edge (e1, r1)
        _sync(device)
        t0 = time.perf_counter()
        r_del = apply_runtime_update(
            rt, {"operation": "delete", "operation_id": "del-%d" % rep,
                 "fact_id": "f-1-1", "expected_version": 1, "version": 2, "valid_time": 3},
            queries=probes,
        )
        _sync(device)
        timings["delete"].append((time.perf_counter() - t0) * 1000.0)
        _assert_receipt(r_del, expected_hash, "delete")
        rt = r_del["runtime"]
        assert r_del["cache_invalidated"] == (("e1", "r1"),)
        assert not read_query(rt, "e1", "r1")["found"]
        assert cached_query(rt, "e2", "r2")["cache_hit"]

        # Rollback to v1
        _sync(device)
        t0 = time.perf_counter()
        r_rb = apply_runtime_update(
            rt, {"operation": "rollback", "snapshot_id": "v1", "operation_id": "rb-%d" % rep},
            queries=probes,
        )
        _sync(device)
        timings["rollback"].append((time.perf_counter() - t0) * 1000.0)
        _assert_receipt(r_rb, expected_hash, "rollback")
        rt_rb = r_rb["runtime"]
        assert set(r_rb["cache_invalidated"]) == {("e0", "r0"), ("e1", "r1"), ("e0", "r_new")}
        assert read_query(rt_rb, "e0", "r0")["objects"] == ("e1",)
        assert read_query(rt_rb, "e1", "r1")["objects"] == ("e3",)
        assert not read_query(rt_rb, "e0", "r_new")["found"]
        assert cached_query(rt_rb, "e2", "r2")["cache_hit"]

        # Rebuild from snapshot v1 and verify exact tensor match
        _sync(device)
        t0 = time.perf_counter()
        rebuilt = rebuild_runtime(rt_rb, snapshot_id="v1")
        _sync(device)
        timings["rebuild_snapshot"].append((time.perf_counter() - t0) * 1000.0)
        tensors_exact = bool(
            torch.equal(rebuilt["memory"]["keys"], rt_v1["memory"]["keys"])
            and torch.equal(rebuilt["memory"]["values"], rt_v1["memory"]["values"])
            and rebuilt["memory"]["facts_hash"] == rt_v1["memory"]["facts_hash"]
        )
        assert tensors_exact
        final_hash = parameter_sha256(params)
        assert final_hash == expected_hash
        last_checks = {
            "optimizer_steps": 0,
            "parameter_hash_unchanged": final_hash == expected_hash,
            "snapshot_rebuild_tensors_exact": tensors_exact,
            "rollback_restored_v1_facts": rt_rb["memory"]["facts_hash"] == rt_v1["memory"]["facts_hash"],
            "unaffected_edge_cache_preserved": True,
        }
    return {
        "entities": int(n_entities),
        "relations": int(relations),
        "facts": int(len(facts)),
        "timings": {k: _stats_ms(v) for k, v in timings.items()},
        "invariants": last_checks,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scales", default="64,256,1024,4096")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", required=True)
    parser.add_argument("--demo-evidence-output", default=None)
    args = parser.parse_args(argv)
    device = resolve_device(args.device)
    if args.checkpoint:
        params, _, _ = load_checkpoint(args.checkpoint, device)
    else:
        params = init_params(64, 128, seed=1234, device=device)
    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    rows = [benchmark_scale(params, device, n, 8, args.repeats) for n in scales]
    evidence = build_evidence()
    if args.demo_evidence_output:
        write_json(args.demo_evidence_output, evidence)
    payload = {
        "source_sha256": source_tree_sha256(),
        "device": device,
        "checkpoint": args.checkpoint,
        "parameter_sha256": parameter_sha256(params),
        "optimizer_steps": 0,
        "demo_evidence_parameter_unchanged": evidence["parameter_hash_unchanged"],
        "demo_evidence_rollback_match": evidence["rollback"]["memory_matches_v1"],
        "scales": rows,
    }
    write_json(args.output, payload)
    for row in rows:
        t = row["timings"]
        print(
            "N=%4d facts=%5d | build=%.2fms snap=%.2fms ins=%.2fms upd=%.2fms del=%.2fms rb=%.2fms"
            % (row["entities"], row["facts"], t["bulk_build"]["median_ms"],
               t["snapshot"]["median_ms"], t["insert"]["median_ms"],
               t["update"]["median_ms"], t["delete"]["median_ms"], t["rollback"]["median_ms"])
        )


if __name__ == "__main__":
    main()
