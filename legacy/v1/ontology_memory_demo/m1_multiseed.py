"""Multi-seed M1 formal audit, fresh-vs-fixed evaluation, and M0 comparison."""

import argparse
import json
import os
import statistics

import torch

from common import (
    load_checkpoint, parameter_sha256, resolve_device,
    source_tree_sha256, write_json,
)
from counterfactual import evaluate_counterfactual
from eval_modes import evaluate_dense_or_empty
from model import reader_query, writer_key
from m1_audit import acceptance_gate, audit_validation_worlds, worlds_from_seeds
from worlds import fixed_worlds


def _load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _audit_world_set(params, worlds, min_slot=0.95, min_read=0.95):
    audit = audit_validation_worlds(params, worlds, {})
    gate = acceptance_gate(
        audit,
        min_slot_accuracy=min_slot,
        min_object_accuracy=0.0,
        min_margin=None,
        min_read_object_accuracy=min_read,
    )
    return {
        "world_count": audit["world_count"],
        "entity_relation_queries": audit["entity_relation_queries"],
        "audited_relations": gate["audited_relations"],
        "accepted": gate["accepted"],
        "catastrophic_relation_count": gate["catastrophic_relation_count"],
        "min_relation_slot_accuracy": audit["min_relation_slot_accuracy"],
        "min_relation_read_object_accuracy": audit["min_relation_read_object_accuracy"],
        "min_relation_object_accuracy": audit["min_relation_object_accuracy"],
        "min_correct_hard_negative_margin": audit["min_correct_hard_negative_margin"],
        "weakest_relation": audit["weakest_relation"],
        "weak_relations": gate["weak_relations"],
    }



def _sphere_stress_audit(params, device_name, worlds=10000, pool=500, seed=999):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    dim = int(params["writer_value.w2"].shape[0])
    rv = torch.randn((pool, dim), generator=g)
    rv = (rv / rv.norm(dim=-1, keepdim=True)).to(device_name)
    ev = torch.randn((1, dim), generator=g)
    ev = (ev / ev.norm(dim=-1, keepdim=True)).to(device_name).expand(pool, -1)
    k = writer_key(ev, rv, params)
    q = reader_query(ev, rv, params)
    logits = (q @ k.T) / (dim ** 0.5)
    eye = torch.eye(8, dtype=torch.bool, device=device_name)
    fails, min_margin = 0, float("inf")
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    for _ in range(int(worlds)):
        idx = torch.randperm(pool, generator=gen)[:8].to(device_name)
        sub = logits[idx][:, idx]
        diag = sub.diag()
        off = sub.masked_fill(eye, -1e9).max(dim=-1).values
        margin = float((diag - off).min().item())
        if margin < min_margin:
            min_margin = margin
        if margin <= 0.0:
            fails += 1
    return {"worlds": int(worlds), "failed_worlds": int(fails), "min_margin": float(min_margin)}


def evaluate_seed_dir(seed_dir, device_name, min_slot=0.95, min_read=0.95,
                      dense_queries=4096, counterfactual_trials=256):
    """Audit one trained M1 seed directory on fresh and fixed M0 test worlds."""
    train_res = _load_json(os.path.join(seed_dir, "train_results.json"))
    eval_res = _load_json(os.path.join(seed_dir, "results.json"))
    checkpoint = os.path.join(seed_dir, "checkpoint.pt")
    params, config, trained_steps = load_checkpoint(checkpoint, device_name)
    before = parameter_sha256(params)
    n = int(config.get("eval_world_size", 64))
    entity_pool = int(config.get("entity_pool", 256))
    relation_pool = int(config.get("relation_pool", 64))
    fresh_test_seeds = [int(s) for s in eval_res["test_world_seeds"]]
    fresh_test_worlds = worlds_from_seeds("test", fresh_test_seeds, n, entity_pool, relation_pool)
    fixed_test_worlds = fixed_worlds("test", 16, seed=9000, n=n)
    with torch.no_grad():
        fresh_test_audit = _audit_world_set(params, fresh_test_worlds, min_slot, min_read)
        fixed_test_audit = _audit_world_set(params, fixed_test_worlds, min_slot, min_read)
        fixed_full = evaluate_dense_or_empty(params, fixed_test_worlds, dense_queries, 10000, {}, "full")
        fixed_cf = evaluate_counterfactual(params, fixed_test_worlds, counterfactual_trials, 12000, {}, True)
        sphere_stress = _sphere_stress_audit(params, device_name)
    after = parameter_sha256(params)
    assert before == after, "evaluation mutated frozen parameters"
    rep_summary = eval_res["m1_replication_summary"]
    all_gates_pass = bool(
        train_res["m1_acceptance"]["accepted"]
        and eval_res["m1_acceptance"]["accepted"]
        and rep_summary["all_accepted"]
        and fresh_test_audit["accepted"]
        and fixed_test_audit["accepted"]
    )
    return {
        "seed": int(config["seed"]),
        "trained_steps": trained_steps,
        "checkpoint": os.path.abspath(checkpoint),
        "parameter_sha256": before,
        "parameters_unchanged": before == after,
        "train_seconds": float(train_res["history"][-1]["seconds"]),
        "train_val_gate_accepted": bool(train_res["m1_acceptance"]["accepted"]),
        "train_val_min_slot": float(train_res["m1_validation_audit"]["min_relation_slot_accuracy"]),
        "train_val_min_read": float(train_res["m1_validation_audit"]["min_relation_read_object_accuracy"]),
        "eval_val_gate_accepted": bool(eval_res["m1_acceptance"]["accepted"]),
        "fresh_replications_count": int(rep_summary["run_count"]),
        "fresh_replications_all_accepted": bool(rep_summary["all_accepted"]),
        "fresh_full_answer_accuracy": float(eval_res["full"]["answer_accuracy"]),
        "fresh_full_path_accuracy": float(eval_res["full"]["full_path_accuracy"]),
        "fresh_counterfactual_compliance": float(eval_res["wrong"]["counterfactual_compliance"]),
        "fresh_local_edit_median_ms": float(eval_res["hot_update"]["update_ms_median"]),
        "fresh_test_audit": fresh_test_audit,
        "fixed_test_audit": fixed_test_audit,
        "fixed_full_answer_accuracy": float(fixed_full["answer_accuracy"]),
        "fixed_full_path_accuracy": float(fixed_full["full_path_accuracy"]),
        "fixed_counterfactual_compliance": float(fixed_cf["wrong"]["counterfactual_compliance"]),
        "sphere_stress_10k": sphere_stress,
        "all_gates_passed": all_gates_pass,
    }


def summarize_runs(runs):
    """Aggregate multi-seed M1 metrics while keeping every seed visible."""
    fresh_ans = [r["fresh_full_answer_accuracy"] for r in runs]
    fixed_ans = [r["fixed_full_answer_accuracy"] for r in runs]
    fresh_cf = [r["fresh_counterfactual_compliance"] for r in runs]
    worst_fresh_slot = min(r["fresh_test_audit"]["min_relation_slot_accuracy"] for r in runs)
    worst_fresh_read = min(r["fresh_test_audit"]["min_relation_read_object_accuracy"] for r in runs)
    worst_fixed_slot = min(r["fixed_test_audit"]["min_relation_slot_accuracy"] for r in runs)
    worst_fixed_read = min(r["fixed_test_audit"]["min_relation_read_object_accuracy"] for r in runs)
    total_catastrophic_fresh = sum(r["fresh_test_audit"]["catastrophic_relation_count"] for r in runs)
    total_catastrophic_fixed = sum(r["fixed_test_audit"]["catastrophic_relation_count"] for r in runs)
    return {
        "seed_count": len(runs),
        "seeds": [r["seed"] for r in runs],
        "all_seeds_accepted": all(r["all_gates_passed"] for r in runs),
        "accepted_seed_count": sum(1 for r in runs if r["all_gates_passed"]),
        "fresh_answer_mean": float(statistics.mean(fresh_ans)),
        "fresh_answer_min": float(min(fresh_ans)),
        "fresh_answer_max": float(max(fresh_ans)),
        "fixed_answer_mean": float(statistics.mean(fixed_ans)),
        "fixed_answer_min": float(min(fixed_ans)),
        "fixed_answer_max": float(max(fixed_ans)),
        "fresh_counterfactual_mean": float(statistics.mean(fresh_cf)),
        "worst_fresh_test_slot_accuracy": float(worst_fresh_slot),
        "worst_fresh_test_read_accuracy": float(worst_fresh_read),
        "worst_fixed_test_slot_accuracy": float(worst_fixed_slot),
        "worst_fixed_test_read_accuracy": float(worst_fixed_read),
        "total_fresh_test_catastrophic_relations": int(total_catastrophic_fresh),
        "total_fixed_test_catastrophic_relations": int(total_catastrophic_fixed),
        "total_sphere_10k_failed_worlds": int(sum(r["sphere_stress_10k"]["failed_worlds"] for r in runs)),
        "worst_sphere_10k_min_margin": float(min(r["sphere_stress_10k"]["min_margin"] for r in runs)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-dirs", required=True, help="Comma-separated M1 run dirs")
    parser.add_argument("--output", required=True, help="Destination JSON path")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--min-slot", type=float, default=0.95)
    parser.add_argument("--min-read", type=float, default=0.95)
    args = parser.parse_args(argv)
    device_name = resolve_device(args.device)
    dirs = [item.strip() for item in args.seed_dirs.split(",") if item.strip()]
    runs = [evaluate_seed_dir(d, device_name, args.min_slot, args.min_read) for d in dirs]
    payload = {
        "source_sha256": source_tree_sha256(),
        "device": device_name,
        "summary": summarize_runs(runs),
        "runs": runs,
    }
    write_json(args.output, payload)
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
