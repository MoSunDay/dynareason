"""Multi-seed replication: train extra seeds, evaluate on identical fixed worlds."""

import argparse
import os
import statistics
import time

import torch

from common import (
    load_checkpoint, parameter_sha256, resolve_device,
    source_tree_sha256, write_json,
)
from counterfactual import evaluate_counterfactual
from slot_audit import probe_exhaustive_slots
from eval_modes import evaluate_dense_or_empty, evaluate_oracle
from worlds import fixed_worlds, train_world_seed, make_world, assert_split_isolation


def _mean(values):
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def _world_table(run):
    return {int(row["seed"]): float(row["answer_accuracy"]) for row in run["world_metrics"]}


def evaluate_one(checkpoint, requested_device="auto", dense_queries=4096,
                 oracle_queries=1024, counterfactual_trials=256):
    """Evaluate one checkpoint on the same fixed worlds and query seeds."""
    device_name = resolve_device(requested_device)
    params, config, trained_steps = load_checkpoint(checkpoint, device_name)
    n = int(config.get("eval_world_size", 64))
    test_worlds = fixed_worlds("test", 16, seed=9000, n=n)
    train_probes = [
        make_world("train", train_world_seed(config.get("seed", 1234), step), n=max(16, n))
        for step in (1, 2)
    ]
    assert_split_isolation({"train": train_probes, "val": [], "test": test_worlds})
    cache = {}
    before = parameter_sha256(params)
    with torch.no_grad():
        full = evaluate_dense_or_empty(params, test_worlds, dense_queries, 10000, cache, "full")
        no = evaluate_dense_or_empty(params, test_worlds, dense_queries, 10000, cache, "no")
        oracle = evaluate_oracle(params, test_worlds, oracle_queries, 10000, cache)
        paired = evaluate_counterfactual(params, test_worlds, counterfactual_trials, 12000, cache, True)
        exhaustive = {str(world["seed"]): probe_exhaustive_slots(params, world, cache)
                      for world in test_worlds}
    after = parameter_sha256(params)
    assert before == after
    return {
        "checkpoint": os.path.abspath(checkpoint),
        "train_seed": int(config.get("seed", 1234)),
        "trained_steps": trained_steps,
        "parameter_sha256": before,
        "parameters_unchanged": before == after,
        "full": full,
        "no": no,
        "oracle": oracle,
        "counterfactual": paired,
        "exhaustive_single_hop": exhaustive,
    }


def _exhaustive_summary(run):
    weak = []
    for world_seed, world in sorted(run["exhaustive_single_hop"].items(), key=lambda item: int(item[0])):
        for relation, row in sorted(world["per_relation"].items(), key=lambda item: int(item[0])):
            if row["errors"]:
                weak.append({
                    "world": int(world_seed), "relation": int(relation),
                    "object_accuracy": row["object_accuracy"], "errors": row["errors"],
                    "queries": row["queries"], "confusions": row["confusions"],
                })
    return {
        "world_relation_slots": sum(
            len(world["per_relation"]) for world in run["exhaustive_single_hop"].values()),
        "weak_relation_count": len(weak),
        "min_relation_object_accuracy": min(
            (row["object_accuracy"] for world in run["exhaustive_single_hop"].values()
             for row in world["per_relation"].values()), default=None),
        "weak_relations": weak,
    }


def aggregate(runs):
    """Cross-seed summary; keeps every seed visible instead of averaging only."""
    seeds = [run["train_seed"] for run in runs]
    answer = [run["full"]["answer_accuracy"] for run in runs]
    path = [run["full"]["full_path_accuracy"] for run in runs]
    tables = [_world_table(run["full"]) for run in runs]
    world_seeds = sorted(tables[0])
    per_world = {
        str(seed): {
            "mean": _mean([table[seed] for table in tables]),
            "min": min(table[seed] for table in tables),
            "max": max(table[seed] for table in tables),
            "perfect_seeds": sum(1 for table in tables if table[seed] == 1.0),
        }
        for seed in world_seeds
    }
    return {
        "seeds": seeds,
        "seed_count": len(runs),
        "answer_accuracy": {
            "mean": _mean(answer),
            "std": statistics.pstdev(answer) if len(answer) > 1 else 0.0,
            "min": min(answer),
            "max": max(answer),
            "each": answer,
        },
        "full_path_accuracy": {
            "mean": _mean(path),
            "std": statistics.pstdev(path) if len(path) > 1 else 0.0,
            "min": min(path),
            "max": max(path),
            "each": path,
        },
        "perfect_worlds_per_seed": [
            sum(1 for value in table.values() if value == 1.0) for table in tables
        ],
        "worlds_perfect_in_all_seeds": [
            seed for seed in world_seeds
            if all(table[seed] == 1.0 for table in tables)
        ],
        "no_memory_answer_accuracy": {
            "mean": _mean([run["no"]["answer_accuracy"] for run in runs]),
            "each": [run["no"]["answer_accuracy"] for run in runs],
        },
        "oracle_answer_accuracy": {
            "mean": _mean([run["oracle"]["answer_accuracy"] for run in runs]),
            "each": [run["oracle"]["answer_accuracy"] for run in runs],
        },
        "counterfactual_compliance": {
            "mean": _mean([run["counterfactual"]["wrong"]["counterfactual_compliance"]
                           for run in runs]),
            "each": [run["counterfactual"]["wrong"]["counterfactual_compliance"]
                     for run in runs],
        },
        "old_to_new_flip_given_baseline_old": {
            "mean": _mean([run["counterfactual"]["hot_update"]["old_to_new_flip_rate"]
                           for run in runs]),
            "each": [run["counterfactual"]["hot_update"]["old_to_new_flip_rate"]
                     for run in runs],
        },
        "per_world_answer_accuracy": per_world,
        "exhaustive_single_hop": {
            str(run["train_seed"]): _exhaustive_summary(run) for run in runs
        },
    }


def run_multiseed(output_dir, seeds, requested_device="auto", steps=10000,
                  dense_queries=4096, oracle_queries=1024, counterfactual_trials=256,
                  reuse=None):
    """Train each missing seed, evaluate all, and aggregate without dropping seeds."""
    from train import train_model

    os.makedirs(output_dir, exist_ok=True)
    runs = []
    for seed in seeds:
        seed_dir = os.path.join(output_dir, "seed-%d" % seed)
        checkpoint = os.path.join(seed_dir, "checkpoint.pt")
        if reuse and seed in reuse:
            checkpoint = reuse[seed]
        elif not os.path.exists(checkpoint):
            started = time.perf_counter()
            checkpoint = train_model(seed_dir, requested_device, False, steps, seed)
            print("seed %d trained in %.1fs" % (seed, time.perf_counter() - started), flush=True)
        run = evaluate_one(
            checkpoint, requested_device, dense_queries, oracle_queries, counterfactual_trials)
        run["seed_dir"] = seed_dir
        write_json(os.path.join(seed_dir, "results.json"), run)
        print("seed %d full=%.6f oracle=%.4f cf=%.4f" % (
            seed, run["full"]["answer_accuracy"], run["oracle"]["answer_accuracy"],
            run["counterfactual"]["wrong"]["counterfactual_compliance"]), flush=True)
        runs.append(run)
    results = {
        "benchmark": "multi-seed replication on identical fixed test worlds",
        "not_a_general_llm_claim": True,
        "source_sha256": source_tree_sha256(),
        "device": resolve_device(requested_device),
        "requested_steps": steps,
        "evaluation_config": {
            "dense_queries_per_mode": dense_queries,
            "oracle_queries": oracle_queries,
            "counterfactual_trials": counterfactual_trials,
            "test_world_count": 16,
            "test_world_seeds": [world["seed"] for world in fixed_worlds("test", 16, seed=9000)],
            "query_seed": 10000,
            "counterfactual_seed": 12000,
        },
        "aggregate": aggregate(runs),
        "runs": runs,
    }
    write_json(os.path.join(output_dir, "results.json"), results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/multiseed")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seeds", default="1235,1236,1237")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--dense-queries", type=int, default=4096)
    parser.add_argument("--oracle-queries", type=int, default=1024)
    parser.add_argument("--counterfactual-trials", type=int, default=256)
    parser.add_argument("--reuse", default=None,
                        help="Optional seed=path pairs to reuse existing checkpoints")
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    reuse = {}
    if args.reuse:
        for pair in args.reuse.split(","):
            seed, path = pair.split("=", 1)
            reuse[int(seed)] = path
    results = run_multiseed(
        args.output_dir, seeds, args.device, args.steps, args.dense_queries,
        args.oracle_queries, args.counterfactual_trials, reuse)
    summary = results["aggregate"]
    print("seeds:", summary["seeds"])
    print("answer mean=%.6f std=%.6f min=%.6f max=%.6f" % (
        summary["answer_accuracy"]["mean"], summary["answer_accuracy"]["std"],
        summary["answer_accuracy"]["min"], summary["answer_accuracy"]["max"]))
    print("perfect worlds per seed:", summary["perfect_worlds_per_seed"])
    print("results:", os.path.join(args.output_dir, "results.json"))


if __name__ == "__main__":
    main()
