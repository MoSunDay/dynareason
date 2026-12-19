"""Cross-seed aggregation for zero-shot chained composition."""

import argparse
import os
import statistics

from common import (
    load_checkpoint, parameter_sha256, resolve_device,
    source_tree_sha256, write_json,
)
from composition import evaluate_chains
from worlds import fixed_worlds


def _mean(values):
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def aggregate(runs, hop_counts):
    rows = []
    for hop_index, hops in enumerate(hop_counts):
        answer = [run["runs"][hop_index]["answer_accuracy"] for run in runs]
        path = [run["runs"][hop_index]["path_accuracy"] for run in runs]
        rows.append({
            "hops": hops,
            "answer_mean": _mean(answer),
            "answer_std": statistics.pstdev(answer) if len(answer) > 1 else 0.0,
            "answer_min": min(answer),
            "answer_max": max(answer),
            "answer_each": answer,
            "path_mean": _mean(path),
            "path_min": min(path),
            "path_max": max(path),
            "path_each": path,
        })
    return rows


def run_composition_multiseed(output_dir, checkpoints, requested_device="auto",
                              hop_counts=(2, 3, 4, 6, 8), total_queries=4096):
    device_name = resolve_device(requested_device)
    worlds = fixed_worlds("test", 16, seed=9000, n=64)
    runs = []
    for seed, checkpoint in sorted(checkpoints.items()):
        params, config, trained_steps = load_checkpoint(checkpoint, device_name)
        cache = {}
        before = parameter_sha256(params)
        chain_runs = [evaluate_chains(params, worlds, hops, total_queries, 21000, cache)
                      for hops in hop_counts]
        after = parameter_sha256(params)
        assert before == after
        runs.append({
            "train_seed": seed,
            "checkpoint": os.path.abspath(checkpoint),
            "trained_steps": trained_steps,
            "parameter_sha256_before": before,
            "parameter_sha256_after": after,
            "parameters_unchanged": before == after,
            "runs": chain_runs,
        })
        print("seed %d: %s" % (seed, ", ".join(
            "%d-hop %.4f" % (run["hops"], run["answer_accuracy"]) for run in chain_runs)),
            flush=True)
    results = {
        "benchmark": "cross-seed zero-shot chained composition",
        "not_a_general_llm_claim": True,
        "source_sha256": source_tree_sha256(),
        "device": device_name,
        "evaluation_config": {
            "hop_counts": list(hop_counts),
            "total_queries_per_run": total_queries,
            "query_seed": 21000,
            "test_world_seeds": [world["seed"] for world in worlds],
        },
        "aggregate": aggregate(runs, hop_counts),
        "runs": runs,
    }
    write_json(os.path.join(output_dir, "results.json"), results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoints", required=True,
                        help="Comma-separated seed=checkpoint paths")
    parser.add_argument("--hops", default="2,3,4,6,8")
    parser.add_argument("--total-queries", type=int, default=4096)
    args = parser.parse_args()
    checkpoints = {}
    for pair in args.checkpoints.split(","):
        seed, path = pair.split("=", 1)
        checkpoints[int(seed)] = path
    hop_counts = [int(value) for value in args.hops.split(",")]
    results = run_composition_multiseed(
        args.output_dir, checkpoints, args.device, hop_counts, args.total_queries)
    for row in results["aggregate"]:
        print("hops=%d answer mean=%.4f min=%.4f max=%.4f" % (
            row["hops"], row["answer_mean"], row["answer_min"], row["answer_max"]))


if __name__ == "__main__":
    main()
