"""Zero-shot multi-hop composition with a frozen two-hop kernel (no training)."""

import argparse
import os
import random

import torch

from common import (
    load_checkpoint, parameter_sha256, resolve_device,
    source_tree_sha256, write_json,
)
from memory import compile_world, read_hop
from reader import candidate_logits
from worlds import C, R, fixed_worlds


def _mean(values):
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def make_chain_query(world, hops, rng):
    """Build one path query: start -r0-> ... -r(hops-1)-> answer."""
    n = len(world["entities"])
    start = rng.randrange(n)
    relations = [rng.randrange(R) for _ in range(hops)]
    nodes = [start]
    for relation in relations:
        nodes.append(world["objects"][(nodes[-1], relation)])
    answer = nodes[-1]
    distractors = [i for i in range(n) if i != answer]
    candidates = [answer] + rng.sample(distractors, C - 1)
    rng.shuffle(candidates)
    return {
        "start": start,
        "relations": relations,
        "nodes": nodes,
        "answer": answer,
        "candidates": candidates,
        "correct_slot": candidates.index(answer),
    }


def chain_tensors(queries, hops, device):
    batch = {
        "start": torch.tensor([q["start"] for q in queries], dtype=torch.long, device=device),
        "candidates": torch.tensor([q["candidates"] for q in queries], dtype=torch.long, device=device),
        "correct_slot": torch.tensor([q["correct_slot"] for q in queries], dtype=torch.long, device=device),
    }
    for index in range(hops):
        batch["r%d" % index] = torch.tensor(
            [q["relations"][index] for q in queries], dtype=torch.long, device=device)
    return batch


@torch.no_grad()
def chain_forward(memory, params, batch, hops):
    """Chain strict predicted addresses: hop i+1 reads the object hop i predicted."""
    current = batch["start"]
    outputs = []
    reads = None
    for index in range(hops):
        hop = read_hop(memory, params, current, batch["r%d" % index])
        outputs.append(hop)
        reads = hop["reads"] if reads is None else reads + hop["reads"]
        current = hop["object"]
    logits = candidate_logits(outputs[-1]["output"], memory, batch["candidates"])
    prediction = batch["candidates"].gather(
        1, logits.argmax(dim=-1, keepdim=True)).squeeze(1)
    return {"hops": outputs, "logits": logits, "prediction": prediction, "reads": reads}


@torch.no_grad()
def evaluate_chains(params, worlds, hops, total_queries, seed, cache):
    device = params["writer_key.w1"].device
    records = []
    remaining = total_queries
    world_metrics = []
    for index, world in enumerate(worlds):
        if remaining == 0:
            break
        count = remaining // (len(worlds) - index)
        if count == 0:
            continue
        rng = random.Random(seed + index)
        queries = [make_chain_query(world, hops, rng) for _ in range(count)]
        memory = compile_world(world, params, cache)
        output = chain_forward(memory, params, chain_tensors(queries, hops, device), hops)
        world_records = []
        for row, query in enumerate(queries):
            predicted = [int(hop["object"][row]) for hop in output["hops"]]
            expected = query["nodes"][1:]
            record = {
                "answer": float(int(output["prediction"][row]) == query["answer"]),
                "path": float(predicted == expected),
                "per_hop": [float(a == b) for a, b in zip(predicted, expected)],
                "reads": float(output["reads"][row]),
            }
            records.append(record)
            world_records.append(record)
        world_metrics.append({
            "seed": world["seed"],
            "queries": count,
            "answer_accuracy": _mean([r["answer"] for r in world_records]),
            "path_accuracy": _mean([r["path"] for r in world_records]),
        })
        remaining -= count
    return {
        "hops": hops,
        "queries": len(records),
        "answer_accuracy": _mean([r["answer"] for r in records]),
        "path_accuracy": _mean([r["path"] for r in records]),
        "per_hop_accuracy": [
            _mean([r["per_hop"][index] for r in records]) for index in range(hops)
        ],
        "mean_valid_triples_read_per_query": _mean([r["reads"] for r in records]),
        "max_valid_triples_read_per_query": max(r["reads"] for r in records or [0]),
        "world_metrics": world_metrics,
        "routing": "each hop addresses the previous hop argmax object, never gold nodes",
    }


def run_composition(checkpoint, output_dir, requested_device="auto",
                    hop_counts=(2, 3, 4), total_queries=4096, world_count=16):
    device_name = resolve_device(requested_device)
    params, config, trained_steps = load_checkpoint(checkpoint, device_name)
    os.makedirs(output_dir, exist_ok=True)
    n = int(config.get("eval_world_size", 64))
    worlds = fixed_worlds("test", world_count, seed=9000, n=n)
    cache = {}
    before = parameter_sha256(params)
    runs = [evaluate_chains(params, worlds, hops, total_queries, 21000, cache)
            for hops in hop_counts]
    after = parameter_sha256(params)
    assert before == after
    results = {
        "benchmark": "zero-shot chained composition with a frozen two-hop kernel",
        "not_a_general_llm_claim": True,
        "device": device_name,
        "checkpoint": os.path.abspath(checkpoint),
        "trained_steps": trained_steps,
        "train_seed": int(config.get("seed", 1234)),
        "source_sha256": source_tree_sha256(),
        "parameter_sha256_before": before,
        "parameter_sha256_after": after,
        "parameters_unchanged": before == after,
        "evaluation_config": {
            "hop_counts": list(hop_counts),
            "total_queries_per_run": total_queries,
            "world_count": world_count,
            "world_seeds": [world["seed"] for world in worlds],
        },
        "runs": runs,
        "claim_boundary": (
            "composition reuses the same two-hop reader; longer chains multiply "
            "single-hop addressing errors and are not a new training result"
        ),
    }
    write_json(os.path.join(output_dir, "results.json"), results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hops", default="2,3,4")
    parser.add_argument("--total-queries", type=int, default=4096)
    parser.add_argument("--world-count", type=int, default=16)
    args = parser.parse_args()
    hop_counts = [int(value) for value in args.hops.split(",")]
    assert all(value >= 2 for value in hop_counts)
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)), "composition")
    results = run_composition(
        args.checkpoint, output_dir, args.device, hop_counts,
        args.total_queries, args.world_count)
    for run in results["runs"]:
        print("hops=%d answer=%.4f path=%.4f per_hop=%s reads=%.1f" % (
            run["hops"], run["answer_accuracy"], run["path_accuracy"],
            ["%.4f" % value for value in run["per_hop_accuracy"]],
            run["mean_valid_triples_read_per_query"]))
    print("results:", os.path.join(output_dir, "results.json"))


if __name__ == "__main__":
    main()
