"""Per-query failure diagnostics for a frozen kernel (no training, no updates)."""

import argparse
import collections
import os
import random

import torch

from common import (
    load_checkpoint, parameter_sha256, resolve_device,
    source_tree_sha256, write_json,
)
from eval_modes import _record
from memory import compile_world
from reader import candidate_logits, forward_batch, query_tensors
from slot_audit import probe_exhaustive_slots
from worlds import C, fixed_worlds, make_queries


def _mean(values):
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


def _display(value):
    return "N/A" if value is None else "%.4f" % value


def _row_output(output, row):
    """Slice one row out of a batched output, keeping nested hop dictionaries."""
    return {
        "prediction": output["prediction"][row:row + 1],
        "reads": output["reads"][row:row + 1],
        "hop1": {
            "object": output["hop1"]["object"][row:row + 1],
            "slot": output["hop1"]["slot"][row:row + 1],
            "valid": output["hop1"]["valid"][row:row + 1],
        },
        "hop2": {
            "object": output["hop2"]["object"][row:row + 1],
            "slot": output["hop2"]["slot"][row:row + 1],
            "valid": output["hop2"]["valid"][row:row + 1],
        },
    }


def _margin(logits, gold_index):
    """Gold logit minus the best competing logit; positive means gold wins."""
    row = logits[0].detach().float().cpu()
    gold_index = int(gold_index)
    gold = float(row[gold_index])
    others = [float(value) for index, value in enumerate(row) if index != gold_index]
    return gold - max(others)


def failure_mode(record):
    """Name the first stage that broke for one wrong answer."""
    if record["correct"]:
        return "correct"
    if not record["hop1_correct"]:
        return "hop1_object"
    if not record["hop2_slot_correct"]:
        return "hop2_slot"
    if not record["hop2_object_correct"]:
        return "hop2_object"
    return "candidate_scoring"


def rebuild_query(world, spec, rng):
    """Re-sample a candidate set for a fixed (start, r1, r2) path."""
    n = len(world["entities"])
    middle = world["objects"][(spec["start"], spec["r1"])]
    answer = world["objects"][(middle, spec["r2"])]
    distractors = [i for i in range(n) if i != answer]
    candidates = [answer] + rng.sample(distractors, C - 1)
    rng.shuffle(candidates)
    return {
        "start": spec["start"],
        "r1": spec["r1"],
        "r2": spec["r2"],
        "middle": middle,
        "answer": answer,
        "candidates": candidates,
        "correct_slot": candidates.index(answer),
        "support": ((spec["start"], spec["r1"]), (middle, spec["r2"])),
    }


@torch.no_grad()
def collect_records(params, worlds, total_queries, seed, cache):
    """Run the normal full-memory path and keep per-query diagnostics."""
    device = params["writer_key.w1"].device
    records = []
    remaining = total_queries
    for index, world in enumerate(worlds):
        if remaining == 0:
            break
        count = remaining // (len(worlds) - index)
        if count == 0:
            continue
        queries = make_queries(world, count, seed + index)
        memory = compile_world(world, params, cache)
        output = forward_batch(memory, params, query_tensors(queries, device), False)
        for row, query in enumerate(queries):
            record = _record(_row_output(output, row), query)
            records.append({
                "world": world["seed"],
                "start": query["start"],
                "r1": query["r1"],
                "r2": query["r2"],
                "middle": query["middle"],
                "answer": query["answer"],
                "prediction": int(output["prediction"][row]),
                "hop1_slot": int(output["hop1"]["slot"][row]),
                "hop2_slot": int(output["hop2"]["slot"][row]),
                "correct": bool(record["answer"]),
                "hop1_correct": bool(record["hop1"]),
                "hop1_slot_correct": bool(record["hop1_slot"]),
                "hop2_slot_correct": bool(record["hop2_slot"]),
                "hop2_object_correct": bool(record["hop2_object"]),
                "hop1_margin": _margin(output["hop1"]["logits"][row:row + 1], query["r1"]),
                "hop2_margin": _margin(output["hop2"]["logits"][row:row + 1], query["r2"]),
                "answer_margin": _margin(output["logits"][row:row + 1], query["correct_slot"]),
            })
        remaining -= count
    return records


def summarize(records):
    """Aggregate errors by world, failure stage, relation pair, and start entity."""
    per_world = {}
    for seed in sorted({record["world"] for record in records}):
        rows = [record for record in records if record["world"] == seed]
        errors = [record for record in rows if not record["correct"]]
        per_world[str(seed)] = {
            "queries": len(rows),
            "answer_accuracy": _mean([float(r["correct"]) for r in rows]),
            "errors": len(errors),
            "failure_modes": dict(sorted(collections.Counter(
                failure_mode(record) for record in errors).items())),
        }
    errors = [record for record in records if not record["correct"]]
    pairs = collections.Counter((r["r1"], r["r2"]) for r in errors)
    starts = collections.Counter(r["start"] for r in errors)
    relation_counts = collections.Counter()
    slot_confusions = {}
    margin_ranges = {}
    for mode, record_key, margin_key in (
        ("hop1_object", "r1", "hop1_margin"),
        ("hop2_slot", "r2", "hop2_margin"),
        ("candidate_scoring", None, "answer_margin"),
    ):
        rows = [record for record in errors if failure_mode(record) == mode]
        if record_key is not None:
            relation_counts.update(str(record[record_key]) for record in rows)
            predicted_key = "hop1_slot" if mode == "hop1_object" else "hop2_slot"
            slot_confusions[mode] = dict(sorted(collections.Counter(
                "%d->%d" % (record[record_key], record[predicted_key])
                for record in rows).items()))
        if rows:
            margins = [record[margin_key] for record in rows]
            margin_ranges[mode] = {
                "min": min(margins), "max": max(margins), "mean": _mean(margins),
            }
    return {
        "queries": len(records),
        "errors": len(errors),
        "answer_accuracy": _mean([float(r["correct"]) for r in records]),
        "failure_modes": dict(sorted(collections.Counter(
            failure_mode(record) for record in errors).items())),
        "per_world": per_world,
        "error_relation_pairs": {"%d,%d" % key: value for key, value in sorted(pairs.items())},
        "error_start_entities": {str(key): value for key, value in sorted(starts.items())},
        "distinct_error_pairs": len(pairs),
        "distinct_error_starts": len(starts),
        "failure_stage_relation_ids": dict(sorted(relation_counts.items())),
        "failure_stage_slot_confusions": slot_confusions,
        "failure_stage_gold_margin_ranges": margin_ranges,
        "mean_hop1_margin_errors": _mean([r["hop1_margin"] for r in errors]),
        "mean_hop2_margin_errors": _mean([r["hop2_margin"] for r in errors]),
        "mean_answer_margin_errors": _mean([r["answer_margin"] for r in errors]),
        "mean_answer_margin_correct": _mean([
            r["answer_margin"] for r in records if r["correct"]]),
        "min_answer_margin_correct": min(
            (r["answer_margin"] for r in records if r["correct"]), default=None),
    }


def _materialize_specs(world, specs, seed):
    """Give every probe the same fixed candidate set per failing path."""
    rng = random.Random(seed)
    return [rebuild_query(world, spec, rng) for spec in specs]


@torch.no_grad()
def probe_gold_routing(params, world, specs, cache, seed):
    """Feed the gold middle into hop 2 to isolate hop-2 reading and scoring."""
    if not specs:
        return []
    device = params["writer_key.w1"].device
    queries = _materialize_specs(world, specs, seed)
    memory = compile_world(world, params, cache)
    batch = query_tensors(queries, device)
    output = forward_batch(memory, params, batch, True)
    return [{
        "answer": int(output["prediction"][index]) == query["answer"],
        "hop2_slot": int(output["hop2"]["slot"][index]) == query["r2"],
        "hop2_object": int(output["hop2"]["object"][index]) == query["answer"],
    } for index, query in enumerate(queries)]


@torch.no_grad()
def probe_gold_slot(params, world, specs, cache, seed):
    """Read the gold slot directly, bypassing attention; isolates candidate scoring."""
    if not specs:
        return []
    device = params["writer_key.w1"].device
    queries = _materialize_specs(world, specs, seed)
    memory = compile_world(world, params, cache)
    rows = []
    for query in queries:
        vector = memory["values"][query["middle"], query["r2"]].unsqueeze(0)
        candidates = torch.tensor([query["candidates"]], dtype=torch.long, device=device)
        logits = candidate_logits(vector, memory, candidates)
        rows.append(int(logits.argmax(dim=-1)[0]) == query["correct_slot"])
    return rows


@torch.no_grad()
def probe_candidate_stability(params, world, specs, cache, repeats, seed):
    """Re-sample candidate sets for the same failing paths; measures luck vs system."""
    if not specs:
        return {"specs": 0, "repeats": repeats, "mean_accuracy": None, "always_wrong": 0}
    device = params["writer_key.w1"].device
    memory = compile_world(world, params, cache)
    rng = random.Random(seed)
    per_spec = []
    for spec in specs:
        outcomes = []
        for _ in range(repeats):
            query = rebuild_query(world, spec, rng)
            output = forward_batch(memory, params, query_tensors([query], device), False)
            outcomes.append(int(output["prediction"][0]) == query["answer"])
        per_spec.append(outcomes)
    grouped = {}
    for mode in sorted({spec.get("failure_mode", "unknown") for spec in specs}):
        rows = [row for spec, row in zip(specs, per_spec)
                if spec.get("failure_mode", "unknown") == mode]
        grouped[mode] = {
            "specs": len(rows),
            "mean_accuracy": _mean([float(value) for row in rows for value in row]),
            "always_wrong": sum(1 for row in rows if not any(row)),
            "always_right": sum(1 for row in rows if all(row)),
        }
    return {
        "specs": len(specs),
        "repeats": repeats,
        "mean_accuracy": _mean([float(value) for row in per_spec for value in row]),
        "always_wrong": sum(1 for row in per_spec if not any(row)),
        "always_right": sum(1 for row in per_spec if all(row)),
        "by_failure_mode": grouped,
    }


def run_diagnostics(checkpoint, output_dir, requested_device="auto",
                    dense_queries=4096, world_seeds=None, stability_repeats=8):
    device_name = resolve_device(requested_device)
    params, config, trained_steps = load_checkpoint(checkpoint, device_name)
    os.makedirs(output_dir, exist_ok=True)
    cache = {}
    test_worlds = fixed_worlds("test", 16, seed=9000, n=int(config.get("eval_world_size", 64)))
    before = parameter_sha256(params)
    records = collect_records(params, test_worlds, dense_queries, 10000, cache)
    summary = summarize(records)
    targets = [world for world in test_worlds
               if world_seeds is None or world["seed"] in set(world_seeds)]
    if not targets:
        targets = sorted(test_worlds, key=lambda world: _world_accuracy(records, world["seed"]))[:1]
    details = {}
    for world in targets:
        errors = [record for record in records
                  if record["world"] == world["seed"] and not record["correct"]]
        specs = [{"start": r["start"], "r1": r["r1"], "r2": r["r2"],
                  "middle": r["middle"], "answer": r["answer"],
                  "failure_mode": failure_mode(r), "prediction": r["prediction"],
                  "hop1_slot": r["hop1_slot"], "hop2_slot": r["hop2_slot"],
                  "hop1_margin": r["hop1_margin"], "hop2_margin": r["hop2_margin"]}
                 for r in errors]
        gold_routing = probe_gold_routing(params, world, specs, cache, 41000 + int(world["seed"]))
        gold_slot = probe_gold_slot(params, world, specs, cache, 41000 + int(world["seed"]))
        stability = probe_candidate_stability(
            params, world, specs, cache, stability_repeats, 31000 + int(world["seed"]))
        exhaustive = probe_exhaustive_slots(params, world, cache)
        details[str(world["seed"])] = {
            "exhaustive_single_hop": exhaustive,
            "errors": len(errors),
            "gold_hop1_routing_accuracy": (
                _mean([float(v["answer"]) for v in gold_routing]) if specs else None),
            "gold_hop1_routing_hop2_slot_accuracy": (
                _mean([float(v["hop2_slot"]) for v in gold_routing]) if specs else None),
            "gold_hop1_routing_hop2_object_accuracy": (
                _mean([float(v["hop2_object"]) for v in gold_routing]) if specs else None),
            "gold_slot_scoring_accuracy": (
                _mean([float(v) for v in gold_slot]) if specs else None),
            "candidate_resampling": stability,
            "error_specs": [
                {key: value for key, value in spec.items()} for spec in specs
            ],
        }
    after = parameter_sha256(params)
    assert before == after
    results = {
        "benchmark": "synthetic two-hop failure diagnostics",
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
            "dense_queries": dense_queries,
            "stability_repeats": stability_repeats,
            "world_seeds": sorted(int(w["seed"]) for w in targets),
        },
        "summary": summary,
        "world_details": details,
        "probe_contract": (
            "gold routing feeds the gold middle into hop 2; gold slot reads values "
            "directly and bypasses attention; both are diagnostic upper bounds"
        ),
    }
    write_json(os.path.join(output_dir, "results.json"), results)
    return results


def _world_accuracy(records, seed):
    rows = [record for record in records if record["world"] == seed]
    return _mean([float(record["correct"]) for record in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dense-queries", type=int, default=4096)
    parser.add_argument("--world-seeds", default=None,
                        help="Comma-separated test world seeds to probe in detail")
    parser.add_argument("--stability-repeats", type=int, default=8)
    args = parser.parse_args()
    seeds = ([int(value) for value in args.world_seeds.split(",")]
             if args.world_seeds else None)
    output_dir = args.output_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)), "diagnostics")
    results = run_diagnostics(
        args.checkpoint, output_dir, args.device, args.dense_queries,
        seeds, args.stability_repeats)
    summary = results["summary"]
    print("answer accuracy: %.6f (%d/%d)" % (
        summary["answer_accuracy"], summary["queries"] - summary["errors"],
        summary["queries"]))
    print("failure modes:", summary["failure_modes"])
    for seed, detail in results["world_details"].items():
        print("world %s: errors=%d gold_answer=%s gold_hop2_slot=%s "
              "gold_slot_scoring=%s resample=%s" % (
            seed, detail["errors"], _display(detail["gold_hop1_routing_accuracy"]),
            _display(detail["gold_hop1_routing_hop2_slot_accuracy"]),
            _display(detail["gold_slot_scoring_accuracy"]), detail["candidate_resampling"]))
    print("results:", os.path.join(output_dir, "results.json"))


if __name__ == "__main__":
    main()
