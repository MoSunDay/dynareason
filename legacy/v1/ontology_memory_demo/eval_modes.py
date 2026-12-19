"""Full, two-fact oracle, and empty-memory evaluation."""

import random

import torch

from memory import compile_world
from reader import forward_batch, query_tensors
from worlds import make_queries, make_query


def _mean(values):
    return float(sum(values) / len(values)) if values else 0.0


def _record(output, query, include_path=True):
    prediction = int(output["prediction"][0])
    record = {
        "answer": float(prediction == query["answer"]),
        "reads": float(output["reads"][0]),
    }
    if not include_path:
        record.update({
            "path": None,
            "hop1": None,
            "hop1_slot": None,
            "hop2_slot": None,
            "hop2_object": None,
        })
        return record
    hop1_object = int(output["hop1"]["object"][0])
    hop2_object = int(output["hop2"]["object"][0])
    hop1_slot = int(output["hop1"]["slot"][0])
    hop2_slot = int(output["hop2"]["slot"][0])
    hop1_valid = bool(output["hop1"]["valid"][0])
    hop2_valid = bool(output["hop2"]["valid"][0])
    record.update({
        "path": float(
            hop1_valid and hop2_valid
            and hop1_slot == query["r1"] and hop2_slot == query["r2"]
            and hop1_object == query["middle"]
            and hop2_object == query["answer"]
            and prediction == query["answer"]
        ),
        "hop1": float(hop1_valid and hop1_object == query["middle"]),
        "hop1_slot": float(hop1_valid and hop1_slot == query["r1"]),
        "hop2_slot": float(hop2_valid and hop2_slot == query["r2"]),
        "hop2_object": float(hop2_valid and hop2_object == query["answer"]),
    })
    return record


def _optional_mean(records, key):
    values = [record[key] for record in records]
    if all(value is None for value in values):
        return None
    assert all(value is not None for value in values)
    return _mean(values)


def _summary(records, stored):
    return {
        "queries": len(records),
        "answer_accuracy": _mean([r["answer"] for r in records]),
        "full_path_accuracy": _optional_mean(records, "path"),
        "hop1_accuracy": _optional_mean(records, "hop1"),
        "hop1_slot_accuracy": _optional_mean(records, "hop1_slot"),
        "hop2_slot_accuracy": _optional_mean(records, "hop2_slot"),
        "hop2_object_accuracy": _optional_mean(records, "hop2_object"),
        "mean_valid_triples_read_per_query": _mean([r["reads"] for r in records]),
        "max_valid_triples_read_per_query": max([r["reads"] for r in records] or [0]),
        "mean_compiled_facts": _mean(stored),
    }


@torch.no_grad()
def evaluate_dense_or_empty(params, worlds, total_queries, seed, cache, mode):
    assert mode in ("full", "no")
    device = params["writer_key.w1"].device
    records = []
    stored = []
    world_metrics = []
    remaining = total_queries
    for index, world in enumerate(worlds):
        if remaining == 0:
            break
        count = remaining // (len(worlds) - index)
        if count == 0:
            continue
        queries = make_queries(world, count, seed + index)
        triples = world["triples"] if mode == "full" else []
        memory = compile_world(world, params, cache, triples=triples)
        output = forward_batch(memory, params, query_tensors(queries, device), False)
        world_records = []
        for row in range(count):
            # Slice explicitly because hop fields are nested dictionaries.
            single = {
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
            record = _record(single, queries[row], include_path=mode != "no")
            records.append(record)
            world_records.append(record)
        stored.append(float(memory["stored_triples"]))
        world_metrics.append({
            "seed": world["seed"],
            "queries": count,
            "answer_accuracy": _mean([r["answer"] for r in world_records]),
            "hop1_accuracy": _optional_mean(world_records, "hop1"),
            "hop2_slot_accuracy": _optional_mean(world_records, "hop2_slot"),
            "full_path_accuracy": _optional_mean(world_records, "path"),
        })
        remaining -= count
    result = _summary(records, stored)
    result["mode"] = mode
    result["world_metrics"] = world_metrics
    return result


@torch.no_grad()
def evaluate_oracle(params, worlds, total_queries, seed, cache):
    """Compile exactly the two gold supports, but route with predicted hop 1."""
    device = params["writer_key.w1"].device
    records = []
    stored = []
    rng = random.Random(seed)
    for index in range(total_queries):
        world = worlds[index % len(worlds)]
        query = make_query(world, rng)
        while len(set(query["support"])) != 2:
            query = make_query(world, rng)
        triples = [world["triples"][world["edge_rows"][edge]] for edge in query["support"]]
        assert len(triples) == 2
        memory = compile_world(world, params, cache, triples=triples)
        batch = query_tensors([query], device)
        output = forward_batch(memory, params, batch, False)
        records.append(_record(output, query))
        stored.append(float(memory["stored_triples"]))
    result = _summary(records, stored)
    result["mode"] = "oracle_two_supporting_facts_only"
    result["routing"] = "hop 2 address is argmax hop 1 object, never gold middle"
    return result
