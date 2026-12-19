"""Exhaustive validation relation-slot audit and worst-relation acceptance gate."""

import torch

from m1_losses import hard_negative_stats, read_value_logits
from memory import compile_world, read_hop
from model import writer_value
from worlds import R, make_world


def worlds_from_seeds(split, seeds, n, entity_pool=256, relation_pool=64):
    """Materialize a recorded plan without assuming contiguous world seeds."""
    if split not in ("val", "test"):
        raise ValueError("M1 seed plans only materialize validation or test worlds")
    return [
        make_world(split, seed, n=n, entity_pool=entity_pool, relation_pool=relation_pool)
        for seed in seeds
    ]


def _empty_relation_rows(world):
    return [{
        "world_seed": int(world["seed"]),
        "relation": relation,
        "entities": 0,
        "slot_correct": 0,
        "object_correct": 0,
        "read_object_correct": 0,
        "margins": [],
        "hard_negative_relations": {},
    } for relation in range(R)]


@torch.no_grad()
def audit_world(params, world, cache=None, batch_size=512):
    """Compile and evaluate every entity x relation, without reducing averages."""
    memory = compile_world(world, params, cache)
    return audit_compiled_world(params, world, memory, batch_size)


@torch.no_grad()
def audit_compiled_world(params, world, memory, batch_size=512):
    """Audit a compiled memory; explicit memory also supports fault injection."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    object_values = writer_value(memory["entity_vectors"], params)
    n = len(world["entities"])
    current = torch.arange(n, device=memory["keys"].device).repeat_interleave(R)
    relation = torch.arange(R, device=memory["keys"].device).repeat(n)
    rows = _empty_relation_rows(world)
    for offset in range(0, current.shape[0], batch_size):
        chunk_current = current[offset:offset + batch_size]
        chunk_relation = relation[offset:offset + batch_size]
        hop = read_hop(memory, params, chunk_current, chunk_relation)
        target_objects = memory["object_ids"][chunk_current, chunk_relation]
        read_objects = read_value_logits(hop["output"], object_values).argmax(dim=-1)
        stats = hard_negative_stats(hop["logits"], chunk_relation, memory["mask"][chunk_current])
        for index in range(chunk_current.shape[0]):
            r = int(chunk_relation[index])
            row = rows[r]
            row["entities"] += 1
            row["slot_correct"] += int(int(hop["slot"][index]) == r)
            row["object_correct"] += int(int(hop["object"][index]) == int(target_objects[index]))
            row["read_object_correct"] += int(
                int(read_objects[index]) == int(target_objects[index])
            )
            row["margins"].append(float(stats["margin"][index]))
            hard_relation = int(stats["hard_negative_index"][index])
            counts = row["hard_negative_relations"]
            counts[hard_relation] = counts.get(hard_relation, 0) + 1
    result = []
    for row in rows:
        count = row["entities"]
        margins = row.pop("margins")
        hard_negatives = row.pop("hard_negative_relations")
        row.update({
            "slot_accuracy": float(row["slot_correct"] / count),
            "object_accuracy": float(row["object_correct"] / count),
            "read_object_accuracy": float(row["read_object_correct"] / count),
            "min_correct_hard_negative_margin": float(min(margins)),
            "mean_correct_hard_negative_margin": float(sum(margins) / count),
            "hard_negative_relations": dict(sorted(hard_negatives.items())),
        })
        result.append(row)
    return result


@torch.no_grad()
def audit_validation_worlds(params, worlds, cache=None, batch_size=512):
    """Audit all worlds without reducing them to one average metric."""
    rows = []
    for world in worlds:
        rows.extend(audit_world(params, world, cache, batch_size))
    weakest = min(
        rows, key=lambda row: (
            row["slot_accuracy"], row["read_object_accuracy"], row["object_accuracy"]
        )
    )
    return {
        "contract": (
            "every validation entity x every relation; global value-read decoding; "
            "no averaging across relations"
        ),
        "world_count": len(worlds),
        "world_seeds": [int(world["seed"]) for world in worlds],
        "entity_relation_queries": sum(row["entities"] for row in rows),
        "relation_rows": rows,
        "min_relation_slot_accuracy": float(weakest["slot_accuracy"]),
        "min_relation_object_accuracy": float(min(
            row["object_accuracy"] for row in rows
        )),
        "min_relation_read_object_accuracy": float(min(
            row["read_object_accuracy"] for row in rows
        )),
        "min_correct_hard_negative_margin": float(min(
            row["min_correct_hard_negative_margin"] for row in rows
        )),
        "weakest_relation": {
            "world_seed": weakest["world_seed"],
            "relation": weakest["relation"],
            "slot_accuracy": weakest["slot_accuracy"],
            "object_accuracy": weakest["object_accuracy"],
            "read_object_accuracy": weakest["read_object_accuracy"],
        },
    }


def acceptance_gate(audit, min_slot_accuracy=0.95, min_object_accuracy=0.0,
                    min_margin=None, min_read_object_accuracy=0.95):
    """Reject weak routing and, when requested, corrupt global value reads."""
    if not 0.0 <= min_slot_accuracy <= 1.0:
        raise ValueError("min_slot_accuracy must be between zero and one")
    if not 0.0 <= min_object_accuracy <= 1.0:
        raise ValueError("min_object_accuracy must be between zero and one")
    if min_read_object_accuracy is not None and not 0.0 <= min_read_object_accuracy <= 1.0:
        raise ValueError("min_read_object_accuracy must be between zero and one")
    weak = []
    for row in audit["relation_rows"]:
        reasons = []
        if row["slot_accuracy"] < min_slot_accuracy:
            reasons.append("slot_accuracy")
        if row["object_accuracy"] < min_object_accuracy:
            reasons.append("object_accuracy")
        read_object = row.get("read_object_accuracy")
        if min_read_object_accuracy is not None and (
            read_object is None or read_object < min_read_object_accuracy
        ):
            reasons.append("read_object_accuracy")
        margin = row["min_correct_hard_negative_margin"]
        if min_margin is not None and margin < min_margin:
            reasons.append("hard_negative_margin")
        if reasons:
            weak.append({
                "world_seed": row["world_seed"],
                "relation": row["relation"],
                "slot_accuracy": row["slot_accuracy"],
                "object_accuracy": row["object_accuracy"],
                "read_object_accuracy": read_object,
                "min_correct_hard_negative_margin": margin,
                "reasons": reasons,
            })
    return {
        "accepted": not weak,
        "gate": "no catastrophic validation world x relation slot or value read",
        "thresholds": {
            "min_slot_accuracy": float(min_slot_accuracy),
            "min_object_accuracy": float(min_object_accuracy),
            "min_read_object_accuracy": (
                None if min_read_object_accuracy is None
                else float(min_read_object_accuracy)
            ),
            "min_correct_hard_negative_margin": (
                None if min_margin is None else float(min_margin)
            ),
        },
        "audited_relations": len(audit["relation_rows"]),
        "catastrophic_relation_count": len(weak),
        "weak_relations": weak,
    }
