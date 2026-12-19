"""Exhaustive single-hop slot audit over every subject and relation."""

import collections

import torch

from memory import compile_world, read_hop
from worlds import R


def _mean(values):
    values = list(values)
    return float(sum(values) / len(values)) if values else 0.0


@torch.no_grad()
def probe_exhaustive_slots(params, world, cache):
    """Read every (subject, relation) once to expose relation-local addressing gaps."""
    device = params["writer_key.w1"].device
    memory = compile_world(world, params, cache)
    pairs = [(subject, relation) for subject in range(len(world["entities"]))
             for relation in range(R)]
    current = torch.tensor([pair[0] for pair in pairs], dtype=torch.long, device=device)
    relations = torch.tensor([pair[1] for pair in pairs], dtype=torch.long, device=device)
    output = read_hop(memory, params, current, relations)
    per_relation = {}
    for relation in range(R):
        rows = [index for index, pair in enumerate(pairs) if pair[1] == relation]
        slot_correct = [int(output["slot"][index]) == relation for index in rows]
        object_correct = [int(output["object"][index]) == world["objects"][pairs[index]]
                          for index in rows]
        confusions = collections.Counter(
            "%d->%d" % (relation, int(output["slot"][index]))
            for index in rows if int(output["slot"][index]) != relation)
        per_relation[str(relation)] = {
            "queries": len(rows),
            "slot_accuracy": _mean([float(value) for value in slot_correct]),
            "object_accuracy": _mean([float(value) for value in object_correct]),
            "errors": sum(not value for value in object_correct),
            "confusions": dict(sorted(confusions.items())),
        }
    return {
        "queries": len(pairs),
        "object_accuracy": _mean([
            float(int(output["object"][index]) == world["objects"][pair])
            for index, pair in enumerate(pairs)]),
        "per_relation": per_relation,
    }

