"""Compiled neural facts and local permutation-preserving hot updates."""

import torch

from model import reader_query, writer_key, writer_value
from symbols import symbol_matrix
from worlds import R


def compile_world(world, params, cache=None, triples=None):
    """Compile authoritative triples in O(number of supplied triples)."""
    dim = int(params["writer_value.w2"].shape[0])
    device = params["writer_value.w2"].device
    entity_vectors = symbol_matrix(world["entities"], dim, cache, device)
    relation_vectors = symbol_matrix(world["relations"], dim, cache, device)
    n = len(world["entities"])
    if triples is None:
        triples = world["triples"]
    triples = list(triples)
    keys = torch.zeros((n, R, dim), device=device)
    values = torch.zeros((n, R, dim), device=device)
    object_ids = torch.zeros((n, R), dtype=torch.long, device=device)
    mask = torch.zeros((n, R), dtype=torch.bool, device=device)
    index = {}
    if triples:
        subjects = torch.tensor([t[0] for t in triples], dtype=torch.long, device=device)
        relations = torch.tensor([t[1] for t in triples], dtype=torch.long, device=device)
        objects = torch.tensor([t[2] for t in triples], dtype=torch.long, device=device)
        fact_keys = writer_key(entity_vectors[subjects], relation_vectors[relations], params)
        fact_values = writer_value(entity_vectors[objects], params)
        keys[subjects, relations] = fact_keys
        values[subjects, relations] = fact_values
        object_ids[subjects, relations] = objects
        mask[subjects, relations] = True
        index = {(s, r): (s, r) for s, r, _ in triples}
    return {
        "keys": keys,
        "values": values,
        "object_ids": object_ids,
        "mask": mask,
        "index": index,
        "entity_vectors": entity_vectors,
        "relation_vectors": relation_vectors,
        "stored_triples": len(triples),
        "world_size": n,
    }


def read_hop(memory, params, current, relation):
    """Gather valid slots only; empty rows get sentinel paths, never argmax paths."""
    # A preceding empty hop uses current=-1. Clamp only for safe gathering and
    # explicitly invalidate that row so entity zero cannot become a pseudo-path.
    safe_current = current.clamp_min(0)
    keys = memory["keys"][safe_current]
    values = memory["values"][safe_current]
    mask = memory["mask"][safe_current] & (current >= 0).unsqueeze(1)
    object_ids = memory["object_ids"][safe_current]
    current_vectors = memory["entity_vectors"][safe_current]
    relation_vectors = memory["relation_vectors"][relation]
    query = reader_query(current_vectors, relation_vectors, params)
    logits = (keys * query.unsqueeze(1)).sum(dim=-1) / (keys.shape[-1] ** 0.5)
    logits = logits.masked_fill(~mask, -1e4)
    weights = torch.softmax(logits, dim=-1) * mask.to(logits.dtype)
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    output = (weights.unsqueeze(-1) * values).sum(dim=1)
    valid = mask.any(dim=-1)
    valid_rows = valid.nonzero(as_tuple=False).squeeze(1)
    slot = torch.full_like(current, -1)
    predicted_object = torch.full_like(current, -1)
    if valid_rows.numel():
        # Argmax is evaluated only for rows with at least one valid fact.
        selected_slots = logits.index_select(0, valid_rows).argmax(dim=-1)
        selected_objects = object_ids[valid_rows, selected_slots]
        slot = slot.scatter(0, valid_rows, selected_slots)
        predicted_object = predicted_object.scatter(0, valid_rows, selected_objects)
    return {
        "query": query,
        "logits": logits,
        "weights": weights,
        "output": output,
        "slot": slot,
        "object": predicted_object,
        "current": current,
        "valid": valid,
        "reads": mask.sum(dim=-1),
        "keys_shape": tuple(keys.shape),
        "values_shape": tuple(values.shape),
    }


@torch.no_grad()
def hot_set_edge(world, memory, params, subject, relation, new_object):
    """Swap two permutation targets; touch only those two compiled slots."""
    subject, relation, new_object = int(subject), int(relation), int(new_object)
    old_object = world["objects"][(subject, relation)]
    if old_object == new_object:
        return {"changed_edges": [], "changed_rows": [], "donor": subject}
    donor = world["inverse"][(relation, new_object)]
    changes = ((subject, new_object), (donor, old_object))
    changed_rows = []
    for changed_subject, target in changes:
        row = world["edge_rows"][(changed_subject, relation)]
        world["triples"][row] = (changed_subject, relation, target)
        world["objects"][(changed_subject, relation)] = target
        world["inverse"][(relation, target)] = changed_subject
        changed_rows.append(row)
        memory["object_ids"][changed_subject, relation] = target
        memory["mask"][changed_subject, relation] = True
        memory["index"][(changed_subject, relation)] = (changed_subject, relation)
        subject_vector = memory["entity_vectors"][changed_subject:changed_subject + 1]
        relation_vector = memory["relation_vectors"][relation:relation + 1]
        object_vector = memory["entity_vectors"][target:target + 1]
        memory["keys"][changed_subject, relation] = writer_key(
            subject_vector, relation_vector, params
        )[0]
        memory["values"][changed_subject, relation] = writer_value(object_vector, params)[0]
    return {
        "changed_edges": [(subject, relation), (donor, relation)],
        "changed_rows": changed_rows,
        "donor": donor,
        "old_object": old_object,
        "new_object": new_object,
    }
