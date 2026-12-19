"""Sparse tensor compilation and audited runtime updates for versioned facts.

This adapter uses M1's stateless writer functions and M1-compatible UTF-8
symbol hashing, but none of its world, permutation, donor, gold-support,
training, or reader APIs.  Compiled reads are exact fact lookups, making
stale-cache and stability checks deterministic.
"""

import hashlib

import torch

try:
    from .model import writer_key, writer_value
    from .versioned_facts import (
        active_facts, apply_operation, new_fact_state, rebuild_state,
        state_at_snapshot,
    )
    from .versioned_schema import ACTIVE, canonical_hash, validate_fact
except ImportError:  # Direct execution from the demo directory.
    from model import writer_key, writer_value
    from versioned_facts import (
        active_facts, apply_operation, new_fact_state, rebuild_state,
        state_at_snapshot,
    )
    from versioned_schema import ACTIVE, canonical_hash, validate_fact


def parameter_sha256(params):
    """Match common.parameter_sha256 without importing its script-only dependencies."""
    digest = hashlib.sha256()
    for name in sorted(params):
        value = params[name].detach().cpu().contiguous()
        digest.update(name.encode("ascii"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(bytes(value.view(torch.uint8).reshape(-1).tolist()))
    return digest.hexdigest()


def _assert_audited(params, expected_hash, optimizer_steps):
    if type(optimizer_steps) is not int or optimizer_steps != 0:
        raise AssertionError("runtime fact updates require optimizer_steps == 0")
    actual_hash = parameter_sha256(params)
    if actual_hash != expected_hash:
        raise AssertionError("runtime fact update changed model parameters")
    return actual_hash


def _utf8_hash_vector(name, dim, device="cpu"):
    """M1-compatible symbol hashing with UTF-8 rather than ASCII-only names."""
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=16).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    vector = torch.randn(dim, generator=generator, dtype=torch.float32)
    vector = vector / vector.norm().clamp_min(1e-12)
    return vector.to(device)


def _symbol_matrix(names, dim, cache, device):
    """Keep the public cache keyed by original Unicode names."""
    vectors = []
    for name in names:
        key = (name, dim, str(device))
        if key not in cache:
            cache[key] = _utf8_hash_vector(name, dim, device)
        vectors.append(cache[key])
    return torch.stack(vectors, dim=0)


def compile_fact_memory(facts, params, cache=None):
    """Compile arbitrary sparse/multi-edge named facts into padded tensors."""
    facts = tuple(sorted((validate_fact(fact) for fact in facts),
                         key=lambda fact: fact["fact_id"]))
    if len({fact["fact_id"] for fact in facts}) != len(facts):
        raise ValueError("duplicate fact_id")
    cache = {} if cache is None else dict(cache)
    dim = int(params["writer_value.w2"].shape[0])
    device = params["writer_value.w2"].device
    entities = tuple(sorted({fact[field] for fact in facts
                             for field in ("subject", "object")}))
    relations = tuple(sorted({fact["relation"] for fact in facts}))
    if entities:
        entity_vectors = _symbol_matrix(entities, dim, cache, device)
    else:
        entity_vectors = torch.empty((0, dim), device=device)
    if relations:
        relation_vectors = _symbol_matrix(relations, dim, cache, device)
    else:
        relation_vectors = torch.empty((0, dim), device=device)
    entity_ids = {name: index for index, name in enumerate(entities)}
    relation_ids = {name: index for index, name in enumerate(relations)}
    degrees = {name: 0 for name in entities}
    for fact in facts:
        degrees[fact["subject"]] += 1
    slots = max([1] + list(degrees.values()))
    n = len(entities)
    keys = torch.zeros((n, slots, dim), device=device)
    values = torch.zeros((n, slots, dim), device=device)
    object_ids = torch.full((n, slots), -1, dtype=torch.long, device=device)
    mask = torch.zeros((n, slots), dtype=torch.bool, device=device)
    index, edge_index, facts_by_id = {}, {}, {}
    slot_fact_ids = [[None for _ in range(slots)] for _ in range(n)]
    slot_relations = [[None for _ in range(slots)] for _ in range(n)]
    used = {name: 0 for name in entities}
    s_list, r_list, o_list, slot_list = [], [], [], []
    for fact in facts:
        subject, relation, object_name = fact["subject"], fact["relation"], fact["object"]
        s, r, o = entity_ids[subject], relation_ids[relation], entity_ids[object_name]
        slot = used[subject]
        used[subject] += 1
        s_list.append(s)
        r_list.append(r)
        o_list.append(o)
        slot_list.append(slot)
        index[fact["fact_id"]] = (s, slot)
        edge = (subject, relation)
        edge_index[edge] = edge_index.get(edge, ()) + (fact["fact_id"],)
        facts_by_id[fact["fact_id"]] = dict(fact)
        slot_fact_ids[s][slot] = fact["fact_id"]
        slot_relations[s][slot] = relation
    if s_list:
        with torch.no_grad():
            s_idx = torch.tensor(s_list, dtype=torch.long, device=device)
            r_idx = torch.tensor(r_list, dtype=torch.long, device=device)
            o_idx = torch.tensor(o_list, dtype=torch.long, device=device)
            slot_idx = torch.tensor(slot_list, dtype=torch.long, device=device)
            keys[s_idx, slot_idx] = writer_key(entity_vectors[s_idx], relation_vectors[r_idx], params)
            values[s_idx, slot_idx] = writer_value(entity_vectors[o_idx], params)
            object_ids[s_idx, slot_idx] = o_idx
            mask[s_idx, slot_idx] = True
    return {
        "keys": keys, "values": values, "object_ids": object_ids, "mask": mask,
        "index": index, "edge_index": edge_index, "facts_by_id": facts_by_id,
        "entities": entities, "relations": relations,
        "entity_ids": entity_ids, "relation_ids": relation_ids,
        "entity_vectors": entity_vectors, "relation_vectors": relation_vectors,
        "slot_fact_ids": tuple(tuple(row) for row in slot_fact_ids),
        "slot_relations": tuple(tuple(row) for row in slot_relations),
        "stored_triples": len(facts), "world_size": n,
        "facts_hash": canonical_hash(facts), "symbol_cache": cache,
    }


def _memory_query(memory, subject, relation):
    fact_ids = memory["edge_index"].get((subject, relation), ())
    facts = tuple(dict(memory["facts_by_id"][fact_id]) for fact_id in fact_ids)
    objects = tuple(fact["object"] for fact in facts)
    return {
        "subject": subject, "relation": relation, "fact_ids": fact_ids,
        "objects": objects, "facts": facts, "found": bool(facts),
    }


def read_query(runtime, subject, relation):
    """Read only compiled memory; no world objects or gold supports are needed."""
    if not isinstance(subject, str) or not subject or not isinstance(relation, str) or not relation:
        raise ValueError("subject and relation must be non-empty strings")
    return _memory_query(runtime["memory"], subject, relation)


def cached_query(runtime, subject, relation):
    """Return ``{state, response, cache_hit}`` with per-edge cache generations."""
    key = (subject, relation)
    generation = runtime["query_generations"].get(key, 0)
    entry = runtime["query_cache"].get(key)
    if entry is not None and entry["generation"] == generation:
        return {"state": runtime, "response": entry["response"], "cache_hit": True}
    response = read_query(runtime, subject, relation)
    cache = dict(runtime["query_cache"])
    cache[key] = {"generation": generation, "response": response}
    return {"state": dict(runtime, query_cache=cache),
            "response": response, "cache_hit": False}


def invalidate_query_cache(runtime, edges=None):
    """Explicitly invalidate selected edges, or all entries when edges is None."""
    if edges is None:
        return dict(runtime, query_cache={})
    cache = dict(runtime["query_cache"])
    for edge in edges:
        cache.pop(tuple(edge), None)
    return dict(runtime, query_cache=cache)


def _changed_edges(before, after):
    edges = set()
    for fact_id in set(before["records"]) | set(after["records"]):
        old = before["records"].get(fact_id)
        new = after["records"].get(fact_id)
        if old == new:
            continue
        for record in (old, new):
            if record is not None and record["status"] == ACTIVE:
                fact = record["fact"]
                edges.add((fact["subject"], fact["relation"]))
    return edges


def compare_query_responses(before, after, affected_edges, queries=None):
    """Separate semantic changes from observations served by a stale cache.

    ``before`` and ``after`` are runtimes.  Fresh responses are read directly
    from both compiled memories, while ``observed_after`` is obtained through
    ``cached_query`` on the post-update runtime.  Cache population is deliberately
    not written back to that runtime, preserving update receipt immutability.
    """
    affected_edges = {tuple(edge) for edge in affected_edges}
    if queries is None:
        keys = set(before["memory"]["edge_index"]) | set(after["memory"]["edge_index"])
        keys |= set(before["query_cache"]) | set(after["query_cache"])
        keys |= set(before["query_generations"]) | set(after["query_generations"])
    else:
        keys = {_query_key(query) for query in queries}
    rows = []
    for key in sorted(keys):
        fresh_before = read_query(before, *key)
        fresh_after = read_query(after, *key)
        observation = cached_query(after, *key)
        observed_after = observation["response"]
        affected = key in affected_edges
        changed = fresh_before != fresh_after
        stale = observed_after != fresh_after
        stable = not changed and not stale
        rows.append({
            "subject": key[0], "relation": key[1], "affected": affected,
            "changed": changed, "semantic_changed": changed,
            "stale": stale, "stable": stable, "cache_hit": observation["cache_hit"],
            "before": fresh_before, "after": fresh_after,
            "fresh_before": fresh_before, "fresh_after": fresh_after,
            "observed_after": observed_after,
        })
    return {
        "queries": tuple(rows),
        "affected_queries": tuple(row for row in rows if row["affected"]),
        "unaffected_queries": tuple(row for row in rows if not row["affected"]),
        "stale_queries": tuple(row for row in rows if row["stale"]),
        "unstable_queries": tuple(row for row in rows if not row["affected"] and not row["stable"]),
        "affected_no_stale": all(not row["stale"] for row in rows if row["affected"]),
        "no_stale": all(not row["stale"] for row in rows),
        "unaffected_stable": all(row["affected"] or row["stable"] for row in rows),
    }


def make_runtime(params, fact_state=None, optimizer_steps=0):
    """Create an independently usable runtime from an optional fact state."""
    fact_state = new_fact_state() if fact_state is None else fact_state
    expected_hash = _assert_audited(params, parameter_sha256(params), optimizer_steps)
    cache = {}
    memory = compile_fact_memory(active_facts(fact_state), params, cache)
    return {
        "params": params, "fact_state": fact_state, "memory": memory,
        "symbol_cache": memory["symbol_cache"], "query_cache": {}, "query_generations": {},
        "parameter_hash": expected_hash, "optimizer_steps": 0, "audit": (),
    }


def _query_key(query):
    if isinstance(query, dict):
        return query["subject"], query["relation"]
    return tuple(query)


def apply_runtime_update(runtime, operation, queries=(), optimizer_steps=0):
    """Apply a fact operation and assert frozen weights before and after it.

    The returned ``state``/``runtime`` is new only for an applied event.  The
    receipt includes the core version trace, invalidated edges, query report,
    parameter hash, and optimizer assertions for every invocation.
    """
    params = runtime["params"]
    before_hash = _assert_audited(params, runtime["parameter_hash"], optimizer_steps)
    keys = tuple(_query_key(query) for query in queries)
    result = apply_operation(runtime["fact_state"], operation)
    if not result["ok"] or not result["applied"]:
        _assert_audited(params, before_hash, optimizer_steps)
        edges = set()
        new_runtime = runtime
    else:
        fact_state = result["state"]
        edges = _changed_edges(runtime["fact_state"], fact_state)
        memory = compile_fact_memory(active_facts(fact_state), params, runtime["symbol_cache"])
        cache = dict(runtime["query_cache"])
        generations = dict(runtime["query_generations"])
        for edge in edges:
            cache.pop(edge, None)
            generations[edge] = fact_state["revision"]
        audit = runtime["audit"] + ({
            "revision": fact_state["revision"],
            "operation_id": result["trace"]["operation_id"],
            "operation": result["trace"]["operation"],
            "fact_id": result["trace"].get("fact_id"),
            "from_version": result["trace"].get("from_version"),
            "to_version": result["trace"].get("to_version"),
            "parameter_hash": before_hash, "optimizer_steps": 0,
        },)
        new_runtime = dict(
            runtime, fact_state=fact_state, memory=memory, query_cache=cache,
            query_generations=generations, symbol_cache=memory["symbol_cache"], audit=audit,
        )
        _assert_audited(params, before_hash, optimizer_steps)
    report = compare_query_responses(runtime, new_runtime, edges, keys)
    receipt = dict(result)
    receipt.update({
        "state": new_runtime, "runtime": new_runtime,
        "fact_state": new_runtime["fact_state"],
        "fact_result": result, "query_report": report,
        "cache_invalidated": tuple(sorted(edges)),
        "parameter_hash": before_hash, "parameter_hash_unchanged": True,
        "optimizer_steps": 0,
        "assertions": {"parameter_hash_unchanged": True, "optimizer_steps_zero": True},
    })
    return receipt


def rebuild_runtime(runtime, snapshot_id=None, revision=None, optimizer_steps=0):
    """Rebuild tensors from a snapshot or event prefix; clear derived caches."""
    before_hash = _assert_audited(runtime["params"], runtime["parameter_hash"], optimizer_steps)
    if snapshot_id is not None and revision is not None:
        raise ValueError("choose snapshot_id or revision, not both")
    if snapshot_id is not None:
        fact_state = state_at_snapshot(runtime["fact_state"], snapshot_id)
    else:
        fact_state = rebuild_state(runtime["fact_state"]["events"], revision)
    cache = {}
    memory = compile_fact_memory(active_facts(fact_state), runtime["params"], cache)
    _assert_audited(runtime["params"], before_hash, optimizer_steps)
    return {
        "params": runtime["params"], "fact_state": fact_state, "memory": memory,
        "symbol_cache": memory["symbol_cache"], "query_cache": {}, "query_generations": {},
        "parameter_hash": before_hash, "optimizer_steps": 0, "audit": (),
    }


__all__ = [
    "compile_fact_memory", "read_query", "cached_query", "invalidate_query_cache",
    "compare_query_responses", "make_runtime", "apply_runtime_update", "rebuild_runtime",
]
