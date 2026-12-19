"""Synthetic permutation worlds and two-hop queries (authoritative facts only)."""

import random

from symbols import symbol_name

R = 8
C = 16


def _finish_world(split, seed, entities, relations, triples):
    n = len(entities)
    assert len(set(entities)) == n
    assert len(set(relations)) == len(relations) == R
    triples = sorted((int(s), int(r), int(o)) for s, r, o in triples)
    assert len(triples) == n * R
    objects = {}
    inverse = {}
    edge_rows = {}
    for row, (s, r, o) in enumerate(triples):
        assert (s, r) not in objects
        assert (r, o) not in inverse
        objects[(s, r)] = o
        inverse[(r, o)] = s
        edge_rows[(s, r)] = row
    for r in range(R):
        assert sum(1 for s in range(n) if (s, r) in objects) == n
    return {
        "split": split,
        "seed": int(seed),
        "entities": list(entities),
        "relations": list(relations),
        "triples": triples,
        "objects": objects,
        "inverse": inverse,
        "edge_rows": edge_rows,
    }


def make_world(split, seed, n=64, entity_pool=256, relation_pool=64):
    """Build a graph with names scoped by split and world seed."""
    assert split in ("train", "val", "test", "scale")
    assert n >= C
    entity_pool = max(entity_pool, n)
    relation_pool = max(relation_pool, R)
    name_rng = random.Random((int(seed) * 1000003 + 17) ^ 0x51A7)
    graph_rng = random.Random((int(seed) * 1000003 + 17) ^ 0xC09A)
    entity_names = [
        symbol_name(split, "entity", i, seed) for i in range(entity_pool)
    ]
    relation_names = [
        symbol_name(split, "relation", i, seed) for i in range(relation_pool)
    ]
    entities = name_rng.sample(entity_names, n)
    relations = name_rng.sample(relation_names, R)
    permutations = []
    for _ in range(R):
        perm = list(range(n))
        graph_rng.shuffle(perm)
        permutations.append(perm)
    triples = [(s, r, permutations[r][s]) for s in range(n) for r in range(R)]
    return _finish_world(split, seed, entities, relations, triples)


def clone_world(world):
    """Deep-copy only mutable authoritative structures."""
    result = dict(world)
    result["entities"] = list(world["entities"])
    result["relations"] = list(world["relations"])
    result["triples"] = list(world["triples"])
    result["objects"] = dict(world["objects"])
    result["inverse"] = dict(world["inverse"])
    result["edge_rows"] = dict(world["edge_rows"])
    return result


def train_world_seed(seed, step):
    """Return the unique world seed used by one dynamic training step."""
    assert int(step) >= 1
    return 100000 + int(seed) * 1000 + int(step)


def fixed_worlds(split, count, seed=9000, n=64):
    assert split in ("val", "test")
    return [make_world(split, seed + i, n=n) for i in range(count)]


def assert_split_isolation(worlds_by_split):
    """Require entity/relation names to be disjoint across every world pair."""
    seen = {"entity": {}, "relation": {}}
    for split, worlds in worlds_by_split.items():
        for world_index, world in enumerate(worlds):
            assert world["split"] == split
            identity = (split, world_index, world["seed"])
            for kind in ("entity", "relation"):
                key = "entities" if kind == "entity" else "relations"
                for name in world[key]:
                    assert name not in seen[kind], (
                        "%s name %r shared by %r and %r" % (
                            kind, name, seen[kind].get(name), identity
                        )
                    )
                    seen[kind][name] = identity
    return True


def make_query(world, rng):
    """Create a query; middle is supervision, never an extra memory fact."""
    n = len(world["entities"])
    start = rng.randrange(n)
    r1 = rng.randrange(R)
    r2 = rng.randrange(R)
    middle = world["objects"][(start, r1)]
    answer = world["objects"][(middle, r2)]
    distractors = [i for i in range(n) if i != answer]
    candidates = [answer] + rng.sample(distractors, C - 1)
    rng.shuffle(candidates)
    return {
        "start": start,
        "r1": r1,
        "r2": r2,
        "middle": middle,
        "answer": answer,
        "candidates": candidates,
        "correct_slot": candidates.index(answer),
        "support": ((start, r1), (middle, r2)),
    }


def make_queries(world, count, seed):
    rng = random.Random(int(seed))
    return [make_query(world, rng) for _ in range(count)]


def make_counterfactual_query(world, base_query, old_answer, new_answer, rng):
    """Keep both targets visible and randomly place all unique candidates."""
    assert old_answer != new_answer
    rest = [i for i in range(len(world["entities"])) if i not in (old_answer, new_answer)]
    candidates = [old_answer, new_answer] + rng.sample(rest, C - 2)
    rng.shuffle(candidates)
    query = dict(base_query)
    query["candidates"] = candidates
    query["correct_slot"] = candidates.index(old_answer)
    query["old_answer"] = old_answer
    query["cf_answer"] = new_answer
    query["cf_slot"] = candidates.index(new_answer)
    return query


def make_scaling_world(base, n):
    """Preserve the whole core; add a disjoint permuted background component."""
    core = len(base["entities"])
    assert n >= core
    extra_count = n - core
    background_split = base["split"] + "_background"
    extra = [
        symbol_name(background_split, "entity", i, base["seed"])
        for i in range(extra_count)
    ]
    entities = list(base["entities"]) + extra
    triples = list(base["triples"])
    graph_rng = random.Random(base["seed"] ^ 0x5CA1E)
    for r in range(R):
        perm = list(range(core, n))
        graph_rng.shuffle(perm)
        for offset, subject in enumerate(range(core, n)):
            triples.append((subject, r, perm[offset]))
    return _finish_world(base["split"], base["seed"], entities, base["relations"], triples)
