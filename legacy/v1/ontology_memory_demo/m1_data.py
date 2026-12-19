"""Deterministic relation-balanced two-hop query generation for M1."""

import random

from worlds import C, R


def balanced_relation_pairs(count, seed, relations=R):
    """Cover both relation marginals evenly and cycle through all pairs."""
    if count < 0 or relations < 1:
        raise ValueError("count must be nonnegative and relations positive")
    rng = random.Random(int(seed))
    first = list(range(relations))
    second = list(range(relations))
    rng.shuffle(first)
    rng.shuffle(second)
    return [
        (first[index % relations], second[(index + index // relations) % relations])
        for index in range(count)
    ]


def make_balanced_queries(world, count, seed):
    """Use the ordinary query contract with a balanced (r1, r2) schedule."""
    rng = random.Random(int(seed) ^ 0x4D31)
    pairs = balanced_relation_pairs(count, seed, len(world["relations"]))
    n = len(world["entities"])
    queries = []
    for r1, r2 in pairs:
        start = rng.randrange(n)
        middle = world["objects"][(start, r1)]
        answer = world["objects"][(middle, r2)]
        distractors = [index for index in range(n) if index != answer]
        candidates = [answer] + rng.sample(distractors, C - 1)
        rng.shuffle(candidates)
        queries.append({
            "start": start,
            "r1": r1,
            "r2": r2,
            "middle": middle,
            "answer": answer,
            "candidates": candidates,
            "correct_slot": candidates.index(answer),
            "support": ((start, r1), (middle, r2)),
        })
    return queries
