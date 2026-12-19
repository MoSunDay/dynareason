"""FM-1 hypersphere unit-vector projection and pairwise cosine collision audit (0 class)."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence


def project_symbol_unit_sphere(label: str, *, dim: int = 64, salt: int = 0) -> tuple[float, ...]:
    """Deterministically project a symbol label onto S^{dim-1} via BLAKE2b + Box-Muller."""
    if dim < 2:
        raise ValueError(f"dim must be >= 2, got {dim}")
    coords: list[float] = []
    block_idx = 0
    while len(coords) < dim:
        seed = f"dr-v2-sym|s={salt}|b={block_idx}|{label}".encode("utf-8")
        digest = hashlib.blake2b(seed, digest_size=64).digest()
        for off in range(0, 64, 8):
            if len(coords) >= dim:
                break
            u1_int = int.from_bytes(digest[off : off + 4], "little")
            u2_int = int.from_bytes(digest[off + 4 : off + 8], "little")
            u1 = max((u1_int + 0.5) / 4294967296.0, 1e-12)
            u2 = (u2_int + 0.5) / 4294967296.0
            r = math.sqrt(-2.0 * math.log(u1))
            theta = 2.0 * math.pi * u2
            coords.append(r * math.cos(theta))
            if len(coords) < dim:
                coords.append(r * math.sin(theta))
        block_idx += 1

    norm = math.sqrt(sum(x * x for x in coords))
    if norm <= 1e-12:
        coords[0] = 1.0
        norm = 1.0
    return tuple(x / norm for x in coords)


def cosine_similarity(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def find_collisions(
    vectors: Mapping[str, Sequence[float]],
    *,
    max_cosine: float = 0.75,
) -> tuple[list[dict[str, Any]], float]:
    labels = sorted(vectors.keys())
    collisions: list[dict[str, Any]] = []
    worst = -1.0
    for i in range(len(labels)):
        li = labels[i]
        vi = vectors[li]
        for j in range(i + 1, len(labels)):
            lj = labels[j]
            cos = cosine_similarity(vi, vectors[lj])
            if cos > worst:
                worst = cos
            if cos >= max_cosine:
                collisions.append({"a": li, "b": lj, "cosine": round(cos, 6)})
    return collisions, (0.0 if len(labels) < 2 else worst)


def audit_and_resolve_collisions(
    labels: Sequence[str],
    *,
    dim: int = 64,
    max_cosine: float = 0.75,
    max_salt_attempts: int = 32,
) -> dict[str, Any]:
    """Audit pairwise cosine similarity (< max_cosine) and deterministically salt-remap collisions."""
    unique_labels = sorted(set(str(x) for x in labels if str(x)))
    salts: dict[str, int] = {lab: 0 for lab in unique_labels}
    vectors: dict[str, tuple[float, ...]] = {
        lab: project_symbol_unit_sphere(lab, dim=dim, salt=0)
        for lab in unique_labels
    }
    initial_collisions, initial_max = find_collisions(vectors, max_cosine=max_cosine)

    remapped_salts: dict[str, int] = {}
    if initial_collisions and max_salt_attempts > 0:
        # Greedily resolve collisions in deterministic sorted order
        accepted_labels: list[str] = []
        for lab in unique_labels:
            vec = vectors[lab]
            if all(cosine_similarity(vec, vectors[prev]) < max_cosine for prev in accepted_labels):
                accepted_labels.append(lab)
                continue
            resolved = False
            for attempt in range(1, max_salt_attempts + 1):
                cand = project_symbol_unit_sphere(lab, dim=dim, salt=attempt)
                if all(cosine_similarity(cand, vectors[prev]) < max_cosine for prev in accepted_labels):
                    vectors[lab] = cand
                    salts[lab] = attempt
                    remapped_salts[lab] = attempt
                    resolved = True
                    break
            accepted_labels.append(lab)
            if not resolved:
                # Leave last vector so final_collisions flags fail-closed
                pass

    final_collisions, final_max = find_collisions(vectors, max_cosine=max_cosine)
    return {
        "ok": len(final_collisions) == 0,
        "dim": dim,
        "threshold": max_cosine,
        "label_count": len(unique_labels),
        "initial_collision_count": len(initial_collisions),
        "initial_collisions": initial_collisions[:20],
        "initial_max_cosine": round(initial_max, 6),
        "remapped_salts": remapped_salts,
        "final_collision_count": len(final_collisions),
        "final_collisions": final_collisions[:20],
        "max_cosine_after": round(final_max, 6),
        "salts": salts,
        "vectors": vectors,
    }


def audit_shard_bundle_keys(
    shards: Sequence[Mapping[str, Any]],
    *,
    dim: int = 64,
    max_cosine: float = 0.75,
    max_salt_attempts: int = 32,
) -> dict[str, Any]:
    """Audit both shard router keys and fact-triple symbol labels for FM-1 collisions."""
    shard_labels = [str(s["shard_id"]) for s in shards]
    symbol_labels: set[str] = set()
    for s in shards:
        for eid in s.get("entity_ids", ()):
            symbol_labels.add(f"ent:{eid}")
        for triple in s.get("fact_triples", ()):
            symbol_labels.add(f"pred:{triple.get('pred', '')}")

    router_report = audit_and_resolve_collisions(
        shard_labels, dim=dim, max_cosine=max_cosine, max_salt_attempts=max_salt_attempts
    )
    symbol_report = audit_and_resolve_collisions(
        sorted(symbol_labels), dim=dim, max_cosine=max_cosine, max_salt_attempts=max_salt_attempts
    )
    return {
        "ok": bool(router_report["ok"] and symbol_report["ok"]),
        "router_keys": {k: v for k, v in router_report.items() if k != "vectors"},
        "symbol_keys": {k: v for k, v in symbol_report.items() if k != "vectors"},
        "router_vectors": router_report["vectors"],
    }
