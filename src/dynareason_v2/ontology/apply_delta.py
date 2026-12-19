"""Pure-functional OntologyDelta applier with fail-closed hash chain and cascade tombstones (0 class)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from dynareason_v2.ontology.schema import make_snapshot, validate_snapshot

SCHEMA_SECTIONS = ("entity_types", "relation_types", "attribute_defs", "actions", "aspects")


def find_dangling_active_relations(snapshot: Mapping[str, Any]) -> tuple[str, ...]:
    active_entities = {
        str(e["id"])
        for e in snapshot.get("entities", ())
        if not bool(e.get("is_deleted"))
    }
    dangling = [
        str(r["id"])
        for r in snapshot.get("relations", ())
        if not bool(r.get("is_deleted"))
        and (
            str(r.get("source_entity_id", "")) not in active_entities
            or str(r.get("target_entity_id", "")) not in active_entities
        )
    ]
    return tuple(sorted(dangling))


def cascade_entity_tombstones(snapshot: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[str, ...]]:
    deleted_entities = {
        str(e["id"]): int(e.get("revision", 1))
        for e in snapshot.get("entities", ())
        if bool(e.get("is_deleted"))
    }
    present_entities = {str(e["id"]) for e in snapshot.get("entities", ())}
    cascaded_rels: list[str] = []
    new_rels: list[dict[str, Any]] = []
    changed = False

    for rel in snapshot.get("relations", ()):
        rcopy = dict(rel)
        src = str(rcopy["source_entity_id"])
        dst = str(rcopy["target_entity_id"])
        src_dead = src in deleted_entities or src not in present_entities
        dst_dead = dst in deleted_entities or dst not in present_entities
        if not rcopy.get("is_deleted") and (src_dead or dst_dead):
            rcopy["is_deleted"] = True
            rcopy["revision"] = max(
                int(rcopy.get("revision", 1)),
                deleted_entities.get(src, 0),
                deleted_entities.get(dst, 0),
            )
            cascaded_rels.append(str(rcopy["id"]))
            changed = True
        new_rels.append(rcopy)

    new_rules: list[dict[str, Any]] = []
    for rc in snapshot.get("rule_clauses", ()):
        ccopy = dict(rc)
        eid = str(ccopy.get("entity_id", ""))
        if not ccopy.get("is_deleted") and eid and (eid in deleted_entities or eid not in present_entities):
            ccopy["is_deleted"] = True
            ccopy["revision"] = max(int(ccopy.get("revision", 1)), deleted_entities.get(eid, 0))
            changed = True
        new_rules.append(ccopy)

    if not changed:
        return dict(snapshot), ()

    cleaned = make_snapshot(
        env_key=str(snapshot["env_key"]),
        source=str(snapshot.get("source", "cascade")),
        entity_types=snapshot.get("entity_types", ()),
        relation_types=snapshot.get("relation_types", ()),
        attribute_defs=snapshot.get("attribute_defs", ()),
        actions=snapshot.get("actions", ()),
        entities=snapshot.get("entities", ()),
        relations=new_rels,
        aspects=snapshot.get("aspects", ()),
        rule_clauses=new_rules,
    )
    return cleaned, tuple(sorted(cascaded_rels))


def _apply_simple_section(
    base_recs: Sequence[Mapping[str, Any]],
    diff_entry: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    rec_map = {str(r["id"]): dict(r) for r in base_recs}
    if not diff_entry:
        return list(rec_map.values())
    for rid in diff_entry.get("removals", ()):
        rec_map.pop(str(rid), None)
    for rec in diff_entry.get("upserts", ()):
        rec_map[str(rec["id"])] = dict(rec)
    return list(rec_map.values())


def apply_ontology_delta(
    base_snap: Mapping[str, Any],
    delta: Mapping[str, Any],
    *,
    idempotent_replay: bool = False,
    allow_revision_rollback: bool = False,
) -> dict[str, Any]:
    from dynareason_v2.ontology.delta import validate_delta

    snap_errs = validate_snapshot(base_snap)
    if snap_errs:
        raise ValueError(f"Invalid base snapshot: {snap_errs[:3]}")
    delta_errs = validate_delta(delta)
    if delta_errs:
        raise ValueError(f"Invalid delta (fail-closed): {delta_errs[:3]}")
    if base_snap["env_key"] != delta["env_key"]:
        raise ValueError(f"env_key mismatch: {base_snap['env_key']} != {delta['env_key']}")

    cur_sha = str(base_snap["ontology_sha256"])
    base_sha = str(delta["base_sha256"])
    target_sha = str(delta.get("target_sha256", ""))

    if target_sha and cur_sha == target_sha and cur_sha != base_sha:
        if idempotent_replay:
            return dict(base_snap)
        raise ValueError(f"Duplicate delta replay rejected (already at target_sha256={target_sha[:12]})")

    if cur_sha != base_sha:
        raise ValueError(f"base_sha256 mismatch (fail-closed): active={cur_sha[:12]} != expected={base_sha[:12]}")

    base_rev = int(base_snap.get("max_revision", 0))
    delta_rev = int(delta.get("max_revision", 0))
    if not allow_revision_rollback and delta_rev < base_rev:
        raise ValueError(f"Out-of-order revision regression: delta={delta_rev} < active={base_rev}")

    schema_changes = delta.get("schema_changes", {})
    next_sections = {
        sec: _apply_simple_section(base_snap.get(sec, ()), schema_changes.get(sec))
        for sec in SCHEMA_SECTIONS
    }

    ent_map = {str(e["id"]): dict(e) for e in base_snap.get("entities", ())}
    for eid in delta.get("entity_removals", ()):
        ent_map.pop(str(eid), None)
    for rec in delta.get("entity_upserts", ()):
        ent_map[str(rec["id"])] = dict(rec)
    for rec in delta.get("entity_tombstones", ()):
        rcopy = dict(rec)
        rcopy["is_deleted"] = True
        ent_map[str(rcopy["id"])] = rcopy

    rel_map = {str(r["id"]): dict(r) for r in base_snap.get("relations", ())}
    for rid in delta.get("relation_removals", ()):
        rel_map.pop(str(rid), None)
    for rec in delta.get("relation_upserts", ()):
        rel_map[str(rec["id"])] = dict(rec)
    for rec in delta.get("relation_tombstones", ()):
        rcopy = dict(rec)
        rcopy["is_deleted"] = True
        rel_map[str(rcopy["id"])] = rcopy

    rule_map = {str(c["id"]): dict(c) for c in base_snap.get("rule_clauses", ())}
    for cid in delta.get("rule_removals", ()):
        rule_map.pop(str(cid), None)
    for rec in delta.get("rule_revisions", ()):
        rule_map[str(rec["id"])] = dict(rec)

    candidate = make_snapshot(
        env_key=str(base_snap["env_key"]),
        source=str(base_snap.get("source", "delta")),
        entity_types=next_sections["entity_types"],
        relation_types=next_sections["relation_types"],
        attribute_defs=next_sections["attribute_defs"],
        actions=next_sections["actions"],
        entities=list(ent_map.values()),
        relations=list(rel_map.values()),
        aspects=next_sections["aspects"],
        rule_clauses=list(rule_map.values()),
    )
    cleaned, _ = cascade_entity_tombstones(candidate)

    if target_sha and cleaned["ontology_sha256"] != target_sha:
        raise ValueError(
            f"Applied snapshot sha256 mismatch (fail-closed): "
            f"actual={cleaned['ontology_sha256'][:12]} != target={target_sha[:12]}"
        )
    return cleaned
