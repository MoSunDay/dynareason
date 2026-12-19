"""Pure-functional Ontology incremental diffing and audit_events cursor consumer (0 class)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from dynareason_v2.ontology.apply_delta import SCHEMA_SECTIONS, cascade_entity_tombstones
from dynareason_v2.ontology.schema import (
    canonical_json_bytes,
    make_entity,
    make_relation,
    make_rule_clause,
    make_snapshot,
    sha256_canonical,
    validate_snapshot,
)

DELTA_SCHEMA_VERSION = "ontology-delta-v1"


def _delta_hash_body(delta: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": delta["schema_version"],
        "mode": delta["mode"],
        "env_key": delta["env_key"],
        "base_sha256": delta["base_sha256"],
        "target_sha256": delta["target_sha256"],
        "base_max_revision": delta["base_max_revision"],
        "max_revision": delta["max_revision"],
        "schema_changes": delta["schema_changes"],
        "entity_upserts": delta["entity_upserts"],
        "entity_tombstones": delta["entity_tombstones"],
        "entity_removals": delta["entity_removals"],
        "relation_upserts": delta["relation_upserts"],
        "relation_tombstones": delta["relation_tombstones"],
        "relation_removals": delta["relation_removals"],
        "cascaded_relation_ids": delta["cascaded_relation_ids"],
        "rule_revisions": delta["rule_revisions"],
        "rule_removals": delta["rule_removals"],
        "changed_attr_map": delta["changed_attr_map"],
        "changed_text_map": delta["changed_text_map"],
    }


def compute_delta_sha256(delta: Mapping[str, Any]) -> str:
    return sha256_canonical(_delta_hash_body(delta))


def validate_delta(delta: Mapping[str, Any]) -> tuple[str, ...]:
    errors: list[str] = []
    if delta.get("schema_version") != DELTA_SCHEMA_VERSION:
        errors.append(f"invalid schema_version: {delta.get('schema_version')}")
    if not delta.get("env_key"):
        errors.append("missing env_key")
    if not delta.get("base_sha256"):
        errors.append("missing base_sha256")
    if int(delta.get("max_revision", -1)) < 0:
        errors.append("negative max_revision")

    e_up = {str(r["id"]) for r in delta.get("entity_upserts", ())}
    e_tb = {str(r["id"]) for r in delta.get("entity_tombstones", ())}
    e_rm = set(delta.get("entity_removals", ()))
    if (e_up & e_tb) or (e_up & e_rm) or (e_tb & e_rm):
        errors.append("overlapping entity ids across upserts/tombstones/removals")

    r_up = {str(r["id"]) for r in delta.get("relation_upserts", ())}
    r_tb = {str(r["id"]) for r in delta.get("relation_tombstones", ())}
    r_rm = set(delta.get("relation_removals", ()))
    if (r_up & r_tb) or (r_up & r_rm) or (r_tb & r_rm):
        errors.append("overlapping relation ids across upserts/tombstones/removals")

    if not errors:
        expected = compute_delta_sha256(delta)
        if delta.get("delta_sha256") != expected:
            errors.append(f"delta_sha256 mismatch: {delta.get('delta_sha256')} != {expected}")
    return tuple(errors)


def _index_by_id(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(r["id"]): dict(r) for r in records}


def _diff_simple_section(
    base_recs: Sequence[Mapping[str, Any]],
    target_recs: Sequence[Mapping[str, Any]],
) -> dict[str, list[Any]]:
    b_map = _index_by_id(base_recs)
    t_map = _index_by_id(target_recs)
    upserts = [
        t_map[rid]
        for rid in sorted(t_map)
        if rid not in b_map or canonical_json_bytes(b_map[rid]) != canonical_json_bytes(t_map[rid])
    ]
    removals = sorted(rid for rid in b_map if rid not in t_map)
    return {"upserts": upserts, "removals": removals}


def _changed_subkeys(old_map: Mapping[str, Any], new_map: Mapping[str, Any]) -> list[str]:
    all_keys = sorted(set(old_map.keys()) | set(new_map.keys()))
    return [
        k
        for k in all_keys
        if k not in old_map or k not in new_map or canonical_json_bytes(old_map[k]) != canonical_json_bytes(new_map[k])
    ]


def _finalize_delta(payload: dict[str, Any]) -> dict[str, Any]:
    payload["delta_sha256"] = compute_delta_sha256(payload)
    return payload


def diff_snapshots(
    base_snap: Mapping[str, Any],
    target_snap: Mapping[str, Any],
    *,
    enforce_cascade: bool = True,
) -> dict[str, Any]:
    b_errs = validate_snapshot(base_snap)
    if b_errs:
        raise ValueError(f"Invalid base snapshot: {b_errs[:3]}")
    t_errs = validate_snapshot(target_snap)
    if t_errs:
        raise ValueError(f"Invalid target snapshot: {t_errs[:3]}")
    if base_snap["env_key"] != target_snap["env_key"]:
        raise ValueError(f"env_key mismatch: {base_snap['env_key']} != {target_snap['env_key']}")

    eff_target, cascaded_rel_ids = cascade_entity_tombstones(target_snap) if enforce_cascade else (dict(target_snap), ())
    schema_changes = {
        sec: _diff_simple_section(base_snap.get(sec, ()), eff_target.get(sec, ()))
        for sec in SCHEMA_SECTIONS
    }

    b_ent = _index_by_id(base_snap.get("entities", ()))
    t_ent = _index_by_id(eff_target.get("entities", ()))
    entity_upserts: list[dict[str, Any]] = []
    entity_tombstones: list[dict[str, Any]] = []
    changed_attr_map: dict[str, list[str]] = {}
    changed_text_map: dict[str, list[str]] = {}

    for eid in sorted(t_ent):
        rec = t_ent[eid]
        old = b_ent.get(eid)
        if old is None or canonical_json_bytes(old) != canonical_json_bytes(rec):
            if rec.get("is_deleted"):
                entity_tombstones.append(rec)
            else:
                entity_upserts.append(rec)
            ca = _changed_subkeys((old or {}).get("attributes", {}), rec.get("attributes", {}))
            ct = _changed_subkeys((old or {}).get("text_revisions", {}), rec.get("text_revisions", {}))
            if ca:
                changed_attr_map[eid] = ca
            if ct:
                changed_text_map[eid] = ct
    entity_removals = sorted(eid for eid in b_ent if eid not in t_ent)

    b_rel = _index_by_id(base_snap.get("relations", ()))
    t_rel = _index_by_id(eff_target.get("relations", ()))
    deleted_eids = {str(r["id"]) for r in entity_tombstones} | set(entity_removals)
    relation_upserts: list[dict[str, Any]] = []
    relation_tombstones: list[dict[str, Any]] = []
    cascaded_set = set(cascaded_rel_ids)

    for rid in sorted(t_rel):
        rec = t_rel[rid]
        old = b_rel.get(rid)
        if old is None or canonical_json_bytes(old) != canonical_json_bytes(rec):
            if rec.get("is_deleted"):
                relation_tombstones.append(rec)
                if str(rec["source_entity_id"]) in deleted_eids or str(rec["target_entity_id"]) in deleted_eids:
                    cascaded_set.add(rid)
            else:
                relation_upserts.append(rec)
    relation_removals = sorted(rid for rid in b_rel if rid not in t_rel)
    rule_diff = _diff_simple_section(base_snap.get("rule_clauses", ()), eff_target.get("rule_clauses", ()))

    return _finalize_delta({
        "schema_version": DELTA_SCHEMA_VERSION,
        "mode": "snapshot_diff",
        "env_key": str(base_snap["env_key"]),
        "base_sha256": str(base_snap["ontology_sha256"]),
        "target_sha256": str(eff_target["ontology_sha256"]),
        "base_max_revision": int(base_snap.get("max_revision", 0)),
        "max_revision": int(eff_target.get("max_revision", 0)),
        "schema_changes": schema_changes,
        "entity_upserts": entity_upserts,
        "entity_tombstones": entity_tombstones,
        "entity_removals": entity_removals,
        "relation_upserts": relation_upserts,
        "relation_tombstones": relation_tombstones,
        "relation_removals": relation_removals,
        "cascaded_relation_ids": sorted(cascaded_set),
        "rule_revisions": rule_diff["upserts"],
        "rule_removals": rule_diff["removals"],
        "changed_attr_map": changed_attr_map,
        "changed_text_map": changed_text_map,
    })


def make_audit_cursor(
    *,
    last_revision: int = 0,
    seen_event_ids: Sequence[str] = (),
    base_sha256: str = "",
) -> dict[str, Any]:
    return {
        "last_revision": int(last_revision),
        "seen_event_ids": sorted(set(str(x) for x in seen_event_ids)),
        "base_sha256": str(base_sha256),
    }


def _apply_audit_event(
    ev: Mapping[str, Any],
    rev: int,
    ent_map: dict[str, dict[str, Any]],
    rel_map: dict[str, dict[str, Any]],
    rule_map: dict[str, dict[str, Any]],
) -> None:
    action = str(ev.get("action", "")).lower()
    subject = str(ev.get("subject", ""))
    rec = ev.get("record") if isinstance(ev.get("record"), Mapping) else {}

    if action.startswith("entity."):
        eid = str(rec.get("id") or subject)
        cur = dict(ent_map.get(eid) or make_entity(id=eid, entity_type_id=str(rec.get("entity_type_id", "et:entity")), name=str(rec.get("name", eid))))
        for k in ("name", "description", "entity_type_id", "type_key", "data_level", "attributes", "text_revisions"):
            if k in rec:
                cur[k] = rec[k]
        cur["is_deleted"] = True if ("delete" in action or rec.get("is_deleted")) else False
        cur["revision"] = max(int(cur.get("revision", 1)), rev)
        ent_map[eid] = cur
    elif action.startswith("attribute."):
        eid = str(rec.get("entity_id") or subject)
        if eid not in ent_map:
            return
        cur = dict(ent_map[eid])
        akey = str(rec.get("attribute_key", "attr"))
        if "text" in action:
            tmap = dict(cur.get("text_revisions", {}))
            content = str(rec.get("content", ""))
            tmap[akey] = {
                "attribute_definition_id": str(rec.get("attribute_definition_id", f"ad:{akey}")),
                "revision": max(1, rev),
                "format": str(rec.get("format", "md")),
                "content": content,
                "content_sha256": sha256_canonical(content),
                "is_deleted": bool(rec.get("is_deleted", False)),
            }
            cur["text_revisions"] = tmap
        else:
            amap = dict(cur.get("attributes", {}))
            amap[akey] = {
                "attribute_definition_id": str(rec.get("attribute_definition_id", f"ad:{akey}")),
                "kind": str(rec.get("kind", "json")),
                "value": rec.get("value"),
                "revision": max(1, rev),
                "is_deleted": bool(rec.get("is_deleted", False)),
            }
            cur["attributes"] = amap
        cur["revision"] = max(int(cur.get("revision", 1)), rev)
        ent_map[eid] = cur
    elif action.startswith("relationship.") or action.startswith("relation."):
        rid = str(rec.get("id") or subject)
        cur_r = dict(
            rel_map.get(rid)
            or make_relation(
                id=rid,
                relationship_type_id=str(rec.get("relationship_type_id", "rt:related_to")),
                source_entity_id=str(rec.get("source_entity_id", "")),
                target_entity_id=str(rec.get("target_entity_id", "")),
            )
        )
        for k in ("relationship_type_id", "type_key", "source_entity_id", "target_entity_id", "description", "is_pinned"):
            if k in rec:
                cur_r[k] = rec[k]
        cur_r["is_deleted"] = True if ("delete" in action or rec.get("is_deleted")) else False
        cur_r["revision"] = max(int(cur_r.get("revision", 1)), rev)
        rel_map[rid] = cur_r
    elif action.startswith("rule."):
        cid = str(rec.get("id") or subject)
        cur_c = dict(
            rule_map.get(cid)
            or make_rule_clause(
                id=cid,
                entity_id=str(rec.get("entity_id", "")),
                source_key=str(rec.get("source_key", "spec_md")),
                text=str(rec.get("text", "")),
            )
        )
        for k in ("entity_id", "source_key", "text", "constants"):
            if k in rec:
                cur_c[k] = rec[k]
        cur_c["is_deleted"] = True if ("delete" in action or rec.get("is_deleted")) else False
        cur_c["revision"] = max(int(cur_c.get("revision", 1)), rev)
        rule_map[cid] = cur_c


def consume_audit_cursor(
    events: Sequence[Mapping[str, Any]],
    cursor: Mapping[str, Any],
    *,
    base_snap: Mapping[str, Any],
    allow_idempotent_skip: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    errs = validate_snapshot(base_snap)
    if errs:
        raise ValueError(f"Invalid base snapshot for audit cursor: {errs[:3]}")
    expected_base = str(cursor.get("base_sha256") or base_snap["ontology_sha256"])
    if expected_base != base_snap["ontology_sha256"]:
        raise ValueError(f"Cursor base_sha256 mismatch: {expected_base} != {base_snap['ontology_sha256']}")

    max_seen_rev = int(cursor.get("last_revision", 0))
    seen_ids = set(str(x) for x in cursor.get("seen_event_ids", ()))
    ent_map = _index_by_id(base_snap.get("entities", ()))
    rel_map = _index_by_id(base_snap.get("relations", ()))
    rule_map = _index_by_id(base_snap.get("rule_clauses", ()))

    for idx, ev in enumerate(events):
        ev_id = str(ev.get("id") or f"ev:{idx}:{ev.get('revision', 0)}")
        rev = int(ev.get("revision", 0))
        if ev_id in seen_ids:
            if allow_idempotent_skip:
                continue
            raise ValueError(f"Duplicate audit event replay: {ev_id}")
        if rev < max_seen_rev:
            raise ValueError(f"Out-of-order audit event revision: {rev} < {max_seen_rev} (event={ev_id})")
        max_seen_rev = max(max_seen_rev, rev)
        seen_ids.add(ev_id)
        _apply_audit_event(ev, rev, ent_map, rel_map, rule_map)

    target = make_snapshot(
        env_key=str(base_snap["env_key"]),
        source=f"{base_snap.get('source', 'audit')}+audit",
        entity_types=base_snap.get("entity_types", ()),
        relation_types=base_snap.get("relation_types", ()),
        attribute_defs=base_snap.get("attribute_defs", ()),
        actions=base_snap.get("actions", ()),
        entities=list(ent_map.values()),
        relations=list(rel_map.values()),
        aspects=base_snap.get("aspects", ()),
        rule_clauses=list(rule_map.values()),
    )
    delta = diff_snapshots(base_snap, target, enforce_cascade=True)
    delta["mode"] = "audit_events"
    delta["max_revision"] = max(int(delta["max_revision"]), max_seen_rev)
    delta["delta_sha256"] = compute_delta_sha256(delta)
    next_cursor = make_audit_cursor(
        last_revision=max_seen_rev,
        seen_event_ids=sorted(seen_ids),
        base_sha256=delta["target_sha256"],
    )
    return delta, next_cursor
