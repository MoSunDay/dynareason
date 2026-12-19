"""Canonical immutable OntologySnapshot schema, constructors, and SHA-256 verifier (0 class)."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

SNAPSHOT_SCHEMA_VERSION = "ontology-snapshot-v1"


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def make_entity_type(
    *,
    id: str,
    type_key: str,
    name: str,
    description: str = "",
    is_system: bool = False,
    is_deleted: bool = False,
    revision: int = 1,
) -> dict[str, Any]:
    return {
        "id": str(id),
        "type_key": str(type_key),
        "name": str(name),
        "description": str(description),
        "is_system": bool(is_system),
        "is_deleted": bool(is_deleted),
        "revision": int(revision),
    }


def make_relation_type(
    *,
    id: str,
    type_key: str,
    name: str,
    description: str = "",
    source_entity_type_id: str | None = None,
    target_entity_type_ids: Sequence[str] = (),
    is_directory_membership: bool = False,
    is_system: bool = False,
    is_deleted: bool = False,
    revision: int = 1,
) -> dict[str, Any]:
    return {
        "id": str(id),
        "type_key": str(type_key),
        "name": str(name),
        "description": str(description),
        "source_entity_type_id": None if source_entity_type_id is None else str(source_entity_type_id),
        "target_entity_type_ids": sorted(str(x) for x in target_entity_type_ids),
        "is_directory_membership": bool(is_directory_membership),
        "is_system": bool(is_system),
        "is_deleted": bool(is_deleted),
        "revision": int(revision),
    }


def make_attribute_def(
    *,
    id: str,
    entity_type_id: str,
    attribute_key: str,
    name: str,
    kind: str = "string",
    storage_mode: str = "sql",
    description: str = "",
    required: bool = False,
    is_deleted: bool = False,
    revision: int = 1,
) -> dict[str, Any]:
    return {
        "id": str(id),
        "entity_type_id": str(entity_type_id),
        "attribute_key": str(attribute_key),
        "name": str(name),
        "kind": str(kind),
        "storage_mode": str(storage_mode),
        "description": str(description),
        "required": bool(required),
        "is_deleted": bool(is_deleted),
        "revision": int(revision),
    }


def make_action_spec(
    *,
    id: str,
    entity_type_id: str,
    action_key: str,
    name: str,
    description: str = "",
    is_deleted: bool = False,
    revision: int = 1,
) -> dict[str, Any]:
    return {
        "id": str(id),
        "entity_type_id": str(entity_type_id),
        "action_key": str(action_key),
        "name": str(name),
        "description": str(description),
        "is_deleted": bool(is_deleted),
        "revision": int(revision),
    }


def make_entity(
    *,
    id: str,
    entity_type_id: str,
    name: str,
    type_key: str = "",
    description: str = "",
    data_level: str = "draft",
    is_deleted: bool = False,
    revision: int = 1,
    attributes: Mapping[str, Any] | None = None,
    text_revisions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    norm_attrs = {str(k): v for k, v in sorted((attributes or {}).items())}
    norm_texts = {str(k): v for k, v in sorted((text_revisions or {}).items())}
    return {
        "id": str(id),
        "entity_type_id": str(entity_type_id),
        "type_key": str(type_key),
        "name": str(name),
        "description": str(description),
        "data_level": str(data_level),
        "is_deleted": bool(is_deleted),
        "revision": int(revision),
        "attributes": norm_attrs,
        "text_revisions": norm_texts,
    }


def make_relation(
    *,
    id: str,
    relationship_type_id: str,
    source_entity_id: str,
    target_entity_id: str,
    type_key: str = "",
    description: str = "",
    is_pinned: bool = False,
    is_deleted: bool = False,
    revision: int = 1,
) -> dict[str, Any]:
    return {
        "id": str(id),
        "relationship_type_id": str(relationship_type_id),
        "type_key": str(type_key),
        "source_entity_id": str(source_entity_id),
        "target_entity_id": str(target_entity_id),
        "description": str(description),
        "is_pinned": bool(is_pinned),
        "is_deleted": bool(is_deleted),
        "revision": int(revision),
    }


def make_aspect(
    *,
    id: str,
    aspect_key: str,
    name: str,
    description: str = "",
    default_center_ids: Sequence[str] = (),
    default_upstream_depth: int = 1,
    default_downstream_depth: int = 2,
    is_deleted: bool = False,
    revision: int = 1,
) -> dict[str, Any]:
    return {
        "id": str(id),
        "aspect_key": str(aspect_key),
        "name": str(name),
        "description": str(description),
        "default_center_ids": sorted(str(x) for x in default_center_ids),
        "default_upstream_depth": int(default_upstream_depth),
        "default_downstream_depth": int(default_downstream_depth),
        "is_deleted": bool(is_deleted),
        "revision": int(revision),
    }


def make_rule_clause(
    *,
    id: str,
    entity_id: str,
    source_key: str,
    text: str,
    constants: Mapping[str, Any] | None = None,
    is_deleted: bool = False,
    revision: int = 1,
) -> dict[str, Any]:
    return {
        "id": str(id),
        "entity_id": str(entity_id),
        "source_key": str(source_key),
        "text": str(text),
        "constants": dict(sorted((constants or {}).items())),
        "is_deleted": bool(is_deleted),
        "revision": int(revision),
    }


def _collect_max_revision(payload: Mapping[str, Any]) -> int:
    max_rev = 0
    for key in (
        "entity_types",
        "relation_types",
        "attribute_defs",
        "actions",
        "entities",
        "relations",
        "aspects",
        "rule_clauses",
    ):
        for rec in payload.get(key, ()):
            max_rev = max(max_rev, int(rec.get("revision", 0)))
            if key == "entities":
                for attr in rec.get("attributes", {}).values():
                    if isinstance(attr, Mapping):
                        max_rev = max(max_rev, int(attr.get("revision", 0)))
                for trev in rec.get("text_revisions", {}).values():
                    if isinstance(trev, Mapping):
                        max_rev = max(max_rev, int(trev.get("revision", 0)))
    return max_rev


def _snapshot_hash_body(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": snapshot["schema_version"],
        "env_key": snapshot["env_key"],
        "entity_types": snapshot["entity_types"],
        "relation_types": snapshot["relation_types"],
        "attribute_defs": snapshot["attribute_defs"],
        "actions": snapshot["actions"],
        "entities": snapshot["entities"],
        "relations": snapshot["relations"],
        "aspects": snapshot["aspects"],
        "rule_clauses": snapshot["rule_clauses"],
    }


def compute_snapshot_sha256(snapshot: Mapping[str, Any]) -> str:
    return sha256_canonical(_snapshot_hash_body(snapshot))


def make_snapshot(
    *,
    env_key: str,
    source: str,
    entity_types: Sequence[Mapping[str, Any]] = (),
    relation_types: Sequence[Mapping[str, Any]] = (),
    attribute_defs: Sequence[Mapping[str, Any]] = (),
    actions: Sequence[Mapping[str, Any]] = (),
    entities: Sequence[Mapping[str, Any]] = (),
    relations: Sequence[Mapping[str, Any]] = (),
    aspects: Sequence[Mapping[str, Any]] = (),
    rule_clauses: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    et_sorted = sorted((dict(x) for x in entity_types), key=lambda r: str(r["id"]))
    rt_sorted = sorted((dict(x) for x in relation_types), key=lambda r: str(r["id"]))
    et_key_map = {str(r["id"]): str(r["type_key"]) for r in et_sorted}
    rt_key_map = {str(r["id"]): str(r["type_key"]) for r in rt_sorted}

    norm_entities: list[dict[str, Any]] = []
    for raw in entities:
        e = dict(raw)
        if not e.get("type_key"):
            e["type_key"] = et_key_map.get(str(e["entity_type_id"]), "")
        e["attributes"] = {str(k): v for k, v in sorted((e.get("attributes") or {}).items())}
        e["text_revisions"] = {str(k): v for k, v in sorted((e.get("text_revisions") or {}).items())}
        norm_entities.append(e)
    norm_entities.sort(key=lambda r: str(r["id"]))

    norm_relations: list[dict[str, Any]] = []
    for raw in relations:
        rel = dict(raw)
        if not rel.get("type_key"):
            rel["type_key"] = rt_key_map.get(str(rel["relationship_type_id"]), "")
        norm_relations.append(rel)
    norm_relations.sort(key=lambda r: str(r["id"]))

    snap: dict[str, Any] = {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "env_key": str(env_key),
        "source": str(source),
        "entity_types": et_sorted,
        "relation_types": rt_sorted,
        "attribute_defs": sorted((dict(x) for x in attribute_defs), key=lambda r: str(r["id"])),
        "actions": sorted((dict(x) for x in actions), key=lambda r: str(r["id"])),
        "entities": norm_entities,
        "relations": norm_relations,
        "aspects": sorted((dict(x) for x in aspects), key=lambda r: str(r["id"])),
        "rule_clauses": sorted((dict(x) for x in rule_clauses), key=lambda r: str(r["id"])),
    }
    snap["max_revision"] = _collect_max_revision(snap)
    snap["ontology_sha256"] = compute_snapshot_sha256(snap)
    return snap


def validate_snapshot(snapshot: Mapping[str, Any]) -> tuple[str, ...]:
    errors: list[str] = []
    if snapshot.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
        errors.append(f"invalid schema_version: {snapshot.get('schema_version')}")
    if not snapshot.get("env_key"):
        errors.append("missing env_key")

    for section in (
        "entity_types",
        "relation_types",
        "attribute_defs",
        "actions",
        "entities",
        "relations",
        "aspects",
        "rule_clauses",
    ):
        recs = snapshot.get(section)
        if not isinstance(recs, list):
            errors.append(f"section {section} must be a list")
            continue
        seen: set[str] = set()
        for rec in recs:
            rid = str(rec.get("id", ""))
            if not rid:
                errors.append(f"empty id in {section}")
            elif rid in seen:
                errors.append(f"duplicate id {rid} in {section}")
            seen.add(rid)
            if not isinstance(rec.get("is_deleted"), bool):
                errors.append(f"non-bool is_deleted in {section}:{rid}")

    if not errors:
        expected_sha = compute_snapshot_sha256(snapshot)
        if snapshot.get("ontology_sha256") != expected_sha:
            errors.append(f"ontology_sha256 mismatch: {snapshot.get('ontology_sha256')} != {expected_sha}")
    return tuple(errors)


def snapshot_stats(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    entities = snapshot.get("entities", ())
    relations = snapshot.get("relations", ())
    return {
        "env_key": snapshot.get("env_key", ""),
        "ontology_sha256": snapshot.get("ontology_sha256", ""),
        "max_revision": snapshot.get("max_revision", 0),
        "entity_types": len(snapshot.get("entity_types", ())),
        "relation_types": len(snapshot.get("relation_types", ())),
        "attribute_defs": len(snapshot.get("attribute_defs", ())),
        "actions": len(snapshot.get("actions", ())),
        "entities_total": len(entities),
        "entities_deleted": sum(1 for e in entities if e.get("is_deleted")),
        "relations_total": len(relations),
        "relations_deleted": sum(1 for r in relations if r.get("is_deleted")),
        "aspects": len(snapshot.get("aspects", ())),
        "rule_clauses": len(snapshot.get("rule_clauses", ())),
    }
