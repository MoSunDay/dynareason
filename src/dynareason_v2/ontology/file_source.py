"""Pure-functional local JSON / TOML / Code-Grapher Ontology snapshot adapters (0 class)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any, Mapping, Sequence

from dynareason_v2.ontology.schema import (
    SNAPSHOT_SCHEMA_VERSION,
    make_action_spec,
    make_aspect,
    make_attribute_def,
    make_entity,
    make_entity_type,
    make_relation,
    make_relation_type,
    make_rule_clause,
    make_snapshot,
    validate_snapshot,
)


def _normalize_attrs(raw_attrs: Mapping[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in sorted((raw_attrs or {}).items()):
        if isinstance(v, Mapping) and "value" in v and "kind" in v:
            out[str(k)] = dict(v)
        else:
            kind = "json" if isinstance(v, (dict, list)) else ("number" if isinstance(v, (int, float)) and not isinstance(v, bool) else ("bool" if isinstance(v, bool) else "string"))
            out[str(k)] = {
                "attribute_definition_id": f"attr:{k}",
                "kind": kind,
                "value": v,
                "revision": 1,
                "is_deleted": False,
            }
    return out


def _normalize_generic_doc(doc: Mapping[str, Any], source: str, default_env: str = "local") -> dict[str, Any]:
    if doc.get("schema_version") == SNAPSHOT_SCHEMA_VERSION and "ontology_sha256" in doc:
        errs = validate_snapshot(doc)
        if errs:
            raise ValueError(f"Invalid canonical snapshot ({source}): {errs[:5]}")
        return dict(doc)

    env_key = str(doc.get("env_key") or doc.get("env") or default_env)
    raw_ets: Sequence[Mapping[str, Any]] = doc.get("entity_types") or ()
    raw_rts: Sequence[Mapping[str, Any]] = doc.get("relation_types") or doc.get("relationship_types") or ()
    raw_entities: Sequence[Mapping[str, Any]] = doc.get("entities") or ()
    raw_rels: Sequence[Mapping[str, Any]] = doc.get("relations") or doc.get("relationships") or ()
    raw_rules: Sequence[Mapping[str, Any]] = doc.get("rule_clauses") or doc.get("rules") or ()
    raw_aspects: Sequence[Mapping[str, Any]] = doc.get("aspects") or doc.get("graph_aspects") or ()
    raw_attrs_defs: Sequence[Mapping[str, Any]] = doc.get("attribute_defs") or doc.get("attributes") or ()
    raw_actions: Sequence[Mapping[str, Any]] = doc.get("actions") or ()

    et_by_key: dict[str, dict[str, Any]] = {}
    for et in raw_ets:
        key = str(et.get("type_key") or et.get("key") or et.get("id"))
        eid = str(et.get("id") or f"et:{key}")
        et_by_key[key] = make_entity_type(
            id=eid, type_key=key, name=str(et.get("name") or key),
            description=str(et.get("description", "")),
            is_system=bool(et.get("is_system", False)),
            is_deleted=bool(et.get("is_deleted", False)),
            revision=int(et.get("revision", 1)),
        )

    entities: list[dict[str, Any]] = []
    for ent in raw_entities:
        eid = str(ent["id"])
        tkey = str(ent.get("type_key") or ent.get("type") or "entity")
        et_id = str(ent.get("entity_type_id") or (et_by_key[tkey]["id"] if tkey in et_by_key else f"et:{tkey}"))
        if tkey not in et_by_key and all(x["id"] != et_id for x in et_by_key.values()):
            et_by_key[tkey] = make_entity_type(id=et_id, type_key=tkey, name=tkey)
        attrs = _normalize_attrs(ent.get("attributes") or ent.get("attrs"))
        entities.append(
            make_entity(
                id=eid, entity_type_id=et_id, type_key=tkey,
                name=str(ent.get("name") or eid),
                description=str(ent.get("description", "")),
                data_level=str(ent.get("data_level", "published")),
                is_deleted=bool(ent.get("is_deleted", False)),
                revision=int(ent.get("revision", 1)),
                attributes=attrs,
                text_revisions=ent.get("text_revisions") or {},
            )
        )

    rt_by_key: dict[str, dict[str, Any]] = {}
    for rt in raw_rts:
        key = str(rt.get("type_key") or rt.get("key") or rt.get("id"))
        rid = str(rt.get("id") or f"rt:{key}")
        rt_by_key[key] = make_relation_type(
            id=rid, type_key=key, name=str(rt.get("name") or key),
            description=str(rt.get("description", "")),
            source_entity_type_id=rt.get("source_entity_type_id"),
            target_entity_type_ids=rt.get("target_entity_type_ids") or (),
            is_directory_membership=bool(rt.get("is_directory_membership", False)),
            is_system=bool(rt.get("is_system", False)),
            is_deleted=bool(rt.get("is_deleted", False)),
            revision=int(rt.get("revision", 1)),
        )

    relations: list[dict[str, Any]] = []
    for idx, rel in enumerate(raw_rels):
        src = str(rel.get("source_entity_id") or rel["src"])
        dst = str(rel.get("target_entity_id") or rel["dst"])
        tkey = str(rel.get("type_key") or rel.get("rel") or rel.get("type") or "related_to")
        rt_id = str(rel.get("relationship_type_id") or (rt_by_key[tkey]["id"] if tkey in rt_by_key else f"rt:{tkey}"))
        if tkey not in rt_by_key and all(x["id"] != rt_id for x in rt_by_key.values()):
            rt_by_key[tkey] = make_relation_type(id=rt_id, type_key=tkey, name=tkey)
        rid = str(rel.get("id") or f"rel:{src}:{tkey}:{dst}:{idx}")
        relations.append(
            make_relation(
                id=rid, relationship_type_id=rt_id, type_key=tkey,
                source_entity_id=src, target_entity_id=dst,
                description=str(rel.get("description", "")),
                is_pinned=bool(rel.get("is_pinned", False)),
                is_deleted=bool(rel.get("is_deleted", False)),
                revision=int(rel.get("revision", 1)),
            )
        )

    rule_clauses = [
        make_rule_clause(
            id=str(rc.get("id") or f"rule:{idx}"),
            entity_id=str(rc.get("entity_id", "")),
            source_key=str(rc.get("source_key", "rule")),
            text=str(rc.get("text", "")),
            constants=rc.get("constants") or {},
            is_deleted=bool(rc.get("is_deleted", False)),
            revision=int(rc.get("revision", 1)),
        )
        for idx, rc in enumerate(raw_rules)
    ]

    aspects = [
        make_aspect(
            id=str(a.get("id") or f"asp:{a.get('aspect_key', idx)}"),
            aspect_key=str(a.get("aspect_key") or a.get("key") or f"aspect-{idx}"),
            name=str(a.get("name") or a.get("aspect_key") or f"aspect-{idx}"),
            description=str(a.get("description", "")),
            default_center_ids=a.get("default_center_ids") or (),
            default_upstream_depth=int(a.get("default_upstream_depth", 1)),
            default_downstream_depth=int(a.get("default_downstream_depth", 2)),
            is_deleted=bool(a.get("is_deleted", False)),
            revision=int(a.get("revision", 1)),
        )
        for idx, a in enumerate(raw_aspects)
    ]

    attr_defs = [
        make_attribute_def(
            id=str(ad.get("id") or f"ad:{idx}"),
            entity_type_id=str(ad.get("entity_type_id", "")),
            attribute_key=str(ad.get("attribute_key") or ad.get("key") or f"attr_{idx}"),
            name=str(ad.get("name") or ad.get("attribute_key") or f"attr_{idx}"),
            kind=str(ad.get("kind", "string")),
            storage_mode=str(ad.get("storage_mode", "sql")),
            description=str(ad.get("description", "")),
            required=bool(ad.get("required", False)),
            is_deleted=bool(ad.get("is_deleted", False)),
            revision=int(ad.get("revision", 1)),
        )
        for idx, ad in enumerate(raw_attrs_defs)
    ]

    actions = [
        make_action_spec(
            id=str(ac.get("id") or f"act:{idx}"),
            entity_type_id=str(ac.get("entity_type_id", "")),
            action_key=str(ac.get("action_key") or ac.get("key") or f"action_{idx}"),
            name=str(ac.get("name") or ac.get("action_key") or f"action_{idx}"),
            description=str(ac.get("description", "")),
            is_deleted=bool(ac.get("is_deleted", False)),
            revision=int(ac.get("revision", 1)),
        )
        for idx, ac in enumerate(raw_actions)
    ]

    return make_snapshot(
        env_key=env_key,
        source=source,
        entity_types=list(et_by_key.values()),
        relation_types=list(rt_by_key.values()),
        attribute_defs=attr_defs,
        actions=actions,
        entities=entities,
        relations=relations,
        aspects=aspects,
        rule_clauses=rule_clauses,
    )


def load_snapshot_from_dict(doc: Mapping[str, Any], *, source: str = "dict", default_env: str = "local") -> dict[str, Any]:
    return _normalize_generic_doc(doc, source=source, default_env=default_env)


def load_snapshot_json(path: Path, *, default_env: str = "local") -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in {path}")
    return _normalize_generic_doc(raw, source=f"json:{path.name}", default_env=default_env)


def load_snapshot_toml(path: Path, *, default_env: str = "local") -> dict[str, Any]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return _normalize_generic_doc(raw, source=f"toml:{path.name}", default_env=default_env)


def save_snapshot_json(snapshot: Mapping[str, Any], path: Path) -> str:
    errs = validate_snapshot(snapshot)
    if errs:
        raise ValueError(f"Refusing to save invalid snapshot: {errs[:5]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(snapshot, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    return str(snapshot["ontology_sha256"])
