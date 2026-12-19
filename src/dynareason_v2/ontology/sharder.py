"""Deterministic Ontology-to-ExpertShard subgraph partitioner and dirty-shard calculator (0 class)."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping, Sequence

from dynareason_v2.ontology.schema import sha256_canonical, validate_snapshot

SHARD_SCHEMA_VERSION = "ontology-shards-v1"


def _stable_bucket(group_key: str, entity_id: str, buckets_per_group: int) -> int:
    digest = hashlib.blake2b(f"dr-shard|{group_key}|{entity_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % max(1, buckets_per_group)


def _build_aspect_membership(snapshot: Mapping[str, Any]) -> dict[str, str]:
    """Map entity_id -> deterministic primary aspect_key for aspect center entities."""
    membership: dict[str, str] = {}
    aspects = sorted(
        (a for a in snapshot.get("aspects", ()) if not bool(a.get("is_deleted"))),
        key=lambda a: (str(a.get("aspect_key", "")), str(a.get("id", ""))),
    )
    for asp in aspects:
        akey = str(asp.get("aspect_key") or asp.get("id"))
        for cid in sorted(str(x) for x in asp.get("default_center_ids", ())):
            if cid not in membership:
                membership[cid] = akey
    return membership


def assign_entity_shard_id(
    entity: Mapping[str, Any],
    *,
    aspect_by_entity: Mapping[str, str],
    buckets_per_group: int = 4,
) -> tuple[str, str, int]:
    """Deterministically assign (shard_id, group_key, bucket) solely from local entity identity."""
    eid = str(entity["id"])
    if eid in aspect_by_entity:
        group_key = f"asp:{aspect_by_entity[eid]}"
    else:
        tkey = str(entity.get("type_key") or entity.get("entity_type_id") or "entity")
        group_key = f"type:{tkey}"
    bucket = _stable_bucket(group_key, eid, buckets_per_group)
    shard_id = f"shard:{group_key}:b{bucket:02d}"
    return shard_id, group_key, bucket


def _extract_entity_attr_triples(entity: Mapping[str, Any]) -> list[dict[str, Any]]:
    eid = str(entity["id"])
    triples: list[dict[str, Any]] = []
    for akey, aval in sorted((entity.get("attributes") or {}).items()):
        if isinstance(aval, Mapping) and aval.get("is_deleted"):
            continue
        val = aval.get("value") if isinstance(aval, Mapping) and "value" in aval else aval
        if isinstance(val, (str, int, float, bool)):
            triples.append({
                "kind": "attr",
                "subj": eid,
                "pred": f"attr:{akey}",
                "obj": str(val),
                "ref_id": f"{eid}:{akey}",
            })
    return triples


def _shard_hash_body(shard: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": shard["schema_version"],
        "shard_id": shard["shard_id"],
        "group_key": shard["group_key"],
        "bucket": shard["bucket"],
        "entity_ids": shard["entity_ids"],
        "entities_summary": shard["entities_summary"],
        "fact_triples": shard["fact_triples"],
        "rule_texts": shard["rule_texts"],
        "router_seed_text": shard["router_seed_text"],
    }


def shard_ontology_snapshot(
    snapshot: Mapping[str, Any],
    *,
    buckets_per_group: int = 4,
    mirror_cross_shard_relations: bool = False,
) -> tuple[dict[str, Any], ...]:
    """Deterministically partition active Ontology entities, relations, and rules into ExpertShardSpecs."""
    errs = validate_snapshot(snapshot)
    if errs:
        raise ValueError(f"Cannot shard invalid snapshot: {errs[:3]}")

    aspect_by_entity = _build_aspect_membership(snapshot)
    entity_shard_map: dict[str, str] = {}
    shard_buckets: dict[str, dict[str, Any]] = {}

    active_entities = sorted(
        (e for e in snapshot.get("entities", ()) if not bool(e.get("is_deleted"))),
        key=lambda e: str(e["id"]),
    )
    for ent in active_entities:
        eid = str(ent["id"])
        sid, group_key, bucket = assign_entity_shard_id(
            ent, aspect_by_entity=aspect_by_entity, buckets_per_group=buckets_per_group
        )
        entity_shard_map[eid] = sid
        entry = shard_buckets.setdefault(
            sid,
            {
                "schema_version": SHARD_SCHEMA_VERSION,
                "shard_id": sid,
                "group_key": group_key,
                "bucket": bucket,
                "entity_ids": [],
                "entities_summary": [],
                "fact_triples": [],
                "rule_texts": [],
            },
        )
        entry["entity_ids"].append(eid)
        entry["entities_summary"].append({
            "id": eid,
            "name": str(ent.get("name", "")),
            "type_key": str(ent.get("type_key", "")),
            "description": str(ent.get("description", "")),
            "revision": int(ent.get("revision", 1)),
            "attributes": ent.get("attributes", {}),
        })
        entry["fact_triples"].extend(_extract_entity_attr_triples(ent))

    active_relations = sorted(
        (r for r in snapshot.get("relations", ()) if not bool(r.get("is_deleted"))),
        key=lambda r: str(r["id"]),
    )
    for rel in active_relations:
        src = str(rel["source_entity_id"])
        dst = str(rel["target_entity_id"])
        if src not in entity_shard_map or dst not in entity_shard_map:
            continue
        triple = {
            "kind": "rel",
            "subj": src,
            "pred": str(rel.get("type_key") or rel.get("relationship_type_id")),
            "obj": dst,
            "ref_id": str(rel["id"]),
            "description": str(rel.get("description", "")),
        }
        src_sid = entity_shard_map[src]
        shard_buckets[src_sid]["fact_triples"].append(triple)
        if mirror_cross_shard_relations:
            dst_sid = entity_shard_map[dst]
            if dst_sid != src_sid:
                shard_buckets[dst_sid]["fact_triples"].append(dict(triple, mirrored=True))

    active_rules = sorted(
        (c for c in snapshot.get("rule_clauses", ()) if not bool(c.get("is_deleted"))),
        key=lambda c: str(c["id"]),
    )
    for rc in active_rules:
        eid = str(rc.get("entity_id", ""))
        sid = entity_shard_map.get(eid)
        if sid is None:
            sid = f"shard:rule_orphan:b{_stable_bucket('rule_orphan', str(rc['id']), buckets_per_group):02d}"
            shard_buckets.setdefault(
                sid,
                {
                    "schema_version": SHARD_SCHEMA_VERSION,
                    "shard_id": sid,
                    "group_key": "rule_orphan",
                    "bucket": _stable_bucket("rule_orphan", str(rc["id"]), buckets_per_group),
                    "entity_ids": [],
                    "entities_summary": [],
                    "fact_triples": [],
                    "rule_texts": [],
                },
            )
        shard_buckets[sid]["rule_texts"].append({
            "id": str(rc["id"]),
            "entity_id": eid,
            "source_key": str(rc.get("source_key", "rule")),
            "text": str(rc.get("text", "")),
            "constants": rc.get("constants", {}),
            "revision": int(rc.get("revision", 1)),
        })

    result: list[dict[str, Any]] = []
    for sid in sorted(shard_buckets):
        entry = shard_buckets[sid]
        entry["entity_ids"] = sorted(entry["entity_ids"])
        entry["entities_summary"] = sorted(entry["entities_summary"], key=lambda x: x["id"])
        entry["fact_triples"] = sorted(
            entry["fact_triples"],
            key=lambda x: (x["kind"], x["subj"], x["pred"], x["obj"], x["ref_id"]),
        )
        entry["rule_texts"] = sorted(entry["rule_texts"], key=lambda x: x["id"])
        names_preview = ",".join(e["name"] or e["id"] for e in entry["entities_summary"][:8])
        entry["router_seed_text"] = f"{sid}|{entry['group_key']}|{names_preview}"
        entry["shard_sha256"] = sha256_canonical(_shard_hash_body(entry))
        result.append(entry)
    return tuple(result)


def compute_dirty_shards(
    base_shards: Sequence[Mapping[str, Any]],
    target_shards: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute minimal upsert/tombstone/unchanged shard sets between two sharded Ontology states."""
    base_map = {str(s["shard_id"]): str(s["shard_sha256"]) for s in base_shards}
    target_map = {str(s["shard_id"]): str(s["shard_sha256"]) for s in target_shards}

    upsert_ids = sorted(
        sid for sid, sha in target_map.items() if sid not in base_map or base_map[sid] != sha
    )
    tombstone_ids = sorted(sid for sid in base_map if sid not in target_map)
    unchanged_ids = sorted(
        sid for sid, sha in target_map.items() if sid in base_map and base_map[sid] == sha
    )
    dirty_count = len(upsert_ids) + len(tombstone_ids)
    denom = max(len(target_map), 1)
    return {
        "upsert_shard_ids": upsert_ids,
        "tombstone_shard_ids": tombstone_ids,
        "unchanged_shard_ids": unchanged_ids,
        "dirty_count": dirty_count,
        "target_shard_count": len(target_map),
        "reuse_ratio": round(len(unchanged_ids) / denom, 6),
    }


def sharding_summary(shards: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = [len(s.get("entity_ids", ())) for s in shards]
    triples = [len(s.get("fact_triples", ())) for s in shards]
    rules = [len(s.get("rule_texts", ())) for s in shards]
    return {
        "shard_count": len(shards),
        "total_entities": sum(counts),
        "max_entities_per_shard": max(counts, default=0),
        "total_fact_triples": sum(triples),
        "total_rule_texts": sum(rules),
        "bundle_sha256": sha256_canonical([(s["shard_id"], s["shard_sha256"]) for s in shards]),
    }
