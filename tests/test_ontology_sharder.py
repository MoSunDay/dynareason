"""Pure-functional tests for Ontology subgraph sharding, dirty-shard bounds, and FM-1 collision audit (0 class)."""

from __future__ import annotations

import ast
import copy
import os
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.ontology.apply_delta import apply_ontology_delta  # noqa: E402
from dynareason_v2.ontology.collision_audit import (  # noqa: E402
    audit_and_resolve_collisions,
    audit_shard_bundle_keys,
    cosine_similarity,
    project_symbol_unit_sphere,
)
from dynareason_v2.ontology.delta import diff_snapshots  # noqa: E402
from dynareason_v2.ontology.opencoder_source import fetch_opencoder_snapshot, resolve_connection  # noqa: E402
from dynareason_v2.ontology.schema import (  # noqa: E402
    make_aspect,
    make_entity,
    make_entity_type,
    make_relation,
    make_relation_type,
    make_rule_clause,
    make_snapshot,
)
from dynareason_v2.ontology.sharder import (  # noqa: E402
    compute_dirty_shards,
    shard_ontology_snapshot,
    sharding_summary,
)


def _build_synthetic_graph(num_entities: int = 80, num_rels: int = 240) -> dict[str, Any]:
    rng = random.Random(42)
    ets = [make_entity_type(id=f"et-{k}", type_key=f"type_{k}", name=f"Type {k}") for k in range(5)]
    rts = [make_relation_type(id=f"rt-{k}", type_key=f"rel_{k}", name=f"Rel {k}") for k in range(4)]
    entities = [
        make_entity(
            id=f"ent-{i:03d}",
            entity_type_id=f"et-{i % 5}",
            name=f"Entity {i}",
            attributes={"weight": {"kind": "number", "value": i * 10, "revision": 1, "is_deleted": False}},
        )
        for i in range(num_entities)
    ]
    relations = []
    for j in range(num_rels):
        src = entities[rng.randrange(num_entities)]["id"]
        dst = entities[rng.randrange(num_entities)]["id"]
        if src == dst:
            dst = entities[(rng.randrange(num_entities - 1) + 1) % num_entities]["id"]
        relations.append(
            make_relation(id=f"rel-{j:04d}", relationship_type_id=f"rt-{j % 4}", source_entity_id=src, target_entity_id=dst)
        )
    aspects = [
        make_aspect(id="asp-1", aspect_key="core_rules", name="Core Rules", default_center_ids=["ent-000", "ent-001", "ent-002"]),
    ]
    rules = [
        make_rule_clause(id="rule:ent-000", entity_id="ent-000", source_key="spec_md", text="Always validate hash."),
    ]
    return make_snapshot(env_key="synth", source="test", entity_types=ets, relation_types=rts, entities=entities, relations=relations, aspects=aspects, rule_clauses=rules)


def test_shard_determinism_and_stability_under_unrelated_additions() -> None:
    s0 = _build_synthetic_graph()
    shards0 = shard_ontology_snapshot(s0, buckets_per_group=4)
    shards0_repeat = shard_ontology_snapshot(s0, buckets_per_group=4)
    assert sharding_summary(shards0)["bundle_sha256"] == sharding_summary(shards0_repeat)["bundle_sha256"]

    # Add 1 brand-new entity type and entity -> existing shard IDs & hashes must remain 100% unchanged
    ets1 = list(s0["entity_types"]) + [make_entity_type(id="et-new", type_key="brand_new", name="Brand New")]
    ents1 = list(s0["entities"]) + [make_entity(id="ent-brand-new", entity_type_id="et-new", name="NewNode", revision=2)]
    s1 = make_snapshot(env_key="synth", source="test", entity_types=ets1, relation_types=s0["relation_types"], entities=ents1, relations=s0["relations"], aspects=s0["aspects"], rule_clauses=s0["rule_clauses"])
    shards1 = shard_ontology_snapshot(s1, buckets_per_group=4)
    diff = compute_dirty_shards(shards0, shards1)
    assert diff["dirty_count"] == 1
    assert diff["tombstone_shard_ids"] == []
    assert len(diff["unchanged_shard_ids"]) == len(shards0)


def test_local_edit_dirty_bounds_and_shard_tombstone() -> None:
    s0 = _build_synthetic_graph()
    shards0 = shard_ontology_snapshot(s0, buckets_per_group=4, mirror_cross_shard_relations=True)

    # 1. Single entity attr edit -> strictly 1 dirty shard
    ents_attr = copy.deepcopy(s0["entities"])
    ents_attr[5]["attributes"]["weight"]["value"] = 99999
    ents_attr[5]["revision"] = 2
    s_attr = make_snapshot(env_key="synth", source="test", entity_types=s0["entity_types"], relation_types=s0["relation_types"], entities=ents_attr, relations=s0["relations"], aspects=s0["aspects"], rule_clauses=s0["rule_clauses"])
    d_attr = compute_dirty_shards(shards0, shard_ontology_snapshot(s_attr, buckets_per_group=4, mirror_cross_shard_relations=True))
    assert d_attr["dirty_count"] == 1

    # 2. Single cross-shard relation addition -> <= 2 dirty shards even with bidirectional mirroring
    rels_add = copy.deepcopy(s0["relations"]) + [
        make_relation(id="rel-extra", relationship_type_id="rt-0", source_entity_id="ent-000", target_entity_id="ent-019", revision=2)
    ]
    s_rel = make_snapshot(env_key="synth", source="test", entity_types=s0["entity_types"], relation_types=s0["relation_types"], entities=s0["entities"], relations=rels_add, aspects=s0["aspects"], rule_clauses=s0["rule_clauses"])
    d_rel_mirrored = compute_dirty_shards(shards0, shard_ontology_snapshot(s_rel, buckets_per_group=4, mirror_cross_shard_relations=True))
    assert 1 <= d_rel_mirrored["dirty_count"] <= 2

    # 3. Tombstoning the only entity in a brand-new shard -> exact tombstone_shard_ids
    ets_iso = list(s0["entity_types"]) + [make_entity_type(id="et-iso", type_key="isolated", name="Isolated")]
    ents_iso = list(s0["entities"]) + [make_entity(id="ent-iso-only", entity_type_id="et-iso", name="Solo", revision=2)]
    s_iso = make_snapshot(env_key="synth", source="test", entity_types=ets_iso, relation_types=s0["relation_types"], entities=ents_iso, relations=s0["relations"], aspects=s0["aspects"], rule_clauses=s0["rule_clauses"])
    shards_iso = shard_ontology_snapshot(s_iso, buckets_per_group=4)
    ents_iso_del = copy.deepcopy(ents_iso)
    ents_iso_del[-1]["is_deleted"] = True
    ents_iso_del[-1]["revision"] = 3
    s_iso_del = make_snapshot(env_key="synth", source="test", entity_types=ets_iso, relation_types=s0["relation_types"], entities=ents_iso_del, relations=s0["relations"], aspects=s0["aspects"], rule_clauses=s0["rule_clauses"])
    d_tb = compute_dirty_shards(shards_iso, shard_ontology_snapshot(s_iso_del, buckets_per_group=4))
    assert len(d_tb["tombstone_shard_ids"]) == 1
    assert d_tb["tombstone_shard_ids"][0].startswith("shard:type:isolated:")


def test_fm1_collision_audit_detection_and_deterministic_salt_remap() -> None:
    # At low dimension dim=4, 16 labels inevitably produce cosine >= 0.75 collisions
    labels = [f"label-{i:02d}" for i in range(16)]
    no_remap = audit_and_resolve_collisions(labels, dim=4, max_cosine=0.75, max_salt_attempts=0)
    assert no_remap["initial_collision_count"] > 0
    assert no_remap["ok"] is False

    # Higher dim=16 with salt remapping resolves deterministically
    res1 = audit_and_resolve_collisions(labels, dim=16, max_cosine=0.75, max_salt_attempts=32)
    res2 = audit_and_resolve_collisions(labels, dim=16, max_cosine=0.75, max_salt_attempts=32)
    assert res1["ok"] is True
    assert res1["max_cosine_after"] < 0.75
    assert res1["salts"] == res2["salts"]
    v = project_symbol_unit_sphere("unit-check", dim=64, salt=0)
    assert abs(cosine_similarity(v, v) - 1.0) < 1e-6


def test_50_random_single_point_edits_and_fm1_on_xianmeng42_or_synth() -> None:
    server = os.environ.get("OPENCODER_SERVER_URL", "").strip()
    if server:
        conn = resolve_connection(server=server, no_auth=True)
        base_snap = fetch_opencoder_snapshot("xianmeng-42", conn=conn, transport="http", include_details=False)
    else:
        base_snap = _build_synthetic_graph(num_entities=170, num_rels=948)

    base_shards = shard_ontology_snapshot(base_snap, buckets_per_group=4, mirror_cross_shard_relations=True)
    fm1 = audit_shard_bundle_keys(base_shards, dim=64, max_cosine=0.75)
    assert fm1["ok"] is True
    assert fm1["router_keys"]["max_cosine_after"] < 0.75
    assert fm1["symbol_keys"]["max_cosine_after"] < 0.75

    rng = random.Random(20261219)
    active_ents = [e for e in base_snap["entities"] if not e["is_deleted"]]
    active_rels = [r for r in base_snap["relations"] if not r["is_deleted"]]
    dirty_counts: list[int] = []

    for trial in range(50):
        ents = copy.deepcopy(base_snap["entities"])
        rels = copy.deepcopy(base_snap["relations"])
        if trial % 2 == 0:
            # Edit 1 entity attribute
            idx = rng.randrange(len(active_ents))
            eid = active_ents[idx]["id"]
            for e in ents:
                if e["id"] == eid:
                    e["attributes"] = dict(e.get("attributes") or {}, bench_tag={"kind": "number", "value": trial, "revision": 99, "is_deleted": False})
                    e["revision"] = max(int(e.get("revision", 1)), 99)
                    break
        else:
            # Edit 1 relation description
            idx = rng.randrange(len(active_rels))
            rid = active_rels[idx]["id"]
            for r in rels:
                if r["id"] == rid:
                    r["description"] = f"edited-{trial}"
                    r["revision"] = max(int(r.get("revision", 1)), 99)
                    break

        mutated = make_snapshot(
            env_key=base_snap["env_key"], source=base_snap["source"],
            entity_types=base_snap["entity_types"], relation_types=base_snap["relation_types"],
            attribute_defs=base_snap["attribute_defs"], actions=base_snap["actions"],
            entities=ents, relations=rels, aspects=base_snap["aspects"], rule_clauses=base_snap["rule_clauses"],
        )
        delta = diff_snapshots(base_snap, mutated)
        replayed = apply_ontology_delta(base_snap, delta)
        mut_shards = shard_ontology_snapshot(replayed, buckets_per_group=4, mirror_cross_shard_relations=True)
        diff = compute_dirty_shards(base_shards, mut_shards)
        assert diff["dirty_count"] <= 2
        assert len(diff["unchanged_shard_ids"]) == len(base_shards) - diff["dirty_count"]
        dirty_counts.append(diff["dirty_count"])

    avg_dirty = sum(dirty_counts) / len(dirty_counts)
    assert avg_dirty <= 1.5, f"avg_dirty={avg_dirty:.3f} exceeded 1.5"


def test_sharder_modules_pure_functional_and_line_budget() -> None:
    paths = [
        SRC_DIR / "dynareason_v2" / "ontology" / "sharder.py",
        SRC_DIR / "dynareason_v2" / "ontology" / "collision_audit.py",
        Path(__file__),
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 400, f"{path} exceeds 400 lines"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class in {path}: {classes}"
