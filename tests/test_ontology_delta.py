"""Pure-functional tests for OntologyDelta diffing, audit cursor, cascade tombstones & 1000-step replay (0 class)."""

from __future__ import annotations

import ast
import copy
import random
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.ontology.apply_delta import (  # noqa: E402
    apply_ontology_delta,
    cascade_entity_tombstones,
    find_dangling_active_relations,
)
from dynareason_v2.ontology.delta import (  # noqa: E402
    consume_audit_cursor,
    diff_snapshots,
    make_audit_cursor,
    validate_delta,
)
from dynareason_v2.ontology.schema import (  # noqa: E402
    make_entity,
    make_entity_type,
    make_relation,
    make_relation_type,
    make_rule_clause,
    make_snapshot,
    validate_snapshot,
)


def _seed_snapshot() -> dict[str, Any]:
    ets = [
        make_entity_type(id="et-svc", type_key="service", name="Service"),
        make_entity_type(id="et-db", type_key="database", name="Database"),
    ]
    rts = [
        make_relation_type(id="rt-dep", type_key="depends_on", name="Depends"),
        make_relation_type(id="rt-write", type_key="writes_to", name="Writes"),
    ]
    entities = [
        make_entity(id="e-1", entity_type_id="et-svc", name="Gateway", attributes={"port": {"kind": "number", "value": 8080, "revision": 1, "is_deleted": False}}),
        make_entity(id="e-2", entity_type_id="et-svc", name="Router", attributes={"port": {"kind": "number", "value": 8081, "revision": 1, "is_deleted": False}}),
        make_entity(id="e-3", entity_type_id="et-db", name="PrimaryDB"),
    ]
    relations = [
        make_relation(id="r-1", relationship_type_id="rt-dep", source_entity_id="e-1", target_entity_id="e-2"),
        make_relation(id="r-2", relationship_type_id="rt-write", source_entity_id="e-2", target_entity_id="e-3"),
    ]
    rules = [
        make_rule_clause(id="rule:e-2", entity_id="e-2", source_key="spec_md", text="Router requires checksum.", constants={"qps": 500}),
    ]
    return make_snapshot(env_key="test-env", source="seed", entity_types=ets, relation_types=rts, entities=entities, relations=relations, rule_clauses=rules)


def test_single_attr_edit_new_relation_and_exact_replay() -> None:
    s0 = _seed_snapshot()
    ents = copy.deepcopy(s0["entities"])
    ents[0]["attributes"]["port"]["value"] = 9090
    ents[0]["attributes"]["port"]["revision"] = 2
    ents[0]["revision"] = 2
    rels = copy.deepcopy(s0["relations"]) + [
        make_relation(id="r-3", relationship_type_id="rt-write", source_entity_id="e-1", target_entity_id="e-3", revision=2)
    ]
    s1 = make_snapshot(env_key="test-env", source="seed", entity_types=s0["entity_types"], relation_types=s0["relation_types"], entities=ents, relations=rels, rule_clauses=s0["rule_clauses"])

    delta = diff_snapshots(s0, s1)
    assert validate_delta(delta) == ()
    assert [e["id"] for e in delta["entity_upserts"]] == ["e-1"]
    assert delta["changed_attr_map"] == {"e-1": ["port"]}
    assert [r["id"] for r in delta["relation_upserts"]] == ["r-3"]

    applied = apply_ontology_delta(s0, delta)
    assert applied["ontology_sha256"] == s1["ontology_sha256"]
    assert find_dangling_active_relations(applied) == ()


def test_soft_delete_entity_cascades_incident_relations_and_rules() -> None:
    s0 = _seed_snapshot()
    # Soft-delete e-2 WITHOUT manually soft-deleting r-1, r-2, or rule:e-2
    ents = copy.deepcopy(s0["entities"])
    for e in ents:
        if e["id"] == "e-2":
            e["is_deleted"] = True
            e["revision"] = 5
    raw_s1 = make_snapshot(env_key="test-env", source="seed", entity_types=s0["entity_types"], relation_types=s0["relation_types"], entities=ents, relations=s0["relations"], rule_clauses=s0["rule_clauses"])
    assert find_dangling_active_relations(raw_s1) == ("r-1", "r-2")

    delta = diff_snapshots(s0, raw_s1, enforce_cascade=True)
    assert delta["cascaded_relation_ids"] == ["r-1", "r-2"]
    assert [r["id"] for r in delta["relation_tombstones"]] == ["r-1", "r-2"]
    assert [c["id"] for c in delta["rule_revisions"]] == ["rule:e-2"]
    assert delta["rule_revisions"][0]["is_deleted"] is True

    applied = apply_ontology_delta(s0, delta)
    assert find_dangling_active_relations(applied) == ()
    assert all(r["is_deleted"] for r in applied["relations"])
    assert all(c["is_deleted"] for c in applied["rule_clauses"])


def test_audit_cursor_events_cascade_idempotency_and_out_of_order() -> None:
    s0 = _seed_snapshot()
    cursor0 = make_audit_cursor(last_revision=1, base_sha256=s0["ontology_sha256"])
    events = [
        {"id": "ev-1", "action": "attribute.set_value", "subject": "e-1", "revision": 2, "record": {"entity_id": "e-1", "attribute_key": "port", "kind": "number", "value": 8888}},
        {"id": "ev-2", "action": "entity.delete", "subject": "e-2", "revision": 3, "record": {"id": "e-2", "is_deleted": True}},
    ]
    delta1, cursor1 = consume_audit_cursor(events, cursor0, base_snap=s0)
    s1 = apply_ontology_delta(s0, delta1)
    assert find_dangling_active_relations(s1) == ()
    assert s1["entities"][0]["attributes"]["port"]["value"] == 8888
    assert cursor1["last_revision"] == 3

    # Replaying identical events with updated cursor skips idempotently
    delta_noop, cursor2 = consume_audit_cursor(events, cursor1, base_snap=s1, allow_idempotent_skip=True)
    assert delta_noop["base_sha256"] == delta_noop["target_sha256"]
    assert cursor2["base_sha256"] == s1["ontology_sha256"]

    # Out-of-order revision regression must fail-closed
    with pytest.raises(ValueError, match="Out-of-order"):
        consume_audit_cursor([{"id": "ev-old", "action": "entity.update", "subject": "e-1", "revision": 2}], cursor1, base_snap=s1)


def test_fail_closed_fault_injection_and_replay_guards() -> None:
    s0 = _seed_snapshot()
    s0_before = copy.deepcopy(s0)
    ents = copy.deepcopy(s0["entities"])
    ents[0]["name"] = "Gateway-v2"
    ents[0]["revision"] = 2
    s1 = make_snapshot(env_key="test-env", source="seed", entity_types=s0["entity_types"], relation_types=s0["relation_types"], entities=ents, relations=s0["relations"], rule_clauses=s0["rule_clauses"])
    delta = diff_snapshots(s0, s1)

    # 1. Tampered payload breaks delta_sha256
    bad_payload = copy.deepcopy(delta)
    bad_payload["entity_upserts"][0]["name"] = "HACKED"
    with pytest.raises(ValueError, match="delta_sha256"):
        apply_ontology_delta(s0, bad_payload)

    # 2. Wrong base_sha256 (out-of-order apply onto unrelated state)
    with pytest.raises(ValueError, match="Duplicate delta replay"):
        apply_ontology_delta(s1, delta, idempotent_replay=False)
    assert apply_ontology_delta(s1, delta, idempotent_replay=True)["ontology_sha256"] == s1["ontology_sha256"]

    # 3. Unrelated base snapshot mismatch
    other_ents = copy.deepcopy(s0["entities"])
    other_ents[2]["name"] = "OtherDB"
    other_ents[2]["revision"] = 2
    s_other = make_snapshot(env_key="test-env", source="seed", entity_types=s0["entity_types"], relation_types=s0["relation_types"], entities=other_ents, relations=s0["relations"], rule_clauses=s0["rule_clauses"])
    with pytest.raises(ValueError, match="base_sha256 mismatch"):
        apply_ontology_delta(s_other, delta)

    # 4. Base snapshot must remain strictly unmutated after all failed applies
    assert s0 == s0_before


def test_1000_step_random_mutation_replay_parity() -> None:
    rng = random.Random(20261219)
    cur = _seed_snapshot()
    replayed = copy.deepcopy(cur)
    next_ent_num = 4
    next_rel_num = 3
    rev = 2

    for step in range(1000):
        rev += 1
        ents = copy.deepcopy(cur["entities"])
        rels = copy.deepcopy(cur["relations"])
        rules = copy.deepcopy(cur["rule_clauses"])
        active_ents = [e for e in ents if not e["is_deleted"]]
        op = rng.choice(("add_entity", "edit_attr", "add_rel", "soft_delete_entity", "edit_rule"))

        if op == "add_entity" or len(active_ents) < 2:
            eid = f"e-{next_ent_num}"
            next_ent_num += 1
            ents.append(make_entity(id=eid, entity_type_id="et-svc", name=f"Svc-{eid}", revision=rev, attributes={"cap": {"kind": "number", "value": step, "revision": rev, "is_deleted": False}}))
        elif op == "edit_attr":
            target = rng.choice(active_ents)
            target["attributes"]["cap"] = {"kind": "number", "value": step * 3, "revision": rev, "is_deleted": False}
            target["revision"] = rev
        elif op == "add_rel":
            src, dst = rng.sample(active_ents, 2)
            rid = f"r-{next_rel_num}"
            next_rel_num += 1
            rels.append(make_relation(id=rid, relationship_type_id="rt-dep", source_entity_id=src["id"], target_entity_id=dst["id"], revision=rev))
        elif op == "soft_delete_entity" and len(active_ents) > 3:
            victim = rng.choice(active_ents)
            victim["is_deleted"] = True
            victim["revision"] = rev
        else:
            target = rng.choice(active_ents)
            cid = f"rule:{target['id']}"
            existing = [c for c in rules if c["id"] == cid]
            if existing:
                existing[0]["text"] = f"Rule step {step}"
                existing[0]["revision"] = rev
                existing[0]["is_deleted"] = False
            else:
                rules.append(make_rule_clause(id=cid, entity_id=target["id"], source_key="spec_md", text=f"Rule step {step}", revision=rev))

        raw_next = make_snapshot(env_key="test-env", source="fuzz", entity_types=cur["entity_types"], relation_types=cur["relation_types"], entities=ents, relations=rels, rule_clauses=rules)
        clean_next, _ = cascade_entity_tombstones(raw_next)
        delta = diff_snapshots(cur, raw_next, enforce_cascade=True)
        replayed = apply_ontology_delta(replayed, delta)
        assert replayed["ontology_sha256"] == clean_next["ontology_sha256"]
        assert find_dangling_active_relations(replayed) == ()
        assert validate_snapshot(replayed) == ()
        cur = clean_next


def test_delta_modules_pure_functional_and_line_budget() -> None:
    paths = [
        SRC_DIR / "dynareason_v2" / "ontology" / "delta.py",
        SRC_DIR / "dynareason_v2" / "ontology" / "apply_delta.py",
        Path(__file__),
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 400, f"{path} exceeds 400 lines"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class in {path}: {classes}"
