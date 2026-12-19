"""Pure-functional tests for OntologySnapshot schema, file adapters, and OpenCoder ingestor (0 class)."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.ontology.file_source import (  # noqa: E402
    load_snapshot_from_dict,
    load_snapshot_json,
    load_snapshot_toml,
    save_snapshot_json,
)
from dynareason_v2.ontology.opencoder_source import (  # noqa: E402
    fetch_opencoder_snapshot,
    resolve_connection,
)
from dynareason_v2.ontology.schema import (  # noqa: E402
    make_entity,
    make_entity_type,
    make_relation,
    make_relation_type,
    make_snapshot,
    snapshot_stats,
    validate_snapshot,
)


def test_canonical_hash_order_invariance_and_tamper_detection() -> None:
    et1 = make_entity_type(id="et-1", type_key="service", name="Service")
    et2 = make_entity_type(id="et-2", type_key="rule", name="Rule")
    rt1 = make_relation_type(id="rt-1", type_key="depends_on", name="Depends")
    e1 = make_entity(id="e-1", entity_type_id="et-1", name="Gateway", attributes={"b": 2, "a": 1})
    e2 = make_entity(id="e-2", entity_type_id="et-2", name="LegacyRule", is_deleted=True, revision=3)
    r1 = make_relation(id="r-1", relationship_type_id="rt-1", source_entity_id="e-1", target_entity_id="e-2", is_deleted=True, revision=4)

    s1 = make_snapshot(env_key="demo", source="test", entity_types=[et1, et2], relation_types=[rt1], entities=[e1, e2], relations=[r1])
    s2 = make_snapshot(env_key="demo", source="other", entity_types=[et2, et1], relation_types=[rt1], entities=[e2, e1], relations=[r1])

    assert validate_snapshot(s1) == ()
    assert s1["ontology_sha256"] == s2["ontology_sha256"]
    assert s1["max_revision"] == 4
    stats = snapshot_stats(s1)
    assert stats["entities_total"] == 2 and stats["entities_deleted"] == 1
    assert stats["relations_total"] == 1 and stats["relations_deleted"] == 1

    tampered = dict(s1)
    tampered["entities"] = [e1]
    assert validate_snapshot(tampered), "Tampered snapshot must fail validation"


def test_json_toml_and_cf_world_adapters(tmp_path: Path) -> None:
    toml_path = tmp_path / "sample.toml"
    toml_path.write_text(
        """
env_key = "sandbox"

[[entities]]
id = "svc-orion-1"
type = "service"
name = "Orion API"
is_deleted = false
[entities.attrs]
port = 8100
enabled = true

[[entities]]
id = "svc-old-0"
type = "service"
name = "Retired"
is_deleted = true

[[relations]]
id = "rel-1"
src = "svc-orion-1"
rel = "depends_on"
dst = "svc-old-0"
is_deleted = true

[[rules]]
id = "rule-1"
entity_id = "svc-orion-1"
text = "Always verify checksum before reload."
""",
        encoding="utf-8",
    )
    snap_toml = load_snapshot_toml(toml_path)
    assert validate_snapshot(snap_toml) == ()
    assert snapshot_stats(snap_toml)["entities_deleted"] == 1
    assert snapshot_stats(snap_toml)["relations_deleted"] == 1

    json_out = tmp_path / "canonical.json"
    saved_sha = save_snapshot_json(snap_toml, json_out)
    reloaded = load_snapshot_json(json_out)
    assert reloaded["ontology_sha256"] == saved_sha

    cf_world = {
        "entities": [{"id": "mod-a", "type": "module", "attrs": {"tier": 2}, "is_deleted": False}],
        "relations": [{"src": "mod-a", "rel": "calls", "dst": "mod-a"}],
    }
    cf_snap = load_snapshot_from_dict(cf_world, default_env="cf-test")
    assert validate_snapshot(cf_snap) == ()
    assert cf_snap["entities"][0]["attributes"]["tier"]["value"] == 2


def test_opencoder_http_and_cli_pagination_and_soft_delete() -> None:
    # Build 125 synthetic entities (10 soft-deleted) to exercise multi-page pagination (page_size=50)
    raw_entities = [
        {"id": f"ent-{i:03d}", "entity_type_id": "et-rule" if i == 0 else "et-svc", "name": f"Node {i}", "is_deleted": (i % 12 == 0), "revision": 1 + (i % 3)}
        for i in range(125)
    ]
    calls: list[str] = []

    def fake_http_json(_conn: Mapping[str, Any], path: str) -> Any:
        calls.append(path)
        if "/entity-types?" in path:
            return {"items": [{"id": "et-rule", "type_key": "domain_rule", "name": "Rule", "is_deleted": False, "revision": 1}, {"id": "et-svc", "type_key": "service", "name": "Svc", "is_deleted": False, "revision": 1}]}
        if "/relationship-types?" in path:
            return {"items": [{"id": "rt-dep", "type_key": "depends_on", "name": "Depends", "is_deleted": False, "revision": 1}]}
        if "/entity-types/et-rule/attributes?" in path:
            return {"items": [{"id": "ad-spec", "entity_type_id": "et-rule", "attribute_key": "spec_md", "name": "Spec", "kind": "text", "storage_mode": "markdown", "is_deleted": False, "revision": 1}, {"id": "ad-const", "entity_type_id": "et-rule", "attribute_key": "constants_json", "name": "Const", "kind": "json", "storage_mode": "sql", "is_deleted": False, "revision": 1}]}
        if "/actions?" in path:
            return {"items": []}
        if "/graph-aspects?" in path:
            return {"items": [{"id": "asp-1", "aspect_key": "rules", "name": "Rules", "default_center_ids": ["ent-000"], "is_deleted": False, "revision": 1}]}
        if "/relationships?" in path:
            return {"items": [{"id": "rel-0", "relationship_type_id": "rt-dep", "source_entity_id": "ent-000", "target_entity_id": "ent-001", "is_deleted": False, "revision": 2}]}
        if "/entities?" in path:
            off = int(path.split("offset=")[1].split("&")[0])
            lim = int(path.split("limit=")[1].split("&")[0])
            return {"items": raw_entities[off : off + lim]}
        if "/entities/ent-000" in path:
            return {
                "item": raw_entities[0],
                "attribute_definitions": [],
                "structured_attributes": [{"attribute_definition_id": "ad-const", "kind": "json", "value": {"max_qps": 500}, "revision": 2, "is_deleted": False}],
                "text_attributes": [{"current": {"attribute_definition_id": "ad-spec", "revision": 1, "format": "md", "is_deleted": False}}],
            }
        return {"item": {}, "attribute_definitions": [], "structured_attributes": [], "text_attributes": []}

    def fake_http_text(_conn: Mapping[str, Any], _path: str) -> str:
        return json.dumps({"content": "# Rule 0\nRequire checksum."})

    conn = resolve_connection(server="http://mock.local:9999", no_auth=True)
    snap_a = fetch_opencoder_snapshot("mock-env", conn=conn, transport="http", page_size=50, http_json=fake_http_json, http_text=fake_http_text)
    snap_b = fetch_opencoder_snapshot("mock-env", conn=conn, transport="http", page_size=50, http_json=fake_http_json, http_text=fake_http_text)

    assert snap_a["ontology_sha256"] == snap_b["ontology_sha256"]
    st = snapshot_stats(snap_a)
    assert st["entities_total"] == 125
    assert st["entities_deleted"] == sum(1 for i in range(125) if i % 12 == 0)
    assert st["rule_clauses"] == 1
    assert snap_a["rule_clauses"][0]["constants"] == {"max_qps": 500}
    assert "Require checksum." in snap_a["rule_clauses"][0]["text"]
    assert any("offset=100" in c for c in calls)


def test_live_opencoder_xianmeng42_parity_when_configured() -> None:
    server = os.environ.get("OPENCODER_SERVER_URL", "").strip()
    if not server:
        return
    conn = resolve_connection(server=server, no_auth=True)
    snap1 = fetch_opencoder_snapshot("xianmeng-42", conn=conn, transport="http")
    snap2 = fetch_opencoder_snapshot("xianmeng-42", conn=conn, transport="http")
    assert validate_snapshot(snap1) == ()
    assert snap1["ontology_sha256"] == snap2["ontology_sha256"]
    st = snapshot_stats(snap1)
    assert st["entities_total"] >= 100
    assert st["relations_total"] >= 948


def test_ontology_module_pure_functional_and_line_budget() -> None:
    py_files = sorted((SRC_DIR / "dynareason_v2" / "ontology").glob("*.py")) + [Path(__file__)]
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 400, f"{path} exceeds 400 lines"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class in {path}: {classes}"
