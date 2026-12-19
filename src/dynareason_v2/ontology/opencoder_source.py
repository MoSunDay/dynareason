"""Read-only OpenCoder Ontology snapshot ingestor supporting HTTP API and CLI transports (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping

from dynareason_v2.ontology.schema import (
    make_action_spec,
    make_aspect,
    make_attribute_def,
    make_entity,
    make_entity_type,
    make_relation,
    make_relation_type,
    make_rule_clause,
    make_snapshot,
    snapshot_stats,
    validate_snapshot,
)


def resolve_connection(
    *,
    server: str | None = None,
    no_auth: bool = False,
    token: str | None = None,
    token_file: str | None = None,
) -> dict[str, Any]:
    url = (server or os.environ.get("OPENCODER_SERVER_URL", "")).strip().rstrip("/")
    if not url:
        raise ValueError("OpenCoder server URL required via --server or OPENCODER_SERVER_URL")
    resolved_token = ""
    if not no_auth:
        if token_file:
            resolved_token = Path(token_file).read_text(encoding="utf-8").strip()
        elif token:
            resolved_token = token.strip()
        else:
            resolved_token = os.environ.get("OPENCODER_SERVER_TOKEN", "").strip()
    return {
        "server": url,
        "no_auth": bool(no_auth),
        "token": resolved_token,
        "token_file": token_file,
    }


def _http_get_bytes(conn: Mapping[str, Any], api_path: str, timeout: float = 30.0) -> bytes:
    url = f"{conn['server']}{api_path}"
    headers = {"Accept": "application/json, text/plain;q=0.9"}
    if not conn.get("no_auth") and conn.get("token"):
        headers["Authorization"] = f"Bearer {conn['token']}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return resp.read()


def default_http_json(conn: Mapping[str, Any], api_path: str) -> Any:
    raw = _http_get_bytes(conn, api_path)
    return json.loads(raw.decode("utf-8")) if raw else {}


def default_http_text(conn: Mapping[str, Any], api_path: str) -> str:
    return _http_get_bytes(conn, api_path).decode("utf-8", errors="replace")


def default_cli_json(conn: Mapping[str, Any], env_key: str, args: list[str]) -> Any:
    cmd = ["opencoder-cli", "--server", str(conn["server"])]
    if conn.get("no_auth"):
        cmd.append("--no-auth")
    elif conn.get("token_file"):
        cmd.extend(["--token-file", str(conn["token_file"])])
    elif conn.get("token"):
        cmd.extend(["--token", str(conn["token"])])
    cmd.extend(["ontology", "--env", env_key] + args)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"opencoder-cli ontology failed ({proc.returncode}): {detail}")
    out = proc.stdout.strip()
    return json.loads(out) if out else {}


def _extract_items(resp: Any) -> list[dict[str, Any]]:
    if isinstance(resp, list):
        return [dict(x) for x in resp]
    if isinstance(resp, Mapping):
        return [dict(x) for x in resp.get("items", ())]
    return []


def _parse_text_content(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, Mapping) and isinstance(obj.get("content"), str):
                return obj["content"]
        except json.JSONDecodeError:
            pass
    return raw


def _build_entity_and_rules(
    raw_entity: Mapping[str, Any],
    detail: Mapping[str, Any] | None,
    attr_key_by_id: Mapping[str, str],
    et_key_by_id: Mapping[str, str],
    text_loader: Callable[[str, str, int], str] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    eid = str(raw_entity["id"])
    et_id = str(raw_entity["entity_type_id"])
    et_key = et_key_by_id.get(et_id, "")
    attrs: dict[str, Any] = {}
    text_revs: dict[str, Any] = {}
    clauses: list[dict[str, Any]] = []

    if detail:
        local_keys = dict(attr_key_by_id)
        for adef in detail.get("attribute_definitions", ()):
            local_keys[str(adef["id"])] = str(adef["attribute_key"])

        for sa in detail.get("structured_attributes", ()):
            aid = str(sa.get("attribute_definition_id", ""))
            akey = local_keys.get(aid, aid)
            attrs[akey] = {
                "attribute_definition_id": aid,
                "kind": str(sa.get("kind", "json")),
                "value": sa.get("value"),
                "revision": int(sa.get("revision", 1)),
                "is_deleted": bool(sa.get("is_deleted", False)),
            }

        for ta in detail.get("text_attributes", ()):
            cur = ta.get("current") if isinstance(ta, Mapping) and isinstance(ta.get("current"), Mapping) else ta
            if not isinstance(cur, Mapping):
                continue
            aid = str(cur.get("attribute_definition_id", ""))
            akey = local_keys.get(aid, aid)
            rev = int(cur.get("revision", 1))
            deleted = bool(cur.get("is_deleted", False))
            content = ""
            if text_loader and not deleted and aid:
                content = text_loader(eid, aid, rev)
            text_revs[akey] = {
                "attribute_definition_id": aid,
                "revision": rev,
                "format": str(cur.get("format", "md")),
                "content": content,
                "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest() if content else "",
                "is_deleted": deleted,
            }

        constants_val = attrs.get("constants_json", {}).get("value")
        spec_entry = text_revs.get("spec_md")
        if et_key == "domain_rule" or spec_entry is not None or isinstance(constants_val, Mapping):
            clauses.append(
                make_rule_clause(
                    id=f"rule:{eid}",
                    entity_id=eid,
                    source_key="spec_md" if spec_entry else "constants_json",
                    text=(spec_entry or {}).get("content", "") or str(raw_entity.get("description", "")),
                    constants=constants_val if isinstance(constants_val, Mapping) else {},
                    is_deleted=bool(raw_entity.get("is_deleted", False)),
                    revision=int(raw_entity.get("revision", 1)),
                )
            )

    entity = make_entity(
        id=eid,
        entity_type_id=et_id,
        type_key=et_key,
        name=str(raw_entity.get("name", "")),
        description=str(raw_entity.get("description", "")),
        data_level=str(raw_entity.get("data_level", "draft")),
        is_deleted=bool(raw_entity.get("is_deleted", False)),
        revision=int(raw_entity.get("revision", 1)),
        attributes=attrs,
        text_revisions=text_revs,
    )
    return entity, clauses


def fetch_opencoder_snapshot(
    env_key: str,
    *,
    conn: Mapping[str, Any] | None = None,
    transport: str = "http",
    include_details: bool = True,
    fetch_text_content: bool = True,
    page_size: int = 500,
    http_json: Callable[[Mapping[str, Any], str], Any] = default_http_json,
    http_text: Callable[[Mapping[str, Any], str], str] = default_http_text,
    cli_json: Callable[[Mapping[str, Any], str, list[str]], Any] = default_cli_json,
) -> dict[str, Any]:
    if transport not in ("http", "cli"):
        raise ValueError(f"Unsupported transport: {transport}")
    cfg = dict(conn) if conn is not None else resolve_connection()
    env_q = urllib.parse.quote(env_key, safe="")
    base = f"/api/ontology/envs/{env_q}"

    def get_list(kind: str, extra: str = "") -> list[dict[str, Any]]:
        if transport == "http":
            return _extract_items(http_json(cfg, f"{base}/{kind}?include_deleted=true{extra}"))
        cli_map = {
            "entity-types": ["entity-types", "list", "--include-deleted"],
            "relationship-types": ["relationship-types", "list", "--include-deleted"],
            "relationships": ["relationships", "list", "--include-deleted"],
            "graph-aspects": ["aspects", "list", "--include-deleted"],
        }
        return _extract_items(cli_json(cfg, env_key, cli_map[kind]))

    raw_ets = get_list("entity-types")
    raw_rts = get_list("relationship-types")
    raw_aspects = get_list("graph-aspects")
    raw_rels = get_list("relationships")

    raw_attrs: list[dict[str, Any]] = []
    raw_actions: list[dict[str, Any]] = []
    for et in raw_ets:
        tid = str(et["id"])
        tid_q = urllib.parse.quote(tid, safe="")
        if transport == "http":
            raw_attrs.extend(_extract_items(http_json(cfg, f"{base}/entity-types/{tid_q}/attributes?include_deleted=true")))
            raw_actions.extend(_extract_items(http_json(cfg, f"{base}/entity-types/{tid_q}/actions?include_deleted=true")))
        else:
            raw_attrs.extend(_extract_items(cli_json(cfg, env_key, ["attributes", "list", tid, "--include-deleted"])))
            raw_actions.extend(_extract_items(cli_json(cfg, env_key, ["actions", "list", tid, "--include-deleted"])))
    raw_attrs = list({str(x["id"]): x for x in raw_attrs}.values())
    raw_actions = list({str(x["id"]): x for x in raw_actions}.values())

    raw_entities: list[dict[str, Any]] = []
    offset = 0
    while True:
        if transport == "http":
            page = _extract_items(http_json(cfg, f"{base}/entities?include_deleted=true&offset={offset}&limit={page_size}"))
        else:
            page = _extract_items(cli_json(cfg, env_key, ["entities", "list", "--include-deleted", "--offset", str(offset), "--limit", str(page_size)]))
        raw_entities.extend(page)
        if len(page) < page_size:
            break
        offset += page_size

    et_key_by_id = {str(x["id"]): str(x.get("type_key", "")) for x in raw_ets}
    attr_key_by_id = {str(x["id"]): str(x.get("attribute_key", "")) for x in raw_attrs}

    def load_text(eid: str, aid: str, rev: int) -> str:
        if transport == "http":
            path = f"{base}/entities/{urllib.parse.quote(eid, safe='')}/attributes/{urllib.parse.quote(aid, safe='')}/text/{rev}"
            return _parse_text_content(http_text(cfg, path))
        resp = cli_json(cfg, env_key, ["entities", "text-get", eid, aid, str(rev)])
        return str(resp.get("content", "")) if isinstance(resp, Mapping) else str(resp)

    text_loader = load_text if fetch_text_content else None
    entities: list[dict[str, Any]] = []
    rule_clauses: list[dict[str, Any]] = []
    for raw_e in raw_entities:
        detail: Mapping[str, Any] | None = None
        if include_details:
            eid = str(raw_e["id"])
            if transport == "http":
                detail = http_json(cfg, f"{base}/entities/{urllib.parse.quote(eid, safe='')}")
            else:
                detail = cli_json(cfg, env_key, ["entities", "get", eid])
        ent, clauses = _build_entity_and_rules(raw_e, detail, attr_key_by_id, et_key_by_id, text_loader)
        entities.append(ent)
        rule_clauses.extend(clauses)

    snap = make_snapshot(
        env_key=env_key,
        source=f"opencoder:{transport}",
        entity_types=[
            make_entity_type(
                id=x["id"], type_key=x["type_key"], name=x.get("name", ""),
                description=x.get("description", ""), is_system=x.get("is_system", False),
                is_deleted=x.get("is_deleted", False), revision=x.get("revision", 1),
            )
            for x in raw_ets
        ],
        relation_types=[
            make_relation_type(
                id=x["id"], type_key=x["type_key"], name=x.get("name", ""),
                description=x.get("description", ""),
                source_entity_type_id=x.get("source_entity_type_id"),
                target_entity_type_ids=x.get("target_entity_type_ids") or (),
                is_directory_membership=x.get("is_directory_membership", False),
                is_system=x.get("is_system", False), is_deleted=x.get("is_deleted", False),
                revision=x.get("revision", 1),
            )
            for x in raw_rts
        ],
        attribute_defs=[
            make_attribute_def(
                id=x["id"], entity_type_id=x["entity_type_id"], attribute_key=x["attribute_key"],
                name=x.get("name", ""), kind=x.get("kind", "string"),
                storage_mode=x.get("storage_mode", "sql"), description=x.get("description", ""),
                required=x.get("required", False), is_deleted=x.get("is_deleted", False),
                revision=x.get("revision", 1),
            )
            for x in raw_attrs
        ],
        actions=[
            make_action_spec(
                id=x["id"], entity_type_id=x["entity_type_id"],
                action_key=x.get("action_key", x.get("key", x["id"])),
                name=x.get("name", ""), description=x.get("description", ""),
                is_deleted=x.get("is_deleted", False), revision=x.get("revision", 1),
            )
            for x in raw_actions
        ],
        entities=entities,
        relations=[
            make_relation(
                id=x["id"], relationship_type_id=x["relationship_type_id"],
                source_entity_id=x["source_entity_id"], target_entity_id=x["target_entity_id"],
                description=x.get("description", ""), is_pinned=x.get("is_pinned", False),
                is_deleted=x.get("is_deleted", False), revision=x.get("revision", 1),
            )
            for x in raw_rels
        ],
        aspects=[
            make_aspect(
                id=x["id"], aspect_key=x["aspect_key"], name=x.get("name", ""),
                description=x.get("description", ""),
                default_center_ids=x.get("default_center_ids") or (),
                default_upstream_depth=x.get("default_upstream_depth", 1),
                default_downstream_depth=x.get("default_downstream_depth", 2),
                is_deleted=x.get("is_deleted", False), revision=x.get("revision", 1),
            )
            for x in raw_aspects
        ],
        rule_clauses=rule_clauses,
    )
    errs = validate_snapshot(snap)
    if errs:
        raise ValueError(f"Fetched OpenCoder snapshot failed validation: {errs[:5]}")
    return snap


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch read-only OpenCoder Ontology snapshot")
    parser.add_argument("--env", required=True, help="OpenCoder Ontology env_key")
    parser.add_argument("--server", default=None, help="OpenCoder server URL (or OPENCODER_SERVER_URL)")
    parser.add_argument("--no-auth", action="store_true")
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--transport", default="http", choices=("http", "cli"))
    parser.add_argument("--no-details", action="store_true")
    parser.add_argument("--out", default=None, help="Optional JSON output file")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    conn = resolve_connection(server=args.server, no_auth=args.no_auth, token_file=args.token_file)
    snap = fetch_opencoder_snapshot(
        args.env, conn=conn, transport=args.transport, include_details=not args.no_details,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(snap, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(snapshot_stats(snap), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
