"""Typed Rule-KB v2 temporal queries, JSON export, and anti-tamper replay."""

import json

try:
    from .kb_diff import extract_record_refs
    from .kb_schema import ACTIVE, canonical_json
    from .kb_store import apply_kb_operation, bulk_insert_records, new_kb_state
except ImportError:
    from kb_diff import extract_record_refs
    from kb_schema import ACTIVE, canonical_json
    from kb_store import apply_kb_operation, bulk_insert_records, new_kb_state


def _check_time(valid_time):
    if valid_time is not None and (type(valid_time) not in (int, float) or valid_time < 0):
        raise ValueError("valid_time must be >= 0")


def active_records(state, kind=None, valid_time=None):
    """Return sorted active records, optionally filtered by kind and valid_time."""
    _check_time(valid_time)
    out = []
    for rid in sorted(state["entries"]):
        ent = state["entries"][rid]
        if ent["status"] != ACTIVE:
            continue
        rec = ent["record"]
        if kind is not None and rec["kind"] != kind:
            continue
        if valid_time is not None and rec["valid_time"] > valid_time:
            continue
        out.append(rec)
    return tuple(out)


def get_record(state, record_id, valid_time=None):
    """Return one active record if visible at valid_time, else None."""
    _check_time(valid_time)
    ent = state["entries"].get(record_id)
    if ent is None or ent["status"] != ACTIVE:
        return None
    if valid_time is not None and ent["record"]["valid_time"] > valid_time:
        return None
    return ent["record"]


def query_by_entity(state, entity, valid_time=None):
    """Return all active records referencing the given entity."""
    return tuple(
        rec for rec in active_records(state, valid_time=valid_time)
        if entity in extract_record_refs(rec)["entities"]
    )


def encode_kb_log(events):
    return canonical_json(tuple(events))


def decode_kb_log(payload):
    parsed = json.loads(payload)
    if not isinstance(parsed, list):
        raise ValueError("KB event log must be a JSON array")
    return tuple(parsed)


def export_kb_snapshot(state, metadata=None, valid_time=None):
    """Serialize active KB records and authoritative hashes as portable JSON dict."""
    records = active_records(state, valid_time=valid_time)
    return {
        "schema": "typed-rule-kb-v2",
        "revision": state["revision"],
        "records_hash": state["records_hash"],
        "state_hash": state["state_hash"],
        "valid_time_filter": valid_time,
        "record_count": len(records),
        "metadata": dict(metadata or {}),
        "records": list(records),
    }


def load_kb_snapshot(payload, operation_id="load-snapshot"):
    """Load an exported snapshot dict into a fresh KB state via bulk_insert."""
    if payload.get("schema") != "typed-rule-kb-v2":
        raise ValueError("unsupported KB snapshot schema")
    records = payload.get("records", ())
    state = new_kb_state()
    if not records:
        return state
    normalized = [dict(rec, version=1) for rec in records]
    res = bulk_insert_records(state, normalized, operation_id)
    if not res["ok"]:
        raise ValueError("failed to load KB snapshot: %s" % res["error"])
    return res["state"]


def rebuild_kb_state(events, revision=None):
    """Semantically replay every event and verify canonical byte-exact hashes."""
    events = tuple(events)
    if revision is None:
        revision = len(events)
    if type(revision) is not int or not 0 <= revision <= len(events):
        raise ValueError("invalid replay revision")
    state = new_kb_state()
    for event in events[:revision]:
        seq = state["revision"] + 1
        if not isinstance(event, dict):
            raise ValueError("event must be a dict")
        if (event.get("sequence") != seq or
                event.get("previous_state_hash") != state["state_hash"]):
            raise ValueError("broken event hash chain at sequence %d" % seq)
        res = apply_kb_operation(state, event.get("request"))
        if not res["ok"] or not res["applied"] or res["idempotent"]:
            raise ValueError("invalid or duplicate replay event at sequence %d" % seq)
        expected = res["event"]
        if (event.get("state_hash") != expected["state_hash"] or
                event.get("records_hash") != expected["records_hash"] or
                canonical_json(event) != canonical_json(expected)):
            raise ValueError("tampered event payload or hash at sequence %d" % seq)
        state = res["state"]
    return state


def state_at_kb_snapshot(state, snapshot_id):
    snap = state["snapshots"].get(snapshot_id)
    if snap is None:
        raise ValueError("snapshot does not exist")
    return rebuild_kb_state(state["events"], snap["revision"])
