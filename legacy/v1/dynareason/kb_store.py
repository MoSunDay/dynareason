"""Append-only deterministic store for Typed Rule-KB v2.

Pure functional module (zero classes). Preserves all M2 invariants:
- Idempotent retries via operation_id (conflict on payload mismatch)
- Optimistic concurrency control via expected_version and expected_revision
- Atomic Overlay Patch stacking with exact incremental affected-set diffing
- Named immutable snapshots, rollback, valid_time filtering, and anti-tamper replay
- Two-level per-record leaf SHA-256 hashing for O(|changed|) incremental updates
"""

try:
    from .kb_diff import diff_subset, validate_overlay_patch
    from .kb_schema import (
        ACTIVE, DELETED, INVALIDATED, canonical_json, kb_state_hash,
        leaf_entry_hash, records_hash_from_leaves, validate_record,
    )
except ImportError:
    from kb_diff import diff_subset, validate_overlay_patch
    from kb_schema import (
        ACTIVE, DELETED, INVALIDATED, canonical_json, kb_state_hash,
        leaf_entry_hash, records_hash_from_leaves, validate_record,
    )

_OPS = (
    "insert", "bulk_insert", "update", "delete",
    "invalidate", "apply_overlay", "snapshot", "rollback",
)


def new_kb_state():
    """Create an empty Typed Rule-KB v2 state."""
    return {
        "events": (),
        "entries": {},
        "leaf_hashes": {},
        "op_index": {},
        "snapshots": {},
        "revision": 0,
        "trace": (),
        "records_hash": records_hash_from_leaves({}),
        "state_hash": kb_state_hash({}, 0),
    }


def _failure(state, code, message):
    return {
        "ok": False, "state": state, "applied": False, "idempotent": False,
        "event": None, "trace": None, "diff": None,
        "error": {"code": code, "message": message},
    }


def _success(state, applied, idempotent=False, event=None, trace=None, diff=None):
    return {
        "ok": True, "state": state, "applied": applied, "idempotent": idempotent,
        "event": event, "trace": trace, "diff": diff, "error": None,
    }


def _entry_for(record, status=ACTIVE):
    return {
        "status": status,
        "version": record["version"],
        "valid_time": record["valid_time"],
        "record": record,
    }


def _val_opt_int(val, field, min_val=0):
    if val is None:
        return None
    if type(val) is not int or val < min_val:
        raise ValueError("%s must be int >= %d" % (field, min_val))
    return val


def _val_op_id(val, field="operation_id"):
    if not isinstance(val, str) or not val.strip():
        raise ValueError("%s must be a non-empty string" % field)
    return val


def _val_opt_time(val):
    if val is None:
        return None
    if type(val) not in (int, float) or val < 0:
        raise ValueError("valid_time must be >= 0")
    return 0.0 if (type(val) is float and val == 0.0) else val


def _normalize_operation(operation):
    if not isinstance(operation, dict):
        raise ValueError("operation must be a dict")
    name = operation.get("operation", operation.get("op"))
    if name not in _OPS:
        raise ValueError("unknown operation: %s" % name)
    snap_id = operation.get("snapshot_id")
    default_id = "snapshot:%s" % snap_id if name == "snapshot" and snap_id else None
    op_id = _val_op_id(operation.get("operation_id") or default_id)
    req = {
        "operation": name,
        "operation_id": op_id,
        "expected_revision": _val_opt_int(operation.get("expected_revision"), "expected_revision", 0),
    }
    if name in ("insert", "update"):
        req["record"] = validate_record(operation["record"])
        req["expected_version"] = _val_opt_int(operation.get("expected_version"), "expected_version", 0)
    elif name == "bulk_insert":
        raw = operation.get("records")
        if not isinstance(raw, (list, tuple)) or not raw:
            raise ValueError("bulk_insert requires non-empty records")
        req["records"] = tuple(validate_record(r) for r in raw)
    elif name in ("delete", "invalidate"):
        req["record_id"] = _val_op_id(operation.get("record_id"), "record_id")
        req["expected_version"] = _val_opt_int(operation.get("expected_version"), "expected_version", 0)
        req["version"] = _val_opt_int(operation.get("version"), "version", 1)
        req["valid_time"] = _val_opt_time(operation.get("valid_time"))
    elif name == "apply_overlay":
        req["patch"] = validate_overlay_patch(operation["patch"])
    else:
        req["snapshot_id"] = _val_op_id(snap_id, "snapshot_id")
    return req


def _check_duplicate(state, req):
    idx = state["op_index"].get(req["operation_id"])
    if idx is None:
        return None
    event = state["events"][idx]
    if canonical_json(event["request"]) != canonical_json(req):
        return _failure(state, "operation_id_conflict", "operation_id reused with different request")
    trace = dict(event["trace"], idempotent=True)
    return _success(state, False, True, event=event, trace=trace, diff=event["diff"])


def _commit(state, req, entries, leaf_hashes, changed_ids, trace, snapshots=None, extra=None):
    revision = state["revision"] + 1
    diff = diff_subset(state["entries"], entries, changed_ids)
    rec_hash = records_hash_from_leaves(leaf_hashes)
    st_hash = kb_state_hash(leaf_hashes, revision)
    trace = dict(trace, sequence=revision, revision=revision, idempotent=False)
    event = {
        "sequence": revision,
        "operation_id": req["operation_id"],
        "operation": req["operation"],
        "request": req,
        "previous_state_hash": state["state_hash"],
        "records_hash": rec_hash,
        "state_hash": st_hash,
        "trace": trace,
        "diff": diff,
    }
    if extra:
        event.update(extra)
    op_index = dict(state["op_index"])
    op_index[req["operation_id"]] = len(state["events"])
    new_state = {
        "events": state["events"] + (event,),
        "entries": entries,
        "leaf_hashes": leaf_hashes,
        "op_index": op_index,
        "snapshots": state["snapshots"] if snapshots is None else snapshots,
        "revision": revision,
        "trace": state["trace"] + (trace,),
        "records_hash": rec_hash,
        "state_hash": st_hash,
    }
    return _success(new_state, True, event=event, trace=trace, diff=diff)


def _apply_bulk_insert(state, req):
    entries = dict(state["entries"])
    leaves = dict(state["leaf_hashes"])
    changed = []
    for rec in req["records"]:
        rid = rec["record_id"]
        if rid in entries or rec["version"] != 1:
            return _failure(state, "version_conflict", "bulk_insert duplicate or non-v1: %s" % rid)
        ent = _entry_for(rec)
        entries[rid] = ent
        leaves[rid] = leaf_entry_hash(rid, ent)
        changed.append(rid)
    trace = {"operation_id": req["operation_id"], "operation": "bulk_insert", "count": len(changed)}
    return _commit(state, req, entries, leaves, changed, trace)


def _apply_overlay(state, req):
    patch = req["patch"]
    entries = dict(state["entries"])
    leaves = dict(state["leaf_hashes"])
    changed = []
    for op in patch["ops"]:
        action = op["action"]
        if action in ("upsert", "insert", "update"):
            rec = dict(op["record"])
            rid = rec["record_id"]
            old = entries.get(rid)
            if action == "insert" and old is not None:
                return _failure(state, "version_conflict", "overlay insert exists: %s" % rid)
            if action == "update" and (old is None or old["status"] == DELETED):
                return _failure(state, "missing_fact", "overlay update missing: %s" % rid)
            if old is not None and old["status"] == DELETED:
                return _failure(state, "invalid_transition", "cannot upsert deleted record: %s" % rid)
            if old is None:
                rec["version"] = 1
            else:
                if rec["valid_time"] < old["valid_time"]:
                    return _failure(state, "invalid_transition", "overlay valid_time moved backwards")
                rec["version"] = old["version"] + 1
            ent = _entry_for(rec)
            entries[rid] = ent
            leaves[rid] = leaf_entry_hash(rid, ent)
            changed.append(rid)
        else:
            rid = op["record_id"]
            old = entries.get(rid)
            if old is None:
                return _failure(state, "missing_fact", "overlay %s missing: %s" % (action, rid))
            if old["status"] == DELETED or (action == "invalidate" and old["status"] != ACTIVE):
                return _failure(state, "invalid_transition", "invalid overlay tombstone: %s" % rid)
            vt = old["valid_time"] if op["valid_time"] is None else op["valid_time"]
            if vt < old["valid_time"]:
                return _failure(state, "invalid_transition", "overlay valid_time moved backwards")
            ent = {
                "status": DELETED if action == "delete" else INVALIDATED,
                "version": old["version"] + 1, "valid_time": vt, "record": None,
            }
            entries[rid] = ent
            leaves[rid] = leaf_entry_hash(rid, ent)
            changed.append(rid)
    trace = {
        "operation_id": req["operation_id"], "operation": "apply_overlay",
        "patch_id": patch["patch_id"], "count": len(changed),
    }
    return _commit(state, req, entries, leaves, changed, trace)


def _apply_snapshot(state, req):
    sid = req["snapshot_id"]
    if sid in state["snapshots"]:
        return _failure(state, "snapshot_conflict", "snapshot_id already exists")
    rev = state["revision"] + 1
    snap = {
        "snapshot_id": sid, "revision": rev,
        "records_hash": state["records_hash"],
        "entries": dict(state["entries"]),
        "leaf_hashes": dict(state["leaf_hashes"]),
    }
    snaps = dict(state["snapshots"])
    snaps[sid] = snap
    trace = {
        "operation_id": req["operation_id"], "operation": "snapshot",
        "snapshot_id": sid, "target_revision": rev,
    }
    return _commit(
        state, req, state["entries"], state["leaf_hashes"], (), trace,
        snapshots=snaps, extra={"snapshot_id": sid, "snapshot_records_hash": snap["records_hash"]},
    )


def _apply_rollback(state, req):
    snap = state["snapshots"].get(req["snapshot_id"])
    if snap is None:
        return _failure(state, "missing_snapshot", "snapshot does not exist")
    target_entries = dict(snap["entries"])
    target_leaves = dict(snap["leaf_hashes"])
    changed = [
        rid for rid in (set(state["leaf_hashes"]) | set(target_leaves))
        if state["leaf_hashes"].get(rid) != target_leaves.get(rid)
    ]
    trace = {
        "operation_id": req["operation_id"], "operation": "rollback",
        "snapshot_id": req["snapshot_id"],
        "from_revision": state["revision"], "target_revision": snap["revision"],
    }
    return _commit(
        state, req, target_entries, target_leaves, changed, trace,
        extra={"snapshot_id": req["snapshot_id"], "target_revision": snap["revision"]},
    )


def apply_kb_operation(state, operation):
    """Apply one Typed Rule-KB v2 operation with full validation and audit."""
    try:
        req = _normalize_operation(operation)
    except (KeyError, TypeError, ValueError) as exc:
        return _failure(state, "invalid_operation", str(exc))
    dup = _check_duplicate(state, req)
    if dup is not None:
        return dup
    if req["expected_revision"] not in (None, state["revision"]):
        return _failure(state, "revision_conflict", "log revision does not match")
    name = req["operation"]
    if name == "bulk_insert":
        return _apply_bulk_insert(state, req)
    if name == "apply_overlay":
        return _apply_overlay(state, req)
    if name == "snapshot":
        return _apply_snapshot(state, req)
    if name == "rollback":
        return _apply_rollback(state, req)
    rid = req["record"]["record_id"] if name in ("insert", "update") else req["record_id"]
    old = state["entries"].get(rid)
    expected = req["expected_version"]
    if name == "insert":
        if old is not None:
            code = "version_conflict" if old["status"] == ACTIVE else "invalid_transition"
            return _failure(state, code, "record already exists or is tombstoned")
        if req["record"]["version"] != 1 or expected not in (None, 0):
            return _failure(state, "version_conflict", "insert requires version 1 and expected 0")
        ent = _entry_for(req["record"])
    else:
        if old is None:
            return _failure(state, "missing_fact", "record does not exist")
        if old["status"] == DELETED or (name == "invalidate" and old["status"] != ACTIVE):
            return _failure(state, "invalid_transition", "operation invalid for tombstone")
        if expected not in (None, old["version"]):
            return _failure(state, "version_conflict", "expected_version does not match")
        if name == "update":
            rec = req["record"]
            if rec["version"] != old["version"] + 1:
                return _failure(state, "version_conflict", "update must increment version by one")
            if rec["valid_time"] < old["valid_time"]:
                return _failure(state, "invalid_transition", "valid_time cannot move backwards")
            ent = _entry_for(rec)
        else:
            ver = req["version"] or old["version"] + 1
            vt = old["valid_time"] if req["valid_time"] is None else req["valid_time"]
            if ver != old["version"] + 1 or vt < old["valid_time"]:
                return _failure(state, "invalid_transition", "invalid tombstone version/time")
            ent = {
                "status": DELETED if name == "delete" else INVALIDATED,
                "version": ver, "valid_time": vt, "record": None,
            }
    entries = dict(state["entries"])
    leaves = dict(state["leaf_hashes"])
    entries[rid] = ent
    leaves[rid] = leaf_entry_hash(rid, ent)
    trace = {
        "operation_id": req["operation_id"], "operation": name, "record_id": rid,
        "from_version": None if old is None else old["version"],
        "to_version": ent["version"], "status": ent["status"],
    }
    return _commit(state, req, entries, leaves, (rid,), trace)


def insert_record(state, record, operation_id, expected_version=0, expected_revision=None):
    return apply_kb_operation(state, {"operation": "insert", "operation_id": operation_id,
                                      "record": record, "expected_version": expected_version,
                                      "expected_revision": expected_revision})


def bulk_insert_records(state, records, operation_id, expected_revision=None):
    return apply_kb_operation(state, {"operation": "bulk_insert", "operation_id": operation_id,
                                      "records": tuple(records), "expected_revision": expected_revision})


def update_record(state, record, operation_id, expected_version=None, expected_revision=None):
    return apply_kb_operation(state, {"operation": "update", "operation_id": operation_id,
                                      "record": record, "expected_version": expected_version,
                                      "expected_revision": expected_revision})


def delete_record(state, record_id, operation_id, expected_version=None,
                  version=None, valid_time=None, expected_revision=None):
    return apply_kb_operation(state, {"operation": "delete", "operation_id": operation_id,
                                      "record_id": record_id, "expected_version": expected_version,
                                      "version": version, "valid_time": valid_time,
                                      "expected_revision": expected_revision})


def invalidate_record(state, record_id, operation_id, expected_version=None,
                      version=None, valid_time=None, expected_revision=None):
    return apply_kb_operation(state, {"operation": "invalidate", "operation_id": operation_id,
                                      "record_id": record_id, "expected_version": expected_version,
                                      "version": version, "valid_time": valid_time,
                                      "expected_revision": expected_revision})


def apply_overlay_patch(state, patch, operation_id, expected_revision=None):
    return apply_kb_operation(state, {"operation": "apply_overlay", "operation_id": operation_id,
                                      "patch": patch, "expected_revision": expected_revision})


def create_kb_snapshot(state, snapshot_id, operation_id=None, expected_revision=None):
    return apply_kb_operation(state, {"operation": "snapshot", "snapshot_id": snapshot_id,
                                      "operation_id": operation_id, "expected_revision": expected_revision})


def rollback_kb(state, snapshot_id, operation_id, expected_revision=None):
    return apply_kb_operation(state, {"operation": "rollback", "snapshot_id": snapshot_id,
                                      "operation_id": operation_id, "expected_revision": expected_revision})
