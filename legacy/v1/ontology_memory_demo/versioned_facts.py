"""Append-only, deterministic CRUD and snapshots for sparse versioned facts.

All public updates return a result dictionary.  On rejection, ``state`` is the
original state and ``error['code']`` is stable; callers need not catch domain
exceptions.  Operation ids make retries idempotent and optimistic fact versions
(and optionally log revisions) detect conflicts.
"""

try:
    from .versioned_schema import (
        ACTIVE, canonical_json, decode_event_log, decode_records, encode_event_log,
        encode_records, make_fact, records_hash, state_hash,
        validate_expected_version, validate_fact, validate_operation_id,
        validate_optional_time, validate_optional_version,
    )
except ImportError:  # Direct execution from the demo directory.
    from versioned_schema import (
        ACTIVE, canonical_json, decode_event_log, decode_records, encode_event_log,
        encode_records, make_fact, records_hash, state_hash,
        validate_expected_version, validate_fact, validate_operation_id,
        validate_optional_time, validate_optional_version,
    )


def new_fact_state():
    records = {}
    return {
        "events": (), "records": records, "snapshots": {}, "revision": 0,
        "trace": (), "state_hash": state_hash(records, 0),
    }


def _failure(state, code, message):
    return {
        "ok": False, "state": state, "applied": False, "idempotent": False,
        "event": None, "trace": None,
        "error": {"code": code, "message": message},
    }


def _success(state, applied, idempotent=False, event=None, trace=None):
    return {
        "ok": True, "state": state, "applied": applied,
        "idempotent": idempotent, "event": event, "trace": trace, "error": None,
    }


def _record_item(fact_id, record):
    return encode_records({fact_id: record})[0]


def _commit(state, request, records, trace, extra=None, snapshots=None):
    revision = state["revision"] + 1
    trace = dict(trace, sequence=revision, revision=revision, idempotent=False)
    event = {
        "sequence": revision,
        "operation_id": request["operation_id"],
        "operation": request["operation"],
        "request": request,
        "previous_state_hash": state["state_hash"],
        "state_hash": state_hash(records, revision),
        "trace": trace,
    }
    if extra:
        event.update(extra)
    new_state = {
        "events": state["events"] + (event,), "records": records,
        "snapshots": state["snapshots"] if snapshots is None else snapshots,
        "revision": revision, "trace": state["trace"] + (trace,),
        "state_hash": event["state_hash"],
    }
    return _success(new_state, True, event=event, trace=trace)


def _normalize_operation(operation):
    if not isinstance(operation, dict):
        raise ValueError("operation must be a dictionary")
    name = operation.get("operation", operation.get("op"))
    if name not in ("insert", "bulk_insert", "update", "delete", "invalidate", "snapshot", "rollback"):
        raise ValueError("unknown operation")
    snapshot_id = operation.get("snapshot_id")
    default_id = "snapshot:%s" % snapshot_id if name == "snapshot" and snapshot_id else None
    raw_operation_id = operation.get("operation_id", default_id)
    if raw_operation_id is None and default_id is not None:
        raw_operation_id = default_id
    operation_id = validate_operation_id(raw_operation_id)
    expected_revision = operation.get("expected_revision")
    if expected_revision is not None:
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be an integer >= 0")
    request = {
        "operation": name, "operation_id": operation_id,
        "expected_revision": expected_revision,
    }
    if name in ("insert", "update"):
        request["fact"] = validate_fact(operation["fact"])
        request["expected_version"] = validate_expected_version(operation.get("expected_version"))
    elif name == "bulk_insert":
        raw_facts = operation["facts"]
        if not isinstance(raw_facts, (list, tuple)) or not raw_facts:
            raise ValueError("bulk_insert requires a non-empty list of facts")
        request["facts"] = tuple(validate_fact(item) for item in raw_facts)
    elif name in ("delete", "invalidate"):
        request.update({
            "fact_id": validate_operation_id(operation["fact_id"]),
            "expected_version": validate_expected_version(operation.get("expected_version")),
            "version": validate_optional_version(operation.get("version")),
            "valid_time": validate_optional_time(operation.get("valid_time")),
        })
    elif name == "snapshot":
        request["snapshot_id"] = validate_operation_id(snapshot_id)
    else:
        request["snapshot_id"] = validate_operation_id(snapshot_id)
    return request


def _duplicate(state, request):
    for event in reversed(state["events"]):
        if event["operation_id"] == request["operation_id"]:
            if event["request"] != request:
                return _failure(
                    state, "operation_id_conflict",
                    "operation_id was already used for a different request",
                )
            trace = dict(event["trace"], idempotent=True)
            return _success(state, False, True, event=event, trace=trace)
    return None


def _record_for(fact, status=ACTIVE):
    return {
        "status": status, "version": fact["version"],
        "valid_time": fact["valid_time"], "fact": fact,
    }


def apply_operation(state, operation):
    """Apply one operation, or return a deterministic conflict/validation error."""
    try:
        request = _normalize_operation(operation)
    except (KeyError, TypeError, ValueError) as exc:
        return _failure(state, "invalid_operation", str(exc))
    duplicate = _duplicate(state, request)
    if duplicate is not None:
        return duplicate
    if request["expected_revision"] not in (None, state["revision"]):
        return _failure(state, "revision_conflict", "log revision does not match")
    name = request["operation"]
    if name == "snapshot":
        return _apply_snapshot(state, request)
    if name == "rollback":
        return _apply_rollback(state, request)
    if name == "bulk_insert":
        return _apply_bulk_insert(state, request)
    fact_id = request["fact"]["fact_id"] if name in ("insert", "update") else request["fact_id"]
    old = state["records"].get(fact_id)
    expected = request["expected_version"]
    if name == "insert":
        if old is not None:
            code = "version_conflict" if old["status"] == ACTIVE else "invalid_transition"
            return _failure(state, code, "fact already exists or is tombstoned")
        fact = request["fact"]
        if fact["version"] != 1 or expected not in (None, 0):
            return _failure(state, "version_conflict", "insert requires version 1 and expected 0")
        record = _record_for(fact)
    else:
        if old is None:
            return _failure(state, "missing_fact", "fact does not exist")
        if old["status"] == "deleted" or (name == "invalidate" and old["status"] != ACTIVE):
            return _failure(state, "invalid_transition", "operation is invalid for tombstone")
        if expected not in (None, old["version"]):
            return _failure(state, "version_conflict", "expected_version does not match")
        if name == "update":
            fact = request["fact"]
            # A new operation id must always produce a durable event.  In
            # particular, same-content updates still have to increment the
            # fact version; only an exact duplicate request is idempotent.
            if fact["version"] != old["version"] + 1:
                return _failure(state, "version_conflict", "update must increment version by one")
            if fact["valid_time"] < old["valid_time"]:
                return _failure(state, "invalid_transition", "valid_time cannot move backwards")
            record = _record_for(fact)
        else:
            version = request["version"] or old["version"] + 1
            valid_time = request["valid_time"]
            if valid_time is None:
                valid_time = old["valid_time"]
            if version != old["version"] + 1 or valid_time < old["valid_time"]:
                return _failure(state, "invalid_transition", "invalid tombstone version/time")
            record = {
                "status": "deleted" if name == "delete" else "invalidated",
                "version": version, "valid_time": valid_time, "fact": None,
            }
    records = dict(state["records"])
    records[fact_id] = record
    trace = {
        "operation_id": request["operation_id"], "operation": name,
        "fact_id": fact_id, "from_version": None if old is None else old["version"],
        "to_version": record["version"], "status": record["status"],
    }
    return _commit(state, request, records, trace, {
        "fact_id": fact_id, "record": _record_item(fact_id, record),
    })


def _apply_snapshot(state, request):
    snapshot_id = request["snapshot_id"]
    if snapshot_id in state["snapshots"]:
        return _failure(state, "snapshot_conflict", "snapshot_id already exists")
    revision = state["revision"] + 1
    snapshot = {
        "snapshot_id": snapshot_id, "revision": revision,
        "event_index": revision, "records": encode_records(state["records"]),
        "records_hash": records_hash(state["records"]),
    }
    snapshots = dict(state["snapshots"])
    snapshots[snapshot_id] = snapshot
    trace = {
        "operation_id": request["operation_id"], "operation": "snapshot",
        "fact_id": None, "snapshot_id": snapshot_id, "target_revision": revision,
    }
    return _commit(state, request, dict(state["records"]), trace,
                   {"snapshot": snapshot}, snapshots)


def _apply_rollback(state, request):
    snapshot = state["snapshots"].get(request["snapshot_id"])
    if snapshot is None:
        return _failure(state, "missing_snapshot", "snapshot does not exist")
    records = decode_records(snapshot["records"])
    changes = tuple({
        "fact_id": fact_id,
        "from_version": None if fact_id not in state["records"] else state["records"][fact_id]["version"],
        "to_version": None if fact_id not in records else records[fact_id]["version"],
    } for fact_id in sorted(set(state["records"]) | set(records))
       if state["records"].get(fact_id) != records.get(fact_id))
    trace = {
        "operation_id": request["operation_id"], "operation": "rollback",
        "fact_id": None, "snapshot_id": request["snapshot_id"],
        "from_revision": state["revision"], "target_revision": snapshot["revision"],
        "from_version": None, "to_version": None, "changes": changes,
    }
    return _commit(state, request, records, trace, {
        "snapshot_id": request["snapshot_id"],
        "target_revision": snapshot["revision"], "records": snapshot["records"],
    })


def _apply_bulk_insert(state, request):
    records, seen, changes = dict(state["records"]), set(), []
    for fact in request["facts"]:
        fid = fact["fact_id"]
        if fid in seen or fid in records or fact["version"] != 1:
            return _failure(state, "version_conflict", "bulk_insert duplicate or non-v1 fact")
        seen.add(fid)
        records[fid] = _record_for(fact)
        changes.append({"fact_id": fid, "from_version": None, "to_version": 1})
    trace = {"operation_id": request["operation_id"], "operation": "bulk_insert",
             "fact_id": None, "count": len(changes), "changes": tuple(changes)}
    return _commit(state, request, records, trace)


def bulk_insert_facts(state, facts, operation_id, expected_revision=None):
    return apply_operation(state, {"operation": "bulk_insert", "operation_id": operation_id,
                                   "facts": tuple(facts), "expected_revision": expected_revision})


def insert_fact(state, fact, operation_id, expected_version=0, expected_revision=None):
    return apply_operation(state, {
        "operation": "insert", "operation_id": operation_id, "fact": fact,
        "expected_version": expected_version, "expected_revision": expected_revision,
    })


def update_fact(state, fact, operation_id, expected_version=None, expected_revision=None):
    return apply_operation(state, {
        "operation": "update", "operation_id": operation_id, "fact": fact,
        "expected_version": expected_version, "expected_revision": expected_revision,
    })


def _tombstone(state, name, fact_id, operation_id, expected_version, version,
               valid_time, expected_revision):
    return apply_operation(state, {
        "operation": name, "operation_id": operation_id, "fact_id": fact_id,
        "expected_version": expected_version, "version": version,
        "valid_time": valid_time, "expected_revision": expected_revision,
    })


def delete_fact(state, fact_id, operation_id, expected_version=None, version=None,
                valid_time=None, expected_revision=None):
    return _tombstone(state, "delete", fact_id, operation_id, expected_version,
                      version, valid_time, expected_revision)


def invalidate_fact(state, fact_id, operation_id, expected_version=None, version=None,
                    valid_time=None, expected_revision=None):
    return _tombstone(state, "invalidate", fact_id, operation_id, expected_version,
                      version, valid_time, expected_revision)


def create_snapshot(state, snapshot_id, operation_id=None, expected_revision=None):
    return apply_operation(state, {
        "operation": "snapshot", "snapshot_id": snapshot_id,
        "operation_id": operation_id, "expected_revision": expected_revision,
    })


def rollback(state, snapshot_id, operation_id, expected_revision=None):
    return apply_operation(state, {
        "operation": "rollback", "snapshot_id": snapshot_id,
        "operation_id": operation_id, "expected_revision": expected_revision,
    })


def active_facts(state, valid_time=None):
    if valid_time is not None:
        validate_optional_time(valid_time)
    facts = [r["fact"] for _, r in sorted(state["records"].items())
             if r["status"] == ACTIVE]
    if valid_time is not None:
        facts = [fact for fact in facts if fact["valid_time"] <= valid_time]
    return tuple(dict(fact) for fact in facts)


def get_fact(state, fact_id):
    record = state["records"].get(fact_id)
    if record is None or record["status"] != ACTIVE:
        return None
    return dict(record["fact"])


def version_trace(state, fact_id=None):
    return tuple(dict(trace) for trace in state["trace"]
                 if fact_id is None or trace.get("fact_id") == fact_id or
                 any(change["fact_id"] == fact_id for change in trace.get("changes", ())))


def rebuild_state(events, revision=None):
    """Semantically replay requests, then verify every materialized event byte.

    Records, snapshots, rollback changes, and traces are derived again through
    ``apply_operation``.  Consequently a self-consistent-looking materialized
    payload cannot bypass optimistic checks, operation-id reservation, or
    snapshot/rollback transition rules.  JSON arrays and tuples encode alike.
    """
    events = tuple(events)
    if revision is None:
        revision = len(events)
    if type(revision) is not int or not 0 <= revision <= len(events):
        raise ValueError("invalid replay revision")
    state = new_fact_state()
    for event in events[:revision]:
        sequence = state["revision"] + 1
        if not isinstance(event, dict):
            raise ValueError("event must be a dictionary")
        if (type(event.get("sequence")) is not int or
                event.get("sequence") != sequence or
                event.get("previous_state_hash") != state["state_hash"]):
            raise ValueError("broken event hash chain")
        result = apply_operation(state, event.get("request"))
        if not result["ok"]:
            raise ValueError(
                "invalid event request at sequence %d: %s" %
                (sequence, result["error"]["code"])
            )
        if not result["applied"] or result["idempotent"]:
            raise ValueError("duplicate or non-durable event operation_id")
        expected = result["event"]
        if event.get("state_hash") != expected["state_hash"]:
            raise ValueError("event state hash mismatch")
        try:
            identical = canonical_json(event) == canonical_json(expected)
        except (TypeError, ValueError) as exc:
            raise ValueError("event is not canonical JSON-shaped data") from exc
        if not identical:
            raise ValueError("event request, record, snapshot, or trace mismatch")
        state = result["state"]
    return state


def state_at_snapshot(state, snapshot_id):
    snapshot = state["snapshots"].get(snapshot_id)
    if snapshot is None:
        raise ValueError("snapshot does not exist")
    return rebuild_state(state["events"], snapshot["revision"])


__all__ = [
    "make_fact", "new_fact_state", "apply_operation", "bulk_insert_facts", "insert_fact", "update_fact",
    "delete_fact", "invalidate_fact", "create_snapshot", "rollback", "active_facts",
    "get_fact", "version_trace", "rebuild_state", "state_at_snapshot",
    "encode_event_log", "decode_event_log",
]
