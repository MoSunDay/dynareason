"""Validation and canonical encoding for the versioned fact system.

The wire format is deliberately JSON-shaped.  No timestamps, random ids, or
process-dependent ordering are introduced here, so logs can be reproduced.
"""

import hashlib
import json
import math

FACT_FIELDS = (
    "fact_id", "subject", "relation", "object", "source", "version",
    "valid_time", "confidence",
)
ACTIVE = "active"
STATUSES = (ACTIVE, "deleted", "invalidated")


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("%s must be a non-empty string" % field)
    return value


def _version(value, field="version", allow_zero=False):
    minimum = 0 if allow_zero else 1
    if type(value) is not int or value < minimum:
        raise ValueError("%s must be an integer >= %d" % (field, minimum))
    return value


def _time(value, field="valid_time"):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a finite non-negative number" % field)
    if not math.isfinite(value) or value < 0:
        raise ValueError("%s must be a finite non-negative number" % field)
    return value


def validate_fact(fact):
    """Return a normalized fact, rejecting extra/missing fields and bad values."""
    if not isinstance(fact, dict) or set(fact) != set(FACT_FIELDS):
        raise ValueError("fact must contain exactly: %s" % ", ".join(FACT_FIELDS))
    confidence = fact["confidence"]
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise ValueError("confidence must be a finite number in [0, 1]")
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError("confidence must be a finite number in [0, 1]")
    return {
        "fact_id": _text(fact["fact_id"], "fact_id"),
        "subject": _text(fact["subject"], "subject"),
        "relation": _text(fact["relation"], "relation"),
        "object": _text(fact["object"], "object"),
        "source": _text(fact["source"], "source"),
        "version": _version(fact["version"]),
        "valid_time": _time(fact["valid_time"]),
        "confidence": float(confidence),
    }


def make_fact(fact_id, subject, relation, object, source, version=1,
              valid_time=0, confidence=1.0):
    """Construct a fact without requiring callers to assemble the wire dict."""
    return validate_fact({
        "fact_id": fact_id, "subject": subject, "relation": relation,
        "object": object, "source": source, "version": version,
        "valid_time": valid_time, "confidence": confidence,
    })


def validate_operation_id(value):
    return _text(value, "operation_id")


def validate_expected_version(value):
    if value is None:
        return None
    return _version(value, "expected_version", allow_zero=True)


def validate_optional_version(value):
    return None if value is None else _version(value)


def validate_optional_time(value):
    return None if value is None else _time(value)


def normalize_wire(value):
    """Normalize JSON arrays and in-memory tuples to immutable wire values."""
    if isinstance(value, dict):
        return {key: normalize_wire(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(normalize_wire(item) for item in value)
    return value


def canonical_json(value):
    """Encode JSON-shaped values deterministically, including tuples."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    )


def decode_json(payload):
    """Decode JSON with duplicate/non-finite rejection and tuple normalization."""
    def object_value(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON object key: %s" % key)
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("non-finite JSON number: %s" % value)

    try:
        value = json.loads(
            payload, object_pairs_hook=object_value, parse_constant=invalid_constant,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid canonical JSON: %s" % exc) from exc
    return normalize_wire(value)


def encode_event_log(events):
    """Encode a complete append-only event log for its canonical JSON wire form."""
    if not isinstance(events, (list, tuple)) or not all(
            isinstance(event, dict) for event in events):
        raise ValueError("event log must be a list or tuple of event dictionaries")
    return canonical_json(events)


def decode_event_log(payload):
    """Decode an event log; nested records and rollback traces become tuples."""
    events = decode_json(payload)
    if not isinstance(events, tuple) or not all(isinstance(event, dict) for event in events):
        raise ValueError("event log must be a JSON array of event objects")
    return events


def canonical_hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def encode_records(records):
    """Encode the active view and tombstones in deterministic fact-id order."""
    return tuple({
        "fact_id": fact_id,
        "status": record["status"],
        "version": record["version"],
        "valid_time": record["valid_time"],
        "fact": None if record["fact"] is None else dict(record["fact"]),
    } for fact_id, record in sorted(records.items()))


def decode_records(encoded):
    records = {}
    for item in encoded:
        fact_id = _text(item["fact_id"], "fact_id")
        if fact_id in records or item["status"] not in STATUSES:
            raise ValueError("invalid or duplicate fact record")
        fact = item["fact"]
        if item["status"] == ACTIVE:
            fact = validate_fact(fact)
            if fact["fact_id"] != fact_id:
                raise ValueError("record/fact id mismatch")
            if fact["version"] != item["version"]:
                raise ValueError("record/fact version mismatch")
            if fact["valid_time"] != item["valid_time"]:
                raise ValueError("record/fact valid_time mismatch")
        elif fact is not None:
            raise ValueError("tombstones cannot retain an active fact")
        records[fact_id] = {
            "status": item["status"],
            "version": _version(item["version"]),
            "valid_time": _time(item["valid_time"]),
            "fact": fact,
        }
    return records


def records_hash(records):
    return canonical_hash(encode_records(records))


def state_hash(records, revision):
    return canonical_hash({
        "revision": _version(revision, "revision", allow_zero=True),
        "records": encode_records(records),
    })
