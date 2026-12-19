"""Typed Rule-KB v2 canonical schema, validation, predicate AST, and hashing.

Pure functional module (zero classes). Supports four first-class record kinds:
- entity_attr: typed/unit-bearing numeric, boolean, enum, or string attributes
- relation_edge: weighted/modified directed edges with optional condition AST
- effect_card: structured skill/pet_skill/artifact/medicine/passive mechanics
- global_rule: global tables, piecewise curves, matrices, scalars, and formulas
"""

import hashlib
import json
import math

try:
    from .kb_ast import CMP_OPS, evaluate_predicate_ast, validate_predicate_ast
except ImportError:
    from kb_ast import CMP_OPS, evaluate_predicate_ast, validate_predicate_ast

ACTIVE = "active"
DELETED = "deleted"
INVALIDATED = "invalidated"
RECORD_KINDS = ("entity_attr", "relation_edge", "effect_card", "global_rule")
VALUE_TYPES = ("float", "int", "bool", "enum", "str")
CARD_CATEGORIES = (
    "skill", "pet_skill", "artifact", "medicine",
    "passive", "enlightenment", "trait", "formation",
)
RULE_TYPES = ("piecewise_table", "matrix", "scalar", "formula", "enum_map")
EFFECT_KINDS = (
    "damage", "heal", "shield", "apply_status", "dispel",
    "revive", "modify_attr", "mana", "summon", "custom",
)


def _is_int(value):
    return type(value) is int


def _is_number(value):
    return type(value) in (int, float) and math.isfinite(float(value))


def _norm_number(value):
    if not _is_number(value):
        raise ValueError("expected finite number")
    if type(value) is int:
        return value
    val = float(value)
    return 0.0 if val == 0.0 else val


def _req_str(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("%s must be a non-empty string" % field)
    return value


def _opt_str(value, field, default=""):
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError("%s must be a string" % field)
    return value


def _str_tuple(values, field, allow_empty=True):
    if values is None:
        return ()
    if not isinstance(values, (list, tuple)):
        raise ValueError("%s must be a list or tuple" % field)
    cleaned = sorted({_req_str(item, field) for item in values})
    if not allow_empty and not cleaned:
        raise ValueError("%s cannot be empty" % field)
    return tuple(cleaned)


def _norm_scalar(value, field):
    if value is None or isinstance(value, bool):
        return value
    if _is_number(value):
        return _norm_number(value)
    if isinstance(value, str):
        return value
    raise ValueError("%s must be a JSON scalar" % field)


def _norm_flat_map(mapping, field, allow_list=False):
    if mapping is None:
        return {}
    if not isinstance(mapping, dict):
        raise ValueError("%s must be a dictionary" % field)
    out = {}
    for key in sorted(mapping):
        k = _req_str(key, "%s key" % field)
        val = mapping[key]
        if allow_list and isinstance(val, (list, tuple)):
            out[k] = tuple(_norm_scalar(v, "%s[%s]" % (field, k)) for v in val)
        else:
            out[k] = _norm_scalar(val, "%s[%s]" % (field, k))
    return out


def _validate_entity_attr_payload(payload):
    vtype = payload.get("value_type")
    if vtype not in VALUE_TYPES:
        raise ValueError("invalid entity_attr value_type: %s" % vtype)
    raw = payload.get("value")
    if vtype == "bool":
        if not isinstance(raw, bool):
            raise ValueError("bool entity_attr requires bool value")
        value = raw
    elif vtype == "int":
        if not _is_int(raw):
            raise ValueError("int entity_attr requires int value")
        value = raw
    elif vtype == "float":
        if not _is_number(raw):
            raise ValueError("float entity_attr requires finite numeric value")
        value = _norm_number(float(raw))
    else:
        value = _req_str(raw, "entity_attr.value")
    return {
        "entity": _req_str(payload.get("entity"), "entity_attr.entity"),
        "attr": _req_str(payload.get("attr"), "entity_attr.attr"),
        "value_type": vtype,
        "value": value,
        "unit": _opt_str(payload.get("unit"), "entity_attr.unit", ""),
        "tags": _str_tuple(payload.get("tags"), "entity_attr.tags"),
    }


def _validate_relation_edge_payload(payload):
    return {
        "subject": _req_str(payload.get("subject"), "relation_edge.subject"),
        "relation": _req_str(payload.get("relation"), "relation_edge.relation"),
        "object": _req_str(payload.get("object"), "relation_edge.object"),
        "weight": _norm_number(float(payload.get("weight", 1.0))),
        "modifiers": _norm_flat_map(payload.get("modifiers"), "relation_edge.modifiers"),
        "condition": validate_predicate_ast(payload.get("condition")),
    }


def _validate_effect_item(item):
    if not isinstance(item, dict):
        raise ValueError("effect item must be a dict")
    kind = item.get("kind")
    if kind not in EFFECT_KINDS:
        raise ValueError("unknown effect kind: %s" % kind)
    return {
        "kind": kind,
        "params": _norm_flat_map(item.get("params"), "effect.params", allow_list=True),
    }


def _validate_effect_card_payload(payload):
    category = payload.get("category")
    if category not in CARD_CATEGORIES:
        raise ValueError("unknown effect_card category: %s" % category)
    tf_raw = payload.get("target_filter") or {}
    if not isinstance(tf_raw, dict):
        raise ValueError("effect_card.target_filter must be a dict")
    target_filter = {
        "side": _req_str(tf_raw.get("side", "enemy"), "target_filter.side"),
        "scope": _req_str(tf_raw.get("scope", "single"), "target_filter.scope"),
        "count": int(tf_raw.get("count", 1)),
        "tags": _str_tuple(tf_raw.get("tags"), "target_filter.tags"),
        "exclude_tags": _str_tuple(tf_raw.get("exclude_tags"), "target_filter.exclude_tags"),
    }
    if target_filter["count"] < 0:
        raise ValueError("target_filter.count must be >= 0")
    raw_effects = payload.get("effects", ())
    if not isinstance(raw_effects, (list, tuple)):
        raise ValueError("effect_card.effects must be list or tuple")
    costs_raw = payload.get("costs") or {}
    if not isinstance(costs_raw, dict):
        raise ValueError("effect_card.costs must be dict")
    costs = {
        _req_str(k, "costs key"): _norm_number(float(v))
        for k, v in sorted(costs_raw.items())
    }
    return {
        "card_id": _req_str(payload.get("card_id"), "effect_card.card_id"),
        "owner": _req_str(payload.get("owner"), "effect_card.owner"),
        "category": category,
        "trigger": _req_str(payload.get("trigger", "active"), "effect_card.trigger"),
        "target_filter": target_filter,
        "condition": validate_predicate_ast(payload.get("condition")),
        "primary_multiplier": _norm_number(float(payload.get("primary_multiplier", 1.0))),
        "secondary_multiplier": _norm_number(float(payload.get("secondary_multiplier", 0.0))),
        "effects": tuple(_validate_effect_item(e) for e in raw_effects),
        "costs": costs,
        "restrictions": _norm_flat_map(
            payload.get("restrictions"), "effect_card.restrictions", allow_list=True
        ),
        "tags": _str_tuple(payload.get("tags"), "effect_card.tags"),
    }


def _validate_global_rule_payload(payload):
    rtype = payload.get("rule_type")
    if rtype not in RULE_TYPES:
        raise ValueError("unknown global_rule rule_type: %s" % rtype)
    raw_table = payload.get("table")
    if rtype == "piecewise_table":
        if not isinstance(raw_table, dict):
            raise ValueError("piecewise_table must be dict with breakpoints and values")
        bps = tuple(_norm_number(x) for x in raw_table.get("breakpoints", ()))
        vals = tuple(_norm_number(float(y)) for y in raw_table.get("values", ()))
        if not bps or len(bps) != len(vals):
            raise ValueError("piecewise_table breakpoints/values must be non-empty and equal length")
        table = {"breakpoints": bps, "values": vals}
    elif rtype == "matrix":
        if not isinstance(raw_table, dict) or not raw_table:
            raise ValueError("matrix rule requires non-empty nested dict")
        table = {
            _req_str(r, "matrix row"): {
                _req_str(c, "matrix col"): _norm_number(float(v))
                for c, v in sorted(cols.items())
            }
            for r, cols in sorted(raw_table.items())
            if isinstance(cols, dict)
        }
        if len(table) != len(raw_table):
            raise ValueError("every matrix row must be a dict")
    elif rtype == "scalar":
        table = _norm_number(float(raw_table))
    elif rtype == "formula":
        if not isinstance(raw_table, dict):
            raise ValueError("formula rule requires dict with expr and params")
        table = {
            "expr": _req_str(raw_table.get("expr"), "formula.expr"),
            "params": _norm_flat_map(raw_table.get("params"), "formula.params"),
        }
    else:
        table = _norm_flat_map(raw_table, "enum_map.table", allow_list=True)
    return {
        "rule_id": _req_str(payload.get("rule_id"), "global_rule.rule_id"),
        "rule_type": rtype,
        "scope": _req_str(payload.get("scope"), "global_rule.scope"),
        "table": table,
        "description": _opt_str(payload.get("description"), "global_rule.description", ""),
    }


_PAYLOAD_VALIDATORS = {
    "entity_attr": _validate_entity_attr_payload,
    "relation_edge": _validate_relation_edge_payload,
    "effect_card": _validate_effect_card_payload,
    "global_rule": _validate_global_rule_payload,
}


def validate_record(record):
    """Validate and canonicalize a Typed Rule-KB v2 record."""
    if not isinstance(record, dict):
        raise ValueError("record must be a dict")
    kind = record.get("kind")
    if kind not in _PAYLOAD_VALIDATORS:
        raise ValueError("unknown record kind: %s" % kind)
    version = record.get("version", 1)
    if not _is_int(version) or version < 1:
        raise ValueError("version must be an integer >= 1")
    valid_time = _norm_number(record.get("valid_time", 0))
    if valid_time < 0:
        raise ValueError("valid_time must be >= 0")
    confidence = _norm_number(float(record.get("confidence", 1.0)))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be in [0, 1]")
    payload = record.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("record payload must be a dict")
    return {
        "record_id": _req_str(record.get("record_id"), "record_id"),
        "kind": kind,
        "source": _req_str(record.get("source"), "source"),
        "version": version,
        "valid_time": valid_time,
        "confidence": confidence,
        "payload": _PAYLOAD_VALIDATORS[kind](payload),
    }


def make_entity_attr(record_id, entity, attr, value, value_type="float", unit="",
                     tags=(), source="kb", version=1, valid_time=0, confidence=1.0):
    return validate_record({
        "record_id": record_id, "kind": "entity_attr", "source": source,
        "version": version, "valid_time": valid_time, "confidence": confidence,
        "payload": {
            "entity": entity, "attr": attr, "value_type": value_type,
            "value": value, "unit": unit, "tags": tags,
        },
    })


def make_relation_edge(record_id, subject, relation, obj, weight=1.0, modifiers=None,
                       condition=None, source="kb", version=1, valid_time=0, confidence=1.0):
    return validate_record({
        "record_id": record_id, "kind": "relation_edge", "source": source,
        "version": version, "valid_time": valid_time, "confidence": confidence,
        "payload": {
            "subject": subject, "relation": relation, "object": obj,
            "weight": weight, "modifiers": modifiers or {}, "condition": condition,
        },
    })


def make_effect_card(record_id, card_id, owner, category, trigger="active",
                     target_filter=None, condition=None, primary_multiplier=1.0,
                     secondary_multiplier=0.0, effects=(), costs=None,
                     restrictions=None, tags=(), source="kb", version=1,
                     valid_time=0, confidence=1.0):
    return validate_record({
        "record_id": record_id, "kind": "effect_card", "source": source,
        "version": version, "valid_time": valid_time, "confidence": confidence,
        "payload": {
            "card_id": card_id, "owner": owner, "category": category,
            "trigger": trigger, "target_filter": target_filter or {},
            "condition": condition, "primary_multiplier": primary_multiplier,
            "secondary_multiplier": secondary_multiplier, "effects": effects,
            "costs": costs or {}, "restrictions": restrictions or {}, "tags": tags,
        },
    })


def make_global_rule(record_id, rule_id, rule_type, scope, table, description="",
                     source="kb", version=1, valid_time=0, confidence=1.0):
    return validate_record({
        "record_id": record_id, "kind": "global_rule", "source": source,
        "version": version, "valid_time": valid_time, "confidence": confidence,
        "payload": {
            "rule_id": rule_id, "rule_type": rule_type, "scope": scope,
            "table": table, "description": description,
        },
    })


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def leaf_entry_hash(record_id, entry):
    return canonical_hash({
        "record_id": record_id, "status": entry["status"],
        "version": entry["version"], "valid_time": entry["valid_time"],
        "record": entry["record"],
    })


def records_hash_from_leaves(leaf_hashes):
    return canonical_hash(sorted(leaf_hashes.items()))


def kb_state_hash(leaf_hashes, revision):
    return canonical_hash({
        "schema": "typed-rule-kb-v2",
        "revision": int(revision),
        "records_hash": records_hash_from_leaves(leaf_hashes),
    })
