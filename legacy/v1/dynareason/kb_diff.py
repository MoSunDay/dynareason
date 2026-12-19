"""Incremental impact tracking, structured diffing, and Overlay Patch helpers.

Pure functional module (zero classes). Computes exact affected sets:
  affected_entities, affected_rules, affected_cards, affected_relations
so downstream dynamic-weight compilers and caches invalidate only touched slices.
"""

try:
    from .kb_ast import extract_ast_refs
    from .kb_schema import ACTIVE, canonical_hash, validate_record
except ImportError:
    from kb_ast import extract_ast_refs
    from kb_schema import ACTIVE, canonical_hash, validate_record


def extract_record_refs(record):
    """Return exact (entities, rules, cards, relations) touched by one record."""
    if record is None:
        return {"entities": (), "rules": (), "cards": (), "relations": ()}
    kind = record["kind"]
    payload = record["payload"]
    entities, rules, cards, relations = set(), set(), set(), set()
    if kind == "entity_attr":
        entities.add(payload["entity"])
    elif kind == "relation_edge":
        entities.add(payload["subject"])
        entities.add(payload["object"])
        relations.add(payload["relation"])
        for ref in extract_ast_refs(payload.get("condition")):
            if ref not in ("self", "target", "caster", "battle"):
                entities.add(ref)
    elif kind == "effect_card":
        cards.add(payload["card_id"])
        entities.add(payload["owner"])
        for ref in extract_ast_refs(payload.get("condition")):
            if ref not in ("self", "target", "caster", "battle"):
                entities.add(ref)
        for effect in payload.get("effects", ()):
            params = effect.get("params", {})
            for key in ("status", "rule_id", "summon_entity"):
                val = params.get(key)
                if isinstance(val, str) and val:
                    if key == "rule_id":
                        rules.add(val)
                    elif key == "summon_entity":
                        entities.add(val)
    elif kind == "global_rule":
        rules.add(payload["rule_id"])
        rules.add(payload["scope"])
        if payload["rule_type"] == "matrix" and isinstance(payload["table"], dict):
            for row_key, cols in payload["table"].items():
                entities.add(row_key)
                if isinstance(cols, dict):
                    entities.update(cols.keys())
    return {
        "entities": tuple(sorted(entities)),
        "rules": tuple(sorted(rules)),
        "cards": tuple(sorted(cards)),
        "relations": tuple(sorted(relations)),
    }


def _active_record(entry):
    if entry is None or entry.get("status") != ACTIVE:
        return None
    return entry.get("record")


def _changed_payload_keys(before_rec, after_rec):
    if before_rec is None and after_rec is None:
        return ()
    if before_rec is None:
        return tuple(sorted(after_rec["payload"].keys()))
    if after_rec is None:
        return tuple(sorted(before_rec["payload"].keys()))
    if before_rec["kind"] != after_rec["kind"]:
        return tuple(sorted(set(before_rec["payload"]) | set(after_rec["payload"])))
    bp, ap = before_rec["payload"], after_rec["payload"]
    return tuple(sorted(k for k in (set(bp) | set(ap)) if bp.get(k) != ap.get(k)))


def diff_subset(before_entries, after_entries, candidate_ids=None):
    """Compute exact structured diff over changed record_ids in O(|changed|)."""
    ids = (
        sorted(set(before_entries) | set(after_entries))
        if candidate_ids is None else sorted(set(candidate_ids))
    )
    added, updated, removed = [], [], []
    entities, rules, cards, relations = set(), set(), set(), set()
    deltas = []
    for rid in ids:
        b_ent = before_entries.get(rid)
        a_ent = after_entries.get(rid)
        if b_ent == a_ent:
            continue
        b_rec = _active_record(b_ent)
        a_rec = _active_record(a_ent)
        if b_rec is None and a_rec is not None:
            change_type = "added"
            added.append(rid)
        elif b_rec is not None and a_rec is None:
            change_type = "removed"
            removed.append(rid)
        elif b_rec is not None and a_rec is not None:
            change_type = "updated"
            updated.append(rid)
        else:
            change_type = "tombstone_updated"
        for rec in (b_rec, a_rec):
            if rec is not None:
                refs = extract_record_refs(rec)
                entities.update(refs["entities"])
                rules.update(refs["rules"])
                cards.update(refs["cards"])
                relations.update(refs["relations"])
        deltas.append({
            "record_id": rid,
            "kind": (a_rec or b_rec)["kind"] if (a_rec or b_rec) else None,
            "change_type": change_type,
            "from_version": None if b_ent is None else b_ent["version"],
            "to_version": None if a_ent is None else a_ent["version"],
            "changed_fields": _changed_payload_keys(b_rec, a_rec),
        })
    changed = sorted(set(added) | set(updated) | set(removed))
    return {
        "added_ids": tuple(added),
        "updated_ids": tuple(updated),
        "removed_ids": tuple(removed),
        "changed_ids": tuple(changed),
        "affected_entities": tuple(sorted(entities)),
        "affected_rules": tuple(sorted(rules)),
        "affected_cards": tuple(sorted(cards)),
        "affected_relations": tuple(sorted(relations)),
        "field_deltas": tuple(deltas),
    }


def diff_states(state_before, state_after):
    """Compare two full KB states and return structured diff + summary hashes."""
    b_leaves = state_before["leaf_hashes"]
    a_leaves = state_after["leaf_hashes"]
    changed_ids = [
        rid for rid in (set(b_leaves) | set(a_leaves))
        if b_leaves.get(rid) != a_leaves.get(rid)
    ]
    diff = diff_subset(state_before["entries"], state_after["entries"], changed_ids)
    return dict(diff, **{
        "from_revision": state_before["revision"],
        "to_revision": state_after["revision"],
        "from_state_hash": state_before["state_hash"],
        "to_state_hash": state_after["state_hash"],
        "diff_hash": canonical_hash(diff),
    })


def validate_overlay_patch(patch):
    """Validate an atomic Overlay Patch (upserts, updates, inserts, deletes)."""
    if not isinstance(patch, dict):
        raise ValueError("overlay patch must be a dict")
    patch_id = patch.get("patch_id")
    if not isinstance(patch_id, str) or not patch_id.strip():
        raise ValueError("overlay patch requires non-empty patch_id")
    raw_ops = patch.get("ops")
    if not isinstance(raw_ops, (list, tuple)) or not raw_ops:
        raise ValueError("overlay patch requires non-empty ops list")
    ops = []
    seen_ids = set()
    for item in raw_ops:
        if not isinstance(item, dict):
            raise ValueError("overlay op must be a dict")
        action = item.get("action")
        if action not in ("upsert", "insert", "update", "delete", "invalidate"):
            raise ValueError("unknown overlay action: %s" % action)
        if action in ("upsert", "insert", "update"):
            rec = validate_record(item["record"])
            rid = rec["record_id"]
            if rid in seen_ids:
                raise ValueError("duplicate record_id in overlay patch: %s" % rid)
            seen_ids.add(rid)
            ops.append({"action": action, "record": rec})
        else:
            rid = item.get("record_id")
            if not isinstance(rid, str) or not rid.strip():
                raise ValueError("overlay %s requires record_id" % action)
            if rid in seen_ids:
                raise ValueError("duplicate record_id in overlay patch: %s" % rid)
            seen_ids.add(rid)
            vt = item.get("valid_time")
            ops.append({"action": action, "record_id": rid, "valid_time": vt})
    meta = patch.get("metadata") or {}
    if not isinstance(meta, dict):
        raise ValueError("overlay metadata must be a dict")
    return {
        "patch_id": patch_id,
        "ops": tuple(ops),
        "metadata": {str(k): v for k, v in sorted(meta.items())},
    }


def make_overlay_patch(patch_id, ops, metadata=None):
    return validate_overlay_patch({
        "patch_id": patch_id, "ops": tuple(ops), "metadata": metadata or {},
    })
