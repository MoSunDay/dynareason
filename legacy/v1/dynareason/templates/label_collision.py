"""FM-1 Offline Label Spherical Cosine Collision Auditor & Deterministic Salter.

Pure functional module (zero classes; strictly <= 400 lines).
Prevents finite-dimensional BLAKE2b -> S^(d-1) near-collinear label collisions
before releasing `.dkw` packages (FM-1 engineering guardrail).
"""

import json
import os
try:
    import tomllib
except ImportError:
    import tomli as tomllib

import numpy as np

from dynareason.core.hybrid_encoder import hash_typed_symbol
from dynareason.meta_combat.combat_featurizer import SYM_DIM


def extract_kb_symbols(kb_doc):
    """Extract sorted unique (namespace, symbol) pairs from a TOML/JSON KB dict."""
    syms = set()
    if not isinstance(kb_doc, dict):
        raise ValueError("kb_doc must be a dict")

    for card_key in ("maneuver_cards", "cards", "effect_cards"):
        for c in kb_doc.get(card_key, []) or []:
            if not isinstance(c, dict):
                continue
            cid = str(c.get("id", "")).strip()
            if cid:
                syms.add(("card", cid))
            tag = str(c.get("tag", cid)).strip()
            if tag:
                syms.add(("tag", tag))
            for extra in c.get("tags", []) or []:
                ex = str(extra).strip()
                if ex:
                    syms.add(("tag", ex))

    for edge_key in ("rule_edges", "edges"):
        for e in kb_doc.get(edge_key, []) or []:
            if not isinstance(e, dict):
                continue
            su = str(e.get("subject", e.get("src_tag", ""))).strip()
            ob = str(e.get("object", e.get("dst_tag", ""))).strip()
            if su:
                syms.add(("tag", su))
            if ob:
                syms.add(("tag", ob))

    gr = kb_doc.get("global_rules") or {}
    if isinstance(gr, dict):
        for k in ("anti_revive_tag", "thorns_tag"):
            val = str(gr.get(k, "")).strip()
            if val:
                syms.add(("tag", val))

    # Support Typed Rule-KB v2 JSON snapshots (`records` list)
    for rec in kb_doc.get("records", []) or []:
        if not isinstance(rec, dict):
            continue
        if rec.get("status", "active") != "active":
            continue
        kind = rec.get("kind") or rec.get("record_kind", "")
        payload = rec.get("payload") or {}
        if kind == "effect_card":
            cid = str(payload.get("card_id", rec.get("record_id", ""))).strip()
            if cid:
                syms.add(("card", cid))
            for tg in payload.get("tags", []) or payload.get("semantic_tags", []) or []:
                tgs = str(tg).strip()
                if tgs:
                    syms.add(("tag", tgs))
        elif kind == "relation_edge":
            for fld in ("subject", "object", "src_tag", "dst_tag"):
                v = str(payload.get(fld, "")).strip()
                if v:
                    syms.add(("tag", v))

    return sorted(syms)


def load_kb_document(kb_path):
    """Load a `.toml` or `.json` KB file into a plain dict."""
    ext = os.path.splitext(kb_path)[1].lower()
    if ext == ".toml":
        with open(kb_path, "rb") as f:
            return tomllib.load(f)
    if ext == ".json":
        with open(kb_path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise ValueError("Unsupported KB file extension: %s" % ext)


def _symbol_vector(ns, name, sym_dim, salt_map, custom_vectors):
    key = (ns, name)
    if custom_vectors and key in custom_vectors:
        vec = np.asarray(custom_vectors[key], dtype=np.float32)
        nrm = float(np.linalg.norm(vec))
        return vec / max(nrm, 1e-12)
    effective_name = name
    salt_key = "%s:%s" % (ns, name)
    if salt_map and salt_key in salt_map:
        effective_name = "%s#%s" % (name, salt_map[salt_key])
    return hash_typed_symbol(ns, effective_name, sym_dim=sym_dim, device="cpu").numpy().astype(np.float32)


def audit_symbol_cosine_collisions(
    symbols,
    sym_dim=SYM_DIM,
    max_cos_threshold=0.75,
    salt_map=None,
    custom_vectors=None,
):
    """Scan all same-namespace symbol pairs for cosine similarity >= max_cos_threshold."""
    ordered = sorted(set((str(ns), str(nm)) for ns, nm in symbols))
    n = len(ordered)
    salt_used = dict(salt_map or {})
    if n < 2:
        return {
            "passed": True,
            "num_symbols": n,
            "max_cosine": 0.0,
            "threshold": float(max_cos_threshold),
            "collisions": [],
            "salt_map": salt_used,
        }

    vecs = np.stack(
        [_symbol_vector(ns, nm, sym_dim, salt_used, custom_vectors) for ns, nm in ordered],
        axis=0,
    )
    gram = vecs @ vecs.T
    np.fill_diagonal(gram, -2.0)

    collisions = []
    max_cos = -1.0
    for i in range(n):
        for j in range(i + 1, n):
            if ordered[i][0] != ordered[j][0]:
                continue
            c = float(gram[i, j])
            if c > max_cos:
                max_cos = c
            if c >= float(max_cos_threshold):
                collisions.append({
                    "namespace": ordered[i][0],
                    "a": ordered[i][1],
                    "b": ordered[j][1],
                    "cosine": round(c, 6),
                })

    if max_cos < -0.5:
        max_cos = 0.0
    collisions.sort(key=lambda x: (-x["cosine"], x["namespace"], x["a"], x["b"]))
    return {
        "passed": len(collisions) == 0,
        "num_symbols": n,
        "max_cosine": round(max_cos, 6),
        "threshold": float(max_cos_threshold),
        "collisions": collisions,
        "salt_map": salt_used,
    }


def resolve_symbol_collisions_deterministic(
    symbols,
    sym_dim=SYM_DIM,
    max_cos_threshold=0.75,
    max_attempts=64,
    initial_salt_map=None,
    custom_vectors=None,
):
    """Deterministically salt colliding labels until all pairwise cosines < threshold."""
    ordered = sorted(set((str(ns), str(nm)) for ns, nm in symbols))
    salt_map = dict(initial_salt_map or {})
    overrides = dict(custom_vectors or {})

    for _ in range(int(max_attempts)):
        report = audit_symbol_cosine_collisions(
            ordered,
            sym_dim=sym_dim,
            max_cos_threshold=max_cos_threshold,
            salt_map=salt_map,
            custom_vectors=overrides,
        )
        if report["passed"]:
            return report
        worst = report["collisions"][0]
        ns = worst["namespace"]
        target = worst["b"]
        key_str = "%s:%s" % (ns, target)
        overrides.pop((ns, target), None)
        cur = salt_map.get(key_str, "")
        idx = int(cur.replace("salt", "")) + 1 if cur.startswith("salt") else 1
        salt_map[key_str] = "salt%d" % idx

    return audit_symbol_cosine_collisions(
        ordered,
        sym_dim=sym_dim,
        max_cos_threshold=max_cos_threshold,
        salt_map=salt_map,
        custom_vectors=overrides,
    )


def audit_kb_file_collisions(kb_path, sym_dim=SYM_DIM, max_cos_threshold=0.75, salt_map=None):
    """Convenience entry: load a KB TOML/JSON file and run FM-1 cosine collision audit."""
    kb_doc = load_kb_document(kb_path)
    symbols = extract_kb_symbols(kb_doc)
    res = audit_symbol_cosine_collisions(
        symbols,
        sym_dim=sym_dim,
        max_cos_threshold=max_cos_threshold,
        salt_map=salt_map,
    )
    res["kb_path"] = kb_path
    return res
