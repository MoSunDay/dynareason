"""Pure-Functional Path-A KB Compiler & Audits for NetOps Incident Defense (TODO #29).

Zero classes; strictly <= 400 lines.
Follows `docs/dynareason/NEW_MODEL_PLAYBOOK.md` Path-A SOP:
  - Deterministic double-extraction SHA-256 verification;
  - Strict zero symbol overlap audit vs Xianmeng v3.0 and Snake-Arena;
  - FM-1 spherical label cosine collision audit (< 0.75);
  - Universal Tier-1 dynamic-weight compilation (`optimizer_steps == 0`).
"""

import hashlib
import json

from dynareason.cross_domain.snake_kb_compiler import (
    build_snake_batch,
    compile_snake_kb,
    infer_snake_action,
    load_snake_kb_toml,
    mutate_snake_kb,
)
from dynareason.templates.label_collision import (
    audit_symbol_cosine_collisions,
    extract_kb_symbols,
    load_kb_document,
)


def load_netops_kb(toml_path):
    """Load declarative NetOps defense TOML into an immutable-style dict."""
    return load_snake_kb_toml(toml_path)


def kb_canonical_sha256(kb_doc):
    """Deterministic canonical SHA-256 of extracted KB dict for double-extraction audit."""
    raw = json.dumps(kb_doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def audit_netops_zero_overlap_and_fm1(toml_path, xianmeng_kb_path, snake_toml_path, max_cos=0.75):
    """Verify deterministic extraction, zero symbol overlap with prior domains, and FM-1 < 0.75."""
    doc1 = load_netops_kb(toml_path)
    doc2 = load_netops_kb(toml_path)
    sha1, sha2 = kb_canonical_sha256(doc1), kb_canonical_sha256(doc2)

    net_syms = set(extract_kb_symbols(doc1))
    xm_syms = set(extract_kb_symbols(load_kb_document(xianmeng_kb_path)))
    sn_syms = set(extract_kb_symbols(load_kb_document(snake_toml_path)))

    net_names = {nm for _, nm in net_syms}
    xm_names = {nm for _, nm in xm_syms}
    sn_names = {nm for _, nm in sn_syms}

    overlap_xm = sorted(net_names & xm_names)
    overlap_sn = sorted(net_names & sn_names)
    fm1 = audit_symbol_cosine_collisions(sorted(net_syms), max_cos_threshold=max_cos)
    return {
        "double_extract_sha_match": sha1 == sha2,
        "kb_canonical_sha256": sha1,
        "num_netops_symbols": len(net_syms),
        "overlap_with_xianmeng_v30": overlap_xm,
        "overlap_with_snake_arena": overlap_sn,
        "zero_overlap_all_prior_domains": (len(overlap_xm) == 0 and len(overlap_sn) == 0),
        "fm1_collision_audit": fm1,
    }


def compile_netops_kb(kb_doc, frozen_params, cfg, device="cuda:0"):
    """Compile NetOps defense rules into universal Tier-1 dynamic weights (opt=0)."""
    return compile_snake_kb(kb_doc, frozen_params, cfg, device=device)


def build_netops_batch(scenario, compiled_kb, device="cuda:0"):
    """Build strictly observable universal batch from a NetOps incident snapshot."""
    return build_snake_batch(scenario, compiled_kb, device=device)


def infer_netops_action(scenario, compiled_kb, frozen_params, cfg, device="cuda:0", num_steps=8):
    """Run zero-gradient forward inference on the frozen DynaReason core."""
    return infer_snake_action(scenario, compiled_kb, frozen_params, cfg, device=device, num_steps=num_steps)


def mutate_netops_kb(kb_doc, mutation):
    """Pure copy-on-write policy mutation returning a new KB dict."""
    return mutate_snake_kb(kb_doc, mutation)
