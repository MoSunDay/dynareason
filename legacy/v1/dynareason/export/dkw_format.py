"""Versioned Dynamic Weight Package (`.dkw`) & Incremental Delta Patch (`.dkwp`) Contract (TODO #21).

Pure functional (zero classes; strictly <= 400 lines).
Wire format (little-endian):
  - Full `.dkw`:  b"DRDKW001" (8B) | header_len (u32 LE) | canonical_json_header | safetensors_payload
  - Delta `.dkwp`: b"DRDKWP01" (8B) | header_len (u32 LE) | canonical_json_header | sparse_safetensors_payload
Supports SHA-256 tamper detection, hard `compatible_core_sha256` / `arch_version` lock,
bit-exact sparse `.dkwp` merge equivalence, and O(1) immutable atomic rollback.
"""

import hashlib
import json
import os
import struct

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load as st_load_bytes
from safetensors.torch import save as st_save_bytes

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.export.quantize_core import ARCH_VERSION, sha256_bytes
from dynareason.meta_combat.combat_model import (
    _compile_hyperlora, _sub, encode_skill_cards,
)
from dynareason.xianmeng.kb_compiler import sym_np

DKW_MAGIC = b"DRDKW001"
DKWP_MAGIC = b"DRDKWP01"
DKW_FORMAT_VERSION = "dkw-v1"
DKWP_FORMAT_VERSION = "dkwp-v1"
PRED_TO_ID = {"counters": 0, "pierces": 1, "immune_to": 2, "thorns": 3}

_CARD_TENSOR_KEYS = ("dyn.card_sym", "dyn.card_tag", "dyn.card_num", "dyn.card_emb", "dyn.m_op_base")
_RULE_TENSOR_KEYS = ("dyn.kb_facts", "dyn.kb_mask", "dyn.rel_routing_idx")
_LORA_TENSOR_KEYS = ("dyn.hyperlora_dw", "dyn.hyperlora_u", "dyn.hyperlora_v", "dyn.hyperlora_gate")
_GLOB_TENSOR_KEYS = ("dyn.glob_base", "dyn.glob_sym")


def _compact_card_meta(cards_dict, card_ids):
    """Extract compact deterministic card metadata needed by runtime & Rust loader."""
    out = {}
    for cid in card_ids:
        cm = cards_dict.get(cid, {})
        out[cid] = {
            "dmg_stat": str(cm.get("dmg_stat", "best")),
            "target_count": int(cm.get("target_count", 1)),
            "is_revive": bool(cm.get("is_revive", False)),
            "is_cleanse": bool(cm.get("is_cleanse", False)),
            "kind": str(cm.get("kind", "skill")),
        }
    return out


def _canon_val(v):
    if isinstance(v, float): return round(v, 6)
    if isinstance(v, (int, bool, str)) or v is None: return v
    if isinstance(v, (list, tuple, set)): return [_canon_val(x) for x in (sorted(v) if isinstance(v, set) else v)]
    if isinstance(v, dict): return {str(k): _canon_val(val) for k, val in sorted(v.items())}
    return str(v)


def _compute_kb_digest(card_ids, edges_meta, card_meta, scales, tensors):
    """Canonical SHA-256 over semantic metadata + exact tensor bytes (order-deterministic)."""
    h = hashlib.sha256()
    meta_blob = json.dumps({
        "card_ids": list(card_ids),
        "edges_meta": [[str(s), str(p), str(o), round(float(w), 6)] for (s, p, o, w) in edges_meta],
        "card_meta": card_meta,
        "scales": _canon_val(scales),
    }, sort_keys=True, separators=(",", ":")).encode("utf-8")
    h.update(meta_blob)
    for k in sorted(tensors.keys()):
        t = tensors[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def compile_dkw_tensors(compiled_kb, frozen_params, cfg, dtype="fp16"):
    """Compile all dynamic weight tensors (`W_k/W_v`, routing, HyperLoRA ΔW, `M_op`, cards)."""
    dev = next(iter(frozen_params.values())).device
    proj_dtype = torch.float16 if dtype == "fp16" else torch.float32
    enc_p = _sub(frozen_params, "enc.")
    enc_cfg = cfg["enc"]

    c_sym = torch.from_numpy(np.asarray(compiled_kb["c_sym"], dtype=np.float32)).contiguous()
    c_tag = torch.from_numpy(np.asarray(compiled_kb["c_tag"], dtype=np.float32)).contiguous()
    c_num = torch.from_numpy(np.asarray(compiled_kb["c_num"], dtype=np.float32)).contiguous()
    kb_facts = torch.from_numpy(np.asarray(compiled_kb["kb_facts"], dtype=np.float32)).contiguous()
    kb_mask_b = np.asarray(compiled_kb["kb_mask"], dtype=bool)
    kb_mask = torch.from_numpy(kb_mask_b.astype(np.uint8)).contiguous()
    glob_base = torch.from_numpy(np.asarray(compiled_kb["glob_base"], dtype=np.float32)).contiguous()
    glob_sym = torch.from_numpy(
        np.asarray(sym_np("tag", "anti_revive", compiled_kb["sym_cache"]), dtype=np.float32)
    ).contiguous()

    # Sparse predicate routing table [R, 2] = [pred_id, active_flag]
    R = int(kb_facts.shape[0])
    routing = np.full((R, 2), -1, dtype=np.int32)
    edges_meta = list(compiled_kb.get("edges_meta", ()))
    for i in range(R):
        if i < len(edges_meta) and kb_mask_b[i]:
            routing[i, 0] = PRED_TO_ID.get(str(edges_meta[i][1]), 0)
            routing[i, 1] = 1
        else:
            routing[i, 0] = -1
            routing[i, 1] = 0

    with torch.inference_mode():
        # 1. Pre-compile HyperLoRA ΔW_l = scale * U @ diag(g) @ V^T + factored components
        lora = _compile_hyperlora(glob_base.unsqueeze(0).to(dev), frozen_params, cfg)
        lora_u = lora["U"]                 # [L, d, r]
        lora_v = lora["V"]                 # [L, d, r]
        lora_g = lora["gates"][0]          # [L, r]
        lora_sc = float(lora["alpha"].item())
        lora_dw = lora_sc * torch.einsum("ldr,lr,lkr->ldk", lora_u, lora_g, lora_v)

        # 2. Pre-encode static skill card embeddings (`encode_skill_cards`)
        c_emb = encode_skill_cards(
            c_sym.unsqueeze(0).to(dev), c_tag.unsqueeze(0).to(dev), c_num.unsqueeze(0).to(dev),
            enc_p, enc_cfg,
        )[0]  # [C, d_model]

        # 3. Pre-compile M_op base skill-operator state per card (zero-relation baseline)
        C = int(c_num.shape[0])
        c_s = torch.sign(c_num.to(dev)) * torch.log1p(c_num.to(dev).abs())
        g_s = (torch.sign(glob_base.to(dev)) * torch.log1p(glob_base.to(dev).abs())).unsqueeze(0).expand(C, -1)
        rel_zero = torch.zeros((C, int(cfg["d_rel_out"])), dtype=torch.float32, device=dev)
        inp = torch.cat((c_s, g_s, rel_zero), dim=-1)
        h = F.gelu(F.linear(inp, frozen_params["t1.op.w1"], frozen_params["t1.op.b1"]))
        h = h + F.gelu(F.linear(h, frozen_params["t1.op.w2"], frozen_params["t1.op.b2"]))
        m_op_base = h + F.gelu(F.linear(h, frozen_params["t1.op.w3"], frozen_params["t1.op.b3"]))

    return {
        "dyn.kb_facts": kb_facts, "dyn.kb_mask": kb_mask, "dyn.rel_routing_idx": torch.from_numpy(routing).contiguous(),
        "dyn.hyperlora_dw": lora_dw.detach().cpu().to(proj_dtype).contiguous(),
        "dyn.hyperlora_u": lora_u.detach().cpu().to(proj_dtype).contiguous(),
        "dyn.hyperlora_v": lora_v.detach().cpu().to(proj_dtype).contiguous(),
        "dyn.hyperlora_gate": (lora_g * lora_sc).detach().cpu().to(torch.float32).contiguous(),
        "dyn.card_sym": c_sym, "dyn.card_tag": c_tag, "dyn.card_num": c_num,
        "dyn.card_emb": c_emb.detach().cpu().to(proj_dtype).contiguous(),
        "dyn.m_op_base": m_op_base.detach().cpu().to(proj_dtype).contiguous(),
        "dyn.glob_base": glob_base, "dyn.glob_sym": glob_sym,
    }


def _pack_dkw_binary(magic, header, tensors):
    """Pack canonical (magic | u32 header_len | json header | safetensors payload) bytes."""
    payload = st_save_bytes(tensors, metadata={"format_version": str(header["format_version"])})
    hdr = dict(header)
    hdr["payload_sha256"] = sha256_bytes(payload)
    hdr["payload_bytes"] = len(payload)
    hdr["tensor_manifest"] = {
        k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")}
        for k, v in sorted(tensors.items())
    }
    hdr_bytes = json.dumps(hdr, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    blob = magic + struct.pack("<I", len(hdr_bytes)) + hdr_bytes + payload
    return blob, hdr


def _unpack_dkw_binary(raw_bytes, expected_magic):
    """Unpack and verify framing + payload SHA-256 of `.dkw` or `.dkwp` binary."""
    if len(raw_bytes) < 12: raise ValueError("Truncated DKW/DKWP binary (< 12 bytes)")
    if raw_bytes[:8] != expected_magic: raise ValueError("Invalid magic bytes: expected %r got %r" % (expected_magic, raw_bytes[:8]))
    hdr_len = struct.unpack("<I", raw_bytes[8:12])[0]
    if 12 + hdr_len > len(raw_bytes):
        raise ValueError("Truncated header: declared %d bytes, total %d" % (hdr_len, len(raw_bytes)))
    try:
        header = json.loads(raw_bytes[12:12 + hdr_len].decode("utf-8"))
    except Exception as exc:
        raise ValueError("Corrupted JSON header: %s" % exc) from exc
    payload = raw_bytes[12 + hdr_len:]
    if len(payload) != int(header.get("payload_bytes", -1)):
        raise ValueError("Payload byte-length mismatch: got %d expected %s" % (len(payload), header.get("payload_bytes")))
    actual_sha = sha256_bytes(payload)
    if actual_sha != header.get("payload_sha256"):
        raise ValueError("Corrupted payload: payload_sha256 mismatch (%s != %s)" % (actual_sha, header.get("payload_sha256")))
    tensors = st_load_bytes(payload)
    return header, tensors


def export_dkw(compiled_kb, frozen_params, cfg, out_path=None, kb_version="xianmeng-v3.0",
               dtype="fp16", core_sha256=None):
    """Compile and export a full versioned `.dkw` binary dynamic-weight package."""
    c_sha = core_sha256 or core_parameter_sha256(frozen_params)
    tensors = compile_dkw_tensors(compiled_kb, frozen_params, cfg, dtype=dtype)
    card_ids = list(compiled_kb["card_ids"])
    edges_meta = [[str(s), str(p), str(o), round(float(w), 6)] for (s, p, o, w) in compiled_kb.get("edges_meta", ())]
    card_meta = _compact_card_meta(compiled_kb["cards"], card_ids)
    scales = _canon_val(compiled_kb["scales"])
    kb_sha = _compute_kb_digest(card_ids, edges_meta, card_meta, scales, tensors)

    header = {
        "format_version": DKW_FORMAT_VERSION,
        "kind": "full",
        "arch_version": ARCH_VERSION,
        "kb_version": str(kb_version),
        "kb_sha256": kb_sha,
        "compatible_core_sha256": c_sha,
        "proj_dtype": str(dtype),
        "active_records": int(compiled_kb.get("active_records", 0)),
        "num_cards": len(card_ids),
        "card_ids": card_ids,
        "card_meta": card_meta,
        "edges_meta": edges_meta,
        "scales": scales,
        "pet_skill_tags": {str(k): list(v) for k, v in compiled_kb.get("pet_skill_tags", {}).items()},
        "rel_tags": sorted(str(x) for x in compiled_kb.get("rel_tags", ())),
        "patch_history": [str(compiled_kb["patch_id"])] if compiled_kb.get("patch_id") else [],
    }
    blob, final_hdr = _pack_dkw_binary(DKW_MAGIC, header, tensors)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(blob)
    return {"header": final_hdr, "tensors": tensors, "bytes_len": len(blob), "raw_bytes": blob}


def load_and_verify_dkw(path_or_bytes, expected_core_sha256=None, expected_arch_version=ARCH_VERSION):
    """Load and strictly verify a `.dkw` binary package (corruption + SHA + arch lock)."""
    raw = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb").read()
    header, tensors = _unpack_dkw_binary(raw, DKW_MAGIC)
    if header.get("format_version") != DKW_FORMAT_VERSION:
        raise ValueError("Unsupported DKW format_version: %s" % header.get("format_version"))
    if expected_arch_version and header.get("arch_version") != expected_arch_version:
        raise ValueError("Incompatible DKW arch_version: expected %s got %s" % (expected_arch_version, header.get("arch_version")))
    if expected_core_sha256 and header.get("compatible_core_sha256") != expected_core_sha256:
        raise ValueError("DKW compatible_core_sha256 mismatch: expected %s got %s" % (
            expected_core_sha256, header.get("compatible_core_sha256"),
        ))
    actual_kb_sha = _compute_kb_digest(
        header["card_ids"], header["edges_meta"], header["card_meta"], header["scales"], tensors,
    )
    if actual_kb_sha != header.get("kb_sha256"):
        raise ValueError("Corrupted DKW semantic digest: %s != %s" % (actual_kb_sha, header.get("kb_sha256")))
    return {"header": header, "tensors": tensors, "bytes_len": len(raw)}


def export_dkwp_delta(base_dkw_obj, target_compiled_kb, frozen_params, cfg, patch_id,
                      target_kb_version=None, out_path=None, dtype=None, core_sha256=None):
    """Export minimal sparse `.dkwp` delta patch between `base_dkw_obj` and `target_compiled_kb`."""
    base_hdr = base_dkw_obj["header"]
    base_t = base_dkw_obj["tensors"]
    proj_dtype = dtype or base_hdr.get("proj_dtype", "fp16")
    c_sha = core_sha256 or base_hdr["compatible_core_sha256"]
    tgt_ver = target_kb_version or ("%s+%s" % (base_hdr["kb_version"], patch_id))

    tgt_full = export_dkw(target_compiled_kb, frozen_params, cfg, kb_version=tgt_ver, dtype=proj_dtype, core_sha256=c_sha)
    tgt_hdr, tgt_t = tgt_full["header"], tgt_full["tensors"]
    base_cids, tgt_cids = base_hdr["card_ids"], tgt_hdr["card_ids"]
    if tgt_cids[:len(base_cids)] != base_cids:
        raise ValueError("Delta patch requires base card_ids prefix preservation")

    touched = []
    for idx in range(len(tgt_cids)):
        if idx >= len(base_cids):
            touched.append(idx)
            continue
        if any(not torch.equal(base_t[k][idx], tgt_t[k][idx]) for k in _CARD_TENSOR_KEYS):
            touched.append(idx)

    sparse_t = {}
    if touched:
        idx_t = torch.tensor(touched, dtype=torch.int32)
        sparse_t["delta.card_indices"] = idx_t
        for k in _CARD_TENSOR_KEYS:
            sparse_t["delta." + k.split(".", 1)[1]] = tgt_t[k][touched].contiguous()

    rules_changed = (base_hdr["edges_meta"] != tgt_hdr["edges_meta"]) or any(
        not torch.equal(base_t[k], tgt_t[k]) for k in _RULE_TENSOR_KEYS
    )
    glob_changed = any(not torch.equal(base_t[k], tgt_t[k]) for k in _GLOB_TENSOR_KEYS)
    lora_changed = any(not torch.equal(base_t[k], tgt_t[k]) for k in _LORA_TENSOR_KEYS)
    for group, changed in ((_RULE_TENSOR_KEYS, rules_changed), (_GLOB_TENSOR_KEYS, glob_changed), (_LORA_TENSOR_KEYS, lora_changed)):
        if changed:
            for k in group:
                sparse_t["delta." + k.split(".", 1)[1]] = tgt_t[k].contiguous()

    if not sparse_t:
        sparse_t["delta.noop"] = torch.zeros((1,), dtype=torch.uint8)

    meta_updates = {
        tgt_cids[i]: tgt_hdr["card_meta"][tgt_cids[i]]
        for i in range(len(tgt_cids))
        if (i >= len(base_cids)) or (base_hdr["card_meta"].get(tgt_cids[i]) != tgt_hdr["card_meta"][tgt_cids[i]])
    }
    patch_hdr = {
        "format_version": DKWP_FORMAT_VERSION,
        "kind": "delta_patch",
        "arch_version": ARCH_VERSION,
        "patch_id": str(patch_id),
        "base_kb_version": base_hdr["kb_version"],
        "target_kb_version": tgt_ver,
        "base_kb_sha256": base_hdr["kb_sha256"],
        "target_kb_sha256": tgt_hdr["kb_sha256"],
        "compatible_core_sha256": c_sha,
        "proj_dtype": proj_dtype,
        "touched_card_indices": touched,
        "touched_card_ids": [tgt_cids[i] for i in touched],
        "appended_card_ids": tgt_cids[len(base_cids):],
        "card_meta_updates": meta_updates,
        "rules_changed": bool(rules_changed),
        "glob_changed": bool(glob_changed),
        "hyperlora_changed": bool(lora_changed),
        "edges_meta": tgt_hdr["edges_meta"] if rules_changed else None,
        "scales": tgt_hdr["scales"] if (tgt_hdr["scales"] != base_hdr["scales"]) else None,
        "active_records": tgt_hdr["active_records"],
    }
    blob, final_hdr = _pack_dkw_binary(DKWP_MAGIC, patch_hdr, sparse_t)
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(blob)
    return {"header": final_hdr, "tensors": sparse_t, "bytes_len": len(blob), "raw_bytes": blob, "target_full": tgt_full}


def apply_dkwp_patch(base_dkw_obj, dkwp_path_or_bytes, expected_core_sha256=None):
    """Immutably merge a `.dkwp` sparse delta patch onto `base_dkw_obj` with SHA-256 verification."""
    raw = dkwp_path_or_bytes if isinstance(dkwp_path_or_bytes, (bytes, bytearray)) else open(dkwp_path_or_bytes, "rb").read()
    ph, pt = _unpack_dkw_binary(raw, DKWP_MAGIC)
    bh = base_dkw_obj["header"]
    if ph.get("format_version") != DKWP_FORMAT_VERSION:
        raise ValueError("Unsupported DKWP format_version: %s" % ph.get("format_version"))
    if ph.get("arch_version") != bh.get("arch_version"):
        raise ValueError("DKWP arch_version mismatch: %s != %s" % (ph.get("arch_version"), bh.get("arch_version")))
    core_ref = expected_core_sha256 or bh["compatible_core_sha256"]
    if ph.get("compatible_core_sha256") != core_ref:
        raise ValueError("DKWP compatible_core_sha256 mismatch: %s != %s" % (ph.get("compatible_core_sha256"), core_ref))
    if ph.get("base_kb_sha256") != bh.get("kb_sha256"):
        raise ValueError("DKWP base_kb_sha256 mismatch: patch expects %s but active KB is %s" % (
            ph.get("base_kb_sha256"), bh.get("kb_sha256"),
        ))

    # Pure-functional immutable copy (base_dkw_obj stays untouched for O(1) atomic rollback)
    new_t = {k: v.clone() for k, v in base_dkw_obj["tensors"].items()}
    appended = list(ph.get("appended_card_ids", ()))
    new_cids = list(bh["card_ids"]) + appended
    if appended:
        n_add = len(appended)
        for k in _CARD_TENSOR_KEYS:
            pad_shape = (n_add,) + tuple(new_t[k].shape[1:])
            new_t[k] = torch.cat([new_t[k], torch.zeros(pad_shape, dtype=new_t[k].dtype)], dim=0)

    if "delta.card_indices" in pt:
        idxs = pt["delta.card_indices"].to(torch.long)
        for k in _CARD_TENSOR_KEYS:
            sk = "delta." + k.split(".", 1)[1]
            if sk in pt:
                new_t[k][idxs] = pt[sk]

    for group, flag in ((_RULE_TENSOR_KEYS, "rules_changed"), (_GLOB_TENSOR_KEYS, "glob_changed"), (_LORA_TENSOR_KEYS, "hyperlora_changed")):
        if ph.get(flag):
            for k in group:
                new_t[k] = pt["delta." + k.split(".", 1)[1]].clone()

    new_meta = dict(bh["card_meta"])
    new_meta.update(ph.get("card_meta_updates") or {})
    new_edges = ph["edges_meta"] if ph.get("rules_changed") else list(bh["edges_meta"])
    new_scales = ph["scales"] if ph.get("scales") is not None else dict(bh["scales"])
    actual_sha = _compute_kb_digest(new_cids, new_edges, new_meta, new_scales, new_t)
    if actual_sha != ph["target_kb_sha256"]:
        raise ValueError("Post-merge target_kb_sha256 mismatch: %s != %s" % (actual_sha, ph["target_kb_sha256"]))

    new_hdr = dict(bh)
    new_hdr.update({
        "kb_version": ph["target_kb_version"], "kb_sha256": actual_sha,
        "num_cards": len(new_cids), "card_ids": new_cids, "card_meta": new_meta,
        "edges_meta": new_edges, "scales": new_scales,
        "active_records": int(ph.get("active_records", bh["active_records"])),
        "patch_history": list(bh.get("patch_history", ())) + [ph["patch_id"]],
    })
    return {"header": new_hdr, "tensors": new_t, "rollback_parent": base_dkw_obj}


def reconstruct_compiled_kb_from_dkw(dkw_obj):
    """Reconstruct runtime `compiled_kb` dict directly from a verified `.dkw` object."""
    h, t = dkw_obj["header"], dkw_obj["tensors"]
    cids = list(h["card_ids"])
    return {
        "card_ids": cids, "card_id_to_idx": {cid: i for i, cid in enumerate(cids)},
        "cards": {cid: dict(h["card_meta"][cid]) for cid in cids},
        "c_sym": t["dyn.card_sym"].numpy().astype(np.float32), "c_tag": t["dyn.card_tag"].numpy().astype(np.float32),
        "c_num": t["dyn.card_num"].numpy().astype(np.float32), "kb_facts": t["dyn.kb_facts"].numpy().astype(np.float32),
        "kb_mask": t["dyn.kb_mask"].numpy().astype(bool), "edges_meta": [tuple(e) for e in h["edges_meta"]],
        "glob_base": t["dyn.glob_base"].numpy().astype(np.float32), "scales": dict(h["scales"]),
        "pet_skill_tags": {k: list(v) for k, v in h.get("pet_skill_tags", {}).items()},
        "rel_tags": set(h.get("rel_tags", ())), "sym_cache": {},
        "kb_path": h.get("kb_version", "dkw"), "num_edges": len(h["edges_meta"]),
        "compiled_weight_kb": round(float(dkw_obj.get("bytes_len", 0)) / 1024.0, 2),
        "active_records": int(h["active_records"]), "num_cards": len(cids),
        "patch_id": h["patch_history"][-1] if h.get("patch_history") else None, "kb_sha256": h["kb_sha256"],
    }
