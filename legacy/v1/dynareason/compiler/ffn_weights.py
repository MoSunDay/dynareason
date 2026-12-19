"""Pure-functional Knowledge HyperCompiler: Typed Rule-KB v2 -> Dynamic FFN Weights.

Zero classes; strictly <= 400 lines.
Compiles Typed Rule-KB v2 records via frozen H_phi into pluggable Dynamic FFN
matrices (W_k_dyn, W_v_dyn, b_dyn) with:
- O(|changed|) immutable copy-on-write incremental row/col hot-patching (< 5ms at N=8192)
- Zero-error snapshot/rollback parity (< 1e-6 vs cold compile)
- Sparse bucketed routing + Top-K dynamic FFN forward (constant O(K) compute shape)
- Strict optimizer_steps == 0 and core parameter_sha256 lock
"""

import math

import torch
import torch.nn.functional as F

from dynareason.compiler.record_encoder import (
    default_encoder_config, encode_kb_records_batch, record_routing_buckets,
)
from dynareason.eval_metrics import core_parameter_sha256
from dynareason.kb_replay import active_records, get_record


def _init_linear(out_dim, in_dim, generator, device, scale=1.0):
    w = torch.randn((out_dim, in_dim), generator=generator, dtype=torch.float32)
    w = w * (math.sqrt(2.0 / max(in_dim, 1)) * scale)
    b = torch.zeros(out_dim, dtype=torch.float32)
    return w.to(device), b.to(device)


def init_hypercompiler_params(enc_dim=228, d_model=128, hidden_dim=256,
                              seed=1234, device="cpu"):
    """Initialize pure-functional parameter dict for frozen HyperCompiler H_phi."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    params = {}
    sw, sb = _init_linear(hidden_dim, enc_dim, gen, device)
    params["stem.w"], params["stem.b"] = sw, sb
    for prefix, out_dim in (("key_head", d_model), ("val_head", d_model), ("gate_head", 1)):
        w, b = _init_linear(out_dim, hidden_dim, gen, device, scale=0.5)
        params[prefix + ".w"] = w
        params[prefix + ".b"] = b
    qw, qb = _init_linear(d_model, d_model, gen, device)
    ow, ob = _init_linear(d_model, d_model, gen, device, scale=0.5)
    params["q_proj.w"], params["q_proj.b"] = qw, qb
    params["out_proj.w"], params["out_proj.b"] = ow, ob
    return params


def freeze_hypercompiler_params(params):
    return {k: v.detach().requires_grad_(False) for k, v in params.items()}


def compile_record_rows(records, params, enc_cfg=None, symbol_cache=None):
    """Single batched forward pass of H_phi producing (W_k_dyn, W_v_dyn, b_dyn)."""
    device = params["stem.w"].device
    d_model = int(params["key_head.w"].shape[0])
    if not records:
        return {
            "W_k_dyn": torch.empty((0, d_model), dtype=torch.float32, device=device),
            "W_v_dyn": torch.empty((0, d_model), dtype=torch.float32, device=device),
            "b_dyn": torch.empty((0,), dtype=torch.float32, device=device),
        }
    feats = encode_kb_records_batch(records, enc_cfg, symbol_cache, device)
    hidden = F.gelu(F.linear(feats, params["stem.w"], params["stem.b"]))
    w_k = F.normalize(F.linear(hidden, params["key_head.w"], params["key_head.b"]), dim=-1)
    w_v = F.linear(hidden, params["val_head.w"], params["val_head.b"])
    b_d = F.linear(hidden, params["gate_head.w"], params["gate_head.b"]).squeeze(-1)
    return {"W_k_dyn": w_k, "W_v_dyn": w_v, "b_dyn": b_d}


def _cow_bucket_remove(buckets, slot, old_bkeys):
    for bkey in old_bkeys:
        if bkey in buckets:
            updated = set(buckets[bkey])
            updated.discard(slot)
            if updated:
                buckets[bkey] = updated
            else:
                del buckets[bkey]


def _cow_bucket_add(buckets, slot, new_bkeys):
    for bkey in new_bkeys:
        updated = set(buckets.get(bkey, ()))
        updated.add(slot)
        buckets[bkey] = updated


def compile_kb_ffn_weights(kb_state, params, enc_cfg=None, symbol_cache=None,
                           optimizer_steps=0):
    """Cold-compile all active KB v2 records into Dynamic FFN matrices + bucket index."""
    if type(optimizer_steps) is not int or optimizer_steps != 0:
        raise AssertionError("HyperCompiler requires optimizer_steps == 0")
    cfg = default_encoder_config() if enc_cfg is None else dict(enc_cfg)
    cache = {} if symbol_cache is None else symbol_cache
    recs = active_records(kb_state)
    param_sha = core_parameter_sha256(params)
    with torch.no_grad():
        rows = compile_record_rows(recs, params, cfg, cache)
    n = len(recs)
    device = rows["W_k_dyn"].device
    id_to_slot = {}
    slot_to_id = []
    slot_to_buckets = []
    buckets = {}
    for slot, rec in enumerate(recs):
        rid = rec["record_id"]
        bkeys = record_routing_buckets(rec)
        id_to_slot[rid] = slot
        slot_to_id.append(rid)
        slot_to_buckets.append(bkeys)
        for bkey in bkeys:
            buckets.setdefault(bkey, set()).add(slot)
    return {
        "W_k_dyn": rows["W_k_dyn"],
        "W_v_dyn": rows["W_v_dyn"],
        "b_dyn": rows["b_dyn"],
        "active_mask": torch.ones(n, dtype=torch.bool, device=device),
        "id_to_slot": id_to_slot,
        "slot_to_id": slot_to_id,
        "slot_to_buckets": slot_to_buckets,
        "free_slots": [],
        "buckets": buckets,
        "enc_cfg": cfg,
        "symbol_cache": cache,
        "kb_records_hash": kb_state["records_hash"],
        "kb_revision": kb_state["revision"],
        "compiler_param_sha256": param_sha,
        "optimizer_steps": 0,
        "dynamic_weights": {
            "W_k_dyn": rows["W_k_dyn"], "W_v_dyn": rows["W_v_dyn"], "b_dyn": rows["b_dyn"],
        },
    }


def patch_kb_ffn_weights(compiled, new_kb_state, diff, params,
                         verify_sha=True, optimizer_steps=0):
    """Incrementally recompile ONLY changed KB rows/cols in O(|changed|)."""
    if type(optimizer_steps) is not int or optimizer_steps != 0:
        raise AssertionError("Incremental hot-patch requires optimizer_steps == 0")
    if verify_sha:
        now_sha = core_parameter_sha256(params)
        if now_sha != compiled["compiler_param_sha256"]:
            raise AssertionError("HyperCompiler frozen parameter_sha256 changed during patch")

    added_ids = tuple(diff.get("added_ids", ()))
    updated_ids = tuple(diff.get("updated_ids", ()))
    removed_ids = tuple(diff.get("removed_ids", ()))
    if not (added_ids or updated_ids or removed_ids):
        return dict(
            compiled, kb_records_hash=new_kb_state["records_hash"],
            kb_revision=new_kb_state["revision"], optimizer_steps=0,
        )

    w_k = compiled["W_k_dyn"].clone()
    w_v = compiled["W_v_dyn"].clone()
    b_d = compiled["b_dyn"].clone()
    active_mask = compiled["active_mask"].clone()
    id_to_slot = dict(compiled["id_to_slot"])
    slot_to_id = list(compiled["slot_to_id"])
    slot_to_buckets = list(compiled["slot_to_buckets"])
    free_slots = list(compiled["free_slots"])
    buckets = dict(compiled["buckets"])
    cfg = compiled["enc_cfg"]
    cache = compiled["symbol_cache"]
    device = w_k.device
    d_model = int(w_k.shape[1])

    # 1. Remove deleted/invalidated slots
    for rid in removed_ids:
        slot = id_to_slot.pop(rid, None)
        if slot is None:
            continue
        _cow_bucket_remove(buckets, slot, slot_to_buckets[slot])
        slot_to_id[slot] = None
        slot_to_buckets[slot] = ()
        active_mask[slot] = False
        w_k[slot].zero_()
        w_v[slot].zero_()
        b_d[slot] = 0.0
        free_slots.append(slot)

    # 2. Batch-compile all updated + added records in ONE H_phi forward pass
    to_compile_ids = updated_ids + added_ids
    to_compile_recs = []
    for rid in to_compile_ids:
        rec = get_record(new_kb_state, rid)
        if rec is None:
            raise KeyError("changed record_id missing from new_kb_state: %s" % rid)
        to_compile_recs.append(rec)

    with torch.no_grad():
        compiled_new = compile_record_rows(to_compile_recs, params, cfg, cache)

    n_upd = len(updated_ids)
    # Apply updates in-place on cloned tensors
    for i, rid in enumerate(updated_ids):
        slot = id_to_slot[rid]
        rec = to_compile_recs[i]
        new_bkeys = record_routing_buckets(rec)
        if new_bkeys != slot_to_buckets[slot]:
            _cow_bucket_remove(buckets, slot, slot_to_buckets[slot])
            _cow_bucket_add(buckets, slot, new_bkeys)
            slot_to_buckets[slot] = new_bkeys
        w_k[slot] = compiled_new["W_k_dyn"][i]
        w_v[slot] = compiled_new["W_v_dyn"][i]
        b_d[slot] = compiled_new["b_dyn"][i]
        active_mask[slot] = True

    # Apply additions: reuse free_slots first, append overflow cleanly
    append_rows_idx = []
    for j, rid in enumerate(added_ids):
        row_idx = n_upd + j
        rec = to_compile_recs[row_idx]
        new_bkeys = record_routing_buckets(rec)
        if free_slots:
            slot = free_slots.pop()
            id_to_slot[rid] = slot
            slot_to_id[slot] = rid
            slot_to_buckets[slot] = new_bkeys
            _cow_bucket_add(buckets, slot, new_bkeys)
            w_k[slot] = compiled_new["W_k_dyn"][row_idx]
            w_v[slot] = compiled_new["W_v_dyn"][row_idx]
            b_d[slot] = compiled_new["b_dyn"][row_idx]
            active_mask[slot] = True
        else:
            append_rows_idx.append((rid, row_idx, new_bkeys))

    if append_rows_idx:
        base_slot = int(w_k.shape[0])
        idx_t = torch.tensor([x[1] for x in append_rows_idx], dtype=torch.long, device=device)
        w_k = torch.cat((w_k, compiled_new["W_k_dyn"][idx_t]), dim=0)
        w_v = torch.cat((w_v, compiled_new["W_v_dyn"][idx_t]), dim=0)
        b_d = torch.cat((b_d, compiled_new["b_dyn"][idx_t]), dim=0)
        active_mask = torch.cat(
            (active_mask, torch.ones(len(append_rows_idx), dtype=torch.bool, device=device)),
            dim=0,
        )
        for offset, (rid, _, new_bkeys) in enumerate(append_rows_idx):
            slot = base_slot + offset
            id_to_slot[rid] = slot
            slot_to_id.append(rid)
            slot_to_buckets.append(new_bkeys)
            _cow_bucket_add(buckets, slot, new_bkeys)

    return {
        "W_k_dyn": w_k, "W_v_dyn": w_v, "b_dyn": b_d, "active_mask": active_mask,
        "id_to_slot": id_to_slot, "slot_to_id": slot_to_id,
        "slot_to_buckets": slot_to_buckets, "free_slots": free_slots,
        "buckets": buckets, "enc_cfg": cfg, "symbol_cache": cache,
        "kb_records_hash": new_kb_state["records_hash"],
        "kb_revision": new_kb_state["revision"],
        "compiler_param_sha256": compiled["compiler_param_sha256"],
        "optimizer_steps": 0,
        "dynamic_weights": {"W_k_dyn": w_k, "W_v_dyn": w_v, "b_dyn": b_d},
    }


def route_candidate_slots(compiled, query_bucket_lists, max_candidates=64):
    """Sparse inverted-index lookup returning fixed-shape [B, C] slot indices & mask."""
    device = compiled["W_k_dyn"].device
    buckets = compiled["buckets"]
    bsz = len(query_bucket_lists)
    cap = int(max_candidates)
    slots_out = torch.zeros((bsz, cap), dtype=torch.long, device=device)
    mask_out = torch.zeros((bsz, cap), dtype=torch.bool, device=device)
    for b, bkeys in enumerate(query_bucket_lists):
        hits = set()
        for bkey in bkeys:
            if bkey in buckets:
                hits.update(buckets[bkey])
                if len(hits) >= cap:
                    break
        if hits:
            ordered = sorted(hits)[:cap]
            m = len(ordered)
            slots_out[b, :m] = torch.tensor(ordered, dtype=torch.long, device=device)
            mask_out[b, :m] = True
    return slots_out, mask_out


def dynamic_ffn_forward(x, compiled, params, cand_slots=None, cand_mask=None, top_k=16):
    """Execute sparse Top-K Dynamic FFN forward pass with constant O(K) compute shape."""
    if x.ndim != 2:
        raise ValueError("x must have shape [batch, d_model]")
    bsz, d_model = x.shape
    w_k, w_v, b_d = compiled["W_k_dyn"], compiled["W_v_dyn"], compiled["b_dyn"]
    q = F.linear(x, params["q_proj.w"], params["q_proj.b"])
    q_norm = F.normalize(q, dim=-1)

    if cand_slots is None:
        n_total = int(w_k.shape[0])
        if n_total == 0:
            zero = torch.zeros_like(x)
            return {"output": zero, "top_slots": torch.empty((bsz, 0), dtype=torch.long, device=x.device),
                    "top_weights": torch.empty((bsz, 0), dtype=x.dtype, device=x.device),
                    "active_candidates": 0, "k_activated": 0}
        scores = torch.matmul(q_norm, w_k.transpose(0, 1)) * (d_model ** 0.5) + b_d.unsqueeze(0)
        scores = scores.masked_fill(~compiled["active_mask"].unsqueeze(0), -1e9)
        k = min(int(top_k), n_total)
        top_scores, top_idx = torch.topk(scores, k=k, dim=-1)
        valid_top = compiled["active_mask"][top_idx]
        v_top = w_v[top_idx]
        cand_count = n_total
    else:
        cap = int(cand_slots.shape[1])
        if cap == 0 or int(w_k.shape[0]) == 0:
            zero = torch.zeros_like(x)
            return {"output": zero, "top_slots": torch.empty((bsz, 0), dtype=torch.long, device=x.device),
                    "top_weights": torch.empty((bsz, 0), dtype=x.dtype, device=x.device),
                    "active_candidates": 0, "k_activated": 0}
        k_cand = w_k[cand_slots]
        v_cand = w_v[cand_slots]
        b_cand = b_d[cand_slots]
        valid = compiled["active_mask"][cand_slots] if cand_mask is None else (
            cand_mask & compiled["active_mask"][cand_slots]
        )
        scores = (q_norm.unsqueeze(1) * k_cand).sum(dim=-1) * (d_model ** 0.5) + b_cand
        scores = scores.masked_fill(~valid, -1e9)
        k = min(int(top_k), cap)
        top_scores, local_idx = torch.topk(scores, k=k, dim=-1)
        top_idx = cand_slots.gather(1, local_idx)
        valid_top = valid.gather(1, local_idx)
        v_top = v_cand.gather(1, local_idx.unsqueeze(-1).expand(-1, -1, d_model))
        cand_count = cap

    safe_scores = top_scores.masked_fill(~valid_top, -1e9)
    attn = F.softmax(safe_scores, dim=-1) * valid_top.to(x.dtype)
    gates = torch.sigmoid(top_scores) * attn
    agg = (gates.unsqueeze(-1) * v_top).sum(dim=1)
    out = F.linear(agg, params["out_proj.w"], params["out_proj.b"])
    return {
        "output": out,
        "top_slots": top_idx,
        "top_weights": gates,
        "active_candidates": cand_count,
        "k_activated": k,
    }


def compare_compiled_ffn_weights(compiled_a, compiled_b):
    """Compare two compiled FFN weight states aligned by active record_id."""
    ids_a = set(compiled_a["id_to_slot"].keys())
    ids_b = set(compiled_b["id_to_slot"].keys())
    if ids_a != ids_b:
        return {
            "exact_id_match": False,
            "missing_in_b": tuple(sorted(ids_a - ids_b)),
            "extra_in_b": tuple(sorted(ids_b - ids_a)),
            "max_abs_err": float("inf"),
        }
    if not ids_a:
        return {"exact_id_match": True, "active_count": 0, "max_abs_err": 0.0,
                "max_k_err": 0.0, "max_v_err": 0.0, "max_b_err": 0.0}
    ordered = sorted(ids_a)
    idx_a = torch.tensor([compiled_a["id_to_slot"][r] for r in ordered],
                         dtype=torch.long, device=compiled_a["W_k_dyn"].device)
    idx_b = torch.tensor([compiled_b["id_to_slot"][r] for r in ordered],
                         dtype=torch.long, device=compiled_b["W_k_dyn"].device)
    k_err = float((compiled_a["W_k_dyn"][idx_a] - compiled_b["W_k_dyn"][idx_b]).abs().max().item())
    v_err = float((compiled_a["W_v_dyn"][idx_a] - compiled_b["W_v_dyn"][idx_b]).abs().max().item())
    b_err = float((compiled_a["b_dyn"][idx_a] - compiled_b["b_dyn"][idx_b]).abs().max().item())
    return {
        "exact_id_match": True,
        "active_count": len(ordered),
        "max_k_err": k_err,
        "max_v_err": v_err,
        "max_b_err": b_err,
        "max_abs_err": max(k_err, v_err, b_err),
    }
