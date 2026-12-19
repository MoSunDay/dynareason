"""Pure-functional Effect-Card -> State-Transition Operator compiler M_op(card).

Zero classes; strictly <= 400 lines.
Compiles every Typed Rule-KB v2 effect_card into a compact low-rank bilinear
operator (A_card, B_card, c_card) so evaluating unit u casting card on target v
directly executes:
    Delta h_v = B_card (A_card [h_u; h_v]) + c_card
"""

import math

import torch
import torch.nn.functional as F

from dynareason.compiler.record_encoder import (
    default_encoder_config, encode_kb_records_batch,
)
from dynareason.eval_metrics import core_parameter_sha256
from dynareason.kb_replay import active_records, get_record


def _init_linear(out_dim, in_dim, gen, device, scale=1.0):
    w = torch.randn((out_dim, in_dim), generator=gen, dtype=torch.float32)
    w = w * (math.sqrt(2.0 / max(in_dim, 1)) * scale)
    b = torch.zeros(out_dim, dtype=torch.float32)
    return w.to(device), b.to(device)


def init_skill_op_params(enc_dim=228, d_state=32, op_rank=8, hidden_dim=128,
                         seed=1234, device="cpu"):
    """Initialize pure-functional parameter dict for H_op (card -> M_op)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    params = {}
    w1, b1 = _init_linear(hidden_dim, enc_dim, gen, device)
    w2, b2 = _init_linear(hidden_dim, hidden_dim, gen, device)
    params["enc.w1"], params["enc.b1"] = w1, b1
    params["enc.w2"], params["enc.b2"] = w2, b2
    a_dim = int(op_rank) * 2 * int(d_state)
    b_dim = int(d_state) * int(op_rank)
    aw, ab = _init_linear(a_dim, hidden_dim, gen, device, scale=0.35)
    bw, bb = _init_linear(b_dim, hidden_dim, gen, device, scale=0.35)
    cw, cb = _init_linear(int(d_state), hidden_dim, gen, device, scale=0.35)
    params["head_A.w"], params["head_A.b"] = aw, ab
    params["head_B.w"], params["head_B.b"] = bw, bb
    params["head_c.w"], params["head_c.b"] = cw, cb
    params["_meta_shape"] = torch.tensor([int(d_state), int(op_rank)], dtype=torch.int64, device=device)
    return params


def freeze_skill_op_params(params):
    return {k: v.detach().requires_grad_(False) for k, v in params.items()}


def _op_dims(params):
    d_state = int(params["head_c.w"].shape[0])
    op_rank = int(params["head_B.w"].shape[0]) // d_state
    return d_state, op_rank


def compile_skill_op_from_features(feats, params):
    """Differentiable forward of H_op mapping [M, enc_dim] -> (A_card, B_card, c_card)."""
    d_state, op_rank = _op_dims(params)
    m = int(feats.shape[0])
    device = feats.device
    if m == 0:
        return {
            "A_card": torch.empty((0, op_rank, 2 * d_state), dtype=torch.float32, device=device),
            "B_card": torch.empty((0, d_state, op_rank), dtype=torch.float32, device=device),
            "c_card": torch.empty((0, d_state), dtype=torch.float32, device=device),
        }
    h = F.gelu(F.linear(feats, params["enc.w1"], params["enc.b1"]))
    h = F.gelu(F.linear(h, params["enc.w2"], params["enc.b2"]))
    a_mat = F.linear(h, params["head_A.w"], params["head_A.b"]).view(m, op_rank, 2 * d_state)
    b_mat = F.linear(h, params["head_B.w"], params["head_B.b"]).view(m, d_state, op_rank)
    c_vec = F.linear(h, params["head_c.w"], params["head_c.b"]).view(m, d_state)
    return {"A_card": a_mat, "B_card": b_mat, "c_card": c_vec}


def compile_skill_op_rows(card_records, params, enc_cfg=None, symbol_cache=None):
    """Encode effect_card records and compile their (A_card, B_card, c_card) operators."""
    device = params["enc.w1"].device
    feats = encode_kb_records_batch(card_records, enc_cfg, symbol_cache, device)
    return compile_skill_op_from_features(feats, params)


def apply_skill_operator(h_u, h_v, a_card, b_card, c_card):
    """Execute Delta h_v = B_card (A_card [h_u; h_v]) + c_card."""
    uv = torch.cat((h_u, h_v), dim=-1)
    z = torch.einsum("bri,bi->br", a_card, uv)
    return torch.einsum("bdr,br->bd", b_card, z) + c_card


def eval_compiled_skill_op(h_u, h_v, compiled_ops, card_slots):
    """Gather compiled operators by slot indices [B] and apply transition."""
    a_c = compiled_ops["A_card"][card_slots]
    b_c = compiled_ops["B_card"][card_slots]
    c_c = compiled_ops["c_card"][card_slots]
    return apply_skill_operator(h_u, h_v, a_c, b_c, c_c)


def compile_kb_skill_ops(kb_state, params, enc_cfg=None, symbol_cache=None,
                         optimizer_steps=0):
    """Cold-compile all active effect_card records in kb_state into M_op tensors."""
    if type(optimizer_steps) is not int or optimizer_steps != 0:
        raise AssertionError("SkillOp compilation requires optimizer_steps == 0")
    cfg = default_encoder_config() if enc_cfg is None else dict(enc_cfg)
    cache = {} if symbol_cache is None else symbol_cache
    cards = active_records(kb_state, kind="effect_card")
    param_sha = core_parameter_sha256(params)
    with torch.no_grad():
        ops = compile_skill_op_rows(cards, params, cfg, cache)
    n = len(cards)
    device = ops["A_card"].device
    record_to_slot, card_to_slot = {}, {}
    slot_to_record, slot_to_card = [], []
    for slot, rec in enumerate(cards):
        rid = rec["record_id"]
        cid = rec["payload"]["card_id"]
        record_to_slot[rid] = slot
        card_to_slot[cid] = slot
        slot_to_record.append(rid)
        slot_to_card.append(cid)
    return {
        "A_card": ops["A_card"],
        "B_card": ops["B_card"],
        "c_card": ops["c_card"],
        "active_mask": torch.ones(n, dtype=torch.bool, device=device),
        "record_to_slot": record_to_slot,
        "card_to_slot": card_to_slot,
        "slot_to_record": slot_to_record,
        "slot_to_card": slot_to_card,
        "free_slots": [],
        "enc_cfg": cfg,
        "symbol_cache": cache,
        "kb_records_hash": kb_state["records_hash"],
        "kb_revision": kb_state["revision"],
        "compiler_param_sha256": param_sha,
        "optimizer_steps": 0,
        "dynamic_weights": {
            "A_card": ops["A_card"], "B_card": ops["B_card"], "c_card": ops["c_card"],
        },
    }


def patch_kb_skill_ops(compiled, new_kb_state, diff, params,
                       verify_sha=False, optimizer_steps=0):
    """Incrementally recompile ONLY changed effect_card operators in < 1ms."""
    if type(optimizer_steps) is not int or optimizer_steps != 0:
        raise AssertionError("SkillOp patch requires optimizer_steps == 0")
    if verify_sha:
        if core_parameter_sha256(params) != compiled["compiler_param_sha256"]:
            raise AssertionError("SkillOp frozen parameter_sha256 changed during patch")

    deltas = diff.get("field_deltas", ())
    added_ids = [d["record_id"] for d in deltas if d["kind"] == "effect_card" and d["change_type"] == "added"]
    updated_ids = [d["record_id"] for d in deltas if d["kind"] == "effect_card" and d["change_type"] == "updated"]
    removed_ids = [d["record_id"] for d in deltas if d["kind"] == "effect_card" and d["change_type"] == "removed"]
    if not (added_ids or updated_ids or removed_ids):
        return dict(
            compiled, kb_records_hash=new_kb_state["records_hash"],
            kb_revision=new_kb_state["revision"], optimizer_steps=0,
        )

    a_t = compiled["A_card"].clone()
    b_t = compiled["B_card"].clone()
    c_t = compiled["c_card"].clone()
    mask = compiled["active_mask"].clone()
    rec_to_slot = dict(compiled["record_to_slot"])
    card_to_slot = dict(compiled["card_to_slot"])
    slot_to_rec = list(compiled["slot_to_record"])
    slot_to_card = list(compiled["slot_to_card"])
    free_slots = list(compiled["free_slots"])
    device = a_t.device

    for rid in removed_ids:
        slot = rec_to_slot.pop(rid, None)
        if slot is None:
            continue
        old_cid = slot_to_card[slot]
        if old_cid is not None:
            card_to_slot.pop(old_cid, None)
        slot_to_rec[slot] = None
        slot_to_card[slot] = None
        mask[slot] = False
        a_t[slot].zero_()
        b_t[slot].zero_()
        c_t[slot].zero_()
        free_slots.append(slot)

    to_compile_ids = updated_ids + added_ids
    to_compile_recs = [get_record(new_kb_state, rid) for rid in to_compile_ids]
    if any(r is None for r in to_compile_recs):
        raise KeyError("changed effect_card missing from new_kb_state")

    with torch.no_grad():
        compiled_new = compile_skill_op_rows(
            to_compile_recs, params, compiled["enc_cfg"], compiled["symbol_cache"],
        )

    n_upd = len(updated_ids)
    for i, rid in enumerate(updated_ids):
        slot = rec_to_slot[rid]
        new_cid = to_compile_recs[i]["payload"]["card_id"]
        old_cid = slot_to_card[slot]
        if old_cid != new_cid:
            if old_cid is not None:
                card_to_slot.pop(old_cid, None)
            card_to_slot[new_cid] = slot
            slot_to_card[slot] = new_cid
        a_t[slot] = compiled_new["A_card"][i]
        b_t[slot] = compiled_new["B_card"][i]
        c_t[slot] = compiled_new["c_card"][i]
        mask[slot] = True

    append_list = []
    for j, rid in enumerate(added_ids):
        row_idx = n_upd + j
        cid = to_compile_recs[row_idx]["payload"]["card_id"]
        if free_slots:
            slot = free_slots.pop()
            rec_to_slot[rid] = slot
            card_to_slot[cid] = slot
            slot_to_rec[slot] = rid
            slot_to_card[slot] = cid
            a_t[slot] = compiled_new["A_card"][row_idx]
            b_t[slot] = compiled_new["B_card"][row_idx]
            c_t[slot] = compiled_new["c_card"][row_idx]
            mask[slot] = True
        else:
            append_list.append((rid, cid, row_idx))

    if append_list:
        base_slot = int(a_t.shape[0])
        idx_t = torch.tensor([x[2] for x in append_list], dtype=torch.long, device=device)
        a_t = torch.cat((a_t, compiled_new["A_card"][idx_t]), dim=0)
        b_t = torch.cat((b_t, compiled_new["B_card"][idx_t]), dim=0)
        c_t = torch.cat((c_t, compiled_new["c_card"][idx_t]), dim=0)
        mask = torch.cat((mask, torch.ones(len(append_list), dtype=torch.bool, device=device)), dim=0)
        for off, (rid, cid, _) in enumerate(append_list):
            slot = base_slot + off
            rec_to_slot[rid] = slot
            card_to_slot[cid] = slot
            slot_to_rec.append(rid)
            slot_to_card.append(cid)

    return {
        "A_card": a_t, "B_card": b_t, "c_card": c_t, "active_mask": mask,
        "record_to_slot": rec_to_slot, "card_to_slot": card_to_slot,
        "slot_to_record": slot_to_rec, "slot_to_card": slot_to_card,
        "free_slots": free_slots, "enc_cfg": compiled["enc_cfg"],
        "symbol_cache": compiled["symbol_cache"],
        "kb_records_hash": new_kb_state["records_hash"],
        "kb_revision": new_kb_state["revision"],
        "compiler_param_sha256": compiled["compiler_param_sha256"],
        "optimizer_steps": 0,
        "dynamic_weights": {"A_card": a_t, "B_card": b_t, "c_card": c_t},
    }


def compare_compiled_skill_ops(comp_a, comp_b):
    """Compare two compiled SkillOp bundles aligned by active record_id."""
    ids_a = set(comp_a["record_to_slot"].keys())
    ids_b = set(comp_b["record_to_slot"].keys())
    if ids_a != ids_b:
        return {"exact_id_match": False, "max_abs_err": float("inf")}
    if not ids_a:
        return {"exact_id_match": True, "active_count": 0, "max_abs_err": 0.0}
    ordered = sorted(ids_a)
    ia = torch.tensor([comp_a["record_to_slot"][r] for r in ordered],
                      dtype=torch.long, device=comp_a["A_card"].device)
    ib = torch.tensor([comp_b["record_to_slot"][r] for r in ordered],
                      dtype=torch.long, device=comp_b["A_card"].device)
    ea = float((comp_a["A_card"][ia] - comp_b["A_card"][ib]).abs().max().item())
    eb = float((comp_a["B_card"][ia] - comp_b["B_card"][ib]).abs().max().item())
    ec = float((comp_a["c_card"][ia] - comp_b["c_card"][ib]).abs().max().item())
    return {
        "exact_id_match": True, "active_count": len(ordered),
        "max_A_err": ea, "max_B_err": eb, "max_c_err": ec,
        "max_abs_err": max(ea, eb, ec),
    }
