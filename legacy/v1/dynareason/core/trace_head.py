"""Optional Constrained Reasoning Trace Head (<kb_cite>) & Causal Faithfulness Audit (TODO #12).

Pure functional module (zero classes; strictly <= 400 lines).
Zero overhead when disabled in real-time combat. When enabled for designer
debugging or replay coaching, emits a grammar-constrained, strictly parseable
micro-trace pointing exclusively to live Tier-1 dynamic KB records:
    [<cite:fact_id>, ..., <check:speed|counter|lethal|resist>, <act:unit,card,target>]
and audits Causal Faithfulness by temporarily masking cited dynamic weight slots
(with frozen core SHA-256 locked and optimizer_steps == 0).
"""

import math
import re

import torch
import torch.nn.functional as F

from dynareason.eval_metrics import core_parameter_sha256, kl_divergence

CHECK_TYPES = ("speed", "counter", "lethal", "resist")
_CITE_RE = re.compile(r"^<cite:([A-Za-z0-9_.\-/:]+)>$")
_CHECK_RE = re.compile(r"^<check:(speed|counter|lethal|resist)>$")
_ACT_RE = re.compile(r"^<act:([A-Za-z0-9_.\-/:]+),([A-Za-z0-9_.\-/:]+),([A-Za-z0-9_.\-/:]+)>$")


def _init_w(out_d, in_d, gen, device, scale=1.0, requires_grad=True):
    std = math.sqrt(2.0 / max(in_d + out_d, 1)) * float(scale)
    w = torch.randn((int(out_d), int(in_d)), generator=gen, dtype=torch.float32) * std
    return w.to(device).requires_grad_(requires_grad)


def _init_b(dim, device, fill=0.0, requires_grad=True):
    return torch.full((int(dim),), float(fill), dtype=torch.float32, device=device).requires_grad_(requires_grad)


def init_trace_head_params(d_model=256, seed=1234, device="cpu", requires_grad=True):
    """Initialize lightweight pure-functional parameters for the optional <kb_cite> trace head."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    d = int(d_model)
    hid = max(d // 2, 64)
    return {
        "check.w1": _init_w(hid, d + 4, gen, device, requires_grad=requires_grad),
        "check.b1": _init_b(hid, device, requires_grad=requires_grad),
        "check.w2": _init_w(len(CHECK_TYPES), hid, gen, device, scale=0.5, requires_grad=requires_grad),
        "check.b2": _init_b(len(CHECK_TYPES), device, requires_grad=requires_grad),
        "cite.slot_q.w": _init_w(d, d, gen, device, scale=0.5, requires_grad=requires_grad),
        "cite.slot_q.b": _init_b(d, device, requires_grad=requires_grad),
    }


def freeze_trace_head_params(params):
    return {k: v.detach().requires_grad_(False) for k, v in params.items()}


def aggregate_kb_slot_attributions(kb_trace, num_kb_slots, active_mask=None, batch_idx=0):
    """Aggregate sparse Top-K dynamic FFN retrieval weights across all reasoning steps.

    Handles both:
      - M3 trace format: list of {"top_slots": [B, K], "top_weights": [B, K]}
      - LoopedBackbone kb_reads format: list[step] of list[layer] of {"top_slots": [B, M, K], "top_weights": [B, M, K]}
    Returns:
      1D float tensor [num_kb_slots] of strictly active cumulative causal gate weights.
    """
    n_s = int(num_kb_slots)
    scores = torch.zeros(n_s, dtype=torch.float32)
    b = int(batch_idx)

    def _accum_entry(entry):
        slots = entry["top_slots"][b].detach().reshape(-1).to(dtype=torch.long, device="cpu")
        weights = entry["top_weights"][b].detach().reshape(-1).to(dtype=torch.float32, device="cpu")
        valid = (slots >= 0) & (slots < n_s)
        if bool(valid.any().item()):
            scores.scatter_add_(0, slots[valid], weights[valid].clamp_min(0.0))

    if kb_trace:
        for item in kb_trace:
            if isinstance(item, dict) and "top_slots" in item:
                _accum_entry(item)
            elif isinstance(item, (list, tuple)):
                for sub in item:
                    if isinstance(sub, dict) and "top_slots" in sub:
                        _accum_entry(sub)

    if active_mask is not None:
        am = active_mask.detach().to(dtype=torch.bool, device="cpu").reshape(-1)[:n_s]
        scores = torch.where(am, scores, torch.full_like(scores, -1e9))
    return scores


def select_check_type(pooled_h=None, trace_params=None, mech_signals=None, allowed_checks=None):
    """Grammar-constrained check selector over CHECK_TYPES = (speed, counter, lethal, resist)."""
    logits = torch.zeros(len(CHECK_TYPES), dtype=torch.float32)
    if mech_signals is not None:
        # mech_signals: optional dict with speed_score, counter_score, lethal_score, resist_score
        sig_vec = torch.tensor([
            float(mech_signals.get("speed", 0.0)),
            float(mech_signals.get("counter", 0.0)),
            float(mech_signals.get("lethal", 0.0)),
            float(mech_signals.get("resist", 0.0)),
        ], dtype=torch.float32)
        logits = logits + sig_vec
    else:
        sig_vec = torch.zeros(4, dtype=torch.float32)

    if pooled_h is not None and trace_params is not None:
        h = pooled_h.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
        w1 = trace_params["check.w1"].detach().to("cpu")
        if int(h.shape[0]) + 4 == int(w1.shape[1]):
            inp = torch.cat((h, sig_vec), dim=0)
            hid = F.gelu(F.linear(inp, w1, trace_params["check.b1"].detach().to("cpu")))
            learned = F.linear(hid, trace_params["check.w2"].detach().to("cpu"),
                               trace_params["check.b2"].detach().to("cpu"))
            logits = logits + (learned if mech_signals is None else 0.15 * learned)

    if allowed_checks is not None:
        allowed_set = set(allowed_checks)
        for i, cname in enumerate(CHECK_TYPES):
            if cname not in allowed_set:
                logits[i] = -1e9
    idx = int(logits.argmax().item())
    probs = F.softmax(logits, dim=-1)
    return CHECK_TYPES[idx], float(probs[idx].item())


def _sanitize_token_id(raw_id):
    cleaned = re.sub(r"[^A-Za-z0-9_.\-/:]", "_", str(raw_id).strip())
    return cleaned if cleaned else "unknown"


def decode_constrained_trace(kb_trace, slot_to_id, action_tuple,
                             active_mask=None, batch_idx=0, max_cites=3,
                             min_cite_weight=1e-3, pooled_h=None,
                             trace_params=None, mech_signals=None,
                             kb_keys=None, fallback_top1=True):
    """Decode a 100% grammar-valid, hallucination-free micro-trace via FSM logit masking.

    Grammar FSM:
      S0 (CITE, 1..max_cites): Pointer over live active Tier-1 KB slots only (0 hallucination).
      S1 (CHECK, exactly 1):   Closed 4-way mask over {speed, counter, lethal, resist}.
      S2 (ACT, exactly 1):     Legal (unit, card, target) tuple from decision head.
    """
    n_slots = len(slot_to_id)
    if n_slots == 0:
        raise ValueError("slot_to_id must be non-empty for grounded <kb_cite> decoding")

    # Build strict active-slot boolean mask (blocks tombstoned/inactive/missing IDs)
    valid_mask = torch.tensor([bool(fid) for fid in slot_to_id], dtype=torch.bool)
    if active_mask is not None:
        am = active_mask.detach().to(dtype=torch.bool, device="cpu").reshape(-1)[:n_slots]
        valid_mask = valid_mask & am
    if not bool(valid_mask.any().item()):
        raise ValueError("no active KB slots available for <kb_cite> pointer")

    scores = aggregate_kb_slot_attributions(kb_trace, n_slots, active_mask=valid_mask, batch_idx=batch_idx)
    if pooled_h is not None and trace_params is not None and kb_keys is not None:
        h = pooled_h.detach().to(dtype=torch.float32, device="cpu").reshape(-1)
        wq = trace_params["cite.slot_q.w"].detach().to("cpu")
        if int(h.shape[0]) == int(wq.shape[1]) and int(kb_keys.shape[-1]) == int(wq.shape[0]):
            q = F.normalize(F.linear(h, wq, trace_params["cite.slot_q.b"].detach().to("cpu")), dim=-1, eps=1e-6)
            k_cpu = F.normalize(kb_keys.detach().to(dtype=torch.float32, device="cpu"), dim=-1, eps=1e-6)
            ptr_bonus = torch.matmul(k_cpu, q) * 0.05
            scores = torch.where(valid_mask, scores + ptr_bonus.clamp_min(0.0), scores)

    # FSM State 0: Constrained Top-K pointer over active KB slots only
    k_pick = min(max(int(max_cites), 1), int(valid_mask.sum().item()))
    masked_scores = torch.where(valid_mask, scores, torch.full_like(scores, -1e9))
    top_vals, top_idxs = torch.topk(masked_scores, k=k_pick)

    cited_slots = []
    cited_ids = []
    cited_weights = []
    for val, sidx in zip(top_vals.tolist(), top_idxs.tolist()):
        if not bool(valid_mask[sidx].item()):
            continue
        if len(cited_slots) > 0 and float(val) < float(min_cite_weight):
            break
        if len(cited_slots) == 0 and float(val) <= 0.0 and not fallback_top1:
            break
        cited_slots.append(int(sidx))
        cited_ids.append(_sanitize_token_id(slot_to_id[int(sidx)]))
        cited_weights.append(round(float(max(val, 0.0)), 6))

    # FSM State 1: Constrained Check token
    check_name, check_conf = select_check_type(
        pooled_h=pooled_h, trace_params=trace_params, mech_signals=mech_signals,
    )

    # FSM State 2: Legal Action tuple
    unit_id, card_id, target_id = (_sanitize_token_id(x) for x in action_tuple)
    tokens = ["<cite:%s>" % fid for fid in cited_ids] + [
        "<check:%s>" % check_name,
        "<act:%s,%s,%s>" % (unit_id, card_id, target_id),
    ]
    trace_str = "[%s]" % ", ".join(tokens)
    return {
        "trace_str": trace_str,
        "tokens": tokens,
        "cited_slots": cited_slots,
        "cited_fact_ids": cited_ids,
        "cited_weights": cited_weights,
        "check": check_name,
        "check_confidence": round(check_conf, 6),
        "act": (unit_id, card_id, target_id),
    }


def parse_and_validate_trace(trace_str, active_fact_ids, valid_units=None,
                             valid_cards=None, valid_targets=None):
    """Strictly parse and validate a micro-trace string against live active KB IDs."""
    errors = []
    s = str(trace_str).strip()
    if not (s.startswith("[") and s.endswith("]")):
        return {"valid": False, "hallucinated_ids": [], "errors": ["missing outer brackets"], "parsed": None}
    inner = s[1:-1].strip()
    if not inner:
        return {"valid": False, "hallucinated_ids": [], "errors": ["empty trace"], "parsed": None}
    parts = [p.strip() for p in inner.split(", <")]
    tokens = [parts[0]] + ["<" + p for p in parts[1:]]

    state = 0  # 0=expect cite, 1=expect check, 2=expect act, 3=done
    cites = []
    check = None
    act = None
    for tok in tokens:
        m_cite = _CITE_RE.match(tok)
        m_chk = _CHECK_RE.match(tok)
        m_act = _ACT_RE.match(tok)
        if m_cite and state == 0:
            cites.append(m_cite.group(1))
        elif m_chk and state == 0 and len(cites) >= 1:
            check = m_chk.group(1)
            state = 2
        elif m_act and state == 2:
            act = (m_act.group(1), m_act.group(2), m_act.group(3))
            state = 3
        else:
            errors.append("grammar violation at token %r (state=%d)" % (tok, state))

    if state != 3:
        errors.append("incomplete trace grammar (final state=%d)" % state)
    active_set = set(active_fact_ids)
    hallucinated = [fid for fid in cites if fid not in active_set]
    if hallucinated:
        errors.append("hallucinated non-active fact_ids: %s" % hallucinated)
    if act is not None:
        if valid_units is not None and act[0] not in valid_units:
            errors.append("invalid unit_id: %s" % act[0])
        if valid_cards is not None and act[1] not in valid_cards:
            errors.append("invalid card_id: %s" % act[1])
        if valid_targets is not None and act[2] not in valid_targets:
            errors.append("invalid target_id: %s" % act[2])

    return {
        "valid": len(errors) == 0,
        "syntax_valid": (state == 3) and not any("grammar" in e or "incomplete" in e for e in errors),
        "hallucinated_ids": hallucinated,
        "errors": errors,
        "parsed": {"cites": cites, "check": check, "act": act} if state == 3 else None,
    }


def audit_causal_faithfulness(eval_with_mask_fn, traces, num_kb_slots,
                              frozen_params=None, min_prob_drop=0.05,
                              placebo_slots_list=None, device="cpu"):
    """Audit Causal Faithfulness by temporarily masking cited Tier-1 dynamic KB weight slots.

    Args:
        eval_with_mask_fn: callable(kb_slot_mask: Tensor[N_cases, num_kb_slots] bool) -> probs [N_cases, A].
        traces: list of trace dicts from decode_constrained_trace (length N_cases).
        num_kb_slots: total slots in Tier-1 dynamic weights.
        frozen_params: optional frozen core param dict to verify byte-exact SHA-256 lock.
        min_prob_drop: minimum drop in chosen-action probability to count as causally faithful.
        placebo_slots_list: optional list[list[int]] of uncited slots for specificity control.
    Returns:
        Structured causal faithfulness audit report dict.
    """
    n_cases = len(traces)
    sha0 = core_parameter_sha256(frozen_params) if frozen_params is not None else None
    full_mask = torch.ones((n_cases, int(num_kb_slots)), dtype=torch.bool, device=device)
    cite_mask = full_mask.clone()
    for i, tr in enumerate(traces):
        for sidx in tr["cited_slots"]:
            cite_mask[i, int(sidx)] = False

    with torch.no_grad():
        base_probs = eval_with_mask_fn(full_mask)
        masked_probs = eval_with_mask_fn(cite_mask)

    base_act = base_probs.argmax(dim=-1)
    masked_act = masked_probs.argmax(dim=-1)
    idx_ar = torch.arange(n_cases, device=base_probs.device)
    p0 = base_probs[idx_ar, base_act]
    p1 = masked_probs[idx_ar, base_act]
    prob_drop = (p0 - p1).clamp_min(0.0)
    flipped = (masked_act != base_act)
    faithful = flipped | (prob_drop >= float(min_prob_drop))

    kls = [
        kl_divergence(a, b)
        for a, b in zip(base_probs.detach().cpu().tolist(), masked_probs.detach().cpu().tolist())
    ]
    report = {
        "cases": n_cases,
        "faithfulness_rate": round(float(faithful.float().mean().item()), 6),
        "action_flip_rate": round(float(flipped.float().mean().item()), 6),
        "mean_prob_drop": round(float(prob_drop.mean().item()), 6),
        "mean_kl_shift": round(float(sum(kls) / max(n_cases, 1)), 6),
        "min_prob_drop_threshold": float(min_prob_drop),
        "optimizer_steps": 0,
    }

    if placebo_slots_list is not None:
        plac_mask = full_mask.clone()
        for i, pslots in enumerate(placebo_slots_list):
            for sidx in pslots:
                plac_mask[i, int(sidx)] = False
        with torch.no_grad():
            plac_probs = eval_with_mask_fn(plac_mask)
        plac_act = plac_probs.argmax(dim=-1)
        p_plac = plac_probs[idx_ar, base_act]
        plac_drop = (p0 - p_plac).clamp_min(0.0)
        plac_flip = (plac_act != base_act)
        plac_hit = plac_flip | (plac_drop >= float(min_prob_drop))
        report["placebo_impact_rate"] = round(float(plac_hit.float().mean().item()), 6)
        report["placebo_mean_prob_drop"] = round(float(plac_drop.mean().item()), 6)
        report["causal_specificity_gap"] = round(
            report["faithfulness_rate"] - report["placebo_impact_rate"], 6,
        )

    if frozen_params is not None:
        sha1 = core_parameter_sha256(frozen_params)
        assert sha0 == sha1, "frozen core SHA-256 mutated during causal faithfulness audit"
        report["frozen_sha_unchanged"] = True
        report["parameter_sha256"] = sha0
    return report
