"""Four-term anti-memorization meta-losses and frozen-core invariance guards (0 class)."""

from __future__ import annotations

import hashlib
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from dynareason_v2.protocol.aligned_st import tensor_raw_bytes


def compute_frozen_core_sha256(core_params: Mapping[str, torch.Tensor]) -> str:
    """Compute canonical byte SHA-256 across all frozen Tier-0 core parameters."""
    h = hashlib.sha256()
    for name in sorted(core_params.keys()):
        t = core_params[name]
        h.update(f"{name}:{tuple(t.shape)}:{t.dtype}".encode("utf-8"))
        h.update(tensor_raw_bytes(t))
    return h.hexdigest()


def assert_frozen_core_invariants(
    core_params: Mapping[str, torch.Tensor],
    expected_core_sha256: str,
) -> None:
    """Fail-closed guard enforcing requires_grad==False, grad is None, and byte-exact core_sha256."""
    for name, p in core_params.items():
        if p.requires_grad:
            raise AssertionError(f"Frozen core parameter '{name}' has requires_grad=True")
        if p.grad is not None:
            raise AssertionError(f"Frozen core parameter '{name}' received non-None gradient")
    actual_sha = compute_frozen_core_sha256(core_params)
    if actual_sha != expected_core_sha256:
        raise AssertionError(f"Frozen core_sha256 drifted: {actual_sha[:12]} != {expected_core_sha256[:12]}")


def paired_cf_flip_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    target_a: torch.Tensor,
    target_b: torch.Tensor,
    *,
    margin: float = 1.5,
    contrast_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Paired counterfactual policy-flip loss countering v1 FM-3 (SFT-only memorization).

    Combines cross-entropy on both worlds (Onto_A, Onto_B) with explicit contrastive flip margins
    forcing logits_a[y_a] - logits_a[y_b] >= margin and logits_b[y_b] - logits_b[y_a] >= margin.
    """
    la = logits_a.float()
    lb = logits_b.float()
    ya = target_a.long()
    yb = target_b.long()

    ce_a = F.cross_entropy(la, ya)
    ce_b = F.cross_entropy(lb, yb)

    idx = torch.arange(la.shape[0], device=la.device)
    margin_a = F.relu(float(margin) - (la[idx, ya] - la[idx, yb])).mean()
    margin_b = F.relu(float(margin) - (lb[idx, yb] - lb[idx, ya])).mean()
    flip_margin = 0.5 * (margin_a + margin_b)

    pa = F.softmax(la, dim=-1)
    pb = F.softmax(lb, dim=-1)
    sym_kl = 0.5 * (
        F.kl_div(F.log_softmax(la, dim=-1), pb.detach(), reduction="batchmean")
        + F.kl_div(F.log_softmax(lb, dim=-1), pa.detach(), reduction="batchmean")
    )
    # Cap KL bonus cleanly via margin-hinged repulsion so logits never explode
    kl_penalty = F.relu(0.5 - sym_kl)

    total = 0.5 * (ce_a + ce_b) + float(contrast_weight) * (flip_margin + 0.25 * kl_penalty)
    return {
        "loss": total,
        "ce": 0.5 * (ce_a + ce_b).detach(),
        "flip_margin": flip_margin.detach(),
    }


def abstain_zero_drift_loss(
    logits_with_onto: torch.Tensor,
    logits_base_frozen: torch.Tensor,
    abstain_prob: torch.Tensor,
    *,
    gate_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Force unrelated general CN/EN/terminal/vision queries to abstain with zero base KL drift."""
    log_p_onto = F.log_softmax(logits_with_onto.float(), dim=-1)
    p_base = F.softmax(logits_base_frozen.detach().float(), dim=-1)
    kl = F.kl_div(log_p_onto, p_base, reduction="batchmean")
    gate_pen = (1.0 - abstain_prob.float()).pow(2).mean()
    total = kl + float(gate_weight) * gate_pen
    return {
        "loss": total,
        "kl_drift": kl.detach(),
        "abstain_mean": abstain_prob.detach().float().mean(),
    }


def fact_margin_loss(
    fact_gates: torch.Tensor,
    pos_mask: torch.Tensor,
    *,
    margin: float = 0.75,
) -> dict[str, torch.Tensor]:
    """Hardest-wrong-fact margin loss over E_fact min-AND conjunctive gates [B, F]."""
    gates = fact_gates.float()
    pos = pos_mask.bool()
    neg = ~pos

    pos_vals = torch.where(pos, gates, torch.ones_like(gates)).min(dim=-1).values
    neg_vals = torch.where(neg, gates, torch.zeros_like(gates)).max(dim=-1).values
    has_both = pos.any(dim=-1) & neg.any(dim=-1)
    if not bool(has_both.any().item()):
        zero = gates.sum() * 0.0
        return {"loss": zero, "worst_margin": zero.detach()}

    raw_margin = pos_vals[has_both] - neg_vals[has_both]
    hinge = F.relu(float(margin) - raw_margin).mean()
    bce_pos = F.relu(0.95 - pos_vals[has_both]).mean()
    bce_neg = F.relu(neg_vals[has_both] - 0.05).mean()
    total = hinge + 0.5 * (bce_pos + bce_neg)
    return {
        "loss": total,
        "worst_margin": raw_margin.detach().min(),
    }


def router_isotropy_64way_loss(
    router_keys: torch.Tensor,
    *,
    num_ways: int = 64,
    tau: float = 10.0,
    max_off_diag: float = 0.55,
) -> dict[str, torch.Tensor]:
    """64-way symmetric full-sphere contrastive isotropy regularizer (counters v1 FM-1 blind cones)."""
    n_keys, dim = int(router_keys.shape[0]), int(router_keys.shape[1])
    if n_keys < 2:
        zero = router_keys.sum() * 0.0
        return {"loss": zero, "max_off_diag_cos": zero.detach()}

    keys = F.normalize(router_keys.float(), dim=-1, eps=1e-8)
    if n_keys > num_ways:
        # Deterministic strided slice up to num_ways for O(64^2) bounded cost
        step = max(1, n_keys // num_ways)
        keys = keys[::step][:num_ways]
    m = int(keys.shape[0])
    sim = torch.matmul(keys, keys.transpose(0, 1))
    labels = torch.arange(m, device=keys.device)
    logits = float(tau) * sim
    ce_sym = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels))

    off_mask = ~torch.eye(m, dtype=torch.bool, device=keys.device)
    off_cos = sim[off_mask]
    worst_off = off_cos.max()
    hinge = F.relu(off_cos - float(max_off_diag)).pow(2).mean()
    total = 0.25 * ce_sym + 2.0 * hinge
    return {
        "loss": total,
        "max_off_diag_cos": worst_off.detach(),
    }


def combine_meta_losses(
    cf_out: Mapping[str, torch.Tensor],
    abstain_out: Mapping[str, torch.Tensor],
    fact_out: Mapping[str, torch.Tensor],
    iso_out: Mapping[str, torch.Tensor],
    *,
    w_cf: float = 1.0,
    w_abstain: float = 1.0,
    w_fact: float = 0.5,
    w_iso: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    total = (
        float(w_cf) * cf_out["loss"]
        + float(w_abstain) * abstain_out["loss"]
        + float(w_fact) * fact_out["loss"]
        + float(w_iso) * iso_out["loss"]
    )
    breakdown = {
        "total": float(total.detach().item()),
        "cf_loss": float(cf_out["loss"].detach().item()),
        "cf_flip_margin": float(cf_out["flip_margin"].item()),
        "abstain_kl": float(abstain_out["kl_drift"].item()),
        "abstain_mean": float(abstain_out["abstain_mean"].item()),
        "fact_loss": float(fact_out["loss"].detach().item()),
        "fact_worst_margin": float(fact_out["worst_margin"].item()),
        "iso_max_cos": float(iso_out["max_off_diag_cos"].item()),
    }
    return total, breakdown
