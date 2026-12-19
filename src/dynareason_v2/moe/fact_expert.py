"""Pure-functional sparse min-AND Key-Value Fact Expert E_fact (DynFFN) (0 class)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


def init_fact_query_params(
    d_model: int,
    fact_dim: int,
    *,
    seed: int = 0,
    init_tau: float = 24.0,
    init_bias: float = -18.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize query projections and steep v1-proven min-AND gate parameters (tau>=23, bias in [-24,-16])."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale = 1.0 / math.sqrt(max(d_model, 1))
    q_subj = (torch.randn(fact_dim, d_model, generator=g, dtype=torch.float32) * scale).to(device=device, dtype=dtype)
    q_rel = (torch.randn(fact_dim, d_model, generator=g, dtype=torch.float32) * scale).to(device=device, dtype=dtype)
    log_tau = torch.tensor(math.log(max(init_tau, 1.0)), device=device, dtype=torch.float32)
    bias = torch.tensor(float(init_bias), device=device, dtype=torch.float32)
    return {
        "q_subj": q_subj,
        "q_rel": q_rel,
        "log_tau": log_tau,
        "bias": bias,
    }


def forward_fact_expert_single(
    h: torch.Tensor,
    fact_params: Mapping[str, torch.Tensor],
    k_subj: torch.Tensor,
    k_rel: torch.Tensor,
    v_obj: torch.Tensor,
    fact_mask: torch.Tensor,
    *,
    gate_floor: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact min-AND conjunctive Key-Value retrieval E_fact(h) for one shard.

    Gate: g_r = sigmoid(tau * min(<q_s(h), k_s,r>, <q_r(h), k_r,r>) + bias) * mask_r.
    Returns (delta [N, d_model], gate [N, F_e]).
    """
    device = h.device
    h_f = h.float()
    mask_f = (fact_mask.to(device=device) > 0).float()
    if not bool((mask_f > 0).any().item()):
        return torch.zeros_like(h_f), torch.zeros((h_f.shape[0], fact_mask.shape[0]), device=device, dtype=torch.float32)

    qs = F.normalize(F.linear(h_f, fact_params["q_subj"].to(device=device, dtype=torch.float32)), dim=-1, eps=1e-8)
    qr = F.normalize(F.linear(h_f, fact_params["q_rel"].to(device=device, dtype=torch.float32)), dim=-1, eps=1e-8)
    ks = F.normalize(k_subj.to(device=device, dtype=torch.float32), dim=-1, eps=1e-8)
    kr = F.normalize(k_rel.to(device=device, dtype=torch.float32), dim=-1, eps=1e-8)
    vo = v_obj.to(device=device, dtype=torch.float32)

    tau = fact_params["log_tau"].to(device=device, dtype=torch.float32).exp().clamp(min=4.0, max=64.0)
    bias = fact_params["bias"].to(device=device, dtype=torch.float32)

    sim_s = torch.matmul(qs, ks.transpose(-1, -2))
    sim_r = torch.matmul(qr, kr.transpose(-1, -2))
    conj = torch.minimum(sim_s, sim_r)
    gate = torch.sigmoid(tau * conj + bias) * mask_f.unsqueeze(0)
    if gate_floor > 0.0:
        gate = torch.where(gate >= float(gate_floor), gate, torch.zeros_like(gate))

    denom = gate.sum(dim=-1, keepdim=True) + 1.0
    out = torch.matmul(gate / denom, vo)
    return out, gate


def forward_fact_experts_sparse(
    h: torch.Tensor,
    fact_params: Mapping[str, torch.Tensor],
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    shard_list: Sequence[Mapping[str, Any]],
    *,
    gate_floor: float = 0.0,
) -> torch.Tensor:
    """Execute E_fact strictly over active Top-K routed shards with positive weight."""
    out = torch.zeros(h.shape, device=h.device, dtype=torch.float32)
    if topk_indices.numel() == 0 or not shard_list:
        return out

    flat_h = h.reshape(-1, h.shape[-1])
    flat_idx = topk_indices.reshape(-1, topk_indices.shape[-1])
    flat_w = topk_weights.reshape(-1, topk_weights.shape[-1])
    flat_out = out.reshape(-1, h.shape[-1])

    positive_mask = flat_w > 0.0
    if not bool(positive_mask.any().item()):
        return out

    active_experts = torch.unique(flat_idx[positive_mask]).tolist()
    for exp_id in active_experts:
        exp_int = int(exp_id)
        hit = (flat_idx == exp_int) & positive_mask
        tok_pos, slot_pos = torch.nonzero(hit, as_tuple=True)
        if tok_pos.numel() == 0:
            continue
        tmap = shard_list[exp_int]["tensors"]
        delta, _ = forward_fact_expert_single(
            flat_h[tok_pos],
            fact_params,
            tmap["fact_k_subj"],
            tmap["fact_k_rel"],
            tmap["fact_v_obj"],
            tmap["fact_mask"],
            gate_floor=gate_floor,
        )
        weights = flat_w[tok_pos, slot_pos].unsqueeze(-1)
        flat_out.index_add_(0, tok_pos, delta * weights)

    return out
