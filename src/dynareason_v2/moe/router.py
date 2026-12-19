"""Pure-functional Dynamic Prototype-Key Router with explicit Null/Abstain gate (0 class)."""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F


def init_router_params(
    d_model: int,
    router_dim: int,
    *,
    seed: int = 0,
    init_tau: float = 12.0,
    init_null_bias: float = 0.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Create explicit pure parameter dict for a dynamic prototype-key router."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    scale = 1.0 / math.sqrt(max(d_model, 1))
    q_proj = (torch.randn(router_dim, d_model, generator=g, dtype=torch.float32) * scale).to(device=device, dtype=dtype)
    null_key = torch.randn(router_dim, generator=g, dtype=torch.float32)
    null_key = (null_key / null_key.norm().clamp(min=1e-8)).to(device=device, dtype=dtype)
    log_tau = torch.tensor(math.log(max(init_tau, 1e-3)), device=device, dtype=torch.float32)
    null_bias = torch.tensor(float(init_null_bias), device=device, dtype=torch.float32)
    return {
        "q_proj": q_proj,
        "null_key": null_key,
        "log_tau": log_tau,
        "null_bias": null_bias,
    }


def route_ontology_experts(
    h: torch.Tensor,
    router_params: Mapping[str, torch.Tensor],
    dynamic_keys: torch.Tensor | None,
    *,
    top_k: int = 2,
    abstain_threshold: float = 0.0,
    tau_override: float | None = None,
) -> dict[str, torch.Tensor]:
    """Route hidden states h [..., d_model] over M dynamic keys [M, router_dim] + Null/Abstain.

    Supports arbitrary dynamic M (including M == 0) with zero parameter reshaping.
    When M == 0 or all top-K similarities fall below abstain_threshold, topk_weights are exact 0.0.
    """
    lead_shape = h.shape[:-1]
    device = h.device
    if dynamic_keys is None or dynamic_keys.numel() == 0 or dynamic_keys.shape[0] == 0:
        return {
            "topk_indices": torch.empty((*lead_shape, 0), dtype=torch.long, device=device),
            "topk_weights": torch.empty((*lead_shape, 0), dtype=torch.float32, device=device),
            "abstain_prob": torch.ones(lead_shape, dtype=torch.float32, device=device),
            "all_scores": torch.empty((*lead_shape, 0), dtype=torch.float32, device=device),
            "all_cos": torch.empty((*lead_shape, 0), dtype=torch.float32, device=device),
            "null_score": torch.zeros(lead_shape, dtype=torch.float32, device=device),
            "max_cos": torch.zeros(lead_shape, dtype=torch.float32, device=device),
        }

    h_f32 = h.float()
    q_proj = router_params["q_proj"].to(device=device, dtype=torch.float32)
    null_key = F.normalize(router_params["null_key"].to(device=device, dtype=torch.float32), dim=-1, eps=1e-8)
    keys_f32 = F.normalize(dynamic_keys.to(device=device, dtype=torch.float32), dim=-1, eps=1e-8)

    q = F.normalize(F.linear(h_f32, q_proj), dim=-1, eps=1e-8)
    tau = (
        torch.tensor(float(tau_override), device=device, dtype=torch.float32)
        if tau_override is not None
        else router_params["log_tau"].to(device=device, dtype=torch.float32).exp().clamp(min=0.5, max=64.0)
    )
    null_bias = router_params["null_bias"].to(device=device, dtype=torch.float32)

    all_cos = torch.matmul(q, keys_f32.transpose(-1, -2))
    all_scores = tau * all_cos
    null_cos = torch.matmul(q, null_key)
    null_score = tau * null_cos + null_bias

    m_experts = int(keys_f32.shape[0])
    k_eff = max(1, min(int(top_k), m_experts))
    topk_cos, topk_indices = torch.topk(all_cos, k=k_eff, dim=-1)
    topk_scores = tau * topk_cos

    joint_logits = torch.cat([topk_scores, null_score.unsqueeze(-1)], dim=-1)
    joint_probs = F.softmax(joint_logits, dim=-1)
    topk_weights = joint_probs[..., :-1]
    abstain_prob = joint_probs[..., -1]

    if abstain_threshold > 0.0:
        keep_mask = topk_cos >= float(abstain_threshold)
        topk_weights = torch.where(keep_mask, topk_weights, torch.zeros_like(topk_weights))
        abstain_prob = 1.0 - topk_weights.sum(dim=-1)

    return {
        "topk_indices": topk_indices,
        "topk_weights": topk_weights,
        "abstain_prob": abstain_prob,
        "all_scores": all_scores,
        "all_cos": all_cos,
        "null_score": null_score,
        "max_cos": topk_cos[..., 0],
    }
