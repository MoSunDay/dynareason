"""Pure-functional sparse Low-Rank SwiGLU Rule Expert E_rule (0 class)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


def forward_rule_expert_single(
    h: torch.Tensor,
    u_gate: torch.Tensor,
    u_up: torch.Tensor,
    v_down: torch.Tensor,
    *,
    scale: float = 1.0,
) -> torch.Tensor:
    """Compute Low-Rank SwiGLU residual E_rule(h) for a single shard and layer.

    Shapes:
      h:      [N, d_model]
      u_gate: [rank_rule, d_model]
      u_up:   [rank_rule, d_model]
      v_down: [d_model, rank_rule]
    """
    h_f = h.float()
    g = F.linear(h_f, u_gate.to(device=h.device, dtype=torch.float32))
    u = F.linear(h_f, u_up.to(device=h.device, dtype=torch.float32))
    mid = F.silu(g) * u
    out = F.linear(mid, v_down.to(device=h.device, dtype=torch.float32))
    return out * float(scale) if scale != 1.0 else out


def forward_rule_experts_sparse(
    h: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_weights: torch.Tensor,
    shard_list: Sequence[Mapping[str, Any]],
    *,
    layer_idx: int,
    scale: float = 1.0,
) -> torch.Tensor:
    """Execute E_rule strictly over active Top-K selected experts with positive weight.

    Unrouted experts are never read, guaranteeing O(K * rank_rule * d_model) compute
    and exact 0.000000 drift when unrouted experts are modified.
    """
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
        u_gate = tmap["rule_u_gate"][layer_idx]
        u_up = tmap["rule_u_up"][layer_idx]
        v_down = tmap["rule_v_down"][layer_idx]
        delta = forward_rule_expert_single(flat_h[tok_pos], u_gate, u_up, v_down, scale=scale)
        weights = flat_w[tok_pos, slot_pos].unsqueeze(-1)
        flat_out.index_add_(0, tok_pos, delta * weights)

    return out
