"""Pure-functional Hybrid Ontology-MoE Hook Layer + isolated Tier-2 fast-weight memory (0 class)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from dynareason_v2.moe.fact_expert import forward_fact_experts_sparse, init_fact_query_params
from dynareason_v2.moe.router import init_router_params, route_ontology_experts
from dynareason_v2.moe.rule_expert import forward_rule_experts_sparse


def init_hook_layer_params(
    d_model: int,
    router_dim: int,
    fact_dim: int,
    *,
    tier2_dim: int = 32,
    seed: int = 0,
    init_gamma: float = 0.1,
    init_tau_router: float = 12.0,
    init_tau_fact: float = 24.0,
    init_bias_fact: float = -18.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Create explicit pure parameter dict for one Hybrid Ontology-MoE hook layer."""
    g = torch.Generator(device="cpu").manual_seed(seed + 101)
    scale_q = 1.0 / math.sqrt(max(d_model, 1))
    scale_o = 1.0 / math.sqrt(max(tier2_dim, 1))
    return {
        "router": init_router_params(d_model, router_dim, seed=seed, init_tau=init_tau_router, device=device, dtype=dtype),
        "fact_query": init_fact_query_params(
            d_model, fact_dim, seed=seed + 17, init_tau=init_tau_fact, init_bias=init_bias_fact, device=device, dtype=dtype
        ),
        "gamma": torch.tensor(float(init_gamma), device=device, dtype=torch.float32),
        "tier2_q": (torch.randn(tier2_dim, d_model, generator=g, dtype=torch.float32) * scale_q).to(device=device, dtype=dtype),
        "tier2_out": (torch.randn(d_model, tier2_dim, generator=g, dtype=torch.float32) * scale_o).to(device=device, dtype=dtype),
        "tier2_gamma": torch.tensor(0.1, device=device, dtype=torch.float32),
    }


def init_tier2_session_state(
    tier2_dim: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """Initialize isolated per-session Tier-2 Delta-Rule associative fast-weight matrix S_0 = 0."""
    return {
        "matrix": torch.zeros((tier2_dim, tier2_dim), device=device, dtype=dtype),
        "write_count": 0,
    }


def update_tier2_fast_weights(
    state: Mapping[str, Any],
    key_vec: torch.Tensor,
    val_vec: torch.Tensor,
    *,
    eta: float = 0.8,
    decay: float = 0.98,
) -> dict[str, Any]:
    """Pure Delta-Rule fast-weight update returning a new session state without mutating Tier-0/1/old state."""
    mat = state["matrix"].float()
    k = F.normalize(key_vec.to(device=mat.device, dtype=torch.float32).reshape(-1), dim=0, eps=1e-8)
    v = val_vec.to(device=mat.device, dtype=torch.float32).reshape(-1)
    pred = torch.matmul(mat, k)
    err = v - pred
    new_mat = float(decay) * mat + float(eta) * torch.outer(err, k)
    return {
        "matrix": new_mat.to(dtype=state["matrix"].dtype),
        "write_count": int(state.get("write_count", 0)) + 1,
    }


def read_tier2_fast_weights(
    h: torch.Tensor,
    tier2_state: Mapping[str, Any] | None,
    layer_params: Mapping[str, Any],
) -> torch.Tensor:
    """Read session-isolated Tier-2 fast weights; exact 0.0 when state is None or empty."""
    if tier2_state is None or int(tier2_state.get("write_count", 0)) == 0:
        return torch.zeros(h.shape, device=h.device, dtype=torch.float32)
    h_f = h.float()
    q_proj = layer_params["tier2_q"].to(device=h.device, dtype=torch.float32)
    out_proj = layer_params["tier2_out"].to(device=h.device, dtype=torch.float32)
    mat = tier2_state["matrix"].to(device=h.device, dtype=torch.float32)
    q = F.normalize(F.linear(h_f, q_proj), dim=-1, eps=1e-8)
    retrieved = torch.matmul(q, mat.transpose(-1, -2))
    gate = torch.tanh(layer_params["tier2_gamma"].to(device=h.device, dtype=torch.float32))
    return gate * F.linear(retrieved, out_proj)


def pack_bank_for_forward(
    bundle_or_shards: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Convert a .dkw v2 bundle or shard dict/list into ordered bank tensors for O(K) forward."""
    if bundle_or_shards is None:
        return {"shard_ids": (), "dynamic_keys": None, "shard_list": ()}
    if isinstance(bundle_or_shards, Mapping):
        shards_map = bundle_or_shards["shards"] if "shards" in bundle_or_shards else bundle_or_shards
        shard_ids = tuple(sorted(str(k) for k in shards_map.keys()))
        shard_list = tuple(shards_map[sid] for sid in shard_ids)
    else:
        ordered = sorted(bundle_or_shards, key=lambda s: str(s["shard_id"]))
        shard_ids = tuple(str(s["shard_id"]) for s in ordered)
        shard_list = tuple(ordered)

    if not shard_list:
        return {"shard_ids": (), "dynamic_keys": None, "shard_list": ()}

    keys = torch.stack([s["tensors"]["router_key"].float() for s in shard_list], dim=0)
    if device is not None:
        keys = keys.to(device=device)
    return {"shard_ids": shard_ids, "dynamic_keys": keys, "shard_list": shard_list}


def forward_ontology_moe_hook(
    h: torch.Tensor,
    base_ffn_out: torch.Tensor,
    layer_params: Mapping[str, Any],
    bank: Mapping[str, Any] | None,
    *,
    layer_idx: int,
    top_k: int = 2,
    abstain_threshold: float = 0.0,
    fact_gate_floor: float = 0.0,
    pinned_turn_weight: bool = False,
    tier2_state: Mapping[str, Any] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Combine frozen base FFN with external Hybrid Ontology-MoE (E_rule + E_fact) and optional Tier-2.

    Formula:
      h' = h + base_ffn_out + tanh(gamma) * (E_rule_sparse + E_fact_sparse) + Tier2_delta
    Guarantees exact 0.000000 external residual when bank is empty or Abstain zeros all weights.
    """
    base_sum = h + base_ffn_out
    dynamic_keys = None if bank is None else bank.get("dynamic_keys")
    shard_list = () if bank is None else bank.get("shard_list", ())

    route = route_ontology_experts(
        h,
        layer_params["router"],
        dynamic_keys,
        top_k=top_k,
        abstain_threshold=abstain_threshold,
    )
    if pinned_turn_weight and len(shard_list) > 0:
        eff_idx = torch.zeros((h.shape[0], h.shape[1], 1), device=h.device, dtype=torch.long)
        eff_w = torch.ones((h.shape[0], h.shape[1], 1), device=h.device, dtype=torch.float32)
        has_active = True
    else:
        eff_idx, eff_w = route["topk_indices"], route["topk_weights"]
        has_active = eff_w.numel() > 0 and bool((eff_w > 0.0).any().item())
    if has_active:
        rule_delta = forward_rule_experts_sparse(h, eff_idx, eff_w, shard_list, layer_idx=layer_idx)
        fact_delta = forward_fact_experts_sparse(h, layer_params["fact_query"], eff_idx, eff_w, shard_list, gate_floor=fact_gate_floor)
        gamma = torch.tanh(layer_params["gamma"].to(device=h.device, dtype=torch.float32))
        onto_delta = gamma * (rule_delta + fact_delta)
    else:
        rule_delta = torch.zeros(h.shape, device=h.device, dtype=torch.float32)
        fact_delta = torch.zeros(h.shape, device=h.device, dtype=torch.float32)
        onto_delta = torch.zeros(h.shape, device=h.device, dtype=torch.float32)

    t2_delta = read_tier2_fast_weights(h, tier2_state, layer_params)
    ext_total = onto_delta + t2_delta
    h_out = base_sum if (not has_active and (tier2_state is None or int(tier2_state.get("write_count", 0)) == 0)) else (base_sum + ext_total.to(dtype=base_sum.dtype))

    diag = {
        "topk_indices": route["topk_indices"],
        "topk_weights": route["topk_weights"],
        "abstain_prob": route["abstain_prob"],
        "max_cos": route["max_cos"],
        "rule_norm": float(rule_delta.detach().norm().item()),
        "fact_norm": float(fact_delta.detach().norm().item()),
        "tier2_norm": float(t2_delta.detach().norm().item()),
    }
    return h_out, diag
