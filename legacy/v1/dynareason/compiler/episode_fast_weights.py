"""Tier-2 Episode Fast Weights via pure-functional Delta-Rule associative memory.

Zero classes; strictly <= 400 lines.
Maintains a tiny KB-sized per-battle associative matrix S_t [H, d_v, d_k]
updated online in microseconds as fog-of-war enemy intel is revealed:
    S_t = lambda * S_{t-1} + eta * (v_t - S_{t-1} k_hat_t) k_hat_t^T
Never mutates Tier-0 frozen core or Tier-1 compiled KB weights, and resets to
exact zero between battles.
"""

import math

import torch
import torch.nn.functional as F


def _init_linear(out_dim, in_dim, gen, device, scale=1.0):
    w = torch.randn((out_dim, in_dim), generator=gen, dtype=torch.float32)
    w = w * (math.sqrt(2.0 / max(in_dim, 1)) * scale)
    b = torch.zeros(out_dim, dtype=torch.float32)
    return w.to(device), b.to(device)


def init_fast_weight_params(obs_dim=32, query_dim=32, num_heads=4,
                            d_k=16, d_v=16, seed=1234, device="cpu"):
    """Initialize pure-functional Tier-0 projections that drive Tier-2 fast weights."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    h, dk, dv = int(num_heads), int(d_k), int(d_v)
    hk, hv = h * dk, h * dv
    kw, kb = _init_linear(hk, obs_dim, gen, device)
    vw, vb = _init_linear(hv, obs_dim, gen, device)
    ew, eb = _init_linear(h, obs_dim, gen, device, scale=0.3)
    dw, db = _init_linear(h, obs_dim, gen, device, scale=0.3)
    eb = eb + 0.85
    db = db + 3.0
    params = {
        "write_proj.w": torch.cat((kw, vw, ew, dw), dim=0),
        "write_proj.b": torch.cat((kb, vb, eb, db), dim=0),
        "q_proj.w": _init_linear(hk, query_dim, gen, device)[0],
        "q_proj.b": torch.zeros(hk, dtype=torch.float32, device=device),
        "_meta_fw": torch.tensor([h, dk, dv], dtype=torch.int64, device=device),
    }
    return params


def freeze_fast_weight_params(params):
    return {k: v.detach().requires_grad_(False) for k, v in params.items()}


def new_episode_fast_weights(num_heads=4, d_k=16, d_v=16, device="cpu", episode_id="ep-0"):
    """Create a fresh zero-initialized Tier-2 per-battle fast-weight state."""
    s_mat = torch.zeros((int(num_heads), int(d_v), int(d_k)), dtype=torch.float32, device=device)
    return {
        "tier": 2,
        "episode_id": str(episode_id),
        "S": s_mat,
        "num_heads": int(num_heads),
        "d_k": int(d_k),
        "d_v": int(d_v),
        "turn": 0,
        "events_written": 0,
        "footprint_bytes": int(s_mat.numel() * s_mat.element_size()),
    }


def delta_rule_step(s_prev, k, v, eta=1.0, decay=1.0):
    """Pure-functional Delta-Rule update (supports unbatched [H, d] or batched [B, H, d]).

    S_t = decay * S_{t-1} + eta * (v_t - S_{t-1} k_hat_t) k_hat_t^T
    Overwrites stale associations on the same key without Hebbian drift.
    """
    k_hat = F.normalize(k, dim=-1)
    if s_prev.ndim == 3:
        # Unbatched fast path: S [H, d_v, d_k], k_hat [H, d_k], v [H, d_v]
        pred = torch.bmm(s_prev, k_hat.unsqueeze(-1)).squeeze(-1)
        err = v - pred
        if isinstance(eta, torch.Tensor):
            err = err * eta.unsqueeze(-1)
        else:
            err = err * float(eta)
        delta = torch.bmm(err.unsqueeze(-1), k_hat.unsqueeze(-2))
        if isinstance(decay, torch.Tensor):
            return s_prev * decay.unsqueeze(-1).unsqueeze(-1) + delta
        return (s_prev if float(decay) == 1.0 else s_prev * float(decay)) + delta
    if s_prev.ndim == 4:
        # Batched differentiable training path: S [B, H, d_v, d_k], k_hat [B, H, d_k], v [B, H, d_v]
        pred = torch.einsum("bhvk,bhk->bhv", s_prev, k_hat)
        err = v - pred
        if isinstance(eta, torch.Tensor):
            err = err * eta.unsqueeze(-1)
        else:
            err = err * float(eta)
        delta = torch.einsum("bhv,bhk->bhvk", err, k_hat)
        if isinstance(decay, torch.Tensor):
            return s_prev * decay.unsqueeze(-1).unsqueeze(-1) + delta
        return (s_prev if float(decay) == 1.0 else s_prev * float(decay)) + delta
    raise ValueError("S must have 3 or 4 dims, got %d" % s_prev.ndim)


def read_fast_weights(s_mat, q_k):
    """Associative readout v_hat = S @ q_k_hat (supports [H, d_k] or [B, H, d_k])."""
    q_hat = F.normalize(q_k, dim=-1)
    if s_mat.ndim == 3:
        return torch.bmm(s_mat, q_hat.unsqueeze(-1)).squeeze(-1)
    if s_mat.ndim == 4:
        return torch.einsum("bhvk,bhk->bhv", s_mat, q_hat)
    raise ValueError("S must have 3 or 4 dims, got %d" % s_mat.ndim)


def project_observation_to_kv(obs_vec, fw_params, dims=None):
    """Fused single-GEMM projection obs_vec [..., obs_dim] -> (k, v, eta, decay)."""
    if dims is None:
        meta = fw_params["_meta_fw"].tolist()
        h, d_k, d_v = meta[0], meta[1], meta[2]
    else:
        h, d_k, d_v = dims
    hk, hv = h * d_k, h * d_v
    prefix = obs_vec.shape[:-1]
    fused = F.linear(obs_vec, fw_params["write_proj.w"], fw_params["write_proj.b"])
    k = fused[..., :hk].view(*prefix, h, d_k)
    v = fused[..., hk:hk + hv].view(*prefix, h, d_v)
    gates = torch.sigmoid(fused[..., hk + hv:])
    return k, v, gates[..., :h], gates[..., h:]


def project_query_to_k(query_vec, fw_params, dims=None):
    """Project decision query [..., query_dim] -> multi-head key [..., H, d_k]."""
    if dims is None:
        meta = fw_params["_meta_fw"].tolist()
        h, d_k = meta[0], meta[1]
    else:
        h, d_k = dims[0], dims[1]
    prefix = query_vec.shape[:-1]
    return F.linear(query_vec, fw_params["q_proj.w"], fw_params["q_proj.b"]).view(*prefix, h, d_k)


def update_episode_fast_weights(ep_state, k, v, eta=1.0, decay=1.0, advance_turn=True):
    """Pure-functional immutable episode fast-weight update returning a new state."""
    s_next = delta_rule_step(ep_state["S"], k, v, eta=eta, decay=decay)
    return {
        "tier": 2,
        "episode_id": ep_state["episode_id"],
        "S": s_next,
        "num_heads": ep_state["num_heads"],
        "d_k": ep_state["d_k"],
        "d_v": ep_state["d_v"],
        "turn": ep_state["turn"] + (1 if advance_turn else 0),
        "events_written": ep_state["events_written"] + 1,
        "footprint_bytes": ep_state["footprint_bytes"],
    }


def write_observation_event(ep_state, obs_vec, fw_params, advance_turn=True):
    """Project one turn observation and write it into Tier-2 fast weights."""
    k, v, eta, decay = project_observation_to_kv(obs_vec, fw_params, (ep_state["num_heads"], ep_state["d_k"], ep_state["d_v"]))
    return update_episode_fast_weights(ep_state, k, v, eta=eta, decay=decay, advance_turn=advance_turn)


def query_episode_memory(ep_state, query_vec, fw_params):
    """Read flattened multi-head fog-of-war memory vector [H * d_v] from Tier-2 S_t."""
    q_k = project_query_to_k(query_vec, fw_params, (ep_state["num_heads"], ep_state["d_k"]))
    readout = read_fast_weights(ep_state["S"], q_k)
    return readout.reshape(*query_vec.shape[:-1], -1)


def reset_episode_fast_weights(ep_state, next_episode_id=None):
    """Zero-clear Tier-2 state between battles with zero residual leakage."""
    eid = next_episode_id if next_episode_id is not None else ("%s:reset" % ep_state["episode_id"])
    return new_episode_fast_weights(
        num_heads=ep_state["num_heads"],
        d_k=ep_state["d_k"],
        d_v=ep_state["d_v"],
        device=ep_state["S"].device,
        episode_id=eid,
    )
