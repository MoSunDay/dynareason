"""Single-forward HyperCompiler H_phi (Ontology Shard -> Router Key + E_rule + E_fact, opt=0) (0 class)."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from dynareason_v2.compiler.shard_encoder import EmbedTextFn, encode_shard_features
from dynareason_v2.protocol.aligned_st import tensor_raw_bytes

_WEIGHT_DTYPE_MAP: Mapping[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "FP16": torch.float16,
    "F16": torch.float16,
    "F32": torch.float32,
}


def init_hyper_compiler_params(
    *,
    enc_dim: int = 64,
    d_model: int = 128,
    router_dim: int = 64,
    rank_rule: int = 8,
    fact_dim: int = 32,
    num_hook_layers: int = 4,
    hidden_dim: int = 128,
    seed: int = 0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize pure-functional parameter dict for H_phi using factorized hyper-projections."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def _w(rows: int, cols: int, scale_mul: float = 1.0) -> torch.Tensor:
        s = scale_mul / math.sqrt(max(cols, 1))
        return (torch.randn(rows, cols, generator=g, dtype=torch.float32) * s).to(device=device, dtype=dtype)

    def _b(size: int) -> torch.Tensor:
        return torch.zeros(size, device=device, dtype=dtype)

    in_dim = enc_dim * 2 + 8
    return {
        # Router key residual refinement (keeps unit-sphere FM-1 separation intact)
        "router_w1": _w(hidden_dim, enc_dim),
        "router_b1": _b(hidden_dim),
        "router_w2": _w(router_dim, hidden_dim, scale_mul=0.15),
        "router_alpha": torch.tensor(0.15, device=device, dtype=torch.float32),
        # Factorized E_rule low-rank SwiGLU generator: h_ctx -> [L, rank_rule] modulation over shared basis
        "rule_enc_w1": _w(hidden_dim, in_dim),
        "rule_enc_b1": _b(hidden_dim),
        "rule_layer_emb": _w(num_hook_layers, hidden_dim),
        "rule_gate_mod": _w(rank_rule, hidden_dim),
        "rule_up_mod": _w(rank_rule, hidden_dim),
        "rule_down_mod": _w(rank_rule, hidden_dim),
        "rule_basis_gate": _w(num_hook_layers * rank_rule, d_model, scale_mul=0.25).reshape(num_hook_layers, rank_rule, d_model),
        "rule_basis_up": _w(num_hook_layers * rank_rule, d_model, scale_mul=0.25).reshape(num_hook_layers, rank_rule, d_model),
        "rule_basis_down": _w(num_hook_layers * d_model, rank_rule, scale_mul=0.25).reshape(num_hook_layers, d_model, rank_rule),
        "rule_ctx_proj": _w(d_model, hidden_dim, scale_mul=0.1),
        # E_fact key residual adapter & value projector
        "fact_subj_res": _w(fact_dim, fact_dim, scale_mul=0.05),
        "fact_rel_res": _w(fact_dim, fact_dim, scale_mul=0.05),
        "fact_val_w1": _w(hidden_dim, enc_dim + fact_dim),
        "fact_val_b1": _b(hidden_dim),
        "fact_val_w2": _w(d_model, hidden_dim, scale_mul=0.25),
    }


def compute_h_phi_sha256(h_phi: Mapping[str, torch.Tensor]) -> str:
    """Compute canonical byte SHA-256 over every parameter tensor in H_phi."""
    h = hashlib.sha256()
    for name in sorted(h_phi.keys()):
        t = h_phi[name]
        h.update(f"{name}:{tuple(t.shape)}:{t.dtype}".encode("utf-8"))
        h.update(tensor_raw_bytes(t))
    return h.hexdigest()


def _forward_compile_tensors(
    feats: Mapping[str, torch.Tensor],
    h_phi: Mapping[str, torch.Tensor],
    *,
    num_hook_layers: int,
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    weight_dtype: str,
) -> dict[str, torch.Tensor]:
    dev = h_phi["router_w1"].device
    summary = feats["shard_summary_vec"].to(device=dev, dtype=torch.float32)
    rule_vec = feats["rule_text_vec"].to(device=dev, dtype=torch.float32)
    num_vec = feats["num_vec"].to(device=dev, dtype=torch.float32)
    router_sym = feats["router_sym"].to(device=dev, dtype=torch.float32)

    # 1. Prototype router key k_e in S^{router_dim-1}
    r_hid = F.gelu(F.linear(summary, h_phi["router_w1"].float(), h_phi["router_b1"].float()))
    r_delta = F.linear(r_hid, h_phi["router_w2"].float())
    alpha = torch.tanh(h_phi["router_alpha"].float()) * 0.25
    router_key = F.normalize(router_sym + alpha * r_delta, dim=0, eps=1e-8)

    # 2. Layerwise Low-Rank SwiGLU Rule Expert (U_gate, U_up, V_down)
    ctx_in = torch.cat([summary, rule_vec, num_vec], dim=0)
    h_ctx = F.gelu(F.linear(ctx_in, h_phi["rule_enc_w1"].float(), h_phi["rule_enc_b1"].float()))
    layer_h = F.gelu(h_phi["rule_layer_emb"].float() + h_ctx.unsqueeze(0))  # [L, H]

    g_mod = torch.tanh(F.linear(layer_h, h_phi["rule_gate_mod"].float())).unsqueeze(-1)  # [L, r, 1]
    u_mod = torch.tanh(F.linear(layer_h, h_phi["rule_up_mod"].float())).unsqueeze(-1)    # [L, r, 1]
    d_mod = torch.tanh(F.linear(layer_h, h_phi["rule_down_mod"].float())).unsqueeze(1)   # [L, 1, r]
    ctx_shift = F.linear(layer_h, h_phi["rule_ctx_proj"].float()).unsqueeze(1)           # [L, 1, d_model]

    rule_u_gate = h_phi["rule_basis_gate"].float() * (1.0 + g_mod) + 0.05 * g_mod * ctx_shift
    rule_u_up = h_phi["rule_basis_up"].float() * (1.0 + u_mod) + 0.05 * u_mod * ctx_shift
    rule_v_down = h_phi["rule_basis_down"].float() * (1.0 + d_mod)

    # 3. Exact Fact Expert (K_subj, K_rel, V_obj, fact_mask)
    fs = feats["fact_subj_vecs"].to(device=dev, dtype=torch.float32)
    fr = feats["fact_rel_vecs"].to(device=dev, dtype=torch.float32)
    fo = feats["fact_obj_vecs"].to(device=dev, dtype=torch.float32)
    fmask = feats["fact_mask"].to(device=dev, dtype=torch.uint8)

    fact_k_subj = F.normalize(fs + F.linear(fs, h_phi["fact_subj_res"].float()), dim=-1, eps=1e-8)
    fact_k_rel = F.normalize(fr + F.linear(fr, h_phi["fact_rel_res"].float()), dim=-1, eps=1e-8)
    val_in = torch.cat([fo, fr], dim=-1)
    val_hid = F.gelu(F.linear(val_in, h_phi["fact_val_w1"].float(), h_phi["fact_val_b1"].float()))
    fact_v_obj = F.linear(val_hid, h_phi["fact_val_w2"].float()) * fmask.float().unsqueeze(-1)

    target_dt = _WEIGHT_DTYPE_MAP[weight_dtype]
    assert list(router_key.shape) == [router_dim]
    assert list(rule_u_gate.shape) == [num_hook_layers, rank_rule, d_model]
    assert list(fact_k_subj.shape)[1] == fact_dim
    return {
        "router_key": router_key.to(dtype=torch.float32),
        "rule_u_gate": rule_u_gate.to(dtype=target_dt),
        "rule_u_up": rule_u_up.to(dtype=target_dt),
        "rule_v_down": rule_v_down.to(dtype=target_dt),
        "fact_k_subj": fact_k_subj.to(dtype=torch.float32),
        "fact_k_rel": fact_k_rel.to(dtype=torch.float32),
        "fact_v_obj": fact_v_obj.to(dtype=target_dt),
        "fact_mask": fmask,
    }


def compile_shard_from_features(
    shard_id: str,
    shard_sha256: str,
    feats: Mapping[str, torch.Tensor],
    h_phi: Mapping[str, torch.Tensor],
    *,
    num_hook_layers: int,
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    weight_dtype: str = "BF16",
    differentiable: bool = False,
) -> dict[str, Any]:
    """Compile pre-encoded shard features via single forward pass (fast path for meta-training)."""
    if differentiable:
        tmap = _forward_compile_tensors(
            feats, h_phi, num_hook_layers=num_hook_layers, d_model=d_model,
            router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype=weight_dtype,
        )
    else:
        with torch.no_grad():
            tmap = _forward_compile_tensors(
                feats, h_phi, num_hook_layers=num_hook_layers, d_model=d_model,
                router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype=weight_dtype,
            )
    return {"shard_id": str(shard_id), "shard_sha256": str(shard_sha256), "tensors": tmap}


def compile_single_shard(
    shard: Mapping[str, Any],
    h_phi: Mapping[str, torch.Tensor],
    *,
    num_hook_layers: int,
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    enc_dim: int = 64,
    weight_dtype: str = "BF16",
    embed_text_fn: EmbedTextFn | None = None,
    salt_map: Mapping[str, int] | None = None,
    differentiable: bool = False,
) -> dict[str, Any]:
    """Compile one ExpertShardSpec into its 8 dynamic tensors via single forward pass."""
    dev = h_phi["router_w1"].device
    feats = encode_shard_features(
        shard,
        enc_dim=enc_dim,
        router_dim=router_dim,
        fact_dim=fact_dim,
        embed_text_fn=embed_text_fn,
        salt_map=salt_map,
        device=dev,
    )
    return compile_shard_from_features(
        str(shard["shard_id"]),
        str(shard["shard_sha256"]),
        feats,
        h_phi,
        num_hook_layers=num_hook_layers,
        d_model=d_model,
        router_dim=router_dim,
        rank_rule=rank_rule,
        fact_dim=fact_dim,
        weight_dtype=weight_dtype,
        differentiable=differentiable,
    )
