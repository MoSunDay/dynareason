"""Pure-functional sequence-level multi-token pure-weight HyperCompiler H_phi (opt=0, .dkw/.dkwp v2 compatible, 0 class)."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from dynareason_v2.compiler.seq_hyper_pack import (
    compute_router_max_cos,
    pack_compiled_seq_dkw_v2,
    pack_compiled_seq_dkwp_v2,
    sequence_cf_joint_loss,
)
from dynareason_v2.compiler.shard_encoder import hash_bilingual_text
from dynareason_v2.protocol.aligned_st import tensor_raw_bytes

TokenizeFn = Callable[[str], list[int]]
CtxEncodeFn = Callable[[str, Sequence[int]], torch.Tensor]

_WEIGHT_DTYPE_MAP: Mapping[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "FP16": torch.float16,
    "F16": torch.float16,
    "F32": torch.float32,
}


def _ortho_matrix(rows: int, cols: int, g: torch.Generator, device: torch.device | str | None, dtype: torch.dtype) -> torch.Tensor:
    mat = torch.randn(rows, cols, generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat.T if rows <= cols else mat)
    out = q.T[:rows, :cols] if rows <= cols else q[:rows, :cols]
    return out.contiguous().to(device=device, dtype=dtype)


def init_seq_hyper_compiler_params(
    *,
    d_model: int = 1024,
    enc_dim: int = 64,
    router_dim: int = 256,
    rank_rule: int = 8,
    fact_dim: int = 128,
    num_hook_layers: int = 4,
    max_seq_steps: int = 24,
    hidden_dim: int = 256,
    seed: int = 20260803,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize pure-functional parameter dict for self-contextualized sequence-level H_phi."""
    g = torch.Generator(device="cpu").manual_seed(seed)

    def _w(rows: int, cols: int, scale: float = 1.0) -> torch.Tensor:
        return (torch.randn(rows, cols, generator=g, dtype=torch.float32) * (scale / math.sqrt(max(cols, 1)))).to(device=device, dtype=dtype)

    def _b(size: int) -> torch.Tensor:
        return torch.zeros(size, device=device, dtype=dtype)

    return {
        "router_sem_w": _ortho_matrix(router_dim, d_model, g, device, dtype),
        "router_w1": _w(hidden_dim, enc_dim),
        "router_b1": _b(hidden_dim),
        "router_w2": _w(router_dim, hidden_dim, scale=0.05),
        "rule_enc_w1": _w(hidden_dim, enc_dim * 2 + 4),
        "rule_enc_b1": _b(hidden_dim),
        "rule_layer_emb": _w(num_hook_layers, hidden_dim),
        "rule_gate_mod": _w(rank_rule, hidden_dim),
        "rule_up_mod": _w(rank_rule, hidden_dim),
        "rule_down_mod": _w(rank_rule, hidden_dim),
        "rule_basis_gate": _w(num_hook_layers * rank_rule, d_model, scale=0.02).reshape(num_hook_layers, rank_rule, d_model),
        "rule_basis_up": _w(num_hook_layers * rank_rule, d_model, scale=0.02).reshape(num_hook_layers, rank_rule, d_model),
        "rule_basis_down": _w(num_hook_layers * d_model, rank_rule, scale=0.02).reshape(num_hook_layers, d_model, rank_rule),
        # Self-contextualized sequential E_fact key projections (eliminates 0->L representation gap)
        "seq_ctx_proj": _ortho_matrix(fact_dim, d_model, g, device, dtype),
        "seq_prev_proj": _ortho_matrix(fact_dim, d_model, g, device, dtype),
        "seq_bos_prev": _w(1, d_model, scale=0.5).squeeze(0),
        "seq_step_k_subj": _w(max_seq_steps, fact_dim, scale=0.25),
        "seq_subj_proj": _ortho_matrix(fact_dim, d_model, g, device, dtype),
        "seq_rel_proj": _w(fact_dim, d_model, scale=0.5),
        "seq_step_v_emb": _w(max_seq_steps, hidden_dim, scale=0.12),
        "seq_val_w1": _w(hidden_dim, d_model * 2),
        "seq_val_b1": _b(hidden_dim),
        "seq_val_w2": _w(d_model, hidden_dim, scale=0.03),
        "seq_val_direct_scale": torch.tensor(18.0, device=device, dtype=torch.float32),
    }


def compute_seq_h_phi_sha256(h_phi: Mapping[str, torch.Tensor]) -> str:
    """Canonical byte SHA-256 over all tensors in sequence-level H_phi."""
    h = hashlib.sha256()
    for name in sorted(h_phi.keys()):
        t = h_phi[name]
        h.update(f"{name}:{tuple(t.shape)}:{t.dtype}".encode("utf-8"))
        h.update(tensor_raw_bytes(t))
    return h.hexdigest()


def _mean_token_embed(text: str, tokenize_fn: TokenizeFn, embed_w: torch.Tensor) -> torch.Tensor:
    tids = tokenize_fn(str(text))[:24]
    if not tids:
        return torch.zeros(embed_w.shape[1], device=embed_w.device, dtype=torch.float32)
    idx = torch.tensor(tids, device=embed_w.device, dtype=torch.long)
    return F.normalize(embed_w.index_select(0, idx).float().mean(dim=0), dim=0, eps=1e-8)


def encode_seq_shard_features(
    shard: Mapping[str, Any],
    *,
    tokenize_fn: TokenizeFn,
    embed_w: torch.Tensor,
    ctx_encode_fn: CtxEncodeFn | None = None,
    enc_dim: int = 64,
    router_dim: int = 256,
    max_seq_steps: int = 24,
    eos_token_id: int | None = None,
    salt: int = 0,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Expand Ontology shard rules/facts into self-contextualized multi-token E_fact features (opt=0)."""
    _ = (router_dim, salt)
    dev = torch.device(device) if device is not None else embed_w.device
    ew = embed_w.to(device=dev)
    d_model = int(ew.shape[1])

    shard_id = str(shard.get("shard_id", "shard_0"))
    rule_summary = str(shard.get("rule_summary", shard.get("domain", shard_id)))
    entries = list(shard.get("seq_facts") or shard.get("fact_slots") or [])

    subj_vecs, rel_vecs, prev_vecs, ctx_vecs, next_vecs, entity_sem_vecs = [], [], [], [], [], []
    step_ids, is_bos, fact_mask_vals = [], [], []
    text_chunks = [shard_id, rule_summary]
    use_ctx = ctx_encode_fn is not None

    for item in entries:
        subj = str(item.get("subject", item.get("entity_id", "")))
        rel = str(item.get("relation", item.get("attr", "")))
        val_text = str(item.get("value_text", item.get("object", "")))
        text_chunks.append(f"{subj} {rel} {val_text}")

        tids = list(tokenize_fn(val_text))
        if eos_token_id is not None:
            tids.append(int(eos_token_id))
        tids = tids[:max_seq_steps]
        if not tids:
            continue

        s_vec = _mean_token_embed(subj, tokenize_fn, ew)
        r_vec = _mean_token_embed(rel, tokenize_fn, ew)
        entity_sem_vecs.append(F.normalize(0.85 * s_vec + 0.15 * r_vec, dim=0, eps=1e-8))
        zero_v = torch.zeros(d_model, device=dev, dtype=torch.float32)

        # Single no-grad forward pass over canonical triple "{subj} {rel} =" + val_ids[:-1] (zero prompt leakage!)
        ctx_seq = ctx_encode_fn(f"{subj} {rel} =", tids).to(device=dev, dtype=torch.float32) if ctx_encode_fn is not None else None

        for step, tid in enumerate(tids):
            t_vec = F.normalize(ew[int(tid)].float(), dim=0, eps=1e-8)
            p_vec = zero_v if step == 0 else F.normalize(ew[int(tids[step - 1])].float(), dim=0, eps=1e-8)
            c_vec = F.normalize(ctx_seq[step], dim=0, eps=1e-8) if ctx_seq is not None else zero_v
            subj_vecs.append(s_vec)
            rel_vecs.append(r_vec)
            prev_vecs.append(p_vec)
            ctx_vecs.append(c_vec)
            next_vecs.append(t_vec)
            step_ids.append(step)
            is_bos.append(step == 0)
            fact_mask_vals.append(1)

    if not subj_vecs:
        zero_v = torch.zeros(d_model, device=dev, dtype=torch.float32)
        subj_vecs, rel_vecs, prev_vecs, ctx_vecs, next_vecs = [zero_v], [zero_v], [zero_v], [zero_v], [zero_v]
        step_ids, is_bos, fact_mask_vals = [0], [True], [0]

    sem_anchor = F.normalize(ctx_vecs[0].float(), dim=0, eps=1e-8) if (use_ctx and ctx_vecs) else (F.normalize(torch.stack(entity_sem_vecs, dim=0).mean(dim=0), dim=0, eps=1e-8) if entity_sem_vecs else _mean_token_embed(rule_summary, tokenize_fn, ew))
    joined = " | ".join(text_chunks)
    return {
        "shard_id": shard_id,
        "shard_sha256": str(shard.get("shard_sha256", hashlib.sha256(joined.encode("utf-8")).hexdigest())),
        "use_ctx": use_ctx,
        "sem_anchor": sem_anchor,
        "summary_vec": hash_bilingual_text(joined, dim=enc_dim).to(device=dev),
        "rule_vec": hash_bilingual_text(rule_summary, dim=enc_dim).to(device=dev),
        "num_vec": torch.tensor(
            [math.log1p(len(entries)), math.log1p(sum(fact_mask_vals)), sum(fact_mask_vals) / max(1.0, float(len(entries))), 1.0],
            device=dev, dtype=torch.float32,
        ),
        "subj_vecs": torch.stack(subj_vecs, dim=0),
        "rel_vecs": torch.stack(rel_vecs, dim=0),
        "prev_vecs": torch.stack(prev_vecs, dim=0),
        "ctx_vecs": torch.stack(ctx_vecs, dim=0),
        "next_vecs": torch.stack(next_vecs, dim=0),
        "step_ids": torch.tensor(step_ids, device=dev, dtype=torch.long),
        "is_bos": torch.tensor(is_bos, device=dev, dtype=torch.bool),
        "fact_mask": torch.tensor(fact_mask_vals, device=dev, dtype=torch.uint8),
    }


def _compile_seq_tensors(
    feats: Mapping[str, Any],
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
    sem_anchor = feats["sem_anchor"].to(device=dev, dtype=torch.float32)
    summary = feats["summary_vec"].to(device=dev, dtype=torch.float32)
    rule_vec = feats["rule_vec"].to(device=dev, dtype=torch.float32)
    num_vec = feats["num_vec"].to(device=dev, dtype=torch.float32)

    r_sem = F.normalize(F.linear(sem_anchor, h_phi["router_sem_w"].float()), dim=0, eps=1e-8)
    r_hid = F.gelu(F.linear(summary, h_phi["router_w1"].float(), h_phi["router_b1"].float()))
    r_delta = F.normalize(F.linear(r_hid, h_phi["router_w2"].float()), dim=0, eps=1e-8)
    router_key = F.normalize(r_sem + 0.04 * r_delta, dim=0, eps=1e-8)

    h_ctx = F.gelu(F.linear(torch.cat([summary, rule_vec, num_vec], dim=0), h_phi["rule_enc_w1"].float(), h_phi["rule_enc_b1"].float()))
    layer_h = F.gelu(h_phi["rule_layer_emb"].float() + h_ctx.unsqueeze(0))
    rule_u_gate = h_phi["rule_basis_gate"].float() * (1.0 + torch.tanh(F.linear(layer_h, h_phi["rule_gate_mod"].float())).unsqueeze(-1))
    rule_u_up = h_phi["rule_basis_up"].float() * (1.0 + torch.tanh(F.linear(layer_h, h_phi["rule_up_mod"].float())).unsqueeze(-1))
    rule_v_down = h_phi["rule_basis_down"].float() * (1.0 + torch.tanh(F.linear(layer_h, h_phi["rule_down_mod"].float())).unsqueeze(1))

    subj_v = feats["subj_vecs"].to(device=dev, dtype=torch.float32)
    rel_v = feats["rel_vecs"].to(device=dev, dtype=torch.float32)
    prev_v = feats["prev_vecs"].to(device=dev, dtype=torch.float32)
    ctx_v = feats["ctx_vecs"].to(device=dev, dtype=torch.float32)
    next_v = feats["next_vecs"].to(device=dev, dtype=torch.float32)
    step_ids = feats["step_ids"].to(device=dev, dtype=torch.long)
    is_bos = feats["is_bos"].to(device=dev, dtype=torch.bool).unsqueeze(-1)
    fmask = feats["fact_mask"].to(device=dev, dtype=torch.uint8)

    eff_prev = torch.where(is_bos, h_phi["seq_bos_prev"].float().unsqueeze(0).expand_as(prev_v), prev_v)
    if bool(feats.get("use_ctx", False)):
        k_subj_raw = F.linear(ctx_v, h_phi["seq_ctx_proj"].float()) + 0.15 * h_phi["seq_step_k_subj"].float().index_select(0, step_ids)
        k_rel_raw = F.linear(ctx_v, h_phi["seq_prev_proj"].float()) + 0.35 * F.linear(rel_v, h_phi["seq_rel_proj"].float())
    else:
        k_subj_raw = F.linear(eff_prev, h_phi["seq_prev_proj"].float()) + h_phi["seq_step_k_subj"].float().index_select(0, step_ids)
        k_rel_raw = F.linear(subj_v, h_phi["seq_subj_proj"].float()) + F.linear(rel_v, h_phi["seq_rel_proj"].float())
    fact_k_subj = F.normalize(k_subj_raw, dim=-1, eps=1e-8)
    fact_k_rel = F.normalize(k_rel_raw, dim=-1, eps=1e-8)
    val_hid = F.gelu(
        F.linear(torch.cat([next_v, eff_prev], dim=-1), h_phi["seq_val_w1"].float(), h_phi["seq_val_b1"].float())
        + h_phi["seq_step_v_emb"].float().index_select(0, step_ids)
    )
    direct_scale = F.softplus(h_phi["seq_val_direct_scale"].float()).clamp(min=1.0, max=8000.0)
    fact_v_obj = (direct_scale * next_v + F.linear(val_hid, h_phi["seq_val_w2"].float())) * fmask.float().unsqueeze(-1)

    target_dt = _WEIGHT_DTYPE_MAP[weight_dtype]
    assert list(router_key.shape) == [router_dim] and list(fact_k_subj.shape)[1] == fact_dim
    assert list(rule_u_gate.shape) == [num_hook_layers, rank_rule, d_model]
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


def compile_seq_shard_from_features(
    feats: Mapping[str, Any],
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
    """Compile pre-encoded sequence-level shard features via single forward pass (opt=0 when inference)."""
    ctx_fn = torch.enable_grad if differentiable else torch.no_grad
    with ctx_fn():
        tmap = _compile_seq_tensors(
            feats, h_phi, num_hook_layers=num_hook_layers, d_model=d_model,
            router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype=weight_dtype,
        )
    return {"shard_id": str(feats["shard_id"]), "shard_sha256": str(feats["shard_sha256"]), "tensors": tmap, "optimizer_steps": 0}


def compile_seq_shards_to_dkw_v2(
    shards: Sequence[Mapping[str, Any]],
    h_phi: Mapping[str, torch.Tensor],
    *,
    tokenize_fn: TokenizeFn,
    embed_w: torch.Tensor,
    compatible_core_sha256: str,
    hook_layers: Sequence[int],
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    ontology_sha256: str,
    ctx_encode_fn: CtxEncodeFn | None = None,
    enc_dim: int = 64,
    max_seq_steps: int = 24,
    eos_token_id: int | None = None,
    weight_dtype: str = "BF16",
) -> tuple[bytes, dict[str, Any], dict[str, dict[str, Any]]]:
    """Compile multi-token Ontology shards into a full .dkw v2 package (opt=0)."""
    def _one(sh: Mapping[str, Any]) -> dict[str, Any]:
        feats = encode_seq_shard_features(
            sh, tokenize_fn=tokenize_fn, embed_w=embed_w, ctx_encode_fn=ctx_encode_fn,
            enc_dim=enc_dim, router_dim=router_dim, max_seq_steps=max_seq_steps, eos_token_id=eos_token_id,
        )
        return compile_seq_shard_from_features(
            feats, h_phi, num_hook_layers=len(hook_layers), d_model=d_model,
            router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype=weight_dtype,
        )
    return pack_compiled_seq_dkw_v2(
        shards, _one, compatible_core_sha256=compatible_core_sha256, hook_layers=hook_layers,
        d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
        ontology_sha256=ontology_sha256, weight_dtype=weight_dtype,
    )


def compile_seq_delta_to_dkwp_v2(
    *,
    base_bundle: Mapping[str, Any],
    dirty_shards: Sequence[Mapping[str, Any]],
    tombstone_shard_ids: Sequence[str],
    h_phi: Mapping[str, torch.Tensor],
    tokenize_fn: TokenizeFn,
    embed_w: torch.Tensor,
    hook_layers: Sequence[int],
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    ontology_sha256: str,
    ctx_encode_fn: CtxEncodeFn | None = None,
    enc_dim: int = 64,
    max_seq_steps: int = 24,
    eos_token_id: int | None = None,
    weight_dtype: str = "BF16",
) -> tuple[bytes, dict[str, Any]]:
    """Compile ONLY dirty multi-token shards into an incremental .dkwp v2 patch (opt=0)."""
    def _one(sh: Mapping[str, Any]) -> dict[str, Any]:
        feats = encode_seq_shard_features(
            sh, tokenize_fn=tokenize_fn, embed_w=embed_w, ctx_encode_fn=ctx_encode_fn,
            enc_dim=enc_dim, router_dim=router_dim, max_seq_steps=max_seq_steps, eos_token_id=eos_token_id,
        )
        return compile_seq_shard_from_features(
            feats, h_phi, num_hook_layers=len(hook_layers), d_model=d_model,
            router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype=weight_dtype,
        )
    return pack_compiled_seq_dkwp_v2(
        base_bundle=base_bundle, dirty_shards=dirty_shards, tombstone_shard_ids=tombstone_shard_ids,
        compile_fn=_one, ontology_sha256=ontology_sha256,
    )


__all__ = [
    "CtxEncodeFn", "TokenizeFn", "compute_router_max_cos", "compute_seq_h_phi_sha256",
    "compile_seq_delta_to_dkwp_v2", "compile_seq_shard_from_features",
    "compile_seq_shards_to_dkw_v2", "encode_seq_shard_features",
    "init_seq_hyper_compiler_params", "sequence_cf_joint_loss",
]
