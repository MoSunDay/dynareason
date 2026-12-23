"""Pure-functional .dkw/.dkwp v2 sequence packaging and sequence-level joint meta-loss (0 class)."""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn.functional as F

from dynareason_v2.compiler.meta_losses import abstain_zero_drift_loss, router_isotropy_64way_loss
from dynareason_v2.protocol.dkw_v2 import pack_dkw_v2, pack_dkwp_v2

CompileShardFn = Callable[[Mapping[str, Any]], dict[str, Any]]


def compute_router_max_cos(compiled_shards: Mapping[str, Mapping[str, Any]]) -> float:
    """Compute worst off-diagonal cosine similarity across compiled shard router keys (FM-1 audit)."""
    keys = [entry["tensors"]["router_key"].detach().cpu().float() for entry in compiled_shards.values()]
    if len(keys) < 2:
        return 0.0
    kmat = F.normalize(torch.stack(keys, dim=0), dim=-1, eps=1e-8)
    sim = torch.matmul(kmat, kmat.transpose(0, 1))
    sim.fill_diagonal_(-1.0)
    return float(sim.max().item())


def pack_compiled_seq_dkw_v2(
    shards: Sequence[Mapping[str, Any]],
    compile_fn: CompileShardFn,
    *,
    compatible_core_sha256: str,
    hook_layers: Sequence[int],
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    ontology_sha256: str,
    weight_dtype: str = "BF16",
) -> tuple[bytes, dict[str, Any], dict[str, dict[str, Any]]]:
    """Compile and pack multi-token Ontology shards into full .dkw v2 with optimizer_steps == 0."""
    compiled: dict[str, dict[str, Any]] = {}
    for sh in shards:
        entry = compile_fn(sh)
        compiled[entry["shard_id"]] = entry
    max_cos = compute_router_max_cos(compiled)
    dkw_bytes, header = pack_dkw_v2(
        shards=compiled,
        compatible_core_sha256=compatible_core_sha256,
        hook_layers=hook_layers,
        d_model=d_model,
        router_dim=router_dim,
        rank_rule=rank_rule,
        fact_dim=fact_dim,
        ontology_sha256=ontology_sha256,
        weight_dtype=weight_dtype,
        router_collision_max_cos=max_cos,
    )
    return dkw_bytes, header, compiled


def pack_compiled_seq_dkwp_v2(
    *,
    base_bundle: Mapping[str, Any],
    dirty_shards: Sequence[Mapping[str, Any]],
    tombstone_shard_ids: Sequence[str],
    compile_fn: CompileShardFn,
    ontology_sha256: str,
) -> tuple[bytes, dict[str, Any]]:
    """Compile ONLY dirty multi-token shards into an incremental .dkwp v2 patch (opt == 0)."""
    dirty_map = {entry["shard_id"]: entry for entry in (compile_fn(sh) for sh in dirty_shards)}
    merged = {k: v for k, v in base_bundle["shards"].items() if k not in set(tombstone_shard_ids)}
    merged.update(dirty_map)
    return pack_dkwp_v2(
        base_bundle=base_bundle,
        upsert_shards=dirty_map,
        tombstone_shard_ids=tombstone_shard_ids,
        ontology_sha256=ontology_sha256,
        router_collision_max_cos=compute_router_max_cos(merged),
    )


def sequence_cf_joint_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
    targets_a: torch.Tensor,
    targets_b: torch.Tensor,
    logits_abs_onto: torch.Tensor,
    logits_abs_base: torch.Tensor,
    abstain_prob: torch.Tensor,
    router_keys: torch.Tensor,
    *,
    margin: float = 2.0,
    w_seq: float = 1.0,
    w_contrast: float = 0.4,
    w_abstain: float = 1.0,
    w_iso: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint sequence-level counterfactual CE + contrastive flip margin + abstain zero-drift + FM-1 isotropy."""
    la, lb = logits_a.float(), logits_b.float()
    ya, yb = targets_a.long(), targets_b.long()
    ce_a = F.cross_entropy(la.reshape(-1, la.shape[-1]), ya.reshape(-1), ignore_index=-100)
    ce_b = F.cross_entropy(lb.reshape(-1, lb.shape[-1]), yb.reshape(-1), ignore_index=-100)
    seq_ce = 0.5 * (ce_a + ce_b)

    valid_diff = (ya >= 0) & (yb >= 0) & (ya != yb)
    if bool(valid_diff.any().item()):
        la_f = la.reshape(-1, la.shape[-1])[valid_diff.reshape(-1)]
        lb_f = lb.reshape(-1, lb.shape[-1])[valid_diff.reshape(-1)]
        ya_f = ya.reshape(-1)[valid_diff.reshape(-1)]
        yb_f = yb.reshape(-1)[valid_diff.reshape(-1)]
        idx = torch.arange(la_f.shape[0], device=la.device)
        m_a = F.relu(float(margin) - (la_f[idx, ya_f] - la_f[idx, yb_f])).mean()
        m_b = F.relu(float(margin) - (lb_f[idx, yb_f] - lb_f[idx, ya_f])).mean()
        contrast = 0.5 * (m_a + m_b)
    else:
        contrast = seq_ce * 0.0

    abs_out = abstain_zero_drift_loss(logits_abs_onto, logits_abs_base, abstain_prob)
    iso_out = router_isotropy_64way_loss(router_keys)
    total = (
        float(w_seq) * (seq_ce + float(w_contrast) * contrast)
        + float(w_abstain) * abs_out["loss"]
        + float(w_iso) * iso_out["loss"]
    )
    return total, {
        "total": float(total.detach().item()),
        "seq_ce": float(seq_ce.detach().item()),
        "seq_contrast": float(contrast.detach().item()),
        "abstain_kl": float(abs_out["kl_drift"].item()),
        "abstain_mean": float(abs_out["abstain_mean"].item()),
        "iso_max_cos": float(iso_out["max_off_diag_cos"].item()),
    }
