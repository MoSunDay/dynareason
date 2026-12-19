"""Full (.dkw v2) and O(delta_M) incremental (.dkwp v2) single-forward compilers (opt=0, 0 class)."""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import torch

from dynareason_v2.compiler.hyper_compiler import compile_single_shard, compute_h_phi_sha256
from dynareason_v2.compiler.shard_encoder import EmbedTextFn
from dynareason_v2.ontology.apply_delta import apply_ontology_delta
import torch.nn.functional as F
from dynareason_v2.ontology.sharder import compute_dirty_shards, shard_ontology_snapshot
from dynareason_v2.protocol.dkw_v2 import (
    DEFAULT_ARCH_VERSION,
    apply_dkwp_v2,
    load_and_verify_dkw_v2,
    pack_dkw_v2,
    pack_dkwp_v2,
)


def _max_router_cosine(shards_map: Mapping[str, Mapping[str, Any]]) -> float:
    if len(shards_map) < 2:
        return 0.0
    keys = torch.stack([entry["tensors"]["router_key"].detach().cpu().float() for entry in shards_map.values()], dim=0)
    keys = F.normalize(keys, dim=-1, eps=1e-8)
    sim = torch.matmul(keys, keys.transpose(0, 1))
    sim.fill_diagonal_(-1.0)
    return float(sim.max().item())


def compile_full_dkw(
    snapshot: Mapping[str, Any],
    h_phi: Mapping[str, torch.Tensor],
    *,
    compatible_core_sha256: str,
    hook_layers: Sequence[int],
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    enc_dim: int = 64,
    kb_version: str = "v2",
    arch_version: str = DEFAULT_ARCH_VERSION,
    weight_dtype: str = "BF16",
    buckets_per_group: int = 4,
    mirror_cross_shard_relations: bool = False,
    embed_text_fn: EmbedTextFn | None = None,
) -> dict[str, Any]:
    """Compile an entire OntologySnapshot into a verified .dkw v2 package with opt=0 guard."""
    sha_before = compute_h_phi_sha256(h_phi)
    t0 = time.perf_counter()

    shards_spec = shard_ontology_snapshot(
        snapshot,
        buckets_per_group=buckets_per_group,
        mirror_cross_shard_relations=mirror_cross_shard_relations,
    )
    layers = sorted(int(x) for x in hook_layers)
    compiled_shards: dict[str, dict[str, Any]] = {}
    for spec in shards_spec:
        compiled = compile_single_shard(
            spec,
            h_phi,
            num_hook_layers=len(layers),
            d_model=d_model,
            router_dim=router_dim,
            rank_rule=rank_rule,
            fact_dim=fact_dim,
            enc_dim=enc_dim,
            weight_dtype=weight_dtype,
            embed_text_fn=embed_text_fn,
            differentiable=False,
        )
        compiled_shards[compiled["shard_id"]] = compiled

    max_cos = _max_router_cosine(compiled_shards)
    raw_bytes, header = pack_dkw_v2(
        shards=compiled_shards,
        compatible_core_sha256=compatible_core_sha256,
        hook_layers=layers,
        d_model=d_model,
        router_dim=router_dim,
        rank_rule=rank_rule,
        fact_dim=fact_dim,
        ontology_sha256=str(snapshot["ontology_sha256"]),
        kb_version=kb_version,
        arch_version=arch_version,
        weight_dtype=weight_dtype,
        router_collision_max_cos=max_cos,
    )
    bundle = load_and_verify_dkw_v2(
        raw_bytes, expected_core_sha256=compatible_core_sha256, expected_arch_version=arch_version
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0
    sha_after = compute_h_phi_sha256(h_phi)
    if sha_after != sha_before:
        raise RuntimeError("H_phi parameter mutation detected during compile_full_dkw (opt=0 violated)")

    return {
        "raw_bytes": raw_bytes,
        "header": header,
        "bundle": bundle,
        "snapshot": dict(snapshot),
        "shards_spec": shards_spec,
        "buckets_per_group": buckets_per_group,
        "mirror_cross_shard_relations": mirror_cross_shard_relations,
        "enc_dim": enc_dim,
        "h_phi_sha256": sha_after,
        "optimizer_steps": 0,
        "compile_ms": round(compile_ms, 3),
        "compiled_shard_count": len(compiled_shards),
    }


def compile_incremental_dkwp(
    prev_state: Mapping[str, Any],
    target_snapshot_or_delta: Mapping[str, Any],
    h_phi: Mapping[str, torch.Tensor],
    *,
    kb_version: str = "v2-patch",
    embed_text_fn: EmbedTextFn | None = None,
) -> dict[str, Any]:
    """Recompile ONLY dirty Ontology shards in O(delta_M) and emit verified .dkwp v2 (opt=0)."""
    sha_before = compute_h_phi_sha256(h_phi)
    t0 = time.perf_counter()

    if target_snapshot_or_delta.get("schema_version") == "ontology-delta-v1":
        target_snap = apply_ontology_delta(prev_state["snapshot"], target_snapshot_or_delta)
    else:
        target_snap = dict(target_snapshot_or_delta)

    prev_shards_spec = prev_state["shards_spec"]
    next_shards_spec = shard_ontology_snapshot(
        target_snap,
        buckets_per_group=int(prev_state.get("buckets_per_group", 4)),
        mirror_cross_shard_relations=bool(prev_state.get("mirror_cross_shard_relations", False)),
    )
    dirty = compute_dirty_shards(prev_shards_spec, next_shards_spec)
    next_spec_map = {str(s["shard_id"]): s for s in next_shards_spec}

    hdr0 = prev_state["bundle"]["header"]
    layers = [int(x) for x in hdr0["hook_layers"]]
    enc_dim = int(prev_state.get("enc_dim", 64))
    upsert_compiled: dict[str, dict[str, Any]] = {}
    for sid in dirty["upsert_shard_ids"]:
        upsert_compiled[sid] = compile_single_shard(
            next_spec_map[sid],
            h_phi,
            num_hook_layers=len(layers),
            d_model=int(hdr0["d_model"]),
            router_dim=int(hdr0["router_dim"]),
            rank_rule=int(hdr0["rank_rule"]),
            fact_dim=int(hdr0["fact_dim"]),
            enc_dim=enc_dim,
            weight_dtype=str(hdr0["weight_dtype"]),
            embed_text_fn=embed_text_fn,
            differentiable=False,
        )

    # Check FM-1 router-key cosine across final post-merge router keys
    final_router_view = {
        sid: entry for sid, entry in prev_state["bundle"]["shards"].items()
        if sid not in dirty["tombstone_shard_ids"]
    }
    final_router_view.update(upsert_compiled)
    max_cos = _max_router_cosine(final_router_view)

    raw_patch, patch_hdr = pack_dkwp_v2(
        base_bundle=prev_state["bundle"],
        upsert_shards=upsert_compiled,
        tombstone_shard_ids=dirty["tombstone_shard_ids"],
        ontology_sha256=str(target_snap["ontology_sha256"]),
        kb_version=kb_version,
        router_collision_max_cos=max_cos,
    )
    new_bundle = apply_dkwp_v2(
        prev_state["bundle"],
        raw_patch,
        expected_core_sha256=str(hdr0["compatible_core_sha256"]),
        expected_arch_version=str(hdr0["arch_version"]),
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0
    sha_after = compute_h_phi_sha256(h_phi)
    if sha_after != sha_before:
        raise RuntimeError("H_phi parameter mutation detected during compile_incremental_dkwp (opt=0 violated)")

    return {
        "raw_patch_bytes": raw_patch,
        "patch_header": patch_hdr,
        "bundle": new_bundle,
        "snapshot": target_snap,
        "shards_spec": next_shards_spec,
        "dirty_report": dirty,
        "buckets_per_group": prev_state.get("buckets_per_group", 4),
        "mirror_cross_shard_relations": prev_state.get("mirror_cross_shard_relations", False),
        "enc_dim": enc_dim,
        "h_phi_sha256": sha_after,
        "optimizer_steps": 0,
        "compile_ms": round(compile_ms, 3),
        "compiled_shard_count": len(upsert_compiled),
    }
