"""Pure-functional .dkw v2 (DRDKW002) & incremental .dkwp v2 (DRDKWP02) binary codec (0 class)."""

from __future__ import annotations

import json
import struct
from typing import Any, Mapping, Sequence

import torch

from dynareason_v2.protocol.aligned_st import (
    ALIGNMENT_BYTES,
    SHARD_TENSOR_ROLES,
    canonical_json_bytes,
    compute_kb_sha256,
    compute_shard_tensor_sha256,
    decode_and_verify_aligned_safetensors,
    encode_aligned_safetensors,
    sha256_bytes,
    validate_shard_tensors,
)

DKW_V2_MAGIC = b"DRDKW002"
DKWP_V2_MAGIC = b"DRDKWP02"
DKW_V2_FORMAT_VERSION = "dkw-v2"
DKWP_V2_FORMAT_VERSION = "dkwp-v2"
DEFAULT_ARCH_VERSION = "dynareason-v2-onto-moe-v1"


def _frame_package(magic: bytes, header: Mapping[str, Any], payload: bytes) -> bytes:
    hdr_bytes = canonical_json_bytes(header)
    hdr_pad = (ALIGNMENT_BYTES - ((12 + len(hdr_bytes)) % ALIGNMENT_BYTES)) % ALIGNMENT_BYTES
    hdr_padded = hdr_bytes + (b" " * hdr_pad)
    return magic + struct.pack("<I", len(hdr_padded)) + hdr_padded + payload


def _pack_shard_tensors(
    shards: Mapping[str, Mapping[str, Any]],
    *,
    num_layers: int,
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
) -> tuple[bytes, list[dict[str, Any]]]:
    flat: dict[str, torch.Tensor] = {}
    pre_meta: list[dict[str, Any]] = []
    for sid in sorted(shards.keys()):
        entry = shards[sid]
        tmap = entry["tensors"]
        num_facts = validate_shard_tensors(
            sid, tmap, num_layers=num_layers, d_model=d_model,
            router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
        )
        t_sha = compute_shard_tensor_sha256(tmap)
        for role in SHARD_TENSOR_ROLES:
            flat[f"shard.{sid}.{role}"] = tmap[role]
        pre_meta.append({
            "shard_id": sid,
            "shard_sha256": str(entry.get("shard_sha256", t_sha)),
            "tensor_sha256": t_sha,
            "num_facts": num_facts,
        })
    payload, st_meta = encode_aligned_safetensors(flat, align=ALIGNMENT_BYTES)
    descriptors: list[dict[str, Any]] = []
    for item in pre_meta:
        sid = item["shard_id"]
        item["tensors"] = {role: dict(st_meta[f"shard.{sid}.{role}"], name=f"shard.{sid}.{role}") for role in SHARD_TENSOR_ROLES}
        descriptors.append(item)
    return payload, descriptors


def pack_dkw_v2(
    *,
    shards: Mapping[str, Mapping[str, Any]],
    compatible_core_sha256: str,
    hook_layers: Sequence[int],
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    ontology_sha256: str,
    kb_version: str = "v2",
    arch_version: str = DEFAULT_ARCH_VERSION,
    weight_dtype: str = "BF16",
    router_collision_max_cos: float = 0.0,
) -> tuple[bytes, dict[str, Any]]:
    """Pack a full 256-byte-aligned .dkw v2 (DRDKW002) dynamic expert bank."""
    if router_collision_max_cos >= 0.75:
        raise ValueError(f"FM-1 router collision gate failed: {router_collision_max_cos} >= 0.75")
    layers = sorted(int(x) for x in hook_layers)
    payload, descriptors = _pack_shard_tensors(
        shards, num_layers=len(layers), d_model=d_model,
        router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
    )
    kb_sha = compute_kb_sha256(
        arch_version=arch_version, compatible_core_sha256=compatible_core_sha256,
        hook_layers=layers, d_model=d_model, router_dim=router_dim,
        rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype=weight_dtype,
        shard_entries=descriptors,
    )
    header: dict[str, Any] = {
        "format_version": DKW_V2_FORMAT_VERSION,
        "kind": "full",
        "arch_version": arch_version,
        "compatible_core_sha256": compatible_core_sha256,
        "hook_layers": layers,
        "d_model": int(d_model),
        "router_dim": int(router_dim),
        "rank_rule": int(rank_rule),
        "fact_dim": int(fact_dim),
        "weight_dtype": weight_dtype,
        "alignment_bytes": ALIGNMENT_BYTES,
        "kb_version": kb_version,
        "ontology_sha256": ontology_sha256,
        "kb_sha256": kb_sha,
        "payload_bytes": len(payload),
        "payload_sha256": sha256_bytes(payload),
        "router_collision_max_cos": round(float(router_collision_max_cos), 6),
        "shards": descriptors,
        "tombstone_shard_ids": [],
        "all_shard_ids": sorted(shards.keys()),
    }
    return _frame_package(DKW_V2_MAGIC, header, payload), header


def pack_dkwp_v2(
    *,
    base_bundle: Mapping[str, Any],
    upsert_shards: Mapping[str, Mapping[str, Any]],
    tombstone_shard_ids: Sequence[str],
    ontology_sha256: str,
    kb_version: str = "v2-patch",
    router_collision_max_cos: float = 0.0,
) -> tuple[bytes, dict[str, Any]]:
    """Pack a sparse incremental .dkwp v2 (DRDKWP02) carrying only dirty/upserted shards."""
    if router_collision_max_cos >= 0.75:
        raise ValueError(f"FM-1 router collision gate failed: {router_collision_max_cos} >= 0.75")
    hdr0 = base_bundle["header"]
    layers = [int(x) for x in hdr0["hook_layers"]]
    tombstones = sorted(set(str(x) for x in tombstone_shard_ids))
    if set(tombstones) & set(upsert_shards.keys()):
        raise ValueError("Overlapping shard IDs in upsert_shards and tombstone_shard_ids")

    payload, patch_descriptors = _pack_shard_tensors(
        upsert_shards, num_layers=len(layers), d_model=int(hdr0["d_model"]),
        router_dim=int(hdr0["router_dim"]), rank_rule=int(hdr0["rank_rule"]),
        fact_dim=int(hdr0["fact_dim"]),
    )
    final_meta_map: dict[str, dict[str, Any]] = {
        sid: {
            "shard_id": sid,
            "shard_sha256": str(entry["shard_sha256"]),
            "tensor_sha256": str(entry["tensor_sha256"]),
            "num_facts": int(entry["num_facts"]),
        }
        for sid, entry in base_bundle["shards"].items()
        if sid not in tombstones
    }
    for desc in patch_descriptors:
        final_meta_map[desc["shard_id"]] = {
            "shard_id": desc["shard_id"],
            "shard_sha256": desc["shard_sha256"],
            "tensor_sha256": desc["tensor_sha256"],
            "num_facts": desc["num_facts"],
        }

    target_kb_sha = compute_kb_sha256(
        arch_version=str(hdr0["arch_version"]),
        compatible_core_sha256=str(hdr0["compatible_core_sha256"]),
        hook_layers=layers,
        d_model=int(hdr0["d_model"]),
        router_dim=int(hdr0["router_dim"]),
        rank_rule=int(hdr0["rank_rule"]),
        fact_dim=int(hdr0["fact_dim"]),
        weight_dtype=str(hdr0["weight_dtype"]),
        shard_entries=list(final_meta_map.values()),
    )
    header: dict[str, Any] = {
        "format_version": DKWP_V2_FORMAT_VERSION,
        "kind": "delta_patch",
        "arch_version": str(hdr0["arch_version"]),
        "compatible_core_sha256": str(hdr0["compatible_core_sha256"]),
        "hook_layers": layers,
        "d_model": int(hdr0["d_model"]),
        "router_dim": int(hdr0["router_dim"]),
        "rank_rule": int(hdr0["rank_rule"]),
        "fact_dim": int(hdr0["fact_dim"]),
        "weight_dtype": str(hdr0["weight_dtype"]),
        "alignment_bytes": ALIGNMENT_BYTES,
        "kb_version": kb_version,
        "ontology_sha256": ontology_sha256,
        "base_kb_sha256": str(base_bundle["kb_sha256"]),
        "target_kb_sha256": target_kb_sha,
        "payload_bytes": len(payload),
        "payload_sha256": sha256_bytes(payload),
        "router_collision_max_cos": round(float(router_collision_max_cos), 6),
        "shards": patch_descriptors,
        "tombstone_shard_ids": tombstones,
        "all_shard_ids": sorted(final_meta_map.keys()),
    }
    return _frame_package(DKWP_V2_MAGIC, header, payload), header


def _parse_and_verify_frame(
    raw: bytes,
    *,
    expected_magic: bytes,
    expected_format: str,
    expected_kind: str,
    expected_core_sha256: str,
    expected_arch_version: str = DEFAULT_ARCH_VERSION,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    if len(raw) < 12:
        raise ValueError("Package truncated (<12 bytes)")
    if raw[:8] != expected_magic:
        raise ValueError(f"Invalid magic: expected {expected_magic!r}, got {raw[:8]!r}")
    hdr_len = struct.unpack("<I", raw[8:12])[0]
    payload_start = 12 + hdr_len
    if payload_start > len(raw):
        raise ValueError("Header length exceeds package size")
    if payload_start % ALIGNMENT_BYTES != 0:
        raise ValueError(f"Payload offset {payload_start} not {ALIGNMENT_BYTES}-byte aligned")

    header = json.loads(raw[12:payload_start].decode("utf-8"))
    if header.get("format_version") != expected_format or header.get("kind") != expected_kind:
        raise ValueError(f"Format/kind mismatch: {header.get('format_version')}/{header.get('kind')}")
    if header.get("arch_version") != expected_arch_version:
        raise ValueError(f"arch_version mismatch: {header.get('arch_version')} != {expected_arch_version}")
    if int(header.get("alignment_bytes", 0)) != ALIGNMENT_BYTES:
        raise ValueError(f"Unsupported alignment_bytes: {header.get('alignment_bytes')}")
    if float(header.get("router_collision_max_cos", 1.0)) >= 0.75:
        raise ValueError(f"FM-1 router collision gate violation: {header.get('router_collision_max_cos')}")

    payload = raw[payload_start:]
    if len(payload) != int(header.get("payload_bytes", -1)):
        raise ValueError(f"Payload length mismatch: {len(payload)} != {header.get('payload_bytes')}")
    actual_p_sha = sha256_bytes(payload)
    if actual_p_sha != header.get("payload_sha256"):
        raise ValueError(f"payload_sha256 mismatch: {actual_p_sha[:12]} != {str(header.get('payload_sha256'))[:12]}")
    if header.get("compatible_core_sha256") != expected_core_sha256:
        raise ValueError("compatible_core_sha256 mismatch (frozen core lock rejected)")

    flat_tensors, _ = decode_and_verify_aligned_safetensors(payload, align=ALIGNMENT_BYTES)
    layers = [int(x) for x in header["hook_layers"]]
    parsed_shards: dict[str, dict[str, Any]] = {}
    for desc in header.get("shards", ()):
        sid = str(desc["shard_id"])
        tmap = {role: flat_tensors[f"shard.{sid}.{role}"] for role in SHARD_TENSOR_ROLES}
        num_facts = validate_shard_tensors(
            sid, tmap, num_layers=len(layers), d_model=int(header["d_model"]),
            router_dim=int(header["router_dim"]), rank_rule=int(header["rank_rule"]),
            fact_dim=int(header["fact_dim"]),
        )
        t_sha = compute_shard_tensor_sha256(tmap)
        if t_sha != desc["tensor_sha256"] or num_facts != int(desc["num_facts"]):
            raise ValueError(f"Shard '{sid}' tensor_sha256 or num_facts mismatch")
        parsed_shards[sid] = {
            "shard_id": sid, "shard_sha256": str(desc["shard_sha256"]),
            "tensor_sha256": t_sha, "num_facts": num_facts, "tensors": tmap,
        }
    return header, parsed_shards


def load_and_verify_dkw_v2(
    raw: bytes,
    *,
    expected_core_sha256: str,
    expected_arch_version: str = DEFAULT_ARCH_VERSION,
) -> dict[str, Any]:
    """Run all fail-closed checks on a full .dkw v2 package and return an immutable bundle."""
    header, parsed_shards = _parse_and_verify_frame(
        raw, expected_magic=DKW_V2_MAGIC, expected_format=DKW_V2_FORMAT_VERSION,
        expected_kind="full", expected_core_sha256=expected_core_sha256,
        expected_arch_version=expected_arch_version,
    )
    if sorted(parsed_shards.keys()) != list(header.get("all_shard_ids", [])):
        raise ValueError("all_shard_ids does not match loaded shards")
    actual_kb_sha = compute_kb_sha256(
        arch_version=str(header["arch_version"]),
        compatible_core_sha256=str(header["compatible_core_sha256"]),
        hook_layers=header["hook_layers"], d_model=int(header["d_model"]),
        router_dim=int(header["router_dim"]), rank_rule=int(header["rank_rule"]),
        fact_dim=int(header["fact_dim"]), weight_dtype=str(header["weight_dtype"]),
        shard_entries=list(parsed_shards.values()),
    )
    if actual_kb_sha != header.get("kb_sha256"):
        raise ValueError(f"kb_sha256 mismatch: {actual_kb_sha[:12]} != {str(header.get('kb_sha256'))[:12]}")
    return {"header": header, "kb_sha256": actual_kb_sha, "shards": parsed_shards}


def apply_dkwp_v2(
    active_bundle: Mapping[str, Any],
    raw_patch: bytes,
    *,
    expected_core_sha256: str,
    expected_arch_version: str = DEFAULT_ARCH_VERSION,
) -> dict[str, Any]:
    """Verify and CoW-merge an incremental .dkwp v2 patch without mutating active_bundle."""
    header, patch_shards = _parse_and_verify_frame(
        raw_patch, expected_magic=DKWP_V2_MAGIC, expected_format=DKWP_V2_FORMAT_VERSION,
        expected_kind="delta_patch", expected_core_sha256=expected_core_sha256,
        expected_arch_version=expected_arch_version,
    )
    if header.get("base_kb_sha256") != active_bundle.get("kb_sha256"):
        raise ValueError(
            f"base_kb_sha256 mismatch (out-of-order/replay): "
            f"{str(header.get('base_kb_sha256'))[:12]} != {str(active_bundle.get('kb_sha256'))[:12]}"
        )
    merged_shards: dict[str, dict[str, Any]] = dict(active_bundle["shards"])
    for sid in header.get("tombstone_shard_ids", ()):
        merged_shards.pop(str(sid), None)
    for sid, entry in patch_shards.items():
        merged_shards[sid] = entry
    if sorted(merged_shards.keys()) != list(header.get("all_shard_ids", [])):
        raise ValueError("Post-merge shard IDs do not match all_shard_ids")

    actual_kb_sha = compute_kb_sha256(
        arch_version=str(header["arch_version"]),
        compatible_core_sha256=str(header["compatible_core_sha256"]),
        hook_layers=header["hook_layers"], d_model=int(header["d_model"]),
        router_dim=int(header["router_dim"]), rank_rule=int(header["rank_rule"]),
        fact_dim=int(header["fact_dim"]), weight_dtype=str(header["weight_dtype"]),
        shard_entries=list(merged_shards.values()),
    )
    if actual_kb_sha != header.get("target_kb_sha256"):
        raise ValueError(
            f"target_kb_sha256 mismatch after CoW merge: "
            f"{actual_kb_sha[:12]} != {str(header.get('target_kb_sha256'))[:12]}"
        )
    new_header = dict(active_bundle["header"])
    new_header["kb_version"] = header["kb_version"]
    new_header["ontology_sha256"] = header["ontology_sha256"]
    new_header["kb_sha256"] = actual_kb_sha
    new_header["router_collision_max_cos"] = header["router_collision_max_cos"]
    new_header["all_shard_ids"] = sorted(merged_shards.keys())
    return {"header": new_header, "kb_sha256": actual_kb_sha, "shards": merged_shards}
