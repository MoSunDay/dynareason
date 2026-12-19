"""256-byte aligned Safetensors codec and shard tensor digest/shape validators (0 class)."""

from __future__ import annotations

import hashlib
import json
import struct
from typing import Any, Mapping, Sequence

import torch
from safetensors.torch import load as st_load_bytes

ALIGNMENT_BYTES = 256

SHARD_TENSOR_ROLES = (
    "router_key",
    "rule_u_gate",
    "rule_u_up",
    "rule_v_down",
    "fact_k_subj",
    "fact_k_rel",
    "fact_v_obj",
    "fact_mask",
)

_TORCH_TO_ST_DTYPE: Mapping[torch.dtype, str] = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.uint8: "U8",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def tensor_raw_bytes(t: torch.Tensor) -> bytes:
    cpu_t = t.detach().cpu().contiguous()
    if cpu_t.dtype == torch.bfloat16:
        return cpu_t.view(torch.uint16).numpy().tobytes()
    return cpu_t.numpy().tobytes()


def st_dtype(t: torch.Tensor) -> str:
    if t.dtype not in _TORCH_TO_ST_DTYPE:
        raise ValueError(f"Unsupported tensor dtype for dkw-v2: {t.dtype}")
    return _TORCH_TO_ST_DTYPE[t.dtype]


def encode_aligned_safetensors(
    tensors: Mapping[str, torch.Tensor],
    *,
    align: int = ALIGNMENT_BYTES,
) -> tuple[bytes, dict[str, dict[str, Any]]]:
    """Encode standard Safetensors with every real tensor offset aligned to `align` bytes."""
    header: dict[str, Any] = {}
    chunks: list[bytes] = []
    meta_out: dict[str, dict[str, Any]] = {}
    cursor = 0
    pad_idx = 0

    for name in sorted(tensors.keys()):
        if name.startswith("__align."):
            raise ValueError(f"Reserved tensor prefix '__align.' used by {name}")
        t = tensors[name].detach().cpu().contiguous()
        dtype_s = st_dtype(t)
        raw = tensor_raw_bytes(t)
        nbytes = len(raw)
        start = cursor
        end = start + nbytes
        header[name] = {"dtype": dtype_s, "shape": list(t.shape), "data_offsets": [start, end]}
        meta_out[name] = {"dtype": dtype_s, "shape": list(t.shape), "data_offset": start, "nbytes": nbytes}
        chunks.append(raw)
        cursor = end

        rem = cursor % align
        if rem != 0:
            pad_len = align - rem
            pad_name = f"__align.{pad_idx:06d}"
            pad_idx += 1
            header[pad_name] = {"dtype": "U8", "shape": [pad_len], "data_offsets": [cursor, cursor + pad_len]}
            chunks.append(b"\x00" * pad_len)
            cursor += pad_len

    hdr_bytes = canonical_json_bytes(header)
    hdr_pad = (align - ((8 + len(hdr_bytes)) % align)) % align
    hdr_bytes = hdr_bytes + (b" " * hdr_pad)
    payload = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)
    return payload, meta_out


def decode_and_verify_aligned_safetensors(
    payload: bytes,
    *,
    align: int = ALIGNMENT_BYTES,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, Any]]]:
    """Verify 256-byte alignment invariants and decode real tensors via standard safetensors."""
    if len(payload) < 8:
        raise ValueError("Truncated safetensors payload (<8 bytes)")
    st_hdr_len = struct.unpack("<Q", payload[:8])[0]
    data_base = 8 + st_hdr_len
    if data_base > len(payload):
        raise ValueError("Safetensors header_len exceeds payload size")
    if data_base % align != 0:
        raise ValueError(f"Safetensors data_base {data_base} is not {align}-byte aligned")
    st_hdr = json.loads(payload[8:data_base].decode("utf-8"))
    info_map: dict[str, dict[str, Any]] = {}
    for name, entry in st_hdr.items():
        if name == "__metadata__" or name.startswith("__align."):
            continue
        start, end = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        if start % align != 0:
            raise ValueError(f"Tensor '{name}' offset {start} is not {align}-byte aligned")
        info_map[name] = {
            "dtype": str(entry["dtype"]),
            "shape": list(entry["shape"]),
            "data_offset": start,
            "nbytes": end - start,
        }
    loaded_all = st_load_bytes(payload)
    real_tensors = {k: v for k, v in loaded_all.items() if not k.startswith("__align.")}
    return real_tensors, info_map


def validate_shard_tensors(
    shard_id: str,
    tensors: Mapping[str, torch.Tensor],
    *,
    num_layers: int,
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
) -> int:
    missing = [r for r in SHARD_TENSOR_ROLES if r not in tensors]
    if missing:
        raise ValueError(f"Shard '{shard_id}' missing tensor roles: {missing}")
    rk = tensors["router_key"]
    if list(rk.shape) != [router_dim] or rk.dtype != torch.float32:
        raise ValueError(f"Shard '{shard_id}' router_key shape/dtype mismatch: {list(rk.shape)} {rk.dtype}")
    if list(tensors["rule_u_gate"].shape) != [num_layers, rank_rule, d_model]:
        raise ValueError(f"Shard '{shard_id}' rule_u_gate shape mismatch")
    if list(tensors["rule_u_up"].shape) != [num_layers, rank_rule, d_model]:
        raise ValueError(f"Shard '{shard_id}' rule_u_up shape mismatch")
    if list(tensors["rule_v_down"].shape) != [num_layers, d_model, rank_rule]:
        raise ValueError(f"Shard '{shard_id}' rule_v_down shape mismatch")
    f_count = int(tensors["fact_mask"].shape[0])
    if f_count < 1 or tensors["fact_mask"].dtype != torch.uint8 or tensors["fact_mask"].ndim != 1:
        raise ValueError(f"Shard '{shard_id}' invalid fact_mask shape/dtype")
    if list(tensors["fact_k_subj"].shape) != [f_count, fact_dim]:
        raise ValueError(f"Shard '{shard_id}' fact_k_subj shape mismatch")
    if list(tensors["fact_k_rel"].shape) != [f_count, fact_dim]:
        raise ValueError(f"Shard '{shard_id}' fact_k_rel shape mismatch")
    if list(tensors["fact_v_obj"].shape) != [f_count, d_model]:
        raise ValueError(f"Shard '{shard_id}' fact_v_obj shape mismatch")
    return f_count


def compute_shard_tensor_sha256(tensors: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for role in SHARD_TENSOR_ROLES:
        t = tensors[role]
        meta = canonical_json_bytes({"role": role, "dtype": st_dtype(t), "shape": list(t.shape)})
        h.update(meta)
        h.update(tensor_raw_bytes(t))
    return h.hexdigest()


def compute_kb_sha256(
    *,
    arch_version: str,
    compatible_core_sha256: str,
    hook_layers: Sequence[int],
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    weight_dtype: str,
    shard_entries: Sequence[Mapping[str, Any]],
) -> str:
    body = {
        "arch_version": str(arch_version),
        "compatible_core_sha256": str(compatible_core_sha256),
        "hook_layers": [int(x) for x in sorted(hook_layers)],
        "d_model": int(d_model),
        "router_dim": int(router_dim),
        "rank_rule": int(rank_rule),
        "fact_dim": int(fact_dim),
        "weight_dtype": str(weight_dtype),
        "shards": [
            {
                "shard_id": str(s["shard_id"]),
                "shard_sha256": str(s["shard_sha256"]),
                "tensor_sha256": str(s["tensor_sha256"]),
                "num_facts": int(s["num_facts"]),
            }
            for s in sorted(shard_entries, key=lambda x: str(x["shard_id"]))
        ],
    }
    return sha256_bytes(canonical_json_bytes(body))
