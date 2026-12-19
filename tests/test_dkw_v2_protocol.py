"""Pure-functional tests and ORLM cross-language golden vector checks for .dkw/.dkwp v2 (0 class)."""

from __future__ import annotations

import ast
import json
import struct
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "dkw_v2_golden_manifest.json"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.protocol.aligned_st import (  # noqa: E402
    ALIGNMENT_BYTES,
    SHARD_TENSOR_ROLES,
    sha256_bytes,
)
from dynareason_v2.protocol.dkw_v2 import (  # noqa: E402
    DEFAULT_ARCH_VERSION,
    apply_dkwp_v2,
    load_and_verify_dkw_v2,
    pack_dkw_v2,
    pack_dkwp_v2,
)

CORE_SHA = "3646d61f702d6265ba8b5a36d51b671fd306cf7302fee6b69795fe242418e5a7"


def _make_deterministic_shard(
    seed: int,
    *,
    num_layers: int = 4,
    d_model: int = 128,
    router_dim: int = 32,
    rank_rule: int = 8,
    fact_dim: int = 32,
    num_facts: int = 6,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    rk = torch.randn(router_dim, generator=g, dtype=torch.float32)
    rk = rk / rk.norm().clamp(min=1e-8)
    mask = torch.ones(num_facts, dtype=torch.uint8)
    if num_facts > 2:
        mask[-1] = 0
    tensors = {
        "router_key": rk,
        "rule_u_gate": torch.randn(num_layers, rank_rule, d_model, generator=g, dtype=torch.float32).to(dtype),
        "rule_u_up": torch.randn(num_layers, rank_rule, d_model, generator=g, dtype=torch.float32).to(dtype),
        "rule_v_down": torch.randn(num_layers, d_model, rank_rule, generator=g, dtype=torch.float32).to(dtype),
        "fact_k_subj": torch.randn(num_facts, fact_dim, generator=g, dtype=torch.float32),
        "fact_k_rel": torch.randn(num_facts, fact_dim, generator=g, dtype=torch.float32),
        "fact_v_obj": torch.randn(num_facts, d_model, generator=g, dtype=torch.float32).to(dtype),
        "fact_mask": mask,
    }
    return {"shard_sha256": sha256_bytes(f"shard-seed-{seed}".encode("utf-8")), "tensors": tensors}


def _assert_all_file_offsets_256_aligned(raw: bytes) -> None:
    hdr_len = struct.unpack("<I", raw[8:12])[0]
    payload_start = 12 + hdr_len
    assert payload_start % ALIGNMENT_BYTES == 0
    payload = raw[payload_start:]
    st_hdr_len = struct.unpack("<Q", payload[:8])[0]
    data_base = 8 + st_hdr_len
    assert data_base % ALIGNMENT_BYTES == 0
    st_hdr = json.loads(payload[8:data_base].decode("utf-8"))
    for name, entry in st_hdr.items():
        if name.startswith("__align.") or name == "__metadata__":
            continue
        start = int(entry["data_offsets"][0])
        assert start % ALIGNMENT_BYTES == 0
        assert (payload_start + data_base + start) % ALIGNMENT_BYTES == 0


def test_128_shard_incremental_size_ratio_and_bit_exact_cow_merge() -> None:
    hook_layers = [2, 6, 10, 14]
    shards_v0 = {f"shard:type:svc:b{i:03d}": _make_deterministic_shard(1000 + i) for i in range(128)}
    raw_v0, hdr_v0 = pack_dkw_v2(
        shards=shards_v0, compatible_core_sha256=CORE_SHA, hook_layers=hook_layers,
        d_model=128, router_dim=32, rank_rule=8, fact_dim=32,
        ontology_sha256=sha256_bytes(b"onto-v0"), kb_version="v0", weight_dtype="BF16",
        router_collision_max_cos=0.41,
    )
    _assert_all_file_offsets_256_aligned(raw_v0)
    bundle_v0 = load_and_verify_dkw_v2(raw_v0, expected_core_sha256=CORE_SHA)

    # Modify 2 shards and tombstone 1 shard -> build BOTH full v1 and sparse .dkwp v2
    dirty_a = "shard:type:svc:b007"
    dirty_b = "shard:type:svc:b099"
    tombstone_id = "shard:type:svc:b120"
    upsert_map = {
        dirty_a: _make_deterministic_shard(9001, num_facts=9),
        dirty_b: _make_deterministic_shard(9002, num_facts=4),
    }
    shards_v1 = dict(shards_v0)
    shards_v1.pop(tombstone_id)
    shards_v1[dirty_a] = upsert_map[dirty_a]
    shards_v1[dirty_b] = upsert_map[dirty_b]

    raw_v1_full, _ = pack_dkw_v2(
        shards=shards_v1, compatible_core_sha256=CORE_SHA, hook_layers=hook_layers,
        d_model=128, router_dim=32, rank_rule=8, fact_dim=32,
        ontology_sha256=sha256_bytes(b"onto-v1"), kb_version="v1", weight_dtype="BF16",
        router_collision_max_cos=0.42,
    )
    bundle_v1_full = load_and_verify_dkw_v2(raw_v1_full, expected_core_sha256=CORE_SHA)

    raw_patch, patch_hdr = pack_dkwp_v2(
        base_bundle=bundle_v0, upsert_shards=upsert_map, tombstone_shard_ids=[tombstone_id],
        ontology_sha256=sha256_bytes(b"onto-v1"), kb_version="v1", router_collision_max_cos=0.42,
    )
    _assert_all_file_offsets_256_aligned(raw_patch)
    ratio = len(raw_v1_full) / len(raw_patch)
    assert ratio >= 20.0, f"Expected >=20x shrink ratio, got {ratio:.2f}x ({len(raw_v1_full)} vs {len(raw_patch)})"

    bundle_v1_merged = apply_dkwp_v2(bundle_v0, raw_patch, expected_core_sha256=CORE_SHA)
    assert bundle_v1_merged["kb_sha256"] == bundle_v1_full["kb_sha256"]
    assert patch_hdr["target_kb_sha256"] == bundle_v1_full["kb_sha256"]
    assert tombstone_id not in bundle_v1_merged["shards"]
    assert tombstone_id in bundle_v0["shards"], "Active bundle_v0 must never be mutated"

    # Bit-exact parity (max_abs_diff == 0.0) & CoW tensor pointer reuse for untouched shards
    for sid, expected_entry in bundle_v1_full["shards"].items():
        merged_entry = bundle_v1_merged["shards"][sid]
        for role in SHARD_TENSOR_ROLES:
            diff = (merged_entry["tensors"][role].float() - expected_entry["tensors"][role].float()).abs().max().item()
            assert diff == 0.0, f"Tensor diff on {sid}.{role}: {diff}"
        if sid not in (dirty_a, dirty_b):
            assert merged_entry is bundle_v0["shards"][sid], f"Expected CoW object reuse for {sid}"


def test_six_class_fail_closed_fault_injection() -> None:
    shards = {"shard:a:b00": _make_deterministic_shard(10, d_model=64, router_dim=16, rank_rule=4, fact_dim=16, num_facts=3, dtype=torch.float16)}
    raw, hdr = pack_dkw_v2(
        shards=shards, compatible_core_sha256=CORE_SHA, hook_layers=[0, 2, 4, 6],
        d_model=64, router_dim=16, rank_rule=4, fact_dim=16,
        ontology_sha256=sha256_bytes(b"o0"), kb_version="v0", weight_dtype="FP16",
    )
    bundle = load_and_verify_dkw_v2(raw, expected_core_sha256=CORE_SHA)
    raw_patch, _ = pack_dkwp_v2(
        base_bundle=bundle,
        upsert_shards={"shard:a:b00": _make_deterministic_shard(11, d_model=64, router_dim=16, rank_rule=4, fact_dim=16, num_facts=3, dtype=torch.float16)},
        tombstone_shard_ids=[], ontology_sha256=sha256_bytes(b"o1"), kb_version="v1",
    )

    # 1. Bad magic
    with pytest.raises(ValueError, match="Invalid magic"):
        load_and_verify_dkw_v2(b"DRDKW001" + raw[8:], expected_core_sha256=CORE_SHA)
    # 2. Flipped 1 byte in payload -> payload_sha256 reject
    tampered = bytearray(raw)
    tampered[-1] ^= 0xFF
    with pytest.raises(ValueError, match="payload_sha256"):
        load_and_verify_dkw_v2(bytes(tampered), expected_core_sha256=CORE_SHA)
    # 3. Core SHA mismatch
    with pytest.raises(ValueError, match="compatible_core_sha256"):
        load_and_verify_dkw_v2(raw, expected_core_sha256="0" * 64)
    # 4. Arch version mismatch
    with pytest.raises(ValueError, match="arch_version"):
        load_and_verify_dkw_v2(raw, expected_core_sha256=CORE_SHA, expected_arch_version="wrong-arch")
    # 5. Out-of-order / duplicate patch replay
    bundle_v1 = apply_dkwp_v2(bundle, raw_patch, expected_core_sha256=CORE_SHA)
    with pytest.raises(ValueError, match="base_kb_sha256"):
        apply_dkwp_v2(bundle_v1, raw_patch, expected_core_sha256=CORE_SHA)
    # 6. FM-1 router collision >= 0.75 rejected on pack
    with pytest.raises(ValueError, match="FM-1"):
        pack_dkw_v2(
            shards=shards, compatible_core_sha256=CORE_SHA, hook_layers=[0, 2, 4, 6],
            d_model=64, router_dim=16, rank_rule=4, fact_dim=16,
            ontology_sha256=sha256_bytes(b"o0"), router_collision_max_cos=0.76,
        )
    assert hdr["kb_sha256"] == bundle["kb_sha256"]


def build_golden_vector_manifest() -> dict[str, Any]:
    hook_layers = [0, 2]
    shards0 = {
        "shard:golden:b00": _make_deterministic_shard(202601, num_layers=2, d_model=32, router_dim=16, rank_rule=4, fact_dim=16, num_facts=4, dtype=torch.float32),
        "shard:golden:b01": _make_deterministic_shard(202602, num_layers=2, d_model=32, router_dim=16, rank_rule=4, fact_dim=16, num_facts=3, dtype=torch.float32),
    }
    raw_full, hdr_full = pack_dkw_v2(
        shards=shards0, compatible_core_sha256=CORE_SHA, hook_layers=hook_layers,
        d_model=32, router_dim=16, rank_rule=4, fact_dim=16,
        ontology_sha256=sha256_bytes(b"golden-onto-v0"), kb_version="golden-v0",
        arch_version=DEFAULT_ARCH_VERSION, weight_dtype="F32", router_collision_max_cos=0.25,
    )
    bundle0 = load_and_verify_dkw_v2(raw_full, expected_core_sha256=CORE_SHA)
    raw_patch, hdr_patch = pack_dkwp_v2(
        base_bundle=bundle0,
        upsert_shards={"shard:golden:b01": _make_deterministic_shard(202603, num_layers=2, d_model=32, router_dim=16, rank_rule=4, fact_dim=16, num_facts=5, dtype=torch.float32)},
        tombstone_shard_ids=[], ontology_sha256=sha256_bytes(b"golden-onto-v1"), kb_version="golden-v1",
        router_collision_max_cos=0.26,
    )
    bundle1 = apply_dkwp_v2(bundle0, raw_patch, expected_core_sha256=CORE_SHA)
    return {
        "spec": "dkw-v2-golden-v1",
        "compatible_core_sha256": CORE_SHA,
        "arch_version": DEFAULT_ARCH_VERSION,
        "full_bytes_len": len(raw_full),
        "full_bytes_sha256": sha256_bytes(raw_full),
        "full_kb_sha256": hdr_full["kb_sha256"],
        "full_payload_sha256": hdr_full["payload_sha256"],
        "patch_bytes_len": len(raw_patch),
        "patch_bytes_sha256": sha256_bytes(raw_patch),
        "patch_base_kb_sha256": hdr_patch["base_kb_sha256"],
        "patch_target_kb_sha256": hdr_patch["target_kb_sha256"],
        "merged_kb_sha256": bundle1["kb_sha256"],
    }


def test_cross_language_golden_manifest_parity() -> None:
    actual = build_golden_vector_manifest()
    assert FIXTURE_PATH.is_file(), f"Missing golden fixture {FIXTURE_PATH}"
    expected = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert actual == expected


def test_protocol_modules_pure_functional_and_line_budget() -> None:
    paths = [
        SRC_DIR / "dynareason_v2" / "protocol" / "aligned_st.py",
        SRC_DIR / "dynareason_v2" / "protocol" / "dkw_v2.py",
        Path(__file__),
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 400, f"{path} exceeds 400 lines"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class in {path}: {classes}"
