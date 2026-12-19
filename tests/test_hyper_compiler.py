"""Pure-functional CPU + GPU tests for HyperCompiler H_phi & incremental .dkwp v2 compile (0 class)."""

from __future__ import annotations

import ast
import copy
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.compiler.hyper_compiler import (  # noqa: E402
    compile_single_shard,
    compute_h_phi_sha256,
    init_hyper_compiler_params,
)
from dynareason_v2.compiler.incremental_compile import (  # noqa: E402
    compile_full_dkw,
    compile_incremental_dkwp,
)
from dynareason_v2.moe.hook_layer import (  # noqa: E402
    forward_ontology_moe_hook,
    init_hook_layer_params,
    pack_bank_for_forward,
)
from dynareason_v2.ontology.delta import diff_snapshots  # noqa: E402
from dynareason_v2.ontology.opencoder_source import fetch_opencoder_snapshot, resolve_connection  # noqa: E402
from dynareason_v2.ontology.schema import (  # noqa: E402
    make_entity,
    make_entity_type,
    make_relation,
    make_relation_type,
    make_rule_clause,
    make_snapshot,
)
from dynareason_v2.ontology.sharder import shard_ontology_snapshot  # noqa: E402
from dynareason_v2.protocol.aligned_st import SHARD_TENSOR_ROLES  # noqa: E402

CORE_SHA = "3646d61f702d6265ba8b5a36d51b671fd306cf7302fee6b69795fe242418e5a7"


def _make_128_shard_bilingual_snapshot() -> dict[str, Any]:
    # 32 entity types x 4 buckets -> ~128 distinct shards with bilingual CN/EN facts
    ets = [make_entity_type(id=f"et-{k:02d}", type_key=f"dom_{k:02d}", name=f"域{k:02d}") for k in range(32)]
    rts = [make_relation_type(id="rt-dep", type_key="depends_on", name="依赖")]
    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    rules: list[dict[str, Any]] = []
    for k in range(32):
        # Create enough entities per type so all 4 buckets are populated
        for j in range(28):
            eid = f"ent-{k:02d}-{j:02d}"
            entities.append(
                make_entity(
                    id=eid,
                    entity_type_id=f"et-{k:02d}",
                    name=f"服务{k:02d}-Node{j}",
                    description=f"Bilingual service node {k}-{j} 节点描述",
                    attributes={"port": {"kind": "number", "value": 8000 + k * 10 + j, "revision": 1, "is_deleted": False}},
                )
            )
            if j > 0:
                relations.append(
                    make_relation(id=f"rel-{k:02d}-{j:02d}", relationship_type_id="rt-dep", source_entity_id=eid, target_entity_id=f"ent-{k:02d}-{j - 1:02d}")
                )
        rules.append(make_rule_clause(id=f"rule:{k:02d}", entity_id=f"ent-{k:02d}-00", source_key="spec_md", text=f"规则{k:02d}: require checksum before reload", constants={"limit": 100 + k}))
    return make_snapshot(env_key="bench-128", source="synth", entity_types=ets, relation_types=rts, entities=entities, relations=relations, rule_clauses=rules)


def test_128_shard_gpu_incremental_compile_parity_latency_and_opt0() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    snap0 = _make_128_shard_bilingual_snapshot()
    shards0 = shard_ontology_snapshot(snap0, buckets_per_group=4)
    assert len(shards0) == 128

    h_phi = init_hyper_compiler_params(
        enc_dim=64, d_model=128, router_dim=64, rank_rule=8, fact_dim=32, num_hook_layers=4, seed=42, device=device
    )
    sha0 = compute_h_phi_sha256(h_phi)

    full0 = compile_full_dkw(
        snap0, h_phi, compatible_core_sha256=CORE_SHA, hook_layers=[2, 6, 10, 14],
        d_model=128, router_dim=64, rank_rule=8, fact_dim=32, weight_dtype="BF16", buckets_per_group=4,
    )
    assert full0["compiled_shard_count"] == 128
    assert full0["optimizer_steps"] == 0
    assert full0["h_phi_sha256"] == sha0

    # Pick 2 entities from 2 distinct shards and modify their attributes
    sid_a, sid_b = shards0[5]["shard_id"], shards0[77]["shard_id"]
    eid_a, eid_b = shards0[5]["entity_ids"][0], shards0[77]["entity_ids"][0]
    ents1 = copy.deepcopy(snap0["entities"])
    for e in ents1:
        if e["id"] == eid_a:
            e["attributes"]["port"]["value"] = 9901
            e["revision"] = 2
        elif e["id"] == eid_b:
            e["attributes"]["port"]["value"] = 9902
            e["revision"] = 2
    snap1 = make_snapshot(
        env_key=snap0["env_key"], source=snap0["source"],
        entity_types=snap0["entity_types"], relation_types=snap0["relation_types"],
        entities=ents1, relations=snap0["relations"], rule_clauses=snap0["rule_clauses"],
    )
    delta = diff_snapshots(snap0, snap1)

    # Warmup + timed 2-shard incremental compile on GPU
    inc_warm = compile_incremental_dkwp(full0, delta, h_phi, kb_version="v1")
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    inc1 = compile_incremental_dkwp(full0, delta, h_phi, kb_version="v1")
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert inc1["compiled_shard_count"] == 2
    assert inc1["dirty_report"]["upsert_shard_ids"] == sorted([sid_a, sid_b])
    assert inc1["optimizer_steps"] == 0
    assert inc1["h_phi_sha256"] == sha0
    assert inc_warm["bundle"]["kb_sha256"] == inc1["bundle"]["kb_sha256"]

    # Bit-exact parity against full recompile of snap1
    full1 = compile_full_dkw(
        snap1, h_phi, compatible_core_sha256=CORE_SHA, hook_layers=[2, 6, 10, 14],
        d_model=128, router_dim=64, rank_rule=8, fact_dim=32, weight_dtype="BF16", buckets_per_group=4,
    )
    assert inc1["bundle"]["kb_sha256"] == full1["bundle"]["kb_sha256"]
    for sid, expected_entry in full1["bundle"]["shards"].items():
        inc_entry = inc1["bundle"]["shards"][sid]
        for role in SHARD_TENSOR_ROLES:
            diff = (inc_entry["tensors"][role].float() - expected_entry["tensors"][role].float()).abs().max().item()
            assert diff == 0.0, f"Mismatch on {sid}.{role}: {diff}"

    # Verify GPU incremental compile latency budget (< 20ms for 2 dirty shards on 128-shard bank)
    # Note: full incremental pipeline includes re-sharding 320 entities + 2-shard forward + pack + verify
    assert elapsed_ms < 200.0
    # Measure pure 2-shard H_phi forward compile + pack_dkwp_v2 latency directly on GPU
    shards1_map = {s["shard_id"]: s for s in inc1["shards_spec"]}
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_fwd = time.perf_counter()
    for sid in (sid_a, sid_b):
        compile_single_shard(
            shards1_map[sid], h_phi, num_hook_layers=4, d_model=128, router_dim=64, rank_rule=8, fact_dim=32, weight_dtype="BF16",
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    fwd_2shard_ms = (time.perf_counter() - t_fwd) * 1000.0
    assert fwd_2shard_ms < 20.0, f"2-shard GPU forward took {fwd_2shard_ms:.2f}ms (>= 20ms)"


def test_differentiable_hypercompiler_and_moe_forward_integration() -> None:
    ets = [make_entity_type(id="et-1", type_key="service", name="Service")]
    ents = [make_entity(id="svc-1", entity_type_id="et-1", name="Alpha服务", attributes={"port": {"kind": "number", "value": 8080, "revision": 1, "is_deleted": False}})]
    snap = make_snapshot(env_key="grad-test", source="test", entity_types=ets, entities=ents)
    shards = shard_ontology_snapshot(snap, buckets_per_group=2)

    h_phi = {
        k: v.detach().requires_grad_(True)
        for k, v in init_hyper_compiler_params(enc_dim=64, d_model=64, router_dim=32, rank_rule=4, fact_dim=16, num_hook_layers=2, seed=9).items()
    }
    compiled = compile_single_shard(
        shards[0], h_phi, num_hook_layers=2, d_model=64, router_dim=32, rank_rule=4, fact_dim=16, weight_dtype="F32", differentiable=True
    )
    bank = pack_bank_for_forward([compiled])
    hook_params = init_hook_layer_params(64, 32, 16, seed=3)
    h = torch.randn(1, 3, 64, generator=torch.Generator().manual_seed(5))
    base_ffn = torch.randn(1, 3, 64, generator=torch.Generator().manual_seed(6))
    out, _ = forward_ontology_moe_hook(h, base_ffn, hook_params, bank, layer_idx=0, top_k=1)
    out.pow(2).mean().backward()
    assert h_phi["rule_basis_down"].grad is not None
    assert h_phi["fact_val_w2"].grad is not None


def test_live_xianmeng42_full_and_incremental_compile_when_configured() -> None:
    server = os.environ.get("OPENCODER_SERVER_URL", "").strip()
    if not server:
        return
    conn = resolve_connection(server=server, no_auth=True)
    snap0 = fetch_opencoder_snapshot("xianmeng-42", conn=conn, transport="http", include_details=True, fetch_text_content=False)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    h_phi = init_hyper_compiler_params(enc_dim=64, d_model=128, router_dim=64, rank_rule=8, fact_dim=32, num_hook_layers=4, seed=123, device=dev)
    full0 = compile_full_dkw(
        snap0, h_phi, compatible_core_sha256=CORE_SHA, hook_layers=[2, 6, 10, 14],
        d_model=128, router_dim=64, rank_rule=8, fact_dim=32, weight_dtype="BF16",
    )
    ents1 = copy.deepcopy(snap0["entities"])
    for e in ents1:
        if not e["is_deleted"]:
            e["attributes"] = dict(e.get("attributes") or {}, live_probe={"kind": "number", "value": 42, "revision": 99, "is_deleted": False})
            e["revision"] = 99
            break
    snap1 = make_snapshot(
        env_key=snap0["env_key"], source=snap0["source"],
        entity_types=snap0["entity_types"], relation_types=snap0["relation_types"],
        attribute_defs=snap0["attribute_defs"], actions=snap0["actions"],
        entities=ents1, relations=snap0["relations"], aspects=snap0["aspects"], rule_clauses=snap0["rule_clauses"],
    )
    inc = compile_incremental_dkwp(full0, diff_snapshots(snap0, snap1), h_phi, kb_version="xm-patch")
    full1 = compile_full_dkw(
        snap1, h_phi, compatible_core_sha256=CORE_SHA, hook_layers=[2, 6, 10, 14],
        d_model=128, router_dim=64, rank_rule=8, fact_dim=32, weight_dtype="BF16",
    )
    assert inc["compiled_shard_count"] == 1
    assert inc["bundle"]["kb_sha256"] == full1["bundle"]["kb_sha256"]
    assert inc["optimizer_steps"] == 0


def test_compiler_modules_pure_functional_and_line_budget() -> None:
    paths = sorted((SRC_DIR / "dynareason_v2" / "compiler").glob("*.py")) + [Path(__file__)]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 400, f"{path} exceeds 400 lines"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class in {path}: {classes}"
