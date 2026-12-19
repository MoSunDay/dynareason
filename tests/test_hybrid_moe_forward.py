"""Pure-functional CPU + CUDA tests for Hybrid Ontology-MoE forward & Tier-2 isolation (0 class)."""

from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.moe.fact_expert import forward_fact_expert_single  # noqa: E402
from dynareason_v2.moe.hook_layer import (  # noqa: E402
    forward_ontology_moe_hook,
    init_hook_layer_params,
    init_tier2_session_state,
    pack_bank_for_forward,
    update_tier2_fast_weights,
)
from dynareason_v2.protocol.aligned_st import sha256_bytes  # noqa: E402
from dynareason_v2.protocol.dkw_v2 import load_and_verify_dkw_v2, pack_dkw_v2  # noqa: E402


def _make_shard(seed: int, *, d_model: int = 64, router_dim: int = 16, rank_rule: int = 4, fact_dim: int = 16, num_facts: int = 4, num_layers: int = 2) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    rk = F.normalize(torch.randn(router_dim, generator=g, dtype=torch.float32), dim=0)
    mask = torch.ones(num_facts, dtype=torch.uint8)
    return {
        "shard_sha256": sha256_bytes(f"s-{seed}".encode("utf-8")),
        "tensors": {
            "router_key": rk,
            "rule_u_gate": torch.randn(num_layers, rank_rule, d_model, generator=g) * 0.05,
            "rule_u_up": torch.randn(num_layers, rank_rule, d_model, generator=g) * 0.05,
            "rule_v_down": torch.randn(num_layers, d_model, rank_rule, generator=g) * 0.05,
            "fact_k_subj": F.normalize(torch.randn(num_facts, fact_dim, generator=g), dim=-1),
            "fact_k_rel": F.normalize(torch.randn(num_facts, fact_dim, generator=g), dim=-1),
            "fact_v_obj": torch.randn(num_facts, d_model, generator=g) * 0.1,
            "fact_mask": mask,
        },
    }


def test_dynamic_scaling_0_16_256_and_zero_residual_on_empty_or_abstain() -> None:
    d_model, router_dim, fact_dim = 64, 16, 16
    params = init_hook_layer_params(d_model, router_dim, fact_dim, seed=7)
    g = torch.Generator().manual_seed(11)
    h = torch.randn(2, 5, d_model, generator=g)
    base_ffn = torch.randn(2, 5, d_model, generator=g)
    expected_base = h + base_ffn

    # M == 0 (empty bank) -> bit-exact 0.000000 external residual
    out0, diag0 = forward_ontology_moe_hook(h, base_ffn, params, pack_bank_for_forward(None), layer_idx=0, top_k=2)
    assert (out0 - expected_base).abs().max().item() == 0.0
    assert diag0["abstain_prob"].min().item() == 1.0

    # Dynamic scaling M=16 and M=256 with the EXACT same layer params (no re-init)
    for m_size in (16, 256):
        shards = {f"shard:m{m_size}:b{i:03d}": _make_shard(500 + i) for i in range(m_size)}
        bank = pack_bank_for_forward(shards)
        out_m, diag_m = forward_ontology_moe_hook(h, base_ffn, params, bank, layer_idx=0, top_k=2)
        assert out_m.shape == h.shape
        assert torch.isfinite(out_m).all()
        assert diag_m["topk_indices"].shape == (2, 5, 2)

        # High abstain threshold (1.01 > max possible cosine 1.0) -> exact 0.000000 residual
        out_abs, diag_abs = forward_ontology_moe_hook(h, base_ffn, params, bank, layer_idx=0, top_k=2, abstain_threshold=1.01)
        assert (out_abs - expected_base).abs().max().item() == 0.0
        assert diag_abs["rule_norm"] == 0.0 and diag_abs["fact_norm"] == 0.0


def test_unrouted_expert_modification_causes_exact_zero_drift() -> None:
    d_model, router_dim, fact_dim = 64, 16, 16
    params = init_hook_layer_params(d_model, router_dim, fact_dim, seed=19)
    h = torch.randn(1, 4, d_model, generator=torch.Generator().manual_seed(23))
    base_ffn = torch.randn(1, 4, d_model, generator=torch.Generator().manual_seed(29))

    shards = {f"shard:u:b{i:02d}": _make_shard(700 + i) for i in range(16)}
    bank0 = pack_bank_for_forward(shards)
    out0, diag0 = forward_ontology_moe_hook(h, base_ffn, params, bank0, layer_idx=1, top_k=2)

    routed_set = set(int(x) for x in diag0["topk_indices"].reshape(-1).tolist())
    unrouted_idx = next(i for i in range(16) if i not in routed_set)
    unrouted_sid = bank0["shard_ids"][unrouted_idx]

    # Radically alter the unrouted expert's weights (while keeping its router_key identical)
    shards_mod = copy.deepcopy(shards)
    shards_mod[unrouted_sid]["tensors"]["rule_v_down"].fill_(99.0)
    shards_mod[unrouted_sid]["tensors"]["fact_v_obj"].fill_(-88.0)
    bank1 = pack_bank_for_forward(shards_mod)
    out1, _ = forward_ontology_moe_hook(h, base_ffn, params, bank1, layer_idx=1, top_k=2)

    assert (out1 - out0).abs().max().item() == 0.0


def test_fact_expert_min_and_conjunctive_selectivity_and_mask() -> None:
    d_model, fact_dim = 32, 16
    params = init_hook_layer_params(d_model, 16, fact_dim, seed=31, init_tau_fact=24.0, init_bias_fact=-18.0)
    h = torch.randn(1, d_model, generator=torch.Generator().manual_seed(37))
    qs = F.normalize(F.linear(h, params["fact_query"]["q_subj"]), dim=-1)
    qr = F.normalize(F.linear(h, params["fact_query"]["q_rel"]), dim=-1)
    # Construct orthogonal decoy vectors
    orth_s = F.normalize(torch.randn(1, fact_dim, generator=torch.Generator().manual_seed(41)), dim=-1)
    orth_s = F.normalize(orth_s - (orth_s * qs).sum() * qs, dim=-1)
    orth_r = F.normalize(torch.randn(1, fact_dim, generator=torch.Generator().manual_seed(43)), dim=-1)
    orth_r = F.normalize(orth_r - (orth_r * qr).sum() * qr, dim=-1)

    # Row 0: exact (subj & rel) match; Row 1: subj matches only; Row 2: exact match but masked out (0)
    k_subj = torch.cat([qs, qs, qs], dim=0)
    k_rel = torch.cat([qr, orth_r, qr], dim=0)
    v_obj = torch.stack([torch.ones(d_model) * 2.0, torch.ones(d_model) * 100.0, torch.ones(d_model) * -50.0], dim=0)
    mask = torch.tensor([1, 1, 0], dtype=torch.uint8)

    out, gate = forward_fact_expert_single(h, params["fact_query"], k_subj, k_rel, v_obj, mask)
    assert gate[0, 0].item() > 0.99, f"Exact match gate too low: {gate[0, 0].item()}"
    assert gate[0, 1].item() < 1e-6, f"Partial match leaked through min-AND: {gate[0, 1].item()}"
    assert gate[0, 2].item() == 0.0, "Tombstoned fact_mask=0 must produce exact 0.0 gate"
    assert (out - 1.0).abs().max().item() < 0.02


def test_tier2_isolation_dkw_v2_integration_and_cuda_parity() -> None:
    d_model, router_dim, fact_dim = 64, 16, 16
    params = init_hook_layer_params(d_model, router_dim, fact_dim, tier2_dim=16, seed=53)
    core_sha = "a" * 64
    shards = {f"shard:k:b{i:02d}": _make_shard(800 + i) for i in range(4)}
    raw_dkw, _ = pack_dkw_v2(
        shards=shards, compatible_core_sha256=core_sha, hook_layers=[0, 2],
        d_model=d_model, router_dim=router_dim, rank_rule=4, fact_dim=fact_dim,
        ontology_sha256=sha256_bytes(b"o-moe"), weight_dtype="F32",
    )
    bundle = load_and_verify_dkw_v2(raw_dkw, expected_core_sha256=core_sha)
    bank_cpu = pack_bank_for_forward(bundle)

    h = torch.randn(2, 3, d_model, generator=torch.Generator().manual_seed(59))
    base_ffn = torch.randn(2, 3, d_model, generator=torch.Generator().manual_seed(61))

    # Tier-2 session isolation: writing to session A never mutates session 0 or session B
    t2_init = init_tier2_session_state(16)
    t2_a = update_tier2_fast_weights(t2_init, torch.randn(16, generator=torch.Generator().manual_seed(67)), torch.randn(16, generator=torch.Generator().manual_seed(71)))
    assert t2_init["write_count"] == 0 and t2_a["write_count"] == 1
    out_clean, _ = forward_ontology_moe_hook(h, base_ffn, params, bank_cpu, layer_idx=0, tier2_state=t2_init)
    out_sess_a, diag_a = forward_ontology_moe_hook(h, base_ffn, params, bank_cpu, layer_idx=0, tier2_state=t2_a)
    assert diag_a["tier2_norm"] > 0.0
    assert (out_sess_a - out_clean).abs().max().item() > 0.0

    # CUDA forward + gradient flow parity check when GPU is available (node04 RTX 2080Ti)
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        params_gpu = {
            "router": {k: v.to(dev).detach().requires_grad_(True) for k, v in params["router"].items()},
            "fact_query": {k: v.to(dev).detach().requires_grad_(True) for k, v in params["fact_query"].items()},
            "gamma": params["gamma"].to(dev).detach().requires_grad_(True),
            "tier2_q": params["tier2_q"].to(dev).detach().requires_grad_(True),
            "tier2_out": params["tier2_out"].to(dev).detach().requires_grad_(True),
            "tier2_gamma": params["tier2_gamma"].to(dev).detach().requires_grad_(True),
        }
        bank_gpu = pack_bank_for_forward(bundle, device=dev)
        out_gpu, _ = forward_ontology_moe_hook(h.to(dev), base_ffn.to(dev), params_gpu, bank_gpu, layer_idx=0, top_k=2)
        assert (out_gpu.detach().cpu() - out_clean).abs().max().item() < 1e-4
        out_gpu.pow(2).mean().backward()
        assert params_gpu["router"]["q_proj"].grad is not None
        assert params_gpu["fact_query"]["q_subj"].grad is not None
        assert params_gpu["gamma"].grad is not None


def test_moe_modules_pure_functional_and_line_budget() -> None:
    paths = sorted((SRC_DIR / "dynareason_v2" / "moe").glob("*.py")) + [Path(__file__)]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 400, f"{path} exceeds 400 lines"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class in {path}: {classes}"
