"""Unit & report-gate tests for 10-3 Stage-3 Core-v3 Ontology-MoE joint training & ORLM parity (0 class)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import torch

from dynareason_v2.compiler.stage3_core_v3_joint import _check_vocab_self_decode
from dynareason_v2.compiler.train_core_v3_onto_moe import _average_safetensors_dicts

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stage3_files_pure_functional_and_within_line_limits() -> None:
    targets = [
        (REPO_ROOT / "src/dynareason_v2/compiler/stage3_core_v3_joint.py", 400),
        (REPO_ROOT / "src/dynareason_v2/compiler/train_core_v3_onto_moe.py", 400),
        (REPO_ROOT / "src/dynareason_v2/compiler/seq_hyper_fit.py", 400),
        (REPO_ROOT / "scripts/verify_core_v3_orlm_parity.py", 240),
    ]
    for path, limit in targets:
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) <= limit, f"{path} has {len(lines)} lines > {limit}"
        tree = ast.parse(src, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert classes == [], f"{path} violates 0-class rule: {classes}"


def test_average_safetensors_dicts_zero_nccl_exactness() -> None:
    d0 = {"a": torch.tensor([1.0, 2.0], dtype=torch.bfloat16), "b": torch.tensor([[3.0, 6.0]])}
    d1 = {"a": torch.tensor([4.0, 5.0], dtype=torch.bfloat16), "b": torch.tensor([[6.0, 9.0]])}
    d2 = {"a": torch.tensor([7.0, 8.0], dtype=torch.bfloat16), "b": torch.tensor([[9.0, 12.0]])}
    merged = _average_safetensors_dicts([d0, d1, d2])
    assert merged["a"].dtype == torch.bfloat16
    assert torch.allclose(merged["a"].float(), torch.tensor([4.0, 5.0]), atol=1e-2)
    assert torch.allclose(merged["b"], torch.tensor([[6.0, 9.0]]), atol=1e-6)


def test_vocab_self_decode_detects_collapsed_tokens() -> None:
    g = torch.Generator().manual_seed(42)
    ew = torch.nn.functional.normalize(torch.randn((64, 32), generator=g), dim=-1)
    # Collapse last 4 tokens onto token 0 with slightly smaller norm
    ew[60:] = ew[0:1] * 0.95
    nw = torch.zeros(32)
    ok = _check_vocab_self_decode(ew, nw)
    assert int(ok[:60].sum().item()) == 60
    assert int(ok[60:].sum().item()) == 0


def test_sealed_core_v3_stage3_parity_report_all_gates_pass() -> None:
    rep_p = REPO_ROOT / "reports/core_v3_onto_moe_parity.json"
    assert rep_p.exists(), "reports/core_v3_onto_moe_parity.json must exist"
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["all_gates_passed"] is True
    assert all(rep["checks"].values())
    m = rep["metrics"]
    assert m["orlm_cuda_onto_parity_max_abs"] < 1e-3
    assert m["unseen_cf_flip_rate"] >= 0.95
    assert m["card_free_multitoken_exact_acc"] >= 0.90
    assert m["general_cn_en_bash_drift_rate"] <= 0.005
    assert m["fm1_router_max_cos"] < 0.75
    assert m["orlm_resident_32k_kv_gb"] <= 2.5
    assert max(m["bench_decode_short_tok_s"], m["live_serve_decode_tok_s"]) >= 500.0
    assert rep["live_xianmeng_orlm_reload"]["optimizer_steps"] == 0
    assert rep["live_xianmeng_orlm_reload"]["xianmeng_untouched"] is True
    assert rep["live_xianmeng_orlm_reload"]["cow_reuse_ratio"] >= 0.90
