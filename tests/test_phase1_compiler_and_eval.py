"""Pure-functional unit & artifact-contract tests for Phase-1 H_phi compiler and CF eval (0 class)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.compiler.phase1_artifacts import (  # noqa: E402
    init_svd_aligned_h_phi,
    init_trainable_hooks,
    load_phase1_artifacts,
    save_phase1_artifacts,
)
from dynareason_v2.compiler.qwen35_frozen_tail import format_qwen35_direct_prompt  # noqa: E402


def test_svd_aligned_gelu_signed_pair_identity() -> None:
    g = torch.Generator(device="cpu").manual_seed(123)
    embed_w = F.normalize(torch.randn((256, 32), generator=g), dim=-1)
    h_phi = init_svd_aligned_h_phi(
        embed_w, d_model=32, router_dim=16, rank_rule=4, fact_dim=8, num_hook_layers=2, hidden_dim=32, seed=7, device="cpu"
    )
    x = F.normalize(embed_w[5], dim=0)
    val_in = torch.cat([x, torch.zeros(8)], dim=0)
    out = F.linear(F.gelu(F.linear(val_in, h_phi["fact_val_w1"], h_phi["fact_val_b1"])), h_phi["fact_val_w2"])
    # Rank-16 exact GELU signed-pair identity must strongly align with x
    cos = F.cosine_similarity(out.unsqueeze(0), x.unsqueeze(0)).item()
    assert cos > 0.65, f"Expected strong SVD signed-pair cosine alignment, got {cos}"


def test_phase1_artifact_roundtrip_and_orlm_hook_schema(tmp_path: Path) -> None:
    d_model, router_dim, rank_rule, fact_dim, hidden_dim = 32, 16, 4, 8, 32
    hook_layers = (28, 29, 30, 31)
    core_sha = "a" * 64
    embed_w = torch.randn((128, d_model), generator=torch.Generator().manual_seed(9))
    h_phi = init_svd_aligned_h_phi(
        embed_w, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule,
        fact_dim=fact_dim, num_hook_layers=len(hook_layers), hidden_dim=hidden_dim, seed=11, device="cpu",
    )
    hooks = init_trainable_hooks(hook_layers, d_model=d_model, router_dim=router_dim, fact_dim=fact_dim, seed=11, device="cpu")
    manifest = save_phase1_artifacts(
        tmp_path, h_phi, hooks, hook_layers=hook_layers, core_sha256=core_sha,
        model_path="/mock/model", d_model=d_model, enc_dim=d_model, router_dim=router_dim,
        rank_rule=rank_rule, fact_dim=fact_dim, hidden_dim=hidden_dim, abstain_threshold=0.35,
        backbone_param_estimate=4_000_000_000, train_summary={"steps": 1},
    )
    assert manifest["compatible_core_sha256"] == core_sha
    assert manifest["trainable_param_ratio"] < 0.08

    # Verify exact ORLM dynareason_loader.zig tensor keys
    st = load_file(str(tmp_path / manifest["hooks_file"]))
    for lid in hook_layers:
        for suffix in (
            "router.q_proj", "router.null_key", "router.log_tau", "router.null_bias",
            "fact_query.q_subj", "fact_query.q_rel", "fact_query.log_tau", "fact_query.bias", "gamma",
        ):
            assert f"hook.{lid}.{suffix}" in st

    h_phi_l, hooks_l, mf_l = load_phase1_artifacts(tmp_path, device="cpu")
    assert mf_l["h_phi_sha256"] == manifest["h_phi_sha256"]
    assert len(hooks_l) == len(hook_layers)
    assert torch.allclose(h_phi_l["fact_val_w2"], h_phi["fact_val_w2"].detach())
    assert "<think>\n\n</think>" in format_qwen35_direct_prompt("hello")


def test_phase1_modules_pure_functional_and_line_budgets() -> None:
    specs = [
        (SRC_DIR / "dynareason_v2" / "compiler" / "train_phase1_compiler.py", 380),
        (SRC_DIR / "dynareason_v2" / "eval" / "eval_phase1_cf.py", 300),
        (SRC_DIR / "dynareason_v2" / "compiler" / "qwen35_frozen_tail.py", 400),
        (SRC_DIR / "dynareason_v2" / "compiler" / "phase1_artifacts.py", 400),
        (SRC_DIR / "dynareason_v2" / "compiler" / "shard_encoder.py", 400),
        (Path(__file__), 400),
    ]
    for path, limit in specs:
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= limit, f"{path} has {len(lines)} lines > {limit}"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class in {path}: {classes}"


def test_phase1_verified_report_contract_when_present() -> None:
    rep_p = REPO_ROOT / "reports" / "phase1_cf_eval.json"
    if not rep_p.exists():
        return
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    if not rep.get("all_gates_passed"):
        return
    assert rep["unseen_cf_flip_rate"] >= 0.92
    assert rep["unmounted_baseline_cf_flips"] == 0
    assert rep["abstain_general_drift"]["drift_rate"] <= 0.005
    for suite in ("bilingual_logic_v1", "terminal_agentic_v1", "multimodal_vision_v1"):
        assert rep["base_suite_preservation"][suite]["drift_rate"] <= 0.005
    assert rep["trainable_param_ratio"] < 0.08
    assert rep["orlm_cuda_parity"]["passed"] is True
