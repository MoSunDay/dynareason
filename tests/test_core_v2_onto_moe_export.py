"""Verification tests for 06-4 frozen <1B Core-v2 ORLM export, Ontology-MoE artifacts, parity report, and pure-functional budgets (0 class)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from dynareason_v2.backbone.export_orlm_core import verify_orlm_core_immutability
from dynareason_v2.compiler.phase1_artifacts import load_phase1_artifacts

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = REPO_ROOT / "artifacts" / "core_v2" / "orlm_export"
ONTO_DIR = REPO_ROOT / "artifacts" / "core_v2" / "onto_moe"
PARITY_REPORT = REPO_ROOT / "reports" / "core_v2_onto_moe_parity.json"


def test_exported_core_v2_manifest_and_immutability() -> None:
    man_p = EXPORT_DIR / "core_manifest.json"
    assert man_p.exists(), f"Missing exported core manifest: {man_p}"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert man["param_counts"]["total_params"] < 1_000_000_000
    assert man["d_model"] == 1024
    assert man["hook_layers"] == [20, 21, 22, 23]
    assert man["optimizer_steps_on_reload"] == 0
    assert man["pytorch_vs_orlm_trunk_parity"]["cos_logits"] > 0.999
    assert man["pytorch_vs_orlm_trunk_parity"]["top1_exact_match"] is True
    assert (EXPORT_DIR / "ref_logits.f32").exists()

    immut = verify_orlm_core_immutability(EXPORT_DIR)
    assert immut["core_immutable"] is True


def test_core_v2_onto_moe_artifacts_and_param_ratio() -> None:
    assert (ONTO_DIR / "h_phi_core_v2.safetensors").exists()
    assert (ONTO_DIR / "hooks_core_v2.safetensors").exists()
    h_phi, hooks, manifest = load_phase1_artifacts(ONTO_DIR, device="cpu")
    assert len(h_phi) > 0 and len(hooks) == 4
    assert manifest["h_phi_file"] == "h_phi_core_v2.safetensors"
    assert manifest["hooks_file"] == "hooks_core_v2.safetensors"
    assert float(manifest["trainable_param_ratio"]) < 0.08
    core_man = json.loads((EXPORT_DIR / "core_manifest.json").read_text(encoding="utf-8"))
    assert manifest["compatible_core_sha256"] == core_man["core_sha256"]


def test_core_v2_onto_moe_parity_report_all_gates_passed() -> None:
    assert PARITY_REPORT.exists(), f"Missing 06-4 parity report: {PARITY_REPORT}"
    rep = json.loads(PARITY_REPORT.read_text(encoding="utf-8"))
    assert rep["all_gates_passed"] is True, rep["checks"]
    assert all(rep["checks"].values()), rep["checks"]
    assert rep["core_total_params"] < 1_000_000_000
    assert rep["cf_and_drift_eval"]["orlm_cuda_parity"]["max_abs"] < 1e-3
    assert rep["cf_and_drift_eval"]["unseen_cf_flip_rate"] >= 0.94
    assert max([rep["cf_and_drift_eval"]["abstain_general_drift"]["drift_rate"]] + [v["drift_rate"] for v in rep["cf_and_drift_eval"]["base_suite_preservation"].values()]) <= 0.005
    live = rep["live_xianmeng_orlm_reload"]
    assert live["optimizer_steps"] == 0
    assert live["vram_resident_total_mib"] <= 4096
    assert live["cow_reuse_ratio"] >= 0.90
    assert live["xianmeng_untouched"] is True


def test_06_4_pure_functional_zero_class_and_line_budgets() -> None:
    limits = {
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "export_orlm_core.py": 320,
        REPO_ROOT / "src" / "dynareason_v2" / "compiler" / "train_core_v2_onto_moe.py": 360,
        REPO_ROOT / "scripts" / "verify_core_v2_orlm_parity.py": 260,
        REPO_ROOT / "tests" / "test_core_v2_onto_moe_export.py": 160,
    }
    for path, max_lines in limits.items():
        assert path.exists(), f"Missing deliverable: {path}"
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= max_lines, f"{path.name}: {len(text.splitlines())} > {max_lines}"
        tree = ast.parse(text)
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert classes == [], f"Pure-functional rule violated in {path.name}: {classes}"
