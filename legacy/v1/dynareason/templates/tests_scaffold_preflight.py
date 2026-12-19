"""End-to-End & Fault-Injection Tests for New-Model Scaffold & Preflight Gate.

Pure functional test suite (zero classes; strictly <= 400 lines).
Covers:
  1. Path-A scaffold -> compile on REAL frozen DynaReason-v2-MetaRL core -> preflight ALL PASS
  2. Path-B scaffold structure, schema validation & code discipline gate PASS
  3. FM-1 collision audit on real Snake-Arena & Xianmeng v3.0 KBs + artificial near-collinear
     collision 100% intercepted + deterministic salted remapping resolves < 0.75
  4. Fault injection: 1-bit core tensor tamper -> 100% intercepted with exact tensor name
  5. Fault injection: disjoint drift > 0%, high-mean hiding 0% worst-tail collapse, and
     forbidden `class` definition -> 100% fail-closed intercepted
"""

import importlib.util
import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch

from dynareason.templates.label_collision import (
    audit_kb_file_collisions,
    audit_symbol_cosine_collisions,
    resolve_symbol_collisions_deterministic,
)
from dynareason.templates.scaffold import (
    scaffold_path_a_domain,
    scaffold_path_b_base,
)
from scripts.preflight_new_model import (
    check_code_discipline,
    render_preflight_markdown,
    run_preflight_gates,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FROZEN_CKPT = REPO_ROOT / "dynareason/meta_combat/dynareason_v2_metarl.pt"


def _load_module_from_path(mod_name, file_path):
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_path_a_scaffold_e2e_and_cli_preflight():
    """Scaffold fresh Path-A domain in temp dir, run real frozen core eval, pass CLI preflight."""
    with tempfile.TemporaryDirectory() as td:
        info = scaffold_path_a_domain(td, "cyber_grid")
        assert len(info["files"]) == 4

        sys.path.insert(0, td)
        try:
            eval_mod = _load_module_from_path("eval_cyber_grid", pathlib.Path(td) / "eval_cyber_grid.py")
            eval_out = pathlib.Path(td) / "cyber_grid_eval.json"
            rep = eval_mod.run_domain_eval(
                toml_path=pathlib.Path(td) / "cyber_grid_kb.toml",
                ckpt_path=FROZEN_CKPT,
                device="cpu",
                num_steps=8,
                out_path=eval_out,
            )
        finally:
            sys.path.remove(td)

        assert rep["optimizer_steps"] == 0
        assert rep["frozen_sha_unchanged"] is True
        assert rep["dkw_roundtrip_pass"] is True
        assert rep["overall"]["decisive_acc_pct"] == 100.0, rep["suites"]
        assert rep["overall"]["disjoint_drift_pct"] == 0.0
        assert rep["overall"]["disjoint_max_logit_diff"] == 0.0

        out_json = pathlib.Path(td) / "preflight.json"
        out_md = pathlib.Path(td) / "preflight.md"
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/preflight_new_model.py"),
                "--manifest", info["manifest_path"],
                "--eval-json", str(eval_out),
                "--out-json", str(out_json),
                "--out-md", str(out_md),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        pf = json.loads(out_json.read_text(encoding="utf-8"))
        assert pf["all_passed"] is True
        assert out_md.exists() and "PASS" in out_md.read_text(encoding="utf-8")
        print(
            "[PASS] test_path_a_scaffold_e2e_and_cli_preflight:",
            {
                "decisive_pct": rep["overall"]["decisive_acc_pct"],
                "drift_pct": rep["overall"]["disjoint_drift_pct"],
                "max_cos": pf["gates"]["fm1_label_collision"]["max_cosine"],
                "sha16": rep["core_sha256_before"][:16],
            },
        )


def test_path_b_scaffold_and_schema_validation():
    """Scaffold fresh Path-B family, validate Typed Rule-KB v2 starter and code discipline."""
    with tempfile.TemporaryDirectory() as td:
        info = scaffold_path_b_base(td, "tactical_card")
        assert len(info["files"]) == 4
        code_gate = check_code_discipline(
            [f for f in info["files"] if f.endswith(".py")], max_lines=400
        )
        assert code_gate["passed"] is True, code_gate

        schema_mod = _load_module_from_path("tactical_card_schema", pathlib.Path(td) / "tactical_card_schema.py")
        recs = schema_mod.build_minimal_kb_records()
        assert len(recs) == 4
        m3_mod = _load_module_from_path("tactical_card_m3", pathlib.Path(td) / "tactical_card_m3_template.py")
        desc = m3_mod.describe_m3_primitives()
        assert desc["require_paired_cf_flip"] is True
        assert desc["monotonic_test_time_steps"] == [2, 4, 8]
        print("[PASS] test_path_b_scaffold_and_schema_validation")


def test_fm1_real_kbs_and_collision_fault_injection():
    """Audit real Snake-Arena & Xianmeng v3.0 KBs and prove FM-1 collision trap & salted fix."""
    snake_audit = audit_kb_file_collisions(
        str(REPO_ROOT / "dynareason/cross_domain/snake_arena_kb.toml"), max_cos_threshold=0.75
    )
    assert snake_audit["passed"] is True, snake_audit

    xm_path = REPO_ROOT / "dynareason/data/compiled/xianmeng_kb_v30.json"
    xm_audit = audit_kb_file_collisions(str(xm_path), max_cos_threshold=0.75)
    assert xm_audit["num_symbols"] > 100

    # Fault injection: inject near-collinear label pair (cos ~ 0.9999)
    v_base = np.ones(24, dtype=np.float32)
    v_near = v_base.copy()
    v_near[0] += 0.01
    bad_syms = [("tag", "alpha_collision"), ("tag", "beta_collision"), ("tag", "gamma_safe")]
    custom = {("tag", "alpha_collision"): v_base, ("tag", "beta_collision"): v_near}
    bad_audit = audit_symbol_cosine_collisions(bad_syms, max_cos_threshold=0.75, custom_vectors=custom)
    assert bad_audit["passed"] is False
    assert bad_audit["max_cosine"] > 0.99

    # Confirm preflight gate rejects the near-collinear pair fail-closed
    pf_bad = run_preflight_gates(
        python_files=[],
        symbols=bad_syms,
        custom_symbol_vectors=custom,
        eval_report={
            "optimizer_steps": 0,
            "core_sha256_before": "a" * 64,
            "core_sha256_after": "a" * 64,
            "overall": {"decisive_acc_pct": 100.0, "disjoint_drift_pct": 0.0, "disjoint_max_logit_diff": 0.0},
            "suites": {"s1": {"acc_pct": 100.0}},
        },
    )
    assert pf_bad["all_passed"] is False
    assert "fm1_label_collision" in pf_bad["failed_gates"]

    # Deterministic salted remapping resolves the collision cleanly
    fixed = resolve_symbol_collisions_deterministic(bad_syms, max_cos_threshold=0.75, custom_vectors=custom)
    assert fixed["passed"] is True
    assert fixed["max_cosine"] < 0.75
    assert "tag:beta_collision" in fixed["salt_map"]
    print(
        "[PASS] test_fm1_real_kbs_and_collision_fault_injection:",
        {
            "snake_max_cos": snake_audit["max_cosine"],
            "xianmeng_v30_syms": xm_audit["num_symbols"],
            "xianmeng_v30_max_cos": xm_audit["max_cosine"],
            "fixed_salt": fixed["salt_map"],
        },
    )


def test_fault_injection_tamper_drift_tail_and_class():
    """Prove 100% fail-closed interception of 1-bit tamper, drift, worst-tail collapse, and class."""
    w0 = torch.tensor([1.0, -2.5, 3.25], dtype=torch.float32)
    w1 = w0.clone()
    bits = w1.view(torch.int32)
    bits[1] = bits[1] ^ 1  # flip exact 1 LSB bit

    healthy_eval = {
        "optimizer_steps": 0,
        "core_sha256_before": "f" * 64,
        "core_sha256_after": "f" * 64,
        "overall": {"decisive_acc_pct": 100.0, "disjoint_drift_pct": 0.0, "disjoint_max_logit_diff": 0.0},
        "suites": {"c1": {"acc_pct": 100.0}, "c2": {"acc_pct": 100.0}},
    }
    safe_syms = [("tag", "clean_a"), ("tag", "clean_b")]

    # 1. 1-bit weight tamper
    r_tamper = run_preflight_gates(
        python_files=[],
        symbols=safe_syms,
        eval_report=healthy_eval,
        before_params={"core.w0": w0},
        after_params={"core.w0": w1},
    )
    assert r_tamper["all_passed"] is False
    assert "frozen_core_invariant" in r_tamper["failed_gates"]
    assert r_tamper["gates"]["frozen_core_invariant"]["mutated_tensors"] == ["core.w0"]

    # 2. Support-disjoint drift > 0%
    drift_eval = dict(healthy_eval)
    drift_eval["overall"] = {"decisive_acc_pct": 100.0, "disjoint_drift_pct": 5.0, "disjoint_max_logit_diff": 0.02}
    r_drift = run_preflight_gates(python_files=[], symbols=safe_syms, eval_report=drift_eval)
    assert r_drift["all_passed"] is False
    assert "disjoint_zero_drift" in r_drift["failed_gates"]

    # 3. 95% global mean hiding 0% single-category worst-tail collapse
    tail_eval = dict(healthy_eval)
    tail_eval["overall"] = {"decisive_acc_pct": 95.0, "disjoint_drift_pct": 0.0, "disjoint_max_logit_diff": 0.0}
    tail_eval["suites"] = {"strong_a": {"acc_pct": 100.0}, "strong_b": {"acc_pct": 100.0}, "collapsed_c": {"acc_pct": 0.0}}
    r_tail = run_preflight_gates(python_files=[], symbols=safe_syms, eval_report=tail_eval)
    assert r_tail["all_passed"] is False
    assert "cf_and_worst_tail" in r_tail["failed_gates"]

    # 4. Forbidden `class` definition in Python file
    with tempfile.TemporaryDirectory() as td:
        bad_py = pathlib.Path(td) / "bad_oop.py"
        bad_py.write_text("class Forbidden:\n    pass\n", encoding="utf-8")
        r_oop = run_preflight_gates(python_files=[str(bad_py)], symbols=safe_syms, eval_report=healthy_eval)
        assert r_oop["all_passed"] is False
        assert "code_discipline" in r_oop["failed_gates"]
        md = render_preflight_markdown(r_oop)
        assert "**FAIL**" in md

    print("[PASS] test_fault_injection_tamper_drift_tail_and_class (4/4 faults intercepted)")


def main():
    test_path_a_scaffold_e2e_and_cli_preflight()
    test_path_b_scaffold_and_schema_validation()
    test_fm1_real_kbs_and_collision_fault_injection()
    test_fault_injection_tamper_drift_tail_and_class()
    print("ALL_SCAFFOLD_AND_PREFLIGHT_TESTS_PASSED")


if __name__ == "__main__":
    main()
