"""CPU unit tests for incremental delta patching & 34-patch counterfactual flip suite (TODO #19).

Zero classes; strictly <= 400 lines.
"""

import numpy as np

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.xianmeng.eval_cf_patches import render_cf_patch_report, run_cf_patch_benchmark
from dynareason.xianmeng.kb_bridge import load_frozen_dynareason_core
from dynareason.xianmeng.kb_compiler import compile_xianmeng_kb_v2
from dynareason.xianmeng.kb_patch_delta import apply_delta_patch_to_compiled_kb, balance_patch_to_delta


def run_all_tests():
    ckpt = "dynareason/meta_combat/dynareason_v2_metarl.pt"
    v30 = "dynareason/data/compiled/xianmeng_kb_v30.json"
    frozen, cfg, sha0, _ = load_frozen_dynareason_core(ckpt, device="cpu")
    ckb = compile_xianmeng_kb_v2(v30, frozen, cfg, device="cpu")

    # Verify non-mutating incremental patch & <10ms CPU speed
    orig_cnum = ckb["c_num"].copy()
    delta = balance_patch_to_delta({
        "id": "unit_test_patch",
        "hero_skills": [{"skill_id": "tianjian_triple_slash", "power_mult": 0.60}],
        "artifacts": [{"artifact_id": "art_suohun_bell", "rage_cost": 30}],
    })
    pckb = apply_delta_patch_to_compiled_kb(ckb, delta, frozen, cfg, device="cpu")
    assert np.array_equal(ckb["c_num"], orig_cnum), "base_ckb mutated!"
    assert pckb["compile_ms"] < 10.0, f"slow CPU delta compile: {pckb[compile_ms]}"
    assert core_parameter_sha256(frozen) == sha0

    # Full 34-patch counterfactual benchmark on CPU (fast 4-step mode)
    res = run_cf_patch_benchmark(ckpt, v30, device="cpu", num_steps=8)
    assert res["core_audit"]["optimizer_steps"] == 0
    assert res["core_audit"]["frozen_sha_unchanged"] is True
    assert res["summary"]["decisive_count"] == 24
    assert res["summary"]["disjoint_count"] == 10
    assert res["summary"]["patched_optimal_retention_pct"] >= 88.0, res["summary"]
    assert res["summary"]["cf_flip_compliance_pct"] >= 92.0, res["summary"]
    assert res["summary"]["disjoint_drift_pct"] == 0.0, res["summary"]
    assert res["summary"]["patch_compile_max_ms"] < 10.0, res["summary"]
    md = render_cf_patch_report(res)
    assert "PASS" in md and "optimizer_steps == 0" in md
    print("ALL_CF_PATCH_TESTS_PASSED", {
        "cpu_mean_ms": res["summary"]["patch_compile_mean_ms"],
        "retention_pct": res["summary"]["patched_optimal_retention_pct"],
        "flip_pct": res["summary"]["cf_flip_compliance_pct"],
        "drift_pct": res["summary"]["disjoint_drift_pct"],
        "sha16": sha0[:16],
    })


if __name__ == "__main__":
    run_all_tests()
