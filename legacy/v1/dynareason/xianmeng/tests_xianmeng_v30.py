"""CPU unit tests for v2.2 -> v3.0 zero-training hot-expansion stress test (TODO #18).

Zero classes; strictly <= 400 lines.
"""

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.xianmeng.eval_v30 import (
    CORE_COUNTER_DIMS, render_v30_hot_expansion_report, run_v30_hot_expansion_benchmark,
)
from dynareason.xianmeng.kb_bridge import load_frozen_dynareason_core
from dynareason.xianmeng.kb_compiler import compile_xianmeng_toml_v30


def run_all_tests():
    ckpt = "dynareason/meta_combat/dynareason_v2_metarl.pt"
    v22 = "dynareason/data/compiled/xianmeng_kb_v22.json"
    v30 = "dynareason/data/compiled/xianmeng_kb_v30.json"
    toml_dir = "dynareason/data/xianmeng_toml"

    frozen, cfg, sha0, _ = load_frozen_dynareason_core(ckpt, device="cpu")
    ckb30 = compile_xianmeng_toml_v30(toml_dir, frozen, cfg, device="cpu", release="v3.0")
    assert ckb30["active_records"] == 1686, ckb30["active_records"]
    assert ckb30["num_cards"] == 202, ckb30["num_cards"]
    assert ckb30["num_edges"] >= 25, ckb30["num_edges"]
    assert abs(float(ckb30["glob_base"][3]) - 0.10) < 1e-6, ckb30["glob_base"][3]
    for sk in ("p_judgment_high", "p_exorcism_high", "p_perception_high", "p_ambush_high"):
        assert sk in ckb30["pet_skill_tags"], f"missing {sk}"
    assert "sp_elixir_echo" in ckb30["med_bypass_skills"]
    assert core_parameter_sha256(frozen) == sha0

    # End-to-end CPU benchmark check (4-step fast mode for CI speed)
    res = run_v30_hot_expansion_benchmark(
        ckpt, v22, v30, toml_dir, device="cpu", num_steps=4,
    )
    assert res["core_audit"]["optimizer_steps"] == 0
    assert res["core_audit"]["frozen_sha_unchanged"] is True
    assert res["hot_v30_eval"]["total"] == 48
    assert res["hot_v30_eval"]["accuracy_pct"] >= 85.0, res["hot_v30_eval"]["accuracy_pct"]
    assert res["hotswap_gain_pct"] >= 60.0, res["hotswap_gain_pct"]
    for d in CORE_COUNTER_DIMS:
        acc = res["hot_v30_eval"]["per_dimension"][d]["accuracy_pct"]
        assert acc >= 80.0, f"{d} below 80%: {acc}"
    md = render_v30_hot_expansion_report(res)
    assert "PASS" in md and "optimizer_steps == 0" in md
    print("ALL_XIANMENG_V30_TESTS_PASSED", {
        "cpu_toml_ms": res["compile_benchmark"]["v30_total_toml_compile_ms"],
        "stale_v22_pct": res["stale_v22_eval"]["accuracy_pct"],
        "hot_v30_pct": res["hot_v30_eval"]["accuracy_pct"],
        "sha16": sha0[:16],
    })


if __name__ == "__main__":
    run_all_tests()
