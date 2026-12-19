"""Self-tests and fault-injection verification suite for KB-Eval Harness."""

import json
import os
import tempfile

import torch

from dynareason.eval_harness import run_kb_eval_harness
from dynareason.eval_report import render_eval_markdown, write_eval_artifacts
from dynareason.extractors import compile_balance_patch_to_overlay, compile_xianmeng_kb
from dynareason.kb_replay import get_record

TOML_DIR = os.path.join(os.path.dirname(__file__), "data", "xianmeng_toml")
PATCH_DIR = os.path.join(os.path.dirname(__file__), "data", "xianmeng_patches")


def _make_frozen_core():
    g = torch.Generator(device="cpu").manual_seed(42)
    return {
        "layer0.weight": torch.randn((32, 32), generator=g, dtype=torch.float32),
        "layer1.weight": torch.randn((16, 32), generator=g, dtype=torch.float32),
    }


def _eval_query_from_kb(kb_state, query):
    """Pure functional KB-driven reference evaluator for Xianmeng threshold queries."""
    rec = get_record(kb_state, query["record_id"])
    assert rec is not None, "missing record %s" % query["record_id"]
    if query["mode"] == "attr_ge":
        val = float(rec["payload"]["value"])
    elif query["mode"] == "pot8_ge":
        tbl = rec["payload"]["table"]
        val = float(tbl["values"][tbl["breakpoints"].index(8)])
    else:
        raise ValueError("unknown query mode")
    margin = val - float(query["threshold"])
    pred = "take" if margin >= 0.0 else "skip"
    logits = [margin, -margin]
    return {"prediction": pred, "logits": logits, "optimizer_steps": 0}


def _make_adapter(core_params, tamper_1bit=False, nonzero_opt=False,
                  poison_stale_cache=False, drift_disjoint=False,
                  collapse_group=None):
    def compile_cold(params, kb_state):
        dyn = {"kb_proj": torch.zeros((8, 16), dtype=torch.float32)}
        return {"kb": kb_state, "cache": {}, "dynamic_weights": dyn, "optimizer_steps": 0}

    def apply_patch(runtime, new_kb_state, diff):
        if tamper_1bit:
            # Flip literally 1 single least-significant bit in layer0.weight
            view = core_params["layer0.weight"].view(torch.uint8)
            view.reshape(-1)[0] ^= 1
        cache = dict(runtime["cache"])
        if not poison_stale_cache:
            changed = set(diff["changed_ids"])
            for k in list(cache):
                if k in changed:
                    del cache[k]
        return {
            "kb": new_kb_state, "cache": cache,
            "dynamic_weights": runtime["dynamic_weights"],
            "optimizer_steps": 1 if nonzero_opt else 0,
            "patched": True,
        }

    def predict(runtime, query):
        rid = query["record_id"]
        if poison_stale_cache and rid in runtime["cache"]:
            return dict(runtime["cache"][rid], cache_hit=True)
        out = _eval_query_from_kb(runtime["kb"], query)
        if collapse_group and query.get("rule_group") == collapse_group:
            out["prediction"] = "wrong_choice"
            out["logits"] = [-5.0, 5.0]
        if drift_disjoint and runtime.get("patched") and query.get("is_disjoint"):
            out["prediction"] = "skip" if out["prediction"] == "take" else "take"
            out["logits"] = [-out["logits"][0], -out["logits"][1]]
        runtime["cache"][rid] = dict(out)
        return dict(out, cache_hit=False)

    def predict_fresh(params, kb_state, query):
        return _eval_query_from_kb(kb_state, query)

    return {
        "core_params": core_params,
        "compile_cold": compile_cold,
        "apply_patch": apply_patch,
        "rollback_runtime": apply_patch,
        "predict": predict,
        "predict_fresh": predict_fresh,
    }


def _build_xianmeng_suite():
    kb = compile_xianmeng_kb(TOML_DIR, release="v3.0")["state"]
    ov_liufeng = compile_balance_patch_to_overlay(kb, os.path.join(PATCH_DIR, "liufeng_speed_nerf.toml"))
    ov_pot8 = compile_balance_patch_to_overlay(kb, os.path.join(PATCH_DIR, "pot8_nerf_to_15pct.toml"))
    base_queries = [
        {"id": "b1", "record_id": "gem.liufeng.value_per_level", "mode": "attr_ge", "threshold": 14.0,
         "gold": "take", "rule_group": "gems", "hop_count": 1, "relation_group": "stat_cmp", "archetype": "speed"},
        {"id": "b2", "record_id": "gem.changsheng.value_per_level", "mode": "attr_ge", "threshold": 80.0,
         "gold": "take", "rule_group": "gems", "hop_count": 1, "relation_group": "stat_cmp", "archetype": "tank"},
        {"id": "b3", "record_id": "rule.gems.potential_bonus", "mode": "pot8_ge", "threshold": 18.0,
         "gold": "take", "rule_group": "potential", "hop_count": 2, "relation_group": "piecewise", "archetype": "burst"},
        {"id": "b4", "record_id": "equip.weapon.primary.jia.max", "mode": "attr_ge", "threshold": 400.0,
         "gold": "take", "rule_group": "equipment", "hop_count": 2, "relation_group": "grade_range", "archetype": "burst"},
    ]
    cf_trials = [
        {
            "trial_id": "liufeng_nerf",
            "patch": ov_liufeng,
            "cf_queries": [
                # liufeng drops 15 -> 12 across threshold 14: take -> skip
                {"id": "cf1", "record_id": "gem.liufeng.value_per_level", "mode": "attr_ge", "threshold": 14.0,
                 "old_gold": "take", "new_gold": "skip", "rule_group": "gems", "hop_count": 1,
                 "relation_group": "stat_cmp", "archetype": "speed"},
            ],
            "disjoint_queries": [
                {"id": "d1", "record_id": "equip.weapon.primary.jia.max", "mode": "attr_ge", "threshold": 400.0,
                 "gold": "take", "is_disjoint": True},
            ],
        },
        {
            "trial_id": "pot8_nerf",
            "patch": ov_pot8,
            "cf_queries": [
                # potential Lv8 drops 22 -> 15 across threshold 18: take -> skip
                {"id": "cf2", "record_id": "rule.gems.potential_bonus", "mode": "pot8_ge", "threshold": 18.0,
                 "old_gold": "take", "new_gold": "skip", "rule_group": "potential", "hop_count": 2,
                 "relation_group": "piecewise", "archetype": "burst"},
            ],
            "disjoint_queries": [
                {"id": "d2", "record_id": "gem.changsheng.value_per_level", "mode": "attr_ge", "threshold": 80.0,
                 "gold": "take", "is_disjoint": True},
            ],
        },
    ]
    return kb, base_queries, cf_trials


def test_healthy_xianmeng_harness_and_report_artifacts():
    kb, base_q, trials = _build_xianmeng_suite()
    adapter = _make_adapter(_make_frozen_core())
    report = run_kb_eval_harness(adapter, kb, base_q, trials, label="xianmeng-healthy", raise_on_failure=True)
    assert report["accepted"] and report["failed_gates"] == ()
    assert report["gates"]["frozen_core_invariance"]["passed"]
    assert report["gates"]["counterfactual_flip"]["cf_flip_compliance"] == 1.0
    assert report["gates"]["counterfactual_flip"]["stale_cache_count"] == 0
    assert report["gates"]["support_disjoint_invariance"]["prediction_flip_rate"] == 0.0
    assert report["gates"]["support_disjoint_invariance"]["kl_divergence_max"] == 0.0
    assert report["gates"]["worst_tail_gate"]["by_rule_group"]["worst_accuracy"] == 1.0
    md = render_eval_markdown(report)
    assert "ACCEPTED" in md and "Five Redline Gates Summary" in md
    with tempfile.TemporaryDirectory() as tmp:
        paths = write_eval_artifacts(report, tmp)
        loaded = json.load(open(paths["json_path"], encoding="utf-8"))
        assert loaded["accepted"] and loaded["source_tree_sha256"] == report["source_tree_sha256"]
        assert os.path.getsize(paths["md_path"]) > 400


def test_fault_injection_1bit_core_tamper_rejected():
    kb, base_q, trials = _build_xianmeng_suite()
    adapter = _make_adapter(_make_frozen_core(), tamper_1bit=True)
    report = run_kb_eval_harness(adapter, kb, base_q, trials, label="fi-1bit-tamper")
    assert not report["accepted"]
    assert "frozen_core_invariance" in report["failed_gates"]
    viols = report["gates"]["frozen_core_invariance"]["violations"]
    assert any("layer0.weight" in v.get("mutated_params", ()) for v in viols)
    # Fail-closed raise_on_failure=True raises immediately
    raised = False
    try:
        run_kb_eval_harness(_make_adapter(_make_frozen_core(), tamper_1bit=True),
                            kb, base_q, trials, raise_on_failure=True)
    except RuntimeError:
        raised = True
    assert raised


def test_fault_injection_nonzero_optimizer_steps_rejected():
    kb, base_q, trials = _build_xianmeng_suite()
    report = run_kb_eval_harness(_make_adapter(_make_frozen_core(), nonzero_opt=True), kb, base_q, trials)
    assert not report["accepted"] and "frozen_core_invariance" in report["failed_gates"]


def test_fault_injection_stale_cache_rejected():
    kb, base_q, trials = _build_xianmeng_suite()
    report = run_kb_eval_harness(_make_adapter(_make_frozen_core(), poison_stale_cache=True), kb, base_q, trials)
    assert not report["accepted"]
    assert "counterfactual_flip" in report["failed_gates"]
    assert report["gates"]["counterfactual_flip"]["stale_cache_count"] >= 2


def test_fault_injection_support_disjoint_drift_rejected():
    kb, base_q, trials = _build_xianmeng_suite()
    report = run_kb_eval_harness(_make_adapter(_make_frozen_core(), drift_disjoint=True), kb, base_q, trials)
    assert not report["accepted"]
    assert "support_disjoint_invariance" in report["failed_gates"]
    assert report["gates"]["support_disjoint_invariance"]["prediction_flip_rate"] == 1.0


def test_fault_injection_worst_tail_collapse_hidden_by_high_mean():
    kb, _, trials = _build_xianmeng_suite()
    # 19 perfect queries across 9 groups + 1 collapsed group (95% global mean, 0% worst group!)
    base_q = [
        {"id": "g%d_%d" % (g, j), "record_id": "gem.changsheng.value_per_level", "mode": "attr_ge",
         "threshold": 80.0, "gold": "take", "rule_group": "group_%d" % g,
         "hop_count": 1, "relation_group": "stat_cmp", "archetype": "tank"}
        for g in range(9) for j in range(2)
    ] + [
        {"id": "bad_0", "record_id": "gem.changsheng.value_per_level", "mode": "attr_ge",
         "threshold": 80.0, "gold": "take", "rule_group": "collapsed_rule",
         "hop_count": 1, "relation_group": "stat_cmp", "archetype": "tank"},
    ]
    adapter = _make_adapter(_make_frozen_core(), collapse_group="collapsed_rule")
    report = run_kb_eval_harness(adapter, kb, base_q, trials[:1])
    assert report["gates"]["worst_tail_gate"]["overall_accuracy"] >= 0.90
    assert not report["accepted"] and "worst_tail_gate" in report["failed_gates"]
    assert report["gates"]["worst_tail_gate"]["by_rule_group"]["worst_group"] == "collapsed_rule"
    assert report["gates"]["worst_tail_gate"]["by_rule_group"]["worst_accuracy"] == 0.0


def main():
    tests = (
        test_healthy_xianmeng_harness_and_report_artifacts,
        test_fault_injection_1bit_core_tamper_rejected,
        test_fault_injection_nonzero_optimizer_steps_rejected,
        test_fault_injection_stale_cache_rejected,
        test_fault_injection_support_disjoint_drift_rejected,
        test_fault_injection_worst_tail_collapse_hidden_by_high_mean,
    )
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("All %d KB-Eval Harness self-tests & fault-injection tests passed." % len(tests))


if __name__ == "__main__":
    main()
