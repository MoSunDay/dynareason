"""Fast CI unit & smoke tests for TODO #08 4-variant compiler ablation suite.

Pure functional test suite (zero classes; strictly <= 400 lines).
"""

import torch

from dynareason.compiler.ablation_models import (
    VARIANTS, forward_ablation, init_ablation_params, param_count,
)
from dynareason.compiler.ablation_runner import (
    aggregate_variant_runs, build_split_datasets, profile_xianmeng_engineering,
    render_ablation_markdown, train_and_eval_one,
)
from dynareason.compiler.ablation_worlds import (
    N_FACTS, TASK_NAMES, make_batch, make_paired_cf_and_disjoint,
)
from dynareason.eval_metrics import core_parameter_sha256, hardware_environment


def test_worlds_and_cf_pairs():
    batch = make_batch([11, 12, 13, 14], [0, 1, 2, 3], device="cpu")
    assert batch["facts"].shape == (4, N_FACTS, 53)
    assert batch["cards"].shape == (4, 4, 8)
    for tid in range(4):
        base, cf, dis = make_paired_cf_and_disjoint(500 + tid, tid)
        assert base["label"] != cf["label"], "CF edit must flip gold for task %d" % tid
        assert base["label"] == dis["label"], "disjoint edit must keep gold for task %d" % tid
    print("[PASS] test_worlds_and_cf_pairs")


def test_four_variants_param_budget_and_frozen_eval():
    counts = {}
    batch = make_batch([21, 22, 23, 24], [0, 1, 2, 3], device="cpu")
    for var in VARIANTS:
        p = init_ablation_params(var, seed=7, device="cpu")
        n_p = param_count(p)
        assert 100000 < n_p < 4_000_000, "param budget violated: %s=%d" % (var, n_p)
        counts[var] = n_p
        sha0 = core_parameter_sha256(p)
        with torch.no_grad():
            logits = forward_ablation(var, batch, p)
        assert logits.shape == (4, 4)
        assert torch.isfinite(logits).all()
        assert core_parameter_sha256(p) == sha0
    assert max(counts.values()) - min(counts.values()) < 15000, "param budgets unbalanced: %s" % counts
    print("[PASS] test_four_variants_param_budget_and_frozen_eval counts=%s" % counts)


def test_runner_and_markdown_smoke():
    ds = build_split_datasets(n_train_worlds=8, n_test_worlds=4, n_cf_worlds=2, device="cpu")
    runs = []
    for var in VARIANTS:
        r = train_and_eval_one(var, 101, ds, steps=3, batch_size=8, device="cpu")
        assert r["frozen_unchanged"] and r["optimizer_steps_eval"] == 0
        assert set(r["per_task"].keys()) == set(TASK_NAMES)
        runs.append(r)
    eng = profile_xianmeng_engineering(device="cpu")
    summary = aggregate_variant_runs(runs, eng)
    md = render_ablation_markdown({
        "source_tree_sha256": "deadbeef",
        "hardware": hardware_environment(),
        "device": "cpu", "seeds": [101], "steps": 3,
        "summary": summary, "runs": runs,
    })
    assert "V3-Hybrid" in md and "Locked Architecture Decision" in md
    print("[PASS] test_runner_and_markdown_smoke")


def run_all():
    test_worlds_and_cf_pairs()
    test_four_variants_param_budget_and_frozen_eval()
    test_runner_and_markdown_smoke()
    print("ALL ABLATION SMOKE TESTS PASSED (3/3)")


if __name__ == "__main__":
    run_all()
