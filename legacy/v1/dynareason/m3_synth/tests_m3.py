"""Fast CI unit & smoke tests for M3 synthetic rule reasoning pretraining (TODO #11).

Pure functional test suite (zero classes; strictly <= 400 lines).
"""

import torch

from dynareason.core.backbone_presets import backbone_param_summary
from dynareason.eval_metrics import core_parameter_sha256
from dynareason.m3_synth import (
    N_FACTS, PRIMITIVE_NAMES, build_m3_datasets, build_m3_sample, collate_m3,
    forward_m3, freeze_m3_params, generate_m3_cf_triplet, init_m3_system,
    make_m3_world, train_m3,
)


def test_primitives_and_cf_triplets():
    for pid in range(4):
        for i in range(10):
            h = 2 + (i % 5) if pid == 0 else (4 + (i % 3) if pid == 3 else 1)
            b, c, d = generate_m3_cf_triplet(700 + pid * 100 + i, pid, hop_count=h)
            assert b["facts"].shape == (N_FACTS, 56)
            assert b["label"] != c["label"], "CF edit did not flip gold for prim %d" % pid
            assert b["label"] == d["label"], "Disjoint edit mutated gold for prim %d" % pid
    print("[PASS] test_primitives_and_cf_triplets (40/40 CF & disjoint invariants)")


def test_m3_model_param_band_and_variable_steps():
    params, cfg = init_m3_system(seed=7, device="cpu")
    summ = backbone_param_summary(params)
    assert 2.0 <= summ["millions"] <= 8.0, "M3 core out of 2M-8M band: %.3fM" % summ["millions"]
    frozen = freeze_m3_params(params)
    sha0 = core_parameter_sha256(frozen)
    s = [build_m3_sample(make_m3_world(10 + i), i, 5, 100 + i) for i in range(4)]
    batch = collate_m3(s)
    with torch.no_grad():
        for t in (2, 4, 8):
            out = forward_m3(batch, frozen, cfg, num_steps=t, return_trace=True)
            assert out["logits"].shape == (4, 4) and torch.isfinite(out["logits"]).all()
            assert len(out["kb_trace"]) == min(t, 6)
    assert core_parameter_sha256(frozen) == sha0
    print("[PASS] test_m3_model_param_band_and_variable_steps (%.3fM, SHA locked)" % summ["millions"])


def test_m3_balanced_loss_and_mini_train_smoke():
    ds = build_m3_datasets(n_train_per_prim=12, n_test_per_prim=6, n_cf_train=4, n_cf_test=4, device="cpu")
    frozen, cfg, audit, _ = train_m3(
        seed=5, steps=3, batch_size=8, cf_batch=4, device="cpu", datasets=ds, log_every=0,
    )
    assert audit["gates"]["frozen_sha_unchanged"] and audit["optimizer_steps_eval"] == 0
    assert set(audit["per_primitive"].keys()) == set(PRIMITIVE_NAMES)
    assert set(audit["test_time_scaling"].keys()) == {"T=2", "T=4", "T=8"}
    print("[PASS] test_m3_balanced_loss_and_mini_train_smoke")


def run_all():
    test_primitives_and_cf_triplets()
    test_m3_model_param_band_and_variable_steps()
    test_m3_balanced_loss_and_mini_train_smoke()
    print("ALL M3 SYNTH CI SMOKE TESTS PASSED (3/3)")


if __name__ == "__main__":
    run_all()
