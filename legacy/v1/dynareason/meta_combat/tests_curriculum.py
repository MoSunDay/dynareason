"""Fast CI smoke tests for 3v3 -> 5v5 -> 10v10 Curriculum Meta-Training (TODO #15).

Pure functional test suite (zero classes; strictly <= 400 lines).
"""

import torch

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.meta_combat.eval_meta import (
    full_audit_meta_v1, play_10v10_match_vs_heuristic, render_meta_v1_markdown,
)
from dynareason.meta_combat.train_meta import run_curriculum_meta_training


def test_curriculum_pipeline_and_10v10_arena_smoke():
    frozen, cfg, audit, sec, psec = run_curriculum_meta_training(
        seed=5, device="cpu", preset="micro",
        steps_a=2, steps_b=2, steps_c=2, pool_size=6, test_size=4,
        bsz=4, workers=1, n_arena_games=2,
    )
    assert audit["gates"]["params_le_8M"] and audit["gates"]["frozen_sha_unchanged"]
    assert audit["optimizer_steps_eval"] == 0
    assert set(audit["scaling"].keys()) == {"T=2", "T=4", "T=6", "T=8"}
    assert set(audit["arena_vs_heuristic"].keys()) == {"T=2", "T=4", "T=8"}
    md = render_meta_v1_markdown({
        "source_tree_sha256": "deadbeef",
        "hardware": {"hostname": "ci", "torch": torch.__version__},
        "device": "cpu", "train_seconds": sec, "audit": audit,
    })
    assert "DynaReason-v1-Meta" in md and "T=8" in md
    print("[PASS] test_curriculum_pipeline_and_10v10_arena_smoke (params=%.3fM, SHA locked)" % (
        audit["total_params"] / 1e6,
    ))


def run_all():
    test_curriculum_pipeline_and_10v10_arena_smoke()
    print("ALL CURRICULUM SMOKE TESTS PASSED (1/1)")


if __name__ == "__main__":
    run_all()
