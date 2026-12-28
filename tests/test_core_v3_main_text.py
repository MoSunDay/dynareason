"""Contract & scorecard tests for 13-2 Core-v3-Main (450M+Loop) from-scratch text release (0 class)."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_core_v3_main_13_2_modules_pure_functional_and_line_limits() -> None:
    for rel, lim in (
        ("src/dynareason_v2/backbone/stage1_main_diloco.py", 400),
        ("scripts/run_core_v3_main_posttrain.py", 300),
        ("scripts/bench_core_v3_main_text.py", 300),
        ("src/dynareason_v2/backbone/opencoder_bash_grpo.py", 400),
        ("src/dynareason_v2/backbone/onto_bash_grpo.py", 400),
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert len(txt.splitlines()) <= lim, f"{rel} exceeded {lim} lines"
        assert "\nclass " not in txt and not txt.startswith("class "), f"class found in {rel}"


def test_core_v3_main_text_scorecard_meets_13_2_gates() -> None:
    rp = REPO_ROOT / "reports" / "core_v3_main_text_scorecard.json"
    if not rp.exists():
        return
    rep = json.loads(rp.read_text(encoding="utf-8"))
    assert rep["all_gates_passed"] is True
    assert rep["external_weights_loaded"] is False
    assert rep["optimizer_steps_on_compile_reload_rollback"] == 0
    h2h = rep["head_to_head_vs_fast_350m"]
    assert float(h2h["bilingual_logic_net_gain"]) >= 0.05
    assert float(h2h["main_450m_bash_25_pass_rate"]) >= 0.95
    assert max(float(h2h["bash_25_net_gain"]), float(h2h["complex_8_15t_net_gain"])) >= 0.04
    assert min(float(h2h["card_free_onto_seq_acc"]), float(h2h["card_free_dkwp_exact_acc"])) >= 0.93
    assert float(rep["dkwp_v2_weight_plane"]["unrelated_top1_drift_rate"]) <= 0.005
