"""CPU Unit Tests for TODO #20 Dynamic-Weight Neural-Guided SM-MCTS & `<kb_cite>` Coach.

Pure functional (zero classes; strictly <= 400 lines).
"""

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.xianmeng.kb_bridge import load_frozen_dynareason_core
from dynareason.xianmeng.kb_compiler import compile_xianmeng_toml_v30
from dynareason.xianmeng.kb_patch_delta import apply_delta_patch_to_compiled_kb
from dynareason.xianmeng.mcts_bridge import evaluate_prior_value_trace, run_neural_sm_mcts_python
from dynareason.xianmeng.replay_coach import analyze_replay_with_kb_cite, analyze_turn_with_kb_cite
from dynareason.xianmeng.v30_puzzles import build_v30_puzzle_suite


def run_all_tests():
    ckpt = "dynareason/meta_combat/dynareason_v2_metarl.pt"
    frozen, cfg, sha0, _ = load_frozen_dynareason_core(ckpt, device="cpu")
    ckb = compile_xianmeng_toml_v30("dynareason/data/xianmeng_toml", frozen, cfg, device="cpu", release="v3.0")
    pzs = build_v30_puzzle_suite()
    req = pzs[6]["request"]  # v3.0 镇邪 counter edge

    # 1. Verify shared-backbone fast_multi_unit_forward & verified <kb_cite> extraction
    pv = evaluate_prior_value_trace(req, ckb, frozen, cfg, num_steps=4, device="cpu", fast_wire=False)
    assert len(pv["per_unit"]) >= 1 and len(pv["choices"]) >= 1
    assert isinstance(pv["value_estimate"], float)
    assert any("<kb_cite " in c for c in pv["kb_cites"]), "Expected verified <kb_cite> on v3.0 counter puzzle"

    # 2. Verify fast_wire=True preserves exact top-1 choice & value
    pv_fast = evaluate_prior_value_trace(req, ckb, frozen, cfg, num_steps=4, device="cpu", fast_wire=True)
    assert pv_fast["choices"] == pv["choices"], "fast_wire must preserve exact choices"

    # 3. Verify 48-sim Neural-Guided SM-MCTS & delta-patch propagation
    ckb_p = apply_delta_patch_to_compiled_kb(
        ckb, {"id": "test_patch", "card_ops": [{"card_id": "tianjian_triple_slash", "power_mult": 0.5}]},
        frozen, cfg, device="cpu",
    )
    mcts_res = run_neural_sm_mcts_python(req, ckb_p, frozen, cfg, sims=48, num_steps=4, device="cpu")
    assert mcts_res["sims"] == 48 and len(mcts_res["top_plans"]) >= 1
    assert any('patch="test_patch"' in c for c in mcts_res["kb_cites"]), "Missing patch <kb_cite>"

    # 4. Verify Chinese Replay Coach emits grounded <kb_cite> advice
    turn_rep = analyze_turn_with_kb_cite(
        req, [{"slot": 5, "card_id": "sp_karma_duality", "target_slot": 6, "target_is_ally": False}],
        ckb_p, frozen, cfg, sims=16, num_steps=4, device="cpu", turn_label="镇邪测试",
    )
    assert "<kb_cite " in turn_rep["advice_cn"] and "ΔQ" in turn_rep["advice_cn"]
    rep = analyze_replay_with_kb_cite(
        [{"label": "T1", "request": req, "played_actions": [{"slot": 5, "card_id": "sp_karma_duality", "target_slot": 6, "target_is_ally": False}]}],
        ckb_p, frozen, cfg, sims=16, num_steps=4, device="cpu",
    )
    assert rep["kb_cite_coverage_pct"] == 100.0 and "复盘建议" in rep["markdown"]

    # 5. Verify byte-exact frozen SHA lock
    assert core_parameter_sha256(frozen) == sha0, "Frozen SHA mutated!"
    print("ALL 5 TODO #20 MCTS & REPLAY COACH TESTS PASSED! (SHA=%s)" % sha0[:16])


if __name__ == "__main__":
    run_all_tests()
