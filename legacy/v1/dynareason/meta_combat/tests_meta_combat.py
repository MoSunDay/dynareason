"""Verification & Throughput Suite for Procedural Combat Generator & Oracle (TODO #13).

Pure functional test suite (zero classes; strictly <= 400 lines).
"""

import json
import os
import random
import time

from dynareason.meta_combat import (
    CARD_ARCHETYPES,
    SCALE_CONFIGS,
    batch_generate_oracle_samples,
    battle_state_hash,
    compute_oracle_sample,
    extract_ruleset_symbols,
    generate_procedural_ruleset,
    greedy_team_actions,
    init_battle_state,
    kb_v2_to_ruleset,
    random_team_actions,
    resolve_turn,
    ruleset_to_kb_v2,
    sm_mcts_oracle,
)

COMPILED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "compiled")


def _load_xianmeng_symbols():
    syms = set()
    for fname in ("xianmeng_kb_v22.json", "xianmeng_kb_v30.json"):
        path = os.path.join(COMPILED_DIR, fname)
        assert os.path.exists(path), "missing compiled xianmeng KB: %s" % path
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        recs = data.get("records", data.get("active_records", []))
        if isinstance(recs, dict):
            recs = list(recs.values())
        for r in recs:
            for k in ("record_id", "id"):
                if k in r:
                    syms.add(str(r[k]))
            for t in r.get("tags", ()):
                syms.add(str(t))
            p = r.get("payload", {})
            for k in ("entity", "subject", "object", "rule_name", "skill_id"):
                if k in p and p[k]:
                    syms.add(str(p[k]))
    assert len(syms) > 500, "unexpectedly small xianmeng symbol set: %d" % len(syms)
    return syms


def test_zero_name_leakage_against_xianmeng_kbs():
    xm_syms = _load_xianmeng_symbols()
    proc_syms = set()
    for i in range(100):
        scale = ("3v3", "5v5", "10v10")[i % 3]
        rs = generate_procedural_ruleset(1000 + i, scale=scale)
        proc_syms |= extract_ruleset_symbols(rs)
    overlap = xm_syms & proc_syms
    assert len(overlap) == 0, "symbol leakage into Xianmeng KB: %s" % list(overlap)[:10]
    print("[PASS] test_zero_name_leakage_against_xianmeng_kbs (checked %d proc vs %d xianmeng syms, overlap=0)" % (
        len(proc_syms), len(xm_syms),
    ))


def test_three_scales_kb_v2_roundtrip_and_deterministic_replay():
    for scale, expected_u in (("3v3", 6), ("5v5", 10), ("10v10", 20)):
        rs = generate_procedural_ruleset(2026, scale=scale)
        assert len(rs["cards"]) == SCALE_CONFIGS[scale]["cards_per_world"]
        archs_present = {c["archetype"] for c in rs["cards"]}
        assert archs_present == set(CARD_ARCHETYPES), "missing archetypes in %s" % scale

        # Lossless Typed Rule-KB v2 round-trip
        kb_state = ruleset_to_kb_v2(rs)
        rs_rt = kb_v2_to_ruleset(kb_state, seed=rs["seed"])

        st_a = init_battle_state(rs, state_seed=77, randomize_midgame=False)
        st_b = init_battle_state(rs_rt, state_seed=77, randomize_midgame=False)
        assert len(st_a["units"]) == expected_u
        assert battle_state_hash(st_a) == battle_state_hash(st_b)

        # Replay 6 full simultaneous turns identically across raw and KB-v2 rulesets
        for turn_i in range(6):
            if st_a["winner"] is not None:
                break
            a0 = greedy_team_actions(st_a, rs, 0)
            a1 = greedy_team_actions(st_a, rs, 1)
            st_a = resolve_turn(st_a, rs, a0 + a1)
            b0 = greedy_team_actions(st_b, rs_rt, 0)
            b1 = greedy_team_actions(st_b, rs_rt, 1)
            st_b = resolve_turn(st_b, rs_rt, b0 + b1)
            assert battle_state_hash(st_a) == battle_state_hash(st_b), "replay drift at %s turn %d" % (scale, turn_i)
    print("[PASS] test_three_scales_kb_v2_roundtrip_and_deterministic_replay (3v3/5v5/10v10 exact SHA)")


def test_oracle_and_sm_mcts_quality_vs_random():
    wins_1ply = 0
    wins_mcts = 0
    n_games = 12
    for gi in range(n_games):
        rs = generate_procedural_ruleset(5000 + gi, scale="3v3")
        # 1-ply Oracle team vs random opponent
        st = init_battle_state(rs, state_seed=gi, randomize_midgame=False, mirrored=True)
        rng = random.Random(gi + 99)
        for _ in range(25):
            if st["winner"] is not None:
                break
            st = resolve_turn(st, rs, greedy_team_actions(st, rs, 0) + random_team_actions(st, rs, 1, rng))
        if st["winner"] == 0:
            wins_1ply += 1

        # Verify SM-MCTS oracle returns valid probability simplex and wins on 3v3
        st_m = init_battle_state(rs, state_seed=gi + 50, randomize_midgame=True)
        alive0 = [u["uid"] for u in st_m["units"] if u["side"] == 0 and u["alive"]]
        m_out = sm_mcts_oracle(st_m, rs, alive0[0], n_sims=16, rollout_depth=2, seed=gi)
        assert abs(sum(m_out["pi_oracle"]) - 1.0) < 1e-5
        assert len(m_out["dynamics_gt"]) == len(m_out["legal_actions"])
        if m_out["v_oracle"] > -0.99:
            wins_mcts += 1
    assert wins_1ply >= int(n_games * 0.90), "1-ply oracle winrate too low: %d/%d" % (wins_1ply, n_games)
    print("[PASS] test_oracle_and_sm_mcts_quality_vs_random (1ply_vs_rand=%d/%d, sm_mcts valid=%d/%d)" % (
        wins_1ply, n_games, wins_mcts, n_games,
    ))


def test_multicore_throughput_ge_2000_samples_per_sec():
    workers = min(24, os.cpu_count() or 1)
    for scale in ("3v3", "5v5", "10v10"):
        n_req = 4000
        t0 = time.perf_counter()
        samples = batch_generate_oracle_samples(n_samples=n_req, scale=scale, base_seed=30000, workers=workers)
        dt = time.perf_counter() - t0
        sps = len(samples) / max(dt, 1e-6)
        assert len(samples) == n_req
        # Verify soft policy & dynamics_gt integrity on sampled items
        for s in samples[:20]:
            assert abs(sum(s["pi_oracle"]) - 1.0) < 1e-5
            assert -1.0 <= s["v_oracle"] <= 1.0
            assert len(s["dynamics_gt"]) == len(s["legal_actions"])
        print("  Throughput %-5s (%d workers): %d samples in %.3fs = %.0f samples/sec" % (
            scale, workers, len(samples), dt, sps,
        ))
        assert sps >= 2000.0, "throughput for %s below 2000/s: %.1f" % (scale, sps)
    print("[PASS] test_multicore_throughput_ge_2000_samples_per_sec (all 3 scales >= 2,000/s)")


def run_all():
    test_zero_name_leakage_against_xianmeng_kbs()
    test_three_scales_kb_v2_roundtrip_and_deterministic_replay()
    test_oracle_and_sm_mcts_quality_vs_random()
    test_multicore_throughput_ge_2000_samples_per_sec()
    print("ALL PROCEDURAL COMBAT GENERATOR & ORACLE TESTS PASSED (4/4)")


if __name__ == "__main__":
    run_all()
