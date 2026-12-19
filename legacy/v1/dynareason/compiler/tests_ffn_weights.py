"""Verification and N=512..8192 hot-compile benchmark for Knowledge HyperCompiler FFN weights."""

import os
import statistics
import time

import torch

from dynareason import (
    apply_overlay_patch, bulk_insert_records, create_kb_snapshot, delete_record,
    get_record, insert_record, make_effect_card, make_entity_attr, make_global_rule,
    make_relation_edge, new_kb_state, rollback_kb, update_record,
)
from dynareason.compiler import (
    compare_compiled_ffn_weights, compile_kb_ffn_weights, dynamic_ffn_forward,
    freeze_hypercompiler_params, init_hypercompiler_params, patch_kb_ffn_weights,
    route_candidate_slots,
)
from dynareason.eval_harness import run_kb_eval_harness
from dynareason.eval_metrics import core_parameter_sha256
from dynareason.extractors import compile_balance_patch_to_overlay, compile_xianmeng_kb

TOML_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "xianmeng_toml")
PATCH_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "xianmeng_patches")


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _make_mixed_kb(n_records):
    """Build a synthetic mixed Typed Rule-KB v2 state of exact size n_records."""
    rels = ("counters", "triggers_on", "blocks", "ignores")
    records = []
    for i in range(n_records):
        mod = i % 4
        if mod == 0:
            records.append(make_entity_attr(
                "attr.%05d" % i, "ent_%04d" % (i % 512), "stat_%d" % (i % 6),
                round(10.0 + (i % 200) * 0.5, 4), "float", "pts", source="bench",
            ))
        elif mod == 1:
            records.append(make_relation_edge(
                "edge.%05d" % i, "ent_%04d" % (i % 512), rels[i % 4],
                "ent_%04d" % ((i * 7 + 3) % 512), weight=1.0 + (i % 5) * 0.1, source="bench",
            ))
        elif mod == 2:
            records.append(make_effect_card(
                "card.%05d" % i, "skill_%05d" % i, "ent_%04d" % (i % 512), "pet_skill",
                primary_multiplier=round(0.8 + (i % 10) * 0.1, 4),
                costs={"mp": 30.0 + (i % 4) * 10.0}, source="bench",
            ))
        else:
            records.append(make_global_rule(
                "rule.%05d" % i, "grule_%05d" % i, "scalar", "scope_%d" % (i % 16),
                round(0.05 + (i % 10) * 0.02, 4), source="bench",
            ))
    res = bulk_insert_records(new_kb_state(), records, "bulk-%d" % n_records)
    assert res["ok"] and res["applied"]
    return res["state"]


def test_incremental_vs_cold_parity_on_xianmeng_kb(device="cpu"):
    kb0 = compile_xianmeng_kb(TOML_DIR, release="v3.0")["state"]
    params = freeze_hypercompiler_params(init_hypercompiler_params(seed=1234, device=device))
    sha0 = core_parameter_sha256(params)

    comp = compile_kb_ffn_weights(kb0, params)
    st = create_kb_snapshot(kb0, "base_snap", "op-snap-0")["state"]

    # Apply 12 incremental operations: 3 real BalancePatches + inserts + updates + deletes
    for idx, pname in enumerate(("liufeng_speed_nerf.toml", "mdef_and_hp_buff.toml", "pot8_nerf_to_15pct.toml")):
        ov = compile_balance_patch_to_overlay(st, os.path.join(PATCH_DIR, pname), valid_time=50 + idx)
        res = apply_overlay_patch(st, ov, "ov-%d" % idx)
        assert res["ok"]
        st = res["state"]
        comp = patch_kb_ffn_weights(comp, st, res["diff"], params)

    for j in range(5):
        rec = make_entity_attr("custom.attr.%d" % j, "ent_custom_%d" % j, "power", 100.0 + j, "float", valid_time=60 + j)
        res = insert_record(st, rec, "ins-%d" % j)
        st = res["state"]
        comp = patch_kb_ffn_weights(comp, st, res["diff"], params)

    for j in range(3):
        rec_u = make_entity_attr("custom.attr.%d" % j, "ent_custom_%d" % j, "power", 250.0 + j, "float", version=2, valid_time=70 + j)
        res = update_record(st, rec_u, "upd-%d" % j, expected_version=1)
        st = res["state"]
        comp = patch_kb_ffn_weights(comp, st, res["diff"], params)

    for j in (1, 3):
        res = delete_record(st, "custom.attr.%d" % j, "del-%d" % j, expected_version=2 if j == 1 else 1, valid_time=80 + j)
        st = res["state"]
        comp = patch_kb_ffn_weights(comp, st, res["diff"], params)

    # Re-insert into recycled free slots
    rec_reuse = make_relation_edge("custom.edge.reuse", "ent_custom_0", "counters", "ent_custom_2", weight=1.5, valid_time=90)
    res_reuse = insert_record(st, rec_reuse, "ins-reuse")
    st = res_reuse["state"]
    comp = patch_kb_ffn_weights(comp, st, res_reuse["diff"], params)

    # Compare incrementally patched weights against a brand-new full cold compile
    cold = compile_kb_ffn_weights(st, params)
    cmp_mid = compare_compiled_ffn_weights(comp, cold)
    assert cmp_mid["exact_id_match"] and cmp_mid["max_abs_err"] < 1e-6, cmp_mid

    # Verify sparse bucketed dynamic_ffn_forward output matches cold compile
    g = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn((4, 128), generator=g).to(device)
    q_buckets = [
        [("entity", "gem:liufeng"), ("entity", "equip_slot:boots")],
        [("entity", "ent_custom_0"), ("relation", "counters")],
        [("rule_scope", "potential"), ("card_kind", "pet_skill")],
        [("entity", "pet:pet_yunling")],
    ]
    s_inc, m_inc = route_candidate_slots(comp, q_buckets, max_candidates=64)
    s_cld, m_cld = route_candidate_slots(cold, q_buckets, max_candidates=64)
    with torch.no_grad():
        out_inc = dynamic_ffn_forward(x, comp, params, s_inc, m_inc, top_k=16)
        out_cld = dynamic_ffn_forward(x, cold, params, s_cld, m_cld, top_k=16)
    fwd_diff = float((out_inc["output"] - out_cld["output"]).abs().max().item())
    assert fwd_diff < 1e-5, "forward output mismatch: %s" % fwd_diff
    assert out_inc["output"].shape == (4, 128) and out_inc["k_activated"] == 16

    # Rollback to base_snap and verify zero-error parity with original cold compile
    rb = rollback_kb(st, "base_snap", "op-rb-0")
    assert rb["ok"]
    comp_rb = patch_kb_ffn_weights(comp, rb["state"], rb["diff"], params)
    cold_base = compile_kb_ffn_weights(kb0, params)
    cmp_rb = compare_compiled_ffn_weights(comp_rb, cold_base)
    assert cmp_rb["exact_id_match"] and cmp_rb["max_abs_err"] < 1e-6, cmp_rb
    assert core_parameter_sha256(params) == sha0
    print("PASS test_incremental_vs_cold_parity (%s): max_abs_err=%.2e fwd_diff=%.2e" % (
        device, cmp_mid["max_abs_err"], fwd_diff,
    ))


def test_frozen_tamper_rejected():
    kb0 = _make_mixed_kb(64)
    params = freeze_hypercompiler_params(init_hypercompiler_params(seed=99, device="cpu"))
    comp = compile_kb_ffn_weights(kb0, params)
    # Tamper 1 bit of frozen H_phi key_net.w1
    params["stem.w"].view(torch.uint8).reshape(-1)[0] ^= 1
    upd = make_entity_attr("attr.00000", "ent_0000", "stat_0", 999.0, "float", "pts", source="bench", version=2, valid_time=1)
    res = update_record(kb0, upd, "upd-tamper", expected_version=1)
    caught = False
    try:
        patch_kb_ffn_weights(comp, res["state"], res["diff"], params, verify_sha=True)
    except AssertionError:
        caught = True
    assert caught, "1-bit HyperCompiler weight tamper was not rejected"
    print("PASS test_frozen_tamper_rejected")


def test_scaling_n512_to_8192_under_5ms(device="cuda:0"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    params = freeze_hypercompiler_params(init_hypercompiler_params(seed=1234, device=device))
    sha0 = core_parameter_sha256(params)
    g = torch.Generator(device="cpu").manual_seed(11)
    x = torch.randn((16, 128), generator=g).to(device)
    q_buckets = [[("entity", "ent_%04d" % (b % 512))] for b in range(16)]
    results = []
    for n in (512, 2048, 8192):
        st = _make_mixed_kb(n)
        _sync(device)
        t0 = time.perf_counter()
        comp = compile_kb_ffn_weights(st, params)
        _sync(device)
        cold_ms = (time.perf_counter() - t0) * 1000.0

        # Warm up 2 updates, then time 15 single-rule incremental hot-compiles
        hot_times = []
        cur_st, cur_comp = st, comp
        for step in range(17):
            rid = "attr.%05d" % ((step * 4) % n)
            old = get_record(cur_st, rid)
            nxt = make_entity_attr(
                rid, old["payload"]["entity"], old["payload"]["attr"],
                float(old["payload"]["value"]) + 1.5, "float", "pts",
                source="bench", version=old["version"] + 1, valid_time=step + 1,
            )
            res = update_record(cur_st, nxt, "hot-%d-%d" % (n, step), expected_version=old["version"])
            assert res["ok"]
            _sync(device)
            t1 = time.perf_counter()
            cur_comp = patch_kb_ffn_weights(cur_comp, res["state"], res["diff"], params, verify_sha=True)
            _sync(device)
            dt_ms = (time.perf_counter() - t1) * 1000.0
            cur_st = res["state"]
            if step >= 2:
                hot_times.append(dt_ms)

        # Measure constant-shape O(K) sparse dynamic FFN forward
        slots, mask = route_candidate_slots(cur_comp, q_buckets, max_candidates=64)
        infer_times = []
        with torch.no_grad():
            for _ in range(3):
                dynamic_ffn_forward(x, cur_comp, params, slots, mask, top_k=16)
            for _ in range(20):
                _sync(device)
                ti = time.perf_counter()
                out = dynamic_ffn_forward(x, cur_comp, params, slots, mask, top_k=16)
                _sync(device)
                infer_times.append((time.perf_counter() - ti) * 1000.0)
        assert out["output"].shape == (16, 128) and out["k_activated"] == 16 and out["active_candidates"] == 64
        med_hot = statistics.median(hot_times)
        med_inf = statistics.median(infer_times)
        assert med_hot < 5.0, "N=%d hot-compile %.3fms exceeded 5.0ms redline" % (n, med_hot)
        assert core_parameter_sha256(params) == sha0
        results.append((n, cold_ms, med_hot, med_inf))
        print("N=%4d (%s): cold=%.2fms | 1-rule hot_patch median=%.3fms (max=%.3fms) | O(K) infer median=%.3fms" % (
            n, device, cold_ms, med_hot, max(hot_times), med_inf,
        ))
    print("PASS test_scaling_n512_to_8192_under_5ms (%s)" % device)
    return results


def test_kb_eval_harness_integration():
    kb0 = compile_xianmeng_kb(TOML_DIR, release="v3.0")["state"]
    params = freeze_hypercompiler_params(init_hypercompiler_params(seed=1234, device="cpu"))
    ov = compile_balance_patch_to_overlay(kb0, os.path.join(PATCH_DIR, "liufeng_speed_nerf.toml"))
    g = torch.Generator(device="cpu").manual_seed(3)
    x_probe = torch.randn((1, 128), generator=g)

    def _predict(rt, q):
        slots, mask = route_candidate_slots(rt, [q["buckets"]], max_candidates=64)
        with torch.no_grad():
            out = dynamic_ffn_forward(x_probe, rt, params, slots, mask, top_k=16)["output"][0]
        score = float(out[:4].sum().item())
        return {"prediction": "pos" if score >= 0.0 else "neg", "logits": [score, -score], "optimizer_steps": 0}

    adapter = {
        "core_params": params,
        "compile_cold": lambda p, kb: compile_kb_ffn_weights(kb, p),
        "apply_patch": lambda rt, nkb, d: patch_kb_ffn_weights(rt, nkb, d, params),
        "rollback_runtime": lambda rt, bkb, d: patch_kb_ffn_weights(rt, bkb, d, params),
        "predict": _predict,
    }
    dis_q = {"id": "dis1", "buckets": [("entity", "equip_slot:weapon")], "gold": "pos"}
    pre_out = _predict(compile_kb_ffn_weights(kb0, params), dis_q)
    dis_q["gold"] = pre_out["prediction"]
    report = run_kb_eval_harness(
        adapter, kb0, [dis_q],
        [{"trial_id": "liufeng", "patch": ov, "cf_queries": [], "disjoint_queries": [dis_q]}],
        label="hypercompiler-ffn-harness", raise_on_failure=True,
    )
    assert report["accepted"] and report["gates"]["frozen_core_invariance"]["passed"]
    assert report["gates"]["support_disjoint_invariance"]["kl_divergence_max"] == 0.0
    print("PASS test_kb_eval_harness_integration (disjoint KL=0.0, frozen SHA locked)")


def main():
    test_incremental_vs_cold_parity_on_xianmeng_kb("cpu")
    if torch.cuda.is_available():
        test_incremental_vs_cold_parity_on_xianmeng_kb("cuda:0")
    test_frozen_tamper_rejected()
    test_kb_eval_harness_integration()
    test_scaling_n512_to_8192_under_5ms("cuda:0" if torch.cuda.is_available() else "cpu")
    test_scaling_n512_to_8192_under_5ms("cpu")
    print("All Knowledge HyperCompiler Dynamic FFN tests passed.")


if __name__ == "__main__":
    main()
