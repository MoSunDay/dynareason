"""Tests, latency benchmarks, and unseen-card dynamics probe for HyperLoRA + SkillOp M_op."""

import math
import os
import statistics
import time

import torch
import torch.nn.functional as F

from dynareason import (
    active_records, apply_overlay_patch, create_kb_snapshot, delete_record,
    insert_record, make_effect_card, rollback_kb,
)
from dynareason.compiler import (
    apply_hyperlora_layer, apply_skill_operator, compare_compiled_skill_ops,
    compile_hyperlora_from_records, compile_kb_hyperlora, compile_kb_skill_ops,
    compile_skill_op_from_features, eval_compiled_skill_op,
    freeze_hyperlora_params, freeze_skill_op_params, init_hyperlora_params,
    init_skill_op_params, materialize_delta_w, patch_kb_hyperlora, patch_kb_skill_ops,
)
from dynareason.eval_metrics import core_parameter_sha256
from dynareason.extractors import compile_balance_patch_to_overlay, compile_xianmeng_kb

TOML_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "xianmeng_toml")
PATCH_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "xianmeng_patches")


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def test_hyperlora_permutation_invariance_and_zero_gate():
    kb = compile_xianmeng_kb(TOML_DIR, release="v3.0")["state"]
    params = freeze_hyperlora_params(init_hyperlora_params(seed=1234, device="cpu"))
    rules = active_records(kb, kind="global_rule")
    assert len(rules) == 25
    with torch.no_grad():
        c_fwd = compile_hyperlora_from_records(rules, params)
        c_rev = compile_hyperlora_from_records(tuple(reversed(rules)), params)
    gate_diff = float((c_fwd["gates"] - c_rev["gates"]).abs().max().item())
    assert gate_diff < 1e-6, "HyperLoRA not permutation-invariant: %s" % gate_diff

    # Zero-initialized residual gate leaves base output identically unchanged
    x = torch.randn((4, 128), generator=torch.Generator().manual_seed(5))
    out_zero = apply_hyperlora_layer(x, c_fwd, 0, base_out=x)
    assert torch.equal(out_zero, x)

    # Non-zero gate matches materialized Delta W_l = U_l diag(g_l) V_l^T exactly
    dw = materialize_delta_w(c_fwd, 1)
    fast = apply_hyperlora_layer(x, c_fwd, 1, base_out=x, gate_override=0.5)
    dense = x + math.tanh(0.5) * torch.matmul(x, dw.transpose(0, 1))
    mat_diff = float((fast - dense).abs().max().item())
    assert mat_diff < 1e-5, "factorized vs dense Delta W mismatch: %s" % mat_diff

    # Patching non-rule leaves HyperLoRA O(1) untouched; patching potential rule updates cleanly
    comp = compile_kb_hyperlora(kb, params)
    ov_gem = compile_balance_patch_to_overlay(kb, os.path.join(PATCH_DIR, "liufeng_speed_nerf.toml"))
    res_gem = apply_overlay_patch(kb, ov_gem, "ov-gem")
    comp_noop = patch_kb_hyperlora(comp, res_gem["state"], res_gem["diff"], params, verify_sha=True)
    assert torch.equal(comp_noop["gates"], comp["gates"])

    ov_pot = compile_balance_patch_to_overlay(kb, os.path.join(PATCH_DIR, "pot8_nerf_to_15pct.toml"))
    res_pot = apply_overlay_patch(kb, ov_pot, "ov-pot")
    comp_pot = patch_kb_hyperlora(comp, res_pot["state"], res_pot["diff"], params, verify_sha=True)
    cold_pot = compile_kb_hyperlora(res_pot["state"], params)
    assert float((comp_pot["gates"] - cold_pot["gates"]).abs().max().item()) < 1e-6
    assert float((comp_pot["gates"] - comp["gates"]).abs().max().item()) > 1e-4
    print("PASS test_hyperlora_permutation_invariance_and_zero_gate (perm_diff=%.2e)" % gate_diff)


def test_full_kb_cold_under_50ms_and_1card_patch_under_1ms(device="cuda:0"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    kb0 = compile_xianmeng_kb(TOML_DIR, release="v3.0")["state"]
    kb0 = create_kb_snapshot(kb0, "v30_base", "snap-v30")["state"]
    lora_p = freeze_hyperlora_params(init_hyperlora_params(seed=1234, device=device))
    op_p = freeze_skill_op_params(init_skill_op_params(seed=1234, device=device))
    sha_l0 = core_parameter_sha256(lora_p)
    sha_o0 = core_parameter_sha256(op_p)

    # Warm symbol cache + CUDA allocator once, then time 5 cold full-KB compiles (194 cards + 25 rules)
    sym_cache = {}
    compile_kb_hyperlora(kb0, lora_p, symbol_cache=sym_cache)
    compile_kb_skill_ops(kb0, op_p, symbol_cache=sym_cache)
    cold_times = []
    for _ in range(5):
        _sync(device)
        t0 = time.perf_counter()
        c_lora = compile_kb_hyperlora(kb0, lora_p, symbol_cache=sym_cache)
        c_ops = compile_kb_skill_ops(kb0, op_p, symbol_cache=sym_cache)
        _sync(device)
        cold_times.append((time.perf_counter() - t0) * 1000.0)
    cold_med = statistics.median(cold_times)
    assert c_ops["A_card"].shape[0] == 194 and c_lora["rule_count"] == 25
    assert cold_med < 50.0, "Cold compile %.2fms exceeded 50ms budget" % cold_med

    # Time 15 single-skill-card parameter hot-patches (< 1.0ms target)
    hot_times = []
    cur_kb, cur_ops = kb0, c_ops
    for step in range(17):
        patch_dict = {
            "id": "card_tune_%d" % step,
            "name": "Single skill power tweak",
            "hero_skills": [{"skill_id": "lingxu_fengshen_seal", "power_pct": 100.0 + step * 5.0}],
        }
        ov = compile_balance_patch_to_overlay(cur_kb, patch_dict, valid_time=100 + step)
        res = apply_overlay_patch(cur_kb, ov, "op-card-%d" % step)
        assert res["ok"]
        _sync(device)
        t1 = time.perf_counter()
        cur_ops = patch_kb_skill_ops(cur_ops, res["state"], res["diff"], op_p, verify_sha=False)
        _sync(device)
        dt = (time.perf_counter() - t1) * 1000.0
        cur_kb = res["state"]
        if step >= 2:
            hot_times.append(dt)
    hot_med = statistics.median(hot_times)
    assert hot_med < 1.0, "1-card hot recompile %.3fms exceeded 1.0ms budget" % hot_med

    # Verify incremental parity < 1e-6 vs full cold compile + rollback parity + frozen SHA
    cold_after = compile_kb_skill_ops(cur_kb, op_p, symbol_cache=sym_cache)
    cmp_after = compare_compiled_skill_ops(cur_ops, cold_after)
    assert cmp_after["exact_id_match"] and cmp_after["max_abs_err"] < 1e-6, cmp_after

    rb = rollback_kb(cur_kb, "v30_base", "op-rb-v30")
    ops_rb = patch_kb_skill_ops(cur_ops, rb["state"], rb["diff"], op_p, verify_sha=True)
    cmp_rb = compare_compiled_skill_ops(ops_rb, c_ops)
    assert cmp_rb["exact_id_match"] and cmp_rb["max_abs_err"] < 1e-6, cmp_rb
    assert core_parameter_sha256(lora_p) == sha_l0 and core_parameter_sha256(op_p) == sha_o0
    print("PASS test_full_kb_cold_and_1card_patch (%s): cold=%.2fms (<50ms) | 1-card hot=%.3fms (<1ms) | parity=%.2e" % (
        device, cold_med, hot_med, cmp_after["max_abs_err"],
    ))


def _generate_dynamics_world(n_cards, samples_per_card, d_state, seed, device):
    """Procedural bilinear combat skill-card dynamics (damage/def-pierce/counters/heal/shield)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    # Card spec vector [n_cards, 12]:
    # [0]=phys_mult, [1]=mag_mult, [2]=ign_pdef, [3]=ign_mdef, [4]=heal_mult, [5]=shield_mult,
    # [6]=anti_revive, [7]=anti_stealth, [8]=anti_ghost, [9]=burn_scale, [10]=flat_shield, [11]=flat_mp_drain
    cards = torch.zeros((n_cards, 12), dtype=torch.float32)
    cards[:, 0] = torch.rand(n_cards, generator=g) * 2.0 * (torch.rand(n_cards, generator=g) > 0.35)
    cards[:, 1] = torch.rand(n_cards, generator=g) * 2.0 * (torch.rand(n_cards, generator=g) > 0.35)
    cards[:, 2] = torch.rand(n_cards, generator=g) * 0.6
    cards[:, 3] = torch.rand(n_cards, generator=g) * 0.6
    cards[:, 4] = torch.rand(n_cards, generator=g) * 1.2 * (torch.rand(n_cards, generator=g) > 0.65)
    cards[:, 5] = torch.rand(n_cards, generator=g) * 1.0 * (torch.rand(n_cards, generator=g) > 0.65)
    cards[:, 6:9] = (torch.rand((n_cards, 3), generator=g) > 0.6).float() * (0.5 + torch.rand((n_cards, 3), generator=g))
    cards[:, 9] = torch.rand(n_cards, generator=g) * 0.8
    cards[:, 10] = (torch.rand(n_cards, generator=g) - 0.5) * 0.6
    cards[:, 11] = torch.rand(n_cards, generator=g) * 0.4

    total = n_cards * samples_per_card
    c_idx = torch.arange(n_cards).repeat_interleave(samples_per_card)
    c = cards[c_idx]
    # Unit states h_u, h_v in R^d_state (d_state=16):
    # h_u: [0]=patk, [1]=matk, [2]=heal_pow, [3]=spd, [4]=crit, [5]=burn_active, [6..15]=aux
    # h_v: [0]=hp, [1]=pdef, [2]=mdef, [3]=shield, [4]=has_revive, [5]=has_stealth, [6]=has_ghost, [7]=mp, [8..15]=aux
    h_u = torch.randn((total, d_state), generator=g) * 0.7 + 0.5
    h_v = torch.randn((total, d_state), generator=g) * 0.7 + 0.5
    # Exact bilinear combat delta_h_v [total, d_state]
    delta = torch.zeros((total, d_state), dtype=torch.float32)
    phys_dmg = c[:, 0] * h_u[:, 0] - (1.0 - c[:, 2]) * 0.4 * h_v[:, 1]
    mag_dmg = c[:, 1] * h_u[:, 1] - (1.0 - c[:, 3]) * 0.4 * h_v[:, 2]
    counter_dmg = c[:, 6] * h_v[:, 4] + c[:, 7] * h_v[:, 5] + c[:, 8] * h_v[:, 6]
    burn_bonus = c[:, 9] * h_u[:, 5] * 0.5
    heal_amt = c[:, 4] * h_u[:, 2]
    shd_amt = c[:, 5] * h_u[:, 2] + c[:, 10]
    delta[:, 0] = heal_amt - (phys_dmg + mag_dmg + counter_dmg + burn_bonus)
    delta[:, 1] = -0.25 * c[:, 2] * h_v[:, 1]
    delta[:, 2] = -0.25 * c[:, 3] * h_v[:, 2]
    delta[:, 3] = shd_amt - 0.35 * (phys_dmg + mag_dmg)
    delta[:, 4] = -c[:, 6] * h_v[:, 4]
    delta[:, 5] = -c[:, 7] * h_v[:, 5]
    delta[:, 6] = -c[:, 8] * h_v[:, 6]
    delta[:, 7] = -c[:, 11] * h_v[:, 7] - 0.2 * c[:, 11]
    delta[:, 8] = 0.5 * phys_dmg - 0.5 * mag_dmg
    delta[:, 9] = counter_dmg
    return (
        c.to(device), h_u.to(device), h_v.to(device), delta.to(device),
    )


def test_unseen_skill_card_dynamics_probe_beats_flat_concat(device="cuda:0"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    d_state, card_dim, op_rank = 16, 12, 8
    tr_c, tr_u, tr_v, tr_y = _generate_dynamics_world(400, 16, d_state, seed=101, device=device)
    te_c, te_u, te_v, te_y = _generate_dynamics_world(120, 16, d_state, seed=202, device=device)

    # Model A: SkillOp M_op(card) compiled via H_op
    op_params = init_skill_op_params(enc_dim=card_dim, d_state=d_state, op_rank=op_rank,
                                     hidden_dim=128, seed=7, device=device)
    op_train = {k: v.clone().requires_grad_(True) for k, v in op_params.items() if k != "_meta_shape"}
    op_nparams = sum(v.numel() for v in op_train.values())

    # Model B: Matched-parameter FlatConcatMLP([h_u; h_v; e_card]) -> delta_h_v
    g = torch.Generator(device="cpu").manual_seed(7)
    in_flat = 2 * d_state + card_dim
    h_flat = 256
    flat_params = {
        "w1": (torch.randn((h_flat, in_flat), generator=g) * math.sqrt(2.0 / in_flat)).to(device).requires_grad_(True),
        "b1": torch.zeros(h_flat, device=device, requires_grad=True),
        "w2": (torch.randn((h_flat, h_flat), generator=g) * math.sqrt(2.0 / h_flat)).to(device).requires_grad_(True),
        "b2": torch.zeros(h_flat, device=device, requires_grad=True),
        "w3": (torch.randn((d_state, h_flat), generator=g) * math.sqrt(2.0 / h_flat)).to(device).requires_grad_(True),
        "b3": torch.zeros(d_state, device=device, requires_grad=True),
    }
    flat_nparams = sum(v.numel() for v in flat_params.values())

    opt_op = torch.optim.Adam(op_train.values(), lr=2e-3)
    opt_flat = torch.optim.Adam(flat_params.values(), lr=2e-3)
    n_train = int(tr_c.shape[0])
    bsz = 256
    for step in range(1, 601):
        idx = torch.randint(0, n_train, (bsz,), device=device)
        bc, bu, bv, by = tr_c[idx], tr_u[idx], tr_v[idx], tr_y[idx]
        # Train M_op
        ops = compile_skill_op_from_features(bc, op_train)
        pred_op = apply_skill_operator(bu, bv, ops["A_card"], ops["B_card"], ops["c_card"])
        loss_op = F.mse_loss(pred_op, by)
        opt_op.zero_grad(set_to_none=True)
        loss_op.backward()
        opt_op.step()
        # Train FlatConcatMLP
        x_f = torch.cat((bu, bv, bc), dim=-1)
        hf = F.gelu(F.linear(x_f, flat_params["w1"], flat_params["b1"]))
        hf = F.gelu(F.linear(hf, flat_params["w2"], flat_params["b2"]))
        pred_f = F.linear(hf, flat_params["w3"], flat_params["b3"])
        loss_f = F.mse_loss(pred_f, by)
        opt_flat.zero_grad(set_to_none=True)
        loss_f.backward()
        opt_flat.step()

    with torch.no_grad():
        ops_te = compile_skill_op_from_features(te_c, op_train)
        pred_op_te = apply_skill_operator(te_u, te_v, ops_te["A_card"], ops_te["B_card"], ops_te["c_card"])
        mse_op = float(F.mse_loss(pred_op_te, te_y).item())
        mae_op = float(F.l1_loss(pred_op_te, te_y).item())

        xf_te = torch.cat((te_u, te_v, te_c), dim=-1)
        hf_te = F.gelu(F.linear(xf_te, flat_params["w1"], flat_params["b1"]))
        hf_te = F.gelu(F.linear(hf_te, flat_params["w2"], flat_params["b2"]))
        pred_f_te = F.linear(hf_te, flat_params["w3"], flat_params["b3"])
        mse_flat = float(F.mse_loss(pred_f_te, te_y).item())
        mae_flat = float(F.l1_loss(pred_f_te, te_y).item())

    mse_red = 1.0 - (mse_op / max(mse_flat, 1e-12))
    mae_red = 1.0 - (mae_op / max(mae_flat, 1e-12))
    print(
        "Unseen-card dynamics (%s): M_op(%d params) MSE=%.6f MAE=%.4f vs FlatConcat(%d params) MSE=%.6f MAE=%.4f | MSE reduction=%.1f%% MAE reduction=%.1f%%"
        % (device, op_nparams, mse_op, mae_op, flat_nparams, mse_flat, mae_flat, mse_red * 100.0, mae_red * 100.0)
    )
    assert mse_red >= 0.40 and mae_red >= 0.40, "M_op did not achieve >=40%% error reduction"
    print("PASS test_unseen_skill_card_dynamics_probe_beats_flat_concat")


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    test_hyperlora_permutation_invariance_and_zero_gate()
    test_full_kb_cold_under_50ms_and_1card_patch_under_1ms(dev)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        test_full_kb_cold_under_50ms_and_1card_patch_under_1ms("cpu")
    finally:
        torch.set_num_threads(prev_threads)
    test_unseen_skill_card_dynamics_probe_beats_flat_concat(dev)
    print("All HyperLoRA + SkillOp M_op tests passed.")


if __name__ == "__main__":
    main()
