"""Tests, <0.2ms CPU latency benchmark, 3-tier isolation, and fog-of-war probe for Tier-2."""

import math
import os
import statistics
import time

import torch
import torch.nn.functional as F

from dynareason.compiler import (
    compile_kb_hyperlora, compile_kb_skill_ops, delta_rule_step,
    freeze_fast_weight_params, freeze_hyperlora_params, freeze_skill_op_params,
    init_fast_weight_params, init_hyperlora_params, init_skill_op_params,
    new_episode_fast_weights, project_observation_to_kv, project_query_to_k,
    read_fast_weights, update_episode_fast_weights, write_observation_event,
)
from dynareason.extractors import compile_xianmeng_kb
from dynareason.runtime_state import (
    audit_three_tier_isolation, make_three_tier_runtime, make_tier0_frozen_core,
    make_tier1_compiled_kb, reset_tier2_episode, step_tier2_observation,
    swap_tier1_kb_weights,
)

TOML_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "xianmeng_toml")


def test_delta_rule_overwrites_without_hebbian_drift():
    ep0 = new_episode_fast_weights(num_heads=4, d_k=16, d_v=16, episode_id="corr-test")
    assert ep0["footprint_bytes"] == 4 * 16 * 16 * 4  # 4 KB per battle
    g = torch.Generator().manual_seed(17)
    k1 = F.normalize(torch.randn((4, 16), generator=g), dim=-1)
    v_old = torch.randn((4, 16), generator=g)
    v_new = torch.randn((4, 16), generator=g)
    ep1 = update_episode_fast_weights(ep0, k1, v_old, eta=1.0, decay=1.0)
    assert float(ep0["S"].abs().max().item()) == 0.0
    read1 = read_fast_weights(ep1["S"], k1)
    assert float((read1 - v_old).abs().max().item()) < 1e-6

    ep2 = update_episode_fast_weights(ep1, k1, v_new, eta=1.0, decay=1.0)
    read2 = read_fast_weights(ep2["S"], k1)
    delta_err = float((read2 - v_new).abs().max().item())
    hebb_err = float(((v_old + v_new) - v_new).abs().max().item())
    assert delta_err < 1e-6 and hebb_err > 1.0
    print("PASS test_delta_rule_overwrites_without_hebbian_drift (delta_err=%.2e vs hebb_err=%.2f)" % (
        delta_err, hebb_err,
    ))


def test_cpu_per_turn_update_under_0_2ms():
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        fw_p = freeze_fast_weight_params(init_fast_weight_params(obs_dim=32, query_dim=32, seed=7, device="cpu"))
        ep = new_episode_fast_weights(num_heads=4, d_k=16, d_v=16, device="cpu", episode_id="lat")
        g = torch.Generator().manual_seed(23)
        obs_seq = [torch.randn(32, generator=g) for _ in range(220)]
        raw_k = [torch.randn((4, 16), generator=g) for _ in range(220)]
        raw_v = [torch.randn((4, 16), generator=g) for _ in range(220)]

        with torch.no_grad():
            for i in range(20):
                ep = write_observation_event(ep, obs_seq[i], fw_p)

        proj_times, raw_times = [], []
        ep_p = new_episode_fast_weights(4, 16, 16, "cpu", "lat-proj")
        ep_r = new_episode_fast_weights(4, 16, 16, "cpu", "lat-raw")
        with torch.no_grad():
            for i in range(20, 220):
                t0 = time.perf_counter()
                ep_p = write_observation_event(ep_p, obs_seq[i], fw_p)
                proj_times.append((time.perf_counter() - t0) * 1000.0)
                t1 = time.perf_counter()
                ep_r = update_episode_fast_weights(ep_r, raw_k[i], raw_v[i], eta=0.8, decay=0.98)
                raw_times.append((time.perf_counter() - t1) * 1000.0)
        med_proj = statistics.median(proj_times)
        med_raw = statistics.median(raw_times)
        assert med_proj < 0.2 and med_raw < 0.2, "CPU update exceeded 0.2ms: proj=%.4f raw=%.4f" % (
            med_proj, med_raw,
        )
        print("PASS test_cpu_per_turn_update_under_0_2ms (projected=%.4fms, raw_delta=%.4fms)" % (
            med_proj, med_raw,
        ))
    finally:
        torch.set_num_threads(prev_threads)


def test_three_tier_isolation_concurrent_battles_and_swap():
    kb_v22 = compile_xianmeng_kb(TOML_DIR, release="v2.2")["state"]
    kb_v30 = compile_xianmeng_kb(TOML_DIR, release="v3.0")["state"]
    lora_p = freeze_hyperlora_params(init_hyperlora_params(seed=11, device="cpu"))
    op_p = freeze_skill_op_params(init_skill_op_params(seed=11, device="cpu"))
    fw_p = freeze_fast_weight_params(init_fast_weight_params(obs_dim=32, query_dim=32, seed=11, device="cpu"))

    tier0 = make_tier0_frozen_core({**{"lora." + k: v for k, v in lora_p.items()},
                                    **{"op." + k: v for k, v in op_p.items()}}, fw_params=fw_p)
    t1_v22 = make_tier1_compiled_kb(
        kb_v22, tier0,
        hyper_lora=compile_kb_hyperlora(kb_v22, lora_p),
        skill_ops=compile_kb_skill_ops(kb_v22, op_p),
        version_tag="v2.2",
    )
    t1_v30 = make_tier1_compiled_kb(
        kb_v30, tier0,
        hyper_lora=compile_kb_hyperlora(kb_v30, lora_p),
        skill_ops=compile_kb_skill_ops(kb_v30, op_p),
        version_tag="v3.0",
    )
    blocked = False
    try:
        tier0["params"]["hack"] = torch.zeros(1)
    except TypeError:
        blocked = True
    assert blocked

    rt_a = make_three_tier_runtime(tier0, t1_v22, episode_id="battle-A")
    rt_b = make_three_tier_runtime(tier0, t1_v22, episode_id="battle-B")
    g = torch.Generator().manual_seed(99)
    with torch.no_grad():
        for _ in range(15):
            rt_a = step_tier2_observation(rt_a, torch.randn(32, generator=g))

    assert rt_a["tier2"]["turn"] == 15 and float(rt_a["tier2"]["S"].norm().item()) > 0.0
    assert rt_b["tier2"]["turn"] == 0 and float(rt_b["tier2"]["S"].abs().max().item()) == 0.0
    aud_a = audit_three_tier_isolation(rt_a, tier0["core_sha256"], t1_v22["tier1_sha256"])
    assert aud_a["passed"] and aud_a["tier0_unchanged"] and aud_a["tier1_unchanged"]

    rt_a_v30 = swap_tier1_kb_weights(rt_a, t1_v30, reset_tier2=False)
    assert rt_a_v30["tier1"]["version_tag"] == "v3.0"
    assert rt_a_v30["tier2"]["turn"] == 15
    assert audit_three_tier_isolation(rt_a_v30, tier0["core_sha256"], t1_v30["tier1_sha256"])["passed"]

    rt_reset = reset_tier2_episode(rt_a_v30, next_episode_id="battle-A-next")
    assert rt_reset["tier2"]["turn"] == 0 and rt_reset["tier2"]["events_written"] == 0
    assert float(rt_reset["tier2"]["S"].abs().max().item()) == 0.0
    assert audit_three_tier_isolation(rt_reset, tier0["core_sha256"], t1_v30["tier1_sha256"])["passed"]
    print("PASS test_three_tier_isolation_concurrent_battles_and_swap (0 residual, SHA locked)")


def _make_fog_of_war_dataset(n_episodes, seed, device):
    """Multi-turn fog-of-war battle episodes (4 enemy units x 3 hidden traits)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    n_units, turns = 4, 7
    obs_dim, q_dim = 20, 15
    spd = torch.randint(0, 2, (n_episodes, n_units), generator=g)
    art = torch.randint(0, 4, (n_episodes, n_units), generator=g)
    pet = torch.randint(0, 4, (n_episodes, n_units), generator=g)

    obs = torch.zeros((n_episodes, turns, obs_dim), dtype=torch.float32)
    for t in range(turns):
        u_idx = (
            torch.randint(0, n_units, (n_episodes,), generator=g)
            if t >= 4 else torch.full((n_episodes,), t % n_units, dtype=torch.long)
        )
        ev_kind = torch.randint(0, 3, (n_episodes,), generator=g)
        for b in range(n_episodes):
            u = int(u_idx[b].item())
            ek = int(ev_kind[b].item())
            obs[b, t, u] = 1.0
            obs[b, t, 4 + ek] = 1.0
            if ek == 0:
                val = int(spd[b, u].item())
            elif ek == 1:
                val = int(art[b, u].item())
            else:
                if t == 6:
                    new_val = (int(pet[b, u].item()) + 1) % 4
                    pet[b, u] = new_val
                    val = new_val
                else:
                    val = int(pet[b, u].item())
            obs[b, t, 7 + val] = 1.0
            obs[b, t, 11] = t / float(turns)
    obs[:, :, 12:] = torch.randn((n_episodes, turns, 8), generator=g) * 0.15

    q_task = torch.zeros(n_episodes, dtype=torch.long)
    labels = torch.zeros(n_episodes, dtype=torch.long)
    queries = torch.zeros((n_episodes, q_dim), dtype=torch.float32)
    for b in range(n_episodes):
        t_pick = int(torch.randint(0, turns, (1,), generator=g).item())
        u = int(obs[b, t_pick, :4].argmax().item())
        ek = int(obs[b, t_pick, 4:7].argmax().item())
        q_task[b] = ek
        queries[b, u] = 1.0
        queries[b, 4 + ek] = 1.0
        queries[b, 7:] = torch.randn(8, generator=g) * 0.3
        labels[b] = int((spd if ek == 0 else (art if ek == 1 else pet))[b, u].item())
    return obs.to(device), queries.to(device), labels.to(device), q_task.to(device)


def test_fog_of_war_benchmark_boosts_accuracy_15pct(device="cuda:0"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    tr_obs, tr_q, tr_y, _ = _make_fog_of_war_dataset(1400, seed=301, device=device)
    te_obs, te_q, te_y, te_task = _make_fog_of_war_dataset(400, seed=402, device=device)

    obs_dim, q_dim, num_classes = 20, 15, 4
    n_heads, d_k, d_v = 4, 16, 16
    raw_fw = init_fast_weight_params(obs_dim, q_dim, n_heads, d_k, d_v, seed=19, device=device)
    fw_p = {k: (v.clone() if k == "_meta_fw" else v.clone().requires_grad_(True)) for k, v in raw_fw.items()}
    g = torch.Generator(device="cpu").manual_seed(19)
    mem_in, h_dim = q_dim + n_heads * d_v, 64
    head_fw = {
        "w1": (torch.randn((h_dim, mem_in), generator=g) * math.sqrt(2.0 / mem_in)).to(device).requires_grad_(True),
        "b1": torch.zeros(h_dim, device=device, requires_grad=True),
        "w2": (torch.randn((num_classes, h_dim), generator=g) * math.sqrt(2.0 / h_dim)).to(device).requires_grad_(True),
        "b2": torch.zeros(num_classes, device=device, requires_grad=True),
    }
    base_p = {
        "w1": (torch.randn((h_dim, q_dim), generator=g) * math.sqrt(2.0 / q_dim)).to(device).requires_grad_(True),
        "b1": torch.zeros(h_dim, device=device, requires_grad=True),
        "w2": (torch.randn((num_classes, h_dim), generator=g) * math.sqrt(2.0 / h_dim)).to(device).requires_grad_(True),
        "b2": torch.zeros(num_classes, device=device, requires_grad=True),
    }

    def _forward_tier2(obs_seq, q_vec):
        bsz = int(obs_seq.shape[0])
        s_mat = torch.zeros((bsz, n_heads, d_v, d_k), dtype=torch.float32, device=device)
        k_all, v_all, eta_all, dec_all = project_observation_to_kv(obs_seq, fw_p)
        for t in range(obs_seq.shape[1]):
            s_mat = delta_rule_step(s_mat, k_all[:, t], v_all[:, t], eta_all[:, t], dec_all[:, t])
        q_k = project_query_to_k(q_vec, fw_p)
        mem = read_fast_weights(s_mat, q_k).reshape(bsz, -1)
        x = torch.cat((q_vec, mem), dim=-1)
        h = F.gelu(F.linear(x, head_fw["w1"], head_fw["b1"]))
        return F.linear(h, head_fw["w2"], head_fw["b2"])

    def _forward_stateless(q_vec):
        h = F.gelu(F.linear(q_vec, base_p["w1"], base_p["b1"]))
        return F.linear(h, base_p["w2"], base_p["b2"])

    opt_fw = torch.optim.Adam([v for k, v in fw_p.items() if k != "_meta_fw"] + list(head_fw.values()), lr=3e-3)
    opt_st = torch.optim.Adam(base_p.values(), lr=3e-3)
    n_tr = int(tr_obs.shape[0])
    for _ in range(450):
        idx = torch.randint(0, n_tr, (128,), device=device)
        loss_fw = F.cross_entropy(_forward_tier2(tr_obs[idx], tr_q[idx]), tr_y[idx])
        opt_fw.zero_grad(set_to_none=True); loss_fw.backward(); opt_fw.step()
        loss_st = F.cross_entropy(_forward_stateless(tr_q[idx]), tr_y[idx])
        opt_st.zero_grad(set_to_none=True); loss_st.backward(); opt_st.step()

    with torch.no_grad():
        pred_fw = _forward_tier2(te_obs, te_q).argmax(dim=-1)
        pred_st = _forward_stateless(te_q).argmax(dim=-1)
        acc_fw = float((pred_fw == te_y).float().mean().item())
        acc_st = float((pred_st == te_y).float().mean().item())
        per_task = {}
        for tid, tname in ((0, "speed_order"), (1, "revealed_artifact"), (2, "pet_trait_counter")):
            m = te_task == tid
            per_task[tname] = (
                float((pred_fw[m] == te_y[m]).float().mean().item()),
                float((pred_st[m] == te_y[m]).float().mean().item()),
            )
    gain = acc_fw - acc_st
    print("Fog-of-War benchmark (%s): Tier2=%.4f vs Stateless=%.4f (gain=+%.4f) | tasks=%s" % (
        device, acc_fw, acc_st, gain,
        {k: (round(v[0], 3), round(v[1], 3)) for k, v in per_task.items()},
    ))
    assert gain >= 0.15, "Tier-2 gain %.4f below +0.15 threshold" % gain
    print("PASS test_fog_of_war_benchmark_boosts_accuracy_15pct")


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    test_delta_rule_overwrites_without_hebbian_drift()
    test_cpu_per_turn_update_under_0_2ms()
    test_three_tier_isolation_concurrent_battles_and_swap()
    test_fog_of_war_benchmark_boosts_accuracy_15pct(dev)
    print("All Tier-2 Delta-Rule Fast Weights & 3-Tier Isolation tests passed.")


if __name__ == "__main__":
    main()
