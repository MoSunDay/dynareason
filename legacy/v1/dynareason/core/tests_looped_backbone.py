"""Verification & GPU/CPU benchmark suite for Tier-0 Looped Reasoning Backbone (TODO #09).

Pure functional test suite (zero classes; strictly <= 400 lines).
"""

import os
import statistics
import time

import torch
import torch.nn.functional as F

from dynareason.compiler import (
    compile_kb_ffn_weights, compile_kb_hyperlora, freeze_hypercompiler_params,
    freeze_hyperlora_params, init_hypercompiler_params, init_hyperlora_params,
    new_episode_fast_weights, route_candidate_slots, update_episode_fast_weights,
)
from dynareason.core import (
    BACKBONE_PRESETS, backbone_param_summary, freeze_backbone_params,
    init_looped_backbone_params, looped_backbone_forward,
)
from dynareason.eval_metrics import core_parameter_sha256, latency_percentiles
from dynareason.extractors import compile_xianmeng_kb

TOML_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "xianmeng_toml")


def _sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _make_batched_tiers(bsz, n_kb, cfg, device, seed=1):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    d = int(cfg["d_model"])
    d_kb = int(cfg["d_kb"])
    n_l = int(cfg["n_unique_layers"])
    rank = 8
    t1_ffn = {
        "W_k_dyn": F.normalize(torch.randn((bsz, n_kb, d_kb), generator=g), dim=-1).to(device),
        "W_v_dyn": (torch.randn((bsz, n_kb, d_kb), generator=g) * 0.25).to(device),
        "b_dyn": (torch.randn((bsz, n_kb), generator=g) * 0.1).to(device),
        "active_mask": torch.ones((bsz, n_kb), dtype=torch.bool, device=device),
    }
    t1_lora = {
        "U": (torch.randn((n_l, d, rank), generator=g) / (d ** 0.5)).to(device),
        "V": (torch.randn((n_l, d, rank), generator=g) / (d ** 0.5)).to(device),
        "gates": torch.tanh(torch.randn((bsz, n_l, rank), generator=g)).to(device),
        "alpha": torch.full((n_l,), 0.2, dtype=torch.float32, device=device),
    }
    t2_s = (torch.randn((bsz, cfg["fw_heads"], cfg["fw_dv"], cfg["fw_dk"]), generator=g) * 0.2).to(device)
    return t1_ffn, t1_lora, t2_s


def test_presets_pure_functional_and_sha_freeze():
    bands = {"micro": (1.10, 1.35), "small": (3.30, 3.80), "base": (7.20, 7.80)}
    for name, (lo, hi) in bands.items():
        params, cfg = init_looped_backbone_params(name, seed=42, device="cpu")
        assert isinstance(params, dict) and all(isinstance(v, torch.Tensor) for v in params.values())
        summ = backbone_param_summary(params)
        assert lo <= summ["millions"] <= hi, "%s=%.4fM outside [%.2f, %.2f]" % (name, summ["millions"], lo, hi)
        frozen = freeze_backbone_params(params)
        assert all(not v.requires_grad for v in frozen.values())
        sha0 = core_parameter_sha256(frozen)
        toks = torch.randn((2, 6, cfg["d_model"]))
        with torch.no_grad():
            out = looped_backbone_forward(toks, frozen, cfg, num_steps=4)
        assert out["tokens"].shape == (2, 6, cfg["d_model"])
        assert out["slots"].shape == (2, cfg["n_slots"], cfg["d_model"])
        assert core_parameter_sha256(frozen) == sha0
    print("[PASS] test_presets_pure_functional_and_sha_freeze")


def test_long_loop_stability_and_gradients_T1_to_12(device="cuda:0"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    for preset in ("micro", "small", "base"):
        params, cfg = init_looped_backbone_params(preset, seed=101, device=device)
        t1_ffn, t1_lora, t2_s = _make_batched_tiers(4, 24, cfg, device, seed=7)
        toks = torch.randn((4, 10, cfg["d_model"]), device=device, requires_grad=True)
        norms = {}
        for steps in (1, 2, 4, 8, 12):
            for p in params.values():
                p.grad = None
            if toks.grad is not None:
                toks.grad = None
            out = looped_backbone_forward(
                toks, params, cfg, num_steps=steps,
                tier1_ffn=t1_ffn, tier1_lora=t1_lora, tier2_fast_weights=t2_s,
            )
            assert torch.isfinite(out["tokens"]).all(), "non-finite tokens at %s T=%d" % (preset, steps)
            assert torch.isfinite(out["slots"]).all(), "non-finite slots at %s T=%d" % (preset, steps)
            prob_sum = out["halt_probs"].sum(dim=-1)
            assert torch.allclose(prob_sum, torch.ones_like(prob_sum), atol=1e-5)
            loss = out["pooled"].pow(2).mean() + 0.05 * out["ponder_kl"]
            loss.backward()
            g_norms = []
            for k, p in params.items():
                if steps == 1 and (k.startswith("halt.") or k.startswith("inj.")):
                    continue
                assert p.grad is not None, "missing grad for %s at %s T=%d" % (k, preset, steps)
                assert torch.isfinite(p.grad).all(), "non-finite grad for %s at %s T=%d" % (k, preset, steps)
                g_norms.append(float(p.grad.norm().item()))
            total_gn = sum(x * x for x in g_norms) ** 0.5
            assert 1e-4 < total_gn < 50.0, "unstable grad norm %.4f at %s T=%d" % (total_gn, preset, steps)
            assert torch.isfinite(toks.grad).all() and float(toks.grad.norm().item()) > 1e-5
            norms[steps] = round(total_gn, 4)
        print("  %s (%s) T=1..12 grad_norms=%s" % (preset, device, norms))
    print("[PASS] test_long_loop_stability_and_gradients_T1_to_12 (%s)" % device)


def test_variable_length_and_padding_mask_invariance():
    params, cfg = init_looped_backbone_params("micro", seed=5, device="cpu")
    frozen = freeze_backbone_params(params)
    d = cfg["d_model"]
    for n_tok in (6, 10, 20):
        x = torch.randn((2, n_tok, d))
        mask = torch.ones((2, n_tok), dtype=torch.bool)
        mask[0, -2:] = False
        mask[1, -4:] = False
        x_alt = x.clone()
        x_alt[0, -2:] = 999.0
        x_alt[1, -4:] = -777.0
        with torch.no_grad():
            o1 = looped_backbone_forward(x, frozen, cfg, num_steps=4, token_mask=mask)
            o2 = looped_backbone_forward(x_alt, frozen, cfg, num_steps=4, token_mask=mask)
        tok_diff = float((o1["tokens"] - o2["tokens"]).abs().max().item())
        slot_diff = float((o1["slots"] - o2["slots"]).abs().max().item())
        assert tok_diff < 1e-6 and slot_diff < 1e-6, "padding leak: tok=%g slot=%g" % (tok_diff, slot_diff)
    print("[PASS] test_variable_length_and_padding_mask_invariance")


def test_live_xianmeng_v30_three_tier_integration(device="cuda:0"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    kb = compile_xianmeng_kb(TOML_DIR, release="v3.0")["state"]
    params, cfg = init_looped_backbone_params("micro", seed=17, device=device)
    frozen = freeze_backbone_params(params)
    sha0 = core_parameter_sha256(frozen)

    ffn_p = freeze_hypercompiler_params(init_hypercompiler_params(d_model=cfg["d_kb"], seed=1, device=device))
    lora_p = freeze_hyperlora_params(init_hyperlora_params(
        d_model=cfg["d_model"], num_layers=cfg["n_unique_layers"], rank=8, seed=1, device=device,
    ))
    c_ffn = compile_kb_ffn_weights(kb, ffn_p)
    c_lora = compile_kb_hyperlora(kb, lora_p)
    # Activate nonzero HyperLoRA gate to verify modulation path
    c_lora_active = dict(c_lora, alpha=torch.full_like(c_lora["alpha"], 0.3))

    # Bucket-routed candidate slots + Tier-2 episode fast weights
    cand_slots, cand_mask = route_candidate_slots(c_ffn, [["effect_card", "relation_edge"]])
    c_ffn_routed = dict(c_ffn, cand_slots=cand_slots, cand_mask=cand_mask)
    ep0 = new_episode_fast_weights(cfg["fw_heads"], cfg["fw_dk"], cfg["fw_dv"], device=device, episode_id="b-1")
    ep1 = update_episode_fast_weights(
        ep0,
        torch.randn((cfg["fw_heads"], cfg["fw_dk"]), device=device),
        torch.randn((cfg["fw_heads"], cfg["fw_dv"]), device=device),
    )

    toks = torch.randn((1, 10, cfg["d_model"]), device=device)
    with torch.no_grad():
        o_base = looped_backbone_forward(
            toks, frozen, cfg, num_steps=4, tier1_ffn=c_ffn_routed,
            tier1_lora=c_lora_active, tier2_fast_weights=ep0, return_trajectory=True,
        )
        o_intel = looped_backbone_forward(
            toks, frozen, cfg, num_steps=4, tier1_ffn=c_ffn_routed,
            tier1_lora=c_lora_active, tier2_fast_weights=ep1, return_trajectory=True,
        )
    assert len(o_base["trajectory_slots"]) == 4
    assert len(o_base["kb_reads"]) == 4 and len(o_base["kb_reads"][0]) == cfg["n_unique_layers"]
    assert o_base["kb_reads"][0][0]["top_slots"].shape == (1, cfg["n_slots"], cfg["kb_top_k"])
    delta_ep = float((o_intel["pooled"] - o_base["pooled"]).abs().max().item())
    assert delta_ep > 1e-4, "Tier-2 fast weight update had no effect: %g" % delta_ep
    assert core_parameter_sha256(frozen) == sha0
    print("[PASS] test_live_xianmeng_v30_three_tier_integration (records=%d, tier2_delta=%.4f, SHA locked)" % (
        len(c_ffn["id_to_slot"]), delta_ep,
    ))


def test_adaptive_halting_and_latency_budget():
    # Single-thread CPU latency check + GPU latency check
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        for preset in ("micro", "small"):
            params, cfg = init_looped_backbone_params(preset, seed=9, device="cpu")
            # Force high halting bias so early_exit triggers cleanly at min_steps=2
            params_fast = freeze_backbone_params(dict(params, **{"halt.b2": torch.tensor([6.0])}))
            params_full = freeze_backbone_params(dict(params, **{"halt.b2": torch.tensor([-6.0])}))
            x = torch.randn((1, 10, cfg["d_model"]))
            with torch.inference_mode():
                o2 = looped_backbone_forward(x, params_fast, cfg, num_steps=8, early_exit=True)
                o8 = looped_backbone_forward(x, params_full, cfg, num_steps=8, early_exit=True)
                assert o2["steps_executed"] == 2 and o8["steps_executed"] == 8
                for _ in range(5):
                    looped_backbone_forward(x, params_fast, cfg, num_steps=8, early_exit=True)
                t2, t6 = [], []
                for _ in range(30):
                    t0 = time.perf_counter()
                    looped_backbone_forward(x, params_fast, cfg, num_steps=8, early_exit=True)
                    t2.append((time.perf_counter() - t0) * 1000.0)
                for _ in range(20):
                    t0 = time.perf_counter()
                    looped_backbone_forward(x, params_full, cfg, num_steps=6, early_exit=False)
                    t6.append((time.perf_counter() - t0) * 1000.0)
            p2 = latency_percentiles(t2)
            p6 = latency_percentiles(t6)
            print("  CPU 4-thr %-5s: T=2 early-exit med=%.3fms (p99=%.3fms) | T=6 med=%.3fms" % (
                preset, p2["p50_ms"], p2["p99_ms"], p6["p50_ms"],
            ))
            assert p2["p50_ms"] < p6["p50_ms"]
            if preset == "micro":
                assert p2["p50_ms"] < 3.5, "micro T=2 early-exit exceeded 3.5ms: %.3fms" % p2["p50_ms"]
    finally:
        torch.set_num_threads(prev_threads)

    if torch.cuda.is_available():
        for preset in ("micro", "small", "base"):
            params, cfg = init_looped_backbone_params(preset, seed=9, device="cuda:0")
            params_fast = freeze_backbone_params(dict(params, **{"halt.b2": torch.tensor([6.0], device="cuda:0")}))
            x = torch.randn((1, 10, cfg["d_model"]), device="cuda:0")
            with torch.no_grad():
                for _ in range(5):
                    looped_backbone_forward(x, params_fast, cfg, num_steps=8, early_exit=True)
                tg = []
                for _ in range(30):
                    _sync("cuda:0")
                    t0 = time.perf_counter()
                    looped_backbone_forward(x, params_fast, cfg, num_steps=8, early_exit=True)
                    _sync("cuda:0")
                    tg.append((time.perf_counter() - t0) * 1000.0)
            pg = latency_percentiles(tg)
            print("  GPU cuda:0 %-5s: T=2 early-exit med=%.3fms (p99=%.3fms)" % (preset, pg["p50_ms"], pg["p99_ms"]))
    print("[PASS] test_adaptive_halting_and_latency_budget")


def test_v100_training_throughput_smoke():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    for preset in ("small", "base"):
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        params, cfg = init_looped_backbone_params(preset, seed=33, device=device)
        opt = torch.optim.AdamW(params.values(), lr=1e-3, weight_decay=1e-4)
        bsz = 32
        x = torch.randn((bsz, 16, cfg["d_model"]), device=device)
        target = torch.randn((bsz, cfg["d_model"]), device=device)
        t1_ffn, t1_lora, t2_s = _make_batched_tiers(bsz, 32, cfg, device, seed=3)
        losses = []
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(25):
            out = looped_backbone_forward(
                x, params, cfg, num_steps=6,
                tier1_ffn=t1_ffn, tier1_lora=t1_lora, tier2_fast_weights=t2_s,
            )
            loss = F.mse_loss(out["pooled"], target) + 0.02 * out["ponder_kl"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        _sync(device)
        ms_step = (time.perf_counter() - t0) * 1000.0 / 25.0
        vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
            if device.startswith("cuda") else 0.0
        )
        assert losses[-1] < losses[0] * 0.5, "loss did not drop: %.4f -> %.4f" % (losses[0], losses[-1])
        assert vram_mb < 1500.0, "VRAM too high: %.1fMB" % vram_mb
        print("  Train %-5s (%s, B=32, N=16, T=6): loss %.4f->%.4f | %.2fms/step | peak_vram=%.1fMB" % (
            preset, device, losses[0], losses[-1], ms_step, vram_mb,
        ))
    print("[PASS] test_v100_training_throughput_smoke")


def run_all():
    test_presets_pure_functional_and_sha_freeze()
    test_long_loop_stability_and_gradients_T1_to_12(device="cpu")
    if torch.cuda.is_available():
        test_long_loop_stability_and_gradients_T1_to_12(device="cuda:0")
    test_variable_length_and_padding_mask_invariance()
    test_live_xianmeng_v30_three_tier_integration()
    test_adaptive_halting_and_latency_budget()
    test_v100_training_throughput_smoke()
    print("ALL TIER-0 LOOPED BACKBONE TESTS PASSED (6/6)")


if __name__ == "__main__":
    run_all()
