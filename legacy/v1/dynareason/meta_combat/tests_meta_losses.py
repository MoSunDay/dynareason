"""Unit Tests & Controlled GPU Ablation for Paired Counterfactual Meta-Losses (TODO #14).

Pure functional test suite (zero classes; strictly <= 400 lines).
Proves that adding Paired Counterfactual Policy-Flip + Disjoint Invariance +
Mechanics Dynamics Distillation lifts unseen CF Flip Compliance by >= +20% over
pure supervised distillation while maintaining irrelevant-rule drift < 1%.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from dynareason.eval_metrics import core_parameter_sha256, kl_divergence
from dynareason.meta_combat import (
    collate_combat_batch, compute_joint_meta_loss, featurize_combat_instance,
    forward_combat_reasoner, freeze_combat_reasoner, generate_cf_triplet_sample,
    init_combat_reasoner,
)


def _gen_triplet_chunk(args):
    base_seed, count, scale, min_margin = args
    sym_cache = {}
    out = []
    for i in range(count):
        tr = generate_cf_triplet_sample(base_seed + i, scale=scale, min_margin=min_margin)
        out.append({
            "mutation_type": tr["mutation_type"],
            "base": featurize_combat_instance(tr["state"], tr["base_rs"], tr["base_oracle"], sym_cache),
            "cf": featurize_combat_instance(tr["state"], tr["cf_rs"], tr["cf_oracle"], sym_cache),
            "irr": featurize_combat_instance(tr["state"], tr["irr_rs"], tr["irr_oracle"], sym_cache),
        })
    return out


def build_cf_triplet_pool(n_triplets, base_seed, scale="3v3", workers=16, min_margin=0.0):
    w_n = max(1, min(int(workers), os.cpu_count() or 1))
    if n_triplets < 64 or w_n == 1:
        return _gen_triplet_chunk((base_seed, n_triplets, scale, float(min_margin)))
    per = (n_triplets + w_n - 1) // w_n
    jobs = []
    rem = n_triplets
    for wi in range(w_n):
        c = min(per, rem)
        if c <= 0:
            break
        jobs.append((base_seed + wi * 50000, c, scale, float(min_margin)))
        rem -= c
    pool = []
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        for chunk in ex.map(_gen_triplet_chunk, jobs):
            pool.extend(chunk)
    return pool


def test_loss_primitives_and_cf_triplet_invariants():
    pool = build_cf_triplet_pool(16, base_seed=100, scale="3v3", workers=1)
    for it in pool:
        assert it["base"]["best_idx"] != it["cf"]["best_idx"], "CF edit must flip Oracle argmax"
        assert it["base"]["best_idx"] == it["irr"]["best_idx"], "Irrelevant edit must keep argmax"
        assert float(abs(it["base"]["pi_oracle"] - it["irr"]["pi_oracle"]).max()) < 1e-6

    b_base = collate_combat_batch([x["base"] for x in pool])
    b_cf = collate_combat_batch([x["cf"] for x in pool])
    b_irr = collate_combat_batch([x["irr"] for x in pool])
    params, cfg = init_combat_reasoner("micro", seed=7, device="cpu", n_unique_layers=1)
    ob = forward_combat_reasoner(b_base, params, cfg, num_steps=2)
    oc = forward_combat_reasoner(b_cf, params, cfg, num_steps=2)
    oi = forward_combat_reasoner(b_irr, params, cfg, num_steps=2)
    loss, info = compute_joint_meta_loss(ob, b_base, out_cf=oc, batch_cf=b_cf, out_irr=oi)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in params.values() if p.grad is not None)
    assert "cf_hysteresis" in info and "disjoint_sym_kl" in info and "mech_cnt" in info
    print("[PASS] test_loss_primitives_and_cf_triplet_invariants")


def _eval_ablation_model(frozen, cfg, test_pool, device, num_steps=3):
    sha0 = core_parameter_sha256(frozen)
    n = len(test_pool)
    bsz = 128
    base_ok_all, cf_uncond_all, cf_cond_num, cf_cond_den = 0, 0, 0, 0
    dis_flips, dis_kls = 0, []
    by_mut = {}
    with torch.no_grad():
        for start in range(0, n, bsz):
            sl = test_pool[start:min(start + bsz, n)]
            bb = collate_combat_batch([x["base"] for x in sl], device=device)
            bc = collate_combat_batch([x["cf"] for x in sl], device=device)
            bi = collate_combat_batch([x["irr"] for x in sl], device=device)
            ob = forward_combat_reasoner(bb, frozen, cfg, num_steps=num_steps)
            oc = forward_combat_reasoner(bc, frozen, cfg, num_steps=num_steps)
            oi = forward_combat_reasoner(bi, frozen, cfg, num_steps=num_steps)

            pb = ob["logits"].argmax(dim=-1)
            pc = oc["logits"].argmax(dim=-1)
            pi = oi["logits"].argmax(dim=-1)
            gb = bb["best_idx"]
            gc = bc["best_idx"]

            for j, item in enumerate(sl):
                mt = item["mutation_type"]
                st = by_mut.setdefault(mt, {"n": 0, "cf_ok": 0, "cond_ok": 0, "cond_n": 0})
                st["n"] += 1
                b_hit = bool((pb[j] == gb[j]).item())
                c_hit = bool((pc[j] == gc[j]).item())
                if b_hit:
                    base_ok_all += 1
                    cf_cond_den += 1
                    st["cond_n"] += 1
                    if c_hit:
                        cf_cond_num += 1
                        st["cond_ok"] += 1
                if c_hit:
                    cf_uncond_all += 1
                    st["cf_ok"] += 1
                if bool((pi[j] != pb[j]).item()):
                    dis_flips += 1
                dis_kls.append(kl_divergence(ob["probs"][j].cpu().tolist(), oi["probs"][j].cpu().tolist()))

    assert core_parameter_sha256(frozen) == sha0, "frozen core SHA changed during eval"
    return {
        "base_top1": round(base_ok_all / max(n, 1), 4),
        "cf_flip_uncond": round(cf_uncond_all / max(n, 1), 4),
        "cf_flip_cond": round(cf_cond_num / max(cf_cond_den, 1), 4),
        "disjoint_flip_rate": round(dis_flips / max(n, 1), 4),
        "disjoint_kl_mean": round(sum(dis_kls) / max(len(dis_kls), 1), 6),
        "by_mutation": {
            k: {
                "n": v["n"],
                "cf_uncond": round(v["cf_ok"] / max(v["n"], 1), 4),
                "cf_cond": round(v["cond_ok"] / max(v["cond_n"], 1), 4),
            }
            for k, v in sorted(by_mut.items())
        },
        "parameter_sha256": sha0,
    }


def _train_variant(mode, train_pool, test_pool, device, steps=900, bsz=96, lr=1.8e-3, seed=101):
    torch.manual_seed(seed)
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    params, cfg = init_combat_reasoner("micro", seed=seed, device=device, n_unique_layers=1)
    opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=1e-4)
    n_tr = len(train_pool)
    use_cf = (mode == "paired_cf_mech")
    weights = (
        {"distill": 1.0, "cf": 1.8, "disjoint": 1.0, "mech": 0.6, "ponder": 0.005}
        if use_cf else
        {"distill": 1.0, "cf": 0.0, "disjoint": 0.0, "mech": 0.0, "ponder": 0.005}
    )

    # Pre-collate batches for fast GPU sampling
    g = torch.Generator(device="cpu").manual_seed(seed + 77)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        warm = min(1.0, step / 80.0)
        prog = max(0.0, (step - 80.0) / max(steps - 80.0, 1.0))
        cur_lr = (lr * 0.08 + 0.5 * lr * 0.92 * (1.0 + math.cos(math.pi * prog))) * warm
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idxs = torch.randint(0, n_tr, (bsz,), generator=g).tolist()
        sl = [train_pool[i] for i in idxs]
        bb = collate_combat_batch([x["base"] for x in sl], device=device)
        ob = forward_combat_reasoner(bb, params, cfg, num_steps=3)
        if use_cf:
            bc = collate_combat_batch([x["cf"] for x in sl], device=device)
            bi = collate_combat_batch([x["irr"] for x in sl], device=device)
            oc = forward_combat_reasoner(bc, params, cfg, num_steps=3)
            oi = forward_combat_reasoner(bi, params, cfg, num_steps=3)
            loss, _ = compute_joint_meta_loss(ob, bb, out_cf=oc, batch_cf=bc, out_irr=oi, weights=weights)
        else:
            loss, _ = compute_joint_meta_loss(ob, bb, weights=weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step()

    frozen = freeze_combat_reasoner(params)
    res = _eval_ablation_model(frozen, cfg, test_pool, device=device, num_steps=3)
    res["train_seconds"] = round(time.perf_counter() - t0, 2)
    res["mode"] = mode
    res["steps"] = steps
    return res


def test_paired_cf_loss_ablation_ge_20pct_gain():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t_gen = time.perf_counter()
    train_pool = build_cf_triplet_pool(2400, base_seed=20000, scale="3v3", workers=16)
    test_pool = build_cf_triplet_pool(400, base_seed=900000, scale="3v3", workers=16)
    print("  Built CF pools (train=%d, test=%d) in %.2fs" % (len(train_pool), len(test_pool), time.perf_counter() - t_gen), flush=True)

    sft_res = _train_variant("sft_only", train_pool, test_pool, device=device, steps=900, bsz=96, seed=101)
    cf_res = _train_variant("paired_cf_mech", train_pool, test_pool, device=device, steps=900, bsz=96, seed=101)

    gain_uncond = round(cf_res["cf_flip_uncond"] - sft_res["cf_flip_uncond"], 4)
    gain_cond = round(cf_res["cf_flip_cond"] - sft_res["cf_flip_cond"], 4)
    print("  SFT-Only      :", sft_res, flush=True)
    print("  PairedCF+Mech :", cf_res, flush=True)
    print("  CF Flip Gain  : uncond=+%.4f | cond=+%.4f | disjoint_drift=%.4f" % (
        gain_uncond, gain_cond, cf_res["disjoint_flip_rate"],
    ), flush=True)

    out_path = os.path.join(os.path.dirname(__file__), "meta_loss_ablation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "sft_only": sft_res, "paired_cf_mech": cf_res,
            "cf_gain_uncond": gain_uncond, "cf_gain_cond": gain_cond,
        }, f, indent=2, sort_keys=True)
        f.write("\n")

    assert max(gain_uncond, gain_cond) >= 0.20, "CF flip gain < +20%%: uncond=+%.4f cond=+%.4f" % (gain_uncond, gain_cond)
    assert cf_res["disjoint_flip_rate"] < 0.01, "disjoint drift >= 1%%: %.4f" % cf_res["disjoint_flip_rate"]
    print("[PASS] test_paired_cf_loss_ablation_ge_20pct_gain")


def run_all():
    test_loss_primitives_and_cf_triplet_invariants()
    test_paired_cf_loss_ablation_ge_20pct_gain()
    print("ALL PAIRED CF META-LOSS TESTS & ABLATION PASSED (2/2)")


if __name__ == "__main__":
    run_all()
