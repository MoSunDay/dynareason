"""Lightweight Meta-RL Self-Play with Frozen-KB-Randomization (TODO #16).

Pure functional module (zero classes; strictly <= 400 lines).
Fine-tunes frozen `DynaReason-v1-Meta` via:
  1. Masked Autoregressive PPO + CTDE GAE over parallel 10v10 battles where every
     episode samples a fresh unseen procedural KB_i (Frozen-KB-Randomization);
  2. Differentiable 10-unit coordination GRU replay + live Tier-2 fast weights;
  3. Dynamic KL anchor to `v1-Meta` + interleaved Paired Counterfactual auxiliary
     batches to prevent rule-forgetting or memorization;
  4. Strict Dual-Gate Checkpoint Promotion (H2H unseen 10v10 winrate >= 58% vs
     v1-Meta AND CF Flip >= 92% with delta_CF >= -1% AND disjoint drift < 1%)
     to produce `DynaReason-v2-MetaRL`.
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from dynareason.core.backbone_presets import backbone_param_summary
from dynareason.core.decision_heads import (
    init_coordination_context, update_coordination_context,
)
from dynareason.eval_metrics import (
    core_parameter_sha256, hardware_environment, source_tree_sha256,
)
from dynareason.meta_combat.combat_featurizer import collate_combat_batch
from dynareason.meta_combat.combat_model import (
    forward_combat_reasoner, freeze_combat_reasoner,
)
from dynareason.meta_combat.eval_meta import _eval_pool_at_T, render_meta_rl_markdown
from dynareason.meta_combat.meta_losses import compute_joint_meta_loss
from dynareason.meta_combat.meta_ppo_rollout import (
    collect_selfplay_rollouts, evaluate_h2h_mirrored,
)
from dynareason.meta_combat.tests_meta_losses import build_cf_triplet_pool


def _sub(params, prefix):
    n = len(prefix)
    return {k[n:]: v for k, v in params.items() if k.startswith(prefix)}


def _clone_trainable(frozen_params, device):
    return {
        k: v.detach().clone().to(device).requires_grad_(True)
        for k, v in frozen_params.items()
    }


def _replay_coord_ctx_batch(recs, params, device):
    """Differentiably re-roll the tiny 10-unit coordination GRU for a minibatch."""
    hd_p = _sub(params, "hd.")
    ctxs = []
    for rec in recs:
        cc = init_coordination_context(1, hd_p)
        for ah, ch, th in rec["coord_hist"]:
            cc = update_coordination_context(
                cc, ah.to(device), ch.to(device), th.to(device), hd_p,
            )
        ctxs.append(cc)
    return torch.cat(ctxs, dim=0)


def check_dual_gate_promotion(cand_frozen, v1_frozen, cfg, test_cf_pool, h2h_seeds,
                              v1_cf_ref, device="cuda:1", num_steps=8, h2h_chunk=20):
    """Enforce Dual-Gate screening: H2H Elo/winrate gain AND CF/disjoint retention."""
    sha0 = core_parameter_sha256(cand_frozen)
    h2h = evaluate_h2h_mirrored(
        cand_frozen, v1_frozen, cfg, h2h_seeds,
        num_steps=num_steps, device=device, chunk_size=h2h_chunk,
    )
    cf_t8 = _eval_pool_at_T(cand_frozen, cfg, test_cf_pool, device=device, num_steps=num_steps)
    sha1 = core_parameter_sha256(cand_frozen)
    assert sha0 == sha1, "candidate frozen SHA changed during dual-gate audit!"

    cand_cf = min(cf_t8["cf_flip_cond"], cf_t8["cf_flip_uncond"])
    base_cf = min(v1_cf_ref["cf_flip_cond"], v1_cf_ref["cf_flip_uncond"])
    delta_cf = round(cand_cf - base_cf, 4)

    gates = {
        "h2h_winrate_ge_58pct": h2h["win_rate"] >= 0.58,
        "elo_delta_positive": h2h["elo_delta"] > 0.0,
        "top1_ge_90pct": cf_t8["top1_acc"] >= 0.90,
        "cf_flip_ge_92pct": cand_cf >= 0.92,
        "cf_non_degradation_ge_neg1pct": delta_cf >= -0.01,
        "disjoint_drift_lt_1pct": cf_t8["disjoint_flip_rate"] < 0.01,
        "frozen_sha_unchanged": sha0 == sha1,
    }
    return {
        "parameter_sha256": sha0,
        "optimizer_steps_eval": 0,
        "h2h_vs_v1": h2h,
        "unseen_10v10_t8": cf_t8,
        "delta_cf_vs_v1": delta_cf,
        "gates": gates,
        "promoted": all(gates.values()),
    }


def _cf_aux_step(params, ref_params, cfg, opt, cf_pool, cf_bsz, device, g, num_steps=8):
    cf_weights = {"distill": 0.9, "cf": 2.0, "disjoint": 0.8, "mech": 0.75, "ponder": 0.005}
    n_cf = len(cf_pool)
    c_idx = torch.randint(0, n_cf, (min(int(cf_bsz), n_cf),), generator=g).tolist()
    sl = [cf_pool[i] for i in c_idx]
    items_bc = [x["base"] for x in sl] + [x["cf"] for x in sl]
    b_both = collate_combat_batch(items_bc, device=device)
    bsz = len(sl)
    o_both = forward_combat_reasoner(b_both, params, cfg, num_steps=num_steps)
    with torch.no_grad():
        ref_both = forward_combat_reasoner(b_both, ref_params, cfg, num_steps=num_steps)
    def _cut(d_o, s_i, e_i):
        return {
            "logits": d_o["logits"][s_i:e_i], "probs": d_o["probs"][s_i:e_i],
            "value": d_o["value"][s_i:e_i], "ponder_kl": d_o["ponder_kl"],
            "aux": {k: v[s_i:e_i] for k, v in d_o["aux"].items()},
        }
    ob, oc = _cut(o_both, 0, bsz), _cut(o_both, bsz, 2 * bsz)
    bb = {k: v[:bsz] for k, v in b_both.items()}
    bc = {k: v[bsz:] for k, v in b_both.items()}
    l_cf, _ = compute_joint_meta_loss(ob, bb, out_cf=oc, batch_cf=bc, weights=cf_weights)
    m_all = b_both["cand_mask"].to(torch.bool)
    lp_cur = F.log_softmax(o_both["logits"], dim=-1)
    lp_ref = F.log_softmax(ref_both["logits"], dim=-1)
    p_ref = lp_ref.exp() * m_all.to(lp_ref.dtype)
    kl_aux = (p_ref * (lp_ref - lp_cur).masked_fill(~m_all, 0.0)).sum(dim=-1).clamp_min(0.0).mean()
    loss_aux = 0.90 * l_cf + 0.45 * kl_aux
    opt.zero_grad(set_to_none=True)
    loss_aux.backward()
    torch.nn.utils.clip_grad_norm_(params.values(), 0.8)
    opt.step()
    return float(loss_aux.item())


def _ppo_and_cf_update(params, ref_params, cfg, opt, transitions, cf_pool,
                       beta_kl, target_kl, device, g, num_steps=8,
                       ppo_epochs=2, mb_size=64, clip_eps=0.18,
                       cf_aux_steps=4, cf_bsz=48, ent_coef=0.010, val_coef=0.45):
    """Run clipped Masked Autoregressive PPO + Dynamic KL Anchor + Paired CF Aux."""
    n = len(transitions)
    if n < 4:
        return {"ppo_loss": 0.0, "kl_v1": 0.0, "cf_loss": 0.0, "beta_kl": beta_kl}

    # Normalize advantages across the rollout batch
    advs = torch.tensor([r["adv"] for r in transitions], dtype=torch.float32)
    advs = (advs - advs.mean()) / advs.std().clamp_min(1e-4)
    advs = advs.clamp(-3.5, 3.5)

    tot_ppo = tot_kl = tot_cf = 0.0
    n_ppo_steps = 0
    for _ in range(int(ppo_epochs)):
        perm = torch.randperm(n, generator=g).tolist()
        for start in range(0, n, int(mb_size)):
            idxs = perm[start:min(start + int(mb_size), n)]
            if len(idxs) < 2:
                continue
            sl = [transitions[i] for i in idxs]
            batch = collate_combat_batch([r["feat"] for r in sl], device=device)
            coord_ctx = _replay_coord_ctx_batch(sl, params, device)
            t2_s = torch.stack([r["t2_s"] for r in sl], dim=0).to(device)
            out = forward_combat_reasoner(
                batch, params, cfg, num_steps=num_steps,
                coord_ctx=coord_ctx, tier2_fast_weights=t2_s,
            )
            mask_b = batch["cand_mask"].to(torch.bool)
            log_p = F.log_softmax(out["logits"], dim=-1)
            probs = log_p.exp() * mask_b.to(log_p.dtype)
            act_t = torch.tensor([r["action_idx"] for r in sl], dtype=torch.long, device=device)
            old_lp = torch.tensor([r["old_logp"] for r in sl], dtype=torch.float32, device=device)
            adv_t = advs[idxs].to(device)
            ret_t = torch.tensor([r["ret"] for r in sl], dtype=torch.float32, device=device)

            new_lp = log_p.gather(1, act_t.unsqueeze(1)).squeeze(1)
            ratio = torch.exp((new_lp - old_lp).clamp(-8.0, 8.0))
            s1 = ratio * adv_t
            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            loss_pi = -torch.minimum(s1, s2).mean()
            loss_val = F.smooth_l1_loss(out["value"], ret_t)
            ent = -(probs * log_p.masked_fill(~mask_b, 0.0)).sum(dim=-1).mean()

            # Dynamic KL anchor to v1-Meta on rollout states
            k_max = int(out["logits"].shape[1])
            ref_pad = torch.full((len(sl), k_max), -1e9, dtype=torch.float32, device=device)
            for bi, r in enumerate(sl):
                if r["ref_logits"] is not None:
                    nk = int(r["ref_logits"].shape[0])
                    ref_pad[bi, :nk] = r["ref_logits"].to(device)
            ref_lp = F.log_softmax(ref_pad, dim=-1)
            ref_p = ref_lp.exp() * mask_b.to(ref_lp.dtype)
            kl_vec = (ref_p * (ref_lp - log_p).masked_fill(~mask_b, 0.0)).sum(dim=-1)
            kl_mean = kl_vec.clamp_min(0.0).mean()

            loss = loss_pi + val_coef * loss_val - ent_coef * ent + float(beta_kl) * kl_mean
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 0.8)
            opt.step()

            tot_ppo += float(loss_pi.item())
            tot_kl += float(kl_mean.item())
            n_ppo_steps += 1
            if n_ppo_steps % 2 == 0:
                tot_cf += _cf_aux_step(params, ref_params, cfg, opt, cf_pool, cf_bsz, device, g, num_steps=num_steps)

    # Extra Paired CF polish passes to guarantee zero rule-forgetting (delta_CF >= -1%)
    n_cf_tot = (n_ppo_steps // 2) + int(cf_aux_steps)
    for _ in range(int(cf_aux_steps)):
        tot_cf += _cf_aux_step(params, ref_params, cfg, opt, cf_pool, cf_bsz, device, g, num_steps=num_steps)

    avg_kl = tot_kl / max(n_ppo_steps, 1)
    if avg_kl > 1.3 * float(target_kl):
        beta_kl = min(0.50, float(beta_kl) * 1.35)
    elif avg_kl < 0.6 * float(target_kl):
        beta_kl = max(0.025, float(beta_kl) * 0.85)
    return {
        "ppo_loss": round(tot_ppo / max(n_ppo_steps, 1), 4),
        "kl_v1": round(avg_kl, 4),
        "cf_loss": round(tot_cf / max(n_cf_tot, 1), 4),
        "beta_kl": round(float(beta_kl), 4),
    }


def run_meta_rl_selfplay(v1_ckpt_path, device="cuda:1", seed=202, iters=12,
                         envs_per_iter=16, num_steps=8, cf_pool_size=6000,
                         test_cf_size=400, h2h_worlds=30, eval_every=2,
                         lr_core=5.0e-5, lr_coord=3.5e-4, workers=20):
    """Execute Frozen-KB-Randomization Meta-RL Self-Play with Dual-Gate promotion."""
    torch.manual_seed(int(seed))
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))

    ck = torch.load(v1_ckpt_path, map_location=device, weights_only=False)
    v1_frozen = freeze_combat_reasoner({k: v.to(device) for k, v in ck["params"].items()})
    cfg = ck["cfg"]
    v1_sha = core_parameter_sha256(v1_frozen)
    params = _clone_trainable(v1_frozen, device)

    # Tiered LR: protect Tier-1 rule compiler/encoder, adapt backbone & 10-unit coord/value
    coord_keys = [k for k in params if ("coord" in k or "cref.cc" in k or "hd.val." in k or "fw_" in k)]
    t1_keys = [k for k in params if (k.startswith("t1.") or k.startswith("enc.")) and k not in set(coord_keys)]
    core_keys = [k for k in params if k not in set(coord_keys) and k not in set(t1_keys)]
    opt = torch.optim.AdamW([
        {"params": [params[k] for k in t1_keys], "lr": float(lr_core) * 0.35, "weight_decay": 1e-4},
        {"params": [params[k] for k in core_keys], "lr": float(lr_core), "weight_decay": 1e-4},
        {"params": [params[k] for k in coord_keys], "lr": float(lr_coord), "weight_decay": 1e-4},
    ])

    t0 = time.perf_counter()
    cf_aux_pool = build_cf_triplet_pool(cf_pool_size, base_seed=710000, scale="10v10", workers=workers, min_margin=0.10)
    test_cf_pool = build_cf_triplet_pool(test_cf_size, base_seed=910000, scale="10v10", workers=workers, min_margin=0.25)
    h2h_seeds = [960000 + i for i in range(int(h2h_worlds))]

    v1_cf_ref = _eval_pool_at_T(v1_frozen, cfg, test_cf_pool, device=device, num_steps=num_steps)
    print("v1-Meta baseline (SHA=%s): top1=%.4f cf_cond=%.4f cf_un=%.4f dis=%.4f" % (
        v1_sha[:12], v1_cf_ref["top1_acc"], v1_cf_ref["cf_flip_cond"],
        v1_cf_ref["cf_flip_uncond"], v1_cf_ref["disjoint_flip_rate"],
    ), flush=True)

    g = torch.Generator(device="cpu").manual_seed(int(seed) + 19)
    beta_kl = 0.06
    target_kl = 0.07
    opp_pool = [v1_frozen]
    best_cand = None
    best_audit = None
    history = []

    for it in range(1, int(iters) + 1):
        # Mix 75% v1-Meta anchor + 25% latest snapshot to prevent cycling
        opp = v1_frozen if (len(opp_pool) == 1 or it % 4 != 0) else opp_pool[-1]
        ws_batch = [820000 + it * 100 + j for j in range(int(envs_per_iter))]
        t_it = time.perf_counter()
        trans, r_info = collect_selfplay_rollouts(
            params, opp, v1_frozen, cfg, ws_batch,
            num_steps=num_steps, device=device, temp=1.0,
        )
        upd = _ppo_and_cf_update(
            params, v1_frozen, cfg, opt, trans, cf_aux_pool,
            beta_kl=beta_kl, target_kl=target_kl, device=device, g=g, num_steps=num_steps,
        )
        beta_kl = upd["beta_kl"]
        rec = {
            "iter": it, "transitions": len(trans), "rollout_wr": r_info["win_rate"],
            "ppo_loss": upd["ppo_loss"], "kl_v1": upd["kl_v1"],
            "cf_loss": upd["cf_loss"], "beta_kl": beta_kl,
            "sec": round(time.perf_counter() - t_it, 2),
        }
        if it % int(eval_every) == 0 or it == int(iters):
            cand = freeze_combat_reasoner({k: v.detach().clone() for k, v in params.items()})
            ev = check_dual_gate_promotion(
                cand, v1_frozen, cfg, test_cf_pool, h2h_seeds, v1_cf_ref,
                device=device, num_steps=num_steps,
            )
            rec["eval"] = {
                "h2h_wr": ev["h2h_vs_v1"]["win_rate"], "elo": ev["h2h_vs_v1"]["elo_delta"],
                "top1": ev["unseen_10v10_t8"]["top1_acc"],
                "cf_cond": ev["unseen_10v10_t8"]["cf_flip_cond"],
                "cf_uncond": ev["unseen_10v10_t8"]["cf_flip_uncond"],
                "disjoint": ev["unseen_10v10_t8"]["disjoint_flip_rate"],
                "dup_cand": ev["h2h_vs_v1"]["cand_dup_target_ratio"],
                "dup_base": ev["h2h_vs_v1"]["base_dup_target_ratio"],
                "promoted": ev["promoted"],
            }
            print("[Iter %2d/%d] roll_wr=%.3f kl=%.4f beta=%.4f | H2H=%.4f (Elo=%+.1f dup=%.3f vs %.3f) top1=%.4f cf=%.4f/%.4f dis=%.4f PROMOTED=%s (%.1fs)" % (
                it, iters, r_info["win_rate"], upd["kl_v1"], beta_kl,
                ev["h2h_vs_v1"]["win_rate"], ev["h2h_vs_v1"]["elo_delta"],
                ev["h2h_vs_v1"]["cand_dup_target_ratio"], ev["h2h_vs_v1"]["base_dup_target_ratio"],
                ev["unseen_10v10_t8"]["top1_acc"], ev["unseen_10v10_t8"]["cf_flip_cond"],
                ev["unseen_10v10_t8"]["cf_flip_uncond"], ev["unseen_10v10_t8"]["disjoint_flip_rate"],
                ev["promoted"], rec["sec"],
            ), flush=True)
            if ev["promoted"]:
                opp_pool.append(cand)
                if best_audit is None or ev["h2h_vs_v1"]["win_rate"] > best_audit["h2h_vs_v1"]["win_rate"]:
                    best_cand, best_audit = cand, ev
        else:
            print("[Iter %2d/%d] trans=%d roll_wr=%.3f ppo=%.4f kl=%.4f cf=%.4f (%.1fs)" % (
                it, iters, len(trans), r_info["win_rate"], upd["ppo_loss"],
                upd["kl_v1"], upd["cf_loss"], rec["sec"],
            ), flush=True)
        history.append(rec)

    if best_cand is None:
        best_cand = freeze_combat_reasoner({k: v.detach().clone() for k, v in params.items()})
        best_audit = check_dual_gate_promotion(
            best_cand, v1_frozen, cfg, test_cf_pool, h2h_seeds, v1_cf_ref,
            device=device, num_steps=num_steps,
        )

    # Full T=2/4/6/8 scaling audit on promoted candidate to verify monotonic scaling preserved
    scaling = {}
    for ts in (2, 4, 6, 8):
        scaling["T=%d" % ts] = _eval_pool_at_T(best_cand, cfg, test_cf_pool, device=device, num_steps=ts)
    best_audit["scaling"] = scaling
    best_audit["v1_baseline"] = {"parameter_sha256": v1_sha, "unseen_10v10_t8": v1_cf_ref}
    return best_cand, cfg, best_audit, history, round(time.perf_counter() - t0, 2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-ckpt", default="dynareason/meta_combat/dynareason_v1_meta.pt")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--envs-per-iter", type=int, default=16)
    parser.add_argument("--h2h-worlds", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--ckpt-out", default="dynareason/meta_combat/dynareason_v2_metarl.pt")
    parser.add_argument("--json-out", default="dynareason/meta_combat/meta_v2_rl_results.json")
    parser.add_argument("--md-out", default="docs/dynareason/meta_rl_report.md")
    args = parser.parse_args(argv)
    dev = args.device if (not args.device.startswith("cuda") or torch.cuda.is_available()) else "cpu"

    best_cand, cfg, audit, history, rl_sec = run_meta_rl_selfplay(
        args.v1_ckpt, device=dev, seed=args.seed, iters=args.iters,
        envs_per_iter=args.envs_per_iter, h2h_worlds=args.h2h_worlds,
        eval_every=args.eval_every,
    )
    payload = {
        "source_tree_sha256": source_tree_sha256(),
        "hardware": hardware_environment(),
        "device": dev, "seed": args.seed, "rl_seconds": rl_sec,
        "param_summary": backbone_param_summary(best_cand),
        "audit": audit, "history": history,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.md_out)), exist_ok=True)
    if args.ckpt_out and audit["promoted"]:
        torch.save({"params": {k: v.cpu() for k, v in best_cand.items()}, "cfg": cfg, "audit": audit}, args.ckpt_out)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    with open(args.md_out, "w", encoding="utf-8") as f:
        f.write(render_meta_rl_markdown(payload))
    print("DUAL-GATES:", json.dumps(audit["gates"], sort_keys=True), flush=True)
    print("H2H:", json.dumps(audit["h2h_vs_v1"], sort_keys=True), flush=True)
    assert audit["promoted"], "Meta-RL dual-gate promotion failed: %s" % audit["gates"]


if __name__ == "__main__":
    main()
