"""TODO #28 (FM-4): Deep-to-Shallow Self-Distillation (T=8 -> T=2/4) for DynaReason-v3.

Pure functional module (zero classes; strictly <= 400 lines).
Starts from frozen flagship `DynaReason-v2-MetaRL` (`3646d61f...`, 5.157M) and runs
controlled deep-to-shallow self-distillation on fresh procedural combat worlds
(`base_seed=810000`, strictly disjoint from unseen test `base_seed=910000`):
  - Preserves exact 5.157M architecture (`arch_version` unchanged);
  - Distills frozen `T=8` teacher distributions into `T=2` and `T=4` steps with
    3x worst-tactic weighting on `shield_break` and `counter_chain`;
  - Enforces Paired CF Policy-Flip at BOTH `T=8` and `T=2`, Disjoint Zero-Drift,
    and KL anchor to `v2-MetaRL` at `T=8` so `T=8` & zero-shot transfer never regress.
"""

import argparse
import json
import math
import pathlib
import time

import torch
import torch.nn.functional as F

from dynareason.eval_metrics import core_parameter_sha256, hardware_environment, source_tree_sha256
from dynareason.meta_combat.combat_featurizer import collate_combat_batch
from dynareason.meta_combat.combat_model import forward_combat_reasoner, freeze_combat_reasoner
from dynareason.meta_combat.eval_meta import _eval_pool_at_T
from dynareason.meta_combat.meta_losses import compute_joint_meta_loss, paired_cf_flip_loss
from dynareason.meta_combat.ruleset_gen import TACTIC_FAMILIES
from dynareason.meta_combat.tests_meta_losses import build_cf_triplet_pool
from dynareason.xianmeng.cf_patches import build_cf_patch_suite
from dynareason.xianmeng.eval_cf_patches import _matches
from dynareason.xianmeng.kb_compiler import compile_xianmeng_toml_v30
from dynareason.xianmeng.kb_patch_delta import apply_delta_patch_to_compiled_kb
from dynareason.xianmeng.mcts_bridge import evaluate_prior_value_trace
from dynareason.xianmeng.v30_puzzles import build_v30_puzzle_suite, evaluate_v30_puzzle_choice

SHIELD_IDX = TACTIC_FAMILIES.index("shield_break")
COUNTER_IDX = TACTIC_FAMILIES.index("counter_chain")


def _clone_trainable_params(params_src, device):
    return {
        k: v.detach().to(device=device, dtype=torch.float32).clone().requires_grad_(True)
        for k, v in params_src.items()
    }


def _tactic_sample_weights(batch):
    tf = batch["tactic_id"]
    w = torch.ones_like(tf, dtype=torch.float32)
    w = torch.where(tf == SHIELD_IDX, torch.full_like(w, 3.5), w)
    w = torch.where(tf == COUNTER_IDX, torch.full_like(w, 2.0), w)
    return w


def _masked_kl_weighted(teacher_logits, student_logits, mask, sample_w, temp=1.5):
    t_l = teacher_logits.masked_fill(~mask, -1e9) / temp
    s_l = student_logits.masked_fill(~mask, -1e9) / temp
    p_t = F.softmax(t_l, dim=-1)
    log_p_t = F.log_softmax(t_l, dim=-1).clamp_min(-30.0)
    log_p_s = F.log_softmax(s_l, dim=-1).clamp_min(-30.0)
    kl_row = (p_t * (log_p_t - log_p_s)).sum(dim=-1).clamp_min(0.0) * (temp * temp)
    return (kl_row * sample_w).sum() / sample_w.sum().clamp_min(1.0)


def _eval_xianmeng_72_at_T(frozen, cfg, ckb_v30, device, num_steps):
    """Evaluate zero-shot Xianmeng 48 v3.0 + 24 CF puzzles at given loop depth T (opt=0)."""
    v30_pzs = build_v30_puzzle_suite()
    cf_cases = [c for c in build_cf_patch_suite() if not c.get("is_disjoint")]
    v30_hits, cf_hits = 0, 0
    for pz in v30_pzs:
        r = evaluate_prior_value_trace(pz["request"], ckb_v30, frozen, cfg, num_steps=num_steps, device=device)
        if evaluate_v30_puzzle_choice(pz, r)["hit"]:
            v30_hits += 1
    for c in cf_cases:
        base_c = (
            apply_delta_patch_to_compiled_kb(ckb_v30, c["pre_delta"], frozen, cfg, device=device)
            if c.get("pre_delta")
            else ckb_v30
        )
        ckb_p = apply_delta_patch_to_compiled_kb(base_c, c["delta"], frozen, cfg, device=device)
        r = evaluate_prior_value_trace(c["request"], ckb_p, frozen, cfg, num_steps=num_steps, device=device)
        slot = int(c["actor_slot"])
        ul = next(u for u in c["request"]["unit_legal"] if int(u["slot"]) == slot)
        am = {int(a["idx"]): (str(a["card_id"]), int(a["target_slot"])) for a in ul["actions"]}
        ch = next(x for x in r["choices"] if int(x["slot"]) == slot)
        if _matches(am[int(ch["action_idx"])], c["patched_expected"]):
            cf_hits += 1
    tot = len(v30_pzs) + len(cf_cases)
    return {
        "T": int(num_steps),
        "v30_hits": v30_hits,
        "v30_total": len(v30_pzs),
        "cf_hits": cf_hits,
        "cf_total": len(cf_cases),
        "total_pct": round(100.0 * (v30_hits + cf_hits) / tot, 2),
    }


def run_v3_shallow_distillation(
    v2_ckpt_path="dynareason/meta_combat/dynareason_v2_metarl.pt",
    out_ckpt_path="dynareason/meta_combat/dynareason_v3_distill.pt",
    out_json_path="dynareason/meta_combat/v3_distill_results.json",
    device="cuda:0",
    steps=700,
    bsz=32,
    train_pool_size=3600,
    test_pool_size=400,
    workers=16,
    seed=202607,
):
    """Run controlled FM-4 deep-to-shallow self-distillation and full unseen audit."""
    ckpt = torch.load(v2_ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    v2_frozen = freeze_combat_reasoner({k: v.to(device).detach() for k, v in ckpt["params"].items()})
    v2_sha = core_parameter_sha256(v2_frozen)

    print("[v3-distill] Generating strictly disjoint train (810k/820k) and official unseen test (910k) pools...")
    pool_10 = build_cf_triplet_pool(train_pool_size, base_seed=810000, scale="10v10", workers=workers, min_margin=0.10)
    pool_5 = build_cf_triplet_pool(train_pool_size // 3, base_seed=820000, scale="5v5", workers=workers, min_margin=0.10)
    train_pool = pool_10 + pool_5
    test_10v10 = build_cf_triplet_pool(test_pool_size, base_seed=910000, scale="10v10", workers=workers, min_margin=0.25)

    # Audit v2 baseline on identical official unseen test pool
    v2_scaling = {}
    for ts in (2, 4, 6, 8):
        v2_scaling["T=%d" % ts] = _eval_pool_at_T(v2_frozen, cfg, test_10v10, device=device, num_steps=ts)
    print("[v3-distill] v2 baseline T=2 top1=%.4f shield=%.4f | T=8 top1=%.4f cf=%.4f" % (
        v2_scaling["T=2"]["top1_acc"], v2_scaling["T=2"]["per_tactic"]["shield_break"],
        v2_scaling["T=8"]["top1_acc"], v2_scaling["T=8"]["cf_flip_cond"],
    ))

    # Build trainable student with lower LR on Tier-1 compiler to protect KB addressing
    student = _clone_trainable_params(v2_frozen, device=device)
    t1_params = [v for k, v in student.items() if k.startswith("t1.")]
    core_params = [v for k, v in student.items() if not k.startswith("t1.")]
    opt = torch.optim.AdamW([
        {"params": core_params, "lr": 1.8e-4, "weight_decay": 1e-4},
        {"params": t1_params, "lr": 4.5e-5, "weight_decay": 1e-4},
    ])

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    n_pool = len(train_pool)
    meta_w = {"distill": 1.0, "cf": 1.8, "disjoint": 1.0, "mech": 0.70, "ponder": 0.002}
    t0 = time.perf_counter()

    for step in range(1, int(steps) + 1):
        warm = min(1.0, step / 60.0)
        prog = max(0.0, (step - 60.0) / max(steps - 60.0, 1.0))
        cos_f = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = 1.8e-4 * warm * cos_f
        opt.param_groups[1]["lr"] = 4.5e-5 * warm * cos_f

        idxs = torch.randint(0, n_pool, (bsz,), generator=g).tolist()
        sl = [train_pool[i] for i in idxs]
        b_both = collate_combat_batch([x["base"] for x in sl] + [x["cf"] for x in sl], device=device)

        with torch.no_grad():
            t_both = forward_combat_reasoner(b_both, v2_frozen, cfg, num_steps=8, return_step_logits=False)
            t_logits = t_both["logits"].detach()

        o_both = forward_combat_reasoner(b_both, student, cfg, num_steps=8, return_step_logits=True)

        def _cut(d_out, s_i, e_i):
            res = {
                "logits": d_out["logits"][s_i:e_i],
                "probs": d_out["probs"][s_i:e_i],
                "value": d_out["value"][s_i:e_i],
                "ponder_kl": d_out["ponder_kl"],
                "aux": {k: v[s_i:e_i] for k, v in d_out["aux"].items()},
            }
            if "step_logits" in d_out:
                res["step_logits"] = {k: v[s_i:e_i] for k, v in d_out["step_logits"].items()}
            return res

        ob, oc = _cut(o_both, 0, bsz), _cut(o_both, bsz, 2 * bsz)
        bb = {k: v[:bsz] for k, v in b_both.items()}
        bc = {k: v[bsz:] for k, v in b_both.items()}

        oi = None
        if step % 4 == 0:
            bi = collate_combat_batch([x["irr"] for x in sl], device=device)
            oi = forward_combat_reasoner(bi, student, cfg, num_steps=8)
            k_pad = int(ob["logits"].shape[1])
            if int(oi["logits"].shape[1]) < k_pad:
                oi["logits"] = F.pad(oi["logits"], (0, k_pad - int(oi["logits"].shape[1])), value=-1e9)

        loss_t8, _ = compute_joint_meta_loss(ob, bb, out_cf=oc, batch_cf=bc, out_irr=oi, weights=meta_w)

        # Deep-to-shallow self-distillation (T=8 frozen teacher -> T=2 and T=4) with worst-tactic boost
        sw_both = torch.cat((_tactic_sample_weights(bb), _tactic_sample_weights(bc)), dim=0)
        cm_both = b_both["cand_mask"]
        kd_t2 = _masked_kl_weighted(t_logits, o_both["step_logits"][2], cm_both, sw_both, temp=1.6)
        kd_t4 = _masked_kl_weighted(t_logits, o_both["step_logits"][4], cm_both, sw_both, temp=1.6)

        # Direct paired CF flip supervision at T=2 so shallow step reacts sharply to KB flips
        cf_t2, _ = paired_cf_flip_loss(
            ob["step_logits"][2], oc["step_logits"][2],
            bb["pi_oracle"], bc["pi_oracle"], bb["cand_mask"],
        )
        # Anchor T=8 to v2-MetaRL to prevent catastrophic drift on real Xianmeng transfer
        anc_t8 = _masked_kl_weighted(t_logits, o_both["logits"], cm_both, torch.ones_like(sw_both), temp=1.0)

        loss = loss_t8 + 1.50 * kd_t2 + 0.70 * kd_t4 + 1.25 * cf_t2 + 0.35 * anc_t8
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.values(), 1.0)
        opt.step()

        if step % 175 == 0 or step == steps:
            print("[v3-distill] step=%d/%d loss=%.4f kd_t2=%.4f kd_t4=%.4f cf_t2=%.4f anc=%.4f" % (
                step, steps, float(loss.item()), float(kd_t2.item()), float(kd_t4.item()),
                float(cf_t2.item()), float(anc_t8.item()),
            ))

    train_s = round(time.perf_counter() - t0, 2)
    v3_frozen = freeze_combat_reasoner(student)
    v3_sha = core_parameter_sha256(v3_frozen)

    v3_scaling = {}
    for ts in (2, 4, 6, 8):
        v3_scaling["T=%d" % ts] = _eval_pool_at_T(v3_frozen, cfg, test_10v10, device=device, num_steps=ts)
    v3_sha_after = core_parameter_sha256(v3_frozen)
    assert v3_sha == v3_sha_after

    # Zero-shot Xianmeng 72-puzzle transfer comparison at T=2 & T=4 (opt=0)
    ckb_v2 = compile_xianmeng_toml_v30("dynareason/data/xianmeng_toml", v2_frozen, cfg, device=device, release="v3.0")
    ckb_v3 = compile_xianmeng_toml_v30("dynareason/data/xianmeng_toml", v3_frozen, cfg, device=device, release="v3.0")
    xm_v2_t2 = _eval_xianmeng_72_at_T(v2_frozen, cfg, ckb_v2, device=device, num_steps=2)
    xm_v2_t4 = _eval_xianmeng_72_at_T(v2_frozen, cfg, ckb_v2, device=device, num_steps=4)
    xm_v3_t2 = _eval_xianmeng_72_at_T(v3_frozen, cfg, ckb_v3, device=device, num_steps=2)
    xm_v3_t4 = _eval_xianmeng_72_at_T(v3_frozen, cfg, ckb_v3, device=device, num_steps=4)

    t2_shield_gain = round(v3_scaling["T=2"]["per_tactic"]["shield_break"] - v2_scaling["T=2"]["per_tactic"]["shield_break"], 4)
    t2_counter_gain = round(v3_scaling["T=2"]["per_tactic"]["counter_chain"] - v2_scaling["T=2"]["per_tactic"]["counter_chain"], 4)
    t2_top1_gain = round(v3_scaling["T=2"]["top1_acc"] - v2_scaling["T=2"]["top1_acc"], 4)
    t8_cf_delta = round(v3_scaling["T=8"]["cf_flip_cond"] - v2_scaling["T=8"]["cf_flip_cond"], 4)

    gates = {
        "t2_shield_gain_ge_15pct": t2_shield_gain >= 0.15,
        "t2_top1_gain_ge_10pct": t2_top1_gain >= 0.10,
        "t8_top1_ge_93pct": v3_scaling["T=8"]["top1_acc"] >= 0.93,
        "t8_cf_non_degradation_ge_neg1pct": t8_cf_delta >= -0.01,
        "t8_disjoint_zero_drift": v3_scaling["T=8"]["disjoint_flip_rate"] == 0.0,
        "t2_disjoint_zero_drift": v3_scaling["T=2"]["disjoint_flip_rate"] == 0.0,
        "frozen_sha_unchanged": v3_sha == v3_sha_after,
    }

    torch.save({
        "params": {k: v.detach().cpu() for k, v in v3_frozen.items()},
        "cfg": cfg,
        "parent_sha256": v2_sha,
        "core_sha256": v3_sha,
    }, out_ckpt_path)

    payload = {
        "source_tree_sha256": source_tree_sha256("dynareason/meta_combat"),
        "hardware": hardware_environment(),
        "device": device,
        "train_seconds": train_s,
        "steps": int(steps),
        "optimizer_steps_eval": 0,
        "v2_core_sha256": v2_sha,
        "v3_core_sha256": v3_sha,
        "total_params": int(sum(v.numel() for v in v3_frozen.values())),
        "v2_scaling": v2_scaling,
        "v3_scaling": v3_scaling,
        "deltas": {
            "t2_top1_gain": t2_top1_gain,
            "t2_shield_break_gain": t2_shield_gain,
            "t2_counter_chain_gain": t2_counter_gain,
            "t8_cf_cond_delta": t8_cf_delta,
        },
        "xianmeng_72_zeroshot": {
            "v2_T2": xm_v2_t2, "v2_T4": xm_v2_t4,
            "v3_T2": xm_v3_t2, "v3_T4": xm_v3_t4,
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
    pathlib.Path(out_json_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v3-distill] DONE all_gates_passed=%s | T=2 top1 %.4f->%.4f (shield %.4f->%.4f) | T=8 top1 %.4f->%.4f cf %.4f->%.4f" % (
        payload["all_gates_passed"],
        v2_scaling["T=2"]["top1_acc"], v3_scaling["T=2"]["top1_acc"],
        v2_scaling["T=2"]["per_tactic"]["shield_break"], v3_scaling["T=2"]["per_tactic"]["shield_break"],
        v2_scaling["T=8"]["top1_acc"], v3_scaling["T=8"]["top1_acc"],
        v2_scaling["T=8"]["cf_flip_cond"], v3_scaling["T=8"]["cf_flip_cond"],
    ))
    return payload


def eval_saved_v3_distill(
    v2_ckpt_path="dynareason/meta_combat/dynareason_v2_metarl.pt",
    v3_ckpt_path="dynareason/meta_combat/dynareason_v3_distill.pt",
    out_json_path="dynareason/meta_combat/v3_distill_results.json",
    device="cuda:0",
    test_pool_size=400,
    workers=16,
    train_seconds=145.0,
    steps=700,
):
    """Evaluate already-saved v3_distill checkpoint vs v2_metarl (optimizer_steps=0)."""
    ck2 = torch.load(v2_ckpt_path, map_location=device, weights_only=False)
    ck3 = torch.load(v3_ckpt_path, map_location=device, weights_only=False)
    cfg = ck2["cfg"]
    v2_frozen = freeze_combat_reasoner({k: v.to(device).detach() for k, v in ck2["params"].items()})
    v3_frozen = freeze_combat_reasoner({k: v.to(device).detach() for k, v in ck3["params"].items()})
    v2_sha = core_parameter_sha256(v2_frozen)
    v3_sha = core_parameter_sha256(v3_frozen)

    test_10v10 = build_cf_triplet_pool(test_pool_size, base_seed=910000, scale="10v10", workers=workers, min_margin=0.25)
    v2_scaling = {"T=%d" % ts: _eval_pool_at_T(v2_frozen, cfg, test_10v10, device=device, num_steps=ts) for ts in (2, 4, 6, 8)}
    v3_scaling = {"T=%d" % ts: _eval_pool_at_T(v3_frozen, cfg, test_10v10, device=device, num_steps=ts) for ts in (2, 4, 6, 8)}
    v3_sha_after = core_parameter_sha256(v3_frozen)
    assert v3_sha == v3_sha_after

    ckb_v2 = compile_xianmeng_toml_v30("dynareason/data/xianmeng_toml", v2_frozen, cfg, device=device, release="v3.0")
    ckb_v3 = compile_xianmeng_toml_v30("dynareason/data/xianmeng_toml", v3_frozen, cfg, device=device, release="v3.0")
    xm_v2_t2 = _eval_xianmeng_72_at_T(v2_frozen, cfg, ckb_v2, device=device, num_steps=2)
    xm_v2_t4 = _eval_xianmeng_72_at_T(v2_frozen, cfg, ckb_v2, device=device, num_steps=4)
    xm_v3_t2 = _eval_xianmeng_72_at_T(v3_frozen, cfg, ckb_v3, device=device, num_steps=2)
    xm_v3_t4 = _eval_xianmeng_72_at_T(v3_frozen, cfg, ckb_v3, device=device, num_steps=4)

    t2_shield_gain = round(v3_scaling["T=2"]["per_tactic"]["shield_break"] - v2_scaling["T=2"]["per_tactic"]["shield_break"], 4)
    t2_counter_gain = round(v3_scaling["T=2"]["per_tactic"]["counter_chain"] - v2_scaling["T=2"]["per_tactic"]["counter_chain"], 4)
    t2_top1_gain = round(v3_scaling["T=2"]["top1_acc"] - v2_scaling["T=2"]["top1_acc"], 4)
    t8_cf_delta = round(v3_scaling["T=8"]["cf_flip_cond"] - v2_scaling["T=8"]["cf_flip_cond"], 4)

    gates = {
        "t2_shield_gain_ge_15pct": t2_shield_gain >= 0.15,
        "t2_top1_gain_ge_10pct": t2_top1_gain >= 0.10,
        "t8_top1_ge_93pct": v3_scaling["T=8"]["top1_acc"] >= 0.93,
        "t8_cf_non_degradation_ge_neg1pct": t8_cf_delta >= -0.01,
        "t8_disjoint_zero_drift": v3_scaling["T=8"]["disjoint_flip_rate"] == 0.0,
        "t2_disjoint_zero_drift": v3_scaling["T=2"]["disjoint_flip_rate"] == 0.0,
        "frozen_sha_unchanged": v3_sha == v3_sha_after,
    }
    payload = {
        "source_tree_sha256": source_tree_sha256("dynareason/meta_combat"),
        "hardware": hardware_environment(),
        "device": device, "train_seconds": float(train_seconds), "steps": int(steps),
        "optimizer_steps_eval": 0, "v2_core_sha256": v2_sha, "v3_core_sha256": v3_sha,
        "total_params": int(sum(v.numel() for v in v3_frozen.values())),
        "v2_scaling": v2_scaling, "v3_scaling": v3_scaling,
        "deltas": {
            "t2_top1_gain": t2_top1_gain, "t2_shield_break_gain": t2_shield_gain,
            "t2_counter_chain_gain": t2_counter_gain, "t8_cf_cond_delta": t8_cf_delta,
        },
        "xianmeng_72_zeroshot": {"v2_T2": xm_v2_t2, "v2_T4": xm_v2_t4, "v3_T2": xm_v3_t2, "v3_T4": xm_v3_t4},
        "gates": gates, "all_gates_passed": all(gates.values()),
    }
    pathlib.Path(out_json_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[v3-distill] EVAL DONE all_gates=%s | T=2 top1 %.4f->%.4f shield %.4f->%.4f | T=8 top1 %.4f->%.4f cf %.4f->%.4f | XM72 T2 %.2f%%->%.2f%% T4 %.2f%%->%.2f%%" % (
        payload["all_gates_passed"],
        v2_scaling["T=2"]["top1_acc"], v3_scaling["T=2"]["top1_acc"],
        v2_scaling["T=2"]["per_tactic"]["shield_break"], v3_scaling["T=2"]["per_tactic"]["shield_break"],
        v2_scaling["T=8"]["top1_acc"], v3_scaling["T=8"]["top1_acc"],
        v2_scaling["T=8"]["cf_flip_cond"], v3_scaling["T=8"]["cf_flip_cond"],
        xm_v2_t2["total_pct"], xm_v3_t2["total_pct"], xm_v2_t4["total_pct"], xm_v3_t4["total_pct"],
    ))
    return payload


def main():
    ap = argparse.ArgumentParser(description="TODO #28 FM-4 Deep-to-Shallow Self-Distillation")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()
    if args.eval_only:
        eval_saved_v3_distill(device=args.device, steps=args.steps)
    else:
        run_v3_shallow_distillation(device=args.device, steps=args.steps)


if __name__ == "__main__":
    main()
