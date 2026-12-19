"""3-Stage Curriculum Meta-Training (3v3 -> 5v5 -> 10v10) for DynaReason-v1-Meta (TODO #15).

Pure functional module (zero classes; strictly <= 400 lines).
Trains a <=8M (~5.16M) CombatReasoner across:
  - Phase A (3v3): core tactical primitives + paired CF flips + mechanics aux;
  - Phase B (5v5): multi-unit synergy + stepwise medicine decay + AoE/revive;
  - Phase C (10v10): full 20-unit board + 10-unit coord_ctx + Tier-2 fast weights;
producing frozen `DynaReason-v1-Meta` with strict monotonic T=2 -> 4 -> 6 -> 8 scaling.
"""

import argparse
import json
import math
import os
import time

import torch

from dynareason.core.backbone_presets import backbone_param_summary
from dynareason.eval_metrics import hardware_environment, source_tree_sha256
from dynareason.meta_combat.combat_featurizer import collate_combat_batch
from dynareason.meta_combat.combat_model import (
    forward_combat_reasoner, freeze_combat_reasoner, init_combat_reasoner,
)
from dynareason.meta_combat.eval_meta import full_audit_meta_v1, render_meta_v1_markdown
from dynareason.meta_combat.meta_losses import compute_joint_meta_loss
from dynareason.meta_combat.tests_meta_losses import build_cf_triplet_pool


def _sample_phase_c_context(bsz, cfg, device, g):
    """Synthesize live Phase-C 10-unit coordination context & Tier-2 fog-of-war S_t."""
    d = int(cfg["d_model"])
    h_fw, dk, dv = cfg["bb"]["fw_heads"], cfg["bb"]["fw_dk"], cfg["bb"]["fw_dv"]
    # 50/50 zero vs active coordination/intel so single-turn & 10-unit arena both excel
    active = (torch.rand((bsz, 1), generator=g) > 0.50).float().to(device)
    coord = (torch.randn((bsz, d), generator=g) * 0.20).to(device) * active
    s_mat = (torch.randn((bsz, h_fw, dv, dk), generator=g) * 0.12).to(device) * active.view(bsz, 1, 1, 1)
    return coord, s_mat


def _run_phase(phase_name, scale, params, cfg, opt, pool, steps, bsz, lr_max, lr_min,
               device, seed, use_phase_c_ctx=False, log_every=300):
    n_pool = len(pool)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    weights = {"distill": 1.0, "cf": 1.8, "disjoint": 0.9, "mech": 0.85, "ponder": 0.005}
    t0 = time.perf_counter()

    for step in range(1, int(steps) + 1):
        warm = min(1.0, step / 80.0)
        prog = max(0.0, (step - 80.0) / max(steps - 80.0, 1.0))
        cur_lr = (lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))) * warm
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idxs = torch.randint(0, n_pool, (bsz,), generator=g).tolist()
        sl = [pool[i] for i in idxs]
        coord_ctx, t2_s = _sample_phase_c_context(bsz, cfg, device, g) if use_phase_c_ctx else (None, None)

        # Fuse base + cf into one batched forward pass (2x faster kernel dispatch)
        items_bc = [x["base"] for x in sl] + [x["cf"] for x in sl]
        b_both = collate_combat_batch(items_bc, device=device)
        cc_both = torch.cat((coord_ctx, coord_ctx), dim=0) if coord_ctx is not None else None
        t2_both = torch.cat((t2_s, t2_s), dim=0) if t2_s is not None else None
        need_log = (log_every > 0 and (step % log_every == 0 or step == steps))
        o_both = forward_combat_reasoner(
            b_both, params, cfg, num_steps=8, coord_ctx=cc_both,
            tier2_fast_weights=t2_both, return_step_logits=need_log,
        )

        def _cut(d_out, s_i, e_i):
            res = {
                "logits": d_out["logits"][s_i:e_i], "probs": d_out["probs"][s_i:e_i],
                "value": d_out["value"][s_i:e_i], "ponder_kl": d_out["ponder_kl"],
                "aux": {k: v[s_i:e_i] for k, v in d_out["aux"].items()},
            }
            if "step_logits" in d_out:
                res["step_logits"] = {k: v[s_i:e_i] for k, v in d_out["step_logits"].items()}
            return res

        ob = _cut(o_both, 0, bsz)
        oc = _cut(o_both, bsz, 2 * bsz)
        k_pad = int(ob["logits"].shape[1])
        bb = {k: v[:bsz] for k, v in b_both.items()}
        bc = {k: v[bsz:] for k, v in b_both.items()}

        oi = None
        if step % 6 == 0 or need_log:
            bi = collate_combat_batch([x["irr"] for x in sl], device=device)
            oi = forward_combat_reasoner(bi, params, cfg, num_steps=8, coord_ctx=coord_ctx, tier2_fast_weights=t2_s)
            if int(oi["logits"].shape[1]) < k_pad:
                pad_w = k_pad - int(oi["logits"].shape[1])
                oi["logits"] = torch.nn.functional.pad(oi["logits"], (0, pad_w), value=-1e9)

        loss, info = compute_joint_meta_loss(ob, bb, out_cf=oc, batch_cf=bc, out_irr=oi, weights=weights)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step()

        if need_log:
            sl_map = ob.get("step_logits", {})
            acc_b = float((ob["logits"].argmax(dim=-1) == bb["best_idx"]).float().mean().item())
            acc_c = float((oc["logits"].argmax(dim=-1) == bc["best_idx"]).float().mean().item())
            acc2 = float((sl_map[2].argmax(dim=-1) == bb["best_idx"]).float().mean().item()) if 2 in sl_map else 0.0
            acc4 = float((sl_map[4].argmax(dim=-1) == bb["best_idx"]).float().mean().item()) if 4 in sl_map else 0.0
            print("[%s %s %4d/%d] loss=%.4f acc(T2/4/8)=%.3f/%.3f/%.3f cf=%.3f dis_kl=%.5f (%.1fs)" % (
                phase_name, scale, step, steps, loss.item(), acc2, acc4, acc_b, acc_c,
                float(info.get("disjoint_sym_kl", 0.0)), time.perf_counter() - t0,
            ), flush=True)
    return round(time.perf_counter() - t0, 2)


def run_curriculum_meta_training(seed=101, device="cuda:1", preset="small",
                                 steps_a=1600, steps_b=1400, steps_c=2400,
                                 pool_size=12000, test_size=400, bsz=64, workers=20,
                                 n_arena_games=40, train_min_margin=0.05,
                                 test_min_margin=0.25):
    """Execute full Phase A (3v3) -> Phase B (5v5) -> Phase C (10v10) curriculum."""
    torch.manual_seed(int(seed))
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))
    params, cfg = init_combat_reasoner(preset=preset, seed=seed, device=device, n_unique_layers=1)
    opt = torch.optim.AdamW(params.values(), lr=1.6e-3, weight_decay=1e-4)

    t_gen = time.perf_counter()
    p_c_size = int(pool_size) if int(pool_size) < 100 else int(round(pool_size * 4 / 3))
    pool_3v3 = build_cf_triplet_pool(pool_size, base_seed=100000, scale="3v3", workers=workers, min_margin=train_min_margin)
    pool_5v5 = build_cf_triplet_pool(pool_size, base_seed=300000, scale="5v5", workers=workers, min_margin=train_min_margin)
    pool_10v10 = build_cf_triplet_pool(p_c_size, base_seed=500000, scale="10v10", workers=workers, min_margin=train_min_margin)
    test_10v10 = build_cf_triplet_pool(test_size, base_seed=910000, scale="10v10", workers=workers, min_margin=test_min_margin)
    print("Built curriculum CF pools (%d/%d/%d train + %d unseen 10v10 tactical test) in %.2fs" % (
        len(pool_3v3), len(pool_5v5), len(pool_10v10), len(test_10v10), time.perf_counter() - t_gen,
    ), flush=True)

    t_total = time.perf_counter()
    ta = _run_phase("PhaseA", "3v3", params, cfg, opt, pool_3v3, steps_a, bsz,
                    lr_max=1.6e-3, lr_min=4.0e-4, device=device, seed=seed + 1, use_phase_c_ctx=False)
    tb = _run_phase("PhaseB", "5v5", params, cfg, opt, pool_5v5, steps_b, bsz,
                    lr_max=1.0e-3, lr_min=2.5e-4, device=device, seed=seed + 2, use_phase_c_ctx=False)
    # Mix 15% 3v3/5v5 replay into Phase C to retain multi-scale sharpness while mastering 10v10
    mixed_c = pool_10v10 + pool_5v5[:max(1, len(pool_5v5) // 10)] + pool_3v3[:max(1, len(pool_3v3) // 20)]
    tc = _run_phase("PhaseC", "10v10", params, cfg, opt, mixed_c, steps_c, bsz,
                    lr_max=7.5e-4, lr_min=5.0e-5, device=device, seed=seed + 3, use_phase_c_ctx=True)
    train_sec = round(time.perf_counter() - t_total, 2)

    frozen = freeze_combat_reasoner(params)
    audit = full_audit_meta_v1(frozen, cfg, test_10v10, device=device, n_arena_games=n_arena_games)
    return frozen, cfg, audit, train_sec, {"PhaseA_sec": ta, "PhaseB_sec": tb, "PhaseC_sec": tc}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--preset", default="small")
    parser.add_argument("--steps-a", type=int, default=1600)
    parser.add_argument("--steps-b", type=int, default=1400)
    parser.add_argument("--steps-c", type=int, default=2400)
    parser.add_argument("--pool-size", type=int, default=12000)
    parser.add_argument("--test-size", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--arena-games", type=int, default=40)
    parser.add_argument("--ckpt-out", default="dynareason/meta_combat/dynareason_v1_meta.pt")
    parser.add_argument("--json-out", default="dynareason/meta_combat/meta_v1_results.json")
    parser.add_argument("--md-out", default="docs/dynareason/meta_curriculum_report.md")
    args = parser.parse_args(argv)
    device = args.device if (not args.device.startswith("cuda") or torch.cuda.is_available()) else "cpu"

    frozen, cfg, audit, train_sec, phase_secs = run_curriculum_meta_training(
        seed=args.seed, device=device, preset=args.preset,
        steps_a=args.steps_a, steps_b=args.steps_b, steps_c=args.steps_c,
        pool_size=args.pool_size, test_size=args.test_size, bsz=args.batch_size,
        n_arena_games=args.arena_games,
    )
    payload = {
        "source_tree_sha256": source_tree_sha256(),
        "hardware": hardware_environment(),
        "device": device, "seed": args.seed, "preset": args.preset,
        "train_seconds": train_sec, "phase_seconds": phase_secs,
        "param_summary": backbone_param_summary(frozen),
        "audit": audit,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.md_out)), exist_ok=True)
    if args.ckpt_out:
        torch.save({"params": {k: v.cpu() for k, v in frozen.items()}, "cfg": cfg, "audit": audit}, args.ckpt_out)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    with open(args.md_out, "w", encoding="utf-8") as f:
        f.write(render_meta_v1_markdown(payload))
    print("GATES:", json.dumps(audit["gates"], sort_keys=True), flush=True)
    print("SCALING:", json.dumps(audit["scaling"], sort_keys=True), flush=True)
    print("ARENA:", json.dumps(audit["arena_vs_heuristic"], sort_keys=True), flush=True)
    assert audit["all_gates_passed"], "Meta v1 gates failed: %s" % audit["gates"]


if __name__ == "__main__":
    main()
