"""M3 Synthetic Multi-Step Rule Reasoning Pretraining Runner (TODO #11).

Pure functional module (zero classes; strictly <= 400 lines).
Trains the ~2.99M Tier-0 Looped Core + Hybrid Encoder + V3-Hybrid Compiler +
Pointer Head with 4-primitive equal balanced worst-tail loss, intermediate hop
alignment, auxiliary resource legality supervision, and paired CF/disjoint loss.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from dynareason.core.backbone_presets import backbone_param_summary
from dynareason.eval_metrics import hardware_environment, source_tree_sha256
from dynareason.m3_synth.audit_m3 import audit_frozen_m3, render_m3_markdown
from dynareason.m3_synth.m3_model import forward_m3, freeze_m3_params, init_m3_system
from dynareason.m3_synth.primitives import (
    MAX_HOPS, build_m3_sample, collate_m3, generate_m3_cf_triplet, make_m3_world,
)

_HOPS_P0 = (2, 3, 4, 5, 6)
_HOPS_P3 = (4, 5, 6)


def _gen_chunk(args):
    base_seed, start_i, end_i = args
    samples = []
    for i in range(start_i, end_i):
        w = make_m3_world(base_seed + i)
        samples.append(build_m3_sample(w, 0, _HOPS_P0[i % 5], (base_seed + i) * 31 + 0))
        samples.append(build_m3_sample(w, 1, 1, (base_seed + i) * 31 + 1))
        samples.append(build_m3_sample(w, 2, 1, (base_seed + i) * 31 + 2))
        samples.append(build_m3_sample(w, 3, _HOPS_P3[i % 3], (base_seed + i) * 31 + 3))
    return collate_m3(samples, device="cpu")


def _gen_cf_chunk(args):
    base_seed, pid, start_i, end_i = args
    bs, cs, ds = [], [], []
    for i in range(start_i, end_i):
        h = _HOPS_P0[i % 5] if pid == 0 else (_HOPS_P3[i % 3] if pid == 3 else 1)
        b, c, d = generate_m3_cf_triplet(base_seed + pid * 20000 + i, pid, hop_count=h)
        bs.append(b)
        cs.append(c)
        ds.append(d)
    return collate_m3(bs, device="cpu"), collate_m3(cs, device="cpu"), collate_m3(ds, device="cpu")


def _concat_dicts(parts, device):
    return {k: torch.cat([p[k] for p in parts], dim=0).to(device) for k in parts[0].keys()}


def build_m3_datasets(n_train_per_prim=24000, n_test_per_prim=500,
                      n_cf_train=1200, n_cf_test=100, device="cpu", workers=12):
    """Build strictly disjoint train/test/CF M3 datasets using parallel CPU workers."""
    w_n = max(1, min(int(workers), os.cpu_count() or 1))
    if n_train_per_prim < 200 or w_n == 1:
        tr = _concat_dicts([_gen_chunk((10000, 0, n_train_per_prim))], device)
        te = _concat_dicts([_gen_chunk((900000, 0, n_test_per_prim))], device)
        cf_tr_p = [_gen_cf_chunk((500000, pid, 0, n_cf_train)) for pid in range(4)]
        cf_te_p = [_gen_cf_chunk((950000, pid, 0, n_cf_test)) for pid in range(4)]
    else:
        step_tr = max(1, (n_train_per_prim + w_n - 1) // w_n)
        tr_jobs = [(10000, s, min(s + step_tr, n_train_per_prim)) for s in range(0, n_train_per_prim, step_tr)]
        te_jobs = [(900000, 0, n_test_per_prim)]
        cf_tr_jobs = [(500000, pid, 0, n_cf_train) for pid in range(4)]
        cf_te_jobs = [(950000, pid, 0, n_cf_test) for pid in range(4)]
        with ProcessPoolExecutor(max_workers=w_n) as ex:
            tr_parts = list(ex.map(_gen_chunk, tr_jobs))
            te_parts = list(ex.map(_gen_chunk, te_jobs))
            cf_tr_p = list(ex.map(_gen_cf_chunk, cf_tr_jobs))
            cf_te_p = list(ex.map(_gen_cf_chunk, cf_te_jobs))
        tr = _concat_dicts(tr_parts, device)
        te = _concat_dicts(te_parts, device)

    return {
        "train": tr, "test": te,
        "cf_train_base": _concat_dicts([x[0] for x in cf_tr_p], device),
        "cf_train_edit": _concat_dicts([x[1] for x in cf_tr_p], device),
        "cf_train_dis": _concat_dicts([x[2] for x in cf_tr_p], device),
        "cf_test_base": _concat_dicts([x[0] for x in cf_te_p], device),
        "cf_test_edit": _concat_dicts([x[1] for x in cf_te_p], device),
        "cf_test_dis": _concat_dicts([x[2] for x in cf_te_p], device),
    }


def _slice(data, idx):
    return {k: v[idx] for k, v in data.items()}


def balanced_stratum_ce_loss(logits, labels, prim_id, hop_count):
    """Equal 4-primitive balanced CE + per-hop balance + worst-primitive tail pressure."""
    per_ex = F.cross_entropy(logits, labels, reduction="none")
    gid = torch.where(
        prim_id == 0, (hop_count - 2).clamp(0, 4),
        torch.where(prim_id == 1, torch.full_like(prim_id, 5),
                    torch.where(prim_id == 2, torch.full_like(prim_id, 6),
                                7 + (hop_count - 4).clamp(0, 2))),
    )
    sums = torch.zeros(10, dtype=per_ex.dtype, device=per_ex.device)
    cnts = torch.zeros(10, dtype=per_ex.dtype, device=per_ex.device)
    sums.scatter_add_(0, gid, per_ex)
    cnts.scatter_add_(0, gid, torch.ones_like(per_ex))
    valid = cnts > 0
    gmeans = torch.where(valid, sums / cnts.clamp_min(1.0), torch.zeros_like(sums))

    p0 = gmeans[0:5].sum() / valid[0:5].to(per_ex.dtype).sum().clamp_min(1.0)
    p1 = gmeans[5]
    p2 = gmeans[6]
    p3 = gmeans[7:10].sum() / valid[7:10].to(per_ex.dtype).sum().clamp_min(1.0)
    prim_losses = torch.stack((p0, p1, p2, p3))
    return prim_losses.mean() + 0.35 * prim_losses.max()


def hop_trajectory_loss(hop_ent_preds, hop_targets, hop_mask):
    """Intermediate cosine-alignment supervision on multi-hop symbolic transitions."""
    n_s = min(len(hop_ent_preds), MAX_HOPS)
    if n_s == 0:
        return torch.zeros((), dtype=hop_targets.dtype, device=hop_targets.device)
    pred_stack = torch.stack(hop_ent_preds[:n_s], dim=1)
    cos = F.cosine_similarity(pred_stack, hop_targets[:, :n_s, :], dim=-1, eps=1e-6)
    msk = hop_mask[:, :n_s]
    return ((1.0 - cos) * msk).sum() / msk.sum().clamp_min(1.0)


def train_m3(seed=101, steps=4800, batch_size=192, cf_batch=32, lr=1.5e-3,
             device="cuda:0", datasets=None, log_every=400):
    """Run M3 pretraining with equal 4-primitive balance + hop + aux legality + CF/disjoint."""
    torch.manual_seed(int(seed))
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))
    if datasets is None:
        datasets = build_m3_datasets(device=device)
    params, cfg = init_m3_system(seed=seed, device=device)
    opt = torch.optim.AdamW(params.values(), lr=lr, weight_decay=2e-4)
    n_tr = int(datasets["train"]["label"].shape[0])
    n_cf = int(datasets["cf_train_base"]["label"].shape[0])
    t0 = time.perf_counter()

    for step in range(1, int(steps) + 1):
        warm = min(1.0, step / 150.0)
        prog = max(0.0, (step - 150.0) / max(steps - 150.0, 1.0))
        cur_lr = (lr * 0.02 + 0.5 * lr * 0.98 * (1.0 + math.cos(math.pi * prog))) * warm
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_tr, (batch_size,), device=device)
        cidx = torch.randint(0, n_cf, (cf_batch,), device=device)
        b = _slice(datasets["train"], idx)
        cb = _slice(datasets["cf_train_base"], cidx)
        ce_b = _slice(datasets["cf_train_edit"], cidx)
        cd = _slice(datasets["cf_train_dis"], cidx)
        cat_b = {k: torch.cat((b[k], cb[k], ce_b[k], cd[k]), dim=0) for k in b.keys()}
        out_all = forward_m3(cat_b, params, cfg, num_steps=8)

        m0, m1, m2 = batch_size, batch_size + cf_batch, batch_size + 2 * cf_batch
        logits_b = out_all["logits"][:m0]
        logits_cb = out_all["logits"][m0:m1]
        logits_ce = out_all["logits"][m1:m2]
        logits_cd = out_all["logits"][m2:]
        probs_cb = out_all["probs"][m0:m1]
        hop_b = [h[:m0] for h in out_all["hop_ent_preds"]]
        legal_b = out_all["aux_legal_logits"][:m0]

        loss_ce = balanced_stratum_ce_loss(logits_b, b["label"], b["prim_id"], b["hop_count"])
        loss_hop = hop_trajectory_loss(hop_b, b["hop_targets"], b["hop_mask"])
        loss_leg = F.binary_cross_entropy_with_logits(legal_b, b["legal_mask"].float())
        c_mask = (b["prim_id"] != 0).float().unsqueeze(-1)
        l_mask = c_mask * b["legal_mask"].float()
        den_c = (c_mask.sum() * 4.0).clamp_min(1.0)
        den_l = l_mask.sum().clamp_min(1.0)
        loss_mech = (
            (F.binary_cross_entropy_with_logits(out_all["aux_lethal"][:m0], b["card_lethal"], reduction="none") * c_mask).sum() / den_c
            + (F.binary_cross_entropy_with_logits(out_all["aux_first"][:m0], b["card_first"], reduction="none") * c_mask).sum() / den_c
            + (F.smooth_l1_loss(out_all["aux_ldmg"][:m0], b["card_ldmg"], reduction="none") * c_mask).sum() / den_c
            + (F.smooth_l1_loss(out_all["aux_val"][:m0], b["card_vals"], reduction="none") * l_mask).sum() / den_l
        )
        loss_cf = 0.5 * (F.cross_entropy(logits_cb, cb["label"]) + F.cross_entropy(logits_ce, ce_b["label"]))
        loss_dis = F.kl_div(F.log_softmax(logits_cd, dim=-1), probs_cb.detach(), reduction="batchmean")
        loss = loss_ce + 1.5 * loss_hop + 0.5 * loss_leg + 0.8 * loss_mech + 0.6 * loss_cf + 0.6 * loss_dis + 0.005 * out_all["ponder_kl"]

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step()

        if log_every and (step % log_every == 0 or step == steps):
            ok = (logits_b.argmax(dim=-1) == b["label"]).float()
            p_accs = [round(float(ok[b["prim_id"] == p].mean().item()), 3) for p in range(4)]
            print("[step %4d/%d] ce=%.4f hop=%.4f leg=%.4f dis=%.5f acc=%.4f prims=%s (%.1fs)" % (
                step, steps, loss_ce.item(), loss_hop.item(), loss_leg.item(),
                loss_dis.item(), float(ok.mean().item()), p_accs, time.perf_counter() - t0,
            ), flush=True)

    train_sec = round(time.perf_counter() - t0, 2)
    frozen = freeze_m3_params(params)
    audit = audit_frozen_m3(frozen, cfg, datasets, device=device)
    return frozen, cfg, audit, train_sec


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--steps", type=int, default=4800)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--train-per-prim", type=int, default=24000)
    parser.add_argument("--ckpt-out", default="dynareason/m3_synth/m3_pretrained_core.pt")
    parser.add_argument("--json-out", default="dynareason/m3_synth/m3_results.json")
    parser.add_argument("--md-out", default="docs/dynareason/m3_synth_report.md")
    args = parser.parse_args(argv)
    device = args.device if (not args.device.startswith("cuda") or torch.cuda.is_available()) else "cpu"
    t_ds = time.perf_counter()
    datasets = build_m3_datasets(n_train_per_prim=args.train_per_prim, device=device)
    print("Built M3 datasets (%d train) in %.2fs" % (
        int(datasets["train"]["label"].shape[0]), time.perf_counter() - t_ds,
    ), flush=True)
    frozen, cfg, audit, train_sec = train_m3(
        seed=args.seed, steps=args.steps, batch_size=args.batch_size, lr=args.lr,
        device=device, datasets=datasets,
    )
    payload = {
        "source_tree_sha256": source_tree_sha256(),
        "hardware": hardware_environment(),
        "device": device, "seed": args.seed, "steps": args.steps,
        "train_seconds": train_sec,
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
        f.write(render_m3_markdown(payload))
    print("AUDIT:", json.dumps(audit["gates"], sort_keys=True))
    print("OVERALL=%.4f WORST=%s(%.4f) CF=%.4f DIS=%.4f SCALING=%s" % (
        audit["overall_accuracy"], audit["worst_primitive"], audit["worst_primitive_accuracy"],
        audit["cf_flip_cond"], audit["disjoint_flip_rate"], audit["test_time_scaling"],
    ))
    assert audit["all_gates_passed"], "One or more M3 acceptance gates failed: %s" % audit["gates"]


if __name__ == "__main__":
    main()
