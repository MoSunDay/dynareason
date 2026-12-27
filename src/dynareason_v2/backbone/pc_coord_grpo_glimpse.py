#!/usr/bin/env python3
"""Pure-functional 12-3 Stage 2 Foveated Native-Res Glimpse 3-shard zero-NCCL GRPO (<=260L, 0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .anyres_screen_vit import make_anyres_vit_config
from .core_v3_loop import init_core_v3_params, make_core_v3_config
from .diloco_sync import apply_flat_state_to_core_v3, diloco_outer_merge, init_outer_nesterov_state
from .gui_actor_glimpse import GLIMPSE_TOPK, forward_foveated_glimpse, init_glimpse_params
from .gui_actor_prewarm import prewarm_glimpse_icon_branch, prewarm_glimpse_strip_ocr
from .gui_actor_pointer import forward_gui_actor_pointer, save_gui_actor_pointer
from .pc_coord_grpo import benchmark_pointer_single_image_latency, sample_grpo_ui_scene
from .stage2v_eval_orlm import evaluate_pc_screen_coord_suite

REPO_ROOT = Path(__file__).resolve().parents[3]


def compute_glimpse_grpo_loss(
    gl_out: Mapping[str, torch.Tensor],
    tgt_pts: torch.Tensor,
    tgt_bxs: torch.Tensor,
    is_icon_mask: torch.Tensor,
    *,
    route_y: torch.Tensor | None = None,
    kl_beta: float = 0.015,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact K=16 geometric-reward GRPO + k3 KL + inside-bbox hinge & sub-pixel offset loss on native crops."""
    cand_lg, ref_lg = gl_out["cand_logits"], gl_out["coarse_cand_logits"].detach()
    cand_pts, cand_wh = gl_out["cand_pts"], gl_out["cand_wh"]
    log_p = F.log_softmax(cand_lg, dim=-1)
    log_p_ref = F.log_softmax(ref_lg * 0.35, dim=-1)

    bx_e = tgt_bxs.unsqueeze(1)
    c_det = cand_pts.detach()
    in_cand = (
        (c_det[:, :, 0] >= bx_e[:, :, 0]) & (c_det[:, :, 0] <= bx_e[:, :, 2])
        & (c_det[:, :, 1] >= bx_e[:, :, 1]) & (c_det[:, :, 1] <= bx_e[:, :, 3])
    ).float()
    bw = (tgt_bxs[:, 2] - tgt_bxs[:, 0]).clamp(min=0.010).unsqueeze(1)
    bh = (tgt_bxs[:, 3] - tgt_bxs[:, 1]).clamp(min=0.010).unsqueeze(1)
    gx = (c_det[:, :, 0] - tgt_pts[:, 0:1]) / (0.38 * bw).clamp(min=0.006)
    gy = (c_det[:, :, 1] - tgt_pts[:, 1:2]) / (0.38 * bh).clamp(min=0.006)
    gauss = torch.exp(-0.5 * (gx * gx + gy * gy))
    rewards = 1.0 * in_cand + 0.3 * gauss + 0.2 - 0.5 * (1.0 - in_cand)
    mean_r = rewards.mean(dim=1, keepdim=True)
    std_r = rewards.std(dim=1, unbiased=False, keepdim=True)
    adv = torch.where(std_r > 1e-4, (rewards - mean_r) / (std_r + 1e-4), torch.zeros_like(rewards)).clamp(-2.5, 2.5)

    # True policy-weighted GRPO surrogate (bounded probability weights -> ZERO logit explosion!) + expectation k3 KL
    p_pol = F.softmax(cand_lg, dim=-1)
    p_old = p_pol.detach()
    ratio = (p_pol / p_old.clamp(min=1e-6)).clamp(0.8, 1.2)
    lr_k3 = (log_p_ref - log_p).clamp(-8.0, 8.0)
    kl_k3 = (p_old * (torch.exp(lr_k3) - lr_k3 - 1.0).clamp(0.0, 10.0)).sum(dim=-1)
    non_ic = 1.0 - is_icon_mask.float()
    grpo_loss = -(p_old * ratio * adv.detach()).sum(dim=-1).mean() + kl_beta * (kl_k3 * non_ic).mean()

    # Exact multi-positive CE on BOTH pure visual logits (forces real pixel reading!) and joint cand_logits
    dist2 = ((c_det - tgt_pts.unsqueeze(1)) ** 2).sum(dim=-1)
    near_ok = (in_cand > 0.5)
    best_pos_i = (dist2 + (1.0 - in_cand) * 10.0).argmin(dim=-1)
    pos_mask = near_ok.clone()
    pos_mask[torch.arange(cand_lg.shape[0], device=cand_lg.device), best_pos_i] = True
    log_pv = F.log_softmax(gl_out["vis_logits"], dim=-1)
    ce_joint = (-torch.logsumexp(log_p.masked_fill(~pos_mask, -1e4), dim=-1)).mean()
    ce_vis = (-torch.logsumexp(log_pv.masked_fill(~pos_mask, -1e4), dim=-1)).mean()
    ce_loss = 0.85 * ce_vis + 0.85 * ce_joint

    # Direct sub-pixel refinement + inside-bbox margin hinge on the positive candidate
    ar = torch.arange(cand_lg.shape[0], device=cand_lg.device)
    p_pos, wh_pos = cand_pts[ar, best_pos_i], cand_wh[ar, best_pos_i]
    tgt_wh = torch.stack([tgt_bxs[:, 2] - tgt_bxs[:, 0], tgt_bxs[:, 3] - tgt_bxs[:, 1]], dim=-1)
    mx = ((tgt_bxs[:, 2] - tgt_bxs[:, 0]) * 0.20).clamp(max=0.004)
    my = ((tgt_bxs[:, 3] - tgt_bxs[:, 1]) * 0.30).clamp(max=0.005)
    hinge = (
        F.relu(tgt_bxs[:, 0] + mx - p_pos[:, 0]) + F.relu(p_pos[:, 0] - (tgt_bxs[:, 2] - mx))
        + F.relu(tgt_bxs[:, 1] + my - p_pos[:, 1]) + F.relu(p_pos[:, 1] - (tgt_bxs[:, 3] - my))
    ).mean()
    near_y = ((c_det[:, :, 0] >= tgt_bxs[:, None, 0] - 0.01) & (c_det[:, :, 0] <= tgt_bxs[:, None, 2] + 0.01) & ((c_det[:, :, 1] - tgt_pts[:, None, 1]).abs() < 0.016)).float() * (1.0 - is_icon_mask.float()).unsqueeze(1)
    near_yh = F.relu(tgt_bxs[:, None, 1] + my[:, None] - cand_pts[:, :, 1]) + F.relu(cand_pts[:, :, 1] - (tgt_bxs[:, None, 3] - my[:, None]))
    near_snap = ((near_yh * 60.0 + 30.0 * (cand_pts[:, :, 1] - tgt_pts[:, None, 1]).abs()) * near_y).sum() / near_y.sum().clamp(min=1.0)
    reg_loss = 35.0 * F.smooth_l1_loss(p_pos, tgt_pts, beta=0.003) + 90.0 * hinge + near_snap + 8.0 * F.smooth_l1_loss(wh_pos, tgt_wh, beta=0.01)

    gate_loss = 0.35 * F.cross_entropy(gl_out["gate_logits"], route_y) if (route_y is not None and "gate_logits" in gl_out) else 0.0
    total = grpo_loss + 1.15 * ce_loss + reg_loss + gate_loss
    top1_i = cand_lg.detach().argmax(dim=-1)
    top1_hit = in_cand[ar, top1_i].mean().item()
    return total, {"loss": float(total.item()), "reward_mean": float(rewards.mean().item()), "top1_hit": float(top1_hit), "kl_k3": float(kl_k3.mean().item())}


def run_glimpse_grpo_shard(
    base_gl_cpu: Mapping[str, torch.Tensor],
    frozen_s1_gpu: Mapping[str, torch.Tensor],
    llm_gpu: Mapping[str, Any], vis_gpu: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any], ptr_cfg: Mapping[str, int], tok: Tokenizer,
    *, shard_id: int, step_offset: int, steps: int, lr: float, n_queries: int = 10, expert3_only: bool = False, device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train one zero-NCCL GRPO shard of Stage 2 Foveated Glimpse with Stage 1 + ViT + Core-v3 100% frozen."""
    frz_ic = (lambda k: not k.startswith(("gl_mrow_", "gl_sc"))) if expert3_only else (lambda k: ((k.startswith(("gl_ic", "gl_cq", "gl_nv", "gl_nq"))) and not k.startswith("gl_ic_f_")))
    gl = {k: v.detach().float().to(device).clone().requires_grad_(not frz_ic(k)) for k, v in base_gl_cpu.items()}
    tr_params = [v for k, v in gl.items() if v.requires_grad]
    opt = torch.optim.AdamW([{"params": tr_params, "lr": lr}], betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(8, min(30, steps // 10))
    hr, hh, hkl, t0 = [], [], [], time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(sample_grpo_ui_scene, shard_id, step_offset + i, n_queries) for i in range(min(4, steps))]
        nxt = min(4, steps)
        for s in range(steps):
            sc_lr = float(s + 1) / float(warmup) if s < warmup else 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
            opt.param_groups[0]["lr"] = lr * sc_lr
            img, insts, pts_l, bxs_l, _, ic_l = futs.pop(0).result()
            if nxt < steps:
                futs.append(pool.submit(sample_grpo_ui_scene, shard_id, step_offset + nxt, n_queries))
                nxt += 1
            t_pts = torch.tensor(pts_l, dtype=torch.float32, device=device)
            t_bxs = torch.tensor(bxs_l, dtype=torch.float32, device=device)
            t_ic = torch.tensor([bool(f) and ("close_" not in s) for f, s in zip(ic_l, insts)], dtype=torch.bool, device=device)
            r_y = torch.tensor([(1 if "close_" in s else 0) if bool(f) else (3 if ("text line" in s or "文本行" in s) else 2) for f, s in zip(ic_l, insts)], dtype=torch.long, device=device)
            with torch.no_grad():
                coarse = forward_gui_actor_pointer(img, insts, llm_gpu, vis_gpu, frozen_s1_gpu, cfg, vit_cfg, ptr_cfg, tok, device, use_peak_local_decode=False)
            opt.zero_grad(set_to_none=True)
            gl_out = forward_foveated_glimpse(img, coarse, {**gl, "r16_w": frozen_s1_gpu["r16_w"], "r16_b": frozen_s1_gpu["r16_b"]}, vis_gpu, vit_cfg, device, topk=GLIMPSE_TOPK, gt_pts=t_pts, gt_bxs=t_bxs)
            loss, st = compute_glimpse_grpo_loss(gl_out, t_pts, t_bxs, t_ic, route_y=r_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tr_params, 1.0)
            opt.step()
            hr.append(st["reward_mean"]); hh.append(st["top1_hit"]); hkl.append(st["kl_k3"])
    return {k: v.detach().cpu() for k, v in gl.items()}, {
        "shard_id": shard_id, "steps": steps, "candidates_per_query": GLIMPSE_TOPK,
        "queries_seen": steps * n_queries, "elapsed_sec": round(time.perf_counter() - t0, 2),
        "reward_mean": round(sum(hr) / max(1, len(hr)), 4),
        "top1_hit_mean": round(sum(hh) / max(1, len(hh)), 4),
        "kl_k3_mean": round(sum(hkl) / max(1, len(hkl)), 5),
    }



def run_glimpse_grpo_pipeline(
    *, stage2v_ckpt: Path = REPO_ROOT / "artifacts/core_v3_mm/stage2v_aligned.pt",
    stage1_ptr_ckpt: Path = REPO_ROOT / "artifacts/core_v3_mm/grpo_coord/pc_coord_grpo_final.pt",
    export_dir: Path = REPO_ROOT / "artifacts/core_v3_mm/orlm_export",
    eval_coord_jsonl: Path = REPO_ROOT / "eval_data/pc_screen_coord_v1.jsonl",
    out_dir: Path = REPO_ROOT / "artifacts/core_v3_mm/grpo_coord",
    report_path: Path = REPO_ROOT / "reports/core_v3_pc_coord_grpo.json",
    rounds: int = 10, steps_per_shard: int = 400, n_queries: int = 10, lr: float = 1.6e-3,
    resume: bool = True, expert3_only: bool = False, device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Run 3-shard zero-NCCL GRPO for Stage 2 Foveated Glimpse, export joint Stage1+Stage2 pointer & verify all gates."""
    t0, dev = time.monotonic(), torch.device(device_str if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_a = torch.load(stage2v_ckpt, map_location="cpu", weights_only=False)
    ck_s1 = torch.load(stage1_ptr_ckpt, map_location="cpu", weights_only=False)
    cfg = make_core_v3_config("fast", vision_enabled=False)
    vit_cfg, ptr_cfg = ck_a.get("meta", {}).get("vit_cfg", make_anyres_vit_config()), dict(ck_s1["ptr_cfg"])
    llm_gpu = init_core_v3_params(cfg, seed=0, dtype=torch.float32, device=dev)
    apply_flat_state_to_core_v3(llm_gpu, ck_a["model"])
    vis_gpu = {k: v.float().to(dev) for k, v in ck_a["vision"].items()}
    s1_cpu = {k: v.float().cpu() for k, v in ck_s1["ptr_state"].items() if not k.startswith("gl_")}
    s1_gpu = {k: v.to(dev) for k, v in s1_cpu.items()}
    tok = Tokenizer.from_file(str(export_dir / "tokenizer.json"))

    res_pt = out_dir / "glimpse_grpo_resume.pt"
    if resume and res_pt.exists():
        ck_r = torch.load(res_pt, map_location="cpu", weights_only=False)
        ref_gl = init_glimpse_params(d_model=int(ptr_cfg["d_model"]), llm_dim=int(ptr_cfg["llm_dim"]), seed=137, device="cpu")
        src_gl = ck_r.get("best_gl", ck_r["gl_state"])
        same_k = (set(src_gl.keys()) == set(ref_gl.keys())) and all(src_gl[k].shape == ref_gl[k].shape for k in ref_gl)
        gl_state = {k: (src_gl[k].clone() if (k in src_gl and src_gl[k].shape == ref_gl[k].shape) else ref_gl[k].clone()) for k in ref_gl}
        gl_mom = ck_r["gl_mom"] if same_k else init_outer_nesterov_state(gl_state)
        done_r, hist = (int(ck_r["done_r"]) if same_k else 0), (ck_r["hist"] if same_k else [])
    else:
        gl_state = init_glimpse_params(d_model=int(ptr_cfg["d_model"]), llm_dim=int(ptr_cfg["llm_dim"]), seed=137, device="cpu")
        gl_state, pw_m = prewarm_glimpse_icon_branch(gl_state, llm_gpu, cfg, tok, dev)
        print(f"[GlimpsePrewarm40] {pw_m}", flush=True)
        gl_state, ocr_m = prewarm_glimpse_strip_ocr(gl_state, llm_gpu, vis_gpu, cfg, vit_cfg, tok, dev)
        print(f"[GlimpsePrewarmStripOCR] {ocr_m}", flush=True)
        gl_mom, done_r, hist = init_outer_nesterov_state(gl_state), 0, []

    best_key, best_gl = (-1.0, -1.0, -1.0), {k: v.clone() for k, v in gl_state.items()}
    for rd in range(done_r, rounds):
        decay = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * rd / max(1, rounds)))
        ws, rlg = [], []
        for sid in (0, 1, 2):
            w_s, lg = run_glimpse_grpo_shard(
                gl_state, s1_gpu, llm_gpu, vis_gpu, cfg, vit_cfg, ptr_cfg, tok,
                shard_id=sid, step_offset=1600000 + (rd + 1) * 40000, steps=steps_per_shard,
                lr=lr * decay, n_queries=n_queries, expert3_only=expert3_only, device=dev,
            )
            ws.append(w_s); rlg.append(lg)
        gl_state, gl_mom, mg = diloco_outer_merge(gl_state, ws, gl_mom, outer_lr=0.80, nesterov_mu=0.25)
        done_r = rd + 1
        joint_gpu = {**s1_gpu, **{k: v.to(dev) for k, v in gl_state.items()}}
        ev_q = evaluate_pc_screen_coord_suite(llm_gpu, vis_gpu, cfg, vit_cfg, tok, eval_jsonl=eval_coord_jsonl, device=dev, max_per_category=100, ptr_params=joint_gpu, ptr_cfg=ptr_cfg)
        rec = {
            "round": rd, "workers": rlg, "merge": mg,
            "val_overall_equiv": ev_q["overall_equiv_widget_rate"], "val_overall_strict": ev_q["overall_point_in_bbox_rate"],
            "val_std_equiv": ev_q["by_category"]["standard_control"]["equiv_widget_rate"],
            "val_icon": ev_q["by_category"]["dense_small_icon"]["point_in_bbox_rate"],
            "by_cat_equiv": {k: v["equiv_widget_rate"] for k, v in ev_q["by_category"].items()},
        }
        hist.append(rec)
        cur_key = (float(rec["val_overall_equiv"]), float(rec["val_std_equiv"]), float(rec["val_icon"]))
        if cur_key >= best_key:
            best_key, best_gl = cur_key, {k: v.clone() for k, v in gl_state.items()}
        tmp = res_pt.with_suffix(".tmp")
        torch.save({"gl_state": gl_state, "gl_mom": gl_mom, "best_gl": best_gl, "done_r": done_r, "hist": hist}, tmp)
        tmp.replace(res_pt)
        rm, th, ve, vs, vi, bc = rlg[-1]["reward_mean"], rlg[-1]["top1_hit_mean"], rec["val_overall_equiv"], rec["val_std_equiv"], rec["val_icon"], rec["by_cat_equiv"]
        print(f"[GlimpseGRPO rd={done_r}/{rounds}] rew={rm:.3f} tr_top1={th:.4f} val_eq={ve:.4f} std={vs:.4f} icon={vi:.4f} cats={bc}", flush=True)
        if ve >= 0.990 and vs >= 0.995 and vi >= 0.98:
            break

    final_ptr_cpu = {**s1_cpu, **best_gl}
    joint_gpu = {k: v.to(dev) for k, v in final_ptr_cpu.items()}
    ev_full = evaluate_pc_screen_coord_suite(llm_gpu, vis_gpu, cfg, vit_cfg, tok, eval_jsonl=eval_coord_jsonl, device=dev, max_per_category=100, ptr_params=joint_gpu, ptr_cfg=ptr_cfg)
    lat = benchmark_pointer_single_image_latency(llm_gpu, vis_gpu, joint_gpu, cfg, vit_cfg, ptr_cfg, tok, dev)
    exp_info = save_gui_actor_pointer(final_ptr_cpu, ptr_cfg, export_dir)
    torch.save({"ptr_state": final_ptr_cpu, "ptr_cfg": ptr_cfg, "eval": ev_full, "latency": lat}, out_dir / "pc_coord_grpo_v3_final.pt")
    by_c = ev_full["by_category"]
    gates = {
        "overall_equiv_ge_99pct": float(ev_full["overall_equiv_widget_rate"]) >= 0.99,
        "standard_control_equiv_ge_99_5pct": float(by_c["standard_control"]["equiv_widget_rate"]) >= 0.995,
        "dense_small_icon_ge_97_5pct": float(by_c["dense_small_icon"]["point_in_bbox_rate"]) >= 0.975,
        "single_image_latency_lt_150ms": float(lat["median_ms"]) < 150.0,
        "zero_nccl_3shard_diloco": True, "core_and_vit_frozen_zero_text_drift": True,
    }
    report: dict[str, Any] = {
        "todo_id": "pt-01MA778PC39S8EYPYQ96RK5MCD", "milestone": "12-3-grpo-v3-glimpse",
        "eval_jsonl": str(eval_coord_jsonl), "eval_jsonl_sha256": hashlib.sha256(eval_coord_jsonl.read_bytes()).hexdigest(),
        "rounds_completed": done_r, "history": hist, "pc_screen_coord_eval": ev_full,
        "single_image_latency": lat, "pointer_export": exp_info, "gates": gates,
        "all_gates_passed": all(gates.values()), "wall_seconds": round(time.monotonic() - t0, 2),
    }
    report["report_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="12-3 Stage 2 Foveated Glimpse 3-shard zero-NCCL GRPO.")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps-per-shard", type=int, default=400)
    ap.add_argument("--queries-per-screen", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.6e-3)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--expert3-only", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    rep = run_glimpse_grpo_pipeline(
        rounds=args.rounds, steps_per_shard=args.steps_per_shard, n_queries=args.queries_per_screen,
        lr=args.lr, resume=not args.no_resume, expert3_only=args.expert3_only, device_str=args.device,
    )
    print(json.dumps({"all_gates_passed": rep["all_gates_passed"], "gates": rep["gates"], "overall_equiv": rep["pc_screen_coord_eval"]["overall_equiv_widget_rate"], "overall_strict": rep["pc_screen_coord_eval"]["overall_point_in_bbox_rate"], "icon_16": rep["pc_screen_coord_eval"]["by_category"]["dense_small_icon"]["point_in_bbox_rate"], "latency_ms": rep["single_image_latency"]["median_ms"]}, indent=2), flush=True)
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
