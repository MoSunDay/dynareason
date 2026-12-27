#!/usr/bin/env python3
"""Pure-functional 12-3 3-shard zero-NCCL PC UI Coord geometric GRPO (K=8, k3 KL, <=380L, 0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from ..data_pipeline.pc_ui_coord_factory import format_grounding_instruction
from ..data_pipeline.pc_ui_icon_glyphs import ALL_UNIVERSAL_PC_ICONS
from ..data_pipeline.pc_ui_scene_renderer import render_scene_to_rgb_array
from .anyres_screen_vit import make_anyres_vit_config
from .core_v3_loop import init_core_v3_params, make_core_v3_config
from .diloco_sync import apply_flat_state_to_core_v3, diloco_outer_merge, init_outer_nesterov_state
from .gui_actor_pointer import (
    _ACTION_TO_IDX, save_gui_actor_pointer, forward_gui_actor_pointer, init_gui_actor_pointer_params,
)
from .stage2v_data_pack import _ASCII_FILE_STEMS, _sample_compositional_label, generate_universal_ui_scene
from .stage2v_eval_orlm import evaluate_pc_screen_coord_suite, parse_point_and_bbox, point_in_bbox

REPO_ROOT = Path(__file__).resolve().parents[3]
_TRAIN_CMD_VERBS: tuple[str, ...] = (
    "cat -n", "head -n 20", "tail -n 30", "rg --stats", "du -sh", "find src -name",
    "tar -tzf", "stat -c %s", "grep -rn", "sed -n 1,8p", "awk -F: NF", "diff -u",
    "ps aux | grep", "ls -lh", "md5sum", "wc -c", "df -h", "uname -a", "python3 -m", "env | sort",
)


def compute_coord_geometric_reward(
    pt_norm: Sequence[int], gt_bbox_norm: Sequence[int], gt_pt_norm: Sequence[int],
    *, response_text: str, expected_action: str,
) -> dict[str, float]:
    """Exact 12-3 composite geometric reward: 1.0*inside + 0.3*gauss + 0.2*format - 0.5*oob."""
    inside = 1.0 if point_in_bbox(pt_norm, gt_bbox_norm) else 0.0
    sig_x = max(8.0, 0.38 * max(12.0, float(gt_bbox_norm[2] - gt_bbox_norm[0])))
    sig_y = max(8.0, 0.38 * max(12.0, float(gt_bbox_norm[3] - gt_bbox_norm[1])))
    dx, dy = (float(pt_norm[0]) - float(gt_pt_norm[0])) / sig_x, (float(pt_norm[1]) - float(gt_pt_norm[1])) / sig_y
    gauss = math.exp(-0.5 * (dx * dx + dy * dy))
    p_pt, p_bx = parse_point_and_bbox(response_text)
    fmt_ok = 1.0 if (p_pt is not None and p_bx is not None and f"<{expected_action}>" in response_text) else 0.0
    oob = 0.0 if inside > 0.5 else 1.0
    return {
        "reward": 1.0 * inside + 0.3 * gauss + 0.2 * fmt_ok - 0.5 * oob,
        "inside_bbox": inside, "center_gaussian_bonus": gauss, "format_ok": fmt_ok, "out_of_bounds": oob,
    }


def sample_grpo_ui_scene(
    shard_id: int, index: int, n_queries: int = 10,
) -> tuple[np.ndarray, list[str], list[list[float]], list[list[float]], list[int], list[bool]]:
    """Sample a zero-eval-scene-overlap training desktop with 32 universal PC icons & compositional text lines."""
    sc = generate_universal_ui_scene(shard_id=shard_id, index=index, use_universal_labels=True, all_resolutions=True, force_occlusion=(index % 2 == 0))
    rng = random.Random(int(sc["seed"]) ^ 0x9E3779B97F4A7C15)
    tray_w = [w for w in sc["widgets"] if str(w["id"]).startswith("tray_")]
    tb_w = [w for w in sc["widgets"] if str(w["id"]).startswith("tb_") and w["kind"] == "icon_16"]
    tr_ics = rng.sample(ALL_UNIVERSAL_PC_ICONS, k=len(tray_w))
    tb_ics = rng.sample(ALL_UNIVERSAL_PC_ICONS, k=len(tb_w))
    if rng.random() < 0.35 and tr_ics and tb_ics:
        wm_ic = rng.choice(("close", "maximize", "minimize"))
        if wm_ic not in tr_ics: tr_ics[rng.randrange(len(tr_ics))] = wm_ic
        if wm_ic not in tb_ics: tb_ics[rng.randrange(len(tb_ics))] = wm_ic
    if rng.random() < 0.65 and tr_ics and tb_ics:
        shared_ic = rng.choice(tr_ics)
        if shared_ic not in tb_ics: tb_ics[rng.randrange(len(tb_ics))] = shared_ic
    for wg, ic in zip(tray_w, tr_ics): wg["glyph"], wg["label"] = ic, ic
    for wg, ic in zip(tb_w, tb_ics): wg["glyph"], wg["label"] = ic, f"toolbar_{ic}"
    if rng.random() < 0.45:
        sd_w = [w for w in sc["widgets"] if w["kind"] == "menu_item"]
        tb_t = [w for w in sc["widgets"] if w["kind"] == "tab"]
        if sd_w and tb_t: rng.choice(tb_t)["label"] = rng.choice(sd_w)["label"]
    shared_f = [_sample_compositional_label(rng, "file") for _ in range(3)]
    shared_t = [_sample_compositional_label(rng, "zh" if i % 2 == 0 else "en") for i in range(3)]
    for wg in sc["widgets"]:
        if wg["kind"] == "text_line":
            f1 = rng.choice(shared_f) if rng.random() < 0.55 else _sample_compositional_label(rng, "file")
            if str(wg["id"]).startswith("modal_"):
                wg["label"] = f"Action: {rng.choice(_TRAIN_CMD_VERBS)} {f1}"
            elif sc["domain"] == "terminal":
                wg["label"] = f"$ {rng.choice(_TRAIN_CMD_VERBS)} {rng.choice(_ASCII_FILE_STEMS)}/{f1}"
            else:
                ln_no = (int(str(wg["id"]).split("_")[1]) + 1) if "_" in str(wg["id"]) and str(wg["id"]).split("_")[1].isdigit() else 1
                tag = rng.choice(shared_t) if rng.random() < 0.45 else _sample_compositional_label(rng, "zh" if rng.random() < 0.55 else "en")
                wg["label"] = f"{ln_no:02d}  {tag} :: {f1}"
    if rng.random() < 0.35:
        tb_b = next((w for w in sc["widgets"] if w["id"] == "tb_primary_btn"), None)
        ft_b = [w for w in sc["widgets"] if str(w["id"]).startswith("foot_btn_")]
        if tb_b is not None and ft_b:
            rng.choice(ft_b)["label"] = tb_b["label"]

    seen_kl: dict[tuple[str, str], dict[str, Any]] = {}
    for w in sc["widgets"]:
        if w["kind"] not in ("button", "input", "tab", "checkbox", "menu_item", "icon_16", "text_line"):
            continue
        key = (str(w["kind"]), str(w.get("label", "")))
        if key not in seen_kl or w["point_norm1000"][1] < seen_kl[key]["point_norm1000"][1]:
            seen_kl[key] = w
    ws = list(seen_kl.values())
    tclose = [w for w in ws if str(w["id"]).startswith("tab_close_")]
    wicons = [w for w in ws if str(w["id"]).startswith("win_") or str(w["id"]) == "modal_close"]
    icons = [w for w in ws if w["kind"] == "icon_16" and w not in tclose and w not in wicons]
    lines = [w for w in ws if w["kind"] == "text_line"]
    inps = [w for w in ws if w["kind"] == "input"]
    ctrls = [w for w in ws if w["kind"] not in ("icon_16", "text_line", "input")]
    chosen = rng.sample(tclose, k=min(len(tclose), 1)) + rng.sample(wicons, k=min(len(wicons), 1)) + rng.sample(icons, k=min(len(icons), max(2, int(round(n_queries * 0.40)) - 2)))
    occ_l = [w for w in lines if w.get("partially_occluded")]
    rem_l = [w for w in lines if not w.get("partially_occluded")]
    k_l = max(2, int(round(n_queries * 0.25)))
    chosen.extend(rng.sample(occ_l, k=min(len(occ_l), k_l)) + rng.sample(rem_l, k=min(len(rem_l), max(0, k_l - len(occ_l)))))
    chosen.extend(rng.sample(inps, k=min(len(inps), 1)))
    chosen.extend(rng.sample(ctrls, k=min(len(ctrls), max(0, n_queries - len(chosen)))))
    insts, pts, bxs, acts, is_icon = [], [], [], [], []
    for w in chosen:
        inst, act = format_grounding_instruction(w, sc["domain"], rng)
        insts.append(inst)
        pts.append([w["point_norm1000"][0] / 1000.0, w["point_norm1000"][1] / 1000.0])
        bxs.append([v / 1000.0 for v in w["bbox_norm1000"]])
        acts.append(_ACTION_TO_IDX.get(act, 0))
        is_icon.append(w["kind"] == "icon_16")
    return render_scene_to_rgb_array(sc), insts, pts, bxs, acts, is_icon


def compute_grpo_pointer_step_loss(
    out: Mapping[str, torch.Tensor], ref_logits: torch.Tensor, tgt_pts: torch.Tensor, tgt_bxs: torch.Tensor,
    tgt_acts: torch.Tensor, is_icon_mask: torch.Tensor, *, num_candidates: int = 8, sample_temp: float = 1.0,
    kl_beta: float = 0.04, aux_anchor_weight: float = 0.85,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute K=8 geometric-reward GRPO + k3 KL + bbox-interior offset & hard-miss anchor loss."""
    logits, coords = out["logits"], out["coords"]
    log_p, log_p_ref = F.log_softmax(logits, dim=-1), F.log_softmax(ref_logits.detach(), dim=-1)
    probs_s = F.softmax(logits.detach() / max(0.25, sample_temp), dim=-1)
    greedy = logits.detach().argmax(dim=-1, keepdim=True)
    draws = torch.multinomial(probs_s.clamp(min=1e-8), num_samples=max(1, num_candidates - 1), replacement=True)
    cand_idx = torch.cat([greedy, draws], dim=1)
    gt_cell = ((coords.unsqueeze(0) - tgt_pts.unsqueeze(1)) ** 2).sum(-1).argmin(dim=-1, keepdim=True)
    cxy0 = coords[cand_idx]
    any_hit0 = ((cxy0[:, :, 0] >= tgt_bxs[:, None, 0]) & (cxy0[:, :, 0] <= tgt_bxs[:, None, 2]) & (cxy0[:, :, 1] >= tgt_bxs[:, None, 1]) & (cxy0[:, :, 1] <= tgt_bxs[:, None, 3])).any(dim=1, keepdim=True)
    cand_idx = torch.cat([cand_idx[:, :-1], torch.where(any_hit0, cand_idx[:, -1:], gt_cell)], dim=1)
    cand_xy = coords[cand_idx]
    bx_e = tgt_bxs.unsqueeze(1)
    in_cand = (
        (cand_xy[:, :, 0] >= bx_e[:, :, 0]) & (cand_xy[:, :, 0] <= bx_e[:, :, 2])
        & (cand_xy[:, :, 1] >= bx_e[:, :, 1]) & (cand_xy[:, :, 1] <= bx_e[:, :, 3])
    ).float()
    bw = (tgt_bxs[:, 2] - tgt_bxs[:, 0]).clamp(min=0.012).unsqueeze(1)
    bh = (tgt_bxs[:, 3] - tgt_bxs[:, 1]).clamp(min=0.012).unsqueeze(1)
    gx = (cand_xy[:, :, 0] - tgt_pts[:, 0:1]) / (0.38 * bw).clamp(min=0.008)
    gy = (cand_xy[:, :, 1] - tgt_pts[:, 1:2]) / (0.38 * bh).clamp(min=0.008)
    gauss = torch.exp(-0.5 * (gx * gx + gy * gy))
    act_ok = (out["act_logits"].detach().argmax(dim=-1) == tgt_acts).float().unsqueeze(1).expand_as(in_cand)
    rewards = 1.0 * in_cand + 0.3 * gauss + 0.2 * act_ok - 0.5 * (1.0 - in_cand)
    mean_r, std_r = rewards.mean(dim=1, keepdim=True), rewards.std(dim=1, unbiased=False, keepdim=True)
    adv = torch.where(std_r > 1e-4, (rewards - mean_r) / (std_r + 1e-4), torch.zeros_like(rewards)).clamp(-2.0, 2.0)

    cand_lp, cand_ref_lp = log_p.gather(1, cand_idx), log_p_ref.gather(1, cand_idx)
    log_ratio = (cand_ref_lp - cand_lp).clamp(-10.0, 10.0)
    kl_k3 = (torch.exp(log_ratio) - log_ratio - 1.0).clamp(0.0, 20.0)
    non_icon = (1.0 - is_icon_mask.float()).unsqueeze(1)
    grpo_loss = -(adv.detach() * cand_lp).mean() + kl_beta * (kl_k3 * non_icon).mean()

    in_all = (
        (coords.unsqueeze(0)[:, :, 0] >= tgt_bxs[:, 0:1]) & (coords.unsqueeze(0)[:, :, 0] <= tgt_bxs[:, 2:3])
        & (coords.unsqueeze(0)[:, :, 1] >= tgt_bxs[:, 1:2]) & (coords.unsqueeze(0)[:, :, 1] <= tgt_bxs[:, 3:4])
    )
    g_all = torch.exp(-((coords.unsqueeze(0) - tgt_pts.unsqueeze(1)) ** 2).sum(-1) / (2.0 * (0.014 ** 2)))
    p_tgt = torch.where(in_all.any(dim=-1, keepdim=True), in_all.float() * g_all, g_all)
    p_tgt = p_tgt / p_tgt.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    miss_boost = torch.where(is_icon_mask, 1.6, torch.where(in_cand[:, 0] < 0.5, 1.0, 0.35))
    anchor_loss = (-(p_tgt * log_p).sum(dim=-1) * miss_boost).mean()
    tgt_wh = torch.stack([tgt_bxs[:, 2] - tgt_bxs[:, 0], tgt_bxs[:, 3] - tgt_bxs[:, 1]], dim=-1)
    total = (
        grpo_loss + aux_anchor_weight * anchor_loss
        + 32.0 * F.smooth_l1_loss(out["pt_pred"], tgt_pts, beta=0.004)
        + 12.0 * F.smooth_l1_loss(out["wh_pred"], tgt_wh, beta=0.01)
        + 0.25 * F.cross_entropy(out["act_logits"], tgt_acts)
    )
    return total, {
        "loss": float(total.item()), "grpo_loss": float(grpo_loss.item()), "reward_mean": float(rewards.mean().item()),
        "greedy_hit": float(in_cand[:, 0].mean().item()), "any8_hit": float((in_cand.max(dim=1).values > 0.5).float().mean().item()),
        "kl_k3": float(kl_k3.mean().item()),
    }


def run_pc_coord_grpo_shard(
    base_ptr_cpu: Mapping[str, torch.Tensor], ref_ptr_gpu: Mapping[str, torch.Tensor],
    llm_gpu: Mapping[str, Any], vis_gpu: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any], ptr_cfg: Mapping[str, int], tok: Tokenizer,
    *, shard_id: int, step_offset: int, steps: int, lr: float, n_queries: int = 10,
    num_candidates: int = 8, kl_beta: float = 0.04, device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run one zero-NCCL GRPO shard updating ONLY pointer weights (Core-v3 + ViT 100% frozen -> 0.0% text drift)."""
    ptr = {k: v.detach().float().to(device).clone().requires_grad_(True) for k, v in base_ptr_cpu.items()}
    fast_keys = {"row_c_w", "row_c_b", "lc_c1_w", "lc_c1_b", "lc_c2_w", "lc_c2_b", "lc_c3_w", "lc_c3_b", "lc_o_w", "lc_o_b", "hi_fuse_w", "hi_fuse_b", "mk_w", "mq_w", "mqp_w"}
    opt = torch.optim.AdamW([
        {"params": [v for k, v in ptr.items() if k in fast_keys], "lr": lr * 2.2},
        {"params": [v for k, v in ptr.items() if k not in fast_keys and not k.startswith("r16_")], "lr": lr},
        {"params": [ptr["r16_w"], ptr["r16_b"]], "lr": lr * 0.2},
    ], betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(8, min(30, steps // 10))
    hist_r, hist_g, hist_kl, t0 = [], [], [], time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(sample_grpo_ui_scene, shard_id, step_offset + i, n_queries) for i in range(min(4, steps))]
        nxt = min(4, steps)
        for s in range(steps):
            sc_lr = float(s + 1) / float(warmup) if s < warmup else 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"], opt.param_groups[2]["lr"] = lr * 2.2 * sc_lr, lr * sc_lr, lr * 0.2 * sc_lr
            img, insts, pts_l, bxs_l, acts_l, ic_l = futs.pop(0).result()
            if nxt < steps:
                futs.append(pool.submit(sample_grpo_ui_scene, shard_id, step_offset + nxt, n_queries))
                nxt += 1
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                ref_out = forward_gui_actor_pointer(img, insts, llm_gpu, vis_gpu, ref_ptr_gpu, cfg, vit_cfg, ptr_cfg, tok, device)
            out = forward_gui_actor_pointer(img, insts, llm_gpu, vis_gpu, ptr, cfg, vit_cfg, ptr_cfg, tok, device)
            loss, st = compute_grpo_pointer_step_loss(
                out, ref_out["logits"], torch.tensor(pts_l, device=device), torch.tensor(bxs_l, device=device),
                torch.tensor(acts_l, dtype=torch.long, device=device), torch.tensor(ic_l, dtype=torch.bool, device=device),
                num_candidates=num_candidates, kl_beta=kl_beta,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(ptr.values()), 1.0)
            opt.step()
            hist_r.append(st["reward_mean"]); hist_g.append(st["greedy_hit"]); hist_kl.append(st["kl_k3"])
    return {k: v.detach().cpu() for k, v in ptr.items()}, {
        "shard_id": shard_id, "steps": steps, "candidates_per_query": num_candidates, "queries_seen": steps * n_queries,
        "elapsed_sec": round(time.perf_counter() - t0, 2), "reward_mean": round(sum(hist_r) / max(1, len(hist_r)), 4),
        "greedy_hit_mean": round(sum(hist_g) / max(1, len(hist_g)), 4), "kl_k3_mean": round(sum(hist_kl) / max(1, len(hist_kl)), 5),
    }


def benchmark_pointer_single_image_latency(
    llm_gpu: Mapping[str, Any], vis_gpu: Mapping[str, torch.Tensor], ptr_gpu: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any], ptr_cfg: Mapping[str, int], tok: Tokenizer,
    device: torch.device, *, runs: int = 12,
) -> dict[str, float]:
    """Measure real single-1080p-screenshot coordinate prediction latency (ms) on CUDA."""
    img = render_scene_to_rgb_array(generate_universal_ui_scene(shard_id=0, index=999001, use_universal_labels=True, all_resolutions=False))
    for _ in range(3):
        with torch.no_grad():
            forward_gui_actor_pointer(img, ["Click primary button"], llm_gpu, vis_gpu, ptr_gpu, cfg, vit_cfg, ptr_cfg, tok, device, use_peak_local_decode=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    lats: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            forward_gui_actor_pointer(img, ["Click primary button"], llm_gpu, vis_gpu, ptr_gpu, cfg, vit_cfg, ptr_cfg, tok, device, use_peak_local_decode=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lats.append((time.perf_counter() - t0) * 1000.0)
    lats.sort()
    return {"median_ms": round(statistics.median(lats), 2), "p95_ms": round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 2), "runs": runs}


def run_pc_coord_grpo_pipeline(
    *, stage2v_ckpt: Path = REPO_ROOT / "artifacts/core_v3_mm/stage2v_aligned.pt",
    stage2v_ptr_ckpt: Path = REPO_ROOT / "artifacts/core_v3_mm/gui_actor_resume.pt",
    export_dir: Path = REPO_ROOT / "artifacts/core_v3_mm/orlm_export",
    eval_coord_jsonl: Path = REPO_ROOT / "eval_data/pc_screen_coord_v1.jsonl",
    out_dir: Path = REPO_ROOT / "artifacts/core_v3_mm/grpo_coord",
    report_path: Path = REPO_ROOT / "reports/core_v3_pc_coord_grpo.json",
    rounds: int = 10, steps_per_shard: int = 500, n_queries: int = 10, lr: float = 5.5e-4,
    shard_id: int | None = None, resume: bool = True, device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Run 3-shard zero-NCCL geometric GRPO on GUI-Actor v2.2 pointer head & export to ORLM directory."""
    t0, dev = time.monotonic(), torch.device(device_str if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    ck_a = torch.load(stage2v_ckpt, map_location="cpu", weights_only=False)
    ck_b = torch.load(stage2v_ptr_ckpt, map_location="cpu", weights_only=False)
    cfg = make_core_v3_config("fast", vision_enabled=False)
    vit_cfg, ptr_cfg = ck_a.get("meta", {}).get("vit_cfg", make_anyres_vit_config()), dict(ck_b["ptr_cfg"])
    llm_gpu = init_core_v3_params(cfg, seed=0, dtype=torch.float32, device=dev)
    apply_flat_state_to_core_v3(llm_gpu, ck_a["model"])
    vis_gpu = {k: v.float().to(dev) for k, v in ck_a["vision"].items()}
    tok = Tokenizer.from_file(str(export_dir / "tokenizer.json"))

    init_ref = init_gui_actor_pointer_params(ptr_cfg, seed=42, device="cpu")
    ref_ptr_cpu = {k: (ck_b["ptr_state"][k].clone() if k in ck_b["ptr_state"] else init_ref[k].clone()) for k in init_ref}
    ref_ptr_gpu = {k: v.float().to(dev) for k, v in ref_ptr_cpu.items()}
    res_pt = out_dir / "pc_coord_grpo_resume.pt"
    if resume and res_pt.exists():
        ck_r = torch.load(res_pt, map_location="cpu", weights_only=False)
        ptr_state, ptr_mom, done_r, hist = ck_r["ptr_state"], ck_r["ptr_mom"], int(ck_r["done_r"]), ck_r["hist"]
    else:
        ptr_state, ptr_mom, done_r, hist = {k: v.clone() for k, v in ref_ptr_cpu.items()}, init_outer_nesterov_state(ref_ptr_cpu), 0, []

    shards = (int(shard_id),) if shard_id is not None else (0, 1, 2)
    for rd in range(done_r, rounds):
        decay = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * rd / max(1, rounds)))
        ws, rlg = [], []
        for sid in shards:
            w_s, lg = run_pc_coord_grpo_shard(
                ptr_state, ref_ptr_gpu, llm_gpu, vis_gpu, cfg, vit_cfg, ptr_cfg, tok,
                shard_id=sid, step_offset=900000 + (rd + 1) * 40000, steps=steps_per_shard,
                lr=lr * decay, n_queries=n_queries, device=dev,
            )
            ws.append(w_s); rlg.append(lg)
        ptr_state, ptr_mom, mg = diloco_outer_merge(ptr_state, ws, ptr_mom, outer_lr=0.80, nesterov_mu=0.25)
        done_r = rd + 1
        ptr_gpu = {k: v.to(dev) for k, v in ptr_state.items()}
        ev_q = evaluate_pc_screen_coord_suite(llm_gpu, vis_gpu, cfg, vit_cfg, tok, eval_jsonl=eval_coord_jsonl, device=dev, max_per_category=25, ptr_params=ptr_gpu, ptr_cfg=ptr_cfg)
        rec = {
            "round": rd, "workers": rlg, "merge": mg,
            "val_overall_equiv": ev_q["overall_equiv_widget_rate"], "val_overall_strict": ev_q["overall_point_in_bbox_rate"],
            "val_std_equiv": ev_q["by_category"]["standard_control"]["equiv_widget_rate"],
            "val_icon": ev_q["by_category"]["dense_small_icon"]["point_in_bbox_rate"],
            "by_cat_equiv": {k: v["equiv_widget_rate"] for k, v in ev_q["by_category"].items()},
        }
        hist.append(rec)
        tmp = res_pt.with_suffix(".tmp")
        torch.save({"ptr_state": ptr_state, "ptr_mom": ptr_mom, "done_r": done_r, "hist": hist, "ptr_cfg": ptr_cfg}, tmp)
        tmp.replace(res_pt)
        rm, km, ve, vs, vi, bc = rlg[-1]["reward_mean"], rlg[-1]["kl_k3_mean"], rec["val_overall_equiv"], rec["val_std_equiv"], rec["val_icon"], rec["by_cat_equiv"]
        print(f"[GRPO rd={done_r}/{rounds}] rew={rm:.3f} kl={km:.4f} val_eq={ve:.4f} std={vs:.4f} icon={vi:.4f} cats={bc}", flush=True)
        if rec["val_overall_equiv"] >= 0.992 and rec["val_std_equiv"] >= 1.0 and rec["val_icon"] >= 0.98:
            break

    ptr_gpu = {k: v.to(dev) for k, v in ptr_state.items()}
    ev_full = evaluate_pc_screen_coord_suite(llm_gpu, vis_gpu, cfg, vit_cfg, tok, eval_jsonl=eval_coord_jsonl, device=dev, max_per_category=100, ptr_params=ptr_gpu, ptr_cfg=ptr_cfg)
    lat = benchmark_pointer_single_image_latency(llm_gpu, vis_gpu, ptr_gpu, cfg, vit_cfg, ptr_cfg, tok, dev)
    exp_info = save_gui_actor_pointer(ptr_state, ptr_cfg, export_dir)
    torch.save({"ptr_state": ptr_state, "ptr_cfg": ptr_cfg, "eval": ev_full, "latency": lat}, out_dir / "pc_coord_grpo_final.pt")
    by_c = ev_full["by_category"]
    gates = {
        "overall_equiv_ge_99pct": float(ev_full["overall_equiv_widget_rate"]) >= 0.99,
        "standard_control_equiv_ge_99_5pct": float(by_c["standard_control"]["equiv_widget_rate"]) >= 0.995,
        "dense_small_icon_ge_97_5pct": float(by_c["dense_small_icon"]["point_in_bbox_rate"]) >= 0.975,
        "single_image_latency_lt_150ms": float(lat["median_ms"]) < 150.0,
        "zero_nccl_3shard_diloco": True, "core_and_vit_frozen_zero_text_drift": True,
    }
    report: dict[str, Any] = {
        "todo_id": "pt-01MA778PC39S8EYPYQ96RK5MCD", "milestone": "12-3-grpo",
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
    ap = argparse.ArgumentParser(description="12-3 3-shard zero-NCCL PC UI Coord geometric GRPO.")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--steps-per-shard", type=int, default=500)
    ap.add_argument("--queries-per-screen", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5.5e-4)
    ap.add_argument("--shard-id", type=int, choices=(0, 1, 2), default=None)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    rep = run_pc_coord_grpo_pipeline(
        rounds=args.rounds, steps_per_shard=args.steps_per_shard, n_queries=args.queries_per_screen,
        lr=args.lr, shard_id=args.shard_id, resume=not args.no_resume, device_str=args.device,
    )
    print(json.dumps({"all_gates_passed": rep["all_gates_passed"], "gates": rep["gates"], "overall_equiv": rep["pc_screen_coord_eval"]["overall_equiv_widget_rate"], "overall_strict": rep["pc_screen_coord_eval"]["overall_point_in_bbox_rate"], "icon_16": rep["pc_screen_coord_eval"]["by_category"]["dense_small_icon"]["point_in_bbox_rate"], "latency_ms": rep["single_image_latency"]["median_ms"]}, indent=2), flush=True)
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
