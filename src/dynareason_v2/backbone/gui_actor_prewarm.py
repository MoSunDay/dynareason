#!/usr/bin/env python3
"""Pure-functional Stage 2 Foveated Glimpse perception pre-warmers (40x40 Icon CNN + Conv1D Native-Strip OCR, <=180L, 0 class)."""

from __future__ import annotations

import math
import random
import time
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from ..data_pipeline.pc_ui_icon_glyphs import ALL_UNIVERSAL_PC_ICONS
from ..data_pipeline.pc_ui_scene_renderer import render_scene_to_rgb_array
from .anyres_screen_vit import extract_merged_patches_tensor, forward_anyres_vit_blocks
from .gui_actor_glimpse import _sample_native_crops, _score_native_strip_ocr, _unmerge_strip
from .gui_actor_pointer import _encode_queries_frozen_core
from .pc_coord_grpo import sample_grpo_ui_scene
from .stage2v_data_pack import generate_universal_ui_scene


def prewarm_glimpse_icon_branch(
    gl_state: Mapping[str, torch.Tensor], llm_gpu: Mapping[str, Any], cfg: Mapping[str, Any], tok: Tokenizer,
    device: torch.device, *, n_scenes: int = 420, epochs: int = 26, lr: float = 2.0e-3,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Fast 30s pre-warm of 40x40 micro-icon CNN + raw h_chr 1D-conv on 100% disjoint training icon crops (+-10px jitter)."""
    t0 = time.perf_counter()
    tc_lbls = [f"close_mod_{j}.py" for j in range(6)] + [f"close_cfg_{j}.json" for j in range(4)] + ["close_主面板", "close_日志流", "close_任务队列", "close_网络监控"]
    all_lbls = list(ALL_UNIVERSAL_PC_ICONS) + [f"toolbar_{g}" for g in ALL_UNIVERSAL_PC_ICONS] + ["window_close", "window_maximize", "window_minimize", "modal_close"] + tc_lbls
    lbl_to_g = {g: i for i, g in enumerate(ALL_UNIVERSAL_PC_ICONS)}
    for i, g in enumerate(ALL_UNIVERSAL_PC_ICONS):
        lbl_to_g[f"toolbar_{g}"] = i
    c_idx = ALL_UNIVERSAL_PC_ICONS.index("close")
    lbl_to_g.update({"window_close": c_idx, "modal_close": c_idx, "window_maximize": ALL_UNIVERSAL_PC_ICONS.index("maximize"), "window_minimize": ALL_UNIVERSAL_PC_ICONS.index("minimize"), **{t: c_idx for t in tc_lbls}})
    with torch.no_grad():
        _, _, h_all, m_all = _encode_queries_frozen_core([f"Click '{s}'" for s in all_lbls], llm_gpu, cfg, tok, device)
    lbl_to_idx = {s: i for i, s in enumerate(all_lbls)}

    crops_l, y_cls_l, y_lbl_l, y_off_l = [], [], [], []
    for k in range(n_scenes):
        sc = generate_universal_ui_scene(shard_id=k % 3, index=2200000 + k, use_universal_labels=True, all_resolutions=True)
        rng = random.Random(int(sc["seed"]) ^ 0xA5A5A5A5)
        tw = [w for w in sc["widgets"] if str(w["id"]).startswith("tray_")]
        tb = [w for w in sc["widgets"] if str(w["id"]).startswith("tb_") and w["kind"] == "icon_16"]
        wn = [w for w in sc["widgets"] if (str(w["id"]).startswith("win_") or str(w["id"]) == "modal_close") and w["kind"] == "icon_16"]
        tc = [w for w in sc["widgets"] if str(w["id"]).startswith("tab_close_") and w["kind"] == "icon_16"]
        for wg, ic in zip(tw, rng.sample(ALL_UNIVERSAL_PC_ICONS, k=len(tw))): wg["glyph"], wg["label"] = ic, ic
        for wg, ic in zip(tb, rng.sample(ALL_UNIVERSAL_PC_ICONS, k=len(tb))): wg["glyph"], wg["label"] = ic, f"toolbar_{ic}"
        for wg in tc: wg["label"] = rng.choice(tc_lbls)
        img_chw = torch.from_numpy(render_scene_to_rgb_array(sc).copy()).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0
        h_i, w_i = float(sc["height"]), float(sc["width"])
        pts_b = []
        for wg in tw + tb + wn + tc:
            jx_px, jy_px = rng.uniform(-10.0, 10.0), rng.uniform(-10.0, 10.0)
            pts_b.append([wg["point_norm1000"][0] / 1000.0 + jx_px / w_i, wg["point_norm1000"][1] / 1000.0 + jy_px / h_i])
            y_cls_l.append(lbl_to_g[wg["label"]]); y_lbl_l.append(lbl_to_idx[wg["label"]]); y_off_l.append([-jx_px, -jy_px])
        crops_l.append(_sample_native_crops(img_chw, torch.tensor(pts_b, device=device), out_h=40, out_w=40, span_w_px=40.0, span_h_px=40.0).half().cpu())

    x_all = torch.cat(crops_l, dim=0)
    y_cls = torch.tensor(y_cls_l, dtype=torch.long, device=device)
    y_lbl = torch.tensor(y_lbl_l, dtype=torch.long, device=device)
    y_off = torch.tensor(y_off_l, dtype=torch.float32, device=device)
    gl = {k: v.detach().float().to(device).clone().requires_grad_(True) for k, v in gl_state.items()}
    ic_keys = [k for k in gl if k.startswith(("gl_ic", "gl_cq")) and not k.startswith("gl_ic_f_")]
    opt = torch.optim.AdamW([gl[k] for k in ic_keys], lr=lr, weight_decay=0.01)
    n_tot = len(x_all); n_tr = int(n_tot * 0.88)

    def _enc_q() -> torch.Tensor:
        hc_in = (h_all * m_all.unsqueeze(-1)).transpose(1, 2)
        cq = F.gelu(F.conv1d(hc_in, gl["gl_cq1_w"], gl["gl_cq1_b"], padding=1))
        cq_mx = cq.masked_fill(m_all.unsqueeze(1) == 0, -1e4).amax(dim=-1)
        cq_av = (cq * m_all.unsqueeze(1)).sum(dim=-1) / m_all.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return F.normalize(F.gelu(F.linear(torch.cat([cq_mx, cq_av], dim=-1), gl["gl_cq2_w"], gl["gl_cq2_b"])), dim=-1)

    def _enc_c(c0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c6 = torch.cat([c0, (c0 - F.avg_pool2d(c0, 15, stride=1, padding=7)).abs()], dim=1)
        f = F.max_pool2d(F.gelu(F.group_norm(F.conv2d(c6, gl["gl_ic1_w"], gl["gl_ic1_b"], padding=1), 6, gl["gl_ic1_gw"], gl["gl_ic1_gb"])), 2)
        f = F.max_pool2d(F.gelu(F.group_norm(F.conv2d(f, gl["gl_ic2_w"], gl["gl_ic2_b"], padding=1), 8, gl["gl_ic2_gw"], gl["gl_ic2_gb"])), 2)
        f = F.max_pool2d(F.gelu(F.group_norm(F.conv2d(f, gl["gl_ic3_w"], gl["gl_ic3_b"], padding=1), 8, gl["gl_ic3_gw"], gl["gl_ic3_gb"])), 2)
        raw_f = F.gelu(F.linear(f.reshape(c0.shape[0], -1), gl["gl_ic_fc1_w"], gl["gl_ic_fc1_b"]))
        return F.normalize(raw_f, dim=-1), 14.0 * torch.tanh(F.linear(raw_f, gl["gl_ic_xy_w"], gl["gl_ic_xy_b"]))

    for ep in range(epochs):
        opt.param_groups[0]["lr"] = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, 128):
            idx = perm[i : i + 128]; idx_g = idx.to(device)
            opt.zero_grad(set_to_none=True)
            qn_e = _enc_q(); fn_e, off_p = _enc_c(x_all[idx].to(device).float())
            sim_qb = (qn_e[y_lbl[idx_g]] @ fn_e.T) * 12.0
            same_g = y_cls[idx_g].unsqueeze(1) == y_cls[idx_g].unsqueeze(0)
            loss_q = (-torch.logsumexp(F.log_softmax(sim_qb, dim=-1).masked_fill(~same_g, -1e4), dim=-1)).mean()
            loss = 0.5 * F.cross_entropy((fn_e @ qn_e[:32].T) * 12.0, y_cls[idx_g]) + 0.5 * F.cross_entropy((fn_e @ qn_e[32:64].T) * 12.0, y_cls[idx_g]) + 0.7 * loss_q + 0.35 * F.smooth_l1_loss(off_p, y_off[idx_g], beta=1.0)
            loss.backward(); torch.nn.utils.clip_grad_norm_([gl[k] for k in ic_keys], 1.0); opt.step()

    with torch.no_grad():
        qn_e = _enc_q(); fn_v, off_v = _enc_c(x_all[n_tr:].to(device).float())
        acc_tray = float(((fn_v @ qn_e[:32].T).argmax(-1) == y_cls[n_tr:]).float().mean().item())
        acc_tb = float(((fn_v @ qn_e[32:64].T).argmax(-1) == y_cls[n_tr:]).float().mean().item())
        px_mae = float((off_v - y_off[n_tr:]).abs().mean().item())
    return {k: v.detach().cpu() for k, v in gl.items()}, {"val_icon32_tray_acc": round(acc_tray, 4), "val_icon32_tb_acc": round(acc_tb, 4), "val_snap_px_mae": round(px_mae, 2), "n_crops": n_tot, "elapsed_sec": round(time.perf_counter() - t0, 2)}


def prewarm_glimpse_strip_ocr(
    gl_state: Mapping[str, torch.Tensor], llm_gpu: Mapping[str, Any], vis_gpu: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any], tok: Tokenizer, device: torch.device,
    *, n_scenes: int = 440, epochs: int = 22, lr: float = 2.4e-3,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Fast 50s contrastive pre-warm of Conv1D Native-Strip OCR aligner on exact c_loc/c_row geometries (0% eval overlap)."""
    t0 = time.perf_counter()
    v_blks = min(10, int(vit_cfg.get("depth", 10)))
    feats_l, qchr_l, mchr_l = [], [], []
    for k in range(n_scenes):
        img, insts, pts_l, bxs_l, _, ic_l = sample_grpo_ui_scene(k % 3, 2500000 + k, n_queries=14)
        keep = [i for i, (ic, s) in enumerate(zip(ic_l, insts)) if (not ic) or ("close_" in s)]
        if len(keep) < 4:
            continue
        rng = random.Random(2500000 + k * 7919)
        img_chw = torch.from_numpy(img.copy()).to(device=device, dtype=torch.float32).permute(2, 0, 1).div(255.0)
        w_i, h_i = float(img.shape[1]), float(img.shape[0])
        pts_k, sp_k, sh_k, inst_k = [], [], [], []
        for i in keep:
            bx, s = bxs_l[i], insts[i]
            bw_px = (bx[2] - bx[0]) * w_i
            px, py = pts_l[i][0] + rng.uniform(-6.0, 6.0) / w_i, pts_l[i][1] + rng.uniform(-3.0, 3.0) / h_i
            pts_k.append([max(0.0, min(1.0, px)), max(0.0, min(1.0, py))])
            if "close_" in s:
                sp_k.append(190.0); sh_k.append(-92.0)
            elif bw_px > 420.0 and rng.random() < 0.72:
                sp_k.append(min(560.0, w_i * 0.35)); sh_k.append(-min(w_i * 0.27, 680.0))
            else:
                sp_k.append(340.0); sh_k.append(-115.0)
            inst_k.append(s)
        with torch.no_grad():
            c_st = _sample_native_crops(img_chw, torch.tensor(pts_k, device=device), out_h=32, out_w=320, span_w_px=torch.tensor(sp_k, device=device), span_h_px=30.0, shift_x_px=torch.tensor(sh_k, device=device))
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                hm = forward_anyres_vit_blocks(extract_merged_patches_tensor((c_st - 0.5) * 2.0, vit_cfg), 2, 20, vis_gpu, vit_cfg, num_blocks=v_blks)
            h2d = _unmerge_strip(hm.float(), 2, 20)
            _, _, h_c, m_c = _encode_queries_frozen_core(inst_k, llm_gpu, cfg, tok, device)
        feats_l.append(h2d.half().cpu()); qchr_l.append(h_c.half().cpu()); mchr_l.append(m_c.half().cpu())

    gl = {k: v.detach().float().to(device).clone().requires_grad_(True) for k, v in gl_state.items()}
    nv_keys = [k for k in gl if k.startswith(("gl_nv", "gl_nq"))]
    opt = torch.optim.AdamW([gl[k] for k in nv_keys], lr=lr, weight_decay=0.01)
    n_sc = len(feats_l); n_tr = max(1, int(n_sc * 0.90))

    for ep in range(epochs):
        opt.param_groups[0]["lr"] = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
        order = list(range(n_tr)); random.Random(ep + 99).shuffle(order)
        for i in range(0, n_tr, 4):
            idxs = order[i : i + 4]
            hb = torch.cat([feats_l[j] for j in idxs], 0).to(device).float()
            mc_max = max(qchr_l[j].shape[1] for j in idxs)
            qb = torch.cat([F.pad(qchr_l[j], (0, 0, 0, mc_max - qchr_l[j].shape[1])) for j in idxs], 0).to(device).float()
            mb = torch.cat([F.pad(mchr_l[j], (0, mc_max - mchr_l[j].shape[1])) for j in idxs], 0).to(device).float()
            opt.zero_grad(set_to_none=True)
            sc = _score_native_strip_ocr(hb, 0, qb, mb, gl) * 14.0
            tgt = torch.arange(sc.shape[0], device=device)
            loss = 0.5 * (F.cross_entropy(sc, tgt) + F.cross_entropy(sc.T, tgt))
            loss.backward(); torch.nn.utils.clip_grad_norm_([gl[k] for k in nv_keys], 1.0); opt.step()

    with torch.no_grad():
        val_hits, val_tot = 0, 0
        for j in range(n_tr, n_sc):
            hb, qb, mb = feats_l[j].to(device).float(), qchr_l[j].to(device).float(), mchr_l[j].to(device).float()
            sc = _score_native_strip_ocr(hb, 0, qb, mb, gl)
            val_hits += int((sc.argmax(dim=-1) == torch.arange(sc.shape[0], device=device)).sum().item())
            val_tot += int(sc.shape[0])
    return {k: v.detach().cpu() for k, v in gl.items()}, {"val_screen_strip_top1": round(val_hits / max(1, val_tot), 4), "n_strips": sum(x.shape[0] for x in feats_l), "elapsed_sec": round(time.perf_counter() - t0, 2)}
