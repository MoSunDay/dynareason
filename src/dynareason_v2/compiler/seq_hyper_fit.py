"""Closed-form e_0 abstain-nullspace router whitening and tied-symmetric dual-GEP step metric (0 class)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _collect_seq_xy(
    cache: list[dict[str, Any]],
    p_router: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    x_r, y_r, c_f, lens = [], [], [], []
    for r in cache:
        x_r.append(F.normalize(r["ha"][0, : r["p_len"]].float().mean(dim=0), dim=0, eps=1e-8))
        y_r.append(F.normalize(F.linear(r["fa"]["sem_anchor"].float().cpu(), p_router), dim=0, eps=1e-8))
        for ids_seq, fdict in ((r["a_ids"], r["fa"]), (r["b_ids"], r["fb"])):
            n_t = len(ids_seq)
            lens.append(n_t)
            c_f.append(fdict["ctx_vecs"][:n_t].float().cpu())
    return torch.stack(x_r), torch.stack(y_r), torch.cat(c_f, dim=0), lens


def _eval_tied_conj_margins(
    cf: torch.Tensor, lens: list[int], p_ctx: torch.Tensor, p_ctx2: torch.Tensor,
) -> tuple[float, float]:
    pos_v, neg_v, off = [], [], 0
    with torch.no_grad():
        ks_all = F.normalize(F.linear(cf, p_ctx), dim=-1, eps=1e-8)
        kr_all = F.normalize(F.linear(cf, p_ctx2), dim=-1, eps=1e-8)
        for n_t in lens:
            ks, kr = ks_all[off : off + n_t], kr_all[off : off + n_t]
            off += n_t
            conj = torch.minimum(ks @ ks.T, kr @ kr.T)
            eye_n = torch.eye(n_t, dtype=torch.bool, device=conj.device)
            pos_v.append(conj[eye_n])
            if n_t > 1:
                neg_v.append(conj.masked_fill(eye_n, -9.0).max(dim=-1).values)
    pt, nt = torch.cat(pos_v), torch.cat(neg_v)
    return float(pt.quantile(0.05).item()), float(nt.quantile(0.95).item())


def fit_whitened_projections_and_ridge(
    tr_fit: list[dict[str, Any]],
    tr_val: list[dict[str, Any]],
    abs_cache: list[dict[str, Any]],
    h_phi: dict[str, torch.Tensor],
    top_hook: dict[str, Any],
) -> dict[str, float]:
    """Fit e_0 abstain-nullspace router and tied-symmetric dual-GEP step metric strictly on tr_fit."""
    dev = h_phi["router_sem_w"].device
    r_dim = int(h_phi["router_sem_w"].shape[0])
    f_dim, d_model = int(h_phi["seq_ctx_proj"].shape[0]), int(h_phi["seq_ctx_proj"].shape[1])
    eye_d = torch.eye(d_model)

    sem_list, ctx_all, diff_all, wseq_all = [], [], [], []
    for r in tr_fit:
        sem_list.append(r["fa"]["sem_anchor"].float().cpu())
        for ids_seq, fdict in ((r["a_ids"], r["fa"]), (r["b_ids"], r["fb"])):
            cs = fdict["ctx_vecs"][: len(ids_seq)].float().cpu()
            ctx_all.append(cs)
            if len(ids_seq) > 1:
                diff_all.append(cs[1:] - cs[:-1])
            wseq_all.append(cs - cs.mean(dim=0, keepdim=True))

    # 1. Mean-nullspace ZCA semantic router with reserved dim-0 orthogonal abstain null-axis e_0
    s_sem = torch.stack(sem_list)
    mu_u = F.normalize(s_sem.mean(dim=0, keepdim=True), dim=-1, eps=1e-8)
    proj_null = eye_d - mu_u.T @ mu_u
    s_proj = s_sem @ proj_null
    es, us = torch.linalg.eigh((s_proj.T @ s_proj) / s_proj.shape[0])
    s_idx = torch.argsort(es, descending=True)[: r_dim - 1]
    e_top = es[s_idx].clamp(min=0.0)
    reg_r = max(5e-4, float(e_top[min(32, len(e_top) - 1)].item()) * 0.25)
    wiener = (e_top + reg_r).rsqrt()
    p_sub = ((us[:, s_idx] * wiener.unsqueeze(0)).T) @ proj_null
    p_router = torch.cat([torch.zeros(1, d_model, dtype=torch.float32), p_sub], dim=0)

    # 2. Dual orthogonal GEP step-discriminant whitening on tr_fit ctx_vecs only
    xc, dc, wc = torch.cat(ctx_all, dim=0), torch.cat(diff_all, dim=0), torch.cat(wseq_all, dim=0)
    s_all, s_d, s_w = (xc.T @ xc) / xc.shape[0], (dc.T @ dc) / dc.shape[0], (wc.T @ wc) / wc.shape[0]
    eb, ub = torch.linalg.eigh(s_all + 0.05 * eye_d)
    inv_sqrt = ub @ torch.diag(eb.clamp(min=1e-6).rsqrt()) @ ub.T
    ea, ua = torch.linalg.eigh(inv_sqrt @ s_d @ inv_sqrt)
    ea_ord = torch.argsort(ea, descending=True)

    v1 = inv_sqrt @ ua[:, ea_ord[:f_dim]]
    p_ctx = (v1 * (v1.T @ (s_w + 0.05 * eye_d) @ v1).diag().clamp(min=1e-5).rsqrt().unsqueeze(0)).T.contiguous()

    q1_ortho, _ = torch.linalg.qr(p_ctx.T)
    proj_c = eye_d - q1_ortho @ q1_ortho.T
    s_w2 = proj_c @ s_w @ proj_c
    eb2, ub2 = torch.linalg.eigh(proj_c @ s_all @ proj_c + 0.05 * eye_d)
    inv_sqrt2 = ub2 @ torch.diag(eb2.clamp(min=1e-6).rsqrt()) @ ub2.T
    ea2, ua2 = torch.linalg.eigh(inv_sqrt2 @ s_w2 @ inv_sqrt2)
    v2 = proj_c @ (inv_sqrt2 @ ua2[:, torch.argsort(ea2, descending=True)[:f_dim]])
    p_ctx2 = (v2 * (v2.T @ (s_w + 0.05 * eye_d) @ v2).diag().clamp(min=1e-5).rsqrt().unsqueeze(0)).T.contiguous()

    # 3. Closed-form e_0-anchored router ridge on tr_fit + abs_cache (selected on tr_val)
    xr_fit, yr_fit, cf_fit, fit_lens = _collect_seq_xy(tr_fit, p_router)
    xr_val, yr_val, cf_val, val_lens = _collect_seq_xy(tr_val, p_router)
    x_abs_n = F.normalize(torch.stack([a["h"][0].float().mean(dim=0) for a in abs_cache]), dim=-1, eps=1e-8)
    e0_abs = torch.zeros((len(abs_cache), r_dim), dtype=torch.float32)
    e0_abs[:, 0] = 1.0

    best_wr, best_r_score = None, -9.0
    xtx = xr_fit.T @ xr_fit + 4.0 * (x_abs_n.T @ x_abs_n)
    xty = xr_fit.T @ yr_fit + 4.0 * (x_abs_n.T @ e0_abs)
    for lam in (0.1, 0.4, 1.5, 4.0, 10.0):
        cand = torch.linalg.solve(xtx + lam * eye_d, xty)
        qv = F.normalize(xr_val @ cand, dim=-1, eps=1e-8)
        sim = qv @ yr_val.T
        acc = float((sim.argmax(dim=-1) == torch.arange(len(yr_val))).float().mean().item())
        onto_min = float(sim.diag().quantile(0.05).item())
        abs_max = float(F.normalize(x_abs_n @ cand, dim=-1, eps=1e-8).matmul(yr_val.T).max().item())
        sc = acc + 0.8 * (onto_min - abs_max)
        if sc > best_r_score:
            best_r_score, best_wr = sc, cand
    wr = best_wr

    # 4. Tied-symmetric step metric refinement (q_subj == seq_ctx_proj, q_rel == seq_prev_proj -> diag === 1.0000!)
    p1_g = p_ctx.to(dev).detach().clone().requires_grad_(True)
    p2_g = p_ctx2.to(dev).detach().clone().requires_grad_(True)
    p1_0, p2_0 = p1_g.detach().clone(), p2_g.detach().clone()
    cf_g, cf_vg = cf_fit.to(dev), cf_val.to(dev)
    opt_m = torch.optim.AdamW([p1_g, p2_g], lr=4e-3, weight_decay=1e-3)

    vp05_0, vn95_0 = _eval_tied_conj_margins(cf_vg, val_lens, p1_g.detach(), p2_g.detach())
    best_pack = (p_ctx.clone(), p_ctx2.clone(), vp05_0, vn95_0)
    for ep_i in range(90):
        opt_m.zero_grad(set_to_none=True)
        ks_all = F.normalize(F.linear(cf_g, p1_g), dim=-1, eps=1e-8)
        kr_all = F.normalize(F.linear(cf_g, p2_g), dim=-1, eps=1e-8)
        loss_terms, off = [], 0
        for n_t in fit_lens:
            ks, kr = ks_all[off : off + n_t], kr_all[off : off + n_t]
            off += n_t
            if n_t <= 1:
                continue
            conj = torch.minimum(ks @ ks.T, kr @ kr.T)
            eye_n = torch.eye(n_t, dtype=torch.bool, device=dev)
            neg_off = conj.masked_fill(eye_n, -9.0)
            loss_terms.append(F.relu(neg_off.max(dim=-1).values - 0.15).pow(2).mean() + 0.5 * F.relu(neg_off - 0.35).pow(2).mean())
        reg = 0.015 * ((p1_g - p1_0).pow(2).mean() + (p2_g - p2_0).pow(2).mean())
        (torch.stack(loss_terms).mean() + reg).backward()
        torch.nn.utils.clip_grad_norm_([p1_g, p2_g], 2.0)
        opt_m.step()
        if (ep_i + 1) % 6 == 0:
            vp05, vn95 = _eval_tied_conj_margins(cf_vg, val_lens, p1_g.detach(), p2_g.detach())
            if (vp05 - vn95) > (best_pack[2] - best_pack[3]):
                best_pack = (p1_g.detach().cpu().clone(), p2_g.detach().cpu().clone(), vp05, vn95)

    p_ctx_f, p_ctx2_f, pos_p05, neg_p95 = best_pack
    best_th = round(max(0.75, min(0.92, 0.55 * pos_p05 + 0.45 * neg_p95)), 4)
    with torch.no_grad():
        h_phi["router_sem_w"].copy_(p_router.to(dev))
        h_phi["seq_ctx_proj"].copy_(p_ctx_f.to(dev))
        h_phi["seq_prev_proj"].copy_(p_ctx2_f.to(dev))
        h_phi["seq_rel_proj"].zero_()
        top_hook["router"]["q_proj"].copy_(wr.T.to(dev))
        top_hook["fact_query"]["q_subj"].copy_(p_ctx_f.to(dev))
        top_hook["fact_query"]["q_rel"].copy_(p_ctx2_f.to(dev))
        top_hook["fact_query"]["log_tau"].fill_(math.log(64.0))
        top_hook["fact_query"]["bias"].fill_(-64.0 * best_th)
    return {"best_th": best_th, "val_pos_p05": round(pos_p05, 4), "val_neg_p95": round(neg_p95, 4)}
