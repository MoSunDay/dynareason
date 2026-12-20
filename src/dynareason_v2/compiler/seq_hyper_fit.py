"""Closed-form mean-nullspace router whitening, dual-GEP step discriminant, and margin-refined ridge alignment (0 class)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _collect_seq_xy(
    cache: list[dict[str, Any]],
    p_router: torch.Tensor,
    p_ctx: torch.Tensor,
    p_ctx2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    x_r, y_r, x_f, c_f, y_subj, y_rel, lens = [], [], [], [], [], [], []
    for r in cache:
        p_end = r["p_len"] - 1
        x_r.append(r["ha"][0, p_end].float())
        y_r.append(F.normalize(F.linear(r["fa"]["sem_anchor"].float().cpu(), p_router), dim=0, eps=1e-8))
        for h_full, ids_seq, fdict in ((r["ha"], r["a_ids"], r["fa"]), (r["hb"], r["b_ids"], r["fb"])):
            n_t = len(ids_seq)
            lens.append(n_t)
            x_f.append(h_full[0, p_end : p_end + n_t].float())
            cv = fdict["ctx_vecs"][:n_t].float().cpu()
            c_f.append(cv)
            y_subj.append(F.normalize(F.linear(cv, p_ctx), dim=-1, eps=1e-8))
            y_rel.append(F.normalize(F.linear(cv, p_ctx2), dim=-1, eps=1e-8))
    return (
        torch.stack(x_r), torch.stack(y_r), torch.cat(x_f, dim=0), torch.cat(c_f, dim=0),
        torch.cat(y_subj, dim=0), torch.cat(y_rel, dim=0), lens,
    )


def _eval_conj_margins(
    xf: torch.Tensor, cf: torch.Tensor, lens: list[int],
    p_ctx: torch.Tensor, p_ctx2: torch.Tensor, ws: torch.Tensor, wl: torch.Tensor,
) -> tuple[float, float]:
    pos_v, neg_v, off = [], [], 0
    with torch.no_grad():
        for n_t in lens:
            x_s, c_s = xf[off : off + n_t], cf[off : off + n_t]
            off += n_t
            qs = F.normalize(x_s @ ws, dim=-1, eps=1e-8)
            qr = F.normalize(x_s @ wl, dim=-1, eps=1e-8)
            ks = F.normalize(F.linear(c_s, p_ctx), dim=-1, eps=1e-8)
            kr = F.normalize(F.linear(c_s, p_ctx2), dim=-1, eps=1e-8)
            conj = torch.minimum(qs @ ks.T, qr @ kr.T)
            eye_n = torch.eye(n_t, dtype=torch.bool, device=conj.device)
            pos_v.append(conj[eye_n])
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
    """Fit mean-nullspace router, dual-GEP ctx projections, and margin-refined ridge queries strictly on tr_fit."""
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

    # 1. Mean-nullspace Wiener-tapered semantic router whitening on tr_fit only
    s_sem = torch.stack(sem_list)
    mu_u = F.normalize(s_sem.mean(dim=0, keepdim=True), dim=-1, eps=1e-8)
    proj_null = eye_d - mu_u.T @ mu_u
    s_proj = s_sem @ proj_null
    es, us = torch.linalg.eigh((s_proj.T @ s_proj) / s_proj.shape[0])
    s_idx = torch.argsort(es, descending=True)[:r_dim]
    e_top = es[s_idx].clamp(min=0.0)
    reg_r = max(1e-4, float(e_top[min(32, r_dim - 1)].item()) * 0.25)
    wiener = (e_top / (e_top + reg_r).pow(2)).sqrt()
    p_router = ((us[:, s_idx] * wiener.unsqueeze(0)).T) @ proj_null

    # 2. Dual orthogonal GEP step-discriminant whitening on tr_fit ctx_vecs only
    xc, dc, wc = torch.cat(ctx_all, dim=0), torch.cat(diff_all, dim=0), torch.cat(wseq_all, dim=0)
    s_all, s_d, s_w = (xc.T @ xc) / xc.shape[0], (dc.T @ dc) / dc.shape[0], (wc.T @ wc) / wc.shape[0]
    eb, ub = torch.linalg.eigh(s_all + 0.05 * eye_d)
    inv_sqrt = ub @ torch.diag(eb.clamp(min=1e-6).rsqrt()) @ ub.T
    ea, ua = torch.linalg.eigh(inv_sqrt @ s_d @ inv_sqrt)
    ea_ord = torch.argsort(ea, descending=True)

    v1 = inv_sqrt @ ua[:, ea_ord[:f_dim]]
    p_ctx = (v1 * (v1.T @ (s_w + 0.05 * eye_d) @ v1).diag().clamp(min=1e-6).rsqrt().unsqueeze(0)).T
    v2 = inv_sqrt @ ua[:, ea_ord[f_dim : 2 * f_dim]]
    p_ctx2 = (v2 * (v2.T @ (s_w + 0.05 * eye_d) @ v2).diag().clamp(min=1e-6).rsqrt().unsqueeze(0)).T

    # 3. Cross-validated spherical ridge router alignment on tr_fit -> select lambda on held-out tr_val
    xr_fit, yr_fit, xf_fit, cf_fit, ys_fit, yl_fit, fit_lens = _collect_seq_xy(tr_fit, p_router, p_ctx, p_ctx2)
    xr_val_r, yr_val, xf_val_r, cf_val, ys_val, yl_val, val_lens = _collect_seq_xy(tr_val, p_router, p_ctx, p_ctx2)
    x_abs_n = F.normalize(torch.stack([a["h"][0, -1].float() for a in abs_cache]), dim=-1, eps=1e-8)
    xr_n = F.normalize(torch.cat([xr_fit, torch.stack([a["h"][0, -1].float() for a in abs_cache])], dim=0), dim=-1, eps=1e-8)
    yr = torch.cat([yr_fit, torch.zeros((len(abs_cache), r_dim), dtype=torch.float32)], dim=0)
    xr_val = F.normalize(xr_val_r, dim=-1, eps=1e-8)

    best_wr, best_r_score = None, -9.0
    xtx, xty = xr_n.T @ xr_n, xr_n.T @ yr
    for lam in (0.01, 0.05, 0.2, 0.8, 3.0):
        cand = torch.linalg.solve(xtx + lam * eye_d, xty)
        qv = F.normalize(xr_val @ cand, dim=-1, eps=1e-8)
        sim = qv @ yr_val.T
        acc = float((sim.argmax(dim=-1) == torch.arange(len(yr_val))).float().mean().item())
        onto_min = float(sim.diag().quantile(0.05).item())
        abs_max = float(F.normalize(x_abs_n @ cand, dim=-1, eps=1e-8).matmul(yr_val.T).max().item())
        sc = acc + 0.6 * (onto_min - abs_max)
        if sc > best_r_score:
            best_r_score, best_wr = sc, cand
    wr = best_wr

    # 4. Closed-form spherical ridge warm-start for fact queries on tr_fit
    xf_n, xf_val = F.normalize(xf_fit, dim=-1, eps=1e-8), F.normalize(xf_val_r, dim=-1, eps=1e-8)
    ftf = xf_n.T @ xf_n
    best_ws, best_wl, best_f_gap = None, None, -9.0
    best_p05, best_n95 = 0.80, 0.40
    for lam_f in (0.02, 0.08, 0.3, 1.2):
        c_ws = torch.linalg.solve(ftf + lam_f * eye_d, xf_n.T @ ys_fit)
        c_wl = torch.linalg.solve(ftf + lam_f * eye_d, xf_n.T @ yl_fit)
        p05, n95 = _eval_conj_margins(xf_val, cf_val, val_lens, p_ctx, p_ctx2, c_ws, c_wl)
        if (p05 - n95) > best_f_gap:
            best_f_gap, best_ws, best_wl, best_p05, best_n95 = (p05 - n95), c_ws, c_wl, p05, n95

    # 5. Discriminative min-AND conjunction margin refinement strictly on tr_fit (L2-anchored, selected on tr_val!)
    p1_g = p_ctx.to(dev).detach().clone().requires_grad_(True)
    p2_g = p_ctx2.to(dev).detach().clone().requires_grad_(True)
    ws_g = best_ws.to(dev).detach().clone().requires_grad_(True)
    wl_g = best_wl.to(dev).detach().clone().requires_grad_(True)
    p1_0, p2_0, ws_0, wl_0 = p1_g.detach().clone(), p2_g.detach().clone(), ws_g.detach().clone(), wl_g.detach().clone()
    xf_g, cf_g = xf_n.to(dev), cf_fit.to(dev)
    xf_vg, cf_vg = xf_val.to(dev), cf_val.to(dev)
    opt_m = torch.optim.AdamW([p1_g, p2_g, ws_g, wl_g], lr=2e-3, weight_decay=1e-3)

    best_pack = (p_ctx.clone(), p_ctx2.clone(), best_ws.clone(), best_wl.clone(), best_p05, best_n95)
    for ep_i in range(45):
        opt_m.zero_grad(set_to_none=True)
        qs_all = F.normalize(xf_g @ ws_g, dim=-1, eps=1e-8)
        qr_all = F.normalize(xf_g @ wl_g, dim=-1, eps=1e-8)
        ks_all = F.normalize(F.linear(cf_g, p1_g), dim=-1, eps=1e-8)
        kr_all = F.normalize(F.linear(cf_g, p2_g), dim=-1, eps=1e-8)
        loss_terms = []
        off = 0
        for n_t in fit_lens:
            qs, qr = qs_all[off : off + n_t], qr_all[off : off + n_t]
            ks, kr = ks_all[off : off + n_t], kr_all[off : off + n_t]
            off += n_t
            conj = torch.minimum(qs @ ks.T, qr @ kr.T)
            eye_n = torch.eye(n_t, dtype=torch.bool, device=dev)
            pos_l = F.relu(0.90 - conj[eye_n]).pow(2).mean()
            neg_l = F.relu(conj.masked_fill(eye_n, -9.0).max(dim=-1).values - 0.20).pow(2).mean()
            loss_terms.append(pos_l + 1.5 * neg_l)
        reg = 0.05 * ((p1_g - p1_0).pow(2).mean() + (p2_g - p2_0).pow(2).mean() + (ws_g - ws_0).pow(2).mean() + (wl_g - wl_0).pow(2).mean())
        (torch.stack(loss_terms).mean() + reg).backward()
        torch.nn.utils.clip_grad_norm_([p1_g, p2_g, ws_g, wl_g], 2.0)
        opt_m.step()
        if (ep_i + 1) % 5 == 0:
            vp05, vn95 = _eval_conj_margins(xf_vg, cf_vg, val_lens, p1_g.detach(), p2_g.detach(), ws_g.detach(), wl_g.detach())
            if (vp05 - vn95) > (best_pack[4] - best_pack[5]):
                best_pack = (p1_g.detach().cpu().clone(), p2_g.detach().cpu().clone(), ws_g.detach().cpu().clone(), wl_g.detach().cpu().clone(), vp05, vn95)

    p_ctx_f, p_ctx2_f, ws_f, wl_f, pos_p05, neg_p95 = best_pack
    best_th = round(max(0.45, min(0.80, 0.35 * pos_p05 + 0.65 * neg_p95)), 4)
    with torch.no_grad():
        h_phi["router_sem_w"].copy_(p_router.to(dev))
        h_phi["seq_ctx_proj"].copy_(p_ctx_f.to(dev))
        h_phi["seq_prev_proj"].copy_(p_ctx2_f.to(dev))
        h_phi["seq_rel_proj"].zero_()
        top_hook["router"]["q_proj"].copy_(wr.T.to(dev))
        top_hook["fact_query"]["q_subj"].copy_(ws_f.T.to(dev))
        top_hook["fact_query"]["q_rel"].copy_(wl_f.T.to(dev))
        top_hook["fact_query"]["log_tau"].fill_(math.log(48.0))
        top_hook["fact_query"]["bias"].fill_(-48.0 * best_th)
    return {"best_th": best_th, "val_pos_p05": round(pos_p05, 4), "val_neg_p95": round(neg_p95, 4)}
