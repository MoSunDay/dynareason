"""Closed-form semantic router whitening, GEP step-discriminant ctx projection, and cross-fit ridge alignment (0 class)."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F


def _collect_seq_xy(
    cache: list[dict[str, Any]],
    p_router: torch.Tensor,
    p_ctx: torch.Tensor,
    bos_v: torch.Tensor,
    prev_proj: torch.Tensor,
    rel_proj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    x_r, y_r, x_f, y_subj, y_rel, lens = [], [], [], [], [], []
    for r in cache:
        p_end = r["p_len"] - 1
        x_r.append(r["ha"][0, p_end].float())
        y_r.append(F.normalize(F.linear(r["fa"]["sem_anchor"].float().cpu(), p_router), dim=0))
        for h_full, ids_seq, fdict in ((r["ha"], r["a_ids"], r["fa"]), (r["hb"], r["b_ids"], r["fb"])):
            n_t = len(ids_seq)
            lens.append(n_t)
            x_f.append(h_full[0, p_end : p_end + n_t].float())
            y_subj.append(F.normalize(F.linear(fdict["ctx_vecs"][:n_t].float().cpu(), p_ctx), dim=-1))
            pv = fdict["prev_vecs"][:n_t].float().cpu()
            ib = fdict["is_bos"][:n_t].bool().cpu().unsqueeze(-1)
            eff_p = torch.where(ib, bos_v.unsqueeze(0).expand_as(pv), pv)
            rv = fdict["rel_vecs"][:n_t].float().cpu()
            y_rel.append(F.normalize(F.linear(eff_p, prev_proj) + 0.35 * F.linear(rv, rel_proj), dim=-1))
    return torch.stack(x_r), torch.stack(y_r), torch.cat(x_f, dim=0), torch.cat(y_subj, dim=0), torch.cat(y_rel, dim=0), lens


def fit_whitened_projections_and_ridge(
    tr_fit: list[dict[str, Any]],
    tr_val: list[dict[str, Any]],
    abs_cache: list[dict[str, Any]],
    h_phi: dict[str, torch.Tensor],
    top_hook: dict[str, Any],
) -> dict[str, float]:
    """Fit router whitening, GEP ctx projection, and ridge queries on tr_fit; calibrate unbiased gate threshold on tr_val."""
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

    # 1. Semantic router whitening on tr_fit entities only -> breaks FM-1 blind cones & 100% unseen routing
    s_sem = torch.stack(sem_list)
    es, us = torch.linalg.eigh((s_sem.T @ s_sem) / s_sem.shape[0])
    s_idx = torch.argsort(es, descending=True)[:r_dim]
    p_router = (us[:, s_idx] * (es[s_idx] + 0.1).rsqrt().unsqueeze(0)).T

    # 2. GEP discriminant whitening (maximize adjacent step diff S_d vs total S_all) on tr_fit ctx_vecs only
    xc, dc, wc = torch.cat(ctx_all, dim=0), torch.cat(diff_all, dim=0), torch.cat(wseq_all, dim=0)
    s_all = (xc.T @ xc) / xc.shape[0]
    s_d = (dc.T @ dc) / dc.shape[0]
    s_w = (wc.T @ wc) / wc.shape[0]
    eb, ub = torch.linalg.eigh(s_all + 0.05 * eye_d)
    inv_sqrt = ub @ torch.diag(eb.clamp(min=1e-6).rsqrt()) @ ub.T
    ea, ua = torch.linalg.eigh(inv_sqrt @ s_d @ inv_sqrt)
    a_idx = torch.argsort(ea, descending=True)[:f_dim]
    v_gep = inv_sqrt @ ua[:, a_idx]
    v_scale = (v_gep.T @ (s_w + 0.05 * eye_d) @ v_gep).diag().clamp(min=1e-6).rsqrt()
    p_ctx = (v_gep * v_scale.unsqueeze(0)).T

    with torch.no_grad():
        h_phi["router_sem_w"].copy_(p_router.to(dev))
        h_phi["seq_ctx_proj"].copy_(p_ctx.to(dev))

    # 3. Closed-form ridge alignment on tr_fit ONLY
    bos_v = h_phi["seq_bos_prev"].detach().float().cpu()
    prev_proj = h_phi["seq_prev_proj"].detach().float().cpu()
    rel_proj = h_phi["seq_rel_proj"].detach().float().cpu()
    xr_fit, yr_fit, xf_fit, ys_fit, yl_fit, _ = _collect_seq_xy(tr_fit, p_router, p_ctx, bos_v, prev_proj, rel_proj)
    x_abs = torch.stack([a["h"][0, -1].float() for a in abs_cache])
    y_abs = torch.zeros((len(abs_cache), r_dim), dtype=torch.float32)
    xr = torch.cat([xr_fit, x_abs], dim=0)
    yr = torch.cat([yr_fit, y_abs], dim=0)

    wr = torch.linalg.solve(xr.T @ xr + 8.0 * eye_d, xr.T @ yr)
    ws = torch.linalg.solve(xf_fit.T @ xf_fit + 6.0 * eye_d, xf_fit.T @ ys_fit)
    wl = torch.linalg.solve(xf_fit.T @ xf_fit + 6.0 * eye_d, xf_fit.T @ yl_fit)

    # 4. Calibrate unbiased out-of-sample conjunctive threshold on held-out tr_val (zero in-sample optimism!)
    _, _, xf_val, ys_val, yl_val, val_lens = _collect_seq_xy(tr_val, p_router, p_ctx, bos_v, prev_proj, rel_proj)
    pos_vals, neg_vals = [], []
    off = 0
    for n_t in val_lens:
        qs = F.normalize(xf_val[off : off + n_t] @ ws, dim=-1)
        qr = F.normalize(xf_val[off : off + n_t] @ wl, dim=-1)
        ks, kr = ys_val[off : off + n_t], yl_val[off : off + n_t]
        off += n_t
        conj = torch.minimum(qs @ ks.T, qr @ kr.T)
        eye_n = torch.eye(n_t, dtype=torch.bool)
        pos_vals.append(conj[eye_n])
        neg_vals.append(conj.masked_fill(eye_n, -9.0).max(dim=-1).values)
    pt, nt = torch.cat(pos_vals), torch.cat(neg_vals)
    pos_p05 = float(pt.quantile(0.05).item())
    neg_p95 = float(nt.quantile(0.95).item())
    best_th = round(max(0.50, min(0.75, 0.40 * pos_p05 + 0.60 * neg_p95)), 4)

    with torch.no_grad():
        top_hook["router"]["q_proj"].copy_(wr.T.to(dev))
        top_hook["fact_query"]["q_subj"].copy_(ws.T.to(dev))
        top_hook["fact_query"]["q_rel"].copy_(wl.T.to(dev))
        top_hook["fact_query"]["log_tau"].fill_(math.log(48.0))
        top_hook["fact_query"]["bias"].fill_(-48.0 * best_th)
    return {"best_th": best_th, "val_pos_p05": round(pos_p05, 4), "val_neg_p95": round(neg_p95, 4)}
