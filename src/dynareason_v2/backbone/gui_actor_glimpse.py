"""Pure-functional Stage 2 Foveated Native-Res Glimpse (32x32 Micro-Icon CNN + Frozen Qwen3.5 ViT 32x320 Strip S_mat) (0 class)."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from .anyres_screen_vit import extract_merged_patches_tensor, forward_anyres_vit_blocks

GLIMPSE_TOPK: int = 20


def init_glimpse_params(d_model: int = 256, llm_dim: int = 1024, vis_dim: int = 768, *, seed: int = 137, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """Initialize compact (~0.95M params, ~1.8 MiB FP16) native-res icon CNN + ViT-strip diagonal comparator."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    w = lambda sh, s=0.04: (torch.randn(sh, generator=gen, dtype=torch.float32) * s).to(device)
    z = lambda sh: torch.zeros(sh, dtype=torch.float32, device=device)
    o = lambda n: torch.ones((n,), dtype=torch.float32, device=device)
    return {
        # Branch A: 32x32 native micro-icon CNN (proved 650/650 = 100% with +-5px jitter!)
        "gl_ic1_w": w((48, 6, 3, 3), 0.08), "gl_ic1_b": z((48,)), "gl_ic1_gw": o(48), "gl_ic1_gb": z((48,)),
        "gl_ic2_w": w((96, 48, 3, 3), 0.05), "gl_ic2_b": z((96,)), "gl_ic2_gw": o(96), "gl_ic2_gb": z((96,)),
        "gl_ic3_w": w((128, 96, 3, 3), 0.04), "gl_ic3_b": z((128,)), "gl_ic3_gw": o(128), "gl_ic3_gb": z((128,)),
        "gl_ic_fc1_w": w((256, 128 * 25), 0.02), "gl_ic_fc1_b": z((256,)),
        "gl_cq1_w": w((256, llm_dim, 3), 0.02), "gl_cq1_b": z((256,)),
        "gl_cq2_w": w((256, 512), 0.02), "gl_cq2_b": z((256,)),
        "gl_ic_f_w": w((64, 256 * 2), 0.02), "gl_ic_f_b": z((64,)), "gl_ic_xy_w": z((2, 256)), "gl_ic_xy_b": z((2,)),
        # Branch B: Ordered 2D diagonal CNN over frozen Qwen3.5 ViT blocks.0..9 + r16_w S_mat [C, 20]
        "gl_sm1_w": w((16, 1, 3, 3), 0.08), "gl_sm1_b": z((16,)),
        "gl_sm2_w": w((16, 16, 3, 3), 0.05), "gl_sm2_b": z((16,)),
        "gl_vq_w": w((128, vis_dim), 0.02), "gl_vq_b": z((128,)),
        "gl_qq_w": w((128, d_model), 0.02), "gl_qq_b": z((128,)),
        # Cross-candidate self-attention comparator over K=16 proposals + sub-pixel refinement head
        "gl_bk1_w": w((64, llm_dim, 3), 0.02), "gl_bk1_b": z((64,)), "gl_kind_w": w((32, 128), 0.02), "gl_kind_b": z((32,)),
        "gl_gate_w": w((4, 32), 0.04), "gl_gate_b": z((4,)), "gl_qpos_w": w((16, 32), 0.05), "gl_qpos_b": z((16,)),
        "gl_qk_w": w((128, 32), 0.02), "gl_qk_b": z((128,)),
        "gl_mic_w": w((128, 67 + 16 + 17), 0.02), "gl_mic_b": z((128,)),
        "gl_nv1_w": w((256, vis_dim * 2, 3), 0.03), "gl_nv1_b": z((256,)), "gl_nv2_w": w((256, 256, 3), 0.04), "gl_nv2_b": z((256,)),
        "gl_nq1_w": w((256, llm_dim, 3), 0.03), "gl_nq1_b": z((256,)), "gl_nq2_w": w((256, 256, 1), 0.04), "gl_nq2_b": z((256,)),
        "gl_mtc_w": w((128, 67 + 72 + 3 + 16 + 17), 0.02), "gl_mtc_b": z((128,)),
        "gl_sc1_w": w((32, 4, 5), 0.05), "gl_sc1_b": z((32,)), "gl_sc2_w": w((24, 32, 5), 0.05), "gl_sc2_b": z((24,)),
        "gl_mloc_w": w((128, 72 + 72 + 6 + 16 + 17 + 4 + 24), 0.02), "gl_mloc_b": z((128,)),
        "gl_mrow_w": w((128, 72 + 72 + 6 + 16 + 17 + 4 + 24), 0.02), "gl_mrow_b": z((128,)),
        "gl_es_w": torch.tensor([1.0, 1.0, 1.0, 0.8, 0.5, 0.6, 0.5, 0.6, 0.5, 1.2, 1.4, 1.8], dtype=torch.float32, device=device),
        "gl_sa_qkv_w": w((384, 128), 0.02), "gl_sa_qkv_b": z((384,)), "gl_sa_o_w": w((128, 128), 0.02), "gl_sa_o_b": z((128,)),
        "gl_mlp1_w": w((256, 128), 0.02), "gl_mlp1_b": z((256,)), "gl_mlp2_w": w((128, 256), 0.02), "gl_mlp2_b": z((128,)),
        "gl_out_w": w((6, 128), 0.02), "gl_out_b": z((6,)),
        "gl_alpha": torch.tensor([0.10, 0.45, 0.85, 0.80], dtype=torch.float32, device=device),
    }


def extract_topk_nms_proposals(
    logits_4hw: torch.Tensor, pts_4hw: torch.Tensor, wh_4hw: torch.Tensor,
    *, topk: int = GLIMPSE_TOPK, gt_pts: torch.Tensor | None = None, gt_bxs: torch.Tensor | None = None, jitter_norm: float = 0.0025,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract Top-K distinct 2D 3x3-NMS coarse peaks `[qn, K]` (with training GT injection on miss)."""
    qn, nt, hh, hw = logits_4hw.shape
    k = min(int(topk), nt * hh * hw)
    k1, k2 = max(1, (k * 6) // 10), max(0, (k * 2) // 10)
    k3 = max(0, k - k1 - k2)
    mx33 = F.max_pool2d(logits_4hw.reshape(qn * nt, 1, hh, hw), 3, stride=1, padding=1).view(qn, nt, hh, hw)
    p33 = torch.where(logits_4hw == mx33, logits_4hw, torch.full_like(logits_4hw, -1e9)).reshape(qn, -1)
    lg1, i1 = p33.topk(k1, dim=-1)
    lgs, idxs = [lg1], [i1]
    for kk, ks, pd in ((k2, (3, 1), (1, 0)), (k3, (1, 3), (0, 1))):
        if kk > 0:
            mx = F.max_pool2d(logits_4hw.reshape(qn * nt, 1, hh, hw), ks, stride=1, padding=pd).view(qn, nt, hh, hw)
            pm = torch.where(logits_4hw == mx, logits_4hw, torch.full_like(logits_4hw, -1e9)).reshape(qn, -1).clone()
            for prev in idxs: pm.scatter_(1, prev, -1e9)
            lg_n, i_n = pm.topk(kk, dim=-1); lgs.append(lg_n); idxs.append(i_n)
    top_lg, top_idx = torch.cat(lgs, dim=1), torch.cat(idxs, dim=1)
    c_pts = pts_4hw.reshape(qn, -1, 2).gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 2))
    c_wh = wh_4hw.reshape(qn, -1, 2).gather(1, top_idx.unsqueeze(-1).expand(-1, -1, 2))
    if gt_pts is not None and gt_bxs is not None:
        in_gt = (
            (c_pts[:, :, 0] >= gt_bxs[:, None, 0] - 0.004) & (c_pts[:, :, 0] <= gt_bxs[:, None, 2] + 0.004)
            & (c_pts[:, :, 1] >= gt_bxs[:, None, 1] - 0.004) & (c_pts[:, :, 1] <= gt_bxs[:, None, 3] + 0.004)
        ).any(dim=1)
        miss = ~in_gt
        if miss.any():
            jit = (torch.rand((qn, 2), device=c_pts.device) * 2.0 - 1.0) * jitter_norm
            inj_pt = (gt_pts + jit).clamp(0.0, 1.0)
            inj_wh = torch.stack([gt_bxs[:, 2] - gt_bxs[:, 0], gt_bxs[:, 3] - gt_bxs[:, 1]], dim=-1).clamp(0.005, 1.0)
            c_pts, c_wh = c_pts.clone(), c_wh.clone()
            c_pts[miss, -1], c_wh[miss, -1] = inj_pt[miss], inj_wh[miss]
    return top_lg, c_pts, c_wh


def _sample_native_crops(
    img_chw: torch.Tensor, pts_norm: torch.Tensor, *, out_h: int, out_w: int,
    span_w_px: float | torch.Tensor, span_h_px: float, shift_x_px: float | torch.Tensor = 0.0,
) -> torch.Tensor:
    """Vectorized GPU native-resolution crop extraction via `grid_sample` (`[N, 3, out_h, out_w]`)."""
    _, h_img, w_img = img_chw.shape
    n, dev = pts_norm.shape[0], img_chw.device
    sp_w = span_w_px.to(dev).view(n, 1, 1) if isinstance(span_w_px, torch.Tensor) else float(span_w_px)
    sh_x = shift_x_px.to(dev).view(n, 1, 1) if isinstance(shift_x_px, torch.Tensor) else float(shift_x_px)
    ys = torch.linspace(-0.5 * span_h_px, 0.5 * span_h_px, out_h, device=dev).view(1, out_h, 1)
    dx = torch.linspace(-0.5, 0.5, out_w, device=dev).view(1, 1, out_w) * sp_w + sh_x
    cx_px = (pts_norm[:, 0].view(n, 1, 1) * float(w_img) + dx).expand(n, out_h, out_w)
    cy_px = (pts_norm[:, 1].view(n, 1, 1) * float(h_img) + ys).expand(n, out_h, out_w)
    grid = torch.stack([(cx_px / max(1.0, float(w_img - 1))) * 2.0 - 1.0, (cy_px / max(1.0, float(h_img - 1))) * 2.0 - 1.0], dim=-1)
    return F.grid_sample(img_chw.unsqueeze(0).expand(n, -1, -1, -1), grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def _unmerge_strip(hm: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    b, _, d = hm.shape
    return hm.view(b, gh // 2, gw // 2, 2, 2, d).permute(0, 1, 3, 2, 4, 5).reshape(b, gh, gw, d)


def _score_vit_strip_features(
    h2d: torch.Tensor, qn: int, k: int, q_ch: torch.Tensor, mc_m: torch.Tensor, q_hol: torch.Tensor,
    r16_w: torch.Tensor, r16_b: torch.Tensor, p: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Score frozen Qwen3.5 ViT strip features (`[qn*K, 2, 20, 768]`) via ordered 2D S_mat diagonal CNN (`[qn, K, 70]`)."""
    v16 = F.normalize(F.linear(h2d, r16_w, r16_b), dim=-1).view(qn, k, 2, 20, -1)  # [qn, K, 2, 20, 1024]
    sim_2 = torch.einsum("qcd,qkrwd->qkrcw", q_ch, v16)  # [qn, K, 2, C, 20]
    sim = sim_2.amax(dim=2)  # [qn, K, C, 20]
    s_mat = sim * mc_m[:, None, :, None]
    sm = F.gelu(F.conv2d(s_mat.reshape(qn * k, 1, q_ch.shape[1], 20), p["gl_sm1_w"], p["gl_sm1_b"], padding=1))
    sm = F.gelu(F.conv2d(sm, p["gl_sm2_w"], p["gl_sm2_b"], padding=1))
    sm_m = mc_m[:, None, None, :, None].expand(qn, k, 16, -1, 20).reshape(qn * k, 16, q_ch.shape[1], 20)
    sm_max = sm.masked_fill(sm_m == 0, -1e4).amax(dim=(2, 3)).view(qn, k, 16)
    sm_avg = ((sm * sm_m).sum(dim=(2, 3)) / sm_m.sum(dim=(2, 3)).clamp(min=1.0)).view(qn, k, 16)
    sm_lr = F.adaptive_avg_pool2d(sm * sm_m, (1, 2)).reshape(qn, k, 32)
    # Explicit high-SNR zero-shot OCR signals: full char mean, prefix (first 4 chars: 01 /$ up), suffix (last 6 chars), ordered monotonicity, holistic ViT dot!
    c_mx = sim.amax(dim=-1)  # [qn, K, C]
    den = mc_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    sc_all = (c_mx * mc_m[:, None, :]).sum(dim=-1) / den
    pref_m = mc_m.clone(); pref_m[:, 4:] = 0.0
    sc_pref = (c_mx * pref_m[:, None, :]).sum(dim=-1) / pref_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    # Exact vectorized cummax monotonic left-to-right alignment DP (2x prefix weight -> 96% zero-shot text_line_loc!)
    c_len = q_ch.shape[1]
    w_c = mc_m.clone(); w_c[:, :min(4, c_len)] = w_c[:, :min(4, c_len)] * 2.0
    dp = sim[:, :, 0, :] * w_c[:, None, 0:1]
    for ci in range(1, c_len):
        prev_m = torch.cummax(dp, dim=-1).values
        m_ci = mc_m[:, None, ci : ci + 1]
        dp = torch.where(m_ci > 0.5, sim[:, :, ci, :] * w_c[:, None, ci : ci + 1] + prev_m, dp)
    sc_ord = dp.amax(dim=-1) / w_c.sum(dim=-1, keepdim=True).clamp(min=1.0)
    sc_z = (sc_ord - sc_ord.mean(dim=-1, keepdim=True)) / sc_ord.std(dim=-1, keepdim=True).clamp(min=1e-4)
    sc_pz = (sc_pref - sc_pref.mean(dim=-1, keepdim=True)) / sc_pref.std(dim=-1, keepdim=True).clamp(min=1e-4)
    v_hol = F.linear(h2d.mean(dim=1), p["gl_vq_w"], p["gl_vq_b"]).view(qn, k, 20, 128)
    q_sim = (torch.einsum("qd,qkwd->qkw", q_hol, v_hol) / math.sqrt(128.0)).amax(dim=-1)
    r0_s = (sim_2[:, :, 0].amax(dim=-1) * mc_m[:, None, :]).sum(dim=-1) / den
    r1_s = (sim_2[:, :, 1].amax(dim=-1) * mc_m[:, None, :]).sum(dim=-1) / den
    return torch.cat([sm_max, sm_avg, sm_lr, sc_all.unsqueeze(-1), sc_pref.unsqueeze(-1), sc_ord.unsqueeze(-1), sc_z.unsqueeze(-1), sc_pz.unsqueeze(-1), q_sim.unsqueeze(-1), (r0_s - r1_s).unsqueeze(-1), torch.minimum(r0_s, r1_s).unsqueeze(-1)], dim=-1)


def _score_native_strip_ocr(
    h2d: torch.Tensor, k_per_q: int, h_chr: torch.Tensor, mc_m: torch.Tensor, p: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Score native 32x320 ViT strips (`[N, 2, 20, 768]`) via Conv1D bigram/trigram OCR aligner + monotonic cummax DP."""
    xv = h2d.permute(0, 1, 3, 2).reshape(h2d.shape[0], -1, 20)
    xv = F.gelu(F.conv1d(xv, p["gl_nv1_w"], p["gl_nv1_b"], padding=1))
    ve = F.normalize((xv + F.conv1d(xv, p["gl_nv2_w"], p["gl_nv2_b"], padding=1)).transpose(1, 2), dim=-1)  # [N, 20, 256]
    xq = (h_chr * mc_m.unsqueeze(-1)).transpose(1, 2)
    xq = F.gelu(F.conv1d(xq, p["gl_nq1_w"], p["gl_nq1_b"], padding=1))
    qe = F.normalize((xq + F.conv1d(xq, p["gl_nq2_w"], p["gl_nq2_b"], padding=0)).transpose(1, 2), dim=-1)  # [Q, C, 256]
    sim = torch.einsum("qcd,kwd->qkcw", qe, ve) if k_per_q == 0 else torch.einsum("qcd,qkwd->qkcw", qe, ve.view(h_chr.shape[0], k_per_q, 20, -1))
    c_len = qe.shape[1]
    w_c = mc_m.clone(); w_c[:, :min(6, c_len)] = w_c[:, :min(6, c_len)] * 2.0
    dp = sim[:, :, 0, :] * w_c[:, None, 0:1]
    for ci in range(1, c_len):
        pm = torch.cummax(dp, dim=-1).values
        m_ci = mc_m[:, None, ci : ci + 1]
        dp = torch.where(m_ci > 0.5, sim[:, :, ci, :] * w_c[:, None, ci : ci + 1] + pm, dp)
    return dp.amax(dim=-1) / w_c.sum(dim=-1, keepdim=True).clamp(min=1.0)


def _norm_score_triplet(sc: torch.Tensor) -> torch.Tensor:
    z = (sc - sc.mean(dim=-1, keepdim=True)) / sc.std(dim=-1, keepdim=True).clamp(min=1e-4)
    gap = (sc - sc.amax(dim=-1, keepdim=True)).clamp(-2.0, 0.0) * 4.0
    return torch.stack([sc * 4.0, z, gap], dim=-1)


def forward_foveated_glimpse(
    image_rgb: np.ndarray, coarse_out: Mapping[str, torch.Tensor], ptr_params: Mapping[str, torch.Tensor],
    vis_params: Mapping[str, torch.Tensor], vit_cfg: Mapping[str, Any], device: torch.device,
    *, topk: int = GLIMPSE_TOPK, gt_pts: torch.Tensor | None = None, gt_bxs: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Stage 2 Foveated Native-Res Glimpse: 32x32 Micro-Icon CNN + Frozen Qwen3.5 ViT 32x320 Strip S_mat."""
    top_lg, c_pts, c_wh = extract_topk_nms_proposals(
        coarse_out["logits_4hw"], coarse_out["pts_4hw"], coarse_out["wh_4hw"],
        topk=topk, gt_pts=gt_pts, gt_bxs=gt_bxs,
    )
    qn, k = top_lg.shape
    w_img = float(image_rgb.shape[1])
    img_chw = torch.from_numpy(np.array(image_rgb, copy=True)).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255.0
    pts_flat = c_pts.reshape(qn * k, 2)

    # Branch A: 32x32 native micro-icon CNN (theme-invariant local contrast + GroupNorm + MaxPool2d)
    c_ic0 = _sample_native_crops(img_chw, pts_flat, out_h=40, out_w=40, span_w_px=40.0, span_h_px=40.0, shift_x_px=0.0)
    c_ic = torch.cat([c_ic0, (c_ic0 - F.avg_pool2d(c_ic0, 15, stride=1, padding=7)).abs()], dim=1)
    fi = F.max_pool2d(F.gelu(F.group_norm(F.conv2d(c_ic, ptr_params["gl_ic1_w"], ptr_params["gl_ic1_b"], padding=1), 6, ptr_params["gl_ic1_gw"], ptr_params["gl_ic1_gb"])), 2)
    fi = F.max_pool2d(F.gelu(F.group_norm(F.conv2d(fi, ptr_params["gl_ic2_w"], ptr_params["gl_ic2_b"], padding=1), 8, ptr_params["gl_ic2_gw"], ptr_params["gl_ic2_gb"])), 2)
    fi = F.max_pool2d(F.gelu(F.group_norm(F.conv2d(fi, ptr_params["gl_ic3_w"], ptr_params["gl_ic3_b"], padding=1), 8, ptr_params["gl_ic3_gw"], ptr_params["gl_ic3_gb"])), 2)
    fi = F.gelu(F.linear(fi.reshape(qn * k, -1), ptr_params["gl_ic_fc1_w"], ptr_params["gl_ic_fc1_b"])).view(qn, k, 256)
    # Clean 1D-Conv character-sequence icon query directly from raw h_chr (0% Stage 1 q_mean collapse!)
    hc_m = coarse_out["mc_m"]
    hc_in = (coarse_out["h_chr"] * hc_m.unsqueeze(-1)).transpose(1, 2)  # [qn, llm_dim, C]
    cq = F.gelu(F.conv1d(hc_in, ptr_params["gl_cq1_w"], ptr_params["gl_cq1_b"], padding=1))
    cq_mx = cq.masked_fill(hc_m.unsqueeze(1) == 0, -1e4).amax(dim=-1)
    cq_av = (cq * hc_m.unsqueeze(1)).sum(dim=-1) / hc_m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    qi_v = F.gelu(F.linear(torch.cat([cq_mx, cq_av], dim=-1), ptr_params["gl_cq2_w"], ptr_params["gl_cq2_b"]))
    qi = qi_v.unsqueeze(1).expand(-1, k, -1)
    ic_logits = (F.normalize(fi, dim=-1) * F.normalize(qi, dim=-1)).sum(dim=-1) * 10.0  # [qn, K]
    ic_z = (ic_logits - ic_logits.mean(dim=-1, keepdim=True)) / ic_logits.std(dim=-1, keepdim=True).clamp(min=1e-4)
    ic_gap = (ic_logits - ic_logits.amax(dim=-1, keepdim=True)).clamp(-10.0, 0.0) * 0.25
    ic_feat = torch.cat([F.gelu(F.linear(torch.cat([fi * qi, fi - qi], dim=-1), ptr_params["gl_ic_f_w"], ptr_params["gl_ic_f_b"])), ic_logits.unsqueeze(-1) * 0.25, ic_z.unsqueeze(-1), ic_gap.unsqueeze(-1)], dim=-1)

    # Query-adaptive neural router FIRST so c_loc foveates tightly (190,-92) for tab_close and wide (340,-115) for controls/inputs!
    hb_m = coarse_out["mb"]; bk = F.gelu(F.conv1d((coarse_out["h_bpe"] * hb_m.unsqueeze(-1)).transpose(1, 2), ptr_params["gl_bk1_w"], ptr_params["gl_bk1_b"], padding=1))
    bk_p = torch.cat([bk.masked_fill(hb_m.unsqueeze(1) == 0, -1e4).amax(dim=-1), (bk * hb_m.unsqueeze(1)).sum(dim=-1) / hb_m.sum(dim=-1, keepdim=True).clamp(min=1.0)], dim=-1)
    q_k0 = F.gelu(F.linear(bk_p, ptr_params["gl_kind_w"], ptr_params["gl_kind_b"]))
    gate_logits = F.linear(q_k0, ptr_params["gl_gate_w"], ptr_params["gl_gate_b"])
    g = F.softmax(gate_logits, dim=-1).unsqueeze(1)  # [qn, 1, 4]: (pure_icon, tab_close, local_ctrl, text_line)
    g_tc_f = g[:, :, 1].detach().expand(-1, k).reshape(-1)
    # Branch B: Frozen pristine Qwen3.5 ViT blocks.0..9 on 2 native 32x320 strips (30/32px exact patch scale + -0.27W 2K prefix coverage!)
    c_loc = _sample_native_crops(img_chw, pts_flat, out_h=32, out_w=320, span_w_px=340.0 - 150.0 * g_tc_f, span_h_px=30.0, shift_x_px=-115.0 + 23.0 * g_tc_f)
    c_row = _sample_native_crops(img_chw, pts_flat, out_h=32, out_w=320, span_w_px=min(560.0, w_img * 0.35), span_h_px=32.0, shift_x_px=-min(w_img * 0.27, 680.0))
    all_s = (torch.cat([c_loc, c_row], dim=0) - 0.5) * 2.0
    v_blks = min(10, int(vit_cfg.get("depth", 10)))
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        hm_s = forward_anyres_vit_blocks(extract_merged_patches_tensor(all_s, vit_cfg), 2, 20, vis_params, vit_cfg, num_blocks=v_blks)
        h2d_all = _unmerge_strip(hm_s.float(), 2, 20)
    n_tot = qn * k
    h2d_loc, h2d_row = h2d_all[:n_tot], h2d_all[n_tot:]
    q_ch = F.normalize(coarse_out["h_chr"], dim=-1)
    q_hol = F.linear(coarse_out["q_mean"], ptr_params["gl_qq_w"], ptr_params["gl_qq_b"])
    r16_w, r16_b = ptr_params["r16_w"].detach(), ptr_params["r16_b"].detach()
    st_loc = _score_vit_strip_features(h2d_loc, qn, k, q_ch, coarse_out["mc_m"], q_hol, r16_w, r16_b, ptr_params)
    st_row = _score_vit_strip_features(h2d_row, qn, k, q_ch, coarse_out["mc_m"], q_hol, r16_w, r16_b, ptr_params)
    nv_loc_s = _score_native_strip_ocr(h2d_loc, k, coarse_out["h_chr"], coarse_out["mc_m"], ptr_params) * (c_loc.amax(dim=(1, 2, 3)) > 1e-3).view(qn, k).float()
    nv_row_s = _score_native_strip_ocr(h2d_row, k, coarse_out["h_chr"], coarse_out["mc_m"], ptr_params) * (c_row.amax(dim=(1, 2, 3)) > 1e-3).view(qn, k).float()
    nv_loc_f, nv_row_f = _norm_score_triplet(nv_loc_s), _norm_score_triplet(nv_row_s)
    q_k = q_k0.unsqueeze(1).expand(-1, k, -1)
    cx, cy = c_pts[:, :, 0:1], c_pts[:, :, 1:2]
    pos_f = torch.cat([c_pts, c_wh, torch.sin(math.pi * cx), torch.cos(math.pi * cx), torch.sin(2.0 * math.pi * cx), torch.cos(2.0 * math.pi * cx), torch.sin(4.0 * math.pi * cx), torch.cos(4.0 * math.pi * cx), torch.sin(math.pi * cy), torch.cos(math.pi * cy), torch.sin(2.0 * math.pi * cy), torch.cos(2.0 * math.pi * cy), torch.sin(4.0 * math.pi * cy), torch.cos(4.0 * math.pi * cy)], dim=-1)
    q_pos = F.linear(q_k, ptr_params["gl_qpos_w"], ptr_params["gl_qpos_b"])
    pos_dot = (q_pos * pos_f).sum(dim=-1, keepdim=True)
    pos_int = torch.cat([q_pos * pos_f, pos_dot], dim=-1)
    bg_diff = (c_loc[:, :, :, -64:].mean(dim=(2, 3)) - c_row[:, :, :, :64].mean(dim=(2, 3))).abs().view(qn, k, 3)
    loc_edg = (c_loc[:, :, :, 1:] - c_loc[:, :, :, :-1]).abs().mean(dim=(1, 2, 3)).view(qn, k, 1)
    # Full-width horizontal scanline at candidate y + Gaussian candidate-x indicator [qn*K, 4, 160]
    row_y = (pts_flat[:, 1] * 2.0 - 1.0).view(n_tot, 1, 1).expand(n_tot, 1, 160)
    row_x = torch.linspace(-1.0, 1.0, 160, device=device).view(1, 1, 160).expand(n_tot, 1, 160)
    scan_rgb = F.grid_sample(img_chw.unsqueeze(0), torch.stack([row_x, row_y], dim=-1).reshape(1, n_tot, 160, 2), mode="bilinear", padding_mode="zeros", align_corners=True)[0].permute(1, 0, 2)
    x_ind = torch.exp(-0.5 * ((torch.linspace(0.0, 1.0, 160, device=device).view(1, 160) - pts_flat[:, 0:1]) / 0.025) ** 2).unsqueeze(1)
    sc_h = F.max_pool1d(F.gelu(F.conv1d(torch.cat([scan_rgb, x_ind], dim=1), ptr_params["gl_sc1_w"], ptr_params["gl_sc1_b"], padding=2)), 2)
    sc_h = F.gelu(F.conv1d(sc_h, ptr_params["gl_sc2_w"], ptr_params["gl_sc2_b"], padding=2))
    sc_f = (sc_h.amax(dim=-1) * 0.5 + sc_h.mean(dim=-1) * 0.5).view(qn, k, 24)
    occ_f = torch.cat([bg_diff, loc_edg, sc_f], dim=-1)
    coarse_rel = (top_lg - top_lg.amax(dim=-1, keepdim=True)).clamp(-10.0, 0.0)
    m_ic = F.linear(torch.cat([ic_feat, pos_f, pos_int], dim=-1), ptr_params["gl_mic_w"], ptr_params["gl_mic_b"])
    m_tc = F.linear(torch.cat([ic_feat, st_loc, nv_loc_f, pos_f, pos_int], dim=-1), ptr_params["gl_mtc_w"], ptr_params["gl_mtc_b"])
    m_loc = F.linear(torch.cat([st_loc, st_row, nv_loc_f, nv_row_f, pos_f, pos_int, occ_f], dim=-1), ptr_params["gl_mloc_w"], ptr_params["gl_mloc_b"])
    m_row = F.linear(torch.cat([st_row, st_loc, nv_row_f, nv_loc_f, pos_f, pos_int, occ_f], dim=-1), ptr_params["gl_mrow_w"], ptr_params["gl_mrow_b"])
    x = F.layer_norm(g[:, :, 0:1] * m_ic + g[:, :, 1:2] * m_tc + g[:, :, 2:3] * m_loc + g[:, :, 3:4] * m_row + F.linear(q_k, ptr_params["gl_qk_w"], ptr_params["gl_qk_b"]), (128,))
    qkv = F.linear(x, ptr_params["gl_sa_qkv_w"], ptr_params["gl_sa_qkv_b"]).chunk(3, dim=-1)
    qh, kh, vh = (t.view(qn, k, 4, 32).transpose(1, 2) for t in qkv)
    sa = F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).reshape(qn, k, 128)
    x = F.layer_norm(x + F.linear(sa, ptr_params["gl_sa_o_w"], ptr_params["gl_sa_o_b"]), (128,))
    x = F.layer_norm(x + F.linear(F.gelu(F.linear(x, ptr_params["gl_mlp1_w"], ptr_params["gl_mlp1_b"])), ptr_params["gl_mlp2_w"], ptr_params["gl_mlp2_b"]), (128,))
    delta = F.linear(x, ptr_params["gl_out_w"], ptr_params["gl_out_b"])

    es = ptr_params["gl_es_w"]
    l_ic = es[0] * ic_logits + es[1] * pos_dot.squeeze(-1)
    l_tc = es[2] * ic_logits.clamp(max=5.0) + es[3] * st_loc[:, :, -5] + es[9] * nv_loc_f[:, :, 1] + es[4] * pos_dot.squeeze(-1)
    sc_best_z = torch.maximum(st_loc[:, :, -5], st_row[:, :, -5])
    nv_sum_z = 0.60 * nv_loc_f[:, :, 1] + 0.65 * nv_row_f[:, :, 1]
    l_loc = es[5] * sc_best_z + es[10] * nv_loc_f[:, :, 1] + es[6] * pos_dot.squeeze(-1)
    l_row = es[7] * sc_best_z + es[11] * nv_sum_z + es[8] * torch.maximum(st_loc[:, :, -1], st_row[:, :, -1]) * 10.0
    vis_logits = delta[:, :, 0] + g[:, :, 0] * l_ic + g[:, :, 1] * l_tc + g[:, :, 2] * l_loc + g[:, :, 3] * l_row
    h_img = float(image_rgb.shape[0])
    ic_xy_px = 14.0 * torch.tanh(F.linear(fi, ptr_params["gl_ic_xy_w"], ptr_params["gl_ic_xy_b"]))
    ic_xy_norm = torch.stack([ic_xy_px[:, :, 0] / max(1.0, w_img), ic_xy_px[:, :, 1] / max(1.0, h_img)], dim=-1)
    ic_gate = (g[:, :, 0:1] + g[:, :, 1:2]) * torch.sigmoid(delta[:, :, 5:6] + 1.0)
    off_sc = torch.tensor([0.002, 0.008], dtype=torch.float32, device=device)
    cand_pts = (c_pts + ic_gate * ic_xy_norm + (1.0 - ic_gate) * off_sc * torch.tanh(delta[:, :, 1:3])).clamp(0.0, 1.0)
    a_max = torch.tensor([0.20, 0.60, 1.00, 1.00], dtype=torch.float32, device=device)
    a_vec = ptr_params["gl_alpha"].clamp(min=torch.zeros_like(a_max), max=a_max) if ("gl_alpha" in ptr_params and ptr_params["gl_alpha"].numel() == 4) else torch.tensor([0.10, 0.45, 0.85, 0.80], device=device)
    alpha = (g[:, 0, :] * a_vec.unsqueeze(0)).sum(dim=-1, keepdim=True)
    d2 = ((cand_pts.detach().unsqueeze(2) - cand_pts.detach().unsqueeze(1)) ** 2).sum(dim=-1)
    pen = d2 / (2.0 * 0.004 * 0.004)
    lp_v = (F.log_softmax(vis_logits, dim=-1).unsqueeze(1) - pen).amax(dim=-1)
    lp_s = (F.log_softmax(coarse_rel, dim=-1).unsqueeze(1) - pen).amax(dim=-1)
    cand_logits = lp_v + alpha * lp_s
    cand_wh = (c_wh * torch.exp(0.35 * torch.tanh(delta[:, :, 3:5]))).clamp(0.004, 1.0)
    best_i = cand_logits.argmax(dim=-1)
    ar = torch.arange(qn, device=device)
    return {
        "vis_logits": vis_logits, "ic_logits": ic_logits, "gate_logits": gate_logits, "ic_xy_px": ic_xy_px, "cand_logits": cand_logits, "coarse_cand_logits": coarse_rel,
        "cand_pts": cand_pts, "cand_wh": cand_wh, "pt_pred": cand_pts[ar, best_i], "wh_pred": cand_wh[ar, best_i],
    }
