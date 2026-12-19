"""Four-term Paired Counterfactual + Mechanics Distillation Meta-Training Losses (TODO #14).

Pure functional module (zero classes; strictly <= 400 lines).
Encodes counterfactual rule sensitivity directly into the meta-training objective:
  1. Balanced Tactic-Family Policy/Value Distillation (KL + SmoothL1 + worst-family max);
  2. Paired Counterfactual Policy-Flip Loss (base vs decisive KB flip on SAME state `s`
     with explicit hysteresis / flip-margin penalty);
  3. Support-Disjoint Irrelevant-Edit Invariance Loss (symmetric KL + value consistency);
  4. Mechanics Dynamics Auxiliary Distillation (speed order, counter, shield break,
     lethal kill, and log-normalized damage).
"""

import torch
import torch.nn.functional as F

from dynareason.meta_combat.ruleset_gen import TACTIC_FAMILIES

NUM_TACTICS = len(TACTIC_FAMILIES)


def masked_log_softmax_probs(logits, cand_mask):
    """Numerically safe masked log_softmax & probabilities over variable-K legal candidates."""
    mask_b = cand_mask.to(torch.bool)
    safe_logits = logits.masked_fill(~mask_b, -1e4)
    log_p = F.log_softmax(safe_logits, dim=-1)
    probs = torch.exp(log_p) * mask_b.to(logits.dtype)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return log_p, probs


def balanced_tactic_loss(per_sample_loss, tactic_ids, num_families=NUM_TACTICS, worst_weight=0.25):
    """M1-style balanced mean across tactic families + worst-family pressure (0 GPU syncs)."""
    n_f = int(num_families)
    tids = tactic_ids.to(torch.long).clamp(0, n_f - 1)
    sums = torch.zeros(n_f, dtype=per_sample_loss.dtype, device=per_sample_loss.device)
    cnts = torch.zeros(n_f, dtype=per_sample_loss.dtype, device=per_sample_loss.device)
    sums.scatter_add_(0, tids, per_sample_loss)
    cnts.scatter_add_(0, tids, torch.ones_like(per_sample_loss))
    valid = cnts > 0
    means = torch.where(valid, sums / cnts.clamp_min(1.0), torch.zeros_like(sums))
    bal_mean = means.sum() / valid.to(per_sample_loss.dtype).sum().clamp_min(1.0)
    return bal_mean + float(worst_weight) * means.max()


def distill_policy_value_loss(logits, value_pred, pi_oracle, v_oracle,
                              cand_mask, tactic_ids=None, val_weight=0.5):
    """Cross-rule soft KL policy distillation + CTDE value SmoothL1 with tactic balance."""
    mask_f = cand_mask.to(logits.dtype)
    log_p, _ = masked_log_softmax_probs(logits, cand_mask)
    pi_safe = (pi_oracle * mask_f).clamp_min(1e-8)
    pi_norm = pi_safe / (pi_safe * mask_f).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    # KL(pi_oracle || pi_theta) = sum_k pi_k * (log pi_k - log p_k)
    per_kl = ((pi_norm * (pi_norm.log() - log_p)) * mask_f).sum(dim=-1)
    if tactic_ids is not None:
        pol_loss = balanced_tactic_loss(per_kl, tactic_ids)
    else:
        pol_loss = per_kl.mean()
    val_loss = F.smooth_l1_loss(value_pred.reshape(-1), v_oracle.reshape(-1))
    return pol_loss + float(val_weight) * val_loss, {"policy_kl": pol_loss.detach(), "value_loss": val_loss.detach()}


def paired_cf_flip_loss(logits_base, logits_cf, pi_base, pi_cf,
                        cand_mask, flip_margin=1.5, hysteresis_weight=1.0):
    """Paired Counterfactual Rule-Flip Loss on IDENTICAL battle state `s` under (KB, KB_flip).

    Supervises both policies against their respective Oracles AND explicitly
    penalizes hysteresis (model clinging to old action `a_old` after KB flips to `a_new`).
    """
    mask_f = cand_mask.to(logits_base.dtype)
    log_pb, _ = masked_log_softmax_probs(logits_base, cand_mask)
    log_pc, prob_c = masked_log_softmax_probs(logits_cf, cand_mask)

    pib = (pi_base * mask_f).clamp_min(1e-8)
    pib = pib / (pib * mask_f).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    pic = (pi_cf * mask_f).clamp_min(1e-8)
    pic = pic / (pic * mask_f).sum(dim=-1, keepdim=True).clamp_min(1e-8)

    kl_b = ((pib * (pib.log() - log_pb)) * mask_f).sum(dim=-1).mean()
    kl_c = ((pic * (pic.log() - log_pc)) * mask_f).sum(dim=-1).mean()

    a_old = pi_base.masked_fill(~cand_mask.to(torch.bool), -1.0).argmax(dim=-1)
    a_new = pi_cf.masked_fill(~cand_mask.to(torch.bool), -1.0).argmax(dim=-1)
    flipped = (a_old != a_new).to(logits_base.dtype)

    bsz = int(logits_base.shape[0])
    ar = torch.arange(bsz, device=logits_base.device)
    s_new = logits_cf[ar, a_new]
    s_old = logits_cf[ar, a_old]
    # Margin hinge: require s_new >= s_old + flip_margin + penalize lingering prob on a_old
    margin_pen = F.relu(float(flip_margin) - (s_new - s_old))
    cling_pen = prob_c[ar, a_old]
    hyst_loss = ((margin_pen + 1.5 * cling_pen) * flipped).sum() / flipped.sum().clamp_min(1.0)
    ce_cf = F.cross_entropy(logits_cf.masked_fill(~cand_mask.to(torch.bool), -1e4), a_new)

    total = 0.5 * (kl_b + kl_c) + 0.5 * ce_cf + float(hysteresis_weight) * hyst_loss
    return total, {"cf_kl": (0.5 * (kl_b + kl_c)).detach(), "cf_hysteresis": hyst_loss.detach()}


def disjoint_invariance_loss(logits_base, logits_irr, val_base, val_irr, cand_mask):
    """Symmetric KL + value consistency under support-disjoint irrelevant KB patches."""
    mask_f = cand_mask.to(logits_base.dtype)
    log_pb, pb = masked_log_softmax_probs(logits_base, cand_mask)
    log_pi, pi = masked_log_softmax_probs(logits_irr, cand_mask)
    # Symmetric KL = 0.5 * (KL(pb || pi) + KL(pi || pb))
    kl_bi = ((pb * (log_pb - log_pi)) * mask_f).sum(dim=-1)
    kl_ib = ((pi * (log_pi - log_pb)) * mask_f).sum(dim=-1)
    sym_kl = 0.5 * (kl_bi + kl_ib).mean()
    val_mse = F.mse_loss(val_irr.reshape(-1), val_base.detach().reshape(-1))
    return sym_kl + 0.25 * val_mse, {"disjoint_sym_kl": sym_kl.detach()}


def mechanics_dynamics_loss(aux_out, batch):
    """Distill speed precedence, counter trigger, shield break, lethal, and log-damage."""
    cm = batch["cand_mask"].to(torch.float32)
    den_c = cm.sum().clamp_min(1.0)
    em = batch["ent_mask"].to(torch.float32)
    pair_m = em.unsqueeze(2) * em.unsqueeze(1)
    n_u = int(em.shape[1])
    eye = torch.eye(n_u, dtype=torch.float32, device=em.device).unsqueeze(0)
    pair_m = pair_m * (1.0 - eye)
    den_p = pair_m.sum().clamp_min(1.0)

    l_spd = (F.binary_cross_entropy_with_logits(
        aux_out["speed_order_logits"], batch["gt_spd_order"], reduction="none",
    ) * pair_m).sum() / den_p
    l_cnt = (F.binary_cross_entropy_with_logits(
        aux_out["counter_logits"], batch["gt_counter"], reduction="none",
    ) * cm).sum() / den_c
    l_shd = (F.binary_cross_entropy_with_logits(
        aux_out["shield_break_logits"], batch["gt_shd_brk"], reduction="none",
    ) * cm).sum() / den_c
    l_lth = (F.binary_cross_entropy_with_logits(
        aux_out["lethal_logits"], batch["gt_lethal"], reduction="none",
    ) * cm).sum() / den_c
    l_dmg = (F.smooth_l1_loss(
        aux_out["dmg_pred"], batch["gt_dmg"], reduction="none",
    ) * cm).sum() / den_c
    total = l_spd + l_cnt + l_shd + l_lth + l_dmg
    if "score_pred" in aux_out and "gt_scores" in batch:
        # Center per-battle scores across legal actions for scale-clean regression
        gt_sc = batch["gt_scores"]
        gt_mean = (gt_sc * cm).sum(dim=-1, keepdim=True) / cm.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pr_sc = aux_out["score_pred"]
        pr_mean = (pr_sc * cm).sum(dim=-1, keepdim=True) / cm.sum(dim=-1, keepdim=True).clamp_min(1.0)
        l_sc_abs = (F.smooth_l1_loss(pr_sc, gt_sc, reduction="none") * cm).sum() / den_c
        l_sc_rel = (F.smooth_l1_loss(pr_sc - pr_mean, gt_sc - gt_mean, reduction="none") * cm).sum() / den_c
        total = total + 1.0 * l_sc_abs + 1.0 * l_sc_rel
    return total, {
        "mech_spd": l_spd.detach(), "mech_cnt": l_cnt.detach(),
        "mech_lth": l_lth.detach(), "mech_dmg": l_dmg.detach(),
    }


def compute_joint_meta_loss(out_base, batch_base, out_cf=None, batch_cf=None,
                            out_irr=None, weights=None):
    """Unified 4-term DynaReason Meta-Training Loss (configurable for ablations)."""
    w = {
        "distill": 1.0, "cf": 1.2, "disjoint": 0.8, "mech": 0.6, "ponder": 0.005,
    }
    if weights:
        w.update(weights)

    loss_d, info_d = distill_policy_value_loss(
        out_base["logits"], out_base["value"],
        batch_base["pi_oracle"], batch_base["v_oracle"],
        batch_base["cand_mask"], tactic_ids=batch_base["tactic_id"],
    )
    total = float(w["distill"]) * loss_d
    metrics = dict(info_d)

    if out_cf is not None and batch_cf is not None and float(w["cf"]) > 0.0:
        loss_cf, info_cf = paired_cf_flip_loss(
            out_base["logits"], out_cf["logits"],
            batch_base["pi_oracle"], batch_cf["pi_oracle"],
            batch_base["cand_mask"],
        )
        total = total + float(w["cf"]) * loss_cf
        metrics.update(info_cf)

    if out_irr is not None and float(w["disjoint"]) > 0.0:
        loss_irr, info_irr = disjoint_invariance_loss(
            out_base["logits"], out_irr["logits"],
            out_base["value"], out_irr["value"],
            batch_base["cand_mask"],
        )
        total = total + float(w["disjoint"]) * loss_irr
        metrics.update(info_irr)

    if "aux" in out_base and float(w["mech"]) > 0.0:
        loss_m, info_m = mechanics_dynamics_loss(out_base["aux"], batch_base)
        total = total + float(w["mech"]) * loss_m
        metrics.update(info_m)

    if "ponder_kl" in out_base and float(w["ponder"]) > 0.0:
        total = total + float(w["ponder"]) * out_base["ponder_kl"]
    return total, metrics
