//! Tier-0 Frozen `LoopedReasoningCore` (variable depth T + PonderNet/ACT early exit +
//! Q/K RMSNorm Joint Attention + SwiGLU + HyperLoRA + Tier-2 Fast Weights + Pointer/CTDE heads).


use std::thread;

use anyhow::Result;
use candle_core::{DType, Tensor, D};
use candle_nn::ops::{sigmoid, silu, softmax_last_dim};

use crate::config::ModelCfg;
use crate::core_loader::LoadedCoreParams;
use crate::dkw_loader::{DynamicKbSlot, KbWeights};
use crate::fast_weights::EpisodeFastWeights;
use crate::ops::{
    encode_entity_tokens, encode_global_context_token, encode_skill_cards, gather_3d,
    linear_no_bias, linear_wb, rms_norm,
};
use crate::tier1::{
    apply_hyperlora_layer, compile_and_query_rel_dynffn, compile_hyperlora,
    compile_skill_op_weights, recurrent_operator_step, HyperLoraState,
};

pub struct CombatBatch {
    pub ent_sym: Tensor,   // [B, N, 24]
    pub ent_tag: Tensor,   // [B, N, 24]
    pub ent_tags2: Tensor, // [B, N, 3, 24]
    pub ent_num: Tensor,   // [B, N, 16]
    pub ent_mask: Tensor,  // [B, N] U8 (0/1)
    pub card_sym: Tensor,  // [B, C, 24]
    pub card_tag: Tensor,  // [B, C, 24]
    pub card_num: Tensor,  // [B, C, 19]
    pub kb_facts: Tensor,  // [B, R, 54]
    pub kb_mask: Tensor,   // [B, R] U8 (0/1)
    pub glob_sym: Tensor,  // [B, 24]
    pub glob_num: Tensor,  // [B, 14]
    pub a_idx: Tensor,     // [B, K] U32
    pub c_idx: Tensor,     // [B, K] U32
    pub t_idx: Tensor,     // [B, K] U32
    pub cand_mask: Tensor, // [B, K] U8 (0/1)
}

pub struct CombatOutput {
    pub logits: Tensor,         // [B, K] F32
    pub probs: Tensor,          // [B, K] F32
    pub value: Tensor,          // [B] F32 in [-1, 1]
    pub steps_executed: usize,
}

fn joint_self_attention(
    x: &Tensor, core: &LoadedCoreParams, pre: &str, n_heads: usize, attn_bias: Option<&Tensor>, parallel: bool,
) -> Result<Tensor> {
    let (bsz, seq_len, d) = x.dims3()?;
    let d_head = d / n_heads;
    let h = rms_norm(x, core.get(&format!("{pre}norm_attn.w"))?, 1e-6)?;

    // 3-way column-parallel Q/K/V projections (zero redundant weight reads, L2-resident!)
    let (q_v, k_v, v_v) = if parallel && core.params_t.contains_key(&format!("{pre}q.w")) {
        let (wq, wk, wv) = (core.get_t(&format!("{pre}q.w"))?, core.get_t(&format!("{pre}k.w"))?, core.get_t(&format!("{pre}v.w"))?);
        thread::scope(|s| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            let hk = s.spawn(|| -> Result<Vec<f32>> { Ok(linear_no_bias(&h, wk)?.flatten_all()?.to_vec1::<f32>()?) });
            let hv = s.spawn(|| -> Result<Vec<f32>> { Ok(linear_no_bias(&h, wv)?.flatten_all()?.to_vec1::<f32>()?) });
            let rq = linear_no_bias(&h, wq)?.flatten_all()?.to_vec1::<f32>()?;
            Ok((rq, hk.join().expect("k")?, hv.join().expect("v")?))
        })?
    } else {
        let qkv = linear_no_bias(&h, core.get_t(&format!("{pre}qkv.w"))?)?;
        let q_v = qkv.narrow(D::Minus1, 0, d)?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let k_v = qkv.narrow(D::Minus1, d, d)?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        let v_v = qkv.narrow(D::Minus1, 2 * d, d)?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
        (q_v, k_v, v_v)
    };

    let qn_w = core.get(&format!("{pre}q_norm.w"))?.to_vec1::<f32>()?;
    let kn_w = core.get(&format!("{pre}k_norm.w"))?.to_vec1::<f32>()?;
    let bias_v = attn_bias.map(|b| b.flatten_all()?.to_vec1::<f32>()).transpose()?;
    let scale = 1.0f32 / (d_head as f32).sqrt();
    let mut q_buf = vec![0.0f32; seq_len * d_head];
    let mut k_buf = vec![0.0f32; seq_len * d_head];
    let mut sc_buf = vec![0.0f32; seq_len];
    let mut out_v = vec![0.0f32; bsz * seq_len * d];

    for b in 0..bsz {
        let b_off = b * seq_len * d;
        let b_bias = bias_v.as_ref().map(|bv| &bv[b * seq_len..(b + 1) * seq_len]);
        for hd in 0..n_heads {
            let h_off = hd * d_head;
            for s in 0..seq_len {
                let src = b_off + s * d + h_off;
                let (mut qss, mut kss) = (0.0f32, 0.0f32);
                for j in 0..d_head {
                    let (qx, kx) = (q_v[src + j], k_v[src + j]);
                    qss += qx * qx;
                    kss += kx * kx;
                }
                let qinv = 1.0f32 / (qss / d_head as f32 + 1e-6).sqrt();
                let kinv = 1.0f32 / (kss / d_head as f32 + 1e-6).sqrt();
                let dst = s * d_head;
                for j in 0..d_head {
                    q_buf[dst + j] = q_v[src + j] * qinv * qn_w[j];
                    k_buf[dst + j] = k_v[src + j] * kinv * kn_w[j];
                }
            }
            for i in 0..seq_len {
                let qi = &q_buf[i * d_head..(i + 1) * d_head];
                let mut mx = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let kt = &k_buf[t * d_head..(t + 1) * d_head];
                    let mut dot = 0.0f32;
                    for j in 0..d_head { dot += qi[j] * kt[j]; }
                    let mut v = dot * scale;
                    if let Some(bv) = b_bias { v += bv[t]; }
                    sc_buf[t] = v;
                    if v > mx { mx = v; }
                }
                let mut denom = 0.0f32;
                for t in 0..seq_len {
                    let e = (sc_buf[t] - mx).exp();
                    sc_buf[t] = e;
                    denom += e;
                }
                let inv_d = 1.0f32 / denom.max(1e-12);
                let out_dst = b_off + i * d + h_off;
                for t in 0..seq_len {
                    let w = sc_buf[t] * inv_d;
                    let sv = b_off + t * d + h_off;
                    for j in 0..d_head { out_v[out_dst + j] += w * v_v[sv + j]; }
                }
            }
        }
    }
    let out_t = Tensor::from_vec(out_v, (bsz, seq_len, d), x.device())?;
    linear_no_bias(&out_t, core.get_t(&format!("{pre}o.w"))?)
}

fn swiglu_ffn_slice(
    x: &Tensor, core: &LoadedCoreParams, pre: &str, lora: Option<&HyperLoraState>, layer_idx: usize,
) -> Result<Tensor> {
    let h = rms_norm(x, core.get(&format!("{pre}norm_ffn.w"))?, 1e-6)?;
    let gu = linear_no_bias(&h, core.get_t(&format!("{pre}ffn_gate_up.w"))?)?;
    let half = gu.dim(D::Minus1)? / 2;
    let gate = gu.narrow(D::Minus1, 0, half)?;
    let up = gu.narrow(D::Minus1, half, half)?;
    let mut out = linear_no_bias(&silu(&gate)?.mul(&up)?, core.get_t(&format!("{pre}ffn_down.w"))?)?;
    if let Some(lr) = lora { if layer_idx < lr.u.dim(0)? { out = out.add(&apply_hyperlora_layer(&h, lr, layer_idx)?)?; } }
    Ok(out)
}

fn swiglu_ffn(
    x: &Tensor, core: &LoadedCoreParams, pre: &str, lora: Option<&HyperLoraState>, layer_idx: usize, parallel: bool,
) -> Result<Tensor> {
    if parallel && core.params_t.contains_key(&format!("{pre}ffn_g0")) {
        let h = rms_norm(x, core.get(&format!("{pre}norm_ffn.w"))?, 1e-6)?;
        let g_w = [core.get_t(&format!("{pre}ffn_g0"))?, core.get_t(&format!("{pre}ffn_g1"))?, core.get_t(&format!("{pre}ffn_g2"))?, core.get_t(&format!("{pre}ffn_g3"))?];
        let u_w = [core.get_t(&format!("{pre}ffn_u0"))?, core.get_t(&format!("{pre}ffn_u1"))?, core.get_t(&format!("{pre}ffn_u2"))?, core.get_t(&format!("{pre}ffn_u3"))?];
        let d_w = [core.get_t(&format!("{pre}ffn_d0"))?, core.get_t(&format!("{pre}ffn_d1"))?, core.get_t(&format!("{pre}ffn_d2"))?, core.get_t(&format!("{pre}ffn_d3"))?];
        let parts: Vec<Tensor> = thread::scope(|s| -> Result<Vec<Tensor>> {
            let mut hs = Vec::with_capacity(3);
            for p in 1..4 {
                let (hr, gw, uw, dw) = (&h, g_w[p], u_w[p], d_w[p]);
                hs.push(s.spawn(move || -> Result<Tensor> {
                    linear_no_bias(&silu(&linear_no_bias(hr, gw)?)?.mul(&linear_no_bias(hr, uw)?)?, dw)
                }));
            }
            let p0 = linear_no_bias(&silu(&linear_no_bias(&h, g_w[0])?)?.mul(&linear_no_bias(&h, u_w[0])?)?, d_w[0])?;
            let mut v = Vec::with_capacity(4);
            v.push(p0);
            for hd in hs { v.push(hd.join().expect("sw join")?); }
            Ok(v)
        })?;
        let mut out = parts[0].add(&parts[1])?.add(&parts[2])?.add(&parts[3])?;
        if let Some(lr) = lora { if layer_idx < lr.u.dim(0)? { out = out.add(&apply_hyperlora_layer(&h, lr, layer_idx)?)?; } }
        return Ok(out);
    }
    swiglu_ffn_slice(x, core, pre, lora, layer_idx)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn looped_backbone_step_pub(
    tokens: &Tensor, slots: &Tensor, inj_src: Option<&Tensor>, step_idx: usize,
    core: &LoadedCoreParams, cfg: &ModelCfg, tok_mask_f: &Tensor, attn_bias: Option<&Tensor>,
    lora: Option<&HyperLoraState>, fast_weights: Option<&EpisodeFastWeights>, compute_halt: bool, parallel: bool,
) -> Result<(Tensor, Tensor, Option<Tensor>)> {
    let (_bsz, n_slots, d_model) = slots.dims3()?;
    let step_emb_all = core.get("bb.step_emb")?;
    let s_i = step_idx.min(step_emb_all.dim(0)? - 1);
    let step_e = step_emb_all.get(s_i)?.reshape((1, 1, d_model))?;

    let cur_tokens = if step_idx > 0 {
        let src = inj_src.expect("inj_src required for step_idx > 0");
        let cat = Tensor::cat(&[tokens, src], D::Minus1)?;
        let inj_gate = sigmoid(&linear_wb(&cat, core.get_t("bb.inj.gate.w")?, core.get("bb.inj.gate.b")?)?)?;
        tokens.add(&inj_gate.mul(src)?)?.broadcast_add(&step_e)?
    } else {
        tokens.broadcast_add(&step_e)?
    };
    let cur_slots = slots.broadcast_add(&step_e)?;
    let mut joint = Tensor::cat(&[&cur_slots, &cur_tokens], 1)?;

    for l in 0..cfg.bb.n_unique_layers {
        let pre = format!("bb.layer{l}.");
        let attn_out = joint_self_attention(&joint, core, &pre, cfg.bb.n_heads, attn_bias, parallel)?;
        joint = joint.add(&attn_out.broadcast_mul(core.get(&format!("{pre}ls_attn"))?)?)?;
        let ffn_out = swiglu_ffn(&joint, core, &pre, lora, l, parallel)?;
        joint = joint.add(&ffn_out.broadcast_mul(core.get(&format!("{pre}ls_ffn"))?)?)?;
    }

    let mut next_cur_slots = joint.narrow(1, 0, n_slots)?;
    let next_cur_tokens = joint.narrow(1, n_slots, joint.dim(1)? - n_slots)?.broadcast_mul(tok_mask_f)?;

    if let Some(fw) = fast_weights {
        let fw_out = fw.read_into_slots(&next_cur_slots, core, &cfg.bb)?;
        next_cur_slots = next_cur_slots.add(&fw_out.broadcast_mul(core.get("bb.fw.ls")?)?)?;
    }

    let cand_slots = linear_no_bias(&next_cur_slots, core.get_t("bb.slot_upd.val.w")?)?;
    let z_gate = sigmoid(&linear_wb(&Tensor::cat(&[slots, &cand_slots], D::Minus1)?, core.get_t("bb.slot_upd.gate.w")?, core.get("bb.slot_upd.gate.b")?)?)?;
    let one_m_z = (Tensor::ones_like(&z_gate)? - &z_gate)?;
    let next_slots = slots.mul(&one_m_z)?.add(&cand_slots.mul(&z_gate)?)?;

    let halt_lam = if compute_halt {
        let sp = rms_norm(&next_slots.mean(1)?, core.get("bb.halt.norm.w")?, 1e-6)?;
        let hh = silu(&linear_wb(&sp, core.get_t("bb.halt.w1")?, core.get("bb.halt.b1")?)?)?;
        Some(sigmoid(&linear_wb(&hh, core.get_t("bb.halt.w2")?, core.get("bb.halt.b2")?)?.squeeze(D::Minus1)?)?)
    } else { None };
    Ok((next_cur_tokens, next_slots, halt_lam))
}

pub(crate) fn predict_ctde_value_pub(
    ent_h: &Tensor, pooled: &Tensor, ent_mask_f: &Tensor, core: &LoadedCoreParams,
) -> Result<Tensor> {
    let denom = ent_mask_f.sum(1)?.clamp(1.0f64, f64::INFINITY)?;
    let mean_e = ent_h.broadcast_mul(ent_mask_f)?.sum(1)?.broadcast_div(&denom)?;
    let inv_m = (Tensor::ones_like(ent_mask_f)?.sub(ent_mask_f)? * (-1e4f64))?;
    let max_e = ent_h.broadcast_add(&inv_m)?.max(1)?;
    let vn = core.get("hd.val.norm")?;
    let feat = Tensor::cat(
        &[rms_norm(pooled, vn, 1e-6)?, rms_norm(&mean_e, vn, 1e-6)?, rms_norm(&max_e, vn, 1e-6)?],
        D::Minus1,
    )?;
    let h = linear_wb(&feat, core.get_t("hd.val.w1")?, core.get("hd.val.b1")?)?.gelu_erf()?;
    let raw = linear_wb(&h, core.get_t("hd.val.w2")?, core.get("hd.val.b2")?)?.squeeze(D::Minus1)?;
    Ok(raw.tanh()?)
}

pub(crate) fn readout_logits_pub(
    cand_state: &Tensor, mask_f: &Tensor, core: &LoadedCoreParams,
) -> Result<(Tensor, Tensor)> {
    let lh = linear_wb(cand_state, core.get_t("hd.aux.lethal1.w")?, core.get("hd.aux.lethal1.b")?)?.gelu_erf()?;
    let lethal = sigmoid(&linear_wb(&lh, core.get_t("hd.aux.lethal2.w")?, core.get("hd.aux.lethal2.b")?)?)?;
    let counter = sigmoid(&linear_wb(cand_state, core.get_t("hd.aux.counter.w")?, core.get("hd.aux.counter.b")?)?)?;
    let shd_brk = sigmoid(&linear_wb(cand_state, core.get_t("hd.aux_shd.w")?, core.get("hd.aux_shd.b")?)?)?;
    let dmg_p = linear_wb(cand_state, core.get_t("hd.aux_dmg_s.w")?, core.get("hd.aux_dmg_s.b")?)?;
    let sc_p = linear_wb(cand_state, core.get_t("hd.aux_sc.w")?, core.get("hd.aux_sc.b")?)?;
    let mech = Tensor::cat(&[&lethal, &counter, &shd_brk, &dmg_p, &sc_p], D::Minus1)?;
    let boost = linear_wb(&mech, core.get_t("hd.mech_boost.w")?, core.get("hd.mech_boost.b")?)?.squeeze(D::Minus1)?;
    let base_l = linear_wb(cand_state, core.get_t("hd.cref.out.w")?, core.get("hd.cref.out.b")?)?.squeeze(D::Minus1)?;
    let raw = base_l.add(&boost)?;

    let m2 = mask_f.squeeze(2)?;
    let inv_m = (Tensor::ones_like(&m2)?.sub(&m2)? * (-1e9f64))?;
    let logits = raw.add(&inv_m)?;
    let probs_raw = softmax_last_dim(&logits)?.mul(&m2)?;
    let p_sum = probs_raw.sum_keepdim(D::Minus1)?.clamp(1e-12f64, f64::INFINITY)?;
    let probs = probs_raw.broadcast_div(&p_sum)?;
    Ok((logits, probs))
}

/// Pure-Rust frozen `LoopedReasoningCore` inference runtime with RCU dynamic KB slot.
pub struct LoopedReasoningCore {
    pub core: LoadedCoreParams,
    pub kb_slot: Option<DynamicKbSlot>,
}

impl LoopedReasoningCore {
    pub fn new(core: LoadedCoreParams, initial_kb: Option<std::sync::Arc<KbWeights>>) -> Self {
        let kb_slot = initial_kb.map(|kb| DynamicKbSlot::new(kb, core.manifest.core_sha256.clone()));
        Self { core, kb_slot }
    }

    pub fn cfg(&self) -> &ModelCfg { &self.core.manifest.cfg }

    /// Exact full-batch forward pass matching Python `forward_combat_reasoner` (`< 1e-4` FP32).
    pub fn forward_batch(
        &self,
        batch: &CombatBatch,
        num_steps: usize,
        early_exit: bool,
        fast_weights: Option<&EpisodeFastWeights>,
    ) -> Result<CombatOutput> {
        let cfg = self.cfg();
        let (bsz, k_len) = batch.a_idx.dims2()?;
        let e_tok = encode_entity_tokens(&batch.ent_sym, &batch.ent_tag, &batch.ent_num, &cfg.enc, &self.core)?;
        let g_tok = encode_global_context_token(&batch.glob_sym, &batch.glob_num, &cfg.enc, &self.core)?;
        let c_emb = encode_skill_cards(&batch.card_sym, &batch.card_tag, &batch.card_num, &cfg.enc, &self.core)?;

        let lora = compile_hyperlora(&batch.glob_num, &self.core, cfg)?;
        let rel_feat = compile_and_query_rel_dynffn(&batch.ent_tags2, &batch.card_tag, &batch.kb_facts, &batch.kb_mask, &batch.a_idx, &batch.c_idx, &batch.t_idx, &self.core)?;
        let op_w = compile_skill_op_weights(&batch.ent_num, &batch.card_num, &batch.glob_num, &batch.a_idx, &batch.c_idx, &batch.t_idx, &rel_feat, &self.core, cfg)?;

        let tok_init = Tensor::cat(&[&g_tok, &e_tok], 1)?;
        let ent_m_f = batch.ent_mask.to_dtype(DType::F32)?;
        let g_m = Tensor::ones((bsz, 1), DType::F32, e_tok.device())?;
        let tok_m = Tensor::cat(&[&g_m, &ent_m_f], 1)?;
        let tok_m_3 = tok_m.unsqueeze(2)?;
        let slot_m = Tensor::ones((bsz, cfg.bb.n_slots), DType::F32, e_tok.device())?;
        let full_m = Tensor::cat(&[&slot_m, &tok_m], 1)?;
        let attn_bias = ((Tensor::ones_like(&full_m)?.sub(&full_m)?) * (-1e9f64))?
            .reshape((bsz, 1, 1, cfg.bb.n_slots + tok_m.dim(1)?))?;

        let c_cand = gather_3d(&c_emb, &batch.c_idx)?;
        let static_c = linear_no_bias(&c_cand, self.core.get_t("hd.cref.c.w")?)?
            .broadcast_add(&self.core.get("hd.cref.ev.b")?.reshape((1, 1, cfg.d_ptr))?)?;

        let mut cur_tokens = tok_init.clone();
        let mut cur_slots = self.core.get("bb.slot_init")?.unsqueeze(0)?.broadcast_as((bsz, cfg.bb.n_slots, cfg.d_model))?.contiguous()?;
        let inj_src = if num_steps > 1 { Some(linear_no_bias(&tok_init, self.core.get_t("bb.inj.proj.w")?)?) } else { None };
        let mut cand_state = Tensor::zeros((bsz, k_len, cfg.d_ptr), DType::F32, e_tok.device())?;
        let cand_m_f = batch.cand_mask.to_dtype(DType::F32)?.unsqueeze(2)?;
        let out_norm_w = self.core.get("bb.out_norm.w")?;

        let (mut rem_prob, mut cum_halt, mut steps_exec) = (vec![1.0f32; bsz], vec![0.0f32; bsz], 0usize);
        let (mut ent_h_last, mut pooled_last) = (e_tok.clone(), cur_slots.mean(1)?);

        for t in 0..num_steps {
            let need_halt = early_exit && (t + 1 >= cfg.bb.min_steps) && (t + 1 < num_steps);
            let (nt, ns, lam_opt) = looped_backbone_step_pub(
                &cur_tokens, &cur_slots, inj_src.as_ref(), t, &self.core, cfg,
                &tok_m_3, Some(&attn_bias), Some(&lora), fast_weights, need_halt, false,
            )?;
            cur_tokens = nt;
            cur_slots = ns;
            steps_exec = t + 1;

            let n_ent = e_tok.dim(1)?;
            let ent_h_t = rms_norm(&cur_tokens.narrow(1, 1, n_ent)?, out_norm_w, 1e-6)?;
            let pooled_t = rms_norm(&cur_slots, out_norm_w, 1e-6)?.mean(1)?;
            cand_state = recurrent_operator_step(
                &cand_state, &ent_h_t, &pooled_t, &static_c, &op_w,
                &batch.a_idx, &batch.t_idx, &cand_m_f, &self.core,
            )?;
            ent_h_last = ent_h_t;
            pooled_last = pooled_t;

            if let Some(lam) = lam_opt {
                let lv = lam.to_vec1::<f32>()?;
                let mut all_halt = true;
                for i in 0..bsz {
                    cum_halt[i] += rem_prob[i] * lv[i];
                    rem_prob[i] *= 1.0 - lv[i];
                    if cum_halt[i] < cfg.bb.halt_threshold { all_halt = false; }
                }
                if all_halt { break; }
            }
        }

        let ent_h = ent_h_last.add(&e_tok)?;
        let value = predict_ctde_value_pub(&ent_h, &pooled_last, &ent_m_f.unsqueeze(2)?, &self.core)?;
        let (logits, probs) = readout_logits_pub(&cand_state, &cand_m_f, &self.core)?;
        Ok(CombatOutput { logits, probs, value, steps_executed: steps_exec })
    }

    /// Ultra-fast shared-backbone (`B=1`) 10v10 multi-unit turn forward using the lock-free
    /// active `KbWeights` snapshot (zero-broadcast factored fast path -> `< 10ms` CPU P99!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_turn_with_kb(
        &self, kb: &KbWeights, ent_sym_1: &Tensor, ent_tag_1: &Tensor, ent_tags2_1: &Tensor,
        ent_num_1: &Tensor, glob_num_1: &Tensor, a_idx_b: &Tensor, c_idx_b: &Tensor,
        t_idx_b: &Tensor, cand_mask_b: &Tensor, num_steps: usize, fast_weights: Option<&EpisodeFastWeights>,
    ) -> Result<CombatOutput> {
        crate::fast_turn::forward_turn_with_kb_fast(
            &self.core, self.cfg(), kb, ent_sym_1, ent_tag_1, ent_tags2_1, ent_num_1,
            glob_num_1, a_idx_b, c_idx_b, t_idx_b, cand_mask_b, num_steps, fast_weights,
        )
    }
}
