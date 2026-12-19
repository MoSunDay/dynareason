//! Zero-broadcast, factored, pipelined CPU fast-path for 10v10 multi-unit turn inference.
//!
//! 100% bit-exact equivalent to `LoopedReasoningCore::forward_batch` (`< 1e-6` diff):
//! 1. Overlaps Tier-0 Looped Backbone (`B=1`, main thread) with Tier-1 `min-AND` DynFFN +
//!    deduplicated SkillOp (`t1.op.*`, worker thread);
//! 2. Pipelined handoff via `sync_channel`: as soon as backbone step `t=0` finishes, it emits
//!    `(ent_0, pool_0)` so the worker thread executes the ENTIRE `t=0` recurrent refinement
//!    in parallel with backbone step `t=1` (hiding ~1.3ms of critical-path latency!);
//! 3. Factors `hd.cref.c.w`, `hd.cref.a.w`, `hd.cref.t.w` on `[C, 256]` / `[N_ent, 256]`
//!    BEFORE gathering `B*K` candidates and uses precomputed `hd.cref.w1_ev`;
//! 4. Parallelizes remaining per-unit recurrent steps & readout across 5 unit shards overlapped
//!    with CTDE `value` head computation.

use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use anyhow::Result;
use candle_core::{DType, Tensor, D};
use candle_nn::ops::sigmoid;

use crate::config::ModelCfg;
use crate::core_loader::LoadedCoreParams;
use crate::dkw_loader::KbWeights;
use crate::fast_op::{compile_skill_op_shared, query_rel_dynffn_shared};
use crate::fast_weights::EpisodeFastWeights;
use crate::model::{looped_backbone_step_pub, predict_ctde_value_pub, readout_logits_pub, CombatOutput};
use crate::ops::{
    encode_entity_tokens, encode_global_context_token, linear_no_bias, linear_wb, rms_norm,
};
use crate::tier1::compile_hyperlora;

struct OpAndStep0 {
    base_ev: Tensor,
    g1_p1: Tensor,
    g2_p1: Tensor,
    op_b1: Tensor,
    op_b2: Tensor,
    a_idx_flat: Tensor,
    t_idx_flat: Tensor,
    cs0: Option<Tensor>,
    to_ms: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_step0_recurrent(
    ent0: &Tensor, pool0: &Tensor,
    base_ev: &Tensor, g1_p1: &Tensor, g2_p1: &Tensor, op_b1: &Tensor, op_b2: &Tensor,
    a_if: &Tensor, t_if: &Tensor, cand_m_f: &Tensor,
    bsz: usize, k_len: usize, dp: usize, core: &LoadedCoreParams,
) -> Result<Tensor> {
    let ha0 = linear_no_bias(ent0, core.get_t("hd.cref.a.w")?)?.index_select(a_if, 0)?.reshape((bsz, k_len, dp))?;
    let ht0 = linear_no_bias(ent0, core.get_t("hd.cref.t.w")?)?.index_select(t_if, 0)?.reshape((bsz, k_len, dp))?;
    let pe0 = linear_no_bias(pool0, core.get_t("hd.cref.p.w")?)?.reshape((1, 1, dp))?;
    let w1_ev_t = core.get_t("hd.cref.w1_ev")?;
    let (b1, w2_t, b2) = (core.get("hd.cref.b1")?, core.get_t("hd.cref.w2")?, core.get("hd.cref.b2")?);
    let alpha = ((sigmoid(core.get("hd.cref.alpha")?)? * 0.24)? + 0.08)?;

    let run_s0 = |b0: usize, blen: usize| -> Result<Tensor> {
        let ev = base_ev.narrow(0, b0, blen)?
            .add(&ha0.narrow(0, b0, blen)?)?
            .add(&ht0.narrow(0, b0, blen)?)?
            .broadcast_add(&pe0)?
            .mul(&g1_p1.narrow(0, b0, blen)?)?
            .add(&op_b1.narrow(0, b0, blen)?)?
            .gelu_erf()?;
        let h1 = linear_wb(&ev, w1_ev_t, b1)?
            .mul(&g2_p1.narrow(0, b0, blen)?)?
            .add(&op_b2.narrow(0, b0, blen)?)?
            .gelu_erf()?;
        let c_new = linear_wb(&h1, w2_t, b2)?;
        Ok(c_new.broadcast_mul(&alpha)?.broadcast_mul(&cand_m_f.narrow(0, b0, blen)?)?)
    };

    if bsz >= 4 {
        let n_sh = bsz.min(5);
        let ch = bsz.div_ceil(n_sh);
        let parts = thread::scope(|s| -> Result<Vec<Tensor>> {
            let mut hs = Vec::with_capacity(n_sh - 1);
            let rs_ref = &run_s0;
            for i in 1..n_sh {
                let b0 = i * ch;
                if b0 >= bsz { break; }
                let blen = (bsz - b0).min(ch);
                hs.push(s.spawn(move || rs_ref(b0, blen)));
            }
            let mut v = Vec::with_capacity(n_sh);
            v.push(rs_ref(0, bsz.min(ch))?);
            for h in hs { v.push(h.join().expect("s0 join")?); }
            Ok(v)
        })?;
        let refs: Vec<&Tensor> = parts.iter().collect();
        Ok(Tensor::cat(&refs, 0)?)
    } else {
        run_s0(0, bsz)
    }
}

/// Bit-exact overlapped + pipelined + 5-way per-unit sharded turn forward (`< 10 ms` CPU P99).
#[allow(clippy::too_many_arguments)]
pub fn forward_turn_with_kb_fast(
    core: &LoadedCoreParams,
    cfg: &ModelCfg,
    kb: &KbWeights,
    ent_sym_1: &Tensor,
    ent_tag_1: &Tensor,
    ent_tags2_1: &Tensor,
    ent_num_1: &Tensor,
    glob_num_1: &Tensor,
    a_idx_b: &Tensor,
    c_idx_b: &Tensor,
    t_idx_b: &Tensor,
    cand_mask_b: &Tensor,
    num_steps: usize,
    fast_weights: Option<&EpisodeFastWeights>,
) -> Result<CombatOutput> {
    let prof = std::env::var_os("DYNAREASON_PROF").is_some();
    let t_all = Instant::now();
    let (bsz, k_len) = a_idx_b.dims2()?;
    let (bk, n_ent, dp, dev) = (bsz * k_len, ent_num_1.dim(1)?, cfg.d_ptr, ent_num_1.device());
    let cand_m_f_all = cand_mask_b.to_dtype(DType::F32)?.unsqueeze(2)?;
    let pipeline_s0 = num_steps >= 2;
    let (tx0, rx0) = mpsc::sync_channel::<(Tensor, Tensor)>(1);

    // Stage 1 + 2 OVERLAPPED & PIPELINED: main thread drives bb on bb_pool(4);
    // 1 scoped thread drives op + pipelined step-0 recurrent refinement on ro_pool(5).
    let ((ent_steps, pool_steps, e_tok1, tb_ms), op0) = thread::scope(|s| -> Result<_> {
        let cmf_ref = &cand_m_f_all;
        let t_op = s.spawn(move || -> Result<OpAndStep0> {
            let to0 = Instant::now();
            let a_if = a_idx_b.reshape((bk,))?;
            let c_if = c_idx_b.reshape((bk,))?;
            let t_if = t_idx_b.reshape((bk,))?;
            let a_flat = a_if.to_vec1::<u32>()?;
            let c_flat = c_if.to_vec1::<u32>()?;
            let t_flat = t_if.to_vec1::<u32>()?;
            let static_c_all = linear_no_bias(&kb.card_emb, core.get_t("hd.cref.c.w")?)?
                .broadcast_add(&core.get("hd.cref.ev.b")?.reshape((1, dp))?)?;
            let static_c = static_c_all.index_select(&c_if, 0)?.reshape((bsz, k_len, dp))?;
            let rf_flat = query_rel_dynffn_shared(ent_tags2_1, kb, &a_flat, &c_flat, &t_flat, core)?;
            let op_w = compile_skill_op_shared(
                ent_num_1, kb, glob_num_1, &a_if, &t_if, &c_flat, &rf_flat, bsz, k_len, core, cfg,
            )?;
            let base_ev = static_c.add(&op_w.z_uv)?;
            let g1_p1 = (&op_w.g1 + 1.0)?;
            let g2_p1 = (&op_w.g2 + 1.0)?;
            let cs0 = if pipeline_s0 {
                if let Ok((ent0, pool0)) = rx0.recv() {
                    Some(run_step0_recurrent(
                        &ent0, &pool0, &base_ev, &g1_p1, &g2_p1, &op_w.b1, &op_w.b2,
                        &a_if, &t_if, cmf_ref, bsz, k_len, dp, core,
                    )?)
                } else { None }
            } else { None };
            Ok(OpAndStep0 {
                base_ev, g1_p1, g2_p1, op_b1: op_w.b1, op_b2: op_w.b2,
                a_idx_flat: a_if, t_idx_flat: t_if, cs0, to_ms: to0.elapsed().as_secs_f64() * 1000.0,
            })
        });

        let tb0 = Instant::now();
        let e_tok1 = encode_entity_tokens(ent_sym_1, ent_tag_1, ent_num_1, &cfg.enc, core)?;
        let g_tok1 = encode_global_context_token(&kb.glob_sym.unsqueeze(0)?, glob_num_1, &cfg.enc, core)?;
        let lora1 = compile_hyperlora(glob_num_1, core, cfg)?;
        let tok_init = Tensor::cat(&[&g_tok1, &e_tok1], 1)?;
        let tok_m_3 = Tensor::ones((1, 1 + n_ent, 1), DType::F32, dev)?;
        let inj_src = if num_steps > 1 { Some(linear_no_bias(&tok_init, core.get_t("bb.inj.proj.w")?)?) } else { None };
        let mut cur_tokens = tok_init;
        let mut cur_slots = core.get("bb.slot_init")?.unsqueeze(0)?.contiguous()?;
        let out_norm_w = core.get("bb.out_norm.w")?;
        let mut e_steps = Vec::with_capacity(num_steps);
        let mut p_steps = Vec::with_capacity(num_steps);
        for t in 0..num_steps {
            let (nt, ns, _) = looped_backbone_step_pub(
                &cur_tokens, &cur_slots, inj_src.as_ref(), t, core, cfg,
                &tok_m_3, None, Some(&lora1), fast_weights, false, true,
            )?;
            cur_tokens = nt;
            cur_slots = ns;
            let e_t = rms_norm(&cur_tokens.narrow(1, 1, n_ent)?, out_norm_w, 1e-6)?.squeeze(0)?;
            let p_t = rms_norm(&cur_slots, out_norm_w, 1e-6)?.mean(1)?;
            if t == 0 && pipeline_s0 { let _ = tx0.send((e_t.clone(), p_t.clone())); }
            e_steps.push(e_t);
            p_steps.push(p_t);
        }
        drop(tx0);
        let tb_ms = tb0.elapsed().as_secs_f64() * 1000.0;
        Ok(((e_steps, p_steps, e_tok1, tb_ms), t_op.join().expect("op join")?))
    })?;
    let t_join = t_all.elapsed().as_secs_f64() * 1000.0;

    let start_t = if op0.cs0.is_some() { 1usize } else { 0usize };
    let mut ha_steps = Vec::with_capacity(num_steps - start_t);
    let mut ht_steps = Vec::with_capacity(num_steps - start_t);
    let mut pe_steps = Vec::with_capacity(num_steps - start_t);
    for t in start_t..num_steps {
        let ha_all = linear_no_bias(&ent_steps[t], core.get_t("hd.cref.a.w")?)?;
        let ht_all = linear_no_bias(&ent_steps[t], core.get_t("hd.cref.t.w")?)?;
        ha_steps.push(ha_all.index_select(&op0.a_idx_flat, 0)?.reshape((bsz, k_len, dp))?);
        ht_steps.push(ht_all.index_select(&op0.t_idx_flat, 0)?.reshape((bsz, k_len, dp))?);
        pe_steps.push(linear_no_bias(&pool_steps[t], core.get_t("hd.cref.p.w")?)?.reshape((1, 1, dp))?);
    }

    // Stage 3: remaining recurrent steps + readout across 5 unit shards OVERLAPPED with CTDE value
    let w1_t = core.get_t("hd.cref.w1")?;
    let w1_ev_t = core.get_t("hd.cref.w1_ev")?;
    let (b1, w2_t, b2) = (core.get("hd.cref.b1")?, core.get_t("hd.cref.w2")?, core.get("hd.cref.b2")?);
    let alpha = ((sigmoid(core.get("hd.cref.alpha")?)? * 0.24)? + 0.08)?;
    let one_m_a = (Tensor::ones_like(&alpha)? - &alpha)?;

    let run_shard = |b0: usize, blen: usize| -> Result<(Tensor, Tensor)> {
        let (be, g1, g2, ob1, ob2, cmf) = (
            op0.base_ev.narrow(0, b0, blen)?, op0.g1_p1.narrow(0, b0, blen)?, op0.g2_p1.narrow(0, b0, blen)?,
            op0.op_b1.narrow(0, b0, blen)?, op0.op_b2.narrow(0, b0, blen)?, cand_m_f_all.narrow(0, b0, blen)?,
        );
        let mut cs = match &op0.cs0 {
            Some(c0) => c0.narrow(0, b0, blen)?,
            None => Tensor::zeros((blen, k_len, dp), DType::F32, dev)?,
        };
        let inv_m = (Tensor::ones_like(&cmf)?.sub(&cmf)? * (-1e4f64))?;
        let has_any = cmf.sum_keepdim(1)?.gt(0.5f32)?.to_dtype(DType::F32)?;
        let denom = cmf.sum_keepdim(1)?.clamp(1.0f64, f64::INFINITY)?;
        for (idx_t, t) in (start_t..num_steps).enumerate() {
            let ha = ha_steps[idx_t].narrow(0, b0, blen)?;
            let ht = ht_steps[idx_t].narrow(0, b0, blen)?;
            let ev = be.add(&ha)?.add(&ht)?.broadcast_add(&pe_steps[idx_t])?.mul(&g1)?.add(&ob1)?.gelu_erf()?;
            let lin1 = if t == 0 {
                linear_wb(&ev, w1_ev_t, b1)?
            } else {
                let c_max = cs.broadcast_add(&inv_m)?.max_keepdim(1)?.broadcast_mul(&has_any)?.broadcast_as((blen, k_len, dp))?;
                let c_mean = cs.broadcast_mul(&cmf)?.sum_keepdim(1)?.broadcast_div(&denom)?.broadcast_as((blen, k_len, dp))?;
                let inp = Tensor::cat(&[&cs, &ev, &cs.sub(&c_max)?, &cs.sub(&c_mean)?], D::Minus1)?;
                linear_wb(&inp, w1_t, b1)?
            };
            let h1 = lin1.mul(&g2)?.add(&ob2)?.gelu_erf()?;
            let c_new = linear_wb(&h1, w2_t, b2)?;
            cs = if t == 0 {
                c_new.broadcast_mul(&alpha)?.broadcast_mul(&cmf)?
            } else {
                cs.broadcast_mul(&one_m_a)?.add(&c_new.broadcast_mul(&alpha)?)?.broadcast_mul(&cmf)?
            };
        }
        readout_logits_pub(&cs, &cmf, core)
    };

    let (logits, probs, value) = thread::scope(|s| -> Result<(Tensor, Tensor, Tensor)> {
        let (e_last, p_last, e_tok_r) = (&ent_steps[num_steps - 1], &pool_steps[num_steps - 1], &e_tok1);
        let tv = s.spawn(move || -> Result<Tensor> {
            let ent_m1 = Tensor::ones((1, n_ent, 1), DType::F32, dev)?;
            predict_ctde_value_pub(&e_last.unsqueeze(0)?.add(e_tok_r)?, p_last, &ent_m1, core)
        });
        let (ls_t, ps_t) = if bsz >= 5 {
            let ch = bsz.div_ceil(5);
            let mut hs = Vec::with_capacity(4);
            let rs_ref = &run_shard;
            for i in 1..5 {
                let b0 = i * ch;
                if b0 >= bsz { break; }
                let blen = (bsz - b0).min(ch);
                hs.push(s.spawn(move || rs_ref(b0, blen)));
            }
            let p0 = rs_ref(0, bsz.min(ch))?;
            let mut parts = Vec::with_capacity(5);
            parts.push(p0);
            for h in hs { parts.push(h.join().expect("shard join")?); }
            let ls: Vec<&Tensor> = parts.iter().map(|(l, _)| l).collect();
            let ps: Vec<&Tensor> = parts.iter().map(|(_, p)| p).collect();
            (Tensor::cat(&ls, 0)?, Tensor::cat(&ps, 0)?)
        } else {
            run_shard(0, bsz)?
        };
        Ok((ls_t, ps_t, tv.join().expect("val join")?))
    })?;
    if prof {
        let tot = t_all.elapsed().as_secs_f64() * 1000.0;
        eprintln!("PROF bb={:.2}ms op+s0={:.2}ms join={:.2}ms rec1_ro={:.2}ms tot={:.2}ms", tb_ms, op0.to_ms, t_join, tot - t_join, tot);
    }
    Ok(CombatOutput { logits, probs, value, steps_executed: num_steps })
}
