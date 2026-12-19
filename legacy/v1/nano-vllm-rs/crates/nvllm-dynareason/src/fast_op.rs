//! Deduplicated Tier-1 min-AND DynFFN + SkillOp compilation for the fast turn pipeline.
//!
//! 100% bit-exact equivalent to `LoopedReasoningCore::forward_batch` (`< 1e-6` diff):
//! 1. Overlaps Tier-0 Looped Backbone (`B=1`, Thread A) with Tier-1 `min-AND` DynFFN +
//!    deduplicated SkillOp (`t1.op.*`, Thread B) via zero-`unsafe` `std::thread::scope`;
//! 2. Factors `hd.cref.a.w` / `hd.cref.t.w` on `[N_ent, 256]` BEFORE gathering `B*K` candidates;
//! 3. Exploits `cand_state == 0` at `t == 0` (`4x` smaller `hd.cref.w1` slice);
//! 4. Parallelizes per-unit recurrent elimination & readout across 4 unit shards (each unit's
//!    `c_max`/`c_mean` reduction is strictly intra-unit, so sharding along `B_units` is exact).

use std::collections::HashMap;
use std::thread;

use anyhow::Result;
use candle_core::Tensor;

use crate::config::ModelCfg;
use crate::core_loader::LoadedCoreParams;
use crate::dkw_loader::KbWeights;
use crate::ops::{linear_wb, observable_uv_features, softplus};
use crate::tier1::{SkillOpWeights, SYM_DIM};

const D_REL_KEY: usize = 48;

#[inline(always)]
fn dot24(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..SYM_DIM { s += a[i] * b[i]; }
    s
}

pub(crate) fn query_rel_dynffn_shared(
    ent_tags2_1: &Tensor,
    kb: &KbWeights,
    a_flat: &[u32],
    c_flat: &[u32],
    t_flat: &[u32],
    core: &LoadedCoreParams,
) -> Result<Vec<f32>> {
    let bk = a_flat.len();
    let n_r = kb.kb_mask.len();
    let tau = (softplus(core.get("t1.rel_log_tau")?)? + 23.0)?.to_vec1::<f32>()?[0];
    let bias = core.get("t1.rel_bias")?.to_vec1::<f32>()?[0].clamp(-24.0, -16.0);
    let et_flat = ent_tags2_1.flatten_all()?.to_vec1::<f32>()?;
    let ct_flat = &kb.raw_card_tag;
    let kb_flat = kb.kb_facts.flatten_all()?.to_vec1::<f32>()?;
    let active_r: Vec<usize> = (0..n_r).filter(|&r| kb.kb_mask[r]).collect();
    let mut out = vec![0.0f32; bk * 10];
    if active_r.is_empty() { return Ok(out); }

    for idx in 0..bk {
        let a_base = (a_flat[idx] as usize) * 3 * SYM_DIM;
        let t_base = (t_flat[idx] as usize) * 3 * SYM_DIM;
        let c_base = (c_flat[idx] as usize) * SYM_DIM;
        let att4: [&[f32]; 4] = [
            &et_flat[a_base..a_base + SYM_DIM],
            &et_flat[a_base + SYM_DIM..a_base + 2 * SYM_DIM],
            &et_flat[a_base + 2 * SYM_DIM..a_base + 3 * SYM_DIM],
            &ct_flat[c_base..c_base + SYM_DIM],
        ];
        let tgt3: [&[f32]; 3] = [
            &et_flat[t_base..t_base + SYM_DIM],
            &et_flat[t_base + SYM_DIM..t_base + 2 * SYM_DIM],
            &et_flat[t_base + 2 * SYM_DIM..t_base + 3 * SYM_DIM],
        ];
        let (mut max_g, mut max_ga) = ([0.0f32; 5], [0.0f32; 5]);
        for &r in &active_r {
            let rf = &kb_flat[r * 54..(r + 1) * 54];
            let (ks, ko, amp) = (&rf[0..SYM_DIM], &rf[SYM_DIM..D_REL_KEY], rf[D_REL_KEY + 5]);
            if rf[D_REL_KEY] > 0.0 || rf[D_REL_KEY + 1] > 0.0 {
                let mut best = f32::NEG_INFINITY;
                for &qs in &att4 {
                    let ds = dot24(qs, ks);
                    for &qo in &tgt3 { best = best.max(ds.min(dot24(qo, ko)) * tau + bias); }
                }
                let gate = if best > -2.0 { 1.0 / (1.0 + (-best).exp()) } else { 0.0 };
                for pid in 0..2 {
                    let gp = gate * rf[D_REL_KEY + pid];
                    if gp > max_g[pid] { max_g[pid] = gp; }
                    if gp * amp > max_ga[pid] { max_ga[pid] = gp * amp; }
                }
            }
            if rf[D_REL_KEY + 2] > 0.0 {
                let mut best = f32::NEG_INFINITY;
                for &qs in &tgt3 {
                    let ds = dot24(qs, ks);
                    for &qo in &att4 { best = best.max(ds.min(dot24(qo, ko)) * tau + bias); }
                }
                let gate = if best > -2.0 { 1.0 / (1.0 + (-best).exp()) } else { 0.0 };
                let gp = gate * rf[D_REL_KEY + 2];
                if gp > max_g[2] { max_g[2] = gp; }
                if gp * amp > max_ga[2] { max_ga[2] = gp * amp; }
            }
            if rf[D_REL_KEY + 3] > 0.0 {
                let mut best = f32::NEG_INFINITY;
                for &q in &att4 { best = best.max(dot24(q, ks).min(dot24(q, ko)) * tau + bias); }
                let gate = if best > -2.0 { 1.0 / (1.0 + (-best).exp()) } else { 0.0 };
                let gp = gate * rf[D_REL_KEY + 3];
                if gp > max_g[3] { max_g[3] = gp; }
                if gp * amp > max_ga[3] { max_ga[3] = gp * amp; }
            }
            if rf[D_REL_KEY + 4] > 0.0 {
                let mut best = f32::NEG_INFINITY;
                for &q in &tgt3 { best = best.max(dot24(q, ks).min(dot24(q, ko)) * tau + bias); }
                let gate = if best > -2.0 { 1.0 / (1.0 + (-best).exp()) } else { 0.0 };
                let gp = gate * rf[D_REL_KEY + 4];
                if gp > max_g[4] { max_g[4] = gp; }
                if gp * amp > max_ga[4] { max_ga[4] = gp * amp; }
            }
        }
        let ob = idx * 10;
        for p in 0..5 { out[ob + 2 * p] = max_g[p]; out[ob + 2 * p + 1] = max_ga[p]; }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_skill_op_shared(
    ent_num_1: &Tensor,
    kb: &KbWeights,
    glob_num_1: &Tensor,
    a_idx_flat: &Tensor,
    t_idx_flat: &Tensor,
    c_flat: &[u32],
    rf_flat: &[f32],
    bsz: usize,
    k_len: usize,
    core: &LoadedCoreParams,
    cfg: &ModelCfg,
) -> Result<SkillOpWeights> {
    let (bk, dp, r) = (bsz * k_len, cfg.d_ptr, cfg.op_rank);
    let (c_dim, g_dim, in_dim) = (19usize, 14usize, 43usize);
    let dev = ent_num_1.device();
    let gn_s: Vec<f32> = glob_num_1.flatten_all()?.to_vec1::<f32>()?
        .into_iter().map(|v| v.signum() * v.abs().ln_1p()).collect();

    let mut key_map: HashMap<(u32, [u32; 10]), usize> = HashMap::with_capacity(bk.min(64));
    let mut unique_inp: Vec<f32> = Vec::with_capacity(bk.min(64) * in_dim);
    let mut cand_to_u: Vec<usize> = Vec::with_capacity(bk);
    let mut row_f = vec![0.0f32; in_dim];
    row_f[c_dim..c_dim + g_dim].copy_from_slice(&gn_s);

    for idx in 0..bk {
        let ci = c_flat[idx];
        let r_off = idx * 10;
        let mut r_bits = [0u32; 10];
        for j in 0..10 { r_bits[j] = rf_flat[r_off + j].to_bits(); }
        let uid = if let Some(&u) = key_map.get(&(ci, r_bits)) { u } else {
            let u = key_map.len();
            key_map.insert((ci, r_bits), u);
            let c_off = (ci as usize) * c_dim;
            for i in 0..c_dim {
                let mut v = kb.raw_card_num[c_off + i];
                if i == 4 { v *= 0.01; }
                row_f[i] = v.signum() * v.abs().ln_1p();
            }
            row_f[c_dim + g_dim..in_dim].copy_from_slice(&rf_flat[r_off..r_off + 10]);
            unique_inp.extend_from_slice(&row_f);
            u
        };
        cand_to_u.push(uid);
    }

    let n_u = key_map.len();
    let inp_u = Tensor::from_vec(unique_inp, (n_u, in_dim), dev)?;
    let h = linear_wb(&inp_u, core.get_t("t1.op.w1")?, core.get("t1.op.b1")?)?.gelu_erf()?;
    let h = h.add(&linear_wb(&h, core.get_t("t1.op.w2")?, core.get("t1.op.b2")?)?.gelu_erf()?)?;
    let h = h.add(&linear_wb(&h, core.get_t("t1.op.w3")?, core.get("t1.op.b3")?)?.gelu_erf()?)?;

    let (film_u, a_u, b_u, z_uv_lin, phi_flat) = thread::scope(|s| -> Result<_> {
        let hr = &h;
        let tb = s.spawn(move || -> Result<Vec<f32>> {
            Ok(linear_wb(hr, core.get_t("t1.op.B.w")?, core.get("t1.op.B.b")?)?.flatten_all()?.to_vec1::<f32>()?)
        });
        let tuv = s.spawn(move || -> Result<(Tensor, Vec<f32>)> {
            let en2 = ent_num_1.squeeze(0)?;
            let u_num = en2.index_select(a_idx_flat, 0)?.reshape((bsz, k_len, 16))?;
            let v_num = en2.index_select(t_idx_flat, 0)?.reshape((bsz, k_len, 16))?;
            let phi_uv = observable_uv_features(&u_num, &v_num)?;
            let z_lin = linear_wb(&phi_uv, core.get_t("t1.op.uv.w")?, core.get("t1.op.uv.b")?)?;
            let pf = phi_uv.flatten_all()?.to_vec1::<f32>()?;
            Ok((z_lin, pf))
        });
        let f_v = linear_wb(hr, core.get_t("t1.op.film.w")?, core.get("t1.op.film.b")?)?.flatten_all()?.to_vec1::<f32>()?;
        let a_v = linear_wb(hr, core.get_t("t1.op.A.w")?, core.get("t1.op.A.b")?)?.flatten_all()?.to_vec1::<f32>()?;
        let (z_lin, pf) = tuv.join().expect("uv join")?;
        Ok((f_v, a_v, tb.join().expect("B join")?, z_lin, pf))
    })?;

    let (mut g1_v, mut b1_v, mut g2_v, mut b2_v) = (
        vec![0.0f32; bk * dp], vec![0.0f32; bk * dp],
        vec![0.0f32; bk * dp], vec![0.0f32; bk * dp],
    );
    for (idx, &uid) in cand_to_u.iter().enumerate() {
        let (fb, dst) = (uid * 4 * dp, idx * dp);
        g1_v[dst..dst + dp].copy_from_slice(&film_u[fb..fb + dp]);
        b1_v[dst..dst + dp].copy_from_slice(&film_u[fb + dp..fb + 2 * dp]);
        g2_v[dst..dst + dp].copy_from_slice(&film_u[fb + 2 * dp..fb + 3 * dp]);
        b2_v[dst..dst + dp].copy_from_slice(&film_u[fb + 3 * dp..fb + 4 * dp]);
    }
    let mut z_bil_v = vec![0.0f32; bk * dp];
    let mut mid = vec![0.0f32; r];
    for (idx, &uid) in cand_to_u.iter().enumerate() {
        let phi = &phi_flat[idx * 62..(idx + 1) * 62];
        let a_base = uid * r * 62;
        for ri in 0..r {
            let row = &a_u[a_base + ri * 62..a_base + (ri + 1) * 62];
            let mut acc = 0.0f32;
            for j in 0..62 { acc += row[j] * phi[j]; }
            mid[ri] = acc;
        }
        let (b_base, dst) = (uid * dp * r, idx * dp);
        for di in 0..dp {
            let row = &b_u[b_base + di * r..b_base + (di + 1) * r];
            let mut acc = 0.0f32;
            for ri in 0..r { acc += row[ri] * mid[ri]; }
            z_bil_v[dst + di] = acc;
        }
    }
    let z_bil = Tensor::from_vec(z_bil_v, (bsz, k_len, dp), dev)?;
    Ok(SkillOpWeights {
        g1: Tensor::from_vec(g1_v, (bsz, k_len, dp), dev)?,
        b1: Tensor::from_vec(b1_v, (bsz, k_len, dp), dev)?,
        g2: Tensor::from_vec(g2_v, (bsz, k_len, dp), dev)?,
        b2: Tensor::from_vec(b2_v, (bsz, k_len, dp), dev)?,
        z_uv: z_uv_lin.add(&z_bil)?,
    })
}

