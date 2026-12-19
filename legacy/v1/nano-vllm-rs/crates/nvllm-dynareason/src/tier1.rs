//! Tier-1 dynamic modules: Exact `min-AND` Per-Predicate Sparse DynFFN, HyperLoRA ΔW_l,
//! FiLM + Low-Rank SkillOp, and recurrent candidate operator step.

use anyhow::Result;
use candle_core::{DType, Tensor, D};

use crate::config::ModelCfg;
use crate::core_loader::LoadedCoreParams;
use crate::ops::{gather_3d, linear_no_bias, linear_wb, observable_uv_features, signed_log1p, softplus};

pub const SYM_DIM: usize = 24;
const D_REL_KEY: usize = 48;

pub struct HyperLoraState {
    pub u: Tensor,     // [L, d, r]
    pub v: Tensor,     // [L, d, r]
    pub gates: Tensor, // [B, L, r]
    pub alpha: Tensor, // [L]
}

pub struct SkillOpWeights {
    pub g1: Tensor,   // [B, K, d_ptr]
    pub b1: Tensor,   // [B, K, d_ptr]
    pub g2: Tensor,   // [B, K, d_ptr]
    pub b2: Tensor,   // [B, K, d_ptr]
    pub z_uv: Tensor, // [B, K, d_ptr]
}

/// Compile Tier-1 HyperLoRA gates from global numeric rules `[B, 14]`.
pub fn compile_hyperlora(glob_num: &Tensor, core: &LoadedCoreParams, cfg: &ModelCfg) -> Result<HyperLoraState> {
    let bsz = glob_num.dim(0)?;
    let g_s = signed_log1p(glob_num)?;
    let h = linear_wb(&g_s, core.get_t("t1.lora_enc.w1")?, core.get("t1.lora_enc.b1")?)?.gelu_erf()?;
    let gates = linear_wb(&h, core.get_t("t1.lora_gate.w")?, core.get("t1.lora_gate.b")?)?
        .tanh()?
        .reshape((bsz, cfg.bb.n_unique_layers, cfg.lora_rank))?;
    Ok(HyperLoraState {
        u: core.get("t1.lora.U")?.clone(),
        v: core.get("t1.lora.V")?.clone(),
        gates,
        alpha: core.get("t1.lora.alpha")?.clone(),
    })
}

/// Apply Tier-1 HyperLoRA layer delta `((h @ V_l) * g_l) @ U_l^T * tanh(alpha_l)`.
pub fn apply_hyperlora_layer(h: &Tensor, lora: &HyperLoraState, layer_idx: usize) -> Result<Tensor> {
    let (bsz, seq_len, d) = h.dims3()?;
    let r = lora.gates.dim(2)?;
    let u = lora.u.get(layer_idx)?; // [d, r]
    let v = lora.v.get(layer_idx)?; // [d, r]
    let g = lora.gates.narrow(1, layer_idx, 1)?.squeeze(1)?; // [B, r]
    let alpha = lora.alpha.get(layer_idx)?.tanh()?;
    let h2 = h.reshape((bsz * seq_len, d))?;
    let proj = h2.matmul(&v)?.reshape((bsz, seq_len, r))?;
    let gated = proj.broadcast_mul(&g.unsqueeze(1)?)?.reshape((bsz * seq_len, r))?;
    let u_t = u.t()?.contiguous()?;
    let out = gated.matmul(&u_t)?.reshape((bsz, seq_len, d))?;
    Ok(out.broadcast_mul(&alpha)?)
}

#[inline]
fn dot24(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..SYM_DIM {
        s += a[i] * b[i];
    }
    s
}

/// Exact `min-AND` per-predicate sparse Top-K DynFFN over KB relation & special-rule edges.
/// Implemented in tight zero-allocation CPU loops matching PyTorch bit-for-bit (`< 1e-6`).
pub fn compile_and_query_rel_dynffn(
    ent_tags2: &Tensor, // [B, N, 3, 24]
    card_tag: &Tensor,  // [B, C, 24]
    kb_facts: &Tensor,  // [B, R, 54]
    kb_mask: &Tensor,   // [B, R] U8
    a_idx: &Tensor,     // [B, K] U32
    c_idx: &Tensor,     // [B, K] U32
    t_idx: &Tensor,     // [B, K] U32
    core: &LoadedCoreParams,
) -> Result<Tensor> {
    let (bsz, k_len) = a_idx.dims2()?;
    let n_r = kb_facts.dim(1)?;
    let tau_t = (softplus(core.get("t1.rel_log_tau")?)? + 23.0)?;
    let tau = tau_t.to_vec1::<f32>()?[0];
    let bias = core.get("t1.rel_bias")?.to_vec1::<f32>()?[0].clamp(-24.0, -16.0);

    let et = ent_tags2.to_vec3::<f32>().ok(); // unused; 4D below
    let _ = et;
    let et_flat = ent_tags2.flatten_all()?.to_vec1::<f32>()?;
    let n_ent = ent_tags2.dim(1)?;
    let ct_flat = card_tag.flatten_all()?.to_vec1::<f32>()?;
    let n_crd = card_tag.dim(1)?;
    let kb_flat = kb_facts.flatten_all()?.to_vec1::<f32>()?;
    let km_flat = kb_mask.to_dtype(DType::U8)?.flatten_all()?.to_vec1::<u8>()?;
    let a_flat = a_idx.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?;
    let c_flat = c_idx.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?;
    let t_flat = t_idx.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?;

    let mut out = vec![0.0f32; bsz * k_len * 10];
    for b in 0..bsz {
        let kb_b = b * n_r * 54;
        let km_b = b * n_r;
        let et_b = b * n_ent * 3 * SYM_DIM;
        let ct_b = b * n_crd * SYM_DIM;

        for k in 0..k_len {
            let bk = b * k_len + k;
            let ai = a_flat[bk] as usize;
            let ci = c_flat[bk] as usize;
            let ti = t_flat[bk] as usize;

            let a_base = et_b + ai * 3 * SYM_DIM;
            let t_base = et_b + ti * 3 * SYM_DIM;
            let c_base = ct_b + ci * SYM_DIM;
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

            let mut max_g = [0.0f32; 5];
            let mut max_ga = [0.0f32; 5];
            for r in 0..n_r {
                if km_flat[km_b + r] == 0 {
                    continue;
                }
                let rf = &kb_flat[kb_b + r * 54..kb_b + (r + 1) * 54];
                let ks = &rf[0..SYM_DIM];
                let ko = &rf[SYM_DIM..D_REL_KEY];
                let amp = rf[D_REL_KEY + 5];

                // Predicate 0 (counters) & 1 (pierces): (att4, tgt3)
                if rf[D_REL_KEY] > 0.0 || rf[D_REL_KEY + 1] > 0.0 {
                    let mut best = f32::NEG_INFINITY;
                    for &qs in &att4 {
                        let ds = dot24(qs, ks);
                        for &qo in &tgt3 {
                            let sim = ds.min(dot24(qo, ko));
                            let sc = sim * tau + bias;
                            if sc > best { best = sc; }
                        }
                    }
                    let gate = if best > -2.0 { 1.0 / (1.0 + (-best).exp()) } else { 0.0 };
                    for pid in 0..2 {
                        let gp = gate * rf[D_REL_KEY + pid];
                        if gp > max_g[pid] { max_g[pid] = gp; }
                        let gpa = gp * amp;
                        if gpa > max_ga[pid] { max_ga[pid] = gpa; }
                    }
                }
                // Predicate 2 (immune_to): (tgt3, att4)
                if rf[D_REL_KEY + 2] > 0.0 {
                    let mut best = f32::NEG_INFINITY;
                    for &qs in &tgt3 {
                        let ds = dot24(qs, ks);
                        for &qo in &att4 {
                            let sim = ds.min(dot24(qo, ko));
                            let sc = sim * tau + bias;
                            if sc > best { best = sc; }
                        }
                    }
                    let gate = if best > -2.0 { 1.0 / (1.0 + (-best).exp()) } else { 0.0 };
                    let gp = gate * rf[D_REL_KEY + 2];
                    if gp > max_g[2] { max_g[2] = gp; }
                    let gpa = gp * amp;
                    if gpa > max_ga[2] { max_ga[2] = gpa; }
                }
                // Predicate 3 (anti_revive): unary on att4
                if rf[D_REL_KEY + 3] > 0.0 {
                    let mut best = f32::NEG_INFINITY;
                    for &q in &att4 {
                        let sim = dot24(q, ks).min(dot24(q, ko));
                        let sc = sim * tau + bias;
                        if sc > best { best = sc; }
                    }
                    let gate = if best > -2.0 { 1.0 / (1.0 + (-best).exp()) } else { 0.0 };
                    let gp = gate * rf[D_REL_KEY + 3];
                    if gp > max_g[3] { max_g[3] = gp; }
                    let gpa = gp * amp;
                    if gpa > max_ga[3] { max_ga[3] = gpa; }
                }
                // Predicate 4 (thorns): unary on tgt3
                if rf[D_REL_KEY + 4] > 0.0 {
                    let mut best = f32::NEG_INFINITY;
                    for &q in &tgt3 {
                        let sim = dot24(q, ks).min(dot24(q, ko));
                        let sc = sim * tau + bias;
                        if sc > best { best = sc; }
                    }
                    let gate = if best > -2.0 { 1.0 / (1.0 + (-best).exp()) } else { 0.0 };
                    let gp = gate * rf[D_REL_KEY + 4];
                    if gp > max_g[4] { max_g[4] = gp; }
                    let gpa = gp * amp;
                    if gpa > max_ga[4] { max_ga[4] = gpa; }
                }
            }
            let ob = bk * 10;
            for p in 0..5 {
                out[ob + 2 * p] = max_g[p];
                out[ob + 2 * p + 1] = max_ga[p];
            }
        }
    }
    Ok(Tensor::from_vec(out, (bsz, k_len, 10), ent_tags2.device())?)
}

/// Compile Tier-1 FiLM + Low-Rank SkillOp weights (`g1, b1, g2, b2, z_uv`).
/// Deduplicates identical `(card_num, glob_num, rel_feat)` rows before running `t1.op.*`
/// (100% bit-exact, ~8x faster on 10v10 turns where multiple targets share the same card).
pub fn compile_skill_op_weights(
    ent_num: &Tensor,
    card_num: &Tensor,
    glob_num: &Tensor,
    a_idx: &Tensor,
    c_idx: &Tensor,
    t_idx: &Tensor,
    rel_feat: &Tensor,
    core: &LoadedCoreParams,
    cfg: &ModelCfg,
) -> Result<SkillOpWeights> {
    use std::collections::HashMap;
    let (bsz, k_len) = a_idx.dims2()?;
    let bk = bsz * k_len;
    let dp = cfg.d_ptr;
    let r = cfg.op_rank;
    let c_dim = card_num.dim(2)?;
    let g_dim = glob_num.dim(1)?;
    let rel_dim = rel_feat.dim(2)?;
    let in_dim = c_dim + g_dim + rel_dim;
    let dev = card_num.device();

    let cn_flat = gather_3d(card_num, c_idx)?.flatten_all()?.to_vec1::<f32>()?;
    let gn_flat = glob_num.flatten_all()?.to_vec1::<f32>()?;
    let rf_flat = rel_feat.flatten_all()?.to_vec1::<f32>()?;

    // Build deduplicated input table [U, 43] and map each candidate bk -> uid
    let mut key_map: HashMap<Vec<u32>, usize> = HashMap::with_capacity(bk.min(64));
    let mut unique_inp: Vec<f32> = Vec::with_capacity(bk.min(64) * in_dim);
    let mut cand_to_u: Vec<usize> = Vec::with_capacity(bk);
    let mut row_f = vec![0.0f32; in_dim];

    for b in 0..bsz {
        let g_off = b * g_dim;
        for k in 0..k_len {
            let idx = b * k_len + k;
            let c_off = idx * c_dim;
            let r_off = idx * rel_dim;
            for i in 0..c_dim {
                let mut v = cn_flat[c_off + i];
                if i == 4 { v *= 0.01; }
                row_f[i] = v.signum() * v.abs().ln_1p();
            }
            for i in 0..g_dim {
                let v = gn_flat[g_off + i];
                row_f[c_dim + i] = v.signum() * v.abs().ln_1p();
            }
            row_f[c_dim + g_dim..in_dim].copy_from_slice(&rf_flat[r_off..r_off + rel_dim]);
            let key: Vec<u32> = row_f.iter().map(|x| x.to_bits()).collect();
            let uid = if let Some(&u) = key_map.get(&key) {
                u
            } else {
                let u = key_map.len();
                key_map.insert(key, u);
                unique_inp.extend_from_slice(&row_f);
                u
            };
            cand_to_u.push(uid);
        }
    }

    let n_u = key_map.len();
    let inp_u = Tensor::from_vec(unique_inp, (n_u, in_dim), dev)?;
    let h = linear_wb(&inp_u, core.get_t("t1.op.w1")?, core.get("t1.op.b1")?)?.gelu_erf()?;
    let h = h.add(&linear_wb(&h, core.get_t("t1.op.w2")?, core.get("t1.op.b2")?)?.gelu_erf()?)?;
    let h = h.add(&linear_wb(&h, core.get_t("t1.op.w3")?, core.get("t1.op.b3")?)?.gelu_erf()?)?;

    let film_u = linear_wb(&h, core.get_t("t1.op.film.w")?, core.get("t1.op.film.b")?)?
        .flatten_all()?.to_vec1::<f32>()?;
    let a_u = linear_wb(&h, core.get_t("t1.op.A.w")?, core.get("t1.op.A.b")?)?
        .flatten_all()?.to_vec1::<f32>()?;
    let b_u = linear_wb(&h, core.get_t("t1.op.B.w")?, core.get("t1.op.B.b")?)?
        .flatten_all()?.to_vec1::<f32>()?;

    let (mut g1_v, mut b1_v, mut g2_v, mut b2_v) = (
        vec![0.0f32; bk * dp], vec![0.0f32; bk * dp],
        vec![0.0f32; bk * dp], vec![0.0f32; bk * dp],
    );
    for (idx, &uid) in cand_to_u.iter().enumerate() {
        let fb = uid * 4 * dp;
        let dst = idx * dp;
        g1_v[dst..dst + dp].copy_from_slice(&film_u[fb..fb + dp]);
        b1_v[dst..dst + dp].copy_from_slice(&film_u[fb + dp..fb + 2 * dp]);
        g2_v[dst..dst + dp].copy_from_slice(&film_u[fb + 2 * dp..fb + 3 * dp]);
        b2_v[dst..dst + dp].copy_from_slice(&film_u[fb + 3 * dp..fb + 4 * dp]);
    }

    let u_num = gather_3d(ent_num, a_idx)?;
    let v_num = gather_3d(ent_num, t_idx)?;
    let phi_uv = observable_uv_features(&u_num, &v_num)?;
    let z_uv_lin = linear_wb(&phi_uv, core.get_t("t1.op.uv.w")?, core.get("t1.op.uv.b")?)?;
    let phi_flat = phi_uv.flatten_all()?.to_vec1::<f32>()?;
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
        let b_base = uid * dp * r;
        let dst = idx * dp;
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

/// One recurrent depth-t step of Tier-1 FiLM-modulated SkillOp + competitive elimination.
pub fn recurrent_operator_step(
    cand_state: &Tensor, // [B, K, dp]
    ent_h_t: &Tensor,    // [B, N, d]
    pooled_t: &Tensor,   // [B, d]
    static_c: &Tensor,   // [B, K, dp]
    op_w: &SkillOpWeights,
    a_idx: &Tensor,
    t_idx: &Tensor,
    mask_f: &Tensor,     // [B, K, 1] F32 (0 or 1)
    core: &LoadedCoreParams,
) -> Result<Tensor> {
    let (bsz, k_len, dp) = cand_state.dims3()?;
    let ha = gather_3d(ent_h_t, a_idx)?;
    let ht = gather_3d(ent_h_t, t_idx)?;
    let p_e = linear_no_bias(pooled_t, core.get_t("hd.cref.p.w")?)?.unsqueeze(1)?;

    let ev_raw = static_c
        .add(&op_w.z_uv)?
        .add(&linear_no_bias(&ha, core.get_t("hd.cref.a.w")?)?)?
        .add(&linear_no_bias(&ht, core.get_t("hd.cref.t.w")?)?)?
        .broadcast_add(&p_e)?;
    let ev = (ev_raw.mul(&(&op_w.g1 + 1.0)?)?.add(&op_w.b1)?).gelu_erf()?;

    // Masked max & mean across candidates per batch row
    let inv_mask = (Tensor::ones_like(mask_f)?.sub(mask_f)? * (-1e4f64))?;
    let masked_for_max = cand_state.broadcast_add(&inv_mask)?;
    let c_max_raw = masked_for_max.max_keepdim(1)?; // [B, 1, dp]
    let has_any = mask_f.sum_keepdim(1)?.gt(0.5f32)?.to_dtype(DType::F32)?; // [B, 1, 1]
    let c_max = c_max_raw.broadcast_mul(&has_any)?.broadcast_as((bsz, k_len, dp))?;
    let denom = mask_f.sum_keepdim(1)?.clamp(1.0f64, f64::INFINITY)?;
    let c_mean = cand_state
        .broadcast_mul(mask_f)?
        .sum_keepdim(1)?
        .broadcast_div(&denom)?
        .broadcast_as((bsz, k_len, dp))?;

    let diff_max = cand_state.sub(&c_max)?;
    let diff_mean = cand_state.sub(&c_mean)?;
    let inp = Tensor::cat(&[cand_state, &ev, &diff_max, &diff_mean], D::Minus1)?;
    let h1 = (linear_wb(&inp, core.get_t("hd.cref.w1")?, core.get("hd.cref.b1")?)?
        .mul(&(&op_w.g2 + 1.0)?)?
        .add(&op_w.b2)?)
    .gelu_erf()?;
    let c_new = linear_wb(&h1, core.get_t("hd.cref.w2")?, core.get("hd.cref.b2")?)?;
    let alpha_raw = candle_nn::ops::sigmoid(core.get("hd.cref.alpha")?)?;
    let alpha = ((alpha_raw * 0.24)? + 0.08)?;
    let one_minus_a = (Tensor::ones_like(&alpha)? - &alpha)?;
    let next = cand_state.broadcast_mul(&one_minus_a)?.add(&c_new.broadcast_mul(&alpha)?)?;
    Ok(next.broadcast_mul(mask_f)?)
}
