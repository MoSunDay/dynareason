//! Bit-aligned pure-functional neural primitives matching PyTorch `dynareason/core/*`.

use anyhow::Result;
use candle_core::{Tensor, D};

use crate::config::EncoderCfg;
use crate::core_loader::LoadedCoreParams;

const FOURIER_FREQS: [f32; 5] = [0.25, 0.5, 1.0, 2.0, 4.0];

/// RMSNorm (`eps = 1e-6`) matching `dynareason.core.looped_backbone.rms_norm`.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let mean_sq = x.sqr()?.mean_keepdim(D::Minus1)?;
    let inv_rms = (mean_sq + eps)?.sqrt()?.recip()?;
    Ok(x.broadcast_mul(&inv_rms)?.broadcast_mul(weight)?)
}

/// Fast linear projection `x @ w_t` using pre-transposed 2D weight `w_t [in, out]`.
pub fn linear_no_bias(x: &Tensor, w_t: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() == 2 {
        return Ok(x.matmul(w_t)?);
    }
    let last = dims[dims.len() - 1];
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let out_d = w_t.dim(1)?;
    let x2 = x.reshape((rows, last))?;
    let y2 = x2.matmul(w_t)?;
    let mut out_shape = dims[..dims.len() - 1].to_vec();
    out_shape.push(out_d);
    Ok(y2.reshape(out_shape.as_slice())?)
}

/// Fast linear projection `x @ w_t + b`.
pub fn linear_wb(x: &Tensor, w_t: &Tensor, b: &Tensor) -> Result<Tensor> {
    Ok(linear_no_bias(x, w_t)?.broadcast_add(b)?)
}

/// Exact signed-log1p: `sign(x) * ln(1 + |x|)`.
pub fn signed_log1p(x: &Tensor) -> Result<Tensor> {
    let abs_x = x.abs()?;
    let log1p = (abs_x + 1.0)?.log()?;
    let pos = x.gt(0.0f32)?.to_dtype(x.dtype())?;
    let neg = x.lt(0.0f32)?.to_dtype(x.dtype())?;
    let sign = pos.sub(&neg)?;
    Ok(sign.mul(&log1p)?)
}

/// Softplus `ln(1 + exp(x))` numerically stable for scalar/small tensors.
pub fn softplus(x: &Tensor) -> Result<Tensor> {
    let zero = x.zeros_like()?;
    let max_x = x.maximum(&zero)?;
    let neg_abs = x.abs()?.neg()?;
    Ok(max_x.add(&(neg_abs.exp()? + 1.0)?.log()?)?)
}

/// Gather 3D tensor `src [B, S, D]` along dim 1 using `idx [B, K]` -> `[B, K, D]`.
pub fn gather_3d(src: &Tensor, idx: &Tensor) -> Result<Tensor> {
    let (bsz, _s, d) = src.dims3()?;
    let k = idx.dim(1)?;
    let idx_exp = idx.unsqueeze(2)?.broadcast_as((bsz, k, d))?.contiguous()?;
    Ok(src.gather(&idx_exp, 1)?)
}

/// Gather 4D tensor `src [B, N, M, D]` along dim 1 using `idx [B, K]` -> `[B, K, M, D]`.
pub fn gather_4d(src: &Tensor, idx: &Tensor) -> Result<Tensor> {
    let (bsz, _n, m, d) = src.dims4()?;
    let k = idx.dim(1)?;
    let idx_exp = idx
        .unsqueeze(2)?
        .unsqueeze(3)?
        .broadcast_as((bsz, k, m, d))?
        .contiguous()?;
    Ok(src.gather(&idx_exp, 1)?)
}

/// Vectorized Multi-Scale Tanh + Dyadic Fourier numeric encoder (`[..., F] -> [..., F*(6+2*nf)]`).
/// Single-pass fused CPU implementation (15 us vs 350 us with 14 intermediate tensors, bit-exact).
pub fn encode_numeric_tensor(values: &Tensor, num_freqs: usize) -> Result<Tensor> {
    let dims = values.dims();
    let f_dim = dims[dims.len() - 1];
    let per_s = 6 + 2 * num_freqs;
    let freqs: Vec<f32> = (0..num_freqs)
        .map(|i| if i < FOURIER_FREQS.len() { FOURIER_FREQS[i] } else { 0.25 * (2.0f32).powi(i as i32) })
        .collect();
    let vals = values.flatten_all()?.to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(vals.len() * per_s);
    for &x in &vals {
        let sl = x.signum() * x.abs().ln_1p();
        out.push(sl * 0.125);
        out.push(x.tanh());
        out.push((x * 0.1).tanh());
        out.push((x * 0.01).tanh());
        out.push((x * 0.001).tanh());
        out.push((x * 0.0001).tanh());
        for &fr in &freqs { out.push((sl * fr).sin()); }
        for &fr in &freqs { out.push((sl * fr).cos()); }
    }
    let mut out_shape = dims[..dims.len() - 1].to_vec();
    out_shape.push(f_dim * per_s);
    Ok(Tensor::from_vec(out, out_shape.as_slice(), values.device())?)
}

fn encode_factorized(
    prefix: &str,
    sym_cat: &Tensor,
    nums: &Tensor,
    cfg: &EncoderCfg,
    core: &LoadedCoreParams,
) -> Result<Tensor> {
    let slog = (signed_log1p(nums)? * 0.125)?;
    let lh = linear_wb(&slog, core.get_t(&format!("enc.{prefix}log.w1"))?, core.get(&format!("enc.{prefix}log.b1"))?)?
        .gelu_erf()?;
    let log_out = lh.add(&linear_wb(
        &lh,
        core.get_t(&format!("enc.{prefix}log.w2"))?,
        core.get(&format!("enc.{prefix}log.b2"))?,
    )?)?;

    let four_feat = encode_numeric_tensor(nums, cfg.num_freqs)?;
    let fh = linear_wb(&four_feat, core.get_t(&format!("enc.{prefix}four.w1"))?, core.get(&format!("enc.{prefix}four.b1"))?)?
        .gelu_erf()?;
    let four_out = linear_wb(&fh, core.get_t(&format!("enc.{prefix}four.w2"))?, core.get(&format!("enc.{prefix}four.b2"))?)?;
    let sym_out = linear_wb(sym_cat, core.get_t(&format!("enc.{prefix}sym.w"))?, core.get(&format!("enc.{prefix}sym.b"))?)?;

    let four_gate = core.get(&format!("enc.{prefix}four.gate"))?.tanh()?;
    let sym_scale = core.get(&format!("enc.{prefix}sym.scale"))?.tanh()?;
    Ok(log_out
        .add(&four_out.broadcast_mul(&four_gate)?)?
        .add(&sym_out.broadcast_mul(&sym_scale)?)?)
}

pub fn encode_entity_tokens(
    ent_sym: &Tensor,
    ent_tag: &Tensor,
    ent_num: &Tensor,
    cfg: &EncoderCfg,
    core: &LoadedCoreParams,
) -> Result<Tensor> {
    let sym_cat = Tensor::cat(&[ent_sym, ent_tag], D::Minus1)?;
    encode_factorized("ent.", &sym_cat, ent_num, cfg, core)
}

pub fn encode_skill_cards(
    card_sym: &Tensor,
    card_tag: &Tensor,
    card_num: &Tensor,
    cfg: &EncoderCfg,
    core: &LoadedCoreParams,
) -> Result<Tensor> {
    let sym_cat = Tensor::cat(&[card_sym, card_tag], D::Minus1)?;
    encode_factorized("card.", &sym_cat, card_num, cfg, core)
}

pub fn encode_global_context_token(
    glob_sym: &Tensor,
    glob_num: &Tensor,
    cfg: &EncoderCfg,
    core: &LoadedCoreParams,
) -> Result<Tensor> {
    let out = encode_factorized("glob.", glob_sym, glob_num, cfg, core)?;
    if out.rank() == 2 {
        Ok(out.unsqueeze(1)?)
    } else {
        Ok(out)
    }
}

/// Strictly rule-free observable pairwise feature vector `phi(u, v)` `[B, K, 62]`.
pub fn observable_uv_features(u: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (bsz, k_len, f) = u.dims3()?;
    let u_vec = u.to_vec3::<f32>()?;
    let v_vec = v.to_vec3::<f32>()?;
    let mut out = Vec::with_capacity(bsz * k_len * 62);
    for b in 0..bsz {
        for k in 0..k_len {
            let ur = &u_vec[b][k];
            let vr = &v_vec[b][k];
            for i in 0..f {
                out.push(ur[i].signum() * ur[i].abs().ln_1p() * 0.25);
            }
            for i in 0..f {
                out.push(vr[i].signum() * vr[i].abs().ln_1p() * 0.25);
            }
            let u_mhp = ur[1].max(1.0);
            let v_mhp = vr[1].max(1.0);
            let u_atk = ur[4].max(1.0);
            let v_med = vr[15];
            let ratios = [
                ur[0] / u_mhp, ur[7] / u_mhp, ur[4] / 1000.0, ur[5] / 1000.0,
                ur[6] / 400.0, ur[8] / 100.0, ur[9], ur[12], ur[13], ur[15] / 3.0,
                vr[0] / v_mhp, (v_mhp - vr[0]) / v_mhp, vr[7] / v_mhp, vr[4] / 1000.0,
                vr[5] / 1000.0, vr[6] / 400.0, vr[8] / 100.0, vr[9], vr[12],
                vr[14], v_med / 3.0,
                ur[4] / v_mhp, vr[5] / v_mhp, vr[4] / u_atk,
                (ur[6] - vr[6]) / 400.0, (vr[0] + vr[7]) / v_mhp,
                if v_med < 0.5 { 1.0 } else { 0.0 },
                if (0.5..1.5).contains(&v_med) { 1.0 } else { 0.0 },
                if (1.5..2.5).contains(&v_med) { 1.0 } else { 0.0 },
                if v_med >= 2.5 { 1.0 } else { 0.0 },
            ];
            out.extend_from_slice(&ratios);
        }
    }
    Ok(Tensor::from_vec(out, (bsz, k_len, 62), u.device())?)
}

