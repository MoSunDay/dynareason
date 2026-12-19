//! Tier-2 Episode Delta-Rule Fast Weights (`S_t [H, d_v, d_k]`).
//!
//! Tracks within-battle Fog-of-War observations without mutating Tier-0 frozen parameters
//! or Tier-1 shared KB weights; resets cleanly to zero between battles.

use anyhow::Result;
use candle_core::{Device, Tensor, D};

use crate::config::BackboneCfg;
use crate::core_loader::LoadedCoreParams;
use crate::ops::{linear_no_bias, rms_norm};

#[derive(Debug, Clone)]
pub struct EpisodeFastWeights {
    pub episode_id: u64,
    pub s_mat: Tensor, // [H, d_v, d_k]
    pub num_heads: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub turn: u32,
    pub events_written: u32,
}

impl EpisodeFastWeights {
    pub fn new(episode_id: u64, num_heads: usize, d_k: usize, d_v: usize, device: &Device) -> Result<Self> {
        let s_mat = Tensor::zeros((num_heads, d_v, d_k), candle_core::DType::F32, device)?;
        Ok(Self {
            episode_id,
            s_mat,
            num_heads,
            d_k,
            d_v,
            turn: 0,
            events_written: 0,
        })
    }

    /// Pure-functional immutable Delta-Rule update:
    /// `S_t = decay * S_{t-1} + eta * (v - S_{t-1} k_hat) k_hat^T`.
    pub fn delta_rule_update(&self, k: &Tensor, v: &Tensor, eta: f64, decay: f64) -> Result<Self> {
        let k_norm = k.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.clamp(1e-12, f64::INFINITY)?;
        let k_hat = k.broadcast_div(&k_norm)?; // [H, d_k]
        let pred = self.s_mat.matmul(&k_hat.unsqueeze(2)?)?.squeeze(2)?; // [H, d_v]
        let err = (v.sub(&pred)? * eta)?; // [H, d_v]
        let delta = err.unsqueeze(2)?.matmul(&k_hat.unsqueeze(1)?)?; // [H, d_v, d_k]
        let s_next = if (decay - 1.0).abs() < 1e-12 {
            self.s_mat.add(&delta)?
        } else {
            (self.s_mat.clone() * decay)?.add(&delta)?
        };
        Ok(Self {
            episode_id: self.episode_id,
            s_mat: s_next,
            num_heads: self.num_heads,
            d_k: self.d_k,
            d_v: self.d_v,
            turn: self.turn + 1,
            events_written: self.events_written + 1,
        })
    }

    /// Read Tier-2 fast-weight memory into working-memory slots `[B, M, d_model]`.
    pub fn read_into_slots(
        &self,
        slots: &Tensor,
        core: &LoadedCoreParams,
        bb_cfg: &BackboneCfg,
    ) -> Result<Tensor> {
        let (bsz, n_slots, _) = slots.dims3()?;
        let h_fw = bb_cfg.fw_heads;
        let d_k = bb_cfg.fw_dk;
        let d_v = bb_cfg.fw_dv;

        let h = rms_norm(slots, core.get("bb.fw.norm.w")?, 1e-6)?;
        let q = linear_no_bias(&h, core.get_t("bb.fw.q.w")?)?.reshape((bsz, n_slots, h_fw, d_k))?;
        let q_norm = q.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.clamp(1e-6, f64::INFINITY)?;
        let q_hat = q.broadcast_div(&q_norm)?; // [B, M, H, d_k]
        // Transpose to [B, H, d_k, M] so S [1, H, d_v, d_k] @ q_t -> [B, H, d_v, M]
        let q_t = q_hat.permute((0, 2, 3, 1))?.contiguous()?;
        let s_b = self.s_mat.unsqueeze(0)?.broadcast_as((bsz, h_fw, d_v, d_k))?.contiguous()?;
        let v_hat = s_b.matmul(&q_t)?.permute((0, 3, 1, 2))?.contiguous()?.reshape((bsz, n_slots, h_fw * d_v))?;
        linear_no_bias(&v_hat, core.get_t("bb.fw.out.w")?)
    }

    pub fn reset(&self, next_episode_id: u64) -> Result<Self> {
        Self::new(next_episode_id, self.num_heads, self.d_k, self.d_v, self.s_mat.device())
    }
}
