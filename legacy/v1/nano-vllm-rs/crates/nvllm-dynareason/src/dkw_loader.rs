//! Versioned `.dkw` (`DRDKW001`) & sparse `.dkwp` (`DRDKWP01`) dynamic weight loader
//! with SHA-256 verification, immutable RCU `Arc<KbWeights>` snapshots, atomic hot-swap,
//! and O(1) rollback.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use safetensors::SafeTensors;

use crate::config::{
    DkwHeader, DkwpHeader, ARCH_VERSION, DKWP_FORMAT_VERSION, DKWP_MAGIC, DKW_FORMAT_VERSION,
    DKW_MAGIC,
};
use crate::core_loader::{decode_view_f32, decode_view_i32, decode_view_u8, sha256_hex};

/// Immutable snapshot of compiled Tier-1 dynamic KB weights ready for lock-free inference.
pub struct KbWeights {
    pub header: DkwHeader,
    pub card_id_to_idx: HashMap<String, usize>,
    pub kb_facts: Tensor,        // [R, 54] F32
    pub kb_mask: Vec<bool>,      // [R]
    pub kb_mask_t: Tensor,       // [R] U8
    pub rel_routing: Vec<[i32; 2]>,
    pub hyperlora_dw: Tensor,    // [L, d, d] F32
    pub hyperlora_u: Tensor,     // [L, d, r] F32
    pub hyperlora_v: Tensor,     // [L, d, r] F32
    pub hyperlora_gate: Tensor,  // [L, r] F32
    pub card_sym: Tensor,        // [C, 24] F32
    pub card_tag: Tensor,        // [C, 24] F32
    pub card_num: Tensor,        // [C, 19] F32
    pub card_emb: Tensor,        // [C, d] F32
    pub m_op_base: Tensor,       // [C, d] F32
    pub glob_base: Tensor,       // [14] F32
    pub glob_sym: Tensor,        // [24] F32
    pub raw_card_sym: Vec<f32>,
    pub raw_card_tag: Vec<f32>,
    pub raw_card_num: Vec<f32>,
    pub raw_card_emb: Vec<f32>,
    pub raw_m_op_base: Vec<f32>,
    pub rollback_parent: Option<Arc<KbWeights>>,
    pub device: Device,
}

fn unpack_frame<'a>(raw: &'a [u8], expected_magic: &[u8; 8]) -> Result<(&'a [u8], &'a [u8])> {
    if raw.len() < 12 {
        bail!("Truncated DKW/DKWP binary (< 12 bytes)");
    }
    if &raw[0..8] != expected_magic {
        bail!("Invalid magic bytes: expected {:?}, got {:?}", expected_magic, &raw[0..8]);
    }
    let hdr_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    if 12 + hdr_len > raw.len() {
        bail!("Truncated header: declared {} bytes, total {}", hdr_len, raw.len());
    }
    Ok((&raw[12..12 + hdr_len], &raw[12 + hdr_len..]))
}

fn load_tensor_f32(st: &SafeTensors<'_>, name: &str, dev: &Device) -> Result<(Tensor, Vec<f32>)> {
    let view = st.tensor(name).with_context(|| format!("Missing tensor '{name}'"))?;
    let shape = view.shape().to_vec();
    let vals = decode_view_f32(&view)?;
    let t = Tensor::from_vec(vals.clone(), shape.as_slice(), dev)?;
    Ok((t, vals))
}

/// Parse and strictly verify a full `.dkw` binary buffer into an immutable `Arc<KbWeights>`.
pub fn load_and_verify_dkw_bytes(
    raw: &[u8],
    device: &Device,
    expected_core_sha256: Option<&str>,
) -> Result<Arc<KbWeights>> {
    let (hdr_bytes, payload) = unpack_frame(raw, DKW_MAGIC)?;
    let header: DkwHeader = serde_json::from_slice(hdr_bytes).context("Parse DKW JSON header")?;
    if header.format_version != DKW_FORMAT_VERSION {
        bail!("Unsupported DKW format_version: {}", header.format_version);
    }
    if header.arch_version != ARCH_VERSION {
        bail!("Incompatible DKW arch_version: {}", header.arch_version);
    }
    if let Some(exp) = expected_core_sha256 {
        if header.compatible_core_sha256 != exp {
            bail!(
                "DKW compatible_core_sha256 mismatch: expected {}, got {}",
                exp,
                header.compatible_core_sha256
            );
        }
    }
    if payload.len() != header.payload_bytes {
        bail!(
            "DKW payload_bytes mismatch: got {}, expected {}",
            payload.len(),
            header.payload_bytes
        );
    }
    let actual_sha = sha256_hex(payload);
    if actual_sha != header.payload_sha256 {
        bail!(
            "Corrupted DKW payload: sha256 mismatch ({} != {})",
            actual_sha,
            header.payload_sha256
        );
    }

    let st = SafeTensors::deserialize(payload).context("Deserialize DKW safetensors")?;
    let (kb_facts, _) = load_tensor_f32(&st, "dyn.kb_facts", device)?;
    let mask_v = st.tensor("dyn.kb_mask").context("Missing dyn.kb_mask")?;
    let mask_u8 = decode_view_u8(&mask_v)?;
    let kb_mask: Vec<bool> = mask_u8.iter().map(|&b| b != 0).collect();
    let kb_mask_t = Tensor::from_vec(mask_u8, mask_v.shape(), device)?;
    let route_v = st.tensor("dyn.rel_routing_idx").context("Missing dyn.rel_routing_idx")?;
    let route_i32 = decode_view_i32(&route_v)?;
    let rel_routing: Vec<[i32; 2]> = route_i32.chunks_exact(2).map(|c| [c[0], c[1]]).collect();

    let (hyperlora_dw, _) = load_tensor_f32(&st, "dyn.hyperlora_dw", device)?;
    let (hyperlora_u, _) = load_tensor_f32(&st, "dyn.hyperlora_u", device)?;
    let (hyperlora_v, _) = load_tensor_f32(&st, "dyn.hyperlora_v", device)?;
    let (hyperlora_gate, _) = load_tensor_f32(&st, "dyn.hyperlora_gate", device)?;
    let (card_sym, raw_card_sym) = load_tensor_f32(&st, "dyn.card_sym", device)?;
    let (card_tag, raw_card_tag) = load_tensor_f32(&st, "dyn.card_tag", device)?;
    let (card_num, raw_card_num) = load_tensor_f32(&st, "dyn.card_num", device)?;
    let (card_emb, raw_card_emb) = load_tensor_f32(&st, "dyn.card_emb", device)?;
    let (m_op_base, raw_m_op_base) = load_tensor_f32(&st, "dyn.m_op_base", device)?;
    let (glob_base, _) = load_tensor_f32(&st, "dyn.glob_base", device)?;
    let (glob_sym, _) = load_tensor_f32(&st, "dyn.glob_sym", device)?;

    let card_id_to_idx: HashMap<String, usize> = header
        .card_ids
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i))
        .collect();

    Ok(Arc::new(KbWeights {
        header,
        card_id_to_idx,
        kb_facts,
        kb_mask,
        kb_mask_t,
        rel_routing,
        hyperlora_dw,
        hyperlora_u,
        hyperlora_v,
        hyperlora_gate,
        card_sym,
        card_tag,
        card_num,
        card_emb,
        m_op_base,
        glob_base,
        glob_sym,
        raw_card_sym,
        raw_card_tag,
        raw_card_num,
        raw_card_emb,
        raw_m_op_base,
        rollback_parent: None,
        device: device.clone(),
    }))
}

pub fn load_and_verify_dkw_file(
    path: &Path,
    device: &Device,
    expected_core_sha256: Option<&str>,
) -> Result<Arc<KbWeights>> {
    let raw = fs::read(path).with_context(|| format!("Read DKW {}", path.display()))?;
    load_and_verify_dkw_bytes(&raw, device, expected_core_sha256)
}

fn scatter_rows(
    base: &[f32],
    old_rows: usize,
    new_rows: usize,
    cols: usize,
    indices: &[usize],
    slices: &[f32],
) -> Vec<f32> {
    let mut out = vec![0.0f32; new_rows * cols];
    let copy_len = (old_rows * cols).min(out.len());
    out[..copy_len].copy_from_slice(&base[..copy_len]);
    for (k, &row_idx) in indices.iter().enumerate() {
        let dst = row_idx * cols;
        let src = k * cols;
        out[dst..dst + cols].copy_from_slice(&slices[src..src + cols]);
    }
    out
}

/// Immutably apply a verified `.dkwp` sparse delta patch onto `base`, retaining `base` as O(1) rollback parent.
pub fn apply_dkwp_patch_bytes(
    base: &Arc<KbWeights>,
    raw: &[u8],
    expected_core_sha256: Option<&str>,
) -> Result<Arc<KbWeights>> {
    let (hdr_bytes, payload) = unpack_frame(raw, DKWP_MAGIC)?;
    let ph: DkwpHeader = serde_json::from_slice(hdr_bytes).context("Parse DKWP JSON header")?;
    if ph.format_version != DKWP_FORMAT_VERSION {
        bail!("Unsupported DKWP format_version: {}", ph.format_version);
    }
    if ph.arch_version != base.header.arch_version {
        bail!("DKWP arch_version mismatch: {} != {}", ph.arch_version, base.header.arch_version);
    }
    let core_ref = expected_core_sha256.unwrap_or(&base.header.compatible_core_sha256);
    if ph.compatible_core_sha256 != core_ref {
        bail!("DKWP compatible_core_sha256 mismatch: {} != {}", ph.compatible_core_sha256, core_ref);
    }
    if ph.base_kb_sha256 != base.header.kb_sha256 {
        bail!("DKWP base_kb_sha256 mismatch: patch expects {}, active is {}", ph.base_kb_sha256, base.header.kb_sha256);
    }
    if payload.len() != ph.payload_bytes || sha256_hex(payload) != ph.payload_sha256 {
        bail!("Corrupted DKWP payload (length or SHA-256 mismatch)");
    }

    let st = SafeTensors::deserialize(payload).context("Deserialize DKWP safetensors")?;
    let dev = &base.device;
    let old_c = base.header.num_cards;
    let mut new_cids = base.header.card_ids.clone();
    new_cids.extend(ph.appended_card_ids.iter().cloned());
    let new_c = new_cids.len();

    let (mut raw_cs, mut raw_ct, mut raw_cn, mut raw_ce, mut raw_mo) = (
        base.raw_card_sym.clone(),
        base.raw_card_tag.clone(),
        base.raw_card_num.clone(),
        base.raw_card_emb.clone(),
        base.raw_m_op_base.clone(),
    );
    let d_sym = base.card_sym.dim(1)?;
    let d_num = base.card_num.dim(1)?;
    let d_emb = base.card_emb.dim(1)?;

    if let Ok(idx_v) = st.tensor("delta.card_indices") {
        let idxs: Vec<usize> = decode_view_i32(&idx_v)?.into_iter().map(|x| x as usize).collect();
        if let Ok(v) = st.tensor("delta.card_sym") {
            raw_cs = scatter_rows(&raw_cs, old_c, new_c, d_sym, &idxs, &decode_view_f32(&v)?);
        }
        if let Ok(v) = st.tensor("delta.card_tag") {
            raw_ct = scatter_rows(&raw_ct, old_c, new_c, d_sym, &idxs, &decode_view_f32(&v)?);
        }
        if let Ok(v) = st.tensor("delta.card_num") {
            raw_cn = scatter_rows(&raw_cn, old_c, new_c, d_num, &idxs, &decode_view_f32(&v)?);
        }
        if let Ok(v) = st.tensor("delta.card_emb") {
            raw_ce = scatter_rows(&raw_ce, old_c, new_c, d_emb, &idxs, &decode_view_f32(&v)?);
        }
        if let Ok(v) = st.tensor("delta.m_op_base") {
            raw_mo = scatter_rows(&raw_mo, old_c, new_c, d_emb, &idxs, &decode_view_f32(&v)?);
        }
    }

    let card_sym = Tensor::from_vec(raw_cs.clone(), (new_c, d_sym), dev)?;
    let card_tag = Tensor::from_vec(raw_ct.clone(), (new_c, d_sym), dev)?;
    let card_num = Tensor::from_vec(raw_cn.clone(), (new_c, d_num), dev)?;
    let card_emb = Tensor::from_vec(raw_ce.clone(), (new_c, d_emb), dev)?;
    let m_op_base = Tensor::from_vec(raw_mo.clone(), (new_c, d_emb), dev)?;

    let (kb_facts, kb_mask, kb_mask_t, rel_routing) = if ph.rules_changed {
        let (f, _) = load_tensor_f32(&st, "delta.kb_facts", dev)?;
        let mv = st.tensor("delta.kb_mask")?;
        let mu = decode_view_u8(&mv)?;
        let mb: Vec<bool> = mu.iter().map(|&b| b != 0).collect();
        let mt = Tensor::from_vec(mu, mv.shape(), dev)?;
        let rv = st.tensor("delta.rel_routing_idx")?;
        let rr: Vec<[i32; 2]> = decode_view_i32(&rv)?.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
        (f, mb, mt, rr)
    } else {
        (base.kb_facts.clone(), base.kb_mask.clone(), base.kb_mask_t.clone(), base.rel_routing.clone())
    };
    let (glob_base, glob_sym) = if ph.glob_changed {
        (load_tensor_f32(&st, "delta.glob_base", dev)?.0, load_tensor_f32(&st, "delta.glob_sym", dev)?.0)
    } else {
        (base.glob_base.clone(), base.glob_sym.clone())
    };
    let (hyperlora_dw, hyperlora_u, hyperlora_v, hyperlora_gate) = if ph.hyperlora_changed {
        (
            load_tensor_f32(&st, "delta.hyperlora_dw", dev)?.0,
            load_tensor_f32(&st, "delta.hyperlora_u", dev)?.0,
            load_tensor_f32(&st, "delta.hyperlora_v", dev)?.0,
            load_tensor_f32(&st, "delta.hyperlora_gate", dev)?.0,
        )
    } else {
        (base.hyperlora_dw.clone(), base.hyperlora_u.clone(), base.hyperlora_v.clone(), base.hyperlora_gate.clone())
    };

    let mut new_hdr = base.header.clone();
    new_hdr.kb_version = ph.target_kb_version;
    new_hdr.kb_sha256 = ph.target_kb_sha256;
    new_hdr.num_cards = new_c;
    new_hdr.card_ids = new_cids;
    for (k, v) in ph.card_meta_updates {
        new_hdr.card_meta.insert(k, v);
    }
    if let Some(em) = ph.edges_meta {
        new_hdr.edges_meta = em;
    }
    if let Some(sc) = ph.scales {
        new_hdr.scales = sc;
    }
    new_hdr.active_records = ph.active_records;
    new_hdr.patch_history.push(ph.patch_id);
    let card_id_to_idx: HashMap<String, usize> = new_hdr.card_ids.iter().enumerate().map(|(i, s)| (s.clone(), i)).collect();

    Ok(Arc::new(KbWeights {
        header: new_hdr, card_id_to_idx, kb_facts, kb_mask, kb_mask_t, rel_routing,
        hyperlora_dw, hyperlora_u, hyperlora_v, hyperlora_gate,
        card_sym, card_tag, card_num, card_emb, m_op_base, glob_base, glob_sym,
        raw_card_sym: raw_cs, raw_card_tag: raw_ct, raw_card_num: raw_cn,
        raw_card_emb: raw_ce, raw_m_op_base: raw_mo,
        rollback_parent: Some(Arc::clone(base)),
        device: dev.clone(),
    }))
}

/// RCU-style atomic dynamic KB handle: readers grab an immutable `Arc<KbWeights>` snapshot
/// with zero contention during inference; writers swap atomically and support O(1) rollback.
pub struct DynamicKbSlot {
    active: RwLock<Arc<KbWeights>>,
    core_sha256: String,
    swap_count: AtomicU64,
}

impl DynamicKbSlot {
    pub fn new(initial: Arc<KbWeights>, core_sha256: impl Into<String>) -> Self {
        Self {
            active: RwLock::new(initial),
            core_sha256: core_sha256.into(),
            swap_count: AtomicU64::new(0),
        }
    }

    /// Snapshot current active `Arc<KbWeights>` (in-flight inference is completely isolated from swaps).
    pub fn load(&self) -> Arc<KbWeights> {
        Arc::clone(&self.active.read().expect("DynamicKbSlot poisoned"))
    }

    pub fn swap_count(&self) -> u64 {
        self.swap_count.load(Ordering::Relaxed)
    }

    /// Verify and atomically swap in a full `.dkw` package.
    pub fn swap_dkw_bytes(&self, raw: &[u8], device: &Device) -> Result<Arc<KbWeights>> {
        let next = load_and_verify_dkw_bytes(raw, device, Some(&self.core_sha256))?;
        let mut guard = self.active.write().expect("DynamicKbSlot poisoned");
        let prev = Arc::clone(&guard);
        let mut next_mut = Arc::try_unwrap(next).ok().unwrap();
        next_mut.rollback_parent = Some(prev);
        let next_arc = Arc::new(next_mut);
        *guard = Arc::clone(&next_arc);
        self.swap_count.fetch_add(1, Ordering::Relaxed);
        Ok(next_arc)
    }

    /// Verify and atomically apply a sparse `.dkwp` patch onto the active KB.
    pub fn apply_dkwp_bytes(&self, raw: &[u8]) -> Result<Arc<KbWeights>> {
        let mut guard = self.active.write().expect("DynamicKbSlot poisoned");
        let next = apply_dkwp_patch_bytes(&guard, raw, Some(&self.core_sha256))?;
        *guard = Arc::clone(&next);
        self.swap_count.fetch_add(1, Ordering::Relaxed);
        Ok(next)
    }

    /// O(1) atomic rollback to the immediate previous snapshot.
    pub fn rollback(&self) -> Result<Arc<KbWeights>> {
        let mut guard = self.active.write().expect("DynamicKbSlot poisoned");
        let Some(prev) = guard.rollback_parent.clone() else {
            bail!("No rollback parent snapshot available");
        };
        *guard = Arc::clone(&prev);
        self.swap_count.fetch_add(1, Ordering::Relaxed);
        Ok(prev)
    }
}
