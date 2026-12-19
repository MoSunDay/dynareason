//! Configuration & manifest data structures for DynaReason dual-artifact binary contract.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

pub const CORE_FORMAT_VERSION: &str = "dynareason-core-v1";
pub const DKW_FORMAT_VERSION: &str = "dkw-v1";
pub const DKWP_FORMAT_VERSION: &str = "dkwp-v1";
pub const ARCH_VERSION: &str = "dynareason-v2-metarl-small-v1";
pub const DKW_MAGIC: &[u8; 8] = b"DRDKW001";
pub const DKWP_MAGIC: &[u8; 8] = b"DRDKWP01";

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BackboneCfg {
    pub preset: String,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_unique_layers: usize,
    pub d_ff: usize,
    pub n_slots: usize,
    pub d_kb: usize,
    pub fw_heads: usize,
    pub fw_dk: usize,
    pub fw_dv: usize,
    pub default_steps: usize,
    pub max_steps: usize,
    pub kb_top_k: usize,
    pub halt_prior: f32,
    pub halt_threshold: f32,
    pub min_steps: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EncoderCfg {
    pub d_model: usize,
    pub sym_dim: usize,
    pub entity_num_fields: usize,
    pub card_num_fields: usize,
    pub global_num_fields: usize,
    pub num_freqs: usize,
    pub per_scalar_dim: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HeadCfg {
    pub d_model: usize,
    pub d_ptr: usize,
    pub d_op: usize,
    pub num_dmg_bins: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelCfg {
    pub preset: String,
    pub bb: BackboneCfg,
    pub enc: EncoderCfg,
    pub hd: HeadCfg,
    pub d_model: usize,
    pub d_ptr: usize,
    pub lora_rank: usize,
    pub op_rank: usize,
    pub d_op: usize,
    pub d_rel_out: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TensorQuantEntry {
    pub scheme: String,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ReferenceCheck {
    pub seed: u64,
    pub num_steps: usize,
    pub fp32_logits: Vec<f32>,
    pub quant_logits: Vec<f32>,
    pub fp32_value: f32,
    pub quant_value: f32,
    pub max_abs_logit_err: f32,
    pub kl_divergence: f32,
    pub kl_tolerance: f32,
    pub logit_err_tolerance: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CoreManifest {
    pub format_version: String,
    pub arch_version: String,
    pub quant_mode: String,
    pub include_hypernet: bool,
    pub core_sha256: String,
    pub artifact_file: String,
    pub artifact_sha256: String,
    pub file_size_bytes: usize,
    pub total_params: usize,
    pub tensor_count: usize,
    pub cfg: ModelCfg,
    pub tensors: HashMap<String, TensorQuantEntry>,
    pub reference_check: Option<ReferenceCheck>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CardMetaCompact {
    pub dmg_stat: String,
    pub target_count: usize,
    pub is_revive: bool,
    pub is_cleanse: bool,
    pub kind: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DkwHeader {
    pub format_version: String,
    pub kind: String,
    pub arch_version: String,
    pub kb_version: String,
    pub kb_sha256: String,
    pub compatible_core_sha256: String,
    pub proj_dtype: String,
    pub active_records: usize,
    pub num_cards: usize,
    pub payload_sha256: String,
    pub payload_bytes: usize,
    pub card_ids: Vec<String>,
    pub card_meta: HashMap<String, CardMetaCompact>,
    pub edges_meta: Vec<(String, String, String, f32)>,
    pub scales: serde_json::Value,
    #[serde(default)]
    pub pet_skill_tags: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub rel_tags: Vec<String>,
    #[serde(default)]
    pub patch_history: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DkwpHeader {
    pub format_version: String,
    pub kind: String,
    pub arch_version: String,
    pub patch_id: String,
    pub base_kb_version: String,
    pub target_kb_version: String,
    pub base_kb_sha256: String,
    pub target_kb_sha256: String,
    pub compatible_core_sha256: String,
    pub payload_sha256: String,
    pub payload_bytes: usize,
    #[serde(default)]
    pub touched_card_indices: Vec<usize>,
    #[serde(default)]
    pub appended_card_ids: Vec<String>,
    #[serde(default)]
    pub card_meta_updates: HashMap<String, CardMetaCompact>,
    #[serde(default)]
    pub rules_changed: bool,
    #[serde(default)]
    pub glob_changed: bool,
    #[serde(default)]
    pub hyperlora_changed: bool,
    pub edges_meta: Option<Vec<(String, String, String, f32)>>,
    pub scales: Option<serde_json::Value>,
    pub active_records: usize,
}
