//! Pure-Rust DynaReason Ultra-Small Looped Reasoning Engine (`nvllm-dynareason`).
//!
//! Built on offline-cached `candle 0.11` with zero Python runtime dependency:
//! - Dual-artifact binary loader (`core.safetensors` FP32/FP16/INT8-PerChannel + `kb_vN.dkw`/`.dkwp`);
//! - Frozen Tier-0 `LoopedReasoningCore` (variable depth `T` + PonderNet/ACT early exit);
//! - Tier-1 exact `min-AND` sparse DynFFN, `HyperLoRA ΔW_l`, and FiLM+Low-Rank `SkillOp`;
//! - Tier-2 per-episode Delta-Rule fast weights (`EpisodeFastWeights`);
//! - Lock-free-read RCU `DynamicKbSlot` supporting zero-downtime hot-swap and O(1) rollback.

pub mod config;
pub mod core_loader;
pub mod dkw_loader;
mod fast_op;
pub mod fast_turn;
pub mod fast_weights;
pub mod model;
pub mod ops;
pub mod tier1;

pub use config::{CoreManifest, DkwHeader, DkwpHeader, ModelCfg, ARCH_VERSION};
pub use core_loader::{load_and_verify_core, sha256_hex, LoadedCoreParams};
pub use dkw_loader::{
    apply_dkwp_patch_bytes, load_and_verify_dkw_bytes, load_and_verify_dkw_file, DynamicKbSlot,
    KbWeights,
};
pub use fast_weights::EpisodeFastWeights;
pub use model::{CombatBatch, CombatOutput, LoopedReasoningCore};
