//! Frozen core artifact loader (`core.safetensors` + `core_manifest.json`) with SHA-256
//! integrity verification and FP32 / FP16 / INT8-PerChannel dequantization into `candle`.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use half::f16;
use safetensors::{Dtype as StDtype, SafeTensors, tensor::TensorView};
use sha2::{Digest, Sha256};

use crate::config::{CoreManifest, ARCH_VERSION, CORE_FORMAT_VERSION};

/// Lowercase hex SHA-256 digest of a byte slice.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// Decode a `safetensors` view (`F32` or `F16`) into contiguous `Vec<f32>`.
pub fn decode_view_f32(view: &TensorView<'_>) -> Result<Vec<f32>> {
    let data = view.data();
    match view.dtype() {
        StDtype::F32 => {
            if data.len() % 4 != 0 {
                bail!("F32 tensor byte length {} not divisible by 4", data.len());
            }
            Ok(data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        StDtype::F16 => {
            if data.len() % 2 != 0 {
                bail!("F16 tensor byte length {} not divisible by 2", data.len());
            }
            Ok(data
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect())
        }
        other => bail!("Unsupported float safetensors dtype: {other:?}"),
    }
}

/// Decode `U8` tensor view into `Vec<u8>`.
pub fn decode_view_u8(view: &TensorView<'_>) -> Result<Vec<u8>> {
    match view.dtype() {
        StDtype::U8 => Ok(view.data().to_vec()),
        other => bail!("Expected U8 tensor dtype, got {other:?}"),
    }
}

/// Decode `I32` tensor view into `Vec<i32>`.
pub fn decode_view_i32(view: &TensorView<'_>) -> Result<Vec<i32>> {
    let data = view.data();
    match view.dtype() {
        StDtype::I32 => {
            if data.len() % 4 != 0 {
                bail!("I32 tensor byte length {} not divisible by 4", data.len());
            }
            Ok(data
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        other => bail!("Expected I32 tensor dtype, got {other:?}"),
    }
}

/// Decode per-channel symmetric INT8 (`I8` qweight + `F32` scale[out_ch]) into `Vec<f32>`.
pub fn decode_int8_per_channel(qw: &TensorView<'_>, sc: &TensorView<'_>) -> Result<Vec<f32>> {
    if qw.dtype() != StDtype::I8 {
        bail!("Expected I8 qweight dtype, got {:?}", qw.dtype());
    }
    let scales = decode_view_f32(sc)?;
    let shape = qw.shape();
    if shape.is_empty() || scales.len() != shape[0] {
        bail!(
            "INT8 scale len {} mismatches qweight out_channels {:?}",
            scales.len(),
            shape
        );
    }
    let out_ch = shape[0];
    let stride: usize = shape[1..].iter().product::<usize>().max(1);
    let raw = qw.data();
    if raw.len() != out_ch * stride {
        bail!("INT8 raw len {} != {} * {}", raw.len(), out_ch, stride);
    }
    let mut out = Vec::with_capacity(raw.len());
    for (c, &s) in scales.iter().enumerate() {
        let base = c * stride;
        for &b in &raw[base..base + stride] {
            out.push((b as i8) as f32 * s);
        }
    }
    Ok(out)
}

/// Loaded frozen core weights + pre-transposed 2D linear weights for fast CPU matmul.
pub struct LoadedCoreParams {
    pub manifest: CoreManifest,
    pub params: HashMap<String, Tensor>,
    pub params_t: HashMap<String, Tensor>,
    pub device: Device,
}

impl LoadedCoreParams {
    pub fn get(&self, key: &str) -> Result<&Tensor> {
        self.params
            .get(key)
            .with_context(|| format!("Missing core parameter '{key}'"))
    }

    pub fn get_t(&self, key: &str) -> Result<&Tensor> {
        self.params_t
            .get(key)
            .with_context(|| format!("Missing transposed core parameter '{key}'"))
    }
}

/// Load and strictly verify `core.safetensors` + `core_manifest.json` from `core_dir`.
pub fn load_and_verify_core(
    core_dir: &Path,
    device: &Device,
    expected_core_sha256: Option<&str>,
) -> Result<LoadedCoreParams> {
    let mf_path = core_dir.join("core_manifest.json");
    let mf_text = fs::read_to_string(&mf_path)
        .with_context(|| format!("Read core manifest {}", mf_path.display()))?;
    let manifest: CoreManifest = serde_json::from_str(&mf_text)
        .with_context(|| format!("Parse core manifest {}", mf_path.display()))?;

    if manifest.format_version != CORE_FORMAT_VERSION {
        bail!("Unsupported core format_version: {}", manifest.format_version);
    }
    if manifest.arch_version != ARCH_VERSION {
        bail!("Incompatible core arch_version: {}", manifest.arch_version);
    }
    if let Some(exp) = expected_core_sha256 {
        if manifest.core_sha256 != exp {
            bail!(
                "core_sha256 mismatch: expected {}, got {}",
                exp,
                manifest.core_sha256
            );
        }
    }

    let st_path = core_dir.join(&manifest.artifact_file);
    let raw_bytes = fs::read(&st_path)
        .with_context(|| format!("Read core safetensors {}", st_path.display()))?;
    let actual_sha = sha256_hex(&raw_bytes);
    if actual_sha != manifest.artifact_sha256 {
        bail!(
            "Corrupted core.safetensors: artifact_sha256 mismatch ({} != {})",
            actual_sha,
            manifest.artifact_sha256
        );
    }

    let st = SafeTensors::deserialize(&raw_bytes).context("Deserialize core.safetensors")?;
    let mut params = HashMap::with_capacity(manifest.tensors.len());
    let mut params_t = HashMap::with_capacity(manifest.tensors.len());

    for (name, meta) in &manifest.tensors {
        let vals = match meta.scheme.as_str() {
            "fp32" | "fp16" => {
                let v = st.tensor(name).with_context(|| format!("Tensor {name}"))?;
                decode_view_f32(&v)?
            }
            "int8_per_channel" => {
                let qw = st
                    .tensor(&format!("{name}.qweight"))
                    .with_context(|| format!("Missing {name}.qweight"))?;
                let sc = st
                    .tensor(&format!("{name}.scale"))
                    .with_context(|| format!("Missing {name}.scale"))?;
                decode_int8_per_channel(&qw, &sc)?
            }
            other => bail!("Unsupported tensor scheme '{other}' for '{name}'"),
        };
        let tensor = Tensor::from_vec(vals, meta.shape.as_slice(), device)?;
        if meta.shape.len() == 2 {
            params_t.insert(name.clone(), tensor.t()?);
        }
        params.insert(name.clone(), tensor);
    }

    if let Some(w1_t) = params_t.get("hd.cref.w1") {
        let dp = manifest.cfg.d_ptr;
        params_t.insert("hd.cref.w1_ev".to_string(), w1_t.narrow(0, dp, dp)?.contiguous()?);
    }
    // Pre-slice 4-way Tensor-Parallel SwiGLU & 3-way Q/K/V weights once at load time (L2-resident!)
    for l in 0..manifest.cfg.bb.n_unique_layers {
        let pre = format!("bb.layer{l}.");
        if let (Some(gu_w), Some(dn_w)) = (
            params.get(&format!("{pre}ffn_gate_up.w")),
            params.get(&format!("{pre}ffn_down.w")),
        ) {
            let d_ff = dn_w.dim(1)?;
            if d_ff % 4 == 0 {
                let ch = d_ff / 4;
                for p in 0..4 {
                    let off = p * ch;
                    params_t.insert(format!("{pre}ffn_g{p}"), gu_w.narrow(0, off, ch)?.contiguous()?.t()?);
                    params_t.insert(format!("{pre}ffn_u{p}"), gu_w.narrow(0, d_ff + off, ch)?.contiguous()?.t()?);
                    params_t.insert(format!("{pre}ffn_d{p}"), dn_w.narrow(1, off, ch)?.contiguous()?.t()?);
                }
            }
        }
        if let Some(qkv_w) = params.get(&format!("{pre}qkv.w")) {
            let d = manifest.cfg.d_model;
            params_t.insert(format!("{pre}q.w"), qkv_w.narrow(0, 0, d)?.contiguous()?.t()?);
            params_t.insert(format!("{pre}k.w"), qkv_w.narrow(0, d, d)?.contiguous()?.t()?);
            params_t.insert(format!("{pre}v.w"), qkv_w.narrow(0, 2 * d, d)?.contiguous()?.t()?);
        }
    }

    Ok(LoadedCoreParams {
        manifest,
        params,
        params_t,
        device: device.clone(),
    })
}
