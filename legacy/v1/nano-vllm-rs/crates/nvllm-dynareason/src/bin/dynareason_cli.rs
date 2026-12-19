//! Cross-language parity verifier & 10v10 CPU latency / concurrent hot-swap bench CLI.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use anyhow::{bail, Result};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};

use nvllm_dynareason::{
    load_and_verify_core, load_and_verify_dkw_file, CombatBatch, EpisodeFastWeights,
    LoopedReasoningCore,
};

#[derive(Deserialize)]
struct ParityInput {
    ent_sym: Vec<f32>,   ent_sym_shape: Vec<usize>,
    ent_tag: Vec<f32>,   ent_tag_shape: Vec<usize>,
    ent_tags2: Vec<f32>, ent_tags2_shape: Vec<usize>,
    ent_num: Vec<f32>,   ent_num_shape: Vec<usize>,
    ent_mask: Vec<u8>,   ent_mask_shape: Vec<usize>,
    card_sym: Vec<f32>,  card_sym_shape: Vec<usize>,
    card_tag: Vec<f32>,  card_tag_shape: Vec<usize>,
    card_num: Vec<f32>,  card_num_shape: Vec<usize>,
    kb_facts: Vec<f32>,  kb_facts_shape: Vec<usize>,
    kb_mask: Vec<u8>,    kb_mask_shape: Vec<usize>,
    glob_sym: Vec<f32>,  glob_sym_shape: Vec<usize>,
    glob_num: Vec<f32>,  glob_num_shape: Vec<usize>,
    a_idx: Vec<u32>,     a_idx_shape: Vec<usize>,
    c_idx: Vec<u32>,     c_idx_shape: Vec<usize>,
    t_idx: Vec<u32>,     t_idx_shape: Vec<usize>,
    cand_mask: Vec<u8>,  cand_mask_shape: Vec<usize>,
    num_steps: usize,
    #[serde(default)]
    use_fast_weights: bool,
}

#[derive(Serialize)]
struct ParityOutput {
    quant_mode: String,
    core_sha256: String,
    logits: Vec<f32>,
    probs: Vec<f32>,
    value: Vec<f32>,
    steps_executed: usize,
    elapsed_ms: f64,
}

#[derive(Serialize)]
struct BenchOutput {
    quant_mode: String,
    num_steps: usize,
    n_units: usize,
    k_per_unit: usize,
    iters: usize,
    min_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    mean_ms: f64,
    hotswap_count: usize,
    concurrent_inferences: usize,
    errors: usize,
    illegal_actions: usize,
    rss_kb_before: usize,
    rss_kb_after: usize,
}

fn read_rss_kb() -> usize {
    let Ok(s) = fs::read_to_string("/proc/self/status") else { return 0; };
    for ln in s.lines() {
        if let Some(rest) = ln.strip_prefix("VmRSS:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(v) = tok.parse::<usize>() {
                    return v;
                }
            }
        }
    }
    0
}

fn run_parity(core_dir: PathBuf, input_json: PathBuf, out_json: PathBuf) -> Result<()> {
    let dev = Device::Cpu;
    let core = load_and_verify_core(&core_dir, &dev, None)?;
    let quant_mode = core.manifest.quant_mode.clone();
    let core_sha256 = core.manifest.core_sha256.clone();
    let model = LoopedReasoningCore::new(core, None);
    let inp: ParityInput = serde_json::from_str(&fs::read_to_string(&input_json)?)?;
    let batch = CombatBatch {
        ent_sym: Tensor::from_vec(inp.ent_sym, inp.ent_sym_shape.as_slice(), &dev)?,
        ent_tag: Tensor::from_vec(inp.ent_tag, inp.ent_tag_shape.as_slice(), &dev)?,
        ent_tags2: Tensor::from_vec(inp.ent_tags2, inp.ent_tags2_shape.as_slice(), &dev)?,
        ent_num: Tensor::from_vec(inp.ent_num, inp.ent_num_shape.as_slice(), &dev)?,
        ent_mask: Tensor::from_vec(inp.ent_mask, inp.ent_mask_shape.as_slice(), &dev)?,
        card_sym: Tensor::from_vec(inp.card_sym, inp.card_sym_shape.as_slice(), &dev)?,
        card_tag: Tensor::from_vec(inp.card_tag, inp.card_tag_shape.as_slice(), &dev)?,
        card_num: Tensor::from_vec(inp.card_num, inp.card_num_shape.as_slice(), &dev)?,
        kb_facts: Tensor::from_vec(inp.kb_facts, inp.kb_facts_shape.as_slice(), &dev)?,
        kb_mask: Tensor::from_vec(inp.kb_mask, inp.kb_mask_shape.as_slice(), &dev)?,
        glob_sym: Tensor::from_vec(inp.glob_sym, inp.glob_sym_shape.as_slice(), &dev)?,
        glob_num: Tensor::from_vec(inp.glob_num, inp.glob_num_shape.as_slice(), &dev)?,
        a_idx: Tensor::from_vec(inp.a_idx, inp.a_idx_shape.as_slice(), &dev)?,
        c_idx: Tensor::from_vec(inp.c_idx, inp.c_idx_shape.as_slice(), &dev)?,
        t_idx: Tensor::from_vec(inp.t_idx, inp.t_idx_shape.as_slice(), &dev)?,
        cand_mask: Tensor::from_vec(inp.cand_mask, inp.cand_mask_shape.as_slice(), &dev)?,
    };
    let fw = if inp.use_fast_weights {
        let bb = &model.cfg().bb;
        Some(EpisodeFastWeights::new(1, bb.fw_heads, bb.fw_dk, bb.fw_dv, &dev)?)
    } else {
        None
    };
    let t0 = Instant::now();
    let out = model.forward_batch(&batch, inp.num_steps, false, fw.as_ref())?;
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let res = ParityOutput {
        quant_mode,
        core_sha256,
        logits: out.logits.flatten_all()?.to_vec1::<f32>()?,
        probs: out.probs.flatten_all()?.to_vec1::<f32>()?,
        value: out.value.flatten_all()?.to_vec1::<f32>()?,
        steps_executed: out.steps_executed,
        elapsed_ms,
    };
    fs::write(&out_json, serde_json::to_string_pretty(&res)?)?;
    Ok(())
}

fn run_bench(
    core_dir: PathBuf,
    dkw_path: PathBuf,
    dkwp_path: PathBuf,
    num_steps: usize,
    iters: usize,
    swaps: usize,
) -> Result<()> {
    let dev = Device::Cpu;
    let core = load_and_verify_core(&core_dir, &dev, None)?;
    let quant_mode = core.manifest.quant_mode.clone();
    let core_sha = core.manifest.core_sha256.clone();
    let kb_init = load_and_verify_dkw_file(&dkw_path, &dev, Some(&core_sha))?;
    let dkwp_bytes = fs::read(&dkwp_path)?;
    let model = Arc::new(LoopedReasoningCore::new(core, Some(kb_init)));

    // Realistic 10v10 turn tensor shapes: 20 entities, 10 allied units, 16 legal candidates/unit
    let (n_ent, n_units, k_u) = (20usize, 10usize, 16usize);
    let ent_sym = Tensor::zeros((1, n_ent, 24), candle_core::DType::F32, &dev)?;
    let ent_tag = Tensor::zeros((1, n_ent, 24), candle_core::DType::F32, &dev)?;
    let ent_tags2 = Tensor::zeros((1, n_ent, 3, 24), candle_core::DType::F32, &dev)?;
    let mut en_v = vec![0.5f32; n_ent * 16];
    for i in 0..n_ent { en_v[i * 16 + 1] = 4500.0; en_v[i * 16 + 4] = 1600.0; en_v[i * 16 + 9] = 1.0; }
    let ent_num = Tensor::from_vec(en_v, (1, n_ent, 16), &dev)?;
    let glob_num = model.kb_slot.as_ref().unwrap().load().glob_base.unsqueeze(0)?;
    let mut a_v = Vec::with_capacity(n_units * k_u);
    let mut c_v = Vec::with_capacity(n_units * k_u);
    let mut t_v = Vec::with_capacity(n_units * k_u);
    let n_cards = model.kb_slot.as_ref().unwrap().load().header.num_cards as u32;
    for u in 0..n_units {
        for k in 0..k_u {
            a_v.push(u as u32);
            c_v.push((k as u32) % n_cards);
            t_v.push((10 + (k % 10)) as u32);
        }
    }
    let a_idx = Tensor::from_vec(a_v, (n_units, k_u), &dev)?;
    let c_idx = Tensor::from_vec(c_v, (n_units, k_u), &dev)?;
    let t_idx = Tensor::from_vec(t_v, (n_units, k_u), &dev)?;
    let cand_mask = Tensor::ones((n_units, k_u), candle_core::DType::U8, &dev)?;

    // Warmup 5 runs
    for _ in 0..5 {
        let kb = model.kb_slot.as_ref().unwrap().load();
        let _ = model.forward_turn_with_kb(&kb, &ent_sym, &ent_tag, &ent_tags2, &ent_num, &glob_num, &a_idx, &c_idx, &t_idx, &cand_mask, num_steps, None)?;
    }

    // 1. Latency benchmark
    let mut lats = Vec::with_capacity(iters);
    for _ in 0..iters {
        let kb = model.kb_slot.as_ref().unwrap().load();
        let t0 = Instant::now();
        let out = model.forward_turn_with_kb(&kb, &ent_sym, &ent_tag, &ent_tags2, &ent_num, &glob_num, &a_idx, &c_idx, &t_idx, &cand_mask, num_steps, None)?;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let _ = out.logits.dim(0)?;
        lats.push(ms);
    }
    lats.sort_by(|a, b| a.total_cmp(b));
    let mean_ms = lats.iter().sum::<f64>() / lats.len().max(1) as f64;
    let pct = |p: f64| lats[((lats.len() - 1) as f64 * p).round() as usize];

    // 2. Concurrent inference + 100 consecutive hot-swaps (.dkwp apply + rollback cycles)
    let rss_before = read_rss_kb();
    let stop = Arc::new(AtomicBool::new(false));
    let inf_ok = Arc::new(AtomicUsize::new(0));
    let errs = Arc::new(AtomicUsize::new(0));
    let illegals = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::new();
    for _ in 0..4 {
        let m = Arc::clone(&model);
        let st = Arc::clone(&stop);
        let ok_c = Arc::clone(&inf_ok);
        let er_c = Arc::clone(&errs);
        let il_c = Arc::clone(&illegals);
        let (es, et, et2, en, gn, ai, ci, ti, cm) = (
            ent_sym.clone(), ent_tag.clone(), ent_tags2.clone(), ent_num.clone(),
            glob_num.clone(), a_idx.clone(), c_idx.clone(), t_idx.clone(), cand_mask.clone(),
        );
        handles.push(thread::spawn(move || {
            while !st.load(Ordering::Relaxed) {
                let kb = m.kb_slot.as_ref().unwrap().load();
                match m.forward_turn_with_kb(&kb, &es, &et, &et2, &en, &gn, &ai, &ci, &ti, &cm, num_steps, None) {
                    Ok(out) => {
                        if let Ok(lg) = out.logits.flatten_all().and_then(|x| x.to_vec1::<f32>()) {
                            if lg.len() != n_units * k_u || lg.iter().any(|x| !x.is_finite()) {
                                il_c.fetch_add(1, Ordering::Relaxed);
                            }
                        } else {
                            er_c.fetch_add(1, Ordering::Relaxed);
                        }
                        ok_c.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(_) => {
                        er_c.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    let slot = model.kb_slot.as_ref().unwrap();
    let mut swapped = 0usize;
    for i in 0..swaps {
        if i % 2 == 0 {
            if slot.apply_dkwp_bytes(&dkwp_bytes).is_err() {
                errs.fetch_add(1, Ordering::Relaxed);
            }
        } else if slot.rollback().is_err() {
            errs.fetch_add(1, Ordering::Relaxed);
        }
        swapped += 1;
    }
    stop.store(true, Ordering::Relaxed);
    for h in handles {
        let _ = h.join();
    }
    let rss_after = read_rss_kb();

    let out = BenchOutput {
        quant_mode, num_steps, n_units, k_per_unit: k_u, iters,
        min_ms: (lats[0] * 1000.0).round() / 1000.0,
        p50_ms: (pct(0.50) * 1000.0).round() / 1000.0,
        p95_ms: (pct(0.95) * 1000.0).round() / 1000.0,
        p99_ms: (pct(0.99) * 1000.0).round() / 1000.0,
        mean_ms: (mean_ms * 1000.0).round() / 1000.0,
        hotswap_count: swapped,
        concurrent_inferences: inf_ok.load(Ordering::Relaxed),
        errors: errs.load(Ordering::Relaxed),
        illegal_actions: illegals.load(Ordering::Relaxed),
        rss_kb_before: rss_before,
        rss_kb_after: rss_after,
    };
    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn main() -> Result<()> {
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(1).build_global();
    }
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        bail!("Usage: dynareason-cli <parity|bench> ...");
    }
    match args[1].as_str() {
        "parity" => {
            if args.len() < 5 { bail!("Usage: dynareason-cli parity <core_dir> <in.json> <out.json>"); }
            run_parity(PathBuf::from(&args[2]), PathBuf::from(&args[3]), PathBuf::from(&args[4]))
        }
        "bench" => {
            if args.len() < 5 { bail!("Usage: dynareason-cli bench <core_dir> <kb.dkw> <patch.dkwp> [steps] [iters] [swaps]"); }
            let steps = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4);
            let iters = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(60);
            let swaps = args.get(7).and_then(|s| s.parse().ok()).unwrap_or(100);
            run_bench(PathBuf::from(&args[2]), PathBuf::from(&args[3]), PathBuf::from(&args[4]), steps, iters, swaps)
        }
        other => bail!("Unknown subcommand: {other}"),
    }
}
