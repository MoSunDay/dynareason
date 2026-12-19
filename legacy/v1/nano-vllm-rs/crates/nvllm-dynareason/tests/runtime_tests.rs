//! Integration tests for `nvllm-dynareason` (`cargo test -p nvllm-dynareason --offline`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use candle_core::{DType, Device, Tensor};
use nvllm_dynareason::{
    CombatBatch,
    apply_dkwp_patch_bytes, load_and_verify_core, load_and_verify_dkw_bytes,
    load_and_verify_dkw_file, EpisodeFastWeights, LoopedReasoningCore,
};

fn artifacts_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .join("dynareason/data/artifacts")
}

#[test]
fn test_core_and_dkw_integrity_and_mismatch_interception() {
    let root = artifacts_root();
    let dev = Device::Cpu;
    let core_fp16 = load_and_verify_core(&root.join("core_fp16"), &dev, None).expect("load core_fp16");
    let core_int8 = load_and_verify_core(&root.join("core_int8"), &dev, Some(&core_fp16.manifest.core_sha256))
        .expect("load core_int8");
    assert_eq!(core_fp16.manifest.core_sha256, core_int8.manifest.core_sha256);

    // Wrong core_sha256 must fail
    assert!(load_and_verify_core(&root.join("core_fp16"), &dev, Some(&"0".repeat(64))).is_err());

    // Valid DKW load & mismatch/corruption rejection
    let dkw_path = root.join("xianmeng_v30.dkw");
    let kb = load_and_verify_dkw_file(&dkw_path, &dev, Some(&core_fp16.manifest.core_sha256))
        .expect("load xianmeng_v30.dkw");
    assert!(kb.header.num_cards >= 200);
    assert!(load_and_verify_dkw_file(&dkw_path, &dev, Some(&"f".repeat(64))).is_err());

    let raw_dkw = fs::read(&dkw_path).expect("read dkw");
    let mut bad_magic = raw_dkw.clone();
    bad_magic[0] = b'X';
    assert!(load_and_verify_dkw_bytes(&bad_magic, &dev, None).is_err());

    let mut bad_payload = raw_dkw.clone();
    let last = bad_payload.len() - 7;
    bad_payload[last] ^= 0xFF;
    assert!(load_and_verify_dkw_bytes(&bad_payload, &dev, None).is_err());

    // Sparse .dkwp patch apply, mismatch intercept, and O(1) rollback parent check
    let dkwp_raw = fs::read(root.join("patch_cf-sm-01.dkwp")).expect("read dkwp");
    let patched = apply_dkwp_patch_bytes(&kb, &dkwp_raw, Some(&core_fp16.manifest.core_sha256))
        .expect("apply patch_cf-sm-01.dkwp");
    assert_ne!(patched.header.kb_sha256, kb.header.kb_sha256);
    assert!(patched.rollback_parent.is_some());
    // Double-applying onto already-patched KB must fail base_kb_sha256 check
    assert!(apply_dkwp_patch_bytes(&patched, &dkwp_raw, None).is_err());
    // Wrong core SHA must fail
    assert!(apply_dkwp_patch_bytes(&kb, &dkwp_raw, Some(&"1".repeat(64))).is_err());
}

#[test]
fn test_tier2_episode_fast_weights_delta_rule_and_reset() {
    let dev = Device::Cpu;
    let fw0 = EpisodeFastWeights::new(42, 4, 16, 16, &dev).expect("init fw");
    let k = Tensor::ones((4, 16), DType::F32, &dev).unwrap();
    let v = Tensor::full(2.0f32, (4, 16), &dev).unwrap();
    let fw1 = fw0.delta_rule_update(&k, &v, 1.0, 1.0).expect("delta update");
    assert_eq!(fw1.turn, 1);
    let norm1: f32 = fw1.s_mat.sqr().unwrap().sum_all().unwrap().to_scalar().unwrap();
    assert!(norm1 > 0.1, "Expected non-zero fast weights after update");

    // Same key overwrite should converge cleanly without unbounded Hebbian growth
    let fw2 = fw1.delta_rule_update(&k, &v, 1.0, 1.0).expect("overwrite");
    let diff: f32 = fw2.s_mat.sub(&fw1.s_mat).unwrap().abs().unwrap().max_all().unwrap().to_scalar().unwrap();
    assert!(diff < 1e-5, "Delta-rule exact overwrite diff={diff}");

    let fw_reset = fw2.reset(43).expect("reset");
    let norm_r: f32 = fw_reset.s_mat.abs().unwrap().sum_all().unwrap().to_scalar().unwrap();
    assert_eq!(norm_r, 0.0);
    assert_eq!(fw_reset.turn, 0);
}

#[test]
fn test_concurrent_inference_with_100_hotswaps_zero_errors() {
    let root = artifacts_root();
    let dev = Device::Cpu;
    let core = load_and_verify_core(&root.join("core_int8"), &dev, None).expect("load core_int8");
    let core_sha = core.manifest.core_sha256.clone();
    let kb_init = load_and_verify_dkw_file(&root.join("xianmeng_v30.dkw"), &dev, Some(&core_sha))
        .expect("load v30 dkw");
    let dkwp_bytes = fs::read(root.join("patch_cf-sm-01.dkwp")).expect("read dkwp");
    let model = Arc::new(LoopedReasoningCore::new(core, Some(kb_init)));

    let (n_ent, n_u, k_u) = (10usize, 4usize, 6usize);
    let es = Tensor::zeros((1, n_ent, 24), DType::F32, &dev).unwrap();
    let et = Tensor::zeros((1, n_ent, 24), DType::F32, &dev).unwrap();
    let et2 = Tensor::zeros((1, n_ent, 3, 24), DType::F32, &dev).unwrap();
    let en = Tensor::ones((1, n_ent, 16), DType::F32, &dev).unwrap();
    let gn = model.kb_slot.as_ref().unwrap().load().glob_base.unsqueeze(0).unwrap();
    let ai = Tensor::zeros((n_u, k_u), DType::U32, &dev).unwrap();
    let ci = Tensor::zeros((n_u, k_u), DType::U32, &dev).unwrap();
    let ti = Tensor::full(5u32, (n_u, k_u), &dev).unwrap();
    let cm = Tensor::ones((n_u, k_u), DType::U8, &dev).unwrap();

    let stop = Arc::new(AtomicBool::new(false));
    let ok_inf = Arc::new(AtomicUsize::new(0));
    let err_cnt = Arc::new(AtomicUsize::new(0));
    let mut workers = Vec::new();
    for _ in 0..2 {
        let (m, st, ok, er) = (Arc::clone(&model), Arc::clone(&stop), Arc::clone(&ok_inf), Arc::clone(&err_cnt));
        let (es, et, et2, en, gn, ai, ci, ti, cm) = (
            es.clone(), et.clone(), et2.clone(), en.clone(), gn.clone(), ai.clone(), ci.clone(), ti.clone(), cm.clone(),
        );
        workers.push(thread::spawn(move || {
            while !st.load(Ordering::Relaxed) {
                let kb = m.kb_slot.as_ref().unwrap().load();
                match m.forward_turn_with_kb(&kb, &es, &et, &et2, &en, &gn, &ai, &ci, &ti, &cm, 2, None) {
                    Ok(out) => {
                        let v = out.logits.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                        if v.iter().any(|x| !x.is_finite()) {
                            er.fetch_add(1, Ordering::Relaxed);
                        }
                        ok.fetch_add(1, Ordering::Relaxed);
                    }
                    Err(_) => {
                        er.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }));
    }

    let slot = model.kb_slot.as_ref().unwrap();
    for i in 0..100usize {
        if i % 2 == 0 {
            slot.apply_dkwp_bytes(&dkwp_bytes).expect("apply dkwp");
        } else {
            slot.rollback().expect("rollback");
        }
    }
    stop.store(true, Ordering::Relaxed);
    for w in workers {
        w.join().expect("worker join");
    }
    assert_eq!(slot.swap_count(), 100);
    assert_eq!(err_cnt.load(Ordering::Relaxed), 0);
    assert!(ok_inf.load(Ordering::Relaxed) > 0);
}

#[test]
fn test_fast_turn_exact_parity_with_forward_batch_and_act_early_exit() {
    let root = artifacts_root();
    let dev = Device::Cpu;
    let core = load_and_verify_core(&root.join("core_fp16"), &dev, None).expect("load core_fp16");
    let core_sha = core.manifest.core_sha256.clone();
    let kb = load_and_verify_dkw_file(&root.join("xianmeng_v30.dkw"), &dev, Some(&core_sha))
        .expect("load v30 dkw");
    let model = LoopedReasoningCore::new(core, Some(kb.clone()));
    let cfg = model.cfg();

    let (n_ent, bsz, k_u) = (20usize, 10usize, 8usize);
    let es1 = Tensor::zeros((1, n_ent, 24), DType::F32, &dev).unwrap();
    let et1 = Tensor::zeros((1, n_ent, 24), DType::F32, &dev).unwrap();
    let et2_1 = Tensor::zeros((1, n_ent, 3, 24), DType::F32, &dev).unwrap();
    let en1 = Tensor::from_vec(
        (0..n_ent * 16).map(|i| ((i % 7) as f32) * 0.15 + 0.1).collect::<Vec<_>>(),
        (1, n_ent, 16), &dev,
    ).unwrap();
    let gn1 = kb.glob_base.unsqueeze(0).unwrap();
    let a_idx = Tensor::from_vec((0..bsz * k_u).map(|i| (i / k_u) as u32).collect::<Vec<_>>(), (bsz, k_u), &dev).unwrap();
    let c_idx = Tensor::from_vec((0..bsz * k_u).map(|i| (i % kb.card_emb.dim(0).unwrap()) as u32).collect::<Vec<_>>(), (bsz, k_u), &dev).unwrap();
    let t_idx = Tensor::from_vec((0..bsz * k_u).map(|i| (10 + (i % 10)) as u32).collect::<Vec<_>>(), (bsz, k_u), &dev).unwrap();
    let cm = Tensor::ones((bsz, k_u), DType::U8, &dev).unwrap();

    // Build equivalent expanded CombatBatch [bsz, ...] to compare against fast_turn
    let n_r = kb.kb_mask.len();
    let kb_mask_u8 = Tensor::from_vec(kb.kb_mask.iter().map(|&b| u8::from(b)).collect::<Vec<_>>(), (1, n_r), &dev).unwrap();
    let c_cnt = kb.card_emb.dim(0).unwrap();
    let batch = CombatBatch {
        ent_sym: es1.broadcast_as((bsz, n_ent, 24)).unwrap().contiguous().unwrap(),
        ent_tag: et1.broadcast_as((bsz, n_ent, 24)).unwrap().contiguous().unwrap(),
        ent_tags2: et2_1.broadcast_as((bsz, n_ent, 3, 24)).unwrap().contiguous().unwrap(),
        ent_num: en1.broadcast_as((bsz, n_ent, 16)).unwrap().contiguous().unwrap(),
        ent_mask: Tensor::ones((bsz, n_ent), DType::U8, &dev).unwrap(),
        card_sym: Tensor::from_vec(kb.raw_card_sym.clone(), (1, c_cnt, 24), &dev).unwrap().broadcast_as((bsz, c_cnt, 24)).unwrap().contiguous().unwrap(),
        card_tag: Tensor::from_vec(kb.raw_card_tag.clone(), (1, c_cnt, 24), &dev).unwrap().broadcast_as((bsz, c_cnt, 24)).unwrap().contiguous().unwrap(),
        card_num: Tensor::from_vec(kb.raw_card_num.clone(), (1, c_cnt, 19), &dev).unwrap().broadcast_as((bsz, c_cnt, 19)).unwrap().contiguous().unwrap(),
        kb_facts: kb.kb_facts.unsqueeze(0).unwrap().broadcast_as((bsz, n_r, 54)).unwrap().contiguous().unwrap(),
        kb_mask: kb_mask_u8.broadcast_as((bsz, n_r)).unwrap().contiguous().unwrap(),
        glob_sym: kb.glob_sym.unsqueeze(0).unwrap().broadcast_as((bsz, 24)).unwrap().contiguous().unwrap(),
        glob_num: gn1.broadcast_as((bsz, 14)).unwrap().contiguous().unwrap(),
        a_idx: a_idx.clone(), c_idx: c_idx.clone(), t_idx: t_idx.clone(), cand_mask: cm.clone(),
    };

    let ref_out = model.forward_batch(&batch, 2, false, None).expect("ref forward_batch");
    let fast_out = model.forward_turn_with_kb(&kb, &es1, &et1, &et2_1, &en1, &gn1, &a_idx, &c_idx, &t_idx, &cm, 2, None)
        .expect("fast_turn");
    let logit_diff: f32 = ref_out.logits.sub(&fast_out.logits).unwrap().abs().unwrap().max_all().unwrap().to_scalar().unwrap();
    let val_diff = (ref_out.value.to_vec1::<f32>().unwrap()[0] - fast_out.value.to_vec1::<f32>().unwrap()[0]).abs();
    assert!(logit_diff < 1e-4, "fast_turn vs forward_batch logit_diff={logit_diff} >= 1e-4");
    assert!(val_diff < 1e-5, "fast_turn vs forward_batch val_diff={val_diff} >= 1e-5");

    // Verify PonderNet/ACT early-exit + Tier-2 EpisodeFastWeights integration
    let mut fw = EpisodeFastWeights::new(7, cfg.bb.fw_heads, cfg.bb.fw_dk, cfg.bb.fw_dv, &dev).unwrap();
    let k_fw = Tensor::full(0.5f32, (cfg.bb.fw_heads, cfg.bb.fw_dk), &dev).unwrap();
    let v_fw = Tensor::full(0.25f32, (cfg.bb.fw_heads, cfg.bb.fw_dv), &dev).unwrap();
    fw = fw.delta_rule_update(&k_fw, &v_fw, 0.8, 0.5).unwrap();
    let act_out = model.forward_batch(&batch, 4, true, Some(&fw)).expect("ACT + fast_weights");
    assert!((1..=4).contains(&act_out.steps_executed));
    let fw_fast = model.forward_turn_with_kb(&kb, &es1, &et1, &et2_1, &en1, &gn1, &a_idx, &c_idx, &t_idx, &cm, 2, Some(&fw))
        .expect("fast_turn + fw");
    let fw_delta: f32 = fw_fast.logits.sub(&fast_out.logits).unwrap().abs().unwrap().max_all().unwrap().to_scalar().unwrap();
    assert!(fw_delta > 1e-6, "Expected Tier-2 fast weights to influence logits, got delta={fw_delta}");
}
