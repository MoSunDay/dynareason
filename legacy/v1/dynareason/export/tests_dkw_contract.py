"""Unit Tests for Dual-Artifact Binary Contract (`core.safetensors` + `.dkw` + `.dkwp`, TODO #21).

Pure functional (zero classes; strictly <= 400 lines).
Covers:
  1. FP16 & INT8-PerChannel export/reload (`<= 12 MB`, reference KL `< 0.01`, SHA-256 lock);
  2. Core corruption, wrong arch_version, and wrong core_sha256 interception;
  3. Full `.dkw` (`DRDKW001`) export/reload, bit-exact runtime reconstruction, tamper/mismatch checks;
  4. Sparse `.dkwp` (`DRDKWP01`) delta merge bit-exact equivalence across card, relation, and global
     patches + base SHA mismatch / corruption rejection + O(1) immutable atomic rollback.
"""

import json
import os
import tempfile

import torch

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.export.dkw_format import (
    ARCH_VERSION, apply_dkwp_patch, export_dkw, export_dkwp_delta,
    load_and_verify_dkw, reconstruct_compiled_kb_from_dkw,
)
from dynareason.export.quantize_core import export_frozen_core, load_and_verify_core
from dynareason.xianmeng.cf_patches import build_cf_patch_suite
from dynareason.xianmeng.kb_bridge import load_frozen_dynareason_core
from dynareason.xianmeng.kb_compiler import compile_xianmeng_toml_v30
from dynareason.xianmeng.kb_patch_delta import apply_delta_patch_to_compiled_kb
from dynareason.xianmeng.mcts_bridge import evaluate_prior_value_trace
from dynareason.xianmeng.v30_puzzles import build_v30_puzzle_suite


def _expect_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected ValueError for: %s" % label)


def run_all_tests():
    ckpt = "dynareason/meta_combat/dynareason_v2_metarl.pt"
    toml_dir = "dynareason/data/xianmeng_toml"
    frozen, cfg, core_sha, _ = load_frozen_dynareason_core(ckpt, device="cpu")
    ckb_v30 = compile_xianmeng_toml_v30(toml_dir, frozen, cfg, device="cpu", release="v3.0")
    v30_pz = build_v30_puzzle_suite()[6]["request"]

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Export & verify FP16, INT8-PerChannel, and no-hypernet cores
        mf_fp16 = export_frozen_core(ckpt, os.path.join(tmp, "core_fp16"), quant_mode="fp16", include_hypernet=True)
        mf_int8 = export_frozen_core(ckpt, os.path.join(tmp, "core_int8"), quant_mode="int8_per_channel", include_hypernet=True)
        mf_lean = export_frozen_core(ckpt, os.path.join(tmp, "core_lean"), quant_mode="int8_per_channel", include_hypernet=False)

        assert mf_fp16["file_size_bytes"] <= 12_000_000, "FP16 core > 12MB"
        assert mf_int8["file_size_bytes"] <= 12_000_000, "INT8 core > 12MB"
        assert mf_lean["file_size_bytes"] < mf_int8["file_size_bytes"], "Lean core without H_phi must be smaller"
        assert mf_fp16["core_sha256"] == core_sha and mf_int8["core_sha256"] == core_sha
        assert mf_fp16["reference_check"]["kl_divergence"] < 0.01
        assert mf_int8["reference_check"]["kl_divergence"] < 0.01

        p_fp16, _, _ = load_and_verify_core(os.path.join(tmp, "core_fp16"), expected_core_sha256=core_sha)
        p_int8, _, _ = load_and_verify_core(os.path.join(tmp, "core_int8"), expected_core_sha256=core_sha)
        assert len(p_fp16) == len(frozen) and len(p_int8) == len(frozen)

        # 2. Core tamper & version mismatch interception
        _expect_value_error(
            lambda: load_and_verify_core(os.path.join(tmp, "core_fp16"), expected_core_sha256="0" * 64),
            "core_sha256 mismatch",
        )
        corrupt_dir = os.path.join(tmp, "core_corrupt")
        os.makedirs(corrupt_dir)
        raw_st = bytearray(open(os.path.join(tmp, "core_fp16", "core.safetensors"), "rb").read())
        raw_st[-17] ^= 0xFF
        open(os.path.join(corrupt_dir, "core.safetensors"), "wb").write(raw_st)
        open(os.path.join(corrupt_dir, "core_manifest.json"), "w").write(
            open(os.path.join(tmp, "core_fp16", "core_manifest.json")).read()
        )
        _expect_value_error(lambda: load_and_verify_core(corrupt_dir), "corrupted core.safetensors")

        bad_arch_dir = os.path.join(tmp, "core_bad_arch")
        os.makedirs(bad_arch_dir)
        open(os.path.join(bad_arch_dir, "core.safetensors"), "wb").write(
            open(os.path.join(tmp, "core_fp16", "core.safetensors"), "rb").read()
        )
        bad_mf = dict(mf_fp16, arch_version="wrong-arch-v99")
        json.dump(bad_mf, open(os.path.join(bad_arch_dir, "core_manifest.json"), "w"))
        _expect_value_error(lambda: load_and_verify_core(bad_arch_dir), "core arch_version mismatch")

        # 3. Export & verify full .dkw + exact runtime reconstruction equivalence
        dkw_path = os.path.join(tmp, "xianmeng_v30.dkw")
        dkw_exp = export_dkw(ckb_v30, frozen, cfg, out_path=dkw_path, kb_version="xianmeng-v3.0", dtype="fp16", core_sha256=core_sha)
        dkw_loaded = load_and_verify_dkw(dkw_path, expected_core_sha256=core_sha, expected_arch_version=ARCH_VERSION)
        assert dkw_loaded["header"]["kb_sha256"] == dkw_exp["header"]["kb_sha256"]

        ckb_re = reconstruct_compiled_kb_from_dkw(dkw_loaded)
        pv_orig = evaluate_prior_value_trace(v30_pz, ckb_v30, frozen, cfg, num_steps=4, device="cpu")
        pv_re = evaluate_prior_value_trace(v30_pz, ckb_re, frozen, cfg, num_steps=4, device="cpu")
        assert pv_orig["choices"] == pv_re["choices"]
        assert abs(pv_orig["value_estimate"] - pv_re["value_estimate"]) < 1e-4

        # 4. DKW corruption, truncation, wrong magic & version/core mismatch interception
        raw_dkw = open(dkw_path, "rb").read()
        _expect_value_error(lambda: load_and_verify_dkw(b"BADMAGIC" + raw_dkw[8:]), "dkw bad magic")
        _expect_value_error(lambda: load_and_verify_dkw(raw_dkw[:24]), "dkw truncated")
        flipped_payload = bytearray(raw_dkw)
        flipped_payload[-11] ^= 0xAA
        _expect_value_error(lambda: load_and_verify_dkw(bytes(flipped_payload)), "dkw flipped payload byte")
        _expect_value_error(lambda: load_and_verify_dkw(dkw_path, expected_core_sha256="f" * 64), "dkw core_sha mismatch")
        _expect_value_error(lambda: load_and_verify_dkw(dkw_path, expected_arch_version="other-arch"), "dkw arch mismatch")

        # 5. Sparse .dkwp delta equivalence across card / relation / global patches + O(1) rollback
        cf_all = build_cf_patch_suite()
        test_patches = [
            next(c for c in cf_all if c["patch_id"] == "CF-SM-01"),  # card skill mult (2 cards)
            next(c for c in cf_all if c["patch_id"] == "CF-RC-01"),  # relation edge counter
            next(c for c in cf_all if c["patch_id"] == "CF-GR-01"),  # global rule + HyperLoRA
        ]
        base_sha_before = dkw_loaded["header"]["kb_sha256"]
        base_cnum_before = dkw_loaded["tensors"]["dyn.card_num"].clone()
        patch_sizes = {}
        for case in test_patches:
            pid = case["patch_id"]
            ckb_tgt = apply_delta_patch_to_compiled_kb(ckb_v30, case["delta"], frozen, cfg, device="cpu")
            p_path = os.path.join(tmp, "%s.dkwp" % pid)
            dkwp = export_dkwp_delta(dkw_loaded, ckb_tgt, frozen, cfg, patch_id=pid, out_path=p_path, core_sha256=core_sha)
            merged = apply_dkwp_patch(dkw_loaded, p_path, expected_core_sha256=core_sha)
            full_ref = dkwp["target_full"]
            assert merged["header"]["kb_sha256"] == full_ref["header"]["kb_sha256"], "%s kb_sha mismatch" % pid
            for tk, tv in full_ref["tensors"].items():
                assert torch.equal(merged["tensors"][tk], tv), "%s tensor %s not bit-exact!" % (pid, tk)
            patch_sizes[pid] = dkwp["bytes_len"]

            # Verify rollback parent is immutable O(1) reference to base
            assert merged["rollback_parent"] is dkw_loaded
            assert dkw_loaded["header"]["kb_sha256"] == base_sha_before
            assert torch.equal(dkw_loaded["tensors"]["dyn.card_num"], base_cnum_before)

            # Verify wrong base_kb_sha256 (double-applying patch to already-patched KB) is intercepted!
            _expect_value_error(lambda m=merged, pp=p_path: apply_dkwp_patch(m, pp), "dkwp base_kb_sha mismatch")
            # Verify corrupted .dkwp payload is intercepted!
            bad_p = bytearray(open(p_path, "rb").read())
            bad_p[-5] ^= 0x55
            _expect_value_error(lambda bp=bytes(bad_p): apply_dkwp_patch(dkw_loaded, bp), "dkwp corrupted payload")
            # Verify wrong core_sha on .dkwp is intercepted!
            _expect_value_error(
                lambda pp=p_path: apply_dkwp_patch(dkw_loaded, pp, expected_core_sha256="1" * 64),
                "dkwp core_sha mismatch",
            )

        # Card-only sparse patch must be dramatically smaller than full .dkw
        assert patch_sizes["CF-SM-01"] < dkw_loaded["bytes_len"] * 0.20, "Sparse .dkwp should be < 20% of full .dkw"

    assert core_parameter_sha256(frozen) == core_sha
    print("ALL TODO #21 DUAL-ARTIFACT CONTRACT TESTS PASSED!", {
        "fp16_mb": mf_fp16["file_size_mb"], "int8_mb": mf_int8["file_size_mb"],
        "lean_int8_mb": mf_lean["file_size_mb"], "dkw_kb": round(dkw_loaded["bytes_len"] / 1024.0, 2),
        "patch_kb": {k: round(v / 1024.0, 2) for k, v in patch_sizes.items()},
        "sha16": core_sha[:16],
    })


if __name__ == "__main__":
    run_all_tests()
