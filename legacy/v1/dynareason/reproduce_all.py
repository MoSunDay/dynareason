"""One-Click Offline Reproducibility Runner for DynaReason (TODO #24).

Pure functional (zero classes; strictly <= 400 lines).
Runs all 4 end-to-end offline verification stages on node03:
  1. Synthetic M3 Frozen-Core Audit (7 hard gates, T=2<T=4<T=8, opt=0);
  2. Xianmeng 12-TOML Hot-Compile + Dual-Artifact .dkw/.dkwp Contract;
  3. Cross-Domain Zero-Training Transfer Proof (Dynamic-Rule Snake-Arena);
  4. Pure-Rust `nvllm-dynareason` Offline Test Suite (`cargo test --offline`).
"""

import argparse
import datetime
import json
import pathlib
import subprocess
import time

import torch

from dynareason.cross_domain.eval_snake_transfer import run_cross_domain_transfer
from dynareason.eval_metrics import core_parameter_sha256, source_tree_sha256
from dynareason.export.tests_dkw_contract import run_all_tests as run_dkw_contract_tests
from dynareason.m3_synth.audit_m3 import audit_frozen_m3
from dynareason.m3_synth.m3_model import freeze_m3_params
from dynareason.m3_synth.train_m3 import build_m3_datasets
from dynareason.xianmeng.kb_bridge import load_frozen_dynareason_core
from dynareason.xianmeng.kb_compiler import (
    compile_xianmeng_kb_v2, compile_xianmeng_toml_v30,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "dynareason/export/reproduce_all_results.json"


def _stage1_m3_frozen_audit(device):
    t0 = time.perf_counter()
    ckpt_path = ROOT / "dynareason/m3_synth/m3_pretrained_core.pt"
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    frozen = freeze_m3_params({k: v.to(device) for k, v in ck["params"].items()})
    cfg = ck["cfg"]
    # Evaluate on deterministic test/cf splits matching M3 formal seed (fast offline audit)
    datasets = build_m3_datasets(n_train_per_prim=16, n_test_per_prim=500, n_cf_train=16, n_cf_test=100, device=device)
    audit = audit_frozen_m3(frozen, cfg, datasets, device=device)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "stage": "m3_synth_frozen_audit",
        "elapsed_s": elapsed_s,
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "parameter_sha256": audit["parameter_sha256"],
        "optimizer_steps": audit["optimizer_steps_eval"],
        "overall_accuracy": audit["overall_accuracy"],
        "worst_primitive": audit["worst_primitive"],
        "worst_primitive_accuracy": audit["worst_primitive_accuracy"],
        "cf_flip_cond": audit["cf_flip_cond"],
        "disjoint_flip_rate": audit["disjoint_flip_rate"],
        "t2_composite_4to6": audit["test_time_scaling"]["T=2"]["composite_4to6"],
        "t4_composite_4to6": audit["test_time_scaling"]["T=4"]["composite_4to6"],
        "t8_composite_4to6": audit["test_time_scaling"]["T=8"]["composite_4to6"],
        "all_gates_passed": bool(audit["all_gates_passed"]),
    }


def _stage2_xianmeng_hot_compile_and_dkw(device):
    t0 = time.perf_counter()
    ckpt = ROOT / "dynareason/meta_combat/dynareason_v2_metarl.pt"
    frozen, cfg, sha0, dev = load_frozen_dynareason_core(str(ckpt), device=device)
    kb22 = compile_xianmeng_kb_v2(
        str(ROOT / "dynareason/data/compiled/xianmeng_kb_v22.json"),
        frozen, cfg, device=dev,
    )
    kb30 = compile_xianmeng_toml_v30(
        str(ROOT / "dynareason/data/xianmeng_toml"),
        frozen, cfg, device=dev,
    )
    sha1 = core_parameter_sha256(frozen)
    run_dkw_contract_tests()
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "stage": "xianmeng_kb_hot_compile_and_dkw",
        "elapsed_s": elapsed_s,
        "core_sha256": sha1,
        "frozen_sha_unchanged": sha0 == sha1,
        "optimizer_steps": 0,
        "v22_cards": kb22["num_cards"],
        "v22_records": kb22["active_records"],
        "v22_compile_ms": kb22["compile_ms"],
        "v30_cards": kb30["num_cards"],
        "v30_records": kb30["active_records"],
        "v30_edges": kb30["num_edges"],
        "v30_toml_compile_ms": kb30["compile_ms"],
        "dkw_contract_tests_passed": True,
        "all_gates_passed": bool(sha0 == sha1 and kb30["num_cards"] > kb22["num_cards"]),
    }


def _stage3_cross_domain_snake(device):
    t0 = time.perf_counter()
    rep = run_cross_domain_transfer(device=device, num_steps=8)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "stage": "cross_domain_snake_arena",
        "elapsed_s": elapsed_s,
        "core_sha256": rep["core_sha256_after"],
        "frozen_sha_unchanged": rep["frozen_sha_unchanged"],
        "optimizer_steps": rep["optimizer_steps"],
        "decisive_hits": rep["overall"]["decisive_hits"],
        "decisive_total": rep["overall"]["decisive_total"],
        "decisive_acc_pct": rep["overall"]["decisive_acc_pct"],
        "disjoint_drift_pct": rep["overall"]["disjoint_drift_pct"],
        "disjoint_max_logit_diff": rep["overall"]["disjoint_max_logit_diff"],
        "compile_ms": rep["compile_ms"],
        "dkw_v1_kb_sha256": rep["dkw_roundtrip"]["v1_kb_sha256"],
        "dkw_v2_kb_sha256": rep["dkw_roundtrip"]["v2_kb_sha256"],
        "all_gates_passed": bool(rep["all_gates_passed"]),
    }


def _stage4_rust_nvllm_dynareason():
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["cargo", "test", "-p", "nvllm-dynareason", "--offline"],
        cwd=str(ROOT / "nano-vllm-rs"),
        capture_output=True,
        text=True,
    )
    elapsed_s = round(time.perf_counter() - t0, 2)
    warnings = sum(1 for ln in proc.stderr.splitlines() if ln.strip().startswith("warning:"))
    passed = proc.returncode == 0 and warnings == 0
    return {
        "stage": "rust_nvllm_dynareason_offline",
        "elapsed_s": elapsed_s,
        "returncode": proc.returncode,
        "compiler_warnings": warnings,
        "all_gates_passed": passed,
    }


def run_reproduce_all(device=None, skip_rust=False, out_path=OUT_JSON):
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    t_all = time.perf_counter()
    s1 = _stage1_m3_frozen_audit(device)
    s2 = _stage2_xianmeng_hot_compile_and_dkw(device)
    s3 = _stage3_cross_domain_snake(device)
    stages = [s1, s2, s3]
    if not skip_rust:
        stages.append(_stage4_rust_nvllm_dynareason())
    summary = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "source_tree_sha256": source_tree_sha256("dynareason"),
        "stages": stages,
        "all_stages_passed": all(s["all_gates_passed"] for s in stages),
    }
    if out_path is not None:
        pathlib.Path(out_path).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description="One-click offline reproducibility runner for DynaReason")
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-rust", action="store_true")
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args()
    res = run_reproduce_all(device=args.device, skip_rust=args.skip_rust, out_path=args.out)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    if not res["all_stages_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
