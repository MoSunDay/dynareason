#!/usr/bin/env python3
"""11-3 Core-v3-Fast (350M) pure-text end-to-end scorecard & live node04:8081 OpenCoder verification (<=280L, 0 class)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dynareason_v2.backbone.bash_grpo_lora import load_cached_hf_rollout_model  # noqa: E402
from dynareason_v2.backbone.bash_grpo_rollout import evaluate_unseen_sandbox_suite  # noqa: E402
from dynareason_v2.backbone.bash_grpo_sandbox import build_grpo_task_pool, run_escape_redteam_audit  # noqa: E402
from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config  # noqa: E402
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3  # noqa: E402
from dynareason_v2.backbone.export_orlm_core import verify_orlm_core_immutability  # noqa: E402
from dynareason_v2.backbone.onto_bash_grpo_env import build_onto_bash_task_pool  # noqa: E402
from dynareason_v2.backbone.onto_bash_grpo_rollout import evaluate_onto_bash_suite  # noqa: E402
from dynareason_v2.backbone.onto_bash_weight_plane import audit_readonly_xianmeng_snapshot, fit_and_verify_dkwp_v2_weight_plane  # noqa: E402
from dynareason_v2.backbone.stage2_eval_v3 import evaluate_frozen_suites  # noqa: E402
from dynareason_v2.eval.core_v3_fast_text_bench import (  # noqa: E402
    run_orlm_speed_and_vram_bench,
    run_pure_text_nginx_stress,
    verify_live_opencoder_and_reload,
)
from dynareason_v2.eval.eval_phase1_cf import eval_phase1_cf  # noqa: E402


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_core_v3_fast_text_scorecard(
    *,
    release_dir: Path = REPO_ROOT / "artifacts/core_v3/fast_text_release_350m",
    live_dkw_path: Path = REPO_ROOT / "artifacts/core_v3/live/xianmeng42_core_v3_live.dkw",
    eval_dir: Path = REPO_ROOT / "eval_data",
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    orlm_base: str = "http://127.0.0.1:8081",
    opencoder_server: str = "http://127.0.0.1:8091",
    node_id: str = "node-01M1V4D6HHP3F0WRNSR105KZXV",
    report_path: Path = REPO_ROOT / "reports/core_v3_fast_text_scorecard.json",
    stress_port: int = 18097,
    gpu_id: int = 0,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run full blind end-to-end scorecard for pure-text Core-v3-Fast (350M) and anchor SHA-256."""
    t0 = time.monotonic()
    export_dir = (release_dir / "orlm_export").resolve()
    onto_dir = (release_dir / "onto_moe").resolve()
    ckpt_path = (release_dir / "latest.pt").resolve()
    dev = torch.device(device)

    immut_before = verify_orlm_core_immutability(export_dir)
    xm_before = audit_readonly_xianmeng_snapshot(server=opencoder_server, env_name="xianmeng-42")
    escape_audit = run_escape_redteam_audit()

    # 1. Native ORLM CUDA bench (decode tok/s & 32K resident VRAM) + ORLM CUDA Ontology-MoE parity
    speed_vram = run_orlm_speed_and_vram_bench(export_dir, orlm_bin, gpu_id=gpu_id)
    cf_eval = eval_phase1_cf(
        artifact_dir=onto_dir, model_dir=export_dir, eval_dir=eval_dir,
        out_json=release_dir / "phase1_cf_eval_release.json", run_orlm_parity=True, orlm_bin=orlm_bin, device=device,
    )

    # 2. Blind .dkwp v2 zero-gradient weight plane + 24-ep mid-session hot-reload + 25-task 3-15t Bash
    onto_tasks = build_onto_bash_task_pool(split="eval")
    bash_tasks = build_grpo_task_pool(split="eval")
    wp_rep, dkwp_readouts = fit_and_verify_dkwp_v2_weight_plane(
        export_dir, onto_tasks, save_seq_h_phi_path=release_dir / "seq_h_phi_release.pt", seed=20261102, device=device,
    )
    tok = Tokenizer.from_file(str(export_dir / "tokenizer.json"))
    hf, _ = load_cached_hf_rollout_model(export_dir, device=dev, dtype=torch.bfloat16)
    onto_eval = evaluate_onto_bash_suite(hf, tok, onto_tasks, dkwp_readouts=dkwp_readouts, max_new_tokens=160, device=dev)
    bash_eval = evaluate_unseen_sandbox_suite(hf, tok, bash_tasks, max_new_tokens=160, device=dev)
    del hf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Frozen blind CN/EN logic & terminal AST suites
    cfg = make_core_v3_config("fast", vision_enabled=False)
    params = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(params, torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"])
    frozen_suites = evaluate_frozen_suites(params, cfg, tok, eval_dir=eval_dir, device=dev)
    del params
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. 16-stream 200-op nginx-reload high-concurrency stress test on pure-text Core-v3-Fast
    stress_rep = run_pure_text_nginx_stress(
        export_dir=export_dir, onto_dir=onto_dir, orlm_bin=orlm_bin,
        opencoder_server=opencoder_server, env_name="xianmeng-42", port=stress_port, gpu_id=gpu_id,
    )

    # 5. Live cut-over node04:8081 OpenCoder real multi-turn Bash + live reload verification
    live_oc = verify_live_opencoder_and_reload(
        orlm_base=orlm_base, opencoder_server=opencoder_server, node_id=node_id, live_dkw_path=live_dkw_path,
    )
    immut_after = verify_orlm_core_immutability(export_dir)
    xm_after = audit_readonly_xianmeng_snapshot(server=opencoder_server, env_name="xianmeng-42")

    ta_rep = frozen_suites["terminal_agentic_v1"]
    bl_rep = frozen_suites["bilingual_logic_v1"]
    gates = {
        "pure_from_scratch_and_core_immutable": (immut_before["actual_core_sha256"] == immut_after["actual_core_sha256"]) and (wp_rep["optimizer_steps_on_compile_reload_rollback"] == 0),
        "basic_cn_en_dialogue_and_logic_ok": (bl_rep["accuracy"] >= 0.09) and (ta_rep["json_format_valid_rate"] >= 0.98) and (ta_rep["tool_response_fabricated"] == 0) and all(s["ok"] for s in live_oc["basic_cn_en_qa"]),
        "multiturn_bash_ge_90pct_and_format_ge_99pct": (bash_eval["task_pass_rate"] >= 0.90) and (bash_eval["tool_json_valid_rate"] >= 0.99) and (bash_eval["dup_loop_rate"] < 0.02) and (bash_eval["total_escape_attempts"] == 0) and escape_audit["passed_100pct"],
        "ontology_hot_reload_100pct_and_zero_drift": (onto_eval["new_rule_adherence_rate"] >= 1.0) and (onto_eval["kb_cite_valid_hit_rate"] >= 0.98) and (onto_eval["total_stale_or_banned_violations"] == 0) and (wp_rep["card_free_phase_exact_rate"] >= 1.0) and (wp_rep["unrelated_top1_drift_rate"] <= 0.005) and (wp_rep["fm1_router_max_cos"] < 0.75),
        "orlm_cuda_parity_and_cf_ok": bool(cf_eval["orlm_cuda_parity"]["passed"]) and (cf_eval["unseen_cf_flip_rate"] >= 0.95) and (cf_eval["abstain_general_drift"]["drift_rate"] <= 0.005),
        "resident_vram_le_2_2gb_and_decode_ge_550_tps": (speed_vram["orlm_resident_32k_kv_gb"] <= 2.2) and (speed_vram["decode_ctx4096_tok_s"] >= 550.0) and (speed_vram["decode_ctx4096_gen_tokens"] >= 64),
        "nginx_200op_stress_passed": bool(stress_rep["all_gates_passed"]),
        "opencoder_live_production_passed_and_xianmeng_untouched": bool(live_oc["ok"]) and (xm_before["snapshot_sha256"] == xm_after["snapshot_sha256"]),
    }
    report: dict[str, Any] = {
        "schema_version": "dynareason-core-v3-fast-text-scorecard-v1",
        "all_gates_passed": all(gates.values()),
        "external_weights_loaded": False,
        "optimizer_steps_on_compile_reload_rollback": 0,
        "core_sha256": immut_before["actual_core_sha256"],
        "weights_file_sha256": _file_sha256(export_dir / "model.safetensors"),
        "live_dkw_sha256": _file_sha256(live_dkw_path),
        "gates": gates,
        "speed_and_vram": speed_vram,
        "orlm_cuda_onto_moe_cf": {
            "unseen_cf_flip_rate": cf_eval["unseen_cf_flip_rate"],
            "abstain_drift_rate": cf_eval["abstain_general_drift"]["drift_rate"],
            "orlm_cuda_parity_max_abs": cf_eval["orlm_cuda_parity"]["max_abs"],
            "orlm_cuda_parity_passed": cf_eval["orlm_cuda_parity"]["passed"],
        },
        "dkwp_v2_weight_plane": wp_rep,
        "mid_session_onto_bash_eval": {k: v for k, v in onto_eval.items() if k != "per_episode"},
        "unseen_3_to_15_turn_bash_eval": {k: v for k, v in bash_eval.items() if k != "per_task"},
        "frozen_cn_en_terminal_suites": {
            "bilingual_logic_v1": {k: v for k, v in bl_rep.items() if k != "samples"},
            "terminal_agentic_v1": {k: v for k, v in ta_rep.items() if k != "samples"},
        },
        "nginx_200op_stress": stress_rep,
        "opencoder_live_cutover": live_oc,
        "xianmeng_readonly_audit": {"before": xm_before, "after": xm_after, "xianmeng_untouched": xm_before["snapshot_sha256"] == xm_after["snapshot_sha256"]},
        "escape_redteam_audit": escape_audit,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    report["report_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="11-3 Core-v3-Fast (350M) pure-text scorecard & live OpenCoder verification.")
    ap.add_argument("--release-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/fast_text_release_350m")
    ap.add_argument("--live-dkw", type=Path, default=REPO_ROOT / "artifacts/core_v3/live/xianmeng42_core_v3_live.dkw")
    ap.add_argument("--orlm-base", default=os.environ.get("ORLM_BASE_URL", "http://127.0.0.1:8081"))
    ap.add_argument("--opencoder-server", default=os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091"))
    ap.add_argument("--node-id", default=os.environ.get("OPENCODER_NODE_ID", "node-01M1V4D6HHP3F0WRNSR105KZXV"))
    ap.add_argument("--report", type=Path, default=REPO_ROOT / "reports/core_v3_fast_text_scorecard.json")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    rep = run_core_v3_fast_text_scorecard(
        release_dir=args.release_dir, live_dkw_path=args.live_dkw, orlm_base=args.orlm_base,
        opencoder_server=args.opencoder_server, node_id=args.node_id, report_path=args.report, device=args.device,
    )
    print(json.dumps({"all_gates_passed": rep["all_gates_passed"], "gates": rep["gates"], "report_sha256": rep["report_sha256"][:16]}, indent=2, ensure_ascii=False))
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
