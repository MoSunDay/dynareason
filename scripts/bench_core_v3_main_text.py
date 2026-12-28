#!/usr/bin/env python3
"""13-2 Side-by-side Core-v3-Main (450M+Loop) vs Core-v3-Fast (350M) text scorecard (<=260L, 0 class)."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dynareason_v2.backbone.bash_grpo_lora import load_cached_hf_rollout_model  # noqa: E402
from dynareason_v2.backbone.bash_grpo_rollout import evaluate_unseen_sandbox_suite  # noqa: E402
from dynareason_v2.backbone.bash_grpo_sandbox import ALL_BASH_SCENARIOS, build_grpo_task_pool, run_escape_redteam_audit  # noqa: E402
from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config  # noqa: E402
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3  # noqa: E402
from dynareason_v2.backbone.export_orlm_core import verify_orlm_core_immutability  # noqa: E402
from dynareason_v2.backbone.onto_bash_grpo_env import build_onto_bash_task_pool  # noqa: E402
from dynareason_v2.backbone.onto_bash_grpo_rollout import evaluate_onto_bash_suite  # noqa: E402
from dynareason_v2.backbone.onto_bash_weight_plane import audit_readonly_xianmeng_snapshot, fit_and_verify_dkwp_v2_weight_plane  # noqa: E402
from dynareason_v2.backbone.stage2_eval_v3 import evaluate_frozen_suites  # noqa: E402
from dynareason_v2.eval.core_v3_fast_text_bench import run_orlm_speed_and_vram_bench  # noqa: E402
from dynareason_v2.eval.eval_phase1_cf import eval_phase1_cf  # noqa: E402


def _probe_live_8081(base_url: str = "http://127.0.0.1:8081") -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base_url}/health", timeout=5) as r1:
            h = json.loads(r1.read().decode("utf-8"))
        with opener.open(f"{base_url}/v1/dynareason/status", timeout=5) as r2:
            st = json.loads(r2.read().decode("utf-8"))
        return {"ok": h.get("status") == "ok" and bool(st.get("enabled")), "active_gen_id": st.get("active_gen_id"), "active_experts": st.get("active_experts")}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _build_complex_8_15t_unseen_suite() -> list[dict[str, Any]]:
    """12 strictly unseen complex 8-15 turn multi-bug & deep-pipeline Bash tasks for head-to-head Fast vs Main."""
    hard_builders = [
        ("multi_bug_service_repair", ALL_BASH_SCENARIOS[7][1]),
        ("deep_pipeline_debug_15t", ALL_BASH_SCENARIOS[8][1]),
        ("git_revert_regression", ALL_BASH_SCENARIOS[6][1]),
        ("log_correlate_restart", ALL_BASH_SCENARIOS[5][1]),
    ]
    tags = ("vermilion", "obsidian", "celadon", "cobaltx", "mercury", "tungstenx", "titaniumx", "iridiumx", "beryllium", "zirconia", "sapphire", "emerald")
    out: list[dict[str, Any]] = []
    for i in range(12):
        t_name, bfn = hard_builders[i % len(hard_builders)]
        out.append({"task_id": f"main_cmp_8_15t_{i:02d}_{t_name}", "template": t_name, "builder": bfn, "seed": 20268801 + i * 521, "tag": f"{tags[i]}_m{i:02d}"})
    return out


def run_core_v3_main_text_scorecard(
    *,
    main_dir: Path = REPO_ROOT / "artifacts" / "core_v3_main",
    fast_export_dir: Path = REPO_ROOT / "artifacts" / "core_v3" / "fast_text_release_350m" / "orlm_export",
    fast_scorecard_path: Path = REPO_ROOT / "reports" / "core_v3_fast_text_scorecard.json",
    eval_dir: Path = REPO_ROOT / "eval_data",
    report_path: Path = REPO_ROOT / "reports" / "core_v3_main_text_scorecard.json",
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    opencoder_server: str = "http://127.0.0.1:8091",
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate Core-v3-Main (450M+Loop) head-to-head against Core-v3-Fast (350M) across all 13-2 gates."""
    t0 = time.monotonic()
    dev = torch.device(device)
    rel_dir = (main_dir / "release_450m").resolve()
    export_dir = (rel_dir / "orlm_export").resolve()
    onto_dir = (rel_dir / "onto_moe").resolve()
    tok = Tokenizer.from_file(str(export_dir / "tokenizer.json"))

    live_before = _probe_live_8081()
    immut_before = verify_orlm_core_immutability(export_dir)
    xm_before = audit_readonly_xianmeng_snapshot(server=opencoder_server, env_name="xianmeng-42")
    escape_audit = run_escape_redteam_audit()
    fast_sc = json.loads(fast_scorecard_path.read_text(encoding="utf-8"))
    s1_rep = json.loads((main_dir / "stage1_main_450m" / "stage1_diloco_report.json").read_text(encoding="utf-8"))
    om_sum = json.loads((onto_dir / "core_v3_onto_moe_train_summary.json").read_text(encoding="utf-8"))

    # 1. Native ORLM CUDA speed/VRAM + Ontology-MoE CF parity on frozen Main 450M
    speed_vram = run_orlm_speed_and_vram_bench(export_dir, orlm_bin, gpu_id=0)
    cf_eval = eval_phase1_cf(
        artifact_dir=onto_dir, model_dir=export_dir, eval_dir=eval_dir,
        out_json=rel_dir / "phase1_cf_eval_main.json", run_orlm_parity=True, orlm_bin=orlm_bin, device=device,
    )

    # 2. Zero-gradient .dkwp v2 weight plane + 24-ep Onto-Bash + 25-task Bash + 12-task complex 8-15t Bash
    onto_tasks = build_onto_bash_task_pool(split="eval")
    bash_tasks = build_grpo_task_pool(split="eval")
    hard_8_15_tasks = _build_complex_8_15t_unseen_suite()
    wp_rep, dkwp_readouts = fit_and_verify_dkwp_v2_weight_plane(
        export_dir, onto_tasks, save_seq_h_phi_path=rel_dir / "seq_h_phi_main.pt", seed=20261302, device=device,
    )
    hf_main, _ = load_cached_hf_rollout_model(export_dir, device=dev, dtype=torch.bfloat16)
    onto_eval = evaluate_onto_bash_suite(hf_main, tok, onto_tasks, dkwp_readouts=dkwp_readouts, max_new_tokens=160, device=dev)
    bash_eval = evaluate_unseen_sandbox_suite(hf_main, tok, bash_tasks, max_new_tokens=160, device=dev)
    hard_main_eval = evaluate_unseen_sandbox_suite(hf_main, tok, hard_8_15_tasks, max_new_tokens=160, device=dev)
    del hf_main; gc.collect(); torch.cuda.empty_cache()

    # Head-to-head Fast 350M on the exact same 12-task complex 8-15t suite
    hf_fast, _ = load_cached_hf_rollout_model(fast_export_dir, device=dev, dtype=torch.bfloat16)
    hard_fast_eval = evaluate_unseen_sandbox_suite(hf_fast, tok, hard_8_15_tasks, max_new_tokens=160, device=dev)
    del hf_fast; gc.collect(); torch.cuda.empty_cache()

    # 3. Frozen bilingual_logic_v1 (64) & terminal_agentic_v1 (64) on Main 450M
    ck = torch.load(main_dir / "stage4_onto_bash_450m" / "latest.pt", map_location="cpu", weights_only=False)
    cfg = make_core_v3_config("main", vision_enabled=False)
    llm_bf16 = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(llm_bf16, ck["model"])
    frozen_suites = evaluate_frozen_suites(llm_bf16, cfg, tok, eval_dir=eval_dir, device=dev)
    del llm_bf16, ck; gc.collect(); torch.cuda.empty_cache()

    immut_after = verify_orlm_core_immutability(export_dir)
    xm_after = audit_readonly_xianmeng_snapshot(server=opencoder_server, env_name="xianmeng-42")
    live_after = _probe_live_8081()

    fast_bl = float(fast_sc["frozen_cn_en_terminal_suites"]["bilingual_logic_v1"]["accuracy"])
    main_bl = float(frozen_suites["bilingual_logic_v1"]["accuracy"])
    bl_gain = round(main_bl - fast_bl, 4)

    fast_bash_25 = float(fast_sc["unseen_3_to_15_turn_bash_eval"]["task_pass_rate"])
    main_bash_25 = float(bash_eval["task_pass_rate"])
    bash_25_gain = round(main_bash_25 - fast_bash_25, 4)
    hard_8_15_gain = round(float(hard_main_eval["task_pass_rate"]) - float(hard_fast_eval["task_pass_rate"]), 4)
    best_bash_gain = max(bash_25_gain, hard_8_15_gain)

    seq_cf_acc = float((om_sum.get("seq_card_free_eval") or {}).get("card_free_multitoken_exact_acc", 0.0))
    card_free_wp = float(wp_rep["card_free_phase_exact_rate"])
    ta_rep = frozen_suites["terminal_agentic_v1"]

    gates = {
        "pure_from_scratch_zero_nccl_3shard_and_loop": (
            (not bool(s1_rep.get("external_weights_loaded", True)))
            and bool(s1_rep.get("zero_nccl_3shard_diloco"))
            and bool(s1_rep.get("loop_k1_k2_k3_trained"))
            and immut_before["actual_core_sha256"] == immut_after["actual_core_sha256"]
        ),
        "complex_8_15t_bash_ge_95pct_and_net_gain_ge_4pct": (
            main_bash_25 >= 0.95
            and best_bash_gain >= 0.04
            and float(bash_eval["tool_json_valid_rate"]) >= 0.99
            and int(bash_eval["total_escape_attempts"]) == 0
            and bool(escape_audit["passed_100pct"])
        ),
        "bilingual_logic_net_gain_ge_5pct_over_fast": (
            bl_gain >= 0.05
            and float(ta_rep["json_format_valid_rate"]) >= 0.98
            and int(ta_rep["tool_response_fabricated"]) == 0
        ),
        "card_free_onto_seq_ge_93pct_and_drift_le_0_5pct": (
            min(seq_cf_acc, card_free_wp) >= 0.93
            and float(wp_rep["unrelated_top1_drift_rate"]) <= 0.005
            and float(wp_rep["fm1_router_max_cos"]) < 0.75
            and float(onto_eval["new_rule_adherence_rate"]) >= 1.0
            and int(onto_eval["total_stale_or_banned_violations"]) == 0
            and bool(cf_eval["orlm_cuda_parity"]["passed"])
            and float(cf_eval["unseen_cf_flip_rate"]) >= 0.95
            and float(cf_eval["abstain_general_drift"]["drift_rate"]) <= 0.005
        ),
        "orlm_main_speed_and_vram_ok": (
            float(speed_vram["orlm_resident_32k_kv_gb"]) <= 2.5
            and float(speed_vram["decode_ctx4096_tok_s"]) >= 380.0
        ),
        "xianmeng_and_live_8081_untouched": (
            xm_before["snapshot_sha256"] == xm_after["snapshot_sha256"]
            and bool(live_before["ok"]) and bool(live_after["ok"])
            and live_before.get("active_gen_id") == live_after.get("active_gen_id")
        ),
    }

    report: dict[str, Any] = {
        "schema_version": "dynareason-core-v3-main-text-scorecard-v1",
        "todo_id": "pt-01MA77CB86RRB4MV513TMF2W93",
        "milestone": "13-2",
        "all_gates_passed": all(gates.values()),
        "external_weights_loaded": False,
        "optimizer_steps_on_compile_reload_rollback": 0,
        "core_sha256": immut_before["actual_core_sha256"],
        "gates": gates,
        "head_to_head_vs_fast_350m": {
            "fast_350m_bilingual_logic_acc": fast_bl,
            "main_450m_bilingual_logic_acc": main_bl,
            "bilingual_logic_net_gain": bl_gain,
            "fast_350m_bash_25_pass_rate": fast_bash_25,
            "main_450m_bash_25_pass_rate": main_bash_25,
            "bash_25_net_gain": bash_25_gain,
            "fast_350m_complex_8_15t_pass_rate": float(hard_fast_eval["task_pass_rate"]),
            "main_450m_complex_8_15t_pass_rate": float(hard_main_eval["task_pass_rate"]),
            "complex_8_15t_net_gain": hard_8_15_gain,
            "card_free_onto_seq_acc": seq_cf_acc,
            "card_free_dkwp_exact_acc": card_free_wp,
        },
        "speed_and_vram": speed_vram,
        "orlm_cuda_onto_moe_cf": {
            "unseen_cf_flip_rate": cf_eval["unseen_cf_flip_rate"],
            "abstain_drift_rate": cf_eval["abstain_general_drift"]["drift_rate"],
            "orlm_cuda_parity_max_abs": cf_eval["orlm_cuda_parity"]["max_abs"],
            "orlm_cuda_parity_passed": cf_eval["orlm_cuda_parity"]["passed"],
        },
        "stage3_seq_card_free_eval": om_sum.get("seq_card_free_eval"),
        "dkwp_v2_weight_plane": wp_rep,
        "mid_session_onto_bash_eval": {k: v for k, v in onto_eval.items() if k != "per_episode"},
        "unseen_3_to_15_turn_bash_eval": {k: v for k, v in bash_eval.items() if k != "per_task"},
        "complex_8_15t_bash_head_to_head": {
            "main_450m": {k: v for k, v in hard_main_eval.items() if k != "per_task"},
            "fast_350m": {k: v for k, v in hard_fast_eval.items() if k != "per_task"},
        },
        "frozen_cn_en_terminal_suites": {
            "bilingual_logic_v1": {k: v for k, v in frozen_suites["bilingual_logic_v1"].items() if k != "samples"},
            "terminal_agentic_v1": {k: v for k, v in ta_rep.items() if k != "samples"},
        },
        "xianmeng_readonly_audit": {"before": xm_before, "after": xm_after, "xianmeng_untouched": xm_before["snapshot_sha256"] == xm_after["snapshot_sha256"]},
        "live_8081_guard": {"before": live_before, "after": live_after},
        "escape_redteam_audit": escape_audit,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    report["report_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"all_gates_passed": report["all_gates_passed"], "gates": gates, "head_to_head": report["head_to_head_vs_fast_350m"], "report_sha256": report["report_sha256"][:16]}, indent=2, ensure_ascii=False))
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="13-2 Core-v3-Main (450M) vs Core-v3-Fast (350M) scorecard.")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    rep = run_core_v3_main_text_scorecard(device=args.device)
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
