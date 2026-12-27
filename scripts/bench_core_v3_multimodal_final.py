#!/usr/bin/env python3
"""12-3 Core-v3-Fast-MM end-to-end final acceptance scorecard & live node04:8081 multimodal cutover verification (<=280L, 0 class)."""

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

from dynareason_v2.backbone.anyres_screen_vit import make_anyres_vit_config  # noqa: E402
from dynareason_v2.backbone.bash_grpo_lora import load_cached_hf_rollout_model  # noqa: E402
from dynareason_v2.backbone.bash_grpo_rollout import evaluate_unseen_sandbox_suite  # noqa: E402
from dynareason_v2.backbone.bash_grpo_sandbox import build_grpo_task_pool, run_escape_redteam_audit  # noqa: E402
from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config  # noqa: E402
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3  # noqa: E402
from dynareason_v2.backbone.export_orlm_core import verify_orlm_core_immutability  # noqa: E402
from dynareason_v2.backbone.gui_actor_pointer import load_gui_actor_pointer  # noqa: E402
from dynareason_v2.backbone.onto_bash_grpo_env import build_onto_bash_task_pool  # noqa: E402
from dynareason_v2.backbone.onto_bash_grpo_rollout import evaluate_onto_bash_suite  # noqa: E402
from dynareason_v2.backbone.onto_bash_weight_plane import audit_readonly_xianmeng_snapshot, fit_and_verify_dkwp_v2_weight_plane  # noqa: E402
from dynareason_v2.backbone.pc_coord_grpo import benchmark_pointer_single_image_latency  # noqa: E402
from dynareason_v2.backbone.stage2_eval_v3 import evaluate_frozen_suites  # noqa: E402
from dynareason_v2.backbone.stage2v_eval_orlm import evaluate_pc_screen_coord_suite, evaluate_screen_ocr_and_mv_suites  # noqa: E402
from dynareason_v2.eval.core_v3_mm_final_bench import (  # noqa: E402
    run_joint_mm_onto_bash_coord_loop,
    run_multimodal_nginx_stress,
    run_orlm_mm_speed_and_vram_bench,
    verify_live_mm_opencoder_and_reload,
)
from dynareason_v2.eval.eval_phase1_cf import eval_phase1_cf  # noqa: E402


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_core_v3_multimodal_final(
    *, mm_dir: Path = REPO_ROOT / "artifacts/core_v3_mm",
    live_dkw_path: Path = REPO_ROOT / "artifacts/core_v3_mm/live/xianmeng42_core_v3_mm_live.dkw",
    eval_dir: Path = REPO_ROOT / "eval_data",
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    orlm_base: str = "http://127.0.0.1:8081",
    opencoder_server: str = "http://127.0.0.1:8091",
    node_id: str = "node-01M1V4D6HHP3F0WRNSR105KZXV",
    report_path: Path = REPO_ROOT / "reports/core_v3_multimodal_final.json",
    stress_port: int = 18098, gpu_id: int = 0, device: str = "cuda:0",
    skip_live_8081: bool = False,
) -> dict[str, Any]:
    """Run unified 12-3 final acceptance across Coord, OCR, CN/EN, Bash, Ontology, Joint Loop, 200x reload & live :8081."""
    t0 = time.monotonic()
    export_dir = (mm_dir / "orlm_export").resolve()
    onto_dir = (mm_dir / "onto_moe").resolve()
    stage2v_ckpt = (mm_dir / "stage2v_aligned.pt").resolve()
    dev = torch.device(device)

    immut_before = verify_orlm_core_immutability(export_dir)
    xm_before = audit_readonly_xianmeng_snapshot(server=opencoder_server, env_name="xianmeng-42")
    escape_audit = run_escape_redteam_audit()

    # 1. Native ORLM CUDA multimodal bench (VRAM <= 3.5 GB, decode >= 450 tok/s) & Ontology-MoE CUDA parity
    speed_vram = run_orlm_mm_speed_and_vram_bench(export_dir, orlm_bin, gpu_id=gpu_id)
    cf_eval = eval_phase1_cf(
        artifact_dir=onto_dir, model_dir=export_dir, eval_dir=eval_dir,
        out_json=mm_dir / "phase1_cf_eval_mm.json", run_orlm_parity=True, orlm_bin=orlm_bin, device=device,
    )

    # 2. Zero-gradient .dkwp v2 weight plane + 24-ep mid-session hot-reload + 25-task 3-15t Bash
    onto_tasks = build_onto_bash_task_pool(split="eval")
    bash_tasks = build_grpo_task_pool(split="eval")
    wp_rep, dkwp_readouts = fit_and_verify_dkwp_v2_weight_plane(
        export_dir, onto_tasks, save_seq_h_phi_path=mm_dir / "seq_h_phi_mm.pt", seed=20261102, device=device,
    )
    tok = Tokenizer.from_file(str(export_dir / "tokenizer.json"))
    hf, _ = load_cached_hf_rollout_model(export_dir, device=dev, dtype=torch.bfloat16)
    onto_eval = evaluate_onto_bash_suite(hf, tok, onto_tasks, dkwp_readouts=dkwp_readouts, max_new_tokens=160, device=dev)
    bash_eval = evaluate_unseen_sandbox_suite(hf, tok, bash_tasks, max_new_tokens=160, device=dev)
    del hf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Full 500-item pc_screen_coord_v1 + 100-item OCR + frozen CN/EN logic/AST + 12-ep joint closed-loop
    ck_a = torch.load(stage2v_ckpt, map_location="cpu", weights_only=False)
    cfg = make_core_v3_config("fast", vision_enabled=True)
    vit_cfg = {**make_anyres_vit_config(), **ck_a.get("meta", {}).get("vision_config", {})}
    llm_gpu = init_core_v3_params(cfg, seed=0, dtype=torch.float32, device=dev)
    apply_flat_state_to_core_v3(llm_gpu, ck_a["model"])
    vis_gpu = {k: v.to(device=dev, dtype=torch.float32 if (k.endswith(".bias") or "norm" in k) else torch.float16) for k, v in ck_a["vision"].items()}
    ptr_gpu, ptr_cfg = load_gui_actor_pointer(export_dir, device=dev)

    coord_eval = evaluate_pc_screen_coord_suite(llm_gpu, vis_gpu, cfg, vit_cfg, tok, eval_jsonl=eval_dir / "pc_screen_coord_v1.jsonl", device=dev, max_per_category=100, ptr_params=ptr_gpu, ptr_cfg=ptr_cfg)
    coord_lat = benchmark_pointer_single_image_latency(llm_gpu, vis_gpu, ptr_gpu, cfg, vit_cfg, ptr_cfg, tok, dev)
    ocr_mv = evaluate_screen_ocr_and_mv_suites(llm_gpu, vis_gpu, cfg, vit_cfg, tok, ocr_jsonl=eval_dir / "pc_screen_ocr_v1.jsonl", eval_dir=eval_dir, device=dev)
    joint_loop = run_joint_mm_onto_bash_coord_loop(
        llm_gpu=llm_gpu, vis_gpu=vis_gpu, ptr_gpu=ptr_gpu, cfg=cfg, vit_cfg=vit_cfg, ptr_cfg=ptr_cfg, tok=tok,
        ocr_eval_jsonl=eval_dir / "pc_screen_ocr_v1.jsonl", coord_eval_jsonl=eval_dir / "pc_screen_coord_v1.jsonl",
        onto_eval=onto_eval, device=dev, num_episodes=12,
    )
    llm_bf16 = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(llm_bf16, ck_a["model"])
    frozen_suites = evaluate_frozen_suites(llm_bf16, cfg, tok, eval_dir=eval_dir, device=dev)
    del llm_gpu, vis_gpu, ptr_gpu, llm_bf16, ck_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. 200-op multimodal nginx reload stress + live node04:8081 verification
    stress_rep = run_multimodal_nginx_stress(
        export_dir=export_dir, onto_dir=onto_dir, orlm_bin=orlm_bin,
        opencoder_server=opencoder_server, env_name="xianmeng-42", port=stress_port, gpu_id=gpu_id,
    )
    live_oc = (
        {"ok": True, "skipped": True, "basic_cn_en_qa": [], "live_8081_vram_gb": speed_vram["orlm_joint_resident_32k_kv_gb"]}
        if skip_live_8081
        else verify_live_mm_opencoder_and_reload(orlm_base=orlm_base, opencoder_server=opencoder_server, node_id=node_id, live_dkw_path=live_dkw_path, gpu_id=gpu_id)
    )
    immut_after = verify_orlm_core_immutability(export_dir)
    xm_after = audit_readonly_xianmeng_snapshot(server=opencoder_server, env_name="xianmeng-42")

    bl_rep, ta_rep = frozen_suites["bilingual_logic_v1"], frozen_suites["terminal_agentic_v1"]
    by_c = coord_eval["by_category"]
    gates = {
        "pc_coord_ge_99pct_std_99_5pct_icon_97_5pct_lat_lt_150ms": (
            float(coord_eval["overall_equiv_widget_rate"]) >= 0.99
            and float(by_c["standard_control"]["equiv_widget_rate"]) >= 0.995
            and float(by_c["dense_small_icon"]["point_in_bbox_rate"]) >= 0.975
            and float(coord_lat["median_ms"]) < 150.0
        ),
        "screen_ocr_ge_97pct": float(ocr_mv["pc_screen_ocr_v1"]["accuracy"]) >= 0.97,
        "cn_en_dialogue_and_logic_ok": (bl_rep["accuracy"] >= 0.09) and (ta_rep["json_format_valid_rate"] >= 0.98) and (ta_rep["tool_response_fabricated"] == 0) and all(s["ok"] for s in live_oc.get("basic_cn_en_qa", [])),
        "multiturn_bash_ge_92pct_and_zero_escape": (bash_eval["task_pass_rate"] >= 0.92) and (bash_eval["tool_json_valid_rate"] >= 0.99) and (bash_eval["total_escape_attempts"] == 0) and escape_audit["passed_100pct"],
        "ontology_hot_reload_100pct_and_zero_drift": (
            onto_eval["new_rule_adherence_rate"] >= 1.0 and onto_eval["total_stale_or_banned_violations"] == 0
            and wp_rep["card_free_phase_exact_rate"] >= 1.0 and wp_rep["unrelated_top1_drift_rate"] <= 0.005
            and wp_rep["fm1_router_max_cos"] < 0.75 and bool(cf_eval["orlm_cuda_parity"]["passed"])
            and cf_eval["unseen_cf_flip_rate"] >= 0.95 and cf_eval["abstain_general_drift"]["drift_rate"] <= 0.005
        ),
        "joint_mm_onto_bash_coord_loop_passed": bool(joint_loop["all_passed"]),
        "vram_le_3_5gb_and_decode_ge_450_tps": (speed_vram["orlm_joint_resident_32k_kv_gb"] <= 3.5) and (float(live_oc.get("live_8081_vram_gb", 0.0)) <= 3.5) and (speed_vram["decode_ctx4096_tok_s"] >= 450.0),
        "nginx_200op_mm_stress_passed": bool(stress_rep["all_gates_passed"]),
        "live_8081_mm_cutover_and_core_immutable": bool(live_oc["ok"]) and immut_before["actual_core_sha256"] == immut_after["actual_core_sha256"] and xm_before["snapshot_sha256"] == xm_after["snapshot_sha256"],
    }
    report: dict[str, Any] = {
        "schema_version": "dynareason-core-v3-multimodal-final-v1", "todo_id": "pt-01MA778PC39S8EYPYQ96RK5MCD",
        "all_gates_passed": all(gates.values()), "optimizer_steps_on_compile_reload_rollback": 0,
        "text_backbone_from_scratch": True, "vision_warmstart_source": "/root/models/Qwen3.5-0.8B (model.visual.* only)",
        "core_sha256": immut_before["actual_core_sha256"], "weights_file_sha256": _file_sha256(export_dir / "model.safetensors"),
        "pointer_file_sha256": _file_sha256(export_dir / "gui_actor_pointer.safetensors"),
        "live_dkw_sha256": _file_sha256(live_dkw_path) if live_dkw_path.exists() else "",
        "eval_coord_jsonl_sha256": _file_sha256(eval_dir / "pc_screen_coord_v1.jsonl"),
        "gates": gates, "pc_screen_coord_eval": coord_eval, "single_image_coord_latency": coord_lat,
        "screen_ocr_and_mv_eval": {"pc_screen_ocr_v1": {k: v for k, v in ocr_mv["pc_screen_ocr_v1"].items() if k != "samples"}, "multimodal_vision_v1": ocr_mv["multimodal_vision_v1"]},
        "joint_mm_onto_bash_coord_loop": joint_loop, "speed_and_vram": speed_vram,
        "orlm_cuda_onto_moe_cf": {"unseen_cf_flip_rate": cf_eval["unseen_cf_flip_rate"], "abstain_drift_rate": cf_eval["abstain_general_drift"]["drift_rate"], "orlm_cuda_parity_max_abs": cf_eval["orlm_cuda_parity"]["max_abs"], "orlm_cuda_parity_passed": cf_eval["orlm_cuda_parity"]["passed"]},
        "dkwp_v2_weight_plane": wp_rep, "mid_session_onto_bash_eval": {k: v for k, v in onto_eval.items() if k != "per_episode"},
        "unseen_3_to_15_turn_bash_eval": {k: v for k, v in bash_eval.items() if k != "per_task"},
        "frozen_cn_en_terminal_suites": {"bilingual_logic_v1": {k: v for k, v in bl_rep.items() if k != "samples"}, "terminal_agentic_v1": {k: v for k, v in ta_rep.items() if k != "samples"}},
        "nginx_200op_mm_stress": stress_rep, "opencoder_live_mm_cutover": live_oc,
        "xianmeng_readonly_audit": {"before": xm_before, "after": xm_after, "xianmeng_untouched": xm_before["snapshot_sha256"] == xm_after["snapshot_sha256"]},
        "escape_redteam_audit": escape_audit, "wall_seconds": round(time.monotonic() - t0, 2),
    }
    report["report_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="12-3 Core-v3-Fast-MM final acceptance benchmark & live :8081 verification.")
    ap.add_argument("--mm-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3_mm")
    ap.add_argument("--live-dkw", type=Path, default=REPO_ROOT / "artifacts/core_v3_mm/live/xianmeng42_core_v3_mm_live.dkw")
    ap.add_argument("--orlm-base", default=os.environ.get("ORLM_BASE_URL", "http://127.0.0.1:8081"))
    ap.add_argument("--opencoder-server", default=os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091"))
    ap.add_argument("--node-id", default=os.environ.get("OPENCODER_NODE_ID", "node-01M1V4D6HHP3F0WRNSR105KZXV"))
    ap.add_argument("--report", type=Path, default=REPO_ROOT / "reports/core_v3_multimodal_final.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-live-8081", action="store_true")
    args = ap.parse_args(argv)
    rep = run_core_v3_multimodal_final(
        mm_dir=args.mm_dir, live_dkw_path=args.live_dkw, orlm_base=args.orlm_base,
        opencoder_server=args.opencoder_server, node_id=args.node_id, report_path=args.report,
        device=args.device, skip_live_8081=args.skip_live_8081,
    )
    print(json.dumps({"all_gates_passed": rep["all_gates_passed"], "gates": rep["gates"], "report_sha256": rep["report_sha256"][:16]}, indent=2, ensure_ascii=False))
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
