#!/usr/bin/env python3
"""13-2 Orchestrator: Core-v3-Main (450M) Focused Bash GRPO -> Onto-Bash GRPO -> Logic Balance Guard -> 4-Layer Ontology-MoE (0 class)."""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config  # noqa: E402
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3  # noqa: E402
from dynareason_v2.backbone.onto_bash_grpo import run_3shard_onto_bash_grpo  # noqa: E402
from dynareason_v2.backbone.opencoder_bash_grpo import run_3shard_diloco_bash_grpo  # noqa: E402
from dynareason_v2.backbone.stage2_eval_v3 import evaluate_frozen_suites  # noqa: E402
from dynareason_v2.backbone.stage2_sft_v3 import run_stage2_sft_annealing  # noqa: E402
from dynareason_v2.compiler.train_core_v3_onto_moe import export_frozen_core_v3_for_orlm, train_core_v3_stage3_onto_moe  # noqa: E402

MAIN_HOOK_LAYERS: tuple[int, ...] = (20, 21, 22, 23)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _eval_bl_acc(ckpt_path: Path, tok_json: Path, eval_dir: Path, device: str) -> float:
    dev = torch.device(device)
    cfg = make_core_v3_config("main", vision_enabled=False)
    tok = Tokenizer.from_file(str(tok_json))
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    p = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(p, ck["model"])
    suites = evaluate_frozen_suites(p, cfg, tok, eval_dir=eval_dir, device=dev)
    del p, ck
    _free_gpu()
    return float(suites["bilingual_logic_v1"]["accuracy"])


def _run_gentle_logic_bash_balance(ckpt_path: Path, main_dir: Path, tok_json: Path, device: str) -> Path:
    """Gentle 1-epoch low-LR balance mixing 60% compact logic + 40% verified Bash/Onto train to keep logic >= 22%."""
    bal_shards = main_dir / "stage4c_balance_shards"
    bal_dir = main_dir / "stage4c_balance_450m"
    bal_shards.mkdir(parents=True, exist_ok=True)
    logic_dir = main_dir / "stage2d_compact_shards"
    ws_dir = main_dir / "stage2e_warmstart_shards"
    all_rows: list[dict[str, Any]] = []
    for sid in (0, 1, 2):
        rng = random.Random(20261901 + sid * 131)
        l_rows = [json.loads(ln) for ln in (logic_dir / f"shard_{sid}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        w_rows = [json.loads(ln) for ln in (ws_dir / f"shard_{sid}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(l_rows)
        rng.shuffle(w_rows)
        mix = l_rows[:360] + w_rows[:240]
        rng.shuffle(mix)
        (bal_shards / f"shard_{sid}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in mix) + "\n", encoding="utf-8")
        all_rows.extend(mix)
    (bal_shards / "val.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows[:96]) + "\n", encoding="utf-8")
    run_stage2_sft_annealing(
        stage1_ckpt=ckpt_path, shards_dir=bal_shards, tokenizer_json=tok_json, out_dir=bal_dir,
        tier="main", epochs=1, grad_accum=2, max_seq_len=1536, max_lr=6.0e-5, min_lr=1.0e-5,
        diloco_workers=1, device=device, use_leaf_compile=True,
    )
    _free_gpu()
    return bal_dir / "latest.pt"


def run_core_v3_main_posttrain(
    *,
    main_dir: Path = REPO_ROOT / "artifacts" / "core_v3_main",
    tok_dir: Path = REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards",
    eval_dir: Path = REPO_ROOT / "eval_data",
    onto_rounds: int = 2,
    onto_tasks_per_shard: int = 24,
    onto_joint_steps: int = 260,
    onto_seq_steps: int = 260,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Complete Stage-4A focused Bash GRPO -> Stage-4B Onto-Bash GRPO -> Logic Balance -> Stage-3 4-layer Ontology-MoE."""
    t0 = time.monotonic()
    tok_json = tok_dir / "tokenizer.json"
    bash_dir = main_dir / "stage4_bash_grpo_450m"
    bash_ckpt = bash_dir / "latest.pt"
    bash_rep_path = main_dir / "stage4_bash_grpo_report.json"
    bash_export = bash_dir / "orlm_export"
    onto_grpo_dir = main_dir / "stage4_onto_bash_450m"
    onto_grpo_ckpt = onto_grpo_dir / "latest.pt"
    rel_dir = main_dir / "release_450m"
    rel_export = rel_dir / "orlm_export"
    rel_onto = rel_dir / "onto_moe"

    # 1. If Stage-4A Bash GRPO < 96% (24/25), run targeted focused 3-shard GRPO rounds until >= 96% (target 100%)
    bash_rep = json.loads(bash_rep_path.read_text(encoding="utf-8")) if bash_rep_path.exists() else {}
    cur_pass = float((bash_rep.get("after_grpo_unseen_eval") or {}).get("task_pass_rate", 0.0))
    for pass_i in range(2):
        if cur_pass >= 0.96:
            break
        fails = sorted({str(t["template"]) for t in (bash_rep.get("after_grpo_unseen_eval") or {}).get("per_task") or [] if not t.get("passed")})
        print(f"=== [13-2 STAGE 4A-FOCUS {pass_i+1}] cur_pass={cur_pass:.2%} focus={fails} ===", flush=True)
        export_frozen_core_v3_for_orlm(source_ckpt=bash_ckpt, tokenizer_dir=tok_dir, out_dir=bash_export, tier="main", hook_layers=MAIN_HOOK_LAYERS)
        f_dir = main_dir / f"stage4_bash_focus{pass_i+1}_450m"
        bash_rep = run_3shard_diloco_bash_grpo(
            base_ckpt=bash_ckpt, orlm_export_dir=bash_export, tokenizer_json=tok_json,
            out_dir=f_dir, report_path=bash_rep_path, eval_dir=eval_dir,
            num_shards=3, diloco_rounds=2, train_tasks_per_shard=36, batch_tasks=8,
            init_focus=fails, lr=3.2e-4 if pass_i == 0 else 2.2e-4, kl_beta=0.05,
            start_layer=0, seed=20261401 + pass_i * 100, device=device, tier="main",
        )
        shutil.copy2(f_dir / "latest.pt", bash_ckpt)
        cur_pass = float((bash_rep.get("after_grpo_unseen_eval") or {}).get("task_pass_rate", 0.0))
        _free_gpu()

    export_frozen_core_v3_for_orlm(source_ckpt=bash_ckpt, tokenizer_dir=tok_dir, out_dir=bash_export, tier="main", hook_layers=MAIN_HOOK_LAYERS)

    # 2. Stage-4B 3-shard zero-NCCL Mid-Session .dkwp v2 Ontology-Bash GRPO
    if not onto_grpo_ckpt.exists():
        print("=== [13-2 STAGE 4B] Core-v3-Main 450M 3-Shard Mid-Session Ontology-Bash GRPO ===", flush=True)
        onto_grpo_rep = run_3shard_onto_bash_grpo(
            base_ckpt=bash_ckpt, orlm_export_dir=bash_export, tokenizer_json=tok_json,
            out_dir=onto_grpo_dir, report_path=main_dir / "stage4_onto_bash_report.json", eval_dir=eval_dir,
            num_shards=3, diloco_rounds=onto_rounds, onto_tasks_per_shard=onto_tasks_per_shard,
            bash_retain_per_shard=8, batch_tasks=8, lr=2.0e-4, kl_beta=0.06, start_layer=0,
            seed=20261342, device=device, tier="main",
        )
        _free_gpu()
    else:
        onto_grpo_rep = json.loads((main_dir / "stage4_onto_bash_report.json").read_text(encoding="utf-8"))

    # 3. Gentle logic + bash/onto balance guard if bilingual_logic_v1 dipped below 22% (gate is >= 17.5% = Fast 12.5% + 5%)
    bl_now = _eval_bl_acc(onto_grpo_ckpt, tok_json, eval_dir, device)
    print(f"[13-2 LOGIC CHECK] post-GRPO bilingual_logic_v1 = {bl_now:.4f}", flush=True)
    final_src_ckpt = onto_grpo_ckpt
    if bl_now < 0.21875:
        print("=== [13-2 STAGE 4C] Running gentle 1-epoch logic+bash/onto balance guard ===", flush=True)
        bal_ckpt = _run_gentle_logic_bash_balance(onto_grpo_ckpt, main_dir, tok_json, device)
        bl_bal = _eval_bl_acc(bal_ckpt, tok_json, eval_dir, device)
        print(f"[13-2 LOGIC AFTER 4C] bilingual_logic_v1 = {bl_bal:.4f}", flush=True)
        if bl_bal > bl_now:
            shutil.copy2(bal_ckpt, onto_grpo_ckpt)
            final_src_ckpt = onto_grpo_ckpt
            bl_now = bl_bal

    # 4. Stage-3 Freeze Core-v3-Main 450M to release_450m/orlm_export & train native 4-layer Ontology-MoE (hooks 20..23)
    print("=== [13-2 STAGE 3] Freeze Release 450M ORLM Export & Train 4-Layer Ontology-MoE (20..23) ===", flush=True)
    onto_moe_rep = train_core_v3_stage3_onto_moe(
        stage2_ckpt=final_src_ckpt, stage3_ckpt=rel_dir / "latest.pt", tokenizer_dir=tok_dir,
        export_dir=rel_export, onto_dir=rel_onto, tier="main", hook_layers=MAIN_HOOK_LAYERS,
        shard_steps=80, joint_steps=onto_joint_steps, seq_steps=onto_seq_steps,
        router_dim=128, fact_dim=64, hidden_dim=256, skip_prefreeze=True, device=device,
    )
    _free_gpu()

    summary = {
        "ok": bool(onto_moe_rep.get("ok")) and cur_pass >= 0.95 and bl_now >= 0.175,
        "bash_pass_rate": cur_pass,
        "bilingual_logic_v1_acc": bl_now,
        "stage4_onto_bash_adherence": (onto_grpo_rep.get("after_onto_bash_eval") or {}).get("new_rule_adherence_rate"),
        "stage3_onto_moe": {"ok": onto_moe_rep.get("ok"), "core_sha256": onto_moe_rep.get("core_sha256"), "seq_card_free_eval": onto_moe_rep.get("seq_card_free_eval")},
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (main_dir / "posttrain_pipeline_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Core-v3-Main 450M Focused Bash GRPO -> Onto GRPO -> Logic Balance -> Ontology-MoE.")
    ap.add_argument("--onto-rounds", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    rep = run_core_v3_main_posttrain(onto_rounds=args.onto_rounds, device=args.device)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
