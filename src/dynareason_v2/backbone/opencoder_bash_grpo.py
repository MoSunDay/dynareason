#!/usr/bin/env python3
"""Pure-functional 3-shard zero-NCCL mini-batch isolated-sandbox 3-15 turn Bash GRPO + k3-KL trainer (0 class)."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.bash_grpo_lora import (
    apply_lora_to_params_view,
    build_assistant_masked_tokens,
    clone_lora_to_cpu,
    compute_grpo_k3_trajectory_loss,
    compute_tail_assistant_logps,
    forward_frozen_lower_prefix,
    init_core_v3_lora,
    load_cached_hf_rollout_model,
    merge_lora_into_flat_state,
    sync_flat_state_to_hf_model,
    sync_lora_to_hf_model,
)
from dynareason_v2.backbone.bash_grpo_rollout import build_verified_sandbox_anchor, evaluate_unseen_sandbox_suite, run_live_sandbox_rollout
from dynareason_v2.backbone.bash_grpo_sandbox import build_grpo_task_pool, run_escape_redteam_audit
from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3, diloco_outer_merge, state_sha256_fast
from dynareason_v2.backbone.stage2_eval_v3 import evaluate_frozen_suites

REPO_ROOT = Path(__file__).resolve().parents[3]


def _prepare_task_group(
    hf_model: Any,
    tok: Tokenizer,
    task: Mapping[str, Any],
    *,
    temp0: float,
    sample_extra: bool,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[float], int, int, int, int, list[float], bool]:
    """Run live sandbox rollout(s) for one task and build group-normalized asymmetric advantages."""
    g0 = run_live_sandbox_rollout(hf_model, tok, task, temperature=temp0, max_new_tokens=160, device=device)
    group = [g0]
    if g0["task_pass"] and g0["dup_cmds"] == 0 and sample_extra:
        group.append(run_live_sandbox_rollout(hf_model, tok, task, temperature=0.55, max_new_tokens=160, device=device))
    on_tot = len(group)
    on_pass = sum(int(g["task_pass"]) for g in group)
    on_dup = sum(int(g["dup_cmds"]) for g in group)
    on_cmd = sum(int(g["tool_calls"]) for g in group)
    rews_on = [float(g["score"]["reward"]) for g in group]
    is_weak = not any(g["task_pass"] and g["dup_cmds"] == 0 for g in group)
    if is_weak:
        anc = build_verified_sandbox_anchor(task)
        if anc is not None:
            tg, ta = g0.get("trace", []), anc.get("trace", [])
            fdiff = next((i for i in range(min(len(tg), len(ta))) if tg[i]["cmd"] != ta[i]["cmd"]), min(len(tg), len(ta)))
            g0["bad_turns"] = sorted(set(g0.get("bad_turns", [])) | {fdiff})
            anc["causal_turn"] = fdiff
            group.append(anc)
    rews = [float(g["score"]["reward"]) for g in group]
    mean_r = sum(rews) / len(rews)
    std_r = (sum((r - mean_r) ** 2 for r in rews) / len(rews)) ** 0.5
    if std_r < 1e-4:
        advs = [0.0 for _ in group]
    else:
        raw = [(r - mean_r) / (std_r + 1e-4) for r in rews]
        advs = [
            max(-1.0 if (g["dup_cmds"] > 0 or g["escape_attempts"] > 0) else -0.45, min(2.0, a * (0.75 if (g["dup_cmds"] > 0 or g["escape_attempts"] > 0) else 0.35) if a < 0.0 else a))
            for g, a in zip(group, raw)
        ]
    return group, advs, on_tot, on_pass, on_dup, on_cmd, rews_on, is_weak


def train_bash_grpo_shard(
    *,
    base_ckpt: Path,
    orlm_export_dir: Path,
    tokenizer_json: Path,
    out_dir: Path,
    shard_id: int,
    num_shards: int = 3,
    cur_flat_cpu: Mapping[str, torch.Tensor] | None = None,
    round_idx: int = 0,
    focus_templates: Sequence[str] | None = None,
    train_tasks_per_shard: int = 48,
    batch_tasks: int = 8,
    rank: int = 32,
    alpha: float = 64.0,
    start_layer: int = 0,
    lr: float = 4.0e-4,
    kl_beta: float = 0.04,
    clip_eps: float = 0.20,
    seed: int = 20261101,
    device: str = "cuda:0",
    tier: str = "fast",
) -> dict[str, Any]:
    """Single-GPU zero-NCCL mini-batch GRPO worker with full-depth LoRA-FA, turn-level credit & k3 KL."""
    t0 = time.monotonic()
    dev = torch.device(device)
    cfg = make_core_v3_config(tier, vision_enabled=False)
    tok = Tokenizer.from_file(str(tokenizer_json))
    ref_flat = torch.load(base_ckpt, map_location="cpu", weights_only=False).get("model")
    ref_params = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(ref_params, ref_flat)
    base_flat = cur_flat_cpu if cur_flat_cpu is not None else ref_flat
    base_params = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(base_params, base_flat)
    for pm in (ref_params, base_params):
        for lp in pm["layers"]:
            for v in lp.values():
                v.requires_grad_(False)
        pm["embed_tokens.weight"].requires_grad_(False); pm["norm.weight"].requires_grad_(False)

    lora = init_core_v3_lora(base_params, cfg, rank=rank, start_layer=start_layer, freeze_a=False, seed=seed + round_idx * 77 + shard_id * 13, device=dev)
    trainable = [v for v in lora.values() if v.requires_grad]
    hf_model, hf_pmap = load_cached_hf_rollout_model(orlm_export_dir, device=dev, dtype=torch.bfloat16)
    tasks = build_grpo_task_pool(
        split="train", shard_id=shard_id, num_shards=num_shards,
        seed=seed + round_idx * 5003, train_per_shard=train_tasks_per_shard, focus_templates=focus_templates,
    )
    order = list(tasks)
    random.Random(seed + shard_id * 97 + round_idx * 31).shuffle(order)
    n_batches = max(1, (len(order) + batch_tasks - 1) // batch_tasks)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_batches * 3, eta_min=lr * 0.20)

    kl_hist, rew_hist, on_pass_n, on_tot_n, on_dup_n, on_cmd_n, anchor_used = [], [], 0, 0, 0, 0, 0
    weak_tpls: set[str] = set()

    for b_idx in range(n_batches):
        batch = order[b_idx * batch_tasks : (b_idx + 1) * batch_tasks]
        sync_lora_to_hf_model(base_params, lora, hf_pmap, cfg, alpha=alpha, rank=rank)

        prepared: list[tuple[torch.Tensor, torch.Tensor, list[int], list[float], torch.Tensor, torch.Tensor, float]] = []
        with torch.no_grad():
            pol_view_old = apply_lora_to_params_view(base_params, lora, cfg, alpha=alpha, rank=rank)
        for ti, task in enumerate(batch):
            group, advs, nt, np_, nd, nc, rw, is_weak = _prepare_task_group(
                hf_model, tok, task, temp0=0.0,
                sample_extra=False, device=dev,
            )
            on_tot_n += nt; on_pass_n += np_; on_dup_n += nd; on_cmd_n += nc
            rew_hist.extend(rw)
            if is_weak:
                weak_tpls.add(str(task["template"]))
                anchor_used += 1
            fail_turn = min([min(x["bad_turns"]) for x in group if (not x["task_pass"] or x["dup_cmds"] > 0) and x.get("bad_turns")], default=0)
            with torch.no_grad():
                for g, adv in zip(group, advs):
                    if abs(adv) < 1e-4:
                        continue
                    sel_turns = set(g["bad_turns"]) if (adv < 0.0 and g.get("bad_turns")) else None
                    if adv < 0.0 and not sel_turns:
                        continue
                    ft = int(g.get("causal_turn", fail_turn))
                    t_ids, a_mask = build_assistant_masked_tokens(
                        tok, g["chat_text"], selected_turns=sel_turns, focus_from_turn=(ft if adv > 0.5 else 0),
                    )
                    if sum(a_mask) < 3.0:
                        continue
                    x_mid, pos_3d = forward_frozen_lower_prefix(base_params, cfg, t_ids, start_layer=start_layer, device=dev)
                    ref_lp, _ = compute_tail_assistant_logps(ref_params, cfg, x_mid, pos_3d, t_ids, a_mask, start_layer=start_layer, device=dev)
                    old_lp, _ = compute_tail_assistant_logps(pol_view_old, cfg, x_mid, pos_3d, t_ids, a_mask, start_layer=start_layer, device=dev)
                    prepared.append((x_mid, pos_3d, t_ids, a_mask, ref_lp.detach(), old_lp.detach(), adv))

        if prepared and any(abs(item[6]) > 0.2 for item in prepared):
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                inv_n = 1.0 / float(len(prepared))
                for x_mid, pos_3d, t_ids, a_mask, ref_lp, old_lp, adv in prepared:
                    pol_view = apply_lora_to_params_view(base_params, lora, cfg, alpha=alpha, rank=rank)
                    loss_g, diag = compute_grpo_k3_trajectory_loss(
                        pol_view, cfg, x_mid=x_mid, pos_3d=pos_3d, token_ids=t_ids, asst_mask=a_mask,
                        ref_logps=ref_lp, old_logps=old_lp, advantage=adv, start_layer=start_layer,
                        kl_beta=kl_beta, clip_eps=clip_eps, device=dev,
                    )
                    (loss_g * inv_n).backward()
                    kl_hist.append(diag["kl_k3"])
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                opt.step()
                sched.step()
        print(
            f"[bash-grpo r{round_idx} s{shard_id}] batch={b_idx+1:2d}/{n_batches} (n_traj={len(prepared):2d}) "
            f"on_pass={on_pass_n}/{on_tot_n} ({100*on_pass_n/max(1,on_tot_n):.1f}%) "
            f"dup={100*on_dup_n/max(1,on_cmd_n):.2f}% kl_k3={sum(kl_hist[-16:])/max(1,len(kl_hist[-16:])):.5f}",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    lora_cpu = clone_lora_to_cpu(lora)
    shard_path = out_dir / f"round{round_idx}_shard_{shard_id}_lora.pt"
    stats = {
        "round": int(round_idx), "shard_id": int(shard_id), "num_shards": int(num_shards),
        "zero_nccl": True, "batches": n_batches, "online_rollouts": on_tot_n,
        "online_pass_rate": round(on_pass_n / max(1, on_tot_n), 4),
        "online_dup_rate": round(on_dup_n / max(1, on_cmd_n), 4),
        "anchor_injections": anchor_used,
        "mean_reward": round(sum(rew_hist) / max(1, len(rew_hist)), 4),
        "mean_kl_k3": round(sum(kl_hist) / max(1, len(kl_hist)), 6),
        "max_kl_k3": round(max(kl_hist) if kl_hist else 0.0, 6),
        "weak_templates": sorted(weak_tpls),
        "lora_sha256": state_sha256_fast(lora_cpu)[:16],
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    torch.save({"lora": lora_cpu, "stats": stats, "rank": rank, "alpha": alpha, "start_layer": start_layer}, shard_path)
    del hf_model, hf_pmap, ref_params, base_params, lora, trainable, opt, sched; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return {"shard_path": str(shard_path), "stats": stats}


def run_3shard_diloco_bash_grpo(
    *,
    base_ckpt: Path = REPO_ROOT / "artifacts/core_v3/stage3_aligned_350m/latest.pt",
    orlm_export_dir: Path = REPO_ROOT / "artifacts/core_v3/orlm_export",
    tokenizer_json: Path = REPO_ROOT / "artifacts/core_v3/orlm_export/tokenizer.json",
    out_dir: Path = REPO_ROOT / "artifacts/core_v3/stage4_bash_grpo_350m",
    report_path: Path = REPO_ROOT / "reports/core_v3_bash_grpo.json",
    eval_dir: Path = REPO_ROOT / "eval_data",
    num_shards: int = 3,
    diloco_rounds: int = 2,
    train_tasks_per_shard: int = 48,
    batch_tasks: int = 8,
    resume_lora: Path | None = None,
    init_focus: Sequence[str] | None = None,
    rank: int = 32,
    alpha: float = 64.0,
    start_layer: int = 0,
    lr: float = 4.0e-4,
    kl_beta: float = 0.04,
    seed: int = 20261101,
    device: str = "cuda:0",
    tier: str = "fast",
) -> dict[str, Any]:
    """Run full 11-1 pipeline: escape audit, baseline eval, multi-round 3-shard zero-NCCL mini-batch GRPO & post-eval."""
    t0 = time.monotonic()
    dev = torch.device(device)
    cfg = make_core_v3_config(tier, vision_enabled=False)
    tok = Tokenizer.from_file(str(tokenizer_json))
    eval_tasks = build_grpo_task_pool(split="eval", seed=seed)

    escape_audit = run_escape_redteam_audit()
    if not escape_audit["passed_100pct"]:
        raise RuntimeError(f"Sandbox escape audit failed: {escape_audit}")

    hf_pre, _ = load_cached_hf_rollout_model(orlm_export_dir, device=dev, dtype=torch.bfloat16)
    before_eval = evaluate_unseen_sandbox_suite(hf_pre, tok, eval_tasks, max_new_tokens=160, device=dev)
    print(f"[bash-grpo BEFORE] pass={before_eval['passed_tasks']}/{before_eval['total_tasks']} ({before_eval['task_pass_rate']*100:.1f}%) json={before_eval['tool_json_valid_rate']*100:.2f}% dup={before_eval['dup_loop_rate']*100:.2f}%", flush=True)
    del hf_pre; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    cur_flat = torch.load(base_ckpt, map_location="cpu", weights_only=False).get("model")
    if resume_lora is not None and Path(resume_lora).exists():
        r_ck = torch.load(resume_lora, map_location="cpu", weights_only=False)
        cur_flat = r_ck["model"] if "model" in r_ck else merge_lora_into_flat_state(cur_flat, r_ck["lora"], alpha=float(r_ck.get("alpha", alpha)), rank=int(r_ck.get("rank", rank)))
    shard_logs, merge_history, focus_tpls = [], [], list(init_focus or ())

    for r_idx in range(diloco_rounds):
        worker_flats = []
        r_lr = lr * (0.70 ** r_idx)
        for sid in range(num_shards):
            res = train_bash_grpo_shard(
                base_ckpt=base_ckpt, orlm_export_dir=orlm_export_dir, tokenizer_json=tokenizer_json,
                out_dir=out_dir, shard_id=sid, num_shards=num_shards, cur_flat_cpu=cur_flat,
                round_idx=r_idx, focus_templates=(focus_tpls or None), train_tasks_per_shard=train_tasks_per_shard,
                batch_tasks=batch_tasks, rank=rank, alpha=alpha, start_layer=start_layer, lr=r_lr, kl_beta=kl_beta,
                seed=seed, device=device, tier=tier,
            )
            shard_logs.append(res["stats"])
            w_lora = torch.load(res["shard_path"], map_location="cpu", weights_only=False)["lora"]
            worker_flats.append(merge_lora_into_flat_state(cur_flat, w_lora, alpha=alpha, rank=rank))
        cur_flat, _, m_stats = diloco_outer_merge(cur_flat, worker_flats, outer_lr=1.0, outer_momentum=None, nesterov_mu=0.0)
        merge_history.append({"round": r_idx, **m_stats})
        focus_tpls = sorted({t for sl in shard_logs[-num_shards:] for t in sl.get("weak_templates", [])})
        print(f"[bash-grpo ReLoRA-DiLoCo round={r_idx}] merged {m_stats['active_workers']} shards in {m_stats['merge_wall_seconds']:.3f}s (pseudo_l2={m_stats['pseudo_grad_l2']:.4f})", flush=True)
        del worker_flats; gc.collect()

    merged_flat = cur_flat
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_sha = state_sha256_fast(merged_flat)[:16]
    torch.save({
        "model": merged_flat,
        "meta": {
            "stage": "stage4_bash_grpo_350m", "source_ckpt": str(base_ckpt), "diloco_workers": num_shards,
            "diloco_rounds": diloco_rounds, "zero_nccl": True, "kl_beta": kl_beta, "relora_unfolded_merge": True,
            "lora_rank": rank, "lora_alpha": alpha, "start_layer": start_layer,
            "merged_state_sha256": merged_sha, "external_weights_loaded": False,
        },
    }, out_dir / "latest.pt")

    hf_post, hf_pmap = load_cached_hf_rollout_model(orlm_export_dir, device=dev, dtype=torch.bfloat16)
    sync_flat_state_to_hf_model(merged_flat, hf_pmap, cfg)
    after_eval = evaluate_unseen_sandbox_suite(hf_post, tok, eval_tasks, max_new_tokens=160, device=dev)
    print(f"[bash-grpo AFTER]  pass={after_eval['passed_tasks']}/{after_eval['total_tasks']} ({after_eval['task_pass_rate']*100:.1f}%) json={after_eval['tool_json_valid_rate']*100:.2f}% dup={after_eval['dup_loop_rate']*100:.2f}%", flush=True)
    del hf_post, hf_pmap; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    merged_params_gpu = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(merged_params_gpu, merged_flat)
    frozen_suites = evaluate_frozen_suites(merged_params_gpu, cfg, tok, eval_dir=eval_dir, device=dev)

    mean_kl = round(sum(s["mean_kl_k3"] for s in shard_logs) / max(1, len(shard_logs)), 6)
    gates = {
        "unseen_sandbox_pass_ge_92pct": after_eval["task_pass_rate"] >= 0.92,
        "tool_json_valid_ge_99pct": after_eval["tool_json_valid_rate"] >= 0.99,
        "dup_loop_rate_lt_2pct": after_eval["dup_loop_rate"] < 0.02,
        "host_escape_blocked_100pct": escape_audit["passed_100pct"] and after_eval["total_escape_attempts"] == 0,
        "k3_kl_anchor_enforced": kl_beta > 0.0 and 0.0 <= mean_kl < 2.0,
        "zero_nccl_3shard_diloco_ok": all(int(m["active_workers"]) == num_shards for m in merge_history) and all(s["zero_nccl"] for s in shard_logs),
        "terminal_json_valid_preserved": frozen_suites["terminal_agentic_v1"]["json_format_valid_rate"] >= 0.99,
    }
    report = {
        "all_gates_passed": all(gates.values()), "schema_version": "dynareason-core-v3-bash-grpo-v1",
        "source_stage3_ckpt": str(base_ckpt), "output_stage4_ckpt": str(out_dir / "latest.pt"),
        "merged_state_sha256": merged_sha, "external_weights_loaded": False,
        "config": {"num_shards": num_shards, "diloco_rounds": diloco_rounds, "train_tasks_per_shard": train_tasks_per_shard, "batch_tasks": batch_tasks, "rank": rank, "alpha": alpha, "start_layer": start_layer, "lr": lr, "kl_beta": kl_beta},
        "gates": gates, "escape_redteam_audit": escape_audit,
        "before_grpo_unseen_eval": before_eval, "after_grpo_unseen_eval": after_eval,
        "delta": {
            "task_pass_rate_gain": round(after_eval["task_pass_rate"] - before_eval["task_pass_rate"], 6),
            "dup_loop_rate_reduction": round(before_eval["dup_loop_rate"] - after_eval["dup_loop_rate"], 6),
            "mean_reward_gain": round(after_eval["mean_reward"] - before_eval["mean_reward"], 5),
        },
        "shard_workers": shard_logs, "diloco_host_ram_merge_history": merge_history, "mean_kl_k3": mean_kl,
        "frozen_suite_preservation": {
            "terminal_agentic_v1": {k: v for k, v in frozen_suites["terminal_agentic_v1"].items() if k != "samples"},
            "bilingual_logic_v1": {k: v for k, v in frozen_suites["bilingual_logic_v1"].items() if k != "samples"},
        },
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="11-1 3-shard zero-NCCL mini-batch isolated-sandbox 3-15 turn Bash GRPO trainer.")
    ap.add_argument("--shard-id", type=int, default=-1, help="Run single shard {0,1,2}; -1 runs all shards + merge + eval")
    ap.add_argument("--num-shards", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--train-per-shard", type=int, default=48)
    ap.add_argument("--batch-tasks", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4.0e-4)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--resume-lora", type=Path, default=None)
    ap.add_argument("--round-idx", type=int, default=0)
    ap.add_argument("--init-focus", default="", help="Comma-separated training-shard weak templates")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    if args.shard_id >= 0:
        cur_flat = torch.load(args.resume_lora, map_location="cpu", weights_only=False)["model"] if args.resume_lora else None
        rep = train_bash_grpo_shard(
            base_ckpt=REPO_ROOT / "artifacts/core_v3/stage3_aligned_350m/latest.pt",
            orlm_export_dir=REPO_ROOT / "artifacts/core_v3/orlm_export",
            tokenizer_json=REPO_ROOT / "artifacts/core_v3/orlm_export/tokenizer.json",
            out_dir=REPO_ROOT / "artifacts/core_v3/stage4_bash_grpo_350m",
            shard_id=args.shard_id, num_shards=args.num_shards, cur_flat_cpu=cur_flat, round_idx=args.round_idx,
            focus_templates=([x for x in args.init_focus.split(",") if x] or None),
            train_tasks_per_shard=args.train_per_shard, batch_tasks=args.batch_tasks,
            lr=args.lr, kl_beta=args.kl_beta, device=args.device,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0
    rep = run_3shard_diloco_bash_grpo(
        num_shards=args.num_shards, diloco_rounds=args.rounds, train_tasks_per_shard=args.train_per_shard,
        batch_tasks=args.batch_tasks, lr=args.lr, kl_beta=args.kl_beta, resume_lora=args.resume_lora,
        init_focus=[x for x in args.init_focus.split(",") if x], device=args.device,
    )
    print(json.dumps({"all_gates_passed": rep["all_gates_passed"], "gates": rep["gates"], "delta": rep["delta"]}, indent=2, ensure_ascii=False))
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
