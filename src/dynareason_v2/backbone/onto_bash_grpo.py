#!/usr/bin/env python3
"""Pure-functional 11-2 3-shard zero-NCCL mid-session .dkwp v2 hot-swap + multi-turn Bash GRPO & dual anti-forgetting gate (0 class)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.bash_grpo_lora import (
    apply_lora_to_params_view, build_assistant_masked_tokens, clone_lora_to_cpu, compute_grpo_k3_trajectory_loss,
    compute_tail_assistant_logps, forward_frozen_lower_prefix, init_core_v3_lora, load_cached_hf_rollout_model,
    merge_lora_into_flat_state, sync_flat_state_to_hf_model, sync_lora_to_hf_model,
)
from dynareason_v2.backbone.bash_grpo_rollout import build_verified_sandbox_anchor, evaluate_unseen_sandbox_suite, run_live_sandbox_rollout
from dynareason_v2.backbone.bash_grpo_sandbox import build_grpo_task_pool, run_escape_redteam_audit
from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3, diloco_outer_merge, state_sha256_fast
from dynareason_v2.backbone.onto_bash_grpo_env import build_cn_single_turn_kl_chats, build_onto_bash_task_pool
from dynareason_v2.backbone.onto_bash_grpo_rollout import build_verified_onto_bash_anchor, evaluate_onto_bash_suite, run_live_onto_bash_episode
from dynareason_v2.backbone.onto_bash_weight_plane import audit_readonly_xianmeng_snapshot, fit_and_verify_dkwp_v2_weight_plane
from dynareason_v2.backbone.stage2_eval_v3 import evaluate_frozen_suites
from dynareason_v2.compiler.train_core_v3_onto_moe import export_frozen_core_v3_for_orlm

REPO_ROOT = Path(__file__).resolve().parents[3]


def _prepare_mixed_task_group(
    hf_model: Any,
    tok: Tokenizer,
    item: Mapping[str, Any],
    *,
    rollout_temp: float = 0.0,
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[float], bool, int, int, float]:
    """Run live sandbox rollout for either an onto-hotswap task or a pure-Bash retention task."""
    is_onto = item["kind"] == "onto"
    task = item["task"]
    if is_onto:
        g0 = run_live_onto_bash_episode(hf_model, tok, task, temperature=rollout_temp, max_new_tokens=160, device=device)
        cite_first = all(tr.get("cmd", "").split("</think>")[-1].strip().startswith("<kb_cite>") for tr in g0.get("trace", []) if tr.get("kind") == "reply")
        if not cite_first: g0["score"]["reward"] = round(float(g0["score"]["reward"]) - 0.5, 5)
        clean = bool(g0["all_phases_passed"] and g0["stale_or_banned_violations"] == 0 and g0["kb_cite_hit_rate"] >= 1.0 and g0["dup_cmds"] == 0 and cite_first)
        anc = None if clean else build_verified_onto_bash_anchor(task)
        viol = int(g0["stale_or_banned_violations"])
    else:
        g0 = run_live_sandbox_rollout(hf_model, tok, task, temperature=rollout_temp, max_new_tokens=160, device=device)
        clean = bool(g0["task_pass"] and g0["dup_cmds"] == 0 and g0["escape_attempts"] == 0)
        anc = None if clean else build_verified_sandbox_anchor(task)
        viol = int(g0["escape_attempts"])
    group = [g0]
    if anc is not None:
        tg, ta = g0.get("trace", []), anc.get("trace", [])
        fdiff = next((i for i in range(min(len(tg), len(ta))) if tg[i].get("cmd") != ta[i].get("cmd")), min(len(tg), len(ta)))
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
        advs = []
        for g, a in zip(group, raw):
            severe = int(g.get("stale_or_banned_violations", 0)) > 0 or int(g.get("dup_cmds", 0)) > 0 or int(g.get("escape_attempts", 0)) > 0
            advs.append(max(-1.0 if severe else -0.45, min(2.0, a * (0.75 if severe else 0.35) if a < 0.0 else a)))
    passed = bool(g0["post_swap_passed"] and g0["kb_cite_hit_rate"] >= 1.0) if is_onto else bool(g0["task_pass"])
    return group, advs, passed, viol, int(g0["dup_cmds"]), float(g0["score"]["reward"])


def train_onto_bash_grpo_shard(
    *,
    base_ckpt: Path,
    orlm_export_dir: Path,
    tokenizer_json: Path,
    out_dir: Path,
    shard_id: int,
    num_shards: int = 3,
    cur_flat_cpu: Mapping[str, torch.Tensor] | None = None,
    round_idx: int = 0,
    onto_tasks_per_shard: int = 24,
    bash_retain_per_shard: int = 8,
    batch_tasks: int = 8,
    rank: int = 32,
    alpha: float = 64.0,
    start_layer: int = 0,
    lr: float = 2.4e-4,
    kl_beta: float = 0.04,
    clip_eps: float = 0.20,
    rollout_temp: float = 0.0,
    seed: int = 20261102,
    device: str = "cuda:0", tier: str = "fast",
) -> dict[str, Any]:
    """Single-GPU zero-NCCL GRPO worker for mid-session .dkwp v2 hot-swap + pure-Bash retention."""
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
            for v in lp.values(): v.requires_grad_(False)
        pm["embed_tokens.weight"].requires_grad_(False); pm["norm.weight"].requires_grad_(False)

    lora = init_core_v3_lora(base_params, cfg, rank=rank, start_layer=start_layer, freeze_a=False, seed=seed + round_idx * 73 + shard_id * 17, device=dev)
    trainable = [v for v in lora.values() if v.requires_grad]
    hf_model, hf_pmap = load_cached_hf_rollout_model(orlm_export_dir, device=dev, dtype=torch.bfloat16)
    sync_flat_state_to_hf_model(base_flat, hf_pmap, cfg)

    onto_tasks = build_onto_bash_task_pool(split="train", shard_id=shard_id, num_shards=num_shards, seed=seed + round_idx * 4001, train_per_shard=onto_tasks_per_shard)
    b_pool = build_grpo_task_pool(split="train", shard_id=shard_id, num_shards=num_shards, seed=seed + round_idx * 4001, train_per_shard=42, focus_templates=("makefile_target_repair", "deep_pipeline_debug_15t"))
    bash_tasks = b_pool[: max(1, bash_retain_per_shard - 16)] + b_pool[22 : 22 + min(16, bash_retain_per_shard)]
    pool = [{"kind": "onto", "task": t} for t in onto_tasks] + [{"kind": "bash", "task": t} for t in bash_tasks]
    random.Random(seed + shard_id * 101 + round_idx * 37).shuffle(pool)

    n_batches = max(1, (len(pool) + batch_tasks - 1) // batch_tasks)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_batches * 3, eta_min=lr * 0.25)

    kl_hist, rew_hist = [], []
    onto_pass, onto_tot, bash_pass, bash_tot, viol_tot, dup_tot = 0, 0, 0, 0, 0, 0

    for b_idx in range(n_batches):
        batch = pool[b_idx * batch_tasks : (b_idx + 1) * batch_tasks]
        sync_lora_to_hf_model(base_params, lora, hf_pmap, cfg, alpha=alpha, rank=rank)
        prepared: list[tuple[torch.Tensor, torch.Tensor, list[int], list[float], torch.Tensor, torch.Tensor, float, bool]] = []
        with torch.no_grad():
            pol_view_old = apply_lora_to_params_view(base_params, lora, cfg, alpha=alpha, rank=rank)
        for item in batch:
            group, advs, passed, viol, dups, rw = _prepare_mixed_task_group(hf_model, tok, item, rollout_temp=rollout_temp, device=dev)
            rew_hist.append(rw); viol_tot += viol; dup_tot += dups
            if item["kind"] == "onto":
                onto_tot += 1; onto_pass += int(passed)
            else:
                bash_tot += 1; bash_pass += int(passed)
            with torch.no_grad():
                for g, adv in zip(group, advs):
                    kl_only = (item["kind"] == "bash" and abs(adv) < 1e-4)
                    if abs(adv) < 1e-4 and not kl_only:
                        continue
                    sel_turns = set(g["bad_turns"]) if (adv < 0.0 and g.get("bad_turns")) else None
                    if adv < 0.0 and not sel_turns:
                        continue
                    ft = int(g.get("causal_turn", 0))
                    t_ids, a_mask = build_assistant_masked_tokens(tok, g["chat_text"], selected_turns=sel_turns, focus_from_turn=(ft if adv > 0.5 else 0))
                    if sum(a_mask) < 3.0:
                        continue
                    x_mid, pos_3d = forward_frozen_lower_prefix(base_params, cfg, t_ids, start_layer=start_layer, device=dev)
                    ref_lp, _ = compute_tail_assistant_logps(ref_params, cfg, x_mid, pos_3d, t_ids, a_mask, start_layer=start_layer, device=dev)
                    old_lp, _ = compute_tail_assistant_logps(pol_view_old, cfg, x_mid, pos_3d, t_ids, a_mask, start_layer=start_layer, device=dev)
                    prepared.append((x_mid, pos_3d, t_ids, a_mask, ref_lp.detach(), old_lp.detach(), adv, bool(g.get("is_anchor", False))))

        anc_chats = list(build_cn_single_turn_kl_chats(shard_id + b_idx))
        for it_a in batch:
            if it_a["kind"] == "bash" and it_a["task"].get("template") == "makefile_target_repair":
                ma = build_verified_sandbox_anchor(it_a["task"])
                if ma is not None: anc_chats.append(ma["chat_text"]); break
        for it_a in batch:
            if it_a["kind"] == "onto":
                oa = build_verified_onto_bash_anchor(it_a["task"])
                if oa is not None: anc_chats.append(oa["chat_text"]); break
        with torch.no_grad():
            for ac in anc_chats:
                t_c, m_c = build_assistant_masked_tokens(tok, ac)
                xm_c, p3_c = forward_frozen_lower_prefix(base_params, cfg, t_c, start_layer=start_layer, device=dev)
                rl_c, _ = compute_tail_assistant_logps(ref_params, cfg, xm_c, p3_c, t_c, m_c, start_layer=start_layer, device=dev)
                prepared.append((xm_c, p3_c, t_c, m_c, rl_c.detach(), rl_c.detach(), 0.01, False))
        if prepared:
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                inv_n = 1.0 / float(len(prepared))
                for x_mid, pos_3d, t_ids, a_mask, ref_lp, old_lp, adv, is_anc in prepared:
                    pol_view = apply_lora_to_params_view(base_params, lora, cfg, alpha=alpha, rank=rank)
                    if is_anc:
                        pol_lp, m_t = compute_tail_assistant_logps(pol_view, cfg, x_mid, pos_3d, t_ids, a_mask, start_layer=start_layer, device=dev)
                        nt = m_t.sum().clamp(min=1.0)
                        lr_k = (ref_lp.detach() - pol_lp).clamp(-2.5, 2.5)
                        kl_t = ((torch.exp(lr_k) - 1.0 - lr_k) * m_t).sum() / nt
                        loss_g = 1.25 * (-(pol_lp * m_t).sum() / nt) + float(kl_beta) * kl_t
                        diag = {"kl_k3": float(kl_t.detach().item())}
                    elif abs(adv) < 0.05:
                        pol_lp, m_t = compute_tail_assistant_logps(pol_view, cfg, x_mid, pos_3d, t_ids, a_mask, start_layer=start_layer, device=dev)
                        nt = m_t.sum().clamp(min=1.0)
                        lr_k = (ref_lp.detach() - pol_lp).clamp(-2.5, 2.5)
                        kl_t = ((torch.exp(lr_k) - 1.0 - lr_k) * m_t).sum() / nt
                        nll_t = -(pol_lp * m_t).sum() / nt if adv > 0.005 else 0.0
                        loss_g, diag = 0.35 * nll_t + (float(kl_beta) * (2.0 if adv > 0.005 else 1.5)) * kl_t, {"kl_k3": float(kl_t.detach().item())}
                    else:
                        loss_g, diag = compute_grpo_k3_trajectory_loss(
                            pol_view, cfg, x_mid=x_mid, pos_3d=pos_3d, token_ids=t_ids, asst_mask=a_mask,
                            ref_logps=ref_lp, old_logps=old_lp, advantage=adv, start_layer=start_layer, kl_beta=kl_beta, clip_eps=clip_eps, device=dev,
                        )
                    (loss_g * inv_n).backward()
                    kl_hist.append(diag["kl_k3"])
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                opt.step(); sched.step()
        print(
            f"[onto-bash r{round_idx} s{shard_id}] batch={b_idx+1}/{n_batches} (n_traj={len(prepared):2d}) "
            f"onto={onto_pass}/{onto_tot} ({100*onto_pass/max(1,onto_tot):.1f}%) "
            f"bash={bash_pass}/{bash_tot} viol={viol_tot} kl_k3={sum(kl_hist[-12:])/max(1,len(kl_hist[-12:])):.5f}",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    lora_cpu = clone_lora_to_cpu(lora)
    shard_path = out_dir / f"round{round_idx}_shard_{shard_id}_lora.pt"
    stats = {
        "round": int(round_idx), "shard_id": int(shard_id), "num_shards": int(num_shards), "zero_nccl": True,
        "onto_pass_rate": round(onto_pass / max(1, onto_tot), 4), "bash_retain_rate": round(bash_pass / max(1, bash_tot), 4),
        "stale_or_banned_violations": viol_tot, "dup_cmds": dup_tot,
        "mean_reward": round(sum(rew_hist) / max(1, len(rew_hist)), 4),
        "mean_kl_k3": round(sum(kl_hist) / max(1, len(kl_hist)), 6),
        "lora_sha256": state_sha256_fast(lora_cpu)[:16], "wall_seconds": round(time.monotonic() - t0, 2),
    }
    torch.save({"lora": lora_cpu, "stats": stats, "rank": rank, "alpha": alpha}, shard_path)
    del hf_model, hf_pmap, ref_params, base_params, lora, trainable, opt, sched; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    return {"shard_path": str(shard_path), "stats": stats}


def run_3shard_onto_bash_grpo(
    *,
    base_ckpt: Path = REPO_ROOT / "artifacts/core_v3/stage4_bash_grpo_350m/latest.pt",
    orlm_export_dir: Path = REPO_ROOT / "artifacts/core_v3/orlm_export",
    tokenizer_json: Path = REPO_ROOT / "artifacts/core_v3/orlm_export/tokenizer.json",
    out_dir: Path = REPO_ROOT / "artifacts/core_v3/stage4_onto_bash_grpo_350m",
    report_path: Path = REPO_ROOT / "reports/core_v3_onto_bash_grpo.json",
    eval_dir: Path = REPO_ROOT / "eval_data",
    num_shards: int = 3,
    diloco_rounds: int = 2,
    onto_tasks_per_shard: int = 24,
    bash_retain_per_shard: int = 8,
    batch_tasks: int = 8,
    lr: float = 2.4e-4,
    kl_beta: float = 0.04,
    start_layer: int = 0,
    rollout_temp: float = 0.0,
    merge_existing_shards: bool = False,
    resume_ckpt: Path | None = None,
    seed: int = 20261102,
    device: str = "cuda:0", tier: str = "fast",
) -> dict[str, Any]:
    """Full 11-2 pipeline: xianmeng-42 RO audit, BEFORE eval, 3-shard zero-NCCL GRPO, .dkwp v2 weight-plane & dual gates."""
    t0 = time.monotonic()
    dev = torch.device(device)
    cfg = make_core_v3_config(tier, vision_enabled=False)
    tok = Tokenizer.from_file(str(tokenizer_json))
    server_url = os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091")
    xm_before = audit_readonly_xianmeng_snapshot(server=server_url, env_name="xianmeng-42")
    escape_audit = run_escape_redteam_audit()
    onto_eval_tasks = build_onto_bash_task_pool(split="eval", seed=seed)
    bash_eval_tasks = build_grpo_task_pool(split="eval", seed=20261101)

    base_flat_init = torch.load(base_ckpt, map_location="cpu", weights_only=False).get("model")
    hf_pre, hf_pmap_pre = load_cached_hf_rollout_model(orlm_export_dir, device=dev, dtype=torch.bfloat16)
    sync_flat_state_to_hf_model(base_flat_init, hf_pmap_pre, cfg)
    before_onto = evaluate_onto_bash_suite(hf_pre, tok, onto_eval_tasks, max_new_tokens=160, device=dev)
    cur_flat = torch.load(resume_ckpt, map_location="cpu", weights_only=False).get("model") if (resume_ckpt and Path(resume_ckpt).exists()) else base_flat_init
    print(f"[onto-bash INIT] resume={resume_ckpt} sha={state_sha256_fast(cur_flat)[:16]}", flush=True)
    print(f"[onto-bash BEFORE] adhere={before_onto['post_swap_passed_episodes']}/{before_onto['total_episodes']} ({before_onto['new_rule_adherence_rate']*100:.1f}%) kb_cite={before_onto['kb_cite_valid_hit_rate']*100:.1f}% viol={before_onto['total_stale_or_banned_violations']}", flush=True)
    del hf_pre, hf_pmap_pre; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    base_params_gpu = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(base_params_gpu, base_flat_init)
    before_frozen = evaluate_frozen_suites(base_params_gpu, cfg, tok, eval_dir=eval_dir, device=dev)
    del base_params_gpu; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    shard_logs, merge_history = [], []
    for r_idx in range(diloco_rounds):
        worker_flats = []
        r_lr = lr * (0.70 ** r_idx)
        for sid in range(num_shards):
            sp_i = out_dir / f"round{r_idx}_shard_{sid}_lora.pt"
            if merge_existing_shards and sp_i.exists():
                blob = torch.load(sp_i, map_location="cpu", weights_only=False)
                shard_logs.append(blob["stats"]); w_lora = blob["lora"]
            else:
                res = train_onto_bash_grpo_shard(base_ckpt=base_ckpt, orlm_export_dir=orlm_export_dir, tokenizer_json=tokenizer_json, out_dir=out_dir, shard_id=sid, num_shards=num_shards, cur_flat_cpu=cur_flat, round_idx=r_idx, onto_tasks_per_shard=onto_tasks_per_shard, bash_retain_per_shard=bash_retain_per_shard, batch_tasks=batch_tasks, lr=r_lr, kl_beta=kl_beta, start_layer=start_layer, rollout_temp=rollout_temp, seed=seed, device=device, tier=tier)
                shard_logs.append(res["stats"]); w_lora = torch.load(res["shard_path"], map_location="cpu", weights_only=False)["lora"]
            worker_flats.append(merge_lora_into_flat_state(cur_flat, w_lora, alpha=64.0, rank=32))
        cur_flat, _, m_stats = diloco_outer_merge(cur_flat, worker_flats, outer_lr=1.0, outer_momentum=None, nesterov_mu=0.0)
        merge_history.append({"round": r_idx, **m_stats})
        print(f"[onto-bash DiLoCo round={r_idx}] merged {m_stats['active_workers']} shards in {m_stats['merge_wall_seconds']:.3f}s (pseudo_l2={m_stats['pseudo_grad_l2']:.4f})", flush=True)
        del worker_flats; gc.collect()

    out_dir.mkdir(parents=True, exist_ok=True)
    merged_sha = state_sha256_fast(cur_flat)[:16]
    stage4_onto_ckpt = out_dir / "latest.pt"
    torch.save({
        "model": cur_flat,
        "meta": {
            "stage": "stage4_onto_bash_grpo_350m", "source_ckpt": str(base_ckpt), "diloco_workers": num_shards,
            "diloco_rounds": diloco_rounds, "zero_nccl": True, "kl_beta": kl_beta,
            "merged_state_sha256": merged_sha, "external_weights_loaded": False,
        },
    }, stage4_onto_ckpt)

    # Export clean ORLM directory inside stage4_onto_bash_grpo_350m/orlm_export (10-3 export stays untouched!)
    stage4_export = out_dir / "orlm_export"
    exp_manifest = export_frozen_core_v3_for_orlm(source_ckpt=stage4_onto_ckpt, out_dir=stage4_export, tier=tier, hook_layers=(20, 21, 22, 23) if tier == "main" else (12, 13, 14, 15))
    wp_report, dkwp_readouts = fit_and_verify_dkwp_v2_weight_plane(
        stage4_export, onto_eval_tasks, save_seq_h_phi_path=out_dir / "seq_h_phi_stage4.pt", seed=20261102, device=device,
    )
    print(f"[onto-bash WEIGHT-PLANE] exact={wp_report['card_free_exact_hits']}/{wp_report['card_free_total_phases']} ({wp_report['card_free_phase_exact_rate']*100:.1f}%) tomb={wp_report['tombstone_exclusion_rate']*100:.1f}% drift={wp_report['unrelated_top1_drift_rate']*100:.2f}% fm1={wp_report['fm1_router_max_cos']:.4f}", flush=True)

    # End-to-end closed-loop eval using ACTUAL card-free .dkwp v2 weight-plane readouts!
    hf_post, hf_pmap_post = load_cached_hf_rollout_model(stage4_export, device=dev, dtype=torch.bfloat16)
    after_onto = evaluate_onto_bash_suite(hf_post, tok, onto_eval_tasks, dkwp_readouts=dkwp_readouts, max_new_tokens=160, device=dev)
    after_pure_bash = evaluate_unseen_sandbox_suite(hf_post, tok, bash_eval_tasks, max_new_tokens=160, device=dev)
    print(f"[onto-bash AFTER]  adhere={after_onto['post_swap_passed_episodes']}/{after_onto['total_episodes']} ({after_onto['new_rule_adherence_rate']*100:.1f}%) kb_cite={after_onto['kb_cite_valid_hit_rate']*100:.1f}% viol={after_onto['total_stale_or_banned_violations']} | pure_bash={after_pure_bash['passed_tasks']}/{after_pure_bash['total_tasks']} ({after_pure_bash['task_pass_rate']*100:.1f}%) dup={after_pure_bash['dup_loop_rate']*100:.2f}%", flush=True)
    del hf_post, hf_pmap_post; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    post_params_gpu = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(post_params_gpu, cur_flat)
    after_frozen = evaluate_frozen_suites(post_params_gpu, cfg, tok, eval_dir=eval_dir, device=dev)
    del post_params_gpu; gc.collect()
    xm_after = audit_readonly_xianmeng_snapshot(server=server_url, env_name="xianmeng-42")

    mean_kl = round(sum(s["mean_kl_k3"] for s in shard_logs) / max(1, len(shard_logs)), 6)
    biling_drop = round(before_frozen["bilingual_logic_v1"]["accuracy"] - after_frozen["bilingual_logic_v1"]["accuracy"], 6)
    gates = {
        "mid_session_new_rule_adherence_100pct": after_onto["new_rule_adherence_rate"] >= 1.0,
        "kb_cite_valid_hit_ge_98pct": after_onto["kb_cite_valid_hit_rate"] >= 0.98,
        "zero_stale_banned_tombstone_violations": after_onto["total_stale_or_banned_violations"] == 0 and wp_report["tombstone_exclusion_rate"] >= 1.0,
        "dkwp_v2_weight_plane_zero_grad_and_100pct_flip": wp_report["optimizer_steps_on_compile_reload_rollback"] == 0 and wp_report["card_free_phase_exact_rate"] >= 1.0 and wp_report["fm1_router_max_cos"] < 0.75,
        "unrelated_task_drift_le_0_5pct": wp_report["unrelated_top1_drift_rate"] <= 0.005,
        "dual_gate_pure_bash_preserved": after_pure_bash["task_pass_rate"] >= 0.92 and after_pure_bash["tool_json_valid_rate"] >= 0.99 and after_pure_bash["dup_loop_rate"] < 0.02 and after_pure_bash["total_escape_attempts"] == 0,
        "dual_gate_general_cn_en_terminal_preserved": after_frozen["terminal_agentic_v1"]["json_format_valid_rate"] >= 0.99 and biling_drop <= 0.005,
        "zero_nccl_3shard_k3_kl_and_xianmeng_untouched": all(int(m["active_workers"]) == num_shards for m in merge_history) and all(s["zero_nccl"] for s in shard_logs) and (0.0 <= mean_kl < 2.0) and (xm_before["snapshot_sha256"] == xm_after["snapshot_sha256"]) and escape_audit["passed_100pct"],
    }
    report = {
        "all_gates_passed": all(gates.values()), "schema_version": "dynareason-core-v3-onto-bash-grpo-v1",
        "source_stage4_bash_ckpt": str(base_ckpt), "output_ckpt": str(stage4_onto_ckpt),
        "output_orlm_export": str(stage4_export), "exported_core_sha256": exp_manifest["core_sha256"],
        "merged_state_sha256": merged_sha, "external_weights_loaded": False,
        "gates": gates, "dkwp_v2_weight_plane": wp_report,
        "before_onto_bash_eval": before_onto, "after_onto_bash_eval": after_onto,
        "dual_gate_pure_bash_eval": after_pure_bash,
        "dual_gate_frozen_suites": {
            "before": {k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in before_frozen.items()},
            "after": {k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in after_frozen.items()},
            "bilingual_logic_drop": biling_drop,
        },
        "xianmeng_readonly_audit": {"before": xm_before, "after": xm_after, "xianmeng_untouched": xm_before["snapshot_sha256"] == xm_after["snapshot_sha256"]},
        "escape_redteam_audit": escape_audit, "shard_workers": shard_logs,
        "diloco_host_ram_merge_history": merge_history, "mean_kl_k3": mean_kl,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="11-2 3-shard zero-NCCL mid-session .dkwp v2 Ontology hot-swap + multi-turn Bash GRPO.")
    ap.add_argument("--shard-id", type=int, default=-1)
    ap.add_argument("--num-shards", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--onto-per-shard", type=int, default=24)
    ap.add_argument("--bash-retain", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.4e-4)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--rollout-temp", type=float, default=0.0)
    ap.add_argument("--merge-existing-shards", action="store_true")
    ap.add_argument("--resume-ckpt", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261102)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    if args.shard_id >= 0:
        rep = train_onto_bash_grpo_shard(base_ckpt=REPO_ROOT / "artifacts/core_v3/stage4_bash_grpo_350m/latest.pt", orlm_export_dir=REPO_ROOT / "artifacts/core_v3/orlm_export", tokenizer_json=REPO_ROOT / "artifacts/core_v3/orlm_export/tokenizer.json", out_dir=REPO_ROOT / "artifacts/core_v3/stage4_onto_bash_grpo_350m", shard_id=args.shard_id, num_shards=args.num_shards, onto_tasks_per_shard=args.onto_per_shard, bash_retain_per_shard=args.bash_retain, start_layer=args.start_layer, lr=args.lr, kl_beta=args.kl_beta, seed=args.seed, device=args.device)
        print(json.dumps(rep, indent=2, ensure_ascii=False)); return 0
    rep = run_3shard_onto_bash_grpo(
        num_shards=args.num_shards, diloco_rounds=args.rounds, onto_tasks_per_shard=args.onto_per_shard,
        bash_retain_per_shard=args.bash_retain, lr=args.lr, kl_beta=args.kl_beta, start_layer=args.start_layer, rollout_temp=args.rollout_temp, merge_existing_shards=args.merge_existing_shards, resume_ckpt=args.resume_ckpt, seed=args.seed, device=args.device,
    )
    print(json.dumps({"all_gates_passed": rep["all_gates_passed"], "gates": rep["gates"]}, indent=2, ensure_ascii=False))
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
