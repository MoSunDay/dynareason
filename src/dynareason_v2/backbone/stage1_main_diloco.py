#!/usr/bin/env python3
"""Pure-functional 13-2 Core-v3-Main (450M+Loop) from-scratch 3-shard zero-NCCL DiLoCo Stage-1 & Main SFT shard builder (0 class)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dynareason_v2.backbone.core_v3_loop import (
    count_core_v3_params,
    forward_core_v3,
    init_core_v3_params,
    make_core_v3_config,
)
from dynareason_v2.backbone.diloco_sync import (
    apply_flat_state_to_core_v3,
    diloco_outer_merge,
    flatten_core_v3_state,
    init_outer_nesterov_state,
    state_sha256_fast,
)
from dynareason_v2.backbone.stage1_pretrain_v3 import evaluate_stage1_probes
from dynareason_v2.backbone.stage1_proto_runner import set_leaf_compile_active
from dynareason_v2.backbone.train_pretrain import compute_wsd_lr
from dynareason_v2.data_pipeline.filters import audit_corpus_decontamination, build_eval_ngram_index, is_contaminated_by_eval
from dynareason_v2.data_pipeline.stage2_logic_cli_synth import (
    gen_bilingual_logic_sft_samples,
    gen_linux_cli_sft_samples,
    gen_multibug_sandbox_trajectories,
)
from dynareason_v2.data_pipeline.traj_sanitizer import has_residual_sensitive

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_uint16_mmap(path: Path) -> np.ndarray:
    return np.memmap(str(path), dtype=np.uint16, mode="r")


def _sample_mix_batch(
    primary_mm: np.ndarray,
    hard_mm: np.ndarray,
    *,
    batch_size: int,
    seq_len: int,
    hard_prob: float,
    rng: np.random.Generator,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows: list[np.ndarray] = []
    for _ in range(batch_size):
        mm = hard_mm if (hard_mm.size > seq_len + 2 and rng.random() < hard_prob) else primary_mm
        hi = max(1, int(mm.size) - seq_len - 2)
        pos = int(rng.integers(0, hi))
        rows.append(np.asarray(mm[pos : pos + seq_len + 1], dtype=np.int64) % vocab_size)
    arr = torch.from_numpy(np.stack(rows, axis=0)).to(device=device, non_blocking=True)
    return arr[:, :-1].contiguous(), arr[:, 1:].contiguous()


def _collect_trainable_tensors(params: Mapping[str, Any]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    def _walk(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            out.append(obj)
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                if k not in ("hooks", "vision") and v is not None:
                    _walk(v)
        elif isinstance(obj, (list, tuple)):
            for x in obj:
                _walk(x)
    _walk(params)
    return out


def _train_local_worker(
    base_flat_cpu: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    primary_mm: np.ndarray,
    hard_mm: np.ndarray,
    *,
    steps: int,
    batch_size: int,
    seq_len: int,
    grad_accum: int,
    max_lr: float,
    min_lr: float,
    global_step_offset: int,
    total_schedule_steps: int,
    loop_schedule: Sequence[int],
    hard_prob: float,
    seed: int,
    device: torch.device,
    log_tag: str,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    t0 = time.monotonic()
    params = init_core_v3_params(cfg, seed=0, include_hooks=False, dtype=torch.float32, device=device)
    apply_flat_state_to_core_v3(params, base_flat_cpu)
    t_list = _collect_trainable_tensors(params)
    for t in t_list:
        t.requires_grad_(True)

    opt = torch.optim.AdamW(t_list, lr=max_lr, betas=(0.9, 0.95), weight_decay=0.1, fused=(device.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    rng = np.random.default_rng(seed)
    vocab_size = int(cfg["vocab_size"])

    losses: list[float] = []
    nan_steps = 0
    loop_counts: dict[int, int] = {}
    for st in range(1, steps + 1):
        gstep = global_step_offset + st
        lr = compute_wsd_lr(gstep, total_schedule_steps, max_lr=max_lr, min_lr=min_lr, warmup_ratio=0.08, decay_ratio=0.20)
        for pg in opt.param_groups:
            pg["lr"] = lr
        k_loop = int(loop_schedule[(st - 1) % len(loop_schedule)])
        loop_counts[k_loop] = loop_counts.get(k_loop, 0) + 1
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = _sample_mix_batch(primary_mm, hard_mm, batch_size=batch_size, seq_len=seq_len, hard_prob=hard_prob, rng=rng, vocab_size=vocab_size, device=device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = forward_core_v3(x, params, cfg, loop_steps=k_loop, use_grad_checkpoint=True)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1)) / float(grad_accum)
            if not torch.isfinite(loss):
                nan_steps += 1
                continue
            scaler.scale(loss).backward()
            step_loss += float(loss.detach().item())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(t_list, 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(step_loss)
        if st % 25 == 0 or st == steps:
            el = time.monotonic() - t0
            tps = (st * batch_size * seq_len * grad_accum) / max(1e-6, el)
            print(f"[{log_tag}] step={st}/{steps} k={k_loop} lr={lr:.2e} loss={step_loss:.4f} tok/s={tps:.0f} el={el:.1f}s", flush=True)

    flat_out = flatten_core_v3_state(params)
    del params, t_list, opt, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elapsed = round(time.monotonic() - t0, 2)
    return flat_out, {
        "tag": log_tag, "steps": steps, "tokens": steps * batch_size * seq_len * grad_accum,
        "first_loss": round(losses[0], 4) if losses else 0.0,
        "last_loss": round(losses[-1], 4) if losses else 0.0,
        "mean_last10_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4),
        "nan_steps": nan_steps, "loop_step_histogram": loop_counts, "wall_seconds": elapsed,
    }


def build_main_stage2_sft_shards(
    out_dir: Path,
    *,
    base_sft_dir: Path = REPO_ROOT / "artifacts" / "core_v3" / "stage2_sft_shards",
    hardcase_jsonl: Path = REPO_ROOT / "artifacts" / "core_v3_main" / "hardcase_flywheel" / "hardcases_merged.jsonl",
    eval_dir: Path = REPO_ROOT / "eval_data",
    extra_logic_per_shard: int = 800,
    extra_cli_per_shard: int = 400,
    extra_multibug_per_shard: int = 45,
    seed: int = 20261320,
) -> dict[str, Any]:
    """Build enriched 3-shard Core-v3-Main Stage-2 SFT corpus (0.0% 13-gram eval leakage)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_idx = build_eval_ngram_index(eval_dir, n=13)

    hard_rows: list[dict[str, Any]] = []
    if hardcase_jsonl.exists():
        for ln in hardcase_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                hard_rows.append(json.loads(ln))

    all_clean: list[dict[str, Any]] = []
    shard_counts: dict[str, int] = {}
    dropped_13g, dropped_sens = 0, 0
    for sid in (0, 1, 2):
        rng = random.Random(seed + sid * 1009)
        rows: list[dict[str, Any]] = []
        base_p = base_sft_dir / f"shard_{sid}.jsonl"
        if base_p.exists():
            for ln in base_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rows.append(json.loads(ln))
        # Inject hardcase flywheel records (2x upsampling for 8-15t Bash + 2-hop Ontology)
        for rep_i in range(2):
            for hr in hard_rows:
                if hr.get("category") != "pc_ui_16px_occluded_textline":
                    rows.append({"id": f"{hr['id']}_s{sid}_r{rep_i}", "category": hr["category"], "text": hr["text"]})
        rows.extend(gen_bilingual_logic_sft_samples(rng, extra_logic_per_shard, shard_id=sid + 10))
        rows.extend(gen_linux_cli_sft_samples(rng, extra_cli_per_shard, shard_id=sid + 10))
        rows.extend(gen_multibug_sandbox_trajectories(shard_id=sid + 10, count=extra_multibug_per_shard, seed=seed + 500))

        clean_shard: list[dict[str, Any]] = []
        for r in rows:
            txt = str(r.get("text", "")).strip()
            if not txt:
                continue
            if has_residual_sensitive(txt)[0]:
                dropped_sens += 1
                continue
            if is_contaminated_by_eval(txt, eval_idx)[0]:
                dropped_13g += 1
                continue
            clean_shard.append({"id": r.get("id", f"s{sid}_{len(clean_shard)}"), "category": r.get("category", "sft"), "text": txt})
        rng.shuffle(clean_shard)
        (out_dir / f"shard_{sid}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in clean_shard) + "\n", encoding="utf-8")
        shard_counts[f"shard_{sid}"] = len(clean_shard)
        all_clean.extend(clean_shard)

    val_src = base_sft_dir / "val.jsonl"
    val_rows = [json.loads(ln) for ln in val_src.read_text(encoding="utf-8").splitlines() if ln.strip()] if val_src.exists() else []
    rng_v = random.Random(seed + 9999)
    for r in gen_bilingual_logic_sft_samples(rng_v, 120, shard_id=99):
        if not has_residual_sensitive(r["text"])[0] and not is_contaminated_by_eval(r["text"], eval_idx)[0]:
            val_rows.append(r)
    (out_dir / "val.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val_rows) + "\n", encoding="utf-8")

    decontam = audit_corpus_decontamination(all_clean, eval_idx, text_key="text")
    man = {
        "ok": float(decontam["overlap_13gram_rate"]) == 0.0 and dropped_sens == 0,
        "shard_counts": shard_counts, "total_train_records": len(all_clean), "val_records": len(val_rows),
        "dropped_13gram": dropped_13g, "dropped_sensitive": dropped_sens,
        "decontamination": decontam, "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return man


def run_stage1_main_diloco(
    *,
    out_dir: Path = REPO_ROOT / "artifacts" / "core_v3_main" / "stage1_main_450m",
    open_shards_dir: Path = REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards",
    main_shards_dir: Path = REPO_ROOT / "artifacts" / "core_v3_main" / "pretrain_shards",
    sft_out_dir: Path = REPO_ROOT / "artifacts" / "core_v3_main" / "stage2_sft_shards",
    anchor_steps: int = 120,
    diloco_rounds: int = 2,
    worker_steps: int = 45,
    batch_size: int = 4,
    seq_len: int = 512,
    grad_accum: int = 8,
    max_lr: float = 6e-4,
    min_lr: float = 1e-4,
    seed: int = 20261302,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run 100% from-scratch Core-v3-Main (450M+Loop) Stage-1 3-shard zero-NCCL DiLoCo + K=1..3 Loop annealing."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    cfg = make_core_v3_config("main", vision_enabled=False)
    tok_json = open_shards_dir / "tokenizer.json"
    val_bin = open_shards_dir / "val.bin"

    # Build enriched 0%-leakage Stage-2 SFT shards immediately
    sft_man = json.loads((sft_out_dir / "manifest.json").read_text(encoding="utf-8")) if (sft_out_dir / "manifest.json").exists() else build_main_stage2_sft_shards(sft_out_dir)
    print(f"[Main-SFT-Pack] total={sft_man['total_train_records']} val={sft_man['val_records']} leak={sft_man['decontamination']['overlap_13gram_rate']}", flush=True)

    # 100% random initialization (0 external weights!)
    init_params = init_core_v3_params(cfg, seed=seed, include_hooks=False, dtype=torch.float32, device="cpu")
    base_flat = flatten_core_v3_state(init_params)
    init_sha = state_sha256_fast(base_flat)
    del init_params
    gc.collect()

    open_mms = [_load_uint16_mmap(open_shards_dir / f"shard_{i}.bin") for i in (0, 1, 2)]
    hard_mms = [_load_uint16_mmap(main_shards_dir / f"shard_{i}.bin") for i in (0, 1, 2)]

    # Initial probe eval on random weights
    p_eval = init_core_v3_params(cfg, seed=0, include_hooks=False, dtype=torch.float32, device=dev)
    apply_flat_state_to_core_v3(p_eval, base_flat)
    ev0 = evaluate_stage1_probes(p_eval, cfg, val_bin=val_bin, tokenizer_json=tok_json, device=device, seq_len=256, val_batches=8)
    del p_eval; gc.collect(); torch.cuda.empty_cache()
    print(f"[Stage1-Main INIT] sha={init_sha[:12]} val_loss={ev0['val_loss']:.4f} val_ppl={ev0['val_ppl']:.1f}", flush=True)

    set_leaf_compile_active(dev.type == "cuda")
    total_sched = anchor_steps + diloco_rounds * worker_steps
    # Phase 1A: Shared Cold-Start Basin Anchor (K=1)
    base_flat, anc_log = _train_local_worker(
        base_flat, cfg, open_mms[0], hard_mms[0],
        steps=anchor_steps, batch_size=batch_size, seq_len=seq_len, grad_accum=grad_accum,
        max_lr=max_lr, min_lr=min_lr, global_step_offset=0, total_schedule_steps=total_sched,
        loop_schedule=(1,), hard_prob=0.25, seed=seed + 11, device=dev, log_tag="Anchor",
    )

    # Phase 1B: 3-Shard Zero-NCCL DiLoCo with final-round K=1..3 Loop Annealing
    outer_mom = init_outer_nesterov_state(base_flat)
    round_logs: list[dict[str, Any]] = []
    for rd in range(diloco_rounds):
        loop_sched = (1, 2, 3, 2, 1) if rd == (diloco_rounds - 1) else (1, 2)
        w_states, w_logs = [], []
        for sid in (0, 1, 2):
            ws, wl = _train_local_worker(
                base_flat, cfg, open_mms[sid], hard_mms[sid],
                steps=worker_steps, batch_size=batch_size, seq_len=seq_len, grad_accum=grad_accum,
                max_lr=max_lr, min_lr=min_lr, global_step_offset=anchor_steps + rd * worker_steps,
                total_schedule_steps=total_sched, loop_schedule=loop_sched, hard_prob=0.35,
                seed=seed + 1000 * (rd + 1) + sid * 37, device=dev, log_tag=f"DiLoCo-R{rd}-S{sid}",
            )
            w_states.append(ws); w_logs.append(wl)
        base_flat, outer_mom, m_info = diloco_outer_merge(base_flat, w_states, outer_mom, outer_lr=0.7, nesterov_mu=0.5)
        del w_states; gc.collect()
        round_logs.append({"round": rd, "loop_schedule": list(loop_sched), "workers": w_logs, "merge": m_info})
        print(f"[DiLoCo-R{rd} MERGE] pseudo_grad_l2={m_info['pseudo_grad_l2']:.4f} sha={state_sha256_fast(base_flat)[:12]}", flush=True)

    set_leaf_compile_active(False)
    p_eval = init_core_v3_params(cfg, seed=0, include_hooks=False, dtype=torch.float32, device=dev)
    apply_flat_state_to_core_v3(p_eval, base_flat)
    ev_end = evaluate_stage1_probes(p_eval, cfg, val_bin=val_bin, tokenizer_json=tok_json, device=device, seq_len=256, val_batches=8)
    del p_eval; gc.collect(); torch.cuda.empty_cache()

    final_sha = state_sha256_fast(base_flat)
    total_toks = anc_log["tokens"] + sum(w["tokens"] for rl in round_logs for w in rl["workers"])
    nan_tot = anc_log["nan_steps"] + sum(w["nan_steps"] for rl in round_logs for w in rl["workers"])
    ckpt_path = out_dir / "latest.pt"
    tmp_p = ckpt_path.with_suffix(".pt.tmp")
    torch.save({"model": {k: v.to(torch.bfloat16) for k, v in base_flat.items()}, "meta": {"stage": "stage1_main_diloco", "tier": "main", "external_weights_loaded": False, "zero_nccl_3shard": True, "loop_k1_k2_k3_trained": True, "init_sha256": init_sha[:16], "final_sha256": final_sha[:16], "tokens_seen": total_toks, "nan_steps": nan_tot}}, tmp_p)
    tmp_p.replace(ckpt_path)

    rep = {
        "ok": (nan_tot == 0 and float(ev_end["val_loss"]) < float(ev0["val_loss"])),
        "tier": "main", "external_weights_loaded": False, "zero_nccl_3shard_diloco": True,
        "loop_k1_k2_k3_trained": True, "text_params": count_core_v3_params(cfg)["text_backbone_params"],
        "init_sha256": init_sha[:16], "final_sha256": final_sha[:16], "tokens_seen": total_toks,
        "nan_steps": nan_tot, "eval_init": ev0, "eval_final": ev_end,
        "anchor_log": anc_log, "diloco_rounds": round_logs, "sft_pack_manifest": sft_man,
        "ckpt_path": str(ckpt_path), "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "stage1_diloco_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"ok": rep["ok"], "val_loss_init": ev0["val_loss"], "val_loss_final": ev_end["val_loss"], "val_ppl_final": ev_end["val_ppl"], "tokens_seen": total_toks, "wall_s": rep["wall_seconds"]}, indent=2), flush=True)
    return rep


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="13-2 Core-v3-Main (450M+Loop) from-scratch 3-shard DiLoCo Stage-1 trainer.")
    ap.add_argument("--anchor-steps", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--worker-steps", type=int, default=45)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    rep = run_stage1_main_diloco(anchor_steps=args.anchor_steps, diloco_rounds=args.rounds, worker_steps=args.worker_steps, device=args.device)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
