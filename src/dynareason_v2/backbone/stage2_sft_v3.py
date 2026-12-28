#!/usr/bin/env python3
"""Pure-functional Stage-2 progressive multi-turn SFT trainer with assistant-only -100 masking & 3xV100 DiLoCo H=200 (0 class)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dynareason_v2.backbone.core_v3_loop import count_core_v3_params, forward_core_v3, init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3, diloco_outer_merge, flatten_core_v3_state, state_sha256_fast
from dynareason_v2.backbone.stage1_proto_runner import set_leaf_compile_active
from dynareason_v2.data_pipeline.stage2_sft_corpus import encode_chatml_assistant_only_labels

REPO_ROOT = Path(__file__).resolve().parents[3]
_BUCKETS: tuple[tuple[int, int], ...] = ((256, 8), (512, 6), (1024, 3), (1536, 2))


def _bucket_for_len(seq_len: int, max_seq_len: int) -> tuple[int, int]:
    capped = min(seq_len, max_seq_len)
    for blen, bsz in _BUCKETS:
        if capped <= blen:
            return min(blen, max_seq_len), bsz
    return max_seq_len, 2


def load_encoded_sft_records(
    jsonl_paths: Sequence[Path], tok: Tokenizer, *, max_seq_len: int = 1536, vocab_size: int = 32768,
) -> list[dict[str, Any]]:
    """Load JSONL SFT records and encode with strict assistant-only -100 loss masking."""
    encoded: list[dict[str, Any]] = []
    for jp in jsonl_paths:
        if not jp.exists():
            continue
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            enc = encode_chatml_assistant_only_labels(str(row["text"]), tok, max_len=max_seq_len, vocab_size=vocab_size)
            if enc["assistant_tokens"] < 2 or len(enc["input_ids"]) < 4:
                continue
            assert enc["tool_response_unmasked_tokens"] == 0, f"Tool response unmasked in {row.get('id')}"
            encoded.append({
                "id": str(row.get("id", "")), "source": str(row.get("source", "")),
                "num_turns": int(row.get("num_turns", 1)), "input_ids": enc["input_ids"],
                "labels": enc["labels"], "assistant_tokens": enc["assistant_tokens"],
            })
    return encoded


def _build_bucketed_batches(
    records: Sequence[Mapping[str, Any]], *, max_seq_len: int, rng: random.Random, max_turns_filter: int | None = None,
) -> list[tuple[int, list[Mapping[str, Any]]]]:
    by_b: dict[int, list[Mapping[str, Any]]] = {}
    bsz_map: dict[int, int] = {}
    for rec in records:
        if max_turns_filter is not None and int(rec["num_turns"]) > max_turns_filter:
            continue
        blen, bsz = _bucket_for_len(len(rec["input_ids"]), max_seq_len)
        by_b.setdefault(blen, []).append(rec)
        bsz_map[blen] = bsz
    batches: list[tuple[int, list[Mapping[str, Any]]]] = []
    for blen, items in by_b.items():
        rng.shuffle(items)
        bsz = bsz_map[blen]
        for i in range(0, len(items), bsz):
            if items[i : i + bsz]:
                batches.append((blen, items[i : i + bsz]))
    rng.shuffle(batches)
    return batches


def _collate_masked_batch(items: Sequence[Mapping[str, Any]], *, pad_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(items)
    x = torch.zeros((bsz, pad_len), dtype=torch.long)
    y = torch.full((bsz, pad_len), -100, dtype=torch.long)
    for bi, rec in enumerate(items):
        ids, lbs = rec["input_ids"][:pad_len], rec["labels"][:pad_len]
        L = len(ids)
        if L >= 2:
            x[bi, :L] = torch.tensor(ids, dtype=torch.long)
            y[bi, : L - 1] = torch.tensor(lbs[1:L], dtype=torch.long)
    return x.to(device=device, non_blocking=True), y.to(device=device, non_blocking=True)


def evaluate_masked_val_loss(
    params: Mapping[str, Any], cfg: Mapping[str, Any], val_records: Sequence[Mapping[str, Any]], *, max_seq_len: int, device: torch.device,
) -> dict[str, float]:
    """Compute assistant-only validation loss and perplexity on held-out Stage-2 SFT val split."""
    if not val_records:
        return {"val_loss": 0.0, "val_ppl": 1.0, "val_asst_tokens": 0}
    tot_nll, tot_toks = 0.0, 0
    for blen, chunk in _build_bucketed_batches(val_records, max_seq_len=max_seq_len, rng=random.Random(0)):
        x, y = _collate_masked_batch(chunk, pad_len=blen, device=device)
        vt = int((y != -100).sum().item())
        if vt == 0:
            continue
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = forward_core_v3(x, params, cfg, loop_steps=1)["logits"]
            nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100, reduction="sum")
        tot_nll += float(nll.item())
        tot_toks += vt
    ml = tot_nll / max(1, tot_toks)
    return {"val_loss": round(ml, 6), "val_ppl": round(math.exp(min(ml, 20.0)), 4), "val_asst_tokens": tot_toks}


def _collect_trainable_tensors(params: Mapping[str, Any], *, freeze_embed: bool = False) -> list[torch.Tensor]:
    ts = ([params["norm.weight"]] if freeze_embed else [params["embed_tokens.weight"], params["norm.weight"]]) + [v for lw in params["layers"] for v in lw.values()]
    if freeze_embed:
        params["embed_tokens.weight"].requires_grad_(False)
    for t in ts:
        t.requires_grad_(True)
    return ts


def _move_params(params: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    params["embed_tokens.weight"] = params["embed_tokens.weight"].to(dev)
    params["norm.weight"] = params["norm.weight"].to(dev)
    params["layers"] = [{kk: vv.to(dev) for kk, vv in lw.items()} for lw in params["layers"]]
    return params


def _cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _train_inner_steps(
    params: Mapping[str, Any], cfg: Mapping[str, Any], batches: Sequence[tuple[int, list[Mapping[str, Any]]]], *,
    optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler, trainable: Sequence[torch.Tensor], device: torch.device,
    grad_accum: int, step_start: int, total_opt_steps: int, max_lr: float, min_lr: float, warmup_steps: int,
    log_every: int = 25, max_opt_steps: int | None = None, tag: str = "S2",
) -> dict[str, Any]:
    opt_step, nan_steps, overflow_skips, asst_tokens, accum_loss, micro = step_start, 0, 0, 0, 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for blen, chunk in batches:
        if max_opt_steps is not None and (opt_step - step_start) >= max_opt_steps:
            break
        x, y = _collate_masked_batch(chunk, pad_len=blen, device=device)
        vt = int((y != -100).sum().item())
        if vt == 0:
            continue
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = forward_core_v3(x, params, cfg, loop_steps=1, use_grad_checkpoint=(cfg["tier"] == "main"))["logits"]
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100) / float(grad_accum)
        if not torch.isfinite(loss):
            nan_steps += 1
            optimizer.zero_grad(set_to_none=True)
            micro = 0
            continue
        scaler.scale(loss).backward()
        accum_loss += float(loss.item())
        asst_tokens += vt
        micro += 1
        if micro >= grad_accum:
            lr = _cosine_lr(opt_step, total_opt_steps, max_lr, min_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            scaler.unscale_(optimizer)
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            if math.isnan(gnorm):
                nan_steps += 1
            elif math.isfinite(gnorm):
                scaler.step(optimizer)
            else:
                overflow_skips += 1
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            if opt_step % log_every == 0 or opt_step == total_opt_steps:
                vram = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
                print(f"[{tag} STEP {opt_step:4d}/{total_opt_steps}] loss={accum_loss:.4f} | gnorm={gnorm:.2f} | lr={lr:.2e} | asst={asst_tokens/1e3:.1f}K | VRAM={vram:.2f}GB", flush=True)
            accum_loss, micro = 0.0, 0
    return {"opt_step": opt_step, "nan_steps": nan_steps, "overflow_skips": overflow_skips, "asst_tokens": asst_tokens}


def _diloco_gpu_worker(job: tuple[int, str, str, str, str, str, int, int, int, float, float, int | None, int, bool]) -> dict[str, Any]:
    """Independent zero-NCCL worker process pinned to one GPU (cuda:wid) running H inner SFT steps."""
    wid, gpu_str, tier, base_pt, shard_jsonl, tok_json, grad_accum, max_seq_len, max_opt, max_lr, min_lr, max_t, seed, use_cmp = job
    dev = torch.device(gpu_str)
    cfg = make_core_v3_config(tier, vision_enabled=False)
    tok = Tokenizer.from_file(tok_json)
    params = init_core_v3_params(cfg, seed=0, dtype=torch.float32)
    apply_flat_state_to_core_v3(params, torch.load(base_pt, map_location="cpu", weights_only=True))
    _move_params(params, dev)
    if use_cmp and dev.type == "cuda":
        set_leaf_compile_active(True)
    recs = load_encoded_sft_records([Path(shard_jsonl)], tok, max_seq_len=max_seq_len, vocab_size=int(cfg["vocab_size"]))
    trainable = _collect_trainable_tensors(params)
    opt = torch.optim.AdamW(trainable, lr=max_lr, betas=(0.9, 0.95), weight_decay=0.02, fused=(dev.type == "cuda"))
    scaler = torch.amp.GradScaler(dev.type, init_scale=32.0, growth_interval=2000, enabled=(dev.type == "cuda"))
    base_b = _build_bucketed_batches(recs, max_seq_len=max_seq_len, rng=random.Random(seed), max_turns_filter=max_t)
    full_b = list(base_b)
    while len(full_b) < max_opt * grad_accum and base_b:
        full_b.extend(_build_bucketed_batches(recs, max_seq_len=max_seq_len, rng=random.Random(seed + len(full_b)), max_turns_filter=max_t))
    res = _train_inner_steps(
        params, cfg, full_b, optimizer=opt, scaler=scaler, trainable=trainable, device=dev,
        grad_accum=grad_accum, step_start=0, total_opt_steps=max_opt,
        max_lr=max_lr, min_lr=min_lr, warmup_steps=max(4, max_opt // 12), max_opt_steps=max_opt, tag=f"W{wid}@{gpu_str}",
    )
    out_pt = str(Path(base_pt).with_name(f"worker_{wid}.pt"))
    torch.save(flatten_core_v3_state(params), out_pt)
    return {"worker_id": wid, "out_pt": out_pt, **res}


def run_stage2_sft_annealing(
    *, stage1_ckpt: Path, shards_dir: Path, tokenizer_json: Path, out_dir: Path,
    tier: str = "fast", epochs: int = 2, grad_accum: int = 2, max_seq_len: int = 1536,
    max_lr: float = 1.0e-4, min_lr: float = 1.0e-5, diloco_workers: int = 1, outer_every_steps: int = 200,
    device: str = "cuda:0", seed: int = 20261002, use_leaf_compile: bool = True, freeze_embed: bool = False,
) -> dict[str, Any]:
    """Run Stage-2 progressive multi-turn SFT annealing (1-GPU or parallel 3xV100 zero-NCCL DiLoCo H=200)."""
    t0 = time.perf_counter()
    dev = torch.device(device)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer_json))
    cfg = make_core_v3_config(tier, vision_enabled=False)
    v_sz = int(cfg["vocab_size"])

    ckpt = torch.load(stage1_ckpt, map_location="cpu", weights_only=False)
    init_state = ckpt.get("model", ckpt.get("model_state"))
    stage1_sha = state_sha256_fast(init_state)
    val_records = load_encoded_sft_records([shards_dir / "val.jsonl"], tok, max_seq_len=max_seq_len, vocab_size=v_sz)

    params = init_core_v3_params(cfg, seed=0, dtype=torch.float32)
    apply_flat_state_to_core_v3(params, init_state)
    _move_params(params, dev)
    set_leaf_compile_active(False)
    init_val = evaluate_masked_val_loss(params, cfg, val_records, max_seq_len=max_seq_len, device=dev)
    print(f"[S2 INIT] stage1={stage1_sha[:12]} | workers={diloco_workers} H={outer_every_steps} | val_loss={init_val['val_loss']} val_ppl={init_val['val_ppl']}", flush=True)

    epoch_plans = [5 if ep == 0 and epochs >= 2 else None for ep in range(epochs)]
    curve: list[dict[str, Any]] = [{"epoch": 0, "opt_step": 0, **init_val}]
    total_nan, total_overflow, total_asst_toks, opt_step = 0, 0, 0, 0
    best_val_loss = float(init_val["val_loss"])
    best_state = {k: v.detach().cpu().clone() for k, v in init_state.items()}
    merge_history: list[dict[str, Any]] = []

    if diloco_workers <= 1:
        all_train = load_encoded_sft_records([shards_dir / f"shard_{i}.jsonl" for i in range(3)], tok, max_seq_len=max_seq_len, vocab_size=v_sz)
        rng = random.Random(seed)
        total_opt = max(1, sum(len(_build_bucketed_batches(all_train, max_seq_len=max_seq_len, rng=random.Random(seed + i), max_turns_filter=mf)) for i, mf in enumerate(epoch_plans)) // grad_accum)
        if use_leaf_compile and dev.type == "cuda":
            set_leaf_compile_active(True)
        trainable = _collect_trainable_tensors(params, freeze_embed=freeze_embed)
        opt = torch.optim.AdamW(trainable, lr=max_lr, betas=(0.9, 0.95), weight_decay=0.02, fused=(dev.type == "cuda"))
        scaler = torch.amp.GradScaler(dev.type, init_scale=32.0, growth_interval=2000, enabled=(dev.type == "cuda"))
        for ep, max_t in enumerate(epoch_plans, start=1):
            res = _train_inner_steps(
                params, cfg, _build_bucketed_batches(all_train, max_seq_len=max_seq_len, rng=rng, max_turns_filter=max_t),
                optimizer=opt, scaler=scaler, trainable=trainable, device=dev, grad_accum=grad_accum,
                step_start=opt_step, total_opt_steps=total_opt, max_lr=max_lr, min_lr=min_lr, warmup_steps=max(5, int(total_opt * 0.08)),
            )
            opt_step, total_nan, total_overflow, total_asst_toks = res["opt_step"], total_nan + res["nan_steps"], total_overflow + res["overflow_skips"], total_asst_toks + res["asst_tokens"]
            set_leaf_compile_active(False)
            ev = evaluate_masked_val_loss(params, cfg, val_records, max_seq_len=max_seq_len, device=dev)
            if ev["val_loss"] < best_val_loss:
                best_val_loss, best_state = float(ev["val_loss"]), flatten_core_v3_state(params)
            if use_leaf_compile and dev.type == "cuda":
                set_leaf_compile_active(True)
            curve.append({"epoch": ep, "opt_step": opt_step, "max_turns_filter": max_t, **ev})
            print(f"  >>> [S2 EPOCH {ep}/{epochs}] step={opt_step} val_loss={ev['val_loss']} val_ppl={ev['val_ppl']}", flush=True)
    else:
        n_gpus = torch.cuda.device_count() if dev.type == "cuda" else 0
        global_state = {k: v.detach().cpu().clone() for k, v in init_state.items()}
        momentum_buf: dict[str, torch.Tensor] | None = None
        base_pt = out_dir / "_diloco_base.pt"
        del params
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        for ep, max_t in enumerate(epoch_plans, start=1):
            torch.save(global_state, base_pt)
            ep_lr = max_lr * (0.7 ** (ep - 1))
            jobs = [
                (wid, f"cuda:{wid}" if n_gpus >= diloco_workers else device, tier, str(base_pt),
                 str(shards_dir / f"shard_{wid % 3}.jsonl"), str(tokenizer_json), grad_accum, max_seq_len,
                 outer_every_steps, ep_lr, min_lr, max_t, seed + ep * 97 + wid * 13, use_leaf_compile)
                for wid in range(diloco_workers)
            ]
            if n_gpus >= diloco_workers:
                with ProcessPoolExecutor(max_workers=diloco_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                    w_results = list(pool.map(_diloco_gpu_worker, jobs))
            else:
                w_results = [_diloco_gpu_worker(j) for j in jobs]
            w_states = [torch.load(r["out_pt"], map_location="cpu", weights_only=True) for r in w_results]
            for r in w_results:
                total_nan += r["nan_steps"]
                total_overflow += r["overflow_skips"]
                total_asst_toks += r["asst_tokens"]
                opt_step += r["opt_step"]
            global_state, momentum_buf, m_stats = diloco_outer_merge(global_state, w_states, outer_momentum=momentum_buf, outer_lr=0.7, nesterov_mu=0.9)
            merge_history.append({"round": ep, **m_stats})
            ev_p = _move_params(init_core_v3_params(cfg, seed=0, dtype=torch.float32), dev)
            apply_flat_state_to_core_v3(ev_p, global_state)
            ev = evaluate_masked_val_loss(ev_p, cfg, val_records, max_seq_len=max_seq_len, device=dev)
            del ev_p
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            if ev["val_loss"] < best_val_loss:
                best_val_loss, best_state = float(ev["val_loss"]), {k: v.clone() for k, v in global_state.items()}
            curve.append({"epoch": ep, "opt_step": opt_step, "diloco_workers": diloco_workers, "max_turns_filter": max_t, **ev})
            print(f"  >>> [S2 DiLoCo ROUND {ep}/{epochs}] workers={diloco_workers} H={outer_every_steps} merge={m_stats.get('merge_wall_seconds')}s val_loss={ev['val_loss']} val_ppl={ev['val_ppl']}", flush=True)

    set_leaf_compile_active(False)
    final_sha = state_sha256_fast(best_state)
    ckpt_out, tmp_p = out_dir / "latest.pt", out_dir / "latest.pt.tmp"
    torch.save({
        "model": best_state,
        "meta": {
            "stage": "stage2_sft", "tier": tier, "stage1_sha256": stage1_sha, "stage2_sha256": final_sha,
            "diloco_workers": diloco_workers, "outer_every_steps": outer_every_steps, "opt_steps": opt_step,
            "nan_steps": total_nan, "overflow_skips": total_overflow, "assistant_tokens_seen": total_asst_toks,
            "best_val_loss": round(best_val_loss, 6), "curve": curve,
        },
    }, tmp_p)
    tmp_p.replace(ckpt_out)
    summary = {
        "ok": total_nan == 0 and best_val_loss < float(curve[0]["val_loss"]),
        "tier": tier, "text_params": count_core_v3_params(cfg)["text_backbone_params"],
        "stage1_ckpt": str(stage1_ckpt), "stage2_ckpt": str(ckpt_out),
        "stage1_sha256_prefix": stage1_sha[:16], "stage2_sha256_prefix": final_sha[:16],
        "diloco_workers": diloco_workers, "outer_every_steps": outer_every_steps,
        "epochs": epochs, "opt_steps": opt_step, "assistant_tokens_seen": total_asst_toks,
        "nan_steps": total_nan, "overflow_skips": total_overflow,
        "initial_val_ppl": curve[0]["val_ppl"], "best_val_ppl": round(math.exp(min(best_val_loss, 20.0)), 4),
        "final_val_ppl": curve[-1]["val_ppl"], "merge_history": merge_history, "curve": curve,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Core-v3-Fast Stage-2 progressive multi-turn SFT annealing.")
    ap.add_argument("--stage1-ckpt", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage1_proto_350m/latest.pt")
    ap.add_argument("--shards-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage2_sft_shards")
    ap.add_argument("--tokenizer-json", type=Path, default=REPO_ROOT / "artifacts/core_v3/open_qwen_shards/tokenizer.json")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage2_sft_350m")
    ap.add_argument("--tier", default="fast")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-seq-len", type=int, default=1536)
    ap.add_argument("--max-lr", type=float, default=1.0e-4)
    ap.add_argument("--min-lr", type=float, default=1.0e-5)
    ap.add_argument("--diloco-workers", type=int, default=1)
    ap.add_argument("--outer-every-steps", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--no-compile", action="store_true")
    args = ap.parse_args(argv)
    rep = run_stage2_sft_annealing(
        stage1_ckpt=args.stage1_ckpt, shards_dir=args.shards_dir, tokenizer_json=args.tokenizer_json,
        out_dir=args.out_dir, tier=args.tier, epochs=args.epochs, grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len, max_lr=args.max_lr, min_lr=args.min_lr,
        diloco_workers=args.diloco_workers, outer_every_steps=args.outer_every_steps,
        device=args.device, use_leaf_compile=(not args.no_compile),
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
