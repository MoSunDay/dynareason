#!/usr/bin/env python3
"""Pure-functional Stage-2 multimodal alignment: ViT merger warmup + joint alignment w/ text replay (0 class)."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.backbone.model import forward_core_v2  # noqa: E402
from dynareason_v2.backbone.train_pretrain import (  # noqa: E402
    allreduce_grads_if_ddp,
    collect_trainable_tensors,
    compute_causal_lm_loss,
    compute_wsd_lr,
    init_ddp_context,
    load_tokenized_jsonl,
    load_training_checkpoint,
    make_padded_batch,
    resolve_amp_dtype,
    save_training_checkpoint,
)


def load_multimodal_samples(
    stage2_jsonl: Path | str,
    patch_npz_path: Path | str,
    tokenizer_path: Path | str,
    *,
    max_seq_len: int = 256,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Load multimodal samples (with ViT patch arrays) and pure-text replay sequences from stage2 JSONL."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    npz = np.load(str(patch_npz_path))
    mm_samples: list[dict[str, Any]] = []
    text_samples: list[list[int]] = []

    for ln in Path(stage2_jsonl).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        ids = [int(x) for x in tok.encode(str(rec["text"])).ids[:max_seq_len]]
        if len(ids) < 4:
            continue
        rec_id = str(rec.get("id", ""))
        if "image_meta" in rec and rec_id in npz:
            meta = rec["image_meta"]
            img_pad_id = int(tok.token_to_id("<image_pad>"))
            if ids.count(img_pad_id) != int(meta["n_vision_tokens"]):
                continue
            mm_samples.append({
                "id": rec_id,
                "ids": ids,
                "patches": torch.from_numpy(npz[rec_id].astype(np.float32)),
                "grid_h": int(meta["grid_h"]),
                "grid_w": int(meta["grid_w"]),
            })
        else:
            text_samples.append(ids)
    return mm_samples, text_samples


def _eval_text_val_loss(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    seqs: Sequence[Sequence[int]],
    device: torch.device,
) -> float:
    if not seqs:
        return 0.0
    with torch.no_grad():
        ids = make_padded_batch(seqs[: min(8, len(seqs))], pad_id=0, device=device)
        out = forward_core_v2(ids, params, cfg, onto_bank=None, loop_steps=1)
        return float(compute_causal_lm_loss(out["logits"], ids, ignore_index=0).item())


def _eval_mm_val_loss(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
    device: torch.device,
) -> float:
    if not samples:
        return 0.0
    losses: list[float] = []
    with torch.no_grad():
        for s in samples[: min(6, len(samples))]:
            ids = torch.tensor([s["ids"]], dtype=torch.long, device=device)
            out = forward_core_v2(
                ids, params, cfg,
                pixel_values=s["patches"].to(device=device),
                grid_h=s["grid_h"], grid_w=s["grid_w"],
                onto_bank=None, loop_steps=1,
            )
            losses.append(float(compute_causal_lm_loss(out["logits"], ids, ignore_index=0).item()))
    return sum(losses) / max(1, len(losses))


def run_stage2_multimodal_align(
    *,
    stage1_ckpt: Path | str,
    stage2_jsonl: Path | str,
    patch_npz_path: Path | str,
    text_replay_jsonl: Path | str,
    tokenizer_path: Path | str,
    out_dir: Path | str,
    warmup_steps: int = 20,
    joint_steps: int = 30,
    warmup_lr: float = 1e-3,
    joint_lr: float = 2e-4,
    replay_ratio: float = 0.35,
    precision: str = "bf16",
    seed: int = 20260604,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Run Stage-2: Phase 2A ViT merger warmup -> Phase 2B joint multimodal + text replay alignment."""
    t0 = time.monotonic()
    ddp = init_ddp_context()
    dev = torch.device(device_override) if device_override else ddp["device"]
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + ddp["rank"])
    torch.manual_seed(seed + ddp["rank"])

    ck = load_training_checkpoint(stage1_ckpt, dev)
    cfg, params = ck["cfg"], ck["params"]
    if params.get("vision") is None:
        raise ValueError("Stage-1 checkpoint has no vision parameters; cannot run Stage-2 multimodal alignment.")

    mm_samples, stage2_txt = load_multimodal_samples(stage2_jsonl, patch_npz_path, tokenizer_path)
    if not mm_samples:
        raise ValueError(f"No valid multimodal samples matched {patch_npz_path}")
    replay_seqs = load_tokenized_jsonl(text_replay_jsonl, tokenizer_path, max_seq_len=192, max_records=128) + stage2_txt
    val_text_seqs = replay_seqs[: min(8, len(replay_seqs))]

    amp_dtype = resolve_amp_dtype(precision, dev)
    text_loss_before = _eval_text_val_loss(params, cfg, val_text_seqs, dev)
    mm_loss_before = _eval_mm_val_loss(params, cfg, mm_samples, dev)
    nan_events = 0
    warmup_losses: list[float] = []
    joint_losses: list[float] = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Phase 2A: Vision merger/connector warmup (text backbone strictly frozen)
    merger_tensors = collect_trainable_tensors(params, include_text=False, include_vision=True, vision_merger_only=True, include_hooks=False)
    opt_w = torch.optim.AdamW(merger_tensors, lr=warmup_lr, betas=(0.9, 0.95), weight_decay=0.01)
    for step in range(int(warmup_steps)):
        lr = compute_wsd_lr(step, max(1, int(warmup_steps)), max_lr=warmup_lr, min_lr=warmup_lr * 0.2)
        for pg in opt_w.param_groups:
            pg["lr"] = lr
        opt_w.zero_grad(set_to_none=True)
        s = mm_samples[rng.randrange(len(mm_samples))]
        ids = torch.tensor([s["ids"]], dtype=torch.long, device=dev)
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else torch.amp.autocast("cpu", enabled=False)
        with ctx:
            out = forward_core_v2(ids, params, cfg, pixel_values=s["patches"].to(device=dev), grid_h=s["grid_h"], grid_w=s["grid_w"], use_grad_checkpoint=True)
            loss = compute_causal_lm_loss(out["logits"], ids, ignore_index=0)
        if not bool(torch.isfinite(loss).item()):
            nan_events += 1
            continue
        loss.backward()
        allreduce_grads_if_ddp(merger_tensors, ddp)
        torch.nn.utils.clip_grad_norm_(merger_tensors, max_norm=1.0)
        opt_w.step()
        warmup_losses.append(round(float(loss.item()), 5))

    # Phase 2B: Joint lightweight multimodal + pure-text replay alignment
    joint_tensors = collect_trainable_tensors(params, include_text=True, include_vision=True, vision_merger_only=False, include_hooks=False)
    opt_j = torch.optim.AdamW(joint_tensors, lr=joint_lr, betas=(0.9, 0.95), weight_decay=0.02)
    for step in range(int(joint_steps)):
        lr = compute_wsd_lr(step, max(1, int(joint_steps)), max_lr=joint_lr, min_lr=joint_lr * 0.1)
        for pg in opt_j.param_groups:
            pg["lr"] = lr
        opt_j.zero_grad(set_to_none=True)
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else torch.amp.autocast("cpu", enabled=False)
        with ctx:
            s = mm_samples[rng.randrange(len(mm_samples))]
            mm_ids = torch.tensor([s["ids"]], dtype=torch.long, device=dev)
            mm_out = forward_core_v2(mm_ids, params, cfg, pixel_values=s["patches"].to(device=dev), grid_h=s["grid_h"], grid_w=s["grid_w"], use_grad_checkpoint=True)
            loss_mm = compute_causal_lm_loss(mm_out["logits"], mm_ids, ignore_index=0)

            rep_batch = [replay_seqs[rng.randrange(len(replay_seqs))] for _ in range(2)]
            rep_ids = make_padded_batch(rep_batch, pad_id=0, device=dev)
            rep_out = forward_core_v2(rep_ids, params, cfg, use_grad_checkpoint=True)
            loss_txt = compute_causal_lm_loss(rep_out["logits"], rep_ids, ignore_index=0)
            total_loss = (1.0 - float(replay_ratio)) * loss_mm + float(replay_ratio) * loss_txt

        if not bool(torch.isfinite(total_loss).item()):
            nan_events += 1
            continue
        total_loss.backward()
        allreduce_grads_if_ddp(joint_tensors, ddp)
        torch.nn.utils.clip_grad_norm_(joint_tensors, max_norm=1.0)
        opt_j.step()
        joint_losses.append(round(float(total_loss.item()), 5))

    text_loss_after = _eval_text_val_loss(params, cfg, val_text_seqs, dev)
    mm_loss_after = _eval_mm_val_loss(params, cfg, mm_samples, dev)
    peak_vram_mib = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 2) if dev.type == "cuda" else 0.0

    metrics = {
        "stage": "stage2_multimodal_align",
        "device": str(dev),
        "precision": precision,
        "mm_sample_count": len(mm_samples),
        "warmup_steps": int(warmup_steps),
        "joint_steps": int(joint_steps),
        "merger_trainable_tensors": len(merger_tensors),
        "mm_loss_before": round(mm_loss_before, 5),
        "mm_loss_after": round(mm_loss_after, 5),
        "text_val_loss_before": round(text_loss_before, 5),
        "text_val_loss_after": round(text_loss_after, 5),
        "text_val_ppl_before": round(math.exp(min(20.0, text_loss_before)), 3),
        "text_val_ppl_after": round(math.exp(min(20.0, text_loss_after)), 3),
        "warmup_final_loss": warmup_losses[-1] if warmup_losses else None,
        "joint_final_loss": joint_losses[-1] if joint_losses else None,
        "nan_events": nan_events,
        "peak_vram_mib": peak_vram_mib,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    ckpt_p = odir / "stage2_ckpt.pt"
    if ddp["rank"] == 0:
        save_training_checkpoint(ckpt_p, params=params, cfg=cfg, optimizer=opt_j, step=int(warmup_steps + joint_steps), stage="stage2_multimodal_align", metrics=metrics)
        (odir / "stage2_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    metrics["checkpoint_path"] = str(ckpt_p.resolve())
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 DynaReason-Core-v2 Multimodal Alignment.")
    ap.add_argument("--stage1-ckpt", default=str(REPO_ROOT / "artifacts" / "core_v2" / "checkpoints" / "stage1_ckpt.pt"))
    ap.add_argument("--stage2-jsonl", default=str(REPO_ROOT / "artifacts" / "core_v2" / "corpus" / "stage2_multimodal.jsonl"))
    ap.add_argument("--patch-npz", default=str(REPO_ROOT / "artifacts" / "core_v2" / "corpus" / "multimodal" / "mm_patches_f16.npz"))
    ap.add_argument("--text-replay", default=str(REPO_ROOT / "artifacts" / "core_v2" / "corpus" / "stage1_pretrain.jsonl"))
    ap.add_argument("--tokenizer", default=str(REPO_ROOT / "artifacts" / "core_v2" / "tokenizer" / "tokenizer.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "checkpoints"))
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--joint-steps", type=int, default=30)
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    args = ap.parse_args()
    res = run_stage2_multimodal_align(
        stage1_ckpt=args.stage1_ckpt, stage2_jsonl=args.stage2_jsonl, patch_npz_path=args.patch_npz,
        text_replay_jsonl=args.text_replay, tokenizer_path=args.tokenizer, out_dir=args.out_dir,
        warmup_steps=args.warmup_steps, joint_steps=args.joint_steps, precision=args.precision,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
