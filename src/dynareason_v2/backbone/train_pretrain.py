#!/usr/bin/env python3
"""Pure-functional Stage-1 DynaReason-Core-v2 pretrainer: DDP, BF16/FP16 AMP, WSD LR, resume & spike guard (0 class)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.backbone.config import (  # noqa: E402
    count_core_v2_params,
    make_core_v2_config,
    make_core_v2_tiny_config,
)
from dynareason_v2.backbone.model import forward_core_v2, init_core_v2_params  # noqa: E402


def make_core_v2_profile_config(profile: str = "compact") -> dict[str, Any]:
    """Return full (772.6M), compact (~46.8M, <=2GB VRAM), or tiny (4.55M) ORLM-compatible Core-v2 config."""
    if profile == "full":
        return make_core_v2_config()
    if profile == "tiny":
        c = make_core_v2_tiny_config(); c["vocab_size"] = 40960; return c
    if profile == "compact":
        return make_core_v2_config(
            vocab_size=40960, hidden_size=512, intermediate_size=1536, num_hidden_layers=8,
            num_attention_heads=4, num_key_value_heads=1, head_dim=256, full_attention_interval=4,
            linear_num_key_heads=4, linear_num_value_heads=8, linear_key_head_dim=128, linear_value_head_dim=128,
            hook_layers=(4, 7), loop_start=6, loop_end=8,
            vis_depth=4, vis_hidden_size=256, vis_num_heads=4, vis_intermediate_size=1024, vis_num_position_embeddings=256,
        )
    raise ValueError(f"Unknown Core-v2 profile: {profile}")


def compute_wsd_lr(
    step: int,
    total_steps: int,
    *,
    max_lr: float = 3e-4,
    min_lr: float = 3e-5,
    warmup_ratio: float = 0.1,
    decay_ratio: float = 0.2,
) -> float:
    """Warmup-Stable-Decay (WSD) learning rate schedule."""
    tot = max(1, int(total_steps))
    w_steps = max(1, int(round(tot * warmup_ratio)))
    d_steps = max(1, int(round(tot * decay_ratio)))
    decay_start = max(w_steps, tot - d_steps)

    if step < w_steps:
        return float(max_lr) * float(step + 1) / float(w_steps)
    if step < decay_start:
        return float(max_lr)
    prog = min(1.0, max(0.0, float(step - decay_start) / float(max(1, tot - decay_start))))
    cos_scale = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_lr) + (float(max_lr) - float(min_lr)) * cos_scale


def collect_trainable_tensors(
    params: Mapping[str, Any],
    *,
    include_text: bool = True,
    include_vision: bool = False,
    vision_merger_only: bool = False,
    include_hooks: bool = False,
) -> list[torch.Tensor]:
    """Flatten selected pure-functional parameter tensors in deterministic order and toggle requires_grad."""
    selected: list[torch.Tensor] = []

    def _visit(obj: Any, enable: bool, merger_only: bool = False, prefix: str = "") -> None:
        if isinstance(obj, torch.Tensor):
            want = enable and (not merger_only or "merger." in prefix)
            obj.requires_grad_(want)
            if want:
                selected.append(obj)
        elif isinstance(obj, dict):
            for k in sorted(obj.keys(), key=str):
                _visit(obj[k], enable, merger_only, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(obj, (list, tuple)):
            for i, item in enumerate(obj):
                _visit(item, enable, merger_only, f"{prefix}[{i}]")

    _visit(params["embed_tokens.weight"], include_text, False, "embed_tokens.weight")
    if "lm_head.weight" in params:
        _visit(params["lm_head.weight"], include_text, False, "lm_head.weight")
    _visit(params["norm.weight"], include_text, False, "norm.weight")
    _visit(params["layers"], include_text, False, "layers")
    if params.get("vision") is not None:
        _visit(params["vision"], include_vision, vision_merger_only, "vision")
    if params.get("hooks"):
        _visit(params["hooks"], include_hooks, False, "hooks")
    return selected


def move_params_to_device(params: Any, device: torch.device) -> Any:
    """Recursively move pure-functional parameter tree onto target device (preserving leaf tensors)."""
    if isinstance(params, torch.Tensor):
        return params.detach().to(device=device)
    if isinstance(params, dict):
        return {k: move_params_to_device(v, device) for k, v in params.items()}
    if isinstance(params, list):
        return [move_params_to_device(v, device) for v in params]
    return params


def init_ddp_context() -> dict[str, Any]:
    """Initialize torch.distributed DDP when launched under torchrun (WORLD_SIZE > 1), else single-device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
    else:
        dev = torch.device("cpu")
    return {"world_size": world_size, "rank": rank, "local_rank": local_rank, "device": dev, "is_ddp": world_size > 1}


def allreduce_grads_if_ddp(tensors: Sequence[torch.Tensor], ddp: Mapping[str, Any]) -> None:
    """Average parameter gradients across DDP ranks when WORLD_SIZE > 1."""
    if not ddp.get("is_ddp"):
        return
    ws = float(ddp["world_size"])
    for t in tensors:
        if t.grad is not None:
            dist.all_reduce(t.grad, op=dist.ReduceOp.SUM)
            t.grad.div_(ws)


def save_training_checkpoint(
    ckpt_path: Path | str,
    *,
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    optimizer: torch.optim.Optimizer | None,
    step: int,
    stage: str,
    metrics: Mapping[str, Any],
) -> Path:
    """Atomically save resumable pure-functional checkpoint (weights on CPU + optimizer + step)."""
    dst = Path(ckpt_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    cpu_params = move_params_to_device(params, torch.device("cpu"))
    payload = {
        "stage": stage, "step": int(step), "cfg": dict(cfg), "params": cpu_params,
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None, "metrics": dict(metrics),
    }
    torch.save(payload, str(tmp))
    tmp.replace(dst)
    return dst


def load_training_checkpoint(ckpt_path: Path | str, device: torch.device) -> dict[str, Any]:
    """Load checkpoint payload and place params onto target device."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    ckpt["params"] = move_params_to_device(ckpt["params"], device)
    return ckpt


def compute_causal_lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    *,
    ignore_index: int = 0,
    loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute shifted next-token cross-entropy loss with optional per-token supervision mask."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = input_ids[:, 1:].long()
    if loss_mask is not None:
        m = loss_mask[:, 1:].bool()
        shift_labels = torch.where(m, shift_labels, torch.full_like(shift_labels, ignore_index))
    return F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), shift_labels.reshape(-1), ignore_index=ignore_index)


def load_tokenized_jsonl(
    jsonl_path: Path | str,
    tokenizer_path: Path | str,
    *,
    max_seq_len: int = 256,
    pad_id: int = 0,
    max_records: int = 0,
) -> list[list[int]]:
    """Load streaming JSONL records and tokenize into bounded token sequences."""
    tok = Tokenizer.from_file(str(tokenizer_path))
    seqs: list[list[int]] = []
    for ln in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        ids = tok.encode(str(rec["text"])).ids[:max_seq_len]
        if len(ids) >= 4:
            seqs.append([int(x) for x in ids])
        if max_records > 0 and len(seqs) >= max_records:
            break
    if not seqs:
        raise ValueError(f"No valid tokenized sequences found in {jsonl_path}")
    return seqs


def make_padded_batch(seqs: Sequence[Sequence[int]], pad_id: int = 0, device: torch.device | None = None) -> torch.Tensor:
    """Right-pad a mini-batch of token sequences into [B, T] int64 tensor."""
    max_l = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_l), int(pad_id), dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out.to(device=device) if device is not None else out


def resolve_amp_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """Resolve AMP autocast dtype cleanly for CUDA/CPU."""
    if device.type != "cuda" or precision == "fp32":
        return None
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported precision: {precision}")


def run_stage1_pretrain(
    *, corpus_jsonl: Path | str, tokenizer_path: Path | str, out_dir: Path | str, profile: str = "compact",
    steps: int = 60, batch_size: int = 2, grad_accum: int = 4, max_seq_len: int = 192,
    max_lr: float = 8e-4, min_lr: float = 8e-5, precision: str = "bf16", spike_mult: float = 4.0,
    resume_from: Path | str | None = None, seed: int = 20260603, device_override: str | None = None,
) -> dict[str, Any]:
    """Run Stage-1 pretraining with WSD LR, BF16/FP16 AMP, DDP grad sync, resume, and loss-spike guard."""
    t0 = time.monotonic()
    ddp = init_ddp_context()
    dev = torch.device(device_override) if device_override else ddp["device"]
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + ddp["rank"])
    torch.manual_seed(seed + ddp["rank"])

    start_step = 0
    opt_state = None
    if resume_from and Path(resume_from).exists():
        ck = load_training_checkpoint(resume_from, dev)
        cfg, params, start_step, opt_state = ck["cfg"], ck["params"], int(ck["step"]), ck.get("optimizer_state")
    else:
        cfg = make_core_v2_profile_config(profile)
        params = init_core_v2_params(cfg, seed=seed, include_vision=True, include_hooks=True, device=dev, dtype=torch.float32)

    train_tensors = collect_trainable_tensors(params, include_text=True, include_vision=False, include_hooks=False)
    opt = torch.optim.AdamW(train_tensors, lr=max_lr, betas=(0.9, 0.95), weight_decay=0.05)
    if opt_state is not None:
        opt.load_state_dict(opt_state)

    amp_dtype = resolve_amp_dtype(precision, dev)
    seqs = load_tokenized_jsonl(corpus_jsonl, tokenizer_path, max_seq_len=max_seq_len)
    val_seqs = seqs[: max(4, min(16, len(seqs) // 10))]
    train_seqs = seqs[len(val_seqs) :] if len(seqs) > len(val_seqs) + batch_size else seqs

    ema_loss: float | None = None
    loss_history: list[float] = []
    grad_norms: list[float] = []
    nan_events, spike_skips, tokens_seen = 0, 0, 0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    for step in range(start_step, int(steps)):
        lr = compute_wsd_lr(step, steps, max_lr=max_lr, min_lr=min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)

        step_loss = 0.0
        bad_step = False
        for _ in range(max(1, int(grad_accum))):
            batch_s = [train_seqs[rng.randrange(len(train_seqs))] for _ in range(batch_size)]
            ids = make_padded_batch(batch_s, pad_id=0, device=dev)
            tokens_seen += int((ids != 0).sum().item())
            ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else torch.amp.autocast("cpu", enabled=False)
            with ctx:
                out = forward_core_v2(ids, params, cfg, onto_bank=None, loop_steps=1, use_grad_checkpoint=True)
                loss = compute_causal_lm_loss(out["logits"], ids, ignore_index=0)
            if not bool(torch.isfinite(loss).item()):
                nan_events += 1
                bad_step = True
                break
            (loss / float(max(1, int(grad_accum)))).backward()
            step_loss += float(loss.item()) / float(max(1, int(grad_accum)))

        if bad_step:
            opt.zero_grad(set_to_none=True)
            continue

        if ema_loss is not None and step >= 5 and step_loss > spike_mult * ema_loss:
            spike_skips += 1
            opt.zero_grad(set_to_none=True)
            continue

        allreduce_grads_if_ddp(train_tensors, ddp)
        gn = float(torch.nn.utils.clip_grad_norm_(train_tensors, max_norm=1.0).item())
        if not math.isfinite(gn):
            nan_events += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()

        ema_loss = step_loss if ema_loss is None else (0.9 * ema_loss + 0.1 * step_loss)
        loss_history.append(round(step_loss, 5))
        grad_norms.append(round(gn, 4))

    # Validation loss & perplexity
    with torch.no_grad():
        val_ids = make_padded_batch(val_seqs[: min(8, len(val_seqs))], pad_id=0, device=dev)
        val_out = forward_core_v2(val_ids, params, cfg, onto_bank=None, loop_steps=1)
        val_loss = float(compute_causal_lm_loss(val_out["logits"], val_ids, ignore_index=0).item())

    peak_vram_mib = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 2) if dev.type == "cuda" else 0.0
    metrics = {
        "stage": "stage1_pretrain", "profile": profile, "param_breakdown": count_core_v2_params(cfg),
        "device": str(dev), "precision": precision, "world_size": ddp["world_size"],
        "start_step": start_step, "end_step": int(steps), "tokens_seen": tokens_seen,
        "initial_loss": loss_history[0] if loss_history else None, "final_loss": loss_history[-1] if loss_history else None,
        "val_loss": round(val_loss, 5), "val_ppl": round(math.exp(min(20.0, val_loss)), 3),
        "max_grad_norm": max(grad_norms) if grad_norms else 0.0, "nan_events": nan_events,
        "spike_skips": spike_skips, "peak_vram_mib": peak_vram_mib, "wall_seconds": round(time.monotonic() - t0, 2),
    }
    ckpt_p = odir / "stage1_ckpt.pt"
    if ddp["rank"] == 0:
        save_training_checkpoint(ckpt_p, params=params, cfg=cfg, optimizer=opt, step=int(steps), stage="stage1_pretrain", metrics=metrics)
        (odir / "stage1_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    metrics["checkpoint_path"] = str(ckpt_p.resolve())
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-1 DynaReason-Core-v2 Pretrainer (WSD + AMP + DDP + Resume).")
    ap.add_argument("--corpus", default=str(REPO_ROOT / "artifacts" / "core_v2" / "corpus" / "stage1_pretrain.jsonl"))
    ap.add_argument("--tokenizer", default=str(REPO_ROOT / "artifacts" / "core_v2" / "tokenizer" / "tokenizer.json"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "checkpoints"))
    ap.add_argument("--profile", choices=("tiny", "compact", "full"), default="compact")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-seq-len", type=int, default=192)
    ap.add_argument("--max-lr", type=float, default=8e-4)
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--resume-from", default="")
    args = ap.parse_args()
    res = run_stage1_pretrain(
        corpus_jsonl=args.corpus, tokenizer_path=args.tokenizer, out_dir=args.out_dir, profile=args.profile,
        steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum, max_seq_len=args.max_seq_len,
        max_lr=args.max_lr, precision=args.precision, resume_from=args.resume_from or None,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
