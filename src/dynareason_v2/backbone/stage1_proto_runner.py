#!/usr/bin/env python3
"""Pure-functional node04 single-GPU Core-v3-Fast (350M x 0.32B) from-scratch Stage-1 trainer (leaf-compiled FP16+fused AdamW, 0 class)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import types
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

try:
    import bz2  # noqa: F401
except ImportError:
    _m = types.ModuleType("bz2")
    _m.open = open  # type: ignore[attr-defined]
    _m.BZ2File = open  # type: ignore[attr-defined]
    _m.compress = lambda b: b  # type: ignore[attr-defined]
    _m.decompress = lambda b: b  # type: ignore[attr-defined]
    sys.modules["bz2"] = _m

import dynareason_v2.backbone.blocks as _blk
import dynareason_v2.backbone.chunk_gdn as _cg
import dynareason_v2.backbone.core_v3_loop as _c3l
from dynareason_v2.backbone.core_v3_loop import (
    count_core_v3_params,
    forward_core_v3,
    init_core_v3_params,
    make_core_v3_config,
)
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3, flatten_core_v3_state, state_sha256_fast
from dynareason_v2.backbone.stage1_pretrain_v3 import evaluate_stage1_probes
from dynareason_v2.backbone.train_pretrain import compute_wsd_lr

REPO_ROOT = Path(__file__).resolve().parents[3]

_SAMPLE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("zh_qa", "<|im_start|>user\n请简要说明什么是 HTTP 状态码 404？<|im_end|>\n<|im_start|>assistant\n"),
    ("en_logic", "<|im_start|>user\nIf A < B and B < C, which is largest?<|im_end|>\n<|im_start|>assistant\n"),
    ("bash_tool", "<|im_start|>user\n检查 conf/app.json 并统计 logs/app.log 中的 ERROR 数量。<|im_end|>\n<|im_start|>assistant\n"),
)


_EAGER_LEAF_OPS: dict[str, Any] = {}
_COMPILED_LEAF_OPS: dict[str, Any] = {}


def set_leaf_compile_active(enabled: bool) -> None:
    """Toggle fast 2.9s leaf-compiled ops (RMSNorm/SwiGLU/RMSNormGated) for training vs eager for variable-len eval."""
    if not _EAGER_LEAF_OPS:
        _EAGER_LEAF_OPS["rmsnorm"] = _blk.rmsnorm_qwen35
        _EAGER_LEAF_OPS["swiglu"] = _blk.swiglu_mlp
        _EAGER_LEAF_OPS["gated"] = _blk.rmsnorm_gated
    if enabled:
        if not _COMPILED_LEAF_OPS:
            _COMPILED_LEAF_OPS["rmsnorm"] = torch.compile(_EAGER_LEAF_OPS["rmsnorm"])
            _COMPILED_LEAF_OPS["swiglu"] = torch.compile(_EAGER_LEAF_OPS["swiglu"])
            _COMPILED_LEAF_OPS["gated"] = torch.compile(_EAGER_LEAF_OPS["gated"])
        ops = _COMPILED_LEAF_OPS
    else:
        ops = _EAGER_LEAF_OPS
    _blk.rmsnorm_qwen35 = ops["rmsnorm"]
    _blk.swiglu_mlp = ops["swiglu"]
    _blk.rmsnorm_gated = ops["gated"]
    _cg.rmsnorm_gated = ops["gated"]
    _c3l.rmsnorm_qwen35 = ops["rmsnorm"]
    _c3l.swiglu_mlp = ops["swiglu"]


def _sample_tokens(
    mmaps: Sequence[np.ndarray],
    shard_idx: int,
    *,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    vocab_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    arr = mmaps[shard_idx % len(mmaps)]
    max_s = max(1, int(arr.size) - seq_len - 1)
    starts = rng.integers(0, max_s, size=batch_size)
    x_np = np.stack([arr[s : s + seq_len] for s in starts]).astype(np.int64) % vocab_size
    y_np = np.stack([arr[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64) % vocab_size
    return torch.from_numpy(x_np).to(device=device, non_blocking=True), torch.from_numpy(y_np).to(device=device, non_blocking=True)


def _greedy_preview(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    tok: Tokenizer,
    *,
    device: str,
    max_new_tokens: int = 40,
) -> dict[str, str]:
    dev = torch.device(device)
    eos_id = int(tok.token_to_id("<|im_end|>") or 2)
    v_sz = int(cfg["vocab_size"])
    out: dict[str, str] = {}
    with torch.no_grad():
        for name, prompt in _SAMPLE_PROMPTS:
            ids = [i % v_sz for i in tok.encode(prompt).ids]
            gen: list[int] = []
            for _ in range(max_new_tokens):
                x = torch.tensor([ids[-512:]], device=dev, dtype=torch.long)
                with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
                    logits = forward_core_v3(x, params, cfg, loop_steps=1)["logits"]
                nxt = int(logits[0, -1].argmax(dim=-1).item())
                if nxt == eos_id:
                    break
                gen.append(nxt)
                ids.append(nxt)
            out[name] = tok.decode(gen, skip_special_tokens=False)
    return out


def _save_atomic_ckpt(
    out_dir: Path,
    *,
    params: Mapping[str, Any],
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    meta: Mapping[str, Any],
) -> Path:
    latest = out_dir / "latest.pt"
    tmp = out_dir / "latest.pt.tmp"
    payload = {
        "model": flatten_core_v3_state(params),
        "optimizer": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "meta": dict(meta),
    }
    torch.save(payload, tmp)
    tmp.replace(latest)
    return latest


def run_stage1_proto_training(
    *,
    shards_dir: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards",
    tokenizer_json: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards" / "tokenizer.json",
    out_dir: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "stage1_proto_350m",
    curve_report: Path | str = REPO_ROOT / "reports" / "core_v3_fast_stage1_curve.json",
    target_tokens: int = 320_000_000,
    micro_batch_size: int = 4,
    seq_len: int = 1024,
    grad_accum: int = 8,
    max_lr: float = 6e-4,
    min_lr: float = 6e-5,
    eval_every_steps: int = 250,
    log_every_steps: int = 25,
    use_compile: bool = True,
    use_grad_checkpoint: bool = False,
    resume: bool = True,
    device: str = "cuda:0",
    seed: int = 20261001,
) -> dict[str, Any]:
    """Run resumable Core-v3-Fast (350M) from-scratch (0 external weights) prototype training on node04 GPU."""
    t0 = time.monotonic()
    sdir, odir = Path(shards_dir), Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    use_fp16 = dev.type == "cuda"

    shard_mmaps = [np.memmap(str(sdir / f"shard_{i}.bin"), dtype=np.uint16, mode="r") for i in range(3)]
    val_bin = sdir / "val.bin"
    tok = Tokenizer.from_file(str(tokenizer_json))

    cfg = make_core_v3_config("fast", vision_enabled=False)
    params = init_core_v3_params(cfg, seed=seed, device=dev, dtype=torch.float32, include_hooks=False)
    train_tensors = [params["embed_tokens.weight"], params["norm.weight"]] + [t for lw in params["layers"] for t in lw.values()]
    for t in train_tensors:
        t.requires_grad_(True)
    opt = torch.optim.AdamW(train_tensors, lr=max_lr, betas=(0.9, 0.95), weight_decay=0.05, fused=(dev.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    toks_per_opt_step = int(micro_batch_size) * int(seq_len) * int(grad_accum)
    total_opt_steps = max(1, int(math.ceil(target_tokens / toks_per_opt_step)))
    warmup_opt_steps = max(10, int(round(total_opt_steps * 0.08)))
    start_step, tokens_seen, nan_steps, nan_streak = 0, 0, 0, 0
    curve: list[dict[str, Any]] = []

    latest_ckpt = odir / "latest.pt"
    if resume and latest_ckpt.exists():
        ck = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        apply_flat_state_to_core_v3(params, ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        m = ck["meta"]
        start_step = int(m.get("step", 0))
        tokens_seen = int(m.get("tokens_seen", 0))
        nan_steps = int(m.get("nan_steps", 0))
        curve = list(m.get("curve", []))
        print(f"[RESUME] Loaded {latest_ckpt} at step={start_step}/{total_opt_steps} tokens={tokens_seen:,}", flush=True)

    if use_compile and dev.type == "cuda":
        set_leaf_compile_active(True)

    v_sz = int(cfg["vocab_size"])
    rng = np.random.default_rng(seed + start_step * 17)
    rp = Path(curve_report)
    rp.parent.mkdir(parents=True, exist_ok=True)

    def _write_report(status: str, elapsed_s: float, avg_tps: float, peak_gb: float, samples: dict[str, str] | None = None) -> dict[str, Any]:
        init_ppl = curve[0]["val_ppl"] if curve else 0.0
        cur_ppl = curve[-1]["val_ppl"] if curve else 0.0
        rep = {
            "ok": (nan_steps == 0 and (len(curve) < 2 or cur_ppl < init_ppl)),
            "status": status,
            "run_mode": "node04_rtx2080ti_proto_from_scratch",
            "external_weights_loaded": False,
            "tier": "fast",
            "text_params": count_core_v3_params(cfg)["text_backbone_params"],
            "target_tokens": int(target_tokens),
            "tokens_seen": int(tokens_seen),
            "step": int(start_step if status == "init" else cur_step),
            "total_steps": int(total_opt_steps),
            "tokens_per_opt_step": toks_per_opt_step,
            "avg_tokens_per_sec": round(avg_tps, 1),
            "peak_vram_gb": round(peak_gb, 3),
            "nan_steps": int(nan_steps),
            "initial_val_ppl": init_ppl,
            "latest_val_ppl": cur_ppl,
            "checkpoint_path": str(latest_ckpt.resolve()),
            "latest_samples": samples or {},
            "curve": curve,
            "wall_seconds": round(elapsed_s, 2),
        }
        rp.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return rep

    cur_step = start_step
    if start_step == 0 and not curve:
        ev0 = evaluate_stage1_probes(params, cfg, val_bin=val_bin, tokenizer_json=tokenizer_json, device=device, seq_len=256, val_batches=8)
        curve.append({"step": 0, "tokens_seen": 0, "lr": 0.0, **ev0})
        _write_report("running", time.monotonic() - t0, 0.0, 0.0)
        print(f"[STEP 0/{total_opt_steps}] init val_loss={ev0['val_loss']:.4f} val_ppl={ev0['val_ppl']:.2f}", flush=True)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t_win = time.monotonic()
    toks_win = 0
    latest_samples: dict[str, str] = {}

    for step in range(start_step + 1, total_opt_steps + 1):
        cur_step = step
        cur_lr = compute_wsd_lr(step - 1, total_opt_steps, max_lr=max_lr, min_lr=min_lr, warmup_ratio=0.08, decay_ratio=0.15)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # First 8% shared cold-start on shard_0; then cycle 3 disjoint shards cleanly
        shard_idx = 0 if step <= warmup_opt_steps else ((step - warmup_opt_steps) % 3)
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        bad_micro = False
        for _ in range(grad_accum):
            x, y = _sample_tokens(shard_mmaps, shard_idx, batch_size=micro_batch_size, seq_len=seq_len, rng=rng, vocab_size=v_sz, device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_fp16):
                logits = forward_core_v3(x, params, cfg, loop_steps=1, use_grad_checkpoint=use_grad_checkpoint)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, v_sz), y.reshape(-1)) / float(grad_accum)
            if not bool(torch.isfinite(loss).item()):
                bad_micro = True
                break
            scaler.scale(loss).backward()
            step_loss += float(loss.detach().item())

        if bad_micro:
            nan_steps += 1
            nan_streak += 1
            opt.zero_grad(set_to_none=True)
            if nan_streak >= 5:
                raise RuntimeError(f"Aborting fail-closed: {nan_streak} consecutive NaN steps at step {step}")
            continue

        nan_streak = 0
        scaler.unscale_(opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(train_tensors, 1.0).item())
        scaler.step(opt)
        scaler.update()

        tokens_seen += toks_per_opt_step
        toks_win += toks_per_opt_step

        if step % log_every_steps == 0 or step == 1 or step == total_opt_steps:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt_w = max(1e-6, time.monotonic() - t_win)
            tps = toks_win / dt_w
            peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
            eta_h = max(0, total_opt_steps - step) * toks_per_opt_step / max(1.0, tps) / 3600.0
            print(
                f"[STEP {step:5d}/{total_opt_steps}] tok={tokens_seen/1e6:6.2f}M/{target_tokens/1e6:.0f}M | "
                f"loss={step_loss:.4f} | gnorm={grad_norm:.2f} | lr={cur_lr:.2e} | {tps:,.0f} tok/s | "
                f"VRAM={peak_gb:.2f}GB | ETA={eta_h:.2f}h",
                flush=True,
            )
            t_win, toks_win = time.monotonic(), 0

        if step % eval_every_steps == 0 or step == total_opt_steps:
            if use_compile and dev.type == "cuda":
                set_leaf_compile_active(False)
            ev = evaluate_stage1_probes(params, cfg, val_bin=val_bin, tokenizer_json=tokenizer_json, device=device, seq_len=256, val_batches=12)
            latest_samples = _greedy_preview(params, cfg, tok, device=device, max_new_tokens=36)
            if use_compile and dev.type == "cuda":
                set_leaf_compile_active(True)
            peak_gb = torch.cuda.max_memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
            elapsed = time.monotonic() - t0
            avg_tps = (tokens_seen - start_step * toks_per_opt_step) / max(1e-6, elapsed)
            curve.append({"step": step, "tokens_seen": tokens_seen, "lr": round(cur_lr, 7), "train_loss": round(step_loss, 5), **ev})
            _save_atomic_ckpt(odir, params=params, opt=opt, scaler=scaler, meta={"step": step, "tokens_seen": tokens_seen, "nan_steps": nan_steps, "curve": curve})
            _write_report("completed" if step == total_opt_steps else "running", elapsed, avg_tps, peak_gb, latest_samples)
            print(
                f"  >>> [EVAL step={step}] val_loss={ev['val_loss']:.4f} val_ppl={ev['val_ppl']:.2f} "
                f"logic={ev['basic_logic_pairwise_acc']:.2f} bash_json={ev['bash_json_valid_pref_rate']:.2f} | "
                f"sha={state_sha256_fast(flatten_core_v3_state(params))[:12]}",
                flush=True,
            )

    final_peak = torch.cuda.max_memory_allocated(dev) / (1024**3) if dev.type == "cuda" else 0.0
    final_elapsed = time.monotonic() - t0
    final_tps = max(1.0, (tokens_seen - start_step * toks_per_opt_step) / max(1e-6, final_elapsed))
    return _write_report("completed", final_elapsed, final_tps, final_peak, latest_samples)


def main() -> None:
    ap = argparse.ArgumentParser(description="Node04 single-GPU Core-v3-Fast (350M) from-scratch Stage-1 trainer.")
    ap.add_argument("--shards-dir", default=str(REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards"))
    ap.add_argument("--tokenizer-json", default=str(REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards" / "tokenizer.json"))
    ap.add_argument("--target-tokens", type=int, default=320_000_000)
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-lr", type=float, default=6e-4)
    ap.add_argument("--eval-every-steps", type=int, default=250)
    ap.add_argument("--log-every-steps", type=int, default=25)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    run_stage1_proto_training(
        shards_dir=args.shards_dir, tokenizer_json=args.tokenizer_json, target_tokens=args.target_tokens, micro_batch_size=args.micro_batch_size,
        seq_len=args.seq_len, grad_accum=args.grad_accum, max_lr=args.max_lr,
        eval_every_steps=args.eval_every_steps, log_every_steps=args.log_every_steps,
        use_compile=(not args.no_compile), use_grad_checkpoint=args.grad_checkpoint,
        resume=(not args.no_resume), device=args.device,
    )


if __name__ == "__main__":
    main()
