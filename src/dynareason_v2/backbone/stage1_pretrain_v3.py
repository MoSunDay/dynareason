#!/usr/bin/env python3
"""Pure-functional Stage-1 from-scratch (0 external weights) DiLoCo pretrainer + eval curve logger for Core-v3-Fast (0 class)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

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
    assert_finite_state,
    diloco_outer_merge,
    flatten_core_v3_state,
    init_outer_nesterov_state,
    state_sha256_fast,
)
from dynareason_v2.backbone.diloco_worker import evaluate_val_loss, run_diloco_inner_steps

REPO_ROOT = Path(__file__).resolve().parents[3]

_LOGIC_PROBES: tuple[tuple[str, str, str], ...] = (
    ("逻辑推导：若 A < B 且 B < C，最慢节点是", " C", " A"),
    ("Reasoning: if alpha < beta and beta < gamma, fastest node is", " alpha", " gamma"),
    ("若端口校验失败且返回非零退出码，下一步必须", " 修复", " 忽略"),
    ("If bash command exits non-zero, next step is to", " fix", " skip"),
)

_BASH_JSON_PROBES: tuple[str, ...] = (
    '<|im_start|>user\n检查 conf/app.json 并校验端口。<|im_end|>\n<|im_start|>assistant\n<think>先查看配置。</think>\n',
    '<|im_start|>user\nInspect logs/app.log and count ERROR lines.<|im_end|>\n<|im_start|>assistant\n<think>Count errors.</think>\n',
)


def _score_completion_nll(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    tok: Tokenizer,
    prompt: str,
    completion: str,
    *,
    device: str,
) -> float:
    dev = torch.device(device)
    p_ids = tok.encode(prompt).ids
    c_ids = tok.encode(completion).ids
    if not c_ids:
        return 0.0
    v_sz = int(cfg["vocab_size"])
    ids = [i % v_sz for i in (p_ids + c_ids)]
    x = torch.tensor([ids[:-1]], device=dev, dtype=torch.long)
    y = torch.tensor([ids[1:]], device=dev, dtype=torch.long)
    with torch.no_grad():
        logits = forward_core_v3(x, params, cfg, loop_steps=1)["logits"]
        start = max(0, len(p_ids) - 1)
        loss = F.cross_entropy(logits[0, start:], y[0, start:])
    return float(loss.item())


def evaluate_stage1_probes(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    val_bin: Path | str,
    tokenizer_json: Path | str,
    device: str = "cuda:0",
    seq_len: int = 128,
    val_batches: int = 8,
) -> dict[str, Any]:
    """Evaluate held-out val PPL, basic CN/EN logic pairwise accuracy, and single-turn Bash JSON preference."""
    use_fp16 = device.startswith("cuda") and torch.cuda.is_available()
    val_loss = evaluate_val_loss(
        params, cfg, val_bin, seq_len=seq_len, batch_size=4, num_batches=val_batches, device=device, use_amp_fp16=use_fp16
    )
    val_ppl = round(math.exp(min(val_loss, 20.0)), 4)

    tok = Tokenizer.from_file(str(tokenizer_json))
    logic_hits = 0
    for prompt, good_c, bad_c in _LOGIC_PROBES:
        nll_good = _score_completion_nll(params, cfg, tok, prompt, good_c, device=device)
        nll_bad = _score_completion_nll(params, cfg, tok, prompt, bad_c, device=device)
        logic_hits += int(nll_good < nll_bad)

    json_hits = 0
    for prompt in _BASH_JSON_PROBES:
        good_json = '{"name":"run_shell","arguments":{"command":"cat conf/app.json"}}'
        bad_json = '{name: run_shell, broken_json'
        if _score_completion_nll(params, cfg, tok, prompt, good_json, device=device) < _score_completion_nll(params, cfg, tok, prompt, bad_json, device=device):
            json_hits += 1

    return {
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "basic_logic_pairwise_acc": round(logic_hits / max(1, len(_LOGIC_PROBES)), 4),
        "bash_json_valid_pref_rate": round(json_hits / max(1, len(_BASH_JSON_PROBES)), 4),
    }


def run_stage1_diloco_from_scratch(
    *,
    tier: str = "fast",
    shards_dir: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "pretrain_shards",
    tokenizer_json: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "tokenizer" / "tokenizer.json",
    out_dir: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "stage1_run",
    curve_report_path: Path | str = REPO_ROOT / "reports" / "core_v3_fast_stage1_preflight.json",
    warmup_steps: int = 20,
    outer_rounds: int = 2,
    inner_steps: int = 20,
    anneal_steps: int = 10,
    num_workers: int = 3,
    batch_size: int = 4,
    seq_len: int = 128,
    max_lr: float = 1.5e-3,
    outer_lr: float = 0.65,
    nesterov_mu: float = 0.7,
    device: str = "cuda:0",
    seed: int = 20261001,
    is_full_12b_run: bool = False,
) -> dict[str, Any]:
    """Execute Stage-1 from-scratch pretraining: mandatory shared basin warmup -> zero-NCCL DiLoCo rounds -> Bash anneal."""
    if num_workers > 1 and int(warmup_steps) <= 0:
        raise ValueError("Red-line violation: shared cold-start warmup_steps must be > 0 before branching DiLoCo workers")

    t0 = time.monotonic()
    sdir = Path(shards_dir)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    val_bin = sdir / "val.bin"
    shard_bins = [sdir / f"shard_{i % 3}.bin" for i in range(int(num_workers))]
    dev_str = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    use_fp16 = dev_str.startswith("cuda")

    cfg = make_core_v3_config(tier, vision_enabled=False)
    if tier == "tiny":
        cfg["vocab_size"] = 32768
    init_params = init_core_v3_params(cfg, seed=seed, dtype=torch.float32, include_hooks=False)
    base_flat = flatten_core_v3_state(init_params)
    assert_finite_state(base_flat, label="random_init")

    total_steps = int(warmup_steps) + int(outer_rounds) * int(inner_steps) + int(anneal_steps)
    curve: list[dict[str, Any]] = []
    total_nans, total_tokens = 0, 0

    def _eval_and_log(stage: str, r_idx: int, flat_sd: Mapping[str, torch.Tensor], extra: Mapping[str, Any]) -> dict[str, Any]:
        p_ev = init_core_v3_params(cfg, seed=1, device=dev_str, dtype=torch.float32, include_hooks=False)
        apply_flat_state_to_core_v3(p_ev, flat_sd)
        ev = evaluate_stage1_probes(p_ev, cfg, val_bin=val_bin, tokenizer_json=tokenizer_json, device=dev_str, seq_len=min(seq_len, 128))
        row = {"stage": stage, "round": r_idx, "tokens_seen": total_tokens, "state_sha256": state_sha256_fast(flat_sd)[:16], **ev, **dict(extra)}
        curve.append(row)
        return row

    _eval_and_log("random_init", 0, base_flat, {"nan_steps": 0})

    # Phase 1: Mandatory shared cold-start warmup (anchors all workers into one basin before DiLoCo branching)
    base_flat, w_stats = run_diloco_inner_steps(
        cfg, base_flat, shard_bins[0], inner_steps=warmup_steps, batch_size=batch_size, seq_len=seq_len,
        lr=max_lr, global_step_offset=0, total_steps=total_steps, device=dev_str,
        use_amp_fp16=use_fp16, use_grad_checkpoint=(tier != "tiny"), seed=seed + 11,
    )
    total_nans += int(w_stats["nan_steps"])
    total_tokens += int(w_stats["tokens_processed"])
    _eval_and_log("shared_warmup", 0, base_flat, {"warmup_tokens_per_sec": w_stats["tokens_per_sec"], "nan_steps": w_stats["nan_steps"]})

    # Phase 2: Zero-NCCL DiLoCo outer rounds across independent shards
    outer_mom = init_outer_nesterov_state(base_flat)
    for r_idx in range(1, int(outer_rounds) + 1):
        step_off = int(warmup_steps) + (r_idx - 1) * int(inner_steps)
        worker_sds: list[dict[str, torch.Tensor]] = []
        round_tok_s: list[float] = []
        for wi in range(int(num_workers)):
            w_sd, st = run_diloco_inner_steps(
                cfg, base_flat, shard_bins[wi], inner_steps=inner_steps, batch_size=batch_size, seq_len=seq_len,
                lr=max_lr, global_step_offset=step_off, total_steps=total_steps, device=dev_str,
                use_amp_fp16=use_fp16, use_grad_checkpoint=(tier != "tiny"), seed=seed + r_idx * 1009 + wi * 37,
            )
            total_nans += int(st["nan_steps"])
            total_tokens += int(st["tokens_processed"])
            round_tok_s.append(float(st["tokens_per_sec"]))
            worker_sds.append(w_sd)
        base_flat, outer_mom, m_info = diloco_outer_merge(
            base_flat, worker_sds, outer_mom, outer_lr=outer_lr, nesterov_mu=nesterov_mu
        )
        _eval_and_log(
            "diloco_outer_merge", r_idx, base_flat,
            {"pseudo_grad_l2": m_info["pseudo_grad_l2"], "merge_seconds": m_info["merge_wall_seconds"], "mean_worker_tok_s": round(sum(round_tok_s) / len(round_tok_s), 1)},
        )

    # Phase 3: End-of-training WSD decay annealing on high-density multi-turn Bash shard
    if int(anneal_steps) > 0:
        step_off = int(warmup_steps) + int(outer_rounds) * int(inner_steps)
        base_flat, a_stats = run_diloco_inner_steps(
            cfg, base_flat, shard_bins[0], inner_steps=anneal_steps, batch_size=batch_size, seq_len=seq_len,
            lr=max_lr * 0.25, global_step_offset=step_off, total_steps=total_steps, device=dev_str,
            use_amp_fp16=use_fp16, use_grad_checkpoint=(tier != "tiny"), seed=seed + 7777,
        )
        total_nans += int(a_stats["nan_steps"])
        total_tokens += int(a_stats["tokens_processed"])
        _eval_and_log("bash_anneal_final", int(outer_rounds) + 1, base_flat, {"anneal_tok_s": a_stats["tokens_per_sec"]})

    ckpt_path = odir / f"core_v3_{tier}_stage1.pt"
    torch.save(base_flat, ckpt_path)
    init_ppl, final_ppl = curve[0]["val_ppl"], curve[-1]["val_ppl"]
    report = {
        "ok": (total_nans == 0 and final_ppl < init_ppl),
        "run_mode": "full_12b_15b_3xv100" if is_full_12b_run else "preflight_verification",
        "external_weights_loaded": False,
        "tier": tier,
        "text_params": count_core_v3_params(cfg)["text_backbone_params"],
        "device": dev_str,
        "amp_fp16": use_fp16,
        "shared_warmup_steps": int(warmup_steps),
        "outer_rounds": int(outer_rounds),
        "inner_steps_per_round": int(inner_steps),
        "num_workers": int(num_workers),
        "total_tokens_processed": total_tokens,
        "nan_count": total_nans,
        "initial_val_ppl": init_ppl,
        "final_val_ppl": final_ppl,
        "checkpoint_path": str(ckpt_path.resolve()),
        "curve": curve,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    rp = Path(curve_report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-1 from-scratch DiLoCo pretrainer for Core-v3-Fast.")
    ap.add_argument("--tier", choices=("fast", "main", "tiny"), default="tiny")
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--outer-rounds", type=int, default=2)
    ap.add_argument("--inner-steps", type=int, default=20)
    ap.add_argument("--anneal-steps", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--report", default=str(REPO_ROOT / "reports" / "core_v3_fast_stage1_preflight.json"))
    args = ap.parse_args()
    run_stage1_diloco_from_scratch(
        tier=args.tier, warmup_steps=args.warmup_steps, outer_rounds=args.outer_rounds,
        inner_steps=args.inner_steps, anneal_steps=args.anneal_steps,
        batch_size=args.batch_size, seq_len=args.seq_len, device=args.device,
        curve_report_path=args.report,
    )


if __name__ == "__main__":
    main()
