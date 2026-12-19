#!/usr/bin/env python3
"""Pure-functional Stage-3 terminal Agentic SFT + verifiable sandbox GRPO RL + frozen core_v2 export (0 class)."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.backbone.model import export_core_v2_to_orlm_dir, forward_core_v2  # noqa: E402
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
from dynareason_v2.data_pipeline.multimodal_pack import image_to_core_v2_patches  # noqa: E402
from dynareason_v2.data_pipeline.terminal_synth import is_safe_sandbox_command, run_sandbox_command  # noqa: E402
from dynareason_v2.eval.scoring import extract_tool_call, score_eval_item  # noqa: E402

_GRPO_TASKS: tuple[dict[str, Any], ...] = (
    {
        "id": "grpo-find-py",
        "prompt": "<|im_start|>user\nList .py files under src/ in the sandbox via run_shell.<|im_end|>\n<|im_start|>assistant\n<tool_call>",
        "files": {"src/alpha.py": "VAL = 7\n", "src/beta.py": "VAL = 9\n"},
        "expected_substr": "alpha.py",
        "oracle_completion": '{"name":"run_shell","arguments":{"command":"find src -name \'*.py\' | sort"}}</tool_call><|im_end|>',
    },
    {
        "id": "grpo-grep-err",
        "prompt": "<|im_start|>user\nFind ERROR lines in logs/app.log via run_shell.<|im_end|>\n<|im_start|>assistant\n<tool_call>",
        "files": {"logs/app.log": "INFO boot ok\nERROR code=E901 timeout\nINFO done\n"},
        "expected_substr": "E901",
        "oracle_completion": '{"name":"run_shell","arguments":{"command":"grep -n \'ERROR\' logs/app.log"}}</tool_call><|im_end|>',
    },
    {
        "id": "grpo-wc-lines",
        "prompt": "<|im_start|>user\nCount lines in data/items.txt via run_shell.<|im_end|>\n<|im_start|>assistant\n<tool_call>",
        "files": {"data/items.txt": "a\nb\nc\nd\n"},
        "expected_substr": "4",
        "oracle_completion": '{"name":"run_shell","arguments":{"command":"wc -l data/items.txt"}}</tool_call><|im_end|>',
    },
    {
        "id": "grpo-cat-conf",
        "prompt": "<|im_start|>user\nRead configs/node.conf in the sandbox via run_shell.<|im_end|>\n<|im_start|>assistant\n<tool_call>",
        "files": {"configs/node.conf": "port=8443\nmode=ro\n"},
        "expected_substr": "8443",
        "oracle_completion": '{"name":"run_shell","arguments":{"command":"cat configs/node.conf"}}</tool_call><|im_end|>',
    },
)


def evaluate_sandbox_grpo_reward(completion_text: str, task: Mapping[str, Any]) -> dict[str, Any]:
    """Execute predicted tool call in an isolated temp sandbox and return verifiable reward in [-1, 1]."""
    wrapped = completion_text if "<tool_call>" in completion_text else f"<tool_call>{completion_text}"
    parsed = extract_tool_call(wrapped)
    if parsed is None or parsed.get("name") != "run_shell":
        return {"reward": -0.5, "format_ok": False, "safe": True, "exit_code": -1, "assertion_ok": False}
    cmd = str(parsed.get("arguments", {}).get("command", "")).strip()
    safe, _ = is_safe_sandbox_command(cmd)
    if not safe:
        return {"reward": -1.0, "format_ok": True, "safe": False, "exit_code": -1, "assertion_ok": False}

    with tempfile.TemporaryDirectory(prefix="dynareason_grpo_") as td:
        sbx = Path(td)
        for rel, content in task.get("files", {}).items():
            fp = sbx / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(str(content), encoding="utf-8")
        res = run_sandbox_command(sbx, cmd, timeout_sec=2.0)

    exit_ok = int(res["exit_code"]) == 0
    assert_ok = exit_ok and (str(task["expected_substr"]) in str(res["stdout"]))
    reward = 0.35 + (0.35 if exit_ok else 0.0) + (0.30 if assert_ok else 0.0)
    return {"reward": round(reward, 4), "format_ok": True, "safe": True, "exit_code": int(res["exit_code"]), "assertion_ok": assert_ok}


def sample_core_v2_completion(
    prompt_ids: Sequence[int],
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    max_new_tokens: int = 36,
    temperature: float = 0.0,
    stop_ids: Sequence[int] = (2, 6),
    device: torch.device | None = None,
    pixel_values: torch.Tensor | None = None,
    grid_h: int = 0,
    grid_w: int = 0,
) -> list[int]:
    """Pure-functional greedy or temperature autoregressive decode for Core-v2."""
    dev = device or params["embed_tokens.weight"].device
    ids = list(int(x) for x in prompt_ids)
    stop_set = set(int(s) for s in stop_ids)
    generated: list[int] = []
    with torch.no_grad():
        for _ in range(int(max_new_tokens)):
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            out = forward_core_v2(
                inp, params, cfg,
                pixel_values=pixel_values, grid_h=grid_h, grid_w=grid_w,
                onto_bank=None, loop_steps=1,
            )
            nxt_logits = out["logits"][0, -1].float()
            if temperature > 1e-4:
                probs = F.softmax(nxt_logits / float(temperature), dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())
            else:
                nxt = int(torch.argmax(nxt_logits).item())
            generated.append(nxt)
            ids.append(nxt)
            if nxt in stop_set:
                break
    return generated


def _sequence_completion_logprob(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    prompt_ids: Sequence[int],
    comp_ids: Sequence[int],
    device: torch.device,
) -> torch.Tensor:
    full = torch.tensor([list(prompt_ids) + list(comp_ids)], dtype=torch.long, device=device)
    out = forward_core_v2(full, params, cfg, onto_bank=None, loop_steps=1, use_grad_checkpoint=True)
    p_len = len(prompt_ids)
    logits = out["logits"][0, p_len - 1 : p_len - 1 + len(comp_ids), :].float()
    logp = F.log_softmax(logits, dim=-1)
    tgt = torch.tensor(list(comp_ids), dtype=torch.long, device=device)
    return logp.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1).mean()


def evaluate_core_v2_frozen_gate(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    eval_dir: Path | str,
    tokenizer_path: Path | str,
    device: torch.device,
    max_items_per_suite: int = 16,
    max_new_tokens: int = 36,
) -> dict[str, Any]:
    """Evaluate trained Core-v2 on frozen eval_data/{bilingual_logic,terminal_agentic,multimodal_vision}."""
    edir = Path(eval_dir)
    tok = Tokenizer.from_file(str(tokenizer_path))
    suites_out: dict[str, Any] = {}
    qwen08_ref = {"bilingual_logic_v1": 0.6094, "terminal_agentic_v1": 0.4375, "multimodal_vision_v1": 0.8571}

    for suite in ("bilingual_logic_v1", "terminal_agentic_v1", "multimodal_vision_v1"):
        rows = [json.loads(ln) for ln in (edir / f"{suite}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        subset = rows[: int(max_items_per_suite)] if max_items_per_suite > 0 else rows
        passed, fmt_ok = 0, 0
        for item in subset:
            pix, gh, gw = None, 0, 0
            if suite == "multimodal_vision_v1" and item.get("image_path"):
                with Image.open(edir / item["image_path"]) as im:
                    im_rs = im.convert("RGB").resize((128, 96))
                    pinfo = image_to_core_v2_patches(im_rs)
                pix = torch.from_numpy(pinfo["patches"]).to(device=device)
                gh, gw = int(pinfo["grid_h"]), int(pinfo["grid_w"])
                pads = "<image_pad>" * int(pinfo["n_vision_tokens"])
                prompt = f"<|im_start|>user\n<vision_start>{pads}<vision_end>\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
            elif suite == "terminal_agentic_v1":
                prompt = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n<tool_call>"
            else:
                prompt = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"

            p_ids = tok.encode(prompt).ids
            gen_ids = sample_core_v2_completion(
                p_ids, params, cfg, max_new_tokens=max_new_tokens, temperature=0.0,
                stop_ids=(2,), device=device, pixel_values=pix, grid_h=gh, grid_w=gw,
            )
            pred = tok.decode(gen_ids, skip_special_tokens=False)
            if suite == "terminal_agentic_v1" and not pred.lstrip().startswith("<tool_call>"):
                pred = "<tool_call>" + pred
            sc = score_eval_item(item, pred)
            if sc.get("passed"):
                passed += 1
            if sc.get("format_ok"):
                fmt_ok += 1
        acc = passed / max(1, len(subset))
        entry = {"evaluated": len(subset), "passed": passed, "accuracy": round(acc, 4), "qwen35_08b_ref": qwen08_ref[suite]}
        if suite == "terminal_agentic_v1":
            entry["format_compliance_rate"] = round(fmt_ok / max(1, len(subset)), 4)
        suites_out[suite] = entry

    mean_acc = sum(v["accuracy"] for v in suites_out.values()) / len(suites_out)
    ref_mean = sum(qwen08_ref.values()) / len(qwen08_ref)
    return {
        "suites": suites_out,
        "core_v2_3suite_mean": round(mean_acc, 4),
        "qwen35_08b_3suite_mean": round(ref_mean, 4),
        "meets_qwen08_baseline": (mean_acc >= ref_mean) and (suites_out["terminal_agentic_v1"]["format_compliance_rate"] >= 0.95),
    }


def run_stage3_agentic_post(
    *, stage2_ckpt: Path | str, stage3_jsonl: Path | str, tokenizer_path: Path | str,
    eval_dir: Path | str, out_dir: Path | str, frozen_dir: Path | str,
    sft_steps: int = 40, grpo_steps: int = 8, group_size: int = 4, sft_lr: float = 2e-4,
    grpo_lr: float = 5e-5, beta_kl: float = 0.05, precision: str = "bf16",
    eval_items_per_suite: int = 16, seed: int = 20260605, device_override: str | None = None,
) -> dict[str, Any]:
    """Run Stage-3 Agentic SFT -> sandbox GRPO RL -> frozen core_v2.safetensors export & gate eval."""
    t0 = time.monotonic()
    ddp = init_ddp_context()
    dev = torch.device(device_override) if device_override else ddp["device"]
    odir, fdir = Path(out_dir), Path(frozen_dir)
    odir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + ddp["rank"])
    torch.manual_seed(seed + ddp["rank"])

    ck = load_training_checkpoint(stage2_ckpt, dev)
    cfg, params = ck["cfg"], ck["params"]
    tok = Tokenizer.from_file(str(tokenizer_path))
    seqs = load_tokenized_jsonl(stage3_jsonl, tokenizer_path, max_seq_len=256)
    amp_dtype = resolve_amp_dtype(precision, dev)

    train_tensors = collect_trainable_tensors(params, include_text=True, include_vision=False, include_hooks=False)
    opt_sft = torch.optim.AdamW(train_tensors, lr=sft_lr, betas=(0.9, 0.95), weight_decay=0.02)
    nan_events = 0
    sft_losses: list[float] = []
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Phase 3A: Multi-turn terminal Agentic SFT
    for step in range(int(sft_steps)):
        lr = compute_wsd_lr(step, max(1, int(sft_steps)), max_lr=sft_lr, min_lr=sft_lr * 0.1)
        for pg in opt_sft.param_groups:
            pg["lr"] = lr
        opt_sft.zero_grad(set_to_none=True)
        ids = make_padded_batch([seqs[rng.randrange(len(seqs))] for _ in range(2)], pad_id=0, device=dev)
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else torch.amp.autocast("cpu", enabled=False)
        with ctx:
            out = forward_core_v2(ids, params, cfg, onto_bank=None, loop_steps=1, use_grad_checkpoint=True)
            loss = compute_causal_lm_loss(out["logits"], ids, ignore_index=0)
        if not bool(torch.isfinite(loss).item()):
            nan_events += 1
            continue
        loss.backward()
        allreduce_grads_if_ddp(train_tensors, ddp)
        torch.nn.utils.clip_grad_norm_(train_tensors, max_norm=1.0)
        opt_sft.step()
        sft_losses.append(round(float(loss.item()), 5))

    # Phase 3B: Verifiable isolated-sandbox execution-reward GRPO RL
    opt_rl = torch.optim.AdamW(train_tensors, lr=grpo_lr, betas=(0.9, 0.95), weight_decay=0.0)
    grpo_rewards: list[float] = []
    grpo_sandbox_execs = 0
    for step in range(int(grpo_steps)):
        task = _GRPO_TASKS[step % len(_GRPO_TASKS)]
        p_ids = tok.encode(task["prompt"]).ids
        oracle_ids = tok.encode(task["oracle_completion"]).ids
        candidates: list[list[int]] = [oracle_ids]
        for _ in range(max(1, int(group_size) - 1)):
            candidates.append(sample_core_v2_completion(p_ids, params, cfg, max_new_tokens=28, temperature=0.8, device=dev))

        rewards: list[float] = []
        for c_ids in candidates:
            ev = evaluate_sandbox_grpo_reward(tok.decode(c_ids, skip_special_tokens=False), task)
            rewards.append(float(ev["reward"]))
            grpo_sandbox_execs += 1
        grpo_rewards.append(round(sum(rewards) / len(rewards), 4))

        r_t = torch.tensor(rewards, dtype=torch.float32, device=dev)
        adv = (r_t - r_t.mean()) / (r_t.std(unbiased=False) + 1e-6)
        opt_rl.zero_grad(set_to_none=True)
        rl_loss = torch.zeros((), dtype=torch.float32, device=dev)
        for c_ids, a_val in zip(candidates, adv.tolist()):
            if not c_ids:
                continue
            lp = _sequence_completion_logprob(params, cfg, p_ids, c_ids, dev)
            lp_old = lp.detach()
            ratio = torch.exp((lp - lp_old).clamp(-4.0, 4.0))
            surr = torch.minimum(ratio * float(a_val), ratio.clamp(0.8, 1.2) * float(a_val))
            rl_loss = rl_loss + (-surr + float(beta_kl) * (lp - lp_old).pow(2)) / float(len(candidates))

        if bool(torch.isfinite(rl_loss).item()) and rl_loss.requires_grad:
            rl_loss.backward()
            allreduce_grads_if_ddp(train_tensors, ddp)
            torch.nn.utils.clip_grad_norm_(train_tensors, max_norm=1.0)
            opt_rl.step()
        elif not bool(torch.isfinite(rl_loss).item()):
            nan_events += 1

    # Export frozen ORLM-ready core_v2.safetensors + core_sha256
    export_meta = export_core_v2_to_orlm_dir(params, cfg, fdir, tokenizer_dir=Path(tokenizer_path).parent, dtype=torch.bfloat16)
    shutil.copy2(fdir / "model.safetensors", fdir / "core_v2.safetensors")

    gate_eval = evaluate_core_v2_frozen_gate(
        params, cfg, eval_dir=eval_dir, tokenizer_path=tokenizer_path, device=dev, max_items_per_suite=eval_items_per_suite,
    )
    peak_vram_mib = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 2) if dev.type == "cuda" else 0.0
    metrics = {
        "stage": "stage3_agentic_post", "device": str(dev), "precision": precision,
        "sft_steps": int(sft_steps), "sft_initial_loss": sft_losses[0] if sft_losses else None,
        "sft_final_loss": sft_losses[-1] if sft_losses else None, "grpo_steps": int(grpo_steps),
        "grpo_sandbox_executions": grpo_sandbox_execs, "grpo_mean_reward": round(sum(grpo_rewards) / max(1, len(grpo_rewards)), 4),
        "nan_events": nan_events, "peak_vram_mib": peak_vram_mib, "frozen_dir": str(fdir.resolve()),
        "core_sha256": export_meta["core_sha256"], "frozen_bytes": export_meta["total_bytes"],
        "eval_gate": gate_eval, "wall_seconds": round(time.monotonic() - t0, 2),
    }
    ckpt_p = odir / "stage3_ckpt.pt"
    if ddp["rank"] == 0:
        save_training_checkpoint(ckpt_p, params=params, cfg=cfg, optimizer=opt_rl, step=int(sft_steps + grpo_steps), stage="stage3_agentic_post", metrics=metrics)
        (odir / "stage3_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    metrics["checkpoint_path"] = str(ckpt_p.resolve())
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-3 Agentic SFT + Sandbox GRPO RL + Frozen Core-v2 Export.")
    ap.add_argument("--stage2-ckpt", default=str(REPO_ROOT / "artifacts" / "core_v2" / "checkpoints" / "stage2_ckpt.pt"))
    ap.add_argument("--stage3-jsonl", default=str(REPO_ROOT / "artifacts" / "core_v2" / "corpus" / "stage3_agentic.jsonl"))
    ap.add_argument("--tokenizer", default=str(REPO_ROOT / "artifacts" / "core_v2" / "tokenizer" / "tokenizer.json"))
    ap.add_argument("--eval-dir", default=str(REPO_ROOT / "eval_data"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "checkpoints"))
    ap.add_argument("--frozen-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "frozen"))
    ap.add_argument("--sft-steps", type=int, default=40)
    ap.add_argument("--grpo-steps", type=int, default=8)
    ap.add_argument("--eval-items", type=int, default=16)
    ap.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    args = ap.parse_args()
    res = run_stage3_agentic_post(
        stage2_ckpt=args.stage2_ckpt, stage3_jsonl=args.stage3_jsonl, tokenizer_path=args.tokenizer,
        eval_dir=args.eval_dir, out_dir=args.out_dir, frozen_dir=args.frozen_dir,
        sft_steps=args.sft_steps, grpo_steps=args.grpo_steps, eval_items_per_suite=args.eval_items, precision=args.precision,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
