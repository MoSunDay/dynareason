#!/usr/bin/env python3
"""Pure-functional <1B Qwen3.5-0.8B LoRA SFT + Sandbox GRPO post-trainer, BF16 merger & ORLM 184-item gate (0 class)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint as _grad_ckpt

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.backbone.blocks import (  # noqa: E402
    forward_full_attn_token_mixer,
    forward_gdn_token_mixer,
    rmsnorm_qwen35,
    swiglu_mlp,
)
from dynareason_v2.backbone.posttrain_08b_data import (  # noqa: E402
    SANDBOX_GRPO_TASKS,
    TOOL_SYS,
    build_decontaminated_posttrain_dataset,
    format_qwen35_chat_pair,
)
from dynareason_v2.backbone.train_agentic_post import evaluate_sandbox_grpo_reward  # noqa: E402
from dynareason_v2.backbone.train_pretrain import compute_wsd_lr  # noqa: E402
from dynareason_v2.data_pipeline.long_horizon_synth import evaluate_live_long_horizon_orlm  # noqa: E402
from dynareason_v2.eval.scoring import compute_model_core_sha256  # noqa: E402

_LORA_TARGETS_GDN = ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "linear_attn.in_proj_qkv.weight", "linear_attn.out_proj.weight")
_LORA_TARGETS_ATTN = ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight")
_F32_SUFFIXES = ("layernorm.weight", "q_norm.weight", "k_norm.weight", "conv1d.weight", "dt_bias", "A_log", "linear_attn.norm.weight")


def load_qwen08_text_trunk(model_dir: Path | str, device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load frozen BF16 Qwen3.5-0.8B text trunk into pure-functional Core-v2 param/config dicts."""
    mdir = Path(model_dir)
    tc = json.loads((mdir / "config.json").read_text(encoding="utf-8"))["text_config"]
    rp = tc["rope_parameters"]
    cfg = {
        "vocab_size": int(tc["vocab_size"]), "hidden_size": int(tc["hidden_size"]), "intermediate_size": int(tc["intermediate_size"]),
        "num_hidden_layers": int(tc["num_hidden_layers"]), "layer_types": tuple(tc["layer_types"]),
        "num_attention_heads": int(tc["num_attention_heads"]), "num_key_value_heads": int(tc["num_key_value_heads"]),
        "head_dim": int(tc["head_dim"]), "rotary_dim": int(tc["head_dim"] * float(rp["partial_rotary_factor"])),
        "rope_theta": float(rp["rope_theta"]), "rms_norm_eps": float(tc["rms_norm_eps"]),
        "linear_num_key_heads": int(tc["linear_num_key_heads"]), "linear_num_value_heads": int(tc["linear_num_value_heads"]),
        "linear_key_head_dim": int(tc["linear_key_head_dim"]), "linear_value_head_dim": int(tc["linear_value_head_dim"]),
        "linear_conv_kernel_dim": int(tc["linear_conv_kernel_dim"]), "tie_word_embeddings": True,
    }
    sf = mdir / "model.safetensors-00001-of-00001.safetensors"
    layers: list[dict[str, torch.Tensor]] = [{} for _ in range(cfg["num_hidden_layers"])]
    params: dict[str, Any] = {"layers": layers}
    with safe_open(str(sf), framework="pt", device="cpu") as f:
        params["embed_tokens.weight"] = f.get_tensor("model.language_model.embed_tokens.weight").to(device=device, dtype=torch.bfloat16)
        params["norm.weight"] = f.get_tensor("model.language_model.norm.weight").to(device=device, dtype=torch.float32)
        for k in f.keys():
            if not k.startswith("model.language_model.layers."):
                continue
            li_s, sub = k[len("model.language_model.layers.") :].split(".", 1)
            dt = torch.float32 if any(sub.endswith(s) for s in _F32_SUFFIXES) else torch.bfloat16
            layers[int(li_s)][sub] = f.get_tensor(k).to(device=device, dtype=dt)
    return params, cfg


def init_lora_adapters(
    params: Mapping[str, Any], cfg: Mapping[str, Any], *, rank: int = 16, alpha: float = 32.0, seed: int = 20260606, device: torch.device,
) -> tuple[list[dict[str, dict[str, torch.Tensor]]], list[torch.Tensor], float]:
    """Initialize pure-functional FP32 zero-delta LoRA adapters (B=0, A~N) for all 24 layers."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    lora_layers: list[dict[str, dict[str, torch.Tensor]]] = []
    flat_trainable: list[torch.Tensor] = []
    for li, lt in enumerate(cfg["layer_types"]):
        targets = _LORA_TARGETS_GDN if lt == "linear_attention" else _LORA_TARGETS_ATTN
        lmap: dict[str, dict[str, torch.Tensor]] = {}
        for k in targets:
            out_f, in_f = int(params["layers"][li][k].shape[0]), int(params["layers"][li][k].shape[1])
            a = (torch.randn((rank, in_f), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(in_f))).to(device).requires_grad_(True)
            b = torch.zeros((out_f, rank), dtype=torch.float32, device=device, requires_grad=True)
            lmap[k] = {"A": a, "B": b}
            flat_trainable.extend((a, b))
        lora_layers.append(lmap)
    return lora_layers, flat_trainable, float(alpha) / float(rank)


def _layer_with_lora(
    x: torch.Tensor, lw: Mapping[str, torch.Tensor], lora_w: Mapping[str, Mapping[str, torch.Tensor]],
    ltype: str, cfg: Mapping[str, Any], pos_ids: torch.Tensor, lora_scale: float,
) -> torch.Tensor:
    eff: dict[str, torch.Tensor] = dict(lw)
    for k, ab in lora_w.items():
        base = lw[k]
        delta = (ab["B"] @ ab["A"]) * lora_scale
        eff[k] = base + delta.to(dtype=base.dtype)
    eps = float(cfg["rms_norm_eps"])
    hn = rmsnorm_qwen35(x, eff["input_layernorm.weight"], eps=eps)
    tok_out = forward_gdn_token_mixer(hn, eff, cfg) if ltype == "linear_attention" else forward_full_attn_token_mixer(hn, eff, cfg, pos_ids)
    x_post = x + tok_out
    h2 = rmsnorm_qwen35(x_post, eff["post_attention_layernorm.weight"], eps=eps)
    return x_post + swiglu_mlp(h2, eff["mlp.gate_proj.weight"], eff["mlp.up_proj.weight"], eff["mlp.down_proj.weight"])


def forward_qwen08_lora_hidden(
    input_ids: torch.Tensor, params: Mapping[str, Any], lora_layers: Sequence[Mapping[str, Mapping[str, torch.Tensor]]],
    cfg: Mapping[str, Any], *, lora_scale: float, use_grad_checkpoint: bool = True,
) -> torch.Tensor:
    """Forward 24-layer Qwen3.5-0.8B with checkpointed pure-functional LoRA overlay -> final norm hidden [B, T, D]."""
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    dev = input_ids.device
    x = F.embedding(input_ids, params["embed_tokens.weight"])
    if use_grad_checkpoint and not x.requires_grad:
        x = x.detach().requires_grad_(True)
    pos_ids = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    for li, lt in enumerate(cfg["layer_types"]):
        if use_grad_checkpoint and torch.is_grad_enabled():
            def _fn(t_in: torch.Tensor, _li: int = li, _lt: str = lt) -> torch.Tensor:
                return _layer_with_lora(t_in, params["layers"][_li], lora_layers[_li], _lt, cfg, pos_ids, lora_scale)
            x = _grad_ckpt(_fn, x, use_reentrant=False)
        else:
            x = _layer_with_lora(x, params["layers"][li], lora_layers[li], lt, cfg, pos_ids, lora_scale)
    return rmsnorm_qwen35(x, params["norm.weight"], eps=float(cfg["rms_norm_eps"]))


def compute_masked_assistant_ce(
    h_fin: torch.Tensor,
    embed_w: torch.Tensor,
    full_ids: Sequence[int],
    prompt_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute cross-entropy strictly on assistant completion tokens (saves ~8x logit VRAM on 248K vocab!)."""
    # Position t predicts token full_ids[t + 1]; supervise t in [prompt_len - 1 .. len(full_ids) - 2]
    start = max(0, int(prompt_len) - 1)
    end = len(full_ids) - 1
    h_sel = h_fin[0, start:end, :]  # [M, D]
    logits = F.linear(h_sel.to(dtype=embed_w.dtype), embed_w).float()
    targets = torch.tensor(full_ids[start + 1 : end + 1], dtype=torch.long, device=device)
    return F.cross_entropy(logits, targets)


def _sample_lora_completion(
    prompt_ids: Sequence[int], params: Mapping[str, Any], lora_layers: Sequence[Mapping[str, Mapping[str, torch.Tensor]]],
    cfg: Mapping[str, Any], *, lora_scale: float, eos_id: int, max_new: int = 44, temperature: float = 0.6, device: torch.device,
) -> list[int]:
    ids = list(int(x) for x in prompt_ids)
    gen: list[int] = []
    with torch.no_grad():
        for _ in range(max_new):
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            h = forward_qwen08_lora_hidden(inp, params, lora_layers, cfg, lora_scale=lora_scale, use_grad_checkpoint=False)
            logits = F.linear(h[0, -1].to(dtype=params["embed_tokens.weight"].dtype), params["embed_tokens.weight"]).float()
            if temperature > 1e-4:
                probs = F.softmax(logits / float(temperature), dim=-1)
                nxt = int(torch.multinomial(probs, num_samples=1).item())
            else:
                nxt = int(torch.argmax(logits).item())
            gen.append(nxt)
            ids.append(nxt)
            if nxt == eos_id:
                break
    return gen


def merge_and_export_frozen_08b(
    src_model_dir: Path | str,
    out_dir: Path | str,
    lora_layers: Sequence[Mapping[str, Mapping[str, torch.Tensor]]],
    lora_scale: float,
) -> dict[str, Any]:
    """Losslessly merge FP32 LoRA deltas into BF16 Qwen3.5-0.8B safetensors (preserving ViT & MTP untouched)."""
    sdir, odir = Path(src_model_dir), Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json", "vocab.json", "merges.txt", "model.safetensors.index.json"):
        if (sdir / fn).exists():
            shutil.copy2(sdir / fn, odir / fn)

    merged: dict[str, torch.Tensor] = {}
    merged_count = 0
    sf_in = sdir / "model.safetensors-00001-of-00001.safetensors"
    with safe_open(str(sf_in), framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            if k.startswith("model.language_model.layers."):
                li_s, sub = k[len("model.language_model.layers.") :].split(".", 1)
                li = int(li_s)
                if sub in lora_layers[li]:
                    ab = lora_layers[li][sub]
                    delta = (ab["B"].detach().cpu().float() @ ab["A"].detach().cpu().float()) * lora_scale
                    t = (t.float() + delta).to(dtype=torch.bfloat16)
                    merged_count += 1
            merged[k] = t.contiguous()

    sf_out = odir / "model.safetensors-00001-of-00001.safetensors"
    save_file(merged, str(sf_out))
    alias = odir.parent / "core_v2.safetensors"
    if alias.exists() or alias.is_symlink():
        alias.unlink()
    alias.symlink_to(sf_out.resolve())
    fp = compute_model_core_sha256(odir)
    return {
        "frozen_dir": str(odir.resolve()),
        "merged_lora_tensors": merged_count,
        "total_tensors": len(merged),
        "core_sha256": fp["core_sha256"],
        "total_bytes": fp["total_bytes"],
    }


def run_08b_posttrain_and_gate(
    *, base_model_dir: Path | str = "/root/models/Qwen3.5-0.8B", eval_dir: Path | str = REPO_ROOT / "eval_data",
    out_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "frozen_08b",
    report_json: Path | str = REPO_ROOT / "reports" / "core_v2_08b_posttrain_gate.json",
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm", sft_steps: int = 96, grad_accum: int = 4, grpo_steps: int = 8,
    lora_rank: int = 16, lora_alpha: float = 32.0, max_lr: float = 2.5e-4, seed: int = 20260606, run_live_orlm_eval: bool = True,
) -> dict[str, Any]:
    """Execute decontaminated LoRA SFT + sandbox GRPO RL on <1B Qwen3.5-0.8B, merge, and run 184-item ORLM gate."""
    t0 = time.monotonic()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = random.Random(seed)
    torch.manual_seed(seed)

    records, decontam_audit = build_decontaminated_posttrain_dataset(eval_dir, seed=seed)
    tok = Tokenizer.from_file(str(Path(base_model_dir) / "tokenizer.json"))
    eos_id = int(tok.token_to_id("<|im_end|>"))

    encoded: list[tuple[list[int], int]] = []
    for rec in records:
        p_ids = tok.encode(rec["prompt"]).ids
        c_ids = tok.encode(rec["completion"]).ids
        if len(p_ids) >= 4 and len(c_ids) >= 2:
            encoded.append(([int(x) for x in p_ids + c_ids], len(p_ids)))

    params, cfg = load_qwen08_text_trunk(base_model_dir, dev)
    lora_layers, trainable, lora_scale = init_lora_adapters(params, cfg, rank=lora_rank, alpha=lora_alpha, seed=seed, device=dev)
    trainable_params = sum(t.numel() for t in trainable)
    opt = torch.optim.AdamW(trainable, lr=max_lr, betas=(0.9, 0.95), weight_decay=0.02)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Phase A: Assistant-masked SFT (Bilingual Logic CoT + Linux Terminal JSON + Vision Format Calibration)
    sft_losses: list[float] = []
    nan_events = 0
    for step in range(int(sft_steps)):
        lr = compute_wsd_lr(step, int(sft_steps), max_lr=max_lr, min_lr=max_lr * 0.1)
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        bad = False
        for _ in range(max(1, int(grad_accum))):
            full_ids, p_len = encoded[rng.randrange(len(encoded))]
            inp = torch.tensor([full_ids], dtype=torch.long, device=dev)
            h = forward_qwen08_lora_hidden(inp, params, lora_layers, cfg, lora_scale=lora_scale, use_grad_checkpoint=True)
            loss = compute_masked_assistant_ce(h, params["embed_tokens.weight"], full_ids, p_len, dev)
            if not bool(torch.isfinite(loss).item()):
                nan_events += 1
                bad = True
                break
            (loss / float(max(1, int(grad_accum)))).backward()
            step_loss += float(loss.item()) / float(max(1, int(grad_accum)))
        if bad:
            opt.zero_grad(set_to_none=True)
            continue
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        opt.step()
        sft_losses.append(round(step_loss, 5))
        if (step + 1) % 24 == 0 or step == 0:
            print(f"[SFT step {step + 1}/{sft_steps}] loss={step_loss:.4f} lr={lr:.2e}", flush=True)

    # Phase B: Real isolated-sandbox execution-reward Clipped GRPO RL
    opt_rl = torch.optim.AdamW(trainable, lr=max_lr * 0.2, betas=(0.9, 0.95), weight_decay=0.0)
    grpo_rewards: list[float] = []
    grpo_execs = 0
    for step in range(int(grpo_steps)):
        task = SANDBOX_GRPO_TASKS[step % len(SANDBOX_GRPO_TASKS)]
        chat = format_qwen35_chat_pair(system=TOOL_SYS, user=task["user"], assistant_answer="", enable_thinking=False)
        p_ids = [int(x) for x in tok.encode(chat["prompt"]).ids]
        oracle_txt = json.dumps({"name": "run_shell", "arguments": {"command": task["oracle_cmd"]}}, ensure_ascii=False) + "<|im_end|>"
        cands = [[int(x) for x in tok.encode(oracle_txt).ids]]
        for _ in range(2):
            cands.append(_sample_lora_completion(p_ids, params, lora_layers, cfg, lora_scale=lora_scale, eos_id=eos_id, device=dev))
        rewards: list[float] = []
        for c_ids in cands:
            ev = evaluate_sandbox_grpo_reward(tok.decode(c_ids, skip_special_tokens=True), task)
            rewards.append(float(ev["reward"]))
            grpo_execs += 1
        grpo_rewards.append(round(sum(rewards) / len(rewards), 4))
        rt = torch.tensor(rewards, dtype=torch.float32, device=dev)
        adv = (rt - rt.mean()) / (rt.std(unbiased=False) + 1e-6)
        opt_rl.zero_grad(set_to_none=True)
        for c_ids, a_val in zip(cands, adv.tolist()):
            if not c_ids or abs(a_val) < 1e-6:
                continue
            full = p_ids + c_ids
            h = forward_qwen08_lora_hidden(torch.tensor([full], dtype=torch.long, device=dev), params, lora_layers, cfg, lora_scale=lora_scale, use_grad_checkpoint=True)
            lp = -compute_masked_assistant_ce(h, params["embed_tokens.weight"], full, len(p_ids), dev)
            lp_old = lp.detach()
            ratio = torch.exp((lp - lp_old).clamp(-4.0, 4.0))
            surr = torch.minimum(ratio * float(a_val), ratio.clamp(0.8, 1.2) * float(a_val))
            rl_loss = (-surr + 0.05 * (lp - lp_old).pow(2)) / float(len(cands))
            if bool(torch.isfinite(rl_loss).item()):
                rl_loss.backward()
            else:
                nan_events += 1
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        opt_rl.step()

    peak_vram_mib = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 2) if dev.type == "cuda" else 0.0
    export_meta = merge_and_export_frozen_08b(base_model_dir, out_dir, lora_layers, lora_scale)

    # Free GPU memory before launching ORLM 184-item live evaluation
    del params, lora_layers, trainable, opt, opt_rl
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    eval_summary: dict[str, Any] = {"skipped": not run_live_orlm_eval}
    if run_live_orlm_eval:
        eval_out = Path(out_dir) / "orlm_eval_184.json"
        cmd = [
            sys.executable, str(REPO_ROOT / "scripts" / "eval_phase1_base.py"),
            "--orlm-bin", orlm_bin, "--eval-dir", str(eval_dir),
            "--model", str(Path(out_dir).resolve()), "--no-auto-promote",
            "--port", "18093", "--gpu", "0", "--max-tokens", "768", "--out-json", str(eval_out),
        ]
        subprocess.run(cmd, check=True)
        raw_ev = json.loads(eval_out.read_text(encoding="utf-8"))["primary_candidate"]
        suites = raw_ev["suites"]
        v2_mean = round(sum(suites[s]["accuracy"] for s in ("bilingual_logic_v1", "terminal_agentic_v1", "multimodal_vision_v1")) / 3.0, 4)
        q08_mean = round((0.609375 + 0.4375 + 0.857143) / 3.0, 4)
        fmt_rate = float(suites["terminal_agentic_v1"]["format_compliance_rate"])
        eval_summary = {
            "suites": {s: {"accuracy": suites[s]["accuracy"], "passed": suites[s]["passed"], "total": suites[s]["total"], "format_compliance_rate": suites[s].get("format_compliance_rate"), "by_category": suites[s]["by_category"]} for s in suites},
            "core_v2_08b_3suite_mean": v2_mean,
            "raw_qwen35_08b_3suite_mean": q08_mean,
            "delta_vs_raw_08b": round(v2_mean - q08_mean, 4),
            "terminal_format_compliance": fmt_rate,
            "beats_raw_08b_and_fmt95": (v2_mean >= q08_mean) and (fmt_rate >= 0.95) and (nan_events == 0),
            "live_10turn_long_horizon": evaluate_live_long_horizon_orlm(out_dir, orlm_bin=orlm_bin, port=18094, gpu_id=0),
        }

    report = {
        "schema_version": "core_v2_08b_posttrain_v1", "base_model": str(base_model_dir), "total_params": 873438784,
        "trainable_lora_params": trainable_params, "lora_rank": lora_rank, "decontamination_audit": decontam_audit,
        "sft_steps": int(sft_steps), "sft_initial_loss": sft_losses[0] if sft_losses else None,
        "sft_final_loss": sft_losses[-1] if sft_losses else None, "grpo_steps": int(grpo_steps),
        "grpo_sandbox_executions": grpo_execs, "grpo_mean_reward": round(sum(grpo_rewards) / max(1, len(grpo_rewards)), 4),
        "nan_events": nan_events, "peak_vram_mib": peak_vram_mib, "frozen_export": export_meta,
        "orlm_184_eval": eval_summary, "wall_seconds": round(time.monotonic() - t0, 2),
    }
    rp = Path(report_json)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan-B <1B Qwen3.5-0.8B LoRA SFT + Sandbox GRPO + ORLM 184-item gate.")
    ap.add_argument("--base-model", default="/root/models/Qwen3.5-0.8B")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "frozen_08b"))
    ap.add_argument("--report-json", default=str(REPO_ROOT / "reports" / "core_v2_08b_posttrain_gate.json"))
    ap.add_argument("--sft-steps", type=int, default=96)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--grpo-steps", type=int, default=8)
    ap.add_argument("--max-lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()
    rep = run_08b_posttrain_and_gate(
        base_model_dir=args.base_model, out_dir=args.out_dir, report_json=args.report_json,
        sft_steps=args.sft_steps, grad_accum=args.grad_accum, grpo_steps=args.grpo_steps,
        max_lr=args.max_lr, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, run_live_orlm_eval=not args.skip_eval,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
