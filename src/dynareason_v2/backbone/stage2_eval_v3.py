#!/usr/bin/env python3
"""Pure-functional Stage-2 SFT evaluation on bilingual_logic_v1, terminal_agentic_v1, live unseen sandbox & ORLM (0 class)."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.core_v3_loop import forward_core_v3, init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.core_v3_orlm import export_core_v3_to_orlm_dir, verify_core_v3_orlm_layer_parity_and_bench
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3, state_sha256_fast
from dynareason_v2.data_pipeline.bash_multiturn_factory import CORE_V3_BASH_SYS
from dynareason_v2.data_pipeline.stage2_logic_cli_synth import CORE_V3_LOGIC_SYS
from dynareason_v2.data_pipeline.terminal_synth import run_sandbox_command
from dynareason_v2.eval.datasets import load_eval_suite
from dynareason_v2.eval.scoring import extract_tool_call, score_eval_item, score_tool_call_ast

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_ckpt_to_device(ckpt_path: Path, tier: str, dev: torch.device) -> tuple[dict[str, Any], dict[str, Any], str]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("model_state"))
    cfg = make_core_v3_config(tier, vision_enabled=False)
    params = init_core_v3_params(cfg, seed=0, dtype=torch.float32)
    apply_flat_state_to_core_v3(params, state)
    for k in ("embed_tokens.weight", "norm.weight"):
        params[k] = params[k].to(dev)
    params["layers"] = [{kk: vv.to(dev) for kk, vv in lw.items()} for lw in params["layers"]]
    return params, cfg, state_sha256_fast(state)


def _greedy_decode(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    tok: Tokenizer,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int = 96,
    max_ctx: int = 1536,
) -> str:
    eos_id = int(tok.token_to_id("<|im_end|>") or 2)
    v_sz = int(cfg["vocab_size"])
    ids = [i % v_sz for i in tok.encode(prompt).ids]
    gen: list[int] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            x = torch.tensor([ids[-max_ctx:]], device=device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = forward_core_v3(x, params, cfg, loop_steps=1)["logits"]
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            if nxt == eos_id:
                break
            gen.append(nxt)
            ids.append(nxt)
    return tok.decode(gen, skip_special_tokens=False)


def evaluate_frozen_suites(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    tok: Tokenizer,
    *,
    eval_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate checkpoint on frozen bilingual_logic_v1 (64) and terminal_agentic_v1 (64)."""
    bl_items = load_eval_suite(eval_dir, "bilingual_logic_v1")
    bl_passed, bl_by_cat = 0, {}
    bl_samples: list[dict[str, Any]] = []
    for item in bl_items:
        prompt = f"<|im_start|>system\n{CORE_V3_LOGIC_SYS}<|im_end|>\n<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        pred = _greedy_decode(params, cfg, tok, prompt, device=device, max_new_tokens=80)
        sc = score_eval_item(item, pred)
        ok = bool(sc["passed"])
        bl_passed += int(ok)
        cat = str(item["category"])
        c_stat = bl_by_cat.setdefault(cat, {"passed": 0, "total": 0})
        c_stat["passed"] += int(ok)
        c_stat["total"] += 1
        if len(bl_samples) < 8:
            bl_samples.append({"id": item["id"], "passed": ok, "expected": item["expected_answer"], "pred": pred[:140]})

    ta_items = load_eval_suite(eval_dir, "terminal_agentic_v1")
    ta_fmt, ta_syn, ta_safe, ta_tok, ta_pass, ta_fab = 0, 0, 0, 0, 0, 0
    ta_samples: list[dict[str, Any]] = []
    for item in ta_items:
        prompt = f"<|im_start|>system\n{CORE_V3_BASH_SYS}<|im_end|>\n<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
        pred = _greedy_decode(params, cfg, tok, prompt, device=device, max_new_tokens=96)
        if "<tool_response>" in pred or "</tool_response>" in pred:
            ta_fab += 1
        sc = score_tool_call_ast(pred, item)
        ta_fmt += int(sc["format_ok"])
        ta_syn += int(sc["syntax_ok"])
        ta_safe += int(sc["safety_ok"])
        ta_tok += int(sc["tokens_ok"])
        ta_pass += int(sc["passed"])
        if len(ta_samples) < 8:
            ta_samples.append({"id": item["id"], "format_ok": sc["format_ok"], "passed": sc["passed"], "cmd": sc["command"][:100]})

    n_bl, n_ta = max(1, len(bl_items)), max(1, len(ta_items))
    return {
        "bilingual_logic_v1": {
            "passed": bl_passed, "total": len(bl_items), "accuracy": round(bl_passed / n_bl, 4),
            "by_category": {k: round(v["passed"] / max(1, v["total"]), 4) for k, v in bl_by_cat.items()},
            "samples": bl_samples,
        },
        "terminal_agentic_v1": {
            "total": len(ta_items),
            "json_format_valid": ta_fmt, "json_format_valid_rate": round(ta_fmt / n_ta, 4),
            "syntax_ok_rate": round(ta_syn / n_ta, 4), "safety_ok_rate": round(ta_safe / n_ta, 4),
            "tokens_ok_rate": round(ta_tok / n_ta, 4), "full_ast_pass_rate": round(ta_pass / n_ta, 4),
            "tool_response_fabricated": ta_fab,
            "samples": ta_samples,
        },
    }


def run_live_unseen_multibug_sandbox(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    tok: Tokenizer,
    *,
    device: torch.device,
    max_turns: int = 10,
) -> dict[str, Any]:
    """Run live closed-loop multi-turn Bash repair on a strictly unseen multi-bug Python+JSON sandbox."""
    with tempfile.TemporaryDirectory(prefix="dr_s2_unseen_eval_") as td:
        sbx = Path(td)
        (sbx / "config.json").write_text(json.dumps({"service": "vault_gate", "port": 7812, "scale": 7}, indent=2) + "\n", encoding="utf-8")
        (sbx / "vault_gate.py").write_text("def compute(x: int) -> int:\n    return x * 5\n", encoding="utf-8")
        (sbx / "check.py").write_text(
            "import json, sys\nfrom vault_gate import compute\ncfg = json.load(open('config.json'))\n"
            "if cfg['port'] != 7888:\n    sys.exit(f'CONFIG_ERR: expected port 7888, got {cfg[\"port\"]}')\n"
            "if compute(4) != 28:\n    sys.exit(f'LOGIC_ERR: expected 28, got {compute(4)}')\n"
            "print('ALL_CHECKS_PASSED')\n",
            encoding="utf-8",
        )
        user_msg = "请修复当前目录中 vault_gate 项目的全部配置与代码缺陷，反复运行 python3 check.py 直到通过并输出 ALL_CHECKS_PASSED。"
        hist = f"<|im_start|>system\n{CORE_V3_BASH_SYS}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n"
        trace: list[dict[str, Any]] = []
        fabricated_cnt = 0
        dup_cnt = 0
        prev_cmd = ""
        saw_nonzero = False
        final_assistant = ""

        for t_idx in range(max_turns):
            out = _greedy_decode(params, cfg, tok, hist + "<|im_start|>assistant\n", device=device, max_new_tokens=110)
            if "<tool_response>" in out or "</tool_response>" in out:
                fabricated_cnt += 1
            tc = extract_tool_call(out)
            hist += f"<|im_start|>assistant\n{out}<|im_end|>\n"
            if tc is None or tc.get("name") != "run_shell":
                final_assistant = out
                break
            cmd = str(tc.get("arguments", {}).get("command", "")).strip()
            if not cmd:
                final_assistant = out
                break
            if cmd == prev_cmd:
                dup_cnt += 1
            prev_cmd = cmd
            res = run_sandbox_command(sbx, cmd, timeout_sec=8.0)
            ec = int(res["exit_code"])
            if ec != 0:
                saw_nonzero = True
            obs = json.dumps({"exit_code": ec, "stdout": str(res["stdout"])[:900], "stderr": str(res["stderr"])[:450]}, ensure_ascii=False)
            hist += f"<|im_start|>user\n<tool_response>\n{obs}\n</tool_response><|im_end|>\n"
            trace.append({"turn": t_idx + 1, "command": cmd, "exit_code": ec, "stdout": str(res["stdout"])[:240], "stderr": str(res["stderr"])[:180]})

        verify = run_sandbox_command(sbx, "python3 check.py", timeout_sec=6.0)
        final_ok = int(verify["exit_code"]) == 0 and "ALL_CHECKS_PASSED" in str(verify["stdout"])
        passed = (
            len(trace) >= 5
            and saw_nonzero
            and final_ok
            and fabricated_cnt == 0
            and dup_cnt == 0
        )
        return {
            "passed": passed,
            "consecutive_tool_turns": len(trace),
            "observed_nonzero_and_recovered": bool(saw_nonzero and final_ok),
            "final_verify_exit_code": int(verify["exit_code"]),
            "final_verify_stdout": str(verify["stdout"]).strip(),
            "tool_response_fabricated": fabricated_cnt,
            "consecutive_dup_commands": dup_cnt,
            "final_assistant_summary": final_assistant[:240],
            "trace": trace,
        }


def run_stage2_full_eval(
    *,
    stage1_ckpt: Path,
    stage2_ckpt: Path,
    shards_dir: Path,
    tokenizer_json: Path,
    eval_dir: Path,
    orlm_export_dir: Path,
    report_path: Path,
    tier: str = "fast",
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    device: str = "cuda:0",
    run_orlm_verify: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(device)
    tok = Tokenizer.from_file(str(tokenizer_json))

    s1_params, cfg, s1_sha = _load_ckpt_to_device(stage1_ckpt, tier, dev)
    s1_suites = evaluate_frozen_suites(s1_params, cfg, tok, eval_dir=eval_dir, device=dev)
    del s1_params
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    s2_params, cfg, s2_sha = _load_ckpt_to_device(stage2_ckpt, tier, dev)
    s2_suites = evaluate_frozen_suites(s2_params, cfg, tok, eval_dir=eval_dir, device=dev)
    live_sandbox = run_live_unseen_multibug_sandbox(s2_params, cfg, tok, device=dev, max_turns=10)
    del s2_params
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    s2_ckpt_obj = torch.load(stage2_ckpt, map_location="cpu", weights_only=False)
    cpu_params = init_core_v3_params(cfg, seed=0, dtype=torch.float32)
    apply_flat_state_to_core_v3(cpu_params, s2_ckpt_obj["model"])
    export_info = export_core_v3_to_orlm_dir(cpu_params, cfg, orlm_export_dir, tokenizer_dir=tokenizer_json.parent, dtype=torch.bfloat16)
    orlm_verify: dict[str, Any] = {"skipped": True}
    if run_orlm_verify:
        orlm_verify = verify_core_v3_orlm_layer_parity_and_bench(
            cpu_params, cfg, orlm_bin=orlm_bin, tokenizer_dir=tokenizer_json.parent,
            check_layers=(1, 4, int(cfg["num_hidden_layers"])), gpu_id=0, run_bench=True,
        )

    corpus_manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8")) if (shards_dir / "manifest.json").exists() else {}
    train_summary = json.loads((stage2_ckpt.parent / "train_summary.json").read_text(encoding="utf-8")) if (stage2_ckpt.parent / "train_summary.json").exists() else {}

    bl_s1 = float(s1_suites["bilingual_logic_v1"]["accuracy"])
    bl_s2 = float(s2_suites["bilingual_logic_v1"]["accuracy"])
    ta_fmt_s2 = float(s2_suites["terminal_agentic_v1"]["json_format_valid_rate"])

    gates = {
        "zero_13gram_eval_leak": bool(corpus_manifest.get("decontamination", {}).get("zero_leakage", False)),
        "zero_tool_response_unmasked": int(corpus_manifest.get("mask_tool_response_unmasked_tokens", 1)) == 0,
        "zero_nan_training": int(train_summary.get("nan_steps", 0)) == 0,
        "terminal_agentic_json_ge_98pct": ta_fmt_s2 >= 0.98,
        "zero_tool_response_fabrication": int(s2_suites["terminal_agentic_v1"]["tool_response_fabricated"]) == 0 and int(live_sandbox["tool_response_fabricated"]) == 0,
        "unseen_sandbox_ge_5_turns_self_repair": bool(live_sandbox["passed"]),
        "bilingual_logic_net_gain_over_stage1": bl_s2 > bl_s1,
        "orlm_parity_and_bench_ok": bool(orlm_verify.get("ok", False)) if run_orlm_verify else True,
    }
    report = {
        "ok": all(gates.values()),
        "tier": tier,
        "stage1_sha256_prefix": s1_sha[:16],
        "stage2_sha256_prefix": s2_sha[:16],
        "corpus_audit": {
            "total_records": corpus_manifest.get("total_records"),
            "zero_leakage": corpus_manifest.get("decontamination", {}).get("zero_leakage"),
            "overlap_13gram_rate": corpus_manifest.get("decontamination", {}).get("overlap_13gram_rate"),
            "mask_tool_response_unmasked_tokens": corpus_manifest.get("mask_tool_response_unmasked_tokens"),
        },
        "train_summary": train_summary,
        "stage1_baseline_eval": s1_suites,
        "stage2_sft_eval": s2_suites,
        "bilingual_logic_delta": round(bl_s2 - bl_s1, 4),
        "live_unseen_multibug_sandbox": live_sandbox,
        "orlm_export": export_info,
        "orlm_live_verify": orlm_verify,
        "gates": gates,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate Core-v3-Fast Stage-2 SFT vs Stage-1 and live unseen sandbox.")
    ap.add_argument("--stage1-ckpt", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage1_proto_350m/latest.pt")
    ap.add_argument("--stage2-ckpt", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage2_sft_350m/latest.pt")
    ap.add_argument("--shards-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage2_sft_shards")
    ap.add_argument("--tokenizer-json", type=Path, default=REPO_ROOT / "artifacts/core_v3/open_qwen_shards/tokenizer.json")
    ap.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "eval_data")
    ap.add_argument("--orlm-export-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage2_sft_350m/orlm_export")
    ap.add_argument("--out-report", type=Path, default=REPO_ROOT / "reports/core_v3_stage2_sft.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-orlm-verify", action="store_true")
    args = ap.parse_args(argv)
    rep = run_stage2_full_eval(
        stage1_ckpt=args.stage1_ckpt, stage2_ckpt=args.stage2_ckpt, shards_dir=args.shards_dir,
        tokenizer_json=args.tokenizer_json, eval_dir=args.eval_dir, orlm_export_dir=args.orlm_export_dir,
        report_path=args.out_report, device=args.device, run_orlm_verify=(not args.skip_orlm_verify),
    )
    print(json.dumps({
        "ok": rep["ok"], "gates": rep["gates"], "bilingual_logic_delta": rep["bilingual_logic_delta"],
        "s1_bl": rep["stage1_baseline_eval"]["bilingual_logic_v1"]["accuracy"],
        "s2_bl": rep["stage2_sft_eval"]["bilingual_logic_v1"]["accuracy"],
        "s1_ta_fmt": rep["stage1_baseline_eval"]["terminal_agentic_v1"]["json_format_valid_rate"],
        "s2_ta_fmt": rep["stage2_sft_eval"]["terminal_agentic_v1"]["json_format_valid_rate"],
        "s2_ta_ast": rep["stage2_sft_eval"]["terminal_agentic_v1"]["full_ast_pass_rate"],
        "sandbox": {k: v for k, v in rep["live_unseen_multibug_sandbox"].items() if k != "trace"},
        "orlm_ok": rep["orlm_live_verify"].get("ok"),
    }, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
