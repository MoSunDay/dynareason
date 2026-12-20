#!/usr/bin/env python3
"""Pure-functional Stage-1 exit evaluation and live ORLM export parity gate for Core-v3-Fast (0 class)."""

from __future__ import annotations

import argparse
import json
import math
import re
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
from dynareason_v2.backbone.core_v3_orlm import (
    export_core_v3_to_orlm_dir,
    verify_core_v3_orlm_layer_parity_and_bench,
)
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3, state_sha256_fast
from dynareason_v2.data_pipeline.bash_multiturn_factory import CORE_V3_BASH_SYS

REPO_ROOT = Path(__file__).resolve().parents[3]

_LOGIC_PAIRS_20: tuple[tuple[str, str, str, str], ...] = (
    ("en_trans_1", "<|im_start|>user\nIf A < B and B < C, which one is the largest?<|im_end|>\n<|im_start|>assistant\n", "C is the largest.", "A is the largest."),
    ("en_trans_2", "<|im_start|>user\nIf X is taller than Y, and Y is taller than Z, who is the shortest?<|im_end|>\n<|im_start|>assistant\n", "Z is the shortest.", "X is the shortest."),
    ("en_arith_1", "<|im_start|>user\nWhat is 15 + 27?<|im_end|>\n<|im_start|>assistant\n", "15 + 27 = 42.", "15 + 27 = 32."),
    ("en_arith_2", "<|im_start|>user\nWhat is 8 multiplied by 7?<|im_end|>\n<|im_start|>assistant\n", "8 * 7 = 56.", "8 * 7 = 49."),
    ("en_bool_1", "<|im_start|>user\nIf it rains, the street gets wet. It is raining now. Is the street wet?<|im_end|>\n<|im_start|>assistant\n", "Yes, the street is wet.", "No, the street is completely dry."),
    ("en_bool_2", "<|im_start|>user\nIn Boolean logic, what is True AND False?<|im_end|>\n<|im_start|>assistant\n", "False.", "True."),
    ("en_code_1", "<|im_start|>user\nWhich HTTP status code means Not Found?<|im_end|>\n<|im_start|>assistant\n", "404 Not Found.", "200 OK."),
    ("en_code_2", "<|im_start|>user\nIn Linux, which exit code indicates a command succeeded without error?<|im_end|>\n<|im_start|>assistant\n", "Exit code 0 indicates success.", "Exit code 127 indicates success."),
    ("en_set_1", "<|im_start|>user\nAll dogs are mammals. Buddy is a dog. Is Buddy a mammal?<|im_end|>\n<|im_start|>assistant\n", "Yes, Buddy is a mammal.", "No, Buddy is a reptile."),
    ("en_order_1", "<|im_start|>user\nWhich number is greater: 1024 or 512?<|im_end|>\n<|im_start|>assistant\n", "1024 is greater than 512.", "512 is greater than 1024."),
    ("zh_trans_1", "<|im_start|>user\n如果甲比乙重，乙比丙重，那么谁最重？<|im_end|>\n<|im_start|>assistant\n", "甲最重。", "丙最重。"),
    ("zh_trans_2", "<|im_start|>user\n如果北京在沈阳南边，上海在北京南边，那么最北的城市是哪一个？<|im_end|>\n<|im_start|>assistant\n", "最北的城市是沈阳。", "最北的城市是上海。"),
    ("zh_arith_1", "<|im_start|>user\n计算 25 加 17 等于多少？<|im_end|>\n<|im_start|>assistant\n", "25 + 17 = 42。", "25 + 17 = 31。"),
    ("zh_arith_2", "<|im_start|>user\n如果一个文件有 100 行，删除 35 行后还剩多少行？<|im_end|>\n<|im_start|>assistant\n", "还剩 65 行。", "还剩 135 行。"),
    ("zh_bool_1", "<|im_start|>user\n只有通过全部单元测试才能发布。现在测试失败了，能否发布？<|im_end|>\n<|im_start|>assistant\n", "不能发布，因为测试未通过。", "可以立即发布，无需修复测试。"),
    ("zh_bool_2", "<|im_start|>user\n在逻辑运算中，真 OR 假 的结果是什么？<|im_end|>\n<|im_start|>assistant\n", "结果是真（True）。", "结果是假（False）。"),
    ("zh_ops_1", "<|im_start|>user\nHTTP 状态码 200 和 404 分别表示什么？<|im_end|>\n<|im_start|>assistant\n", "200 表示请求成功，404 表示资源未找到。", "200 表示服务器崩溃，404 表示登录成功。"),
    ("zh_ops_2", "<|im_start|>user\nLinux 中 grep 命令的主要用途是什么？<|im_end|>\n<|im_start|>assistant\n", "grep 用于在文本或文件中搜索匹配指定模式的行。", "grep 用于格式化硬盘分区表。"),
    ("zh_set_1", "<|im_start|>user\n所有偶数都能被 2 整除。18 是偶数，18 能被 2 整除吗？<|im_end|>\n<|im_start|>assistant\n", "能，18 可以被 2 整除。", "不能，18 是奇数。"),
    ("zh_order_1", "<|im_start|>user\n端口 8081 和端口 8080 哪个端口号更大？<|im_end|>\n<|im_start|>assistant\n", "8081 更大。", "8080 更大。"),
)

_BASH_GEN_PROMPTS_20: tuple[str, ...] = (
    "检查当前目录文件并查看 app.conf 内容。",
    "统计 logs/server.log 中 ERROR 出现的行数。",
    "查看 conf/service.json 并找出监听端口。",
    "运行 pytest 检查 tests/test_core.py 是否通过。",
    "查看 nginx.conf 中 upstream 配置段。",
    "查找 src 目录下所有 Python 文件列表。",
    "读取 data/metrics.csv 的前 20 行内容。",
    "检查 scripts/deploy.sh 是否有执行权限。",
    "统计 report.jsonl 的总行数并输出最后 5 行。",
    "检查 git status 与最近 3 条提交日志。",
    "Inspect conf/app.json and print its contents.",
    "Count lines matching WARN inside logs/worker.log.",
    "List all files in the current workspace with sizes.",
    "Check Python version and run unit tests under tests/.",
    "Find all .json files under configs/ directory.",
    "Read the last 30 lines of logs/access.log.",
    "Check disk usage of the current directory.",
    "Search for port 8081 inside conf/router.toml.",
    "Show line numbers for scripts/check.py.",
    "Verify JSON syntax of config/settings.json using python3.",
)

_QA_PREVIEW_PROMPTS: tuple[tuple[str, str], ...] = (
    ("zh_http_404", "<|im_start|>user\n请简短说明 HTTP 404 状态码的含义。<|im_end|>\n<|im_start|>assistant\n"),
    ("zh_logic_abc", "<|im_start|>user\n如果 A > B 且 B > C，那么 A、B、C 谁最大？<|im_end|>\n<|im_start|>assistant\n"),
    ("en_logic_abc", "<|im_start|>user\nIf A < B and B < C, which is largest?<|im_end|>\n<|im_start|>assistant\n"),
    ("en_bash_grep", "<|im_start|>user\nWhat does the Linux command grep do?<|im_end|>\n<|im_start|>assistant\n"),
    ("zh_bash_call", f"<|im_start|>system\n{CORE_V3_BASH_SYS}<|im_end|>\n<|im_start|>user\n检查 conf/app.json 并统计 logs/app.log 中的 ERROR 数量。<|im_end|>\n<|im_start|>assistant\n"),
    ("en_bash_call", f"<|im_start|>system\n{CORE_V3_BASH_SYS}<|im_end|>\n<|im_start|>user\nCheck logs/error.log and count CRITICAL lines using bash.<|im_end|>\n<|im_start|>assistant\n"),
)


def _seq_avg_logp(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    tok: Tokenizer,
    prompt: str,
    completion: str,
    device: torch.device,
) -> float:
    v_sz = int(cfg["vocab_size"])
    p_ids = [i % v_sz for i in tok.encode(prompt).ids]
    c_ids = [i % v_sz for i in tok.encode(completion).ids]
    if not c_ids:
        return -1e9
    full = p_ids + c_ids
    x = torch.tensor([full[:-1]], device=device, dtype=torch.long)
    y = torch.tensor([full[1:]], device=device, dtype=torch.long)
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
        logits = forward_core_v3(x, params, cfg, loop_steps=1)["logits"].float()
    logp = F.log_softmax(logits, dim=-1)
    tok_lp = logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]
    start = max(0, len(p_ids) - 1)
    return float(tok_lp[start : start + len(c_ids)].mean().item())


def _greedy_decode(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    tok: Tokenizer,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int = 64,
) -> str:
    eos_id = int(tok.token_to_id("<|im_end|>") or 2)
    v_sz = int(cfg["vocab_size"])
    ids = [i % v_sz for i in tok.encode(prompt).ids]
    gen: list[int] = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            x = torch.tensor([ids[-512:]], device=device, dtype=torch.long)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = forward_core_v3(x, params, cfg, loop_steps=1)["logits"]
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            if nxt == eos_id:
                break
            gen.append(nxt)
            ids.append(nxt)
    return tok.decode(gen, skip_special_tokens=False)


def parse_single_turn_bash_json(text: str) -> dict[str, Any]:
    """Parse optional <think>...</think> followed by a valid run_shell JSON tool call."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if not m:
        return {"valid": False, "reason": "no_json_object", "raw": text[:200]}
    raw_obj = m.group(0)
    try:
        obj = json.loads(raw_obj)
    except Exception as exc:
        return {"valid": False, "reason": f"json_parse_error:{exc}", "raw": text[:200]}
    if not isinstance(obj, dict):
        return {"valid": False, "reason": "not_dict", "raw": text[:200]}
    name = obj.get("name")
    args = obj.get("arguments")
    cmd = args.get("command") if isinstance(args, dict) else None
    ok = (name == "run_shell") and isinstance(cmd, str) and bool(cmd.strip())
    return {"valid": bool(ok), "name": name, "command": cmd, "raw": text[:200]}


def eval_full_val_bin(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    val_bin: Path,
    *,
    device: torch.device,
    seq_len: int = 1024,
    num_chunks: int = 64,
) -> dict[str, float]:
    arr = np.memmap(val_bin, dtype=np.uint16, mode="r")
    v_sz = int(cfg["vocab_size"])
    total_chunks = max(1, (int(arr.size) - 1) // seq_len)
    stride = max(1, total_chunks // num_chunks)
    idxs = [i * stride for i in range(min(num_chunks, total_chunks))]
    losses: list[float] = []
    with torch.no_grad():
        for ci in idxs:
            s = ci * seq_len
            if s + seq_len + 1 > int(arr.size):
                break
            x = torch.from_numpy(arr[s : s + seq_len].astype(np.int64) % v_sz).unsqueeze(0).to(device)
            y = torch.from_numpy(arr[s + 1 : s + seq_len + 1].astype(np.int64) % v_sz).unsqueeze(0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = forward_core_v3(x, params, cfg, loop_steps=1)["logits"]
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
            losses.append(float(loss.item()))
    mean_loss = float(sum(losses) / max(1, len(losses)))
    return {
        "val_chunks": len(losses),
        "val_tokens_evaluated": len(losses) * seq_len,
        "val_loss": round(mean_loss, 6),
        "val_ppl": round(math.exp(min(mean_loss, 20.0)), 4),
    }


def run_stage1_exit_eval(
    *,
    ckpt_path: Path,
    shards_dir: Path,
    orlm_export_dir: Path,
    report_path: Path,
    curve_path: Path,
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    device: str = "cuda:0",
    run_orlm_verify: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ckpt.get("meta", ckpt)
    model_state = ckpt.get("model", ckpt.get("model_state"))
    cfg = make_core_v3_config(str(meta.get("tier", "fast")), vision_enabled=False)
    params = init_core_v3_params(cfg, seed=0, dtype=torch.float32)
    apply_flat_state_to_core_v3(params, model_state)
    for k in ("embed_tokens.weight", "norm.weight"):
        params[k] = params[k].to(dev)
    params["layers"] = [{kk: vv.to(dev) for kk, vv in lw.items()} for lw in params["layers"]]
    ckpt_sha = state_sha256_fast(model_state)
    tok = Tokenizer.from_file(str(shards_dir / "tokenizer.json"))

    val_metrics = eval_full_val_bin(params, cfg, shards_dir / "val.bin", device=dev, seq_len=1024, num_chunks=64)

    logic_rows: list[dict[str, Any]] = []
    for lid, prompt, good, bad in _LOGIC_PAIRS_20:
        lp_g = _seq_avg_logp(params, cfg, tok, prompt, good, dev)
        lp_b = _seq_avg_logp(params, cfg, tok, prompt, bad, dev)
        logic_rows.append({
            "id": lid, "passed": lp_g > lp_b,
            "logp_good": round(lp_g, 4), "logp_bad": round(lp_b, 4), "margin": round(lp_g - lp_b, 4),
        })
    logic_acc = sum(1 for r in logic_rows if r["passed"]) / len(logic_rows)

    bash_gen_rows: list[dict[str, Any]] = []
    for idx, req in enumerate(_BASH_GEN_PROMPTS_20):
        prompt = f"<|im_start|>system\n{CORE_V3_BASH_SYS}<|im_end|>\n<|im_start|>user\n{req}<|im_end|>\n<|im_start|>assistant\n"
        gen_txt = _greedy_decode(params, cfg, tok, prompt, device=dev, max_new_tokens=96)
        parsed = parse_single_turn_bash_json(gen_txt)
        bash_gen_rows.append({"id": f"bash_{idx:02d}", "prompt": req, **parsed})
    bash_gen_valid_rate = sum(1 for r in bash_gen_rows if r["valid"]) / len(bash_gen_rows)

    qa_previews = {
        name: _greedy_decode(params, cfg, tok, prompt, device=dev, max_new_tokens=64)
        for name, prompt in _QA_PREVIEW_PROMPTS
    }

    # Free GPU before ORLM export & CUDA bench so both have plenty of headroom alongside orlm :8081
    cpu_params = init_core_v3_params(cfg, seed=0, dtype=torch.float32)
    apply_flat_state_to_core_v3(cpu_params, model_state)
    del params
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    export_info = export_core_v3_to_orlm_dir(
        cpu_params, cfg, orlm_export_dir, tokenizer_dir=shards_dir, dtype=torch.bfloat16,
    )
    orlm_verify: dict[str, Any] = {"skipped": True}
    if run_orlm_verify:
        orlm_verify = verify_core_v3_orlm_layer_parity_and_bench(
            cpu_params, cfg, orlm_bin=orlm_bin, tokenizer_dir=shards_dir,
            check_layers=(1, 4, 8, int(cfg["num_hidden_layers"])), gpu_id=0, run_bench=True,
        )

    curve = json.loads(curve_path.read_text(encoding="utf-8")) if curve_path.exists() else {}
    gates = {
        "external_weights_zero": bool(curve.get("external_weights_loaded", False) is False),
        "zero_nan": int(meta.get("nan_steps", 0)) == 0 and int(curve.get("nan_steps", 0)) == 0,
        "val_ppl_converged_below_15": float(val_metrics["val_ppl"]) < 15.0,
        "basic_logic_ge_70pct": logic_acc >= 0.70,
        "bash_json_gen_ge_95pct": bash_gen_valid_rate >= 0.95,
        "orlm_export_parity_and_bench_ok": bool(orlm_verify.get("ok", False)) if run_orlm_verify else True,
    }
    report = {
        "ok": all(gates.values()),
        "tier": cfg["tier"],
        "text_params": count_core_v3_params(cfg)["text_backbone_params"],
        "checkpoint_path": str(ckpt_path),
        "checkpoint_step": int(meta.get("step", 0)),
        "checkpoint_tokens_seen": int(meta.get("tokens_seen", 0)),
        "checkpoint_nan_steps": int(meta.get("nan_steps", 0)),
        "checkpoint_state_sha256_prefix": ckpt_sha[:16],
        "initial_val_ppl": curve.get("initial_val_ppl"),
        "full_val_metrics": val_metrics,
        "basic_logic_20_acc": round(logic_acc, 4),
        "basic_logic_20_passed": sum(1 for r in logic_rows if r["passed"]),
        "basic_logic_20_total": len(logic_rows),
        "basic_logic_20_details": logic_rows,
        "bash_json_gen_20_valid_rate": round(bash_gen_valid_rate, 4),
        "bash_json_gen_20_valid": sum(1 for r in bash_gen_rows if r["valid"]),
        "bash_json_gen_20_total": len(bash_gen_rows),
        "bash_json_gen_20_samples": bash_gen_rows,
        "qa_greedy_previews": qa_previews,
        "orlm_export": export_info,
        "orlm_live_verify": orlm_verify,
        "gates": gates,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Stage-1 exit evaluation and live ORLM parity gate.")
    ap.add_argument("--ckpt", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage1_proto_350m/latest.pt")
    ap.add_argument("--shards-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/open_qwen_shards")
    ap.add_argument("--orlm-export-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage1_proto_350m/orlm_export")
    ap.add_argument("--curve-report", type=Path, default=REPO_ROOT / "reports/core_v3_fast_stage1_curve.json")
    ap.add_argument("--out-report", type=Path, default=REPO_ROOT / "reports/core_v3_fast_stage1_exit_eval.json")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-orlm-verify", action="store_true")
    args = ap.parse_args(argv)
    rep = run_stage1_exit_eval(
        ckpt_path=args.ckpt, shards_dir=args.shards_dir, orlm_export_dir=args.orlm_export_dir,
        report_path=args.out_report, curve_path=args.curve_report,
        device=args.device, run_orlm_verify=(not args.skip_orlm_verify),
    )
    print(json.dumps({k: v for k, v in rep.items() if k not in ("basic_logic_20_details", "bash_json_gen_20_samples")}, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
