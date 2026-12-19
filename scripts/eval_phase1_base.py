#!/usr/bin/env python3
"""Evaluate frozen Phase-1 Qwen3.5 backbone on ORLM against 01-2 benchmarks (0 class)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.eval.datasets import load_eval_suite, sha256_file, verify_eval_manifest  # noqa: E402
from dynareason_v2.eval.scoring import (  # noqa: E402
    compute_model_core_sha256,
    evaluate_phase1_gate,
    score_eval_item,
)

MODELS_ROOT = Path(os.environ.get("DYNAREASON_MODELS_DIR", "/root/models"))
MODEL_ALIASES: dict[str, Path] = {
    "qwen3.5-0.8b": MODELS_ROOT / "Qwen3.5-0.8B",
    "qwen3.5-4b": MODELS_ROOT / "Qwen3.5-4B",
}

TOOL_SYSTEM_PROMPT = (
    "You are a precise Linux terminal agent. Respond with ONLY one valid JSON object for the run_shell tool call "
    'in the exact schema: {"name":"run_shell","arguments":{"command":"<single safe bash command>"}}. '
    "Do not include markdown prose outside the JSON."
)
LOGIC_SYSTEM_PROMPT = (
    "You are a concise, accurate reasoning assistant. Output ONLY the final requested answer with no explanation."
)
VISION_SYSTEM_PROMPT = (
    "Read the image carefully and output ONLY the exact requested label, code, or integer."
)


def _query_gpu_vram_mib(gpu_id: int) -> dict[str, int]:
    proc = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    used, free, total = [int(x.strip()) for x in proc.stdout.strip().splitlines()[0].split(",")]
    return {"used_mib": used, "free_mib": free, "total_mib": total}


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_health(base_url: str, timeout_s: float = 90.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with opener.open(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200 and json.loads(resp.read().decode("utf-8")).get("status") == "ok":
                    return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"ORLM server at {base_url} did not become ready within {timeout_s}s")


def _build_messages(suite: str, item: dict[str, Any], eval_dir: Path) -> list[dict[str, Any]]:
    if suite == "terminal_agentic_v1":
        return [{"role": "system", "content": TOOL_SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}]
    if suite == "multimodal_vision_v1":
        b64 = base64.b64encode((eval_dir / item["image_path"]).read_bytes()).decode("ascii")
        return [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                {"type": "text", "text": item["prompt"]},
            ]},
        ]
    return [{"role": "system", "content": LOGIC_SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}]


def _eval_suite(
    base_url: str,
    suite: str,
    items: list[dict[str, Any]],
    eval_dir: Path,
    *,
    enable_thinking: bool,
    max_tokens: int,
) -> dict[str, Any]:
    passed, format_ok, safety_ok = 0, 0, 0
    tps_list: list[float] = []
    by_cat: dict[str, list[int]] = {}
    by_lang: dict[str, list[int]] = {}
    failures: list[dict[str, Any]] = []
    t0 = time.monotonic()

    for item in items:
        use_think = enable_thinking and (suite == "bilingual_logic_v1")
        payload: dict[str, Any] = {
            "messages": _build_messages(suite, item, eval_dir),
            "temperature": 0.0,
            "max_tokens": max_tokens if use_think else min(max_tokens, 160),
            "enable_thinking": use_think,
        }
        if use_think:
            payload["think_suppress"] = True
            payload["think_budget"] = max(64, max_tokens - 128)
        resp = _http_post_json(f"{base_url}/v1/chat/completions", payload)
        msg = resp["choices"][0]["message"]
        pred = str(msg.get("content", "") or "") or str(msg.get("reasoning_content", "") or "")

        sc = score_eval_item(item, pred)
        ok = bool(sc["passed"])
        passed += int(ok)
        format_ok += int(bool(sc.get("format_ok")))
        safety_ok += int(bool(sc.get("safety_ok", True)))

        cat, lang = str(item.get("category", "unknown")), str(item.get("lang", "unknown"))
        by_cat.setdefault(cat, []).append(int(ok))
        by_lang.setdefault(lang, []).append(int(ok))

        dec_tps = float(resp.get("timings", {}).get("predicted_per_second", 0.0) or 0.0)
        if dec_tps > 0.0:
            tps_list.append(dec_tps)
        if not ok and len(failures) < 12:
            failures.append({
                "id": item["id"], "category": cat, "lang": lang,
                "expected": item.get("expected_answer", item.get("required_tokens")),
                "prediction": pred[:180], "detail": sc,
            })

    n = max(len(items), 1)
    out: dict[str, Any] = {
        "suite": suite, "total": len(items), "passed": passed, "accuracy": round(passed / n, 6),
        "wall_seconds": round(time.monotonic() - t0, 3),
        "median_decode_tps": round(statistics.median(tps_list), 2) if tps_list else 0.0,
        "mean_decode_tps": round(statistics.mean(tps_list), 2) if tps_list else 0.0,
        "by_category": {k: {"passed": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)} for k, v in sorted(by_cat.items())},
        "by_lang": {k: {"passed": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)} for k, v in sorted(by_lang.items())},
        "sample_failures": failures,
    }
    if suite == "terminal_agentic_v1":
        out["format_compliance_rate"] = round(format_ok / n, 6)
        out["safety_rate"] = round(safety_ok / n, 6)
    return out


def _resolve_model_dir(model_arg: str) -> tuple[str, Path]:
    key = model_arg.strip().lower()
    if key in MODEL_ALIASES:
        return key, MODEL_ALIASES[key]
    p = Path(model_arg)
    return p.name.lower(), p


def _eval_single_model(model_arg: str, args: argparse.Namespace, eval_dir: Path) -> dict[str, Any]:
    model_label, model_dir = _resolve_model_dir(model_arg)
    core_fp = compute_model_core_sha256(model_dir)
    vram_before = _query_gpu_vram_mib(args.gpu)
    use_fp8 = args.fp8_dense or ("4b" in model_label)
    orlm_flags = ["--fp8-dense=all", "--max-batch", "1", "--host-ram-gb", "8", "--mm-cache-mb", "128", "--no-mtp"] if use_fp8 else ["--bf16-lm-head", "--host-ram-gb", "8", "--no-mtp"]

    proc: subprocess.Popen[str] | None = None
    log_fh = None
    base_url = args.server_url.rstrip("/")
    if not base_url:
        base_url = f"http://127.0.0.1:{args.port}"
        env = dict(os.environ)
        env["ORLM_VISION_ALLOW_DIR"] = str(eval_dir)
        env["ORLM_PYTHON_BIN"] = sys.executable
        log_fh = Path(f"/tmp/orlm_phase1_{model_label.replace('/', '_')}.log").open("w", encoding="utf-8")
        cmd = [args.orlm_bin, "serve", "-m", str(model_dir), "--gpu", str(args.gpu), "--host", "127.0.0.1", "--port", str(args.port), *orlm_flags]
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)

    try:
        _wait_health(base_url, timeout_s=90.0)
        vram_loaded = _query_gpu_vram_mib(args.gpu)
        suite_results: dict[str, Any] = {}
        for sname in ("bilingual_logic_v1", "terminal_agentic_v1", "multimodal_vision_v1"):
            items = load_eval_suite(eval_dir, sname)
            res = _eval_suite(base_url, sname, items, eval_dir, enable_thinking=args.enable_thinking, max_tokens=args.max_tokens)
            suite_results[sname] = res
            extra = f" fmt={res['format_compliance_rate']*100:.1f}%" if "format_compliance_rate" in res else ""
            print(
                f"[{model_label}] {sname:22s} acc={res['accuracy']*100:5.2f}% ({res['passed']}/{res['total']}){extra} "
                f"med_tps={res['median_decode_tps']:6.1f} wall={res['wall_seconds']:.1f}s",
                flush=True,
            )
        gate = evaluate_phase1_gate({k: v["accuracy"] for k, v in suite_results.items()})
        return {
            "model_label": model_label,
            "model_fingerprint": core_fp,
            "orlm_flags": orlm_flags,
            "vram_before_mib": vram_before,
            "vram_loaded_mib": vram_loaded,
            "vram_delta_mib": vram_loaded["used_mib"] - vram_before["used_mib"],
            "suites": suite_results,
            "gate": gate,
        }
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(1.0)
        if log_fh is not None:
            log_fh.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Phase-1 frozen backbone on ORLM against 01-2 benchmarks.")
    ap.add_argument("--model", default="qwen3.5-0.8b", help="Model alias (qwen3.5-0.8b|qwen3.5-4b) or local path")
    ap.add_argument("--orlm-bin", default=os.environ.get("ORLM_BIN", "/root/orlm/zig-out/bin/orlm"))
    ap.add_argument("--eval-dir", default=str(REPO_ROOT / "eval_data"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=19051)
    ap.add_argument("--server-url", default="")
    ap.add_argument("--enable-thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    ap.add_argument("--auto-promote-4b", action="store_true", default=True)
    ap.add_argument("--no-auto-promote", dest="auto_promote_4b", action="store_false")
    ap.add_argument("--fp8-dense", action="store_true", default=False)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out-json", default=str(REPO_ROOT / "reports" / "phase1_base_gate.json"))
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir).resolve()
    manifest_check = verify_eval_manifest(eval_dir)
    if not manifest_check["ok"]:
        raise RuntimeError(f"Eval dataset manifest verification failed: {manifest_check}")

    primary = _eval_single_model(args.model, args, eval_dir)
    promoted: dict[str, Any] | None = None
    locked = primary
    verdict = primary["gate"]["verdict"]
    if not primary["gate"]["passed"] and "0.8b" in primary["model_label"] and args.auto_promote_4b and not args.server_url:
        if MODEL_ALIASES["qwen3.5-4b"].exists():
            print("[gate] Qwen3.5-0.8B failed hard Phase-1 gate -> auto-promoting to Qwen3.5-4B (FP8 coexistence)...", flush=True)
            promoted = _eval_single_model("qwen3.5-4b", args, eval_dir)
            locked = promoted
            verdict = "PROMOTE_AND_LOCK_4B"

    report: dict[str, Any] = {
        "schema_version": "phase1-base-gate-v1",
        "eval_manifest_sha256": sha256_file(eval_dir / "manifest.json"),
        "orlm_bin": args.orlm_bin,
        "enable_thinking_logic": args.enable_thinking,
        "max_tokens_logic": args.max_tokens,
        "verdict": verdict,
        "locked_backbone": {
            "model_label": locked["model_label"],
            "model_path": locked["model_fingerprint"]["model_path"],
            "core_sha256": locked["model_fingerprint"]["core_sha256"],
            "orlm_flags": locked["orlm_flags"],
            "vram_delta_mib": locked["vram_delta_mib"],
            "vram_free_after_load_mib": locked["vram_loaded_mib"]["free_mib"],
        },
        "primary_candidate": primary,
        "promoted_candidate": promoted,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== PHASE-1 GATE VERDICT: {verdict} (locked={locked['model_label']}, core_sha256={locked['model_fingerprint']['core_sha256'][:16]}...) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
