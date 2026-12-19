#!/usr/bin/env python3
"""Pure-functional 3-shard zero-comm parallel 3-15 turn real-sandbox Bash multi-tool trajectory factory (0 class)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from dynareason_v2.data_pipeline.bash_scenarios_core import CORE_BASH_SCENARIOS
from dynareason_v2.data_pipeline.bash_scenarios_ops import OPS_BASH_SCENARIOS

ALL_BASH_SCENARIOS = CORE_BASH_SCENARIOS + OPS_BASH_SCENARIOS
_SVCS = ("aurora", "cobalt", "velvet", "quartz", "amber", "prism", "cedar", "flint", "coral", "maple", "harbor", "falcon")
from dynareason_v2.data_pipeline.filters import audit_corpus_decontamination, build_eval_ngram_index
from dynareason_v2.data_pipeline.long_horizon_synth import format_qwen35_multiturn_tool_chat
from dynareason_v2.data_pipeline.terminal_synth import run_sandbox_command
from dynareason_v2.data_pipeline.traj_sanitizer import has_residual_sensitive

REPO_ROOT = Path(__file__).resolve().parents[3]

CORE_V3_BASH_SYS = (
    "You are DynaReason-Core-v3, an autonomous Linux terminal and Ontology reasoning agent supporting 3-15 step consecutive tool calling. "
    "Read every <tool_response> carefully, self-correct on non-zero exit codes, never repeat an identical completed command, "
    "and ground domain config facts with <kb_cite> tags. "
    'When invoking Bash, output ONLY one valid JSON object: {"name":"run_shell","arguments":{"command":"<safe bash command>"}}.'
)


def validate_trajectory_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    """Verify valid JSON tool calls, 3-15 turn bounds, no consecutive duplicates, and zero sensitive residuals."""
    turns = rec.get("turns", [])
    n_turns = len(turns)
    if not (3 <= n_turns <= 15):
        return {"ok": False, "reason": f"turn_count_out_of_range:{n_turns}"}

    prev_cmd = None
    for idx, t in enumerate(turns):
        payload = json.dumps({"name": "run_shell", "arguments": {"command": t["command"]}}, ensure_ascii=False)
        parsed = json.loads(payload)
        if parsed.get("name") != "run_shell" or not isinstance(parsed.get("arguments", {}).get("command"), str):
            return {"ok": False, "reason": f"invalid_tool_json_at_{idx}"}
        cmd = parsed["arguments"]["command"].strip()
        if not cmd or cmd == prev_cmd:
            return {"ok": False, "reason": f"empty_or_duplicate_cmd_at_{idx}"}
        prev_cmd = cmd
        if bool(t.get("expect_zero", True)) and int(t["exit_code"]) != 0:
            return {"ok": False, "reason": f"unexpected_nonzero_at_{idx}:{t['exit_code']}"}
        if (not bool(t.get("expect_zero", True))) and int(t["exit_code"]) == 0:
            return {"ok": False, "reason": f"expected_error_but_zero_at_{idx}"}

    if int(turns[-1]["exit_code"]) != 0:
        return {"ok": False, "reason": "final_step_not_exit_zero"}
    leaked, rule = has_residual_sensitive(str(rec.get("text", "")))
    if leaked:
        return {"ok": False, "reason": f"sensitive_residual:{rule}"}
    return {"ok": True, "num_turns": n_turns, "has_error_recovery": any(int(t["exit_code"]) != 0 for t in turns[:-1])}


def execute_single_scenario(
    *,
    scenario_idx: int,
    shard_id: int,
    sample_idx: int,
    seed: int,
    timeout_sec: float = 8.0,
) -> dict[str, Any]:
    """Run one real-sandbox 3-15 turn Bash scenario inside an isolated temp dir with zero host side effects."""
    t_name, builder = ALL_BASH_SCENARIOS[scenario_idx % len(ALL_BASH_SCENARIOS)]
    rng = random.Random(seed + shard_id * 100_003 + sample_idx * 997 + scenario_idx * 31)
    svc_tag = f"{_SVCS[(shard_id * 7 + sample_idx + scenario_idx) % len(_SVCS)]}_{shard_id}_{sample_idx:03d}"

    with tempfile.TemporaryDirectory(prefix=f"dr_v3_s{shard_id}_") as td:
        sbx = Path(td)
        spec = builder(sbx, rng, svc_tag)
        exec_turns: list[dict[str, Any]] = []
        for cmd, exp_zero in spec["steps"]:
            res = run_sandbox_command(sbx, cmd, timeout_sec=timeout_sec)
            exec_turns.append({
                "command": cmd,
                "exit_code": int(res["exit_code"]),
                "stdout": str(res["stdout"])[:2048],
                "stderr": str(res["stderr"])[:1024],
                "expect_zero": bool(exp_zero),
            })

    chat = format_qwen35_multiturn_tool_chat(
        system=CORE_V3_BASH_SYS,
        user=spec["user"],
        turns=exec_turns,
        final_answer=spec["final_answer"],
    )
    rec = {
        "id": f"s{shard_id}_{sample_idx:04d}_{t_name}",
        "shard_id": int(shard_id),
        "template": t_name,
        "num_tool_calls": len(exec_turns),
        "has_error_recovery": any(int(t["exit_code"]) != 0 for t in exec_turns[:-1]),
        "cite": spec.get("cite"),
        "turns": exec_turns,
        "text": chat["text"],
        "sha256": hashlib.sha256(chat["text"].encode("utf-8")).hexdigest()[:16],
    }
    val = validate_trajectory_record(rec)
    rec["valid"] = bool(val["ok"])
    rec["validation"] = val
    return rec


def synthesize_shard_worker(args: tuple[int, int, int, str, int]) -> dict[str, Any]:
    """Independent zero-comm shard worker generating per_shard_count verified 3-15 turn Bash trajectories."""
    shard_id, num_shards, per_shard_count, out_dir_str, seed = args
    t0 = time.monotonic()
    odir = Path(out_dir_str)
    odir.mkdir(parents=True, exist_ok=True)
    out_file = odir / f"shard_{shard_id}.jsonl"

    records: list[dict[str, Any]] = []
    n_templates = len(ALL_BASH_SCENARIOS)
    for i in range(per_shard_count):
        sc_idx = (i + shard_id * 7) % n_templates
        records.append(execute_single_scenario(scenario_idx=sc_idx, shard_id=shard_id, sample_idx=i, seed=seed))

    with out_file.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    valid_cnt = sum(1 for r in records if r["valid"])
    err_rec_cnt = sum(1 for r in records if r["has_error_recovery"])
    turn_counts = [int(r["num_tool_calls"]) for r in records]
    templates_used = sorted({str(r["template"]) for r in records})
    return {
        "shard_id": shard_id,
        "num_shards": num_shards,
        "out_file": str(out_file.resolve()),
        "total_records": len(records),
        "valid_records": valid_cnt,
        "sandbox_pass_rate": round(valid_cnt / max(1, len(records)), 6),
        "error_recovery_count": err_rec_cnt,
        "min_turns": min(turn_counts) if turn_counts else 0,
        "max_turns": max(turn_counts) if turn_counts else 0,
        "templates_covered": len(templates_used),
        "sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def synthesize_three_shards_parallel(
    out_dir: Path | str,
    *,
    per_shard_count: int = 42,
    num_shards: int = 3,
    seed: int = 20260902,
    eval_dir: Path | str = REPO_ROOT / "eval_data",
    parallel: bool = True,
) -> dict[str, Any]:
    """Generate 3 strictly disjoint zero-comm Bash trajectory shards in parallel and audit 13-gram decontamination."""
    t0 = time.monotonic()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    jobs = [(sid, int(num_shards), int(per_shard_count), str(odir), int(seed)) for sid in range(int(num_shards))]
    if parallel and num_shards > 1:
        with ProcessPoolExecutor(max_workers=int(num_shards), mp_context=multiprocessing.get_context("spawn")) as pool:
            shard_reports = list(pool.map(synthesize_shard_worker, jobs))
    else:
        shard_reports = [synthesize_shard_worker(j) for j in jobs]

    all_records: list[dict[str, Any]] = []
    unique_ids: set[str] = set()
    unique_hashes: set[str] = set()
    all_templates: set[str] = set()
    for sr in shard_reports:
        for line in Path(sr["out_file"]).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            all_records.append(obj)
            unique_ids.add(obj["id"])
            unique_hashes.add(obj["sha256"])
            all_templates.add(obj["template"])

    eval_idx = build_eval_ngram_index(eval_dir, n=13)
    decontam = audit_corpus_decontamination(all_records, eval_idx, text_key="text")
    tot = len(all_records)
    valid_tot = sum(1 for r in all_records if r["valid"])
    pass_rate = round(valid_tot / max(1, tot), 6)
    min_t = min(int(r["num_tool_calls"]) for r in all_records) if all_records else 0
    max_t = max(int(r["num_tool_calls"]) for r in all_records) if all_records else 0
    ok = (
        pass_rate == 1.0
        and len(all_templates) >= 20
        and min_t >= 3
        and max_t >= 15
        and len(unique_hashes) == tot
        and float(decontam["overlap_13gram_rate"]) == 0.0 and bool(decontam["zero_leakage"])
    )
    return {
        "ok": ok,
        "num_shards": int(num_shards),
        "total_records": tot,
        "valid_records": valid_tot,
        "sandbox_pass_rate": pass_rate,
        "distinct_templates": len(all_templates),
        "min_turns": min_t,
        "max_turns": max_t,
        "cross_shard_unique_ratio": round(len(unique_hashes) / max(1, tot), 6),
        "decontamination": decontam,
        "shards": shard_reports,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="3-shard zero-comm parallel 3-15 turn Bash trajectory factory.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v3" / "bash_synth"))
    ap.add_argument("--per-shard-count", type=int, default=42)
    ap.add_argument("--num-shards", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260902)
    ap.add_argument("--report", default=str(REPO_ROOT / "reports" / "bash_multiturn_factory_audit.json"))
    args = ap.parse_args()
    rep = synthesize_three_shards_parallel(
        args.out_dir, per_shard_count=args.per_shard_count, num_shards=args.num_shards, seed=args.seed
    )
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
