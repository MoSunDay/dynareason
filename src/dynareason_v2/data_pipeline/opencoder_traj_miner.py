"""Pure-functional read-only OpenCoder multi-turn Bash trajectory miner and 13-gram decontaminator (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from dynareason_v2.data_pipeline.filters import (
    audit_corpus_decontamination,
    build_eval_ngram_index,
    deduplicate_records_minhash,
    is_contaminated_by_eval,
)
from dynareason_v2.data_pipeline.traj_sanitizer import has_residual_sensitive, sanitize_text

_ERROR_HINT_RE = re.compile(
    r"(?i)(?:traceback|command not found|permission denied|exit[_ ]code\s*[:=]\s*[1-9]|syntax error|fatal:|error:)"
)


def _truncate_output(text: str, max_chars: int = 1600) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return f"{text[:half]}\n... [truncated {len(text) - max_chars} chars] ...\n{text[-(half - 32):]}"


def _is_error_result(block: Mapping[str, Any]) -> bool:
    if bool(block.get("is_error")):
        return True
    filtered = "\n".join(ln for ln in str(block.get("content", "")).splitlines() if ".bash_profile" not in ln)
    return bool(_ERROR_HINT_RE.search(filtered))


def _normalize_cmd(cmd: str) -> str:
    return re.sub(r"\s+", " ", cmd.strip())


def extract_bash_rounds(
    raw_messages: Sequence[Mapping[str, Any]],
) -> tuple[str, list[dict[str, Any]], str, str, dict[str, int]]:
    """Extract paired Bash tool rounds, prune duplicate/dead error loops, and tag ORLM vs teacher source."""
    user_goal, final_summary, source_kind = "", "", "external_teacher"
    rounds: list[dict[str, Any]] = []
    stats = {"dup_cmds_pruned": 0, "error_loops_pruned": 0, "non_bash_skipped": 0}
    i, prev_sig, err_streak = 0, "", 0

    while i < len(raw_messages):
        msg = raw_messages[i]
        role = str(msg.get("role", ""))
        blocks = msg.get("blocks") or []
        if role == "user" and not user_goal:
            texts = [str(b.get("text", "")).strip() for b in blocks if b.get("kind") == "text"]
            user_goal = "\n".join(t for t in texts if t) or str(msg.get("display", "")).strip()
            i += 1
            continue
        if role != "assistant":
            i += 1
            continue

        tool_uses = [b for b in blocks if b.get("kind") == "tool_use"]
        text_parts = [str(b.get("text", "")).strip() for b in blocks if b.get("kind") == "text" and b.get("text")]
        reason_parts = [str(b.get("text", "")).strip() for b in blocks if b.get("kind") == "reasoning" and b.get("text")]
        if not tool_uses:
            if text_parts:
                final_summary = "\n".join(text_parts)
            i += 1
            continue

        bash_calls: list[dict[str, Any]] = []
        for tu in tool_uses:
            tid = str(tu.get("id", "")).strip()
            if tid.startswith("call_orlm_"):
                source_kind = "orlm"
            if tu.get("name") != "bash":
                stats["non_bash_skipped"] += 1
                continue
            inp = tu.get("input")
            cmd = str(inp.get("command", "")).strip() if isinstance(inp, Mapping) else ""
            if tid and cmd:
                bash_calls.append({"id": tid, "command": cmd})

        tool_results: dict[str, Mapping[str, Any]] = {}
        if i + 1 < len(raw_messages) and raw_messages[i + 1].get("role") == "tool":
            for rb in raw_messages[i + 1].get("blocks") or []:
                if rb.get("kind") == "tool_result" and rb.get("tool_use_id"):
                    tool_results[str(rb["tool_use_id"])] = rb
            i += 2
        else:
            i += 1

        paired = [(c, tool_results[c["id"]]) for c in bash_calls if c["id"] in tool_results]
        if not paired:
            continue
        sig = "||".join(_normalize_cmd(c["command"]) for c, _ in paired)
        if sig == prev_sig:
            stats["dup_cmds_pruned"] += 1
            continue
        prev_sig = sig

        err_streak = err_streak + 1 if all(_is_error_result(rb) for _, rb in paired) else 0
        if err_streak >= 3:
            stats["error_loops_pruned"] += 1
            continue

        rounds.append({
            "thought": "\n".join(reason_parts)[:500],
            "content": "\n".join(text_parts)[:500],
            "calls": [
                {
                    "id": c["id"],
                    "command": c["command"],
                    "output": _truncate_output(str(rb.get("content", ""))),
                    "is_error": bool(rb.get("is_error")),
                }
                for c, rb in paired
            ],
        })

    while rounds and all(c["is_error"] for c in rounds[-1]["calls"]):
        rounds.pop()
        stats["error_loops_pruned"] += 1
    return user_goal, rounds, final_summary, source_kind, stats


def _build_window_record(
    session_hash: str,
    window_idx: int,
    user_goal: str,
    window_rounds: Sequence[Mapping[str, Any]],
    final_summary: str,
    source_kind: str,
    scrub_totals: dict[str, int],
) -> dict[str, Any]:
    def _scrub(raw: str) -> str:
        s, cnts = sanitize_text(raw)
        for k, v in cnts.items():
            scrub_totals[k] = scrub_totals.get(k, 0) + v
        return s

    goal_clean = _scrub(user_goal or "Inspect and resolve the shell task step by step.")
    if window_idx > 0:
        goal_clean = f"[Continued multi-turn Bash segment #{window_idx + 1}] {goal_clean}"

    messages: list[dict[str, Any]] = [{"role": "user", "content": goal_clean[:1200]}]
    bash_steps = 0
    for r_idx, rd in enumerate(window_rounds):
        tc_list, tool_msgs = [], []
        for c_idx, call in enumerate(rd["calls"]):
            cid = f"call_seed_{window_idx}_{r_idx}_{c_idx}"
            tc_list.append({
                "id": cid,
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": _scrub(call["command"])}, ensure_ascii=False)},
            })
            tool_msgs.append({"role": "tool", "tool_call_id": cid, "content": _scrub(call["output"])})
            bash_steps += 1
        asst: dict[str, Any] = {"role": "assistant", "content": _scrub(str(rd.get("content", ""))), "tool_calls": tc_list}
        if rd.get("thought"):
            asst["reasoning_content"] = _scrub(str(rd["thought"]))
        messages.append(asst)
        messages.extend(tool_msgs)

    summary = _scrub(final_summary) if final_summary else f"Completed {len(window_rounds)} verified bash steps."
    messages.append({"role": "assistant", "content": summary[:1000]})
    flat_text = "\n".join(
        f"{m['role']}: {m.get('content', '')} " + " ".join(tc["function"]["arguments"] for tc in m.get("tool_calls", []))
        for m in messages
    )
    return {
        "id": f"oc_seed_{session_hash}_{window_idx}",
        "source_kind": source_kind,
        "tool_rounds": len(window_rounds),
        "bash_steps": bash_steps,
        "messages": messages,
        "text": flat_text,
    }


def validate_openai_trajectory(
    traj: Mapping[str, Any], *, min_steps: int = 3, max_steps: int = 15
) -> tuple[bool, str]:
    """Validate strict OpenAI tool-call schema, step bounds, and zero sensitive residual."""
    msgs = traj.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 4 or msgs[0].get("role") != "user":
        return False, "invalid_message_envelope"
    if msgs[-1].get("role") != "assistant" or msgs[-1].get("tool_calls"):
        return False, "missing_final_assistant_summary"

    total_calls, tool_rounds, idx = 0, 0, 1
    while idx < len(msgs) - 1:
        m = msgs[idx]
        if m.get("role") != "assistant" or not isinstance(m.get("tool_calls"), list) or not m["tool_calls"]:
            return False, f"expected_assistant_tool_calls_at_{idx}"
        tool_rounds += 1
        expected_ids: list[str] = []
        for tc in m["tool_calls"]:
            fn = tc.get("function") or {}
            if tc.get("type") != "function" or not tc.get("id") or fn.get("name") != "bash" or not isinstance(fn.get("arguments"), str):
                return False, "malformed_tool_call"
            try:
                parsed = json.loads(fn["arguments"])
            except json.JSONDecodeError:
                return False, "invalid_arguments_json"
            if not isinstance(parsed, dict) or not isinstance(parsed.get("command"), str) or not parsed["command"].strip():
                return False, "missing_bash_command"
            expected_ids.append(str(tc["id"]))
            total_calls += 1

        idx += 1
        seen_ids: list[str] = []
        while idx < len(msgs) and msgs[idx].get("role") == "tool":
            seen_ids.append(str(msgs[idx].get("tool_call_id", "")))
            idx += 1
        if seen_ids != expected_ids:
            return False, "tool_result_id_mismatch"

    if not (min_steps <= tool_rounds <= max_steps) or total_calls < min_steps:
        return False, f"tool_rounds_out_of_range:{tool_rounds}"
    leaked, reason = has_residual_sensitive(json.dumps(msgs, ensure_ascii=False))
    if leaked:
        return False, f"sensitive_residual:{reason}"
    return True, "ok"


def mine_trajectories_from_payloads(
    session_payloads: Sequence[Mapping[str, Any]],
    *,
    eval_dir: Path | str,
    min_steps: int = 3,
    max_steps: int = 15,
    jaccard_threshold: float = 0.80,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run extraction, dead-loop pruning, 3-15 step windowing, scrubbing, validation, and 13-gram decontamination."""
    eval_index = build_eval_ngram_index(eval_dir, n=13)
    candidates: list[dict[str, Any]] = []
    scrub_totals: dict[str, int] = {}
    prune_totals = {"dup_cmds_pruned": 0, "error_loops_pruned": 0, "non_bash_skipped": 0}
    dropped = {"too_short": 0, "invalid_format": 0, "contaminated": 0}

    for sp in session_payloads:
        sid_hash = hashlib.sha256(str(sp.get("id", "unknown")).encode("utf-8")).hexdigest()[:10]
        user_goal, rounds, final_summary, source_kind, rstats = extract_bash_rounds(sp.get("messages") or [])
        for k, v in rstats.items():
            prune_totals[k] += v
        if len(rounds) < min_steps:
            dropped["too_short"] += 1
            continue
        windows = [rounds[pos : pos + max_steps] for pos in range(0, len(rounds), max_steps)]
        for w_idx, w_rounds in enumerate(windows):
            if len(w_rounds) < min_steps:
                dropped["too_short"] += 1
                continue
            rec = _build_window_record(
                sid_hash, w_idx, user_goal, w_rounds, final_summary if w_idx == len(windows) - 1 else "", source_kind, scrub_totals
            )
            ok, _ = validate_openai_trajectory(rec, min_steps=min_steps, max_steps=max_steps)
            if not ok:
                dropped["invalid_format"] += 1
                continue
            if is_contaminated_by_eval(rec["text"], eval_index)[0]:
                dropped["contaminated"] += 1
                continue
            candidates.append(rec)

    deduped, dedup_stats = deduplicate_records_minhash(candidates, text_key="text", jaccard_threshold=jaccard_threshold)
    post_decontam = audit_corpus_decontamination(deduped, eval_index, text_key="text")
    residual_hits = sum(1 for r in deduped if has_residual_sensitive(json.dumps(r["messages"], ensure_ascii=False))[0])
    step_hist: dict[str, int] = {}
    source_dist: dict[str, int] = {}
    for r in deduped:
        step_hist[str(r["tool_rounds"])] = step_hist.get(str(r["tool_rounds"]), 0) + 1
        source_dist[str(r["source_kind"])] = source_dist.get(str(r["source_kind"]), 0) + 1

    audit = {
        "ok": post_decontam["zero_leakage"] and residual_hits == 0,
        "sessions_scanned": len(session_payloads),
        "trajectories_kept": len(deduped),
        "total_tool_rounds": sum(int(r["tool_rounds"]) for r in deduped),
        "total_bash_steps": sum(int(r["bash_steps"]) for r in deduped),
        "step_bounds": {"min_steps": min_steps, "max_steps": max_steps},
        "tool_rounds_histogram": dict(sorted(step_hist.items(), key=lambda kv: int(kv[0]))),
        "source_distribution": source_dist,
        "pruning": prune_totals,
        "scrubbed_patterns": scrub_totals,
        "dropped": dropped,
        "dedup": dedup_stats,
        "sensitive_residual_count": residual_hits,
        "decontamination": post_decontam,
    }
    return deduped, audit


def fetch_opencoder_sessions(server_url: str, *, cli_bin: str = "opencoder-cli", max_sessions: int = 200) -> list[dict[str, Any]]:
    """Read-only fetch of OpenCoder session transcripts via opencoder-cli (zero direct DB access)."""
    base = [cli_bin, "--server", server_url, "--no-auth"]
    listed = json.loads(subprocess.check_output(base + ["session", "list"], text=True))
    payloads: list[dict[str, Any]] = []
    for meta in (listed.get("sessions") or [])[:max_sessions]:
        sid = meta.get("id")
        if not sid:
            continue
        res = subprocess.run(base + ["session", "messages", str(sid)], capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            payloads.append({"id": str(sid), "messages": json.loads(res.stdout).get("messages") or []})
    return payloads


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only OpenCoder multi-turn Bash trajectory miner.")
    parser.add_argument("--server", default=os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091"))
    parser.add_argument("--eval-dir", default="eval_data")
    parser.add_argument("--out-jsonl", default="artifacts/core_v3/opencoder_bash_seeds.jsonl")
    parser.add_argument("--report", default="reports/opencoder_traj_audit.json")
    parser.add_argument("--min-steps", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=15)
    parser.add_argument("--max-sessions", type=int, default=200)
    args = parser.parse_args(argv)

    payloads = fetch_opencoder_sessions(args.server, max_sessions=args.max_sessions)
    kept, audit = mine_trajectories_from_payloads(
        payloads, eval_dir=args.eval_dir, min_steps=args.min_steps, max_steps=args.max_steps
    )
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as fh:
        for rec in kept:
            fh.write(json.dumps({k: v for k, v in rec.items() if k != "text"}, ensure_ascii=False) + "\n")

    rep_p = Path(args.report)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    audit["seed_jsonl_path"] = str(out_p)
    audit["seed_jsonl_sha256"] = hashlib.sha256(out_p.read_bytes()).hexdigest()
    rep_p.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0 if audit["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
