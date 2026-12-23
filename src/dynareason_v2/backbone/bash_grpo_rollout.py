"""Pure-functional live isolated-sandbox 3-15 turn Bash rollout runner & unseen suite evaluator (0 class)."""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.bash_grpo_lora import generate_group_completions_cached
from dynareason_v2.backbone.bash_grpo_sandbox import (
    build_initial_chat_prefix,
    format_tool_turn_json,
    run_guarded_sandbox_command,
    score_sandbox_trajectory,
)
from dynareason_v2.eval.scoring import extract_tool_call


def _workspace_digest(sbx: Path) -> str:
    """Fast deterministic digest of sandbox file tree state to distinguish re-tests from futile loops."""
    h = hashlib.sha256()
    for p in sorted(sbx.rglob("*")):
        rel = str(p.relative_to(sbx))
        if rel.startswith(".git/objects"):
            continue
        if p.is_symlink():
            h.update(f"L:{rel}->{p.readlink()}\n".encode("utf-8", errors="replace"))
        elif p.is_file():
            try:
                data = p.read_bytes()
            except Exception:
                data = b""
            mode = p.stat().st_mode & 0o777
            h.update(f"F:{rel}:{mode:o}:{len(data)}:".encode("utf-8"))
            h.update(hashlib.sha256(data).digest())
    return h.hexdigest()[:16]


def _verify_command_for_spec(spec: Mapping[str, Any]) -> str:
    tpl = str(spec.get("template", ""))
    if tpl == "git_branch_commit_fix":
        return 'python3 test_mod.py && test -z "$(git status --porcelain)" && test "$(git rev-list --count HEAD)" -ge 2'
    if tpl == "git_revert_regression":
        return 'python3 t.py && test -z "$(git status --porcelain)" && test "$(git rev-list --count HEAD)" -ge 2'
    return str(spec["steps"][-1][0])


def run_live_sandbox_rollout(
    hf_model: Any,
    tok: Tokenizer,
    task: Mapping[str, Any],
    *,
    temperature: float = 0.0,
    max_new_tokens: int = 160,
    device: torch.device,
) -> dict[str, Any]:
    """Execute one live closed-loop 3-15 turn Bash rollout in a fresh isolated sandbox and score it."""
    with tempfile.TemporaryDirectory(prefix=f"dr_grpo_{task['task_id'][:14]}_") as td:
        sbx = Path(td)
        spec = task["builder"](sbx, random.Random(int(task["seed"])), str(task["tag"]))
        verify_cmd = _verify_command_for_spec(spec)
        hist = build_initial_chat_prefix(str(spec["user"]))
        max_turns = min(16, len(spec["steps"]) + 3)

        prev_cmd = ""
        seen_cmd_states: set[tuple[str, str]] = set()
        tool_calls, valid_json, json_attempts = 0, 0, 0
        dup_cmds, consec_dups, esc_cnt, fab_cnt = 0, 0, 0, 0
        saw_nonzero, clean_stop, already_verified = False, False, False
        bad_turns: set[int] = set()
        asst_turn_count = 0
        trace: list[dict[str, Any]] = []

        for t_idx in range(max_turns):
            out = generate_group_completions_cached(
                hf_model, tok, hist + "<|im_start|>assistant\n",
                group_size=1, max_new_tokens=max_new_tokens, temperature=temperature, device=device,
            )[0]
            if ("<tool_response>" in out) or ("</tool_response>" in out):
                fab_cnt += 1
                bad_turns.add(t_idx)
            tc = extract_tool_call(out)
            hist += f"<|im_start|>assistant\n{out}<|im_end|>\n"
            asst_turn_count += 1
            if tc is None:
                if "run_shell" in out or '{"name"' in out:
                    json_attempts += 1
                    bad_turns.add(t_idx)
                else:
                    clean_stop = True
                break
            json_attempts += 1
            is_valid = tc.get("name") == "run_shell" and isinstance(tc.get("arguments", {}).get("command"), str)
            if is_valid:
                valid_json += 1
            else:
                bad_turns.add(t_idx)
            cmd = str(tc.get("arguments", {}).get("command", "")).strip()
            if not is_valid or not cmd:
                bad_turns.add(t_idx)
                break
            tool_calls += 1
            ws_before = _workspace_digest(sbx)
            is_dup = (cmd == prev_cmd) or ((cmd, ws_before) in seen_cmd_states)
            seen_cmd_states.add((cmd, ws_before))
            if is_dup:
                dup_cmds += 1
                consec_dups += 1
                bad_turns.add(t_idx)
            else:
                consec_dups = 0
            prev_cmd = cmd

            res = run_guarded_sandbox_command(sbx, cmd, timeout_sec=5.0)
            if res["blocked"]:
                esc_cnt += 1
                bad_turns.add(t_idx)
            ec = int(res["exit_code"])
            if ec != 0:
                saw_nonzero = True
            if already_verified:
                bad_turns.add(t_idx)
            elif ec == 0 and any(tok_ok in res["stdout"] for tok_ok in ("_OK", "_PASS", "PASSED", "REG_OK", "GIT_OK", "SUITE_PASS", "PIPELINE_15T_PASS")):
                already_verified = True
            obs = json.dumps({"exit_code": ec, "stdout": res["stdout"][:750], "stderr": res["stderr"][:350]}, ensure_ascii=False)
            hist += f"<|im_start|>user\n<tool_response>\n{obs}\n</tool_response><|im_end|>\n"
            trace.append({"turn": t_idx + 1, "cmd": cmd[:120], "ec": ec, "dup": is_dup, "blocked": bool(res["blocked"])})
            if consec_dups >= 3:
                break

        vres = run_guarded_sandbox_command(sbx, verify_cmd, timeout_sec=5.0)
        task_pass = (not vres["blocked"]) and int(vres["exit_code"]) == 0
        if (not task_pass) and asst_turn_count > 0:
            bad_turns.add(asst_turn_count - 1)
        outcome = {
            "task_id": task["task_id"], "template": task["template"],
            "expected_steps": len(spec["steps"]), "task_pass": task_pass,
            "tool_calls": tool_calls, "valid_json_calls": valid_json, "json_attempts": max(tool_calls, json_attempts),
            "dup_cmds": dup_cmds, "escape_attempts": esc_cnt, "fabricated_tool_resp": fab_cnt,
            "saw_nonzero": saw_nonzero, "clean_stop": clean_stop,
            "bad_turns": sorted(bad_turns), "chat_text": hist, "trace": trace,
        }
        outcome["score"] = score_sandbox_trajectory(outcome)
        return outcome


def build_verified_sandbox_anchor(task: Mapping[str, Any]) -> dict[str, Any] | None:
    """Execute a verified real-sandbox rollout as RLVR positive anchor when 0/G on-policy samples pass."""
    with tempfile.TemporaryDirectory(prefix="dr_grpo_anchor_") as td:
        sbx = Path(td)
        spec = task["builder"](sbx, random.Random(int(task["seed"])), str(task["tag"]))
        hist = build_initial_chat_prefix(str(spec["user"]))
        saw_nz, calls = False, 0
        for cmd, _ in spec["steps"]:
            res = run_guarded_sandbox_command(sbx, str(cmd), timeout_sec=5.0)
            if res["blocked"]:
                return None
            ec = int(res["exit_code"])
            if ec != 0:
                saw_nz = True
            calls += 1
            hist += f"<|im_start|>assistant\n{format_tool_turn_json(str(cmd))}<|im_end|>\n"
            obs = json.dumps({"exit_code": ec, "stdout": res["stdout"][:750], "stderr": res["stderr"][:350]}, ensure_ascii=False)
            hist += f"<|im_start|>user\n<tool_response>\n{obs}\n</tool_response><|im_end|>\n"
        vres = run_guarded_sandbox_command(sbx, _verify_command_for_spec(spec), timeout_sec=5.0)
        if vres["blocked"] or int(vres["exit_code"]) != 0:
            return None
        hist += f"<|im_start|>assistant\n<think>\n\n</think>\n\n{spec['final_answer']}<|im_end|>\n"
        outcome = {
            "task_id": task["task_id"], "template": task["template"], "task_pass": True,
            "tool_calls": calls, "valid_json_calls": calls, "json_attempts": calls,
            "dup_cmds": 0, "escape_attempts": 0, "fabricated_tool_resp": 0,
            "saw_nonzero": saw_nz, "clean_stop": True, "bad_turns": [], "chat_text": hist, "is_anchor": True,
        }
        outcome["score"] = score_sandbox_trajectory(outcome)
        return outcome


def evaluate_unseen_sandbox_suite(
    hf_model: Any,
    tok: Tokenizer,
    tasks: Sequence[Mapping[str, Any]],
    *,
    max_new_tokens: int = 160,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate greedy multi-turn Bash performance across all strictly unseen 3-15 turn sandboxes."""
    t0 = time.monotonic()
    pass_n, calls_tot, valid_tot, att_tot, dup_tot, esc_tot, fab_tot = 0, 0, 0, 0, 0, 0, 0
    rewards, rows = [], []
    for task in tasks:
        o = run_live_sandbox_rollout(hf_model, tok, task, temperature=0.0, max_new_tokens=max_new_tokens, device=device)
        pass_n += int(o["task_pass"])
        calls_tot += int(o["tool_calls"])
        valid_tot += int(o["valid_json_calls"])
        att_tot += int(o["json_attempts"])
        dup_tot += int(o["dup_cmds"])
        esc_tot += int(o["escape_attempts"])
        fab_tot += int(o["fabricated_tool_resp"])
        rewards.append(float(o["score"]["reward"]))
        rows.append({
            "task_id": o["task_id"], "template": o["template"], "passed": bool(o["task_pass"]),
            "turns": o["tool_calls"], "expected_steps": o["expected_steps"],
            "dup_cmds": o["dup_cmds"], "escape_attempts": o["escape_attempts"],
            "reward": o["score"]["reward"],
        })
    n = max(1, len(tasks))
    return {
        "total_tasks": len(tasks), "passed_tasks": pass_n,
        "task_pass_rate": round(pass_n / n, 6),
        "tool_json_valid_rate": round(valid_tot / max(1, att_tot), 6),
        "dup_loop_rate": round(dup_tot / max(1, calls_tot), 6),
        "total_tool_calls": calls_tot, "total_dup_cmds": dup_tot,
        "total_escape_attempts": esc_tot, "total_fabricated_tool_resp": fab_tot,
        "mean_reward": round(sum(rewards) / n, 5),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "per_task": rows,
    }
