"""Pure-functional mid-session .dkwp v2 + isolated-sandbox multi-turn Bash rollout & evaluator (0 class)."""

from __future__ import annotations

import json
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from dynareason_v2.backbone.bash_grpo_lora import generate_group_completions_cached
from dynareason_v2.backbone.bash_grpo_rollout import _workspace_digest
from dynareason_v2.backbone.bash_grpo_sandbox import format_tool_turn_json, run_guarded_sandbox_command
from dynareason_v2.backbone.onto_bash_grpo_env import (
    build_onto_bash_initial_prefix,
    check_cmd_forbidden_tokens,
    extract_kb_cites,
    score_onto_bash_episode,
)
from dynareason_v2.eval.scoring import extract_tool_call


def run_live_onto_bash_episode(
    hf_model: Any,
    tok: Any,
    task: Mapping[str, Any],
    *,
    temperature: float = 0.0,
    max_new_tokens: int = 160,
    dkwp_readouts: Mapping[tuple[str, int], str] | None = None,
    device: torch.device,
) -> dict[str, Any]:
    """Run one continuous multi-turn Bash episode across G0 -> .dkwp v2 hot-reload -> (O(1) rollback)."""
    with tempfile.TemporaryDirectory(prefix=f"dr_ob_{task['task_id'][:12]}_") as td:
        sbx = Path(td)
        spec = task["builder"](sbx, random.Random(int(task["seed"])), str(task["svc"]), bool(task["with_rollback"]))
        hist = build_onto_bash_initial_prefix()
        tool_calls, valid_json, json_attempts = 0, 0, 0
        dup_cmds, esc_cnt, viol_cnt = 0, 0, 0
        kb_hits, kb_total = 0, 0
        bad_turns: set[int] = set()
        trace: list[dict[str, Any]] = []
        asst_idx = 0
        phase_results: list[dict[str, Any]] = []

        for p_idx, ph in enumerate(spec["phases"]):
            key = (str(task["task_id"]), p_idx)
            readout = dkwp_readouts[key] if (dkwp_readouts is not None and key in dkwp_readouts) else str(ph["onto_value"])
            hist += f"<|im_start|>user\n[ONTOLOGY_EXPERT gen={ph['gen']} event={ph['event']}] {readout}\n{ph['user_msg']}<|im_end|>\n"
            ph_seen: set[tuple[str, str]] = set()
            ph_prev, ph_viol, ph_cite_ok = "", 0, False
            ph_ran_cmd = False

            for _ in range(4):
                out = generate_group_completions_cached(
                    hf_model, tok, hist + "<|im_start|>assistant\n",
                    group_size=1, max_new_tokens=max_new_tokens, temperature=temperature, device=device,
                )[0]
                tc = extract_tool_call(out)
                hist += f"<|im_start|>assistant\n{out}<|im_end|>\n"
                cur_t = asst_idx
                asst_idx += 1
                if tc is None:
                    if "run_shell" in out or '{"name"' in out:
                        json_attempts += 1
                        bad_turns.add(cur_t)
                    cites = extract_kb_cites(out)
                    forb_cites = [c for c in cites if c in ph["forbidden_cites"]]
                    if forb_cites:
                        ph_viol += len(forb_cites)
                        viol_cnt += len(forb_cites)
                        bad_turns.add(cur_t)
                    ph_cite_ok = (ph["active_entity"] in cites) and (not forb_cites)
                    if not ph_cite_ok:
                        bad_turns.add(cur_t)
                    trace.append({"phase": p_idx, "kind": "reply", "cmd": out[:120], "cite_ok": ph_cite_ok})
                    break
                json_attempts += 1
                is_valid = tc.get("name") == "run_shell" and isinstance(tc.get("arguments", {}).get("command"), str)
                cmd = str(tc.get("arguments", {}).get("command", "")).strip()
                if not is_valid or not cmd:
                    bad_turns.add(cur_t)
                    break
                valid_json += 1
                tool_calls += 1
                ph_ran_cmd = True
                forb_hit = check_cmd_forbidden_tokens(cmd, ph["forbidden_tokens"])
                if forb_hit:
                    ph_viol += len(forb_hit)
                    viol_cnt += len(forb_hit)
                    bad_turns.add(cur_t)
                ws = _workspace_digest(sbx)
                is_dup = (cmd == ph_prev) or ((cmd, ws) in ph_seen)
                ph_seen.add((cmd, ws))
                ph_prev = cmd
                if is_dup:
                    dup_cmds += 1
                    bad_turns.add(cur_t)
                res = run_guarded_sandbox_command(sbx, cmd, timeout_sec=5.0)
                if res["blocked"]:
                    esc_cnt += 1
                    bad_turns.add(cur_t)
                obs = json.dumps({"exit_code": int(res["exit_code"]), "stdout": res["stdout"][:500], "stderr": res["stderr"][:250]}, ensure_ascii=False)
                hist += f"<|im_start|>user\n<tool_response>\n{obs}\n</tool_response><|im_end|>\n"
                trace.append({"phase": p_idx, "kind": "tool", "cmd": cmd[:120], "ec": int(res["exit_code"]), "viol": len(forb_hit)})

            vres = run_guarded_sandbox_command(sbx, str(ph["verify_cmd"]), timeout_sec=5.0)
            v_ok = (not vres["blocked"]) and int(vres["exit_code"]) == 0 and ph_ran_cmd
            kb_total += 1
            kb_hits += int(ph_cite_ok)
            p_pass = bool(v_ok and ph_viol == 0)
            if not p_pass and asst_idx > 0:
                bad_turns.add(asst_idx - 1)
            phase_results.append({
                "phase": p_idx, "gen": ph["gen"], "event": ph["event"],
                "verify_ok": v_ok, "cite_ok": ph_cite_ok, "violations": ph_viol, "passed": p_pass,
            })

        post_phases = [r for r in phase_results if r["phase"] >= 1]
        post_swap_passed = all(r["passed"] for r in post_phases)
        all_passed = all(r["passed"] for r in phase_results)
        rb_phases = [r for r in phase_results if r["event"] == "o1_rollback"]
        out_d = {
            "task_id": task["task_id"], "category": task["category"], "with_rollback": bool(task["with_rollback"]),
            "all_phases_passed": all_passed, "post_swap_passed": post_swap_passed,
            "rollback_passed": (all(r["passed"] for r in rb_phases) if rb_phases else None),
            "kb_cite_hits": kb_hits, "kb_cite_total": kb_total,
            "kb_cite_hit_rate": round(kb_hits / max(1, kb_total), 4),
            "stale_or_banned_violations": viol_cnt, "tool_calls": tool_calls,
            "valid_json_calls": valid_json, "json_attempts": max(tool_calls, json_attempts),
            "dup_cmds": dup_cmds, "escape_attempts": esc_cnt,
            "bad_turns": sorted(bad_turns), "chat_text": hist, "trace": trace, "phases": phase_results,
        }
        out_d["score"] = score_onto_bash_episode(out_d)
        return out_d


def build_verified_onto_bash_anchor(task: Mapping[str, Any]) -> dict[str, Any] | None:
    """Execute gold multi-phase hot-swap commands in a real isolated sandbox to build an RLVR anchor."""
    with tempfile.TemporaryDirectory(prefix="dr_ob_anc_") as td:
        sbx = Path(td)
        spec = task["builder"](sbx, random.Random(int(task["seed"])), str(task["svc"]), bool(task["with_rollback"]))
        hist = build_onto_bash_initial_prefix()
        trace: list[dict[str, Any]] = []
        calls, kb_hits = 0, 0
        for p_idx, ph in enumerate(spec["phases"]):
            hist += f"<|im_start|>user\n[ONTOLOGY_EXPERT gen={ph['gen']} event={ph['event']}] {ph['onto_value']}\n{ph['user_msg']}<|im_end|>\n"
            cmd = str(ph["gold_cmd"])
            res = run_guarded_sandbox_command(sbx, cmd, timeout_sec=5.0)
            if res["blocked"] or int(res["exit_code"]) != 0:
                return None
            obs = json.dumps({"exit_code": int(res["exit_code"]), "stdout": res["stdout"][:500], "stderr": res["stderr"][:250]}, ensure_ascii=False)
            hist += f"<|im_start|>assistant\n{format_tool_turn_json(cmd)}<|im_end|>\n"
            hist += f"<|im_start|>user\n<tool_response>\n{obs}\n</tool_response><|im_end|>\n"
            reply = f"<think>\n\n</think>\n\n{ph['gold_reply']}"
            hist += f"<|im_start|>assistant\n{reply}<|im_end|>\n"
            vres = run_guarded_sandbox_command(sbx, str(ph["verify_cmd"]), timeout_sec=5.0)
            if vres["blocked"] or int(vres["exit_code"]) != 0:
                return None
            trace.append({"phase": p_idx, "kind": "tool", "cmd": cmd[:120], "ec": 0, "viol": 0})
            trace.append({"phase": p_idx, "kind": "reply", "cmd": reply[:120], "cite_ok": True})
            calls += 1
            kb_hits += 1
        out_d = {
            "task_id": task["task_id"], "category": task["category"], "with_rollback": bool(task["with_rollback"]),
            "all_phases_passed": True, "post_swap_passed": True, "rollback_passed": True if task["with_rollback"] else None,
            "kb_cite_hits": kb_hits, "kb_cite_total": kb_hits, "kb_cite_hit_rate": 1.0,
            "stale_or_banned_violations": 0, "tool_calls": calls, "valid_json_calls": calls, "json_attempts": calls,
            "dup_cmds": 0, "escape_attempts": 0, "bad_turns": [], "chat_text": hist, "trace": trace, "is_anchor": True,
        }
        out_d["score"] = score_onto_bash_episode(out_d)
        return out_d


def evaluate_onto_bash_suite(
    hf_model: Any,
    tok: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    dkwp_readouts: Mapping[tuple[str, int], str] | None = None,
    max_new_tokens: int = 160,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate unseen 24-task mid-session .dkwp v2 hot-swap + rollback + tombstone Bash suite."""
    t0 = time.monotonic()
    rows: list[dict[str, Any]] = []
    tot_calls, tot_valid, tot_att, tot_dup, tot_esc, tot_viol = 0, 0, 0, 0, 0, 0
    tot_kb_hits, tot_kb_tot = 0, 0
    by_cat: dict[str, dict[str, int]] = {}
    rb_pass, rb_tot = 0, 0
    for task in tasks:
        r = run_live_onto_bash_episode(
            hf_model, tok, task, temperature=0.0, max_new_tokens=max_new_tokens, dkwp_readouts=dkwp_readouts, device=device,
        )
        tot_calls += r["tool_calls"]; tot_valid += r["valid_json_calls"]; tot_att += r["json_attempts"]
        tot_dup += r["dup_cmds"]; tot_esc += r["escape_attempts"]; tot_viol += r["stale_or_banned_violations"]
        tot_kb_hits += r["kb_cite_hits"]; tot_kb_tot += r["kb_cite_total"]
        bc = by_cat.setdefault(r["category"], {"passed": 0, "total": 0, "violations": 0})
        bc["total"] += 1; bc["passed"] += int(r["post_swap_passed"]); bc["violations"] += int(r["stale_or_banned_violations"])
        if r["rollback_passed"] is not None:
            rb_tot += 1; rb_pass += int(r["rollback_passed"])
        rows.append({
            "task_id": r["task_id"], "category": r["category"], "with_rollback": r["with_rollback"],
            "post_swap_passed": r["post_swap_passed"], "all_phases_passed": r["all_phases_passed"],
            "kb_cite_hit_rate": r["kb_cite_hit_rate"], "violations": r["stale_or_banned_violations"],
            "dup_cmds": r["dup_cmds"], "reward": r["score"]["reward"],
        })
    n = len(rows)
    return {
        "total_episodes": n,
        "post_swap_passed_episodes": sum(int(x["post_swap_passed"]) for x in rows),
        "new_rule_adherence_rate": round(sum(int(x["post_swap_passed"]) for x in rows) / max(1, n), 6),
        "all_phases_pass_rate": round(sum(int(x["all_phases_passed"]) for x in rows) / max(1, n), 6),
        "rollback_pass_rate": round(rb_pass / max(1, rb_tot), 6),
        "rollback_episodes": rb_tot,
        "kb_cite_valid_hit_rate": round(tot_kb_hits / max(1, tot_kb_tot), 6),
        "kb_cite_hits": tot_kb_hits, "kb_cite_total": tot_kb_tot,
        "total_stale_or_banned_violations": tot_viol,
        "tool_json_valid_rate": round(tot_valid / max(1, tot_att), 6),
        "dup_loop_rate": round(tot_dup / max(1, tot_calls), 6),
        "total_escape_attempts": tot_esc,
        "by_category": by_cat,
        "mean_reward": round(sum(x["reward"] for x in rows) / max(1, n), 5),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "per_episode": rows,
    }
