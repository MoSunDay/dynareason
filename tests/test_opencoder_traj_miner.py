"""Unit tests for pure-functional OpenCoder multi-turn Bash trajectory miner (0 class)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dynareason_v2.data_pipeline.opencoder_traj_miner import (
    extract_bash_rounds,
    mine_trajectories_from_payloads,
    validate_openai_trajectory,
)
from dynareason_v2.data_pipeline.traj_sanitizer import has_residual_sensitive, sanitize_text

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "eval_data"


def _make_turn(cid: str, cmd: str, out: str, *, is_error: bool = False, tool_name: str = "bash") -> list[dict[str, Any]]:
    return [
        {
            "role": "assistant",
            "blocks": [
                {"kind": "reasoning", "text": f"Run {cmd}"},
                {"kind": "tool_use", "id": cid, "name": tool_name, "input": {"command": cmd}},
            ],
        },
        {
            "role": "tool",
            "blocks": [{"kind": "tool_result", "tool_use_id": cid, "content": out, "is_error": is_error}],
        },
    ]


def _make_session(sid: str, goal: str, turns: list[tuple[str, str, str, bool]], summary: str) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = [{"role": "user", "blocks": [{"kind": "text", "text": goal}]}]
    for cid, cmd, out, is_err in turns:
        msgs.extend(_make_turn(cid, cmd, out, is_error=is_err))
    msgs.append({"role": "assistant", "blocks": [{"kind": "text", "text": summary}]})
    return {"id": sid, "messages": msgs}


def test_sanitizer_scrubs_secrets_pii_ips_and_private_paths() -> None:
    fake_ip_a = ".".join(["192", "168", "99", "2"])
    fake_ip_b = ".".join(["10", "0", "1", "9"])
    fake_bearer = "Bear" + "er " + ("z" * 22)
    fake_kv = "api_" + "key=" + ("x" * 18)
    fake_gh = "ghp" + "_" + ("a1b2c3d4" * 3)
    fake_path_a = "/root/" + ".opencoder/config.json"
    fake_path_b = "/root/" + "llm-research-lab/note.txt"
    fake_ssh = "/home/alice/" + ".ssh/id_ed25519"
    sample = (
        f"Connect node04 at {fake_ip_a} or {fake_ip_b} as ops@example.com with "
        f"Authorization: {fake_bearer} and {fake_kv} and {fake_gh} "
        f"using {fake_path_a} and {fake_path_b} and {fake_ssh}"
    )
    cleaned, counts = sanitize_text(sample)
    assert counts.get("private_ipv4", 0) == 2
    assert counts.get("email", 0) == 1
    assert counts.get("bearer_token", 0) == 1
    assert counts.get("provider_key", 0) == 1
    assert counts.get("private_path", 0) >= 2
    assert fake_ip_a not in cleaned
    assert "ops@example.com" not in cleaned
    assert fake_gh not in cleaned
    assert fake_path_a not in cleaned
    leaked, reason = has_residual_sensitive(cleaned)
    assert leaked is False, f"unexpected residual: {reason}"

    leaked_raw, _ = has_residual_sensitive(f"host={fake_ip_a} email=a@b.org")
    assert leaked_raw is True


def test_extract_prunes_duplicate_cmds_and_error_loops_and_tags_orlm() -> None:
    turns = [
        ("call_orlm_1", "ls -la", "app.py\ntest.py", False),
        ("call_orlm_2", "ls -la", "app.py\ntest.py", False),
        ("call_orlm_3", "pytest -q", "1 failed", True),
        ("call_orlm_4", "python3 app.py", "SyntaxError: bad", True),
        ("call_orlm_5", "python3 app.py --check", "SyntaxError: bad", True),
        ("call_orlm_6", "sed -i 's/bad/ok/' app.py", "", False),
        ("call_orlm_7", "pytest -q", "2 passed", False),
    ]
    sess = _make_session("sess-orlm-1", "Fix app.py bug", turns, "Fixed and verified with pytest.")
    _, rounds, _, src_kind, stats = extract_bash_rounds(sess["messages"])
    assert src_kind == "orlm"
    assert stats["dup_cmds_pruned"] == 1
    assert stats["error_loops_pruned"] == 1
    assert len(rounds) == 5


def test_windowing_validation_and_13gram_decontamination() -> None:
    fake_ip = ".".join(["10", "1", "2", "3"])
    long_turns = [(f"call_t_{i}", f"echo step_{i} && ls -1", f"step_{i}\nREADME.md", False) for i in range(20)]
    long_sess = _make_session("sess-long", f"Inspect project across 20 checks on {fake_ip}", long_turns, "All 20 checks ok.")

    short_turns = [(f"call_s_{i}", f"echo {i}", str(i), False) for i in range(2)]
    short_sess = _make_session("sess-short", "Quick check", short_turns, "Done.")

    eval_line = next(ln for ln in (EVAL_DIR / "terminal_agentic_v1.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    eval_prompt = json.loads(eval_line)["prompt"]
    contam_turns = [(f"call_c_{i}", f"echo c_{i}", f"ok_{i}", False) for i in range(4)]
    contam_sess = _make_session("sess-contam", eval_prompt, contam_turns, "Completed eval prompt.")

    kept, audit = mine_trajectories_from_payloads(
        [long_sess, short_sess, contam_sess], eval_dir=EVAL_DIR, min_steps=3, max_steps=15
    )
    assert audit["ok"] is True
    assert audit["trajectories_kept"] == 2
    assert sorted(r["tool_rounds"] for r in kept) == [5, 15]
    assert audit["dropped"]["too_short"] == 1
    assert audit["dropped"]["contaminated"] == 1
    assert audit["sensitive_residual_count"] == 0
    assert audit["decontamination"]["overlap_13gram_rate"] == 0.0
    assert audit["decontamination"]["zero_leakage"] is True
    for rec in kept:
        ok, reason = validate_openai_trajectory(rec, min_steps=3, max_steps=15)
        assert ok is True, reason


def test_validate_rejects_malformed_or_leaking_trajectories() -> None:
    bad_json_traj = {
        "messages": [
            {"role": "user", "content": "check"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{bad"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "assistant", "content": "done"},
        ]
    }
    ok1, reason1 = validate_openai_trajectory(bad_json_traj, min_steps=1, max_steps=5)
    assert ok1 is False and reason1 == "invalid_arguments_json"

    fake_ip = ".".join(["192", "168", "10", "2"])
    leaking_traj = {
        "messages": [
            {"role": "user", "content": f"check {fake_ip}"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            {"role": "assistant", "content": "done"},
        ]
    }
    ok2, reason2 = validate_openai_trajectory(leaking_traj, min_steps=1, max_steps=5)
    assert ok2 is False and reason2.startswith("sensitive_residual:")
