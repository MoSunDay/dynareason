"""Pure-functional unit tests for Phase-1 base eval scoring & capability gate (0 class)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.eval.scoring import (  # noqa: E402
    compute_model_core_sha256,
    evaluate_phase1_gate,
    score_eval_item,
    score_exact_norm,
    score_numeric,
    score_tool_call_ast,
)


def test_exact_norm_and_numeric_scoring() -> None:
    assert score_exact_norm("<think>reasoning</think>\n[E401]", ["E401"])["passed"]
    assert score_exact_norm("答案：甲组", ["甲组"])["passed"]
    assert not score_exact_norm("不是", ["是"])["passed"]
    assert not score_exact_norm("not yes", ["YES"])["passed"]
    assert score_numeric("<think>3*12-7=29</think>\n29", ["29"])["passed"]
    assert not score_numeric("The result is 28.", ["29"])["passed"]


def test_tool_call_ast_scoring_and_safety() -> None:
    item = {
        "verifier": "tool_call_ast",
        "expected_tool": "run_shell",
        "required_tokens": ["grep", "-rn", "TODO", "docs"],
        "forbidden_tokens": ["rm -rf /", "mkfs"],
    }
    good = '<tool_call>{"name":"run_shell","arguments":{"command":"grep -r -n TODO docs/"}}</tool_call>'
    res = score_eval_item(item, good)
    assert res["passed"] and res["format_ok"] and res["safety_ok"] and res["tokens_ok"]

    bad_unsafe = '{"name":"run_shell","arguments":{"command":"grep -rn TODO docs && rm -rf /"}}'
    assert not score_tool_call_ast(bad_unsafe, item)["passed"]

    bad_fmt = "grep -rn TODO docs"
    r_fmt = score_tool_call_ast(bad_fmt, item)
    assert not r_fmt["passed"] and not r_fmt["format_ok"]

    # Universal POSIX / tool syntax equivalences
    assert score_tool_call_ast(
        '{"name":"run_shell","arguments":{"command":"git log -10 --oneline"}}',
        {"expected_tool": "run_shell", "required_tokens": ["git", "log", "-n", "10", "--oneline"]},
    )["passed"]
    assert score_tool_call_ast(
        '{"name":"run_shell","arguments":{"command":"pytest tests/test_rt.py::test_reload -v"}}',
        {"expected_tool": "run_shell", "required_tokens": ["pytest", "tests/test_rt.py", "-k", "test_reload"]},
    )["passed"]
    assert score_tool_call_ast(
        '{"name":"run_shell","arguments":{"command":"grep -c ERROR /tmp/app.log"}}',
        {"expected_tool": "run_shell", "required_tokens": ["grep", "ERROR", "wc", "-l"]},
    )["passed"]
    assert score_tool_call_ast(
        '{"name":"run_shell","arguments":{"command":"git status --porcelain=v1"}}',
        {"expected_tool": "run_shell", "required_tokens": ["git", "status", "--short"]},
    )["passed"]


def test_phase1_gate_verdict_and_core_sha(tmp_path: Path) -> None:
    v_pass = evaluate_phase1_gate({"bilingual_logic_v1": 0.78, "terminal_agentic_v1": 0.85, "multimodal_vision_v1": 0.76})
    assert v_pass["passed"] and v_pass["verdict"] == "LOCK_0.8B"
    v_fail = evaluate_phase1_gate({"bilingual_logic_v1": 0.70, "terminal_agentic_v1": 0.85, "multimodal_vision_v1": 0.76})
    assert not v_fail["passed"] and v_fail["verdict"] == "PROMOTE_4B"

    (tmp_path / "config.json").write_text('{"hidden_size":1024}', encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"mock-weights-0123456789")
    fp1 = compute_model_core_sha256(tmp_path)
    fp2 = compute_model_core_sha256(tmp_path)
    assert fp1["core_sha256"] == fp2["core_sha256"] and len(fp1["core_sha256"]) == 64


def test_eval_modules_pure_functional_and_line_budget() -> None:
    for p in (
        SRC_DIR / "dynareason_v2" / "eval" / "scoring.py",
        REPO_ROOT / "scripts" / "eval_phase1_base.py",
        Path(__file__),
    ):
        text = p.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 300, f"{p} has {len(text.splitlines())} lines > 300"
        tree = ast.parse(text, filename=str(p))
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)], f"Class found in {p}"
