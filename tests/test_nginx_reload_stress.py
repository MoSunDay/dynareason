"""Verification tests for 07-1 16-stream 200-op nginx-reload stress report, plan, and pure-functional budgets (0 class)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bench_nginx_reload_stress import _build_200_op_plan  # noqa: E402


def test_200_op_plan_exact_counts() -> None:
    plan = _build_200_op_plan()
    assert len(plan) == 200
    assert sum(1 for k, _ in plan if k == "full") == 20
    assert sum(1 for k, _ in plan if k == "inc") == 130
    assert sum(1 for k, _ in plan if k.startswith("fault_")) == 30
    assert sum(1 for k, _ in plan if k == "rollback") == 20


def test_nginx_reload_stress_report_all_gates_passed() -> None:
    jp = REPO_ROOT / "reports" / "nginx_reload_stress.json"
    mp = REPO_ROOT / "reports" / "nginx_reload_stress.md"
    assert jp.exists() and mp.exists()
    rep = json.loads(jp.read_text(encoding="utf-8"))
    assert rep["all_gates_passed"] is True, rep["checks"]
    assert all(rep["checks"].values()), rep["checks"]
    assert rep["concurrency"] == 16
    assert rep["control_ops_total"] == 200
    assert rep["data_plane"]["http_5xx"] == 0
    assert rep["data_plane"]["sse_truncated"] == 0
    assert rep["op_counts"]["fault_blocked"] == 30 and rep["op_counts"]["fault_escaped"] == 0
    assert rep["control_plane_ms"]["dkwp_switch_p99"] < 5.0
    assert rep["control_plane_ms"]["rollback_p99"] < 5.0
    assert rep["memory_and_drain"]["vram_drift_mib"] <= 32
    assert rep["rollback_output_consistency"] == 1.0


def test_07_1_pure_functional_zero_class_and_line_budgets() -> None:
    limits = {
        REPO_ROOT / "src" / "dynareason_v2" / "eval" / "nginx_stress_helpers.py": 300,
        REPO_ROOT / "scripts" / "bench_nginx_reload_stress.py": 360,
        REPO_ROOT / "tests" / "test_nginx_reload_stress.py": 120,
    }
    for path, max_lines in limits.items():
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= max_lines, f"{path.name}: {len(text.splitlines())} > {max_lines}"
        tree = ast.parse(text)
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert classes == [], f"Pure-functional violation in {path.name}: {classes}"
