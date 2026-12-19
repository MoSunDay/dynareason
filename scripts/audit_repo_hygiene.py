#!/usr/bin/env python3
"""Automated DynaReason v2 repository hygiene, pure-functional, line-limit & security audit (0 class)."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src/dynareason_v2", "tests", "scripts")
FORBIDDEN_WEIGHT_EXTS = (".safetensors", ".gguf", ".pt", ".pth", ".bin", ".dkw", ".dkwp")
LEGACY_V1_MIN_FILES = 224
MAX_NEW_FILE_LINES = 400
MAX_ITERATED_FILE_LINES = 800
MAX_TRACKED_FILE_BYTES = 20 * 1024 * 1024

# Explicit synthetic unit-test fixtures that intentionally test secret-scrubbing / mock-HTTP rejection
TEST_FIXTURE_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "tests/test_data_pipeline.py": ("openai_key", "priv_key"),
    "tests/test_ontology_ingest.py": ("ext_http_url",),
}

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("gh_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("priv_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("bearer_lit", re.compile(r"Bearer\s+[A-Za-z0-9._-]{20,}")),
    ("ext_http_url", re.compile(r"https?://(?!127\.0\.0\.1|localhost|github\.com/MoSunDay|example\.com)[A-Za-z0-9._-]+")),
)


def _iter_source_files(root: Path) -> tuple[list[Path], list[Path]]:
    py_files: list[Path] = []
    sh_files: list[Path] = []
    for rel in SCAN_DIRS:
        base = root / rel
        if not base.exists():
            continue
        py_files.extend(sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts))
        sh_files.extend(sorted(p for p in base.rglob("*.sh") if "__pycache__" not in p.parts))
    return py_files, sh_files


def _check_python_ast_and_lines(root: Path, py_files: list[Path]) -> dict[str, Any]:
    class_violations: list[dict[str, Any]] = []
    line_violations: list[dict[str, Any]] = []
    max_lines = 0
    longest_file = ""
    for fp in py_files:
        rel = fp.relative_to(root).as_posix()
        txt = fp.read_text(encoding="utf-8")
        n_lines = len(txt.splitlines())
        if n_lines > max_lines:
            max_lines, longest_file = n_lines, rel
        limit = MAX_NEW_FILE_LINES
        if rel == "scripts/audit_repo_hygiene.py":
            limit = 240
        if n_lines > limit:
            line_violations.append({"file": rel, "lines": n_lines, "limit": limit})
        tree = ast.parse(txt, filename=rel)
        cls_names = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        if cls_names:
            class_violations.append({"file": rel, "classes": cls_names})
    return {
        "python_files_audited": len(py_files),
        "max_python_lines": max_lines,
        "longest_python_file": longest_file,
        "class_violations": class_violations,
        "line_violations": line_violations,
        "zero_class_passed": len(class_violations) == 0,
        "line_limit_passed": len(line_violations) == 0,
    }


def _check_shell_scripts(root: Path, sh_files: list[Path]) -> dict[str, Any]:
    violations: list[dict[str, Any]] = []
    checked: list[dict[str, Any]] = []
    for fp in sh_files:
        rel = fp.relative_to(root).as_posix()
        n_lines = len(fp.read_text(encoding="utf-8").splitlines())
        limit = 160 if rel == "scripts/reproduce_v2.sh" else 240
        checked.append({"file": rel, "lines": n_lines, "limit": limit})
        if n_lines > limit:
            violations.append({"file": rel, "lines": n_lines, "limit": limit})
        syntax = subprocess.run(["bash", "-n", str(fp)], capture_output=True, text=True, check=False)
        if syntax.returncode != 0:
            violations.append({"file": rel, "bash_syntax_error": syntax.stderr.strip()})
    return {
        "shell_files_audited": len(sh_files),
        "checked": checked,
        "violations": violations,
        "passed": len(violations) == 0,
    }


def _check_secrets_and_urls(root: Path, files: list[Path]) -> dict[str, Any]:
    violations: list[dict[str, Any]] = []
    allowlisted_fixtures: list[dict[str, Any]] = []
    for fp in files:
        rel = fp.relative_to(root).as_posix()
        allowed_kinds = TEST_FIXTURE_ALLOWLIST.get(rel, ())
        txt = fp.read_text(encoding="utf-8", errors="replace")
        for kind, rx in SECRET_PATTERNS:
            for m in rx.finditer(txt):
                item = {"file": rel, "kind": kind, "snippet": m.group(0)[:40]}
                if kind in allowed_kinds:
                    allowlisted_fixtures.append(item)
                else:
                    violations.append(item)
    return {
        "violations": violations,
        "allowlisted_test_fixtures": allowlisted_fixtures,
        "passed": len(violations) == 0,
    }


def _check_git_and_legacy_v1(root: Path) -> dict[str, Any]:
    tracked = subprocess.check_output(["git", "-C", str(root), "ls-files"], text=True).splitlines()
    v1_files = [f for f in tracked if f.startswith("legacy/v1/")]
    forbidden_bins = [f for f in tracked if any(f.endswith(ext) for ext in FORBIDDEN_WEIGHT_EXTS)]
    oversized: list[dict[str, Any]] = []
    for rel in tracked:
        fp = root / rel
        if fp.is_file() and fp.stat().st_size >= MAX_TRACKED_FILE_BYTES:
            oversized.append({"file": rel, "bytes": fp.stat().st_size})
    v1_readme = (root / "legacy/v1/README.md").is_file()
    return {
        "tracked_files_total": len(tracked),
        "legacy_v1_files": len(v1_files),
        "legacy_v1_readme_exists": v1_readme,
        "forbidden_binary_weights": forbidden_bins,
        "oversized_tracked_files": oversized,
        "passed": len(v1_files) >= LEGACY_V1_MIN_FILES and v1_readme and not forbidden_bins and not oversized,
    }


def _check_reports_integrity(root: Path) -> dict[str, Any]:
    rdir = root / "reports"
    manifests: list[dict[str, Any]] = []
    parse_errors: list[dict[str, Any]] = []
    for rp in sorted(rdir.glob("*.json")):
        if rp.name == "repo_hygiene_audit.json":
            continue
        raw = rp.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        try:
            json.loads(raw.decode("utf-8"))
        except Exception as exc:
            parse_errors.append({"file": f"reports/{rp.name}", "error": str(exc)})
        manifests.append({"file": f"reports/{rp.name}", "bytes": len(raw), "sha256": sha})
    return {
        "json_reports_count": len(manifests),
        "parse_errors": parse_errors,
        "reports": manifests,
        "passed": len(manifests) >= 10 and not parse_errors,
    }


def run_repo_hygiene_audit(root: Path = REPO_ROOT, *, out_json: Path | None = None) -> dict[str, Any]:
    """Execute complete DynaReason v2 repository audit and return structured JSON summary."""
    py_files, sh_files = _iter_source_files(root)
    py_audit = _check_python_ast_and_lines(root, py_files)
    sh_audit = _check_shell_scripts(root, sh_files)
    sec_audit = _check_secrets_and_urls(root, py_files + sh_files)
    git_audit = _check_git_and_legacy_v1(root)
    rep_audit = _check_reports_integrity(root)

    checks = {
        "zero_class_python": py_audit["zero_class_passed"],
        "line_limits_ok": py_audit["line_limit_passed"],
        "shell_scripts_ok": sh_audit["passed"],
        "zero_hardcoded_secrets": sec_audit["passed"],
        "git_and_legacy_v1_intact": git_audit["passed"],
        "json_reports_valid": rep_audit["passed"],
    }
    report = {
        "schema_version": "dynareason_repo_hygiene_audit_v1",
        "all_gates_passed": all(checks.values()),
        "checks": checks,
        "python": py_audit,
        "shell": sh_audit,
        "security": sec_audit,
        "git_and_legacy_v1": git_audit,
        "reports_manifest": rep_audit,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit DynaReason v2 repo hygiene, 0-class, line limits & security.")
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()
    out_p = Path(args.out_json) if args.out_json else None
    rep = run_repo_hygiene_audit(Path(args.root).resolve(), out_json=out_p)
    print(json.dumps({
        "all_gates_passed": rep["all_gates_passed"],
        "checks": rep["checks"],
        "python_files_audited": rep["python"]["python_files_audited"],
        "max_python_lines": rep["python"]["max_python_lines"],
        "longest_python_file": rep["python"]["longest_python_file"],
        "shell_files_audited": rep["shell"]["shell_files_audited"],
        "legacy_v1_files": rep["git_and_legacy_v1"]["legacy_v1_files"],
        "json_reports_count": rep["reports_manifest"]["json_reports_count"],
    }, indent=2, ensure_ascii=False))
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
