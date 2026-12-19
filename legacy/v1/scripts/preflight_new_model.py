#!/usr/bin/env python3
"""One-Click Fail-Closed Preflight Redline Gate for New DynaReason Models.

Pure functional script (zero classes; strictly <= 400 lines).
Enforces:
  1. Static Code Discipline (0 `class`, file line caps <=400/800, 0 hardcoded secrets)
  2. Frozen Core & Zero-Gradient Invariant (`optimizer_steps == 0`, `core_sha256` lock)
  3. FM-1 Offline Label Spherical Cosine Collision Gate (`max_cos < 0.75`)
  4. Counterfactual Flip & Worst-Tail Category Gate (refuses high mean hiding collapse)
  5. Support-Disjoint Zero-Drift Gate (`drift_rate <= 0.005`, `max_logit_diff <= 1e-4`)
"""

import argparse
import ast
import json
import os
import pathlib
import re
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dynareason.eval_metrics import core_parameter_hashes, diff_parameter_hashes
from dynareason.templates.label_collision import (
    audit_kb_file_collisions,
    audit_symbol_cosine_collisions,
)

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]


def check_code_discipline(python_files, max_lines=400):
    """Verify zero `class` definitions, line-count bounds, and no hardcoded secrets."""
    violations = []
    audited = []
    for raw_path in python_files or []:
        p = pathlib.Path(raw_path)
        if not p.exists():
            violations.append({"file": str(p), "reason": "file_missing"})
            continue
        text = p.read_text(encoding="utf-8")
        lines = text.splitlines()
        audited.append({"file": str(p), "lines": len(lines)})
        if len(lines) > int(max_lines):
            violations.append({
                "file": str(p),
                "reason": "line_limit_exceeded",
                "lines": len(lines),
                "max_lines": int(max_lines),
            })
        try:
            tree = ast.parse(text, filename=str(p))
        except SyntaxError as exc:
            violations.append({"file": str(p), "reason": "syntax_error", "detail": str(exc)})
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                violations.append({
                    "file": str(p),
                    "reason": "class_forbidden",
                    "name": node.name,
                    "lineno": node.lineno,
                })
        for pat in _SECRET_PATTERNS:
            if pat.search(text):
                violations.append({"file": str(p), "reason": "potential_secret_literal"})
    return {
        "passed": len(violations) == 0,
        "files_checked": len(audited),
        "max_lines": int(max_lines),
        "violations": violations,
    }


def check_frozen_core_invariant(eval_report=None, before_params=None, after_params=None):
    """Enforce `optimizer_steps == 0` and byte-identical `core_sha256`."""
    reasons = []
    mutated_tensors = []
    opt_steps = None
    sha_before = None
    sha_after = None

    if eval_report is not None:
        opt_steps = eval_report.get("optimizer_steps")
        if opt_steps != 0:
            reasons.append("optimizer_steps_nonzero:%r" % (opt_steps,))
        sha_before = eval_report.get("core_sha256_before") or eval_report.get("core_sha256")
        sha_after = eval_report.get("core_sha256_after") or eval_report.get("core_sha256")
        if not sha_before or not sha_after:
            reasons.append("missing_core_sha256")
        elif sha_before != sha_after:
            reasons.append("core_sha256_mismatch")

    if before_params is not None and after_params is not None:
        b_info = core_parameter_hashes(before_params)
        a_info = core_parameter_hashes(after_params)
        diff = diff_parameter_hashes(b_info, a_info)
        sha_before = b_info["aggregate_sha256"]
        sha_after = a_info["aggregate_sha256"]
        if diff["mutated_params"]:
            mutated_tensors = list(diff["mutated_params"])
            reasons.append("tensor_mutation_detected")

    if eval_report is None and (before_params is None or after_params is None):
        reasons.append("no_core_evidence_provided")

    return {
        "passed": len(reasons) == 0,
        "optimizer_steps": opt_steps,
        "core_sha256_before": sha_before,
        "core_sha256_after": sha_after,
        "mutated_tensors": mutated_tensors,
        "reasons": reasons,
    }


def _extract_cf_and_tail_metrics(eval_report):
    """Normalize decisive CF flip rate, worst category rate, and disjoint drift metrics."""
    overall = eval_report.get("overall") or {}
    suites = eval_report.get("suites") or {}

    cf_rate = None
    if "decisive_acc_pct" in overall:
        cf_rate = float(overall["decisive_acc_pct"]) / 100.0
    elif "cf_flip_rate" in eval_report:
        cf_rate = float(eval_report["cf_flip_rate"])

    cat_rates = {}
    for name, entry in suites.items():
        if name == "disjoint_zero_drift" or not isinstance(entry, dict):
            continue
        if "acc_pct" in entry:
            cat_rates[name] = float(entry["acc_pct"]) / 100.0
        elif "rate" in entry:
            cat_rates[name] = float(entry["rate"])
    for name, val in (eval_report.get("per_category") or {}).items():
        if isinstance(val, dict) and "acc_pct" in val:
            cat_rates[name] = float(val["acc_pct"]) / 100.0
        elif isinstance(val, (int, float)):
            cat_rates[name] = float(val)

    worst_cat_name = None
    worst_cat_rate = None
    if cat_rates:
        worst_cat_name, worst_cat_rate = min(cat_rates.items(), key=lambda kv: kv[1])

    drift_rate = None
    max_logit_diff = None
    if "disjoint_drift_pct" in overall:
        drift_rate = float(overall["disjoint_drift_pct"]) / 100.0
    elif "disjoint_flip_rate" in eval_report:
        drift_rate = float(eval_report["disjoint_flip_rate"])
    elif isinstance(suites.get("disjoint_zero_drift"), dict):
        drift_rate = float(suites["disjoint_zero_drift"].get("drift_pct", 0.0)) / 100.0

    if "disjoint_max_logit_diff" in overall:
        max_logit_diff = float(overall["disjoint_max_logit_diff"])
    elif "max_disjoint_logit_diff" in eval_report:
        max_logit_diff = float(eval_report["max_disjoint_logit_diff"])
    elif isinstance(suites.get("disjoint_zero_drift"), dict):
        max_logit_diff = float(suites["disjoint_zero_drift"].get("max_abs_logit_diff", 0.0))

    return {
        "cf_flip_rate": cf_rate,
        "category_rates": cat_rates,
        "worst_category_name": worst_cat_name,
        "worst_category_rate": worst_cat_rate,
        "disjoint_drift_rate": drift_rate,
        "disjoint_max_logit_diff": max_logit_diff,
    }


def check_cf_tail_and_drift(
    eval_report,
    min_cf_flip_rate=0.92,
    min_worst_category_rate=0.80,
    max_disjoint_drift_rate=0.005,
    max_disjoint_logit_diff=1e-4,
):
    """Enforce CF flip, worst-tail category floor, and support-disjoint zero drift."""
    m = _extract_cf_and_tail_metrics(eval_report or {})
    cf_reasons = []
    drift_reasons = []

    if m["cf_flip_rate"] is None:
        cf_reasons.append("missing_cf_flip_rate")
    elif m["cf_flip_rate"] < float(min_cf_flip_rate):
        cf_reasons.append("cf_flip_below_threshold:%.4f<%.4f" % (m["cf_flip_rate"], min_cf_flip_rate))

    if m["worst_category_rate"] is None:
        cf_reasons.append("missing_category_breakdown")
    elif m["worst_category_rate"] < float(min_worst_category_rate):
        cf_reasons.append(
            "worst_tail_collapse:%s=%.4f<%.4f"
            % (m["worst_category_name"], m["worst_category_rate"], min_worst_category_rate)
        )

    if m["disjoint_drift_rate"] is None:
        drift_reasons.append("missing_disjoint_drift_rate")
    elif m["disjoint_drift_rate"] > float(max_disjoint_drift_rate):
        drift_reasons.append(
            "disjoint_drift_exceeded:%.6f>%.6f" % (m["disjoint_drift_rate"], max_disjoint_drift_rate)
        )

    if m["disjoint_max_logit_diff"] is not None and m["disjoint_max_logit_diff"] > float(max_disjoint_logit_diff):
        drift_reasons.append(
            "disjoint_logit_diff_exceeded:%.8f>%.8f" % (m["disjoint_max_logit_diff"], max_disjoint_logit_diff)
        )

    return {
        "cf_and_worst_tail": {
            "passed": len(cf_reasons) == 0,
            "cf_flip_rate": m["cf_flip_rate"],
            "worst_category_name": m["worst_category_name"],
            "worst_category_rate": m["worst_category_rate"],
            "category_rates": m["category_rates"],
            "reasons": cf_reasons,
        },
        "disjoint_zero_drift": {
            "passed": len(drift_reasons) == 0,
            "disjoint_drift_rate": m["disjoint_drift_rate"],
            "disjoint_max_logit_diff": m["disjoint_max_logit_diff"],
            "reasons": drift_reasons,
        },
    }


def run_preflight_gates(
    python_files=None,
    kb_path=None,
    symbols=None,
    custom_symbol_vectors=None,
    salt_map=None,
    eval_report=None,
    before_params=None,
    after_params=None,
    max_lines=400,
    max_label_cosine=0.75,
    min_cf_flip_rate=0.92,
    min_worst_category_rate=0.80,
    max_disjoint_drift_rate=0.005,
    max_disjoint_logit_diff=1e-4,
):
    """Run all 5 fail-closed preflight redline gates and return unified report."""
    gates = {}
    gates["code_discipline"] = check_code_discipline(python_files or [], max_lines=max_lines)
    gates["frozen_core_invariant"] = check_frozen_core_invariant(
        eval_report=eval_report, before_params=before_params, after_params=after_params
    )

    if symbols is not None or custom_symbol_vectors is not None:
        gates["fm1_label_collision"] = audit_symbol_cosine_collisions(
            symbols or list((custom_symbol_vectors or {}).keys()),
            max_cos_threshold=max_label_cosine,
            salt_map=salt_map,
            custom_vectors=custom_symbol_vectors,
        )
    elif kb_path is not None:
        gates["fm1_label_collision"] = audit_kb_file_collisions(
            kb_path, max_cos_threshold=max_label_cosine, salt_map=salt_map
        )
    else:
        gates["fm1_label_collision"] = {"passed": False, "reasons": ["missing_kb_or_symbols"]}

    cf_drift = check_cf_tail_and_drift(
        eval_report,
        min_cf_flip_rate=min_cf_flip_rate,
        min_worst_category_rate=min_worst_category_rate,
        max_disjoint_drift_rate=max_disjoint_drift_rate,
        max_disjoint_logit_diff=max_disjoint_logit_diff,
    )
    gates["cf_and_worst_tail"] = cf_drift["cf_and_worst_tail"]
    gates["disjoint_zero_drift"] = cf_drift["disjoint_zero_drift"]

    failed_gates = sorted(name for name, g in gates.items() if not g.get("passed", False))
    return {
        "all_passed": len(failed_gates) == 0,
        "failed_gates": failed_gates,
        "gates": gates,
    }


def render_preflight_markdown(report):
    """Render concise Markdown summary of preflight gate results."""
    lines = [
        "# DynaReason New-Model Preflight Gate Report",
        "",
        "- **Overall**: `%s`" % ("PASS" if report["all_passed"] else "FAIL"),
        "- **Failed Gates**: `%s`" % (", ".join(report["failed_gates"]) or "none"),
        "",
        "| Gate | Status | Summary |",
        "|---|---|---|",
    ]
    for name, g in report["gates"].items():
        status = "PASS" if g.get("passed") else "FAIL"
        detail = json.dumps({k: v for k, v in g.items() if k != "passed"}, ensure_ascii=False)
        if len(detail) > 140:
            detail = detail[:137] + "..."
        lines.append("| `%s` | **%s** | `%s` |" % (name, status, detail))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="DynaReason New-Model Fail-Closed Preflight Gate")
    ap.add_argument("--manifest", default=None, help="Path to preflight_manifest.json")
    ap.add_argument("--kb", default=None, help="Path to KB .toml/.json for FM-1 collision audit")
    ap.add_argument("--eval-json", default=None, help="Path to evaluation result JSON")
    ap.add_argument("--py-files", nargs="*", default=None, help="Python files to audit")
    ap.add_argument("--max-lines", type=int, default=400)
    ap.add_argument("--max-cos", type=float, default=0.75)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    manifest = json.loads(pathlib.Path(args.manifest).read_text(encoding="utf-8")) if args.manifest else {}
    py_files = args.py_files if args.py_files is not None else manifest.get("python_files", [])
    kb_path = args.kb or manifest.get("kb_path")
    eval_rep = json.loads(pathlib.Path(args.eval_json).read_text(encoding="utf-8")) if args.eval_json else None

    report = run_preflight_gates(
        python_files=py_files,
        kb_path=kb_path,
        eval_report=eval_rep,
        max_lines=int(manifest.get("max_new_file_lines", args.max_lines)),
        max_label_cosine=float(manifest.get("max_label_cosine", args.max_cos)),
        min_cf_flip_rate=float(manifest.get("min_cf_flip_rate", 0.92)),
        min_worst_category_rate=float(manifest.get("min_worst_category_rate", 0.80)),
        max_disjoint_drift_rate=float(manifest.get("max_disjoint_drift_rate", 0.005)),
        max_disjoint_logit_diff=float(manifest.get("max_disjoint_logit_diff", 1e-4)),
    )
    if args.out_json:
        pathlib.Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        pathlib.Path(args.out_md).write_text(render_preflight_markdown(report), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
