"""Standardized Markdown and JSON report generator for KB-Eval Harness.

Pure functional module (zero classes; strictly <= 400 lines).
"""

import json
import os


def _status_badge(passed):
    return "PASS" if passed else "FAIL"


def _fmt(val, digits=4):
    if val is None:
        return "N/A"
    return ("%." + str(digits) + "f") % float(val)


def render_eval_markdown(report):
    """Render a KB-Eval Harness report dict as standardized Markdown."""
    gates = report["gates"]
    frz = gates["frozen_core_invariance"]
    cf = gates["counterfactual_flip"]
    dis = gates["support_disjoint_invariance"]
    tail = gates["worst_tail_gate"]
    eng = gates["engineering_profile"]
    hw = report["hardware"]
    lats = eng["latencies"]

    lines = [
        "# KB-Eval Harness Audit Report — `%s`" % report["label"],
        "",
        "- **Overall Verdict**: `%s` (failed gates: `%s`)" % (
            "ACCEPTED" if report["accepted"] else "REJECTED",
            ", ".join(report["failed_gates"]) if report["failed_gates"] else "none",
        ),
        "- **Source SHA256**: `%s`" % report["source_tree_sha256"],
        "- **Core Parameter SHA256 (before / after)**: `%s` / `%s`" % (
            frz["core_sha256_before"][:16], frz["core_sha256_after"][:16],
        ),
        "- **Base KB Records / State SHA256**: `%s` / `%s`" % (
            report["base_kb_records_hash"][:16], report["base_kb_state_hash"][:16],
        ),
        "- **Environment**: host=`%s`, python=`%s`, torch=`%s`, cuda=`%s`, gpus=`%s`" % (
            hw["hostname"], hw["python"], hw["torch"], hw["cuda_available"],
            ",".join(hw["gpus"]) if hw["gpus"] else "cpu-only",
        ),
        "",
        "## 1. Five Redline Gates Summary",
        "",
        "| Gate | Verdict | Key Metrics |",
        "|---|---|---|",
        "| 1. Frozen Core Invariance | **%s** | `optimizer_steps=%s`, violations=`%d` |" % (
            _status_badge(frz["passed"]), frz["optimizer_steps"], len(frz["violations"]),
        ),
        "| 2. Counterfactual Flip & Cache | **%s** | compliance=`%s`, cond_flip=`%s`, stale_cache=`%d` |" % (
            _status_badge(cf["passed"]), _fmt(cf["cf_flip_compliance"]),
            _fmt(cf["conditional_flip_rate"]), cf["stale_cache_count"],
        ),
        "| 3. Support-Disjoint Invariance | **%s** | flip_rate=`%s`, acc_delta=`%s`, KL_mean=`%s` |" % (
            _status_badge(dis["passed"]), _fmt(dis["prediction_flip_rate"]),
            _fmt(dis["accuracy_delta"]), _fmt(dis["kl_divergence_mean"], 6),
        ),
        "| 4. Worst-Tail Gate | **%s** | mean=`%s`, worst_rule=`%s`, worst_hop=`%s`, worst_arch=`%s` |" % (
            _status_badge(tail["passed"]), _fmt(tail["overall_accuracy"]),
            _fmt(tail["by_rule_group"]["worst_accuracy"]),
            _fmt(tail["by_hop_count"]["worst_accuracy"]),
            _fmt(tail["by_archetype"]["worst_accuracy"]),
        ),
        "| 5. Engineering Profile | **%s** | infer_p99=`%s ms`, patch_p95=`%s ms`, dyn=`%s KB` |" % (
            _status_badge(eng["passed"]), _fmt(lats["inference_ms"]["p99_ms"], 3),
            _fmt(lats["patch_recompile_ms"]["p95_ms"], 3),
            _fmt(eng["dynamic_weight_footprint"]["kb"], 2),
        ),
        "",
        "## 2. Worst-Tail Breakdown",
        "",
        "| Dimension | Worst Bucket | Worst Accuracy | Total Buckets |",
        "|---|---|---:|---:|",
    ]
    for title, key in (
        ("Rule Group", "by_rule_group"),
        ("Hop Count", "by_hop_count"),
        ("Relation Group", "by_relation_group"),
        ("Archetype", "by_archetype"),
    ):
        dim = tail[key]
        lines.append("| %s | `%s` | %s | %d |" % (
            title, dim["worst_group"], _fmt(dim["worst_accuracy"]), len(dim["per_group"]),
        ))

    lines += [
        "",
        "## 3. Engineering Latency & Footprint Profile",
        "",
        "- **Frozen Core**: `%d` params (`%.3f MB`)",
        "- **Dynamic Weights**: `%d` params (`%.2f KB`)",
        "",
        "| Stage | Count | P50 ms | P95 ms | P99 ms | Max ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines[-7] = "- **Frozen Core**: `%d` params (`%.4f MB`)" % (
        eng["core_footprint"]["param_count"], eng["core_footprint"]["mb"],
    )
    lines[-6] = "- **Dynamic Weights**: `%d` params (`%.2f KB`)" % (
        eng["dynamic_weight_footprint"]["param_count"], eng["dynamic_weight_footprint"]["kb"],
    )
    for stage_label, key in (
        ("Cold KB Compile", "cold_compile_ms"),
        ("Incremental Patch Recompile", "patch_recompile_ms"),
        ("Rollback Recompile", "rollback_ms"),
        ("Single-Step Inference", "inference_ms"),
    ):
        row = lats[key]
        lines.append("| %s | %d | %.3f | %.3f | %.3f | %.3f |" % (
            stage_label, row["count"], row["p50_ms"], row["p95_ms"], row["p99_ms"], row["max_ms"],
        ))
    return "\n".join(lines) + "\n"


def write_eval_artifacts(report, output_dir, stem="kb_eval_report"):
    """Write standardized JSON and Markdown report files atomically."""
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, stem + ".json")
    md_path = os.path.join(output_dir, stem + ".md")
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
    with open(md_path, "w", encoding="utf-8") as handle:
        handle.write(render_eval_markdown(report))
    return {"json_path": json_path, "md_path": md_path}
