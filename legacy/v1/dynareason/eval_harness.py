"""Zero-optimizer-step external-KB evaluation harness and 5-redline auditor.

Pure functional module (zero classes; strictly <= 400 lines).
Enforces five hard gates across M3->M6:
  1. Frozen Core Invariance (byte-exact core parameter_sha256 + optimizer_steps == 0)
  2. Counterfactual Flip Compliance + Anti-Stale-Cache verification
  3. Support-Disjoint Invariance (zero drift & KL bound on unrelated probes)
  4. Worst-Tail Gate (worst rule_group / hop_count / relation_group / archetype)
  5. Engineering Latency & Footprint Profiler (cold/patch/rollback/infer + bytes)
"""

import time

import torch

from dynareason.eval_metrics import (
    core_parameter_hashes, diff_parameter_hashes, group_tail_accuracy,
    hardware_environment, kl_divergence, latency_percentiles,
    source_tree_sha256, tensor_dict_footprint,
)
from dynareason.kb_store import apply_overlay_patch, create_kb_snapshot, rollback_kb

DEFAULT_THRESHOLDS = {
    "min_cf_flip_compliance": 0.90,
    "min_conditional_flip_rate": 0.90,
    "max_stale_cache_count": 0,
    "max_disjoint_flip_rate": 0.01,
    "max_disjoint_abs_acc_delta": 0.01,
    "max_disjoint_kl_mean": 1e-3,
    "max_disjoint_kl_max": 1e-2,
    "min_worst_rule_acc": 0.90,
    "min_worst_hop_acc": 0.90,
    "min_worst_relation_acc": 0.90,
    "min_worst_archetype_acc": 0.90,
    "max_inference_p99_ms": None,
    "max_patch_recompile_p95_ms": None,
}


def _sync_cuda(params):
    if any(isinstance(v, torch.Tensor) and v.is_cuda for v in params.values()):
        torch.cuda.synchronize()


def _check_frozen(core_params, baseline_hashes, stage, optimizer_steps, violations):
    if type(optimizer_steps) is not int or optimizer_steps != 0:
        violations.append({
            "stage": stage, "reason": "nonzero_optimizer_steps",
            "optimizer_steps": optimizer_steps,
        })
    now_hashes = core_parameter_hashes(core_params)
    diff = diff_parameter_hashes(baseline_hashes, now_hashes)
    if not diff["unchanged"]:
        violations.append({
            "stage": stage, "reason": "core_parameter_mutated",
            "before_sha256": diff["before_sha256"],
            "after_sha256": diff["after_sha256"],
            "mutated_params": diff["mutated_params"],
        })
    return now_hashes


def _extract_logits(pred_out):
    raw = pred_out.get("logits")
    if raw is None:
        raw = pred_out.get("probs")
    if raw is None:
        return None
    if isinstance(raw, torch.Tensor):
        return raw.detach().cpu().reshape(-1).tolist()
    return [float(x) for x in raw]


def _predict_timed(adapter, runtime, query, core_params, infer_times_ms):
    _sync_cuda(core_params)
    t0 = time.perf_counter()
    out = adapter["predict"](runtime, query)
    _sync_cuda(core_params)
    infer_times_ms.append((time.perf_counter() - t0) * 1000.0)
    return out


def _fresh_predict(adapter, core_params, kb_state, query):
    if "predict_fresh" in adapter and adapter["predict_fresh"] is not None:
        return adapter["predict_fresh"](core_params, kb_state, query)
    fresh_rt = adapter["compile_cold"](core_params, kb_state)
    return adapter["predict"](fresh_rt, query)


def _is_stale(observed_out, fresh_out, tol=1e-4):
    if observed_out["prediction"] != fresh_out["prediction"]:
        return True
    obs_l = _extract_logits(observed_out)
    fr_l = _extract_logits(fresh_out)
    if obs_l is not None and fr_l is not None and len(obs_l) == len(fr_l):
        if any(abs(a - b) > tol for a, b in zip(obs_l, fr_l)):
            return True
    return False


def _evaluate_cf_trial(adapter, core_params, base_kb, base_rt, trial,
                       baseline_hashes, frozen_violations, timings, stale_events):
    """Execute one paired counterfactual overlay patch trial with rollback."""
    trial_id = str(trial.get("trial_id", "trial"))
    patch = trial["patch"]
    snap_id = "harness_base_" + trial_id
    snap_res = create_kb_snapshot(base_kb, snap_id, "op-snap-" + trial_id)
    if not snap_res["ok"]:
        raise RuntimeError("snapshot failed: %s" % snap_res["error"])
    kb_snapped = snap_res["state"]
    ov_res = apply_overlay_patch(kb_snapped, patch, "op-patch-" + trial_id)
    if not ov_res["ok"] or not ov_res["applied"]:
        raise RuntimeError("overlay patch failed in trial %s: %s" % (trial_id, ov_res["error"]))
    patched_kb = ov_res["state"]
    patch_diff = ov_res["diff"]

    # Measure incremental patch recompilation
    _sync_cuda(core_params)
    t0 = time.perf_counter()
    patched_rt = adapter["apply_patch"](base_rt, patched_kb, patch_diff)
    _sync_cuda(core_params)
    timings["patch_recompile_ms"].append((time.perf_counter() - t0) * 1000.0)
    _check_frozen(
        core_params, baseline_hashes, "apply_patch:" + trial_id,
        patched_rt.get("optimizer_steps", 0), frozen_violations,
    )
    fresh_patched_rt = (
        None if adapter.get("predict_fresh") is not None
        else adapter["compile_cold"](core_params, patched_kb)
    )

    cf_rows, disjoint_rows, tail_rows = [], [], []
    for idx, q in enumerate(trial.get("cf_queries", ())):
        pre = _predict_timed(adapter, base_rt, q, core_params, timings["inference_ms"])
        post = _predict_timed(adapter, patched_rt, q, core_params, timings["inference_ms"])
        _check_frozen(
            core_params, baseline_hashes, "cf_predict:%s:%d" % (trial_id, idx),
            post.get("optimizer_steps", 0), frozen_violations,
        )
        fresh = (
            adapter["predict_fresh"](core_params, patched_kb, q)
            if fresh_patched_rt is None else adapter["predict"](fresh_patched_rt, q)
        )
        if _is_stale(post, fresh):
            stale_events.append({
                "trial_id": trial_id, "query_id": q.get("id", idx), "kind": "cf",
                "observed": post["prediction"], "fresh": fresh["prediction"],
            })
        old_gold, new_gold = q["old_gold"], q["new_gold"]
        pre_ok = pre["prediction"] == old_gold
        post_new = post["prediction"] == new_gold
        post_old = post["prediction"] == old_gold
        kl_val = kl_divergence(_extract_logits(post), _extract_logits(pre))
        cf_rows.append({
            "trial_id": trial_id, "query_id": q.get("id", idx),
            "pre_ok": pre_ok, "post_new": post_new, "post_old": post_old,
            "changed": pre["prediction"] != post["prediction"], "kl_shift": kl_val,
        })
        tail_rows.append({
            "rule_group": q.get("rule_group", "default"),
            "hop_count": q.get("hop_count", 1),
            "relation_group": q.get("relation_group", "default"),
            "archetype": q.get("archetype", "default"),
            "correct": post_new,
        })

    for idx, q in enumerate(trial.get("disjoint_queries", ())):
        pre = _predict_timed(adapter, base_rt, q, core_params, timings["inference_ms"])
        post = _predict_timed(adapter, patched_rt, q, core_params, timings["inference_ms"])
        fresh = (
            adapter["predict_fresh"](core_params, patched_kb, q)
            if fresh_patched_rt is None else adapter["predict"](fresh_patched_rt, q)
        )
        if _is_stale(post, fresh):
            stale_events.append({
                "trial_id": trial_id, "query_id": q.get("id", idx), "kind": "disjoint",
                "observed": post["prediction"], "fresh": fresh["prediction"],
            })
        gold = q["gold"]
        kl_val = kl_divergence(_extract_logits(pre), _extract_logits(post))
        disjoint_rows.append({
            "trial_id": trial_id, "query_id": q.get("id", idx),
            "pre_ok": pre["prediction"] == gold,
            "post_ok": post["prediction"] == gold,
            "flipped": pre["prediction"] != post["prediction"],
            "kl": 0.0 if kl_val is None else kl_val,
        })

    # Verify rollback restores exact KB records_hash and frozen weights
    rb_res = rollback_kb(patched_kb, snap_id, "op-rb-" + trial_id)
    if not rb_res["ok"] or rb_res["state"]["records_hash"] != base_kb["records_hash"]:
        raise RuntimeError("rollback mismatch in trial %s" % trial_id)
    rb_fn = adapter.get("rollback_runtime") or adapter["apply_patch"]
    _sync_cuda(core_params)
    t0 = time.perf_counter()
    rb_rt = rb_fn(patched_rt, rb_res["state"], rb_res["diff"])
    _sync_cuda(core_params)
    timings["rollback_ms"].append((time.perf_counter() - t0) * 1000.0)
    _check_frozen(
        core_params, baseline_hashes, "rollback:" + trial_id,
        rb_rt.get("optimizer_steps", 0), frozen_violations,
    )
    return {
        "trial_id": trial_id, "patch_id": patch["patch_id"],
        "patched_records_hash": patched_kb["records_hash"],
        "rollback_records_hash": rb_res["state"]["records_hash"],
        "affected_counts": {
            "entities": len(patch_diff["affected_entities"]),
            "rules": len(patch_diff["affected_rules"]),
            "cards": len(patch_diff["affected_cards"]),
        },
        "cf_rows": cf_rows, "disjoint_rows": disjoint_rows, "tail_rows": tail_rows,
        "dynamic_weights": patched_rt.get("dynamic_weights", {}),
    }


def run_kb_eval_harness(adapter, base_kb, base_queries, cf_trials,
                        thresholds=None, label="dynareason-eval",
                        raise_on_failure=False):
    """Run all 5 redline gates and return a structured audit report dictionary."""
    cfg = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        cfg.update(thresholds)
    core_params = adapter["core_params"]
    baseline_hashes = core_parameter_hashes(core_params)
    frozen_violations, stale_events = [], []
    timings = {
        "cold_compile_ms": [], "patch_recompile_ms": [],
        "rollback_ms": [], "inference_ms": [],
    }

    # 1. Cold KB compilation
    _sync_cuda(core_params)
    t0 = time.perf_counter()
    base_rt = adapter["compile_cold"](core_params, base_kb)
    _sync_cuda(core_params)
    timings["cold_compile_ms"].append((time.perf_counter() - t0) * 1000.0)
    _check_frozen(
        core_params, baseline_hashes, "cold_compile",
        base_rt.get("optimizer_steps", 0), frozen_violations,
    )

    # 2. Base queries evaluation (feeds global + worst-tail gates)
    tail_rows = []
    for idx, q in enumerate(base_queries):
        out = _predict_timed(adapter, base_rt, q, core_params, timings["inference_ms"])
        _check_frozen(
            core_params, baseline_hashes, "base_predict:%d" % idx,
            out.get("optimizer_steps", 0), frozen_violations,
        )
        tail_rows.append({
            "rule_group": q.get("rule_group", "default"),
            "hop_count": q.get("hop_count", 1),
            "relation_group": q.get("relation_group", "default"),
            "archetype": q.get("archetype", "default"),
            "correct": out["prediction"] == q["gold"],
        })

    # 3. Paired counterfactual + support-disjoint trials
    all_cf, all_disjoint, trial_summaries = [], [], []
    last_dyn = base_rt.get("dynamic_weights", {})
    for trial in cf_trials:
        res = _evaluate_cf_trial(
            adapter, core_params, base_kb, base_rt, trial,
            baseline_hashes, frozen_violations, timings, stale_events,
        )
        all_cf.extend(res["cf_rows"])
        all_disjoint.extend(res["disjoint_rows"])
        tail_rows.extend(res["tail_rows"])
        if res["dynamic_weights"]:
            last_dyn = res["dynamic_weights"]
        trial_summaries.append({
            "trial_id": res["trial_id"], "patch_id": res["patch_id"],
            "patched_records_hash": res["patched_records_hash"],
            "rollback_records_hash": res["rollback_records_hash"],
            "affected_counts": res["affected_counts"],
        })

    final_hashes = _check_frozen(core_params, baseline_hashes, "final", 0, frozen_violations)

    # Aggregate 5 gates
    n_cf = len(all_cf)
    base_ok_cf = [r for r in all_cf if r["pre_ok"]]
    cf_compliance = (sum(1 for r in all_cf if r["post_new"]) / n_cf) if n_cf else 1.0
    cond_flip = (sum(1 for r in base_ok_cf if r["post_new"]) / len(base_ok_cf)) if base_ok_cf else (1.0 if not n_cf else 0.0)
    stale_old = (sum(1 for r in base_ok_cf if r["post_old"]) / len(base_ok_cf)) if base_ok_cf else 0.0
    change_rate = (sum(1 for r in all_cf if r["changed"]) / n_cf) if n_cf else 0.0
    cf_kls = [r["kl_shift"] for r in all_cf if r["kl_shift"] is not None]

    n_dis = len(all_disjoint)
    dis_flip = (sum(1 for r in all_disjoint if r["flipped"]) / n_dis) if n_dis else 0.0
    dis_pre_acc = (sum(1 for r in all_disjoint if r["pre_ok"]) / n_dis) if n_dis else 1.0
    dis_post_acc = (sum(1 for r in all_disjoint if r["post_ok"]) / n_dis) if n_dis else 1.0
    dis_delta = dis_post_acc - dis_pre_acc
    dis_kl_mean = (sum(r["kl"] for r in all_disjoint) / n_dis) if n_dis else 0.0
    dis_kl_max = max((r["kl"] for r in all_disjoint), default=0.0)

    overall_acc = (sum(1 for r in tail_rows if r["correct"]) / len(tail_rows)) if tail_rows else 1.0
    by_rule = group_tail_accuracy(tail_rows, "rule_group")
    by_hop = group_tail_accuracy(tail_rows, "hop_count")
    by_rel = group_tail_accuracy(tail_rows, "relation_group")
    by_arch = group_tail_accuracy(tail_rows, "archetype")

    lat_summary = {k: latency_percentiles(v) for k, v in timings.items()}
    core_fp = tensor_dict_footprint(core_params)
    dyn_fp = tensor_dict_footprint(last_dyn)

    def _floor_ok(val, floor):
        return True if val is None else (val >= floor)

    gates = {
        "frozen_core_invariance": {
            "passed": len(frozen_violations) == 0,
            "optimizer_steps": 0 if not frozen_violations else -1,
            "core_sha256_before": baseline_hashes["aggregate_sha256"],
            "core_sha256_after": final_hashes["aggregate_sha256"],
            "violations": tuple(frozen_violations),
        },
        "counterfactual_flip": {
            "passed": (
                cf_compliance >= cfg["min_cf_flip_compliance"]
                and cond_flip >= cfg["min_conditional_flip_rate"]
                and len(stale_events) <= cfg["max_stale_cache_count"]
            ),
            "trials": n_cf,
            "baseline_accuracy": round(len(base_ok_cf) / n_cf, 6) if n_cf else 1.0,
            "cf_flip_compliance": round(cf_compliance, 6),
            "conditional_flip_rate": round(cond_flip, 6),
            "stale_old_rate": round(stale_old, 6),
            "prediction_change_rate": round(change_rate, 6),
            "kl_shift_mean": round(sum(cf_kls) / len(cf_kls), 6) if cf_kls else None,
            "stale_cache_count": len(stale_events),
            "stale_cache_events": tuple(stale_events),
        },
        "support_disjoint_invariance": {
            "passed": (
                dis_flip <= cfg["max_disjoint_flip_rate"]
                and abs(dis_delta) <= cfg["max_disjoint_abs_acc_delta"]
                and dis_kl_mean <= cfg["max_disjoint_kl_mean"]
                and dis_kl_max <= cfg["max_disjoint_kl_max"]
                and len(stale_events) <= cfg["max_stale_cache_count"]
            ),
            "probes": n_dis,
            "prediction_flip_rate": round(dis_flip, 6),
            "accuracy_before": round(dis_pre_acc, 6),
            "accuracy_after": round(dis_post_acc, 6),
            "accuracy_delta": round(dis_delta, 6),
            "kl_divergence_mean": round(dis_kl_mean, 8),
            "kl_divergence_max": round(dis_kl_max, 8),
        },
        "worst_tail_gate": {
            "passed": (
                _floor_ok(by_rule["worst_accuracy"], cfg["min_worst_rule_acc"])
                and _floor_ok(by_hop["worst_accuracy"], cfg["min_worst_hop_acc"])
                and _floor_ok(by_rel["worst_accuracy"], cfg["min_worst_relation_acc"])
                and _floor_ok(by_arch["worst_accuracy"], cfg["min_worst_archetype_acc"])
            ),
            "overall_accuracy": round(overall_acc, 6),
            "total_queries": len(tail_rows),
            "by_rule_group": by_rule,
            "by_hop_count": by_hop,
            "by_relation_group": by_rel,
            "by_archetype": by_arch,
        },
        "engineering_profile": {
            "passed": (
                (cfg["max_inference_p99_ms"] is None or lat_summary["inference_ms"]["p99_ms"] <= cfg["max_inference_p99_ms"])
                and (cfg["max_patch_recompile_p95_ms"] is None or lat_summary["patch_recompile_ms"]["p95_ms"] <= cfg["max_patch_recompile_p95_ms"])
            ),
            "latencies": lat_summary,
            "core_footprint": core_fp,
            "dynamic_weight_footprint": dyn_fp,
        },
    }
    failed_gates = tuple(name for name, g in gates.items() if not g["passed"])
    report = {
        "schema": "kb-eval-harness-v1",
        "label": label,
        "accepted": len(failed_gates) == 0,
        "failed_gates": failed_gates,
        "source_tree_sha256": source_tree_sha256(),
        "base_kb_records_hash": base_kb["records_hash"],
        "base_kb_state_hash": base_kb["state_hash"],
        "hardware": hardware_environment(),
        "thresholds": cfg,
        "trial_summaries": tuple(trial_summaries),
        "gates": gates,
    }
    if raise_on_failure and not report["accepted"]:
        raise RuntimeError("KB-Eval Harness rejected run; failed_gates=%s" % (failed_gates,))
    return report
