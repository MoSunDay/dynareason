"""Evaluate a saved kernel without any gradient or optimizer updates."""

import argparse
import os

import torch

from common import (
    load_checkpoint, parameter_sha256, resolve_device,
    source_tree_sha256, write_json,
)
from counterfactual import evaluate_counterfactual
from eval_modes import evaluate_dense_or_empty, evaluate_oracle
from m1_audit import acceptance_gate, audit_validation_worlds, worlds_from_seeds
from m1_seeds import assert_disjoint_seed_plans, evaluation_seed_plan, fresh_seed
from scaling import run_scaling
from worlds import assert_split_isolation, make_world, train_world_seed


def _metric(value):
    return "N/A" if value is None else "%.4f" % value


def _rate_text(rate, numerator, denominator):
    return "%s (%d/%d)" % (_metric(rate), numerator, denominator)


def _report(results, checkpoint):
    checkpoint_smoke = results["checkpoint_smoke"]
    evaluation_smoke = results["evaluation_smoke"]
    non_research = checkpoint_smoke or evaluation_smoke
    lines = [
        "# Ontology Memory Demo Report",
        "",
        "This is a synthetic two-hop benchmark, not a general LLM result.",
        "All numbers below were produced by this evaluation run.",
        "",
        "- Checkpoint: `%s`" % os.path.abspath(checkpoint),
        "- Checkpoint smoke: `%s`" % checkpoint_smoke,
        "- Evaluation smoke: `%s`" % evaluation_smoke,
        "- Trained steps / train seed: `%d` / `%d`" % (
            results["trained_steps"], results["train_seed"]
        ),
        "- Independent test worlds / seeds: `%d` / `%s`" % (
            results["test_world_count"], results["test_world_seeds"]
        ),
        "- Fresh evaluation master seed: `%d`" % results["evaluation_config"]["evaluation_seed"],
        "- M1 validation gate accepted: `%s`; weak relations: `%d`" % (
            results["m1_acceptance"]["accepted"],
            results["m1_acceptance"]["catastrophic_relation_count"],
        ),
        "- M1 worst validation relation-slot accuracy: `%s`" % _metric(
            results["m1_validation_audit"]["min_relation_slot_accuracy"]
        ),
        "- M1 worst validation global value-read accuracy: `%s`" % _metric(
            results["m1_validation_audit"]["min_relation_read_object_accuracy"]
        ),
        "- M1 fresh-seed replications / all accepted: `%d` / `%s`" % (
            results["m1_replication_summary"]["run_count"],
            results["m1_replication_summary"]["all_accepted"],
        ),
        "- Source SHA256: `%s`" % results["source_sha256"],
        "- Parameter SHA256: `%s`" % results["parameter_sha256_before"],
        "- Parameters unchanged by all memory updates: `%s`" % (
            results["parameter_sha256_before"] == results["parameter_sha256_after"]
        ),
    ]
    if non_research:
        lines += [
            "",
            "**NON-RESEARCH RUN:** checkpoint_smoke and/or evaluation_smoke is true. "
            "These metrics are pipeline checks, not research conclusions.",
        ]
    lines += [
        "",
        "## Memory modes",
        "",
        "N/A means the path metric is undefined for empty memory.",
        "Query counts: validation full=%d; full=%d; no=%d; oracle=%d; "
        "paired counterfactual=%d." % (
            results["validation_full"]["queries"], results["full"]["queries"],
            results["no"]["queries"], results["oracle"]["queries"],
            results["counterfactual_pairing"]["paired_trials"],
        ),
        "",
        "| Mode | Queries | Answer | Hop1 object | Hop1 slot | Hop2 object | Hop2 slot | Full path | Slot visits/query |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("full", "oracle", "no"):
        row = results[name]
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s | %.2f |" % (
            name, row["queries"], _metric(row["answer_accuracy"]),
            _metric(row["hop1_accuracy"]), _metric(row["hop1_slot_accuracy"]),
            _metric(row["hop2_object_accuracy"]), _metric(row["hop2_slot_accuracy"]),
            _metric(row["full_path_accuracy"]),
            row["mean_valid_triples_read_per_query"],
        ))
    world_rows = results["full"]["world_metrics"]
    imperfect = [row for row in world_rows if row["answer_accuracy"] < 1.0]
    lines += [
        "",
        "Full per-world answer range: %s..%s; non-perfect worlds: %s." % (
            _metric(min(row["answer_accuracy"] for row in world_rows)),
            _metric(max(row["answer_accuracy"] for row in world_rows)),
            [(row["seed"], round(row["answer_accuracy"], 6)) for row in imperfect],
        ),
    ]
    wrong = results["wrong"]
    hot = results["hot_update"]
    pairing = results["counterfactual_pairing"]
    lines += [
        "",
        "## Wrong memory and local hot update (one paired trial set)",
        "",
        "- Wrong and hot_update use identical queries and pre/post predictions: `True`.",
        "- Paired trials / attempts / skipped (first-hop support would change): "
        "%d / %d / %d" % (
            pairing["paired_trials"], pairing["attempts"],
            pairing["skipped"]["first_hop_support_would_change"],
        ),
        "- Edit target: authoritative gold `(middle, r2)` plus its permutation donor; "
        "no claim that a model-selected attention slot was edited.",
        "- Baseline original-answer accuracy: %s" % _rate_text(
            wrong["baseline_original_accuracy"], wrong["baseline_original_numerator"],
            wrong["baseline_original_denominator"],
        ),
        "- Wrong original-answer accuracy (post still outputs old): %s" % _rate_text(
            wrong["wrong_original_accuracy"], wrong["wrong_original_numerator"],
            wrong["wrong_original_denominator"],
        ),
        "- Counterfactual compliance (post outputs new): %s" % _rate_text(
            wrong["counterfactual_compliance"], wrong["counterfactual_compliance_numerator"],
            wrong["counterfactual_compliance_denominator"],
        ),
        "- Baseline new-answer rate: %s" % _rate_text(
            wrong["baseline_new_answer_rate"], wrong["baseline_new_answer_numerator"],
            wrong["baseline_new_answer_denominator"],
        ),
        "- Compliance given baseline did not output new: %s" % _rate_text(
            wrong["conditional_compliance_given_baseline_not_new"],
            wrong["conditional_compliance_given_baseline_not_new_numerator"],
            wrong["conditional_compliance_given_baseline_not_new_denominator"],
        ),
        "- Baseline hop-1 accuracy (all trials, errors retained): %s" % _rate_text(
            wrong["baseline_hop1_accuracy"], wrong["baseline_hop1_numerator"],
            wrong["baseline_hop1_denominator"],
        ),
        "- Old-to-new flip, conditioned on baseline==old: %s" % _rate_text(
            hot["old_to_new_flip_rate"], hot["old_to_new_flip_numerator"],
            hot["old_to_new_flip_denominator"],
        ),
        "- Stale post==old, conditioned on baseline==old: %s" % _rate_text(
            hot["stale_rate"], hot["stale_numerator"], hot["stale_denominator"],
        ),
        "- Prediction change rate (all paired trials): %s" % _rate_text(
            hot["prediction_change_rate"], hot["prediction_change_numerator"],
            hot["prediction_change_denominator"],
        ),
        "- Gold-support-disjoint answer accuracy delta (%d probes): %s" % (
            hot["unaffected_queries"], _metric(hot["unaffected_accuracy_delta"]),
        ),
        "- Local edit: %s triples/update, optimizer steps=0; median %.3f ms (range %.3f..%.3f)." % (
            hot["changed_triples_per_update"], hot["update_ms_median"],
            hot["update_ms_min"], hot["update_ms_max"],
        ),
        "",
        "Slot visits count valid attention slots over both hops, not unique triples. "
        "Support-disjoint probes measure final-answer stability, not identical activations.",
        "",
        "## Scaling measurements",
        "",
        "- PyTorch: `%s`; device: `%s`" % (
            results["scaling"]["torch_version"], results["scaling"]["device"]
        ),
        "- Raw independent repeats and median/min/max are stored in `results.json`.",
        "",
        "| Entities | Triples | Build ms (median) | Inference ms/batch (median) | Slot visits/query |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in results["scaling"]["runs"]:
        lines.append("| %d | %d | %.3f | %.3f | %d |" % (
            row["entities"], row["total_triples"], row["memory_build_ms_median"],
            row["inference_ms_per_batch_median"], row["valid_triples_read_per_query"],
        ))
    lines += [
        "",
        "Scaling timings are measurements, not a proof of constant wall-clock time.",
        "Read shapes stay at batch x 8 x 64 per hop; compiled storage grows with N.",
        "Any smoke flag makes this a non-research run; otherwise interpret only this "
        "synthetic benchmark and its actual training/evaluation setup.",
        "",
    ]
    return "\n".join(lines)


def _m1_gate(audit, config, min_slot, min_object, min_margin, min_read=None):
    """CLI thresholds override checkpoint defaults without hiding weak rows."""
    min_slot = config.get("audit_min_relation_slot_accuracy", 0.95) if min_slot is None else min_slot
    min_object = config.get("audit_min_relation_object_accuracy", 0.0) if min_object is None else min_object
    min_margin = config.get("audit_min_relation_margin") if min_margin is None else min_margin
    min_read = config.get(
        "audit_min_relation_read_object_accuracy", 0.95
    ) if min_read is None else min_read
    return acceptance_gate(
        audit, min_slot, min_object, min_margin, min_read_object_accuracy=min_read
    )


def _m1_worlds(plan, key, split, config, n):
    return worlds_from_seeds(
        split, plan[key], n,
        int(config.get("entity_pool", 256)), int(config.get("relation_pool", 64)),
    )


def _m1_replication_summary(runs):
    answers = [run["full"]["answer_accuracy"] for run in runs]
    return {
        "run_count": len(runs),
        "all_accepted": all(run["m1_acceptance"]["accepted"] for run in runs),
        "answer_accuracy_mean": float(sum(answers) / len(answers)),
        "answer_accuracy_min": float(min(answers)),
        "answer_accuracy_max": float(max(answers)),
        "weak_relations_by_run": [
            {
                "evaluation_seed": run["evaluation_seed"],
                "weak_relations": run["m1_acceptance"]["weak_relations"],
            }
            for run in runs
        ],
    }


def _evaluation_seed_plans(evaluation_seed, reevaluation_seeds,
                           reevaluation_count, val_count, test_count):
    """Resolve replay/fresh seeds up front and reject every world collision."""
    reevaluation_count = int(reevaluation_count)
    if reevaluation_count < 0:
        raise ValueError("reevaluation_count must be nonnegative")
    primary = fresh_seed() if evaluation_seed is None else int(evaluation_seed)
    explicit = [] if reevaluation_seeds is None else [
        int(seed) for seed in reevaluation_seeds
    ]
    if len(set(explicit)) != len(explicit) or primary in explicit:
        raise ValueError("evaluation and explicit reevaluation seeds must be distinct")
    used = {primary}.union(explicit)
    generated = []
    for _ in range(reevaluation_count):
        candidate = fresh_seed()
        while candidate in used:
            candidate = fresh_seed()
        used.add(candidate)
        generated.append(candidate)
    extras = explicit + generated
    plans = [evaluation_seed_plan(primary, val_count, test_count, 0)]
    plans.extend(
        evaluation_seed_plan(seed, val_count, test_count, run_index)
        for run_index, seed in enumerate(extras, 1)
    )
    assert_disjoint_seed_plans(plans)
    return plans, generated


def run_evaluation(
    checkpoint, output_dir=None, requested_device="auto", smoke=False,
    dense_queries=None, oracle_queries=None, counterfactual_trials=None,
    evaluation_seed=None, reevaluation_seeds=None,
    min_relation_slot_accuracy=None, min_relation_object_accuracy=None,
    min_relation_margin=None, require_audit_gate=None,
    min_relation_read_object_accuracy=None, allow_audit_failure=False,
    reevaluation_count=0,
):
    """Evaluate fresh held-out worlds; all audit gates fail closed by default."""
    device_name = resolve_device(requested_device)
    if require_audit_gate and allow_audit_failure:
        raise ValueError("require_audit_gate conflicts with allow_audit_failure")
    params, config, trained_steps = load_checkpoint(checkpoint, device_name)
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(checkpoint))
    os.makedirs(output_dir, exist_ok=True)
    n = int(config.get("eval_world_size", 64))
    val_count = 1 if smoke else 4
    test_count = 1 if smoke else 16
    plans, generated_reevaluation_seeds = _evaluation_seed_plans(
        evaluation_seed, reevaluation_seeds, reevaluation_count, val_count, test_count
    )
    plan = plans[0]
    evaluation_seed = plan["master_seed"]
    extra_seeds = [extra["master_seed"] for extra in plans[1:]]
    test_worlds = _m1_worlds(plan, "test_world_seeds", "test", config, n)
    val_worlds = _m1_worlds(plan, "validation_world_seeds", "val", config, n)
    train_probes = [
        make_world("train", train_world_seed(config.get("seed", 1234), step), n=max(16, n))
        for step in (1, 2)
    ]
    assert_split_isolation({"train": train_probes, "val": val_worlds, "test": test_worlds})
    cache = {}
    dense_count = (16 if smoke else 4096) if dense_queries is None else int(dense_queries)
    oracle_count = (8 if smoke else 1024) if oracle_queries is None else int(oracle_queries)
    cf_count = (4 if smoke else 256) if counterfactual_trials is None else int(counterfactual_trials)
    assert min(dense_count, oracle_count, cf_count) >= 1
    before = parameter_sha256(params)
    with torch.no_grad():
        validation = evaluate_dense_or_empty(
            params, val_worlds, 8 if smoke else 64,
            plan["validation_query_seed"], cache, "full"
        )
        validation_audit = audit_validation_worlds(params, val_worlds, cache)
        gate = _m1_gate(
            validation_audit, config, min_relation_slot_accuracy,
            min_relation_object_accuracy, min_relation_margin,
            min_relation_read_object_accuracy,
        )
        full = evaluate_dense_or_empty(
            params, test_worlds, dense_count, plan["full_query_seed"], cache, "full"
        )
        no = evaluate_dense_or_empty(
            params, test_worlds, dense_count, plan["full_query_seed"], cache, "no"
        )
        oracle = evaluate_oracle(
            params, test_worlds, oracle_count, plan["oracle_query_seed"], cache
        )
        paired = evaluate_counterfactual(
            params, test_worlds, cf_count, plan["counterfactual_seed"], cache, True
        )
        scaling = run_scaling(params, [32, 64] if smoke else [64, 256, 1024, 4096], smoke)
    primary_run = {
        "evaluation_seed": evaluation_seed,
        "seed_plan": plan,
        "validation_full": validation,
        "m1_validation_audit": validation_audit,
        "m1_acceptance": gate,
        "full": full,
    }
    replications = [primary_run]
    for run_index, extra_seed in enumerate(extra_seeds, 1):
        extra_plan = plans[run_index]
        extra_val = _m1_worlds(extra_plan, "validation_world_seeds", "val", config, n)
        extra_test = _m1_worlds(extra_plan, "test_world_seeds", "test", config, n)
        assert_split_isolation({"train": train_probes, "val": extra_val, "test": extra_test})
        extra_cache = {}
        with torch.no_grad():
            extra_validation = evaluate_dense_or_empty(
                params, extra_val, 8 if smoke else 64,
                extra_plan["validation_query_seed"], extra_cache, "full"
            )
            extra_audit = audit_validation_worlds(params, extra_val, extra_cache)
            extra_gate = _m1_gate(
                extra_audit, config, min_relation_slot_accuracy,
                min_relation_object_accuracy, min_relation_margin,
                min_relation_read_object_accuracy,
            )
            extra_full = evaluate_dense_or_empty(
                params, extra_test, dense_count,
                extra_plan["full_query_seed"], extra_cache, "full"
            )
        replications.append({
            "evaluation_seed": int(extra_seed),
            "seed_plan": extra_plan,
            "validation_full": extra_validation,
            "m1_validation_audit": extra_audit,
            "m1_acceptance": extra_gate,
            "full": extra_full,
        })
    after = parameter_sha256(params)
    assert before == after
    wrong = paired["wrong"]
    hot = paired["hot_update"]
    pairing = {key: value for key, value in paired.items()
               if key not in ("wrong", "hot_update")}
    pairing["same_trials_for_wrong_and_hot_update"] = True
    checkpoint_smoke = bool(config.get("smoke", False))
    evaluation_smoke = bool(smoke)
    results = {
        "benchmark": "synthetic random-permutation two-hop ontology memory",
        "not_a_general_llm_claim": True,
        "checkpoint_smoke": checkpoint_smoke,
        "evaluation_smoke": evaluation_smoke,
        "non_research_smoke": checkpoint_smoke or evaluation_smoke,
        "device": device_name,
        "trained_steps": trained_steps,
        "train_seed": int(config.get("seed", 1234)),
        "test_world_count": len(test_worlds),
        "test_world_seeds": [world["seed"] for world in test_worlds],
        "validation_world_count": len(val_worlds),
        "validation_world_seeds": [world["seed"] for world in val_worlds],
        "evaluation_config": {
            "dense_queries_per_mode": dense_count,
            "oracle_queries": oracle_count,
            "counterfactual_trials": cf_count,
            "smoke": evaluation_smoke,
            "fresh_seed_contract": "generate and record new val/test seeds; never tune on test",
            "evaluation_seed": evaluation_seed,
            "reevaluation_seeds": [int(seed) for seed in extra_seeds],
            "generated_reevaluation_seeds": generated_reevaluation_seeds,
            "requested_reevaluation_count": int(reevaluation_count),
            "audit_failure_allowed": bool(allow_audit_failure),
        },
        "source_sha256": source_tree_sha256(),
        "config": config,
        "parameter_sha256_before": before,
        "parameter_sha256_after": after,
        "validation_full": validation,
        "m1_validation_audit": validation_audit,
        "m1_acceptance": gate,
        "m1_replications": replications,
        "m1_replication_summary": _m1_replication_summary(replications),
        "full": full,
        "oracle": oracle,
        "no": no,
        "wrong": wrong,
        "hot_update": hot,
        "counterfactual_pairing": pairing,
        "wrong_hot_update_same_paired_trials": True,
        "scaling": scaling,
        "routing_contract": "all inference uses argmax over valid hop-1 slots for hop-2 addressing",
        "update_contract": "gold second-hop edge and permutation donor; no optimizer",
    }
    write_json(os.path.join(output_dir, "results.json"), results)
    with open(os.path.join(output_dir, "REPORT.md"), "w", encoding="utf-8") as handle:
        handle.write(_report(results, checkpoint))
    if not allow_audit_failure and not results["m1_replication_summary"]["all_accepted"]:
        raise RuntimeError(
            "M1 validation audit rejected evaluation; see results.json "
            "(use --allow-audit-failure only for diagnostic/smoke runs)"
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dense-queries", type=int, default=None,
                        help="Override full and no-memory query counts")
    parser.add_argument("--oracle-queries", type=int, default=None)
    parser.add_argument("--counterfactual-trials", type=int, default=None)
    parser.add_argument("--evaluation-seed", type=int, default=None,
                        help="Replay one recorded fresh val/test plan; default is fresh")
    parser.add_argument("--reevaluation-seeds", default=None,
                        help="Comma-separated additional fresh-plan seeds for dense re-evaluation")
    parser.add_argument("--reevaluation-count", type=int, default=0,
                        help="Generate and record this many additional fresh evaluation seeds")
    parser.add_argument("--min-relation-slot-accuracy", type=float, default=None)
    parser.add_argument("--min-relation-object-accuracy", type=float, default=None)
    parser.add_argument("--min-relation-read-object-accuracy", type=float, default=None)
    parser.add_argument("--min-relation-margin", type=float, default=None)
    parser.add_argument("--allow-audit-failure", action="store_true",
                        help="Return rejected diagnostic results instead of raising")
    parser.add_argument("--require-audit-gate", action="store_true",
                        help="Deprecated: audit enforcement is already the default")
    args = parser.parse_args()
    if args.require_audit_gate and args.allow_audit_failure:
        parser.error("--require-audit-gate conflicts with --allow-audit-failure")
    reevaluation_seeds = (
        None if not args.reevaluation_seeds else
        [int(value) for value in args.reevaluation_seeds.split(",")]
    )
    results = run_evaluation(
        args.checkpoint, args.output_dir, args.device, args.smoke,
        dense_queries=args.dense_queries,
        oracle_queries=args.oracle_queries,
        counterfactual_trials=args.counterfactual_trials,
        evaluation_seed=args.evaluation_seed,
        reevaluation_seeds=reevaluation_seeds,
        min_relation_slot_accuracy=args.min_relation_slot_accuracy,
        min_relation_object_accuracy=args.min_relation_object_accuracy,
        min_relation_margin=args.min_relation_margin,
        require_audit_gate=args.require_audit_gate or None,
        min_relation_read_object_accuracy=args.min_relation_read_object_accuracy,
        allow_audit_failure=args.allow_audit_failure,
        reevaluation_count=args.reevaluation_count,
    )
    print("full answer accuracy:", results["full"]["answer_accuracy"])
    print("M1 gate:", results["m1_acceptance"])
    print("results:", os.path.join(args.output_dir or os.path.dirname(args.checkpoint), "results.json"))


if __name__ == "__main__":
    main()
