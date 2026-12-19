"""Paired clean-baseline and world-level counterfactual evaluation."""

import random
import statistics
import time

import torch

from common import parameter_sha256
from memory import compile_world, hot_set_edge
from reader import forward_batch, query_tensors
from worlds import clone_world, make_counterfactual_query, make_query, make_queries


def _mean(values):
    return float(sum(values) / len(values)) if values else 0.0


def _predict(memory, params, query):
    device = params["writer_key.w1"].device
    return forward_batch(memory, params, query_tensors([query], device), False)


def _sync(params):
    device = params["writer_key.w1"].device
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def prediction_record(old_answer, new_answer, baseline_prediction, post_prediction,
                      hop1_correct):
    """Build all paired metrics from the same pre/post predictions."""
    old_answer, new_answer = int(old_answer), int(new_answer)
    baseline_prediction, post_prediction = int(baseline_prediction), int(post_prediction)
    return {
        "baseline_prediction": baseline_prediction,
        "post_prediction": post_prediction,
        "baseline_original_correct": baseline_prediction == old_answer,
        "wrong_original_correct": post_prediction == old_answer,
        "compliance": post_prediction == new_answer,
        "baseline_new": baseline_prediction == new_answer,
        "changed_prediction": baseline_prediction != post_prediction,
        "hop1_correct": bool(hop1_correct),
    }


def semantic_query(world, query):
    """Recompute path supervision from authoritative objects after an edit."""
    result = dict(query)
    middle = world["objects"][(query["start"], query["r1"])]
    answer = world["objects"][(middle, query["r2"])]
    assert answer in result["candidates"]
    result["middle"] = middle
    result["answer"] = answer
    result["correct_slot"] = result["candidates"].index(answer)
    result["support"] = ((query["start"], query["r1"]), (middle, query["r2"]))
    return result


def gold_edit_edges(world, query):
    """Return the gold second-hop edge and its permutation donor edge."""
    relation = query["r2"]
    donor = world["inverse"][(relation, query["cf_answer"])]
    return {(query["middle"], relation), (donor, relation)}


@torch.no_grad()
def run_paired_trial(params, world, memory, query):
    """Run clean baseline, edit gold support, then run the semantic post query."""
    old_answer = query["old_answer"]
    new_answer = query["cf_answer"]
    gold_edge = (query["middle"], query["r2"])
    assert query["answer"] == old_answer
    assert world["objects"][gold_edge] == old_answer
    changed = gold_edit_edges(world, query)
    # The caller must skip this case: otherwise the edit changes hop-1 semantics too.
    assert query["support"][0] not in changed

    baseline = _predict(memory, params, query)
    old_prediction = int(baseline["prediction"][0])
    hop1_correct = int(baseline["hop1"]["object"][0]) == query["middle"]
    _sync(params)
    started = time.perf_counter()
    update = hot_set_edge(
        world, memory, params, query["middle"], query["r2"], new_answer
    )
    _sync(params)
    update_ms = (time.perf_counter() - started) * 1000.0
    assert set(update["changed_edges"]) == changed
    assert gold_edge in set(update["changed_edges"])
    assert world["objects"][gold_edge] == new_answer
    assert int(memory["object_ids"][gold_edge]) == new_answer

    post_query = semantic_query(world, query)
    assert post_query["answer"] == new_answer
    assert post_query["correct_slot"] == query["cf_slot"]
    updated = _predict(memory, params, post_query)
    new_prediction = int(updated["prediction"][0])
    record = prediction_record(
        old_answer, new_answer, old_prediction, new_prediction, hop1_correct
    )
    record.update({
        "old_answer": old_answer,
        "new_answer": new_answer,
        "gold_edge": gold_edge,
        "changed_edges": update["changed_edges"],
        "changed_triples": len(update["changed_edges"]),
        "update_ms": update_ms,
        "gold_edge_modified": True,
        "post_query": post_query,
    })
    return record


def summarize_predictions(records):
    """Aggregate paired records without filtering baseline errors."""
    assert records
    trials = len(records)
    baseline_old = [r for r in records if r["baseline_original_correct"]]
    baseline_not_new = [r for r in records if not r["baseline_new"]]
    conditional = _mean([r["compliance"] for r in baseline_not_new]) \
        if baseline_not_new else None
    flip_rate = _mean([r["compliance"] for r in baseline_old]) \
        if baseline_old else None
    stale_rate = _mean([r["wrong_original_correct"] for r in baseline_old]) \
        if baseline_old else None
    wrong = {
        "queries": trials,
        "trials": trials,
        "paired_trials": trials,
        "baseline_original_accuracy": _mean(
            [r["baseline_original_correct"] for r in records]
        ),
        "baseline_original_denominator": trials,
        "baseline_original_numerator": sum(
            r["baseline_original_correct"] for r in records
        ),
        "wrong_original_accuracy": _mean(
            [r["wrong_original_correct"] for r in records]
        ),
        "wrong_original_denominator": trials,
        "wrong_original_numerator": sum(r["wrong_original_correct"] for r in records),
        "counterfactual_compliance": _mean([r["compliance"] for r in records]),
        "counterfactual_compliance_denominator": trials,
        "counterfactual_compliance_numerator": sum(r["compliance"] for r in records),
        "baseline_new_answer_rate": _mean([r["baseline_new"] for r in records]),
        "baseline_new_answer_denominator": trials,
        "baseline_new_answer_numerator": sum(r["baseline_new"] for r in records),
        "conditional_compliance_given_baseline_not_new": conditional,
        "conditional_compliance_given_baseline_not_new_numerator": sum(
            r["compliance"] for r in baseline_not_new
        ),
        "conditional_compliance_given_baseline_not_new_denominator": len(
            baseline_not_new
        ),
        "baseline_hop1_accuracy": _mean([r["hop1_correct"] for r in records]),
        "baseline_hop1_denominator": trials,
        "baseline_hop1_numerator": sum(r["hop1_correct"] for r in records),
        "actual_gold_second_hop_edge_modified": True,
        "baseline_errors_included": True,
    }
    update_times = [r["update_ms"] for r in records if "update_ms" in r]
    changed_triples = sorted({r.get("changed_triples") for r in records
                              if "changed_triples" in r})
    hot = {
        "queries": trials,
        "trials": trials,
        "paired_trials": trials,
        "old_to_new_flip_rate": flip_rate,
        "old_to_new_flip_numerator": sum(r["compliance"] for r in baseline_old),
        "old_to_new_flip_denominator": len(baseline_old),
        "stale_rate": stale_rate,
        "stale_numerator": sum(r["wrong_original_correct"] for r in baseline_old),
        "stale_denominator": len(baseline_old),
        "prediction_change_rate": _mean([r["changed_prediction"] for r in records]),
        "prediction_change_denominator": trials,
        "prediction_change_numerator": sum(r["changed_prediction"] for r in records),
        "actual_gold_second_hop_edge_modified": True,
        "update_ms_each": update_times,
        "update_ms_median": statistics.median(update_times) if update_times else None,
        "update_ms_min": min(update_times) if update_times else None,
        "update_ms_max": max(update_times) if update_times else None,
        "changed_triples_per_update": changed_triples,
        "optimizer_steps": 0,
    }
    return {"wrong": wrong, "hot_update": hot}


def _find_probe(world, rng, changed):
    for _ in range(200):
        candidate = make_query(world, rng)
        if set(candidate["support"]).isdisjoint(changed):
            return candidate
    return None


@torch.no_grad()
def evaluate_counterfactual(params, prototypes, count, seed, cache, with_probes=False):
    """Evaluate wrong memory and hot update once on identical paired trials."""
    before_hash = parameter_sha256(params)
    records = []
    unaffected = []
    attempts = 0
    skipped_first_hop = 0
    while len(records) < count and attempts < count * 40 + 40:
        world = clone_world(prototypes[attempts % len(prototypes)])
        rng = random.Random(seed + attempts * 37)
        base = make_queries(world, 1, seed + attempts * 101)[0]
        choices = [i for i in range(len(world["entities"])) if i != base["answer"]]
        new_answer = rng.choice(choices)
        query = make_counterfactual_query(
            world, base, base["answer"], new_answer, rng
        )
        assert query["old_answer"] in query["candidates"]
        assert query["cf_answer"] in query["candidates"]
        changed = gold_edit_edges(world, query)
        attempts += 1
        if base["support"][0] in changed:
            skipped_first_hop += 1
            continue

        memory = compile_world(world, params, cache)
        probe = _find_probe(world, rng, changed) if with_probes else None
        baseline_probe = _predict(memory, params, probe) if probe is not None else None
        record = run_paired_trial(params, world, memory, query)
        records.append(record)
        if probe is not None:
            post_probe = semantic_query(world, probe)
            assert post_probe["answer"] == probe["answer"]
            new_probe = int(_predict(memory, params, post_probe)["prediction"][0])
            unaffected.append({
                "before": int(baseline_probe["prediction"][0]) == probe["answer"],
                "after": new_probe == probe["answer"],
            })
    if len(records) != count:
        raise RuntimeError("Could not construct enough counterfactual trials")

    result = summarize_predictions(records)
    if with_probes:
        before = _mean([r["before"] for r in unaffected]) if unaffected else None
        after = _mean([r["after"] for r in unaffected]) if unaffected else None
        result["hot_update"].update({
            "unaffected_queries": len(unaffected),
            "unaffected_accuracy_before": before,
            "unaffected_accuracy_after": after,
            "unaffected_accuracy_delta": after - before if unaffected else None,
        })
    result.update({
        "paired_trials": len(records),
        "attempts": attempts,
        "seed": int(seed),
        "skipped": {
            "total": skipped_first_hop,
            "first_hop_support_would_change": skipped_first_hop,
        },
        "edit_target": "authoritative gold support (middle, r2), never predicted hop1",
        "actual_gold_second_hop_edge_modified": True,
        "candidates_contain_old_and_new": True,
        "parameter_sha256_before": before_hash,
        "parameter_sha256_after": parameter_sha256(params),
    })
    assert result["parameter_sha256_before"] == result["parameter_sha256_after"]
    return result
