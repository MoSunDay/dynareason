"""Dependency-light unit/smoke tests; run with python tests.py."""

import random

import torch

from common import parameter_sha256, source_tree_sha256
from counterfactual import (
    evaluate_counterfactual,
    gold_edit_edges,
    prediction_record,
    run_paired_trial,
    summarize_predictions,
)
from eval_modes import _record, evaluate_dense_or_empty
from memory import compile_world, hot_set_edge
from model import init_params, reader_query
from reader import activation_shapes, forward_batch, query_tensors
from scaling import run_scaling
from symbols import hash_vector
from worlds import (
    R,
    assert_split_isolation,
    fixed_worlds,
    make_counterfactual_query,
    make_queries,
    make_query,
    make_scaling_world,
    make_world,
    train_world_seed,
)


def test_source_hash_is_stable():
    first = source_tree_sha256()
    assert len(first) == 64
    assert first == source_tree_sha256()


def test_symbol_determinism():
    left = hash_vector("entity_test_abc", 64)
    right = hash_vector("entity_test_abc", 64)
    other = hash_vector("entity_test_abd", 64)
    assert torch.equal(left, right)
    assert not torch.equal(left, other)
    assert torch.allclose(left.norm(), torch.tensor(1.0))


def test_split_isolation():
    train = [
        make_world("train", train_world_seed(1234, step), n=24)
        for step in (1, 2, 3)
    ]
    val = fixed_worlds("val", 2, seed=8000, n=24)
    test = fixed_worlds("test", 2, seed=9000, n=24)
    assert assert_split_isolation({"train": train, "val": val, "test": test})
    for world in train + val + test:
        marker = "_w%d_" % world["seed"]
        assert all(marker in name for name in world["entities"] + world["relations"])
    for kind in ("entities", "relations"):
        assert set(train[0][kind]).isdisjoint(train[1][kind])
        assert set(train[0][kind]).isdisjoint(val[0][kind])
        assert set(train[0][kind]).isdisjoint(test[0][kind])
    collision = dict(train[0])
    collision["seed"] = train[1]["seed"]
    try:
        assert_split_isolation({"train": [train[0], collision]})
    except AssertionError:
        pass
    else:
        raise AssertionError("same-split namespace collision was not rejected")


def test_namespace_does_not_change_graph_rng():
    train = make_world("train", 77, n=24)
    val = make_world("val", 77, n=24)
    assert train["triples"] == val["triples"]
    assert set(train["entities"]).isdisjoint(val["entities"])
    assert set(train["relations"]).isdisjoint(val["relations"])
    assert torch.equal(
        hash_vector(train["entities"][0], 64),
        hash_vector(make_world("train", 77, n=24)["entities"][0], 64),
    )


def test_candidates_and_raw_facts():
    world = make_world("test", 22, n=24)
    rng = random.Random(4)
    for _ in range(40):
        query = make_query(world, rng)
        assert len(query["candidates"]) == 16
        assert len(set(query["candidates"])) == 16
        assert query["candidates"].count(query["answer"]) == 1
        assert query["candidates"][query["correct_slot"]] == query["answer"]
        assert query["answer"] == world["objects"][query["support"][1]]
    assert len(world["triples"]) == len(world["entities"]) * R
    assert len(world["relations"]) == R
    # No composite relation or materialized transitive-closure rows exist.
    assert all(isinstance(r, int) and 0 <= r < R for _, r, _ in world["triples"])


def test_second_hop_uses_prediction_not_gold():
    device = "cpu"
    params = init_params(device=device)
    world = make_world("test", 33, n=24)
    query = make_query(world, random.Random(5))
    memory = compile_world(world, params, {})
    batch = query_tensors([query], device)
    current = batch["start"]
    relation = batch["r1"]
    current_vector = memory["entity_vectors"][current]
    relation_vector = memory["relation_vectors"][relation]
    query_vector = reader_query(current_vector, relation_vector, params)
    alternatives = [
        slot for slot in range(R)
        if slot != query["r1"] and int(memory["object_ids"][query["start"], slot]) != query["middle"]
    ]
    assert alternatives
    wrong_slot = alternatives[0]
    with torch.no_grad():
        memory["keys"][query["start"]] = 0
        memory["keys"][query["start"], wrong_slot] = query_vector[0] * 100
    inferred = forward_batch(memory, params, batch, teacher_forcing=False)
    forced = forward_batch(memory, params, batch, teacher_forcing=True)
    assert int(inferred["hop1"]["slot"][0]) == wrong_slot
    assert int(inferred["hop2"]["current"][0]) != query["middle"]
    assert int(inferred["hop2"]["current"][0]) == int(inferred["hop1"]["object"][0])
    assert int(forced["hop2"]["current"][0]) == query["middle"]


def test_local_update_and_weight_hash():
    params = init_params(device="cpu")
    world = make_world("test", 44, n=24)
    memory = compile_world(world, params, {})
    before_keys = memory["keys"].clone()
    before_values = memory["values"].clone()
    before_triples = list(world["triples"])
    before_hash = parameter_sha256(params)
    subject, relation = 3, 2
    old = world["objects"][(subject, relation)]
    new = (old + 5) % len(world["entities"])
    result = hot_set_edge(world, memory, params, subject, relation, new)
    assert len(result["changed_edges"]) == 2
    assert len(result["changed_rows"]) == 2
    assert world["objects"][(subject, relation)] == new
    assert parameter_sha256(params) == before_hash
    unchanged = torch.ones((len(world["entities"]), R), dtype=torch.bool)
    for edge in result["changed_edges"]:
        unchanged[edge] = False
    assert torch.equal(before_keys[unchanged], memory["keys"][unchanged])
    assert torch.equal(before_values[unchanged], memory["values"][unchanged])
    changed_rows = set(result["changed_rows"])
    for row, (old_triple, new_triple) in enumerate(zip(before_triples, world["triples"])):
        assert (old_triple != new_triple) == (row in changed_rows)
    relation_objects = [world["objects"][(s, relation)] for s in range(len(world["entities"]))]
    assert len(set(relation_objects)) == len(relation_objects)


def test_fixed_reads_and_activation_shapes():
    params = init_params(device="cpu")
    base = make_world("scale", 55, n=16)
    queries = make_queries(base, 4, 56)
    batch = query_tensors(queries, "cpu")
    shapes = []
    scaled = []
    for n in (32, 96):
        world = make_scaling_world(base, n)
        scaled.append(world)
        assert world["entities"][:16] == base["entities"]
        assert world["relations"] == base["relations"]
        for query in queries:
            for edge in query["support"]:
                assert world["objects"][edge] == base["objects"][edge]
        memory = compile_world(world, params, {})
        output = forward_batch(memory, params, batch, False)
        assert torch.all(output["reads"] == 16)
        assert memory["stored_triples"] == n * R
        shapes.append(activation_shapes(output, batch["candidates"]))
    assert shapes[0] == shapes[1]
    assert scaled[0]["entities"][16:] == scaled[1]["entities"][16:32]
    other = make_scaling_world(make_world("scale", 56, n=16), 32)
    assert set(scaled[0]["entities"][16:]).isdisjoint(other["entities"])


def test_oracle_and_no_memory_capacity():
    params = init_params(device="cpu")
    world = make_world("test", 66, n=24)
    rng = random.Random(7)
    query = make_query(world, rng)
    while len(set(query["support"])) != 2:
        query = make_query(world, rng)
    support = [world["triples"][world["edge_rows"][edge]] for edge in query["support"]]
    oracle = compile_world(world, params, {}, triples=support)
    empty = compile_world(world, params, {}, triples=[])
    assert oracle["stored_triples"] == 2
    assert int(oracle["mask"].sum()) == 2
    assert empty["stored_triples"] == 0
    output = forward_batch(empty, params, query_tensors([query], "cpu"), False)
    assert int(output["reads"][0]) == 0


def _counterfactual_query(world, seed=314):
    rng = random.Random(seed)
    for base in make_queries(world, 64, seed + 1):
        new_answer = (base["answer"] + 1) % len(world["entities"])
        query = make_counterfactual_query(world, base, base["answer"], new_answer, rng)
        if base["support"][0] not in gold_edit_edges(world, query):
            return query
    raise AssertionError("No editable counterfactual query found")


def test_wrong_hop1_still_updates_gold_second_hop():
    params = init_params(device="cpu")
    world = make_world("test", 77, n=24)
    query = _counterfactual_query(world)
    expected_changed = gold_edit_edges(world, query)
    gold_edge = (query["middle"], query["r2"])
    batch = query_tensors([query], "cpu")
    current = batch["start"]
    relation = batch["r1"]
    current_vector = None
    query_vector = None
    alternatives = []
    # Find a deterministic forced hop-1 error whose baseline answer is also wrong.
    for wrong_slot in range(R):
        if wrong_slot == query["r1"]:
            continue
        memory = compile_world(world, params, {})
        if int(memory["object_ids"][query["start"], wrong_slot]) == query["middle"]:
            continue
        if current_vector is None:
            current_vector = memory["entity_vectors"][current]
            relation_vector = memory["relation_vectors"][relation]
            query_vector = reader_query(current_vector, relation_vector, params)
        with torch.no_grad():
            memory["keys"][query["start"]] = 0
            memory["keys"][query["start"], wrong_slot] = query_vector[0] * 100
        baseline = forward_batch(memory, params, batch, False)
        assert int(baseline["hop1"]["slot"][0]) == wrong_slot
        if int(baseline["prediction"][0]) == query["answer"]:
            continue
        record = run_paired_trial(params, world, memory, query)
        alternatives.append(record)
        break
    assert alternatives
    record = alternatives[0]
    assert not record["hop1_correct"]
    assert not record["baseline_original_correct"]
    assert gold_edge in set(record["changed_edges"])
    assert set(record["changed_edges"]) == expected_changed
    assert world["objects"][gold_edge] == query["cf_answer"]
    assert record["post_query"]["answer"] == query["cf_answer"]
    # The baseline-error trial remains in the paired denominator.
    summary = summarize_predictions([record])
    assert summary["wrong"]["trials"] == 1
    assert summary["wrong"]["baseline_original_denominator"] == 1
    assert summary["wrong"]["baseline_original_accuracy"] == 0.0


def test_paired_evaluator_retains_baseline_errors():
    params = init_params(device="cpu")
    world = make_world("test", 78, n=24)
    paired = evaluate_counterfactual(params, [world], 4, 12000, {}, False)
    wrong = paired["wrong"]
    hot = paired["hot_update"]
    assert wrong["trials"] == wrong["baseline_original_denominator"] == 4
    assert wrong["baseline_original_accuracy"] < 1.0
    assert wrong["paired_trials"] == hot["paired_trials"] == paired["paired_trials"]
    assert paired["attempts"] == 4 + paired["skipped"]["total"]
    assert hot["changed_triples_per_update"] == [2]
    assert hot["optimizer_steps"] == 0
    assert hot["update_ms_min"] <= hot["update_ms_median"] <= hot["update_ms_max"]
    assert paired["skipped"]["total"] == paired["skipped"][
        "first_hop_support_would_change"
    ]


def test_wrong_original_is_post_update_prediction():
    records = [
        prediction_record(3, 4, 3, 4, True),
        prediction_record(7, 8, 7, 7, False),
    ]
    summary = summarize_predictions(records)
    wrong = summary["wrong"]
    hot = summary["hot_update"]
    assert wrong["baseline_original_accuracy"] == 1.0
    assert wrong["wrong_original_accuracy"] == 0.5
    assert wrong["counterfactual_compliance"] == 0.5
    assert hot["old_to_new_flip_rate"] == 0.5
    assert hot["stale_rate"] == 0.5
    assert hot["old_to_new_flip_denominator"] == hot["stale_denominator"] == 2


def test_no_memory_path_metrics_are_none():
    params = init_params(device="cpu")
    world = make_world("test", 79, n=24)
    result = evaluate_dense_or_empty(params, [world], 4, 8000, {}, "no")
    for key in (
        "full_path_accuracy", "hop1_accuracy", "hop1_slot_accuracy",
        "hop2_slot_accuracy", "hop2_object_accuracy",
    ):
        assert result[key] is None
    assert result["answer_accuracy"] is not None
    assert result["world_metrics"][0]["queries"] == 4
    assert result["world_metrics"][0]["seed"] == world["seed"]
    memory = compile_world(world, params, {}, triples=[])
    query = make_query(world, random.Random(80))
    output = forward_batch(memory, params, query_tensors([query], "cpu"), False)
    for hop in (output["hop1"], output["hop2"]):
        assert not bool(hop["valid"][0])
        assert int(hop["slot"][0]) == -1
        assert int(hop["object"][0]) == -1
    assert int(output["reads"][0]) == 0


def test_full_path_requires_valid_slots_and_gold_objects():
    world = make_world("test", 81, n=24)
    query = make_query(world, random.Random(82))
    output = {
        "prediction": torch.tensor([query["answer"]]),
        "reads": torch.tensor([16]),
        "hop1": {
            "object": torch.tensor([query["middle"]]),
            "slot": torch.tensor([query["r1"]]),
            "valid": torch.tensor([True]),
        },
        "hop2": {
            "object": torch.tensor([query["answer"]]),
            "slot": torch.tensor([query["r2"]]),
            "valid": torch.tensor([True]),
        },
    }
    assert _record(output, query)["path"] == 1.0
    wrong_object = dict(output)
    wrong_object["hop1"] = dict(output["hop1"])
    wrong_object["hop1"]["object"] = torch.tensor([(query["middle"] + 1) % 24])
    assert _record(wrong_object, query)["path"] == 0.0
    invalid = dict(output)
    invalid["hop2"] = dict(output["hop2"])
    invalid["hop2"]["valid"] = torch.tensor([False])
    assert _record(invalid, query)["path"] == 0.0


def test_scaling_raw_repeats_and_prediction_consistency():
    params = init_params(device="cpu")
    result = run_scaling(params, [16, 32], smoke=True)
    assert result["device"] == "cpu"
    assert result["torch_version"] == str(torch.__version__)
    assert result["core_prediction_consistency_asserted"]
    for row in result["runs"]:
        assert len(row["inference_ms_per_batch_each"]) == 2
        assert row["inference_ms_per_batch_min"] <= row[
            "inference_ms_per_batch_median"
        ] <= row["inference_ms_per_batch_max"]
        assert row["core_predictions_match_reference"]


def main():
    tests = [
        test_source_hash_is_stable,
        test_symbol_determinism,
        test_split_isolation,
        test_namespace_does_not_change_graph_rng,
        test_candidates_and_raw_facts,
        test_second_hop_uses_prediction_not_gold,
        test_local_update_and_weight_hash,
        test_fixed_reads_and_activation_shapes,
        test_oracle_and_no_memory_capacity,
        test_wrong_hop1_still_updates_gold_second_hop,
        test_paired_evaluator_retains_baseline_errors,
        test_wrong_original_is_post_update_prediction,
        test_no_memory_path_metrics_are_none,
        test_full_path_requires_valid_slots_and_gold_objects,
        test_scaling_raw_repeats_and_prediction_consistency,
    ]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("All %d tests passed." % len(tests))


if __name__ == "__main__":
    main()
