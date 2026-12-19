"""Tests for follow-up diagnostics, composition, and multi-seed aggregation."""

import torch

from composition import chain_forward, chain_tensors, evaluate_chains, make_chain_query
from diagnostics import failure_mode, rebuild_query, summarize
from memory import compile_world
from model import init_params
from multiseed import aggregate
from worlds import fixed_worlds, make_world


def _diagnostic_record(correct=True, hop1=True, hop2_slot=True, hop2_object=True):
    return {
        "world": 9000,
        "start": 0,
        "r1": 1,
        "r2": 2,
        "middle": 3,
        "answer": 4,
        "correct": correct,
        "hop1_correct": hop1,
        "hop1_slot": 1,
        "hop1_slot_correct": hop1,
        "hop2_slot": 2,
        "hop2_slot_correct": hop2_slot,
        "hop2_object_correct": hop2_object,
        "hop1_margin": 1.0,
        "hop2_margin": 1.0,
        "answer_margin": 1.0,
    }


def test_failure_stage_precedence():
    assert failure_mode(_diagnostic_record()) == "correct"
    assert failure_mode(_diagnostic_record(False, False, False, False)) == "hop1_object"
    assert failure_mode(_diagnostic_record(False, True, False, False)) == "hop2_slot"
    assert failure_mode(_diagnostic_record(False, True, True, False)) == "hop2_object"
    assert failure_mode(_diagnostic_record(False, True, True, True)) == "candidate_scoring"


def test_diagnostic_summary_keeps_error_locations():
    rows = [_diagnostic_record(), _diagnostic_record(False, False)]
    rows[1].update({"r1": 5, "r2": 6, "start": 7, "hop1_slot": 3})
    result = summarize(rows)
    assert result["queries"] == 2
    assert result["errors"] == 1
    assert result["failure_modes"] == {"hop1_object": 1}
    assert result["error_relation_pairs"] == {"5,6": 1}
    assert result["error_start_entities"] == {"7": 1}


def test_rebuild_query_preserves_path_and_answer():
    world = make_world("test", 9001, n=24)
    spec = {"start": 4, "r1": 2, "r2": 3}
    middle = world["objects"][(4, 2)]
    answer = world["objects"][(middle, 3)]
    import random
    query = rebuild_query(world, spec, random.Random(7))
    assert query["middle"] == middle
    assert query["answer"] == answer
    assert query["candidates"][query["correct_slot"]] == answer
    assert len(set(query["candidates"])) == 16


def test_chain_query_and_forward_use_predicted_addresses():
    import random
    params = init_params(device="cpu")
    world = make_world("test", 9002, n=24)
    query = make_chain_query(world, 3, random.Random(9))
    assert len(query["nodes"]) == 4
    for index, relation in enumerate(query["relations"]):
        assert world["objects"][(query["nodes"][index], relation)] == query["nodes"][index + 1]
    memory = compile_world(world, params, {})
    batch = chain_tensors([query], 3, "cpu")
    output = chain_forward(memory, params, batch, 3)
    assert len(output["hops"]) == 3
    assert output["hops"][1]["current"].item() == output["hops"][0]["object"].item()
    assert output["hops"][2]["current"].item() == output["hops"][1]["object"].item()
    assert int(output["reads"][0]) <= 24


def test_chain_evaluation_shapes():
    params = init_params(device="cpu")
    worlds = fixed_worlds("test", 2, seed=9000, n=24)
    result = evaluate_chains(params, worlds, 3, 8, 21000, {})
    assert result["queries"] == 8
    assert len(result["per_hop_accuracy"]) == 3
    assert result["max_valid_triples_read_per_query"] <= 24
    assert result["mean_valid_triples_read_per_query"] >= 0


def test_multiseed_aggregate_retains_each_seed():
    def run(seed, answer, world_answer, cf, flip):
        return {
            "train_seed": seed,
            "full": {
                "answer_accuracy": answer,
                "full_path_accuracy": answer,
                "world_metrics": [{"seed": 9000, "answer_accuracy": world_answer}],
            },
            "no": {"answer_accuracy": 0.0625},
            "oracle": {"answer_accuracy": 1.0},
            "counterfactual": {
                "wrong": {"counterfactual_compliance": cf},
                "hot_update": {"old_to_new_flip_rate": flip},
            },
            "exhaustive_single_hop": {
                "9000": {
                    "queries": 64 * 8,
                    "object_accuracy": world_answer,
                    "per_relation": {
                        str(relation): {
                            "queries": 64,
                            "slot_accuracy": 1.0,
                            "object_accuracy": 1.0 if answer == 1.0 else 0.5,
                            "errors": 0 if answer == 1.0 else 32,
                            "confusions": {},
                        }
                        for relation in range(8)
                    },
                },
            },
        }

    result = aggregate([run(1, 1.0, 1.0, 1.0, 1.0), run(2, 0.5, 0.5, 0.75, 0.5)])
    assert result["answer_accuracy"]["each"] == [1.0, 0.5]
    assert result["answer_accuracy"]["mean"] == 0.75
    assert result["answer_accuracy"]["min"] == 0.5
    assert result["per_world_answer_accuracy"]["9000"]["perfect_seeds"] == 1
    assert result["counterfactual_compliance"]["each"] == [1.0, 0.75]
    assert result["exhaustive_single_hop"]["1"]["weak_relation_count"] == 0
    assert result["exhaustive_single_hop"]["2"]["weak_relation_count"] == 8


def main():
    tests = [
        test_failure_stage_precedence,
        test_diagnostic_summary_keeps_error_locations,
        test_rebuild_query_preserves_path_and_answer,
        test_chain_query_and_forward_use_predicted_addresses,
        test_chain_evaluation_shapes,
        test_multiseed_aggregate_retains_each_seed,
    ]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("All %d follow-up tests passed." % len(tests))


if __name__ == "__main__":
    main()
