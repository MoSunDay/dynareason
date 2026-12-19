"""Deterministic lightweight tests for the M1 training and audit contracts."""

import json
import os
import tempfile

import torch
import torch.nn.functional as F

import evaluate as evaluate_module
import train as train_module
from evaluate import _evaluation_seed_plans, _m1_replication_summary, run_evaluation
from m1_audit import acceptance_gate, audit_compiled_world, audit_validation_worlds
from m1_data import balanced_relation_pairs, make_balanced_queries
from m1_losses import (
    balanced_group_mean, hard_negative_margin_loss, hard_negative_stats,
    read_value_logits, slot_object_logits, value_read_logits,
)
from m1_seeds import (
    assert_disjoint_seed_plans, evaluation_seed_plan, validation_seed_plan,
)
from memory import compile_world
from model import init_params
from reader import query_tensors, training_losses
from worlds import R, make_world


def test_world_relation_balancing_ignores_group_size():
    values = torch.tensor([0.0, 10.0, 10.0, 10.0, 100.0])
    relations = torch.tensor([0, 1, 1, 1, 1])
    worlds = torch.tensor([0, 0, 0, 0, 1])
    actual = balanced_group_mean(values, relations, worlds)
    expected = torch.tensor((0.0 + 10.0 + 100.0) / 3.0)
    assert torch.allclose(actual, expected)
    assert not torch.allclose(actual, values.mean())
    single_world = balanced_group_mean(values[:4], relations[:4])
    assert torch.allclose(single_world, torch.tensor(5.0))


def test_balanced_batches_cover_weak_relations():
    pairs = balanced_relation_pairs(128, seed=71)
    assert len(set(pairs)) == R * R
    for relation in range(R):
        assert sum(pair[0] == relation for pair in pairs) == 16
        assert sum(pair[1] == relation for pair in pairs) == 16
    small = balanced_relation_pairs(16, seed=71)
    for relation in range(R):
        assert sum(pair[0] == relation for pair in small) == 2
        assert sum(pair[1] == relation for pair in small) == 2
    world = make_world("train", 51, n=16)
    queries = make_balanced_queries(world, 16, 52)
    assert [(q["r1"], q["r2"]) for q in queries] == balanced_relation_pairs(16, 52)
    assert all(q["candidates"][q["correct_slot"]] == q["answer"] for q in queries)


def test_hardest_relation_negative_and_margin():
    logits = torch.tensor([[1.0, 4.0, 2.0], [3.0, 1.0, 0.0]])
    targets = torch.tensor([0, 0])
    stats = hard_negative_stats(logits, targets)
    assert stats["hard_negative_index"].tolist() == [1, 1]
    assert stats["margin"].tolist() == [-3.0, 2.0]
    loss = hard_negative_margin_loss(logits, targets, minimum_margin=1.0)
    assert loss.tolist() == [4.0, 0.0]
    masked = hard_negative_stats(
        logits, targets, torch.tensor([[True, False, True], [True, True, True]])
    )
    assert masked["hard_negative_index"].tolist() == [2, 1]
    assert masked["margin"].tolist() == [-1.0, 2.0]
    independent = logits.clone().requires_grad_(True)
    hard_negative_margin_loss(independent, targets, 1.0).sum().backward()
    assert independent.grad.tolist() == [[-1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]


def test_value_read_loss_has_expected_global_object_gradients():
    reads = torch.tensor([[1.0, 0.0]], requires_grad=True)
    values = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    targets = torch.tensor([0])
    loss = F.cross_entropy(read_value_logits(reads, values), targets)
    loss.backward()
    # With cosine logits [sqrt(2), 0], only the wrong-object direction has
    # a non-radial derivative. These are exact, not merely nonzero, gradients.
    probability_wrong = 1.0 / (1.0 + torch.exp(torch.tensor(2.0 ** 0.5)))
    expected = 2.0 ** 0.5 * probability_wrong
    assert torch.allclose(reads.grad, torch.tensor([[0.0, expected]]), atol=1e-6)
    assert torch.allclose(values.grad, torch.tensor([[0.0, 0.0], [expected, 0.0]]),
                          atol=1e-6)
    assert reads.grad.abs().sum() > 0 and values.grad.abs().sum() > 0


def test_slot_object_and_margin_losses_are_separate_and_differentiable():
    params = init_params(dim=16, hidden=24, seed=5, device="cpu")
    world = make_world("train", 61, n=16)
    queries = make_balanced_queries(world, 16, 62)
    batch = query_tensors(queries, "cpu")
    memory = compile_world(world, params, {})
    losses = training_losses(memory, params, batch, {"min_logit_margin": 0.75})
    expected = (
        losses["hop1_slot"] + losses["hop2_slot"] + losses["answer"]
        + losses["hop1_object"] + losses["hop2_object"]
        + losses["hop1_hard_negative"] + losses["hop2_hard_negative"]
    )
    assert torch.allclose(losses["total"], expected)
    assert torch.allclose(losses["hop1"], losses["hop1_slot"])
    assert torch.allclose(losses["hop2"], losses["hop2_slot"])
    for name in (
        "hop1_object", "hop2_object", "hop1_hard_negative",
        "hop2_hard_negative", "hop1_hard_margin_min", "hop2_hard_margin_min",
    ):
        assert name in losses and losses[name].ndim == 0
    losses["total"].backward()
    assert all(value.grad is not None for value in params.values())
    global_logits = value_read_logits(
        {"output": torch.zeros(16, 16)}, memory, params
    )
    local_logits, _ = slot_object_logits(
        {"output": torch.zeros(16, 16)}, memory, batch["start"]
    )
    assert global_logits.shape == (16, 16)  # global entity vocabulary
    assert local_logits.shape == (16, R)  # retained diagnostic only


def _isolated_objective(object_weight, margin_weight):
    params = init_params(dim=16, hidden=24, seed=15, device="cpu")
    world = make_world("train", 615, n=16)
    batch = query_tensors(make_balanced_queries(world, 16, 616), "cpu")
    memory = compile_world(world, params, {})
    config = {
        "min_logit_margin": 0.75,
        "answer_loss_weight": 0.0,
        "slot_loss_weight": 0.0,
        "object_loss_weight": object_weight,
        "hard_negative_loss_weight": margin_weight,
    }
    losses = training_losses(memory, params, batch, config)
    losses["total"].backward()
    return losses, params


def test_object_only_and_margin_only_objectives_backpropagate_independently():
    object_losses, object_params = _isolated_objective(1.0, 0.0)
    assert torch.allclose(
        object_losses["total"],
        object_losses["hop1_object"] + object_losses["hop2_object"],
    )
    value_grads = [
        value.grad for name, value in object_params.items()
        if name.startswith("writer_value.")
    ]
    assert all(grad is not None for grad in value_grads)
    assert any(grad.abs().max() > 1e-8 for grad in value_grads)

    margin_losses, margin_params = _isolated_objective(0.0, 1.0)
    assert torch.allclose(
        margin_losses["total"],
        margin_losses["hop1_hard_negative"] + margin_losses["hop2_hard_negative"],
    )
    for name, value in margin_params.items():
        if name.startswith("writer_value."):
            assert value.grad is None or value.grad.abs().max() == 0
    for prefix in ("writer_key.", "reader_query."):
        grads = [value.grad for name, value in margin_params.items()
                 if name.startswith(prefix) and value.grad is not None]
        assert grads and any(grad.abs().max() > 1e-8 for grad in grads)


def _audit_rows(slot_accuracies):
    return {
        "relation_rows": [
            {
                "world_seed": 700 + index,
                "relation": index,
                "slot_accuracy": accuracy,
                "object_accuracy": 1.0,
                "read_object_accuracy": 1.0,
                "min_correct_hard_negative_margin": 2.0,
            }
            for index, accuracy in enumerate(slot_accuracies)
        ]
    }


def test_gate_exposes_weak_relation_hidden_by_average():
    audit = _audit_rows([0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    average = sum(row["slot_accuracy"] for row in audit["relation_rows"]) / R
    assert average >= 0.9
    gate = acceptance_gate(audit, min_slot_accuracy=0.9)
    assert not gate["accepted"]
    assert gate["catastrophic_relation_count"] == 1
    assert gate["weak_relations"][0]["relation"] == 0
    assert gate["weak_relations"][0]["reasons"] == ["slot_accuracy"]
    assert acceptance_gate(_audit_rows([1.0] * R), 1.0)["accepted"]


def test_gate_can_require_object_and_margin_minima():
    audit = _audit_rows([1.0] * R)
    audit["relation_rows"][3]["object_accuracy"] = 0.25
    audit["relation_rows"][6]["min_correct_hard_negative_margin"] = -0.5
    gate = acceptance_gate(audit, 1.0, min_object_accuracy=0.9, min_margin=0.0)
    assert not gate["accepted"]
    reasons = {row["relation"]: row["reasons"] for row in gate["weak_relations"]}
    assert reasons == {3: ["object_accuracy"], 6: ["hard_negative_margin"]}
    audit["relation_rows"][2]["read_object_accuracy"] = 0.0
    read_gate = acceptance_gate(
        audit, 1.0, min_read_object_accuracy=0.95
    )
    assert not read_gate["accepted"]
    assert read_gate["weak_relations"][0]["relation"] == 2
    assert read_gate["weak_relations"][0]["reasons"] == ["read_object_accuracy"]


def test_exhaustive_audit_covers_every_entity_relation():
    params = init_params(dim=16, hidden=24, seed=8, device="cpu")
    world = make_world("val", 8181, n=16)
    audit = audit_validation_worlds(params, [world], {}, batch_size=31)
    assert audit["entity_relation_queries"] == 16 * R
    assert len(audit["relation_rows"]) == R
    assert all(row["entities"] == 16 for row in audit["relation_rows"])
    assert audit["min_relation_slot_accuracy"] == min(
        row["slot_accuracy"] for row in audit["relation_rows"]
    )
    assert sum(row["slot_correct"] for row in audit["relation_rows"]) == sum(
        int(round(row["slot_accuracy"] * 16)) for row in audit["relation_rows"]
    )


def test_audit_forced_right_and_zero_value_wrong_cases():
    params = init_params(dim=16, hidden=24, seed=8, device="cpu")
    world = make_world("val", 8181, n=16)
    memory = compile_world(world, params, {})
    with torch.no_grad():
        # A constant query and one dominant key force slot zero on every row.
        for name, value in params.items():
            if name.startswith("reader_query."):
                value.zero_()
        params["reader_query.b2"][0] = 1.0
        memory["keys"].zero_()
        memory["keys"][:, 0, 0] = 1000.0
    forced = audit_compiled_world(params, world, memory, batch_size=31)
    assert forced[0]["slot_correct"] == 16
    assert forced[0]["read_object_correct"] == 16  # known forced right
    routed = [(row["slot_correct"], row["object_correct"]) for row in forced]
    with torch.no_grad():
        memory["values"].zero_()
    corrupt = audit_compiled_world(params, world, memory, batch_size=31)
    # Zero soft reads have tied zero cosine logits, hence decode to entity zero.
    # Each relation is a permutation, so entity zero is right exactly once.
    assert [row["read_object_correct"] for row in corrupt] == [1] * R
    assert [(row["slot_correct"], row["object_correct"]) for row in corrupt] == routed
    audit = {"relation_rows": corrupt}
    assert acceptance_gate(
        audit, min_slot_accuracy=0.0, min_read_object_accuracy=None
    )["accepted"]
    rejected = acceptance_gate(
        audit, min_slot_accuracy=0.0, min_read_object_accuracy=0.95
    )
    assert not rejected["accepted"]
    assert all(row["reasons"] == ["read_object_accuracy"]
               for row in rejected["weak_relations"])


def test_seed_plans_are_reproducible_fresh_and_split_disjoint():
    first = evaluation_seed_plan(123, validation_worlds=3, test_worlds=5, run_index=0)
    replay = evaluation_seed_plan(123, validation_worlds=3, test_worlds=5, run_index=0)
    second = evaluation_seed_plan(123, validation_worlds=3, test_worlds=5, run_index=1)
    other = evaluation_seed_plan(124, validation_worlds=3, test_worlds=5, run_index=0)
    assert first == replay
    assert set(first["validation_world_seeds"]).isdisjoint(first["test_world_seeds"])
    assert set(first["test_world_seeds"]).isdisjoint(second["test_world_seeds"])
    assert set(first["test_world_seeds"]).isdisjoint(other["test_world_seeds"])
    assert 8000 not in first["validation_world_seeds"]
    assert 9000 not in first["test_world_seeds"]
    assert first["full_query_seed"] != second["full_query_seed"]
    assert "no_query_seed" not in first  # full/no deliberately share paired queries
    assert_disjoint_seed_plans([first, second])
    training_plan = validation_seed_plan(123, validation_worlds=3)
    assert "test_world_seeds" not in training_plan
    assert set(training_plan["validation_world_seeds"]).isdisjoint(first["test_world_seeds"])


def test_automatic_fresh_reevaluations_replay_and_collision_detection():
    original_fresh_seed = evaluate_module.fresh_seed
    generated_stream = iter([4100, 4100, 4200, 4300])
    evaluate_module.fresh_seed = lambda: next(generated_stream)
    try:
        plans, generated = _evaluation_seed_plans(None, None, 2, 2, 3)
    finally:
        evaluate_module.fresh_seed = original_fresh_seed
    assert generated == [4200, 4300]  # duplicate fresh primary was rejected
    assert [plan["master_seed"] for plan in plans] == [4100, 4200, 4300]
    assert [plan["run_index"] for plan in plans] == [0, 1, 2]
    replay, replay_generated = _evaluation_seed_plans(4100, [4200, 4300], 0, 2, 3)
    assert replay == plans and replay_generated == []
    assert_disjoint_seed_plans(replay)
    collision = dict(replay[1])
    collision["validation_world_seeds"] = list(replay[0]["test_world_seeds"][:2])
    try:
        assert_disjoint_seed_plans([replay[0], collision])
    except ValueError as error:
        assert "collides" in str(error)
    else:
        raise AssertionError("cross-run world collision was not rejected")
    duplicate = dict(replay[0])
    duplicate["test_world_seeds"] = [duplicate["test_world_seeds"][0]] * 3
    try:
        assert_disjoint_seed_plans([duplicate])
    except ValueError as error:
        assert "duplicate" in str(error)
    else:
        raise AssertionError("within-run duplicate world was not rejected")


def test_multi_seed_summary_does_not_hide_rejected_run():
    rows = []
    for seed, accepted, answer in ((11, True, 0.9), (12, False, 0.99)):
        weak = [] if accepted else [{"world_seed": 1, "relation": 7}]
        rows.append({
            "evaluation_seed": seed,
            "m1_acceptance": {"accepted": accepted, "weak_relations": weak},
            "full": {"answer_accuracy": answer},
        })
    summary = _m1_replication_summary(rows)
    assert summary["run_count"] == 2
    assert not summary["all_accepted"]
    assert summary["answer_accuracy_min"] == 0.9
    assert summary["weak_relations_by_run"][1]["weak_relations"][0]["relation"] == 7


def test_rejected_training_preserves_accepted_path_and_optout_is_explicit():
    with tempfile.TemporaryDirectory() as root:
        rejected_dir = os.path.join(root, "rejected")
        os.makedirs(rejected_dir)
        accepted_path = os.path.join(rejected_dir, "checkpoint.pt")
        with open(accepted_path, "wb") as handle:
            handle.write(b"previous accepted checkpoint")
        kwargs = {
            "requested_device": "cpu", "smoke": True, "steps": 0,
            "validation_seed": 5100, "min_relation_margin": 1e9,
        }
        try:
            train_module.train_model(rejected_dir, **kwargs)
        except RuntimeError as error:
            assert "no checkpoint written" in str(error)
        else:
            raise AssertionError("default training unexpectedly bypassed rejection")
        with open(accepted_path, "rb") as handle:
            assert handle.read() == b"previous accepted checkpoint"
        assert not os.path.exists(os.path.join(rejected_dir, "rejected_checkpoint.pt"))
        with open(os.path.join(rejected_dir, "train_results.json"), encoding="utf-8") as handle:
            result = json.load(handle)
        assert result["checkpoint"] is None
        assert result["checkpoint_status"] == "rejected"
        assert not result["m1_acceptance"]["accepted"]

        diagnostic_dir = os.path.join(root, "diagnostic")
        diagnostic = train_module.train_model(
            diagnostic_dir, allow_audit_failure=True, **kwargs
        )
        assert os.path.basename(diagnostic) == "rejected_checkpoint.pt"
        assert os.path.exists(diagnostic)
        assert not os.path.exists(os.path.join(diagnostic_dir, "checkpoint.pt"))
        replay_plan = result["validation_seed_plan"]
        assert replay_plan["master_seed"] == 5100
        with open(os.path.join(diagnostic_dir, "train_results.json"), encoding="utf-8") as handle:
            diagnostic_result = json.load(handle)
        assert diagnostic_result["validation_seed_plan"] == replay_plan
        assert diagnostic_result["audit_failure_allowed"]


def main():
    tests = [
        test_world_relation_balancing_ignores_group_size,
        test_balanced_batches_cover_weak_relations,
        test_hardest_relation_negative_and_margin,
        test_value_read_loss_has_expected_global_object_gradients,
        test_slot_object_and_margin_losses_are_separate_and_differentiable,
        test_object_only_and_margin_only_objectives_backpropagate_independently,
        test_gate_exposes_weak_relation_hidden_by_average,
        test_gate_can_require_object_and_margin_minima,
        test_exhaustive_audit_covers_every_entity_relation,
        test_audit_forced_right_and_zero_value_wrong_cases,
        test_seed_plans_are_reproducible_fresh_and_split_disjoint,
        test_automatic_fresh_reevaluations_replay_and_collision_detection,
        test_multi_seed_summary_does_not_hide_rejected_run,
        test_rejected_training_preserves_accepted_path_and_optout_is_explicit,
    ]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print("All %d M1 tests passed." % len(tests))


if __name__ == "__main__":
    main()
