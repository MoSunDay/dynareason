"""Train the frozen-kernel candidate on dynamic training worlds only."""

import argparse
import os
import time

import torch

from common import parameter_sha256, resolve_device, save_checkpoint, seed_everything, write_json
from m1_audit import acceptance_gate, audit_validation_worlds, worlds_from_seeds
from m1_data import make_balanced_queries
from m1_seeds import fresh_seed, validation_seed_plan
from memory import compile_world
from model import init_params
from reader import query_tensors, training_losses
from worlds import assert_split_isolation, make_world, train_world_seed


def _train_world_step(step, params, optimizer, config, device):
    """Train one balanced world; its symbol cache and graph die on return."""
    seed = config["seed"]
    world = make_world(
        "train", train_world_seed(seed, step), n=config["train_world_size"],
        entity_pool=config["entity_pool"], relation_pool=config["relation_pool"],
    )
    query_seed = seed * 100000 + step
    queries = make_balanced_queries(world, config["batch_size"], query_seed)
    batch = query_tensors(queries, device)
    memory = compile_world(world, params, {})
    step_config = dict(config, isotropy_seed=seed * 1000000 + step)
    losses = training_losses(memory, params, batch, step_config)
    optimizer.zero_grad(set_to_none=True)
    losses["total"].backward()
    torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
    optimizer.step()
    return {name: float(value.detach().cpu()) for name, value in losses.items()}


def train_model(output_dir, requested_device="auto", smoke=False, steps=None, seed=1234,
                validation_seed=None, min_relation_slot_accuracy=0.95,
                min_relation_object_accuracy=0.0, min_relation_margin=None,
                require_audit_gate=None, min_logit_margin=1.0,
                object_loss_weight=1.0, hard_negative_loss_weight=1.0,
                relation_isotropy_loss_weight=1.0,
                min_relation_read_object_accuracy=0.95, allow_audit_failure=False):
    """Train on train worlds, then fail closed on the validation-only audit."""
    device = resolve_device(requested_device)
    seed_everything(seed)
    steps = (8 if smoke else 10000) if steps is None else int(steps)
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    if require_audit_gate and allow_audit_failure:
        raise ValueError("require_audit_gate conflicts with allow_audit_failure")
    batch_size = 16 if smoke else 128
    world_size = 32 if smoke else 64
    validation_seed = fresh_seed() if validation_seed is None else int(validation_seed)
    config = {
        "dim": 64,
        "hidden": 128,
        "relations": 8,
        "candidates": 16,
        "k": 8,
        "steps": steps,
        "batch_size": batch_size,
        "train_world_size": world_size,
        "eval_world_size": 32 if smoke else 64,
        "learning_rate": 0.0003,
        "seed": seed,
        "smoke": bool(smoke),
        "entity_pool": 256,
        "relation_pool": 64,
        "min_logit_margin": float(min_logit_margin),
        "slot_loss_weight": 1.0,
        "object_loss_weight": float(object_loss_weight),
        "hard_negative_loss_weight": float(hard_negative_loss_weight),
        "relation_isotropy_loss_weight": float(relation_isotropy_loss_weight),
        "isotropy_probe_count": 64,
        "answer_loss_weight": 1.0,
        "validation_seed": validation_seed,
        "validation_world_count": 1 if smoke else 4,
        "audit_min_relation_slot_accuracy": float(min_relation_slot_accuracy),
        "audit_min_relation_object_accuracy": float(min_relation_object_accuracy),
        "audit_min_relation_read_object_accuracy": float(
            min_relation_read_object_accuracy
        ),
        "audit_min_relation_margin": (
            None if min_relation_margin is None else float(min_relation_margin)
        ),
        "m1_objective": (
            "world x relation balanced slot/global-value-read/hard-negative + full-sphere relation isotropy"
        ),
    }
    params = init_params(
        config["dim"], config["hidden"], seed=seed, device=device
    )
    optimizer = torch.optim.Adam(params.values(), lr=config["learning_rate"])
    train_probes = [
        make_world(
            "train", train_world_seed(seed, step), n=world_size,
            entity_pool=config["entity_pool"], relation_pool=config["relation_pool"],
        )
        for step in (1, 2)
    ]
    validation_plan = validation_seed_plan(
        validation_seed, config["validation_world_count"]
    )
    val_worlds = worlds_from_seeds(
        "val", validation_plan["validation_world_seeds"], config["eval_world_size"],
        config["entity_pool"], config["relation_pool"],
    )
    assert_split_isolation({"train": train_probes, "val": val_worlds})
    history = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        losses = _train_world_step(step, params, optimizer, config, device)
        if step == 1 or step == steps or step % (1 if smoke else 100) == 0:
            row = {"step": step}
            row.update(losses)
            row["seconds"] = time.perf_counter() - started
            history.append(row)
            print("step %d/%d loss %.4f answer %.4f hard %.4f/%.4f" % (
                step, steps, row["total"], row["answer"],
                row["hop1_hard_negative"], row["hop2_hard_negative"],
            ), flush=True)
    with torch.no_grad():
        validation_audit = audit_validation_worlds(params, val_worlds, {})
    gate = acceptance_gate(
        validation_audit,
        config["audit_min_relation_slot_accuracy"],
        config["audit_min_relation_object_accuracy"],
        config["audit_min_relation_margin"],
        config["audit_min_relation_read_object_accuracy"],
    )
    os.makedirs(output_dir, exist_ok=True)
    # checkpoint.pt is reserved for accepted parameters. An explicit opt-out
    # permits a diagnostic artifact, but never overwrites the accepted path.
    checkpoint = None
    if gate["accepted"]:
        checkpoint = os.path.join(output_dir, "checkpoint.pt")
        save_checkpoint(checkpoint, params, config, steps)
    elif allow_audit_failure:
        checkpoint = os.path.join(output_dir, "rejected_checkpoint.pt")
        save_checkpoint(checkpoint, params, config, steps)
    result = {
        "checkpoint": None if checkpoint is None else os.path.abspath(checkpoint),
        "checkpoint_status": "accepted" if gate["accepted"] else "rejected",
        "audit_failure_allowed": bool(allow_audit_failure),
        "device": device,
        "history": history,
        "parameter_sha256": parameter_sha256(params),
        "synthetic_benchmark": True,
        "train_split": "dynamic relation-balanced train worlds; val/test never used for gradients",
        "test_worlds_used": 0,
        "validation_seed_plan": validation_plan,
        "m1_validation_audit": validation_audit,
        "m1_acceptance": gate,
    }
    write_json(os.path.join(output_dir, "train_results.json"), result)
    print("validation gate: accepted=%s weak_relations=%d min_slot=%.4f min_read=%.4f" % (
        gate["accepted"], gate["catastrophic_relation_count"],
        validation_audit["min_relation_slot_accuracy"],
        validation_audit["min_relation_read_object_accuracy"],
    ), flush=True)
    if not allow_audit_failure and not gate["accepted"]:
        raise RuntimeError(
            "M1 validation audit rejected training; no checkpoint written "
            "(use --allow-audit-failure for a rejected diagnostic checkpoint)"
        )
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/train")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--validation-seed", type=int, default=None,
                        help="Replay a recorded validation plan; default is fresh")
    parser.add_argument("--min-logit-margin", type=float, default=1.0)
    parser.add_argument("--object-loss-weight", type=float, default=1.0)
    parser.add_argument("--hard-negative-loss-weight", type=float, default=1.0)
    parser.add_argument("--relation-isotropy-loss-weight", type=float, default=1.0)
    parser.add_argument("--min-relation-slot-accuracy", type=float, default=0.95)
    parser.add_argument("--min-relation-object-accuracy", type=float, default=0.0)
    parser.add_argument("--min-relation-read-object-accuracy", type=float, default=0.95,
                        help="Required global value-read accuracy for every val relation")
    parser.add_argument("--min-relation-margin", type=float, default=None)
    parser.add_argument("--allow-audit-failure", action="store_true",
                        help="Write only rejected_checkpoint.pt and continue after rejection")
    parser.add_argument("--require-audit-gate", action="store_true",
                        help="Deprecated: audit enforcement is already the default")
    args = parser.parse_args()
    if args.require_audit_gate and args.allow_audit_failure:
        parser.error("--require-audit-gate conflicts with --allow-audit-failure")
    checkpoint = train_model(
        args.output_dir, args.device, args.smoke, args.steps, args.seed,
        validation_seed=args.validation_seed,
        min_relation_slot_accuracy=args.min_relation_slot_accuracy,
        min_relation_object_accuracy=args.min_relation_object_accuracy,
        min_relation_margin=args.min_relation_margin,
        require_audit_gate=args.require_audit_gate or None,
        min_logit_margin=args.min_logit_margin,
        object_loss_weight=args.object_loss_weight,
        hard_negative_loss_weight=args.hard_negative_loss_weight,
        relation_isotropy_loss_weight=args.relation_isotropy_loss_weight,
        min_relation_read_object_accuracy=args.min_relation_read_object_accuracy,
        allow_audit_failure=args.allow_audit_failure,
    )
    print("checkpoint:", checkpoint)


if __name__ == "__main__":
    main()
