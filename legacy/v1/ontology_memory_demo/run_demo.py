"""One command: M1 training, fail-closed audit, fresh evaluation, and report."""

import argparse
import os

from evaluate import run_evaluation
from train import train_model


def _seed_list(value):
    """Parse repeatable evaluation plans while retaining an empty default."""
    if value is None or not value.strip():
        return None
    try:
        return [int(item.strip()) for item in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected comma-separated integer seeds"
        ) from exc


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Validation/evaluation seeds are fresh and recorded unless replayed. "
               "Rejected audits fail the run unless --allow-audit-failure is explicit.",
    )
    parser.add_argument("--output-dir", default="artifacts/demo")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dense-queries", type=int, default=None,
                        help="Override full and no-memory query counts")
    parser.add_argument("--oracle-queries", type=int, default=None)
    parser.add_argument("--counterfactual-trials", type=int, default=None)
    parser.add_argument("--validation-seed", type=int, default=None,
                        help="Replay a recorded training validation plan; default is fresh")
    parser.add_argument("--evaluation-seed", type=int, default=None,
                        help="Replay a recorded fresh val/test plan; default is fresh")
    parser.add_argument("--reevaluation-seeds", type=_seed_list, default=None,
                        help="Comma-separated recorded seeds for dense fresh-plan replays")
    parser.add_argument("--reevaluation-count", type=int, default=0,
                        help="Generate and record this many additional fresh evaluations")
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
                        help="Explicit diagnostic opt-out; rejected runs remain marked")
    parser.add_argument("--require-audit-gate", action="store_true",
                        help="Deprecated: audit enforcement is already the default")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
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
    print("checkpoint:", checkpoint, flush=True)
    results = run_evaluation(
        checkpoint, args.output_dir, args.device, args.smoke,
        dense_queries=args.dense_queries,
        oracle_queries=args.oracle_queries,
        counterfactual_trials=args.counterfactual_trials,
        evaluation_seed=args.evaluation_seed,
        reevaluation_seeds=args.reevaluation_seeds,
        min_relation_slot_accuracy=args.min_relation_slot_accuracy,
        min_relation_object_accuracy=args.min_relation_object_accuracy,
        min_relation_margin=args.min_relation_margin,
        require_audit_gate=args.require_audit_gate or None,
        min_relation_read_object_accuracy=args.min_relation_read_object_accuracy,
        allow_audit_failure=args.allow_audit_failure,
        reevaluation_count=args.reevaluation_count,
    )
    summary = results["m1_replication_summary"]
    # Keep a second fail-closed check at the composition boundary. The evaluator
    # already raises; this prevents a future adapter from turning rejection into
    # a successful normal run merely by returning a results dictionary.
    if not args.allow_audit_failure and not summary["all_accepted"]:
        raise RuntimeError("M1 validation audit rejected evaluation; see results.json")
    print("full answer accuracy:", results["full"]["answer_accuracy"])
    print("M1 gate accepted:", results["m1_acceptance"]["accepted"])
    print("M1 fresh-seed replications:", summary["run_count"],
          "all accepted:", summary["all_accepted"])
    if not summary["all_accepted"]:
        print("WARNING: rejected audit retained only by explicit diagnostic opt-out")
    print("evaluation seed:", results["evaluation_config"]["evaluation_seed"])
    print("report:", os.path.join(args.output_dir, "REPORT.md"))


if __name__ == "__main__":
    main()
