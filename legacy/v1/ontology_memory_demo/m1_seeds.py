"""Fresh, recorded, split-disjoint world seed plans for M1 evaluation."""

import hashlib
import secrets


def fresh_seed():
    """Generate a new run seed; every resulting world seed is stored in results."""
    return int(secrets.randbits(48))


def _derived_seed(master_seed, label, index):
    payload = ("%d|%s|%d" % (int(master_seed), label, int(index))).encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little") % (2 ** 47)


def _seeds(master_seed, label, count, run_index, forbidden):
    result = []
    used = set(forbidden)
    for index in range(count):
        attempt = index
        candidate = _derived_seed(master_seed, "%s|%d" % (label, run_index), attempt)
        while candidate in used:
            attempt += count + 1
            candidate = _derived_seed(
                master_seed, "%s|%d" % (label, run_index), attempt
            )
        used.add(candidate)
        result.append(candidate)
    return result


def validation_seed_plan(master_seed, validation_worlds=4):
    """Build a training-time plan with no test seeds or test query stream."""
    if validation_worlds < 1:
        raise ValueError("validation_worlds must be positive")
    return {
        "master_seed": int(master_seed),
        "validation_world_seeds": _seeds(
            master_seed, "validation", validation_worlds, 0, ()
        ),
    }


def evaluation_seed_plan(master_seed, validation_worlds=4, test_worlds=16, run_index=0):
    """Derive disjoint validation/test worlds and independent query streams."""
    if min(validation_worlds, test_worlds) < 1 or run_index < 0:
        raise ValueError("world counts must be positive and run_index nonnegative")
    validation = _seeds(master_seed, "validation", validation_worlds, run_index, ())
    test = _seeds(master_seed, "test", test_worlds, run_index, validation)
    return {
        "master_seed": int(master_seed),
        "run_index": int(run_index),
        "validation_world_seeds": validation,
        "test_world_seeds": test,
        "validation_query_seed": _derived_seed(master_seed, "val-query", run_index),
        "full_query_seed": _derived_seed(master_seed, "full-query", run_index),
        "oracle_query_seed": _derived_seed(master_seed, "oracle-query", run_index),
        "counterfactual_seed": _derived_seed(master_seed, "counterfactual", run_index),
    }


def assert_disjoint_seed_plans(plans):
    """Fail loudly on any validation/test world collision, including across runs."""
    seen = {}
    plans = list(plans)
    if not plans:
        raise ValueError("at least one evaluation seed plan is required")
    for plan_index, plan in enumerate(plans):
        validation = [int(seed) for seed in plan["validation_world_seeds"]]
        test = [int(seed) for seed in plan["test_world_seeds"]]
        if len(set(validation)) != len(validation) or len(set(test)) != len(test):
            raise ValueError("duplicate world seed within evaluation run %d" % plan_index)
        for split, seeds in (("validation", validation), ("test", test)):
            for seed in seeds:
                if seed in seen:
                    raise ValueError(
                        "world seed %d collides between %s and evaluation run %d/%s"
                        % (seed, seen[seed], plan_index, split)
                    )
                seen[seed] = "evaluation run %d/%s" % (plan_index, split)
    return True
