"""Measured scaling with fixed queries/core and disconnected background facts."""

import statistics
import time

import torch

from memory import compile_world
from reader import activation_shapes, forward_batch, query_tensors
from worlds import R, make_queries, make_scaling_world, make_world


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _stats(values):
    return {
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.mean(values),
    }


def _prediction_signature(output):
    return (
        tuple(output["prediction"].detach().cpu().tolist()),
        tuple(output["hop1"]["object"].detach().cpu().tolist()),
        tuple(output["hop2"]["object"].detach().cpu().tolist()),
    )


@torch.no_grad()
def run_scaling(params, sizes, smoke=False, seed=5150):
    device = params["writer_key.w1"].device
    base = make_world("scale", seed, n=16)
    batch_size = 8 if smoke else 128
    queries = make_queries(base, batch_size, seed + 1)
    batch = query_tensors(queries, device)
    build_repeats = 2 if smoke else 3
    inference_repeats = 2 if smoke else 3
    warmup = 2 if smoke else 5
    iterations = 3 if smoke else 20
    results = []
    reference_signature = None
    for n in sizes:
        world = make_scaling_world(base, n)
        for query in queries:
            for edge in query["support"]:
                assert world["objects"][edge] == base["objects"][edge]
        memory = None
        build_ms = []
        for _ in range(build_repeats):
            fresh_cache = {}
            _sync(device)
            started = time.perf_counter()
            memory = compile_world(world, params, fresh_cache)
            _sync(device)
            build_ms.append((time.perf_counter() - started) * 1000.0)
        for _ in range(warmup):
            forward_batch(memory, params, batch, False)
        inference_ms = []
        output = None
        for _ in range(inference_repeats):
            _sync(device)
            started = time.perf_counter()
            for _ in range(iterations):
                output = forward_batch(memory, params, batch, False)
            _sync(device)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            inference_ms.append(elapsed_ms / iterations)
        assert torch.all(output["reads"] == 2 * R)
        signature = _prediction_signature(output)
        if reference_signature is None:
            reference_signature = signature
        assert signature == reference_signature
        build_stats = _stats(build_ms)
        inference_stats = _stats(inference_ms)
        results.append({
            "entities": n,
            "total_triples": len(world["triples"]),
            "core_entities_preserved": len(base["entities"]),
            "background_disconnected_from_core": True,
            "fixed_queries": batch_size,
            "valid_triples_read_per_query": int(2 * R),
            "memory_build_repeats": build_repeats,
            "memory_build_ms_each": build_ms,
            "memory_build_ms_median": build_stats["median"],
            "memory_build_ms_min": build_stats["min"],
            "memory_build_ms_max": build_stats["max"],
            "memory_build_ms_mean": build_stats["mean"],
            "inference_warmup_batches": warmup,
            "inference_repeats": inference_repeats,
            "inference_timed_batches_per_repeat": iterations,
            "inference_timed_batches": iterations * inference_repeats,
            "inference_ms_per_batch_each": inference_ms,
            "inference_ms_per_batch": inference_stats["median"],
            "inference_ms_per_batch_median": inference_stats["median"],
            "inference_ms_per_batch_min": inference_stats["min"],
            "inference_ms_per_batch_max": inference_stats["max"],
            "inference_ms_per_batch_mean": inference_stats["mean"],
            "inference_ms_per_query_each": [value / batch_size for value in inference_ms],
            "inference_ms_per_query": inference_stats["median"] / batch_size,
            "core_predictions_match_reference": True,
            "neural_activation_shapes": activation_shapes(output, batch["candidates"]),
        })
    return {
        "method": "fixed core and queries; only disjoint background permutations grow",
        "timing_scope": "build includes fresh hash symbols and writer; inference excludes build",
        "repeat_scope": "each raw inference value is an independent timed interval of timed batches",
        "wall_clock_claim": "measurements only; no strict constant-time claim",
        "cuda_synchronized": device.type == "cuda",
        "torch_version": str(torch.__version__),
        "device": str(device),
        "device_type": device.type,
        "core_prediction_consistency_asserted": True,
        "runs": results,
    }
