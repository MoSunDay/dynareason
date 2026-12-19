"""Low-level hashing, KL/percentile math, tail aggregation, and env profiling.

Pure functional module (zero classes; strictly <= 400 lines).
"""

import hashlib
import math
import os
import platform
import socket

import torch


def _hash_one_value(value):
    """Zero-copy deterministic SHA-256 for a Tensor, bytes, or numeric value."""
    h = hashlib.sha256()
    if isinstance(value, torch.Tensor):
        t = value.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        t = t.contiguous()
        h.update(("%s|%s|" % (t.dtype, tuple(t.shape))).encode("ascii"))
        h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
        return h.hexdigest()
    if isinstance(value, (bytes, bytearray, memoryview)):
        h.update(b"bytes|")
        h.update(value)
        return h.hexdigest()
    if isinstance(value, (int, float)):
        h.update(("scalar|%r" % float(value)).encode("ascii"))
        return h.hexdigest()
    if isinstance(value, (list, tuple)):
        return _hash_one_value(torch.as_tensor(value))
    raise TypeError("unsupported parameter value type: %s" % type(value).__name__)


def core_parameter_hashes(params):
    """Return per-tensor SHA-256 map and aggregate core_parameter_sha256."""
    if not isinstance(params, dict):
        raise ValueError("core params must be a dict[str, Tensor]")
    names = sorted(params)
    # Single packed D2H copy when multiple tensors live on the same CUDA device
    cuda_devs = {
        params[n].device for n in names
        if isinstance(params[n], torch.Tensor) and params[n].is_cuda
    }
    cpu_views = {}
    if len(cuda_devs) == 1:
        cuda_names = [n for n in names if isinstance(params[n], torch.Tensor) and params[n].is_cuda]
        if len(cuda_names) > 1:
            chunks = [params[n].detach().reshape(-1).contiguous().view(torch.uint8) for n in cuda_names]
            packed_cpu = torch.cat(chunks, dim=0).cpu().numpy()
            offset = 0
            for n, ch in zip(cuda_names, chunks):
                size = int(ch.numel())
                cpu_views[n] = (params[n].dtype, tuple(params[n].shape), memoryview(packed_cpu[offset:offset + size]))
                offset += size
    per_param = {}
    agg = hashlib.sha256()
    for name in names:
        if name in cpu_views:
            dt, shp, mv = cpu_views[name]
            hh = hashlib.sha256()
            hh.update(("%s|%s|" % (dt, shp)).encode("ascii"))
            hh.update(mv)
            h = hh.hexdigest()
        else:
            h = _hash_one_value(params[name])
        per_param[name] = h
        agg.update(name.encode("utf-8"))
        agg.update(b":")
        agg.update(h.encode("ascii"))
        agg.update(b"\n")
    return {"aggregate_sha256": agg.hexdigest(), "per_param_sha256": per_param}


def core_parameter_sha256(params):
    return core_parameter_hashes(params)["aggregate_sha256"]


def diff_parameter_hashes(before_info, after_info):
    """Return exact list of mutated/added/removed parameter names."""
    b_map = before_info["per_param_sha256"]
    a_map = after_info["per_param_sha256"]
    mutated = sorted(
        name for name in (set(b_map) | set(a_map))
        if b_map.get(name) != a_map.get(name)
    )
    return {
        "unchanged": (before_info["aggregate_sha256"] == after_info["aggregate_sha256"]) and not mutated,
        "before_sha256": before_info["aggregate_sha256"],
        "after_sha256": after_info["aggregate_sha256"],
        "mutated_params": tuple(mutated),
    }


def tensor_dict_footprint(tensors):
    """Compute total element count and byte footprint of a dict of tensors."""
    if not tensors:
        return {"param_count": 0, "bytes": 0, "kb": 0.0, "mb": 0.0}
    total_elems, total_bytes = 0, 0
    for val in tensors.values():
        if isinstance(val, torch.Tensor):
            total_elems += int(val.numel())
            total_bytes += int(val.numel() * val.element_size())
        elif isinstance(val, (bytes, bytearray)):
            total_bytes += len(val)
    return {
        "param_count": total_elems,
        "bytes": total_bytes,
        "kb": round(total_bytes / 1024.0, 4),
        "mb": round(total_bytes / (1024.0 * 1024.0), 6),
    }


def source_tree_sha256(root=None):
    """Hash all Python source files under dynareason/ excluding caches/artifacts."""
    root = os.path.dirname(os.path.abspath(__file__)) if root is None else os.path.abspath(root)
    rel_paths = []
    for cur, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", "artifacts", "compiled"))
        for fname in files:
            if fname.endswith(".py"):
                rel_paths.append(os.path.relpath(os.path.join(cur, fname), root).replace(os.sep, "/"))
    digest = hashlib.sha256()
    for rel in sorted(rel_paths):
        enc = rel.encode("utf-8")
        with open(os.path.join(root, rel), "rb") as handle:
            content = handle.read()
        digest.update(len(enc).to_bytes(4, "big"))
        digest.update(enc)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _to_probs(dist):
    if dist is None:
        return None
    vals = [float(x) for x in dist]
    if not vals:
        return None
    if any(x < 0.0 for x in vals) or abs(sum(vals) - 1.0) > 1e-3:
        m = max(vals)
        exps = [math.exp(x - m) for x in vals]
        s = sum(exps)
        return [e / s for e in exps]
    return vals


def kl_divergence(p_dist, q_dist, eps=1e-12):
    """Compute KL(P || Q) from probability vectors or raw logit vectors."""
    p = _to_probs(p_dist)
    q = _to_probs(q_dist)
    if p is None or q is None or len(p) != len(q):
        return None
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            total += pi * math.log(max(pi, eps) / max(qi, eps))
    return max(0.0, float(total))


def latency_percentiles(samples_ms):
    """Compute p50/p95/p99/min/max/mean over a sequence of millisecond timings."""
    vals = sorted(float(x) for x in samples_ms)
    if not vals:
        return {"count": 0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0,
                "min_ms": 0.0, "max_ms": 0.0, "mean_ms": 0.0}

    def _pct(q):
        pos = (len(vals) - 1) * q
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return vals[lo]
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    return {
        "count": len(vals),
        "p50_ms": round(_pct(0.50), 4),
        "p95_ms": round(_pct(0.95), 4),
        "p99_ms": round(_pct(0.99), 4),
        "min_ms": round(vals[0], 4),
        "max_ms": round(vals[-1], 4),
        "mean_ms": round(sum(vals) / len(vals), 4),
    }


def group_tail_accuracy(rows, group_field):
    """Aggregate accuracy per bucket and isolate the worst-performing bucket."""
    buckets = {}
    for row in rows:
        key = str(row.get(group_field, "default"))
        slot = buckets.setdefault(key, {"correct": 0, "total": 0})
        slot["total"] += 1
        if row["correct"]:
            slot["correct"] += 1
    per_group = {}
    for key in sorted(buckets):
        c, t = buckets[key]["correct"], buckets[key]["total"]
        per_group[key] = {"accuracy": round(c / t, 6) if t else 0.0, "correct": c, "total": t}
    if not per_group:
        return {"per_group": {}, "worst_group": None, "worst_accuracy": None}
    worst_key = min(per_group, key=lambda k: (per_group[k]["accuracy"], k))
    return {
        "per_group": per_group,
        "worst_group": worst_key,
        "worst_accuracy": per_group[worst_key]["accuracy"],
    }


def hardware_environment():
    """Capture host, Python, PyTorch, and GPU metadata."""
    cuda_ok = bool(torch.cuda.is_available())
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if cuda_ok else []
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": cuda_ok,
        "gpus": gpus,
    }
