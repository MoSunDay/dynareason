#!/usr/bin/env python3
"""Pure-functional zero-NCCL DiLoCo outer pseudo-gradient & Nesterov Momentum merge engine (1/2/3-GPU elastic, 0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch


def flatten_core_v3_state(params: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Flatten nested Core-v3 pure-functional parameter dict into canonical flat {key: cpu_tensor} dict."""
    flat: dict[str, torch.Tensor] = {
        "embed_tokens.weight": params["embed_tokens.weight"].detach().cpu(),
        "norm.weight": params["norm.weight"].detach().cpu(),
    }
    for il, lw in enumerate(params["layers"]):
        for k, v in lw.items():
            flat[f"layers.{il}.{k}"] = v.detach().cpu()
    if params.get("vision") is not None:
        for vk, vv in params["vision"].items():
            flat[f"vision.{vk}"] = vv.detach().cpu()
    for lid, hp in sorted((params.get("hooks") or {}).items()):
        for rk, rv in hp["router"].items():
            flat[f"hooks.{lid}.router.{rk}"] = rv.detach().cpu()
        for fk, fv in hp["fact_query"].items():
            flat[f"hooks.{lid}.fact_query.{fk}"] = fv.detach().cpu()
        for sk in ("gamma", "tier2_q", "tier2_out", "tier2_gamma"):
            if sk in hp:
                flat[f"hooks.{lid}.{sk}"] = hp[sk].detach().cpu()
    return flat


def apply_flat_state_to_core_v3(params: dict[str, Any], flat: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Copy flat state dict tensors cleanly back into a Core-v3 pure-functional param dict (in-place value copy)."""
    with torch.no_grad():
        params["embed_tokens.weight"].copy_(flat["embed_tokens.weight"].to(device=params["embed_tokens.weight"].device, dtype=params["embed_tokens.weight"].dtype))
        params["norm.weight"].copy_(flat["norm.weight"].to(device=params["norm.weight"].device, dtype=params["norm.weight"].dtype))
        for il, lw in enumerate(params["layers"]):
            for k, v in lw.items():
                v.copy_(flat[f"layers.{il}.{k}"].to(device=v.device, dtype=v.dtype))
        if params.get("vision") is not None:
            for vk, vv in params["vision"].items():
                if f"vision.{vk}" in flat:
                    vv.copy_(flat[f"vision.{vk}"].to(device=vv.device, dtype=vv.dtype))
        for lid, hp in (params.get("hooks") or {}).items():
            for rk, rv in hp["router"].items():
                if f"hooks.{lid}.router.{rk}" in flat:
                    rv.copy_(flat[f"hooks.{lid}.router.{rk}"].to(device=rv.device, dtype=rv.dtype))
            for fk, fv in hp["fact_query"].items():
                if f"hooks.{lid}.fact_query.{fk}" in flat:
                    fv.copy_(flat[f"hooks.{lid}.fact_query.{fk}"].to(device=fv.device, dtype=fv.dtype))
            for sk in ("gamma", "tier2_q", "tier2_out", "tier2_gamma"):
                if sk in hp and f"hooks.{lid}.{sk}" in flat:
                    hp[sk].copy_(flat[f"hooks.{lid}.{sk}"].to(device=hp[sk].device, dtype=hp[sk].dtype))
    return params


def assert_finite_state(state: Mapping[str, torch.Tensor], *, label: str = "state") -> None:
    """Fail-closed NaN/Inf guard over every tensor in a DiLoCo checkpoint."""
    for k, t in state.items():
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"Non-finite values detected in {label} tensor {k!r}")


def state_sha256_fast(state: Mapping[str, torch.Tensor]) -> str:
    """Deterministic fingerprint over tensor shapes and float32 summary statistics."""
    h = hashlib.sha256()
    for k in sorted(state.keys()):
        t = state[k].detach().cpu().float()
        h.update(f"{k}:{tuple(t.shape)}:{float(t.sum().item()):.6f}:{float(t.norm().item()):.6f}".encode("utf-8"))
    return h.hexdigest()


def init_outer_nesterov_state(base_state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Initialize Host-RAM FP32 outer Nesterov momentum buffers matching base_state."""
    return {k: torch.zeros_like(v, device="cpu", dtype=torch.float32) for k, v in base_state.items()}


def diloco_outer_merge(
    base_state: Mapping[str, torch.Tensor],
    worker_states: Sequence[Mapping[str, torch.Tensor]],
    outer_momentum: Mapping[str, torch.Tensor] | None = None,
    *,
    worker_weights: Sequence[float] | None = None,
    outer_lr: float = 0.7,
    nesterov_mu: float = 0.9,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Pure-functional DiLoCo outer pseudo-gradient merge on CPU Host-RAM (elastic 1/2/3+ workers, zero NCCL).

    delta = theta_base - sum_i(w_i * theta_i)
    v_new = mu * v_prev + delta
    theta_new = theta_base - outer_lr * (mu * v_new + delta)
    """
    t0 = time.monotonic()
    k_workers = len(worker_states)
    if k_workers < 1:
        raise ValueError("diloco_outer_merge requires at least 1 active worker state")
    assert_finite_state(base_state, label="base_state")
    for wi, ws in enumerate(worker_states):
        assert_finite_state(ws, label=f"worker_{wi}")

    if worker_weights is None:
        weights = [1.0 / k_workers] * k_workers
    else:
        if len(worker_weights) != k_workers or any(w <= 0.0 for w in worker_weights):
            raise ValueError("worker_weights must match worker_states length with positive weights")
        w_sum = float(sum(worker_weights))
        weights = [float(w) / w_sum for w in worker_weights]

    new_state: dict[str, torch.Tensor] = {}
    new_mom: dict[str, torch.Tensor] = {}
    pseudo_sq_norm = 0.0
    total_elems = 0
    mu_f, lr_f = float(nesterov_mu), float(outer_lr)

    with torch.no_grad():
        for key, b_tensor in base_state.items():
            base_f = b_tensor.detach().cpu().to(dtype=torch.float32, copy=True)
            delta = base_f.clone()
            for wi, ws in enumerate(worker_states):
                delta.add_(ws[key].detach().cpu(), alpha=-weights[wi])
            pseudo_sq_norm += float(torch.dot(delta.reshape(-1), delta.reshape(-1)).item())
            total_elems += int(base_f.numel())

            if outer_momentum is not None and key in outer_momentum:
                v_new = outer_momentum[key].detach().cpu().to(dtype=torch.float32, copy=True)
                v_new.mul_(mu_f).add_(delta)
            else:
                v_new = delta.clone()
            base_f.sub_(delta, alpha=lr_f).sub_(v_new, alpha=lr_f * mu_f)
            new_state[key] = base_f.to(dtype=b_tensor.dtype)
            new_mom[key] = v_new

    assert_finite_state(new_state, label="merged_state")
    wall_s = round(time.monotonic() - t0, 4)
    metrics = {
        "active_workers": k_workers,
        "worker_weights": [round(w, 4) for w in weights],
        "outer_lr": float(outer_lr),
        "nesterov_mu": float(nesterov_mu),
        "pseudo_grad_l2": round(pseudo_sq_norm**0.5, 6),
        "params_merged": total_elems,
        "merge_wall_seconds": wall_s,
    }
    return new_state, new_mom, metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="DiLoCo CPU Host-RAM outer Nesterov merge CLI.")
    ap.add_argument("--base", required=True, help="Path to base .pt state dict")
    ap.add_argument("--workers", nargs="+", required=True, help="1..N worker .pt state dicts")
    ap.add_argument("--out-base", required=True, help="Output merged base .pt path")
    ap.add_argument("--outer-state", required=True, help="Input/output outer Nesterov momentum .pt path")
    ap.add_argument("--outer-lr", type=float, default=0.7)
    ap.add_argument("--nesterov-mu", type=float, default=0.9)
    ap.add_argument("--report-json", default="")
    args = ap.parse_args()

    base_sd = torch.load(args.base, map_location="cpu", weights_only=True)
    worker_sds = [torch.load(wp, map_location="cpu", weights_only=True) for wp in args.workers]
    os_path = Path(args.outer_state)
    mom_sd = torch.load(os_path, map_location="cpu", weights_only=True) if os_path.exists() else None
    merged, new_mom, metrics = diloco_outer_merge(
        base_sd, worker_sds, mom_sd, outer_lr=args.outer_lr, nesterov_mu=args.nesterov_mu
    )
    out_p = Path(args.out_base)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    os_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, out_p)
    torch.save(new_mom, os_path)
    if args.report_json:
        rp = Path(args.report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
