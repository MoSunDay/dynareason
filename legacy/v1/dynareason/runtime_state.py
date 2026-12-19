"""Immutable Three-Tier Weight Isolation Protocol for DynaReason.

Pure functional module (zero classes; strictly <= 400 lines).
Enforces strict lifecycle & mutation boundaries across the three weight tiers:
  - Tier-0 (Frozen Core): permanently frozen reasoning core + compilers;
    read-only MappingProxyType, optimizer_steps == 0, core_sha256 locked.
  - Tier-1 (Compiled KB Weights): shared read-only across concurrent battles;
    supports atomic KB version swap (v2.2 -> v3.0 / balance patch) without
    touching Tier-0 or allowing Tier-2 writeback.
  - Tier-2 (Episode Fast Weights): per-battle isolated Delta-Rule matrix S_t;
    created/updated/reset per battle with zero residual leakage and zero
    mutation of Tier-0 or Tier-1.
"""

from types import MappingProxyType

import torch

from dynareason.compiler.episode_fast_weights import (
    new_episode_fast_weights, reset_episode_fast_weights,
    update_episode_fast_weights, write_observation_event,
)
from dynareason.eval_metrics import core_parameter_sha256, tensor_dict_footprint


def _freeze_tensor_map(tensors):
    frozen = {}
    for key in sorted(tensors):
        val = tensors[key]
        if isinstance(val, torch.Tensor):
            frozen[key] = val.detach().requires_grad_(False)
        else:
            frozen[key] = val
    return MappingProxyType(frozen)


def _collect_tier1_tensors(ffn_weights, hyper_lora, skill_ops):
    tensors = {}
    if ffn_weights is not None:
        for k, v in ffn_weights.get("dynamic_weights", {}).items():
            tensors["ffn." + k] = v
    if hyper_lora is not None:
        for k, v in hyper_lora.get("dynamic_weights", {}).items():
            tensors["lora." + k] = v
    if skill_ops is not None:
        for k, v in skill_ops.get("dynamic_weights", {}).items():
            tensors["op." + k] = v
    return tensors


def make_tier0_frozen_core(core_params, fw_params=None, metadata=None):
    """Build an immutable Tier-0 Frozen Core descriptor locked by SHA-256."""
    all_params = dict(core_params)
    if fw_params:
        for k, v in fw_params.items():
            all_params["fw." + k] = v
    frozen_map = _freeze_tensor_map(all_params)
    frozen_fw = _freeze_tensor_map(fw_params) if fw_params else MappingProxyType({})
    sha = core_parameter_sha256(dict(frozen_map))
    fp = tensor_dict_footprint(dict(frozen_map))
    return MappingProxyType({
        "tier": 0,
        "params": frozen_map,
        "fw_params": frozen_fw,
        "core_sha256": sha,
        "optimizer_steps": 0,
        "footprint": MappingProxyType(fp),
        "metadata": MappingProxyType(dict(metadata or {})),
    })


def make_tier1_compiled_kb(kb_state, tier0, ffn_weights=None, hyper_lora=None,
                           skill_ops=None, version_tag="v1"):
    """Build a shared read-only Tier-1 Compiled KB Weight bundle bound to Tier-0."""
    if tier0["tier"] != 0 or tier0["optimizer_steps"] != 0:
        raise AssertionError("Tier-1 requires a valid frozen Tier-0 core")
    for name, bundle in (("ffn", ffn_weights), ("lora", hyper_lora), ("op", skill_ops)):
        if bundle is not None and bundle.get("optimizer_steps", 0) != 0:
            raise AssertionError("Tier-1 %s bundle violated optimizer_steps == 0" % name)
    t1_tensors = _collect_tier1_tensors(ffn_weights, hyper_lora, skill_ops)
    t1_sha = core_parameter_sha256(t1_tensors) if t1_tensors else "empty"
    t1_fp = tensor_dict_footprint(t1_tensors)
    return MappingProxyType({
        "tier": 1,
        "version_tag": str(version_tag),
        "bound_tier0_sha256": tier0["core_sha256"],
        "kb_records_hash": kb_state["records_hash"],
        "kb_revision": int(kb_state["revision"]),
        "tier1_sha256": t1_sha,
        "ffn_weights": MappingProxyType(dict(ffn_weights)) if ffn_weights is not None else None,
        "hyper_lora": MappingProxyType(dict(hyper_lora)) if hyper_lora is not None else None,
        "skill_ops": MappingProxyType(dict(skill_ops)) if skill_ops is not None else None,
        "footprint": MappingProxyType(t1_fp),
        "optimizer_steps": 0,
    })


def make_tier2_episode_state(episode_id, num_heads=4, d_k=16, d_v=16, device="cpu"):
    """Create a battle-scoped Tier-2 fast-weight container (read-only wrapper)."""
    ep = new_episode_fast_weights(num_heads=num_heads, d_k=d_k, d_v=d_v,
                                  device=device, episode_id=episode_id)
    return MappingProxyType(ep)


def make_three_tier_runtime(tier0, tier1, tier2=None, episode_id="ep-0",
                            num_heads=4, d_k=16, d_v=16, device="cpu"):
    """Assemble an immutable Three-Tier Runtime binding Tier-0, Tier-1, and Tier-2."""
    if tier0["tier"] != 0:
        raise ValueError("tier0 must have tier == 0")
    if tier1["tier"] != 1:
        raise ValueError("tier1 must have tier == 1")
    if tier1["bound_tier0_sha256"] != tier0["core_sha256"]:
        raise AssertionError("Tier-1 compiled KB is bound to a different Tier-0 core")
    ep = (
        make_tier2_episode_state(episode_id, num_heads, d_k, d_v, device)
        if tier2 is None else MappingProxyType(dict(tier2))
    )
    if ep["tier"] != 2:
        raise ValueError("tier2 must have tier == 2")
    return MappingProxyType({
        "tier0": tier0,
        "tier1": tier1,
        "tier2": ep,
        "optimizer_steps": 0,
    })


def step_tier2_kv(runtime, k, v, eta=1.0, decay=1.0, advance_turn=True):
    """Update ONLY Tier-2 with raw (k, v); Tier-0 and Tier-1 references are untouched."""
    ep_next = update_episode_fast_weights(
        dict(runtime["tier2"]), k, v, eta=eta, decay=decay, advance_turn=advance_turn,
    )
    return MappingProxyType({
        "tier0": runtime["tier0"],
        "tier1": runtime["tier1"],
        "tier2": MappingProxyType(ep_next),
        "optimizer_steps": 0,
    })


def step_tier2_observation(runtime, obs_vec, advance_turn=True):
    """Project obs_vec via frozen Tier-0 fw_params and write ONLY into Tier-2."""
    fw_params = runtime["tier0"]["fw_params"]
    if not fw_params:
        raise ValueError("tier0 has no fw_params configured for observation writes")
    ep_next = write_observation_event(
        dict(runtime["tier2"]), obs_vec, fw_params, advance_turn=advance_turn,
    )
    return MappingProxyType({
        "tier0": runtime["tier0"],
        "tier1": runtime["tier1"],
        "tier2": MappingProxyType(ep_next),
        "optimizer_steps": 0,
    })


def swap_tier1_kb_weights(runtime, new_tier1, reset_tier2=False, next_episode_id=None):
    """Atomically hot-swap Tier-1 KB version while keeping Tier-0 locked."""
    tier0 = runtime["tier0"]
    if new_tier1["tier"] != 1 or new_tier1["bound_tier0_sha256"] != tier0["core_sha256"]:
        raise AssertionError("new Tier-1 bundle is not bound to current frozen Tier-0 core")
    if core_parameter_sha256(dict(tier0["params"])) != tier0["core_sha256"]:
        raise AssertionError("Tier-0 core_sha256 mutated before Tier-1 swap")
    ep = (
        MappingProxyType(reset_episode_fast_weights(dict(runtime["tier2"]), next_episode_id))
        if reset_tier2 else runtime["tier2"]
    )
    return MappingProxyType({
        "tier0": tier0,
        "tier1": new_tier1,
        "tier2": ep,
        "optimizer_steps": 0,
    })


def reset_tier2_episode(runtime, next_episode_id=None):
    """Reset ONLY Tier-2 between battles, guaranteeing exact zero residual state."""
    ep_zero = reset_episode_fast_weights(dict(runtime["tier2"]), next_episode_id)
    return MappingProxyType({
        "tier0": runtime["tier0"],
        "tier1": runtime["tier1"],
        "tier2": MappingProxyType(ep_zero),
        "optimizer_steps": 0,
    })


def audit_three_tier_isolation(runtime, expected_tier0_sha=None, expected_tier1_sha=None):
    """Cryptographically verify zero writeback into Tier-0 and Tier-1."""
    t0, t1, t2 = runtime["tier0"], runtime["tier1"], runtime["tier2"]
    now_t0_sha = core_parameter_sha256(dict(t0["params"]))
    t1_tensors = _collect_tier1_tensors(t1["ffn_weights"], t1["hyper_lora"], t1["skill_ops"])
    now_t1_sha = core_parameter_sha256(t1_tensors) if t1_tensors else "empty"
    t0_ok = (now_t0_sha == t0["core_sha256"]) and (
        expected_tier0_sha is None or now_t0_sha == expected_tier0_sha
    )
    t1_ok = (now_t1_sha == t1["tier1_sha256"]) and (
        expected_tier1_sha is None or now_t1_sha == expected_tier1_sha
    )
    opt_ok = (
        t0["optimizer_steps"] == 0
        and t1["optimizer_steps"] == 0
        and runtime["optimizer_steps"] == 0
    )
    no_grad_ok = all(
        not v.requires_grad for v in t0["params"].values() if isinstance(v, torch.Tensor)
    )
    return {
        "passed": bool(t0_ok and t1_ok and opt_ok and no_grad_ok),
        "tier0_unchanged": bool(t0_ok),
        "tier1_unchanged": bool(t1_ok),
        "optimizer_steps_zero": bool(opt_ok),
        "tier0_requires_grad_false": bool(no_grad_ok),
        "tier0_sha256": now_t0_sha,
        "tier1_sha256": now_t1_sha,
        "tier2_turn": int(t2["turn"]),
        "tier2_events": int(t2["events_written"]),
        "tier2_norm": float(t2["S"].norm().item()),
        "tier2_bytes": int(t2["footprint_bytes"]),
    }
