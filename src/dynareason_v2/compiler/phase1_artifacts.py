"""Pure-functional Phase-1 H_phi + ORLM hook initialization, saving, and loading (0 class)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from dynareason_v2.compiler.hyper_compiler import compute_h_phi_sha256, init_hyper_compiler_params
from dynareason_v2.moe.hook_layer import init_hook_layer_params


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def init_svd_aligned_h_phi(
    embed_w_cpu: torch.Tensor,
    *,
    d_model: int,
    router_dim: int = 64,
    rank_rule: int = 8,
    fact_dim: int = 32,
    num_hook_layers: int = 4,
    hidden_dim: int = 512,
    val_scale: float = 36.0,
    seed: int = 2026,
    device: torch.device | str = "cuda:0",
) -> dict[str, torch.Tensor]:
    """Init H_phi with exact GELU signed-pair SVD alignment to frozen embed_tokens/lm_head."""
    h_phi = init_hyper_compiler_params(
        enc_dim=d_model, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule,
        fact_dim=fact_dim, num_hook_layers=num_hook_layers, hidden_dim=hidden_dim, seed=seed, device="cpu",
    )
    half = hidden_dim // 2
    g = torch.Generator(device="cpu").manual_seed(seed + 7)
    head_idx = torch.arange(min(16384, embed_w_cpu.shape[0]))
    rand_idx = torch.randperm(embed_w_cpu.shape[0], generator=g)[:8192]
    sample_idx = torch.unique(torch.cat([head_idx, rand_idx], dim=0))
    e_sub = F.normalize(embed_w_cpu[sample_idx].float(), dim=-1, eps=1e-8)
    _, _, vh = torch.linalg.svd(e_sub, full_matrices=False)
    basis = vh[:half].contiguous()  # [half, d_model]
    w1 = torch.zeros((hidden_dim, d_model + fact_dim), dtype=torch.float32)
    w1[:half, :d_model] = basis
    w1[half : 2 * half, :d_model] = -basis
    w2 = torch.zeros((d_model, hidden_dim), dtype=torch.float32)
    w2[:, :half] = basis.T * float(val_scale)
    w2[:, half : 2 * half] = -basis.T * float(val_scale)
    h_phi["fact_val_w1"] = w1
    h_phi["fact_val_b1"] = torch.zeros(hidden_dim, dtype=torch.float32)
    h_phi["fact_val_w2"] = w2
    return {k: v.to(device=device).detach().requires_grad_(True) for k, v in h_phi.items()}


def init_trainable_hooks(
    hook_layers: Sequence[int],
    *,
    d_model: int,
    router_dim: int = 64,
    fact_dim: int = 32,
    init_gamma: float = 0.85,
    seed: int = 2026,
    device: torch.device | str = "cuda:0",
) -> list[dict[str, Any]]:
    """Initialize trainable per-layer Ontology-MoE router + fact_query + gamma params."""
    out: list[dict[str, Any]] = []
    for hi, lid in enumerate(hook_layers):
        raw = init_hook_layer_params(
            d_model, router_dim, fact_dim, tier2_dim=16, seed=seed + lid * 13 + hi,
            init_gamma=float(init_gamma), init_tau_router=10.0, init_tau_fact=10.0, init_bias_fact=-2.0,
        )
        out.append({
            "router": {k: v.detach().to(device).requires_grad_(True) for k, v in raw["router"].items()},
            "fact_query": {k: v.detach().to(device).requires_grad_(True) for k, v in raw["fact_query"].items()},
            "gamma": raw["gamma"].detach().to(device).requires_grad_(True),
            "tier2_q": raw["tier2_q"].detach().to(device).requires_grad_(False),
            "tier2_out": raw["tier2_out"].detach().to(device).requires_grad_(False),
            "tier2_gamma": raw["tier2_gamma"].detach().to(device).requires_grad_(False),
        })
    return out


def collect_trainable_params(
    h_phi: Mapping[str, torch.Tensor],
    hooks: Sequence[Mapping[str, Any]],
) -> list[torch.Tensor]:
    params: list[torch.Tensor] = list(h_phi.values())
    for hp in hooks:
        params.extend(hp["router"].values())
        params.extend(hp["fact_query"].values())
        params.append(hp["gamma"])
    return params


def save_phase1_artifacts(
    out_dir: Path | str,
    h_phi: Mapping[str, torch.Tensor],
    hook_layers_params: Sequence[Mapping[str, Any]],
    *,
    hook_layers: Sequence[int],
    core_sha256: str,
    model_path: str,
    d_model: int,
    enc_dim: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    hidden_dim: int,
    abstain_threshold: float,
    backbone_param_estimate: int,
    train_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Save h_phi_phase1.safetensors, ORLM-native hooks_phase1.safetensors, and compiler_manifest.json."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    h_phi_path = odir / "h_phi_phase1.safetensors"
    hooks_path = odir / "hooks_phase1.safetensors"
    manifest_path = odir / "compiler_manifest.json"

    h_phi_cpu = {k: v.detach().cpu().float().contiguous() for k, v in h_phi.items()}
    h_phi_sha = compute_h_phi_sha256(h_phi_cpu)
    hook_layers_str = ",".join(str(int(x)) for x in hook_layers)
    common_meta = {
        "compatible_core_sha256": str(core_sha256),
        "d_model": str(int(d_model)),
        "enc_dim": str(int(enc_dim)),
        "router_dim": str(int(router_dim)),
        "rank_rule": str(int(rank_rule)),
        "fact_dim": str(int(fact_dim)),
        "hidden_dim": str(int(hidden_dim)),
        "hook_layers": hook_layers_str,
        "abstain_threshold": f"{float(abstain_threshold):.6f}",
        "h_phi_sha256": h_phi_sha,
    }
    save_file(h_phi_cpu, str(h_phi_path), metadata=common_meta)

    hook_tensors: dict[str, torch.Tensor] = {}
    for lid, hp in zip(hook_layers, hook_layers_params):
        p = f"hook.{int(lid)}"
        for rk in ("q_proj", "null_key", "log_tau", "null_bias"):
            hook_tensors[f"{p}.router.{rk}"] = hp["router"][rk].detach().cpu().float().contiguous()
        for fk in ("q_subj", "q_rel", "log_tau", "bias"):
            hook_tensors[f"{p}.fact_query.{fk}"] = hp["fact_query"][fk].detach().cpu().float().contiguous()
        hook_tensors[f"{p}.gamma"] = hp["gamma"].detach().cpu().float().contiguous()
    save_file(hook_tensors, str(hooks_path), metadata=common_meta)

    trainable_params = sum(t.numel() for t in h_phi_cpu.values()) + sum(t.numel() for t in hook_tensors.values())
    param_ratio = trainable_params / float(max(backbone_param_estimate, 1))
    manifest = {
        "schema_version": "dynareason-phase1-compiler-v1",
        "compatible_core_sha256": str(core_sha256),
        "frozen_backbone_path": str(model_path),
        "hook_layers": [int(x) for x in hook_layers],
        "d_model": int(d_model),
        "enc_dim": int(enc_dim),
        "router_dim": int(router_dim),
        "rank_rule": int(rank_rule),
        "fact_dim": int(fact_dim),
        "hidden_dim": int(hidden_dim),
        "abstain_threshold": float(abstain_threshold),
        "trainable_params": int(trainable_params),
        "backbone_param_estimate": int(backbone_param_estimate),
        "trainable_param_ratio": round(param_ratio, 6),
        "h_phi_file": h_phi_path.name,
        "h_phi_sha256": h_phi_sha,
        "h_phi_file_sha256": _sha256_file(h_phi_path),
        "hooks_file": hooks_path.name,
        "hooks_file_sha256": _sha256_file(hooks_path),
        "train_summary": dict(train_summary),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load_phase1_artifacts(
    artifact_dir: Path | str,
    *,
    device: torch.device | str = "cuda:0",
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]], dict[str, Any]]:
    """Load saved Phase-1 H_phi, ORLM-compatible hook params, and manifest."""
    adir = Path(artifact_dir)
    manifest = json.loads((adir / "compiler_manifest.json").read_text(encoding="utf-8"))
    h_phi_raw = load_file(str(adir / manifest["h_phi_file"]))
    hooks_raw = load_file(str(adir / manifest["hooks_file"]))
    h_phi = {k: v.to(device=device, dtype=torch.float32) for k, v in h_phi_raw.items()}
    hook_layers = [int(x) for x in manifest["hook_layers"]]
    hooks: list[dict[str, Any]] = []
    for lid in hook_layers:
        p = f"hook.{lid}"
        hooks.append({
            "router": {rk: hooks_raw[f"{p}.router.{rk}"].to(device=device, dtype=torch.float32) for rk in ("q_proj", "null_key", "log_tau", "null_bias")},
            "fact_query": {fk: hooks_raw[f"{p}.fact_query.{fk}"].to(device=device, dtype=torch.float32) for fk in ("q_subj", "q_rel", "log_tau", "bias")},
            "gamma": hooks_raw[f"{p}.gamma"].to(device=device, dtype=torch.float32),
            "tier2_q": torch.zeros((1, int(manifest["d_model"])), device=device),
            "tier2_out": torch.zeros((int(manifest["d_model"]), 1), device=device),
            "tier2_gamma": torch.tensor(0.0, device=device),
        })
    return h_phi, hooks, manifest


_TARGET_FACT_PREDS = {"attr:quota", "syn_emits_to", "attr:mode", "attr:route"}


def find_target_fact_index(shards: Sequence[Mapping[str, Any]], target_eid: str | None) -> tuple[int, int] | None:
    """Locate (shard_idx, triple_idx) for the episode's target entity & predicate."""
    if not target_eid:
        return None
    for si, sh in enumerate(shards):
        for ti, tr in enumerate(sh.get("fact_triples", ())):
            if str(tr.get("subj")) == target_eid and str(tr.get("pred")) in _TARGET_FACT_PREDS:
                return si, ti
    return None


def encode_episode_shards(
    shards: Sequence[Mapping[str, Any]],
    *,
    enc_dim: int,
    router_dim: int,
    fact_dim: int,
    embed_fn: Any,
    device: torch.device,
) -> list[tuple[str, str, dict[str, torch.Tensor]]]:
    """Pre-encode all ExpertShardSpec items in an episode once for fast training/eval."""
    from dynareason_v2.compiler.shard_encoder import encode_shard_features

    return [
        (
            str(s["shard_id"]),
            str(s["shard_sha256"]),
            encode_shard_features(
                s, enc_dim=enc_dim, router_dim=router_dim, fact_dim=fact_dim, embed_text_fn=embed_fn, device=device
            ),
        )
        for s in shards
    ]


def compile_preencoded_bank(
    pre_shards: Sequence[tuple[str, str, Mapping[str, torch.Tensor]]],
    h_phi: Mapping[str, torch.Tensor],
    *,
    num_hook_layers: int,
    d_model: int,
    router_dim: int,
    rank_rule: int,
    fact_dim: int,
    device: torch.device,
    differentiable: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compile pre-encoded shard features via H_phi and pack into an O(K) forward bank."""
    from dynareason_v2.compiler.hyper_compiler import compile_shard_from_features
    from dynareason_v2.moe.hook_layer import pack_bank_for_forward

    compiled = [
        compile_shard_from_features(
            sid, ssha, ft, h_phi,
            num_hook_layers=num_hook_layers, d_model=d_model, router_dim=router_dim,
            rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype="F32", differentiable=differentiable,
        )
        for sid, ssha, ft in pre_shards
    ]
    return pack_bank_for_forward(compiled, device=device), compiled


def estimate_backbone_params(model_dir: Path) -> int:
    total_bytes = sum(p.stat().st_size for p in model_dir.glob("*.safetensors"))
    return max(1, total_bytes // 2)


def verify_orlm_cuda_parity(
    orlm_bin: str,
    artifact_dir: Path,
    manifest: Mapping[str, Any],
    h_phi: Mapping[str, torch.Tensor],
    hooks: Sequence[Mapping[str, Any]],
    sample_snap: Mapping[str, Any],
    embed_fn: Any,
    gpu_id: int = 0,
) -> dict[str, Any]:
    """Compile sample snapshot into .dkw v2 and verify ORLM CUDA onto-parity vs PyTorch."""
    import subprocess
    import tempfile
    import numpy as np
    from dynareason_v2.compiler.incremental_compile import compile_full_dkw
    from dynareason_v2.moe.hook_layer import forward_ontology_moe_hook, pack_bank_for_forward

    if not Path(orlm_bin).exists():
        return {"ran": False, "passed": False, "reason": f"orlm binary missing: {orlm_bin}"}
    d_model = int(manifest["d_model"])
    hook_layers = [int(x) for x in manifest["hook_layers"]]
    full = compile_full_dkw(
        sample_snap, h_phi, compatible_core_sha256=str(manifest["compatible_core_sha256"]),
        hook_layers=hook_layers, d_model=d_model, router_dim=int(manifest["router_dim"]),
        rank_rule=int(manifest["rank_rule"]), fact_dim=int(manifest["fact_dim"]),
        enc_dim=int(manifest["enc_dim"]), weight_dtype="BF16", buckets_per_group=2,
        embed_text_fn=embed_fn, kb_version="phase1-parity",
    )
    with tempfile.TemporaryDirectory(prefix="dr_phase1_parity_") as td:
        tdir = Path(td)
        dkw_p, h_in_p, out_p = tdir / "unseen.dkw", tdir / "h_in.f32", tdir / "out.f32"
        dkw_p.write_bytes(full["raw_bytes"])
        h_in = torch.randn((4, d_model), generator=torch.Generator().manual_seed(77), dtype=torch.float32)
        h_in.numpy().tofile(h_in_p)
        proc = subprocess.run(
            [
                orlm_bin, "onto-parity", "--gpu", str(gpu_id),
                "--dynareason-hooks", str(artifact_dir / manifest["hooks_file"]),
                "--dynareason-dkw", str(dkw_p), "--dynareason-h-in", str(h_in_p), "--dynareason-out", str(out_p),
                "--dynareason-layer", str(hook_layers[-1]), "--dynareason-top-k", "2",
                "--dynareason-abstain", str(manifest["abstain_threshold"]),
            ],
            capture_output=True, text=True, check=True,
        )
        orlm_delta = torch.from_numpy(np.fromfile(out_p, dtype=np.float32).reshape(4, d_model))

    bank = pack_bank_for_forward(full["bundle"], device="cpu")
    hook_cpu = {
        "router": {k: v.detach().cpu() for k, v in hooks[-1]["router"].items()},
        "fact_query": {k: v.detach().cpu() for k, v in hooks[-1]["fact_query"].items()},
        "gamma": hooks[-1]["gamma"].detach().cpu(),
        "tier2_q": hooks[-1]["tier2_q"].detach().cpu(),
        "tier2_out": hooks[-1]["tier2_out"].detach().cpu(),
        "tier2_gamma": hooks[-1]["tier2_gamma"].detach().cpu(),
    }
    pt_out, _ = forward_ontology_moe_hook(
        h_in, torch.zeros_like(h_in), hook_cpu, bank, layer_idx=len(hook_layers) - 1, top_k=2,
        abstain_threshold=float(manifest["abstain_threshold"]),
    )
    max_abs = float((orlm_delta - (pt_out - h_in)).abs().max().item())
    return {
        "ran": True, "passed": max_abs < 1e-3, "max_abs": round(max_abs, 7),
        "dkw_bytes": len(full["raw_bytes"]), "compiled_shards": int(full["compiled_shard_count"]),
        "optimizer_steps": int(full["optimizer_steps"]), "orlm_stdout": proc.stdout.strip()[-200:],
    }
