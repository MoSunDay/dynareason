#!/usr/bin/env python3
"""Pure-functional Stage-3 Core-v3 pre-freeze joint alignment, ORLM export, and Ontology-MoE trainer (0 class)."""

from __future__ import annotations

import argparse
import gc
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from safetensors.torch import load_file, save_file

from dynareason_v2.backbone.core_v3_loop import count_core_v3_params, init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.core_v3_orlm import export_core_v3_to_orlm_dir
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3, state_sha256_fast
from dynareason_v2.backbone.export_orlm_core import verify_orlm_core_immutability
from dynareason_v2.compiler.seq_hyper_eval import run_seq_hyper_compiler_experiment
from dynareason_v2.compiler.stage3_core_v3_joint import run_stage3_prefreeze_diloco_joint
from dynareason_v2.compiler.train_phase1_compiler import train_phase1_compiler

REPO_ROOT = Path(__file__).resolve().parents[3]
CORE_V3_FAST_HOOK_LAYERS: tuple[int, ...] = (12, 13, 14, 15)


def export_frozen_core_v3_for_orlm(
    *,
    source_ckpt: Path | str = REPO_ROOT / "artifacts/core_v3/stage3_aligned_350m/latest.pt",
    tokenizer_dir: Path | str = REPO_ROOT / "artifacts/core_v3/open_qwen_shards",
    out_dir: Path | str = REPO_ROOT / "artifacts/core_v3/orlm_export",
    tier: str = "fast",
    hook_layers: Sequence[int] = CORE_V3_FAST_HOOK_LAYERS,
) -> dict[str, Any]:
    """Freeze from-scratch Stage-3 aligned Core-v3 weights into ORLM directory with sealed core_manifest.json."""
    ckpt_p, odir = Path(source_ckpt).resolve(), Path(out_dir).resolve()
    ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("model_state"))
    meta = ckpt.get("meta", {})
    cfg = make_core_v3_config(tier, vision_enabled=False)
    params = init_core_v3_params(cfg, seed=0, dtype=torch.float32)
    apply_flat_state_to_core_v3(params, state)

    exp = export_core_v3_to_orlm_dir(params, cfg, odir, tokenizer_dir=tokenizer_dir, dtype=torch.bfloat16)
    pcounts = count_core_v3_params(cfg)
    manifest = {
        "schema_version": "dynareason-core-v3-orlm-frozen-v1",
        "tier": tier,
        "arch_name": cfg["arch_name"],
        "export_dir": str(odir),
        "core_sha256": exp["core_sha256"],
        "num_tensors": int(exp["num_tensors"]),
        "d_model": int(cfg["hidden_size"]),
        "vocab_size": int(cfg["vocab_size"]),
        "num_hidden_layers": int(cfg["num_hidden_layers"]),
        "hook_layers": [int(x) for x in hook_layers],
        "vision_enabled": False,
        "external_weights_loaded": False,
        "param_counts": {
            "total_params": int(pcounts["text_backbone_params"]),
            **pcounts,
        },
        "source_ckpt": str(ckpt_p),
        "source_state_sha256": state_sha256_fast(state)[:16],
        "stage3_prefreeze_meta": meta,
    }
    (odir / "core_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    immut = verify_orlm_core_immutability(odir)
    if not immut["core_immutable"]:
        raise RuntimeError(f"Frozen Core-v3 manifest verification failed: {immut}")
    return manifest


def _average_safetensors_dicts(dicts: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Zero-NCCL Host-RAM FP32 outer average across domain-subgraph shard worker states."""
    keys = list(dicts[0].keys())
    n = float(len(dicts))
    merged: dict[str, torch.Tensor] = {}
    for k in keys:
        acc = torch.zeros_like(dicts[0][k], dtype=torch.float32, device="cpu")
        for d in dicts:
            acc.add_(d[k].detach().cpu().float())
        acc.div_(n)
        merged[k] = acc.to(dtype=dicts[0][k].dtype).contiguous()
    return merged


def _promote_core_v3_artifact_names(onto_dir: Path) -> dict[str, Any]:
    man_p = onto_dir / "compiler_manifest.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    old_h, old_k = onto_dir / manifest["h_phi_file"], onto_dir / manifest["hooks_file"]
    new_h, new_k = onto_dir / "h_phi_core_v3.safetensors", onto_dir / "hooks_core_v3.safetensors"
    if old_h != new_h and old_h.exists():
        old_h.replace(new_h)
    if old_k != new_k and old_k.exists():
        old_k.replace(new_k)
    manifest["schema_version"] = "dynareason-core-v3-onto-moe-v1"
    manifest["h_phi_file"] = new_h.name
    manifest["hooks_file"] = new_k.name
    cal = manifest.get("train_summary", {}).get("calibration", {})
    o_min = float(cal.get("onto_min_layer_cos_min", 0.0))
    a_max = float(cal.get("abs_all_tok_cos_max", 0.0))
    if o_min > a_max + 0.10:
        manifest["abstain_threshold"] = round(max(a_max + 0.08, min(0.32, 0.5 * (o_min + a_max))), 4)
    man_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def train_core_v3_stage3_onto_moe(
    *,
    stage2_ckpt: Path | str = REPO_ROOT / "artifacts/core_v3/stage2_sft_350m/latest.pt",
    stage3_ckpt: Path | str = REPO_ROOT / "artifacts/core_v3/stage3_aligned_350m/latest.pt",
    tokenizer_dir: Path | str = REPO_ROOT / "artifacts/core_v3/open_qwen_shards",
    export_dir: Path | str = REPO_ROOT / "artifacts/core_v3/orlm_export",
    onto_dir: Path | str = REPO_ROOT / "artifacts/core_v3/onto_moe",
    hook_layers: Sequence[int] = CORE_V3_FAST_HOOK_LAYERS,
    num_domain_shards: int = 3,
    prefreeze_worker_steps: int = 80,
    shard_steps: int = 80,
    joint_steps: int = 260,
    seq_steps: int = 260,
    router_dim: int = 64,
    rank_rule: int = 8,
    fact_dim: int = 32,
    hidden_dim: int = 2048,
    skip_prefreeze: bool = False,
    tier: str = "fast",
    device: str = "cuda:0",
    seed: int = 20261003,
) -> dict[str, Any]:
    """Run Stage-3 pre-freeze DiLoCo alignment, lock frozen Core-v3 ORLM export, and train Ontology-MoE + seq H_phi."""
    t0 = time.monotonic()
    edir, odir = Path(export_dir).resolve(), Path(onto_dir).resolve()
    odir.mkdir(parents=True, exist_ok=True)
    eff_hooks = tuple(int(x) for x in hook_layers)

    # 0) Stage-3 pre-freeze vocab isotropy + 3-shard domain-subgraph zero-NCCL DiLoCo alignment
    prefreeze_meta: dict[str, Any] = {}
    if not skip_prefreeze:
        prefreeze_meta = run_stage3_prefreeze_diloco_joint(
            stage2_ckpt=stage2_ckpt, tokenizer_dir=tokenizer_dir, out_ckpt=stage3_ckpt,
            hook_layers=eff_hooks, num_shards=num_domain_shards, worker_steps=prefreeze_worker_steps,
            device=device, seed=seed,
        )
    freeze_src = Path(stage3_ckpt).resolve() if Path(stage3_ckpt).exists() else Path(stage2_ckpt).resolve()

    # 1) Permanently freeze Core-v3 into ORLM export directory & lock core_v3_sha256
    core_man = export_frozen_core_v3_for_orlm(
        source_ckpt=freeze_src, tokenizer_dir=tokenizer_dir, out_dir=edir, tier=tier, hook_layers=eff_hooks,
    )
    immut_pre = verify_orlm_core_immutability(edir)
    if not immut_pre["core_immutable"]:
        raise RuntimeError(f"Core-v3 immutability failed pre-training: {immut_pre}")

    # 2) 3-shard zero-NCCL domain-subgraph DiLoCo H_phi pre-alignment on permanently frozen Core-v3
    shard_summaries: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="core_v3_s3_shards_") as td:
        tdir = Path(td)
        h_dicts, k_dicts = [], []
        for sid in range(num_domain_shards):
            sdir = tdir / f"shard_{sid}"
            s_man = train_phase1_compiler(
                model_dir=edir, out_dir=sdir, hook_layers=eff_hooks,
                router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, hidden_dim=hidden_dim,
                num_episodes=100, steps=shard_steps, lr=2e-3, auto_scale_val=True,
                device=device, seed=seed + sid * 1009,
            )
            h_dicts.append(load_file(str(sdir / s_man["h_phi_file"])))
            k_dicts.append(load_file(str(sdir / s_man["hooks_file"])))
            shard_summaries.append({
                "shard_id": sid, "steps": shard_steps,
                "last_loss": s_man["train_summary"].get("last_loss"),
                "abstain_threshold": s_man.get("abstain_threshold"),
            })
        save_file(_average_safetensors_dicts(h_dicts), str(odir / "diloco_3shard_merged_h_phi.safetensors"))
        save_file(_average_safetensors_dicts(k_dicts), str(odir / "diloco_3shard_merged_hooks.safetensors"))
        del h_dicts, k_dicts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 3) Full ORLM-native 4-layer H_phi + hooks meta-training & calibration (full-rank d_model=1024 SVD basis)
    raw_man = train_phase1_compiler(
        model_dir=edir, out_dir=odir, hook_layers=eff_hooks,
        router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, hidden_dim=hidden_dim,
        num_episodes=260, steps=joint_steps, lr=2e-3, auto_scale_val=True,
        device=device, seed=seed + 77,
    )
    manifest = _promote_core_v3_artifact_names(odir)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4) Native sequence-level card-free multi-token H_phi training & .dkwp v2 flip evaluation
    seq_rep = run_seq_hyper_compiler_experiment(
        model_dir=edir, report_path=odir / "seq_eval_core_v3.json", hook_layers=eff_hooks,
        save_artifact_path=odir / "seq_h_phi_core_v3.pt", steps=seq_steps, lr=4e-2,
        device=device, seed=seed + 333,
    )

    immut_post = verify_orlm_core_immutability(edir)
    if not immut_post["core_immutable"]:
        raise RuntimeError(f"Frozen Core-v3 core_sha256 changed during Stage-3: {immut_post}")

    summary = {
        "ok": bool(immut_post["core_immutable"]) and float(seq_rep["card_free_multitoken_exact_acc"]) >= 0.90,
        "schema_version": manifest["schema_version"],
        "core_export_dir": str(edir), "onto_moe_dir": str(odir),
        "core_sha256": immut_post["actual_core_sha256"], "core_immutable": True,
        "core_total_params": int(core_man["param_counts"]["total_params"]),
        "d_model": int(manifest["d_model"]), "hook_layers": manifest["hook_layers"],
        "trainable_params": int(manifest["trainable_params"]),
        "abstain_threshold": float(manifest["abstain_threshold"]),
        "h_phi_file": manifest["h_phi_file"], "hooks_file": manifest["hooks_file"],
        "prefreeze_stage3_joint": prefreeze_meta,
        "diloco_3shard_pretrain": shard_summaries,
        "orlm_native_train_summary": raw_man["train_summary"],
        "seq_card_free_eval": {
            "card_free_multitoken_exact_acc": seq_rep["card_free_multitoken_exact_acc"],
            "world_a_exact_acc": seq_rep["world_a_exact_acc"],
            "world_b_dkwp_flip_exact_acc": seq_rep["world_b_dkwp_flip_exact_acc"],
            "eval_unseen_router_top1_acc": seq_rep["eval_unseen_router_top1_acc"],
            "unmounted_baseline_acc": seq_rep["unmounted_baseline_acc"],
            "unrelated_top1_drift_rate": seq_rep["unrelated_top1_drift_rate"],
            "fm1_router_max_cos": seq_rep["fm1_router_max_cos"],
            "optimizer_steps": seq_rep["optimizer_steps_on_compile_and_reload"],
            "report_path": str(odir / "seq_eval_core_v3.json"),
            "artifact_path": str(odir / "seq_h_phi_core_v3.pt"),
        },
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (odir / "core_v3_onto_moe_train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-3 Core-v3 pre-freeze alignment, ORLM export, and Ontology-MoE training.")
    ap.add_argument("--stage2-ckpt", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage2_sft_350m/latest.pt")
    ap.add_argument("--stage3-ckpt", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage3_aligned_350m/latest.pt")
    ap.add_argument("--tokenizer-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/open_qwen_shards")
    ap.add_argument("--export-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/orlm_export")
    ap.add_argument("--onto-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/onto_moe")
    ap.add_argument("--prefreeze-steps", type=int, default=80)
    ap.add_argument("--shard-steps", type=int, default=80)
    ap.add_argument("--joint-steps", type=int, default=260)
    ap.add_argument("--seq-steps", type=int, default=260)
    ap.add_argument("--skip-prefreeze", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    rep = train_core_v3_stage3_onto_moe(
        stage2_ckpt=args.stage2_ckpt, stage3_ckpt=args.stage3_ckpt, tokenizer_dir=args.tokenizer_dir,
        export_dir=args.export_dir, onto_dir=args.onto_dir, prefreeze_worker_steps=args.prefreeze_steps,
        shard_steps=args.shard_steps, joint_steps=args.joint_steps, seq_steps=args.seq_steps,
        skip_prefreeze=args.skip_prefreeze, device=args.device,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
