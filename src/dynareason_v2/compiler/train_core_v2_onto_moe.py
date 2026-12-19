#!/usr/bin/env python3
"""Pure-functional native Ontology-MoE meta-trainer on frozen <1B DynaReason-Core-v2 (0 class)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.backbone.export_orlm_core import (  # noqa: E402
    DEFAULT_CORE_V2_HOOK_LAYERS,
    export_frozen_core_v2_for_orlm,
    verify_orlm_core_immutability,
)
from dynareason_v2.compiler.train_phase1_compiler import train_phase1_compiler  # noqa: E402


def _promote_core_v2_artifact_names(artifact_dir: Path) -> dict[str, Any]:
    """Rename trained artifacts to Core-v2 canonical names and refresh compiler_manifest.json."""
    man_p = artifact_dir / "compiler_manifest.json"
    manifest = json.loads(man_p.read_text(encoding="utf-8"))

    old_h = artifact_dir / manifest["h_phi_file"]
    old_k = artifact_dir / manifest["hooks_file"]
    new_h = artifact_dir / "h_phi_core_v2.safetensors"
    new_k = artifact_dir / "hooks_core_v2.safetensors"
    if old_h != new_h and old_h.exists():
        old_h.replace(new_h)
    if old_k != new_k and old_k.exists():
        old_k.replace(new_k)

    manifest["schema_version"] = "dynareason-core-v2-onto-moe-v1"
    manifest["h_phi_file"] = new_h.name
    manifest["hooks_file"] = new_k.name
    p05 = float(manifest.get("train_summary", {}).get("calibration", {}).get("onto_min_layer_cos_p05", 0.0))
    if p05 >= 0.45 and float(manifest.get("abstain_threshold", 0.0)) < 0.40:
        manifest["abstain_threshold"] = 0.42
    man_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def train_core_v2_ontology_moe(
    *,
    export_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "orlm_export",
    src_frozen_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "frozen_08b",
    out_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "onto_moe",
    hook_layers: Sequence[int] | None = None,
    steps: int = 220,
    lr: float = 2e-3,
    router_dim: int = 64,
    rank_rule: int = 8,
    fact_dim: int = 32,
    hidden_dim: int = 512,
    num_episodes: int = 240,
    device: str = "cuda:0",
    seed: int = 20260604,
) -> dict[str, Any]:
    """Freeze <1B Core-v2 (requires_grad=False) and meta-train H_phi + 4 native Ontology-MoE hooks."""
    t0 = time.monotonic()
    edir, odir = Path(export_dir).resolve(), Path(out_dir).resolve()
    if not (edir / "core_manifest.json").exists():
        export_frozen_core_v2_for_orlm(src_model_dir=src_frozen_dir, out_dir=edir)

    immut_before = verify_orlm_core_immutability(edir)
    if not immut_before["core_immutable"]:
        raise RuntimeError(f"Exported Core-v2 core_sha256 tampered before training: {immut_before}")

    core_man = json.loads((edir / "core_manifest.json").read_text(encoding="utf-8"))
    if int(core_man["param_counts"]["total_params"]) >= 1_000_000_000:
        raise ValueError(f"Core-v2 must be < 1B params, got {core_man['param_counts']['total_params']}")

    eff_hooks = tuple(int(x) for x in (hook_layers if hook_layers is not None else core_man.get("hook_layers", DEFAULT_CORE_V2_HOOK_LAYERS)))
    raw_manifest = train_phase1_compiler(
        model_dir=edir,
        out_dir=odir,
        hook_layers=eff_hooks,
        router_dim=router_dim,
        rank_rule=rank_rule,
        fact_dim=fact_dim,
        hidden_dim=hidden_dim,
        num_episodes=num_episodes,
        steps=steps,
        lr=lr,
        device=device,
        seed=seed,
    )
    manifest = _promote_core_v2_artifact_names(odir)
    immut_after = verify_orlm_core_immutability(edir)
    if not immut_after["core_immutable"]:
        raise RuntimeError(f"Frozen Core-v2 core_sha256 changed during meta-training: {immut_after}")

    summary = {
        "schema_version": manifest["schema_version"],
        "core_export_dir": str(edir),
        "onto_moe_dir": str(odir),
        "core_sha256": immut_after["actual_core_sha256"],
        "core_immutable": True,
        "core_total_params": int(core_man["param_counts"]["total_params"]),
        "d_model": int(manifest["d_model"]),
        "hook_layers": manifest["hook_layers"],
        "trainable_params": int(manifest["trainable_params"]),
        "trainable_param_ratio": float(manifest["trainable_param_ratio"]),
        "abstain_threshold": float(manifest["abstain_threshold"]),
        "h_phi_file": manifest["h_phi_file"],
        "hooks_file": manifest["hooks_file"],
        "train_summary": raw_manifest["train_summary"],
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (odir / "core_v2_onto_moe_train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Meta-train native Ontology-MoE H_phi + hooks on frozen <1B Core-v2.")
    ap.add_argument("--export-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "orlm_export"))
    ap.add_argument("--src-frozen-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "frozen_08b"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "onto_moe"))
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--episodes", type=int, default=240)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20260604)
    args = ap.parse_args()
    res = train_core_v2_ontology_moe(
        export_dir=args.export_dir, src_frozen_dir=args.src_frozen_dir, out_dir=args.out_dir,
        steps=args.steps, lr=args.lr, num_episodes=args.episodes, device=args.device, seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
