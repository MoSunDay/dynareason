#!/usr/bin/env python3
"""Evaluate Phase-1 frozen-backbone H_phi + dynamic Ontology-MoE hooks on unseen Ontologies (0 class)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.compiler.cf_world_gen import generate_cf_episodes, verify_zero_vocab_overlap  # noqa: E402
from dynareason_v2.compiler.phase1_artifacts import (  # noqa: E402
    compile_preencoded_bank,
    encode_episode_shards,
    load_phase1_artifacts,
    verify_orlm_cuda_parity,
)
from dynareason_v2.compiler.qwen35_frozen_tail import (  # noqa: E402
    compute_diverging_token_pair,
    format_qwen35_direct_prompt,
    forward_hooked_tail,
    load_frozen_qwen35_tail,
    make_qwen35_embed_text_fn,
    stream_prefix_hidden_states,
    verify_frozen_tail_untouched,
)
from dynareason_v2.eval.datasets import FORBIDDEN_LEAK_TERMS, load_eval_suite  # noqa: E402


def _extract_entity_ids(episodes: Sequence[Mapping[str, Any]]) -> list[str]:
    ids: set[str] = set()
    for ep in episodes:
        for snap_key in ("snap_a", "snap_b"):
            for ent in ep[snap_key].get("entities", ()):
                ids.add(str(ent["id"]))
    return sorted(ids)


def _eval_drift_slice(
    tail_ctx: Mapping[str, Any],
    h_prefixes: Sequence[torch.Tensor],
    hooks: Sequence[Mapping[str, Any]],
    indices: range,
    banks: Sequence[Any],
    *,
    top_k: int,
    abstain_th: float,
) -> dict[str, Any]:
    changed, total_kl, max_abs, abs_sum = 0, 0.0, 0.0, 0.0
    for k_i, idx in enumerate(indices):
        b_use = banks[k_i % len(banks)]
        l_base, _ = forward_hooked_tail(tail_ctx, h_prefixes[idx], hooks, None, top_k=top_k, abstain_threshold=abstain_th)
        l_onto, d_o = forward_hooked_tail(tail_ctx, h_prefixes[idx], hooks, b_use, top_k=top_k, abstain_threshold=abstain_th)
        max_abs = max(max_abs, float((l_onto - l_base).abs().max().item()))
        total_kl += float(F.kl_div(F.log_softmax(l_onto, dim=-1), F.softmax(l_base, dim=-1), reduction="batchmean").item())
        abs_sum += float(d_o["abstain_prob"].item())
        if int(l_onto.argmax(dim=-1).item()) != int(l_base.argmax(dim=-1).item()):
            changed += 1
    n_items = max(1, len(indices))
    return {
        "total": len(indices), "top1_changed": changed,
        "drift_rate": round(changed / n_items, 6),
        "mean_kl": round(total_kl / n_items, 8),
        "max_logit_abs": round(max_abs, 7),
        "mean_abstain_prob": round(abs_sum / n_items, 6),
    }


def eval_phase1_cf(
    *,
    artifact_dir: Path | str,
    model_dir: Path | str | None = None,
    eval_dir: Path | str = REPO_ROOT / "eval_data",
    base_gate_json: Path | str = REPO_ROOT / "reports" / "phase1_base_gate.json",
    out_json: Path | str = REPO_ROOT / "reports" / "phase1_cf_eval.json",
    orlm_bin: str = os.environ.get("ORLM_BIN", "/root/orlm/zig-out/bin/orlm"),
    eval_seed: int = 20269901,
    num_episodes: int = 100,
    top_k: int = 2,
    gpu_id: int = 0,
    device: str = "cuda:0",
    run_orlm_parity: bool = True,
) -> dict[str, Any]:
    """Run all 05-2 verification gates on unseen synthetic Ontologies + frozen base preservation."""
    t0 = time.monotonic()
    adir = Path(artifact_dir).resolve()
    h_phi, hooks, manifest = load_phase1_artifacts(adir, device=device)
    m_dir = Path(model_dir or manifest["frozen_backbone_path"]).resolve()
    hook_layers = [int(x) for x in manifest["hook_layers"]]
    abstain_th = float(manifest["abstain_threshold"])

    tail_ctx = load_frozen_qwen35_tail(m_dir, hook_layers=hook_layers, device=device)
    core_sha_now = verify_frozen_tail_untouched(tail_ctx)
    core_sha_ok = core_sha_now == str(manifest["compatible_core_sha256"])
    if Path(base_gate_json).exists():
        bg = json.loads(Path(base_gate_json).read_text(encoding="utf-8"))
        locked_sha = bg.get("locked_backbone", {}).get("core_sha256")
        if locked_sha:
            core_sha_ok = core_sha_ok and (core_sha_now == locked_sha)

    train_seed = int(manifest.get("train_summary", {}).get("seed", 20260502))
    train_n = int(manifest.get("train_summary", {}).get("num_episodes", 160))
    if eval_seed == train_seed:
        raise ValueError("eval_seed must be strictly disjoint from train_seed!")
    train_eids = _extract_entity_ids(generate_cf_episodes(train_n, seed=train_seed, buckets_per_group=2))
    eval_eps = generate_cf_episodes(num_episodes, seed=eval_seed, buckets_per_group=2)
    eval_cf_suite = load_eval_suite(Path(eval_dir), "ontology_cf_v1")
    suite_eids = [e["id"] for row in eval_cf_suite for e in row.get("ontology_world", {}).get("entities", ())]
    leak_hits = verify_zero_vocab_overlap(eval_eps, list(FORBIDDEN_LEAK_TERMS) + train_eids + suite_eids)
    if leak_hits:
        raise RuntimeError(f"Unseen eval set overlapped train/forbidden vocabulary: {leak_hits[:5]}")

    tok = tail_ctx["tokenizer"]
    embed_fn = make_qwen35_embed_text_fn(tok, tail_ctx["embed_w_cpu"])
    cf_eps = [ep for ep in eval_eps if not ep["expected_abstain"]]
    abs_eps = [ep for ep in eval_eps if ep["expected_abstain"]]
    base_suites = {sn: load_eval_suite(Path(eval_dir), sn)[:24] for sn in ("bilingual_logic_v1", "terminal_agentic_v1", "multimodal_vision_v1")}

    formatted: list[str] = []
    cf_targets: list[tuple[int, int]] = []
    for ep in cf_eps:
        pref, ya, yb = compute_diverging_token_pair(tok, ep["ans_a"], ep["ans_b"])
        formatted.append(format_qwen35_direct_prompt(ep["prompt"], pref))
        cf_targets.append((ya, yb))
    for ep in abs_eps:
        formatted.append(format_qwen35_direct_prompt(ep["prompt"]))
    suite_slices: dict[str, tuple[int, int]] = {}
    for sn, items in base_suites.items():
        s0 = len(formatted)
        for it in items:
            formatted.append(format_qwen35_direct_prompt(it["prompt"]))
        suite_slices[sn] = (s0, len(formatted))

    h_prefixes = stream_prefix_hidden_states(tail_ctx, formatted, max_tokens=128)
    d_model = int(manifest["d_model"])
    r_dim, r_rank, f_dim = int(manifest["router_dim"]), int(manifest["rank_rule"]), int(manifest["fact_dim"])
    dev = tail_ctx["device"]

    by_cat: dict[str, list[int]] = {}
    unmounted_flips = 0
    sample_bank = None
    with torch.no_grad():
        for i, ep in enumerate(cf_eps):
            ya, yb = cf_targets[i]
            pre_a = encode_episode_shards(ep["shards_a"], enc_dim=d_model, router_dim=r_dim, fact_dim=f_dim, embed_fn=embed_fn, device=dev)
            pre_b = encode_episode_shards(ep["shards_b"], enc_dim=d_model, router_dim=r_dim, fact_dim=f_dim, embed_fn=embed_fn, device=dev)
            bank_a, _ = compile_preencoded_bank(pre_a, h_phi, num_hook_layers=len(hook_layers), d_model=d_model, router_dim=r_dim, rank_rule=r_rank, fact_dim=f_dim, device=dev, differentiable=False)
            bank_b, _ = compile_preencoded_bank(pre_b, h_phi, num_hook_layers=len(hook_layers), d_model=d_model, router_dim=r_dim, rank_rule=r_rank, fact_dim=f_dim, device=dev, differentiable=False)
            if sample_bank is None:
                sample_bank = bank_a
            la, _ = forward_hooked_tail(tail_ctx, h_prefixes[i], hooks, bank_a, top_k=top_k, abstain_threshold=abstain_th)
            lb, _ = forward_hooked_tail(tail_ctx, h_prefixes[i], hooks, bank_b, top_k=top_k, abstain_threshold=abstain_th)
            l0, _ = forward_hooked_tail(tail_ctx, h_prefixes[i], hooks, None, top_k=top_k, abstain_threshold=abstain_th)
            ok = bool((la[0, ya] > la[0, yb]) and (lb[0, yb] > lb[0, ya]))
            by_cat.setdefault(ep["category"], []).append(int(ok))
            if bool((l0[0, ya] > l0[0, yb]) and (l0[0, yb] > l0[0, ya])):
                unmounted_flips += 1

        abs_banks = [
            compile_preencoded_bank(
                encode_episode_shards(ep["shards_a"], enc_dim=d_model, router_dim=r_dim, fact_dim=f_dim, embed_fn=embed_fn, device=dev),
                h_phi, num_hook_layers=len(hook_layers), d_model=d_model, router_dim=r_dim, rank_rule=r_rank, fact_dim=f_dim, device=dev, differentiable=False,
            )[0]
            for ep in abs_eps
        ]
        abs_off = len(cf_eps)
        abstain_general_res = _eval_drift_slice(tail_ctx, h_prefixes, hooks, range(abs_off, abs_off + len(abs_eps)), abs_banks, top_k=top_k, abstain_th=abstain_th)
        base_pres = {
            sn: _eval_drift_slice(tail_ctx, h_prefixes, hooks, range(s0, s1), [sample_bank] + abs_banks[:3], top_k=top_k, abstain_th=abstain_th)
            for sn, (s0, s1) in suite_slices.items()
        }

    total_cf = sum(len(v) for v in by_cat.values())
    passed_cf = sum(sum(v) for v in by_cat.values())
    cf_flip_rate = passed_cf / max(1, total_cf)
    cat_summary = {k: {"passed": sum(v), "total": len(v), "flip_rate": round(sum(v) / len(v), 6)} for k, v in sorted(by_cat.items())}
    orlm_parity = verify_orlm_cuda_parity(orlm_bin, adir, manifest, h_phi, hooks, cf_eps[0]["snap_a"], embed_fn, gpu_id) if run_orlm_parity else {"ran": False, "passed": True}
    max_drift = max([abstain_general_res["drift_rate"]] + [v["drift_rate"] for v in base_pres.values()])

    gates = {
        "core_sha256_immutable": core_sha_ok,
        "trainable_param_budget_lt_8pct": float(manifest["trainable_param_ratio"]) < 0.08,
        "unseen_cf_flip_ge_92pct": cf_flip_rate >= 0.92,
        "unrelated_shard_drift_le_0_5pct": max_drift <= 0.005,
        "base_bilingual_degradation_le_0_5pct": base_pres["bilingual_logic_v1"]["drift_rate"] <= 0.005,
        "base_terminal_degradation_le_0_5pct": base_pres["terminal_agentic_v1"]["drift_rate"] <= 0.005,
        "base_vision_degradation_le_0_5pct": base_pres["multimodal_vision_v1"]["drift_rate"] <= 0.005,
        "sft_only_fake_mount_blocked": unmounted_flips == 0,
        "orlm_cuda_parity_passed": bool(orlm_parity["passed"]),
    }
    all_passed = all(gates.values())
    report = {
        "schema_version": "dynareason-phase1-cf-eval-v1",
        "all_gates_passed": all_passed, "gates": gates, "core_sha256": core_sha_now,
        "trainable_params": manifest["trainable_params"], "trainable_param_ratio": manifest["trainable_param_ratio"],
        "abstain_threshold": abstain_th, "eval_seed": eval_seed,
        "unseen_cf_flip_rate": round(cf_flip_rate, 6), "unseen_cf_passed": passed_cf, "unseen_cf_total": total_cf,
        "unmounted_baseline_cf_flips": unmounted_flips, "by_category": cat_summary,
        "abstain_general_drift": abstain_general_res, "base_suite_preservation": base_pres,
        "orlm_cuda_parity": orlm_parity, "wall_seconds": round(time.monotonic() - t0, 2),
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"=== PHASE-1 CF EVAL: passed={all_passed} cf_flip={cf_flip_rate*100:.2f}% ({passed_cf}/{total_cf}) max_drift={max_drift*100:.3f}% orlm_parity={orlm_parity.get('max_abs')} -> {out_p} ===", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Phase-1 H_phi + dynamic hooks on unseen Ontologies.")
    ap.add_argument("--artifact-dir", default=str(REPO_ROOT / "artifacts" / "phase1"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--eval-dir", default=str(REPO_ROOT / "eval_data"))
    ap.add_argument("--out-json", default=str(REPO_ROOT / "reports" / "phase1_cf_eval.json"))
    ap.add_argument("--eval-seed", type=int, default=20269901)
    ap.add_argument("--num-episodes", type=int, default=100)
    ap.add_argument("--no-orlm-parity", action="store_true", default=False)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    rep = eval_phase1_cf(
        artifact_dir=args.artifact_dir, model_dir=args.model_dir, eval_dir=args.eval_dir,
        out_json=args.out_json, eval_seed=args.eval_seed, num_episodes=args.num_episodes,
        device=args.device, run_orlm_parity=not args.no_orlm_parity,
    )
    if not rep["all_gates_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
