"""Unit and gate tests for 3-shard Core-v3 pretrain pipeline and zero-NCCL DiLoCo (H=500) engine (0 class)."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import (
    apply_flat_state_to_core_v3,
    diloco_outer_merge,
    flatten_core_v3_state,
    init_outer_nesterov_state,
)
from dynareason_v2.data_pipeline.pretrain_shard_factory import EDITION_TOKEN_TARGETS, build_three_pretrain_shards

REPO_ROOT = Path(__file__).resolve().parents[1]
TOK_JSON = REPO_ROOT / "artifacts" / "core_v3" / "tokenizer" / "tokenizer.json"


def test_pretrain_three_shards_disjoint_shared_anchor_and_zero_eval_leakage(tmp_path: Path) -> None:
    assert EDITION_TOKEN_TARGETS["fast"]["min_tokens_b"] == 12.0
    assert EDITION_TOKEN_TARGETS["main"]["min_tokens_b"] == 20.0
    if not TOK_JSON.exists():
        pytest.skip("Core-v3 tokenizer artifact not materialized")

    rep = build_three_pretrain_shards(
        tmp_path / "shards",
        tokenizer_json=TOK_JSON,
        eval_dir=REPO_ROOT / "eval_data",
        edition="fast",
        num_shards=3,
        docs_per_shard=60,
        val_docs=24,
        seed=20260903,
    )
    assert rep["ok"] is True
    assert rep["num_shards"] == 3 and rep["exclusive_cross_shard_overlap"] == 0
    assert rep["sensitive_residual_count"] == 0
    assert rep["decontamination"]["overlap_13gram_rate"] == 0.0
    assert rep["decontamination"]["zero_leakage"] is True
    assert Path(rep["val_bin_path"]).exists() and rep["val_num_tokens"] > 100
    for sh in rep["shards"]:
        assert Path(sh["bin_path"]).exists() and sh["num_tokens"] > 100
        assert abs(sh["shared_base_ratio_actual"] - 0.20) <= 0.05


def test_diloco_outer_merge_elastic_1_2_3_workers_and_nan_fail_closed() -> None:
    base = {"w": torch.tensor([1.0, 2.0, 3.0]), "b": torch.tensor([0.5])}
    w0 = {"w": torch.tensor([0.8, 1.9, 2.7]), "b": torch.tensor([0.4])}
    w1 = {"w": torch.tensor([0.6, 1.7, 2.9]), "b": torch.tensor([0.6])}
    w2 = {"w": torch.tensor([1.0, 1.8, 2.5]), "b": torch.tensor([0.5])}

    # Elastic participation: 1, 2, and 3 workers all work cleanly with zero NCCL
    for k, subset in ((1, [w0]), (2, [w0, w1]), (3, [w0, w1, w2])):
        mom = init_outer_nesterov_state(base)
        merged, new_mom, m = diloco_outer_merge(base, subset, mom, outer_lr=0.7, nesterov_mu=0.9)
        assert m["active_workers"] == k and m["pseudo_grad_l2"] > 0.0
        assert torch.isfinite(merged["w"]).all() and torch.isfinite(new_mom["w"]).all()

    # Exact Nesterov lookahead math check on single round (v0=0 => v1=delta, step=(1+mu)*delta)
    avg_w = (w0["w"] + w1["w"] + w2["w"]) / 3.0
    delta_w = base["w"] - avg_w
    expected_w = base["w"] - 0.5 * (1.0 + 0.8) * delta_w
    merged_exact, _, _ = diloco_outer_merge(base, [w0, w1, w2], None, outer_lr=0.5, nesterov_mu=0.8)
    assert torch.allclose(merged_exact["w"], expected_w, atol=1e-6)

    # Fail-closed on NaN/Inf worker state
    bad_w = {"w": torch.tensor([float("nan"), 1.0, 2.0]), "b": torch.tensor([0.5])}
    with pytest.raises(ValueError, match="Non-finite"):
        diloco_outer_merge(base, [w0, bad_w])


def test_flatten_and_apply_core_v3_state_roundtrip() -> None:
    cfg = make_core_v3_config("tiny", vision_enabled=False)
    p1 = init_core_v3_params(cfg, seed=11, include_hooks=True)
    p2 = init_core_v3_params(cfg, seed=99, include_hooks=True)
    flat1 = flatten_core_v3_state(p1)
    apply_flat_state_to_core_v3(p2, flat1)
    assert torch.equal(p1["embed_tokens.weight"], p2["embed_tokens.weight"])
    assert torch.equal(p1["layers"][0]["mlp.gate_proj.weight"], p2["layers"][0]["mlp.gate_proj.weight"])


def test_v100_diloco_shell_script_syntax_and_dry_run() -> None:
    sh_path = REPO_ROOT / "scripts" / "run_core_v3_v100_diloco.sh"
    assert sh_path.exists()
    assert len(sh_path.read_text(encoding="utf-8").splitlines()) <= 160
    r_syn = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False)
    assert r_syn.returncode == 0, r_syn.stderr
    env = dict(os.environ, DRY_RUN="1", GPU_IDS="0", MIN_FREE_MIB="0")
    r_dry = subprocess.run(["bash", str(sh_path)], env=env, capture_output=True, text=True, check=False)
    assert r_dry.returncode == 0 and "DRY_RUN=1 complete." in r_dry.stdout


def test_sealed_09_3_diloco_throughput_and_convergence_report() -> None:
    rp = REPO_ROOT / "reports" / "core_v3_v100_throughput.json"
    assert rp.exists(), f"Missing {rp}"
    rep = json.loads(rp.read_text(encoding="utf-8"))
    assert rep["ok"] is True and rep["nan_count"] == 0
    assert float(rep["three_process_zero_nccl_speedup"]["measured_speedup_x"]) >= 2.7
    assert rep["gpu_fp16_diloco_convergence"]["merged_beats_all_workers"] is True
    assert float(rep["gpu_fp16_diloco_convergence"]["merged_diloco_val_loss"]) < float(
        rep["gpu_fp16_diloco_convergence"]["best_single_worker_val_loss"]
    )
    assert float(rep["core_v3_fast_350m_calibration"]["diloco_h500_3xv100_scaling_speedup_x"]) >= 2.90
    assert float(rep["core_v3_fast_350m_calibration"]["comm_reduction_ratio"]) >= 0.99
