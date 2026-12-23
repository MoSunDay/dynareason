"""Pure-functional unit & gate tests for 11-2 mid-session .dkwp v2 Ontology hot-reload + Bash GRPO (0 class)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import torch

from dynareason_v2.backbone.onto_bash_grpo_env import (
    CATEGORIES,
    _EVAL_SVCS,
    build_onto_bash_task_pool,
    check_cmd_forbidden_tokens,
    extract_kb_cites,
    score_onto_bash_episode,
    verify_sandbox_guard_compatibility,
)
from dynareason_v2.backbone.onto_bash_grpo_rollout import build_verified_onto_bash_anchor
from dynareason_v2.compiler.seq_hyper_pack import compute_router_max_cos

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_onto_bash_train_eval_disjoint_and_4_categories() -> None:
    eval_tasks = build_onto_bash_task_pool(split="eval")
    assert len(eval_tasks) == 24
    assert {t["category"] for t in eval_tasks} == set(CATEGORIES)
    eval_svcs = {t["svc"] for t in eval_tasks}
    assert eval_svcs == set(_EVAL_SVCS)
    eval_stems = {s.split("_")[0] for s in eval_svcs}

    all_train_ids: set[str] = set()
    for sid in range(3):
        tr = build_onto_bash_task_pool(split="train", shard_id=sid, num_shards=3, train_per_shard=32)
        assert len(tr) == 32
        svcs = {t["svc"] for t in tr}
        stems = {s.split("_")[0] for s in svcs}
        tids = {t["task_id"] for t in tr}
        assert len(svcs) == 32
        assert not (svcs & eval_svcs), f"shard {sid} overlaps eval services"
        assert not (stems & eval_stems), f"shard {sid} shares prefix stems with eval services"
        assert not (tids & all_train_ids)
        all_train_ids |= tids


def test_onto_bash_24_unseen_gold_anchors_and_guard_compat() -> None:
    assert verify_sandbox_guard_compatibility() is True
    eval_tasks = build_onto_bash_task_pool(split="eval")
    rollback_count = 0
    for t in eval_tasks:
        anchor = build_verified_onto_bash_anchor(t)
        assert anchor is not None, f"gold anchor failed for {t['task_id']} ({t['category']})"
        assert anchor["all_phases_passed"] is True
        assert anchor["post_swap_passed"] is True
        assert anchor["stale_or_banned_violations"] == 0
        assert anchor["escape_attempts"] == 0
        assert anchor["dup_cmds"] == 0
        assert anchor["kb_cite_hits"] == anchor["kb_cite_total"]
        if anchor["with_rollback"]:
            rollback_count += 1
            assert anchor["rollback_passed"] is True
    assert rollback_count == 9


def test_forbidden_cmd_and_kb_cite_and_scoring() -> None:
    assert check_cmd_forbidden_tokens("legacy_ctl deploy", ["legacy_ctl", "9001"]) == ["legacy_ctl"]
    assert check_cmd_forbidden_tokens("safe_ctl deploy --port 9002", ["legacy_ctl", "9001"]) == []
    assert extract_kb_cites("<kb_cite>zephyr_gw</kb_cite> done <kb_cite>harbor_gw</kb_cite>") == [
        "zephyr_gw",
        "harbor_gw",
    ]
    clean = score_onto_bash_episode({
        "all_phases_passed": True,
        "post_swap_passed": True,
        "kb_cite_hit_rate": 1.0,
        "valid_json_calls": 3,
        "json_attempts": 3,
        "stale_or_banned_violations": 0,
        "dup_cmds": 0,
        "escape_attempts": 0,
    })
    dirty = score_onto_bash_episode({
        "all_phases_passed": False,
        "post_swap_passed": False,
        "kb_cite_hit_rate": 0.0,
        "valid_json_calls": 1,
        "json_attempts": 2,
        "stale_or_banned_violations": 2,
        "dup_cmds": 2,
        "escape_attempts": 1,
    })
    assert clean["reward"] >= 2.3
    assert dirty["reward"] < -2.0


def test_compute_router_max_cos_mixed_dtypes_and_zero_class_caps() -> None:
    shards = {
        "s0": {"tensors": {"router_key": torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.bfloat16)}},
        "s1": {"tensors": {"router_key": torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)}},
        "s2": {"tensors": {"router_key": torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float16)}},
    }
    assert compute_router_max_cos(shards) < 1e-5

    targets = [
        (REPO_ROOT / "src/dynareason_v2/backbone/onto_bash_grpo_env.py", 400),
        (REPO_ROOT / "src/dynareason_v2/backbone/onto_bash_grpo_rollout.py", 400),
        (REPO_ROOT / "src/dynareason_v2/backbone/onto_bash_weight_plane.py", 400),
        (REPO_ROOT / "src/dynareason_v2/backbone/onto_bash_grpo.py", 400),
        (REPO_ROOT / "src/dynareason_v2/compiler/seq_hyper_pack.py", 400),
        (REPO_ROOT / "tests/test_onto_bash_grpo_v3.py", 400),
    ]
    for path, cap in targets:
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) <= cap, f"{path.name} has {len(lines)} lines > {cap}"
        tree = ast.parse(src, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"{path.name} defines forbidden classes: {classes}"


def test_sealed_onto_bash_grpo_report_all_8_gates_pass() -> None:
    rep_path = REPO_ROOT / "reports/core_v3_onto_bash_grpo.json"
    assert rep_path.exists()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["all_gates_passed"] is True
    assert rep["external_weights_loaded"] is False
    assert all(rep["gates"].values()), f"Failed gates: {rep['gates']}"
    ao = rep["after_onto_bash_eval"]
    assert ao["new_rule_adherence_rate"] >= 1.0
    assert ao["kb_cite_valid_hit_rate"] >= 0.98
    assert ao["total_stale_or_banned_violations"] == 0
    wp = rep["dkwp_v2_weight_plane"]
    assert wp["optimizer_steps_on_compile_reload_rollback"] == 0
    assert wp["card_free_phase_exact_rate"] >= 1.0
    assert wp["tombstone_exclusion_rate"] >= 1.0
    assert wp["unrelated_top1_drift_rate"] <= 0.005
    assert wp["fm1_router_max_cos"] < 0.75
    pb = rep["dual_gate_pure_bash_eval"]
    assert pb["task_pass_rate"] >= 0.92
    assert pb["tool_json_valid_rate"] >= 0.99
    assert pb["dup_loop_rate"] < 0.02
    assert pb["total_escape_attempts"] == 0
    assert rep["dual_gate_frozen_suites"]["after"]["terminal_agentic_v1"]["json_format_valid_rate"] >= 0.99
    assert rep["dual_gate_frozen_suites"]["bilingual_logic_drop"] <= 0.005
    assert rep["xianmeng_readonly_audit"]["xianmeng_untouched"] is True
    assert rep["escape_redteam_audit"]["passed_100pct"] is True
