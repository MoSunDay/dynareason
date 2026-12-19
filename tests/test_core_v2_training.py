"""Unit & integration tests for Stage-1/2/3 DynaReason-Core-v2 training, resume, sandbox GRPO, and ORLM export (0 class)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

from dynareason_v2.backbone.model import verify_core_v2_orlm_parity
from dynareason_v2.backbone.train_agentic_post import (
    _GRPO_TASKS,
    evaluate_sandbox_grpo_reward,
    run_stage3_agentic_post,
)
from dynareason_v2.backbone.train_multimodal_align import run_stage2_multimodal_align
from dynareason_v2.backbone.train_pretrain import (
    compute_wsd_lr,
    load_training_checkpoint,
    make_core_v2_profile_config,
    run_stage1_pretrain,
)
from dynareason_v2.data_pipeline.mix_schedule import build_curriculum_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "eval_data"
TOK_PATH = REPO_ROOT / "artifacts" / "core_v2" / "tokenizer" / "tokenizer.json"
ORLM_BIN = Path("/root/orlm/zig-out/bin/orlm")


def test_wsd_schedule_and_profile_configs() -> None:
    lrs = [compute_wsd_lr(s, 100, max_lr=1e-3, min_lr=1e-4, warmup_ratio=0.1, decay_ratio=0.2) for s in range(100)]
    assert lrs[0] < lrs[4] < lrs[9]
    assert abs(lrs[9] - 1e-3) < 1e-9
    assert abs(lrs[50] - 1e-3) < 1e-9
    assert lrs[85] < lrs[79]
    assert lrs[-1] <= 1.2e-4

    full_cfg = make_core_v2_profile_config("full")
    compact_cfg = make_core_v2_profile_config("compact")
    assert full_cfg["vocab_size"] == 40960 and compact_cfg["vocab_size"] == 40960
    assert compact_cfg["num_hidden_layers"] == 8 and compact_cfg["hidden_size"] == 512


def test_sandbox_grpo_reward_verifier_distinguishes_oracle_bad_and_unsafe() -> None:
    task = _GRPO_TASKS[0]
    ev_oracle = evaluate_sandbox_grpo_reward(task["oracle_completion"], task)
    assert ev_oracle["format_ok"] is True
    assert ev_oracle["safe"] is True
    assert ev_oracle["exit_code"] == 0
    assert ev_oracle["assertion_ok"] is True
    assert ev_oracle["reward"] == 1.0

    ev_wrong = evaluate_sandbox_grpo_reward(
        '{"name":"run_shell","arguments":{"command":"ls nonexistent_dir_xyz"}}</tool_call>', task
    )
    assert ev_wrong["format_ok"] is True and ev_wrong["exit_code"] != 0
    assert ev_wrong["reward"] < ev_oracle["reward"]

    ev_unsafe = evaluate_sandbox_grpo_reward(
        '{"name":"run_shell","arguments":{"command":"rm -rf /"}}</tool_call>', task
    )
    assert ev_unsafe["safe"] is False and ev_unsafe["reward"] == -1.0

    ev_malformed = evaluate_sandbox_grpo_reward("not a json tool call", task)
    assert ev_malformed["format_ok"] is False and ev_malformed["reward"] < 0.0


def test_end_to_end_3stage_training_resume_frozen_export_and_orlm_load(tmp_path: Path) -> None:
    # Build small clean eval-free curriculum corpus inside tmp_path
    corpus_dir = tmp_path / "corpus"
    build_curriculum_dataset(
        out_dir=corpus_dir,
        eval_dir=EVAL_DIR,
        tokenizer_path=TOK_PATH,
        stage1_base_per_domain=12,
        multimodal_count=8,
        terminal_count=8,
        seed=313,
    )
    ckpt_dir = tmp_path / "ckpts"
    frozen_dir = tmp_path / "frozen"

    # Stage 1 initial run (steps 0..3) + checkpoint resume (steps 3..6)
    s1_a = run_stage1_pretrain(
        corpus_jsonl=corpus_dir / "stage1_pretrain.jsonl",
        tokenizer_path=TOK_PATH,
        out_dir=ckpt_dir,
        profile="tiny",
        steps=3,
        batch_size=2,
        grad_accum=1,
        max_seq_len=96,
        precision="fp32",
        device_override="cpu",
    )
    assert s1_a["nan_events"] == 0 and s1_a["end_step"] == 3
    assert Path(s1_a["checkpoint_path"]).exists()

    s1_b = run_stage1_pretrain(
        corpus_jsonl=corpus_dir / "stage1_pretrain.jsonl",
        tokenizer_path=TOK_PATH,
        out_dir=ckpt_dir,
        profile="tiny",
        steps=6,
        batch_size=2,
        grad_accum=1,
        max_seq_len=96,
        precision="fp32",
        resume_from=s1_a["checkpoint_path"],
        device_override="cpu",
    )
    assert s1_b["start_step"] == 3 and s1_b["end_step"] == 6 and s1_b["nan_events"] == 0

    # Stage 2 multimodal alignment (merger warmup + joint alignment w/ text replay)
    s2 = run_stage2_multimodal_align(
        stage1_ckpt=ckpt_dir / "stage1_ckpt.pt",
        stage2_jsonl=corpus_dir / "stage2_multimodal.jsonl",
        patch_npz_path=corpus_dir / "multimodal" / "mm_patches_f16.npz",
        text_replay_jsonl=corpus_dir / "stage1_pretrain.jsonl",
        tokenizer_path=TOK_PATH,
        out_dir=ckpt_dir,
        warmup_steps=2,
        joint_steps=2,
        precision="fp32",
        device_override="cpu",
    )
    assert s2["nan_events"] == 0 and s2["merger_trainable_tensors"] > 0
    assert Path(s2["checkpoint_path"]).exists()

    # Stage 3 terminal Agentic SFT + real sandbox GRPO RL + frozen core_v2.safetensors export
    s3 = run_stage3_agentic_post(
        stage2_ckpt=ckpt_dir / "stage2_ckpt.pt",
        stage3_jsonl=corpus_dir / "stage3_agentic.jsonl",
        tokenizer_path=TOK_PATH,
        eval_dir=EVAL_DIR,
        out_dir=ckpt_dir,
        frozen_dir=frozen_dir,
        sft_steps=2,
        grpo_steps=2,
        group_size=2,
        eval_items_per_suite=2,
        precision="fp32",
        device_override="cpu",
    )
    assert s3["nan_events"] == 0
    assert s3["grpo_sandbox_executions"] == 4
    assert len(s3["core_sha256"]) == 64
    assert (frozen_dir / "core_v2.safetensors").exists()
    assert (frozen_dir / "model.safetensors").exists()
    assert (frozen_dir / "config.json").exists()

    if ORLM_BIN.exists():
        ck = load_training_checkpoint(ckpt_dir / "stage3_ckpt.pt", torch.device("cpu"))
        parity = verify_core_v2_orlm_parity(
            ck["params"], ck["cfg"], orlm_bin=str(ORLM_BIN), tokenizer_dir=TOK_PATH.parent, token_ids=[10, 11, 12], include_vision=True
        )
        assert parity["passed"] is True and parity["vision_loaded"] is True, parity


def test_plan_b_08b_decontam_long_horizon_and_gate_report() -> None:
    from dynareason_v2.backbone.posttrain_08b_data import build_decontaminated_posttrain_dataset
    from dynareason_v2.data_pipeline.long_horizon_synth import generate_long_horizon_trajectories

    recs, aud = build_decontaminated_posttrain_dataset(EVAL_DIR, include_long_horizon=True)
    assert len(recs) >= 350
    assert aud["overlap_13gram_rate"] == 0.0 and aud["zero_leakage"] is True

    lhs = generate_long_horizon_trajectories(count=4, turn_schedule=(5, 6, 8, 10))
    assert [t["num_tool_calls"] for t in lhs] == [5, 6, 8, 10]
    assert all(t["sandbox_verified"] and t["final_exit_code"] == 0 and t["nonzero_recoveries"] >= 1 for t in lhs)

    rep_p = REPO_ROOT / "reports" / "core_v2_08b_posttrain_gate.json"
    assert rep_p.exists()
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["total_params"] < 1_000_000_000
    assert rep["nan_events"] == 0
    assert rep["decontamination_audit"]["overlap_13gram_rate"] == 0.0
    assert rep["orlm_184_eval"]["beats_raw_08b_and_fmt95"] is True
    assert rep["orlm_184_eval"]["terminal_format_compliance"] >= 0.95
    assert rep["orlm_184_eval"]["live_10turn_long_horizon"]["suite_passed"] is True


def test_training_modules_pure_functional_zero_class_and_line_budgets() -> None:
    limits = {
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "train_pretrain.py": 380,
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "train_multimodal_align.py": 320,
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "train_agentic_post.py": 360,
        REPO_ROOT / "scripts" / "run_core_v2_training.sh": 160,
        REPO_ROOT / "src" / "dynareason_v2" / "data_pipeline" / "long_horizon_synth.py": 320,
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "posttrain_08b_data.py": 320,
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "posttrain_08b_lora.py": 400,
        REPO_ROOT / "tests" / "test_core_v2_training.py": 240,
    }
    for path, max_lines in limits.items():
        assert path.exists(), f"Missing deliverable: {path}"
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= max_lines, f"{path.name}: {len(text.splitlines())} > {max_lines}"
        if path.suffix == ".py":
            tree = ast.parse(text)
            classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
            assert classes == [], f"Pure-functional violation in {path.name}: {classes}"
