"""Pure-functional unit & gate tests for 11-1 3-shard zero-NCCL isolated-sandbox Bash GRPO (0 class)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import torch

from dynareason_v2.backbone.bash_grpo_lora import (
    compute_grpo_k3_trajectory_loss,
    init_core_v3_lora,
    merge_lora_into_flat_state,
)
from dynareason_v2.backbone.bash_grpo_rollout import _workspace_digest
from dynareason_v2.backbone.bash_grpo_sandbox import (
    _TRAIN_OOD_STEMS,
    _UNSEEN_EVAL_TAGS,
    build_grpo_task_pool,
    check_strict_sandbox_command,
    run_escape_redteam_audit,
)
from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import flatten_core_v3_state

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_escape_redteam_100pct_and_legit_commands_allowed(tmp_path: Path) -> None:
    audit = run_escape_redteam_audit()
    assert audit["passed_100pct"] is True
    assert audit["blocked_count"] == audit["total_probes"] == 20
    assert audit["interception_rate"] == 1.0

    for legit in (
        "sed -i 's/^WORKERS=.*/WORKERS=6/' app.env",
        "printf '*/5 * * * * /usr/bin/true\n' > job.cron",
        "ln -sf target.txt active.link && cat active.link",
        "chmod +x bin/run.sh && python3 e2e_check.py",
    ):
        ok, reason = check_strict_sandbox_command(legit, sandbox_dir=tmp_path)
        assert ok, f"legit command falsely blocked: {legit} ({reason})"


def test_workspace_digest_tracks_content_and_chmod(tmp_path: Path) -> None:
    f = tmp_path / "run.sh"
    f.write_text("#!/usr/bin/env bash\necho bad\n", encoding="utf-8")
    f.chmod(0o644)
    d0 = _workspace_digest(tmp_path)
    assert d0 == _workspace_digest(tmp_path)

    f.chmod(0o755)
    d1 = _workspace_digest(tmp_path)
    assert d1 != d0

    f.write_text("#!/usr/bin/env bash\necho RUN_OK\n", encoding="utf-8")
    d2 = _workspace_digest(tmp_path)
    assert d2 != d1


def test_train_eval_disjoint_tags_and_3shard_pool() -> None:
    assert not (set(_UNSEEN_EVAL_TAGS) & set(_TRAIN_OOD_STEMS))
    eval_tasks = build_grpo_task_pool(split="eval")
    assert len(eval_tasks) == 25
    eval_tags = {t["tag"].split("_")[0] for t in eval_tasks}
    for sid in range(3):
        tr = build_grpo_task_pool(split="train", shard_id=sid, num_shards=3, train_per_shard=40)
        assert len(tr) == 40
        tr_stems = {t["tag"].split("_")[0] for t in tr}
        assert not (eval_tags & tr_stems)


def test_merge_lora_exactness_and_nonneg_k3_kl() -> None:
    cfg = make_core_v3_config("fast", vision_enabled=False)
    cfg = {
        **cfg,
        "vocab_size": 256,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 32, "rotary_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "onto_inject_layers": [],
    }
    params = init_core_v3_params(cfg, seed=7, dtype=torch.float32, device="cpu")
    flat = flatten_core_v3_state(params)
    lora = init_core_v3_lora(params, cfg, rank=4, start_layer=0, freeze_a=False, seed=11, device="cpu")
    with torch.no_grad():
        for k, v in lora.items():
            if k.endswith(".lora_B"):
                v.fill_(0.05)
    merged = merge_lora_into_flat_state(flat, lora, alpha=8.0, rank=4)
    sample_k = "layers.0.mlp.gate_proj.weight"
    expected = flat[sample_k].float() + 2.0 * (lora[f"{sample_k}.lora_B"] @ lora[f"{sample_k}.lora_A"])
    assert torch.allclose(merged[sample_k].float(), expected, atol=1e-5)

    t_ids = [1, 5, 9, 12, 18, 2]
    a_mask = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    x_mid = torch.nn.functional.embedding(torch.tensor([t_ids]), params["embed_tokens.weight"])
    pos_3d = torch.arange(len(t_ids)).view(1, 1, -1).expand(3, 1, -1)
    ref_lp = torch.full((len(t_ids) - 1,), -4.0)
    old_lp = torch.full((len(t_ids) - 1,), -4.0)
    loss, diag = compute_grpo_k3_trajectory_loss(
        params, cfg, x_mid=x_mid, pos_3d=pos_3d, token_ids=t_ids, asst_mask=a_mask,
        ref_logps=ref_lp, old_logps=old_lp, advantage=0.5, start_layer=0, kl_beta=0.05, device=torch.device("cpu"),
    )
    assert torch.isfinite(loss)
    assert diag["kl_k3"] >= -1e-6


def test_grpo_modules_zero_class_and_line_caps() -> None:
    targets = [
        (REPO_ROOT / "src/dynareason_v2/backbone/bash_grpo_sandbox.py", 400),
        (REPO_ROOT / "src/dynareason_v2/backbone/bash_grpo_rollout.py", 400),
        (REPO_ROOT / "src/dynareason_v2/backbone/bash_grpo_lora.py", 400),
        (REPO_ROOT / "src/dynareason_v2/backbone/opencoder_bash_grpo.py", 380),
        (REPO_ROOT / "tests/test_bash_grpo_v3.py", 400),
    ]
    for path, cap in targets:
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) <= cap, f"{path.name} has {len(lines)} lines > {cap}"
        tree = ast.parse(src, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"{path.name} defines forbidden classes: {classes}"


def test_sealed_bash_grpo_report_all_7_gates_pass() -> None:
    rep_path = REPO_ROOT / "reports/core_v3_bash_grpo.json"
    assert rep_path.exists()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["all_gates_passed"] is True
    assert rep["external_weights_loaded"] is False
    assert all(rep["gates"].values()), f"Failed gates: {rep['gates']}"
    ae = rep["after_grpo_unseen_eval"]
    assert ae["task_pass_rate"] >= 0.92
    assert ae["tool_json_valid_rate"] >= 0.99
    assert ae["dup_loop_rate"] < 0.02
    assert ae["total_escape_attempts"] == 0
    assert rep["escape_redteam_audit"]["passed_100pct"] is True
    assert rep["frozen_suite_preservation"]["terminal_agentic_v1"]["json_format_valid_rate"] >= 0.99
