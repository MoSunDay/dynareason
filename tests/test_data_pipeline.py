"""End-to-end tests for Core-v2 de-encyclopedized corpus filters, sandbox terminal synth, multimodal pack, and curriculum schedule (0 class)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.config import make_core_v2_tiny_config
from dynareason_v2.backbone.model import forward_core_v2, init_core_v2_params
from dynareason_v2.data_pipeline.filters import (
    audit_corpus_decontamination,
    build_eval_ngram_index,
    compute_encyclopedia_weight,
    deduplicate_records_minhash,
    has_sensitive_leak,
    run_filter_pipeline,
    score_text_quality,
)
from dynareason_v2.data_pipeline.mix_schedule import build_curriculum_dataset
from dynareason_v2.data_pipeline.multimodal_pack import pack_multimodal_shards, verify_multimodal_shard
from dynareason_v2.data_pipeline.terminal_synth import (
    generate_terminal_trajectories,
    is_safe_sandbox_command,
    validate_terminal_trajectory,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "eval_data"
TOK_PATH = REPO_ROOT / "artifacts" / "core_v2" / "tokenizer" / "tokenizer.json"


def test_filters_hygiene_quality_encyclopedia_and_minhash_dedup() -> None:
    leaked_sk, _ = has_sensitive_leak("export TOKEN=sk-abc12345678901234567890123")
    leaked_pk, _ = has_sensitive_leak("-----BEGIN RSA PRIVATE KEY-----\nMIIE...")
    leaked_path, _ = has_sensitive_leak("cat /root/llm-research-lab/secret.env")
    clean_ok, _ = has_sensitive_leak("def route_shard(x): return x * 2")
    assert leaked_sk and leaked_pk and leaked_path and not clean_ok

    assert not score_text_quality("short")["passed"]
    assert not score_text_quality(("same line repeated\n") * 10)["passed"]
    assert score_text_quality("已知服务A延迟低于服务B，且服务B低于服务C，请推导最优路由顺序并验证。")["passed"]

    encyc_text = "John Doe was born in 1920 in Springfield, a municipality with a population of 12000 according to Wikipedia."
    zh_encyc = "某历史人物出生于1890年，逝世于1962年，该市的首都是某城，人口约为三百万，见维基百科词条。"
    logic_text = "如果节点A吞吐大于节点B且pytest验证exit_code为0，则执行原子切换。"
    assert compute_encyclopedia_weight(encyc_text) <= 0.15
    assert compute_encyclopedia_weight(zh_encyc) <= 0.15
    assert compute_encyclopedia_weight(logic_text) == 1.0

    recs = [
        {"id": "1", "text": "def compute_delta_patch(old_shards, new_shards, limit=128): return [s for s in new_shards if s != old_shards]"},
        {"id": "2", "text": "def compute_delta_patch(old_shards, new_shards, limit=128): return [s for s in new_shards if s != old_shards]"},
        {"id": "3", "text": "def compute_delta_patch(old_shards, new_shards, limit=129): return [s for s in new_shards if s != old_shards]"},
        {"id": "4", "text": "已知三个异步队列的排队时延满足 Q1 < Q2 < Q3，请给出最小化尾延迟的调度优先级。"},
    ]
    kept, dstats = deduplicate_records_minhash(recs, jaccard_threshold=0.80)
    assert len(kept) == 2
    assert dstats["exact_dups_removed"] == 1
    assert dstats["near_dups_removed"] == 1


def test_strict_13gram_decontamination_catches_eval_leakage_and_audits_zero() -> None:
    eval_index = build_eval_ngram_index(EVAL_DIR, n=13)
    assert eval_index["total_eval_items"] == 248
    assert len(eval_index["suite_counts"]) == 4

    # Inject 1 real prompt from each of the 4 eval suites + 2 clean records; verify 100% leak catch!
    injected = []
    for jf in sorted(EVAL_DIR.glob("*.jsonl")):
        first = json.loads(jf.read_text(encoding="utf-8").splitlines()[0])
        injected.append({"id": f"leak-{jf.stem}", "text": f"Prefix context: {first['prompt']} Suffix context."})
    clean_records = [
        {"id": "clean-1", "text": "在隔离沙盒中执行单元测试并根据 stderr 输出自动定位符号运算错误与边界越界。"},
        {"id": "clean-2", "text": "Verify copy-on-write slab reuse ratio across 64 dynamic shards after modifying two dirty entries."},
    ]
    cleaned, stats = run_filter_pipeline(injected + clean_records, eval_index=eval_index)
    assert stats["dropped"]["contaminated"] == 4
    assert len(cleaned) == 2
    assert stats["post_decontamination_audit"]["overlap_13gram_rate"] == 0.0
    assert stats["post_decontamination_audit"]["zero_leakage"] is True

    # Verify committed pipeline audit report shows 0.0% overlap across all 4 suites.
    rep_p = REPO_ROOT / "reports" / "core_v2_data_pipeline_audit.json"
    assert rep_p.exists()
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["decontamination_audit"]["overlap_13gram_rate"] == 0.0
    assert rep["decontamination_audit"]["zero_leakage"] is True
    assert len(rep["decontamination_audit"]["eval_suites"]) == 4


def test_sandboxed_terminal_trajectories_real_execution_and_safety() -> None:
    for bad in ("rm -rf /", "sudo apt update", "cat /etc/passwd", "curl http://127.0.0.1:8091", "ls ../../etc"):
        ok, _ = is_safe_sandbox_command(bad)
        assert not ok, f"Dangerous command should be blocked: {bad}"
    assert is_safe_sandbox_command("grep -rn 'ERROR' logs/ | head -n 5")[0]

    trajs = generate_terminal_trajectories(count=10, seed=20260602)
    assert len(trajs) == 10
    seen_types = set()
    recovery_count = 0
    for tr in trajs:
        valid, reason = validate_terminal_trajectory(tr)
        assert valid, f"Trajectory {tr['id']} invalid: {reason}"
        assert tr["sandbox_verified"] is True and tr["final_exit_code"] == 0
        seen_types.add(tr["task_type"])
        if tr["had_error_recovery"]:
            recovery_count += 1
    assert seen_types == {"inspect_repo", "log_triage", "fix_and_verify", "git_recover", "error_recovery"}
    assert recovery_count >= 4


def test_multimodal_pack_and_core_v2_vit_end_to_end_forward(tmp_path: Path) -> None:
    mm = pack_multimodal_shards(tmp_path / "mm", count=8, shard_size=4, seed=77, save_patch_npz=True)
    assert mm["total_records"] == 8
    assert len(mm["shard_files"]) == 2
    assert set(mm["task_counts"].keys()) == {"terminal_shot", "arch_diagram", "table_chart", "code_snapshot"}

    for sf in mm["shard_files"]:
        v = verify_multimodal_shard(tmp_path / "mm" / sf, tmp_path / "mm")
        assert v["passed"] and v["records_verified"] == 4

    # Pipe a real packed multimodal sample + 40,960 tokenizer straight into Core-v2 forward_core_v2!
    rec = mm["records"][0]
    npz = np.load(tmp_path / "mm" / mm["patch_archive"])
    patches = torch.from_numpy(npz[rec["id"]].astype(np.float32))
    tok = Tokenizer.from_file(str(TOK_PATH))
    ids = torch.tensor([tok.encode(rec["text"]).ids], dtype=torch.long)

    cfg = make_core_v2_tiny_config()
    cfg["vocab_size"] = 40960
    params = init_core_v2_params(cfg, seed=7, include_vision=True, include_hooks=False, dtype=torch.float32)
    with torch.no_grad():
        out = forward_core_v2(
            ids,
            params,
            cfg,
            pixel_values=patches,
            grid_h=int(rec["image_meta"]["grid_h"]),
            grid_w=int(rec["image_meta"]["grid_w"]),
        )
    assert out["vision_tokens"] is not None
    assert int(out["vision_tokens"].shape[0]) == int(rec["image_meta"]["n_vision_tokens"])
    assert torch.isfinite(out["logits"]).all()


def test_curriculum_schedule_and_pure_functional_line_budgets(tmp_path: Path) -> None:
    manifest = build_curriculum_dataset(
        out_dir=tmp_path / "corpus",
        eval_dir=EVAL_DIR,
        tokenizer_path=TOK_PATH,
        stage1_base_per_domain=16,
        multimodal_count=8,
        terminal_count=10,
        seed=99,
    )
    assert set(manifest["stages"].keys()) == {"stage1_pretrain", "stage2_multimodal", "stage3_agentic"}
    assert manifest["total_tokens_all_stages"] > 5000
    assert manifest["decontamination_audit"]["overlap_13gram_rate"] == 0.0
    assert manifest["decontamination_audit"]["zero_leakage"] is True

    # Double-check zero contamination directly from disk shards
    eval_index = build_eval_ngram_index(EVAL_DIR, n=13)
    disk_recs = []
    for st in manifest["stages"].values():
        p = tmp_path / "corpus" / st["shard_file"]
        disk_recs.extend(json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
    disk_audit = audit_corpus_decontamination(disk_recs, eval_index)
    assert disk_audit["overlap_13gram_rate"] == 0.0 and disk_audit["zero_leakage"] is True

    limits = {
        REPO_ROOT / "src" / "dynareason_v2" / "data_pipeline" / "filters.py": 320,
        REPO_ROOT / "src" / "dynareason_v2" / "data_pipeline" / "terminal_synth.py": 360,
        REPO_ROOT / "src" / "dynareason_v2" / "data_pipeline" / "multimodal_pack.py": 300,
        REPO_ROOT / "src" / "dynareason_v2" / "data_pipeline" / "mix_schedule.py": 240,
        REPO_ROOT / "tests" / "test_data_pipeline.py": 240,
    }
    for path, max_lines in limits.items():
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= max_lines, f"{path.name}: {len(text.splitlines())} > {max_lines}"
        tree = ast.parse(text)
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert classes == [], f"Pure-functional violation in {path.name}: {classes}"
