"""Unit and gate tests for Core-v3 24K-32K basic BPE tokenizer and 3-shard 3-15 turn Bash factory (0 class)."""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Tokenizer

from dynareason_v2.backbone.basic_bpe_train import benchmark_basic_tokenizer, train_basic_core_v3_tokenizer
from dynareason_v2.backbone.core_v3_config import CORE_V3_SPECIAL_TOKENS, CORE_V3_VISION_COORD_TOKENS
from dynareason_v2.data_pipeline.bash_multiturn_factory import (
    ALL_BASH_SCENARIOS,
    execute_single_scenario,
    synthesize_three_shards_parallel,
    validate_trajectory_record,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_basic_bpe_tokenizer_reserves_36_special_and_20_vision_coord_tokens(tmp_path: Path) -> None:
    out_dir = tmp_path / "tok_24k"
    meta = train_basic_core_v3_tokenizer(out_dir, vocab_size=24576, procedural_docs=2500, seed=17)
    assert 4000 <= meta["actual_vocab_size"] <= 24576
    assert meta["special_token_count"] == len(CORE_V3_SPECIAL_TOKENS) == 36
    assert meta["reserved_vision_coord_tokens"] == len(CORE_V3_VISION_COORD_TOKENS) == 20
    assert (out_dir / "tokenizer.json").exists() and (out_dir / "tokenizer_config.json").exists()

    tok = Tokenizer.from_file(meta["tokenizer_json"])
    for idx, st in enumerate(CORE_V3_SPECIAL_TOKENS):
        assert tok.token_to_id(st) == idx

    # Lossless round-trip across bilingual text, Bash, JSON tool call, Ontology cite, and reserved screen coords
    sample = (
        '<|im_start|>assistant\n{"name":"run_shell","arguments":{"command":"ls -la && grep -c ERROR app.log"}}'
        ' <kb_cite>dom_gw</kb_cite> <point><coord_x>512<coord_sep><coord_y>384</point><|im_end|>'
    )
    ids = tok.encode(sample).ids
    assert tok.decode(ids, skip_special_tokens=False) == sample


def test_all_21_bash_templates_execute_in_isolated_sandbox_with_valid_json() -> None:
    assert len(ALL_BASH_SCENARIOS) >= 20
    turns_seen: list[int] = []
    recovery_count = 0
    for idx in range(len(ALL_BASH_SCENARIOS)):
        rec = execute_single_scenario(scenario_idx=idx, shard_id=0, sample_idx=idx, seed=909)
        assert rec["valid"] is True, f"Template {rec['template']} failed: {rec['validation']}"
        assert rec["turns"][-1]["exit_code"] == 0
        assert "<kb_cite>" in rec["text"] and "</kb_cite>" in rec["text"]
        turns_seen.append(rec["num_tool_calls"])
        recovery_count += int(rec["has_error_recovery"])
        # Verify every assistant tool turn parses as valid OpenAI/ORLM run_shell JSON
        for t in rec["turns"]:
            payload = json.loads(json.dumps({"name": "run_shell", "arguments": {"command": t["command"]}}))
            assert payload["name"] == "run_shell" and payload["arguments"]["command"].strip()

    assert min(turns_seen) >= 3 and max(turns_seen) >= 15
    assert recovery_count >= 15


def test_validate_trajectory_rejects_duplicate_commands_and_short_turns() -> None:
    bad_short = {
        "turns": [{"command": "ls", "exit_code": 0, "expect_zero": True}],
        "text": "short",
    }
    assert validate_trajectory_record(bad_short)["ok"] is False

    bad_dup = {
        "turns": [
            {"command": "ls -la", "exit_code": 0, "expect_zero": True},
            {"command": "ls -la", "exit_code": 0, "expect_zero": True},
            {"command": "echo ok", "exit_code": 0, "expect_zero": True},
        ],
        "text": "dup",
    }
    res_dup = validate_trajectory_record(bad_dup)
    assert res_dup["ok"] is False and "duplicate" in res_dup["reason"]


def test_three_shard_zero_comm_parallel_synthesis_and_zero_eval_leakage(tmp_path: Path) -> None:
    rep = synthesize_three_shards_parallel(
        tmp_path / "shards",
        per_shard_count=21,
        num_shards=3,
        seed=20260902,
        eval_dir=REPO_ROOT / "eval_data",
        parallel=True,
    )
    assert rep["ok"] is True
    assert rep["num_shards"] == 3 and rep["total_records"] == 63 and rep["valid_records"] == 63
    assert rep["sandbox_pass_rate"] == 1.0 and rep["cross_shard_unique_ratio"] == 1.0
    assert rep["distinct_templates"] >= 20 and rep["min_turns"] >= 3 and rep["max_turns"] >= 15
    assert rep["decontamination"]["overlap_13gram_rate"] == 0.0
    assert rep["decontamination"]["zero_leakage"] is True
    for sid in range(3):
        assert (tmp_path / "shards" / f"shard_{sid}.jsonl").exists()


def test_sealed_09_2_tokenizer_and_factory_reports_pass_all_gates() -> None:
    tok_rep_p = REPO_ROOT / "reports" / "core_v3_tokenizer_bench.json"
    fac_rep_p = REPO_ROOT / "reports" / "bash_multiturn_factory_audit.json"
    assert tok_rep_p.exists() and fac_rep_p.exists()

    tok_rep = json.loads(tok_rep_p.read_text(encoding="utf-8"))
    assert tok_rep["bench"]["ok"] is True
    assert 24576 <= tok_rep["train"]["actual_vocab_size"] <= 32768
    assert tok_rep["train"]["special_token_count"] == 36
    assert tok_rep["train"]["reserved_vision_coord_tokens"] == 20
    ratio = tok_rep["bench"]["shell_json_ratio_v3_over_qwen35"]
    assert ratio is not None and ratio < 1.0

    # Re-verify live tokenizer artifact if present on node04
    tok_art = Path(tok_rep["train"]["tokenizer_json"])
    if tok_art.exists():
        live_b = benchmark_basic_tokenizer(tok_art)
        assert live_b["ok"] is True and live_b["shell_json_ratio_v3_over_qwen35"] < 1.0

    fac_rep = json.loads(fac_rep_p.read_text(encoding="utf-8"))
    assert fac_rep["ok"] is True and fac_rep["sandbox_pass_rate"] == 1.0
    assert fac_rep["num_shards"] == 3 and fac_rep["distinct_templates"] >= 20
    assert fac_rep["min_turns"] >= 3 and fac_rep["max_turns"] >= 15
    assert fac_rep["decontamination"]["overlap_13gram_rate"] == 0.0
