"""Unit and sealed-gate tests for Core-v3 Stage-2 progressive multi-turn SFT & 3xV100 DiLoCo (0 class)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import flatten_core_v3_state
from dynareason_v2.backbone.stage2_sft_v3 import run_stage2_sft_annealing
from dynareason_v2.data_pipeline.filters import audit_corpus_decontamination, build_eval_ngram_index
from dynareason_v2.data_pipeline.stage2_logic_cli_synth import (
    gen_bilingual_logic_sft_samples,
    gen_linux_cli_sft_samples,
    gen_multibug_sandbox_trajectories,
)
from dynareason_v2.data_pipeline.stage2_sft_corpus import encode_chatml_assistant_only_labels

REPO_ROOT = Path(__file__).resolve().parents[1]
TOK_JSON = REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards" / "tokenizer.json"


def test_assistant_only_masking_zero_tool_response_leak() -> None:
    if not TOK_JSON.exists():
        pytest.skip("Open-Qwen Core-v3 tokenizer not present")
    tok = Tokenizer.from_file(str(TOK_JSON))
    sample = (
        "<|im_start|>system\nYou are an agent.<|im_end|>\n"
        "<|im_start|>user\nInspect files.<|im_end|>\n"
        '<|im_start|>assistant\n<think>List dir.</think>\n{"name":"run_shell","arguments":{"command":"ls -la"}}<|im_end|>\n'
        '<|im_start|>user\n<tool_response>\n{"exit_code":0,"stdout":"app.py","stderr":""}\n</tool_response><|im_end|>\n'
        "<|im_start|>assistant\n<think>Done.</think>\nFound app.py.<|im_end|>"
    )
    enc = encode_chatml_assistant_only_labels(sample, tok, max_len=512, vocab_size=32768)
    assert enc["assistant_turns"] == 2
    assert enc["assistant_tokens"] > 10
    assert enc["masked_tokens"] > 20
    assert enc["tool_response_unmasked_tokens"] == 0
    unmasked_ids = [tid for tid, lb in zip(enc["input_ids"], enc["labels"]) if lb != -100]
    decoded_unmasked = tok.decode(unmasked_ids, skip_special_tokens=False)
    assert "<tool_response>" not in decoded_unmasked
    assert "app.py" in decoded_unmasked
    assert "run_shell" in decoded_unmasked


def test_stage2_procedural_generators_and_multibug_sandbox_valid() -> None:
    rng = random.Random(20261002)
    logic = gen_bilingual_logic_sft_samples(rng, 16, shard_id=0)
    cli = gen_linux_cli_sft_samples(rng, 16, shard_id=0)
    mb = gen_multibug_sandbox_trajectories(shard_id=0, count=2, seed=20261002)
    assert len(logic) == 16 and len(cli) == 16 and len(mb) == 2
    assert all(int(r["num_turns"]) >= 5 for r in mb)
    eval_idx = build_eval_ngram_index(REPO_ROOT / "eval_data", n=13)
    decontam = audit_corpus_decontamination(mb, eval_idx, text_key="text")
    assert decontam["zero_leakage"] is True


def test_stage2_diloco_tiny_cpu_smoke(tmp_path: Path) -> None:
    if not TOK_JSON.exists():
        pytest.skip("Open-Qwen Core-v3 tokenizer not present")
    cfg = make_core_v3_config("tiny", vision_enabled=False)
    params = init_core_v3_params(cfg, seed=7, dtype=torch.float32)
    s1_ckpt = tmp_path / "s1.pt"
    torch.save({"model": flatten_core_v3_state(params), "meta": {"tier": "tiny"}}, s1_ckpt)

    rng = random.Random(99)
    sdir = tmp_path / "shards"
    sdir.mkdir()
    recs = gen_bilingual_logic_sft_samples(rng, 12, shard_id=0) + gen_linux_cli_sft_samples(rng, 12, shard_id=0)
    for sid in range(3):
        (sdir / f"shard_{sid}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs[sid::3]) + "\n", encoding="utf-8")
    (sdir / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs[:4]) + "\n", encoding="utf-8")

    rep = run_stage2_sft_annealing(
        stage1_ckpt=s1_ckpt, shards_dir=sdir, tokenizer_json=TOK_JSON, out_dir=tmp_path / "out",
        tier="tiny", epochs=1, grad_accum=1, max_seq_len=128, max_lr=5e-4, min_lr=1e-4,
        diloco_workers=2, outer_every_steps=2, device="cpu", use_leaf_compile=False,
    )
    assert rep["nan_steps"] == 0
    assert Path(rep["stage2_ckpt"]).exists()
    assert len(rep["merge_history"]) == 1


def test_sealed_stage2_sft_report_passes_all_10_2_gates() -> None:
    rp = REPO_ROOT / "reports" / "core_v3_stage2_sft.json"
    assert rp.exists(), f"Missing {rp}"
    rep = json.loads(rp.read_text(encoding="utf-8"))
    assert rep["ok"] is True and all(rep["gates"].values())
    assert rep["corpus_audit"]["zero_leakage"] is True
    assert rep["corpus_audit"]["overlap_13gram_rate"] == 0.0
    assert rep["corpus_audit"]["mask_tool_response_unmasked_tokens"] == 0
    assert rep["train_summary"]["nan_steps"] == 0
    assert rep["stage2_sft_eval"]["terminal_agentic_v1"]["json_format_valid_rate"] >= 0.98
    assert rep["stage2_sft_eval"]["terminal_agentic_v1"]["tool_response_fabricated"] == 0
    assert rep["bilingual_logic_delta"] > 0.0
    sbx = rep["live_unseen_multibug_sandbox"]
    assert sbx["passed"] is True and sbx["consecutive_tool_turns"] >= 5 and sbx["tool_response_fabricated"] == 0
    assert rep["orlm_live_verify"]["ok"] is True
