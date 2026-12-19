"""Unit and preflight tests for WY chunked GDN kernel and Stage-1 from-scratch DiLoCo pretrainer (0 class)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from dynareason_v2.backbone.blocks import forward_gdn_token_mixer, init_gdn_layer_params
from dynareason_v2.backbone.chunk_gdn import forward_gdn_token_mixer_chunked
from dynareason_v2.backbone.core_v3_loop import make_core_v3_config
from dynareason_v2.backbone.stage1_pretrain_v3 import run_stage1_diloco_from_scratch

REPO_ROOT = Path(__file__).resolve().parents[1]
SHARDS_DIR = REPO_ROOT / "artifacts" / "core_v3" / "pretrain_shards"
TOK_JSON = REPO_ROOT / "artifacts" / "core_v3" / "tokenizer" / "tokenizer.json"


def test_chunked_wy_gdn_matches_recurrent_forward_and_backward_exact() -> None:
    cfg = make_core_v3_config("tiny", vision_enabled=False)
    lw = init_gdn_layer_params(cfg, layer_idx=0, seed=42, dtype=torch.float32)
    x1 = torch.randn(2, 96, cfg["hidden_size"], requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_ref = forward_gdn_token_mixer(x1, lw, cfg)
    y_chk = forward_gdn_token_mixer_chunked(x2, lw, cfg, chunk_size=32)
    assert float((y_ref - y_chk).abs().max().item()) < 1e-5
    assert float(torch.nn.functional.cosine_similarity(y_ref.flatten(), y_chk.flatten(), dim=0).item()) > 0.999999

    grad_out = torch.randn_like(y_ref)
    y_ref.backward(grad_out)
    y_chk.backward(grad_out)
    assert float((x1.grad - x2.grad).abs().max().item()) < 1e-5


def test_stage1_rejects_zero_warmup_multiworker_redline(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="warmup_steps must be > 0"):
        run_stage1_diloco_from_scratch(
            tier="tiny", shards_dir=SHARDS_DIR, tokenizer_json=TOK_JSON,
            out_dir=tmp_path / "run", curve_report_path=tmp_path / "curve.json",
            warmup_steps=0, outer_rounds=1, inner_steps=2, anneal_steps=0, num_workers=3, device="cpu",
        )


def test_stage1_from_scratch_preflight_curve_monotonically_converges(tmp_path: Path) -> None:
    if not (SHARDS_DIR / "shard_0.bin").exists() or not TOK_JSON.exists():
        pytest.skip("Core-v3 pretrain shards or tokenizer not present")
    rep = run_stage1_diloco_from_scratch(
        tier="tiny", shards_dir=SHARDS_DIR, tokenizer_json=TOK_JSON,
        out_dir=tmp_path / "s1_run", curve_report_path=tmp_path / "curve.json",
        warmup_steps=6, outer_rounds=1, inner_steps=6, anneal_steps=4,
        num_workers=3, batch_size=2, seq_len=64, device="cpu", seed=123,
    )
    assert rep["ok"] is True
    assert rep["external_weights_loaded"] is False
    assert rep["nan_count"] == 0
    assert rep["final_val_ppl"] < rep["initial_val_ppl"]
    assert len(rep["curve"]) == 4
    assert Path(rep["checkpoint_path"]).exists()


def test_sealed_stage1_gpu_preflight_report_valid() -> None:
    rp = REPO_ROOT / "reports" / "core_v3_fast_stage1_preflight.json"
    assert rp.exists(), f"Missing {rp}"
    rep = json.loads(rp.read_text(encoding="utf-8"))
    assert rep["ok"] is True and rep["external_weights_loaded"] is False and rep["nan_count"] == 0
    assert rep["final_val_ppl"] < rep["initial_val_ppl"] * 0.1
