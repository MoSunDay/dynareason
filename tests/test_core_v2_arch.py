"""Comprehensive tests for DynaReason-Core-v2 (<1B) architecture, tokenizer, autograd, and live ORLM parity (0 class)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.config import (
    CORE_V2_SPECIAL_TOKENS,
    count_core_v2_params,
    make_core_v2_config,
    make_core_v2_tiny_config,
)
from dynareason_v2.backbone.model import (
    count_instantiated_params,
    forward_core_v2,
    init_core_v2_params,
    verify_core_v2_orlm_parity,
)
from dynareason_v2.backbone.tokenizer_train import benchmark_tokenizer_compression
from dynareason_v2.moe.hook_layer import pack_bank_for_forward

REPO_ROOT = Path(__file__).resolve().parents[1]
ORLM_BIN = Path("/root/orlm/zig-out/bin/orlm")
TOK_DIR = REPO_ROOT / "artifacts" / "core_v2" / "tokenizer"


def _iter_leaf_tensors(obj: Any):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_leaf_tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _iter_leaf_tensors(v)


def test_core_v2_param_budget_under_1b_and_exact_tiny_match() -> None:
    full_cfg = make_core_v2_config()
    bd = count_core_v2_params(full_cfg)
    assert bd["total_params"] < 1_000_000_000, f"Core-v2 must be <1B, got {bd['total_params']}"
    assert 700_000_000 <= bd["total_params"] <= 850_000_000
    assert bd["embed_params"] / bd["total_params"] < 0.08
    assert bd["text_backbone_params"] + bd["vision_params"] + bd["native_hooks_params"] == bd["total_params"]
    assert full_cfg["vocab_size"] == 40960
    assert full_cfg["layer_types"].count("linear_attention") == 18
    assert full_cfg["layer_types"].count("full_attention") == 6

    tiny_cfg = make_core_v2_tiny_config()
    tiny_params = init_core_v2_params(tiny_cfg, seed=13, include_vision=True, include_hooks=True, dtype=torch.float32)
    analytic = count_core_v2_params(tiny_cfg)
    actual = count_instantiated_params(tiny_params)
    assert analytic["text_backbone_params"] == actual["text_backbone_params"]
    assert analytic["vision_params"] == actual["vision_params"]
    assert analytic["native_hooks_params"] == actual["native_hooks_params"]
    assert analytic["total_params"] == actual["total_params"]


def test_core_v2_text_multimodal_loop_and_hook_autograd() -> None:
    cfg = make_core_v2_tiny_config()
    params = init_core_v2_params(cfg, seed=17, include_vision=True, include_hooks=True, dtype=torch.float32)
    for t in _iter_leaf_tensors(params):
        t.requires_grad_(True)

    # Activate hooks by giving gamma a non-zero initial value in this autograd probe.
    for h_idx in cfg["hook_layers"]:
        params["hooks"][h_idx]["gamma"] = torch.tensor(0.25, requires_grad=True)

    # Build a real 2-shard .dkw v2-schema Ontology-MoE bank via pack_bank_for_forward.
    n_slots, n_shards, d = len(cfg["hook_layers"]), 2, int(cfg["hidden_size"])
    d_r, r_rule, r_fact = int(cfg["router_dim"]), int(cfg["rank_rule"]), int(cfg["fact_dim"])
    g = torch.Generator().manual_seed(99)
    shards = []
    for si in range(n_shards):
        shards.append({
            "shard_id": f"shard_{si}",
            "tensors": {
                "router_key": torch.nn.functional.normalize(torch.randn((d_r,), generator=g), dim=0),
                "rule_u_gate": torch.randn((n_slots, r_rule, d), generator=g) * 0.05,
                "rule_u_up": torch.randn((n_slots, r_rule, d), generator=g) * 0.05,
                "rule_v_down": torch.randn((n_slots, d, r_rule), generator=g) * 0.05,
                "fact_k_subj": torch.nn.functional.normalize(torch.randn((4, r_fact), generator=g), dim=-1),
                "fact_k_rel": torch.nn.functional.normalize(torch.randn((4, r_fact), generator=g), dim=-1),
                "fact_v_obj": torch.randn((4, d), generator=g) * 0.05,
                "fact_mask": torch.ones((4,), dtype=torch.bool),
            },
        })
    onto_bank = pack_bank_for_forward(shards)

    # 1) Pure text + loop T=2 + zero-mount baseline check
    ids_txt = torch.tensor([[1, 24, 55, 89, 2]], dtype=torch.long)
    out_t1 = forward_core_v2(ids_txt, params, cfg, onto_bank=None, loop_steps=1)
    out_t2 = forward_core_v2(ids_txt, params, cfg, onto_bank=None, loop_steps=2)
    assert out_t1["logits"].shape == (1, 5, int(cfg["vocab_size"]))
    assert out_t2["loop_steps"] == 2
    assert torch.isfinite(out_t2["logits"]).all()
    assert not torch.allclose(out_t1["logits"], out_t2["logits"])

    # 2) Multimodal image+text + Ontology-MoE hooks + full backward pass
    img_id = int(cfg["special_tokens"]["<image_pad>"])
    vs_id, ve_id = int(cfg["special_tokens"]["<vision_start>"]), int(cfg["special_tokens"]["<vision_end>"])
    grid_h, grid_w = 4, 4  # 16 patches -> 2x2 merge -> 4 vision tokens
    ids_mm = torch.tensor([[1, vs_id, img_id, img_id, img_id, img_id, ve_id, 42, 77, 2]], dtype=torch.long)
    vcfg = cfg["vision"]; patch_dim = int(vcfg["in_channels"]) * int(vcfg["temporal_patch_size"]) * int(vcfg["patch_size"]) ** 2
    pix = torch.randn((grid_h * grid_w, patch_dim), generator=g)

    out_mm = forward_core_v2(
        ids_mm,
        params,
        cfg,
        pixel_values=pix,
        grid_h=grid_h,
        grid_w=grid_w,
        onto_bank=onto_bank,
        loop_steps=2,
        top_k=2,
        abstain_threshold=0.0,
    )
    assert out_mm["vision_tokens"] is not None and int(out_mm["vision_tokens"].shape[0]) == 4
    assert len(out_mm["hook_diag"]) == len(cfg["hook_layers"])
    assert torch.isfinite(out_mm["logits"]).all()

    loss = out_mm["logits"][:, :-1, :].pow(2).mean()
    loss.backward()

    assert params["embed_tokens.weight"].grad is not None
    assert float(params["embed_tokens.weight"].grad.abs().sum().item()) > 0.0
    assert params["vision"]["patch_embed.proj.weight"].grad is not None
    assert float(params["vision"]["patch_embed.proj.weight"].grad.abs().sum().item()) > 0.0
    for h_idx in cfg["hook_layers"]:
        assert params["hooks"][h_idx]["gamma"].grad is not None
        assert float(params["hooks"][h_idx]["gamma"].grad.abs().item()) > 0.0


def test_compact_40960_tokenizer_specials_and_compression() -> None:
    tok_json = TOK_DIR / "tokenizer.json"
    assert tok_json.exists(), f"Missing trained tokenizer at {tok_json}"
    tok = Tokenizer.from_file(str(tok_json))
    assert tok.get_vocab_size() == 40960

    vocab = tok.get_vocab()
    for idx, s in enumerate(CORE_V2_SPECIAL_TOKENS):
        assert vocab.get(s) == idx, f"Special token {s} expected id {idx}, got {vocab.get(s)}"

    sample = "<|im_start|>user\n请检查 <tool_call>{\"cmd\":\"ls -la\"}</tool_call> 状态<|im_end|>"
    enc = tok.encode(sample)
    assert enc.ids[0] == vocab["<|im_start|>"]
    assert vocab["<tool_call>"] in enc.ids
    assert enc.ids[-1] == vocab["<|im_end|>"]
    assert "ls -la" in tok.decode(enc.ids, skip_special_tokens=False)

    bench = benchmark_tokenizer_compression(tok_json)
    assert bench["core_v2_vocab"] == 40960
    if bench["qwen_vocab"] is not None:
        assert bench["overall"]["token_ratio_v2_over_qwen"] <= 1.02
        assert bench["domains"]["zh_logic"]["core_v2_chars_per_tok"] >= 1.45
        assert bench["domains"]["code_multi"]["token_ratio_v2_over_qwen"] <= 1.00

    rep_path = REPO_ROOT / "reports" / "core_v2_tokenizer_bench.json"
    assert rep_path.exists()
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["tokenizer"]["actual_vocab_size"] == 40960


@pytest.mark.skipif(not ORLM_BIN.exists(), reason="ORLM binary not present on this host")
def test_core_v2_orlm_dump_hidden_parity_gdn_and_hybrid_multimodal() -> None:
    # 1) Pure 3-layer GatedDeltaNet stack: strict max_abs_hidden < 1e-4
    cfg_gdn = make_core_v2_tiny_config()
    cfg_gdn["num_hidden_layers"] = 3
    cfg_gdn["layer_types"] = ("linear_attention", "linear_attention", "linear_attention")
    cfg_gdn["hook_layers"] = ()
    p_gdn = init_core_v2_params(cfg_gdn, seed=42, include_vision=False, include_hooks=False, dtype=torch.bfloat16)
    res_gdn = verify_core_v2_orlm_parity(
        p_gdn, cfg_gdn, orlm_bin=str(ORLM_BIN), tokenizer_dir=TOK_DIR, token_ids=[10, 11, 12], include_vision=False
    )
    assert res_gdn["passed"] is True, res_gdn
    assert res_gdn["max_abs_hidden"] < 1e-4, res_gdn
    assert res_gdn["cos_hidden"] > 0.999999, res_gdn

    # 2) Full 4-layer Hybrid (3 GDN + 1 Full-Attn) + ViT weights loaded by ORLM without --no-vision
    cfg_hyb = make_core_v2_tiny_config()
    p_hyb = init_core_v2_params(cfg_hyb, seed=42, include_vision=True, include_hooks=True, dtype=torch.bfloat16)
    res_hyb = verify_core_v2_orlm_parity(
        p_hyb, cfg_hyb, orlm_bin=str(ORLM_BIN), tokenizer_dir=TOK_DIR, token_ids=[10, 11, 12], include_vision=True
    )
    assert res_hyb["passed"] is True, res_hyb
    assert res_hyb["vision_loaded"] is True, res_hyb
    assert res_hyb["mean_abs_hidden"] < 1e-4, res_hyb
    assert res_hyb["max_abs_hidden"] < 3e-4, res_hyb
    assert res_hyb["cos_hidden"] > 0.99999, res_hyb
    assert res_hyb["max_abs_logits"] < 1.5e-3, res_hyb
    assert res_hyb["cos_logits"] > 0.99999, res_hyb


def test_core_v2_pure_functional_zero_class_and_line_budgets() -> None:
    limits = {
        REPO_ROOT / "docs" / "v2" / "CORE_V2_ARCH.md": 350,
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "config.py": 380,
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "blocks.py": 380,
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "vision_frontend.py": 380,
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "model.py": 380,
        REPO_ROOT / "src" / "dynareason_v2" / "backbone" / "tokenizer_train.py": 260,
        REPO_ROOT / "tests" / "test_core_v2_arch.py": 240,
    }
    for path, max_lines in limits.items():
        assert path.exists(), f"Missing deliverable: {path}"
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        assert len(lines) <= max_lines, f"{path.name} has {len(lines)} lines > {max_lines}"
        if path.suffix == ".py":
            tree = ast.parse(text)
            classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
            assert classes == [], f"Pure-functional rule violated in {path.name}: {classes}"
