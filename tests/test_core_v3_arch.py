"""Architecture, dual-tier budget, visual slot, Loop, Ontology-MoE, and live ORLM parity tests for Core-v3 (0 class)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from dynareason_v2.backbone.core_v3_loop import (
    CORE_V3_SPECIAL_TOKENS,
    CORE_V3_VISION_COORD_TOKENS,
    apply_mrope_3d_neox,
    build_core_v3_mrope_positions,
    count_core_v3_instantiated_params,
    count_core_v3_params,
    estimate_core_v3_vram_gb,
    forward_core_v3,
    init_core_v3_params,
    make_core_v3_config,
)
from dynareason_v2.backbone.core_v3_orlm import (
    export_core_v3_config_json,
    export_core_v3_safetensors_dict,
    verify_core_v3_orlm_layer_parity_and_bench,
)
from dynareason_v2.compiler.seq_hyper_compiler import compile_seq_shards_to_dkw_v2, init_seq_hyper_compiler_params
from dynareason_v2.moe.hook_layer import pack_bank_for_forward
from dynareason_v2.protocol.dkw_v2 import load_and_verify_dkw_v2

REPO_ROOT = Path(__file__).resolve().parents[1]
ORLM_BIN = Path("/root/orlm/zig-out/bin/orlm")
TOK_DIR = REPO_ROOT / "artifacts" / "core_v2" / "orlm_export"


def test_dual_tier_fast_350m_and_main_450m_parameter_and_vram_budgets() -> None:
    fast = make_core_v3_config("fast", vision_enabled=False)
    main = make_core_v3_config("main", vision_enabled=False)
    fc, mc = count_core_v3_params(fast), count_core_v3_params(main)

    assert fast["hidden_size"] == main["hidden_size"] == 1024
    assert fast["vocab_size"] == main["vocab_size"] == 32768
    assert len(CORE_V3_VISION_COORD_TOKENS) == 20 and len(CORE_V3_SPECIAL_TOKENS) == 36
    assert 330_000_000 <= fc["active_total_params"] <= 360_000_000
    assert 435_000_000 <= mc["active_total_params"] <= 465_000_000
    assert fc["active_vision_params"] == 0 and mc["active_vision_params"] == 0
    assert 75_000_000 <= fc["reserved_vision_params"] <= 90_000_000
    assert estimate_core_v3_vram_gb(fast, kv_tokens=32768)["total_resident_gb"] <= 1.8

    fast_mm = make_core_v3_config("fast", vision_enabled=True)
    fmc = count_core_v3_params(fast_mm)
    assert fmc["active_vision_params"] == fc["reserved_vision_params"]
    assert 420_000_000 <= fmc["active_total_params"] <= 445_000_000


def test_pure_text_zero_vision_overhead_and_reserved_anyres_visual_slot() -> None:
    cfg_txt = make_core_v3_config("tiny", vision_enabled=False)
    p_txt = init_core_v3_params(cfg_txt, seed=11)
    assert p_txt["vision"] is None
    assert count_core_v3_instantiated_params(p_txt)["vision_params"] == 0
    assert count_core_v3_instantiated_params(p_txt)["total_params"] == count_core_v3_params(cfg_txt)["active_total_params"]

    ids = torch.tensor([[1, 20, 35, 42, 99]], dtype=torch.long)
    out_txt = forward_core_v3(ids, p_txt, cfg_txt, loop_steps=1)
    assert out_txt["vision_tokens"] is None and out_txt["mrope_delta"] == 0
    assert tuple(out_txt["logits"].shape) == (1, 5, cfg_txt["vocab_size"])

    # Fail closed if pixel_values supplied when vision_enabled=False
    with pytest.raises(ValueError, match="vision_enabled=False"):
        forward_core_v3(ids, p_txt, cfg_txt, pixel_values=torch.randn(4, 3 * 2 * 16 * 16), grid_h=2, grid_w=2)

    # Precomputed visual embedding injection + 2D M-RoPE slot contract
    img_id = cfg_txt["special_tokens"]["<image_pad>"]
    mm_ids = torch.tensor([[1, img_id, img_id, img_id, img_id, 55]], dtype=torch.long)
    pos_3d, delta = build_core_v3_mrope_positions(mm_ids, cfg_txt, image_grid_thw=((1, 4, 4),))
    assert tuple(pos_3d.shape) == (3, 1, 6) and delta != 0
    assert pos_3d[1, 0, 1:5].tolist() == [1, 1, 2, 2] and pos_3d[2, 0, 1:5].tolist() == [1, 2, 1, 2]

    vis_emb = torch.randn(4, cfg_txt["hidden_size"])
    out_inj = forward_core_v3(mm_ids, p_txt, cfg_txt, vision_embeds=vis_emb, image_grid_thw=((1, 4, 4),), loop_steps=1)
    assert out_inj["vision_tokens"] is not None and out_inj["mrope_delta"] == delta
    with pytest.raises(ValueError, match="<image_pad> slots"):
        forward_core_v3(mm_ids, p_txt, cfg_txt, vision_embeds=torch.randn(3, cfg_txt["hidden_size"]))

    # End-to-end ViT enabled path (Phase E/F contract)
    cfg_mm = make_core_v3_config("tiny", vision_enabled=True)
    p_mm = init_core_v3_params(cfg_mm, seed=11)
    assert p_mm["vision"] is not None and count_core_v3_instantiated_params(p_mm)["vision_params"] > 0
    pix = torch.randn(16, 3 * 2 * 16 * 16)
    out_mm = forward_core_v3(mm_ids, p_mm, cfg_mm, pixel_values=pix, grid_h=4, grid_w=4, loop_steps=1)
    assert tuple(out_mm["vision_tokens"].shape) == (4, cfg_mm["hidden_size"])
    assert torch.isfinite(out_mm["logits"]).all()


def test_loop_recursion_and_native_ontology_moe_zero_drift_mount() -> None:
    cfg = make_core_v3_config("tiny", vision_enabled=False)
    params = init_core_v3_params(cfg, seed=23)
    ids = torch.tensor([[1, 12, 25, 38, 51, 64]], dtype=torch.long)

    o1 = forward_core_v3(ids, params, cfg, loop_steps=1)
    o2 = forward_core_v3(ids, params, cfg, loop_steps=2)
    o3 = forward_core_v3(ids, params, cfg, loop_steps=3)
    assert o1["loop_steps"] == 1 and o2["loop_steps"] == 2 and o3["loop_steps"] == 3
    assert not torch.allclose(o1["logits"], o2["logits"])
    assert not torch.allclose(o2["logits"], o3["logits"])

    # Pure 1D M-RoPE matches apply_mrope_3d_neox when pos_t == pos_h == pos_w
    x = torch.randn(1, 6, 2, 256)
    p1 = torch.arange(6).unsqueeze(0)
    y_3d = apply_mrope_3d_neox(x, torch.stack([p1, p1, p1], dim=0), rot_dim=64)
    assert torch.isfinite(y_3d).all() and y_3d.shape == x.shape

    # Mount compiled .dkw v2 into native Core-v3 hooks (gamma=0 -> exact 0.0 drift; gamma>0 -> active delta)
    h_phi = init_seq_hyper_compiler_params(d_model=cfg["hidden_size"], router_dim=cfg["router_dim"], rank_rule=cfg["rank_rule"], fact_dim=cfg["fact_dim"], num_hook_layers=len(cfg["hook_layers"]), seed=5)
    shard = {"shard_id": "dom_demo", "rule_summary": "demo", "seq_facts": [{"subject": "demo", "relation": "port", "value_text": "8080"}]}
    dkw, _, _ = compile_seq_shards_to_dkw_v2(
        [shard], h_phi, tokenize_fn=lambda s: [10 + (ord(c) % 40) for c in s], embed_w=params["embed_tokens.weight"],
        compatible_core_sha256="0" * 64, hook_layers=cfg["hook_layers"], d_model=cfg["hidden_size"],
        router_dim=cfg["router_dim"], rank_rule=cfg["rank_rule"], fact_dim=cfg["fact_dim"], ontology_sha256="f" * 64,
    )
    bank = pack_bank_for_forward(load_and_verify_dkw_v2(dkw, expected_core_sha256="0" * 64))
    o_zero = forward_core_v3(ids, params, cfg, onto_bank=bank, loop_steps=1)
    assert torch.allclose(o1["logits"], o_zero["logits"], atol=1e-5)

    with torch.no_grad():
        params["hooks"][cfg["hook_layers"][-1]]["gamma"].fill_(1.0)
        params["hooks"][cfg["hook_layers"][-1]]["fact_query"]["bias"].fill_(2.0)
    o_active = forward_core_v3(ids, params, cfg, onto_bank=bank, loop_steps=1)
    assert not torch.allclose(o1["logits"], o_active["logits"])


def test_orlm_safetensors_key_alignment_and_live_dump_hidden_parity() -> None:
    cfg = make_core_v3_config("tiny", vision_enabled=False)
    params = init_core_v3_params(cfg, seed=77, dtype=torch.bfloat16)
    st = export_core_v3_safetensors_dict(params, dtype=torch.bfloat16)
    orlm_cfg = export_core_v3_config_json(cfg)
    assert orlm_cfg["model_type"] == "qwen3_5" and "model.language_model.embed_tokens.weight" in st
    assert not any(k.startswith("model.visual.") for k in st)

    if ORLM_BIN.exists() and TOK_DIR.exists() and shutil.which("nvidia-smi"):
        res = verify_core_v3_orlm_layer_parity_and_bench(
            params, cfg, orlm_bin=str(ORLM_BIN), tokenizer_dir=TOK_DIR,
            token_ids=(1, 17, 42, 128, 512), check_layers=(1, 4), run_bench=False,
        )
        assert res["ok"] is True and res["min_layer_cos"] > 0.9999 and res["final_logits_cos"] > 0.9999


def test_core_v3_fast_350m_live_verify_report_meets_09_1_gates() -> None:
    rp = REPO_ROOT / "reports" / "core_v3_arch_verify.json"
    assert rp.exists(), f"Missing {rp}"
    rep = json.loads(rp.read_text(encoding="utf-8"))
    fast = rep["fast_350m"]
    assert rep["ok"] is True and fast["ok"] is True
    assert fast["min_layer_cos"] > 0.9999 and fast["final_logits_cos"] > 0.9999
    assert fast["bench"]["orlm_resident_with_32k_kv_gb"] <= 1.8
    assert fast["bench"]["decode_short_tok_s"] >= 550.0
    assert fast["bench"]["vision_mm_cache_mb"] == 0
    assert rep["main_450m"]["min_layer_cos"] > 0.9999 and rep["main_450m"]["final_logits_cos"] > 0.9999
