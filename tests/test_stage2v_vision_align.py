"""Pure-functional unit tests for 12-2 Stage 2V multimodal alignment, fast cached decode & ORLM contract (0 class)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.anyres_screen_vit import make_anyres_vit_config, verify_orlm_vision_contract
from dynareason_v2.backbone.core_v3_config import make_core_v3_config
from dynareason_v2.backbone.core_v3_fast_decode import prefill_core_v3_cache, step_core_v3_cache
from dynareason_v2.backbone.core_v3_loop import forward_core_v3, init_core_v3_params
from dynareason_v2.backbone.stage2v_data_pack import (
    encode_mm_sequence,
    generate_universal_ui_scene,
    make_highres_ocr_spec,
    pack_batched_mm_queries,
    render_highres_ocr_screen,
)
from dynareason_v2.backbone.stage2v_dense_pretrain import (
    build_ocr_crop_dense_sample,
    build_ui_crop_dense_sample,
    build_universal_char_vocab,
    init_zero_residual_anyres_vit,
)
from dynareason_v2.backbone.stage2v_eval_orlm import bbox_iou, parse_point_and_bbox, point_in_bbox
from dynareason_v2.backbone.stage2v_vision_align import apply_mm_llm_updates

REPO_ROOT = Path(__file__).resolve().parents[1]
TOK_PATH = REPO_ROOT / "artifacts/core_v3/fast_text_release_350m/orlm_export/tokenizer.json"
OCR_EVAL_PATH = REPO_ROOT / "eval_data/pc_screen_ocr_v1.jsonl"


def test_12_2_pure_functional_zero_class_and_line_budgets() -> None:
    targets = (
        ("src/dynareason_v2/backbone/core_v3_fast_decode.py", 380),
        ("src/dynareason_v2/backbone/stage2v_data_pack.py", 380),
        ("src/dynareason_v2/backbone/stage2v_dense_pretrain.py", 380),
        ("src/dynareason_v2/backbone/stage2v_eval_orlm.py", 380),
        ("src/dynareason_v2/backbone/stage2v_vision_align.py", 380),
        ("src/dynareason_v2/backbone/stage2v_vision_ridge.py", 380),
        ("src/dynareason_v2/backbone/gui_actor_pointer.py", 380),
        ("tests/test_stage2v_vision_align.py", 200),
    )
    for rel, limit in targets:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert len(txt.splitlines()) <= limit, f"{rel} exceeded {limit} lines"
        cls = [n.name for n in ast.walk(ast.parse(txt, filename=rel)) if isinstance(n, ast.ClassDef)]
        assert cls == [], f"{rel} contains classes: {cls}"


def test_fast_cached_decode_matches_forward_core_v3_exact() -> None:
    cfg = make_core_v3_config("tiny", vision_enabled=True)
    params = init_core_v3_params(cfg, seed=7, device="cpu", dtype=torch.float32)
    ids = [1, 16, 9, 18] + [11] * 16 + [10, 42, 43]
    vis = torch.randn(16, int(cfg["hidden_size"])) * 0.04
    grid = ((1, 8, 8),)
    with torch.no_grad():
        l0, cache = prefill_core_v3_cache(torch.tensor([ids]), params, cfg, vision_embeds=vis, image_grid_thw=grid)
        r0 = forward_core_v3(torch.tensor([ids]), params, cfg, vision_embeds=vis, image_grid_thw=grid, loop_steps=1)["logits"][0, -1]
        assert float((l0[0] - r0).abs().max()) < 1e-4
        nxt = int(l0[0].argmax().item())
        l1, _ = step_core_v3_cache(torch.tensor([[nxt]]), cache, params, cfg)
        r1 = forward_core_v3(torch.tensor([ids + [nxt]]), params, cfg, vision_embeds=vis, image_grid_thw=grid, loop_steps=1)["logits"][0, -1]
        assert float((l1[0] - r1).abs().max()) < 1e-4
        assert int(l1[0].argmax()) == int(r1.argmax())


def test_zero_residual_vit_init_and_dense_crop_targets() -> None:
    cfg = make_core_v3_config("fast", vision_enabled=True)
    vit_cfg = make_anyres_vit_config(cfg)
    vis = init_zero_residual_anyres_vit(vit_cfg, seed=42)
    contract = verify_orlm_vision_contract(vis, vit_cfg)
    assert contract["passed"] is True and contract["actual_tensors"] == 129
    for bi in range(10):
        assert float(vis[f"model.visual.blocks.{bi}.attn.proj.weight"].abs().max()) == 0.0
        assert float(vis[f"model.visual.blocks.{bi}.mlp.linear_fc2.weight"].abs().max()) == 0.0

    tok = Tokenizer.from_file(str(TOK_PATH))
    chars, c2i, tids = build_universal_char_vocab(tok)
    assert len(chars) >= 250 and len(chars) == len(tids)
    sc = generate_universal_ui_scene(shard_id=0, index=5, use_universal_labels=True)
    ui_s = build_ui_crop_dense_sample(sc, vit_cfg, c2i)
    assert ui_s["crops_u8"].shape == (4, 3, 352, 640)
    assert ui_s["y_char"].sum() > 20 and ui_s["box_mask"].sum() > 20
    ocr_sp = make_highres_ocr_spec(split="train", shard_id=1, index=3)
    ocr_s = build_ocr_crop_dense_sample(ocr_sp, vit_cfg, c2i)
    assert ocr_s["crops_u8"].shape == (4, 3, 352, 640) and ocr_s["y_char"].sum() > 20


def test_frozen_ocr_eval_suite_zero_overlap_and_coord_parsing() -> None:
    assert OCR_EVAL_PATH.exists()
    rows = [json.loads(ln) for ln in OCR_EVAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 100
    eval_sigs = {r["spec_sha256"] for r in rows}
    eval_codes = {r["expected_answer"] for r in rows if r["category"] == "error_code"}
    for i in range(120):
        tr = make_highres_ocr_spec(split="train", shard_id=i % 3, index=i)
        assert tr["spec_sha256"] not in eval_sigs
        assert tr["all_queries"][0][1] not in eval_codes
    assert render_highres_ocr_screen(rows[0]).shape == (1080, 1920, 3)

    pt, bx = parse_point_and_bbox("<click><point>500,400</point><bbox>480,380,520,420</bbox>")
    assert pt == [500, 400] and bx == [480, 380, 520, 420]
    assert point_in_bbox(pt, bx) is True and abs(bbox_iou(bx, bx) - 1.0) < 1e-6

    # Verify apply_mm_llm_updates never mutates pure-text embed_tokens rows outside [9:36]
    cfg_t = make_core_v3_config("tiny", vision_enabled=True)
    p0 = init_core_v3_params(cfg_t, seed=3, device="cpu", dtype=torch.float32)
    delta = {"embed_tokens.special_mm": torch.ones((27, int(cfg_t["hidden_size"]))) * 0.5}
    p1 = apply_mm_llm_updates(p0, delta)
    assert torch.equal(p0["embed_tokens.weight"][:9], p1["embed_tokens.weight"][:9])
    assert torch.equal(p0["embed_tokens.weight"][36:], p1["embed_tokens.weight"][36:])


def test_vision_ridge_helpers_and_frozen_prefix_vit() -> None:
    from dynareason_v2.backbone.anyres_screen_vit import extract_merged_patches_tensor, forward_anyres_vit_batch, init_anyres_vit_params
    from dynareason_v2.backbone.stage2v_vision_ridge import is_vis_key_trainable, merge_trainable_vis_diloco

    assert is_vis_key_trainable("model.visual.merger.linear_fc2.weight", 12) is True
    assert is_vis_key_trainable("model.visual.blocks.0.attn.qkv.weight", 12) is False
    assert is_vis_key_trainable("model.visual.blocks.11.attn.qkv.weight", 10) is True
    vcfg = make_anyres_vit_config(tier="tiny")
    vp = init_anyres_vit_params(vcfg, seed=5, dtype=torch.float32, device="cpu")
    for k, v in vp.items():
        v.requires_grad_(is_vis_key_trainable(k, 2))
    x = torch.randn(1, 3, 64, 64)
    out = forward_anyres_vit_batch(extract_merged_patches_tensor(x, vcfg), 4, 4, vp, vcfg, freeze_upto=2)
    out.sum().backward()
    assert vp["model.visual.merger.linear_fc2.weight"].grad is not None
    assert vp["model.visual.blocks.0.attn.qkv.weight"].grad is None
    mom = {k: torch.zeros_like(v) for k, v in vp.items() if is_vis_key_trainable(k, 2)}
    merged, _, _ = merge_trainable_vis_diloco(vp, [vp, vp, vp], mom, 2, outer_lr=0.7, nesterov_mu=0.9)
    assert torch.equal(merged["model.visual.blocks.0.attn.qkv.weight"], vp["model.visual.blocks.0.attn.qkv.weight"])


def test_gui_actor_pointer_forward_export_and_interleaved_replay(tmp_path: Path) -> None:
    from dynareason_v2.backbone.anyres_screen_vit import init_anyres_vit_params
    from dynareason_v2.backbone.gui_actor_pointer import (
        init_gui_actor_pointer_params, load_gui_actor_pointer, make_gui_actor_pointer_config,
        predict_pc_screen_coord_pointer, save_gui_actor_pointer,
    )
    from dynareason_v2.backbone.stage2v_data_pack import load_pure_text_replay_shard
    from dynareason_v2.data_pipeline.pc_ui_scene_renderer import generate_pc_ui_scene, render_scene_to_rgb_array

    cfg_t = {**make_core_v3_config("tiny", vision_enabled=True), "vocab_size": 32768}
    vcfg_t = make_anyres_vit_config(cfg_t, overrides={"global_max_side": 128, "crop_tile_w": 128, "crop_tile_h": 64, "max_crops": 4})
    llm_t = init_core_v3_params(cfg_t, seed=3, device="cpu", dtype=torch.float32)
    vis_t = init_anyres_vit_params(vcfg_t, seed=4, device="cpu", dtype=torch.float32)
    pcfg = make_gui_actor_pointer_config(d_model=32, num_heads=4, vis_dim=int(vcfg_t["hidden_size"]), llm_dim=int(cfg_t["hidden_size"]))
    pp = init_gui_actor_pointer_params(pcfg, seed=5, device="cpu")
    meta = save_gui_actor_pointer(pp, pcfg, tmp_path)
    pp2, pcfg2 = load_gui_actor_pointer(tmp_path, device="cpu")
    assert meta["param_count"] == sum(t.numel() for t in pp.values()) and pcfg2 == pcfg
    tok = Tokenizer.from_file(str(TOK_PATH))
    sc = generate_pc_ui_scene(domain="code_ide", width=320, height=180, theme="dark", dpi_scale=1.0, seed=7, split="train")
    pred = predict_pc_screen_coord_pointer(render_scene_to_rgb_array(sc), "Click 'Save'", llm_t, vis_t, pp2, cfg_t, vcfg_t, pcfg2, tok, torch.device("cpu"))
    pt, bx = parse_point_and_bbox(pred)
    assert pt is not None and bx is not None and len(pt) == 2 and len(bx) == 4
    rep = load_pure_text_replay_shard(0, max_items=40)
    assert len(rep) == 40 and any("run_shell" in post for _, post in rep) and any("<tool_response>" in post for _, post in rep)


def test_bpe_ocr_subword_tables_zero_overlap_and_trust_region() -> None:
    from tokenizers import Tokenizer
    from dynareason_v2.backbone.stage2v_data_pack import _EVAL_OCR_CN, _EVAL_OCR_RC, _EVAL_OCR_TAGS, make_highres_ocr_spec
    from dynareason_v2.backbone.stage2v_vision_ridge import ATTN_TRUST_REL_L2, clip_attn_delta_cpu, extract_ocr_bpe_subword_tables

    tok_p = Path("artifacts/core_v3/fast_text_release_350m/orlm_export/tokenizer.json")
    if tok_p.exists():
        tok = Tokenizer.from_file(str(tok_p))
        up, cn2 = extract_ocr_bpe_subword_tables(tok)
        assert len(up) >= 400 and len(cn2) >= 500
        for i in range(200):
            sp = make_highres_ocr_spec(split="train", shard_id=i % 3, index=i, bpe_tables=(up, cn2))
            ln1 = sp["lines"][1]["text"]
            tag = ln1.split("] ", 1)[1].split(":", 1)[0]
            cn = sp["lines"][2]["text"].split("状态提示: ", 1)[1].split(" |", 1)[0]
            assert tag not in _EVAL_OCR_TAGS
            assert cn not in _EVAL_OCR_CN
            assert int(ln1.split("rc=")[1].split()[0]) not in _EVAL_OCR_RC
            assert int(ln1.split("port=")[1]) % 7 != 0

    ref = torch.ones((8, 8), dtype=torch.float32)
    base = {"layers": [{"self_attn.q_proj.weight": ref}]}
    delta = {"layers.0.self_attn.q_proj.weight": ref * 2.0, "embed_tokens.special_mm": torch.zeros((4, 8))}
    clipped, did_clip = clip_attn_delta_cpu(delta, base, max_rel_l2=ATTN_TRUST_REL_L2)
    assert did_clip is True
    rel = (clipped["layers.0.self_attn.q_proj.weight"] - ref).norm().item() / ref.norm().item()
    assert abs(rel - ATTN_TRUST_REL_L2) < 1e-4
    assert torch.equal(clipped["embed_tokens.special_mm"], delta["embed_tokens.special_mm"])
