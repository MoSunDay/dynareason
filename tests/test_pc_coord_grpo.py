"""Pure-functional unit tests for 12-3 32-icon glyphs, row-context pointer v2.2 & geometric GRPO (0 class)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from tokenizers import Tokenizer

from dynareason_v2.backbone.anyres_screen_vit import init_anyres_vit_params, make_anyres_vit_config
from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import diloco_outer_merge, init_outer_nesterov_state
from dynareason_v2.backbone.gui_actor_pointer import (
    forward_gui_actor_pointer,
    init_gui_actor_pointer_params,
    make_gui_actor_pointer_config,
)
from dynareason_v2.backbone.pc_coord_grpo import (
    compute_coord_geometric_reward,
    compute_grpo_pointer_step_loss,
    run_pc_coord_grpo_shard,
    sample_grpo_ui_scene,
)
from dynareason_v2.data_pipeline.pc_ui_icon_glyphs import ALL_UNIVERSAL_PC_ICONS, draw_pc_icon_glyph

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_12_3_pure_functional_zero_class_and_line_budgets() -> None:
    targets = (
        ("src/dynareason_v2/data_pipeline/pc_ui_icon_glyphs.py", 180),
        ("src/dynareason_v2/data_pipeline/pc_ui_scene_renderer.py", 380),
        ("src/dynareason_v2/backbone/gui_actor_pointer.py", 380),
        ("src/dynareason_v2/backbone/gui_actor_glimpse.py", 300),
        ("src/dynareason_v2/backbone/pc_coord_grpo.py", 380),
        ("src/dynareason_v2/backbone/pc_coord_grpo_glimpse.py", 380),
        ("tests/test_pc_coord_grpo.py", 180),
    )
    for rel, max_lines in targets:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert len(txt.splitlines()) <= max_lines, f"{rel} exceeded {max_lines}L"
        classes = [n.name for n in ast.walk(ast.parse(txt, filename=rel)) if isinstance(n, ast.ClassDef)]
        assert classes == [], f"{rel} has classes {classes}"


def test_all_32_pc_icon_glyphs_pairwise_distinct_at_16x16_and_8x8() -> None:
    assert len(ALL_UNIVERSAL_PC_ICONS) == 32 and len(set(ALL_UNIVERSAL_PC_ICONS)) == 32
    imgs16, imgs8 = {}, {}
    for g in ALL_UNIVERSAL_PC_ICONS:
        im = Image.new("L", (16, 16), 38)
        draw_pc_icon_glyph(ImageDraw.Draw(im), [0, 0, 16, 16], g, (232,))
        imgs16[g] = np.asarray(im, dtype=np.float32) / 255.0
        imgs8[g] = np.asarray(im.resize((8, 8), Image.BILINEAR), dtype=np.float32) / 255.0
    for i, a in enumerate(ALL_UNIVERSAL_PC_ICONS):
        for b in ALL_UNIVERSAL_PC_ICONS[i + 1:]:
            assert float(np.abs(imgs16[a] - imgs16[b]).mean()) >= 0.02, f"16x16 collision: {a} vs {b}"
            assert float(np.abs(imgs8[a] - imgs8[b]).mean()) >= 0.02, f"8x8 collision: {a} vs {b}"


def test_geometric_composite_reward_formula_exact() -> None:
    r_center = compute_coord_geometric_reward(
        [500, 500], [450, 480, 550, 520], [500, 500],
        response_text="<click><point>500,500</point><bbox>450,480,550,520</bbox>", expected_action="click",
    )
    assert abs(r_center["reward"] - 1.5) < 1e-6 and r_center["inside_bbox"] == 1.0 and r_center["out_of_bounds"] == 0.0
    r_oob = compute_coord_geometric_reward(
        [100, 100], [450, 480, 550, 520], [500, 500],
        response_text="<click><point>100,100</point><bbox>80,80,120,120</bbox>", expected_action="click",
    )
    assert r_oob["inside_bbox"] == 0.0 and r_oob["out_of_bounds"] == 1.0 and r_oob["reward"] < 0.0


def test_grpo_sampler_zero_eval_text_overlap_and_tiny_shard_diloco_step() -> None:
    img, insts, pts, bxs, acts, ic_mask = sample_grpo_ui_scene(shard_id=0, index=900001, n_queries=8)
    assert img.ndim == 3 and img.shape[2] == 3 and len(insts) == 8 and any(ic_mask)
    assert all(not any(w in i for w in ("核准上线", "冻结版本", "拓扑视图", "eval_gate_v1.py", "sha256sum")) for i in insts)

    tok = Tokenizer.from_file(str(REPO_ROOT / "artifacts/core_v3_mm/orlm_export/tokenizer.json"))
    cfg = make_core_v3_config("tiny", vision_enabled=False, overrides={"vocab_size": tok.get_vocab_size()})
    vit_cfg = make_anyres_vit_config(tier="tiny", overrides={"global_max_side": 128, "crop_tile_w": 128, "crop_tile_h": 64, "max_crops": 4})
    ptr_cfg = {**make_gui_actor_pointer_config(d_model=64, num_heads=4, vis_dim=int(vit_cfg["hidden_size"]), llm_dim=int(cfg["hidden_size"])), "vit_blocks": 2}
    dev = torch.device("cpu")
    llm = init_core_v3_params(cfg, seed=1, dtype=torch.float32, device=dev)
    vis = init_anyres_vit_params(vit_cfg, seed=2, dtype=torch.float32, device=dev)
    base_ptr = init_gui_actor_pointer_params(ptr_cfg, seed=3, device="cpu")
    ref_ptr = {k: v.clone() for k, v in base_ptr.items()}
    assert "row_c_w" in base_ptr and float(base_ptr["row_c_w"].abs().max()) == 0.0

    out = forward_gui_actor_pointer(img, insts[:2], llm, vis, ref_ptr, cfg, vit_cfg, ptr_cfg, tok, dev)
    loss, st = compute_grpo_pointer_step_loss(
        out, out["logits"].detach(), torch.tensor(pts[:2]), torch.tensor(bxs[:2]),
        torch.tensor(acts[:2], dtype=torch.long), torch.tensor(ic_mask[:2], dtype=torch.bool),
    )
    assert torch.isfinite(loss) and st["kl_k3"] >= 0.0
    w0, lg0 = run_pc_coord_grpo_shard(base_ptr, ref_ptr, llm, vis, cfg, vit_cfg, ptr_cfg, tok, shard_id=0, step_offset=910000, steps=1, lr=1e-3, n_queries=4, device=dev)
    w1, _ = run_pc_coord_grpo_shard(base_ptr, ref_ptr, llm, vis, cfg, vit_cfg, ptr_cfg, tok, shard_id=1, step_offset=910000, steps=1, lr=1e-3, n_queries=4, device=dev)
    merged, _, mg = diloco_outer_merge(base_ptr, [w0, w1], init_outer_nesterov_state(base_ptr), outer_lr=0.8, nesterov_mu=0.25)
    assert lg0["candidates_per_query"] == 8 and isinstance(mg, dict) and len(mg) > 0 and torch.isfinite(merged["row_c_w"]).all()


def test_foveated_glimpse_forward_zero_init_identity_and_grpo_loss() -> None:
    from dynareason_v2.backbone.gui_actor_glimpse import forward_foveated_glimpse, init_glimpse_params
    from dynareason_v2.backbone.pc_coord_grpo_glimpse import compute_glimpse_grpo_loss

    img, insts, pts, bxs, _, ic_mask = sample_grpo_ui_scene(shard_id=2, index=900005, n_queries=4)
    tok = Tokenizer.from_file(str(REPO_ROOT / "artifacts/core_v3_mm/orlm_export/tokenizer.json"))
    cfg = make_core_v3_config("tiny", vision_enabled=False, overrides={"vocab_size": tok.get_vocab_size()})
    vit_cfg = make_anyres_vit_config(tier="tiny", overrides={"global_max_side": 128, "crop_tile_w": 128, "crop_tile_h": 64, "max_crops": 4})
    ptr_cfg = {**make_gui_actor_pointer_config(d_model=64, num_heads=4, vis_dim=int(vit_cfg["hidden_size"]), llm_dim=int(cfg["hidden_size"])), "vit_blocks": 2}
    dev = torch.device("cpu")
    llm, vis = init_core_v3_params(cfg, seed=1, dtype=torch.float32, device=dev), init_anyres_vit_params(vit_cfg, seed=2, dtype=torch.float32, device=dev)
    s1 = init_gui_actor_pointer_params(ptr_cfg, seed=3, device="cpu")
    gl = init_glimpse_params(d_model=64, llm_dim=int(cfg["hidden_size"]), vis_dim=int(vit_cfg["hidden_size"]), seed=7, device="cpu")
    out_s1 = forward_gui_actor_pointer(img, insts[:2], llm, vis, s1, cfg, vit_cfg, ptr_cfg, tok, dev, use_peak_local_decode=False)
    gl_out = forward_foveated_glimpse(img, out_s1, {**gl, "r16_w": s1["r16_w"], "r16_b": s1["r16_b"]}, vis, vit_cfg, dev, gt_pts=torch.tensor(pts[:2]), gt_bxs=torch.tensor(bxs[:2]))
    assert "vis_logits" in gl_out and torch.isfinite(gl_out["cand_logits"]).all()
    loss, st = compute_glimpse_grpo_loss(gl_out, torch.tensor(pts[:2]), torch.tensor(bxs[:2]), torch.tensor(ic_mask[:2], dtype=torch.bool))
    assert torch.isfinite(loss) and st["kl_k3"] >= 0.0
    out_joint = forward_gui_actor_pointer(img, insts[:2], llm, vis, {**s1, **gl}, cfg, vit_cfg, ptr_cfg, tok, dev, use_peak_local_decode=True)
    assert "glimpse" in out_joint and out_joint["pt_pred"].shape == (2, 2)
