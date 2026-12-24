"""Pure-functional verification tests for 12-1 AnyRes PC Screen ViT, 3-shard UI factory & 500-item eval set (0 class)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
import torch

from dynareason_v2.backbone.anyres_screen_vit import (
    MAX_ANYRES_VIT_PARAMS,
    benchmark_anyres_screen_latency,
    build_anyres_mrope_positions,
    encode_anyres_screen,
    expected_orlm_vision_tensor_count,
    init_anyres_vit_params,
    make_anyres_vit_config,
    plan_anyres_tiles,
    verify_orlm_vision_contract,
)
from dynareason_v2.data_pipeline.pc_ui_coord_factory import (
    EVAL_CATEGORIES,
    generate_training_shard,
    normalize_screenspot_record,
    verify_zero_overlap,
)
from dynareason_v2.data_pipeline.pc_ui_scene_renderer import (
    UI_DOMAINS,
    compute_visible_bbox,
    generate_pc_ui_scene,
    norm1000_to_px_point,
    px_bbox_to_norm1000,
    render_scene_to_rgb_array,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_EVAL_PATH = REPO_ROOT / "eval_data" / "pc_screen_coord_v1.jsonl"
SHARDS_DIR = REPO_ROOT / "artifacts" / "core_v3" / "pc_ui_shards"


def test_12_1_pure_functional_zero_class_and_line_budgets() -> None:
    targets = (
        ("src/dynareason_v2/backbone/anyres_screen_vit.py", 380),
        ("src/dynareason_v2/data_pipeline/pc_ui_scene_renderer.py", 380),
        ("src/dynareason_v2/data_pipeline/pc_ui_coord_factory.py", 380),
        ("tests/test_pc_ui_coord_factory.py", 200),
    )
    for rel, max_lines in targets:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        lines = len(txt.splitlines())
        assert lines <= max_lines, f"{rel} has {lines} lines > {max_lines}"
        classes = [n.name for n in ast.walk(ast.parse(txt, filename=rel)) if isinstance(n, ast.ClassDef)]
        assert classes == [], f"{rel} must be 0 class, found {classes}"


def test_anyres_vit_param_budget_orlm_contract_and_mrope() -> None:
    vit_cfg = make_anyres_vit_config(tier="fast")
    params = init_anyres_vit_params(vit_cfg, seed=11, dtype=torch.float16, device="cpu")
    contract = verify_orlm_vision_contract(params, vit_cfg)
    assert contract["passed"] is True
    assert contract["total_params"] <= MAX_ANYRES_VIT_PARAMS
    assert contract["actual_tensors"] == expected_orlm_vision_tensor_count(10) == 129
    assert contract["orlm_vision_config"]["out_hidden_size"] == 1024

    # Tiny tier CPU end-to-end forward + multi-tile M-RoPE verification
    tiny_cfg = make_anyres_vit_config(tier="tiny", overrides={"global_max_side": 128, "crop_tile_w": 128, "crop_tile_h": 64, "max_crops": 4})
    tiny_params = init_anyres_vit_params(tiny_cfg, seed=3, dtype=torch.float32, device="cpu")
    sc = generate_pc_ui_scene(domain="code_ide", width=320, height=180, theme="dark", dpi_scale=1.0, seed=5, split="train")
    out = encode_anyres_screen(render_scene_to_rgb_array(sc), tiny_params, tiny_cfg)
    assert out["out_hidden_size"] == tiny_cfg["out_hidden_size"]
    assert len(out["tiles"]) >= 2 and out["tiles"][0]["kind"] == "global"
    assert torch.isfinite(out["visual_embeds"]).all()

    spans, cursor = [], 4
    for t in out["tiles"]:
        spans.append({"start_pos": cursor, "len": t["num_tokens"], "grid_t": 1, "grid_h": t["grid_h"], "grid_w": t["grid_w"]})
        cursor += t["num_tokens"] + 1
    mrope = build_anyres_mrope_positions(cursor + 6, spans, tiny_cfg)
    assert len(mrope["pos_t"]) == cursor + 6
    assert mrope["pos_t"][:4] == [0, 1, 2, 3]
    assert mrope["mrope_section"] == (11, 11, 10)
    assert mrope["mrope_delta"] < 0


def test_anyres_1080p_gpu_encoding_latency_under_45ms() -> None:
    vit_cfg = make_anyres_vit_config(tier="fast")
    tiles = plan_anyres_tiles(1920, 1080, vit_cfg)
    assert len(tiles) == 5 and tiles[0]["kind"] == "global" and all(t["kind"] == "crop" for t in tiles[1:])
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable on test host")
    bench = benchmark_anyres_screen_latency(vit_cfg, width=1920, height=1080, device="cuda", warmup=3, runs=8)
    assert bench["params"] <= MAX_ANYRES_VIT_PARAMS
    assert bench["median_ms"] < 45.0, f"1080p AnyRes latency {bench['median_ms']}ms exceeded 45ms budget"


def test_renderer_occlusion_small_icons_and_screenspot_normalization() -> None:
    # Full occlusion returns None; partial occlusion returns exact visible sub-box
    vis_none, ratio_none = compute_visible_bbox([100, 100, 200, 140], [[80, 80, 220, 160]])
    assert vis_none is None and ratio_none == 0.0
    vis_part, ratio_part = compute_visible_bbox([100, 100, 300, 140], [[200, 90, 320, 160]])
    assert vis_part == [100, 100, 200, 140] and abs(ratio_part - 0.5) < 1e-6

    for idx, dom in enumerate(UI_DOMAINS):
        sc = generate_pc_ui_scene(domain=dom, width=1920, height=1080, theme="dark" if idx % 2 == 0 else "light", dpi_scale=1.0, seed=700 + idx, split="train", force_occlusion=(idx == 6))
        icons = [w for w in sc["widgets"] if w["kind"] == "icon_16"]
        assert len(icons) >= 8
        bx = icons[0]["visible_bbox_px"]
        assert (bx[2] - bx[0]) == 16 and (bx[3] - bx[1]) == 16
        bn = px_bbox_to_norm1000(bx, 1920, 1080)
        rx, ry = norm1000_to_px_point(icons[0]["point_norm1000"][0], icons[0]["point_norm1000"][1], 1920, 1080)
        assert bx[0] - 2.0 <= rx <= bx[2] + 2.0 and bx[1] - 2.0 <= ry <= bx[3] + 2.0
        assert bn == icons[0]["bbox_norm1000"]

    rec_norm = normalize_screenspot_record({"img_size": [1920, 1080], "bbox": [0.5, 0.5, 0.55, 0.55], "instruction": "Click gear", "data_type": "icon"})
    rec_xywh = normalize_screenspot_record({"img_size": [1920, 1080], "bbox": [960, 540, 96, 54], "bbox_format": "xywh", "instruction": "Click gear", "data_type": "icon"})
    assert rec_norm["bbox_norm1000"] == [500, 500, 550, 550]
    assert rec_xywh["bbox_norm1000"] == [500, 500, 550, 550]


def test_frozen_500_eval_suite_and_3_shard_zero_overlap(tmp_path: Path) -> None:
    assert FROZEN_EVAL_PATH.exists(), f"Missing frozen eval set {FROZEN_EVAL_PATH}"
    rows = [json.loads(ln) for ln in FROZEN_EVAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 500
    cat_counts = {c: sum(1 for r in rows if r["category"] == c) for c in EVAL_CATEGORIES}
    assert all(v == 100 for v in cat_counts.values()), f"Unbalanced categories: {cat_counts}"
    for r in rows:
        x1, y1, x2, y2 = r["bbox_norm1000"]
        cx, cy = r["point_norm1000"]
        assert 0 <= x1 <= cx <= x2 <= 1000 and 0 <= y1 <= cy <= y2 <= 1000
        assert f"<point>{cx},{cy}</point>" in r["target_response"]
        if r["category"] == "dense_small_icon":
            bw, bh = r["bbox_px"][2] - r["bbox_px"][0], r["bbox_px"][3] - r["bbox_px"][1]
            assert max(bw, bh) <= 28
        if r["category"] == "multi_window_occlusion":
            assert r["is_occluded_scene"] is True

    # Fresh 3-shard mini run verifies 0.0% overlap with frozen eval set & across shards
    for sid in (0, 1, 2):
        meta = generate_training_shard(shard_id=sid, num_shards=3, count=60, out_dir=tmp_path, eval_jsonl=FROZEN_EVAL_PATH)
        assert meta["count"] == 60
    audit_tmp = verify_zero_overlap(FROZEN_EVAL_PATH, sorted(tmp_path.glob("shard_*.jsonl")))
    assert audit_tmp["passed"] is True and audit_tmp["eval_overlap_rate"] == 0.0 and audit_tmp["inter_shard_sample_overlap"] == 0

    # Also audit persisted 30,000-sample 3-shard training corpus on disk when present
    persisted = sorted(SHARDS_DIR.glob("shard_*.jsonl"))
    if len(persisted) == 3:
        audit_disk = verify_zero_overlap(FROZEN_EVAL_PATH, persisted)
        assert audit_disk["passed"] is True and audit_disk["eval_overlap_rate"] == 0.0 and audit_disk["total_train_samples"] >= 30000
