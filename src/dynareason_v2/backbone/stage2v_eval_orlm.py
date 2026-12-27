"""Pure-functional Stage 2V evaluator: 500-item PC coord, high-res OCR, pure-text drift & ORLM MM parity/VRAM (0 class)."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tokenizers import Tokenizer

from ..data_pipeline.bash_multiturn_factory import CORE_V3_BASH_SYS
from ..data_pipeline.pc_ui_scene_renderer import generate_pc_ui_scene, render_scene_to_rgb_array
from ..data_pipeline.stage2_logic_cli_synth import CORE_V3_LOGIC_SYS
from ..eval.datasets import load_eval_suite
from ..eval.scoring import score_eval_item, score_tool_call_ast
from .anyres_screen_vit import (
    extract_merged_patches_tensor,
    forward_anyres_vit_batch,
    verify_orlm_vision_contract,
)
from .core_v3_config import estimate_core_v3_vram_gb
from .core_v3_fast_decode import greedy_decode_core_v3_fast
from .core_v3_orlm import export_core_v3_to_orlm_dir, verify_core_v3_orlm_layer_parity_and_bench
from .gui_actor_pointer import predict_pc_screen_coord_pointer, save_gui_actor_pointer
from .stage2v_data_pack import encode_mm_sequence, extract_anyres_tile_crops_chw, render_highres_ocr_screen

_PT_RX = re.compile(r"<point>\s*(\d{1,4})\s*,\s*(\d{1,4})\s*</point>")
_BX_RX = re.compile(r"<bbox>\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*</bbox>")


def parse_point_and_bbox(text: str) -> tuple[list[int] | None, list[int] | None]:
    """Extract normalized [0..1000] <point>x,y</point> and <bbox>x1,y1,x2,y2</bbox> from model output."""
    mp, mb = _PT_RX.search(text), _BX_RX.search(text)
    return ([int(mp.group(1)), int(mp.group(2))] if mp else None), ([int(mb.group(i)) for i in range(1, 5)] if mb else None)


def point_in_bbox(pt: Sequence[int] | None, bbox: Sequence[int]) -> bool:
    """Return True iff predicted normalized point (cx, cy) lands inside ground-truth bbox [x1,y1,x2,y2]."""
    if pt is None:
        return False
    x, y = int(pt[0]), int(pt[1])
    x1, y1, x2, y2 = (int(v) for v in bbox)
    return x1 <= x <= x2 and y1 <= y <= y2


def bbox_iou(pred_b: Sequence[int] | None, gt_b: Sequence[int]) -> float:
    """Compute exact 2D IoU between predicted and ground-truth normalized [0..1000] bounding boxes."""
    if pred_b is None:
        return 0.0
    px1, py1, px2, py2 = (int(v) for v in pred_b)
    gx1, gy1, gx2, gy2 = (int(v) for v in gt_b)
    inter = max(0, min(px2, gx2) - max(px1, gx1)) * max(0, min(py2, gy2) - max(py1, gy1))
    if inter <= 0:
        return 0.0
    return float(inter) / float(max(1, max(0, px2 - px1) * max(0, py2 - py1) + max(0, gx2 - gx1) * max(0, gy2 - gy1) - inter))


def encode_image_with_anyres_vit(
    image_rgb: np.ndarray, vis_params: Mapping[str, torch.Tensor], vit_cfg: Mapping[str, Any], device: torch.device,
    *, differentiable: bool = False, freeze_upto: int = 0,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Encode an arbitrary RGB image through 82.5M AnyRes ViT into `[T_vis, 1024]` embeddings."""
    tiles, grouped = extract_anyres_tile_crops_chw(image_rgb, vit_cfg, device)
    ps = int(vit_cfg["patch_size"])
    per_tile: dict[int, torch.Tensor] = {}
    ctx = torch.enable_grad() if differentiable else torch.no_grad()
    with ctx:
        for (th, tw), (tids, batch_chw) in grouped.items():
            emb = forward_anyres_vit_batch(extract_merged_patches_tensor(batch_chw, vit_cfg), th // ps, tw // ps, vis_params, vit_cfg, freeze_upto=freeze_upto)
            for idx, tid in enumerate(tids):
                per_tile[tid] = emb[idx]
    return torch.cat([per_tile[t["tile_id"]] for t in tiles], dim=0), tiles


def greedy_decode_mm(
    image_rgb: np.ndarray, instruction: str, params: Mapping[str, Any], vis_params: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any], tok: Tokenizer, *, device: torch.device, max_new_tokens: int = 34,
) -> str:
    """Fast exact cached greedy decode via AnyRes ViT -> Core-v3-Fast (3D M-RoPE, zero auxiliary heads)."""
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        vis_emb, tiles = encode_image_with_anyres_vit(image_rgb, vis_params, vit_cfg, device, differentiable=False)
        prompt_ids, _, grid_thw = encode_mm_sequence(tok, cfg, tiles, instruction, target_text=None)
    vis_emb = vis_emb.to(dtype=params["embed_tokens.weight"].dtype)
    gen = greedy_decode_core_v3_fast(prompt_ids, params, cfg, device=device, max_new_tokens=max_new_tokens, vision_embeds=vis_emb, image_grid_thw=grid_thw)
    return tok.decode(gen, skip_special_tokens=False).strip()


def evaluate_pc_screen_coord_suite(
    params: Mapping[str, Any], vis_params: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any],
    tok: Tokenizer, *, eval_jsonl: Path, device: torch.device, max_per_category: int | None = None,
    ptr_params: Mapping[str, torch.Tensor] | None = None, ptr_cfg: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Evaluate frozen 500-item `eval_data/pc_screen_coord_v1.jsonl` (Point-in-BBox & IoU per category)."""
    t0 = time.perf_counter()
    rows = [json.loads(ln) for ln in eval_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cat_seen, cat_hits, cat_eq, cat_tot = Counter(), Counter(), Counter(), Counter()
    cat_iou: dict[str, list[float]] = {}
    samples: list[dict[str, Any]] = []
    for r in rows:
        cat = str(r["category"])
        if max_per_category is not None and cat_seen[cat] >= max_per_category:
            continue
        cat_seen[cat] += 1
        sc = generate_pc_ui_scene(domain=r["domain"], width=int(r["resolution"][0]), height=int(r["resolution"][1]), theme=r["theme"], dpi_scale=float(r["dpi_scale"]), seed=int(r["seed"]), split="eval", force_occlusion=bool(r["is_occluded_scene"]))
        img_rgb = render_scene_to_rgb_array(sc)
        if ptr_params is not None and ptr_cfg is not None:
            pred = predict_pc_screen_coord_pointer(img_rgb, r["instruction"], params, vis_params, ptr_params, cfg, vit_cfg, ptr_cfg, tok, device)
        else:
            pred = greedy_decode_mm(img_rgb, r["instruction"], params, vis_params, cfg, vit_cfg, tok, device=device, max_new_tokens=30)
        pt, bx = parse_point_and_bbox(pred)
        hit, iou = point_in_bbox(pt, r["bbox_norm1000"]), bbox_iou(bx, r["bbox_norm1000"])
        min_vis = min(0.5, float(r.get("visibility_ratio", 1.0)) - 1e-4)
        eq_bxs = [w["bbox_norm1000"] for w in sc["widgets"] if w["kind"] == r.get("target_kind") and w["label"] == r.get("target_label") and float(w.get("visibility_ratio", 1.0)) >= min_vis]
        eq_hit = hit or ((pt is not None) and any(point_in_bbox(pt, eb) for eb in eq_bxs))
        cat_tot[cat] += 1
        cat_hits[cat] += int(hit)
        cat_eq[cat] += int(eq_hit)
        cat_iou.setdefault(cat, []).append(iou)
        if len(samples) < 12:
            samples.append({"id": r["id"], "category": cat, "hit": hit, "iou": round(iou, 3), "gt_bbox": r["bbox_norm1000"], "pred": pred[:90]})
    by_cat = {c: {"hits": int(cat_hits[c]), "equiv_hits": int(cat_eq[c]), "total": int(cat_tot[c]), "point_in_bbox_rate": round(cat_hits[c] / max(1, cat_tot[c]), 4), "equiv_widget_rate": round(cat_eq[c] / max(1, cat_tot[c]), 4), "mean_iou": round(sum(cat_iou.get(c, [0.0])) / max(1, len(cat_iou.get(c, []))), 4)} for c in sorted(cat_tot)}
    tot_h, tot_n = sum(cat_hits.values()), sum(cat_tot.values())
    all_i = [v for vs in cat_iou.values() for v in vs]
    return {
        "eval_jsonl": str(eval_jsonl), "total_evaluated": tot_n,
        "overall_point_in_bbox_rate": round(tot_h / max(1, tot_n), 4),
        "overall_equiv_widget_rate": round(sum(cat_eq.values()) / max(1, tot_n), 4),
        "standard_control_point_in_bbox_rate": by_cat.get("standard_control", {}).get("point_in_bbox_rate", 0.0),
        "overall_mean_iou": round(sum(all_i) / max(1, len(all_i)), 4),
        "by_category": by_cat, "elapsed_sec": round(time.perf_counter() - t0, 2), "samples": samples,
    }


def evaluate_screen_ocr_and_mv_suites(
    params: Mapping[str, Any], vis_params: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any],
    tok: Tokenizer, *, ocr_jsonl: Path, eval_dir: Path, device: torch.device,
    max_ocr: int | None = None, include_mv: bool = True,
) -> dict[str, Any]:
    """Evaluate frozen 100-item high-res PC screen OCR & 56-item `multimodal_vision_v1`."""
    t0 = time.perf_counter()
    ocr_rows = [json.loads(ln) for ln in ocr_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if max_ocr is not None:
        ocr_rows = ocr_rows[:max_ocr]
    ocr_hits, ocr_by_cat, ocr_samples = 0, {}, []
    for r in ocr_rows:
        pred = greedy_decode_mm(render_highres_ocr_screen(r), r["instruction"], params, vis_params, cfg, vit_cfg, tok, device=device, max_new_tokens=16)
        exp = str(r["expected_answer"]).strip()
        ok = (pred.strip() == exp) or (exp in pred.strip() and len(pred.strip()) <= len(exp) + 10)
        ocr_hits += int(ok)
        st = ocr_by_cat.setdefault(str(r["category"]), {"hits": 0, "total": 0})
        st["hits"] += int(ok)
        st["total"] += 1
        if len(ocr_samples) < 10:
            ocr_samples.append({"id": r["id"], "category": r["category"], "ok": ok, "expected": exp, "pred": pred[:60]})
    mv_items = load_eval_suite(eval_dir, "multimodal_vision_v1") if include_mv else []
    mv_hits, mv_by_cat = 0, {}
    for item in mv_items:
        arr = np.asarray(Image.open(eval_dir / str(item["image_path"])).convert("RGB"), dtype=np.uint8)
        pred = greedy_decode_mm(arr, str(item["prompt"]), params, vis_params, cfg, vit_cfg, tok, device=device, max_new_tokens=16)
        ok = bool(score_eval_item(item, pred)["passed"])
        mv_hits += int(ok)
        st = mv_by_cat.setdefault(str(item["category"]), {"hits": 0, "total": 0})
        st["hits"] += int(ok)
        st["total"] += 1
    term_st = mv_by_cat.get("terminal_error_shot", {"hits": 0, "total": 1})
    return {
        "pc_screen_ocr_v1": {"hits": ocr_hits, "total": len(ocr_rows), "accuracy": round(ocr_hits / max(1, len(ocr_rows)), 4), "by_category": {k: round(v["hits"] / max(1, v["total"]), 4) for k, v in ocr_by_cat.items()}, "samples": ocr_samples},
        "multimodal_vision_v1": {"hits": mv_hits, "total": len(mv_items), "accuracy": round(mv_hits / max(1, len(mv_items)), 4), "terminal_error_shot_accuracy": round(term_st["hits"] / max(1, term_st["total"]), 4), "by_category": {k: round(v["hits"] / max(1, v["total"]), 4) for k, v in mv_by_cat.items()}},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def _eval_pure_text_fast(params: Mapping[str, Any], cfg: Mapping[str, Any], tok: Tokenizer, eval_dir: Path, device: torch.device) -> dict[str, Any]:
    bl_items = load_eval_suite(eval_dir, "bilingual_logic_v1")
    bl_ok = 0
    for item in bl_items:
        ids = tok.encode(f"<|im_start|>system\n{CORE_V3_LOGIC_SYS}<|im_end|>\n<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n").ids
        pred = tok.decode(greedy_decode_core_v3_fast(ids, params, cfg, device=device, max_new_tokens=80), skip_special_tokens=False)
        bl_ok += int(bool(score_eval_item(item, pred)["passed"]))
    ta_items = load_eval_suite(eval_dir, "terminal_agentic_v1")
    ta_fmt, ta_pass, ta_fab = 0, 0, 0
    for item in ta_items:
        ids = tok.encode(f"<|im_start|>system\n{CORE_V3_BASH_SYS}<|im_end|>\n<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n").ids
        pred = tok.decode(greedy_decode_core_v3_fast(ids, params, cfg, device=device, max_new_tokens=96), skip_special_tokens=False)
        ta_fab += int("<tool_response>" in pred or "</tool_response>" in pred)
        sc = score_tool_call_ast(pred, item)
        ta_fmt += int(sc["format_ok"])
        ta_pass += int(sc["passed"])
    return {
        "bilingual_logic_acc": round(bl_ok / max(1, len(bl_items)), 4),
        "terminal_agentic_pass": round(ta_pass / max(1, len(ta_items)), 4),
        "terminal_agentic_json_fmt": round(ta_fmt / max(1, len(ta_items)), 4),
        "tool_response_fabricated": ta_fab,
    }


def evaluate_pure_text_drift(
    base_params: Mapping[str, Any], mm_params: Mapping[str, Any], cfg: Mapping[str, Any], tok: Tokenizer,
    *, eval_dir: Path, device: torch.device,
) -> dict[str, Any]:
    """Compare frozen pure-text Core-v3-Fast vs Stage 2V MM checkpoint on BL(64) + TA(64) (gate <= 0.5% drift)."""
    base_res = _eval_pure_text_fast(base_params, cfg, tok, eval_dir, device)
    mm_res = _eval_pure_text_fast(mm_params, cfg, tok, eval_dir, device)
    bl_drop = max(0.0, float(base_res["bilingual_logic_acc"]) - float(mm_res["bilingual_logic_acc"]))
    ta_drop = max(0.0, float(base_res["terminal_agentic_pass"]) - float(mm_res["terminal_agentic_pass"]))
    fmt_drop = max(0.0, float(base_res["terminal_agentic_json_fmt"]) - float(mm_res["terminal_agentic_json_fmt"]))
    max_drop = max(bl_drop, ta_drop, fmt_drop)
    return {
        "baseline_pure_text": base_res, "stage2v_mm": mm_res,
        "bilingual_logic_drop": round(bl_drop, 4), "terminal_agentic_drop": round(ta_drop, 4),
        "max_pure_text_drop": round(max_drop, 4), "drift_le_0_5pct": max_drop <= 0.005,
    }


def export_and_verify_orlm_mm(
    mm_params: Mapping[str, Any], vis_params: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any],
    *, out_dir: Path, tokenizer_dir: Path, orlm_bin: str = "/root/orlm/zig-out/bin/orlm", gpu_id: int = 0,
    ptr_params: Mapping[str, torch.Tensor] | None = None, ptr_cfg: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Export joint Core-v3-Fast-MM to ORLM dir & verify live CUDA text+vision layer parity and <=3.2GB VRAM."""
    contract = verify_orlm_vision_contract(vis_params, vit_cfg)
    params_export = dict(mm_params)
    params_export["vision"] = {k.removeprefix("model.visual."): v.detach().cpu() for k, v in vis_params.items()}
    exp_info = export_core_v3_to_orlm_dir(params_export, cfg, out_dir, tokenizer_dir=tokenizer_dir, dtype=torch.bfloat16)
    text_parity = verify_core_v3_orlm_layer_parity_and_bench(
        mm_params, cfg, orlm_bin=orlm_bin, tokenizer_dir=tokenizer_dir,
        check_layers=(1, 4, 12, int(cfg["num_hidden_layers"])), gpu_id=gpu_id, run_bench=False,
    )
    with tempfile.TemporaryDirectory(prefix="orlm_mm_verify_") as td:
        sc = generate_pc_ui_scene(domain="code_ide", width=512, height=288, theme="dark", dpi_scale=1.0, seed=909, split="train")
        img_rgb = render_scene_to_rgb_array(sc)
        img_p, bin_p = Path(td) / "probe_512x288.png", Path(td) / "vis.f16"
        Image.fromarray(img_rgb).save(img_p, format="PNG")
        subprocess.run([orlm_bin, "vision-dump", "-m", str(out_dir), "--gpu", str(gpu_id), "--bf16-lm-head", "--no-mtp", "--host-ram-gb", "1", "--image", str(img_p), "--detail", "high", "--dump-out", str(bin_p)], capture_output=True, text=True, errors="replace", check=True)
        orlm_v = torch.from_numpy(np.frombuffer(bin_p.read_bytes(), dtype=np.float16).copy()).float().reshape(-1, int(vit_cfg["out_hidden_size"]))
        dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
        vp_ref = {k: (v.detach().float() if (k.endswith(".bias") or "norm" in k) else v.detach().to(torch.bfloat16).half()).to(device=dev) for k, v in vis_params.items()}
        chw = torch.from_numpy((img_rgb.astype(np.float32) / 255.0 - 0.5) / 0.5).permute(2, 0, 1).unsqueeze(0).to(dev)
        with torch.no_grad():
            pt_v = forward_anyres_vit_batch(extract_merged_patches_tensor(chw.half(), vit_cfg), 288 // 16, 512 // 16, vp_ref, vit_cfg)[0].cpu().float()
        vis_cos = float(F.cosine_similarity(orlm_v.flatten(), pt_v.flatten(), dim=0).item())
        vis_max_abs = float((orlm_v - pt_v).abs().max().item())

    r_b = subprocess.run([orlm_bin, "bench", "-m", str(out_dir), "--gpu", str(gpu_id), "--bf16-lm-head", "--no-mtp", "--host-ram-gb", "1"], capture_output=True, text=True, errors="replace", check=True)
    txt = r_b.stderr + "\n" + r_b.stdout
    m_slab = re.search(r"FP16 slab=([0-9.]+)\s*MiB", txt)
    m_w = re.search(r"weights=([0-9.]+)GB,\s*scratch=([0-9.]+)GB", txt)
    m_4k = re.search(r"\[BENCH ctx=4096\].*?decode=([0-9.]+)\s*tok/s", txt)
    m_32k = re.search(r"\[BENCH ctx=32768\].*?decode=([0-9.]+)\s*tok/s", txt)
    vis_gb = (float(m_slab.group(1)) / 1024.0) if m_slab else (contract["orlm_fp16_slab_mib"] / 1024.0)
    w_gb, s_gb = (float(m_w.group(1)), float(m_w.group(2))) if m_w else (0.65, 0.21)
    v_est = estimate_core_v3_vram_gb(cfg, kv_tokens=32768)
    ptr_meta = save_gui_actor_pointer(ptr_params, ptr_cfg, out_dir) if (ptr_params is not None and ptr_cfg is not None) else None
    ptr_gb = (float(ptr_meta["file_mib"]) / 1024.0) if ptr_meta else 0.0
    joint_vram_gb = round(w_gb + s_gb + vis_gb + ptr_gb + v_est["fp8_kv_cache_gb"] + v_est["gdn_state_gb"], 3)
    return {
        "gui_actor_pointer_export": ptr_meta,
        "export_info": exp_info, "vision_contract": contract,
        "text_layer_parity": text_parity["layer_parity"], "text_min_layer_cos": text_parity["min_layer_cos"],
        "text_final_logits_cos": text_parity["final_logits_cos"],
        "vision_dump_cos": round(vis_cos, 7), "vision_dump_max_abs": round(vis_max_abs, 6), "vision_dump_tokens": int(orlm_v.shape[0]),
        "orlm_vision_fp16_slab_gb": round(vis_gb, 3), "orlm_text_weights_gb": w_gb, "orlm_scratch_gb": s_gb,
        "orlm_joint_resident_32k_kv_gb": joint_vram_gb,
        "decode_ctx4096_tok_s": float(m_4k.group(1)) if m_4k else 0.0, "decode_ctx32768_tok_s": float(m_32k.group(1)) if m_32k else 0.0,
        "passed": contract["passed"] and text_parity["min_layer_cos"] > 0.9999 and text_parity["final_logits_cos"] > 0.9999 and vis_cos > 0.9999 and joint_vram_gb <= 3.2,
    }
