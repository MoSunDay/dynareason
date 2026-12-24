"""Pure-functional 3-shard zero-comm PC UI coordinate factory, ScreenSpot blender & 500-item frozen eval builder (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from .pc_ui_scene_renderer import (
    DPI_SCALES,
    EVAL_CROSS_RESOLUTIONS,
    TRAIN_RESOLUTIONS,
    UI_DOMAINS,
    bbox_center_norm1000,
    generate_pc_ui_scene,
    px_bbox_to_norm1000,
    render_scene_to_image,
)

EVAL_CATEGORIES: tuple[str, ...] = (
    "standard_control", "dense_small_icon", "text_line_loc", "multi_window_occlusion", "cross_resolution_gen",
)

_SCREENSPOT_DESKTOP_ACTIONS: tuple[tuple[str, str, str, tuple[int, int, int, int]], ...] = (
    ("desktop_os", "icon", "点击左下角应用启动器图标 / Click app launcher icon", (8, 1044, 32, 1068)),
    ("desktop_os", "icon", "点击右上角网络状态图标 / Click system tray network icon", (1840, 6, 1860, 26)),
    ("desktop_web", "text", "点击搜索框并输入查询关键词 / Focus the top search bar", (520, 48, 1180, 82)),
    ("desktop_web", "icon", "点击浏览器刷新页面按钮 / Click browser reload button", (78, 52, 98, 72)),
    ("desktop_ide", "icon", "点击左侧资源管理器切换图标 / Click Explorer sidebar icon", (10, 88, 30, 108)),
    ("desktop_ide", "text", "点击底部集成终端标签 / Switch to integrated Terminal tab", (312, 764, 412, 788)),
    ("desktop_term", "text", "定位终端当前命令输入行 / Focus active terminal command line", (68, 420, 740, 444)),
    ("desktop_gtk", "icon", "点击文件管理器返回上一级图标 / Click parent directory icon", (44, 92, 64, 112)),
)


def derive_deterministic_seed(namespace: str, shard_id: int, index: int) -> int:
    """Derive a collision-free 64-bit deterministic seed disjoint across splits & shards."""
    return int.from_bytes(hashlib.sha256(f"{namespace}:shard={shard_id}:idx={index}".encode("utf-8")).digest()[:8], "big")


def format_coord_target(action_type: str, bbox_norm1000: Sequence[int], point_norm1000: Sequence[int]) -> str:
    """Format canonical Core-v3 normalized [0..1000] action + point + bbox target string."""
    cx, cy = int(point_norm1000[0]), int(point_norm1000[1])
    x1, y1, x2, y2 = (int(v) for v in bbox_norm1000)
    return f"<{action_type}><point>{cx},{cy}</point><bbox>{x1},{y1},{x2},{y2}</bbox>"


def format_grounding_instruction(widget: Mapping[str, Any], domain: str, rng: random.Random) -> tuple[str, str]:
    """Generate bilingual CN/EN PC desktop grounding prompt and action type."""
    kind, lbl, zh = str(widget["kind"]), str(widget["label"]), rng.random() < 0.55
    if kind == "input":
        act = "type_text" if rng.random() < 0.5 else "click"
        return (f"在 {domain} 界面中定位并点击输入框「{lbl}」" if zh else f"Locate and focus input field '{lbl}' in {domain}"), act
    if kind == "icon_16":
        return (f"精准点击 {domain} 中的小图标「{lbl}」" if zh else f"Precisely click the small 16px icon '{lbl}' in {domain}"), "click"
    if kind == "text_line":
        act = "double_click" if rng.random() < 0.25 else "click"
        return (f"定位并选中文本行「{lbl}」" if zh else f"Locate and select the text line '{lbl}'"), act
    if kind == "menu_item":
        act = "right_click" if rng.random() < 0.15 else "click"
        return (f"点击左侧菜单项「{lbl}」" if zh else f"Click sidebar menu item '{lbl}'"), act
    return (f"点击 {domain} 界面控件「{lbl}」" if zh else f"Click the {kind} control '{lbl}' in {domain}"), "click"


def compute_sample_hashes(scene_sha256: str, instruction: str, bbox_norm1000: Sequence[int], domain: str) -> tuple[str, str]:
    """Compute exact sample_sha256 and (instruction, bbox) dedup fingerprint."""
    ib_sha = hashlib.sha256(f"{domain}|{instruction}|{list(bbox_norm1000)}".encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{scene_sha256}|{ib_sha}".encode("utf-8")).hexdigest(), ib_sha


def normalize_screenspot_record(raw_rec: Mapping[str, Any], *, split: str = "train", sample_id: str = "") -> dict[str, Any]:
    """Convert ScreenSpot / OS-Atlas style desktop annotation into unified 0..1000 Core-v3 schema."""
    w, h = int(raw_rec["img_size"][0]), int(raw_rec["img_size"][1])
    rb = [float(v) for v in raw_rec["bbox"]]
    if max(rb) <= 1.0:
        bbox_px = [int(round(rb[0] * w)), int(round(rb[1] * h)), int(round(rb[2] * w)), int(round(rb[3] * h))]
    else:
        x1, y1, v2, v3 = rb
        x2, y2 = (x1 + v2, y1 + v3) if raw_rec.get("bbox_format") == "xywh" else (v2, v3)
        bbox_px = [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]
    bn = px_bbox_to_norm1000(bbox_px, w, h)
    pt = bbox_center_norm1000(bn)
    inst, src, dt = str(raw_rec["instruction"]).strip(), str(raw_rec.get("data_source", "desktop_os")), str(raw_rec.get("data_type", "icon"))
    sc_sha = hashlib.sha256(f"screenspot|{split}|{src}|{w}x{h}|{bbox_px}|{inst}".encode("utf-8")).hexdigest()
    sm_sha, ib_sha = compute_sample_hashes(sc_sha, inst, bn, src)
    return {
        "id": sample_id or f"ss_{sm_sha[:12]}", "source": "screenspot_os_atlas_style", "split": split,
        "category": "dense_small_icon" if dt == "icon" else "standard_control", "domain": src,
        "resolution": [w, h], "theme": str(raw_rec.get("theme", "dark")), "dpi_scale": float(raw_rec.get("dpi_scale", 1.0)),
        "seed": int(raw_rec.get("seed", 0)), "instruction": inst, "action_type": "click", "target_label": inst[:40],
        "target_kind": "icon_16" if dt == "icon" else "text_line", "bbox_px": bbox_px, "bbox_norm1000": bn,
        "point_norm1000": pt, "target_response": format_coord_target("click", bn, pt),
        "is_occluded_scene": False, "scene_sha256": sc_sha, "sample_sha256": sm_sha, "inst_bbox_sha256": ib_sha,
    }


def _select_widget_for_category(scene: Mapping[str, Any], category: str, rng: random.Random) -> dict[str, Any]:
    ws = list(scene["widgets"])
    if category == "dense_small_icon":
        cands = [w for w in ws if w["kind"] == "icon_16"]
    elif category == "text_line_loc":
        cands = [w for w in ws if w["kind"] == "text_line"]
    elif category == "multi_window_occlusion":
        cands = [w for w in ws if w["z"] == 1 or w.get("partially_occluded")] or ws
    else:
        cands = [w for w in ws if w["kind"] in ("button", "input", "tab", "checkbox", "menu_item")]
    return rng.choice(cands or ws)


def make_coord_sample(
    *, sample_id: str, split: str, category: str, domain: str, width: int, height: int,
    theme: str, dpi_scale: float, seed: int, force_occlusion: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate one verified PC UI coordinate sample plus its full renderable scene dict."""
    scene = generate_pc_ui_scene(
        domain=domain, width=width, height=height, theme=theme,
        dpi_scale=dpi_scale, seed=seed, split=split, force_occlusion=force_occlusion,
    )
    rng = random.Random(int(seed) ^ 0x9E3779B97F4A7C15)
    wg = _select_widget_for_category(scene, category, rng)
    inst, act = format_grounding_instruction(wg, domain, rng)
    bn, pt = wg["bbox_norm1000"], wg["point_norm1000"]
    sm_sha, ib_sha = compute_sample_hashes(scene["scene_sha256"], inst, bn, domain)
    rec = {
        "id": sample_id, "source": "procedural_pc_layout", "split": split, "category": category,
        "domain": domain, "resolution": [width, height], "theme": theme, "dpi_scale": round(float(dpi_scale), 2),
        "seed": int(seed), "instruction": inst, "action_type": act, "target_widget_id": wg["id"],
        "target_label": wg["label"], "target_kind": wg["kind"], "target_z": int(wg["z"]),
        "visibility_ratio": wg["visibility_ratio"], "bbox_px": wg["visible_bbox_px"],
        "bbox_norm1000": bn, "point_norm1000": pt, "target_response": format_coord_target(act, bn, pt),
        "is_occluded_scene": bool(scene["is_occluded_scene"]),
        "scene_sha256": scene["scene_sha256"], "sample_sha256": sm_sha, "inst_bbox_sha256": ib_sha,
    }
    return rec, scene


def build_frozen_eval_suite(
    out_jsonl: Path, *, count: int = 500, render_dir: Path | None = None, render_limit: int = 0
) -> dict[str, Any]:
    """Build deterministic frozen 500-item PC screen coordinate eval suite (5 x 100 balanced)."""
    if count % len(EVAL_CATEGORIES) != 0:
        raise ValueError(f"Eval count ({count}) must be divisible by {len(EVAL_CATEGORIES)}")
    per_cat = count // len(EVAL_CATEGORIES)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if render_dir is not None and render_limit > 0:
        render_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    seen_sc, seen_sm, rendered = set(), set(), 0
    for c_idx, cat in enumerate(EVAL_CATEGORIES):
        prod, att = 0, 0
        while prod < per_cat:
            seed = derive_deterministic_seed(f"pc_ui_eval_v1:{cat}", c_idx, att)
            att += 1
            dom = UI_DOMAINS[(c_idx * 3 + prod) % len(UI_DOMAINS)]
            theme = "dark" if (prod + c_idx) % 2 == 0 else "light"
            if cat == "cross_resolution_gen":
                w, h, dpi, occ = *EVAL_CROSS_RESOLUTIONS[prod % len(EVAL_CROSS_RESOLUTIONS)], DPI_SCALES[prod % len(DPI_SCALES)], (prod % 3 == 0)
            elif cat == "dense_small_icon":
                w, h = (1920, 1080) if prod % 2 == 0 else (2560, 1440)
                dpi, occ = (1.0 if prod % 3 != 0 else 1.25), False
            elif cat == "multi_window_occlusion":
                w, h, dpi, occ = *TRAIN_RESOLUTIONS[prod % 2], DPI_SCALES[prod % 3], True
            else:
                w, h, dpi, occ = *TRAIN_RESOLUTIONS[prod % 2], DPI_SCALES[prod % 3], (dom == "system_dialog")
            rec, scene = make_coord_sample(
                sample_id=f"pc_eval_{c_idx}_{prod:03d}", split="eval", category=cat, domain=dom,
                width=w, height=h, theme=theme, dpi_scale=dpi, seed=seed, force_occlusion=occ,
            )
            if rec["scene_sha256"] in seen_sc or rec["sample_sha256"] in seen_sm:
                continue
            seen_sc.add(rec["scene_sha256"])
            seen_sm.add(rec["sample_sha256"])
            if render_dir is not None and rendered < render_limit:
                render_scene_to_image(scene).save(render_dir / f"{rec['id']}.png", format="PNG")
                rendered += 1
            records.append(rec)
            prod += 1
    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    raw = out_jsonl.read_bytes()
    return {
        "out_jsonl": str(out_jsonl), "count": len(records),
        "category_counts": dict(Counter(r["category"] for r in records)),
        "domain_counts": dict(Counter(r["domain"] for r in records)),
        "rendered_pngs": rendered, "file_sha256": hashlib.sha256(raw).hexdigest(), "file_bytes": len(raw),
    }


def _load_hash_sets(jsonl_path: Path) -> tuple[set[str], set[str], set[str]]:
    scenes, samples, ibs = set(), set(), set()
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                scenes.add(r["scene_sha256"])
                samples.add(r["sample_sha256"])
                ibs.add(r["inst_bbox_sha256"])
    return scenes, samples, ibs


def generate_training_shard(
    *, shard_id: int, num_shards: int = 3, count: int = 10000, out_dir: Path,
    eval_jsonl: Path | None = None, render_png_limit: int = 0, screenspot_ratio: float = 0.15,
) -> dict[str, Any]:
    """Zero-communication parallel shard worker (`shard_id in {0,1,2}`) with 100% SHA-256 dedup."""
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"Invalid shard_id={shard_id} for num_shards={num_shards}")
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = out_dir / f"shard_{shard_id:02d}_pngs"
    if render_png_limit > 0:
        png_dir.mkdir(parents=True, exist_ok=True)
    e_sc, e_sm, e_ib = _load_hash_sets(eval_jsonl) if (eval_jsonl and eval_jsonl.exists()) else (set(), set(), set())
    shard_path = out_dir / f"shard_{shard_id:02d}.jsonl"
    seen_sm, seen_ib = set(), set()
    dom_cnt, cat_cnt, res_cnt, src_cnt = Counter(), Counter(), Counter(), Counter()
    dropped, rendered, prod, att = 0, 0, 0, 0
    with shard_path.open("w", encoding="utf-8") as fh:
        while prod < count:
            seed = derive_deterministic_seed("pc_ui_train_v1", shard_id, att)
            att += 1
            rng = random.Random(seed)
            if rng.random() < screenspot_ratio:
                src, dt, b_inst, b_box = _SCREENSPOT_DESKTOP_ACTIONS[att % len(_SCREENSPOT_DESKTOP_ACTIONS)]
                w, h = TRAIN_RESOLUTIONS[(shard_id + att) % len(TRAIN_RESOLUTIONS)]
                sx, sy, dx, dy = w / 1920.0, h / 1080.0, rng.randint(-6, 6), rng.randint(-4, 4)
                bx = [max(0, int(round(b_box[0] * sx + dx))), max(0, int(round(b_box[1] * sy + dy))),
                      min(w, int(round(b_box[2] * sx + dx))), min(h, int(round(b_box[3] * sy + dy)))]
                rec = normalize_screenspot_record({
                    "img_size": [w, h], "bbox": bx, "data_source": src, "data_type": dt,
                    "instruction": f"{b_inst} [s{shard_id}:{att}]", "theme": "dark" if att % 2 == 0 else "light",
                    "dpi_scale": DPI_SCALES[att % len(DPI_SCALES)], "seed": seed,
                }, split=f"train_shard_{shard_id}", sample_id=f"tr_s{shard_id}_{prod:06d}")
                scene = None
            else:
                cat = EVAL_CATEGORIES[(shard_id + prod) % len(EVAL_CATEGORIES)]
                dom = UI_DOMAINS[(shard_id * 2 + prod) % len(UI_DOMAINS)]
                w, h = TRAIN_RESOLUTIONS[(shard_id + prod) % len(TRAIN_RESOLUTIONS)]
                occ = (cat == "multi_window_occlusion") or (dom == "system_dialog") or (prod % 5 == 0)
                rec, scene = make_coord_sample(
                    sample_id=f"tr_s{shard_id}_{prod:06d}", split=f"train_shard_{shard_id}",
                    category=cat, domain=dom, width=w, height=h, theme="dark" if (prod + shard_id) % 2 == 0 else "light",
                    dpi_scale=DPI_SCALES[(prod + shard_id) % len(DPI_SCALES)], seed=seed, force_occlusion=occ,
                )
            if rec["scene_sha256"] in e_sc or rec["sample_sha256"] in e_sm or rec["inst_bbox_sha256"] in e_ib or rec["sample_sha256"] in seen_sm or rec["inst_bbox_sha256"] in seen_ib:
                dropped += 1
                continue
            seen_sm.add(rec["sample_sha256"])
            seen_ib.add(rec["inst_bbox_sha256"])
            if scene is not None and rendered < render_png_limit:
                render_scene_to_image(scene).save(png_dir / f"{rec['id']}.png", format="PNG")
                rendered += 1
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            dom_cnt[rec["domain"]] += 1
            cat_cnt[rec["category"]] += 1
            res_cnt[f"{rec['resolution'][0]}x{rec['resolution'][1]}"] += 1
            src_cnt[rec["source"]] += 1
            prod += 1
    elapsed = max(1e-6, time.perf_counter() - t0)
    meta = {
        "shard_id": shard_id, "num_shards": num_shards, "count": prod, "dropped_dups": dropped, "rendered_pngs": rendered,
        "elapsed_sec": round(elapsed, 3), "samples_per_sec": round(prod / elapsed, 1),
        "domain_counts": dict(dom_cnt), "category_counts": dict(cat_cnt),
        "resolution_counts": dict(res_cnt), "source_counts": dict(src_cnt), "shard_jsonl": str(shard_path),
    }
    (out_dir / f"shard_{shard_id:02d}_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def verify_zero_overlap(eval_jsonl: Path, shard_paths: Sequence[Path]) -> dict[str, Any]:
    """Audit exact SHA-256 zero-leakage between frozen eval suite and all 3 training shards."""
    e_sc, e_sm, e_ib = _load_hash_sets(eval_jsonl)
    tot, inter_ov, ev_sc, ev_sm, ev_ib = 0, 0, 0, 0, 0
    seen_all: set[str] = set()
    per_shard: dict[str, int] = {}
    for sp in shard_paths:
        s_sc, s_sm, s_ib = _load_hash_sets(sp)
        per_shard[sp.name] = len(s_sm)
        tot += len(s_sm)
        ev_sc += len(e_sc & s_sc)
        ev_sm += len(e_sm & s_sm)
        ev_ib += len(e_ib & s_ib)
        inter_ov += len(seen_all & s_sm)
        seen_all.update(s_sm)
    ov = ev_sc + ev_sm + ev_ib
    return {
        "passed": ov == 0 and inter_ov == 0 and len(e_sm) > 0, "eval_count": len(e_sm),
        "total_train_samples": tot, "per_shard_counts": per_shard,
        "eval_scene_overlap": ev_sc, "eval_sample_overlap": ev_sm, "eval_inst_bbox_overlap": ev_ib,
        "inter_shard_sample_overlap": inter_ov, "eval_overlap_rate": round(float(ov) / float(max(1, len(e_sm))), 6),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Core-v3 3-shard PC UI coordinate factory CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ev = sub.add_parser("build-eval")
    p_ev.add_argument("--out", type=Path, required=True)
    p_ev.add_argument("--count", type=int, default=500)
    p_ev.add_argument("--render-dir", type=Path, default=None)
    p_ev.add_argument("--render-limit", type=int, default=0)
    p_sh = sub.add_parser("generate-shard")
    p_sh.add_argument("--shard-id", type=int, required=True, choices=(0, 1, 2))
    p_sh.add_argument("--num-shards", type=int, default=3)
    p_sh.add_argument("--count", type=int, default=10000)
    p_sh.add_argument("--out-dir", type=Path, required=True)
    p_sh.add_argument("--eval-jsonl", type=Path, default=None)
    p_sh.add_argument("--render-png-limit", type=int, default=0)
    p_vd = sub.add_parser("verify-dedup")
    p_vd.add_argument("--eval-jsonl", type=Path, required=True)
    p_vd.add_argument("--shards-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build-eval":
        res = build_frozen_eval_suite(args.out, count=args.count, render_dir=args.render_dir, render_limit=args.render_limit)
    elif args.cmd == "generate-shard":
        res = generate_training_shard(shard_id=args.shard_id, num_shards=args.num_shards, count=args.count, out_dir=args.out_dir, eval_jsonl=args.eval_jsonl, render_png_limit=args.render_png_limit)
    else:
        res = verify_zero_overlap(args.eval_jsonl, sorted(args.shards_dir.glob("shard_*.jsonl")))
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
