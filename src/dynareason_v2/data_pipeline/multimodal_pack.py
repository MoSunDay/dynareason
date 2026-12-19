"""Pure-functional multimodal terminal/diagram/table/code generator and streaming shard packer (0 class)."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

_TERM_CODES = ("SYS-710", "SYS-724", "SYS-739", "SYS-752", "SYS-768", "SYS-781")
_NODES = ("Ingress", "Planner", "Router", "ShardA", "ShardB", "Merger", "Worker", "Store")


def image_to_core_v2_patches(
    img: Image.Image,
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
) -> dict[str, Any]:
    """Convert RGB PIL image into Core-v2 2x2-merge-ordered patches [N_patches, C*T*P*P] + metadata."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    unit = patch_size * spatial_merge_size
    if w <= 0 or h <= 0 or (w % unit != 0) or (h % unit != 0):
        raise ValueError(f"Image size ({w}x{h}) must be positive multiples of {unit}")

    arr = np.asarray(rgb, dtype=np.float32)
    pix_std = float(arr.std())
    if pix_std < 1.0:
        raise ValueError(f"Image appears blank/constant (pixel_std={pix_std:.4f})")

    # Normalize to [-1, 1] matching Qwen3.5 / ORLM vision preprocessing
    norm = (arr / 255.0 - 0.5) / 0.5  # [H, W, 3]
    chw = np.transpose(norm, (2, 0, 1))  # [3, H, W]
    grid_h, grid_w = h // patch_size, w // patch_size
    hm, wm = grid_h // spatial_merge_size, grid_w // spatial_merge_size

    # Reshape into [3, hm, m, P, wm, m, P] -> [hm, wm, m, m, 3, P, P]
    blk = chw.reshape(3, hm, spatial_merge_size, patch_size, wm, spatial_merge_size, patch_size)
    blk = np.transpose(blk, (1, 4, 2, 5, 0, 3, 6))
    blk = np.repeat(blk[:, :, :, :, :, None, :, :], temporal_patch_size, axis=5)  # [hm, wm, m, m, 3, T, P, P]
    patches = blk.reshape(grid_h * grid_w, 3 * temporal_patch_size * patch_size * patch_size).astype(np.float32)

    return {
        "patches": patches,
        "width": w,
        "height": h,
        "grid_h": grid_h,
        "grid_w": grid_w,
        "n_patches": grid_h * grid_w,
        "n_vision_tokens": hm * wm,
        "pixel_std": round(pix_std, 4),
    }


def _render_terminal_shot(rng: random.Random, idx: int, lang: str) -> dict[str, Any]:
    img = Image.new("RGB", (192, 128), color=(18, 22, 28))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 191, 20], fill=(38, 46, 58))
    draw.text((8, 5), "sandbox-tty0  bash", fill=(200, 220, 240))
    code = _TERM_CODES[idx % len(_TERM_CODES)]
    rc = rng.choice((1, 2, 127))
    port = rng.randint(8200, 8990)
    draw.text((8, 30), f"$ check-node --port {port}", fill=(120, 235, 160))
    draw.text((8, 50), f"STATUS: FAILED rc={rc}", fill=(245, 110, 110))
    draw.text((8, 70), f"DIAG_TAG: [{code}]", fill=(250, 220, 110))
    draw.text((8, 92), f"RETRY_HINT: inspect port {port}", fill=(175, 195, 215))

    q = (
        "读取终端截图中的诊断标签 DIAG_TAG 与退出码 rc，并说明需排查的端口。"
        if lang == "zh"
        else "Read the DIAG_TAG, exit code rc, and port to inspect from this terminal screenshot."
    )
    a = (
        f"截图显示诊断标签为 {code}，退出码 rc={rc}，需检查端口 {port}。"
        if lang == "zh"
        else f"The terminal screenshot shows DIAG_TAG={code}, exit code rc={rc}, and port {port}."
    )
    return {"modality_task": "terminal_shot", "image": img, "question": q, "answer": a, "lang": lang}


def _render_arch_diagram(rng: random.Random, idx: int, lang: str) -> dict[str, Any]:
    img = Image.new("RGB", (224, 128), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)
    n1, n2, n3 = rng.sample(_NODES, 3)
    l1, l2, l3 = rng.randint(4, 15), rng.randint(25, 85), rng.randint(5, 20)
    boxes = [((10, 40, 68, 88), n1, f"{l1}ms", (219, 234, 254)), ((84, 40, 142, 88), n2, f"{l2}ms", (254, 226, 226)), ((158, 40, 214, 88), n3, f"{l3}ms", (220, 252, 231))]
    for (x0, y0, x1, y1), name, lat, fill in boxes:
        draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(30, 41, 59), width=2)
        draw.text((x0 + 6, y0 + 10), name[:8], fill=(15, 23, 42))
        draw.text((x0 + 8, y0 + 28), lat, fill=(15, 23, 42))
    draw.line([68, 64, 84, 64], fill=(15, 23, 42), width=2)
    draw.line([142, 64, 158, 64], fill=(15, 23, 42), width=2)

    q = (
        "观察架构流程图中的三个串联节点及延迟，指出延迟最高的瓶颈节点与总延迟。"
        if lang == "zh"
        else "Inspect the 3-stage pipeline diagram and identify the highest-latency bottleneck node and total latency."
    )
    tot = l1 + l2 + l3
    a = (
        f"串联路径为 {n1}({l1}ms) -> {n2}({l2}ms) -> {n3}({l3}ms)，瓶颈节点是 {n2}（{l2}ms），总延迟 {tot}ms。"
        if lang == "zh"
        else f"Pipeline {n1}({l1}ms) -> {n2}({l2}ms) -> {n3}({l3}ms): bottleneck is {n2} at {l2}ms, total latency is {tot}ms."
    )
    return {"modality_task": "arch_diagram", "image": img, "question": q, "answer": a, "lang": lang}


def _render_table_chart(rng: random.Random, idx: int, lang: str) -> dict[str, Any]:
    img = Image.new("RGB", (192, 128), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    rows = [(f"S{idx % 5 + 1}", rng.randint(15, 45)), (f"S{idx % 5 + 2}", rng.randint(50, 95)), (f"S{idx % 5 + 3}", rng.randint(10, 40))]
    draw.rectangle([8, 8, 184, 28], fill=(30, 41, 59))
    draw.text((14, 13), "SHARD     HITS   BAR", fill=(255, 255, 255))
    for ri, (label, val) in enumerate(rows):
        y = 34 + ri * 28
        draw.rectangle([8, y, 184, y + 24], outline=(203, 213, 225))
        draw.text((14, y + 6), f"{label:<8}  {val:>3}", fill=(15, 23, 42))
        bar_w = int(val * 0.8)
        draw.rectangle([96, y + 5, 96 + bar_w, y + 19], fill=(59, 130, 246))

    best_lbl, best_val = max(rows, key=lambda kv: kv[1])
    total = sum(v for _, v in rows)
    q = (
        "读取表格与柱状图中的命中数，给出命中最高的分片编号与三行总计。"
        if lang == "zh"
        else "Read the shard hit table/bar chart and report the highest-hit shard and the total hits across all 3 rows."
    )
    a = (
        f"命中最高的是 {best_lbl}（{best_val} 次），三行总计 {total} 次。"
        if lang == "zh"
        else f"Highest-hit shard is {best_lbl} ({best_val} hits); total across all 3 rows is {total}."
    )
    return {"modality_task": "table_chart", "image": img, "question": q, "answer": a, "lang": lang}


def _render_code_snapshot(rng: random.Random, idx: int, lang: str) -> dict[str, Any]:
    img = Image.new("RGB", (192, 128), color=(24, 24, 32))
    draw = ImageDraw.Draw(img)
    base, mul = rng.randint(4, 16), rng.randint(2, 5)
    lines = [
        f"1: def scale_val(x):",
        f"2:     base = {base}",
        f"3:     return (x + base) * {mul}",
        f"4: # eval at x = 2",
    ]
    for li, ln in enumerate(lines):
        draw.text((10, 14 + li * 24), ln, fill=(220, 230, 245) if li < 3 else (140, 160, 180))

    ans_val = (2 + base) * mul
    q = (
        "阅读代码截图中的 scale_val 函数，计算当输入 x = 2 时的返回值。"
        if lang == "zh"
        else "Read the scale_val function in the code snapshot and compute its return value for x = 2."
    )
    a = (
        f"代入 x=2，base={base}，乘数 {mul}，结果为 (2 + {base}) * {mul} = {ans_val}。"
        if lang == "zh"
        else f"With x=2, base={base}, multiplier={mul}, scale_val(2) = (2 + {base}) * {mul} = {ans_val}."
    )
    return {"modality_task": "code_snapshot", "image": img, "question": q, "answer": a, "lang": lang}


_RENDERERS = (_render_terminal_shot, _render_arch_diagram, _render_table_chart, _render_code_snapshot)


def format_multimodal_sample_text(*, question: str, answer: str, n_vision_tokens: int, lang: str) -> str:
    """Format multimodal QA sample with exact <vision_start> + N*<image_pad> + <vision_end> slots."""
    pads = "<image_pad>" * int(n_vision_tokens)
    think = "先对齐视觉特征块中的文字与布局，再给出准确结论。" if lang == "zh" else "Ground visual patch tokens first, then answer concisely."
    return (
        f"<|im_start|>user\n<vision_start>{pads}<vision_end>\n{question}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>{think}</think>\n{answer}<|im_end|>"
    )


def pack_multimodal_shards(
    out_dir: Path | str,
    *,
    count: int = 32,
    shard_size: int = 16,
    seed: int = 20260602,
    save_patch_npz: bool = True,
) -> dict[str, Any]:
    """Generate and pack streaming multimodal shards (JSONL + PNG + optional NPZ patches + manifest)."""
    odir = Path(out_dir)
    img_dir = odir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    records: list[dict[str, Any]] = []
    patch_map: dict[str, np.ndarray] = {}
    task_counts: dict[str, int] = {}

    for i in range(int(count)):
        lang = "zh" if (i % 2 == 0) else "en"
        sample = _RENDERERS[i % len(_RENDERERS)](rng, i, lang)
        pinfo = image_to_core_v2_patches(sample["image"])

        rec_id = f"mm-{sample['modality_task']}-{i:05d}"
        img_rel = f"images/{rec_id}.png"
        img_path = odir / img_rel
        sample["image"].save(img_path, format="PNG")
        img_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()[:16]

        text = format_multimodal_sample_text(
            question=sample["question"],
            answer=sample["answer"],
            n_vision_tokens=pinfo["n_vision_tokens"],
            lang=lang,
        )
        rec = {
            "id": rec_id,
            "domain": "multimodal_vision",
            "modality_task": sample["modality_task"],
            "lang": lang,
            "image_path": img_rel,
            "image_meta": {
                "width": pinfo["width"],
                "height": pinfo["height"],
                "grid_h": pinfo["grid_h"],
                "grid_w": pinfo["grid_w"],
                "n_patches": pinfo["n_patches"],
                "n_vision_tokens": pinfo["n_vision_tokens"],
                "pixel_std": pinfo["pixel_std"],
                "sha256": img_sha,
            },
            "text": text,
        }
        records.append(rec)
        task_counts[sample["modality_task"]] = task_counts.get(sample["modality_task"], 0) + 1
        if save_patch_npz:
            patch_map[rec_id] = pinfo["patches"]

    shard_files: list[str] = []
    for si in range(0, len(records), max(1, int(shard_size))):
        chunk = records[si : si + int(shard_size)]
        sf = odir / f"mm_shard_{si // max(1, int(shard_size)):03d}.jsonl"
        sf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in chunk) + "\n", encoding="utf-8")
        shard_files.append(sf.name)

    npz_name = None
    if save_patch_npz and patch_map:
        npz_name = "mm_patches_f16.npz"
        np.savez_compressed(odir / npz_name, **{k: v.astype(np.float16) for k, v in patch_map.items()})

    manifest = {
        "out_dir": str(odir.resolve()),
        "total_records": len(records),
        "shard_files": shard_files,
        "patch_archive": npz_name,
        "task_counts": task_counts,
        "records": records,
    }
    (odir / "multimodal_manifest.json").write_text(
        json.dumps({k: v for k, v in manifest.items() if k != "records"}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_multimodal_shard(shard_jsonl: Path | str, root_dir: Path | str) -> dict[str, Any]:
    """Verify every record in a packed multimodal shard: PNG readability, ViT dims, and <image_pad> count."""
    s_path = Path(shard_jsonl)
    r_dir = Path(root_dir)
    checked = 0
    for line in s_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        meta = rec["image_meta"]
        img_p = r_dir / rec["image_path"]
        assert img_p.exists(), f"Missing image {img_p}"
        with Image.open(img_p) as im:
            pinfo = image_to_core_v2_patches(im)
        assert pinfo["grid_h"] == meta["grid_h"] and pinfo["grid_w"] == meta["grid_w"]
        assert pinfo["n_vision_tokens"] == meta["n_vision_tokens"]
        pad_count = str(rec["text"]).count("<image_pad>")
        assert pad_count == int(meta["n_vision_tokens"]), f"pad_count={pad_count} != {meta['n_vision_tokens']}"
        checked += 1
    return {"shard": s_path.name, "records_verified": checked, "passed": checked > 0}
