"""Pure-functional high-res PC desktop UI layout engine, occlusion solver & Pillow renderer (0 class)."""

from __future__ import annotations

import hashlib
import random
from functools import lru_cache
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

UI_DOMAINS: tuple[str, ...] = (
    "web_app", "electron_app", "gtk_desktop", "terminal", "code_ide", "browser", "system_dialog",
)
TRAIN_RESOLUTIONS: tuple[tuple[int, int], ...] = ((1920, 1080), (2560, 1440), (3840, 2160))
EVAL_CROSS_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (2560, 1440), (3840, 2160), (2560, 1080), (1600, 900), (1920, 1200),
)
DPI_SCALES: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)

THEMES: Mapping[str, Mapping[str, tuple[int, int, int]]] = {
    "dark": {
        "desktop": (22, 26, 34), "panel": (30, 35, 46), "surface": (38, 44, 58),
        "surface_alt": (46, 54, 70), "border": (72, 82, 102), "accent": (56, 132, 244),
        "danger": (214, 76, 86), "ok": (52, 174, 114), "warn": (224, 166, 48),
        "text": (232, 238, 248), "muted": (154, 166, 188), "input": (24, 29, 38),
    },
    "light": {
        "desktop": (228, 233, 242), "panel": (244, 246, 250), "surface": (255, 255, 255),
        "surface_alt": (236, 240, 247), "border": (190, 198, 214), "accent": (34, 108, 224),
        "danger": (204, 56, 68), "ok": (34, 152, 92), "warn": (202, 140, 24),
        "text": (26, 32, 44), "muted": (96, 108, 128), "input": (250, 251, 254),
    },
}

# Disjoint vocabularies between train shards and frozen eval set (zero lexical/layout leakage)
VOCAB_POOLS: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    "train": {
        "nav": ("仪表盘", "部署列表", "路由规则", "镜像仓库", "日志中心", "任务队列", "集群节点", "权限策略", "Dashboard", "Deployments", "Pipelines", "Metrics"),
        "btn": ("立即部署", "保存配置", "新建任务", "导出报告", "刷新状态", "应用变更", "取消", "确认提交", "Run Build", "Sync Now", "Apply", "Reset"),
        "icons": ("search", "settings", "refresh", "close", "add", "pin", "bell", "folder", "terminal", "git", "play", "pause", "lock", "home", "back", "next"),
        "files": ("router_core.py", "worker_pool.zig", "kernel_opt.cu", "build_cfg.toml", "sync_plan.json", "deploy.sh", "metrics_agg.py", "cache_ring.zig"),
        "urls": ("https://example.com/console/v2", "http://127.0.0.1:8080/status", "http://localhost:3000/pipelines", "https://example.com/docs/api"),
        "cmds": ("pytest -q tests/test_router.py", "git status -sb", "nvidia-smi --query-gpu=name", "ls -la artifacts/shards", "rg TODO src/core", "df -h /data"),
        "dialog_titles": ("确认发布新权重", "系统网络配置", "保存当前工作区", "Workspace Preferences", "Confirm Rollback"),
    },
    "eval": {
        "nav": ("拓扑视图", "审计快照", "告警大盘", "算力配额", "模型注册", "评测基准", "密钥轮换", "存储卷", "Topology", "AuditLog", "Quotas", "Benchmarks"),
        "btn": ("触发灰度", "回滚快照", "校验哈希", "冻结版本", "下载清单", "执行体检", "放弃修改", "核准上线", "Verify SHA", "Freeze Eval", "Rollback", "Inspect"),
        "icons": ("filter", "bookmark", "trash", "upload", "download", "zoom_in", "zoom_out", "split", "maximize", "minimize", "wifi", "volume", "battery", "clock", "edit", "copy"),
        "files": ("eval_gate_v1.py", "screen_rope.zig", "coord_norm.py", "anyres_tile.cu", "audit_manifest.json", "release_check.sh", "vision_head.py", "tile_plan.zig"),
        "urls": ("https://example.com/eval/coord-v1", "http://127.0.0.1:8091/healthz", "http://localhost:9000/audit", "https://example.com/bench/screens"),
        "cmds": ("python3 scripts/verify_eval.py --strict", "sha256sum eval_data/pc_screen_coord_v1.jsonl", "ss -tlnp | grep 8081", "uptime -p", "wc -l src/vision/*.py", "free -h"),
        "dialog_titles": ("冻结评测集校验", "多屏缩放首选项", "确认热切换版本", "Screen Scaling Settings", "Audit Gate Confirmation"),
    },
}


def px_bbox_to_norm1000(bbox_px: Sequence[float], width: int, height: int) -> list[int]:
    """Convert pixel `[x1, y1, x2, y2]` to exact clamped `[0..1000]` normalized integers."""
    x1, y1, x2, y2 = (float(v) for v in bbox_px)
    nx1 = max(0, min(1000, int(round(1000.0 * x1 / max(1, width)))))
    ny1 = max(0, min(1000, int(round(1000.0 * y1 / max(1, height)))))
    nx2 = max(nx1, min(1000, int(round(1000.0 * x2 / max(1, width)))))
    ny2 = max(ny1, min(1000, int(round(1000.0 * y2 / max(1, height)))))
    return [nx1, ny1, nx2, ny2]


def bbox_center_norm1000(bbox_norm: Sequence[int]) -> list[int]:
    """Return integer center `[cx, cy]` inside `[0..1000]` guaranteed inside `bbox_norm`."""
    x1, y1, x2, y2 = (int(v) for v in bbox_norm)
    return [(x1 + x2) // 2, (y1 + y2) // 2]


def norm1000_to_px_point(cx: int, cy: int, width: int, height: int) -> tuple[float, float]:
    """Map `[0..1000]` normalized point back to sub-pixel screen coordinates."""
    return (float(cx) * float(width) / 1000.0, float(cy) * float(height) / 1000.0)


def _rect_area(b: Sequence[int]) -> int:
    return max(0, int(b[2]) - int(b[0])) * max(0, int(b[3]) - int(b[1]))


def _rect_intersect(a: Sequence[int], b: Sequence[int]) -> list[int] | None:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return [x1, y1, x2, y2] if (x2 > x1 and y2 > y1) else None


def compute_visible_bbox(target_px: Sequence[int], occluders_px: Sequence[Sequence[int]]) -> tuple[list[int] | None, float]:
    """Compute exact largest unoccluded sub-rectangle & visibility ratio under z-order occlusion."""
    t = [int(v) for v in target_px]
    orig_area = _rect_area(t)
    if orig_area <= 0:
        return None, 0.0
    rects = [t]
    for occ in occluders_px:
        next_rects: list[list[int]] = []
        for r in rects:
            inter = _rect_intersect(r, occ)
            if inter is None:
                next_rects.append(r)
                continue
            ix1, iy1, ix2, iy2 = inter
            if iy1 > r[1]:
                next_rects.append([r[0], r[1], r[2], iy1])
            if iy2 < r[3]:
                next_rects.append([r[0], iy2, r[2], r[3]])
            if ix1 > r[0]:
                next_rects.append([r[0], iy1, ix1, iy2])
            if ix2 < r[2]:
                next_rects.append([ix2, iy1, r[2], iy2])
        rects = [nr for nr in next_rects if (nr[2] - nr[0]) >= 8 and (nr[3] - nr[1]) >= 8]
        if not rects:
            return None, 0.0
    vis_area = sum(_rect_area(r) for r in rects)
    best = max(rects, key=_rect_area)
    if (best[2] - best[0]) < 12 or (best[3] - best[1]) < 12:
        return None, 0.0
    return best, min(1.0, float(vis_area) / float(orig_area))


def _clamp_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> list[int]:
    cx1, cy1 = max(2, min(w - 10, int(x1))), max(2, min(h - 10, int(y1)))
    cx2, cy2 = max(cx1 + 8, min(w - 2, int(x2))), max(cy1 + 8, min(h - 2, int(y2)))
    return [cx1, cy1, cx2, cy2]


def _make_widget(wid: str, kind: str, label: str, bbox: list[int], z: int, *, glyph: str = "", style: str = "surface") -> dict[str, Any]:
    return {"id": wid, "kind": kind, "label": label, "bbox_px": bbox, "z": z, "glyph": glyph, "style": style}


def generate_pc_ui_scene(
    *,
    domain: str,
    width: int,
    height: int,
    theme: str,
    dpi_scale: float,
    seed: int,
    split: str = "train",
    force_occlusion: bool = False,
) -> dict[str, Any]:
    """Deterministically build a multi-widget PC desktop layout with exact sub-pixel ground truth."""
    rng = random.Random(int(seed))
    pool = VOCAB_POOLS["eval" if split == "eval" else "train"]
    sc = float(dpi_scale)
    s = lambda px: max(1, int(round(px * sc)))
    widgets: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []

    # Top OS panel + dense 16x16px..24x24px system tray micro-icons
    bar_h = min(int(height * 0.06), max(28, s(32)))
    windows.append({"id": "os_bar", "bbox_px": [0, 0, width, bar_h], "z": 0, "style": "panel", "title": ""})
    icon_sz = max(16, min(24, int(round(16 * min(sc, 1.5)))))
    tray_icons = rng.sample(pool["icons"], k=6)
    for idx, ic in enumerate(tray_icons):
        ix2 = width - 10 - idx * (icon_sz + 8)
        ix1 = ix2 - icon_sz
        iy1 = max(2, (bar_h - icon_sz) // 2)
        widgets.append(_make_widget(f"tray_{idx}", "icon_16", ic, _clamp_box(ix1, iy1, ix2, iy1 + icon_sz, width, height), 0, glyph=ic, style="surface_alt"))

    # Primary application window
    pad_x, pad_y = rng.randint(24, max(32, width // 14)), bar_h + rng.randint(16, max(24, height // 16))
    win_w = min(width - pad_x - 20, max(int(width * 0.68), width - pad_x * 2))
    win_h = min(height - pad_y - 20, max(int(height * 0.72), height - pad_y - 36))
    wx1, wy1, wx2, wy2 = pad_x, pad_y, pad_x + win_w, pad_y + win_h
    title_h = max(28, s(32))
    win_title = f"{domain.upper()} - {rng.choice(pool['files'])}"
    windows.append({"id": "main_win", "bbox_px": [wx1, wy1, wx2, wy2], "z": 0, "style": "surface", "title": win_title, "title_h": title_h})

    # Window titlebar micro-control buttons (16x16..24x24)
    for idx, (ctl, col) in enumerate((("close", "danger"), ("maximize", "ok"), ("minimize", "warn"))):
        cx2 = wx2 - 10 - idx * (icon_sz + 6)
        cy1 = wy1 + max(4, (title_h - icon_sz) // 2)
        widgets.append(_make_widget(f"win_{ctl}", "icon_16", f"window_{ctl}", _clamp_box(cx2 - icon_sz, cy1, cx2, cy1 + icon_sz, width, height), 0, glyph=ctl, style=col))

    cy_top = wy1 + title_h + 8
    tb_h = max(32, s(36))
    tb_icons = rng.sample(pool["icons"], k=7)
    for idx, ic in enumerate(tb_icons):
        tx1 = wx1 + 14 + idx * (icon_sz + 10)
        ty1 = cy_top + max(4, (tb_h - icon_sz) // 2)
        widgets.append(_make_widget(f"tb_{idx}", "icon_16", f"toolbar_{ic}", _clamp_box(tx1, ty1, tx1 + icon_sz, ty1 + icon_sz, width, height), 0, glyph=ic, style="surface_alt"))

    # Address / Search input + primary button
    addr_x1 = wx1 + 14 + 7 * (icon_sz + 10) + 12
    addr_x2 = min(wx2 - 140, addr_x1 + max(240, int(win_w * 0.42)))
    if addr_x2 - addr_x1 >= 120:
        addr_lbl = rng.choice(pool["urls"]) if domain in ("browser", "web_app") else f"Search {rng.choice(pool['files'])}"
        widgets.append(_make_widget("addr_input", "input", addr_lbl, _clamp_box(addr_x1, cy_top + 3, addr_x2, cy_top + tb_h - 3, width, height), 0, style="input"))
    act_lbl = rng.choice(pool["btn"])
    widgets.append(_make_widget("tb_primary_btn", "button", act_lbl, _clamp_box(wx2 - 128, cy_top + 3, wx2 - 14, cy_top + tb_h - 3, width, height), 0, style="accent"))

    body_y = cy_top + tb_h + 10
    side_w = max(140, min(260, int(win_w * 0.18)))
    side_items = rng.sample(pool["files"] if domain in ("code_ide", "gtk_desktop") else pool["nav"], k=6)
    row_h = max(24, s(28))
    for idx, lbl in enumerate(side_items):
        ry1 = body_y + idx * (row_h + 6)
        if ry1 + row_h < wy2 - 16:
            widgets.append(_make_widget(f"side_{idx}", "menu_item", lbl, _clamp_box(wx1 + 12, ry1, wx1 + side_w - 8, ry1 + row_h, width, height), 0, style="surface_alt"))

    # Content pane: tabs with 16x16 close micro-icons + dense text/code/terminal lines + bottom controls
    cx1, cx2 = wx1 + side_w + 14, wx2 - 16
    tab_names = rng.sample(pool["files"] if domain in ("code_ide", "terminal") else pool["nav"], k=3)
    tab_w = min(190, max(110, (cx2 - cx1 - 24) // 3))
    for idx, tname in enumerate(tab_names):
        tx1 = cx1 + idx * (tab_w + 6)
        widgets.append(_make_widget(f"tab_{idx}", "tab", tname, _clamp_box(tx1, body_y, tx1 + tab_w - icon_sz - 4, body_y + row_h, width, height), 0, style="surface_alt"))
        widgets.append(_make_widget(f"tab_close_{idx}", "icon_16", f"close_{tname}", _clamp_box(tx1 + tab_w - icon_sz - 2, body_y + 4, tx1 + tab_w - 2, body_y + 4 + icon_sz, width, height), 0, glyph="close", style="surface_alt"))

    lines_y, line_h = body_y + row_h + 14, max(20, s(22))
    line_pool = pool["cmds"] if domain in ("terminal", "code_ide") else pool["nav"]
    for idx in range(7):
        ly1 = lines_y + idx * (line_h + 6)
        if ly1 + line_h > wy2 - 64:
            break
        prefix = f"$ {rng.choice(pool['cmds'])}" if domain == "terminal" else f"{idx + 1:02d}  {rng.choice(line_pool)} :: {rng.choice(pool['files'])}"
        widgets.append(_make_widget(f"line_{idx}", "text_line", prefix, _clamp_box(cx1 + 6, ly1, min(cx2 - 12, cx1 + max(320, int((cx2 - cx1) * 0.78))), ly1 + line_h, width, height), 0, style="input" if domain == "terminal" else "surface"))

    foot_y = wy2 - max(44, s(48))
    btn_labels = rng.sample(pool["btn"], k=3)
    widgets.append(_make_widget("chk_opt", "checkbox", f"Enable {rng.choice(pool['nav'])}", _clamp_box(cx1 + 8, foot_y + 6, cx1 + 210, foot_y + 32, width, height), 0, style="surface_alt"))
    for idx, bl in enumerate(btn_labels):
        bx2 = cx2 - 10 - idx * 124
        widgets.append(_make_widget(f"foot_btn_{idx}", "button", bl, _clamp_box(bx2 - 112, foot_y + 4, bx2, foot_y + 34, width, height), 0, style="accent" if idx == 0 else "surface_alt"))

    # Optional floating modal / overlapping second window (z=1) for multi-window occlusion
    has_occ = bool(force_occlusion or domain == "system_dialog")
    occluders: list[list[int]] = []
    if has_occ:
        mw, mh = max(360, min(580, int(width * 0.30))), max(210, min(320, int(height * 0.28)))
        mx1 = max(wx1 + 60, min(wx2 - mw - 24, wx1 + int(win_w * rng.uniform(0.24, 0.48))))
        my1 = max(body_y + 20, min(wy2 - mh - 20, body_y + int(win_h * rng.uniform(0.16, 0.36))))
        mx2, my2 = mx1 + mw, my1 + mh
        occluders.append([mx1, my1, mx2, my2])
        windows.append({"id": "modal_win", "bbox_px": [mx1, my1, mx2, my2], "z": 1, "style": "panel", "title": rng.choice(pool["dialog_titles"]), "title_h": title_h})
        widgets.append(_make_widget("modal_close", "icon_16", "modal_close", _clamp_box(mx2 - icon_sz - 8, my1 + 6, mx2 - 8, my1 + 6 + icon_sz, width, height), 1, glyph="close", style="danger"))
        widgets.append(_make_widget("modal_input", "input", f"Target: {rng.choice(pool['files'])}", _clamp_box(mx1 + 18, my1 + title_h + 20, mx2 - 18, my1 + title_h + 52, width, height), 1, style="input"))
        widgets.append(_make_widget("modal_line", "text_line", f"Action: {rng.choice(pool['cmds'])}", _clamp_box(mx1 + 18, my1 + title_h + 66, mx2 - 18, my1 + title_h + 92, width, height), 1, style="surface"))
        m_btns = rng.sample(pool["btn"], k=2)
        widgets.append(_make_widget("modal_ok", "button", m_btns[0], _clamp_box(mx2 - 118, my2 - 44, mx2 - 16, my2 - 14, width, height), 1, style="accent"))
        widgets.append(_make_widget("modal_cancel", "button", m_btns[1], _clamp_box(mx2 - 230, my2 - 44, mx2 - 128, my2 - 14, width, height), 1, style="surface_alt"))

    final_widgets: list[dict[str, Any]] = []
    for w_item in widgets:
        if w_item["z"] == 0 and occluders:
            vis_box, vis_ratio = compute_visible_bbox(w_item["bbox_px"], occluders)
            if vis_box is None or vis_ratio < 0.35:
                continue
            eff_box, partially_occluded = vis_box, vis_ratio < 0.999
        else:
            eff_box, vis_ratio, partially_occluded = w_item["bbox_px"], 1.0, False
        nb = px_bbox_to_norm1000(eff_box, width, height)
        final_widgets.append({
            **w_item,
            "visible_bbox_px": eff_box,
            "visibility_ratio": round(vis_ratio, 4),
            "partially_occluded": partially_occluded,
            "bbox_norm1000": nb,
            "point_norm1000": bbox_center_norm1000(nb),
        })

    sig_src = f"{split}|{domain}|{width}x{height}|{theme}|{dpi_scale}|{seed}|{has_occ}|{len(final_widgets)}|" + "|".join(
        f"{x['id']}:{x['label']}:{x['visible_bbox_px']}" for x in final_widgets
    )
    return {
        "domain": domain, "split": split, "width": width, "height": height, "theme": theme,
        "dpi_scale": round(sc, 2), "seed": int(seed), "is_occluded_scene": has_occ,
        "windows": windows, "widgets": final_widgets,
        "scene_sha256": hashlib.sha256(sig_src.encode("utf-8")).hexdigest(),
    }


@lru_cache(maxsize=32)
def _load_font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        ("/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")
        if mono
        else ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    )
    for fp in paths:
        try:
            return ImageFont.truetype(fp, size=max(10, int(size)))
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_icon_glyph(draw: ImageDraw.ImageDraw, box: Sequence[int], glyph: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    cx, cy, r = (x1 + x2) // 2, (y1 + y2) // 2, max(3, min(x2 - x1, y2 - y1) // 3)
    if glyph == "close":
        draw.line([(x1 + 4, y1 + 4), (x2 - 4, y2 - 4)], fill=color, width=2)
        draw.line([(x1 + 4, y2 - 4), (x2 - 4, y1 + 4)], fill=color, width=2)
    elif glyph in ("add", "zoom_in"):
        draw.line([(cx, y1 + 3), (cx, y2 - 3)], fill=color, width=2)
        draw.line([(x1 + 3, cy), (x2 - 3, cy)], fill=color, width=2)
    elif glyph in ("minimize", "zoom_out"):
        draw.line([(x1 + 3, cy), (x2 - 3, cy)], fill=color, width=2)
    elif glyph in ("maximize", "split"):
        draw.rectangle([x1 + 4, y1 + 4, x2 - 4, y2 - 4], outline=color, width=2)
    elif glyph in ("play", "next"):
        draw.polygon([(x1 + 4, y1 + 3), (x2 - 3, cy), (x1 + 4, y2 - 3)], fill=color)
    elif glyph == "back":
        draw.polygon([(x2 - 4, y1 + 3), (x1 + 3, cy), (x2 - 4, y2 - 3)], fill=color)
    elif glyph in ("search", "refresh", "settings", "clock"):
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=2)
    else:
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], outline=color, width=1)
        draw.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=color)


def render_scene_to_image(scene: Mapping[str, Any]) -> Image.Image:
    """Render a PC UI layout dict to a crisp exact-coordinate RGB PIL.Image."""
    pal = THEMES[scene["theme"]]
    img = Image.new("RGB", (int(scene["width"]), int(scene["height"])), pal["desktop"])
    draw = ImageDraw.Draw(img)
    f_ui = _load_font(int(round(13 * float(scene["dpi_scale"]))), mono=False)
    f_mono = _load_font(int(round(13 * float(scene["dpi_scale"]))), mono=True)
    for z_lvl in (0, 1):
        for win in scene["windows"]:
            if int(win["z"]) != z_lvl:
                continue
            x1, y1, x2, y2 = (int(v) for v in win["bbox_px"])
            draw.rectangle([x1, y1, x2, y2], fill=pal[win["style"]], outline=pal["border"], width=2)
            th = int(win.get("title_h", 0))
            if th > 0:
                draw.rectangle([x1, y1, x2, y1 + th], fill=pal["panel"], outline=pal["border"], width=1)
                draw.text((x1 + 10, y1 + 6), str(win.get("title", ""))[:48], fill=pal["text"], font=f_ui)
        for wg in scene["widgets"]:
            if int(wg["z"]) != z_lvl:
                continue
            bx = wg["bbox_px"]
            draw.rectangle(bx, fill=pal.get(wg["style"], pal["surface_alt"]), outline=pal["border"], width=1)
            if wg["kind"] == "icon_16":
                fg = (255, 255, 255) if wg["style"] in ("accent", "danger", "ok", "warn") else pal["text"]
                _draw_icon_glyph(draw, bx, str(wg.get("glyph", "")), fg)
            else:
                fg = (255, 255, 255) if wg["style"] == "accent" else pal["text"]
                lbl = ("[x] " if wg["kind"] == "checkbox" else "") + str(wg["label"])
                draw.text((bx[0] + 6, bx[1] + 4), lbl[:54], fill=fg, font=f_mono if wg["kind"] == "text_line" else f_ui)
    return img


def render_scene_to_rgb_array(scene: Mapping[str, Any]) -> np.ndarray:
    """Render layout directly to contiguous uint8 RGB numpy array `[H, W, 3]`."""
    return np.asarray(render_scene_to_image(scene), dtype=np.uint8)
