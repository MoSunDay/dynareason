"""Pure-functional 32 distinct recognizable 16x16 PC desktop vector icon glyphs (0 class)."""

from __future__ import annotations

from typing import Sequence

from PIL import ImageDraw

ALL_UNIVERSAL_PC_ICONS: tuple[str, ...] = (
    # Train 16 standard desktop icons
    "search", "settings", "refresh", "close", "add", "pin", "bell", "folder",
    "terminal", "git", "play", "pause", "lock", "home", "back", "next",
    # Eval 16 standard desktop icons
    "filter", "bookmark", "trash", "upload", "download", "zoom_in", "zoom_out", "split",
    "maximize", "minimize", "wifi", "volume", "battery", "clock", "edit", "copy",
)


def _pt(x1: int, y1: int, w: int, h: int, fx: float, fy: float) -> tuple[int, int]:
    return (int(round(x1 + fx * (w - 1))), int(round(y1 + fy * (h - 1))))


def draw_pc_icon_glyph(
    draw: ImageDraw.ImageDraw,
    box: Sequence[int],
    glyph: str,
    color: tuple[int, int, int],
) -> None:
    """Render 32 visually distinct standard 16x16..24x24 PC desktop vector icons."""
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = max(8, x2 - x1), max(8, y2 - y1)
    p = lambda fx, fy: _pt(x1, y1, w, h, fx, fy)
    lw = max(2, w // 8)
    g = str(glyph)

    if g == "close":
        draw.line([p(0.18, 0.18), p(0.82, 0.82)], fill=color, width=lw)
        draw.line([p(0.18, 0.82), p(0.82, 0.18)], fill=color, width=lw)
    elif g == "add":
        draw.line([p(0.50, 0.14), p(0.50, 0.86)], fill=color, width=lw)
        draw.line([p(0.14, 0.50), p(0.86, 0.50)], fill=color, width=lw)
    elif g == "minimize":
        draw.rectangle([p(0.14, 0.68), p(0.86, 0.86)], fill=color)
    elif g == "maximize":
        draw.rectangle([p(0.14, 0.14), p(0.86, 0.86)], outline=color, width=lw)
        draw.rectangle([p(0.14, 0.14), p(0.86, 0.36)], fill=color)
    elif g == "split":
        draw.rectangle([p(0.12, 0.16), p(0.88, 0.84)], outline=color, width=1)
        draw.rectangle([p(0.45, 0.16), p(0.55, 0.84)], fill=color)
        draw.rectangle([p(0.16, 0.24), p(0.38, 0.76)], fill=color)
    elif g == "play":
        draw.polygon([p(0.22, 0.14), p(0.86, 0.50), p(0.22, 0.86)], fill=color)
    elif g == "pause":
        draw.rectangle([p(0.18, 0.16), p(0.42, 0.84)], fill=color)
        draw.rectangle([p(0.58, 0.16), p(0.82, 0.84)], fill=color)
    elif g == "back":
        draw.polygon([p(0.14, 0.50), p(0.52, 0.16), p(0.52, 0.84)], fill=color)
        draw.rectangle([p(0.50, 0.38), p(0.86, 0.62)], fill=color)
    elif g == "next":
        draw.polygon([p(0.86, 0.50), p(0.48, 0.16), p(0.48, 0.84)], fill=color)
        draw.rectangle([p(0.14, 0.38), p(0.50, 0.62)], fill=color)
    elif g == "search":
        draw.ellipse([p(0.12, 0.12), p(0.66, 0.66)], outline=color, width=lw)
        draw.line([p(0.58, 0.58), p(0.88, 0.88)], fill=color, width=lw + 1)
    elif g == "settings":
        draw.ellipse([p(0.24, 0.24), p(0.76, 0.76)], outline=color, width=lw)
        for fx, fy in ((0.5, 0.08), (0.5, 0.92), (0.08, 0.5), (0.92, 0.5), (0.18, 0.18), (0.82, 0.82), (0.82, 0.18), (0.18, 0.82)):
            c = p(fx, fy)
            draw.rectangle([c[0] - 1, c[1] - 1, c[0] + 1, c[1] + 1], fill=color)
    elif g == "refresh":
        draw.arc([p(0.14, 0.14), p(0.86, 0.86)], start=40, end=330, fill=color, width=lw)
        draw.polygon([p(0.86, 0.14), p(0.86, 0.44), p(0.56, 0.34)], fill=color)
    elif g == "pin":
        draw.rectangle([p(0.22, 0.14), p(0.78, 0.32)], fill=color)
        draw.rectangle([p(0.32, 0.32), p(0.68, 0.56)], fill=color)
        draw.line([p(0.50, 0.56), p(0.50, 0.90)], fill=color, width=lw)
    elif g == "bell":
        draw.pieslice([p(0.20, 0.14), p(0.80, 0.72)], start=180, end=360, fill=color)
        draw.rectangle([p(0.14, 0.62), p(0.86, 0.74)], fill=color)
        draw.ellipse([p(0.40, 0.76), p(0.60, 0.92)], fill=color)
    elif g == "folder":
        draw.rectangle([p(0.12, 0.18), p(0.48, 0.34)], fill=color)
        draw.rectangle([p(0.12, 0.32), p(0.88, 0.84)], fill=color)
    elif g == "terminal":
        draw.line([p(0.14, 0.22), p(0.44, 0.50), p(0.14, 0.78)], fill=color, width=lw)
        draw.rectangle([p(0.48, 0.68), p(0.88, 0.84)], fill=color)
    elif g == "git":
        draw.line([p(0.28, 0.22), p(0.28, 0.78)], fill=color, width=lw)
        draw.line([p(0.28, 0.54), p(0.72, 0.28)], fill=color, width=lw)
        for fx, fy in ((0.28, 0.20), (0.28, 0.80), (0.72, 0.26)):
            c = p(fx, fy)
            draw.ellipse([c[0] - 2, c[1] - 2, c[0] + 2, c[1] + 2], fill=color)
    elif g == "lock":
        draw.arc([p(0.26, 0.10), p(0.74, 0.56)], start=180, end=360, fill=color, width=lw)
        draw.rectangle([p(0.18, 0.44), p(0.82, 0.88)], fill=color)
    elif g == "home":
        draw.polygon([p(0.50, 0.10), p(0.10, 0.48), p(0.90, 0.48)], fill=color)
        draw.rectangle([p(0.22, 0.48), p(0.78, 0.88)], fill=color)
    elif g == "filter":
        draw.polygon([p(0.10, 0.14), p(0.90, 0.14), p(0.58, 0.54), p(0.42, 0.54)], fill=color)
        draw.rectangle([p(0.42, 0.52), p(0.58, 0.88)], fill=color)
    elif g == "bookmark":
        draw.polygon([p(0.22, 0.12), p(0.78, 0.12), p(0.78, 0.88), p(0.50, 0.64), p(0.22, 0.88)], fill=color)
    elif g == "trash":
        draw.rectangle([p(0.14, 0.16), p(0.86, 0.28)], fill=color)
        draw.rectangle([p(0.36, 0.08), p(0.64, 0.16)], fill=color)
        draw.rectangle([p(0.22, 0.34), p(0.78, 0.88)], outline=color, width=lw)
        draw.line([p(0.42, 0.40), p(0.42, 0.80)], fill=color, width=1)
        draw.line([p(0.58, 0.40), p(0.58, 0.80)], fill=color, width=1)
    elif g == "upload":
        draw.polygon([p(0.50, 0.10), p(0.16, 0.48), p(0.84, 0.48)], fill=color)
        draw.rectangle([p(0.38, 0.46), p(0.62, 0.72)], fill=color)
        draw.rectangle([p(0.14, 0.78), p(0.86, 0.90)], fill=color)
    elif g == "download":
        draw.rectangle([p(0.38, 0.10), p(0.62, 0.42)], fill=color)
        draw.polygon([p(0.50, 0.76), p(0.16, 0.38), p(0.84, 0.38)], fill=color)
        draw.rectangle([p(0.14, 0.78), p(0.86, 0.90)], fill=color)
    elif g == "zoom_in":
        draw.ellipse([p(0.10, 0.10), p(0.74, 0.74)], outline=color, width=1)
        draw.line([p(0.42, 0.22), p(0.42, 0.62)], fill=color, width=lw)
        draw.line([p(0.22, 0.42), p(0.62, 0.42)], fill=color, width=lw)
        draw.line([p(0.66, 0.66), p(0.90, 0.90)], fill=color, width=lw)
    elif g == "zoom_out":
        draw.ellipse([p(0.10, 0.10), p(0.74, 0.74)], outline=color, width=1)
        draw.line([p(0.22, 0.42), p(0.62, 0.42)], fill=color, width=lw)
        draw.line([p(0.66, 0.66), p(0.90, 0.90)], fill=color, width=lw)
    elif g == "wifi":
        draw.arc([p(0.06, 0.14), p(0.94, 0.98)], start=215, end=325, fill=color, width=lw)
        draw.arc([p(0.24, 0.38), p(0.76, 0.92)], start=215, end=325, fill=color, width=lw)
        draw.ellipse([p(0.42, 0.72), p(0.58, 0.88)], fill=color)
    elif g == "volume":
        draw.polygon([p(0.10, 0.36), p(0.32, 0.36), p(0.54, 0.16), p(0.54, 0.84), p(0.32, 0.64), p(0.10, 0.64)], fill=color)
        draw.arc([p(0.46, 0.22), p(0.90, 0.78)], start=300, end=60, fill=color, width=lw)
    elif g == "battery":
        draw.rectangle([p(0.08, 0.24), p(0.80, 0.76)], outline=color, width=lw)
        draw.rectangle([p(0.80, 0.38), p(0.94, 0.62)], fill=color)
        draw.rectangle([p(0.18, 0.36), p(0.58, 0.64)], fill=color)
    elif g == "clock":
        draw.ellipse([p(0.10, 0.10), p(0.90, 0.90)], outline=color, width=lw)
        draw.line([p(0.50, 0.22), p(0.50, 0.52), p(0.76, 0.52)], fill=color, width=lw)
    elif g == "edit":
        draw.line([p(0.18, 0.82), p(0.78, 0.22)], fill=color, width=lw + 2)
        draw.polygon([p(0.10, 0.90), p(0.16, 0.68), p(0.32, 0.84)], fill=color)
        draw.line([p(0.14, 0.90), p(0.88, 0.90)], fill=color, width=1)
    elif g == "copy":
        draw.rectangle([p(0.12, 0.12), p(0.62, 0.62)], outline=color, width=lw)
        draw.rectangle([p(0.38, 0.38), p(0.88, 0.88)], fill=color)
    else:
        draw.rectangle([p(0.20, 0.20), p(0.80, 0.80)], outline=color, width=1)
        draw.ellipse([p(0.40, 0.40), p(0.60, 0.60)], fill=color)
