"""Pure-functional unit tests for 12-3 Core-v3-Fast-MM final benchmark helpers & line/class budgets (0 class)."""

from __future__ import annotations

import ast
import base64
from pathlib import Path

import numpy as np

from dynareason_v2.eval.core_v3_mm_final_bench import make_base64_png_data_uri

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_12_3_final_bench_pure_functional_and_line_budgets() -> None:
    targets = (
        ("src/dynareason_v2/eval/core_v3_mm_final_bench.py", 380),
        ("scripts/bench_core_v3_multimodal_final.py", 280),
        ("tests/test_core_v3_mm_final.py", 120),
    )
    for rel, max_lines in targets:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert len(txt.splitlines()) <= max_lines, f"{rel} has {len(txt.splitlines())}L > {max_lines}"
        classes = [n.name for n in ast.walk(ast.parse(txt, filename=rel)) if isinstance(n, ast.ClassDef)]
        assert classes == [], f"{rel} has classes {classes}"


def test_make_base64_png_data_uri_roundtrip() -> None:
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img[100:200, 300:500] = (56, 132, 244)
    uri = make_base64_png_data_uri(img, max_side=320)
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
