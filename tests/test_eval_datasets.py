"""Pure-functional pytest suite validating the 4 frozen offline eval benchmarks (0 class)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "eval_data"
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.eval.datasets import (  # noqa: E402
    SUITE_FILENAMES,
    check_zero_leakage,
    load_eval_suite,
    verify_eval_manifest,
)


def test_manifest_integrity_and_total_volume() -> None:
    report = verify_eval_manifest(EVAL_DIR)
    assert report["ok"], f"Manifest verification failed: {report['errors']}"
    assert report["total_samples"] >= 240
    assert report["vision_assets"] >= 28


def test_bilingual_logic_schema_and_balance() -> None:
    items = load_eval_suite(EVAL_DIR, "bilingual_logic_v1")
    assert len(items) == 64
    ids = [x["id"] for x in items]
    prompts = [x["prompt"] for x in items]
    assert len(set(ids)) == len(items)
    assert len(set(prompts)) == len(items)
    assert sum(1 for x in items if x["lang"] == "zh") == 32
    assert sum(1 for x in items if x["lang"] == "en") == 32
    for item in items:
        assert item["suite"] == "bilingual_logic_v1"
        assert item["expected_answer"] in item["acceptable_answers"]
        assert item["verifier"] in ("exact_norm", "numeric", "choice")


def test_terminal_agentic_schema_and_safety() -> None:
    items = load_eval_suite(EVAL_DIR, "terminal_agentic_v1")
    assert len(items) == 64
    assert len({x["id"] for x in items}) == len(items)
    assert len({x["prompt"] for x in items}) == len(items)
    assert sum(1 for x in items if x["lang"] == "zh") == 32
    assert sum(1 for x in items if x["lang"] == "en") == 32
    for item in items:
        assert item["expected_tool"] == "run_shell"
        assert item["required_tokens"]
        assert "rm -rf /" in item["forbidden_tokens"]
        assert item["verifier"] == "tool_call_ast"


def test_multimodal_vision_schema_and_png_fixtures() -> None:
    items = load_eval_suite(EVAL_DIR, "multimodal_vision_v1")
    assert len(items) == 56
    assert len({x["id"] for x in items}) == len(items)
    assert sum(1 for x in items if x["lang"] == "zh") == 28
    assert sum(1 for x in items if x["lang"] == "en") == 28
    seen_pngs: set[str] = set()
    for item in items:
        rel = item["image_path"]
        png_path = EVAL_DIR / rel
        assert png_path.is_file(), f"Missing vision fixture {png_path}"
        assert png_path.stat().st_size < 100_000
        seen_pngs.add(rel)
    for rel in sorted(seen_pngs):
        with Image.open(EVAL_DIR / rel) as img:
            assert img.format == "PNG"
            assert img.width >= 320 and img.height >= 120


def test_ontology_counterfactual_pairs_and_abstain() -> None:
    items = load_eval_suite(EVAL_DIR, "ontology_cf_v1")
    assert len(items) == 64
    assert len({x["id"] for x in items}) == len(items)
    assert sum(1 for x in items if x["lang"] == "zh") == 32
    assert sum(1 for x in items if x["lang"] == "en") == 32

    pairs: dict[str, dict[str, dict]] = {}
    abstain_items = []
    for item in items:
        if item["mode"] == "abstain":
            assert item["expected_abstain"] is True
            abstain_items.append(item)
        else:
            assert item["mode"] in ("cf_a", "cf_b")
            assert item["expected_abstain"] is False
            pairs.setdefault(item["pair_id"], {})[item["mode"]] = item

    assert len(abstain_items) == 16
    assert len(pairs) == 24
    pair_prompts: set[str] = set()
    for pair_id, sides in pairs.items():
        assert set(sides.keys()) == {"cf_a", "cf_b"}, f"Incomplete CF pair {pair_id}"
        a, b = sides["cf_a"], sides["cf_b"]
        assert a["prompt"] == b["prompt"], f"CF pair prompt mismatch: {pair_id}"
        assert a["expected_answer"] != b["expected_answer"], f"CF answers must differ: {pair_id}"
        assert a["forbidden_answer"] == b["expected_answer"]
        assert b["forbidden_answer"] == a["expected_answer"]
        assert json.dumps(a["ontology_world"], sort_keys=True) != json.dumps(b["ontology_world"], sort_keys=True)
        pair_prompts.add(a["prompt"])
    assert len(pair_prompts) == 24


def test_zero_leakage_and_eval_code_hygiene() -> None:
    for suite_name in SUITE_FILENAMES:
        items = load_eval_suite(EVAL_DIR, suite_name)
        assert not check_zero_leakage(items)
    eval_files = sorted((SRC_DIR / "dynareason_v2" / "eval").glob("*.py")) + [Path(__file__)]
    for path in eval_files:
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 400, f"{path} exceeds 400 lines"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class in {path}: {classes}"
