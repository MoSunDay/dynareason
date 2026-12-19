"""Offline benchmark suite builder, loader, and SHA-256 manifest verifier (pure functional, 0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from dynareason_v2.eval.gen_bilingual_terminal import (
    build_bilingual_logic_items,
    build_terminal_agentic_items,
)
from dynareason_v2.eval.gen_vision_ontology import (
    build_multimodal_vision_items,
    build_ontology_cf_items,
)

SUITE_FILENAMES: Mapping[str, str] = {
    "bilingual_logic_v1": "bilingual_logic_v1.jsonl",
    "terminal_agentic_v1": "terminal_agentic_v1.jsonl",
    "multimodal_vision_v1": "multimodal_vision_v1.jsonl",
    "ontology_cf_v1": "ontology_cf_v1.jsonl",
}

FORBIDDEN_LEAK_TERMS: tuple[str, ...] = (
    "xianmeng",
    "xianpet",
    "xianforge",
    "xianguide",
    "xiansect",
    "xianling",
    "tianjing",
    "仙盟",
    "天京",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_jsonl_bytes(items: Sequence[Mapping[str, Any]]) -> bytes:
    lines = [json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for item in items]
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_jsonl(path: Path, items: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_jsonl_bytes(items)
    path.write_bytes(raw)
    return sha256_bytes(raw)


def load_eval_suite(eval_dir: Path, suite_name: str) -> tuple[dict[str, Any], ...]:
    if suite_name not in SUITE_FILENAMES:
        raise KeyError(f"Unknown eval suite: {suite_name}")
    path = eval_dir / SUITE_FILENAMES[suite_name]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return tuple(rows)


def check_zero_leakage(items: Sequence[Mapping[str, Any]]) -> list[str]:
    hits: list[str] = []
    for item in items:
        blob = json.dumps(item, ensure_ascii=False).lower()
        for term in FORBIDDEN_LEAK_TERMS:
            if term in blob:
                hits.append(f"{item.get('id', '?')}:{term}")
    return hits


def build_all_eval_datasets(eval_dir: Path) -> dict[str, Any]:
    eval_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = eval_dir / "vision_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    suites_data: dict[str, tuple[dict[str, Any], ...]] = {
        "bilingual_logic_v1": build_bilingual_logic_items(),
        "terminal_agentic_v1": build_terminal_agentic_items(),
        "multimodal_vision_v1": build_multimodal_vision_items(assets_dir),
        "ontology_cf_v1": build_ontology_cf_items(),
    }

    suite_entries: dict[str, dict[str, Any]] = {}
    total_samples = 0
    for name, items in suites_data.items():
        leaks = check_zero_leakage(items)
        if leaks:
            raise ValueError(f"Leakage detected in {name}: {leaks[:5]}")
        rel_file = SUITE_FILENAMES[name]
        digest = write_jsonl(eval_dir / rel_file, items)
        lang_counts = {
            "zh": sum(1 for x in items if x.get("lang") == "zh"),
            "en": sum(1 for x in items if x.get("lang") == "en"),
        }
        suite_entries[name] = {
            "file": rel_file,
            "count": len(items),
            "lang_counts": lang_counts,
            "sha256": digest,
        }
        total_samples += len(items)

    asset_hashes: dict[str, str] = {}
    for png_path in sorted(assets_dir.glob("*.png")):
        rel = f"vision_assets/{png_path.name}"
        asset_hashes[rel] = sha256_file(png_path)

    manifest: dict[str, Any] = {
        "manifest_version": "dynareason-eval-v1",
        "total_samples": total_samples,
        "suites": suite_entries,
        "vision_assets_count": len(asset_hashes),
        "vision_assets_sha256": asset_hashes,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (eval_dir / "manifest.json").write_bytes(manifest_bytes)
    return manifest


def verify_eval_manifest(eval_dir: Path) -> dict[str, Any]:
    manifest_path = eval_dir / "manifest.json"
    if not manifest_path.is_file():
        return {"ok": False, "errors": ["manifest.json missing"]}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    counted = 0

    for suite_name, meta in manifest.get("suites", {}).items():
        path = eval_dir / meta["file"]
        if not path.is_file():
            errors.append(f"missing suite file: {meta['file']}")
            continue
        actual_sha = sha256_file(path)
        if actual_sha != meta["sha256"]:
            errors.append(f"sha256 mismatch for {suite_name}: {actual_sha} != {meta['sha256']}")
        items = load_eval_suite(eval_dir, suite_name)
        if len(items) != meta["count"]:
            errors.append(f"count mismatch for {suite_name}: {len(items)} != {meta['count']}")
        leaks = check_zero_leakage(items)
        if leaks:
            errors.append(f"leakage in {suite_name}: {leaks[:3]}")
        counted += len(items)

    for rel_png, expected_sha in manifest.get("vision_assets_sha256", {}).items():
        png_path = eval_dir / rel_png
        if not png_path.is_file():
            errors.append(f"missing vision asset: {rel_png}")
            continue
        actual_png_sha = sha256_file(png_path)
        if actual_png_sha != expected_sha:
            errors.append(f"vision asset sha256 mismatch: {rel_png}")

    if counted != manifest.get("total_samples"):
        errors.append(f"total_samples mismatch: {counted} != {manifest.get('total_samples')}")

    return {
        "ok": len(errors) == 0,
        "total_samples": counted,
        "vision_assets": len(manifest.get("vision_assets_sha256", {})),
        "errors": errors,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or verify DynaReason v2 offline eval datasets")
    parser.add_argument("--eval-dir", default="eval_data", help="Directory for eval datasets")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", action="store_true")
    group.add_argument("--verify", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    eval_dir = Path(args.eval_dir)
    if args.build:
        manifest = build_all_eval_datasets(eval_dir)
        print(json.dumps({"ok": True, "total_samples": manifest["total_samples"], "vision_assets": manifest["vision_assets_count"]}, ensure_ascii=False))
        return 0
    report = verify_eval_manifest(eval_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
