"""Pure-functional scaffold and repository hygiene checks for DynaReason v2."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def iter_v2_python_files() -> tuple[Path, ...]:
    files: list[Path] = []
    for root in (REPO_ROOT / "src", REPO_ROOT / "tests"):
        if root.exists():
            files.extend(sorted(root.rglob("*.py")))
    return tuple(files)


def test_v2_contract_imports() -> None:
    pkg = importlib.import_module("dynareason_v2")
    meta = pkg.describe_v2_contract()
    assert meta["schema_version"] == "dynareason-v2"
    assert meta["dkw_magic"] == "DRDKW002"
    assert meta["dkwp_magic"] == "DRDKWP02"
    for name in meta["subpackages"]:
        sub = importlib.import_module(f"dynareason_v2.{name}")
        assert sub.MODULE_NAME == name


def test_pure_functional_and_line_budget() -> None:
    files = iter_v2_python_files()
    assert len(files) >= 9
    for path in files:
        text = path.read_text(encoding="utf-8")
        line_count = len(text.splitlines())
        assert line_count <= 400, f"{path} exceeds 400 lines ({line_count})"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class declarations in {path}: {classes}"


def test_legacy_v1_archive_present() -> None:
    legacy = REPO_ROOT / "legacy" / "v1"
    required = (
        legacy / "README.md",
        legacy / "dynareason" / "__init__.py",
        legacy / "ontology_memory_demo" / "M1_M2_REPORT.md",
        legacy / "docs" / "dynareason" / "ARCHITECTURE.md",
        legacy / "nano-vllm-rs" / "Cargo.toml",
        legacy / "nano-vllm-rs" / "crates" / "nvllm-dynareason" / "Cargo.toml",
        legacy / "scripts" / "reproduce_dynareason.sh",
        legacy / "scripts" / "preflight_new_model.py",
    )
    for item in required:
        assert item.is_file(), f"Missing archived v1 file: {item}"


def run_all_tests() -> None:
    test_v2_contract_imports()
    test_pure_functional_and_line_budget()
    test_legacy_v1_archive_present()
    print("OK: all 3 scaffold tests passed")


if __name__ == "__main__":
    run_all_tests()
