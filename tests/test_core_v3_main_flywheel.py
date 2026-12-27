"""Unit & contract tests for 13-1 hardcase flywheel, configs/core_v3_main_450m.json, and data manifest (0 class)."""

from __future__ import annotations

import json
from pathlib import Path

from dynareason_v2.backbone.core_v3_config import count_core_v3_params, validate_core_v3_config
from dynareason_v2.data_pipeline.hardcase_flywheel import (
    build_and_reverify_bash_hardcases,
    build_and_reverify_ontology_compound_hardcases,
    build_and_reverify_pc_ui_hardcases,
    run_hardcase_flywheel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_hardcase_flywheel_pure_functional_line_budget_and_reverify(tmp_path: Path) -> None:
    mod_path = REPO_ROOT / "src" / "dynareason_v2" / "data_pipeline" / "hardcase_flywheel.py"
    src = mod_path.read_text(encoding="utf-8")
    assert len(src.splitlines()) <= 360
    assert "\nclass " not in src and not src.startswith("class ")

    b_rows, b_st = build_and_reverify_bash_hardcases(4, seed=9101)
    assert b_st["verified"] == 4 and all(r["turns"] >= 10 for r in b_rows)

    o_rows, o_st = build_and_reverify_ontology_compound_hardcases(4, seed=9102)
    assert o_st["verified"] == 4 and any(r["tombstone"] for r in o_rows)

    u_rows, u_st = build_and_reverify_pc_ui_hardcases(4, seed=9103)
    assert u_st["verified"] == 4 and u_st["eval_hash_collisions"] == 0 and len(u_rows) == 4

    audit = run_hardcase_flywheel(
        out_dir=tmp_path / "flywheel", eval_dir=REPO_ROOT / "eval_data",
        opencoder_server="http://127.0.0.1:1", n_bash=3, n_onto=3, n_ui=3, seed=9201,
    )
    assert audit["all_gates_passed"] is True
    assert audit["reverification"]["reverify_pass_rate"] == 1.0
    assert audit["decontamination"]["residual_eval_leakage_rate"] == 0.0
    assert audit["decontamination"]["eval_image_scene_hash_collisions"] == 0


def test_core_v3_main_450m_config_and_manifest_gates() -> None:
    cfg_path = REPO_ROOT / "configs" / "core_v3_main_450m.json"
    rep_path = REPO_ROOT / "reports" / "core_v3_main_data_manifest.json"
    assert cfg_path.exists() and rep_path.exists()

    doc = json.loads(cfg_path.read_text(encoding="utf-8"))
    mc = dict(doc["model_config"])
    mc["layer_types"] = tuple(mc["layer_types"])
    mc["hook_layers"] = tuple(mc["hook_layers"])
    validate_core_v3_config(mc)
    p = count_core_v3_params(mc)
    assert 435_000_000 <= p["active_total_params"] <= 465_000_000
    assert mc["num_hidden_layers"] == 24 and mc["loop_start"] == 8 and mc["loop_end"] == 16
    assert mc["default_loop_steps"] == 2 and mc["max_loop_steps"] == 3
    assert tuple(mc["hook_layers"]) == (20, 21, 22, 23)
    assert 20.0 <= float(doc["corpus_schedule"]["target_total_tokens_b"]) <= 25.0

    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["all_gates_passed"] is True
    assert rep["hardcase_flywheel"]["reverification"]["reverify_pass_rate"] == 1.0
    assert rep["hardcase_flywheel"]["decontamination"]["residual_eval_leakage_rate"] == 0.0
    assert rep["main_three_shard_corpus"]["streaming_shards"]["decontamination"]["overlap_13gram_rate"] == 0.0
    parity = rep["core_v3_main_450m_verification"]["orlm_dump_hidden_parity"]
    assert parity["ok"] is True and parity["min_layer_cos"] > 0.9999 and parity["final_logits_cos"] > 0.9999
