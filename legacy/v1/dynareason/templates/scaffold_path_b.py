"""Pure-Functional Path-B New-Family Frozen Core Scaffold Generator.

Zero classes; strictly <= 400 lines.
"""

import json
import pathlib

from dynareason.templates.scaffold_path_a import validate_slug


def scaffold_path_b_base(target_dir, family_name):
    """Generate a Path-B new-family frozen core starter directory (zero classes)."""
    family = validate_slug(family_name)
    root = pathlib.Path(target_dir)
    root.mkdir(parents=True, exist_ok=True)

    schema_file = root / ("%s_schema.py" % family)
    m3_file = root / ("%s_m3_template.py" % family)
    cfg_file = root / "train_config.json"
    manifest_file = root / "preflight_manifest.json"

    schema_src = r'''"""Typed Rule-KB v2 Schema Starter for Path-B Family: %(family)s (zero classes)."""

from dynareason.kb_schema import (
    make_effect_card,
    make_entity_attr,
    make_global_rule,
    make_relation_edge,
    validate_record,
)


def build_minimal_kb_records():
    """Return a validated starter list of Typed Rule-KB v2 records."""
    recs = [
        make_entity_attr("rec.%(family)s.u0.hp", "%(family)s.u0", "hp", 1000.0, value_type="float", unit="hp"),
        make_relation_edge("rec.%(family)s.e0", "%(family)s.t_a", "counters", "%(family)s.t_b", weight=1.0),
        make_effect_card(
            "rec.%(family)s.c0",
            "%(family)s.card_0",
            "%(family)s.u0",
            category="skill",
            primary_multiplier=1.5,
            effects=({"kind": "damage", "multiplier": 1.5},),
            tags=("%(family)s.t_a",),
        ),
        make_global_rule("rec.%(family)s.g0", "%(family)s.global.dmg", "scalar", "combat", 1.0),
    ]
    for r in recs:
        validate_record(r)
    return recs
''' % {"family": family}

    m3_src = r'''"""M3 Synthetic Primitive & Paired-CF Starter for Path-B Family: %(family)s."""


def describe_m3_primitives():
    """Return the 4 mandatory M3 primitives plus paired CF/disjoint requirement."""
    return {
        "family": "%(family)s",
        "primitives": [
            "multihop_counter",
            "numeric_lethal",
            "conditional_resource",
            "composite_multihop",
        ],
        "require_paired_cf_flip": True,
        "require_disjoint_zero_drift": True,
        "monotonic_test_time_steps": [2, 4, 8],
    }
''' % {"family": family}

    train_cfg = {
        "family": family,
        "backbone_preset": "small",
        "compiler_variant": "V3-Hybrid",
        "working_memory_slots": 12,
        "use_min_and_dynffn": True,
        "losses": {
            "distill_policy_value": True,
            "paired_cf_policy_flip": True,
            "disjoint_zero_drift": True,
            "mechanics_dynamics_aux": True,
            "relation_isotropy_ways": 64,
        },
        "meta_rl_dual_gate": {
            "min_h2h_winrate": 0.58,
            "min_cf_delta": -0.01,
            "max_disjoint_drift": 0.01,
        },
    }

    schema_file.write_text(schema_src, encoding="utf-8")
    m3_file.write_text(m3_src, encoding="utf-8")
    cfg_file.write_text(json.dumps(train_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "path_kind": "path_b_frozen_core",
        "family": family,
        "python_files": [str(schema_file), str(m3_file)],
        "train_config_path": str(cfg_file),
        "max_new_file_lines": 400,
    }
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "path_kind": "path_b_frozen_core",
        "family": family,
        "root": str(root),
        "files": [str(schema_file), str(m3_file), str(cfg_file), str(manifest_file)],
        "manifest_path": str(manifest_file),
    }
