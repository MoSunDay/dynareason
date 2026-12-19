"""Pure-Functional Path-A Zero-Training `.dkw` Domain Scaffold Generator.

Zero classes; strictly <= 400 lines.
"""

import json
import pathlib
import re

_VALID_SLUG = re.compile(r"^[a-z][a-z0-9_]{1,40}$")


def validate_slug(name):
    """Validate domain/family slug for deterministic file and symbol names."""
    slug = str(name).strip().lower()
    if not _VALID_SLUG.match(slug):
        raise ValueError("Domain/family slug must match ^[a-z][a-z0-9_]{1,40}$: %r" % name)
    return slug


def _render_path_a_toml(domain):
    return (
        "# Auto-scaffolded DynaReason Path-A Declarative KB (%(d)s)\n"
        "[meta]\n"
        'domain = "%(d)s"\n'
        'kb_version = "%(d)s-v1.0"\n'
        "\n"
        "[global_rules]\n"
        "dmg_scale = 1.0\n"
        "def_coeff = 0.45\n"
        "crit_mult = 1.45\n"
        "burn_bonus = 0.0\n"
        "shield_cap_ratio = 0.80\n"
        "anti_revive_penalty = 0.0\n"
        "stamina_cap = 10.0\n"
        "stamina_decay = [1.0, 1.0, 0.50, 0.25]\n"
        'anti_revive_tag = "%(d)s_seal_revive"\n'
        'thorns_tag = "%(d)s_reflect"\n'
        "\n"
        "[[maneuver_cards]]\n"
        'id = "%(d)s_alpha_strike"\n'
        'archetype = "single_strike"\n'
        'tag = "%(d)s_alpha_tag"\n'
        "power_pct = 1.65\n"
        "heal_pct = 0.0\n"
        "shield_pct = 0.0\n"
        "target_count = 1\n"
        "mp_cost = 25.0\n"
        "cooldown = 0\n"
        "def_ignore = 0.15\n"
        "shield_pierce = 0.0\n"
        "speed_mod = 0.0\n"
        'target_side = "enemy"\n'
        "\n"
        "[[maneuver_cards]]\n"
        'id = "%(d)s_beta_strike"\n'
        'archetype = "single_strike"\n'
        'tag = "%(d)s_beta_tag"\n'
        "power_pct = 0.85\n"
        "heal_pct = 0.0\n"
        "shield_pct = 0.0\n"
        "target_count = 1\n"
        "mp_cost = 40.0\n"
        "cooldown = 0\n"
        "def_ignore = 0.05\n"
        "shield_pierce = 0.0\n"
        "speed_mod = 0.0\n"
        'target_side = "enemy"\n'
        "\n"
        "[[maneuver_cards]]\n"
        'id = "%(d)s_pulse_a"\n'
        'archetype = "single_strike"\n'
        'tag = "%(d)s_pulse_a_tag"\n'
        "power_pct = 1.15\n"
        "heal_pct = 0.0\n"
        "shield_pct = 0.0\n"
        "target_count = 1\n"
        "mp_cost = 30.0\n"
        "cooldown = 0\n"
        "def_ignore = 0.10\n"
        "shield_pierce = 0.0\n"
        "speed_mod = 0.15\n"
        'target_side = "enemy"\n'
        "\n"
        "[[maneuver_cards]]\n"
        'id = "%(d)s_pulse_b"\n'
        'archetype = "single_strike"\n'
        'tag = "%(d)s_pulse_b_tag"\n'
        "power_pct = 1.15\n"
        "heal_pct = 0.0\n"
        "shield_pct = 0.0\n"
        "target_count = 1\n"
        "mp_cost = 30.0\n"
        "cooldown = 0\n"
        "def_ignore = 0.10\n"
        "shield_pierce = 0.0\n"
        "speed_mod = 0.15\n"
        'target_side = "enemy"\n'
        "\n"
        "[[maneuver_cards]]\n"
        'id = "%(d)s_guard_util"\n'
        'archetype = "shield_ally"\n'
        'tag = "%(d)s_guard_tag"\n'
        "power_pct = 0.0\n"
        "heal_pct = 0.0\n"
        "shield_pct = 0.35\n"
        "target_count = 1\n"
        "mp_cost = 25.0\n"
        "cooldown = 1\n"
        "def_ignore = 0.0\n"
        "shield_pierce = 0.0\n"
        "speed_mod = 0.0\n"
        'target_side = "ally"\n'
        "\n"
        "[[rule_edges]]\n"
        'subject = "%(d)s_pulse_a_tag"\n'
        'predicate = "counters"\n'
        'object = "%(d)s_cloaked_target"\n'
        "amp = 1.0\n"
        "\n"
        "[[rule_edges]]\n"
        'subject = "%(d)s_armored_shell"\n'
        'predicate = "immune_to"\n'
        'object = "%(d)s_alpha_tag"\n'
        "amp = 1.0\n"
    ) % {"d": domain}


def _render_path_a_compiler(domain):
    return r'''"""Pure-Functional Path-A KB Compiler & Inference Bridge for %(domain)s.

Zero classes; strictly <= 400 lines. Reuses universal Tier-1 compiler primitives.
"""

from dynareason.cross_domain.snake_kb_compiler import (
    compile_snake_kb,
    infer_snake_action,
    load_snake_kb_toml,
    mutate_snake_kb,
)
from dynareason.templates.label_collision import (
    audit_symbol_cosine_collisions,
    extract_kb_symbols,
    resolve_symbol_collisions_deterministic,
)


def load_domain_kb(toml_path):
    """Load %(domain)s declarative TOML into an immutable-style dict."""
    return load_snake_kb_toml(toml_path)


def audit_domain_labels(kb_doc, max_cos_threshold=0.75, auto_salt=False):
    """Run FM-1 spherical label cosine collision audit prior to .dkw compilation."""
    syms = extract_kb_symbols(kb_doc)
    if auto_salt:
        return resolve_symbol_collisions_deterministic(syms, max_cos_threshold=max_cos_threshold)
    return audit_symbol_cosine_collisions(syms, max_cos_threshold=max_cos_threshold)


def compile_domain_kb(kb_doc, frozen_params, cfg, device="cpu"):
    """Compile %(domain)s KB into universal Tier-1 dynamic weights (optimizer_steps=0)."""
    return compile_snake_kb(kb_doc, frozen_params, cfg, device=device)


def infer_domain_action(scenario, compiled_kb, frozen_params, cfg, device="cpu", num_steps=8):
    """Execute zero-gradient forward inference on the frozen DynaReason core."""
    return infer_snake_action(
        scenario, compiled_kb, frozen_params, cfg, device=device, num_steps=num_steps
    )


def mutate_domain_kb(kb_doc, mutation):
    """Pure copy-on-write rule mutation returning a new KB dict."""
    return mutate_snake_kb(kb_doc, mutation)
''' % {"domain": domain}


def _render_path_a_eval(domain):
    return r'''"""Pure-Functional 4-Category CF Flip + Disjoint Zero-Drift Evaluator for %(domain)s.

Zero classes; strictly <= 400 lines. Outputs preflight-compatible JSON report.
"""

import json
import pathlib
import tempfile
import numpy as np
import torch

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.export.dkw_format import export_dkw, load_and_verify_dkw
from %(domain)s_compiler import (
    audit_domain_labels,
    compile_domain_kb,
    infer_domain_action,
    load_domain_kb,
    mutate_domain_kb,
)

DEFAULT_CKPT = pathlib.Path("dynareason/meta_combat/dynareason_v2_metarl.pt")


def _mk_unit(uid, side, hp, max_hp, atk, dfn, spd, tags, shield=0.0):
    return {
        "id": uid, "archetype": "%(domain)s_unit", "side": side,
        "hp": float(hp), "max_hp": float(max_hp), "mp": 140.0,
        "atk": float(atk), "def": float(dfn), "spd": float(spd),
        "shield": float(shield), "rage": 30.0, "alive": True,
        "tags": list(tags),
    }


def _mk_scenario(ally_tags, enemy_tags, cards, enemy_shield=0.0, hp=600.0):
    ents = [
        _mk_unit("u_ally", 0, 900.0, 900.0, 260.0, 110.0, 150.0, ally_tags),
        _mk_unit("u_enemy", 1, hp, 900.0, 220.0, 120.0, 130.0, enemy_tags, shield=enemy_shield),
    ]
    cands = [{"actor": "u_ally", "card": c, "target": "u_enemy"} for c in cards]
    return {"turn": 2, "entities": ents, "legal_candidates": cands}


def run_domain_eval(toml_path, ckpt_path=DEFAULT_CKPT, device="cpu", num_steps=8, out_path=None):
    """Run all 4 counterfactual suites, disjoint zero-drift, FM-1 audit, and .dkw check."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    frozen = {k: v.to(device).detach() for k, v in ckpt["params"].items()}
    cfg = ckpt["cfg"]
    sha_before = core_parameter_sha256(frozen)

    base_doc = load_domain_kb(toml_path)
    fm1 = audit_domain_labels(base_doc, max_cos_threshold=0.75)
    kb_base = compile_domain_kb(base_doc, frozen, cfg, device=device)

    d = "%(domain)s"
    ctr_scen = _mk_scenario([], [d + "_cloaked_target"], [d + "_pulse_a", d + "_pulse_b"])
    r_ctr0 = infer_domain_action(ctr_scen, kb_base, frozen, cfg, device=device, num_steps=num_steps)
    doc_ctr = mutate_domain_kb(base_doc, {
        "kind": "replace_edges",
        "edges": [
            {"subject": d + "_pulse_b_tag", "predicate": "counters", "object": d + "_cloaked_target", "amp": 1.0},
            {"subject": d + "_armored_shell", "predicate": "immune_to", "object": d + "_alpha_tag", "amp": 1.0},
        ],
    })
    kb_ctr = compile_domain_kb(doc_ctr, frozen, cfg, device=device)
    r_ctr1 = infer_domain_action(ctr_scen, kb_ctr, frozen, cfg, device=device, num_steps=num_steps)
    ctr_ok = int(r_ctr0["card"] == d + "_pulse_a" and r_ctr1["card"] == d + "_pulse_b")

    num_scen = _mk_scenario([], [], [d + "_alpha_strike", d + "_beta_strike"])
    r_num0 = infer_domain_action(num_scen, kb_base, frozen, cfg, device=device, num_steps=num_steps)
    doc_num = mutate_domain_kb(base_doc, {
        "kind": "patch_cards",
        "updates": {
            d + "_alpha_strike": {"power_pct": 0.65, "mp_cost": 45.0, "def_ignore": 0.0},
            d + "_beta_strike": {"power_pct": 1.90, "mp_cost": 20.0, "def_ignore": 0.25},
        },
    })
    kb_num = compile_domain_kb(doc_num, frozen, cfg, device=device)
    r_num1 = infer_domain_action(num_scen, kb_num, frozen, cfg, device=device, num_steps=num_steps)
    num_ok = int(r_num0["card"] == d + "_alpha_strike" and r_num1["card"] == d + "_beta_strike")

    doc_add = mutate_domain_kb(base_doc, {
        "kind": "append_card_and_edges",
        "card": {
            "id": d + "_breaker_lance", "archetype": "single_strike", "tag": d + "_breaker_tag",
            "power_pct": 1.45, "heal_pct": 0.0, "shield_pct": 0.0, "target_count": 1,
            "mp_cost": 22.0, "cooldown": 0, "def_ignore": 0.30, "shield_pierce": 0.90,
            "speed_mod": 0.10, "target_side": "enemy",
        },
        "edges": [{"subject": d + "_breaker_tag", "predicate": "pierces", "object": d + "_barrier_wall", "amp": 1.0}],
    })
    kb_add = compile_domain_kb(doc_add, frozen, cfg, device=device)
    add_scen = _mk_scenario([], [d + "_barrier_wall"], [d + "_beta_strike", d + "_breaker_lance"], enemy_shield=450.0)
    r_add = infer_domain_action(add_scen, kb_add, frozen, cfg, device=device, num_steps=num_steps)
    add_ok = int(r_add["card"] == d + "_breaker_lance")

    imm_scen = _mk_scenario([], [d + "_armored_shell"], [d + "_alpha_strike", d + "_beta_strike"])
    r_imm0 = infer_domain_action(imm_scen, kb_base, frozen, cfg, device=device, num_steps=num_steps)
    doc_imm = mutate_domain_kb(base_doc, {
        "kind": "replace_edges",
        "edges": [
            {"subject": d + "_pulse_a_tag", "predicate": "counters", "object": d + "_cloaked_target", "amp": 1.0},
            {"subject": d + "_armored_shell", "predicate": "immune_to", "object": d + "_beta_tag", "amp": 1.0},
        ],
    })
    kb_imm = compile_domain_kb(doc_imm, frozen, cfg, device=device)
    r_imm1 = infer_domain_action(imm_scen, kb_imm, frozen, cfg, device=device, num_steps=num_steps)
    imm_ok = int(r_imm0["card"] == d + "_beta_strike" and r_imm1["card"] == d + "_alpha_strike")

    doc_disj = mutate_domain_kb(base_doc, {
        "kind": "patch_disjoint",
        "card_id": d + "_guard_util",
        "card_patch": {"shield_pct": 0.95, "mp_cost": 5.0},
        "extra_edge": {"subject": d + "_unused_s", "predicate": "counters", "object": d + "_unused_o", "amp": 1.0},
    })
    kb_disj = compile_domain_kb(doc_disj, frozen, cfg, device=device)
    r_disj = infer_domain_action(ctr_scen, kb_disj, frozen, cfg, device=device, num_steps=num_steps)
    disj_flip = int(r_disj["card"] != r_ctr0["card"])
    disj_diff = float(np.max(np.abs(r_disj["logits"] - r_ctr0["logits"])))

    with tempfile.TemporaryDirectory() as td:
        p1 = pathlib.Path(td) / (d + "_v1.dkw")
        p2 = pathlib.Path(td) / (d + "_v1_cf.dkw")
        export_dkw(kb_base, frozen, cfg, out_path=p1, kb_version=d + "-v1.0", core_sha256=sha_before)
        export_dkw(kb_ctr, frozen, cfg, out_path=p2, kb_version=d + "-v1.0+cf", core_sha256=sha_before)
        v1 = load_and_verify_dkw(p1, expected_core_sha256=sha_before)
        v2 = load_and_verify_dkw(p2, expected_core_sha256=sha_before)
        dkw_ok = v1["header"]["kb_sha256"] != v2["header"]["kb_sha256"]

    sha_after = core_parameter_sha256(frozen)
    hits = ctr_ok + num_ok + add_ok + imm_ok
    report = {
        "domain": d,
        "optimizer_steps": 0,
        "core_sha256_before": sha_before,
        "core_sha256_after": sha_after,
        "frozen_sha_unchanged": sha_before == sha_after,
        "fm1_label_audit": fm1,
        "suites": {
            "counter_inversion": {"flip_ok": ctr_ok, "total": 1, "acc_pct": 100.0 * ctr_ok},
            "numeric_balance_patch": {"flip_ok": num_ok, "total": 1, "acc_pct": 100.0 * num_ok},
            "unseen_card_hot_add": {"hit_ok": add_ok, "total": 1, "acc_pct": 100.0 * add_ok},
            "immunity_flip": {"flip_ok": imm_ok, "total": 1, "acc_pct": 100.0 * imm_ok},
            "disjoint_zero_drift": {"flips": disj_flip, "total": 1, "drift_pct": 100.0 * disj_flip, "max_abs_logit_diff": round(disj_diff, 8)},
        },
        "overall": {
            "decisive_hits": hits,
            "decisive_total": 4,
            "decisive_acc_pct": round(100.0 * hits / 4.0, 2),
            "disjoint_drift_pct": round(100.0 * disj_flip, 4),
            "disjoint_max_logit_diff": round(disj_diff, 8),
        },
        "dkw_roundtrip_pass": bool(dkw_ok),
    }
    if out_path is not None:
        pathlib.Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
''' % {"domain": domain}


def scaffold_path_a_domain(target_dir, domain_name):
    """Generate a complete Path-A zero-training `.dkw` starter directory."""
    domain = validate_slug(domain_name)
    root = pathlib.Path(target_dir)
    root.mkdir(parents=True, exist_ok=True)

    toml_file = root / ("%s_kb.toml" % domain)
    comp_file = root / ("%s_compiler.py" % domain)
    eval_file = root / ("eval_%s.py" % domain)
    manifest_file = root / "preflight_manifest.json"

    toml_file.write_text(_render_path_a_toml(domain), encoding="utf-8")
    comp_file.write_text(_render_path_a_compiler(domain), encoding="utf-8")
    eval_file.write_text(_render_path_a_eval(domain), encoding="utf-8")

    manifest = {
        "path_kind": "path_a_dkw",
        "domain": domain,
        "kb_path": str(toml_file),
        "python_files": [str(comp_file), str(eval_file)],
        "max_new_file_lines": 400,
        "max_label_cosine": 0.75,
        "min_cf_flip_rate": 0.92,
        "min_worst_category_rate": 0.80,
        "max_disjoint_drift_rate": 0.005,
        "max_disjoint_logit_diff": 1e-4,
    }
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "path_kind": "path_a_dkw",
        "domain": domain,
        "root": str(root),
        "files": [str(toml_file), str(comp_file), str(eval_file), str(manifest_file)],
        "manifest_path": str(manifest_file),
    }
