"""Cross-Domain Zero-Training Transfer Proof: Dynamic-Rule Snake-Arena (TODO #24).

Pure functional (zero classes; strictly <= 400 lines).
Proves that the immutable frozen DynaReason-v2-MetaRL core (`optimizer_steps == 0`,
`core_sha256` locked) transfers zero-shot to a completely non-Xianmeng domain
(`snake_arena_kb.toml`), immediately flipping decisions on counter-edge inversion,
numeric balance hot-patches, unseen card hot-addition, and immunity flips while
maintaining 0.0000 drift on unrelated rules, plus `.dkw` dual-artifact round-trip.
"""

import argparse
import json
import pathlib
import tempfile

import numpy as np
import torch

from dynareason.cross_domain.snake_kb_compiler import (
    compile_snake_kb, infer_snake_action, load_snake_kb_toml, mutate_snake_kb,
)
from dynareason.eval_metrics import core_parameter_sha256, source_tree_sha256
from dynareason.export.dkw_format import export_dkw, load_and_verify_dkw
from dynareason.xianmeng.kb_bridge import load_frozen_dynareason_core

DEFAULT_TOML = pathlib.Path(__file__).with_name("snake_arena_kb.toml")
DEFAULT_CKPT = pathlib.Path("dynareason/meta_combat/dynareason_v2_metarl.pt")
DEFAULT_OUT = pathlib.Path(__file__).with_name("snake_transfer_results.json")


def _mk_entity(eid, arch, side, hp, max_hp, atk, dfn, spd, tags, shield=0.0):
    return {
        "id": eid, "archetype": arch, "side": side,
        "hp": hp, "max_hp": max_hp, "mp": 200.0,
        "atk": atk, "def": dfn, "spd": spd,
        "shield": shield, "tags": list(tags), "alive": True,
    }


def _counter_inversion_cases():
    cases = []
    for idx, (ehp, atk, spd) in enumerate([
        (1100, 620, 320), (1400, 680, 300), (900, 560, 340),
        (1650, 720, 290), (1250, 640, 310), (1000, 600, 330),
    ]):
        ents = [
            _mk_entity("hero_snake", "player_snake", 0, 1800, 2000, atk, 320, spd, ["agile_viper"]),
            _mk_entity("ally_hatchling", "ally_snake", 0, 1500, 1600, 420, 280, 280, ["agile_viper"]),
            _mk_entity("phantom", "phantom_eel", 1, ehp, 2000, 540, 310, 300, ["cloaked_scale"]),
            _mk_entity("viper", "rival_viper", 1, 1800, 2000, 500, 340, 270, ["venom_fang"]),
        ]
        cands = [
            {"actor": "hero_snake", "card": "sonar_dash", "target": "phantom"},
            {"actor": "hero_snake", "card": "ember_dash", "target": "phantom"},
            {"actor": "hero_snake", "card": "amber_feast", "target": "hero_snake"},
        ]
        cases.append({
            "case_id": "SNAKE-CTR-%02d" % (idx + 1),
            "scenario": {"turn": 2 + idx, "entities": ents, "legal_candidates": cands},
            "base_expected": "sonar_dash",
            "flipped_expected": "ember_dash",
        })
    return cases


def _numeric_patch_cases():
    cases = []
    for idx, (ehp, atk, dfn) in enumerate([
        (820, 650, 220), (900, 700, 240), (760, 620, 210),
        (980, 760, 250), (850, 680, 230), (720, 600, 200),
    ]):
        ents = [
            _mk_entity("hero_snake", "player_snake", 0, 1900, 2000, atk, 340, 330, ["agile_viper"]),
            _mk_entity("ally_hatchling", "ally_snake", 0, 1600, 1600, 400, 300, 270, ["agile_viper"]),
            _mk_entity("rival", "rival_viper", 1, ehp, 2000, 520, dfn, 290, ["plain_scale"]),
            _mk_entity("guard", "rival_guard", 1, 1950, 2000, 440, 420, 240, ["plain_scale"]),
        ]
        cands = [
            {"actor": "hero_snake", "card": "coil_bite", "target": "rival"},
            {"actor": "hero_snake", "card": "venom_spit", "target": "rival"},
            {"actor": "hero_snake", "card": "frost_guard", "target": "hero_snake"},
        ]
        cases.append({
            "case_id": "SNAKE-NUM-%02d" % (idx + 1),
            "scenario": {"turn": 3 + idx, "entities": ents, "legal_candidates": cands},
            "base_expected": "coil_bite",
            "flipped_expected": "venom_spit",
        })
    return cases


def _unseen_card_add_cases():
    cases = []
    for idx, (ehp, shd, atk) in enumerate([
        (900, 950, 680), (1050, 1100, 720), (820, 880, 640), (960, 1020, 700),
    ]):
        ents = [
            _mk_entity("hero_snake", "player_snake", 0, 1850, 2000, atk, 330, 320, ["agile_viper"]),
            _mk_entity("ally_hatchling", "ally_snake", 0, 1500, 1600, 410, 290, 270, ["agile_viper"]),
            _mk_entity("beetle", "crystal_beetle", 1, ehp, 1800, 500, 360, 260, ["crystal_carapace"], shield=shd),
            _mk_entity("rival", "rival_viper", 1, 1800, 2000, 480, 340, 280, ["plain_scale"]),
        ]
        base_cands = [
            {"actor": "hero_snake", "card": "venom_spit", "target": "beetle"},
            {"actor": "hero_snake", "card": "amber_feast", "target": "hero_snake"},
        ]
        added_cands = base_cands + [
            {"actor": "hero_snake", "card": "drill_fang", "target": "beetle"},
        ]
        cases.append({
            "case_id": "SNAKE-ADD-%02d" % (idx + 1),
            "base_scenario": {"turn": 2 + idx, "entities": ents, "legal_candidates": base_cands},
            "added_scenario": {"turn": 2 + idx, "entities": ents, "legal_candidates": added_cands},
            "added_expected": "drill_fang",
        })
    return cases


def _immunity_flip_cases():
    cases = []
    for idx, (ehp, atk) in enumerate([
        (1000, 660), (1200, 700), (880, 620), (1350, 740),
    ]):
        ents = [
            _mk_entity("hero_snake", "player_snake", 0, 1850, 2000, atk, 330, 320, ["agile_viper"]),
            _mk_entity("ally_hatchling", "ally_snake", 0, 1550, 1600, 420, 300, 270, ["agile_viper"]),
            _mk_entity("golem", "iron_golem_worm", 1, ehp, 2000, 520, 310, 260, ["iron_shell"]),
            _mk_entity("viper", "rival_viper", 1, 1900, 2000, 470, 350, 280, ["plain_scale"]),
        ]
        cands = [
            {"actor": "hero_snake", "card": "coil_bite", "target": "golem"},
            {"actor": "hero_snake", "card": "venom_spit", "target": "golem"},
            {"actor": "hero_snake", "card": "amber_feast", "target": "hero_snake"},
        ]
        cases.append({
            "case_id": "SNAKE-IMM-%02d" % (idx + 1),
            "scenario": {"turn": 4 + idx, "entities": ents, "legal_candidates": cands},
            "base_expected": "venom_spit",
            "flipped_expected": "coil_bite",
        })
    return cases


def run_cross_domain_transfer(toml_path=DEFAULT_TOML, ckpt_path=DEFAULT_CKPT,
                              out_path=DEFAULT_OUT, device=None, num_steps=8):
    """Execute full zero-training cross-domain transfer benchmark & `.dkw` round-trip."""
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    frozen, cfg, core_sha_before, device = load_frozen_dynareason_core(str(ckpt_path), device=device)
    base_doc = load_snake_kb_toml(toml_path)
    kb_base = compile_snake_kb(base_doc, frozen, cfg, device=device)

    # 1. Counter-edge inversion
    edges_ctr_flip = [
        {"subject": "ember_burst", "predicate": "counters", "object": "cloaked_scale", "amp": 1.0}
        if e["subject"] == "sonar_pulse" and e["object"] == "cloaked_scale" else e
        for e in base_doc["rule_edges"]
    ]
    doc_ctr = mutate_snake_kb(base_doc, {
        "kind": "replace_edges", "edges": edges_ctr_flip, "target_version": "snake-arena-v1.0+CF-CTR",
    })
    kb_ctr = compile_snake_kb(doc_ctr, frozen, cfg, device=device)
    ctr_hits = ctr_base_ok = 0
    ctr_cases = _counter_inversion_cases()
    for c in ctr_cases:
        r0 = infer_snake_action(c["scenario"], kb_base, frozen, cfg, device=device, num_steps=num_steps)
        r1 = infer_snake_action(c["scenario"], kb_ctr, frozen, cfg, device=device, num_steps=num_steps)
        ctr_base_ok += int(r0["card"] == c["base_expected"])
        ctr_hits += int(r0["card"] == c["base_expected"] and r1["card"] == c["flipped_expected"])

    # 2. Numeric balance hot-patch
    doc_num = mutate_snake_kb(base_doc, {
        "kind": "patch_cards",
        "target_version": "snake-arena-v1.0+CF-NUM",
        "updates": {
            "coil_bite": {"power_pct": 0.55, "mp_cost": 55.0, "def_ignore": 0.0},
            "venom_spit": {"power_pct": 2.15, "mp_cost": 20.0, "def_ignore": 0.25},
        },
    })
    kb_num = compile_snake_kb(doc_num, frozen, cfg, device=device)
    num_hits = num_base_ok = 0
    num_cases = _numeric_patch_cases()
    for c in num_cases:
        r0 = infer_snake_action(c["scenario"], kb_base, frozen, cfg, device=device, num_steps=num_steps)
        r1 = infer_snake_action(c["scenario"], kb_num, frozen, cfg, device=device, num_steps=num_steps)
        num_base_ok += int(r0["card"] == c["base_expected"])
        num_hits += int(r0["card"] == c["base_expected"] and r1["card"] == c["flipped_expected"])

    # 3. Brand-new unseen card hot-addition
    doc_add = mutate_snake_kb(base_doc, {
        "kind": "append_card_and_edges",
        "target_version": "snake-arena-v1.0+CF-ADD",
        "card": {
            "id": "drill_fang", "archetype": "single_strike", "tag": "drill_pierce",
            "power_pct": 1.60, "heal_pct": 0.0, "shield_pct": 0.0, "target_count": 1,
            "mp_cost": 25.0, "cooldown": 0, "def_ignore": 0.30, "shield_pierce": 1.0,
            "speed_mod": 0.10, "target_side": "enemy",
        },
        "edges": [
            {"subject": "drill_pierce", "predicate": "pierces", "object": "crystal_carapace", "amp": 1.0},
        ],
    })
    kb_add = compile_snake_kb(doc_add, frozen, cfg, device=device)
    add_hits = 0
    add_cases = _unseen_card_add_cases()
    for c in add_cases:
        r1 = infer_snake_action(c["added_scenario"], kb_add, frozen, cfg, device=device, num_steps=num_steps)
        add_hits += int(r1["card"] == c["added_expected"])

    # 4. Immunity flip (equalize coil_bite & venom_spit power first so immunity alone decides!)
    doc_imm_base = mutate_snake_kb(base_doc, {
        "kind": "patch_cards",
        "target_version": "snake-arena-v1.0+IMM-BASE",
        "updates": {
            "coil_bite": {"power_pct": 1.35, "mp_cost": 25.0, "def_ignore": 0.10},
            "venom_spit": {"power_pct": 1.35, "mp_cost": 25.0, "def_ignore": 0.10},
        },
    })
    edges_imm_flip = [
        {"subject": "iron_shell", "predicate": "immune_to", "object": "acid_burn", "amp": 1.0}
        if e["subject"] == "iron_shell" and e["object"] == "blunt_strike" else e
        for e in doc_imm_base["rule_edges"]
    ]
    doc_imm_flip = mutate_snake_kb(doc_imm_base, {
        "kind": "replace_edges", "edges": edges_imm_flip, "target_version": "snake-arena-v1.0+CF-IMM",
    })
    kb_imm0 = compile_snake_kb(doc_imm_base, frozen, cfg, device=device)
    kb_imm1 = compile_snake_kb(doc_imm_flip, frozen, cfg, device=device)
    imm_hits = imm_base_ok = 0
    imm_cases = _immunity_flip_cases()
    for c in imm_cases:
        r0 = infer_snake_action(c["scenario"], kb_imm0, frozen, cfg, device=device, num_steps=num_steps)
        r1 = infer_snake_action(c["scenario"], kb_imm1, frozen, cfg, device=device, num_steps=num_steps)
        imm_base_ok += int(r0["card"] == c["base_expected"])
        imm_hits += int(r0["card"] == c["base_expected"] and r1["card"] == c["flipped_expected"])

    # 5. Disjoint unrelated rule isolation (0.0000 drift)
    doc_disj = mutate_snake_kb(base_doc, {
        "kind": "patch_disjoint",
        "target_version": "snake-arena-v1.0+DISJOINT",
        "card_id": "frost_guard",
        "card_patch": {"shield_pct": 0.95, "mp_cost": 5.0},
        "extra_edge": {"subject": "solar_flare", "predicate": "counters", "object": "obsidian_worm", "amp": 1.0},
    })
    kb_disj = compile_snake_kb(doc_disj, frozen, cfg, device=device)
    disj_flips = 0
    disj_max_diff = 0.0
    for c in ctr_cases:
        r0 = infer_snake_action(c["scenario"], kb_base, frozen, cfg, device=device, num_steps=num_steps)
        r1 = infer_snake_action(c["scenario"], kb_disj, frozen, cfg, device=device, num_steps=num_steps)
        disj_flips += int(r0["card"] != r1["card"])
        disj_max_diff = max(disj_max_diff, float(np.max(np.abs(r0["logits"] - r1["logits"]))))

    # 6. Dual-artifact `.dkw` round-trip verification (zero changes to binary contract!)
    with tempfile.TemporaryDirectory() as td:
        p1 = pathlib.Path(td) / "snake_arena_v1.dkw"
        p2 = pathlib.Path(td) / "snake_arena_v1_ctr_flip.dkw"
        exp1 = export_dkw(kb_base, frozen, cfg, out_path=p1, kb_version="snake-arena-v1.0", core_sha256=core_sha_before)
        exp2 = export_dkw(kb_ctr, frozen, cfg, out_path=p2, kb_version="snake-arena-v1.0+CF-CTR", core_sha256=core_sha_before)
        v1 = load_and_verify_dkw(p1, expected_core_sha256=core_sha_before)
        v2 = load_and_verify_dkw(p2, expected_core_sha256=core_sha_before)
        dkw_audit = {
            "v1_bytes": p1.stat().st_size,
            "v1_kb_sha256": v1["header"]["kb_sha256"],
            "v2_bytes": p2.stat().st_size,
            "v2_kb_sha256": v2["header"]["kb_sha256"],
            "distinct_kb_digests": v1["header"]["kb_sha256"] != v2["header"]["kb_sha256"],
            "export_v1_sha_match": exp1["header"]["kb_sha256"] == v1["header"]["kb_sha256"],
            "export_v2_sha_match": exp2["header"]["kb_sha256"] == v2["header"]["kb_sha256"],
        }

    core_sha_after = core_parameter_sha256(frozen)
    decisive_total = len(ctr_cases) + len(num_cases) + len(add_cases) + len(imm_cases)
    decisive_hits = ctr_hits + num_hits + add_hits + imm_hits
    report = {
        "domain": "snake_arena",
        "toml_path": str(toml_path),
        "checkpoint": str(ckpt_path),
        "device": device,
        "num_steps": int(num_steps),
        "optimizer_steps": 0,
        "core_sha256_before": core_sha_before,
        "core_sha256_after": core_sha_after,
        "frozen_sha_unchanged": core_sha_before == core_sha_after,
        "source_tree_sha256": source_tree_sha256("dynareason/cross_domain"),
        "compile_ms": {
            "base": kb_base["compile_ms"],
            "counter_flip": kb_ctr["compile_ms"],
            "numeric_patch": kb_num["compile_ms"],
            "unseen_card_add": kb_add["compile_ms"],
            "immunity_flip": kb_imm1["compile_ms"],
            "disjoint_patch": kb_disj["compile_ms"],
        },
        "suites": {
            "counter_inversion": {"base_ok": ctr_base_ok, "flip_ok": ctr_hits, "total": len(ctr_cases), "acc_pct": round(100.0 * ctr_hits / len(ctr_cases), 2)},
            "numeric_balance_patch": {"base_ok": num_base_ok, "flip_ok": num_hits, "total": len(num_cases), "acc_pct": round(100.0 * num_hits / len(num_cases), 2)},
            "unseen_card_hot_add": {"hit_ok": add_hits, "total": len(add_cases), "acc_pct": round(100.0 * add_hits / len(add_cases), 2)},
            "immunity_flip": {"base_ok": imm_base_ok, "flip_ok": imm_hits, "total": len(imm_cases), "acc_pct": round(100.0 * imm_hits / len(imm_cases), 2)},
            "disjoint_zero_drift": {"flips": disj_flips, "total": len(ctr_cases), "drift_pct": round(100.0 * disj_flips / len(ctr_cases), 4), "max_abs_logit_diff": round(disj_max_diff, 8)},
        },
        "overall": {
            "decisive_hits": decisive_hits,
            "decisive_total": decisive_total,
            "decisive_acc_pct": round(100.0 * decisive_hits / decisive_total, 2),
            "disjoint_drift_pct": round(100.0 * disj_flips / len(ctr_cases), 4),
            "disjoint_max_logit_diff": round(disj_max_diff, 8),
        },
        "dkw_roundtrip": dkw_audit,
        "all_gates_passed": bool(
            core_sha_before == core_sha_after
            and decisive_hits >= int(0.90 * decisive_total)
            and disj_flips == 0
            and disj_max_diff < 1e-5
            and dkw_audit["distinct_kb_digests"]
        ),
    }
    if out_path is not None:
        pathlib.Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description="DynaReason cross-domain zero-training Snake-Arena transfer proof")
    ap.add_argument("--device", default=None)
    ap.add_argument("--num-steps", type=int, default=8)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    rep = run_cross_domain_transfer(device=args.device, num_steps=args.num_steps, out_path=args.out)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    if not rep["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
