"""Pure-Functional TOML -> Dynamic-Weight Compiler for Dynamic-Rule Snake-Arena.

Zero classes; strictly <= 400 lines.
Demonstrates cross-domain zero-training transfer: compiles an entirely non-Xianmeng
TOML ruleset into universal Tier-1 dynamic weights and executes on the exact frozen
DynaReason-v2-MetaRL core (core_sha256 immutable, optimizer_steps == 0).
"""

import copy
import time
try:
    import tomllib
except ImportError:
    import tomli as tomllib

import numpy as np
import torch

from dynareason.core.hybrid_encoder import encode_skill_cards
from dynareason.meta_combat.combat_featurizer import (
    CARD_NUM_DIM, ENT_NUM_DIM, GLOBAL_NUM_DIM, KB_FACT_DIM, KB_PRED_TO_IDX, SYM_DIM,
)
from dynareason.meta_combat.combat_model import _compile_hyperlora, forward_combat_reasoner
from dynareason.xianmeng.kb_compiler import _sub, pool_np, sym_np


def load_snake_kb_toml(toml_path):
    """Load declarative Snake-Arena TOML into an immutable-style Python KB dict."""
    with open(toml_path, "rb") as f:
        raw = tomllib.load(f)
    return {
        "meta": dict(raw.get("meta", {})),
        "global_rules": dict(raw.get("global_rules", {})),
        "maneuver_cards": [dict(c) for c in raw.get("maneuver_cards", [])],
        "rule_edges": [dict(e) for e in raw.get("rule_edges", [])],
    }


def mutate_snake_kb(kb_doc, mutation):
    """Pure copy-on-write rule mutation returning a new KB dict without mutating input."""
    nxt = copy.deepcopy(kb_doc)
    kind = mutation["kind"]
    nxt["meta"]["kb_version"] = mutation.get("target_version", nxt["meta"].get("kb_version", "v1") + "+patch")
    if kind == "replace_edges":
        nxt["rule_edges"] = [dict(e) for e in mutation["edges"]]
    elif kind == "patch_cards":
        updates = mutation["updates"]
        for c in nxt["maneuver_cards"]:
            if c["id"] in updates:
                c.update(updates[c["id"]])
    elif kind == "append_card_and_edges":
        nxt["maneuver_cards"].append(dict(mutation["card"]))
        for e in mutation.get("edges", []):
            nxt["rule_edges"].append(dict(e))
    elif kind == "patch_disjoint":
        for c in nxt["maneuver_cards"]:
            if c["id"] == mutation["card_id"]:
                c.update(mutation["card_patch"])
        nxt["rule_edges"].append(dict(mutation["extra_edge"]))
    else:
        raise ValueError("Unsupported snake KB mutation kind: %s" % kind)
    return nxt


def _card_to_vector(card, sym_cache):
    cid = str(card["id"])
    arch = str(card.get("archetype", "single_strike"))
    num = np.array([
        float(card.get("power_pct", 0.0)),
        float(card.get("heal_pct", 0.0)),
        float(card.get("shield_pct", 0.0)),
        float(card.get("target_count", 1.0)),
        float(card.get("mp_cost", 20.0)),
        float(card.get("cooldown", 0.0)),
        float(card.get("def_ignore", 0.0)),
        float(card.get("shield_pierce", 0.0)),
        float(card.get("speed_mod", 0.0)),
        1.0 if card.get("is_med", False) else 0.0,
        1.0 if arch == "aoe_blast" else 0.0,
        1.0 if arch == "seal_control" else 0.0,
        1.0 if arch == "cleanse_unseal" else 0.0,
        1.0 if arch == "revive_ally" else 0.0,
        1.0 if arch == "rage_drain" else 0.0,
        1.0 if arch == "swap_stance" else 0.0,
        1.0 if arch == "self_burn_buff" else 0.0,
        1.0 if str(card.get("target_side", "enemy")) != "enemy" else 0.0,
        1.0 if card.get("ignores_med_decay", False) else 0.0,
    ], dtype=np.float32)
    return {
        "sym": sym_np("card", cid, sym_cache),
        "tag": sym_np("tag", str(card.get("tag", cid)), sym_cache),
        "num": num,
        "meta": dict(card),
    }


def compile_snake_kb(kb_doc, frozen_params, cfg, device="cuda:0"):
    """Compile Snake-Arena TOML dict into universal Tier-1 dynamic weights (`opt=0`)."""
    enc_p = _sub(frozen_params, "enc.")
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    sym_cache = {}
    gr = kb_doc["global_rules"]
    dec = list(gr.get("stamina_decay", [1.0, 1.0, 0.50, 0.25]))
    glob_base = np.array([
        float(gr.get("dmg_scale", 1.0)),
        float(gr.get("def_coeff", 0.45)),
        float(gr.get("crit_mult", 1.45)),
        float(gr.get("burn_bonus", 0.0)),
        float(gr.get("shield_cap_ratio", 0.80)),
        float(gr.get("anti_revive_penalty", 0.0)),
        float(gr.get("stamina_cap", 10.0)),
        float(dec[0]), float(dec[1]), float(dec[2]), float(dec[3]),
        1.0, 2.0, float(gr.get("stamina_cap", 10.0)),
    ], dtype=np.float32)

    cards = {str(c["id"]): _card_to_vector(c, sym_cache) for c in kb_doc["maneuver_cards"]}
    card_ids = sorted(cards.keys())
    card_id_to_idx = {cid: i for i, cid in enumerate(card_ids)}
    c_sym = np.stack([cards[c]["sym"] for c in card_ids], axis=0)
    c_tag = np.stack([cards[c]["tag"] for c in card_ids], axis=0)
    c_num = np.stack([cards[c]["num"] for c in card_ids], axis=0)

    edges = [
        (str(e["subject"]), str(e["predicate"]), str(e["object"]), float(e.get("amp", 1.0)))
        for e in kb_doc["rule_edges"]
    ]
    kb_facts = np.zeros((max(len(edges), 1), KB_FACT_DIM), dtype=np.float32)
    kb_mask = np.zeros((max(len(edges), 1),), dtype=np.bool_)
    rel_tags = set()
    for ri, (su, pr, ob, amp) in enumerate(edges):
        kb_facts[ri, :SYM_DIM] = sym_np("tag", su, sym_cache)
        kb_facts[ri, SYM_DIM:2 * SYM_DIM] = sym_np("tag", ob, sym_cache)
        kb_facts[ri, 2 * SYM_DIM + KB_PRED_TO_IDX.get(pr, 0)] = 1.0
        kb_facts[ri, 2 * SYM_DIM + 5] = amp
        kb_mask[ri] = True
        rel_tags.add(su)
        rel_tags.add(ob)

    with torch.no_grad():
        c_emb = encode_skill_cards(
            torch.from_numpy(c_sym).unsqueeze(0).to(device),
            torch.from_numpy(c_tag).unsqueeze(0).to(device),
            torch.from_numpy(c_num).unsqueeze(0).to(device),
            enc_p, cfg["enc"],
        )
        t1_lora = _compile_hyperlora(
            torch.from_numpy(glob_base).unsqueeze(0).to(device), frozen_params, cfg,
        )
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    weight_bytes = (
        c_emb.numel() * 4 + kb_facts.nbytes
        + t1_lora["gates"].numel() * 4 + glob_base.nbytes
    )
    return {
        "kb_version": str(kb_doc["meta"].get("kb_version", "snake-arena-v1.0")),
        "active_records": len(card_ids) + len(edges) + 1,
        "num_cards": len(card_ids),
        "num_edges": len(edges),
        "compile_ms": compile_ms,
        "compiled_weight_kb": round(weight_bytes / 1024.0, 2),
        "card_ids": card_ids,
        "card_id_to_idx": card_id_to_idx,
        "cards": cards,
        "c_sym": c_sym, "c_tag": c_tag, "c_num": c_num,
        "kb_facts": kb_facts, "kb_mask": kb_mask,
        "glob_base": glob_base,
        "scales": {"domain": "snake_arena"},
        "sym_cache": sym_cache,
        "edges_meta": [(su, pr, ob, round(amp, 3)) for su, pr, ob, amp in edges],
        "rel_tags": sorted(rel_tags),
        "pet_skill_tags": {},
    }


def build_snake_batch(scenario, compiled_kb, device="cuda:0"):
    """Build strictly observable universal batch from a Snake-Arena tactical snapshot."""
    sym_cache = compiled_kb["sym_cache"]
    ents = scenario["entities"]
    n_u = len(ents)
    ent_sym = np.zeros((n_u, SYM_DIM), dtype=np.float32)
    ent_tag = np.zeros((n_u, SYM_DIM), dtype=np.float32)
    ent_tags2 = np.zeros((n_u, 3, SYM_DIM), dtype=np.float32)
    ent_num = np.zeros((n_u, ENT_NUM_DIM), dtype=np.float32)

    id_to_idx = {}
    for i, u in enumerate(ents):
        id_to_idx[u["id"]] = i
        tags = list(u.get("tags", []))
        ent_sym[i] = sym_np("arch", u["archetype"], sym_cache)
        ent_tag[i] = pool_np("tag", tags, sym_cache)
        for ti, tg in enumerate(tags[:3]):
            ent_tags2[i, ti] = sym_np("tag", tg, sym_cache)
        mhp = max(float(u["max_hp"]), 1.0)
        ent_num[i] = (
            float(u["hp"]), mhp, float(u["hp"]) / mhp, float(u.get("mp", 120.0)),
            float(u["atk"]), float(u["def"]), float(u["spd"]), float(u.get("shield", 0.0)),
            float(u.get("rage", 20.0)), 1.0 if u.get("alive", True) else 0.0,
            float(u["side"]), 0.0, float(u.get("sealed", 0.0)),
            float(u.get("burn_turns", 0.0)), float(u.get("anti_revive", 0.0)),
            float(u.get("med_used", 0.0)),
        )

    glob_num = compiled_kb["glob_base"].copy()
    glob_num[11] = float(scenario.get("turn", 2))
    glob_num[12] = float(sum(1 for u in ents if u["side"] == 1 and u.get("alive", True)))
    glob_sym = sym_np("world", "snake_arena", sym_cache)

    cands = scenario["legal_candidates"]
    a_idx = np.array([id_to_idx[c["actor"]] for c in cands], dtype=np.int64)
    c_idx = np.array([compiled_kb["card_id_to_idx"][c["card"]] for c in cands], dtype=np.int64)
    t_idx = np.array([id_to_idx[c["target"]] for c in cands], dtype=np.int64)

    def _t(arr):
        return torch.from_numpy(arr).unsqueeze(0).to(device)

    return {
        "ent_sym": _t(ent_sym), "ent_tag": _t(ent_tag), "ent_tags2": _t(ent_tags2),
        "ent_num": _t(ent_num), "ent_mask": torch.ones((1, n_u), dtype=torch.bool, device=device),
        "card_sym": _t(compiled_kb["c_sym"]), "card_tag": _t(compiled_kb["c_tag"]),
        "card_num": _t(compiled_kb["c_num"]),
        "card_mask": torch.ones((1, compiled_kb["num_cards"]), dtype=torch.bool, device=device),
        "kb_facts": _t(compiled_kb["kb_facts"]), "kb_mask": _t(compiled_kb["kb_mask"]),
        "glob_sym": _t(glob_sym), "glob_num": _t(glob_num),
        "a_idx": _t(a_idx), "c_idx": _t(c_idx), "t_idx": _t(t_idx),
        "cand_mask": torch.ones((1, len(cands)), dtype=torch.bool, device=device),
    }


def infer_snake_action(scenario, compiled_kb, frozen_params, cfg, device="cuda:0", num_steps=8):
    """Run zero-gradient forward pass on frozen DynaReason core for a Snake-Arena state."""
    batch = build_snake_batch(scenario, compiled_kb, device=device)
    with torch.no_grad():
        out = forward_combat_reasoner(batch, frozen_params, cfg, num_steps=num_steps)
    logits = out["logits"][0].detach().cpu().numpy()
    pick = int(np.argmax(logits))
    chosen = scenario["legal_candidates"][pick]
    return {
        "pick_idx": pick,
        "card": chosen["card"],
        "target": chosen["target"],
        "logits": logits,
        "value": float(out["value"][0].item()),
    }
