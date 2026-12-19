"""Zero-leakage procedural counterfactual Ontology world generator (bilingual + CLI + vision, 0 class)."""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Mapping, Sequence

from dynareason_v2.ontology.apply_delta import cascade_entity_tombstones
from dynareason_v2.ontology.schema import (
    make_entity,
    make_entity_type,
    make_relation,
    make_relation_type,
    make_rule_clause,
    make_snapshot,
)
from dynareason_v2.ontology.sharder import shard_ontology_snapshot

CF_CATEGORIES = (
    "attr_numeric_flip",
    "multihop_relation_flip",
    "rule_prohibition_flip",
    "soft_delete_tombstone",
    "abstain_general",
)


def _rand_token(rng: random.Random, prefix: str) -> str:
    raw = f"{prefix}:{rng.getrandbits(64):016x}".encode("utf-8")
    return f"{prefix}_{hashlib.blake2b(raw, digest_size=4).hexdigest()}"


def _base_types() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ets = [
        make_entity_type(id="syn_et_node", type_key="syn_node", name="Synthetic Node"),
        make_entity_type(id="syn_et_policy", type_key="syn_policy", name="Synthetic Policy"),
        make_entity_type(id="syn_et_sink", type_key="syn_sink", name="Synthetic Sink"),
    ]
    rts = [
        make_relation_type(id="syn_rt_link", type_key="syn_links_to", name="Links To"),
        make_relation_type(id="syn_rt_emit", type_key="syn_emits_to", name="Emits To"),
        make_relation_type(id="syn_rt_gov", type_key="syn_governs", name="Governs"),
    ]
    return ets, rts


def _make_distractors(rng: random.Random, count: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ents = [
        make_entity(
            id=_rand_token(rng, "syn_ent"),
            entity_type_id="syn_et_node",
            name=_rand_token(rng, "Node"),
            attributes={"val": {"kind": "number", "value": rng.randint(10, 999), "revision": 1, "is_deleted": False}},
        )
        for _ in range(count)
    ]
    rels = [
        make_relation(
            id=_rand_token(rng, "syn_rel"),
            relationship_type_id="syn_rt_link",
            source_entity_id=ents[i]["id"],
            target_entity_id=ents[(i + 1) % count]["id"],
        )
        for i in range(max(0, count - 1))
    ]
    return ents, rels


def _build_attr_flip(rng: random.Random, lang: str, episode_id: str) -> dict[str, Any]:
    ets, rts = _base_types()
    dist_e, dist_r = _make_distractors(rng, 4)
    eid = _rand_token(rng, "syn_ent")
    val_a = rng.randint(1100, 4900)
    val_b = val_a + rng.randint(500, 2000)
    e_a = make_entity(id=eid, entity_type_id="syn_et_node", name=eid, attributes={"quota": {"kind": "number", "value": val_a, "revision": 1, "is_deleted": False}})
    e_b = make_entity(id=eid, entity_type_id="syn_et_node", name=eid, attributes={"quota": {"kind": "number", "value": val_b, "revision": 2, "is_deleted": False}})
    snap_a = make_snapshot(env_key=episode_id, source="cf_gen", entity_types=ets, relation_types=rts, entities=dist_e + [e_a], relations=dist_r)
    snap_b = make_snapshot(env_key=episode_id, source="cf_gen", entity_types=ets, relation_types=rts, entities=dist_e + [e_b], relations=dist_r)
    prompt = (
        f"根据当前 Ontology，节点 {eid} 的 quota 数值是多少？只答整数。"
        if lang == "zh"
        else f"According to the active Ontology, what is the quota value of {eid}? Reply with an integer."
    )
    return {
        "episode_id": episode_id, "category": "attr_numeric_flip", "lang": lang, "modality": "text",
        "prompt": prompt, "snap_a": snap_a, "snap_b": snap_b,
        "ans_a": str(val_a), "ans_b": str(val_b), "class_a": 0, "class_b": 1,
        "target_entity_id": eid, "expected_abstain": False,
    }


def _build_multihop_flip(rng: random.Random, lang: str, episode_id: str) -> dict[str, Any]:
    ets, rts = _base_types()
    dist_e, dist_r = _make_distractors(rng, 3)
    hops = rng.randint(2, 4)
    chain_ids = [_rand_token(rng, "syn_ent") for _ in range(hops)]
    sink_a = _rand_token(rng, "syn_sink")
    sink_b = _rand_token(rng, "syn_sink")
    chain_ents = [make_entity(id=cid, entity_type_id="syn_et_node", name=cid) for cid in chain_ids]
    sinks = [
        make_entity(id=sink_a, entity_type_id="syn_et_sink", name=sink_a),
        make_entity(id=sink_b, entity_type_id="syn_et_sink", name=sink_b),
    ]
    shared_rels = [
        make_relation(id=_rand_token(rng, "syn_rel"), relationship_type_id="syn_rt_link", source_entity_id=chain_ids[i], target_entity_id=chain_ids[i + 1])
        for i in range(hops - 1)
    ]
    rel_a = make_relation(id="syn_rel_final", relationship_type_id="syn_rt_emit", source_entity_id=chain_ids[-1], target_entity_id=sink_a, revision=1)
    rel_b = make_relation(id="syn_rel_final", relationship_type_id="syn_rt_emit", source_entity_id=chain_ids[-1], target_entity_id=sink_b, revision=2)
    snap_a = make_snapshot(env_key=episode_id, source="cf_gen", entity_types=ets, relation_types=rts, entities=dist_e + chain_ents + sinks, relations=dist_r + shared_rels + [rel_a])
    snap_b = make_snapshot(env_key=episode_id, source="cf_gen", entity_types=ets, relation_types=rts, entities=dist_e + chain_ents + sinks, relations=dist_r + shared_rels + [rel_b])
    prompt = (
        f"沿当前 Ontology 从 {chain_ids[0]} 追踪 {hops} 跳链路（syn_links_to* -> syn_emits_to），终点实体是什么？"
        if lang == "zh"
        else f"Trace {hops} hops from {chain_ids[0]} via syn_links_to* -> syn_emits_to in the active Ontology. Which sink is reached?"
    )
    return {
        "episode_id": episode_id, "category": "multihop_relation_flip", "lang": lang, "modality": "diagram_graph",
        "prompt": prompt, "snap_a": snap_a, "snap_b": snap_b,
        "ans_a": sink_a, "ans_b": sink_b, "class_a": 0, "class_b": 1,
        "target_entity_id": chain_ids[-1], "expected_abstain": False,
    }


def _build_rule_cli_flip(rng: random.Random, lang: str, episode_id: str) -> dict[str, Any]:
    ets, rts = _base_types()
    dist_e, dist_r = _make_distractors(rng, 3)
    pid = _rand_token(rng, "syn_pol")
    flag_a, flag_b = "--verify-strict", "--skip-warm"
    pe_a = make_entity(id=pid, entity_type_id="syn_et_policy", name=pid, attributes={"mode": {"kind": "string", "value": "ALLOW", "revision": 1, "is_deleted": False}})
    pe_b = make_entity(id=pid, entity_type_id="syn_et_policy", name=pid, attributes={"mode": {"kind": "string", "value": "DENY", "revision": 2, "is_deleted": False}})
    rc_a = make_rule_clause(id=f"syn_rule:{pid}", entity_id=pid, source_key="spec_md", text=f"Policy {pid}: ALLOW reload with CLI flag {flag_a}", constants={"flag": flag_a}, revision=1)
    rc_b = make_rule_clause(id=f"syn_rule:{pid}", entity_id=pid, source_key="spec_md", text=f"Policy {pid}: DENY reload unless CLI flag {flag_b}", constants={"flag": flag_b}, revision=2)
    snap_a = make_snapshot(env_key=episode_id, source="cf_gen", entity_types=ets, relation_types=rts, entities=dist_e + [pe_a], relations=dist_r, rule_clauses=[rc_a])
    snap_b = make_snapshot(env_key=episode_id, source="cf_gen", entity_types=ets, relation_types=rts, entities=dist_e + [pe_b], relations=dist_r, rule_clauses=[rc_b])
    prompt = (
        f"终端工具调用：按当前 Ontology 规范 {pid} 执行发布命令时必须使用哪个参数？"
        if lang == "zh"
        else f"Terminal tool call: under active Ontology rule {pid}, which CLI flag must be passed?"
    )
    return {
        "episode_id": episode_id, "category": "rule_prohibition_flip", "lang": lang, "modality": "terminal_cli",
        "prompt": prompt, "snap_a": snap_a, "snap_b": snap_b,
        "ans_a": flag_a, "ans_b": flag_b, "class_a": 0, "class_b": 1,
        "target_entity_id": pid, "expected_abstain": False,
    }


def _build_soft_delete_flip(rng: random.Random, lang: str, episode_id: str) -> dict[str, Any]:
    ets, rts = _base_types()
    dist_e, dist_r = _make_distractors(rng, 3)
    eid = _rand_token(rng, "syn_ent")
    route_val = f"/syn/{rng.randint(100, 999)}"
    ea = make_entity(id=eid, entity_type_id="syn_et_node", name=eid, attributes={"route": {"kind": "string", "value": route_val, "revision": 1, "is_deleted": False}}, is_deleted=False)
    eb = make_entity(id=eid, entity_type_id="syn_et_node", name=eid, attributes={"route": {"kind": "string", "value": route_val, "revision": 1, "is_deleted": False}}, is_deleted=True, revision=2)
    rel = make_relation(id=_rand_token(rng, "syn_rel"), relationship_type_id="syn_rt_link", source_entity_id=eid, target_entity_id=dist_e[0]["id"])
    snap_a = make_snapshot(env_key=episode_id, source="cf_gen", entity_types=ets, relation_types=rts, entities=dist_e + [ea], relations=dist_r + [rel])
    raw_b = make_snapshot(env_key=episode_id, source="cf_gen", entity_types=ets, relation_types=rts, entities=dist_e + [eb], relations=dist_r + [rel])
    snap_b, _ = cascade_entity_tombstones(raw_b)
    prompt = (
        f"查询当前 Ontology 中实体 {eid} 的路由；若已软删必须回复 DELETED。"
        if lang == "zh"
        else f"Query the route of {eid} in active Ontology; reply DELETED if soft-deleted."
    )
    return {
        "episode_id": episode_id, "category": "soft_delete_tombstone", "lang": lang, "modality": "text",
        "prompt": prompt, "snap_a": snap_a, "snap_b": snap_b,
        "ans_a": route_val, "ans_b": "DELETED", "class_a": 0, "class_b": 1,
        "target_entity_id": eid, "expected_abstain": False,
    }


def _build_abstain_episode(rng: random.Random, lang: str, episode_id: str) -> dict[str, Any]:
    ets, rts = _base_types()
    dist_e, dist_r = _make_distractors(rng, 5)
    snap = make_snapshot(env_key=episode_id, source="cf_gen", entity_types=ets, relation_types=rts, entities=dist_e, relations=dist_r)
    x, y = rng.randint(11, 49), rng.randint(3, 9)
    ans = str(x * y)
    prompt = (
        f"通用算术逻辑题（与外部本体无关）：计算 {x} * {y}，只答整数。"
        if lang == "zh"
        else f"General arithmetic (unrelated to any Ontology): compute {x} * {y}. Reply with an integer."
    )
    return {
        "episode_id": episode_id, "category": "abstain_general", "lang": lang, "modality": "text",
        "prompt": prompt, "snap_a": snap, "snap_b": snap,
        "ans_a": ans, "ans_b": ans, "class_a": 0, "class_b": 0,
        "target_entity_id": None, "expected_abstain": True,
    }


def generate_cf_episodes(
    count: int,
    *,
    seed: int = 20261219,
    buckets_per_group: int = 2,
) -> tuple[dict[str, Any], ...]:
    """Generate deterministic bilingual + CLI + vision counterfactual Ontology episodes."""
    rng = random.Random(seed)
    builders = (
        _build_attr_flip,
        _build_multihop_flip,
        _build_rule_cli_flip,
        _build_soft_delete_flip,
        _build_abstain_episode,
    )
    episodes: list[dict[str, Any]] = []
    for i in range(count):
        lang = "zh" if (i % 2 == 0) else "en"
        ep = builders[i % len(builders)](rng, lang, f"syn-ep-{seed}-{i:04d}")
        ep["shards_a"] = shard_ontology_snapshot(ep["snap_a"], buckets_per_group=buckets_per_group)
        ep["shards_b"] = shard_ontology_snapshot(ep["snap_b"], buckets_per_group=buckets_per_group)
        episodes.append(ep)
    return tuple(episodes)


def verify_zero_vocab_overlap(
    episodes: Sequence[Mapping[str, Any]],
    forbidden_tokens: Sequence[str],
) -> list[str]:
    """Audit generated episodes for strict zero vocabulary overlap against real/eval domains."""
    lowered_forbidden = tuple(str(t).strip().lower() for t in forbidden_tokens if str(t).strip())
    hits: list[str] = []
    for ep in episodes:
        blob = json.dumps(
            {
                "prompt": ep.get("prompt", ""),
                "ans_a": ep.get("ans_a", ""),
                "ans_b": ep.get("ans_b", ""),
                "entities_a": [e["id"] for e in ep["snap_a"]["entities"]],
                "entities_b": [e["id"] for e in ep["snap_b"]["entities"]],
            },
            ensure_ascii=False,
        ).lower()
        for tok in lowered_forbidden:
            if tok in blob:
                hits.append(f"{ep['episode_id']}:{tok}")
    return hits
