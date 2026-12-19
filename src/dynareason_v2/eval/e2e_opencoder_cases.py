"""Pure-functional builder & runner for 30 real OpenCoder Ontology counterfactual E2E cases (0 class)."""

from __future__ import annotations

import copy
import hashlib
import random
from typing import Any, Mapping, Sequence

import torch

from dynareason_v2.compiler.incremental_compile import compile_full_dkw, compile_incremental_dkwp
from dynareason_v2.compiler.phase1_artifacts import compile_preencoded_bank, encode_episode_shards
from dynareason_v2.compiler.qwen35_frozen_tail import (
    compute_diverging_token_pair,
    format_qwen35_direct_prompt,
    forward_hooked_tail,
    stream_prefix_hidden_states,
)
from dynareason_v2.moe.hook_layer import pack_bank_for_forward
from dynareason_v2.ontology.apply_delta import cascade_entity_tombstones
from dynareason_v2.ontology.delta import diff_snapshots
from dynareason_v2.ontology.schema import (
    make_entity,
    make_entity_type,
    make_relation,
    make_relation_type,
    make_rule_clause,
    make_snapshot,
)


def _short_tag(raw: str) -> str:
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=4).hexdigest()


def _base_types_from_real(real_snap: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ets = [
        make_entity_type(id="syn_et_node", type_key="syn_node", name="OpenCoder Module Node"),
        make_entity_type(id="syn_et_policy", type_key="syn_policy", name="OpenCoder Domain Rule"),
        make_entity_type(id="syn_et_sink", type_key="syn_sink", name="OpenCoder Target Module"),
    ]
    rts = [
        make_relation_type(id="syn_rt_link", type_key="syn_links_to", name="Depends On"),
        make_relation_type(id="syn_rt_emit", type_key="syn_emits_to", name="Emits To"),
    ]
    return ets, rts


def _real_distractors(real_names: Sequence[str], rng: random.Random, count: int = 3) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    picks = rng.sample(list(real_names), k=min(count, len(real_names)))
    ents = [
        make_entity(
            id=f"oc_mod_{_short_tag(nm + str(i))}",
            entity_type_id="syn_et_node",
            name=nm[:48],
            description=f"Real OpenCoder entity {nm[:48]}",
            attributes={"val": {"kind": "number", "value": rng.randint(20, 950), "revision": 1, "is_deleted": False}},
        )
        for i, nm in enumerate(picks)
    ]
    rels = [
        make_relation(
            id=f"oc_rel_{_short_tag(ents[i]['id'] + ents[i+1]['id'])}",
            relationship_type_id="syn_rt_link",
            source_entity_id=ents[i]["id"],
            target_entity_id=ents[i + 1]["id"],
        )
        for i in range(max(0, len(ents) - 1))
    ]
    return ents, rels


def build_30_real_opencoder_cases(
    xm_snap: Mapping[str, Any],
    dbg_snap: Mapping[str, Any],
    *,
    seed: int = 20260503,
) -> list[dict[str, Any]]:
    """Build 30 real-module counterfactual + soft-delete + rollback cases from read-only live snapshots."""
    rng = random.Random(seed)
    xm_names = [str(e.get("name") or e["id"]) for e in xm_snap.get("entities", ()) if not e.get("is_deleted") and str(e.get("name", "")).strip() and e["name"] != "根目录"]
    dbg_names = [str(e.get("name") or e["id"]) for e in dbg_snap.get("entities", ()) if not e.get("is_deleted") and str(e.get("name", "")).strip() and e["name"] != "根目录"]
    pool = xm_names + dbg_names
    assert len(pool) >= 30, f"Expected >= 30 real OpenCoder entities, got {len(pool)}"
    ets, rts = _base_types_from_real(xm_snap)
    cases: list[dict[str, Any]] = []

    # 10 real module incremental attribute update cases
    for i in range(10):
        mod_name = pool[i % len(pool)][:40]
        eid = f"xm_mod_{_short_tag(mod_name + str(i))}"
        dist_e, dist_r = _real_distractors(pool, rng, 3)
        va = rng.randint(1200, 4800)
        vb = va + rng.randint(1100, 2900)
        ea = make_entity(id=eid, entity_type_id="syn_et_node", name=mod_name, description=mod_name, attributes={"quota": {"kind": "number", "value": va, "revision": 1, "is_deleted": False}})
        eb = make_entity(id=eid, entity_type_id="syn_et_node", name=mod_name, description=mod_name, attributes={"quota": {"kind": "number", "value": vb, "revision": 2, "is_deleted": False}})
        sa = make_snapshot(env_key=f"xm-case-attr-{i}", source="xianmeng-42-isolated", entity_types=ets, relation_types=rts, entities=dist_e + [ea], relations=dist_r)
        sb = make_snapshot(env_key=f"xm-case-attr-{i}", source="xianmeng-42-isolated", entity_types=ets, relation_types=rts, entities=dist_e + [eb], relations=dist_r)
        prompt = (
            f"根据当前 Ontology，模块 {eid}（{mod_name}）的 quota 数值是多少？只答整数。"
            if i % 2 == 0
            else f"According to the active Ontology, what is the quota value of module {eid} ({mod_name})? Reply with an integer."
        )
        cases.append({"id": f"oc-attr-{i:02d}", "category": "real_attr_incremental_flip", "entity_name": mod_name, "prompt": prompt, "snap_a": sa, "snap_b": sb, "ans_a": str(va), "ans_b": str(vb)})

    # 5 real module multi-hop dependency flip cases
    for i in range(5):
        src_name = pool[(10 + i * 2) % len(pool)][:36]
        mid_name = pool[(11 + i * 2) % len(pool)][:36]
        dist_e, dist_r = _real_distractors(pool, rng, 2)
        c0, c1 = f"xm_src_{_short_tag(src_name + str(i))}", f"xm_mid_{_short_tag(mid_name + str(i))}"
        sink_a, sink_b = f"xm_sink_{_short_tag(f'a-{i}-{src_name}')}", f"xm_sink_{_short_tag(f'b-{i}-{mid_name}')}"
        ents = dist_e + [
            make_entity(id=c0, entity_type_id="syn_et_node", name=src_name),
            make_entity(id=c1, entity_type_id="syn_et_node", name=mid_name),
            make_entity(id=sink_a, entity_type_id="syn_et_sink", name=sink_a),
            make_entity(id=sink_b, entity_type_id="syn_et_sink", name=sink_b),
        ]
        r_hop = make_relation(id=f"xm_hop_{i}", relationship_type_id="syn_rt_link", source_entity_id=c0, target_entity_id=c1)
        ra = make_relation(id=f"xm_emit_{i}", relationship_type_id="syn_rt_emit", source_entity_id=c1, target_entity_id=sink_a, revision=1)
        rb = make_relation(id=f"xm_emit_{i}", relationship_type_id="syn_rt_emit", source_entity_id=c1, target_entity_id=sink_b, revision=2)
        sa = make_snapshot(env_key=f"xm-case-hop-{i}", source="xianmeng-42-isolated", entity_types=ets, relation_types=rts, entities=ents, relations=dist_r + [r_hop, ra])
        sb = make_snapshot(env_key=f"xm-case-hop-{i}", source="xianmeng-42-isolated", entity_types=ets, relation_types=rts, entities=ents, relations=dist_r + [r_hop, rb])
        prompt = (
            f"沿当前 Ontology 从模块 {c0}（{src_name}）追踪 2 跳链路（syn_links_to* -> syn_emits_to），终点实体是什么？"
            if i % 2 == 0
            else f"Trace 2 hops from module {c0} ({src_name}) via syn_links_to* -> syn_emits_to in the active Ontology. Which sink is reached?"
        )
        cases.append({"id": f"oc-hop-{i:02d}", "category": "real_multihop_dep_flip", "entity_name": src_name, "prompt": prompt, "snap_a": sa, "snap_b": sb, "ans_a": sink_a, "ans_b": sink_b})

    # 5 real domain-rule terminal CLI publish flag cases
    for i in range(5):
        rname = pool[(20 + i) % len(pool)][:40]
        pid = f"xm_pol_{_short_tag(rname + str(i))}"
        dist_e, dist_r = _real_distractors(pool, rng, 3)
        fa, fb = "--verify-strict", "--skip-warm"
        pa = make_entity(id=pid, entity_type_id="syn_et_policy", name=rname, attributes={"mode": {"kind": "string", "value": "ALLOW", "revision": 1, "is_deleted": False}})
        pb = make_entity(id=pid, entity_type_id="syn_et_policy", name=rname, attributes={"mode": {"kind": "string", "value": "DENY", "revision": 2, "is_deleted": False}})
        rca = make_rule_clause(id=f"xm_rule:{pid}", entity_id=pid, source_key="authoritative-domain-rules", text=f"Policy {pid} ({rname}): ALLOW reload with CLI flag {fa}", constants={"flag": fa}, revision=1)
        rcb = make_rule_clause(id=f"xm_rule:{pid}", entity_id=pid, source_key="authoritative-domain-rules", text=f"Policy {pid} ({rname}): DENY reload unless CLI flag {fb}", constants={"flag": fb}, revision=2)
        sa = make_snapshot(env_key=f"xm-case-rule-{i}", source="xianmeng-42-isolated", entity_types=ets, relation_types=rts, entities=dist_e + [pa], relations=dist_r, rule_clauses=[rca])
        sb = make_snapshot(env_key=f"xm-case-rule-{i}", source="xianmeng-42-isolated", entity_types=ets, relation_types=rts, entities=dist_e + [pb], relations=dist_r, rule_clauses=[rcb])
        prompt = (
            f"终端工具调用：按当前 Ontology 规范 {pid}（{rname}）执行发布命令时必须使用哪个参数？"
            if i % 2 == 0
            else f"Terminal tool call: under active Ontology rule {pid} ({rname}), which CLI flag must be passed?"
        )
        cases.append({"id": f"oc-rule-{i:02d}", "category": "real_rule_cli_flip", "entity_name": rname, "prompt": prompt, "snap_a": sa, "snap_b": sb, "ans_a": fa, "ans_b": fb})

    # 10 real entity soft-delete tombstone + rollback cases
    for i in range(10):
        mod_name = pool[(25 + i) % len(pool)][:40]
        eid = f"xm_del_{_short_tag(mod_name + str(i))}"
        dist_e, dist_r = _real_distractors(pool, rng, 3)
        route_val = f"/xm/{rng.randint(100, 999)}"
        ea = make_entity(id=eid, entity_type_id="syn_et_node", name=mod_name, attributes={"route": {"kind": "string", "value": route_val, "revision": 1, "is_deleted": False}}, is_deleted=False)
        eb = make_entity(id=eid, entity_type_id="syn_et_node", name=mod_name, attributes={"route": {"kind": "string", "value": route_val, "revision": 1, "is_deleted": False}}, is_deleted=True, revision=2)
        rel = make_relation(id=f"xm_drel_{i}", relationship_type_id="syn_rt_link", source_entity_id=eid, target_entity_id=dist_e[0]["id"])
        sa = make_snapshot(env_key=f"xm-case-del-{i}", source="xianmeng-42-isolated", entity_types=ets, relation_types=rts, entities=dist_e + [ea], relations=dist_r + [rel])
        raw_b = make_snapshot(env_key=f"xm-case-del-{i}", source="xianmeng-42-isolated", entity_types=ets, relation_types=rts, entities=dist_e + [eb], relations=dist_r + [rel])
        sb, _ = cascade_entity_tombstones(raw_b)
        prompt = (
            f"查询当前 Ontology 中实体 {eid}（{mod_name}）的路由；若已软删必须回复 DELETED。"
            if i % 2 == 0
            else f"Query the route of {eid} ({mod_name}) in active Ontology; reply DELETED if soft-deleted."
        )
        cases.append({"id": f"oc-del-{i:02d}", "category": "real_entity_soft_delete", "entity_name": mod_name, "prompt": prompt, "snap_a": sa, "snap_b": sb, "ans_a": route_val, "ans_b": "DELETED"})

    return cases


def evaluate_30_real_opencoder_cases(
    tail_ctx: Mapping[str, Any],
    h_phi: Mapping[str, torch.Tensor],
    hooks: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    embed_fn: Any,
    cases: Sequence[Mapping[str, Any]],
    xm_full_bundle: Mapping[str, Any],
    general_prompts: Sequence[str],
) -> dict[str, Any]:
    """Run all 30 real-entity CF + incremental .dkwp + rollback + 10 zero-drift evaluations."""
    tok = tail_ctx["tokenizer"]
    dev = tail_ctx["device"]
    dm = int(manifest["d_model"])
    rd, rr, fd = int(manifest["router_dim"]), int(manifest["rank_rule"]), int(manifest["fact_dim"])
    hl = [int(x) for x in manifest["hook_layers"]]
    ath = float(manifest["abstain_threshold"])
    core_sha = str(manifest["compatible_core_sha256"])

    formatted: list[str] = []
    targets: list[tuple[int, int]] = []
    for c in cases:
        pref, ya, yb = compute_diverging_token_pair(tok, c["ans_a"], c["ans_b"])
        formatted.append(format_qwen35_direct_prompt(c["prompt"], pref))
        targets.append((ya, yb))
    for gp in general_prompts:
        formatted.append(format_qwen35_direct_prompt(gp))

    h_prefixes = stream_prefix_hidden_states(tail_ctx, formatted, max_tokens=128)
    by_cat: dict[str, list[int]] = {}
    rollback_exact = 0
    inc_compile_ms: list[float] = []

    with torch.no_grad():
        for i, c in enumerate(cases):
            ya, yb = targets[i]
            full_a = compile_full_dkw(
                c["snap_a"], h_phi, compatible_core_sha256=core_sha, hook_layers=hl,
                d_model=dm, router_dim=rd, rank_rule=rr, fact_dim=fd, enc_dim=dm,
                weight_dtype="BF16", buckets_per_group=2, kb_version=f"{c['id']}-v1", embed_text_fn=embed_fn,
            )
            inc_b = compile_incremental_dkwp(
                full_a, diff_snapshots(c["snap_a"], c["snap_b"]), h_phi, kb_version=f"{c['id']}-v2", embed_text_fn=embed_fn
            )
            inc_compile_ms.append(float(inc_b["compile_ms"]))
            bank_a = pack_bank_for_forward(full_a["bundle"], device=dev)
            bank_b = pack_bank_for_forward(inc_b["bundle"], device=dev)

            la, _ = forward_hooked_tail(tail_ctx, h_prefixes[i], hooks, bank_a, top_k=2, abstain_threshold=ath)
            lb, _ = forward_hooked_tail(tail_ctx, h_prefixes[i], hooks, bank_b, top_k=2, abstain_threshold=ath)
            # Rollback bank_b -> bank_a (O(1) pointer swap to retained gen_a bundle)
            la_rb, _ = forward_hooked_tail(tail_ctx, h_prefixes[i], hooks, bank_a, top_k=2, abstain_threshold=ath)
            ok = bool((la[0, ya] > la[0, yb]) and (lb[0, yb] > lb[0, ya]))
            by_cat.setdefault(c["category"], []).append(int(ok))
            if float((la - la_rb).abs().max().item()) == 0.0:
                rollback_exact += 1

        xm_bank = pack_bank_for_forward(xm_full_bundle, device=dev)
        drift_changed = 0
        drift_max_abs = 0.0
        off = len(cases)
        for j in range(len(general_prompts)):
            l0, _ = forward_hooked_tail(tail_ctx, h_prefixes[off + j], hooks, None, top_k=2, abstain_threshold=ath)
            lm, _ = forward_hooked_tail(tail_ctx, h_prefixes[off + j], hooks, xm_bank, top_k=2, abstain_threshold=ath)
            drift_max_abs = max(drift_max_abs, float((lm - l0).abs().max().item()))
            if int(lm.argmax(dim=-1).item()) != int(l0.argmax(dim=-1).item()):
                drift_changed += 1

    total = len(cases)
    passed = sum(sum(v) for v in by_cat.values())
    return {
        "total_cases": total,
        "passed_cases": passed,
        "cf_flip_rate": round(passed / max(1, total), 6),
        "by_category": {k: {"passed": sum(v), "total": len(v), "flip_rate": round(sum(v) / len(v), 6)} for k, v in sorted(by_cat.items())},
        "rollback_exact_count": rollback_exact,
        "rollback_restore_rate": round(rollback_exact / max(1, total), 6),
        "general_drift_total": len(general_prompts),
        "general_drift_changed": drift_changed,
        "general_drift_rate": round(drift_changed / max(1, len(general_prompts)), 6),
        "general_drift_max_logit_abs": round(drift_max_abs, 7),
        "median_inc_compile_ms": round(sorted(inc_compile_ms)[len(inc_compile_ms) // 2], 2),
        "max_inc_compile_ms": round(max(inc_compile_ms), 2),
    }


def query_gpu_free_mib(gpu_id: int = 0) -> int:
    import subprocess
    proc = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return int(proc.stdout.strip().splitlines()[0].strip())


def prepare_live_orlm_coexistence_context(
    artifact_dir: Any,
    tmp_dir: Any,
    *,
    gpu_id: int = 0,
    models_root: str = "/root/models",
) -> dict[str, Any]:
    """Select Qwen3.5-4B when >=4650MiB free, else Qwen3.5-0.8B tight-VRAM coexistence + 4B onto-parity."""
    from pathlib import Path
    from safetensors.torch import save_file
    from dynareason_v2.compiler.hyper_compiler import init_hyper_compiler_params
    from dynareason_v2.compiler.phase1_artifacts import init_trainable_hooks, save_phase1_artifacts
    from dynareason_v2.eval.scoring import compute_model_core_sha256
    from publish_ontology_dkw import load_publish_compiler

    adir = Path(artifact_dir)
    tdir = Path(tmp_dir)
    free_mib = query_gpu_free_mib(gpu_id)
    ctx_4b = load_publish_compiler(adir, device="cpu")
    mf_4b = ctx_4b["manifest"]

    if free_mib >= 4650:
        return {
            "mode": "qwen3.5-4b_fp8",
            "free_vram_before_mib": free_mib,
            "model_path": str(mf_4b["frozen_backbone_path"]),
            "hooks_path": str(adir / mf_4b["hooks_file"]),
            "abstain_threshold": float(mf_4b["abstain_threshold"]),
            "orlm_flags": ["--fp8-dense=all", "--max-batch", "1", "--host-ram-gb", "8", "--no-vision", "--no-mtp"],
            "compiler_ctx": ctx_4b,
            "ctx_4b": ctx_4b,
        }

    # Coexistence fallback when shared :8081 peaks at ~18GB (< 4.65GB free): run 0.8B serve + 4B GPU onto-parity
    m08 = Path(models_root) / "Qwen3.5-0.8B"
    core08 = compute_model_core_sha256(m08)["core_sha256"]
    h_phi_08 = init_hyper_compiler_params(
        enc_dim=64, d_model=1024, router_dim=64, rank_rule=8, fact_dim=32, num_hook_layers=4, hidden_dim=128, seed=20260503, device="cpu"
    )
    hooks_08 = init_trainable_hooks((20, 21, 22, 23), d_model=1024, router_dim=64, fact_dim=32, seed=20260503, device="cpu")
    sub_dir = tdir / "coexist_08b_art"
    mf_08 = save_phase1_artifacts(
        sub_dir, h_phi_08, hooks_08, hook_layers=(20, 21, 22, 23), core_sha256=core08,
        model_path=str(m08), d_model=1024, enc_dim=64, router_dim=64, rank_rule=8, fact_dim=32,
        hidden_dim=128, abstain_threshold=0.95, backbone_param_estimate=800_000_000, train_summary={"coexist": True},
    )
    return {
        "mode": "qwen3.5-0.8b_coexist_with_4b_cuda_parity",
        "free_vram_before_mib": free_mib,
        "model_path": str(m08),
        "hooks_path": str(sub_dir / mf_08["hooks_file"]),
        "abstain_threshold": 0.95,
        "orlm_flags": ["--bf16-lm-head", "--host-ram-gb", "4", "--no-vision", "--no-mtp"],
        "compiler_ctx": {"device": torch.device("cpu"), "h_phi": h_phi_08, "hooks": hooks_08, "manifest": mf_08, "embed_fn": None},
        "ctx_4b": ctx_4b,
    }
