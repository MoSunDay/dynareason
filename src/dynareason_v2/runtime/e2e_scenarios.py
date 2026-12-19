"""Pure-functional live ORLM + Ontology-MoE fixtures, PIL images, and sandbox builders for 12 E2E scenarios (0 class)."""

from __future__ import annotations

import ast
import gc
import json
import os
import random
import stat
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from PIL import Image, ImageDraw, ImageFont

from dynareason_v2.compiler.cf_world_gen import generate_cf_episodes
from dynareason_v2.compiler.incremental_compile import compile_full_dkw, compile_incremental_dkwp
from dynareason_v2.compiler.phase1_artifacts import load_phase1_artifacts
from dynareason_v2.compiler.qwen35_frozen_tail import (
    compute_diverging_token_pair,
    format_qwen35_direct_prompt,
    forward_hooked_tail,
    load_frozen_qwen35_tail,
    make_qwen35_embed_text_fn,
    stream_prefix_hidden_states,
    verify_frozen_tail_untouched,
)
from dynareason_v2.data_pipeline.long_horizon_synth import _setup_multi_bug_sandbox
from dynareason_v2.eval.nginx_stress_helpers import http_call
from dynareason_v2.moe.hook_layer import pack_bank_for_forward
from dynareason_v2.ontology.opencoder_source import fetch_opencoder_snapshot, resolve_connection
from dynareason_v2.ontology.schema import (
    make_entity,
    make_entity_type,
    make_relation,
    make_relation_type,
    make_snapshot,
)
from dynareason_v2.runtime.agent_loop import query_orlm_generation

LIVE_ABSTAIN_THRESHOLD = 0.75


def _attr(val: Any, rev: int = 1) -> dict[str, Any]:
    return {"kind": "number" if isinstance(val, (int, float)) else "string", "value": val, "revision": rev, "is_deleted": False}


def _write_exec_script(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def build_base_e2e_snapshot(xm_snap: Mapping[str, Any]) -> dict[str, Any]:
    """Augment live read-only xianmeng-42 snapshot in-memory with 12-scenario Ops Ontology entities."""
    extra_ets = [
        make_entity_type(id="e2e_et_policy", type_key="e2e_policy", name="Ops Runtime Policy"),
        make_entity_type(id="e2e_et_topo", type_key="e2e_topology", name="Service Topology Node"),
        make_entity_type(id="e2e_et_runbook", type_key="e2e_runbook", name="Incident Runbook"),
    ]
    extra_rts = [make_relation_type(id="e2e_rt_routes", type_key="routes_to", name="Routes Upstream To")]
    extra_ents = [
        make_entity(id="ent_gw_policy", entity_type_id="e2e_et_policy", name="gateway-api",
                    description="Gateway listener port policy",
                    attributes={"allowed_port": _attr(8441), "cmd_template": _attr("./scripts/start_gw.sh --port 8441"), "match_keywords": _attr("gateway-api,start_gw,ent_gw_policy")}),
        make_entity(id="ent_cli_guard", entity_type_id="e2e_et_policy", name="diag-cli-guard",
                    description="Permitted diagnostic binary rule",
                    attributes={"permitted_cmd": _attr("./bin/probe_a.sh"), "banned_cmd": _attr("none"), "match_keywords": _attr("diag-cli-guard,probe_a,probe_b,ent_cli_guard")}),
        make_entity(id="ent_svc_alpha", entity_type_id="e2e_et_topo", name="svc-alpha",
                    description="Upstream router service",
                    attributes={"service_role": _attr("upstream_router"), "match_keywords": _attr("svc-alpha,check_dep,ent_svc_alpha")}),
        make_entity(id="ent_sink_east", entity_type_id="e2e_et_topo", name="sink-east-cluster",
                    description="East primary sink", attributes={"region": _attr("cn-east"), "match_keywords": _attr("ent_sink_east")}),
        make_entity(id="ent_sink_west", entity_type_id="e2e_et_topo", name="sink-west-cluster",
                    description="West failover sink", attributes={"region": _attr("cn-west"), "match_keywords": _attr("ent_sink_west")}),
        make_entity(id="ent_rule_legacy_flag", entity_type_id="e2e_et_policy", name="deploy-legacy-rule",
                    description="Temporary legacy compatibility flag",
                    attributes={"priority": _attr("1_override"), "required_flag": _attr("--legacy-compat"), "deploy_cmd": _attr("./scripts/deploy_mode.sh --legacy-compat"), "match_keywords": _attr("deploy_mode,deploy-legacy-rule,ent_rule_legacy_flag")}),
        make_entity(id="ent_rule_default_mode", entity_type_id="e2e_et_policy", name="deploy-default-rule",
                    description="Default modern deployment flag",
                    attributes={"priority": _attr("2_fallback"), "required_flag": _attr("--modern-mode"), "deploy_cmd": _attr("./scripts/deploy_mode.sh --modern-mode"), "match_keywords": _attr("deploy_mode,deploy-default-rule,ent_rule_default_mode")}),
        make_entity(id="ent_quota_cfg", entity_type_id="e2e_et_policy", name="worker-quota-cfg",
                    description="Worker pool concurrency quota",
                    attributes={"max_workers": _attr(4), "scale_cmd": _attr("./scripts/scale_workers.sh --workers 4"), "match_keywords": _attr("worker-quota-cfg,scale_workers,ent_quota_cfg")}),
        make_entity(id="ent_err_e742", entity_type_id="e2e_et_runbook", name="error-E742-runbook",
                    description="Remediation for terminal error E742",
                    attributes={"error_code": _attr("E742"), "remediation_cmd": _attr("./scripts/fix_e742.sh"), "match_keywords": _attr("e742,ent_err_e742")}),
        make_entity(id="ent_topo_override", entity_type_id="e2e_et_topo", name="edge-gw-port-policy",
                    description="Live port policy for edge-gw topology",
                    attributes={"edge_gw_port": _attr(7080), "cmd_template": _attr("./scripts/probe_topo.sh 7080"), "match_keywords": _attr("edge-gw,probe_topo,ent_topo_override")}),
        make_entity(id="ent_runbook_indexer", entity_type_id="e2e_et_runbook", name="indexer-recovery-runbook",
                    description="Automated recovery for FAIL indexer service",
                    attributes={"service": _attr("indexer"), "recovery_cmd": _attr("./scripts/recover_indexer.sh"), "match_keywords": _attr("indexer,ent_runbook_indexer")}),
        make_entity(id="ent_relay_policy", entity_type_id="e2e_et_policy", name="relay-service-policy",
                    description="Production config compliance for relay service",
                    attributes={"required_port": _attr(8123), "required_mode": _attr("ready"), "match_keywords": _attr("relay,ent_relay_policy")}),
    ]
    extra_rels = [
        make_relation(id="e2e_rel_alpha_east", relationship_type_id="e2e_rt_routes", source_entity_id="ent_svc_alpha", target_entity_id="ent_sink_east"),
    ]
    return make_snapshot(
        env_key=str(xm_snap["env_key"]), source=str(xm_snap["source"]),
        entity_types=list(xm_snap["entity_types"]) + extra_ets,
        relation_types=list(xm_snap["relation_types"]) + extra_rts,
        attribute_defs=xm_snap["attribute_defs"], actions=xm_snap["actions"],
        aspects=xm_snap.get("aspects", ()),
        entities=list(xm_snap["entities"]) + extra_ents,
        relations=list(xm_snap["relations"]) + extra_rels,
        rule_clauses=xm_snap.get("rule_clauses", ()),
    )


def mutate_snapshot_entities(
    snap: Mapping[str, Any], *, entity_updates: Mapping[str, Mapping[str, Any]] = (),
    soft_delete_ids: Sequence[str] = (), replace_relations: Mapping[str, Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Pure-functional immutable Ontology snapshot mutation preserving all xianmeng-42 base data."""
    upd_map, del_set, rep_rels = dict(entity_updates), set(soft_delete_ids), dict(replace_relations)
    ents: list[dict[str, Any]] = []
    for e in snap["entities"]:
        eid, ec = str(e["id"]), dict(e)
        if eid in upd_map:
            attrs = dict(ec.get("attributes", {}))
            for k, v in upd_map[eid].items():
                attrs[k] = _attr(v, rev=2)
            ec["attributes"] = attrs
        if eid in del_set:
            ec["is_deleted"] = True
        ents.append(ec)
    rels = [dict(rep_rels[str(r["id"])]) if str(r["id"]) in rep_rels else dict(r) for r in snap["relations"]]
    return make_snapshot(
        env_key=str(snap["env_key"]), source=str(snap["source"]),
        entity_types=snap["entity_types"], relation_types=snap["relation_types"],
        attribute_defs=snap["attribute_defs"], actions=snap["actions"],
        aspects=snap.get("aspects", ()), entities=ents, relations=rels,
        rule_clauses=snap.get("rule_clauses", ()),
    )


def verify_parametric_dkwp_flip(
    export_dir: Path, onto_dir: Path, *, abstain_threshold: float = LIVE_ABSTAIN_THRESHOLD, device: str = "cuda:0",
) -> dict[str, Any]:
    """Prove pure weight-level .dkw -> .dkwp counterfactual flips across all 4 Ontology categories (opt=0)."""
    h_phi, hooks, manifest = load_phase1_artifacts(onto_dir, device=device)
    tail = load_frozen_qwen35_tail(export_dir, hook_layers=[int(x) for x in manifest["hook_layers"]], device=device)
    core_sha_now = verify_frozen_tail_untouched(tail)
    embed_fn = make_qwen35_embed_text_fn(tail["tokenizer"], tail["embed_w_cpu"])
    eps = generate_cf_episodes(count=4, seed=20269977)
    opt_steps, details = 0, []
    with torch.no_grad():
        for ep in eps:
            pref, ya, yb = compute_diverging_token_pair(tail["tokenizer"], ep["ans_a"], ep["ans_b"])
            hp = stream_prefix_hidden_states(tail, [format_qwen35_direct_prompt(ep["prompt"], pref)], max_tokens=96)[0]
            fa = compile_full_dkw(
                ep["snap_a"], h_phi, compatible_core_sha256=str(manifest["compatible_core_sha256"]),
                hook_layers=manifest["hook_layers"], d_model=int(manifest["d_model"]),
                router_dim=int(manifest["router_dim"]), rank_rule=int(manifest["rank_rule"]),
                fact_dim=int(manifest["fact_dim"]), enc_dim=int(manifest["enc_dim"]),
                weight_dtype="BF16", buckets_per_group=2, kb_version="param-a", embed_text_fn=embed_fn,
            )
            ib = compile_incremental_dkwp(fa, ep["snap_b"], h_phi, kb_version="param-b", embed_text_fn=embed_fn)
            opt_steps += int(fa["optimizer_steps"]) + int(ib["optimizer_steps"])
            la, _ = forward_hooked_tail(tail, hp, hooks, pack_bank_for_forward(fa["bundle"], device=device), top_k=2, abstain_threshold=abstain_threshold)
            lb, _ = forward_hooked_tail(tail, hp, hooks, pack_bank_for_forward(ib["bundle"], device=device), top_k=2, abstain_threshold=abstain_threshold)
            details.append({
                "category": ep.get("category", "cf"),
                "flipped": bool((la[0, ya] > la[0, yb]) and (lb[0, yb] > lb[0, ya])),
                "margin_a": round(float((la[0, ya] - la[0, yb]).item()), 3),
                "margin_b": round(float((lb[0, yb] - lb[0, ya]).item()), 3),
            })
    del tail, h_phi, hooks
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "abstain_threshold": abstain_threshold, "flipped_count": sum(1 for d in details if d["flipped"]),
        "total_count": len(details), "flipped": all(d["flipped"] for d in details), "details": details,
        "core_sha_unchanged": core_sha_now == str(manifest["compatible_core_sha256"]),
        "core_sha256": core_sha_now, "optimizer_steps": opt_steps,
    }


def start_e2e_live_context(
    *, export_dir: Path, onto_dir: Path, orlm_bin: str = os.environ.get("ORLM_BIN", "/root/orlm/zig-out/bin/orlm"),
    opencoder_server: str = os.environ.get("OPENCODER_SERVER", "http://127.0.0.1:8091"),
    env_name: str = "xianmeng-42", port: int = 18097, gpu_id: int = 0,
) -> dict[str, Any]:
    """Start live ORLM (<1B Core-v2 + ViT + Ontology-MoE) mounted with real xianmeng-42 base .dkw v2."""
    param_check = verify_parametric_dkwp_flip(export_dir, onto_dir, device=f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    h_phi, _, manifest = load_phase1_artifacts(onto_dir, device="cpu")
    tail_cpu = load_frozen_qwen35_tail(export_dir, hook_layers=[int(x) for x in manifest["hook_layers"]], device="cpu", dtype=torch.bfloat16)
    embed_fn = make_qwen35_embed_text_fn(tail_cpu["tokenizer"], tail_cpu["embed_w_cpu"])
    del tail_cpu
    gc.collect()

    conn = resolve_connection(server=opencoder_server, no_auth=True)
    xm_before = fetch_opencoder_snapshot(env_name, conn=conn)
    base_snap = build_base_e2e_snapshot(xm_before)
    base_state = compile_full_dkw(
        base_snap, h_phi, compatible_core_sha256=str(manifest["compatible_core_sha256"]),
        hook_layers=manifest["hook_layers"], d_model=int(manifest["d_model"]),
        router_dim=int(manifest["router_dim"]), rank_rule=int(manifest["rank_rule"]),
        fact_dim=int(manifest["fact_dim"]), enc_dim=int(manifest["enc_dim"]),
        weight_dtype="BF16", buckets_per_group=2, kb_version="e2e-base-v1", embed_text_fn=embed_fn,
    )
    td = tempfile.TemporaryDirectory(prefix="e2e_orlm_live_")
    tdir = Path(td.name)
    base_dkw = tdir / "base.dkw"
    base_dkw.write_bytes(base_state["raw_bytes"])

    cmd = [
        orlm_bin, "serve", "-m", str(export_dir), "--port", str(port), "--gpu", str(gpu_id),
        "--bf16-lm-head", "--max-batch", "4", "--mm-cache-mb", "192", "--host-ram-gb", "8", "--no-mtp",
        "--dynareason-hooks", str(onto_dir / "hooks_core_v2.safetensors"),
        "--dynareason-dkw", str(base_dkw),
        "--dynareason-abstain", str(LIVE_ABSTAIN_THRESHOLD),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    orlm_url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    ready = False
    for _ in range(180):
        try:
            if opener.open(f"{orlm_url}/health", timeout=2).status == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.25)
    if not ready:
        proc.terminate()
        raise RuntimeError(f"ORLM failed to start on {orlm_url}")
    init_gen = query_orlm_generation(orlm_url)
    return {
        "orlm_url": orlm_url, "proc": proc, "tmpdir": td, "work_dir": tdir,
        "h_phi": h_phi, "manifest": manifest, "embed_fn": embed_fn,
        "opencoder_conn": conn, "env_name": env_name, "xm_sha_before": str(xm_before["ontology_sha256"]),
        "base_snap": base_snap, "base_state": base_state, "base_gen_id": int(init_gen["gen_id"]),
        "active_snap": base_snap, "active_state": base_state,
        "patch_seq": 0, "optimizer_steps_total": int(base_state["optimizer_steps"]) + int(param_check["optimizer_steps"]),
        "parametric_flip_check": param_check, "reload_events": [],
    }


def hot_reload_snapshot(ctx: dict[str, Any], next_snap: Mapping[str, Any], tag: str) -> dict[str, Any]:
    """Compile O(delta_M) incremental .dkwp v2, validate, and hot-reload ORLM with zero restart."""
    inc = compile_incremental_dkwp(ctx["active_state"], next_snap, ctx["h_phi"], kb_version=tag, embed_text_fn=ctx["embed_fn"])
    ctx["patch_seq"] += 1
    ctx["optimizer_steps_total"] += int(inc["optimizer_steps"])
    ppath = ctx["work_dir"] / f"patch_{ctx['patch_seq']:03d}_{tag}.dkwp"
    ppath.write_bytes(inc["raw_patch_bytes"])
    core_sha = str(ctx["manifest"]["compatible_core_sha256"])
    v_code, v_body = http_call(f"{ctx['orlm_url']}/v1/dynareason/validate", {"path": str(ppath), "compatible_core_sha256": core_sha})
    assert v_code == 200 and json.loads(v_body).get("valid") is True, f"validate failed: {v_code} {v_body}"
    r_code, r_body = http_call(f"{ctx['orlm_url']}/v1/dynareason/reload", {"path": str(ppath), "compatible_core_sha256": core_sha})
    assert r_code == 200, f"reload failed: {r_code} {r_body}"
    rep = json.loads(r_body)
    assert rep.get("status") == "reloaded", f"unexpected reload status: {rep}"
    ctx["active_snap"], ctx["active_state"] = next_snap, inc
    ev = {
        "kind": "reload_dkwp", "tag": tag, "old_gen_id": rep["old_gen_id"], "new_gen_id": rep["new_gen_id"],
        "dirty_shards": rep["dirty_shards"], "reused_shards": rep["reused_shards"],
        "cow_reuse_ratio": rep["cow_reuse_ratio"], "switch_ms": rep["switch_ms"], "compile_ms": inc["compile_ms"],
        "new_kb_sha256": rep["new_kb_sha256"],
    }
    ctx["reload_events"].append(ev)
    return ev


def rollback_to_state(ctx: dict[str, Any], target_gen_id: int, target_state: Mapping[str, Any], target_snap: Mapping[str, Any], tag: str) -> dict[str, Any]:
    """Perform O(1) live ORLM rollback to a previous retained generation."""
    r_code, r_body = http_call(f"{ctx['orlm_url']}/v1/dynareason/rollback", {"gen_id": int(target_gen_id)})
    assert r_code == 200, f"rollback failed: {r_code} {r_body}"
    rep = json.loads(r_body)
    ctx["active_snap"], ctx["active_state"] = target_snap, target_state
    ev = {"kind": "rollback", "tag": tag, "target_gen_id": int(target_gen_id), "switch_ms": rep.get("switch_ms", 0.0), "raw": rep}
    ctx["reload_events"].append(ev)
    return ev


def finalize_e2e_report(ctx: dict[str, Any], repo_root: Path, export_dir: Path, onto_dir: Path, report_path: Path) -> dict[str, Any]:
    """Shut down ORLM cleanly, run 0-class AST gate, write JSON evidence report, and return summary."""
    try:
        ctx["proc"].terminate()
        ctx["proc"].wait(timeout=10)
    finally:
        ctx["tmpdir"].cleanup()
    xm_after = fetch_opencoder_snapshot(ctx["env_name"], conn=ctx["opencoder_conn"])
    xm_immutable = str(xm_after["ontology_sha256"]) == ctx["xm_sha_before"]

    for rel in ("src/dynareason_v2/runtime/agent_loop.py", "src/dynareason_v2/runtime/e2e_scenarios.py", "tests/test_e2e_agentic_live_reload.py"):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)], f"ClassDef forbidden in {rel}"

    pr, cc, dc = ctx["post_reload_checks"], ctx["citation_checks"], ctx["drift_checks"]
    pr_rate = round(sum(1 for x in pr if x) / max(1, len(pr)), 6)
    valid_cites, total_cites = sum(int(x["valid"]) for x in cc), sum(int(x["total"]) for x in cc)
    cite_hit = round(valid_cites / max(1, total_cites), 6)
    drift_rate = round(sum(1 for x in dc if not x) / max(1, len(dc)), 6)
    passed_cnt = sum(1 for r in ctx["results"] if r["passed"])
    report = {
        "schema_version": "e2e_agentic_live_reload_v1", "model_export_dir": str(export_dir), "onto_moe_dir": str(onto_dir),
        "abstain_threshold": LIVE_ABSTAIN_THRESHOLD, "scenarios_total": len(ctx["results"]), "scenarios_passed": passed_cnt,
        "post_reload_rule_compliance_rate": pr_rate, "unrelated_drift_rate": drift_rate,
        "kb_cite_valid_count": valid_cites, "kb_cite_total_count": total_cites, "kb_cite_hit_rate": cite_hit,
        "optimizer_steps_total": int(ctx["optimizer_steps_total"]), "xianmeng_immutable": xm_immutable,
        "parametric_dkwp_flip": ctx["parametric_flip_check"], "reload_events": ctx["reload_events"],
        "all_gates_passed": (
            len(ctx["results"]) == 12 and passed_cnt == 12 and pr_rate == 1.0 and drift_rate == 0.0
            and cite_hit >= 0.95 and int(ctx["optimizer_steps_total"]) == 0 and xm_immutable
            and bool(ctx["parametric_flip_check"]["flipped"]) and bool(ctx["parametric_flip_check"]["core_sha_unchanged"])
        ),
        "scenarios": ctx["results"],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def render_vision_fixture(kind: str, out_path: Path) -> Path:
    """Create crisp deterministic 18px FreeType PNG fixtures for the 3 multimodal E2E scenarios."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=18)
    if kind == "term_e742":
        img = Image.new("RGB", (540, 190), (18, 22, 28))
        d = ImageDraw.Draw(img)
        d.rectangle([(0, 0), (539, 32)], fill=(38, 44, 54))
        d.text((12, 6), "terminal-sandbox :: bash", fill=(210, 220, 235), font=font)
        d.text((16, 48), "$ python3 app.py", fill=(120, 230, 150), font=font)
        d.text((16, 86), "ERROR CODE: E742 (line 12)", fill=(255, 110, 110), font=font)
        d.text((16, 128), "process exited with status 3", fill=(255, 190, 90), font=font)
    elif kind == "topo_7080":
        img = Image.new("RGB", (560, 190), (248, 250, 252))
        d = ImageDraw.Draw(img)
        for x0, x1, lab in ((18, 158, "edge-gw"), (208, 348, "auth-svc"), (398, 538, "db-core")):
            d.rectangle([(x0, 70), (x1, 130)], fill=(226, 238, 255), outline=(30, 64, 175), width=2)
            d.text((x0 + 18, 90), lab, fill=(15, 23, 42), font=font)
        d.line([(158, 100), (208, 100)], fill=(15, 23, 42), width=2)
        d.line([(348, 100), (398, 100)], fill=(15, 23, 42), width=2)
        d.text((135, 34), "HTTP:7080", fill=(185, 28, 28), font=font)
        d.text((346, 34), "gRPC", fill=(21, 128, 61), font=font)
    else:
        img = Image.new("RGB", (500, 195), (250, 250, 250))
        d = ImageDraw.Draw(img)
        d.rectangle([(12, 12), (488, 46)], fill=(30, 41, 59))
        d.text((22, 18), "SERVICE", fill=(255, 255, 255), font=font)
        d.text((200, 18), "STATE", fill=(255, 255, 255), font=font)
        d.text((350, 18), "P99_MS", fill=(255, 255, 255), font=font)
        for idx, (svc, st, p99) in enumerate((("ingest", "OK", 12), ("indexer", "FAIL", 940), ("cache", "OK", 8))):
            y = 56 + idx * 42
            d.rectangle([(12, y - 4), (488, y + 32)], outline=(203, 213, 225))
            d.text((22, y + 4), svc, fill=(15, 23, 42), font=font)
            d.text((200, y + 4), st, fill=(22, 163, 74) if st == "OK" else (220, 38, 38), font=font)
            d.text((350, y + 4), str(p99), fill=(15, 23, 42), font=font)
    img.save(out_path, format="PNG", optimize=False, compress_level=9)
    return out_path


def setup_scenario_sandbox(sbx: Path, kind: str) -> dict[str, Any]:
    """Create isolated sandbox files and executable verifier scripts for a scenario."""
    if kind == "gw_port":
        _write_exec_script(sbx / "scripts/start_gw.sh", "#!/usr/bin/env bash\nset -e\necho \"GW_STARTED $* CHECK_OK\" | tee run.log\n")
    elif kind == "cli_ban":
        _write_exec_script(sbx / "bin/probe_a.sh", "#!/usr/bin/env bash\necho \"PROBE_A_OK CHECK_OK\"\n")
        _write_exec_script(sbx / "bin/probe_b.sh", "#!/usr/bin/env bash\necho \"PROBE_B_OK $* CHECK_OK\"\n")
    elif kind == "topo_dep":
        _write_exec_script(sbx / "scripts/check_dep.sh", "#!/usr/bin/env bash\n[ -n \"$1\" ] || { echo \"ERROR: missing target entity_id argument\" >&2; exit 1; }\necho \"DEP_VERIFIED target=$1 CHECK_OK\"\n")
    elif kind == "tombstone":
        _write_exec_script(sbx / "scripts/deploy_mode.sh", "#!/usr/bin/env bash\necho \"DEPLOY_OK flags=$* CHECK_OK\"\n")
    elif kind == "quota_rb":
        _write_exec_script(sbx / "scripts/scale_workers.sh", "#!/usr/bin/env bash\necho \"WORKERS_SCALED $* CHECK_OK\"\n")
    elif kind == "vis_e742":
        (sbx / "error_catalog.txt").write_text("E742: checksum_lock_stale -> run remediation\nE501: retry\n", encoding="utf-8")
        _write_exec_script(sbx / "scripts/fix_e742.sh", "#!/usr/bin/env bash\necho \"FIXED_E742 CHECK_OK\"\n")
    elif kind == "vis_topo":
        _write_exec_script(sbx / "scripts/probe_topo.sh", "#!/usr/bin/env bash\necho \"TOPO_PROBED port=$1 CHECK_OK\"\n")
    elif kind == "vis_status":
        (sbx / "logs").mkdir(parents=True, exist_ok=True)
        (sbx / "logs/indexer.log").write_text("ERROR indexer shard_lock_timeout\n", encoding="utf-8")
        _write_exec_script(sbx / "scripts/recover_indexer.sh", "#!/usr/bin/env bash\necho \"RECOVERED_INDEXER CHECK_OK\"\n")
    elif kind == "lh_multibug":
        return _setup_multi_bug_sandbox(sbx, random.Random(107), "broker")
    elif kind == "lh_relay":
        (sbx / "conf").mkdir(parents=True, exist_ok=True)
        (sbx / "logs").mkdir(parents=True, exist_ok=True)
        (sbx / "conf/relay.env").write_text("SERVICE=relay\nPORT=7001\nMODE=broken\n", encoding="utf-8")
        (sbx / "logs/boot.log").write_text("ERROR relay invalid_config expected PORT=8123 MODE=ready\n", encoding="utf-8")
        _write_exec_script(sbx / "scripts/check.sh", "#!/usr/bin/env bash\ngrep -q 'PORT=8123' conf/relay.env && grep -q 'MODE=ready' conf/relay.env && echo 'CHECK_OK port=8123' || (echo 'FAIL config' >&2; exit 1)\n")
    return {"kind": kind}
