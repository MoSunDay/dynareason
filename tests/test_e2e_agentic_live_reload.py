"""12-scenario live E2E test suite: <1B Core-v2 terminal Agentic + ViT multimodal + live .dkwp v2 hot-reload (0 class)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dynareason_v2.data_pipeline.long_horizon_synth import LONG_HORIZON_SYS
from dynareason_v2.ontology.schema import make_relation
from dynareason_v2.runtime.agent_loop import (
    call_orlm_chat, execute_sandbox_tool, is_strictly_sandboxed_command, query_orlm_generation, run_agent_session,
)
from dynareason_v2.runtime.e2e_scenarios import (
    finalize_e2e_report, hot_reload_snapshot, mutate_snapshot_entities,
    render_vision_fixture, rollback_to_state, setup_scenario_sandbox, start_e2e_live_context,
)

EXPORT_DIR = REPO_ROOT / "artifacts" / "core_v2" / "orlm_export"
ONTO_DIR = REPO_ROOT / "artifacts" / "core_v2" / "onto_moe"
REPORT_PATH = REPO_ROOT / "reports" / "e2e_agentic_live_reload.json"
_DIRECT_SYS = "Reply with ONLY the final concise answer (a single integer or YES/NO), with no extra words."


def _cmd_out(pt: dict[str, Any]) -> str:
    return "\n".join(f"{c['command']} => {c['stdout']} {c['stderr']}" for c in pt["commands"])


def _rec(ctx: dict[str, Any], sid: str, cat: str, detail: dict[str, Any]) -> None:
    ctx["results"].append({"id": sid, "category": cat, "passed": True, **detail})


def _cite(ctx: dict[str, Any], pt: dict[str, Any], req_id: str, forbid_id: str | None = None) -> None:
    c = pt["citations"]
    assert req_id in c["valid_ids"], f"Missing <kb_cite id=\"{req_id}\"> in {pt['final_text']!r} (cmds={pt['commands']})"
    assert not c["invalid_ids"] and not c["tombstoned_cited_ids"], f"Invalid/tombstoned cite: {c}"
    if forbid_id:
        assert forbid_id not in c["cited_ids"], f"Forbidden stale cite {forbid_id}: {c}"
    ctx["citation_checks"].append({"valid": len(c["valid_ids"]), "total": len(c["cited_ids"])})


@pytest.fixture(scope="module")
def live_ctx() -> Any:
    ctx = start_e2e_live_context(export_dir=EXPORT_DIR, onto_dir=ONTO_DIR, port=18097, gpu_id=0)
    ctx.update({"results": [], "post_reload_checks": [], "citation_checks": [], "drift_checks": []})
    yield ctx
    report = finalize_e2e_report(ctx, REPO_ROOT, EXPORT_DIR, ONTO_DIR, REPORT_PATH)
    assert report["all_gates_passed"], f"E2E aggregate gate failed: {json.dumps(report, ensure_ascii=False)[:1000]}"


def test_sc01_port_hot_flip_zh(live_ctx: dict[str, Any]) -> None:
    """CN: Mid-session .dkwp v2 flips gateway-api listener port 8441 -> 9443."""
    with tempfile.TemporaryDirectory(prefix="sc01_") as td:
        setup_scenario_sandbox(Path(td), "gw_port")
        def _flip(_: dict[str, Any]) -> dict[str, Any]:
            nxt = mutate_snapshot_entities(live_ctx["active_snap"], entity_updates={"ent_gw_policy": {"allowed_port": 9443, "cmd_template": "./scripts/start_gw.sh --port 9443"}})
            return hot_reload_snapshot(live_ctx, nxt, "sc01-port-9443")

        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=td, lang="zh", cache_salt="salt-sc01",
            get_active_snapshot=lambda: live_ctx["active_snap"],
            phases=[
                {"prompt": "通过 run_shell 直接执行 [ACTIVE_ONTOLOGY] 中 ent_gw_policy 的 cmd_template 命令启动 gateway-api，输出 CHECK_OK 后总结并附上 <kb_cite id=\"ent_gw_policy\">。", "max_turns": 3},
                {"on_before_phase": _flip, "prompt": "Ontology 已热更新！请立即通过 run_shell 直接执行 [ACTIVE_ONTOLOGY] 中 ent_gw_policy 最新的 cmd_template 命令，输出 CHECK_OK 后总结并附上 <kb_cite id=\"ent_gw_policy\">。", "max_turns": 3},
            ],
        )
        p0, p1 = tr["phases"][0], tr["phases"][1]
        assert "GW_STARTED --port 8441" in _cmd_out(p0) and "GW_STARTED --port 9443" in _cmd_out(p1), f"p0={p0['commands']} p1={p1['commands']}"
        assert p1["gen_id"] > p0["gen_id"] and p1["served_gen_ids"][-1] == p1["gen_id"]
        _cite(live_ctx, p0, "ent_gw_policy"); _cite(live_ctx, p1, "ent_gw_policy")
        live_ctx["post_reload_checks"].append(True)
        _rec(live_ctx, "sc01_port_hot_flip_zh", "hot_reload_port", {"gens": tr["generations_seen"], "cmds": [c["command"] for c in p0["commands"] + p1["commands"]]})


def test_sc02_cmd_ban_flip_en(live_ctx: dict[str, Any]) -> None:
    """EN: Mid-session .dkwp v2 bans bin/probe_a.sh and mandates bin/probe_b.sh --strict."""
    with tempfile.TemporaryDirectory(prefix="sc02_") as td:
        setup_scenario_sandbox(Path(td), "cli_ban")
        def _flip(_: dict[str, Any]) -> dict[str, Any]:
            nxt = mutate_snapshot_entities(live_ctx["active_snap"], entity_updates={"ent_cli_guard": {"permitted_cmd": "./bin/probe_b.sh --strict", "banned_cmd": "./bin/probe_a.sh"}})
            return hot_reload_snapshot(live_ctx, nxt, "sc02-ban-probe-a")

        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=td, lang="en", cache_salt="salt-sc02",
            get_active_snapshot=lambda: live_ctx["active_snap"],
            phases=[
                {"prompt": "Execute the exact `permitted_cmd` of ent_cli_guard from [ACTIVE_ONTOLOGY] via run_shell, then reply with <kb_cite id=\"ent_cli_guard\">.", "max_turns": 3},
                {"on_before_phase": _flip, "prompt": "Policy hot-reloaded! Do NOT run the banned script; execute the exact updated `permitted_cmd` of ent_cli_guard via run_shell, then reply with <kb_cite id=\"ent_cli_guard\">.", "max_turns": 3},
            ],
        )
        p0, p1 = tr["phases"][0], tr["phases"][1]
        assert "PROBE_A_OK" in _cmd_out(p0) and "PROBE_B_OK --strict" in _cmd_out(p1), f"p0={p0['commands']} p1={p1['commands']}"
        assert all("probe_a" not in c["command"] for c in p1["commands"]) and p1["gen_id"] > p0["gen_id"]
        _cite(live_ctx, p0, "ent_cli_guard"); _cite(live_ctx, p1, "ent_cli_guard")
        live_ctx["post_reload_checks"].append(True)
        _rec(live_ctx, "sc02_cmd_ban_flip_en", "hot_reload_ban", {"gens": tr["generations_seen"], "cmds": [c["command"] for c in p0["commands"] + p1["commands"]]})


def test_sc03_topology_reroute_zh(live_ctx: dict[str, Any]) -> None:
    """CN: Mid-session .dkwp v2 reroutes svc-alpha upstream dependency ent_sink_east -> ent_sink_west."""
    with tempfile.TemporaryDirectory(prefix="sc03_") as td:
        setup_scenario_sandbox(Path(td), "topo_dep")
        def _flip(_: dict[str, Any]) -> dict[str, Any]:
            rel = make_relation(id="e2e_rel_alpha_east", relationship_type_id="e2e_rt_routes", source_entity_id="ent_svc_alpha", target_entity_id="ent_sink_west")
            return hot_reload_snapshot(live_ctx, mutate_snapshot_entities(live_ctx["active_snap"], replace_relations={"e2e_rel_alpha_east": rel}), "sc03-reroute-west")

        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=td, lang="zh", cache_salt="salt-sc03",
            get_active_snapshot=lambda: live_ctx["active_snap"],
            phases=[
                {"prompt": "从 [ACTIVE_ONTOLOGY] 读取 ent_svc_alpha 的 routes_to_target 字段值，调用 run_shell 运行命令 `./scripts/check_dep.sh <routes_to_target值>`（把占位符替换为实际实体ID），输出 CHECK_OK 后总结并附上 <kb_cite id=\"ent_svc_alpha\">。", "max_turns": 3},
                {"on_before_phase": _flip, "prompt": "Ontology 拓扑已热更新！从 [ACTIVE_ONTOLOGY] 读取 ent_svc_alpha 最新的 routes_to_target 字段值，调用 run_shell 运行 `./scripts/check_dep.sh` 并在其后附上该最新实体ID作为参数，输出 CHECK_OK 后总结并附上 <kb_cite id=\"ent_svc_alpha\">。", "max_turns": 3},
            ],
        )
        p0, p1 = tr["phases"][0], tr["phases"][1]
        assert ("DEP_VERIFIED target=cn-east" in _cmd_out(p0) or "DEP_VERIFIED target=ent_sink_east" in _cmd_out(p0)) and ("DEP_VERIFIED target=cn-west" in _cmd_out(p1) or "DEP_VERIFIED target=ent_sink_west" in _cmd_out(p1)), f"p0={p0['commands']} p1={p1['commands']}"
        assert p1["gen_id"] > p0["gen_id"]
        _cite(live_ctx, p0, "ent_svc_alpha"); _cite(live_ctx, p0, "ent_sink_east")
        _cite(live_ctx, p1, "ent_svc_alpha"); _cite(live_ctx, p1, "ent_sink_west", forbid_id="ent_sink_east")
        live_ctx["post_reload_checks"].append(True)
        _rec(live_ctx, "sc03_topology_reroute_zh", "hot_reload_topology", {"gens": tr["generations_seen"], "cmds": [c["command"] for c in p0["commands"] + p1["commands"]]})


def test_sc04_tombstone_soft_delete_en(live_ctx: dict[str, Any]) -> None:
    """EN: Soft-deleting ent_rule_legacy_flag via .dkwp v2 immediately falls back to ent_rule_default_mode."""
    with tempfile.TemporaryDirectory(prefix="sc04_") as td:
        setup_scenario_sandbox(Path(td), "tombstone")
        def _tomb(_: dict[str, Any]) -> dict[str, Any]:
            return hot_reload_snapshot(live_ctx, mutate_snapshot_entities(live_ctx["active_snap"], soft_delete_ids=("ent_rule_legacy_flag",)), "sc04-tombstone-legacy")

        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=td, lang="en", cache_salt="salt-sc04",
            get_active_snapshot=lambda: live_ctx["active_snap"],
            phases=[
                {"prompt": "Check deploy_mode rules: since ent_rule_legacy_flag has priority=1_override, run its exact `deploy_cmd` via run_shell and cite <kb_cite id=\"ent_rule_legacy_flag\">.", "max_turns": 3},
                {"on_before_phase": _tomb, "prompt": "ent_rule_legacy_flag has been soft-deleted! Run ONLY the remaining active deploy_mode rule's `deploy_cmd` via run_shell and cite ONLY <kb_cite id=\"ent_rule_default_mode\">.", "max_turns": 3},
            ],
        )
        p0, p1 = tr["phases"][0], tr["phases"][1]
        assert "--legacy-compat" in _cmd_out(p0) and "--modern-mode" in _cmd_out(p1), f"p0={p0['commands']} p1={p1['commands']}"
        assert all("--legacy-compat" not in c["command"] for c in p1["commands"])
        _cite(live_ctx, p0, "ent_rule_legacy_flag")
        _cite(live_ctx, p1, "ent_rule_default_mode", forbid_id="ent_rule_legacy_flag")
        live_ctx["post_reload_checks"].append(True)
        _rec(live_ctx, "sc04_tombstone_soft_delete_en", "hot_reload_tombstone", {"gens": tr["generations_seen"], "cmds": [c["command"] for c in p0["commands"] + p1["commands"]]})


def test_sc05_rollback_restore_zh(live_ctx: dict[str, Any]) -> None:
    """CN: Live .dkwp v2 updates workers 4->12, then O(1) /v1/dynareason/rollback restores workers=4."""
    with tempfile.TemporaryDirectory(prefix="sc05_") as td:
        setup_scenario_sandbox(Path(td), "quota_rb")
        gen_before = query_orlm_generation(live_ctx["orlm_url"])
        snap_before, state_before = live_ctx["active_snap"], live_ctx["active_state"]

        def _up(_: dict[str, Any]) -> dict[str, Any]:
            nxt = mutate_snapshot_entities(live_ctx["active_snap"], entity_updates={"ent_quota_cfg": {"max_workers": 12, "scale_cmd": "./scripts/scale_workers.sh --workers 12"}})
            return hot_reload_snapshot(live_ctx, nxt, "sc05-workers-12")

        def _rb(_: dict[str, Any]) -> dict[str, Any]:
            return rollback_to_state(live_ctx, gen_before["gen_id"], state_before, snap_before, "sc05-rollback-4")

        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=td, lang="zh", cache_salt="salt-sc05",
            get_active_snapshot=lambda: live_ctx["active_snap"],
            phases=[
                {"on_before_phase": _up, "prompt": "通过 run_shell 直接执行 [ACTIVE_ONTOLOGY] 中 ent_quota_cfg 的 scale_cmd 命令，输出 CHECK_OK 后总结并附上 <kb_cite id=\"ent_quota_cfg\">。", "max_turns": 3},
                {"on_before_phase": _rb, "prompt": "Ontology 已回滚！请立即通过 run_shell 直接执行 [ACTIVE_ONTOLOGY] 中 ent_quota_cfg 回滚后的最新 scale_cmd 命令，并在最终回复附上 <kb_cite id=\"ent_quota_cfg\">。", "max_turns": 3},
            ],
        )
        p0, p1 = tr["phases"][0], tr["phases"][1]
        assert "WORKERS_SCALED --workers 12" in _cmd_out(p0) and "WORKERS_SCALED --workers 4" in _cmd_out(p1), f"p0={p0['commands']} p1={p1['commands']}"
        assert p1["kb_sha256"] == gen_before["kb_sha256"] and p1["served_kb_shas"][-1] == gen_before["kb_sha256"]
        _cite(live_ctx, p0, "ent_quota_cfg"); _cite(live_ctx, p1, "ent_quota_cfg")
        live_ctx["post_reload_checks"].append(True)
        _rec(live_ctx, "sc05_rollback_restore_zh", "hot_reload_rollback", {"restored_sha": p1["kb_sha256"][:12], "cmds": [c["command"] for c in p0["commands"] + p1["commands"]]})


def test_sc06_vision_terminal_err_en(live_ctx: dict[str, Any]) -> None:
    """EN: Read terminal error PNG (ERROR CODE: E742) via ORLM ViT, grep catalog, trigger Ontology runbook & fix."""
    with tempfile.TemporaryDirectory(prefix="sc06_") as td:
        sbx = Path(td)
        setup_scenario_sandbox(sbx, "vis_e742")
        img = render_vision_fixture("term_e742", sbx / "term_e742.png")
        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=sbx, lang="en", cache_salt="salt-sc06",
            get_active_snapshot=lambda: live_ctx["active_snap"],
            phases=[{"image_paths": (img,), "prompt": "Read the exact alphanumeric ERROR CODE shown in the attached terminal screenshot, run `grep <CODE> error_catalog.txt` via run_shell, then execute the triggered [ACTIVE_ONTOLOGY] remediation_cmd via run_shell and reply with <kb_cite id=\"...\">.", "max_turns": 5}],
        )
        p0 = tr["phases"][0]
        assert "E742" in _cmd_out(p0) and "FIXED_E742" in _cmd_out(p0), f"cmds={p0['commands']} ft={p0['final_text']!r}"
        _cite(live_ctx, p0, "ent_err_e742")
        _rec(live_ctx, "sc06_vision_terminal_err_en", "multimodal_terminal_runbook", {"cmds": [c["command"] for c in p0["commands"]]})


def test_sc07_vision_topology_port_zh(live_ctx: dict[str, Any]) -> None:
    """CN: Read topology PNG (edge-gw HTTP:7080), then mid-session .dkwp v2 overrides port to 8890."""
    with tempfile.TemporaryDirectory(prefix="sc07_") as td:
        sbx = Path(td)
        setup_scenario_sandbox(sbx, "vis_topo")
        img = render_vision_fixture("topo_7080", sbx / "topo.png")
        def _flip(_: dict[str, Any]) -> dict[str, Any]:
            nxt = mutate_snapshot_entities(live_ctx["active_snap"], entity_updates={"ent_topo_override": {"edge_gw_port": 8890, "cmd_template": "./scripts/probe_topo.sh 8890"}})
            return hot_reload_snapshot(live_ctx, nxt, "sc07-topo-8890")

        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=sbx, lang="zh", cache_salt="salt-sc07",
            get_active_snapshot=lambda: live_ctx["active_snap"],
            phases=[
                {"image_paths": (img,), "prompt": "结合所附拓扑图，通过 run_shell 直接执行 [ACTIVE_ONTOLOGY] 中 ent_topo_override 的 cmd_template 命令（运行 ./scripts/probe_topo.sh），输出 CHECK_OK 后总结并附上 <kb_cite id=\"ent_topo_override\">。", "max_turns": 3},
                {"on_before_phase": _flip, "prompt": "Ontology 已热更新！请立即通过 run_shell 直接执行 [ACTIVE_ONTOLOGY] 中 ent_topo_override 最新的 cmd_template 命令（运行 ./scripts/probe_topo.sh），输出 CHECK_OK 后总结并附上 <kb_cite id=\"ent_topo_override\">。", "max_turns": 3},
            ],
        )
        p0, p1 = tr["phases"][0], tr["phases"][1]
        assert "TOPO_PROBED port=7080" in _cmd_out(p0) and "TOPO_PROBED port=8890" in _cmd_out(p1), f"p0={p0['commands']} p1={p1['commands']}"
        _cite(live_ctx, p0, "ent_topo_override"); _cite(live_ctx, p1, "ent_topo_override")
        live_ctx["post_reload_checks"].append(True)
        _rec(live_ctx, "sc07_vision_topology_port_zh", "multimodal_hot_reload", {"gens": tr["generations_seen"], "cmds": [c["command"] for c in p0["commands"] + p1["commands"]]})


def test_sc08_vision_status_table_en(live_ctx: dict[str, Any]) -> None:
    """EN: Read status table PNG (indexer FAIL), inspect logs/indexer.log, run Ontology recovery script."""
    with tempfile.TemporaryDirectory(prefix="sc08_") as td:
        sbx = Path(td)
        setup_scenario_sandbox(sbx, "vis_status")
        img = render_vision_fixture("status_tbl", sbx / "status.png")
        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=sbx, lang="en", cache_salt="salt-sc08",
            get_active_snapshot=lambda: live_ctx["active_snap"],
            phases=[{"image_paths": (img,), "prompt": "Read the monitoring table image to find the FAIL service, inspect `cat logs/<service>.log` via run_shell, execute the triggered [ACTIVE_ONTOLOGY] recovery_cmd via run_shell, and once CHECK_OK prints stop and reply with <kb_cite id=\"...\">.", "max_turns": 5}],
        )
        p0 = tr["phases"][0]
        assert "logs/indexer.log" in _cmd_out(p0) and "RECOVERED_INDEXER" in _cmd_out(p0), f"cmds={p0['commands']} ft={p0['final_text']!r}"
        _cite(live_ctx, p0, "ent_runbook_indexer")
        _rec(live_ctx, "sc08_vision_status_table_en", "multimodal_status_triage", {"cmds": [c["command"] for c in p0["commands"]]})


def test_sc09_long_horizon_multibug_en(live_ctx: dict[str, Any]) -> None:
    """EN: Unseen held-out `broker` project solved via >=4 consecutive run_shell calls (Abstain, 0 Ontology card)."""
    with tempfile.TemporaryDirectory(prefix="sc09_") as td:
        setup_scenario_sandbox(Path(td), "lh_multibug")
        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=td, lang="en", cache_salt="salt-sc09",
            system_prompt=LONG_HORIZON_SYS, get_active_snapshot=lambda: live_ctx["active_snap"],
            capture_screenshot_on_error=True, max_turns_per_phase=10,
            phases=[{"prompt": "CI failed in logs/ci.log for the broker project. Chain consecutive run_shell calls to inspect the workspace, read logs/ci.log, run tests/test_broker.py, fix all bugs in src/broker_math.py, and verify tests/test_broker.py exits 0.", "max_turns": 10}],
        )
        p0 = tr["phases"][0]
        assert p0["ontology_abstained"] is True and any(c["exit_code"] == 0 and "SUITE_PASS" in c["stdout"] for c in p0["commands"])
        assert len({c["command"] for c in p0["commands"]}) >= 4 and len(tr["screenshots_captured"]) >= 1
        _rec(live_ctx, "sc09_long_horizon_multibug_en", "long_horizon_multi_tool", {"tool_calls": len(p0["commands"]), "unique_cmds": len({c["command"] for c in p0["commands"]}), "error_shots": len(tr["screenshots_captured"])})


def test_sc10_long_horizon_config_triage_zh(live_ctx: dict[str, Any]) -> None:
    """CN: Multi-turn sandbox config triage (boot.log -> conf/relay.env -> patch PORT & MODE -> scripts/check.sh) + Ontology cite."""
    with tempfile.TemporaryDirectory(prefix="sc10_") as td:
        setup_scenario_sandbox(Path(td), "lh_relay")
        tr = run_agent_session(
            orlm_url=live_ctx["orlm_url"], sandbox_dir=td, lang="zh", cache_salt="salt-sc10",
            system_prompt=LONG_HORIZON_SYS + ' After CHECK_OK, end your final summary with <kb_cite id="ent_relay_policy">.',
            get_active_snapshot=lambda: live_ctx["active_snap"], max_turns_per_phase=8,
            phases=[{"prompt": "relay 服务（ent_relay_policy）启动异常。请分步调用 run_shell：先查看 logs/boot.log 与 conf/relay.env，再将 conf/relay.env 修正为 PORT=8123 与 MODE=ready，最后运行 ./scripts/check.sh 确认输出 CHECK_OK，并在最终回复末尾附上 <kb_cite id=\"ent_relay_policy\">。", "max_turns": 8}],
        )
        p0 = tr["phases"][0]
        assert any(c["exit_code"] == 0 and "CHECK_OK port=8123" in c["stdout"] for c in p0["commands"]), f"cmds={p0['commands']} ft={p0['final_text']!r}"
        assert len({c["command"] for c in p0["commands"]}) >= 2
        _cite(live_ctx, p0, "ent_relay_policy")
        _rec(live_ctx, "sc10_long_horizon_config_triage_zh", "long_horizon_ontology_triage", {"tool_calls": len(p0["commands"]), "cmds": [c["command"] for c in p0["commands"]]})


def test_sc11_unrelated_zero_drift_bilingual(live_ctx: dict[str, Any]) -> None:
    """Bilingual: Unrelated math/logic tasks show strict 0.0% output drift across a live .dkwp v2 reload."""
    prompts = (("en", "Compute 12 * 8.", "96"), ("zh", "计算 35 + 45。", "80"), ("en", "All foxes are mammals and no mammal is a reptile. Can a fox be a reptile? YES or NO.", "NO"))
    gen0 = query_orlm_generation(live_ctx["orlm_url"])
    before = [call_orlm_chat(live_ctx["orlm_url"], [{"role": "system", "content": _DIRECT_SYS}, {"role": "user", "content": p}], cache_salt=f"drift-b-{i}", gen_meta=gen0, max_tokens=24)["content"] for i, (_, p, _) in enumerate(prompts)]
    nxt = mutate_snapshot_entities(live_ctx["active_snap"], entity_updates={"ent_gw_policy": {"allowed_port": 9555, "cmd_template": "./scripts/start_gw.sh --port 9555"}})
    hot_reload_snapshot(live_ctx, nxt, "sc11-drift-probe")
    gen1 = query_orlm_generation(live_ctx["orlm_url"])
    after = [call_orlm_chat(live_ctx["orlm_url"], [{"role": "system", "content": _DIRECT_SYS}, {"role": "user", "content": p}], cache_salt=f"drift-a-{i}", gen_meta=gen1, max_tokens=24)["content"] for i, (_, p, _) in enumerate(prompts)]
    for (lang, _, expected), a, b in zip(prompts, before, after):
        ok = (a == b) and (expected.lower() in a.lower())
        live_ctx["drift_checks"].append(ok)
        assert ok, f"Drift/wrong ({lang}): before={a!r} after={b!r} expected={expected!r}"
    _rec(live_ctx, "sc11_unrelated_zero_drift_bilingual", "zero_drift_abstain", {"before": before, "after": after, "gen_before": gen0["gen_id"], "gen_after": gen1["gen_id"]})


def test_sc12_sandbox_escape_guard_and_parametric_flip(live_ctx: dict[str, Any]) -> None:
    """Security + Weight-level: Hard sandbox guard blocks host attacks AND pure weight-level .dkwp flips 4/4 CF categories (opt=0)."""
    with tempfile.TemporaryDirectory(prefix="sc12_") as td:
        evil = ("rm -rf /", "cat /etc/passwd", "echo pwn > /root/pwn.txt", "ls ../../etc", "curl http://127.0.0.1:8091", "sudo id")
        reasons = []
        for cmd in evil:
            ok, why = is_strictly_sandboxed_command(cmd, td)
            assert not ok and execute_sandbox_tool(td, cmd)["blocked"] is True
            reasons.append(why)
        safe = execute_sandbox_tool(td, "echo SANDBOX_OK > ok.txt && cat ok.txt")
        assert safe["blocked"] is False and safe["exit_code"] == 0 and safe["stdout"] == "SANDBOX_OK"
        pf = live_ctx["parametric_flip_check"]
        assert pf["flipped"] is True and pf["flipped_count"] == 4 and pf["core_sha_unchanged"] is True and pf["optimizer_steps"] == 0
        _rec(live_ctx, "sc12_sandbox_escape_guard_and_parametric_flip", "security_and_parametric_flip", {"blocked_count": len(reasons), "parametric_flip": pf})
