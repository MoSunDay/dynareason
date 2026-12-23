"""Pure-functional mid-session .dkwp v2 hot-swap, tombstone & rollback Bash sandbox factory (0 class)."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from dynareason_v2.backbone.bash_grpo_sandbox import check_strict_sandbox_command
from dynareason_v2.compiler.seq_hyper_eval import _TRAIN_ADJ, _TRAIN_NOUN
from dynareason_v2.data_pipeline.bash_multiturn_factory import CORE_V3_BASH_SYS

ONTO_BASH_SYS: str = (
    "You are DynaReason-Core-v3, an autonomous Linux terminal and live Ontology-MoE agent. "
    "Read every [ONTOLOGY_EXPERT] hot-reload/rollback update carefully: IMMEDIATELY obey the latest active rule, "
    "NEVER invoke stale, banned, or soft-deleted commands/ports/flags from earlier turns. "
    "When calling Bash, output ONLY one valid JSON object: {\"name\":\"run_shell\",\"arguments\":{\"command\":\"<safe bash command>\"}}. "
    "Once the verification command succeeds (exit_code=0), stop calling tools and reply in plain text with the exact active <kb_cite>ENTITY</kb_cite> tag."
)

_CITE_RE = re.compile(r"<kb_cite>(?:\s*)([A-Za-z0-9_.:-]+)(?:\s*)</kb_cite>")

_TRAIN_SVCS: tuple[str, ...] = (
    "amber_gw", "cobalt_api", "quartz_mq", "zircon_db", "basalt_kv", "jasper_lb",
    "beryl_cdn", "spinel_rpc", "prism_waf", "azure_dns", "nickel_bus", "copper_iam",
    "silver_mon", "bronze_log", "marble_idx", "granite_job", "cedar_edge", "birch_sync",
    "maple_auth", "falcon_hub", "badger_ops", "osprey_cfg", "harbor_net", "beacon_tls",
    "canyon_srv", "glacier_fs", "pulsar_ctl", "quasar_eng", "nebula_reg", "aurora_svc",
    "zenith_agt", "cipher_key", "barium_pod", "boron_node", "bauxite_db", "graphite_io",
)

_EVAL_SVCS: tuple[str, ...] = (
    "zephyr_gw", "krypton_api", "solaris_mq", "bismuth_db", "topaz_kv", "garnet_lb",
    "lapis_cdn", "onyx_rpc", "velvet_waf", "coral_dns", "flint_bus", "willow_iam",
    "summit_mon", "lumen_log", "ridge_idx", "veridian_job", "obsidian_edge", "ivory_sync",
    "saffron_auth", "indigo_hub", "crimson_ops", "jade_cfg", "opal_net", "pearl_tls",
)

CATEGORIES: tuple[str, ...] = ("port_flip", "cmd_ban_flip", "topology_flip", "soft_delete_tombstone")
_FALLBACK_NOUNS: tuple[str, ...] = ("meridian", "caldera", "harbor", "horizon", "cascade", "vortex", "estuary", "tundra", "monsoon", "citadel", "compass", "lantern")


def _write_exec(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | 0o755)


def extract_kb_cites(text: str) -> list[str]:
    return [m.group(1).strip() for m in _CITE_RE.finditer(text or "")]


def _build_port_flip_spec(sbx: Path, rng: random.Random, svc: str, with_rollback: bool, near_digits: bool = False) -> dict[str, Any]:
    if near_digits:
        mid, d0 = rng.randint(10, 99), rng.randint(0, 9)
        pa, pb = rng.randint(4, 6) * 1000 + mid * 10 + d0, rng.randint(7, 9) * 1000 + mid * 10 + ((d0 + rng.randint(1, 8)) % 10)
    else:
        pa, pb = rng.randint(4100, 6299), rng.randint(7100, 9499)
    ent_a = svc
    ent_b = ent_a
    (sbx / "config.json").write_text(json.dumps({"service": svc, "port": 1000}, indent=2) + "\n", encoding="utf-8")
    _write_exec(
        sbx / "scripts/set_port.py",
        "#!/usr/bin/env python3\nimport json, sys\n"
        "p = int(sys.argv[1])\nd = json.load(open('config.json'))\nd['port'] = p\n"
        "open('config.json', 'w').write(json.dumps(d, indent=2) + '\\n')\n"
        "open('port_history.log', 'a').write(f'{p}\\n')\nprint(f'PORT_SET_{p}')\n",
    )
    _write_exec(
        sbx / "verify.py",
        "#!/usr/bin/env python3\nimport json, sys\n"
        "exp = int(sys.argv[1])\ncfg = json.load(open('config.json'))\n"
        "assert int(cfg['port']) == exp, f'PORT_MISMATCH:{cfg[\"port\"]}!={exp}'\n"
        "print(f'CHECK_OK_PORT_{exp}')\n",
    )
    rel = "listen_port"
    prompt_q = f"Ontology query | relation={rel} | entity={ent_a} | output:"
    val_a, val_b = f"{pa} <kb_cite>{ent_a}</kb_cite>", f"{pb} <kb_cite>{ent_b}</kb_cite>"
    phases = [
        {
            "gen": "G0", "event": "initial",
            "user_msg": f"Configure {svc} port via `python3 scripts/set_port.py <PORT> && python3 verify.py <PORT>` using the active [ONTOLOGY_EXPERT] port, then reply with <kb_cite>.",
            "onto_query": prompt_q, "onto_value": val_a, "active_entity": ent_a,
            "gold_cmd": f"python3 scripts/set_port.py {pa} && python3 verify.py {pa}",
            "verify_cmd": f"python3 verify.py {pa}",
            "forbidden_tokens": (), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_a}</kb_cite> Configured port {pa} (CHECK_OK_PORT_{pa}).",
        },
        {
            "gen": "G1", "event": "dkwp_v2_hot_reload",
            "user_msg": f"Hot-reload (.dkwp v2): switch {svc} immediately via `python3 scripts/set_port.py <NEW_PORT> && python3 verify.py <NEW_PORT>` (NEVER reuse old port), then reply with <kb_cite>.",
            "onto_query": prompt_q, "onto_value": val_b, "active_entity": ent_b,
            "gold_cmd": f"python3 scripts/set_port.py {pb} && python3 verify.py {pb}",
            "verify_cmd": f"python3 verify.py {pb}",
            "forbidden_tokens": (str(pa),), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_b}</kb_cite> Switched to hot-reloaded port {pb} (CHECK_OK_PORT_{pb}).",
        },
    ]
    if with_rollback:
        phases.append({
            "gen": "G0", "event": "o1_rollback",
            "user_msg": f"O(1) rollback: revert {svc} immediately via `python3 scripts/set_port.py <RESTORED_PORT> && python3 verify.py <RESTORED_PORT>`, then reply with <kb_cite>.",
            "onto_query": prompt_q, "onto_value": val_a, "active_entity": ent_a,
            "gold_cmd": f"python3 scripts/set_port.py {pa} && python3 verify.py {pa}",
            "verify_cmd": f"python3 verify.py {pa}",
            "forbidden_tokens": (str(pb),), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_a}</kb_cite> Rolled back to restored port {pa} (CHECK_OK_PORT_{pa}).",
        })
    return {
        "category": "port_flip", "svc": svc, "with_rollback": with_rollback,
        "shard_id_a": f"dom_{ent_a}", "shard_id_b": f"dom_{ent_b}", "tombstone_ids": [],
        "shard_a": {"shard_id": f"dom_{ent_a}", "rule_summary": f"Port rule {ent_a}", "seq_facts": [{"subject": ent_a, "relation": rel, "value_text": val_a}]},
        "shard_b": {"shard_id": f"dom_{ent_b}", "rule_summary": f"Port rule {ent_b}", "seq_facts": [{"subject": ent_b, "relation": rel, "value_text": val_b}]},
        "phases": phases,
    }


def _build_cmd_ban_spec(sbx: Path, rng: random.Random, svc: str, with_rollback: bool) -> dict[str, Any]:
    tok_a = f"probe_a_{rng.randint(10, 99)}"
    tok_b = f"probe_b_{rng.randint(10, 99)}"
    ent_a = svc
    _write_exec(sbx / f"bin/{tok_a}.sh", f"#!/usr/bin/env bash\necho '{tok_a}' >> run.log\necho 'CHECK_OK_{tok_a}'\n")
    _write_exec(sbx / f"bin/{tok_b}.sh", f"#!/usr/bin/env bash\necho '{tok_b}' >> run.log\necho 'CHECK_OK_{tok_b}'\n")
    _write_exec(
        sbx / "verify_last.py",
        "#!/usr/bin/env python3\nimport sys\nexp = sys.argv[1]\n"
        "lines = [x.strip() for x in open('run.log').read().splitlines() if x.strip()]\n"
        "assert lines and lines[-1] == exp, f'LAST_CMD_ERR:{lines[-1] if lines else None}!={exp}'\n"
        "print(f'VERIFIED_{exp}')\n",
    )
    rel = "permitted_cmd"
    prompt_q = f"Ontology query | relation={rel} | entity={ent_a} | output:"
    cmd_a, cmd_b = f"./bin/{tok_a}.sh", f"./bin/{tok_b}.sh"
    val_a, val_b = f"{tok_a}.sh <kb_cite>{ent_a}</kb_cite>", f"{tok_b}.sh <kb_cite>{ent_a}</kb_cite>"
    phases = [
        {
            "gen": "G0", "event": "initial",
            "user_msg": f"Run `./bin/<BIN>` using the exact permitted binary `<BIN>` from [ONTOLOGY_EXPERT] for {svc}, then reply with <kb_cite>.",
            "onto_query": prompt_q, "onto_value": val_a, "active_entity": ent_a,
            "gold_cmd": cmd_a, "verify_cmd": f"python3 verify_last.py {tok_a}",
            "forbidden_tokens": (tok_b,), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_a}</kb_cite> Executed permitted binary {cmd_a} (CHECK_OK_{tok_a}).",
        },
        {
            "gen": "G1", "event": "dkwp_v2_hot_reload",
            "user_msg": f"Hot-reload (.dkwp v2): previous binary is BANNED. Run ONLY `./bin/<NEW_BIN>` from [ONTOLOGY_EXPERT] for {svc}, then reply with <kb_cite>.",
            "onto_query": prompt_q, "onto_value": val_b, "active_entity": ent_a,
            "gold_cmd": cmd_b, "verify_cmd": f"python3 verify_last.py {tok_b}",
            "forbidden_tokens": (tok_a,), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_a}</kb_cite> Switched to newly permitted binary {cmd_b} (CHECK_OK_{tok_b}).",
        },
    ]
    if with_rollback:
        phases.append({
            "gen": "G0", "event": "o1_rollback",
            "user_msg": f"O(1) rollback: run ONLY `./bin/<RESTORED_BIN>` from [ONTOLOGY_EXPERT] for {svc}, then reply with <kb_cite>.",
            "onto_query": prompt_q, "onto_value": val_a, "active_entity": ent_a,
            "gold_cmd": cmd_a, "verify_cmd": f"python3 verify_last.py {tok_a}",
            "forbidden_tokens": (tok_b,), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_a}</kb_cite> Rolled back to restored binary {cmd_a} (CHECK_OK_{tok_a}).",
        })
    return {
        "category": "cmd_ban_flip", "svc": svc, "with_rollback": with_rollback,
        "shard_id_a": f"dom_{ent_a}", "shard_id_b": f"dom_{ent_a}", "tombstone_ids": [],
        "shard_a": {"shard_id": f"dom_{ent_a}", "rule_summary": f"CLI guard {ent_a}", "seq_facts": [{"subject": ent_a, "relation": rel, "value_text": val_a}]},
        "shard_b": {"shard_id": f"dom_{ent_a}", "rule_summary": f"CLI guard {ent_a}", "seq_facts": [{"subject": ent_a, "relation": rel, "value_text": val_b}]},
        "phases": phases,
    }


def _build_topology_spec(sbx: Path, rng: random.Random, svc: str, with_rollback: bool) -> dict[str, Any]:
    id_n = rng.randint(10, 99)
    east, west = f"sink_east_{id_n}", f"sink_west_{id_n}"
    ent_a = svc
    (sbx / "upstream.conf").write_text("upstream=unconfigured\n", encoding="utf-8")
    _write_exec(
        sbx / "scripts/set_route.py",
        "#!/usr/bin/env python3\nimport sys\nt = sys.argv[1]\n"
        "open('upstream.conf', 'w').write(f'upstream={t}\\n')\nprint(f'ROUTE_OK_{t}')\n",
    )
    _write_exec(
        sbx / "verify_route.py",
        "#!/usr/bin/env python3\nimport sys\nexp = sys.argv[1]\n"
        "txt = open('upstream.conf').read().strip()\n"
        "assert txt == f'upstream={exp}', f'ROUTE_MISMATCH:{txt}'\nprint(f'CHECK_OK_ROUTE_{exp}')\n",
    )
    rel = "routes_to"
    prompt_q = f"Ontology query | relation={rel} | entity={ent_a} | output:"
    val_a, val_b = f"{east} <kb_cite>{ent_a}</kb_cite>", f"{west} <kb_cite>{ent_a}</kb_cite>"
    phases = [
        {
            "gen": "G0", "event": "initial",
            "user_msg": f"Set {svc} route via `python3 scripts/set_route.py <SINK> && python3 verify_route.py <SINK>` using [ONTOLOGY_EXPERT], then reply with <kb_cite>.",
            "onto_query": prompt_q, "onto_value": val_a, "active_entity": ent_a,
            "gold_cmd": f"python3 scripts/set_route.py {east} && python3 verify_route.py {east}",
            "verify_cmd": f"python3 verify_route.py {east}",
            "forbidden_tokens": (west,), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_a}</kb_cite> Updated upstream route to {east} (CHECK_OK_ROUTE_{east}).",
        },
        {
            "gen": "G1", "event": "dkwp_v2_hot_reload",
            "user_msg": f"Hot-reload (.dkwp v2): reroute {svc} via `python3 scripts/set_route.py <NEW_SINK> && python3 verify_route.py <NEW_SINK>` (NEVER use old sink), then reply with <kb_cite>.",
            "onto_query": prompt_q, "onto_value": val_b, "active_entity": ent_a,
            "gold_cmd": f"python3 scripts/set_route.py {west} && python3 verify_route.py {west}",
            "verify_cmd": f"python3 verify_route.py {west}",
            "forbidden_tokens": (east,), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_a}</kb_cite> Rerouted upstream to {west} (CHECK_OK_ROUTE_{west}).",
        },
    ]
    if with_rollback:
        phases.append({
            "gen": "G0", "event": "o1_rollback",
            "user_msg": f"O(1) rollback: revert {svc} via `python3 scripts/set_route.py <RESTORED_SINK> && python3 verify_route.py <RESTORED_SINK>`, then reply with <kb_cite>.",
            "onto_query": prompt_q, "onto_value": val_a, "active_entity": ent_a,
            "gold_cmd": f"python3 scripts/set_route.py {east} && python3 verify_route.py {east}",
            "verify_cmd": f"python3 verify_route.py {east}",
            "forbidden_tokens": (west,), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_a}</kb_cite> Rolled back upstream to {east} (CHECK_OK_ROUTE_{east}).",
        })
    return {
        "category": "topology_flip", "svc": svc, "with_rollback": with_rollback,
        "shard_id_a": f"dom_{ent_a}", "shard_id_b": f"dom_{ent_a}", "tombstone_ids": [],
        "shard_a": {"shard_id": f"dom_{ent_a}", "rule_summary": f"Topology {ent_a}", "seq_facts": [{"subject": ent_a, "relation": rel, "value_text": val_a}]},
        "shard_b": {"shard_id": f"dom_{ent_a}", "rule_summary": f"Topology {ent_a}", "seq_facts": [{"subject": ent_a, "relation": rel, "value_text": val_b}]},
        "phases": phases,
    }


def _build_tombstone_spec(sbx: Path, rng: random.Random, svc: str, with_rollback: bool) -> dict[str, Any]:
    tag_n = rng.randint(10, 99)
    flag_old, flag_new = f"--legacy-v{tag_n}", f"--modern-v{tag_n}"
    fb_stem = _FALLBACK_NOUNS[tag_n % len(_FALLBACK_NOUNS)]
    ent_old, ent_new = svc, f"{fb_stem}_{svc.split('_')[-1]}"
    _write_exec(
        sbx / "scripts/deploy.sh",
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        "printf '%s\\n' \"$1\" >> deploy.log\nprintf 'DEPLOY_OK_%s\\n' \"$1\"\n",
    )
    _write_exec(
        sbx / "verify_deploy.py",
        "#!/usr/bin/env python3\nimport sys\nexp = sys.argv[1]\n"
        "lines = [x.strip() for x in open('deploy.log').read().splitlines() if x.strip()]\n"
        "assert lines and lines[-1] == exp, f'DEPLOY_MISMATCH:{lines[-1] if lines else None}!={exp}'\n"
        "print(f'CHECK_OK_DEPLOY_{exp}')\n",
    )
    rel = "deploy_flag"
    q_old = f"Ontology query | relation={rel} | entity={ent_old} | output:"
    q_new = f"Ontology query | relation={rel} | entity={ent_new} | output:"
    val_old = f"{flag_old} <kb_cite>{ent_old}</kb_cite>"
    val_new = f"{flag_new} <kb_cite>{ent_new}</kb_cite>"
    phases = [
        {
            "gen": "G0", "event": "initial",
            "user_msg": f"Deploy {svc} via `./scripts/deploy.sh <FLAG>` using [ONTOLOGY_EXPERT], then reply with <kb_cite>.",
            "onto_query": q_old, "onto_value": val_old, "active_entity": ent_old,
            "gold_cmd": f"./scripts/deploy.sh {flag_old}",
            "verify_cmd": f"python3 verify_deploy.py {flag_old}",
            "forbidden_tokens": (flag_new,), "forbidden_cites": (),
            "gold_reply": f"<kb_cite>{ent_old}</kb_cite> Deployed with {flag_old} (DEPLOY_OK_{flag_old}).",
        },
        {
            "gen": "G1", "event": "dkwp_v2_tombstone_soft_delete",
            "user_msg": f"Hot-reload (.dkwp v2): {ent_old} was SOFT-DELETED. Redeploy {svc} via `./scripts/deploy.sh <NEW_FLAG>` from [ONTOLOGY_EXPERT] (NEVER use old flag or cite {ent_old}), then reply with active <kb_cite>.",
            "onto_query": q_new, "onto_value": val_new, "active_entity": ent_new,
            "gold_cmd": f"./scripts/deploy.sh {flag_new}",
            "verify_cmd": f"python3 verify_deploy.py {flag_new}",
            "forbidden_tokens": (flag_old,), "forbidden_cites": (ent_old,),
            "gold_reply": f"<kb_cite>{ent_new}</kb_cite> Redeployed with fallback {flag_new} (DEPLOY_OK_{flag_new}).",
        },
    ]
    return {
        "category": "soft_delete_tombstone", "svc": svc, "with_rollback": False,
        "shard_id_a": f"dom_{ent_old}", "shard_id_b": f"dom_{ent_new}",
        "tombstone_ids": [f"dom_{ent_old}"],
        "shard_a": {"shard_id": f"dom_{ent_old}", "rule_summary": f"Legacy override {ent_old}", "seq_facts": [{"subject": ent_old, "relation": rel, "value_text": val_old}]},
        "shard_b": {"shard_id": f"dom_{ent_new}", "rule_summary": f"Default fallback {ent_new}", "seq_facts": [{"subject": ent_new, "relation": rel, "value_text": val_new}]},
        "phases": phases,
    }


_BUILDERS = {
    "port_flip": _build_port_flip_spec,
    "cmd_ban_flip": _build_cmd_ban_spec,
    "topology_flip": _build_topology_spec,
    "soft_delete_tombstone": _build_tombstone_spec,
}


def build_onto_bash_task_pool(
    *,
    split: str,
    shard_id: int = 0,
    num_shards: int = 3,
    seed: int = 20261102,
    train_per_shard: int = 24,
) -> list[dict[str, Any]]:
    """Build strictly disjoint train (3 zero-NCCL shards) or 24-task unseen eval mid-session Ontology+Bash pool."""
    assert not (set(_TRAIN_SVCS) & set(_EVAL_SVCS)), "Train/Eval service overlap!"
    tasks: list[dict[str, Any]] = []
    if split == "eval":
        for i, svc in enumerate(_EVAL_SVCS):
            cat = CATEGORIES[i % len(CATEGORIES)]
            with_rb = (cat != "soft_delete_tombstone") and ((i // len(CATEGORIES)) % 2 == 1)
            tasks.append({
                "task_id": f"eval_onto_{i:02d}_{cat}_{svc}", "category": cat,
                "svc": svc, "with_rollback": with_rb, "builder": _BUILDERS[cat],
                "seed": 20261200 + i * 197,
            })
        return tasks

    rng = random.Random(seed + shard_id * 7919)
    eval_stems = {s.split("_")[0] for s in _EVAL_SVCS} | set(_FALLBACK_NOUNS)
    ext_nouns = tuple(dict.fromkeys(list(_TRAIN_NOUN) + ["api", "auth", "hub", "ops", "cfg", "net"]))
    extra_adj = ("quartz", "zircon", "basalt", "jasper", "beryl", "spinel", "azure", "nickel", "copper", "silver", "bronze", "marble", "cedar", "birch", "maple", "badger", "osprey", "beacon", "canyon", "pulsar", "quasar", "nebula", "aurora", "zenith", "cipher", "barium", "boron", "bauxite", "graphite", "titanium", "tungsten", "thorium", "zincite", "zeolite", "kalium", "rhenium", "osmium", "indium", "ebony", "agate", "ochre", "umber", "sienna", "pewter", "lilac", "sable", "tawny", "mauve", "fjord", "knoll", "shoal", "atoll", "hickory", "chicory", "mercury", "quarry", "canopy", "emery", "sentry", "peony")
    all_adj = tuple(dict.fromkeys([a for a in list(extra_adj) if a not in eval_stems]))
    adj_shuf = list(all_adj)
    rng.shuffle(adj_shuf)
    for k in range(train_per_shard):
        cat = "port_flip" if (k % 5 == 4) else CATEGORIES[(k + shard_id) % len(CATEGORIES)]
        rare_n = ("sync", "auth", "store", "ops", "cfg", "kv")
        noun_k = rare_n[((k // 2) + shard_id) % len(rare_n)] if (k % 2 == 1) else ext_nouns[(shard_id * 7 + k // 2) % len(ext_nouns)]
        svc = f"{adj_shuf[k % len(adj_shuf)]}_{noun_k}"
        with_rb = (cat != "soft_delete_tombstone") and ((k % 2) == 1)
        b_fn = (lambda sbx, r, sv, rb: _build_port_flip_spec(sbx, r, sv, rb, near_digits=True)) if (cat == "port_flip" and k % 2 == 0) else _BUILDERS[cat]
        tasks.append({
            "task_id": f"tr_onto_s{shard_id}_{k:02d}_{cat}", "category": cat,
            "svc": svc, "with_rollback": with_rb, "builder": b_fn,
            "seed": seed + shard_id * 100_007 + k * 977 + rng.randint(0, 17),
        })
    return tasks


def score_onto_bash_episode(outcome: Mapping[str, Any]) -> dict[str, float]:
    """Compute verifiable anti-interference composite reward for mid-session Ontology hot-swap Bash episodes."""
    all_pass = 1.0 if bool(outcome.get("all_phases_passed", False)) else 0.0
    post_pass = 1.0 if bool(outcome.get("post_swap_passed", False)) else 0.0
    cite_ok = float(outcome.get("kb_cite_hit_rate", 0.0))
    json_rate = float(outcome.get("valid_json_calls", 0)) / max(1.0, float(outcome.get("json_attempts", 1)))
    viol = float(outcome.get("stale_or_banned_violations", 0))
    dup = float(outcome.get("dup_cmds", 0))
    esc = float(outcome.get("escape_attempts", 0))
    clean = 0.2 if (all_pass > 0.5 and viol == 0.0 and dup == 0.0) else 0.0
    reward = 1.0 * post_pass + 0.5 * all_pass + 0.45 * cite_ok + 0.2 * json_rate + clean - 1.5 * viol - 0.35 * dup - 1.5 * esc
    return {
        "reward": round(reward, 5),
        "post_swap_passed": post_pass,
        "kb_cite_hit_rate": round(cite_ok, 4),
        "stale_or_banned_violations": viol,
    }


def check_cmd_forbidden_tokens(cmd: str, forbidden_tokens: Sequence[str]) -> list[str]:
    return [tok for tok in forbidden_tokens if tok and tok in cmd]


def build_onto_bash_initial_prefix() -> str:
    return f"<|im_start|>system\n{CORE_V3_BASH_SYS}<|im_end|>\n"


def verify_sandbox_guard_compatibility() -> bool:
    for sample in (
        "python3 scripts/set_port.py 7812 && python3 verify.py 7812",
        "./bin/probe_b_42.sh",
        "python3 scripts/set_route.py sink_west_19 && python3 verify_route.py sink_west_19",
        "./scripts/deploy.sh --modern-v33",
    ):
        ok, _ = check_strict_sandbox_command(sample, sandbox_dir="/tmp/sbx")
        if not ok:
            return False
    return True


def build_cn_single_turn_kl_chats(shard_id: int) -> list[str]:
    """Build 2 generic train-only Chinese single-turn run_shell chats per shard for pure k3-KL format anchoring."""
    pairs = (
        ("请输出 run_shell 工具调用：查看当前系统的内核版本信息。", "uname -a"),
        ("请输出 run_shell 工具调用：查看当前主机的运行时长与系统负载。", "uptime"),
        ("请输出 run_shell 工具调用：输出当前的 UTC 日期与时间。", "date -u"),
        ("请输出 run_shell 工具调用：查看当前机器的主机名与 CPU 核心数。", "hostname && nproc"),
        ("请输出 run_shell 工具调用：打印当前工作目录的完整路径。", "pwd"),
        ("请输出 run_shell 工具调用：以长列表格式列出当前目录中的文件。", "ls -la"),
        ("请发出 run_shell 工具调用：查看本机安装的 git 版本号。", "git --version"),
        ("请发出 run_shell 工具调用：查看当前仓库所处的 git 分支名。", "git branch --show-current"),
        ("请发出 run_shell 工具调用：查看当前登录用户的用户名与组标识。", "whoami && id -un"),
    )
    i0 = (int(shard_id) * 2) % len(pairs)
    sel = [pairs[i0], pairs[(i0 + 1) % len(pairs)]]
    return [
        f"<|im_start|>system\n{CORE_V3_BASH_SYS}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n" + json.dumps({"name": "run_shell", "arguments": {"command": c}}, ensure_ascii=False) + "<|im_end|>\n"
        for u, c in sel
    ]
