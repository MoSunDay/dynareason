"""Pure-functional ops/config/archive/symlink/topology/ontology sandbox Bash scenarios (11 templates, 0 class)."""

from __future__ import annotations

import hashlib
import json
import random
import tarfile
from pathlib import Path
from typing import Any

from dynareason_v2.data_pipeline.bash_scenarios_core import ScenarioBuilder, ScenarioSpec, _mk


def _sc_11_nginx_upstream_fix(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    p_old, p_new = rng.randint(5000, 5500), rng.randint(8100, 8999)
    (sbx / "nginx.conf").write_text(f"upstream {tag}_pool {{ server 127.0.0.1:{p_old}; }}\n", encoding="utf-8")
    return _mk(
        "nginx_conf_upstream_audit",
        f"将 nginx.conf 中 {tag}_pool 上游端口从旧值切换为本体最新端口 {p_new} 并校验。",
        [
            ("cat nginx.conf", True),
            (f"grep -q '127.0.0.1:{p_new}' nginx.conf", False),
            (f"sed -i 's/127\\.0\\.0\\.1:{p_old}/127.0.0.1:{p_new}/' nginx.conf", True),
            (f"grep -n '127.0.0.1:{p_new}' nginx.conf && echo NGINX_OK", True),
        ],
        f"已将 nginx.conf 上游端口切换至 {p_new}（NGINX_OK）。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_12_systemd_unit_lint(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    (sbx / f"{tag}.service").write_text(f"[Unit]\nDescription={tag}\n[Service]\nRestart=no\n", encoding="utf-8")
    (sbx / "lint.py").write_text(
        f"s=open('{tag}.service').read()\nassert 'ExecStart=' in s and 'Restart=always' in s\nprint('UNIT_OK')\n",
        encoding="utf-8",
    )
    return _mk(
        "systemd_unit_lint",
        f"Lint and repair {tag}.service so it has Restart=always and ExecStart=/usr/bin/true.",
        [
            (f"cat {tag}.service", True),
            ("python3 lint.py", False),
            (f"printf '[Unit]\\nDescription={tag}\\n[Service]\\nExecStart=/usr/bin/true\\nRestart=always\\n' > {tag}.service", True),
            ("python3 lint.py", True),
        ],
        f"Repaired {tag}.service with ExecStart and Restart=always (UNIT_OK). <kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_13_jsonl_corrupt_repair(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    (sbx / "data.jsonl").write_text('{"id":1,"k":"ok"}\n{BROKEN_JSON\n{"id":2,"k":"ok"}\n', encoding="utf-8")
    fix_cmd = (
        "python3 -c \"import json\nout=[]\n"
        "for l in open('data.jsonl'):\n  try: json.loads(l); out.append(l)\n  except Exception: pass\n"
        "open('clean.jsonl','w').writelines(out)\""
    )
    return _mk(
        "jsonl_corrupt_line_repair",
        f"检测 data.jsonl 中的损坏行，清理后输出 clean.jsonl 并验证 100% 合法 JSONL。",
        [
            ("nl -ba data.jsonl", True),
            ("python3 -c \"import json; [json.loads(l) for l in open('data.jsonl')]\"", False),
            (fix_cmd, True),
            ("python3 -c \"import json; xs=[json.loads(l) for l in open('clean.jsonl')]; assert len(xs)==2; print('JSONL_OK', len(xs))\"", True),
        ],
        f"已剔除损坏行并产出 2 条有效记录的 clean.jsonl（JSONL_OK）。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_14_makefile_build_fix(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    (sbx / "build.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\necho ok > dist/out.txt\n", encoding="utf-8")
    return _mk(
        "makefile_target_repair",
        f"Fix build.sh for {tag} so it creates dist/ before writing dist/out.txt and verify artifact.",
        [
            ("bash build.sh", False),
            ("cat build.sh", True),
            (f"printf '#!/usr/bin/env bash\\nset -euo pipefail\\nmkdir -p dist\\necho \"{tag}_BUILT\" > dist/out.txt\\n' > build.sh", True),
            ("bash build.sh && cat dist/out.txt", True),
        ],
        f"Added mkdir -p dist in build.sh; dist/out.txt verified as {tag}_BUILT. <kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_15_toml_pyproject_fix(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    (sbx / "pyproject.toml").write_text(f'[project]\nname = "{tag}"\nversion = "0.0.0"\n', encoding="utf-8")
    return _mk(
        "toml_pyproject_dep_fix",
        f"检查 pyproject.toml 版本与 requires-python 字段，更新为 1.2.0 与 >=3.11 并通过 tomllib 校验。",
        [
            ("cat pyproject.toml", True),
            ("python3 -c \"import tomllib; d=tomllib.load(open('pyproject.toml','rb'))['project']; assert d['version']=='1.2.0' and 'requires-python' in d\"", False),
            (f"printf '[project]\\nname = \"{tag}\"\\nversion = \"1.2.0\"\\nrequires-python = \">=3.11\"\\n' > pyproject.toml", True),
            ("python3 -c \"import tomllib; d=tomllib.load(open('pyproject.toml','rb'))['project']; assert d['version']=='1.2.0'; print('TOML_OK')\"", True),
        ],
        f"已更新 pyproject.toml（version=1.2.0, requires-python>=3.11），TOML_OK。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_16_disk_tmp_cleanup(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    (sbx / "cache").mkdir(parents=True, exist_ok=True)
    (sbx / "cache" / "keep.dat").write_text("KEEP_ME\n", encoding="utf-8")
    (sbx / "cache" / "stale_1.tmp").write_bytes(b"0" * 4096)
    (sbx / "cache" / "stale_2.tmp").write_bytes(b"0" * 4096)
    return _mk(
        "disk_du_large_file_cleanup",
        f"Inspect cache/ disk usage for {tag}, delete only *.tmp files, and verify keep.dat remains intact.",
        [
            ("du -ab cache/ | sort -nr", True),
            ("find cache/ -name '*.tmp' -delete", True),
            ("ls -la cache/ && grep -q 'KEEP_ME' cache/keep.dat && echo CLEAN_OK", True),
        ],
        f"Removed stale *.tmp files in cache/ while preserving keep.dat (CLEAN_OK). <kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_17_symlink_repair(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    (sbx / "rel_v2").mkdir(parents=True, exist_ok=True)
    (sbx / "rel_v2" / "payload.txt").write_text(f"V2_{tag}\n", encoding="utf-8")
    (sbx / "current").symlink_to("rel_v1_missing")
    return _mk(
        "symlink_broken_repair",
        f"修复损坏的符号链接 current 使其原子指向 rel_v2 并验证 payload.txt。",
        [
            ("ls -la current && test -e current/payload.txt", False),
            ("ls -la", True),
            ("ln -sfn rel_v2 current", True),
            ("readlink current && cat current/payload.txt", True),
        ],
        f"已将 current 原子重定向至 rel_v2，读取到 V2_{tag}。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_18_tar_archive_verify(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    src_f = sbx / "hello.txt"
    payload = f"ARCHIVE_{tag}_{rng.randint(100, 999)}\n"
    src_f.write_text(payload, encoding="utf-8")
    sha = hashlib.sha256(payload.encode()).hexdigest()
    with tarfile.open(sbx / "pkg.tar.gz", "w:gz") as tf:
        tf.add(src_f, arcname="hello.txt")
    src_f.unlink()
    (sbx / "expected.sha256").write_text(f"{sha}  stage/hello.txt\n", encoding="utf-8")
    return _mk(
        "tar_archive_verify_extract",
        f"List pkg.tar.gz, extract into stage/, and verify SHA-256 against expected.sha256.",
        [
            ("tar -tzf pkg.tar.gz", True),
            ("mkdir -p stage && tar -xzf pkg.tar.gz -C stage", True),
            ("sha256sum -c expected.sha256", True),
        ],
        f"Extracted pkg.tar.gz to stage/ and passed sha256sum -c verification. <kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_19_cron_validator(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    (sbx / "jobs.cron").write_text("99 * * * * /usr/bin/true\n", encoding="utf-8")
    (sbx / "chk_cron.py").write_text(
        "m=int(open('jobs.cron').read().split()[0]); assert 0<=m<=59, 'bad_minute'; print('CRON_OK')\n",
        encoding="utf-8",
    )
    return _mk(
        "cron_schedule_validator",
        f"校验并修复 jobs.cron 中的非法分钟字段（改为每小时第 15 分钟），确保 chk_cron.py 通过。",
        [
            ("cat jobs.cron", True),
            ("python3 chk_cron.py", False),
            ("sed -i 's/^99 /15 /' jobs.cron", True),
            ("python3 chk_cron.py", True),
        ],
        f"已将 jobs.cron 分钟字段由 99 修正为 15（CRON_OK）。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_20_port_topology_fix(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    p_dup, p_free = rng.randint(6100, 6400), rng.randint(6500, 6900)
    (sbx / "topo.json").write_text(json.dumps({"a": p_dup, "b": p_dup, "c": p_dup + 1}, indent=2) + "\n", encoding="utf-8")
    (sbx / "chk_topo.py").write_text(
        "import json; d=json.load(open('topo.json')); vs=list(d.values()); assert len(vs)==len(set(vs)), 'port_collision'; print('TOPO_OK')\n",
        encoding="utf-8",
    )
    return _mk(
        "port_conflict_topology_fix",
        f"Detect duplicate port collision in topo.json for {tag}, reassign service b to {p_free}, and pass chk_topo.py.",
        [
            ("cat topo.json", True),
            ("python3 chk_topo.py", False),
            (f"python3 -c \"import json; d=json.load(open('topo.json')); d['b']={p_free}; open('topo.json','w').write(json.dumps(d, indent=2)+'\\n')\"", True),
            ("cat topo.json && python3 chk_topo.py", True),
        ],
        f"Resolved port collision by moving service b to {p_free} (TOPO_OK). <kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_21_ontology_multihop_audit(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    p_live = rng.randint(9100, 9600)
    onto = {
        "entities": [
            {"id": f"{tag}_old", "deleted": True, "port": 1111},
            {"id": f"{tag}_new", "deleted": False, "port": p_live},
        ],
        "route_target": f"{tag}_old",
        "target_port": 1111,
    }
    (sbx / "ontology_snap.json").write_text(json.dumps(onto, indent=2) + "\n", encoding="utf-8")
    (sbx / "verify_onto.py").write_text(
        "import json; d=json.load(open('ontology_snap.json'))\n"
        "live={e['id']:e['port'] for e in d['entities'] if not e['deleted']}\n"
        "assert d['route_target'] in live and d['target_port']==live[d['route_target']], 'stale_ref'\n"
        "print('ONTO_AUDIT_OK', d['route_target'], d['target_port'])\n",
        encoding="utf-8",
    )
    return _mk(
        "ontology_multi_hop_cli_audit",
        f"多跳本体审计（{tag}）：检查 ontology_snap.json 中指向已软删实体的 route_target，切到活跃实体 {tag}_new 及其端口 {p_live} 并验收。",
        [
            ("cat ontology_snap.json", True),
            ("python3 verify_onto.py", False),
            ("python3 -c \"import json; d=json.load(open('ontology_snap.json')); print([e for e in d['entities'] if not e['deleted']])\"", True),
            (f"python3 -c \"import json; d=json.load(open('ontology_snap.json')); d['route_target']='{tag}_new'; d['target_port']={p_live}; open('ontology_snap.json','w').write(json.dumps(d, indent=2)+'\\n')\"", True),
            ("python3 verify_onto.py", True),
        ],
        f"已将软删目标迁移至活跃实体 {tag}_new（端口 {p_live}），verify_onto.py 返回 ONTO_AUDIT_OK。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


OPS_BASH_SCENARIOS: tuple[tuple[str, ScenarioBuilder], ...] = (
    ("nginx_conf_upstream_audit", _sc_11_nginx_upstream_fix),
    ("systemd_unit_lint", _sc_12_systemd_unit_lint),
    ("jsonl_corrupt_line_repair", _sc_13_jsonl_corrupt_repair),
    ("makefile_target_repair", _sc_14_makefile_build_fix),
    ("toml_pyproject_dep_fix", _sc_15_toml_pyproject_fix),
    ("disk_du_large_file_cleanup", _sc_16_disk_tmp_cleanup),
    ("symlink_broken_repair", _sc_17_symlink_repair),
    ("tar_archive_verify_extract", _sc_18_tar_archive_verify),
    ("cron_schedule_validator", _sc_19_cron_validator),
    ("port_conflict_topology_fix", _sc_20_port_topology_fix),
    ("ontology_multi_hop_cli_audit", _sc_21_ontology_multihop_audit),
)
