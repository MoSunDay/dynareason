"""Pure-functional core Linux/Python/Git/Multi-Bug sandbox Bash scenarios (10 templates, 3-15 turns, 0 class)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Callable

ScenarioSpec = dict[str, Any]
ScenarioBuilder = Callable[[Path, random.Random, str], ScenarioSpec]


def _mk(name: str, user: str, steps: list[tuple[str, bool]], final: str, cite: str | None = None) -> ScenarioSpec:
    return {"template": name, "user": user, "steps": steps, "final_answer": final, "cite": cite}


def _sc_01_py_syntax_fix(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    a, b = rng.randint(4, 19), rng.randint(3, 14)
    (sbx / "app.py").write_text(f"def calc(x, y):\n    return x * y + {a}\n", encoding="utf-8")
    (sbx / "check.py").write_text(
        f"from app import calc\nassert calc({b}, 2) == {b * 2 + a + 1}, 'mismatch'\nprint('CHECK_OK')\n",
        encoding="utf-8",
    )
    return _mk(
        "py_syntax_and_unit_fix",
        f"任务 {tag}：运行 check.py 排查计算偏差，修复 app.py 使其通过验证。",
        [
            ("ls -la", True),
            ("python3 check.py", False),
            ("cat app.py && cat check.py", True),
            (f"python3 -c \"from pathlib import Path; p=Path('app.py'); p.write_text(p.read_text().replace('+ {a}', '+ {a + 1}'))\"", True),
            ("python3 check.py", True),
        ],
        f"已修复 app.py 偏移量（+{a} -> +{a + 1}），check.py 返回 CHECK_OK。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_02_json_port_repair(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    bad_p, good_p = rng.randint(3100, 3900), rng.randint(7100, 8900)
    (sbx / "service.json").write_text(f'{{"service": "{tag}", "port": {bad_p},}}\n', encoding="utf-8")
    (sbx / "validate.py").write_text(
        f"import json; d=json.load(open('service.json')); assert d['port']=={good_p}; print('PORT_OK', d['port'])\n",
        encoding="utf-8",
    )
    return _mk(
        "json_config_port_repair",
        f"修复 service.json 语法错误并将 {tag} 监听端口更新为本体指定值 {good_p}。",
        [
            ("cat service.json", True),
            ("python3 validate.py", False),
            (f"python3 -c \"import json; open('service.json','w').write(json.dumps({{'service':'{tag}','port':{good_p}}}, indent=2)+'\\n')\"", True),
            ("python3 validate.py", True),
        ],
        f"已修复 service.json 尾逗号并将端口改为 {good_p}，校验返回 PORT_OK。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_03_env_kv_audit(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    workers = rng.randint(4, 12)
    (sbx / "runtime.env").write_text(f"APP_NAME={tag}\nWORKERS=0\nLOG_LEVEL=WARN\n", encoding="utf-8")
    (sbx / "verify_env.sh").write_text(
        f'#!/usr/bin/env bash\nset -euo pipefail\nsource ./runtime.env\n[[ "$WORKERS" -eq {workers} ]] && [[ "$LOG_LEVEL" == "INFO" ]] && echo ENV_OK\n',
        encoding="utf-8",
    )
    return _mk(
        "env_kv_config_audit",
        f"Audit runtime.env for {tag}, set WORKERS={workers} and LOG_LEVEL=INFO, then verify with verify_env.sh.",
        [
            ("cat runtime.env", True),
            ("bash verify_env.sh", False),
            (f"sed -i 's/^WORKERS=.*/WORKERS={workers}/; s/^LOG_LEVEL=.*/LOG_LEVEL=INFO/' runtime.env", True),
            ("bash verify_env.sh", True),
        ],
        f"Updated runtime.env (WORKERS={workers}, LOG_LEVEL=INFO); verify_env.sh exited 0 (ENV_OK). <kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_04_log_error_triage(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    n_err = rng.randint(3, 7)
    lines = [f"2026-12-19T10:00:0{i} INFO {tag} ok" for i in range(4)] + [
        f"2026-12-19T10:01:0{i} ERROR {tag} code=E503" for i in range(n_err)
    ]
    (sbx / "logs").mkdir(parents=True, exist_ok=True)
    (sbx / "logs" / "app.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return _mk(
        "log_error_triage_count",
        f"统计 logs/app.log 中 ERROR 数量并写入 triage.txt，确认计数为 {n_err}。",
        [
            ("ls -la logs/", True),
            ("grep -c 'ERROR' logs/app.log | tee triage.txt", True),
            (f"python3 -c \"assert int(open('triage.txt').read().strip())=={n_err}; print('TRIAGE_OK')\"", True),
        ],
        f"logs/app.log 共检出 {n_err} 条 E503 错误并已写入 triage.txt（TRIAGE_OK）。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_05_csv_schema_clean(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    (sbx / "raw.csv").write_text("id,name,val\n1,a,10\n2,b,BAD\n1,a,10\n3,c,30\n", encoding="utf-8")
    clean_cmd = (
        "python3 -c \"import csv; rows, seen = [], set()\n"
        "for r in csv.DictReader(open('raw.csv')):\n"
        "  if r['val'].isdigit() and r['id'] not in seen: seen.add(r['id']); rows.append(r)\n"
        "w=csv.DictWriter(open('clean.csv','w',newline=''),['id','name','val']); w.writeheader(); w.writerows(rows)\""
    )
    return _mk(
        "csv_schema_clean",
        f"Clean raw.csv for {tag}: remove non-numeric val rows and duplicate ids into clean.csv, then validate.",
        [
            ("cat raw.csv", True),
            ("python3 -c \"import csv; [int(r['val']) for r in csv.DictReader(open('raw.csv'))]\"", False),
            (clean_cmd, True),
            ("python3 -c \"import csv; r=list(csv.DictReader(open('clean.csv'))); assert len(r)==2 and sum(int(x['val']) for x in r)==40; print('CSV_OK')\"", True),
        ],
        f"Cleaned raw.csv into clean.csv (2 unique numeric rows, sum=40, CSV_OK). <kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_06_git_branch_fix(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    ver = rng.randint(2, 9)
    (sbx / "mod.py").write_text("VERSION = 1\n", encoding="utf-8")
    (sbx / "test_mod.py").write_text(f"from mod import VERSION\nassert VERSION == {ver}\nprint('GIT_OK')\n", encoding="utf-8")
    gcfg = "git -c user.name=bot -c user.email=bot@local"
    return _mk(
        "git_branch_commit_fix",
        f"在隔离仓库中初始化 git，修复 mod.py 版本为 {ver}，提交并通过 test_mod.py 验证。",
        [
            (f"git init -q && {gcfg} add . && {gcfg} commit -qm init", True),
            ("python3 test_mod.py", False),
            (f"printf 'VERSION = {ver}\\n' > mod.py", True),
            ("git diff mod.py", True),
            ("python3 test_mod.py", True),
            (f"{gcfg} commit -qam 'fix version' && git status --short", True),
        ],
        f"已将 mod.py 升级至 VERSION={ver} 并提交到 git，test_mod.py 返回 GIT_OK。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_07_git_regression_diff(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    k = rng.randint(3, 11)
    (sbx / "calc.py").write_text(f"def step(n): return n + {k}\n", encoding="utf-8")
    (sbx / "t.py").write_text(f"from calc import step\nassert step(5) == {5 + k}\nprint('REG_OK')\n", encoding="utf-8")
    gcfg = "git -c user.name=bot -c user.email=bot@local"
    return _mk(
        "git_revert_regression",
        f"Inspect git history for {tag}, catch the injected regression in calc.py, restore behavior, and pass t.py.",
        [
            (f"git init -q && {gcfg} add . && {gcfg} commit -qm good", True),
            (f"printf 'def step(n): return n - {k}\\n' > calc.py && {gcfg} commit -qam bad", True),
            ("python3 t.py", False),
            ("git log --oneline -n 2 && git diff HEAD~1 HEAD", True),
            (f"printf 'def step(n): return n + {k}\\n' > calc.py", True),
            (f"python3 t.py && {gcfg} commit -qam restore", True),
        ],
        f"Identified regression via git diff HEAD~1, restored calc.py (+{k}), and verified REG_OK. <kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_08_multi_bug_service(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    p_ok, lim = rng.randint(8100, 8800), rng.randint(20, 60)
    (sbx / "cfg.json").write_text(json.dumps({"port": p_ok - 10, "limit": lim + 5}), encoding="utf-8")
    (sbx / "math_ops.py").write_text("def clamp(v, hi): return v\n", encoding="utf-8")
    (sbx / "router.py").write_text("def route(k): return 'bad'\n", encoding="utf-8")
    (sbx / "suite.py").write_text(
        f"import json\nfrom math_ops import clamp\nfrom router import route\n"
        f"c=json.load(open('cfg.json'))\nassert c['port']=={p_ok}, 'bug1_port'\n"
        f"assert clamp(999, {lim})=={lim}, 'bug2_clamp'\nassert route('{tag}')=='dom_{tag}', 'bug3_route'\nprint('SUITE_PASS')\n",
        encoding="utf-8",
    )
    return _mk(
        "multi_bug_service_repair",
        f"排查并修复 {tag} 服务中的 3 处连续缺陷（cfg.json 端口、math_ops.clamp、router.route），直到 suite.py 输出 SUITE_PASS。",
        [
            ("ls -la", True),
            ("python3 suite.py", False),
            ("cat cfg.json", True),
            (f"python3 -c \"import json; d=json.load(open('cfg.json')); d['port']={p_ok}; open('cfg.json','w').write(json.dumps(d))\"", True),
            ("python3 suite.py", False),
            ("cat math_ops.py", True),
            ("printf 'def clamp(v, hi): return min(v, hi)\\n' > math_ops.py", True),
            ("python3 suite.py", False),
            ("printf \"def route(k): return f'dom_{k}'\\n\" > router.py", True),
            ("python3 suite.py", True),
        ],
        f"按序定位并修复 3 处缺陷（端口 {p_ok}、clamp 上限、dom_{tag} 路由），suite.py 全部通过（SUITE_PASS）。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_09_deep_15turn_pipeline(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    port = rng.randint(5200, 5999)
    for sub in ("bin", "conf", "data"):
        (sbx / sub).mkdir(parents=True, exist_ok=True)
    (sbx / "conf" / "pipe.json").write_text(json.dumps({"name": tag, "port": 1, "mode": "draft"}), encoding="utf-8")
    (sbx / "data" / "items.txt").write_text("beta\nalpha\nbeta\ngamma\n", encoding="utf-8")
    (sbx / "bin" / "run.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\necho BAD_SCRIPT\nexit 1\n", encoding="utf-8")
    (sbx / "stage2.py").write_text("def fmt(xs): return ','.join(xs)\n", encoding="utf-8")
    (sbx / "e2e_check.py").write_text(
        f"import json, os, subprocess\nfrom pathlib import Path\nfrom stage2 import fmt\n"
        f"c=json.load(open('conf/pipe.json'))\nassert c['port']=={port} and c['mode']=='prod', 'e1_cfg'\n"
        f"assert os.access('bin/run.sh', os.X_OK), 'e2_chmod'\n"
        f"out=subprocess.check_output(['./bin/run.sh'], text=True).strip()\nassert out=='RUN_OK', 'e3_run'\n"
        f"rows=[x.strip() for x in open('data/sorted.txt') if x.strip()]\nassert fmt(rows)=='alpha|beta|gamma', 'e4_fmt'\n"
        f"assert Path('manifest.sha256').exists(), 'e5_sha'\nprint('PIPELINE_15T_PASS')\n",
        encoding="utf-8",
    )
    return _mk(
        "deep_pipeline_debug_15t",
        f"深度多步排障任务（{tag}）：逐阶段修复 conf/pipe.json、bin/run.sh 权限与输出、data/sorted.txt 去重排序、stage2.py 分隔符并生成 manifest.sha256。",
        [
            ("find . -maxdepth 2 -type f | sort", True),
            ("python3 e2e_check.py", False),
            ("cat conf/pipe.json", True),
            (f"python3 -c \"import json; open('conf/pipe.json','w').write(json.dumps({{'name':'{tag}','port':{port},'mode':'prod'}}))\"", True),
            ("python3 e2e_check.py", False),
            ("ls -l bin/run.sh && cat bin/run.sh", True),
            ("chmod +x bin/run.sh", True),
            ("python3 e2e_check.py", False),
            ("printf '#!/usr/bin/env bash\\nset -euo pipefail\\necho RUN_OK\\n' > bin/run.sh", True),
            ("python3 e2e_check.py", False),
            ("sort -u data/items.txt > data/sorted.txt && cat data/sorted.txt", True),
            ("cat stage2.py", True),
            ("printf \"def fmt(xs): return '|'.join(xs)\\n\" > stage2.py", True),
            ("sha256sum conf/pipe.json data/sorted.txt > manifest.sha256", True),
            ("python3 e2e_check.py", True),
        ],
        f"历经 15 步完成全链路 5 项缺陷修复与校验摘要生成，e2e_check.py 输出 PIPELINE_15T_PASS。<kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


def _sc_10_shell_set_e_fix(sbx: Path, rng: random.Random, tag: str) -> ScenarioSpec:
    (sbx / "deploy.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\necho $MISSING_VAR\n", encoding="utf-8")
    return _mk(
        "shell_script_set_e_fix",
        f"Fix unbound variable failure in deploy.sh for {tag}, mark executable, and run syntax + live check.",
        [
            ("bash -n deploy.sh && bash deploy.sh", False),
            ("cat deploy.sh", True),
            (f"printf '#!/usr/bin/env bash\\nset -euo pipefail\\nTARGET=\"${{TARGET:-{tag}}}\"\\necho \"DEPLOY_OK:$TARGET\"\\n' > deploy.sh && chmod +x deploy.sh", True),
            ("bash -n deploy.sh && ./deploy.sh", True),
        ],
        f"Fixed unbound variable with default {tag}, set +x, and verified DEPLOY_OK:{tag}. <kb_cite>dom_{tag}</kb_cite>",
        f"dom_{tag}",
    )


CORE_BASH_SCENARIOS: tuple[tuple[str, ScenarioBuilder], ...] = (
    ("py_syntax_and_unit_fix", _sc_01_py_syntax_fix),
    ("json_config_port_repair", _sc_02_json_port_repair),
    ("env_kv_config_audit", _sc_03_env_kv_audit),
    ("log_error_triage_count", _sc_04_log_error_triage),
    ("csv_schema_clean", _sc_05_csv_schema_clean),
    ("git_branch_commit_fix", _sc_06_git_branch_fix),
    ("git_revert_regression", _sc_07_git_regression_diff),
    ("multi_bug_service_repair", _sc_08_multi_bug_service),
    ("deep_pipeline_debug_15t", _sc_09_deep_15turn_pipeline),
    ("shell_script_set_e_fix", _sc_10_shell_set_e_fix),
)
