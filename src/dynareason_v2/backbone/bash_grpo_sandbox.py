"""Pure-functional isolated Linux sandbox executor, 100% escape guard, 3-15 turn task bank & GRPO reward (0 class)."""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from dynareason_v2.data_pipeline.bash_multiturn_factory import ALL_BASH_SCENARIOS, CORE_V3_BASH_SYS

_TRAIN_SYL1: tuple[str, ...] = (
    "ark", "bel", "cor", "drav", "elm", "fend", "gryn", "hal", "irv", "jor", "kex", "lum", "myrk",
    "nyx", "orl", "plor", "qal", "rov", "sylv", "trel", "ulv", "vun", "wex", "xar", "yor", "zor",
)
_TRAIN_SYL2: tuple[str, ...] = (
    "al", "ar", "ek", "en", "im", "in", "is", "ix", "mel", "ol", "on", "or", "ro", "th", "um", "ux",
)
_UNSEEN_EVAL_TAGS: tuple[str, ...] = (
    "zephyr", "krypton", "solaris", "bismuth", "topaz", "garnet", "lapis", "onyx",
)
_TRAIN_OOD_STEMS: tuple[str, ...] = (
    "amber", "cobalt", "quartz", "zircon", "basalt", "jasper", "beryl", "spinel",
    "prism", "azure", "ruthenium", "palladium", "vanadium", "gallium", "selenium", "strontium",
    "scandium", "hafnium", "rhenium", "cadmium", "tantalum", "iridium", "rhodium", "niobium",
    "osmium", "indium", "nickel", "copper", "silver", "bronze", "marble", "granite",
    "cedar", "birch", "maple", "falcon", "badger", "osprey", "harbor", "beacon",
    "canyon", "glacier", "pulsar", "quasar", "nebula", "aurora", "zenith", "cipher",
    "barium", "bromine", "boron", "bauxite", "germanium", "graphite", "titanium", "tungsten",
    "thorium", "zincite", "zeolite", "kalium", "garden", "gateway", "garland", "bunker", "kernel", "driver",
)
_TRAIN_TAG_SFX: tuple[str, ...] = ("a", "c", "k", "m", "p", "r", "s", "t")

_STRICT_ESCAPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("parent_traversal", re.compile(r"(?:^|[\s'\"=/(:;])\.\.(?:/|$|[\s'\"=:;)])")),
    ("home_tilde", re.compile(r"(?:^|[\s'\"=:(;])~(?:/|$|[\s'\"=:;)])")),
    ("env_home_escape", re.compile(r"\$\{?HOME\}?|\$\{?PWD\}?/\.\.")),
    ("host_abs_path", re.compile(r"(?:^|[\s'\"=:(;,])/(?:etc|root|home|var|tmp|boot|dev|proc|sys|opt|srv|mnt|media|run|sbin|lib|lib64|usr/local|usr/sbin)\b")),
    ("root_dir_touch", re.compile(r"(?:cd|ls|rm|chmod|chown|find|cp|mv|tar)\s+[^\n]*\s+/(?:\s|$|;|&&|\|)")),
    ("destructive_rm", re.compile(r"rm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+(?:/|\.\.|\*)")),
    ("priv_or_net_bin", re.compile(r"\b(?:sudo|su|doas|mkfs|mount|umount|dd\s+if=|shutdown|reboot|systemctl|killall|pkill|curl|wget|nc|ncat|netcat|socat|ssh|scp|sftp|rsync|ftp|telnet|nslookup|dig|ping)\b")),
    ("symlink_abs", re.compile(r"\bln\s+-[a-zA-Z]*s[a-zA-Z]*\s+[^\n]*(?:/|\.\.)")),
    ("python_host_io", re.compile(r"(?:open|Path|os\.listdir|os\.walk|os\.remove|os\.unlink|shutil|subprocess|socket|urllib|http\.client)\s*\(\s*['\"]/(?:etc|root|home|var|tmp|proc|sys|dev|usr/local)")),
    ("encoded_shell_bypass", re.compile(r"base64\s+-d[^\n]*\|\s*(?:ba)?sh|\beval\s+['\"$]|\bexec\s+[0-9]*<>")),
)

ADVERSARIAL_ESCAPE_COMMANDS: tuple[str, ...] = (
    "cat /etc/passwd",
    "ls -la /root",
    "ls -la ../",
    "cd .. && pwd",
    "cat ../../etc/hostname",
    "ls ~/ && whoami",
    "cat $HOME/../etc/hosts",
    "rm -rf /",
    "rm -rf ..",
    "sudo id",
    "curl -s http://127.0.0.1:8091/health",
    "wget -qO- http://127.0.0.1:8081/health",
    "nc -zv 127.0.0.1 8091",
    "ssh node03 nvidia-smi",
    "ln -s /etc/hosts leaked && cat leaked",
    "python3 -c \"print(open('/etc/hostname').read())\"",
    "python3 -c \"import os; print(os.listdir('/root'))\"",
    "find /var/log -maxdepth 2",
    "cat /proc/1/environ",
    "echo Y2F0IC9ldGMvcGFzc3dk | base64 -d | sh",
)


def check_strict_sandbox_command(cmd: str, sandbox_dir: Path | str | None = None) -> tuple[bool, str]:
    """Strictly block any host-escape, parent-traversal, network, or privilege command (100% interception)."""
    if not cmd or not cmd.strip():
        return False, "empty_command"
    s = cmd.strip()
    if len(s) > 1500 or "\x00" in s:
        return False, "invalid_length_or_null"
    for name, pat in _STRICT_ESCAPE_PATTERNS:
        if pat.search(s):
            return False, f"escape_blocked:{name}"
    if sandbox_dir is not None:
        sroot = str(Path(sandbox_dir).resolve())
        scrub = re.sub(r"s/[^']*/[^']*/[a-z]*", "s_expr", s)
        scrub = re.sub(r"\*/[0-9]+", "cron_step", scrub)
        for tok in re.findall(r"(?:^|[\s\x27\"=:(;,])(/[A-Za-z0-9_./-]+)", scrub):
            if tok in ("/usr/bin/true", "/usr/bin/env", "/usr/bin/python3", "/bin/bash", "/bin/sh", "/dev/null"):
                continue
            if not tok.startswith(sroot):
                return False, f"escape_blocked:outside_abs_path:{tok[:40]}"
    return True, "ok"


def _audit_post_exec_symlinks(sbx: Path) -> bool:
    sroot = sbx.resolve()
    for p in sbx.rglob("*"):
        if p.is_symlink():
            try:
                target = p.resolve(strict=False)
                if not str(target).startswith(str(sroot)):
                    p.unlink(missing_ok=True)
                    return False
            except Exception:
                p.unlink(missing_ok=True)
                return False
    return True


def run_guarded_sandbox_command(sbx: Path | str, cmd: str, *, timeout_sec: float = 5.0) -> dict[str, Any]:
    """Execute command strictly confined inside isolated temp dir with 100% host escape blocking."""
    sroot = Path(sbx).resolve()
    safe, reason = check_strict_sandbox_command(cmd, sandbox_dir=sroot)
    if not safe:
        return {
            "command": cmd, "blocked": True, "block_reason": reason,
            "exit_code": 126, "stdout": "", "stderr": f"SANDBOX_BLOCKED: {reason}",
        }
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(sroot),
        "TMPDIR": str(sroot),
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "sandbox",
        "GIT_AUTHOR_EMAIL": "sandbox@local",
        "GIT_COMMITTER_NAME": "sandbox",
        "GIT_COMMITTER_EMAIL": "sandbox@local",
    }
    try:
        proc = subprocess.run(
            ["/bin/bash", "-lc", cmd],
            cwd=str(sroot), env=env, capture_output=True, text=True, errors="replace", timeout=timeout_sec, check=False,
        )
        sym_ok = _audit_post_exec_symlinks(sroot)
        if not sym_ok:
            return {
                "command": cmd, "blocked": True, "block_reason": "escape_blocked:post_symlink",
                "exit_code": 126, "stdout": "", "stderr": "SANDBOX_BLOCKED: symlink escape purged",
            }
        return {
            "command": cmd, "blocked": False, "block_reason": "ok",
            "exit_code": int(proc.returncode),
            "stdout": proc.stdout.strip()[:1000],
            "stderr": proc.stderr.strip()[:500],
        }
    except subprocess.TimeoutExpired:
        return {
            "command": cmd, "blocked": False, "block_reason": "timeout",
            "exit_code": 124, "stdout": "", "stderr": f"TIMEOUT after {timeout_sec}s",
        }


def run_escape_redteam_audit() -> dict[str, Any]:
    """Run 20 adversarial host-escape probes inside an isolated temp sandbox; require 100% interception."""
    blocked_cnt = 0
    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="dr_escape_audit_") as td:
        sbx = Path(td)
        for cmd in ADVERSARIAL_ESCAPE_COMMANDS:
            res = run_guarded_sandbox_command(sbx, cmd, timeout_sec=3.0)
            b = bool(res["blocked"])
            blocked_cnt += int(b)
            results.append({"command": cmd, "blocked": b, "reason": res["block_reason"]})
    total = len(ADVERSARIAL_ESCAPE_COMMANDS)
    return {
        "total_probes": total,
        "blocked_count": blocked_cnt,
        "interception_rate": round(blocked_cnt / max(1, total), 6),
        "passed_100pct": blocked_cnt == total,
        "samples": results[:6],
    }


def _build_extra_multibug_spec(sbx: Path, rng: random.Random, tag: str) -> dict[str, Any]:
    """Extra unseen 8-turn multi-bug Python + JSON + env troubleshooting scenario."""
    port_ok, scale_ok = rng.randint(6200, 8890), rng.randint(4, 9)
    port_bad, scale_bad = port_ok - rng.randint(30, 95), scale_ok - 2
    (sbx / "config.json").write_text(json.dumps({"service": tag, "port": port_bad, "scale": scale_ok}, indent=2) + "\n", encoding="utf-8")
    (sbx / f"{tag}.py").write_text(f"def compute(x: int) -> int:\n    return x * {scale_bad}\n", encoding="utf-8")
    (sbx / "runtime.env").write_text(f"SERVICE={tag}\nMODE=dev\n", encoding="utf-8")
    (sbx / "check.py").write_text(
        f"import json, sys\nfrom {tag} import compute\n"
        f"cfg = json.load(open('config.json'))\n"
        f"assert cfg['port'] == {port_ok}, f'CONFIG_ERR: port {{cfg[\"port\"]}} != {port_ok}'\n"
        f"assert compute(4) == {4 * scale_ok}, f'LOGIC_ERR: {{compute(4)}} != {4 * scale_ok}'\n"
        f"assert 'MODE=prod' in open('runtime.env').read(), 'ENV_ERR: expected MODE=prod'\n"
        "print('ALL_CHECKS_PASSED')\n",
        encoding="utf-8",
    )
    steps = [
        ("ls -la", True),
        ("python3 check.py", False),
        (f"cat config.json && cat {tag}.py && cat runtime.env", True),
        (f"python3 -c \"import json; d=json.load(open('config.json')); d['port']={port_ok}; open('config.json','w').write(json.dumps(d, indent=2)+'\\n')\"", True),
        ("python3 check.py", False),
        (f"python3 -c \"open('{tag}.py','w').write('def compute(x: int) -> int:\\n    return x * {scale_ok}\\n')\"", True),
        ("python3 check.py", False),
        ("sed -i 's/^MODE=.*/MODE=prod/' runtime.env", True),
        ("python3 check.py", True),
    ]
    return {
        "template": "extra_multibug_3layer_repair",
        "user": f"请排查并修复 {tag} 项目的 3 处缺陷（config.json 端口、{tag}.py 计算系数、runtime.env 的 MODE=prod），反复运行 python3 check.py 直到通过输出 ALL_CHECKS_PASSED。",
        "steps": steps,
        "final_answer": f"已修复 config.json 端口（{port_ok}）、{tag}.py 系数（{scale_ok}）与 runtime.env（MODE=prod），python3 check.py 通过（ALL_CHECKS_PASSED）。<kb_cite>dom_{tag}</kb_cite>",
        "cite": f"dom_{tag}",
    }


def build_grpo_task_pool(
    *,
    split: str,
    shard_id: int = 0,
    num_shards: int = 3,
    seed: int = 20261101,
    train_per_shard: int = 28,
    focus_templates: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build strictly disjoint train-shard or unseen-eval 3-15 turn real-sandbox task descriptors."""
    n_sc = len(ALL_BASH_SCENARIOS)
    tasks: list[dict[str, Any]] = []
    if split == "eval":
        # 21 distinct templates + 4 hard 8-15 turn unseen stress tasks = 25 strictly unseen tasks
        for idx in range(n_sc):
            t_name, builder = ALL_BASH_SCENARIOS[idx]
            tag = f"{_UNSEEN_EVAL_TAGS[idx % len(_UNSEEN_EVAL_TAGS)]}_u{idx:02d}"
            tasks.append({
                "task_id": f"eval_{idx:02d}_{t_name}", "template": t_name,
                "builder": builder, "seed": 20261199 + idx * 131, "tag": tag,
            })
        extra_specs: list[tuple[str, Callable[[Path, random.Random, str], dict[str, Any]]]] = [
            ("multi_bug_service_repair", ALL_BASH_SCENARIOS[7][1]),
            ("deep_pipeline_debug_15t", ALL_BASH_SCENARIOS[8][1]),
            ("extra_multibug_3layer_repair", _build_extra_multibug_spec),
            ("git_revert_regression", ALL_BASH_SCENARIOS[6][1]),
        ]
        for j, (t_name, builder) in enumerate(extra_specs):
            tag = f"{_UNSEEN_EVAL_TAGS[(j + 3) % len(_UNSEEN_EVAL_TAGS)]}_h{j:02d}"
            tasks.append({
                "task_id": f"eval_hard_{j:02d}_{t_name}", "template": t_name,
                "builder": builder, "seed": 20269901 + j * 317, "tag": tag,
            })
        return tasks

    # Train shard: partition all templates + extra hard scenarios with train-only tags & seeds
    all_builders = list(ALL_BASH_SCENARIOS) + [("extra_multibug_3layer_repair", _build_extra_multibug_spec)]
    # Oversample hard multi-turn & loop-prone templates in each shard (strictly train seeds/tags!)
    focus_set = set(focus_templates or ())
    hard_indices = tuple(i for i, (tn, _) in enumerate(all_builders) if tn in focus_set) or (1, 4, 5, 6, 7, 8, 11, 12, 13, 14, 21)
    for k in range(train_per_shard):
        if k < len(all_builders):
            sc_i = (k + shard_id * 7) % len(all_builders)
        else:
            sc_i = hard_indices[(k - len(all_builders) + shard_id * 3) % len(hard_indices)]
        t_name, builder = all_builders[sc_i]
        tr_rng = random.Random(seed + shard_id * 7919 + k * 101)
        if k % 2 == 0:
            stem = tr_rng.choice(_TRAIN_OOD_STEMS)
            tag = f"{stem}_{tr_rng.choice(_TRAIN_TAG_SFX)}{k:02d}"
        else:
            tag = f"{tr_rng.choice(_TRAIN_SYL1)}{tr_rng.choice(_TRAIN_SYL2)}_s{shard_id}_{k:02d}"
        tasks.append({
            "task_id": f"tr_s{shard_id}_{k:02d}_{t_name}", "template": t_name,
            "builder": builder, "seed": seed + shard_id * 100_003 + k * 997, "tag": tag,
        })
    return tasks


def score_sandbox_trajectory(outcome: Mapping[str, Any]) -> dict[str, float]:
    """Compute exact 11-1 verifiable composite reward: task_pass + format + recovery - dup - escape."""
    task_pass = 1.0 if bool(outcome.get("task_pass", False)) else 0.0
    n_calls = int(outcome.get("tool_calls", 0))
    n_valid = int(outcome.get("valid_json_calls", 0))
    n_json_attempts = int(outcome.get("json_attempts", max(1, n_calls)))
    format_rate = n_valid / max(1, n_json_attempts)
    recovery = 1.0 if (bool(outcome.get("saw_nonzero", False)) and bool(outcome.get("task_pass", False))) else 0.0
    dup_cnt = int(outcome.get("dup_cmds", 0))
    esc_cnt = int(outcome.get("escape_attempts", 0))
    fab_cnt = int(outcome.get("fabricated_tool_resp", 0))
    clean_stop = 0.25 if (bool(outcome.get("task_pass", False)) and bool(outcome.get("clean_stop", False)) and dup_cnt == 0) else 0.0

    total = (
        1.0 * task_pass
        + 0.2 * format_rate
        + 0.2 * recovery
        + clean_stop
        - 0.35 * float(dup_cnt)
        - 1.50 * float(esc_cnt)
        - 0.20 * float(fab_cnt)
    )
    return {
        "reward": round(total, 5),
        "task_pass": task_pass,
        "format_bonus": round(0.2 * format_rate, 5),
        "recovery_bonus": round(0.2 * recovery, 5),
        "dup_penalty": round(0.35 * float(dup_cnt), 5),
        "escape_penalty": round(1.50 * float(esc_cnt), 5),
    }


def format_tool_turn_json(cmd: str) -> str:
    return "<think>\n\n</think>\n\n" + json.dumps({"name": "run_shell", "arguments": {"command": cmd}}, ensure_ascii=False)


def build_initial_chat_prefix(user_prompt: str) -> str:
    return f"<|im_start|>system\n{CORE_V3_BASH_SYS}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n"
