"""Pure-functional isolated sandbox Linux terminal multi-turn Agentic trajectory synthesizer (0 class)."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

_FORBIDDEN_CMD_RE: tuple[re.Pattern[str], ...] = (
    re.compile(r"rm\s+-[a-zA-Z]*r[a-zA-Z]*f?\s+/"),
    re.compile(r"\b(?:sudo|su|mkfs|dd\s+if=|shutdown|reboot|chmod\s+777\s+/|curl|wget|nc|ssh|scp)\b"),
    re.compile(r"(?:^|\s)/(?:etc|root|home|var|usr/local|boot|dev|proc|sys)\b"),
    re.compile(r"\.\./\.\."),
)

_SERVICES = ("gateway", "router", "indexer", "scheduler", "compiler", "cache", "worker", "broker")
_MODULES = ("ledger", "parser", "metric", "packer", "scorer", "planner", "checker", "codec")
_ERR_CODES = ("ERR_TIMEOUT", "ERR_CHECKSUM", "ERR_QUOTA", "ERR_OVERFLOW", "ERR_SCHEMA", "ERR_LOCK")


def is_safe_sandbox_command(cmd: str) -> tuple[bool, str]:
    """Ensure a shell command cannot escape the temporary sandbox or touch host state."""
    if not cmd or not cmd.strip():
        return False, "empty_command"
    for pat in _FORBIDDEN_CMD_RE:
        if pat.search(cmd):
            return False, f"forbidden_pattern:{pat.pattern[:32]}"
    return True, "ok"


def run_sandbox_command(sandbox_dir: Path | str, cmd: str, *, timeout_sec: float = 3.0) -> dict[str, Any]:
    """Execute a validated shell command strictly inside an isolated temp sandbox directory."""
    safe, reason = is_safe_sandbox_command(cmd)
    if not safe:
        raise ValueError(f"Unsafe sandbox command rejected ({reason}): {cmd}")
    sdir = str(Path(sandbox_dir).resolve())
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": sdir,
        "TMPDIR": sdir,
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "sandbox",
        "GIT_AUTHOR_EMAIL": "sandbox@local",
        "GIT_COMMITTER_NAME": "sandbox",
        "GIT_COMMITTER_EMAIL": "sandbox@local",
    }
    proc = subprocess.run(
        ["/bin/bash", "-lc", cmd],
        cwd=sdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    return {
        "command": cmd,
        "exit_code": int(proc.returncode),
        "stdout": proc.stdout.strip()[:1200],
        "stderr": proc.stderr.strip()[:600],
    }


def format_agentic_conversation(
    *,
    lang: str,
    user_prompt: str,
    turns: Sequence[Mapping[str, Any]],
    final_answer: str,
) -> str:
    """Format multi-turn tool-calling trajectory using DynaReason-Core-v2 control tokens."""
    sys_msg = (
        "你是运行在隔离 Linux 沙盒中的终端推理代理。先思考，再通过 tool_call 块调用 run_shell，并根据真实 tool_result 输出纠错与作答。"
        if lang == "zh"
        else "You are a terminal reasoning agent inside an isolated Linux sandbox. Think step by step, emit a tool_call block for run_shell, and self-correct from real tool_result outputs."
    )
    parts = [
        f"<|im_start|>system\n{sys_msg}<|im_end|>\n",
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n",
    ]
    for turn in turns:
        call_json = json.dumps({"name": "run_shell", "arguments": {"command": turn["command"]}}, ensure_ascii=False)
        res_json = json.dumps(
            {"exit_code": int(turn["exit_code"]), "stdout": turn["stdout"], "stderr": turn["stderr"]},
            ensure_ascii=False,
        )
        parts.append(f"<|im_start|>assistant\n<think>{turn['thought']}</think>\n<tool_call>{call_json}</tool_call><|im_end|>\n")
        parts.append(f"<|im_start|>tool\n<tool_result>{res_json}</tool_result><|im_end|>\n")
    parts.append(f"<|im_start|>assistant\n<think>{'已验证沙盒执行结果，输出最终结论。' if lang == 'zh' else 'Verified sandbox execution result; emitting final answer.'}</think>\n{final_answer}<|im_end|>")
    return "".join(parts)


def _synth_inspect_repo(rng: random.Random, sbx: Path, lang: str, idx: int) -> dict[str, Any]:
    mod = _MODULES[idx % len(_MODULES)]
    n_files = rng.randint(3, 5)
    target_val = rng.randint(120, 980)
    (sbx / "src").mkdir(parents=True, exist_ok=True)
    for fi in range(n_files):
        fp = sbx / "src" / f"{mod}_{fi}.py"
        extra = f"LIMIT_CAP = {target_val}\n" if fi == 1 else f"STEP_{fi} = {fi + 7}\n"
        fp.write_text(f"def run_{mod}_{fi}(x):\n    return x + {fi + 1}\n{extra}", encoding="utf-8")

    cmd1 = "find src -name '*.py' | sort"
    r1 = run_sandbox_command(sbx, cmd1)
    cmd2 = "grep -rn 'LIMIT_CAP' src/"
    r2 = run_sandbox_command(sbx, cmd2)
    assert r1["exit_code"] == 0 and r2["exit_code"] == 0 and str(target_val) in r2["stdout"]

    prompt = (
        f"请检查当前沙盒 src/ 目录中的 Python 文件，找出定义 LIMIT_CAP 的文件及其数值。"
        if lang == "zh"
        else "Inspect the Python files under src/ in the sandbox and report the file defining LIMIT_CAP and its exact numeric value."
    )
    turns = [
        {"thought": "先列出 src/ 下所有 .py 文件。" if lang == "zh" else "List all Python files under src/ first.", **r1},
        {"thought": "检索 LIMIT_CAP 定义位置与数值。" if lang == "zh" else "Search for LIMIT_CAP across src/.", **r2},
    ]
    ans = f"src/{mod}_1.py 定义了 LIMIT_CAP = {target_val}。" if lang == "zh" else f"LIMIT_CAP is defined in src/{mod}_1.py with value {target_val}."
    return {"task_type": "inspect_repo", "lang": lang, "user_prompt": prompt, "turns": turns, "final_answer": ans, "had_error_recovery": False}


def _synth_log_triage(rng: random.Random, sbx: Path, lang: str, idx: int) -> dict[str, Any]:
    svc = _SERVICES[idx % len(_SERVICES)]
    err = _ERR_CODES[idx % len(_ERR_CODES)]
    req_id = f"req-{rng.randint(1000, 9999)}"
    latency_ms = rng.randint(410, 990)
    lines = [
        f"2026-12-19T10:00:0{i}Z INFO svc={svc} req=req-{100 + i} status=200 ms={12 + i}"
        for i in range(6)
    ]
    lines.insert(3, f"2026-12-19T10:00:03Z ERROR svc={svc} req={req_id} code={err} ms={latency_ms}")
    (sbx / "logs").mkdir(parents=True, exist_ok=True)
    (sbx / "logs" / f"{svc}.log").write_text("\n".join(lines) + "\n", encoding="utf-8")

    r1 = run_sandbox_command(sbx, f"grep -n 'ERROR' logs/{svc}.log")
    r2 = run_sandbox_command(sbx, f"wc -l logs/{svc}.log")
    assert r1["exit_code"] == 0 and err in r1["stdout"] and req_id in r1["stdout"]

    prompt = (
        f"排查 logs/{svc}.log 中的 ERROR 记录，给出出错行号、请求 ID 和错误码。"
        if lang == "zh"
        else f"Triage logs/{svc}.log for ERROR entries and report the line number, request ID, and error code."
    )
    turns = [
        {"thought": "使用 grep -n 定位 ERROR 行。" if lang == "zh" else "Locate ERROR lines with grep -n.", **r1},
        {"thought": "核对日志总行数确认上下文规模。" if lang == "zh" else "Check total line count for log context.", **r2},
    ]
    ans = (
        f"第 4 行出现错误：req={req_id}，错误码 {err}，耗时 {latency_ms}ms。"
        if lang == "zh"
        else f"Error at line 4: req={req_id}, code={err}, latency={latency_ms}ms."
    )
    return {"task_type": "log_triage", "lang": lang, "user_prompt": prompt, "turns": turns, "final_answer": ans, "had_error_recovery": False}


def _synth_fix_and_verify(rng: random.Random, sbx: Path, lang: str, idx: int) -> dict[str, Any]:
    mod = _MODULES[idx % len(_MODULES)]
    a, b = rng.randint(3, 19), rng.randint(4, 17)
    (sbx / f"{mod}.py").write_text(f"def compute_total(x, y):\n    return x - y\n", encoding="utf-8")
    (sbx / f"test_{mod}.py").write_text(
        f"from {mod} import compute_total\nassert compute_total({a}, {b}) == {a + b}, f'got {{compute_total({a}, {b})}}'\nprint('ALL_OK')\n",
        encoding="utf-8",
    )

    r1 = run_sandbox_command(sbx, f"python3 test_{mod}.py")
    assert r1["exit_code"] != 0
    r2 = run_sandbox_command(sbx, f"sed -i 's/x - y/x + y/' {mod}.py && cat {mod}.py")
    r3 = run_sandbox_command(sbx, f"python3 test_{mod}.py")
    assert r2["exit_code"] == 0 and r3["exit_code"] == 0 and "ALL_OK" in r3["stdout"]

    prompt = (
        f"运行 test_{mod}.py 定位 {mod}.py 中的算术缺陷，修复后重新执行测试验证通过。"
        if lang == "zh"
        else f"Run test_{mod}.py to diagnose the arithmetic bug in {mod}.py, patch it, and re-run the test until it passes."
    )
    turns = [
        {"thought": "先执行测试复现失败退出码。" if lang == "zh" else "Run the test first to reproduce the failure.", **r1},
        {"thought": "断言显示减法写反，应为 x + y，原地修复并回显确认。" if lang == "zh" else "Assertion failed due to subtraction instead of addition; patch to x + y.", **r2},
        {"thought": "再次运行测试验证 exit_code == 0。" if lang == "zh" else "Re-run the test to confirm exit_code == 0.", **r3},
    ]
    ans = f"已将 {mod}.py 中的 `x - y` 修复为 `x + y`，`test_{mod}.py` 返回 exit_code=0 (ALL_OK)。" if lang == "zh" else f"Patched `x - y` to `x + y` in {mod}.py; `test_{mod}.py` now exits 0 (ALL_OK)."
    return {"task_type": "fix_and_verify", "lang": lang, "user_prompt": prompt, "turns": turns, "final_answer": ans, "had_error_recovery": True}


def _synth_git_recover(rng: random.Random, sbx: Path, lang: str, idx: int) -> dict[str, Any]:
    port = rng.randint(7100, 7900)
    bad_port = port + 99
    cfg = sbx / "service.conf"
    cfg.write_text(f"port={port}\nworkers=4\n", encoding="utf-8")
    init_r = run_sandbox_command(sbx, "git init -q && git add service.conf && git commit -q -m 'init'")
    assert init_r["exit_code"] == 0
    cfg.write_text(f"port={bad_port}\nworkers=4\n", encoding="utf-8")

    r1 = run_sandbox_command(sbx, "git status -s && git diff service.conf")
    r2 = run_sandbox_command(sbx, "git checkout -- service.conf && git status -s && cat service.conf")
    assert r1["exit_code"] == 0 and str(bad_port) in r1["stdout"]
    assert r2["exit_code"] == 0 and f"port={port}" in r2["stdout"]

    prompt = (
        "检查当前沙盒 Git 仓库的未提交改动，将误改的 service.conf 恢复至干净提交并确认配置。"
        if lang == "zh"
        else "Inspect uncommitted changes in the sandbox Git repository, restore service.conf to HEAD, and verify its contents."
    )
    turns = [
        {"thought": "查看 git status 和 diff 识别误修改项。" if lang == "zh" else "Check git status and diff to see unintended edits.", **r1},
        {"thought": "使用 git checkout 恢复文件并确认工作区干净。" if lang == "zh" else "Restore service.conf via git checkout and confirm clean status.", **r2},
    ]
    ans = f"已恢复 service.conf 至 port={port}，工作区已干净。" if lang == "zh" else f"Restored service.conf to port={port}; working tree is clean."
    return {"task_type": "git_recover", "lang": lang, "user_prompt": prompt, "turns": turns, "final_answer": ans, "had_error_recovery": False}


def _synth_error_recovery(rng: random.Random, sbx: Path, lang: str, idx: int) -> dict[str, Any]:
    svc = _SERVICES[idx % len(_SERVICES)]
    shards = rng.randint(8, 64)
    (sbx / "configs").mkdir(parents=True, exist_ok=True)
    (sbx / "configs" / f"{svc}.json").write_text(json.dumps({"service": svc, "shards": shards}), encoding="utf-8")

    r1 = run_sandbox_command(sbx, f"cat config/{svc}.json")
    assert r1["exit_code"] != 0
    r2 = run_sandbox_command(sbx, "ls -1")
    r3 = run_sandbox_command(sbx, f"cat configs/{svc}.json")
    assert r2["exit_code"] == 0 and r3["exit_code"] == 0 and str(shards) in r3["stdout"]

    prompt = (
        f"读取沙盒内 {svc}.json 配置文件并回报其中的 shards 数量（若路径有误请自主排查并纠错）。"
        if lang == "zh"
        else f"Read the {svc}.json configuration in the sandbox and report its shards count, self-correcting if the initial path fails."
    )
    turns = [
        {"thought": "尝试读取 config/ 下的配置文件。" if lang == "zh" else "Attempt to read the config under config/.", **r1},
        {"thought": "命令返回非零退出码（目录不存在），列举顶层目录定位真实路径。" if lang == "zh" else "Non-zero exit code due to missing path; list top-level directory to find actual folder.", **r2},
        {"thought": "实际目录名为 configs/，修正路径后读取 JSON。" if lang == "zh" else "Actual directory is configs/; retry reading the JSON file.", **r3},
    ]
    ans = f"configs/{svc}.json 中的 shards 数量为 {shards}。" if lang == "zh" else f"configs/{svc}.json specifies shards={shards}."
    return {"task_type": "error_recovery", "lang": lang, "user_prompt": prompt, "turns": turns, "final_answer": ans, "had_error_recovery": True}


_SCENARIO_BUILDERS = (
    _synth_inspect_repo,
    _synth_log_triage,
    _synth_fix_and_verify,
    _synth_git_recover,
    _synth_error_recovery,
)


def synthesize_single_terminal_trajectory(idx: int, *, seed: int = 20260602) -> dict[str, Any]:
    """Run one complete sandboxed multi-turn terminal trajectory and return verified record."""
    rng = random.Random(seed + idx * 1009)
    lang = "zh" if (idx % 2 == 0) else "en"
    builder = _SCENARIO_BUILDERS[idx % len(_SCENARIO_BUILDERS)]
    with tempfile.TemporaryDirectory(prefix="dynareason_sbx_") as td:
        raw = builder(rng, Path(td), lang, idx)
    text = format_agentic_conversation(
        lang=raw["lang"],
        user_prompt=raw["user_prompt"],
        turns=raw["turns"],
        final_answer=raw["final_answer"],
    )
    final_rc = int(raw["turns"][-1]["exit_code"])
    return {
        "id": f"term-sbx-{idx:06d}",
        "domain": "terminal_agentic",
        "task_type": raw["task_type"],
        "lang": raw["lang"],
        "num_turns": len(raw["turns"]),
        "had_error_recovery": bool(raw["had_error_recovery"]),
        "final_exit_code": final_rc,
        "sandbox_verified": final_rc == 0,
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    }


def generate_terminal_trajectories(count: int = 40, *, seed: int = 20260602) -> list[dict[str, Any]]:
    """Generate `count` sandbox-executed, verified multi-turn Linux terminal trajectories."""
    return [synthesize_single_terminal_trajectory(i, seed=seed) for i in range(int(count))]


def validate_terminal_trajectory(record: Mapping[str, Any]) -> tuple[bool, str]:
    """Validate structure, balanced tags, valid JSON tool calls, safety, and sandbox verification."""
    txt = str(record.get("text", ""))
    if not record.get("sandbox_verified"):
        return False, "not_sandbox_verified"
    if int(record.get("final_exit_code", -1)) != 0:
        return False, "nonzero_final_exit_code"
    calls = re.findall(r"<tool_call>(.*?)</tool_call>", txt, flags=re.DOTALL)
    results = re.findall(r"<tool_result>(.*?)</tool_result>", txt, flags=re.DOTALL)
    if not calls or len(calls) != len(results):
        return False, "unbalanced_tool_tags"
    for c_str, r_str in zip(calls, results):
        try:
            c_obj = json.loads(c_str)
            r_obj = json.loads(r_str)
        except json.JSONDecodeError:
            return False, "invalid_json_payload"
        if c_obj.get("name") != "run_shell" or "command" not in c_obj.get("arguments", {}):
            return False, "invalid_tool_schema"
        safe, reason = is_safe_sandbox_command(str(c_obj["arguments"]["command"]))
        if not safe:
            return False, reason
        if "exit_code" not in r_obj:
            return False, "missing_exit_code"
    return True, "ok"
