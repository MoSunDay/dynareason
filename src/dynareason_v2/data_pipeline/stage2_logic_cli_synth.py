"""Pure-functional procedural bilingual logic, Linux CLI tool-calling, and multi-bug sandbox SFT generators (0 class)."""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path
from typing import Any

from dynareason_v2.data_pipeline.bash_multiturn_factory import CORE_V3_BASH_SYS
from dynareason_v2.data_pipeline.long_horizon_synth import format_qwen35_multiturn_tool_chat
from dynareason_v2.data_pipeline.terminal_synth import run_sandbox_command

CORE_V3_LOGIC_SYS = (
    "You are DynaReason-Core-v3, a precise bilingual (Chinese/English) logical reasoning assistant. "
    "Think step by step concisely inside <think>...</think> and then output the exact final answer cleanly."
)

_EN_NAMES = (
    "Orion", "Lyra", "Vega", "Draco", "Nova", "Sirius", "Rigel", "Altair",
    "Helios", "Zephyr", "Kestrel", "Osprey", "Quartz", "Granite", "Basalt", "Topaz",
)
_ZH_NAMES = (
    "星辉", "流光", "凌云", "逐风", "青岩", "赤松", "白桦", "墨竹",
    "惊鸿", "飞燕", "沧澜", "云杉", "玉衡", "天璇", "开阳", "瑶光",
)
_DIRS = ("backend", "pkg", "modules", "jobs", "runtime", "workers", "engine", "cli", "tools", "infra")
_EXTS = (".py", ".rs", ".go", ".zig", ".json", ".toml", ".yaml", ".sh", ".md", ".log")
_MODS = ("metric", "queue", "router", "parser", "cache", "broker", "indexer", "probe", "codec", "worker")


def _chat_pair(system: str, user: str, think: str, answer: str) -> str:
    t_block = f"<think>{think}</think>\n" if think else "<think>\n\n</think>\n\n"
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{t_block}{answer}<|im_end|>"
    )


def _tool_json(cmd: str) -> str:
    return json.dumps({"name": "run_shell", "arguments": {"command": cmd}}, ensure_ascii=False)


def _make_logic_transitive(rng: random.Random, is_zh: bool) -> tuple[str, str, str]:
    names = rng.sample(_ZH_NAMES if is_zh else _EN_NAMES, rng.choice((3, 4, 5)))
    ask_top = rng.choice((True, False))
    if is_zh:
        hi, lo, q_hi, q_lo = rng.choice((("更快", "更慢", "最快", "最慢"), ("更重", "更轻", "最重", "最轻"), ("更高", "更低", "最高", "最低")))
        rels = [f"{a}比{b}{hi}" if rng.random() < 0.7 else f"{b}比{a}{lo}" for a, b in zip(names, names[1:])]
        rng.shuffle(rels)
        q_w, ans = (q_hi, names[0]) if ask_top else (q_lo, names[-1])
        return f"已知严格排序关系：{'，'.join(rels)}。请问哪一项{q_w}？只输出名称。", f"从高到低：{' > '.join(names)}，{q_w}的是 {ans}。", ans
    hi, lo, q_hi, q_lo = rng.choice((("faster than", "slower than", "fastest", "slowest"), ("heavier than", "lighter than", "heaviest", "lightest"), ("larger than", "smaller than", "largest", "smallest")))
    rels = [f"{a} is {hi} {b}" if rng.random() < 0.7 else f"{b} is {lo} {a}" for a, b in zip(names, names[1:])]
    rng.shuffle(rels)
    q_w, ans = (q_hi, names[0]) if ask_top else (q_lo, names[-1])
    return f"Strict ordering facts: {'; '.join(rels)}. Which item is the {q_w}? Reply with one name only.", f"Order: {' > '.join(names)}. The {q_w} is {ans}.", ans


def _make_logic_arith(rng: random.Random, is_zh: bool) -> tuple[str, str, str]:
    a, b, c = rng.randint(2, 12), rng.randint(4, 25), rng.randint(1, 15)
    sub = rng.randint(0, 2)
    if sub == 0:
        val = a * b - min(c, a * b - 1)
        ce = a * b - val
        if is_zh:
            return f"共有 {a} 个计算节点，每个节点每分钟处理 {b} 个任务，其中系统预留 {ce} 个任务给探针。每分钟净完成多少业务任务？仅输出整数。", f"总容量 {a}*{b}={a*b}，减 {ce} 得 {val}。", str(val)
        return f"There are {a} compute nodes, each handling {b} tasks/min, with {ce} reserved for telemetry. How many net user tasks finish per minute? Reply with an integer.", f"Total {a}*{b}={a*b}, minus {ce} = {val}.", str(val)
    if sub == 1:
        d = rng.randint(2, 8)
        tot = a * b + c
        val = tot // d
        if is_zh:
            return f"有 {a} 批数据，每批 {b} 条，再加上补充 {c} 条。按每组 {d} 条完整打包，最多能打多少完整组？仅输出整数。", f"共 {a}*{b}+{c}={tot} 条，整除 {d} 得 {val}。", str(val)
        return f"Given {a} batches of {b} records plus {c} extra, how many complete packs of {d} can be formed? Output an integer.", f"Total = {a}*{b}+{c} = {tot}; floor({tot}/{d}) = {val}.", str(val)
    x, y, z = rng.randint(10, 60), rng.randint(5, 30), rng.randint(2, 6)
    val = (x + y) * z
    if is_zh:
        return f"单轮准备耗时 {x} ms、执行耗时 {y} ms，连续 {z} 轮总耗时多少 ms？只输出整数。", f"单轮 {x}+{y}={x+y} ms，乘 {z} 等于 {val}。", str(val)
    return f"Each cycle takes {x} ms setup plus {y} ms run. Total ms for {z} cycles? Output the integer only.", f"({x}+{y})*{z} = {val}.", str(val)


def _make_logic_prop(rng: random.Random, is_zh: bool) -> tuple[str, str, str]:
    mode = rng.randint(0, 3)
    if is_zh:
        p, q = rng.choice((("代码通过静态检查", "合并流水线启动"), ("镜像签名校验成功", "集群允许滚动升级"), ("健康探针达标", "流量切入新副本")))
        if mode == 0:
            return f"规则：如果{p}，则{q}。已知{p}。请问{q}吗？只回答：是 / 否 / 无法确定。", "肯定前件（Modus Ponens），结论为是。", "是"
        if mode == 1:
            return f"规则：如果{p}，则{q}。观测到并未发生「{q}」。请问{p}吗？只回答：是 / 否 / 无法确定。", "否定后件（Modus Tollens），前件为否。", "否"
        if mode == 2:
            return f"规则：如果{p}，则{q}。已知{q}发生了。仅凭此规则能否确定{p}？只回答：是 / 否 / 无法确定。", "肯定后件不能反推前件，无法确定。", "无法确定"
        ab, bb, op = rng.choice((True, False)), rng.choice((True, False)), rng.choice(("AND", "OR"))
        res = (ab and bb) if op == "AND" else (ab or bb)
        return f"布尔运算：({'真' if ab else '假'}) {op} ({'真' if bb else '假'}) 是否为真？只回答：是 / 否。", f"求值结果 {res}。", ("是" if res else "否")
    p, q = rng.choice((("linting passes", "packaging starts"), ("signature verifies", "rollout proceeds"), ("probe passes", "traffic shifts")))
    if mode == 0:
        return f"Rule: If {p}, then {q}. Fact: {p}. Does {q}? Reply one token: YES, NO, or UNKNOWN.", "Modus ponens -> YES.", "YES"
    if mode == 1:
        return f"Rule: If {p}, then {q}. Fact: {q} did NOT happen. Did {p}? Reply one token: YES, NO, or UNKNOWN.", "Modus tollens -> NO.", "NO"
    if mode == 2:
        return f"Rule: If {p}, then {q}. Fact: {q} happened. Can we conclude {p}? Reply one token: YES, NO, or UNKNOWN.", "Affirming consequent -> UNKNOWN.", "UNKNOWN"
    ab, bb, op = rng.choice((True, False)), rng.choice((True, False)), rng.choice(("AND", "OR"))
    res = (ab and bb) if op == "AND" else (ab or bb)
    return f"Boolean check: Is ({ab} {op} {bb}) true? Reply one token: YES or NO.", f"Result is {res}.", ("YES" if res else "NO")


def _make_logic_code(rng: random.Random, is_zh: bool) -> tuple[str, str, str]:
    ck = rng.randint(0, 3)
    if ck == 0:
        lo, hi, mod = rng.randint(1, 3), rng.randint(6, 12), rng.choice((2, 3))
        rem = rng.randint(0, mod - 1)
        expr = f"sum(x for x in range({lo}, {hi}) if x % {mod} == {rem})"
        terms = [x for x in range(lo, hi) if x % mod == rem]
        val, think = sum(terms), f"Terms {terms}, sum = {sum(terms)}."
    elif ck == 1:
        nums, k = [rng.randint(1, 9) for _ in range(rng.randint(4, 6))], rng.randint(2, 4)
        expr = f"sum(x * {k} for x in {nums})"
        val, think = sum(x * k for x in nums), f"sum({nums})={sum(nums)}, *{k}={sum(x*k for x in nums)}."
    elif ck == 2:
        nums, th = [rng.randint(2, 15) for _ in range(5)], rng.randint(5, 11)
        expr = f"len([x for x in {nums} if x > {th}])"
        val = len([x for x in nums if x > th])
        think = f"Values > {th}: {[x for x in nums if x > th]}, len = {val}."
    else:
        a0, b0, n = rng.randint(1, 4), rng.randint(1, 3), rng.randint(3, 5)
        expr = f"sum({a0} + i * {b0} for i in range({n}))"
        terms = [a0 + i * b0 for i in range(n)]
        val, think = sum(terms), f"Terms {terms}, sum = {sum(terms)}."
    user = f"计算 Python 表达式的精确整数值：{expr}。只输出整数。" if is_zh else f"Evaluate in Python: {expr}. Output the exact integer only."
    return user, think, str(val)


def gen_bilingual_logic_sft_samples(rng: random.Random, count: int, shard_id: int = 0) -> list[dict[str, Any]]:
    """Generate diverse CN/EN transitive, arithmetic, propositional, and Python code-trace SFT examples."""
    builders = (
        ("transitive_order", _make_logic_transitive),
        ("arithmetic_constraint", _make_logic_arith),
        ("propositional_logic", _make_logic_prop),
        ("code_trace", _make_logic_code),
    )
    out: list[dict[str, Any]] = []
    for idx in range(count):
        cat, fn = builders[idx % 4]
        user, think, ans = fn(rng, (idx // 4) % 2 == 1)
        out.append({
            "id": f"s2_logic_s{shard_id}_{idx:04d}",
            "source": "bilingual_logic_synth",
            "category": cat,
            "num_turns": 1,
            "text": _chat_pair(CORE_V3_LOGIC_SYS, user, think, ans),
        })
    return out


def gen_linux_cli_sft_samples(rng: random.Random, count: int, shard_id: int = 0) -> list[dict[str, Any]]:
    """Generate diverse CN/EN single-turn Linux CLI run_shell tool-calling and stderr recovery examples."""
    out: list[dict[str, Any]] = []
    for idx in range(count):
        arch, is_zh = idx % 4, (idx // 4) % 2 == 1
        d, ext, mod = rng.choice(_DIRS), rng.choice(_EXTS), rng.choice(_MODS)
        if arch == 0:
            sub = rng.randint(0, 3)
            if sub == 0:
                days = rng.randint(2, 14)
                cmd = f"find {d}/ -type f -name '*{ext}' -mtime -{days}"
                user = f"请输出 run_shell 工具调用：查找 {d}/ 目录下最近 {days} 天修改的 {ext} 文件。" if is_zh else f"Emit a run_shell tool call: Find all {ext} files under {d}/ modified within the last {days} days."
            elif sub == 1:
                kw = rng.choice(("FIXME", "DEPRECATED", "TIMEOUT", "RETRY", "PANIC"))
                cmd = f"grep -rn '{kw}' {d}/"
                user = f"请输出 run_shell 工具调用：递归搜索 {d}/ 中包含 {kw} 的行并显示行号。" if is_zh else f"Emit a run_shell tool call: Recursively search for {kw} in {d}/ with line numbers."
            elif sub == 2:
                cmd = f"du -sh {d}/* | sort -h"
                user = f"请输出 run_shell 工具调用：统计 {d}/ 下各子项磁盘占用并排序。" if is_zh else f"Emit a run_shell tool call: Show human-readable disk usage in {d}/ sorted by size."
            else:
                lines = rng.choice((15, 25, 40, 50))
                cmd = f"tail -n {lines} logs/{mod}.log"
                user = f"请输出 run_shell 工具调用：查看 logs/{mod}.log 最后 {lines} 行。" if is_zh else f"Emit a run_shell tool call: Display the last {lines} lines of logs/{mod}.log."
            cat, think = "readonly_inspect", ""
        elif arch == 1:
            sub = rng.randint(0, 3)
            if sub == 0:
                nested = f"/tmp/{mod}_{shard_id}/stage_{idx % 9}/out"
                cmd = f"mkdir -p {nested}"
                user = f"上一步 mkdir {nested} 报错 No such file or directory，请用 run_shell 安全递归创建该目录。" if is_zh else f"Previous mkdir {nested} failed with No such file or directory. Emit run_shell to create nested directories safely."
            elif sub == 1:
                sc = f"scripts/run_{mod}.sh"
                cmd = f"chmod +x {sc} && ./{sc}"
                user = f"执行 ./{sc} 报错 Permission denied，请用 run_shell 赋予执行权限并重跑。" if is_zh else f"Running ./{sc} failed with Permission denied. Emit run_shell to add execute bit and rerun."
            elif sub == 2:
                cmd = f"python3 -m json.tool configs/{mod}.json"
                user = f"加载 configs/{mod}.json 报 JSONDecodeError，请调用 run_shell 校验 JSON 语法。" if is_zh else f"Loading configs/{mod}.json failed with JSONDecodeError. Emit run_shell to validate JSON syntax."
            else:
                cmd = f"grep -c ERROR logs/{mod}.log || true"
                user = f"grep 未匹配返回 exit_code=1 导致中断，请通过 run_shell 安全统计 logs/{mod}.log 中 ERROR 行数。" if is_zh else f"grep exited 1 on zero matches; emit run_shell to count ERROR lines in logs/{mod}.log safely."
            cat, think = "stderr_recovery", ""
        elif arch == 2:
            sub = rng.randint(0, 2)
            if sub == 0:
                col = rng.choice((3, 5, 7, 8))
                cmd = f"awk '{{print ${col}}}' logs/{mod}.log | sort | uniq -c | sort -nr"
                user = f"请用一条安全 run_shell 管道：提取 logs/{mod}.log 第 {col} 列并按频次降序统计。" if is_zh else f"Compose one safe run_shell pipeline: Count unique values in column {col} of logs/{mod}.log sorted descending."
            elif sub == 1:
                cmd = f"grep -i WARN logs/{mod}.log | wc -l"
                user = f"请用一条安全 run_shell 命令：统计 logs/{mod}.log 中不区分大小写的 WARN 行数。" if is_zh else f"Compose one safe run_shell command: Count case-insensitive WARN lines in logs/{mod}.log."
            else:
                cmd = f"find {d}/ -type f -name '*{ext}' | sort | head -n 20"
                user = f"请用一条安全 run_shell 管道：按字典序列出 {d}/ 下前 20 个 {ext} 文件。" if is_zh else f"Compose one safe run_shell pipeline: List first 20 {ext} files under {d}/ sorted."
            cat, think = "pipeline_compose", ""
        else:
            sub = rng.randint(0, 6)
            if sub == 0:
                cmd = "git status --short"
                user = "请输出 run_shell 工具调用：简洁查看当前仓库 git 工作区状态。" if is_zh else "Emit run_shell tool call: Show concise git working-tree status."
            elif sub == 1:
                cmd = f"pytest -q -k {mod} tests/"
                user = f"请输出 run_shell 工具调用：仅运行 tests/ 中匹配 {mod} 的 pytest 用例。" if is_zh else f"Emit run_shell tool call: Run only pytest tests under tests/ matching {mod}."
            elif sub == 2:
                cmd = "git log -n 5 --oneline"
                user = "请输出 run_shell 工具调用：单行格式查看最近 5 条 git 提交。" if is_zh else "Emit run_shell tool call: Display last 5 git commits in one-line format."
            elif sub == 3:
                port = rng.randint(8000, 9099)
                cmd = f"ss -tlnp | grep {port}"
                user = f"请输出 run_shell 工具调用：查看本机 TCP 监听端口并过滤 {port}。" if is_zh else f"Emit run_shell tool call: Inspect listening TCP sockets filtered for port {port}."
            elif sub == 4:
                cmd = "git diff --stat"
                user = "请输出 run_shell 工具调用：查看当前仓库未暂存改动的增删行统计。" if is_zh else "Emit run_shell tool call: Show diffstat summary of unstaged repository edits."
            elif sub == 5:
                cmd = f"python3 -m pytest -v tests/test_{mod}.py"
                user = f"请输出 run_shell 工具调用：详细运行 tests/test_{mod}.py 单元测试。" if is_zh else f"Emit run_shell tool call: Run verbose unit tests in tests/test_{mod}.py."
            else:
                tool_cmd, zh_desc, en_desc = rng.choice((
                    ("zig build test", "运行当前 Zig 项目的编译与单元测试", "Run Zig build and unit tests in this workspace"),
                    ("cargo test --quiet", "运行当前 Rust 仓库的安静模式测试", "Run Rust workspace tests quietly with cargo"),
                    ("make -j4 check", "使用 4 并发执行 Makefile 的 check 目标", "Execute Makefile check target with 4 parallel jobs"),
                ))
                cmd = tool_cmd
                user = f"请输出 run_shell 工具调用：{zh_desc}。" if is_zh else f"Emit run_shell tool call: {en_desc}."
            cat, think = "repo_build_debug", ""
        out.append({
            "id": f"s2_cli_s{shard_id}_{idx:04d}",
            "source": "linux_cli_synth",
            "category": cat,
            "num_turns": 1,
            "text": _chat_pair(CORE_V3_BASH_SYS, user, think, _tool_json(cmd)),
        })
    return out


def gen_multibug_sandbox_trajectories(shard_id: int, count: int, seed: int) -> list[dict[str, Any]]:
    """Execute real isolated 5-7 turn multi-bug Python+JSON repair trajectories in temp sandboxes."""
    rng = random.Random(seed + shard_id * 71_009)
    out: list[dict[str, Any]] = []
    for idx in range(count):
        mod = f"{_MODS[(idx + shard_id * 3) % len(_MODS)]}_{idx % 17}"
        port_ok, scale_ok = rng.randint(6100, 8990), rng.randint(3, 9)
        port_bad, scale_bad = port_ok - rng.randint(20, 90), scale_ok - 1
        with tempfile.TemporaryDirectory(prefix=f"dr_s2_mb_{shard_id}_") as td:
            sbx = Path(td)
            (sbx / "config.json").write_text(json.dumps({"service": mod, "port": port_bad, "scale": scale_ok}, indent=2) + "\n", encoding="utf-8")
            (sbx / f"{mod}.py").write_text(f"def compute(x: int) -> int:\n    return x * {scale_bad}\n", encoding="utf-8")
            (sbx / "check.py").write_text(
                f"import json, sys\nfrom {mod} import compute\ncfg = json.load(open('config.json'))\n"
                f"if cfg['port'] != {port_ok}:\n    sys.exit(f'CONFIG_ERR: expected port {port_ok}, got {{cfg[\"port\"]}}')\n"
                f"if compute(4) != {4 * scale_ok}:\n    sys.exit(f'LOGIC_ERR: expected {4 * scale_ok}, got {{compute(4)}}')\n"
                "print('ALL_CHECKS_PASSED')\n",
                encoding="utf-8",
            )
            steps = [
                ("ls -la", True),
                ("python3 check.py", False),
                (f"cat config.json && cat {mod}.py", True),
                (f"python3 -c \"import json; d=json.load(open('config.json')); d['port']={port_ok}; open('config.json','w').write(json.dumps(d, indent=2))\"", True),
                ("python3 check.py", False),
                (f"python3 -c \"open('{mod}.py','w').write('def compute(x: int) -> int:\\n    return x * {scale_ok}\\n')\"", True),
                ("python3 check.py", True),
            ]
            exec_turns: list[dict[str, Any]] = []
            valid = True
            for cmd, exp_zero in steps:
                res = run_sandbox_command(sbx, cmd, timeout_sec=6.0)
                ec = int(res["exit_code"])
                if (exp_zero and ec != 0) or ((not exp_zero) and ec == 0):
                    valid = False
                    break
                exec_turns.append({"command": cmd, "exit_code": ec, "stdout": str(res["stdout"])[:1024], "stderr": str(res["stderr"])[:512]})
            if not valid:
                continue
            is_zh = idx % 2 == 0
            user = f"请修复当前目录中 {mod} 项目的全部配置与代码缺陷，反复运行 python3 check.py 直到通过并输出 ALL_CHECKS_PASSED。" if is_zh else f"Fix all config and Python logic bugs in workspace {mod}, re-running python3 check.py until ALL_CHECKS_PASSED."
            final_ans = f"已依次修复 config.json 端口（{port_bad} -> {port_ok}）与 {mod}.py 系数（{scale_bad} -> {scale_ok}），python3 check.py 已通过（ALL_CHECKS_PASSED）。" if is_zh else f"Fixed config.json port ({port_bad} -> {port_ok}) and {mod}.py multiplier ({scale_bad} -> {scale_ok}); python3 check.py exits 0 with ALL_CHECKS_PASSED."
            chat = format_qwen35_multiturn_tool_chat(system=CORE_V3_BASH_SYS, user=user, turns=exec_turns, final_answer=final_ans)
            out.append({"id": f"s2_multibug_s{shard_id}_{idx:04d}", "source": "multibug_sandbox_synth", "category": "multiturn_self_repair", "num_turns": len(exec_turns), "text": chat["text"]})
    return out
