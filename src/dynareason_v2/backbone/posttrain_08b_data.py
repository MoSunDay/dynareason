"""Pure-functional eval-decontaminated Stage-2/3 post-training corpus for <1B Qwen3.5/Core-v2 (0 class)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from dynareason_v2.data_pipeline.filters import audit_corpus_decontamination, build_eval_ngram_index
from dynareason_v2.data_pipeline.long_horizon_synth import generate_long_horizon_trajectories, unroll_progressive_multiturn_pairs

TOOL_SYS = (
    "You are a precise Linux terminal agent. Respond with ONLY one valid JSON object for the run_shell tool call "
    'in the exact schema: {"name":"run_shell","arguments":{"command":"<single safe bash command>"}}. '
    "Do not include markdown prose outside the JSON."
)
LOGIC_SYS = "You are a concise, accurate reasoning assistant. Output ONLY the final requested answer with no explanation."
VISION_SYS = "Read the image carefully and output ONLY the exact requested label, code, or integer."

_EN_NODES = ("Orion", "Vega", "Lyra", "Rigel", "Sirius", "Altair", "Deneb", "Spica")
_ZH_NODES = ("星云组", "极光组", "玄武组", "朱雀组", "青龙队", "白虎队", "天枢区", "玉衡区")


def format_qwen35_chat_pair(
    *, system: str, user: str, assistant_answer: str, think: str | None = None, enable_thinking: bool = False,
) -> dict[str, str]:
    """Build exact Qwen3.5 ChatML prompt prefix and supervised assistant completion suffix."""
    if enable_thinking:
        prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        completion = f"{(think or '').strip()}\n</think>\n\n{assistant_answer.strip()}<|im_end|>"
    else:
        prompt = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        completion = f"{assistant_answer.strip()}<|im_end|>"
    return {"prompt": prompt, "completion": completion, "text": prompt + completion}


def _build_logic_samples(rng: random.Random, n_per_cat: int = 36) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for i in range(n_per_cat):
        zh = (i % 2 == 1)
        # 1) Transitive ordering with compound CN names (preserves full label verbatim!)
        names = rng.sample(_ZH_NODES if zh else _EN_NODES, 4)
        ask_first = (i % 3 != 0)
        ans = names[0] if ask_first else names[3]
        if zh:
            q = f"响应速度排序：{names[0]}快于{names[1]}，{names[1]}快于{names[2]}，且{names[3]}慢于{names[2]}。哪一个{'最快' if ask_first else '最慢'}？请完整输出名称。"
            th = f"由传递性得速度顺序：{names[0]} > {names[1]} > {names[2]} > {names[3]}。因此{'最快' if ask_first else '最慢'}为 {ans}。"
        else:
            q = f"Response-time order: {names[0]} beats {names[1]}, {names[1]} beats {names[2]}, and {names[3]} trails {names[2]}. Which is {'fastest' if ask_first else 'slowest'}? Reply with one name."
            th = f"Chain order: {names[0]} > {names[1]} > {names[2]} > {names[3]}. Thus {'fastest' if ask_first else 'slowest'} is {ans}."
        samples.append({"category": "logic_transitive", **format_qwen35_chat_pair(system=LOGIC_SYS, user=q, assistant_answer=ans, think=th, enable_thinking=True)})

        # 2) Propositional logic (Modus Tollens / Modus Ponens / Conjunction / Disjunction)
        mode = i % 4
        if mode == 0:
            q = "若缓存命中，则延迟下降。现观测到延迟未下降。缓存是否命中？仅答 是 或 否。" if zh else "If cache hits, latency drops. Latency did NOT drop. Did cache hit? Reply YES or NO."
            th = "逆否命题：延迟未下降，故前提缓存命中必为假。" if zh else "Modus tollens: P -> Q and not Q implies not P."
            ans = "否" if zh else "NO"
        elif mode == 1:
            q = "若测试全绿，则允许合并。当前测试全绿。是否允许合并？仅答 是 或 否。" if zh else "If tests pass, merge runs. Tests passed. Does merge run? Reply YES or NO."
            th = "肯定前件：P -> Q 且 P 为真，故 Q 为真。" if zh else "Modus ponens: P -> Q and P implies Q."
            ans = "是" if zh else "YES"
        elif mode == 2:
            q = "仅当签名有效且未过期时才放行。当前令牌已过期。是否放行？仅答 是 或 否。" if zh else "Access requires BOTH valid signature AND unexpired token. Token is expired. Is access granted? Reply YES or NO."
            th = "合取项中有一项为假，故整体不放行。" if zh else "One conjunct is false, so access is denied."
            ans = "否" if zh else "NO"
        else:
            q = "若磁盘满或进程崩溃，则触发告警。现未触发告警。磁盘是否已满？仅答 是 或 否。" if zh else "If disk is full OR process crashes, alert fires. Alert did NOT fire. Is disk full? Reply YES or NO."
            th = "未告警说明析取项均为假，磁盘未满。" if zh else "Not (A or B) implies not A and not B, so disk is not full."
            ans = "否" if zh else "NO"
        samples.append({"category": "logic_prop", **format_qwen35_chat_pair(system=LOGIC_SYS, user=q, assistant_answer=ans, think=th, enable_thinking=True)})

        # 3) Arithmetic constraints
        w, rate, resv = rng.randint(2, 8), rng.randint(6, 20), rng.randint(2, 11)
        val = w * rate - resv
        if zh:
            q = f"某池有 {w} 台实例，每台每分钟处理 {rate} 项任务；固定预留 {resv} 项用于巡检。净吞吐是多少？仅输出整数。"
            th = f"总计 {w}*{rate}={w*rate}，减去 {resv} 得 {val}。"
        else:
            q = f"A pool runs {w} instances handling {rate} tasks/min each, reserving {resv} tasks/min for probes. Net tasks/min? Output an integer."
            th = f"Total = {w}*{rate} = {w*rate}; subtract {resv} -> {val}."
        samples.append({"category": "logic_arith", **format_qwen35_chat_pair(system=LOGIC_SYS, user=q, assistant_answer=str(val), think=th, enable_thinking=True)})

        # 4) Diverse Python code trace (evaluated dynamically for 100% exact ground truth!)
        lo, hi = rng.randint(2, 5), rng.randint(8, 13)
        cmode = i % 4
        if cmode == 0:
            elems = [k + 1 for k in range(lo, hi, 2)]
            v, expr = sum(elems), f"sum(k + 1 for k in range({lo}, {hi}, 2))"
            th = f"step=2 elements: {elems}, sum = {v}."
        elif cmode == 1:
            elems = [m * 3 for m in range(lo, hi) if m % 4 == 1]
            v, expr = sum(elems), f"sum(m * 3 for m in range({lo}, {hi}) if m % 4 == 1)"
            th = f"m%4==1 scaled by 3: {elems}, sum = {v}."
        elif cmode == 2:
            arr = [rng.randint(2, 9) for _ in range(4)]
            v, expr = max(arr) - min(arr), f"max({arr}) - min({arr})"
            th = f"max={max(arr)}, min={min(arr)}, diff={v}."
        else:
            s_val = "".join(rng.sample("abcdefgh", 5))
            v, expr = len(s_val[1:4]), f"len('{s_val}'[1:4])"
            th = f"slice '{s_val}'[1:4] is '{s_val[1:4]}', len={v}."
        q = f"计算 Python 表达式的值：`{expr}`。仅输出整数。" if zh else f"Compute Python expression: `{expr}`. Output the exact integer."
        samples.append({"category": "logic_code", **format_qwen35_chat_pair(system=LOGIC_SYS, user=q, assistant_answer=str(v), think=th, enable_thinking=True)})
    return samples


def _tool_json(cmd: str) -> str:
    return json.dumps({"name": "run_shell", "arguments": {"command": cmd}}, ensure_ascii=False)


def _build_terminal_samples(rng: random.Random) -> list[dict[str, Any]]:
    dirs = ("app", "pkg", "core", "mods", "srv", "lib")
    logs = ("/var/tmp/svc.log", "/var/tmp/edge.log", "/var/tmp/worker.log", "/var/tmp/api.log")
    exts = ("*.py", "*.rs", "*.zig", "*.md", "*.toml", "*.sh")
    pats = ("FIXME", "WARN", "PANIC", "TIMEOUT", "DEPREC", "RETRY")

    specs: list[tuple[str, str, str]] = []
    for i in range(72):
        d, lg, ext, pat = dirs[i % len(dirs)], logs[i % len(logs)], exts[i % len(exts)], pats[i % len(pats)]
        zh = (i % 2 == 1)
        k = (i % 5) + 2
        port = 7400 + (i % 20) * 10
        fam = i % 24
        if fam == 0:
            u = f"调用 run_shell：查找 {d}/ 下最近 {k} 天修改过的 {ext} 文件。" if zh else f"Use run_shell: Find {ext} files under {d}/ modified within {k} days."
            c = f"find {d} -name '{ext}' -mtime -{k}"
        elif fam == 1:
            u = f"调用 run_shell：递归检索 {d}/ 中包含 {pat} 的行并带行号。" if zh else f"Use run_shell: Recursively search {d}/ for {pat} showing line numbers."
            c = f"grep -rn '{pat}' {d}"
        elif fam == 2:
            u = "调用 run_shell：查看当前监听中的 TCP 端口与进程。" if zh else "Use run_shell: Show all listening TCP ports and owning processes."
            c = "ss -tlnp"
        elif fam == 3:
            u = f"调用 run_shell：按可读单位统计 {d}/ 子目录磁盘大小。" if zh else f"Use run_shell: Show human-readable disk usage of subdirectories under {d}/."
            c = f"du -sh {d}/*"
        elif fam == 4:
            u = "调用 run_shell：以人类可读格式查看各挂载文件系统剩余磁盘空间。" if zh else "Use run_shell: Display human-readable filesystem disk free space."
            c = "df -h"
        elif fam == 5:
            u = "调用 run_shell：以人类可读格式查看系统内存与交换分区使用情况。" if zh else "Use run_shell: Show system RAM and swap usage in human-readable units."
            c = "free -h"
        elif fam == 6:
            u = f"调用 run_shell：统计 {d}/ 下所有 {ext} 文件的总行数。" if zh else f"Use run_shell: Count lines across all {ext} files in {d}/."
            c = f"wc -l {d}/{ext}"
        elif fam == 7:
            u = f"端口 {port} 已被占用导致启动失败。调用 run_shell 查出占用端口 {port} 的进程。" if zh else f"Startup failed: port {port} already in use. Emit run_shell to inspect which process holds port {port}."
            c = f"ss -tlnp | grep {port}"
        elif fam == 8:
            u = f"上次 mkdir /var/tmp/{d}/sub/leaf 报错 No such file or directory。给出修复后的 run_shell 命令。" if zh else f"Previous `mkdir /var/tmp/{d}/sub/leaf` failed (No such file or directory). Emit fixed run_shell."
            c = f"mkdir -p /var/tmp/{d}/sub/leaf"
        elif fam == 9:
            u = f"上次 cp {d}/cfg /var/tmp/bak 报错 omitting directory。给出修复后的 run_shell 命令。" if zh else f"Previous `cp {d}/cfg /var/tmp/bak` failed (omitting directory). Emit fixed run_shell."
            c = f"cp -r {d}/cfg /var/tmp/bak"
        elif fam == 10:
            u = f"运行 ./{d}/run.sh 报 Permission denied。给出赋权并执行的 run_shell 命令。" if zh else f"Running `./{d}/run.sh` gave Permission denied. Emit run_shell to chmod +x and run it."
            c = f"chmod +x {d}/run.sh && ./{d}/run.sh"
        elif fam == 11:
            u = f"执行 rm /var/tmp/{d}_cache 报 Is a directory。给出安全删除该临时目录的 run_shell。" if zh else f"`rm /var/tmp/{d}_cache` failed (Is a directory). Emit safe run_shell for that temp folder."
            c = f"rm -rf /var/tmp/{d}_cache"
        elif fam == 12:
            u = f"解压 /var/tmp/{d}.tar.gz 报错需指定 gzip 解压参数。给出正确 run_shell 解压到 /var/tmp/out。" if zh else f"Extract /var/tmp/{d}.tar.gz cleanly into /var/tmp/out with tar."
            c = f"tar -xzf /var/tmp/{d}.tar.gz -C /var/tmp/out"
        elif fam == 13:
            u = f"单条管道：统计 {lg} 第 7 列各状态码频次并按降序输出。" if zh else f"One pipeline: Count unique values in column 7 of {lg} sorted descending."
            c = f"awk '{{print $7}}' {lg} | sort | uniq -c | sort -rn"
        elif fam == 14:
            u = f"单条管道：列出 /var/tmp/{d} 中最大的前 {k} 个文件。" if zh else f"One pipeline: List the top {k} largest files under /var/tmp/{d}."
            c = f"find /var/tmp/{d} -type f -printf '%s %p\\n' | sort -rn | head -n {k}"
        elif fam == 15:
            u = f"单条管道：统计 {lg} 中匹配 {pat} 的行数。" if zh else f"One pipeline: Count lines matching {pat} in {lg}."
            c = f"grep '{pat}' {lg} | wc -l"
        elif fam == 16:
            u = f"单条管道：提取 {d}/metrics.csv 第 2 列并去重排序。" if zh else f"One pipeline: Extract unique sorted items from column 2 of {d}/metrics.csv."
            c = f"cut -d',' -f2 {d}/metrics.csv | sort -u"
        elif fam == 17:
            u = f"单条管道：查看 {lg} 最后 {k * 5} 行并筛选 {pat}。" if zh else f"One pipeline: Inspect last {k * 5} lines of {lg} filtered by {pat}."
            c = f"tail -n {k * 5} {lg} | grep '{pat}'"
        elif fam == 18:
            u = "调用 run_shell：查看精简 git 工作区状态。" if zh else "Use run_shell: Show short git working-tree status."
            c = "git status --short"
        elif fam == 19:
            u = f"调用 run_shell：查看最近 {k} 条单行 git 提交历史。" if zh else f"Use run_shell: List the latest {k} git commits on one line each."
            c = f"git log -n {k} --oneline"
        elif fam == 20:
            u = "调用 run_shell：查看工作区未暂存变更的统计摘要。" if zh else "Use run_shell: Show diff summary statistics of unstaged git changes."
            c = "git diff --stat"
        elif fam == 21:
            u = f"调用 run_shell：静默运行 {d}/ 的 pytest 单测。" if zh else f"Use run_shell: Run pytest quietly for {d}/."
            c = f"pytest -q {d}/"
        elif fam == 22:
            u = f"调用 run_shell：仅做语法编译检查 {d}/main.py。" if zh else f"Use run_shell: Syntax-check {d}/main.py via python3 py_compile."
            c = f"python3 -m py_compile {d}/main.py"
        else:
            u = f"调用 run_shell：校验 {d}/config.json 是否为合法 JSON。" if zh else f"Use run_shell: Validate JSON syntax of {d}/config.json using python3 json.tool."
            c = f"python3 -m json.tool {d}/config.json > /dev/null"
        specs.append((f"term_f{fam}", u, c))

    out = [{"category": cat, **format_qwen35_chat_pair(system=TOOL_SYS, user=u, assistant_answer=_tool_json(c), enable_thinking=False)} for cat, u, c in specs]
    rng.shuffle(out)
    return out


def _build_format_calibration_samples(rng: random.Random) -> list[dict[str, Any]]:
    prefixes = ("K", "M", "R", "W", "Q", "X")
    out: list[dict[str, Any]] = []
    for i in range(24):
        code = f"{prefixes[i % len(prefixes)]}{rng.randint(110, 989)}"
        port = rng.randint(5100, 6899)
        if i % 3 == 0:
            u = f"Output ONLY the exact alphanumeric error code (no brackets, no hyphens) shown in log token `[{code}]`."
            ans = code
        elif i % 3 == 1:
            rc = (i % 7) + 1
            u = f"读取终端输出中的退出码数字（仅输出整数）：`[{code}] task failed with exit_code={rc}`。"
            ans = str(rc)
        else:
            u = f"仅输出连接两个节点的整数端口号（不要单位或多余文字）：NodeA --({port})--> NodeB。"
            ans = str(port)
        out.append({"category": "vision_fmt_cal", **format_qwen35_chat_pair(system=VISION_SYS, user=u, assistant_answer=ans, enable_thinking=False)})
    return out


SANDBOX_GRPO_TASKS: tuple[dict[str, Any], ...] = (
    {"id": "sbx-grpo-find", "user": "Use run_shell: Find all .py files under mods/ sorted alphabetically.", "files": {"mods/a.py": "X=1\n", "mods/b.py": "X=2\n"}, "expected_substr": "mods/a.py", "oracle_cmd": "find mods -name '*.py' | sort"},
    {"id": "sbx-grpo-grep", "user": "Use run_shell: Search logs/worker.log for TIMEOUT with line numbers.", "files": {"logs/worker.log": "INFO ok\nERROR TIMEOUT id=77\n"}, "expected_substr": "TIMEOUT", "oracle_cmd": "grep -n 'TIMEOUT' logs/worker.log"},
    {"id": "sbx-grpo-mkdir", "user": "Previous `mkdir out/a/b` failed (No such file or directory). Emit fixed run_shell.", "files": {"README": "sandbox\n"}, "expected_substr": "ok", "oracle_cmd": "mkdir -p out/a/b && echo ok"},
    {"id": "sbx-grpo-wc", "user": "One pipeline: Count lines matching WARN in logs/svc.log.", "files": {"logs/svc.log": "WARN 1\nINFO 2\nWARN 3\nWARN 4\n"}, "expected_substr": "3", "oracle_cmd": "grep 'WARN' logs/svc.log | wc -l"},
)


def build_decontaminated_posttrain_dataset(eval_dir: Path | str, *, seed: int = 20260606, include_long_horizon: bool = True) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build bilingual logic + broad terminal + 4-10 turn consecutive tool-calling dataset and assert 0.0% eval overlap."""
    rng = random.Random(seed)
    records = _build_logic_samples(rng, n_per_cat=36) + _build_terminal_samples(rng) + _build_format_calibration_samples(rng)
    records.extend(_build_terminal_samples(random.Random(seed + 77)))
    if include_long_horizon:
        lh_trajs = generate_long_horizon_trajectories(count=8, seed=seed + 13, turn_schedule=(5, 6, 8, 10))
        for tr in lh_trajs:
            records.extend(unroll_progressive_multiturn_pairs(tr))
    rng.shuffle(records)

    eval_index = build_eval_ngram_index(eval_dir, n=13)
    audit = audit_corpus_decontamination(records, eval_index, text_key="text")
    if not audit["zero_leakage"]:
        raise AssertionError(f"Post-training dataset contaminated by eval_data: {audit}")
    return records, audit
