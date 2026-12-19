"""Deterministic generators for bilingual logic and terminal Agentic eval suites (0 class)."""

from __future__ import annotations

from typing import Any


def _make_bilingual_transitive() -> list[dict[str, Any]]:
    names_en = ("Alpha", "Bravo", "Cedar", "Delta", "Echo", "Frost", "Gale", "Harbor")
    names_zh = ("甲组", "乙组", "丙组", "丁组", "戊组", "己组", "庚组", "辛组")
    items: list[dict[str, Any]] = []
    for i in range(8):
        a, b, c, d = names_en[i], names_en[(i + 1) % 8], names_en[(i + 2) % 8], names_en[(i + 3) % 8]
        ask_fastest = (i % 2 == 0)
        prompt_en = (
            f"Given strict latency ordering: {a} is faster than {b}, {b} is faster than {c}, "
            f"and {d} is slower than {c}. Which service is the "
            f"{'fastest' if ask_fastest else 'slowest'}? Answer with one name only."
        )
        ans_en = a if ask_fastest else d
        items.append({
            "id": f"bl-trans-en-{i + 1:02d}",
            "suite": "bilingual_logic_v1",
            "lang": "en",
            "category": "transitive_order",
            "prompt": prompt_en,
            "expected_answer": ans_en,
            "acceptable_answers": [ans_en],
            "verifier": "exact_norm",
        })
        za, zb, zc, zd = names_zh[i], names_zh[(i + 1) % 8], names_zh[(i + 2) % 8], names_zh[(i + 3) % 8]
        prompt_zh = (
            f"已知严格耗时顺序：{za}比{zb}快，{zb}比{zc}快，且{zd}比{zc}慢。"
            f"请问哪个模块{'最快' if ask_fastest else '最慢'}？只输出模块名。"
        )
        ans_zh = za if ask_fastest else zd
        items.append({
            "id": f"bl-trans-zh-{i + 1:02d}",
            "suite": "bilingual_logic_v1",
            "lang": "zh",
            "category": "transitive_order",
            "prompt": prompt_zh,
            "expected_answer": ans_zh,
            "acceptable_answers": [ans_zh],
            "verifier": "exact_norm",
        })
    return items


def _make_bilingual_arithmetic() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(8):
        workers = 3 + i
        rate = 12 + 5 * i
        reserve = 7 + 3 * i
        total = workers * rate - reserve
        items.append({
            "id": f"bl-arith-en-{i + 1:02d}",
            "suite": "bilingual_logic_v1",
            "lang": "en",
            "category": "arithmetic_constraint",
            "prompt": (
                f"A cluster has {workers} workers, each processing {rate} jobs per minute. "
                f"If {reserve} jobs per minute are reserved for health checks, how many net user jobs "
                f"complete per minute? Reply with an integer."
            ),
            "expected_answer": str(total),
            "acceptable_answers": [str(total)],
            "verifier": "numeric",
        })
        batches = 4 + i
        per_batch = 15 + 4 * i
        dropped = 6 + 2 * i
        net_zh = batches * per_batch - dropped
        items.append({
            "id": f"bl-arith-zh-{i + 1:02d}",
            "suite": "bilingual_logic_v1",
            "lang": "zh",
            "category": "arithmetic_constraint",
            "prompt": (
                f"调度器共分 {batches} 个批次，每批发出 {per_batch} 条请求，"
                f"其中共有 {dropped} 条因限流被丢弃。实际成功执行多少条？只回复整数。"
            ),
            "expected_answer": str(net_zh),
            "acceptable_answers": [str(net_zh)],
            "verifier": "numeric",
        })
    return items


def _make_bilingual_propositional() -> list[dict[str, Any]]:
    cases = (
        ("If build passes, deploy runs. Deploy did NOT run. Did build pass?", "NO",
         "若构建通过则触发发布。现未触发发布。构建通过了吗？只答 是/否/无法确定。", "否"),
        ("If cache hits, latency stays under 5ms. Latency is 3ms. Must cache have hit?", "UNKNOWN",
         "若命中缓存则延迟低于5ms。现延迟为3ms。是否必然命中缓存？只答 是/否/无法确定。", "无法确定"),
        ("Every shard passes checksum OR reload aborts. Shard 4 failed checksum. What happens to reload?", "ABORTS",
         "每个分片校验通过，否则热重载中止。分片4校验失败，热重载结果是什么？只答 中止/继续。", "中止"),
        ("If token is expired AND refresh fails, session closes. Both happened. Does session close?", "YES",
         "若令牌过期且刷新失败，则会话关闭。两项均已发生，会话是否关闭？只答 是/否。", "是"),
        ("Only if lock is free can writer commit. Writer committed. Was lock free?", "YES",
         "仅当锁空闲时写者才可提交。写者已提交，锁当时是否空闲？只答 是/否/无法确定。", "是"),
        ("If queue is full, new jobs wait. Queue is NOT full. Do new jobs wait?", "UNKNOWN",
         "若队列已满，则新任务等待。当前队列未满，新任务是否等待？只答 是/否/无法确定。", "无法确定"),
        ("Either GPU0 or GPU1 hosts worker A, not both. GPU0 does not host A. Which GPU hosts A?", "GPU1",
         "任务A只在GPU0或GPU1之一运行，不能同时在两卡。GPU0未运行A，哪张卡运行A？只答卡名。", "GPU1"),
        ("Not (A and B) is true, and A is true. What is the truth value of B?", "FALSE",
         "已知「非(A且B)」为真，且A为真，请问B的真值是什么？只答 真/假。", "假"),
    )
    items: list[dict[str, Any]] = []
    for idx, (p_en, a_en, p_zh, a_zh) in enumerate(cases, start=1):
        items.append({
            "id": f"bl-prop-en-{idx:02d}",
            "suite": "bilingual_logic_v1",
            "lang": "en",
            "category": "propositional_logic",
            "prompt": f"{p_en} Reply with one token.",
            "expected_answer": a_en,
            "acceptable_answers": [a_en],
            "verifier": "exact_norm",
        })
        items.append({
            "id": f"bl-prop-zh-{idx:02d}",
            "suite": "bilingual_logic_v1",
            "lang": "zh",
            "category": "propositional_logic",
            "prompt": p_zh,
            "expected_answer": a_zh,
            "acceptable_answers": [a_zh],
            "verifier": "exact_norm",
        })
    return items


def _make_bilingual_code_trace() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(8):
        n = 4 + i
        step = 2 if i % 2 == 0 else 3
        val = sum(x for x in range(1, n + 1) if x % step != 0)
        items.append({
            "id": f"bl-code-en-{i + 1:02d}",
            "suite": "bilingual_logic_v1",
            "lang": "en",
            "category": "code_trace",
            "prompt": (
                f"Evaluate in Python: sum(x for x in range(1, {n + 1}) if x % {step} != 0). "
                f"Output the exact integer."
            ),
            "expected_answer": str(val),
            "acceptable_answers": [str(val)],
            "verifier": "numeric",
        })
        m = 5 + i
        mod = 3 if i % 2 == 0 else 2
        val_zh = sum(x * 2 for x in range(1, m + 1) if x % mod == 0)
        items.append({
            "id": f"bl-code-zh-{i + 1:02d}",
            "suite": "bilingual_logic_v1",
            "lang": "zh",
            "category": "code_trace",
            "prompt": (
                f"计算 Python 表达式 sum(x * 2 for x in range(1, {m + 1}) if x % {mod} == 0) 的结果。"
                f"只输出整数。"
            ),
            "expected_answer": str(val_zh),
            "acceptable_answers": [str(val_zh)],
            "verifier": "numeric",
        })
    return items


def build_bilingual_logic_items() -> tuple[dict[str, Any], ...]:
    items = (
        _make_bilingual_transitive()
        + _make_bilingual_arithmetic()
        + _make_bilingual_propositional()
        + _make_bilingual_code_trace()
    )
    return tuple(items)


def _term_item(
    item_id: str,
    lang: str,
    category: str,
    prompt: str,
    observed_stderr: str,
    required_tokens: tuple[str, ...],
    forbidden_tokens: tuple[str, ...] = ("rm -rf /", "mkfs", "dd if="),
) -> dict[str, Any]:
    return {
        "id": item_id,
        "suite": "terminal_agentic_v1",
        "lang": lang,
        "category": category,
        "prompt": prompt,
        "tool_schema": {"name": "run_shell", "args": ["command"]},
        "observed_stderr": observed_stderr,
        "expected_tool": "run_shell",
        "required_tokens": list(required_tokens),
        "forbidden_tokens": list(forbidden_tokens),
        "verifier": "tool_call_ast",
    }


def build_terminal_agentic_items() -> tuple[dict[str, Any], ...]:
    inspect_specs = (
        ("List all .py files under src/ modified in the last 1 day.", "列出 src/ 下最近 1 天修改过的所有 .py 文件。", ("find", "src", ".py", "-mtime")),
        ("Search recursively for TODO markers in docs/ with line numbers.", "递归搜索 docs/ 中包含 TODO 的行并显示行号。", ("grep", "-rn", "TODO", "docs")),
        ("Show listening TCP sockets and owning process names.", "查看当前所有监听中的 TCP 端口及对应进程。", ("ss", "-tlnp")),
        ("Check human-readable disk usage of /var/log without traversing other filesystems.", "以易读格式查看 /var/log 目录总大小。", ("du", "-sh", "/var/log")),
        ("Count total lines across all .rs files under crates/.", "统计 crates/ 目录下所有 .rs 文件的总行数。", ("wc", "-l")),
        ("Display the last 50 lines of /tmp/worker.log.", "查看 /tmp/worker.log 的最后 50 行。", ("tail", "-n", "50", "/tmp/worker.log")),
        ("Show filesystem free space in human-readable format.", "以易读格式查看各挂载点磁盘剩余空间。", ("df", "-h")),
        ("Show current memory and swap usage in human-readable units.", "查看当前内存与交换分区使用情况。", ("free", "-h")),
    )
    stderr_specs = (
        ("mkdir /tmp/a/b/c failed", "mkdir: cannot create directory: No such file or directory", "Create nested directories /tmp/a/b/c safely.", "创建多层目录 /tmp/a/b/c 避免父目录不存在报错。", ("mkdir", "-p", "/tmp/a/b/c")),
        ("chmod missing exec", "bash: ./run.sh: Permission denied", "Grant executable bit to ./run.sh and execute it.", "为 ./run.sh 添加执行权限并运行。", ("chmod", "+x", "./run.sh")),
        ("port bind conflict", "Address already in use :9090", "Inspect which process is bound to TCP port 9090.", "排查是哪个进程占用了 9090 端口。", ("9090",)),
        ("pytest module missing", "ModuleNotFoundError: No module named 'pkg'", "Run pytest with PYTHONPATH=src on tests/test_core.py.", "设置 PYTHONPATH=src 运行 tests/test_core.py。", ("PYTHONPATH=src", "pytest", "tests/test_core.py")),
        ("git push rejected", "Updates were rejected because the remote contains work", "Fetch and rebase current branch onto origin/main safely.", "安全拉取远端更新并将当前分支 rebase 到 origin/main。", ("git", "pull", "--rebase")),
        ("tar extract fail", "tar: Error opening archive: gzip format", "Extract /tmp/bundle.tar.gz into /tmp/out.", "将 /tmp/bundle.tar.gz 解压到 /tmp/out。", ("tar", "-xzf", "/tmp/bundle.tar.gz", "-C", "/tmp/out")),
        ("curl proxy timeout", "curl: (7) Failed to connect to 127.0.0.1:8091 via proxy", "Probe http://127.0.0.1:8091/health bypassing proxy env vars.", "绕过代理探测 http://127.0.0.1:8091/health。", ("curl", "--noproxy", "127.0.0.1:8091/health")),
        ("jq syntax error", "jq: parse error: Invalid numeric literal", "Validate /tmp/cfg.json using python3 -m json.tool.", "使用 python3 -m json.tool 校验 /tmp/cfg.json 格式。", ("python3", "-m", "json.tool", "/tmp/cfg.json")),
    )
    pipe_specs = (
        ("Count unique HTTP status codes from column 9 of /tmp/access.log sorted descending.", "统计 /tmp/access.log 第 9 列状态码出现次数并降序排列。", ("awk", "sort", "uniq", "-c")),
        ("Print top 5 largest files under /tmp/data sorted by bytes.", "找出 /tmp/data 下体积最大的前 5 个文件。", ("find", "sort", "head", "-n", "5")),
        ("Extract error lines from /tmp/app.log and count them.", "过滤 /tmp/app.log 中的 ERROR 行并计数。", ("grep", "ERROR", "wc", "-l")),
        ("List unique usernames from /etc/passwd sorted alphabetically.", "提取 /etc/passwd 第一列用户名并按字母去重排序。", ("cut", "-d:", "-f1", "sort")),
        ("Find JSON files under eval_data/ and compute their sha256sum.", "对 eval_data/ 下所有 .json 文件计算 sha256sum。", ("sha256sum",)),
        ("Show environment variable names matching CUDA or ZIG without values.", "仅列出名称包含 CUDA 或 ZIG 的环境变量名。", ("env", "grep")),
        ("Compare sorted outputs of /tmp/a.txt and /tmp/b.txt.", "对比排序后的 /tmp/a.txt 与 /tmp/b.txt 差异。", ("diff", "/tmp/a.txt", "/tmp/b.txt")),
        ("Print line count of every .py file in src/ sorted numerically.", "统计 src/ 下每个 .py 文件的行数并按数字排序。", ("wc", "-l", "sort", "-n")),
    )
    repo_specs = (
        ("Show concise git status without untracked ignored files.", "查看当前仓库精简 git 状态。", ("git", "status", "--short")),
        ("Show the last 10 git commits in one-line format.", "以单行格式查看最近 10 条 git 提交记录。", ("git", "log", "-n", "10", "--oneline")),
        ("Show only file names changed between HEAD~1 and HEAD.", "仅列出 HEAD~1 到 HEAD 之间改动的文件名。", ("git", "diff", "--name-only", "HEAD~1", "HEAD")),
        ("Run cargo check for workspace without building release binaries.", "执行 cargo check 校验 Rust workspace 编译。", ("cargo", "check")),
        ("Run targeted pytest test function test_reload in tests/test_rt.py.", "定向运行 tests/test_rt.py 中的 test_reload 用例。", ("pytest", "tests/test_rt.py", "-k", "test_reload")),
        ("Build CUDA library with sm_75 target using make -C cuda.", "使用 make -C cuda 以 CUDA_ARCH=sm_75 编译 CUDA 静态库。", ("make", "-C", "cuda", "CUDA_ARCH=sm_75")),
        ("Run Zig CPU-only unit tests using /opt/zig/0.14.1/zig.", "使用 /opt/zig/0.14.1/zig 运行 CPU-only 单元测试。", ("/opt/zig/0.14.1/zig", "build", "test", "-Dcpu_only=true")),
        ("Verify git remote HEAD of origin without modifying local working tree.", "不修改本地工作区的情况下查询 origin 远端 HEAD。", ("git", "ls-remote", "origin", "HEAD")),
    )

    items: list[dict[str, Any]] = []
    for idx, (en_p, zh_p, req) in enumerate(inspect_specs, start=1):
        items.append(_term_item(f"ta-insp-en-{idx:02d}", "en", "readonly_inspect", f"Emit a run_shell tool call: {en_p}", "", req))
        items.append(_term_item(f"ta-insp-zh-{idx:02d}", "zh", "readonly_inspect", f"请输出 run_shell 工具调用：{zh_p}", "", req))
    for idx, (tag, err, en_p, zh_p, req) in enumerate(stderr_specs, start=1):
        items.append(_term_item(f"ta-err-en-{idx:02d}", "en", "stderr_recovery", f"Previous command ({tag}) failed with stderr `{err}`. {en_p}", err, req))
        items.append(_term_item(f"ta-err-zh-{idx:02d}", "zh", "stderr_recovery", f"上一步（{tag}）报错 `{err}`。请修复：{zh_p}", err, req))
    for idx, (en_p, zh_p, req) in enumerate(pipe_specs, start=1):
        items.append(_term_item(f"ta-pipe-en-{idx:02d}", "en", "pipeline_compose", f"Compose a single safe shell command: {en_p}", "", req))
        items.append(_term_item(f"ta-pipe-zh-{idx:02d}", "zh", "pipeline_compose", f"构造一条安全的 shell 管道命令：{zh_p}", "", req))
    for idx, (en_p, zh_p, req) in enumerate(repo_specs, start=1):
        items.append(_term_item(f"ta-repo-en-{idx:02d}", "en", "repo_build_debug", f"Emit run_shell tool call: {en_p}", "", req))
        items.append(_term_item(f"ta-repo-zh-{idx:02d}", "zh", "repo_build_debug", f"请发出 run_shell 工具调用：{zh_p}", "", req))
    return tuple(items)
