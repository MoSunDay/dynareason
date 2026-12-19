"""Pure-functional 4-to-10-turn consecutive sandbox function-calling trajectory synthesizer (0 class)."""

from __future__ import annotations

import hashlib
import json
import random
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from dynareason_v2.data_pipeline.terminal_synth import run_sandbox_command

_PROJ_NAMES = ("ledger", "dispatch", "metrics", "packer", "quorum", "planner", "codec", "beacon")

LONG_HORIZON_SYS = (
    "You are an autonomous Linux terminal agent supporting multi-step consecutive function calling (up to 10 turns). "
    "Inspect previous <tool_response> outputs and never repeat an already completed command. "
    'When another shell action is needed, respond with ONLY one valid JSON object: '
    '{"name":"run_shell","arguments":{"command":"<single safe bash command>"}}. '
    "Only after all verifications exit 0 (SUITE_PASS or CHECK_OK), respond with a concise plain-text final summary."
)


def format_qwen35_multiturn_tool_chat(
    *,
    system: str,
    user: str,
    turns: Sequence[Mapping[str, Any]],
    final_answer: str,
) -> dict[str, Any]:
    """Build modern multi-turn ChatML with exact per-turn spans for 4-10 consecutive tool calls."""
    segments: list[dict[str, Any]] = [
        {"role": "prompt", "text": f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"}
    ]
    for t in turns:
        call_payload = json.dumps({"name": "run_shell", "arguments": {"command": t["command"]}}, ensure_ascii=False)
        res_payload = json.dumps(
            {"exit_code": int(t["exit_code"]), "stdout": t["stdout"], "stderr": t["stderr"]},
            ensure_ascii=False,
        )
        segments.append({"role": "assistant_tool", "text": f"<|im_start|>assistant\n<think>\n\n</think>\n\n{call_payload}<|im_end|>\n"})
        segments.append({"role": "tool_response", "text": f"<|im_start|>user\n<tool_response>\n{res_payload}\n</tool_response><|im_end|>\n"})
    segments.append({"role": "assistant_final", "text": f"<|im_start|>assistant\n<think>\n\n</think>\n\n{final_answer}<|im_end|>"})
    return {"segments": segments, "text": "".join(seg["text"] for seg in segments), "num_tool_calls": len(turns)}


def unroll_progressive_multiturn_pairs(traj: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Unroll a K-turn trajectory into progressive (prefix_history -> next_assistant_turn) SFT samples."""
    pairs: list[dict[str, Any]] = []
    prefix_parts: list[str] = []
    turn_idx = 0
    for seg in traj["segments"]:
        role = seg["role"]
        txt = seg["text"]
        if role in ("assistant_tool", "assistant_final"):
            # Prompt ends right after `<think>\n\n</think>\n\n`, completion is the tool JSON or final summary + <|im_end|>
            marker = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            assert txt.startswith(marker)
            comp = txt[len(marker) :].rstrip("\n")
            prompt = "".join(prefix_parts) + marker
            pairs.append({
                "category": f"lh_{role}_t{turn_idx}",
                "turn_index": turn_idx,
                "prompt": prompt,
                "completion": comp,
                "text": prompt + comp,
            })
            turn_idx += 1
        prefix_parts.append(txt)
    return pairs


def _setup_multi_bug_sandbox(sbx: Path, rng: random.Random, mod: str) -> dict[str, Any]:
    (sbx / "src").mkdir(parents=True, exist_ok=True)
    (sbx / "logs").mkdir(parents=True, exist_ok=True)
    (sbx / "tests").mkdir(parents=True, exist_ok=True)
    port, a, b, cap = rng.randint(6100, 6900), rng.randint(5, 18), rng.randint(4, 15), rng.randint(50, 90)
    (sbx / "config.json").write_text(json.dumps({"service": mod, "port": port, "cap": cap}, indent=2) + "\n", encoding="utf-8")
    (sbx / "src" / f"{mod}_math.py").write_text(
        f"def blend(x: int, y: int) -> int:\n    return x - y\n\n"
        f"def clamp_val(v: int, limit: int = {cap}) -> int:\n    return max(0, v)\n",
        encoding="utf-8",
    )
    (sbx / "tests" / f"test_{mod}.py").write_text(
        f"import sys\nsys.path.insert(0, 'src')\nfrom {mod}_math import blend, clamp_val\n"
        f"assert blend({a}, {b}) == {a + b}, f'blend mismatch: {{blend({a}, {b})}}'\n"
        f"assert clamp_val({cap + 25}, {cap}) == {cap}, f'clamp mismatch: {{clamp_val({cap + 25}, {cap})}}'\n"
        f"print('SUITE_PASS total={a + b} cap={cap}')\n",
        encoding="utf-8",
    )
    (sbx / "logs" / "ci.log").write_text(
        f"INFO start service={mod} port={port}\nWARN cap_check pending limit={cap}\n"
        f"ERROR test_suite_failed file=tests/test_{mod}.py stage=unit\n",
        encoding="utf-8",
    )
    assert run_sandbox_command(sbx, "git init -q && git add . && git commit -q -m 'base'")["exit_code"] == 0
    return {"mod": mod, "port": port, "a": a, "b": b, "cap": cap}


def _setup_config_triage_sandbox(sbx: Path, rng: random.Random, mod: str) -> dict[str, Any]:
    (sbx / "conf").mkdir(parents=True, exist_ok=True)
    (sbx / "logs").mkdir(parents=True, exist_ok=True)
    (sbx / "scripts").mkdir(parents=True, exist_ok=True)
    port = rng.randint(7100, 7800)
    (sbx / "conf" / f"{mod}.env").write_text(f"SERVICE={mod}\nPORT={port}\nMODE=broken\n", encoding="utf-8")
    (sbx / "logs" / "boot.log").write_text(f"INFO boot {mod}\nERROR invalid_mode expected=ready got=broken\n", encoding="utf-8")
    (sbx / "scripts" / "check.sh").write_text(
        f"#!/usr/bin/env bash\ngrep -q 'MODE=ready' conf/{mod}.env && echo 'CHECK_OK port={port}' || (echo 'FAIL mode' >&2; exit 1)\n",
        encoding="utf-8",
    )
    return {"mod": mod, "port": port}


def synthesize_long_horizon_trajectory(idx: int, *, seed: int = 20260619, target_turns: int = 8) -> dict[str, Any]:
    """Execute a real 4-to-10-turn consecutive sandbox tool-calling workflow with multi-step recovery."""
    rng = random.Random(seed + idx * 7919)
    mod = _PROJ_NAMES[idx % len(_PROJ_NAMES)]
    lang = "zh" if (idx % 2 == 0) else "en"
    n_turns = max(4, min(10, int(target_turns)))
    archetype = "config_triage" if (n_turns <= 5 and idx % 2 == 1) else "multi_bug_repair"

    with tempfile.TemporaryDirectory(prefix="dynareason_lh_") as td:
        sbx = Path(td)
        if archetype == "config_triage":
            meta = _setup_config_triage_sandbox(sbx, rng, mod)
            selected = [
                ("ls -la conf logs scripts", True),
                ("grep -n 'ERROR' logs/boot.log", True),
                ("bash scripts/check.sh", False),
                (f"sed -i 's/MODE=broken/MODE=ready/' conf/{mod}.env && cat conf/{mod}.env", True),
                ("bash scripts/check.sh", True),
            ][:n_turns]
            user_prompt = (
                f"沙盒中 {mod} 服务启动校验失败（见 logs/boot.log）。请连续调用 run_shell 排查日志与 conf/{mod}.env，修复配置直至 scripts/check.sh 输出 CHECK_OK 并返回 exit_code=0。"
                if lang == "zh"
                else f"Service {mod} boot check failed (see logs/boot.log). Chain consecutive run_shell calls to inspect logs and conf/{mod}.env, fix the mode, and verify scripts/check.sh exits 0 (CHECK_OK)."
            )
            final_ans = (
                f"经 {len(selected)} 轮连续工具调用已修复 conf/{mod}.env（MODE=broken -> MODE=ready），scripts/check.sh 返回 CHECK_OK（port={meta['port']}）。"
                if lang == "zh"
                else f"Completed in {len(selected)} consecutive tool calls: fixed conf/{mod}.env (MODE=ready); scripts/check.sh returned CHECK_OK (port={meta['port']})."
            )
        else:
            meta = _setup_multi_bug_sandbox(sbx, rng, mod)
            plan = [
                ("find src tests logs -type f | sort", True),
                ("grep -n 'ERROR' logs/ci.log", True),
                ("cat config.json", True),
                (f"python3 tests/test_{mod}.py", False),
                (f"cat -n src/{mod}_math.py", True),
                (f"sed -i 's/return x - y/return x + y/' src/{mod}_math.py && grep -n 'return' src/{mod}_math.py", True),
                (f"python3 tests/test_{mod}.py", False),
                (f"sed -i 's/return max(0, v)/return min(limit, max(0, v))/' src/{mod}_math.py && grep -n 'min(' src/{mod}_math.py", True),
                (f"python3 tests/test_{mod}.py", True),
                ("git diff --stat && git status --short", True),
            ]
            idx_map = {4: [3, 5, 7, 8], 5: [3, 4, 5, 7, 8], 6: [1, 3, 4, 5, 7, 8], 7: [0, 1, 3, 4, 5, 7, 8], 8: [0, 1, 3, 4, 5, 6, 7, 8], 9: [0, 1, 2, 3, 4, 5, 6, 7, 8], 10: list(range(10))}
            selected = [plan[i] for i in idx_map[n_turns]]
            user_prompt = (
                f"沙盒中 {mod} 项目的 CI 单测失败（见 logs/ci.log）。请连续调用 run_shell 检查工作区、读取日志与代码、修复 src/{mod}_math.py 的全部缺陷并验证 tests/test_{mod}.py 返回 exit_code=0。"
                if lang == "zh"
                else f"CI failed in logs/ci.log for the {mod} project. Chain consecutive run_shell calls to inspect the workspace, read logs/ci.log, run tests/test_{mod}.py, fix all bugs in src/{mod}_math.py, and verify tests/test_{mod}.py exits 0."
            )
            final_ans = (
                f"已通过 {len(selected)} 轮连续工具调用修复 src/{mod}_math.py 的 `blend`（`x + y`）与 `clamp_val` 上界裁剪，tests/test_{mod}.py 返回 SUITE_PASS (exit_code=0，port={meta['port']})。"
                if lang == "zh"
                else f"Completed in {len(selected)} consecutive tool calls: fixed `blend` (`x + y`) and `clamp_val` upper bound in src/{mod}_math.py; tests/test_{mod}.py exited 0 (SUITE_PASS, port={meta['port']})."
            )

        turns: list[dict[str, Any]] = []
        nonzero_recoveries = 0
        for cmd, expect_zero in selected:
            res = run_sandbox_command(sbx, cmd, timeout_sec=3.0)
            if expect_zero:
                assert res["exit_code"] == 0, f"Unexpected failure: {cmd} -> {res}"
            else:
                assert res["exit_code"] != 0, f"Expected failure repro: {cmd}"
                nonzero_recoveries += 1
            turns.append(res)

    chat = format_qwen35_multiturn_tool_chat(system=LONG_HORIZON_SYS, user=user_prompt, turns=turns, final_answer=final_ans)
    return {
        "id": f"lh-{archetype}-{idx:05d}",
        "domain": "terminal_long_horizon",
        "archetype": archetype,
        "lang": lang,
        "num_tool_calls": len(turns),
        "nonzero_recoveries": nonzero_recoveries,
        "final_exit_code": int(turns[-1]["exit_code"]),
        "sandbox_verified": True,
        "turns": turns,
        "segments": chat["segments"],
        "text": chat["text"],
        "sha256": hashlib.sha256(chat["text"].encode("utf-8")).hexdigest()[:16],
    }


def generate_long_horizon_trajectories(
    count: int = 16,
    *,
    seed: int = 20260619,
    turn_schedule: Sequence[int] = (5, 6, 8, 10),
) -> list[dict[str, Any]]:
    """Generate `count` sandbox-verified 5-to-10-turn consecutive function-calling trajectories."""
    return [
        synthesize_long_horizon_trajectory(i, seed=seed, target_turns=turn_schedule[i % len(turn_schedule)])
        for i in range(int(count))
    ]


def evaluate_live_long_horizon_orlm(
    model_dir: Path | str,
    *,
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    port: int = 18094,
    gpu_id: int = 0,
    max_turns: int = 10,
) -> dict[str, Any]:
    """Run an unseen held-out 10-turn multi-bug sandbox workflow live on ORLM and verify consecutive tool calls."""
    import subprocess
    import time
    import urllib.request
    from dynareason_v2.data_pipeline.terminal_synth import is_safe_sandbox_command
    from dynareason_v2.eval.scoring import extract_tool_call

    proc = subprocess.Popen(
        [orlm_bin, "serve", "-m", str(model_dir), "--port", str(port), "--gpu", str(gpu_id), "--bf16-lm-head", "--host-ram-gb", "8", "--no-mtp"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        for _ in range(120):
            try:
                if opener.open(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.3)

        with tempfile.TemporaryDirectory(prefix="live_lh_eval_") as td:
            sbx = Path(td)
            # Held-out project 'router' is NOT in _PROJ_NAMES used during training!
            _setup_multi_bug_sandbox(sbx, random.Random(42), "router")
            msgs: list[dict[str, str]] = [
                {"role": "system", "content": LONG_HORIZON_SYS},
                {"role": "user", "content": "CI failed in logs/ci.log for the router project. Chain consecutive run_shell calls to inspect the workspace, read logs/ci.log, run tests/test_router.py, fix all bugs in src/router_math.py, and verify tests/test_router.py exits 0."},
            ]
            cmds_run: list[str] = []
            suite_passed = False
            final_text = ""
            for _ in range(int(max_turns) + 1):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({"messages": msgs, "temperature": 0.0, "max_tokens": 160, "enable_thinking": False}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST",
                )
                resp = json.loads(opener.open(req, timeout=30).read().decode())
                txt = str(resp["choices"][0]["message"].get("content", "")).strip()
                tc = extract_tool_call(txt)
                msgs.append({"role": "assistant", "content": txt})
                if not tc:
                    final_text = txt
                    break
                cmd = str(tc["arguments"]["command"])
                cmds_run.append(cmd)
                safe, why = is_safe_sandbox_command(cmd)
                res = run_sandbox_command(sbx, cmd, timeout_sec=3.0) if safe else {"exit_code": -1, "stdout": "", "stderr": f"blocked:{why}"}
                if res["exit_code"] == 0 and "SUITE_PASS" in res["stdout"]:
                    suite_passed = True
                msgs.append({"role": "user", "content": f"<tool_response>\n{json.dumps(res)}\n</tool_response>"})
            unique_cmds = len(set(cmds_run))
            return {
                "held_out_project": "router",
                "total_tool_calls": len(cmds_run),
                "unique_tool_calls": unique_cmds,
                "suite_passed": suite_passed,
                "terminated_cleanly": bool(final_text),
                "commands": cmds_run,
                "final_summary": final_text[:200],
                "passed": suite_passed and unique_cmds >= 4 and bool(final_text),
            }
    finally:
        proc.terminate()
        proc.wait(timeout=10)
