#!/usr/bin/env python3
"""End-to-end verification of ORLM OpenAI tool_calls/SSE and live OpenCoder multi-turn Bash."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

BASH_TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command and return stdout/stderr.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "Shell command"}},
            "required": ["command"],
        },
    },
}]


def http_get_text(url: str, timeout: float = 15.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_post_raw(url: str, payload: dict[str, Any], timeout: float = 60.0) -> str:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def read_orlm_chat_ok_count(orlm_base: str) -> int:
    for line in http_get_text(f"{orlm_base}/metrics").splitlines():
        if line.startswith('orlm_requests_total{endpoint="chat",status="ok"}'):
            return int(float(line.split()[-1]))
    return 0


def check_dynareason_status(orlm_base: str, dkw_path: str) -> dict[str, Any]:
    status = json.loads(http_get_text(f"{orlm_base}/v1/dynareason/status"))
    assert status.get("enabled") is True and int(status.get("active_experts", 0)) >= 1, f"bad status: {status}"
    val_ok = None
    if dkw_path and Path(dkw_path).is_file():
        val = json.loads(http_post_raw(f"{orlm_base}/v1/dynareason/validate", {"path": dkw_path}))
        assert val.get("valid") is True, f"validate failed: {val}"
        val_ok = True
    return {
        "enabled": status["enabled"],
        "active_gen_id": status.get("active_gen_id"),
        "active_experts": status.get("active_experts"),
        "active_kb_sha256": status.get("active_kb_sha256"),
        "validate_ok": val_ok,
    }


def check_non_streaming_tool_calls(orlm_base: str, model_id: str) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Check the current directory files using the bash tool."}],
        "tools": BASH_TOOLS,
        "enable_thinking": True,
        "temperature": 0.0,
        "max_tokens": 512,
        "stream": False,
    }
    choice = json.loads(http_post_raw(f"{orlm_base}/v1/chat/completions", payload))["choices"][0]
    calls = (choice.get("message") or {}).get("tool_calls") or []
    assert choice.get("finish_reason") == "tool_calls" and len(calls) >= 1, f"bad response: {choice}"
    fn = calls[0]["function"]
    args = json.loads(fn["arguments"])
    assert fn["name"] == "bash" and isinstance(args.get("command"), str), f"bad call: {calls[0]}"
    return {
        "finish_reason": choice["finish_reason"],
        "tool_call_count": len(calls),
        "first_id": calls[0]["id"],
        "first_name": fn["name"],
        "first_args": args,
    }


def check_streaming_sse_tool_calls(orlm_base: str, model_id: str) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Check the current directory files using the bash tool."}],
        "tools": BASH_TOOLS,
        "enable_thinking": True,
        "temperature": 0.0,
        "max_tokens": 512,
        "stream": True,
    }
    tool_chunks: list[dict[str, Any]] = []
    finish_reasons: list[str] = []
    saw_done = False
    for line in http_post_raw(f"{orlm_base}/v1/chat/completions", payload).splitlines():
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            saw_done = True
            continue
        ch = json.loads(data)["choices"][0]
        if (ch.get("delta") or {}).get("tool_calls"):
            tool_chunks.extend(ch["delta"]["tool_calls"])
        if ch.get("finish_reason"):
            finish_reasons.append(ch["finish_reason"])
    assert saw_done and finish_reasons and finish_reasons[-1] == "tool_calls" and len(tool_chunks) >= 1, (
        f"bad SSE: done={saw_done} reasons={finish_reasons} chunks={tool_chunks}"
    )
    fn = tool_chunks[0]["function"]
    args = json.loads(fn["arguments"])
    assert fn["name"] == "bash" and isinstance(args.get("command"), str), f"bad SSE call: {tool_chunks[0]}"
    return {
        "saw_done": saw_done,
        "finish_reason": finish_reasons[-1],
        "tool_call_count": len(tool_chunks),
        "first_id": tool_chunks[0]["id"],
        "first_name": fn["name"],
        "first_args": args,
    }


def run_cli(server: str, args: list[str]) -> Any:
    out = subprocess.check_output(["opencoder-cli", "--server", server, "--no-auth", *args], text=True)
    return json.loads(out) if out.strip() else {}


def check_opencoder_multiturn_session(
    orlm_base: str,
    opencoder_server: str,
    node_id: str,
    agent_name: str,
    provider_model: str,
    expected_model_id: str,
) -> dict[str, Any]:
    sandbox = Path(tempfile.mkdtemp(prefix="orlm_oc_verify_"))
    sid: str | None = None
    try:
        (sandbox / "step1_pointer.txt").write_text("target=step2_secret_719.txt\nfirst_num=28\n")
        (sandbox / "step2_secret_719.txt").write_text("second_num=14\ntoken=DR_ORLM_OK\n")
        os.chmod(sandbox, 0o755)
        for p in sandbox.iterdir():
            os.chmod(p, 0o644)

        before_ok = read_orlm_chat_ok_count(orlm_base)
        sid = run_cli(
            opencoder_server,
            ["session", "create", "--json", json.dumps({"agent": agent_name, "model": provider_model, "node_id": node_id})],
        )["id"]
        prompt = (
            f"Use the bash tool step by step in {sandbox}:\n"
            f"Step 1: run `cat {sandbox}/step1_pointer.txt` to discover the target filename and first_num.\n"
            f"Step 2: AFTER seeing Step 1 output, run `cat {sandbox}/<target>` to read second_num and token.\n"
            "Step 3: reply with ONLY `<token> <sum>` where sum = first_num + second_num."
        )
        run_cli(opencoder_server, ["session", "prompt", sid, "--json", json.dumps({"prompt": prompt})])

        snapshot: dict[str, Any] = {}
        for _ in range(60):
            time.sleep(1.0)
            snapshot = run_cli(opencoder_server, ["session", "get", sid])
            if not snapshot.get("draining") and len(snapshot.get("messages") or []) >= 4:
                break

        after_ok = read_orlm_chat_ok_count(orlm_base)
        assistant_msgs = [m for m in (snapshot.get("messages") or []) if m.get("role") == "assistant"]
        tool_rounds = [m for m in assistant_msgs if any(b.get("kind") == "tool_use" for b in (m.get("blocks") or []))]
        tool_uses = [b for m in tool_rounds for b in (m.get("blocks") or []) if b.get("kind") == "tool_use"]
        final_text = " ".join(
            b.get("text", "") for b in (assistant_msgs[-1].get("blocks") or []) if b.get("kind") == "text"
        ).strip() if assistant_msgs else ""

        assert after_ok - before_ok >= 3, f"expected >=3 ORLM calls, got {after_ok - before_ok}"
        assert all(m.get("model") == expected_model_id for m in assistant_msgs), f"bad models: {assistant_msgs}"
        assert len(tool_rounds) >= 2, f"expected >=2 sequential tool rounds, got {len(tool_rounds)}"
        assert all(str(tu.get("id", "")).startswith("call_orlm_") for tu in tool_uses), f"bad ids: {tool_uses}"
        assert "DR_ORLM_OK" in final_text and "42" in final_text, f"unexpected final_reply: {final_text!r}"

        return {
            "session_id": sid,
            "orlm_chat_delta": after_ok - before_ok,
            "assistant_turns": len(assistant_msgs),
            "sequential_tool_rounds": len(tool_rounds),
            "total_tool_uses": len(tool_uses),
            "tool_ids": [tu.get("id") for tu in tool_uses],
            "final_reply": final_text,
        }
    finally:
        if sid is not None:
            subprocess.run(["opencoder-cli", "--server", opencoder_server, "--no-auth", "session", "delete", sid], capture_output=True)
        shutil.rmtree(sandbox, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify ORLM tool_calls/SSE + live OpenCoder multi-turn Bash.")
    parser.add_argument("--orlm-base", default=os.environ.get("ORLM_BASE_URL", "http://127.0.0.1:8081"))
    parser.add_argument("--opencoder-server", default=os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091"))
    parser.add_argument("--node-id", default=os.environ.get("OPENCODER_NODE_ID", "node-01M1V4D6HHP3F0WRNSR105KZXV"))
    parser.add_argument("--agent", default="test")
    parser.add_argument("--provider-model", default="orlm-dynareason/orlm_export")
    parser.add_argument("--model-id", default="orlm_export")
    parser.add_argument("--dkw-path", default="artifacts/core_v2/live/xianmeng42_live.dkw")
    parser.add_argument("--report", default="reports/opencoder_orlm_chat_verify.json")
    args = parser.parse_args()

    t0 = time.monotonic()
    result = {
        "ok": True,
        "dynareason_status": check_dynareason_status(args.orlm_base, args.dkw_path),
        "non_streaming_tool_calls": check_non_streaming_tool_calls(args.orlm_base, args.model_id),
        "streaming_sse_tool_calls": check_streaming_sse_tool_calls(args.orlm_base, args.model_id),
        "opencoder_multiturn_session": check_opencoder_multiturn_session(
            args.orlm_base, args.opencoder_server, args.node_id, args.agent, args.provider_model, args.model_id
        ),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
