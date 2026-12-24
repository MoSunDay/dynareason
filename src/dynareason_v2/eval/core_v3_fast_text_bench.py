"""Pure-functional helpers for 11-3 Core-v3-Fast (350M) pure-text scorecard & 200-op nginx stress (0 class)."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from dynareason_v2.eval.nginx_stress_helpers import (
    http_call,
    pct,
    prepare_stress_packages,
    probe_deterministic_outputs,
    query_gpu_vram_mib,
    stream_sse_request,
)

BASH_TOOL_SPEC: list[dict[str, Any]] = [{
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


def _pure_text_stress_worker(wid: int, base_url: str, stop_ev: threading.Event) -> dict[str, Any]:
    """Run continuous pure-text SSE / cache_salt terminal streams during 200-op live reload stress."""
    kind = "sse_stream" if (wid % 2 == 0) else "cache_salt_terminal"
    ok, http_5xx, trunc, lats = 0, 0, 0, []
    idx = 0
    while not stop_ev.is_set():
        idx += 1
        if kind == "sse_stream":
            payload = {
                "model": "orlm_export",
                "messages": [{"role": "user", "content": f"Briefly explain exit code 0 in Linux (req {wid}-{idx})."}],
                "temperature": 0.0, "max_tokens": 24, "enable_thinking": False, "stream": True,
            }
            r = stream_sse_request(f"{base_url}/v1/chat/completions", payload, timeout=60.0)
            lats.append(float(r.get("latency_ms", 0.0)))
            if int(r.get("status", 0)) == 200 and bool(r.get("done", False)):
                ok += 1
            else:
                if int(r.get("status", 0)) >= 500 or int(r.get("status", 0)) == 0:
                    http_5xx += 1
                if not bool(r.get("done", False)):
                    trunc += 1
        else:
            t0 = time.monotonic()
            st, body = http_call(f"{base_url}/v1/chat/completions", {
                "model": "orlm_export",
                "cache_salt": f"core_v3_term_{wid}",
                "messages": [{"role": "user", "content": f"Check disk usage step {idx}."}],
                "temperature": 0.0, "max_tokens": 24, "enable_thinking": False, "stream": False,
            }, timeout=60.0)
            lats.append((time.monotonic() - t0) * 1000.0)
            if st == 200 and '"choices"' in body:
                ok += 1
            elif st >= 500 or st == 0:
                http_5xx += 1
    return {"kind": kind, "ok": ok, "http_5xx": http_5xx, "trunc": trunc, "lats": lats}


def build_200_op_plan() -> list[tuple[str, str]]:
    """Closed 200-op control plan: 20 full + 130 .dkwp + 30 fault-blocked + 20 O(1) rollbacks."""
    cycle: list[tuple[str, str]] = [
        ("full", "full0"), ("inc", "inc_0to1"), ("inc", "inc_1to2"), ("rollback", ""),
        ("inc", "inc_1to2"), ("inc", "inc_2to0"),
        ("fault_sha", "bad_sha"), ("fault_core", "full0"), ("fault_ooo", "inc_1to2"),
        ("inc", "inc_0to1"), ("inc", "inc_1to2"), ("inc", "inc_2to0"),
        ("inc", "inc_0to1"), ("inc", "inc_1to2"), ("inc", "inc_2to0"),
        ("inc", "inc_0to1"), ("inc", "inc_1to2"), ("rollback", ""), ("inc", "inc_1to2"), ("full", "full0"),
    ]
    return cycle * 10


def run_pure_text_nginx_stress(
    *,
    export_dir: Path,
    onto_dir: Path,
    orlm_bin: str,
    opencoder_server: str,
    env_name: str = "xianmeng-42",
    port: int = 18097,
    gpu_id: int = 0,
    num_workers: int = 16,
) -> dict[str, Any]:
    """Run 16-stream 200-op pure-text nginx-reload stress benchmark on Core-v3-Fast (350M)."""
    t_start = time.monotonic()
    ops_plan = build_200_op_plan()
    with tempfile.TemporaryDirectory(prefix="dr_v3_stress_") as td:
        pkgs = prepare_stress_packages(export_dir, onto_dir, opencoder_server, env_name, Path(td))
        man = pkgs["manifest"]
        cmd = [
            orlm_bin, "serve", "-m", str(export_dir), "--host", "127.0.0.1", "--port", str(port), "--gpu", str(gpu_id),
            "--bf16-lm-head", "--fp8-dense=safe", "--max-batch", "8", "--no-vision", "--host-ram-gb", "2", "--no-mtp",
            "--dynareason-hooks", str(onto_dir / man["hooks_file"]),
            "--dynareason-dkw", str(pkgs["full0"]), "--dynareason-top-k", "2",
            "--dynareason-abstain", str(man["abstain_threshold"]),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base_url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(180):
                st, body = http_call(f"{base_url}/health", timeout=2.0)
                if st == 200 and '"ok"' in body:
                    break
                time.sleep(0.3)
            else:
                raise RuntimeError("Temp ORLM stress server failed to start")

            baseline_out = probe_deterministic_outputs(base_url)
            for pk in ("full0", "full0", "inc_0to1", "inc_1to2", "inc_2to0", "full0", "full0", "inc_0to1", "inc_1to2", "inc_2to0", "full0", "full0", "inc_0to1", "inc_1to2", "inc_2to0", "full0"):
                http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs[pk])})
            stop_ev = threading.Event()
            full_sw, inc_sw, rb_ms, cow_ratios = [], [], [], []
            oc = {"full_ok": 0, "inc_ok": 0, "fault_blocked": 0, "fault_escaped": 0, "rollback_ok": 0, "ctrl_5xx": 0, "ctrl_err": 0}
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
                futs = [pool.submit(_pure_text_stress_worker, wid, base_url, stop_ev) for wid in range(num_workers)]
                time.sleep(1.5)
                vram_base = query_gpu_vram_mib(gpu_id)
                vram_samples = [vram_base]
                for oi, (kind, ref) in enumerate(ops_plan):
                    if kind in ("full", "inc"):
                        st, body = http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs[ref])})
                        if st == 200:
                            d = json.loads(body)
                            if kind == "full":
                                oc["full_ok"] += 1; full_sw.append(float(d.get("switch_ms", 0.0)))
                            else:
                                oc["inc_ok"] += 1; inc_sw.append(float(d.get("switch_ms", 0.0))); cow_ratios.append(float(d.get("cow_reuse_ratio", 0.0)))
                        else:
                            oc["ctrl_5xx"] += int(st >= 500); oc["ctrl_err"] += 1
                    elif kind == "rollback":
                        st, body = http_call(f"{base_url}/v1/dynareason/rollback", {})
                        if st == 200:
                            oc["rollback_ok"] += 1; rb_ms.append(float(json.loads(body).get("rollback_ms", json.loads(body).get("switch_ms", 0.0))))
                        else:
                            oc["ctrl_5xx"] += int(st >= 500); oc["ctrl_err"] += 1
                    elif kind == "fault_sha":
                        st, _ = http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs["bad_sha"])})
                        oc["fault_blocked" if 400 <= st < 500 else "fault_escaped"] += 1
                    elif kind == "fault_core":
                        st, _ = http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs["full0"]), "compatible_core_sha256": "0" * 64})
                        oc["fault_blocked" if 400 <= st < 500 else "fault_escaped"] += 1
                    elif kind == "fault_ooo":
                        st, _ = http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs["inc_1to2"])})
                        oc["fault_blocked" if 400 <= st < 500 else "fault_escaped"] += 1
                    if (oi + 1) % 20 == 0:
                        vram_samples.append(query_gpu_vram_mib(gpu_id))
                stop_ev.set()
                wres = [f.result() for f in futs]

            http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs["full0"])})
            time.sleep(0.5)
            vram_after = query_gpu_vram_mib(gpu_id)
            vram_drift = vram_after - vram_base
            post_out = probe_deterministic_outputs(base_url)
            rb_cons = sum(1 for a, b in zip(baseline_out, post_out) if a == b) / max(1, len(baseline_out))
            _, status_raw = http_call(f"{base_url}/v1/dynareason/status")
            st_after = json.loads(status_raw)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except Exception:
                proc.kill()

    tot_ok = sum(w["ok"] for w in wres)
    tot_5xx = sum(w["http_5xx"] for w in wres)
    tot_trunc = sum(w["trunc"] for w in wres)
    all_lats = [x for w in wres for x in w["lats"]]
    checks = {
        "zero_http_5xx": tot_5xx == 0 and oc["ctrl_5xx"] == 0,
        "zero_sse_truncated": tot_trunc == 0,
        "all_200_ops_clean": oc["full_ok"] == 20 and oc["inc_ok"] == 130 and oc["fault_blocked"] == 30 and oc["rollback_ok"] == 20 and oc["fault_escaped"] == 0,
        "dkwp_switch_p99_lt_5ms": pct(inc_sw, 99.0) < 5.0,
        "rollback_p99_lt_5ms": pct(rb_ms, 99.0) < 5.0,
        "cow_reuse_ge_90pct": (statistics.mean(cow_ratios) if cow_ratios else 0.0) >= 0.90,
        "vram_drift_le_32mib": vram_drift <= 32,
        "rollback_output_100pct_consistent": rb_cons >= 1.0,
    }
    return {
        "all_gates_passed": all(checks.values()), "checks": checks,
        "concurrency": num_workers, "control_ops_total": len(ops_plan), "op_counts": oc,
        "data_plane": {"ok_requests": tot_ok, "http_5xx": tot_5xx, "sse_truncated": tot_trunc, "latency_p50_ms": pct(all_lats, 50.0), "latency_p99_ms": pct(all_lats, 99.0)},
        "control_plane_ms": {"full_p50": pct(full_sw, 50.0), "dkwp_p50": pct(inc_sw, 50.0), "dkwp_p99": pct(inc_sw, 99.0), "rollback_p50": pct(rb_ms, 50.0), "rollback_p99": pct(rb_ms, 99.0), "mean_cow_reuse_ratio": round(statistics.mean(cow_ratios), 4) if cow_ratios else 0.0},
        "memory_and_drain": {"vram_baseline_mib": vram_base, "vram_peak_mib": max(vram_samples), "vram_after_drain_mib": vram_after, "vram_drift_mib": vram_drift, "active_gen_id": st_after.get("active_gen_id"), "active_inflight": st_after.get("active_inflight")},
        "rollback_output_consistency": rb_cons, "wall_seconds": round(time.monotonic() - t_start, 2),
    }


def run_orlm_speed_and_vram_bench(export_dir: Path, orlm_bin: str, gpu_id: int = 0) -> dict[str, float]:
    """Run native ORLM CUDA bench (--fp8-dense=safe --no-vision --no-mtp) for decode tok/s & 32K resident VRAM."""
    pb = subprocess.run(
        [orlm_bin, "bench", "-m", str(export_dir), "--gpu", str(gpu_id), "--bf16-lm-head", "--fp8-dense=safe", "--no-mtp", "--no-vision", "--host-ram-gb", "1"],
        capture_output=True, text=True, errors="replace", check=True,
    )
    txt = pb.stderr + "\n" + pb.stdout
    ms = re.search(r"\[BENCH short\].*?gen=(\d+)\s+decode=([0-9.]+)\s*tok/s", txt)
    m4 = re.search(r"\[BENCH ctx=4096\].*?gen=(\d+)\s+decode=([0-9.]+)\s*tok/s", txt)
    m32 = re.search(r"\[BENCH ctx=32768\].*?gen=(\d+)\s+decode=([0-9.]+)\s*tok/s", txt)
    mw = re.search(r"weights=([0-9.]+)GB,\s*scratch=([0-9.]+)GB", txt)
    w_gb, s_gb = (float(mw.group(1)), float(mw.group(2))) if mw else (0.0, 0.0)
    short_gen, short_tps = (int(ms.group(1)), float(ms.group(2))) if ms else (0, 0.0)
    c4_gen, c4_tps = (int(m4.group(1)), float(m4.group(2))) if m4 else (0, 0.0)
    c32_tps = float(m32.group(2)) if m32 else 0.0
    return {
        "decode_short_gen_tokens": short_gen,
        "decode_short_tok_s": short_tps if short_gen >= 16 else c4_tps,
        "decode_ctx4096_gen_tokens": c4_gen,
        "decode_ctx4096_tok_s": c4_tps,
        "decode_ctx32768_tok_s": c32_tps,
        "orlm_weights_gb": w_gb, "orlm_scratch_gb": s_gb,
        "orlm_resident_32k_kv_gb": round(w_gb + s_gb + 0.131, 3),
    }


def _opencoder_cli_json(server: str, args: list[str]) -> dict[str, Any]:
    out = subprocess.check_output(["opencoder-cli", "--server", server, "--no-auth", *args], text=True, timeout=60)
    return json.loads(out)


def verify_live_opencoder_and_reload(
    *,
    orlm_base: str,
    opencoder_server: str,
    node_id: str,
    live_dkw_path: Path,
    model_id: str = "orlm_export",
    provider_model: str = "orlm-dynareason/orlm_export",
) -> dict[str, Any]:
    """Verify cut-over live :8081 ORLM service: status/validate/reload/rollback, SSE+non-SSE tool_calls, CN/EN Q&A & real OpenCoder multi-turn session."""
    st_code, st_raw = http_call(f"{orlm_base}/v1/dynareason/status")
    assert st_code == 200, f"status failed: {st_code} {st_raw}"
    dr_status = json.loads(st_raw)
    assert dr_status.get("enabled") is True and int(dr_status.get("active_experts", 0)) >= 1
    v_code, v_raw = http_call(f"{orlm_base}/v1/dynareason/validate", {"path": str(live_dkw_path)})
    assert v_code == 200 and json.loads(v_raw).get("valid") is True
    # Live zero-downtime reload + O(1) rollback check on :8081
    rl_code, rl_raw = http_call(f"{orlm_base}/v1/dynareason/reload", {"path": str(live_dkw_path)})
    rb_code, rb_raw = http_call(f"{orlm_base}/v1/dynareason/rollback", {})
    assert rl_code == 200 and rb_code == 200

    # Non-streaming + SSE OpenAI tool_calls
    ns_code, ns_raw = http_call(f"{orlm_base}/v1/chat/completions", {
        "model": model_id, "messages": [{"role": "user", "content": "Check the current directory files using the bash tool."}],
        "tools": BASH_TOOL_SPEC, "enable_thinking": True, "temperature": 0.0, "max_tokens": 128, "stream": False,
    })
    assert ns_code == 200
    ns_ch = json.loads(ns_raw)["choices"][0]
    ns_calls = (ns_ch.get("message") or {}).get("tool_calls") or []
    assert ns_ch.get("finish_reason") == "tool_calls" and len(ns_calls) >= 1 and ns_calls[0]["function"]["name"] == "bash"

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"{orlm_base}/v1/chat/completions",
        data=json.dumps({
            "model": model_id, "messages": [{"role": "user", "content": "Check the current directory files using the bash tool."}],
            "tools": BASH_TOOL_SPEC, "enable_thinking": True, "temperature": 0.0, "max_tokens": 128, "stream": True,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    sse_tc, sse_done, sse_fr = [], False, []
    with opener.open(req, timeout=60) as resp:
        for ln in resp.read().decode("utf-8", errors="replace").splitlines():
            if not ln.startswith("data: "):
                continue
            d = ln[6:].strip()
            if d == "[DONE]":
                sse_done = True; continue
            ch = json.loads(d)["choices"][0]
            if (ch.get("delta") or {}).get("tool_calls"):
                sse_tc.extend(ch["delta"]["tool_calls"])
            if ch.get("finish_reason"):
                sse_fr.append(ch["finish_reason"])
    assert sse_done and sse_fr and sse_fr[-1] == "tool_calls" and sse_tc and sse_tc[0]["function"]["name"] == "bash"

    # Basic CN/EN live conversational check
    qa_samples = []
    for q in ("用中文简短解释为什么需要 O(1) 回滚。", "In one sentence, what does `git status` show?"):
        qc, qraw = http_call(f"{orlm_base}/v1/chat/completions", {
            "model": model_id, "messages": [{"role": "user", "content": q}],
            "enable_thinking": False, "temperature": 0.0, "max_tokens": 96, "stream": False,
        })
        assert qc == 200
        ans = str((json.loads(qraw)["choices"][0].get("message") or {}).get("content") or "").strip()
        qa_samples.append({"q": q, "a": ans, "ok": (len(ans) >= 8) and ("{" not in ans) and ("</think>" not in ans) and ("run_shell" not in ans) and ('"command"' not in ans)})

    # Real OpenCoder multi-turn Bash session on node04!
    sandbox = Path(tempfile.mkdtemp(prefix="sandbox_v3_"))
    sid: str | None = None
    try:
        (sandbox / "step1_pointer.txt").write_text("target=step2_secret_719.txt\nfirst_num=28\n", encoding="utf-8")
        (sandbox / "step2_secret_719.txt").write_text("second_num=14\ntoken=DR_ORLM_OK\n", encoding="utf-8")
        os.chmod(sandbox, 0o755)
        for p in sandbox.iterdir():
            os.chmod(p, 0o644)

        _, m0 = http_call(f"{orlm_base}/metrics")
        before_ok = next((int(float(l.split()[-1])) for l in m0.splitlines() if l.startswith('orlm_requests_total{endpoint="chat",status="ok"}')), 0)
        sid = _opencoder_cli_json(opencoder_server, ["session", "create", "--json", json.dumps({"agent": "test", "model": provider_model, "node_id": node_id})])["id"]
        prompt = (
            f"Use the bash tool step by step in {sandbox}:\n"
            f"Step 1: run `cat {sandbox}/step1_pointer.txt` to discover the target filename and first_num.\n"
            f"Step 2: AFTER seeing Step 1 output, run `cat {sandbox}/<target>` to read second_num and token.\n"
            "Step 3: reply with ONLY `<token> <sum>` where sum = first_num + second_num."
        )
        _opencoder_cli_json(opencoder_server, ["session", "prompt", sid, "--json", json.dumps({"prompt": prompt})])
        snap: dict[str, Any] = {}
        for _ in range(60):
            time.sleep(1.0)
            snap = _opencoder_cli_json(opencoder_server, ["session", "get", sid])
            ms = snap.get("messages") or []
            la = next((m for m in reversed(ms) if m.get("role") == "assistant"), None)
            has_t = any(b.get("kind") == "tool_use" for b in (la.get("blocks") or [])) if la else True
            if (not snap.get("draining")) and len(ms) >= 4 and (not has_t):
                break
        _, m1 = http_call(f"{orlm_base}/metrics")
        after_ok = next((int(float(l.split()[-1])) for l in m1.splitlines() if l.startswith('orlm_requests_total{endpoint="chat",status="ok"}')), 0)
        asst = [m for m in (snap.get("messages") or []) if m.get("role") == "assistant"]
        t_rounds = [m for m in asst if any(b.get("kind") == "tool_use" for b in (m.get("blocks") or []))]
        t_uses = [b for m in t_rounds for b in (m.get("blocks") or []) if b.get("kind") == "tool_use"]
        final_txt = " ".join(b.get("text", "") for b in (asst[-1].get("blocks") or []) if b.get("kind") == "text").strip() if asst else ""
        oc_ok = (after_ok - before_ok >= 3) and (len(t_rounds) >= 2) and ("DR_ORLM_OK" in final_txt) and ("42" in final_txt)
        return {
            "ok": oc_ok and all(s["ok"] for s in qa_samples),
            "dynareason_status": {"enabled": dr_status["enabled"], "active_experts": dr_status["active_experts"], "active_kb_sha256": dr_status.get("active_kb_sha256"), "validate_ok": True, "live_reload_switch_ms": json.loads(rl_raw).get("switch_ms"), "live_rollback_switch_ms": json.loads(rb_raw).get("rollback_ms", json.loads(rb_raw).get("switch_ms"))},
            "non_streaming_tool_calls": {"finish_reason": ns_ch["finish_reason"], "first_name": ns_calls[0]["function"]["name"], "first_args": json.loads(ns_calls[0]["function"]["arguments"])},
            "streaming_sse_tool_calls": {"saw_done": sse_done, "finish_reason": sse_fr[-1], "first_name": sse_tc[0]["function"]["name"]},
            "basic_cn_en_qa": qa_samples,
            "opencoder_multiturn_session": {"ok": oc_ok, "session_id": sid, "orlm_chat_delta": after_ok - before_ok, "assistant_turns": len(asst), "sequential_tool_rounds": len(t_rounds), "total_tool_uses": len(t_uses), "tool_ids": [tu.get("id") for tu in t_uses], "final_reply": final_txt},
        }
    finally:
        if sid is not None:
            subprocess.run(["opencoder-cli", "--server", opencoder_server, "--no-auth", "session", "delete", sid], capture_output=True)
        shutil.rmtree(sandbox, ignore_errors=True)
