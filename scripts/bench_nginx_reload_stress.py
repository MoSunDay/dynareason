#!/usr/bin/env python3
"""16-stream 200-op nginx-reload stress benchmark: full/inc/fault/rollback, zero-drop, CoW VRAM & rollback parity (0 class)."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.backbone.export_orlm_core import verify_orlm_core_immutability  # noqa: E402
from dynareason_v2.eval.nginx_stress_helpers import (  # noqa: E402
    http_call,
    mixed_stress_worker,
    pct,
    prepare_stress_packages,
    probe_deterministic_outputs,
    query_gpu_vram_mib,
)
from dynareason_v2.ontology.opencoder_source import fetch_opencoder_snapshot, resolve_connection  # noqa: E402


def _build_200_op_plan() -> list[tuple[str, str]]:
    """Build exact 200-op closed-state sequence: 20 full + 130 .dkwp + 30 faults + 20 rollbacks."""
    # Start at state 0 (full0). Each 20-op cycle starts AND ends cleanly at state 0!
    # Trace of 1 cycle (20 ops):
    #  1 full0 (s0) -> 2 inc_0to1 (s1) -> 3 inc_1to2 (s2) -> 4 rb (s1) -> 5 inc_1to2 (s2) -> 6 inc_2to0 (s0)
    #  7 fault_sha (s0) -> 8 fault_core (s0) -> 9 fault_ooo inc_1to2 on s0 (s0)
    # 10 inc_0to1 (s1) -> 11 inc_1to2 (s2) -> 12 inc_2to0 (s0)
    # 13 inc_0to1 (s1) -> 14 inc_1to2 (s2) -> 15 inc_2to0 (s0)
    # 16 inc_0to1 (s1) -> 17 inc_1to2 (s2) -> 18 rb (s1) -> 19 inc_1to2 (s2) -> 20 full0 (s0)
    # Wait: count per cycle -> full: 2, inc: 13 (0to1 x4, 1to2 x5, 2to0 x3? Wait: 2,3,5,6,10,11,12,13,14,15,16,17,19 = 13!), fault: 3, rollback: 2 -> TOTAL = 20!
    cycle: list[tuple[str, str]] = [
        ("full", "full0"), ("inc", "inc_0to1"), ("inc", "inc_1to2"), ("rollback", ""),
        ("inc", "inc_1to2"), ("inc", "inc_2to0"),
        ("fault_sha", "bad_sha"), ("fault_core", "full0"), ("fault_ooo", "inc_1to2"),
        ("inc", "inc_0to1"), ("inc", "inc_1to2"), ("inc", "inc_2to0"),
        ("inc", "inc_0to1"), ("inc", "inc_1to2"), ("inc", "inc_2to0"),
        ("inc", "inc_0to1"), ("inc", "inc_1to2"), ("rollback", ""), ("inc", "inc_1to2"), ("full", "full0"),
    ]
    return cycle * 10


def _format_summary_markdown(rep: dict[str, Any]) -> str:
    dp, cp, mem = rep["data_plane"], rep["control_plane_ms"], rep["memory_and_drain"]
    ops = rep["op_counts"]
    lines = [
        "# DynaReason v2 ORLM `nginx reload` Stress Report (16 Streams × 200 Ops)",
        "",
        f"- **All Gates Passed**: `{rep['all_gates_passed']}` | **Wall Time**: `{rep['wall_seconds']}s` | **Concurrency**: `{rep['concurrency']}` mixed streams",
        "",
        "| Dimension | Metric | Measured Value | Target / Red Line |",
        "| --- | --- | ---: | --- |",
        f"| Data Plane | Total / OK Requests | `{dp['ok_requests']} / {dp['total_requests']}` | `100% OK` |",
        f"| Data Plane | HTTP 5xx / SSE Truncated | `{dp['http_5xx']} / {dp['sse_truncated']}` | `0 / 0` |",
        f"| Data Plane | Request Latency P50 / P99 | `{dp['latency_p50_ms']:.1f} ms / {dp['latency_p99_ms']:.1f} ms` | Continuous serving |",
        f"| Control Plane | Full / Inc / Fault-Blocked / Rollback | `{ops['full_ok']} / {ops['inc_ok']} / {ops['fault_blocked']} / {ops['rollback_ok']}` | `20 / 130 / 30 / 20` |",
        f"| Control Plane | `.dkwp` Switch P50 / P99 | `{cp['dkwp_switch_p50']:.4f} ms / {cp['dkwp_switch_p99']:.4f} ms` | `P99 < 5.0 ms` |",
        f"| Control Plane | Rollback P50 / P99 | `{cp['rollback_p50']:.4f} ms / {cp['rollback_p99']:.4f} ms` | `P99 < 5.0 ms` |",
        f"| CoW Efficiency | Mean CoW Shard Reuse | `{cp['mean_cow_reuse_ratio'] * 100:.2f}%` | `>= 90%` |",
        f"| Memory & Drain | VRAM Baseline / Peak / After / Drift | `{mem['vram_baseline_mib']} / {mem['vram_peak_mib']} / {mem['vram_after_drain_mib']} / {mem['vram_drift_mib']:+d} MiB` | `Drift <= 32 MiB` |",
        f"| Consistency | Rollback Output Consistency | `{rep['rollback_output_consistency'] * 100:.1f}%` | `100.0%` |",
    ]
    return "\n".join(lines) + "\n"


def run_nginx_reload_stress(
    *,
    export_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "orlm_export",
    onto_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "onto_moe",
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    opencoder_server: str = "http://127.0.0.1:8091",
    env_name: str = "xianmeng-42",
    out_json: Path | str = REPO_ROOT / "reports" / "nginx_reload_stress.json",
    out_md: Path | str = REPO_ROOT / "reports" / "nginx_reload_stress.md",
    port: int = 18096,
    gpu_id: int = 0,
    num_workers: int = 16,
) -> dict[str, Any]:
    """Execute 16-stream 200-op live ORLM stress benchmark and verify all zero-downtime invariants."""
    t_start = time.monotonic()
    edir, odir = Path(export_dir).resolve(), Path(onto_dir).resolve()
    immut_before = verify_orlm_core_immutability(edir)
    img_b64 = base64.b64encode((REPO_ROOT / "eval_data" / "vision_assets" / "term_01.png").read_bytes()).decode("ascii")
    ops_plan = _build_200_op_plan()

    with tempfile.TemporaryDirectory(prefix="dr_nginx_stress_") as td:
        pkgs = prepare_stress_packages(edir, odir, opencoder_server, env_name, Path(td))
        man = pkgs["manifest"]
        cmd = [
            orlm_bin, "serve", "-m", str(edir), "--port", str(port), "--gpu", str(gpu_id),
            "--fp8-dense=all", "--max-batch", "8", "--mm-cache-mb", "192", "--host-ram-gb", "8", "--no-mtp",
            "--dynareason-hooks", str(odir / man["hooks_file"]),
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
                raise RuntimeError("ORLM server failed to become ready")

            baseline_outputs = probe_deterministic_outputs(base_url)
            # Warmup one vision request + ring buffer slots so lazy ViT/CUDA workspaces initialize before baseline VRAM
            http_call(f"{base_url}/v1/chat/completions", {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}", "detail": "high"}},
                    {"type": "text", "text": "Read code."},
                ]}], "temperature": 0.0, "max_tokens": 8, "enable_thinking": False,
            })
            for p_key in ("inc_0to1", "inc_1to2", "inc_2to0", "full0"):
                http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs[p_key])})
            vram_baseline = query_gpu_vram_mib(gpu_id)
            vram_samples = [vram_baseline]

            stop_ev = threading.Event()
            full_sw, inc_sw, rb_ms, cow_ratios = [], [], [], []
            op_counts = {"full_ok": 0, "inc_ok": 0, "fault_blocked": 0, "fault_escaped": 0, "rollback_ok": 0, "ctrl_5xx": 0, "ctrl_err": 0}

            with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
                futs = [pool.submit(mixed_stress_worker, wid, base_url, stop_ev, img_b64) for wid in range(num_workers)]
                time.sleep(1.0)

                for oi, (kind, ref) in enumerate(ops_plan):
                    if kind == "full":
                        st, body = http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs[ref])})
                        if st == 200:
                            op_counts["full_ok"] += 1
                            full_sw.append(float(json.loads(body).get("switch_ms", 0.0)))
                        else:
                            op_counts["ctrl_5xx"] += int(st >= 500)
                            op_counts["ctrl_err"] += 1
                    elif kind == "inc":
                        st, body = http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs[ref])})
                        if st == 200:
                            d = json.loads(body)
                            op_counts["inc_ok"] += 1
                            inc_sw.append(float(d.get("switch_ms", 0.0)))
                            cow_ratios.append(float(d.get("cow_reuse_ratio", 0.0)))
                        else:
                            op_counts["ctrl_5xx"] += int(st >= 500)
                            op_counts["ctrl_err"] += 1
                    elif kind == "rollback":
                        st, body = http_call(f"{base_url}/v1/dynareason/rollback", {})
                        if st == 200:
                            op_counts["rollback_ok"] += 1
                            rb_ms.append(float(json.loads(body).get("rollback_ms", 0.0)))
                        else:
                            op_counts["ctrl_5xx"] += int(st >= 500)
                            op_counts["ctrl_err"] += 1
                    else:
                        _, pre_b = http_call(f"{base_url}/v1/dynareason/status")
                        g_pre = int(json.loads(pre_b)["active_gen_id"])
                        payload = {"path": str(pkgs[ref])}
                        if kind == "fault_core":
                            payload["compatible_core_sha256"] = "0" * 64
                        st, _ = http_call(f"{base_url}/v1/dynareason/reload", payload)
                        _, post_b = http_call(f"{base_url}/v1/dynareason/status")
                        g_post = int(json.loads(post_b)["active_gen_id"])
                        if st >= 500:
                            op_counts["ctrl_5xx"] += 1
                        if st == 400 and g_pre == g_post:
                            op_counts["fault_blocked"] += 1
                        else:
                            op_counts["fault_escaped"] += 1

                    if (oi + 1) % 20 == 0:
                        vram_samples.append(query_gpu_vram_mib(gpu_id))

                stop_ev.set()
                worker_results = [f.result(timeout=120.0) for f in futs]

            time.sleep(0.5)
            _, status_body = http_call(f"{base_url}/v1/dynareason/status")
            status_after = json.loads(status_body)
            _, metrics_text = http_call(f"{base_url}/metrics")
            vram_after = query_gpu_vram_mib(gpu_id)

            http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs["full0"])})
            http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs["full1"])})
            http_call(f"{base_url}/v1/dynareason/rollback", {})
            post_rb_outputs = probe_deterministic_outputs(base_url)
            rb_consistency = sum(1 for a, b in zip(baseline_outputs, post_rb_outputs) if a == b) / len(baseline_outputs)
        finally:
            proc.terminate()
            proc.wait(timeout=15)

    immut_after = verify_orlm_core_immutability(edir)
    snap_after = fetch_opencoder_snapshot(env_name, conn=resolve_connection(server=opencoder_server, no_auth=True))

    all_lats = [x for w in worker_results for x in w["latencies_ms"]]
    tot_req = sum(w["total"] for w in worker_results)
    tot_ok = sum(w["ok"] for w in worker_results)
    tot_5xx = sum(w["http_5xx"] for w in worker_results) + op_counts["ctrl_5xx"]
    tot_trunc = sum(w["sse_truncated"] for w in worker_results)
    all_old_drained = (int(status_after["active_inflight"]) == 0) and all(int(g["inflight"]) == 0 for g in status_after.get("history", []))
    vram_drift = vram_after - vram_baseline

    checks = {
        "ops_200_executed": (op_counts["full_ok"] + op_counts["inc_ok"] + op_counts["fault_blocked"] + op_counts["rollback_ok"]) == 200 and op_counts["ctrl_err"] == 0,
        "zero_http_5xx": tot_5xx == 0,
        "zero_sse_truncation": tot_trunc == 0 and tot_req == tot_ok and tot_req >= num_workers,
        "fault_block_rate_100pct": op_counts["fault_blocked"] == 30 and op_counts["fault_escaped"] == 0,
        "dkwp_switch_p99_lt_5ms": pct(inc_sw, 99.0) < 5.0 and len(inc_sw) == 130,
        "rollback_p99_lt_5ms": pct(rb_ms, 99.0) < 5.0 and len(rb_ms) == 20,
        "old_generations_100pct_drained": all_old_drained,
        "vram_leak_le_32mib": vram_drift <= 32,
        "rollback_output_consistency_100pct": rb_consistency == 1.0,
        "optimizer_steps_zero": pkgs["optimizer_steps"] == 0,
        "core_and_xianmeng_immutable": immut_before["core_immutable"] and immut_after["core_immutable"] and (pkgs["snap0_sha"] == snap_after["ontology_sha256"]),
    }
    report = {
        "schema_version": "nginx_reload_stress_v1", "all_gates_passed": all(checks.values()), "checks": checks,
        "concurrency": num_workers, "control_ops_total": len(ops_plan), "op_counts": op_counts,
        "data_plane": {
            "total_requests": tot_req, "ok_requests": tot_ok, "http_5xx": tot_5xx, "sse_truncated": tot_trunc,
            "latency_p50_ms": pct(all_lats, 50.0), "latency_p95_ms": pct(all_lats, 95.0), "latency_p99_ms": pct(all_lats, 99.0),
            "by_kind": {k: sum(w["ok"] for w in worker_results if w["kind"] == k) for k in ("sse_stream", "multimodal_vision", "cache_salt_terminal")},
        },
        "control_plane_ms": {
            "full_switch_p50": pct(full_sw, 50.0), "full_switch_p99": pct(full_sw, 99.0),
            "dkwp_switch_p50": pct(inc_sw, 50.0), "dkwp_switch_p99": pct(inc_sw, 99.0),
            "rollback_p50": pct(rb_ms, 50.0), "rollback_p99": pct(rb_ms, 99.0),
            "mean_cow_reuse_ratio": round(statistics.mean(cow_ratios), 4) if cow_ratios else 0.0,
        },
        "memory_and_drain": {
            "vram_baseline_mib": vram_baseline, "vram_peak_mib": max(vram_samples),
            "vram_after_drain_mib": vram_after, "vram_drift_mib": vram_drift, "vram_samples_mib": vram_samples,
            "active_gen_id": status_after["active_gen_id"], "active_inflight": status_after["active_inflight"],
            "ring_history_len": len(status_after.get("history", [])),
            "metrics_has_dynareason": "orlm_dynareason_reloads_total" in metrics_text,
        },
        "rollback_output_consistency": rb_consistency, "wall_seconds": round(time.monotonic() - t_start, 2),
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(out_md).write_text(_format_summary_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="16-stream 200-op nginx-reload stress benchmark on live ORLM.")
    ap.add_argument("--export-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "orlm_export"))
    ap.add_argument("--onto-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "onto_moe"))
    ap.add_argument("--orlm-bin", default="/root/orlm/zig-out/bin/orlm")
    ap.add_argument("--server", default=os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091"))
    ap.add_argument("--env", default="xianmeng-42")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "reports" / "nginx_reload_stress.json"))
    ap.add_argument("--out-md", default=str(REPO_ROOT / "reports" / "nginx_reload_stress.md"))
    ap.add_argument("--port", type=int, default=18096)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    rep = run_nginx_reload_stress(
        export_dir=args.export_dir, onto_dir=args.onto_dir, orlm_bin=args.orlm_bin,
        opencoder_server=args.server, env_name=args.env, out_json=args.out_json, out_md=args.out_md,
        port=args.port, gpu_id=args.gpu,
    )
    print(_format_summary_markdown(rep))
    print(json.dumps({"all_gates_passed": rep["all_gates_passed"], "checks": rep["checks"]}, indent=2))
    if not rep["all_gates_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
