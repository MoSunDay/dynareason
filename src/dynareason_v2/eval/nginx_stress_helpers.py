"""Pure-functional helpers for 16-stream 200-op nginx-reload stress benchmark (0 class)."""

from __future__ import annotations

import gc
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import torch

from dynareason_v2.compiler.incremental_compile import compile_full_dkw, compile_incremental_dkwp
from dynareason_v2.compiler.phase1_artifacts import load_phase1_artifacts
from dynareason_v2.compiler.qwen35_frozen_tail import load_frozen_qwen35_tail, make_qwen35_embed_text_fn
from dynareason_v2.ontology.opencoder_source import fetch_opencoder_snapshot, resolve_connection
from dynareason_v2.ontology.schema import make_snapshot


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(float(s[idx]), 4)


def query_gpu_vram_mib(gpu_id: int = 0) -> int:
    proc = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return int(proc.stdout.strip().splitlines()[0].strip())


def http_call(url: str, payload: dict[str, Any] | None = None, timeout: float = 60.0) -> tuple[int, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST")
        req.add_header("Content-Type", "application/json")
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError) as exc:
        return 0, str(exc)


def stream_sse_request(url: str, payload: dict[str, Any], timeout: float = 90.0) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    t0 = time.monotonic()
    chunks, seen_done, text_len = 0, False, 0
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(resp.status)
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8", errors="replace").strip()
                if not ln.startswith("data:"):
                    continue
                body = ln[5:].strip()
                if body == "[DONE]":
                    seen_done = True
                    break
                obj = json.loads(body)
                chunks += 1
                delta = obj.get("choices", [{}])[0].get("delta", {})
                text_len += len(str(delta.get("content") or ""))
    except urllib.error.HTTPError as exc:
        return {"status": int(exc.code), "done": False, "chunks": 0, "latency_ms": (time.monotonic() - t0) * 1000.0}
    except Exception as exc:
        return {"status": 599, "done": False, "chunks": chunks, "error": str(exc), "latency_ms": (time.monotonic() - t0) * 1000.0}
    return {"status": status, "done": seen_done, "chunks": chunks, "text_len": text_len, "latency_ms": (time.monotonic() - t0) * 1000.0}


def _mutate_entities(snap: dict[str, Any], indices: tuple[int, ...], tag: str) -> dict[str, Any]:
    ents = [dict(e) for e in snap["entities"]]
    for ei in indices:
        ents[ei] = {**ents[ei], "attributes": {**dict(ents[ei].get("attributes", {})), "stress_rev": tag}}
    return make_snapshot(
        env_key=snap["env_key"], source=snap["source"],
        entity_types=snap["entity_types"], relation_types=snap["relation_types"],
        attribute_defs=snap["attribute_defs"], actions=snap["actions"],
        aspects=snap.get("aspects", ()), entities=ents, relations=snap["relations"],
        rule_clauses=snap.get("rule_clauses", ()),
    )


def prepare_stress_packages(
    export_dir: Path, onto_dir: Path, opencoder_server: str, env_name: str, work_dir: Path,
) -> dict[str, Any]:
    """Pre-compile closed 3-state .dkw/.dkwp v2 ring (full0 -> snap1 -> snap2 -> full0) + bad_sha fault pkg (opt=0)."""
    torch.set_num_threads(4)
    h_phi, _, manifest = load_phase1_artifacts(onto_dir, device="cpu")
    tail_cpu = load_frozen_qwen35_tail(export_dir, hook_layers=manifest["hook_layers"], device="cpu", dtype=torch.bfloat16)
    embed_fn = make_qwen35_embed_text_fn(tail_cpu["tokenizer"], tail_cpu["embed_w_cpu"])
    conn = resolve_connection(server=opencoder_server, no_auth=True)
    snap0 = fetch_opencoder_snapshot(env_name, conn=conn)

    snap1 = _mutate_entities(snap0, (0,), "rev_1")
    snap2 = _mutate_entities(snap1, (0, len(snap0["entities"]) - 1), "rev_2")

    kw = dict(
        compatible_core_sha256=str(manifest["compatible_core_sha256"]),
        hook_layers=manifest["hook_layers"], d_model=int(manifest["d_model"]),
        router_dim=int(manifest["router_dim"]), rank_rule=int(manifest["rank_rule"]),
        fact_dim=int(manifest["fact_dim"]), enc_dim=int(manifest["enc_dim"]),
        weight_dtype="BF16", buckets_per_group=2, embed_text_fn=embed_fn,
    )
    full0 = compile_full_dkw(snap0, h_phi, kb_version="stress-full-v0", **kw)
    full1 = compile_full_dkw(snap1, h_phi, kb_version="stress-full-v1", **kw)
    # Closed ring of incremental .dkwp v2 patches: snap0 -> snap1 (1 shard) -> snap2 (2 shards) -> snap0 (2 shards)
    inc_0to1 = compile_incremental_dkwp(full0, snap1, h_phi, kb_version="stress-0to1", embed_text_fn=embed_fn)
    st1 = {**full0, "bundle": inc_0to1["bundle"], "snapshot": inc_0to1["snapshot"], "shards_spec": inc_0to1["shards_spec"]}
    inc_1to2 = compile_incremental_dkwp(st1, snap2, h_phi, kb_version="stress-1to2", embed_text_fn=embed_fn)
    st2 = {**full0, "bundle": inc_1to2["bundle"], "snapshot": inc_1to2["snapshot"], "shards_spec": inc_1to2["shards_spec"]}
    inc_2to0 = compile_incremental_dkwp(st2, snap0, h_phi, kb_version="stress-2to0", embed_text_fn=embed_fn)

    paths: dict[str, Path] = {}
    for name, raw in (
        ("full0", full0["raw_bytes"]), ("full1", full1["raw_bytes"]),
        ("inc_0to1", inc_0to1["raw_patch_bytes"]), ("inc_1to2", inc_1to2["raw_patch_bytes"]),
        ("inc_2to0", inc_2to0["raw_patch_bytes"]),
    ):
        fp = work_dir / f"{name}.{'dkw' if name.startswith('full') else 'dkwp'}"
        fp.write_bytes(raw)
        paths[name] = fp

    corrupted = bytearray(full0["raw_bytes"])
    corrupted[-64] ^= 0xFF
    paths["bad_sha"] = work_dir / "bad_sha.dkw"
    paths["bad_sha"].write_bytes(bytes(corrupted))

    opt_steps = sum(int(x["optimizer_steps"]) for x in (full0, full1, inc_0to1, inc_1to2, inc_2to0))
    del tail_cpu, h_phi
    gc.collect()
    return {
        "manifest": manifest, "snap0_sha": snap0["ontology_sha256"], "optimizer_steps": opt_steps,
        "total_shards": int(full0["compiled_shard_count"]), **paths,
    }


def mixed_stress_worker(wid: int, base_url: str, stop_ev: threading.Event, img_b64: str) -> dict[str, Any]:
    """Run one concurrent mixed worker (6 SSE streams + 4 multimodal vision + 6 cache_salt terminal sessions)."""
    stats = {"kind": "", "total": 0, "ok": 0, "http_5xx": 0, "sse_truncated": 0, "latencies_ms": []}
    url = f"{base_url}/v1/chat/completions"
    step = 0
    while not stop_ev.is_set():
        step += 1
        if wid < 6:
            stats["kind"] = "sse_stream"
            prompt = "用中文简述动态权重热重载的三个步骤，并列举 1 到 8。" if (step % 2 == 0) else "List 6 concise steps for zero-downtime hot reload."
            r = stream_sse_request(url, {"messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": 36, "stream": True, "enable_thinking": False})
            stats["total"] += 1
            stats["latencies_ms"].append(r["latency_ms"])
            if r["status"] >= 500:
                stats["http_5xx"] += 1
            elif r["status"] == 200 and r["done"] and r["chunks"] > 0:
                stats["ok"] += 1
            else:
                stats["sse_truncated"] += 1
        elif wid < 10:
            stats["kind"] = "multimodal_vision"
            payload = {
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}", "detail": "high"}},
                    {"type": "text", "text": "Output the exact error code shown in brackets."},
                ]}],
                "temperature": 0.0, "max_tokens": 16, "enable_thinking": False,
            }
            t0 = time.monotonic()
            st, body = http_call(url, payload, timeout=90.0)
            stats["total"] += 1
            stats["latencies_ms"].append((time.monotonic() - t0) * 1000.0)
            if st >= 500:
                stats["http_5xx"] += 1
            elif st == 200 and "choices" in body:
                stats["ok"] += 1
            else:
                stats["sse_truncated"] += 1
        else:
            stats["kind"] = "cache_salt_terminal"
            salt = f"stress-salt-{wid}-{(step // 2) % 3}"
            msgs = [{"role": "system", "content": 'Respond ONLY with JSON: {"name":"run_shell","arguments":{"command":"..."}}'}]
            if step % 2 == 1:
                msgs.append({"role": "user", "content": "Emit run_shell: Show short git status."})
            else:
                msgs.extend([
                    {"role": "user", "content": "Emit run_shell: Show short git status."},
                    {"role": "assistant", "content": '{"name":"run_shell","arguments":{"command":"git status --short"}}'},
                    {"role": "user", "content": "Now emit run_shell: Check disk free space with df -h."},
                ])
            t0 = time.monotonic()
            st, body = http_call(url, {"messages": msgs, "cache_salt": salt, "temperature": 0.0, "max_tokens": 48, "enable_thinking": False}, timeout=90.0)
            stats["total"] += 1
            stats["latencies_ms"].append((time.monotonic() - t0) * 1000.0)
            if st >= 500:
                stats["http_5xx"] += 1
            elif st == 200 and "choices" in body:
                stats["ok"] += 1
            else:
                stats["sse_truncated"] += 1
    return stats


def probe_deterministic_outputs(base_url: str) -> list[str]:
    probes = (
        "Compute (14 + 6) * 3. Reply with integer only.",
        "若 A > B 且 B > C，谁最小？仅答字母。",
        "Emit run_shell JSON only: Show disk usage with df -h.",
    )
    outs: list[str] = []
    for p in probes:
        st, body = http_call(f"{base_url}/v1/chat/completions", {"messages": [{"role": "user", "content": p}], "temperature": 0.0, "max_tokens": 32, "enable_thinking": False})
        assert st == 200, f"Probe failed: {st} {body}"
        outs.append(str(json.loads(body)["choices"][0]["message"].get("content", "")).strip())
    return outs
