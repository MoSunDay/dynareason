#!/usr/bin/env python3
"""End-to-end 06-4 verification: <1B Core-v2 + Ontology-MoE ORLM parity, CF flip >=94%, drift <=0.5%, VRAM <=4GB, xianmeng-42 hot-reload (0 class)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.backbone.export_orlm_core import verify_orlm_core_immutability  # noqa: E402
from dynareason_v2.compiler.incremental_compile import compile_full_dkw, compile_incremental_dkwp  # noqa: E402
from dynareason_v2.compiler.phase1_artifacts import load_phase1_artifacts  # noqa: E402
from dynareason_v2.compiler.qwen35_frozen_tail import load_frozen_qwen35_tail, make_qwen35_embed_text_fn  # noqa: E402
from dynareason_v2.eval.eval_phase1_cf import eval_phase1_cf  # noqa: E402
from dynareason_v2.ontology.opencoder_source import fetch_opencoder_snapshot, resolve_connection  # noqa: E402
from dynareason_v2.ontology.schema import make_snapshot  # noqa: E402


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if payload is None:
        with opener.open(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _query_gpu_vram_mib(gpu_id: int = 0) -> int:
    proc = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return int(proc.stdout.strip().splitlines()[0].strip())


def _run_live_xianmeng_orlm_reload_and_vram_check(
    *, export_dir: Path, onto_dir: Path, orlm_bin: str, opencoder_server: str, env_name: str, port: int, gpu_id: int,
) -> dict[str, Any]:
    """Compile real xianmeng-42 full .dkw + 1-shard .dkwp (opt=0) and benchmark live ORLM VRAM, tok/s & hot-reload."""
    h_phi, _, manifest = load_phase1_artifacts(onto_dir, device="cpu")
    tail_cpu = load_frozen_qwen35_tail(export_dir, hook_layers=manifest["hook_layers"], device="cpu", dtype=torch.bfloat16)
    embed_fn = make_qwen35_embed_text_fn(tail_cpu["tokenizer"], tail_cpu["embed_w_cpu"])

    torch.set_num_threads(4)
    conn = resolve_connection(server=opencoder_server, no_auth=True)
    snap_before = fetch_opencoder_snapshot(env_name, conn=conn)
    t_full = time.monotonic()
    full = compile_full_dkw(
        snap_before, h_phi,
        compatible_core_sha256=str(manifest["compatible_core_sha256"]),
        hook_layers=manifest["hook_layers"], d_model=int(manifest["d_model"]),
        router_dim=int(manifest["router_dim"]), rank_rule=int(manifest["rank_rule"]),
        fact_dim=int(manifest["fact_dim"]), enc_dim=int(manifest["enc_dim"]),
        weight_dtype="BF16", buckets_per_group=2, embed_text_fn=embed_fn, kb_version=f"{env_name}-full-v1",
    )
    full_ms = round((time.monotonic() - t_full) * 1000.0, 2)

    # Create in-memory synthetic 1-entity delta (NEVER mutates live OpenCoder xianmeng-42!)
    ents_mod = [dict(e) for e in snap_before["entities"]]
    ents_mod[0] = {**ents_mod[0], "attributes": {**dict(ents_mod[0].get("attributes", {})), "parity_probe": "v2_live"}}
    snap_mod = make_snapshot(
        env_key=snap_before["env_key"], source=snap_before["source"],
        entity_types=snap_before["entity_types"], relation_types=snap_before["relation_types"],
        attribute_defs=snap_before["attribute_defs"], actions=snap_before["actions"],
        aspects=snap_before.get("aspects", ()), entities=ents_mod, relations=snap_before["relations"], rule_clauses=snap_before.get("rule_clauses", ()),
    )
    t_inc = time.monotonic()
    inc = compile_incremental_dkwp(full, snap_mod, h_phi, kb_version=f"{env_name}-inc-v2", embed_text_fn=embed_fn)
    inc_ms = round((time.monotonic() - t_inc) * 1000.0, 2)

    del tail_cpu, h_phi
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vram_before = _query_gpu_vram_mib(gpu_id)
    with tempfile.TemporaryDirectory(prefix="core_v2_orlm_live_") as td:
        tdir = Path(td)
        full_p, inc_p = tdir / "xianmeng_full.dkw", tdir / "xianmeng_inc.dkwp"
        full_p.write_bytes(full["raw_bytes"])
        inc_p.write_bytes(inc["raw_patch_bytes"])

        cmd = [
            orlm_bin, "serve", "-m", str(export_dir), "--port", str(port), "--gpu", str(gpu_id),
            "--fp8-dense=all", "--max-batch", "1", "--mm-cache-mb", "128", "--host-ram-gb", "8", "--no-mtp",
            "--dynareason-hooks", str(onto_dir / manifest["hooks_file"]),
            "--dynareason-dkw", str(full_p), "--dynareason-top-k", "2",
            "--dynareason-abstain", str(manifest["abstain_threshold"]),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base_url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(180):
                try:
                    if _http_json(f"{base_url}/health", timeout=2.0).get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.3)
            else:
                raise RuntimeError("ORLM server failed to become healthy")

            # Warm generation to measure live decode throughput & resident VRAM
            chat = _http_json(
                f"{base_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "Count from 1 to 12 separated by commas."}], "temperature": 0.0, "max_tokens": 48, "enable_thinking": False},
            )
            decode_tps = round(float(chat.get("timings", {}).get("predicted_per_second", 0.0) or 0.0), 2)
            vram_peak = _query_gpu_vram_mib(gpu_id)
            vram_delta = max(0, vram_peak - vram_before)

            # Live nginx-style incremental .dkwp reload & O(1) rollback
            reload_resp = _http_json(f"{base_url}/v1/dynareason/reload", {"path": str(inc_p)})
            rollback_resp = _http_json(f"{base_url}/v1/dynareason/rollback", {})
            status_resp = _http_json(f"{base_url}/v1/dynareason/status")
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    snap_after = fetch_opencoder_snapshot(env_name, conn=conn)
    reused = int(reload_resp.get("reused_shards", 0))
    dirty = int(reload_resp.get("dirty_shards", 0))
    tot_shards = max(1, reused + dirty)
    return {
        "env": env_name,
        "entities": len(snap_before["entities"]),
        "relations": len(snap_before["relations"]),
        "compiled_shards": int(full["compiled_shard_count"]),
        "full_compile_ms": full_ms,
        "incremental_compile_ms": inc_ms,
        "optimizer_steps": int(full["optimizer_steps"]) + int(inc["optimizer_steps"]),
        "vram_before_mib": vram_before,
        "vram_resident_total_mib": vram_peak,
        "vram_orlm_delta_mib": vram_delta,
        "vram_under_4gb": vram_peak <= 4096,
        "decode_tps": decode_tps,
        "reload_dirty_shards": dirty,
        "reload_reused_shards": reused,
        "cow_reuse_ratio": round(reused / tot_shards, 4),
        "reload_switch_ms": float(reload_resp.get("switch_ms", -1.0)),
        "rollback_ms": float(rollback_resp.get("rollback_ms", -1.0)),
        "status_generation": int(status_resp.get("active_gen_id", status_resp.get("active_generation", -1))),
        "xianmeng_untouched": str(snap_before["ontology_sha256"]) == str(snap_after["ontology_sha256"]),
    }


def verify_core_v2_orlm_parity(
    *,
    export_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "orlm_export",
    onto_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "onto_moe",
    eval_dir: Path | str = REPO_ROOT / "eval_data",
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    opencoder_server: str = "http://127.0.0.1:8091",
    env_name: str = "xianmeng-42",
    out_json: Path | str = REPO_ROOT / "reports" / "core_v2_onto_moe_parity.json",
    gpu_id: int = 0,
    port: int = 18095,
) -> dict[str, Any]:
    """Run all 06-4 acceptance gates and emit structured verification report."""
    edir, odir = Path(export_dir).resolve(), Path(onto_dir).resolve()
    core_man = json.loads((edir / "core_manifest.json").read_text(encoding="utf-8"))
    immut_pre = verify_orlm_core_immutability(edir)

    # 1) Unseen CF flip (>=94%), zero drift (<=0.5%), FM-1 isotropy (<0.75), ORLM CUDA onto-parity (<1e-3)
    cf_report = eval_phase1_cf(
        model_dir=edir, artifact_dir=odir, eval_dir=eval_dir,
        num_episodes=80, orlm_bin=orlm_bin, out_json=odir / "core_v2_cf_eval.json", device=f"cuda:{gpu_id}",
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2) Live xianmeng-42 compile + ORLM serve <=4GB VRAM + throughput + CoW hot-reload + rollback
    live_reload = _run_live_xianmeng_orlm_reload_and_vram_check(
        export_dir=edir, onto_dir=odir, orlm_bin=orlm_bin,
        opencoder_server=opencoder_server, env_name=env_name, port=port, gpu_id=gpu_id,
    )
    immut_post = verify_orlm_core_immutability(edir)

    comp_man = json.loads((odir / "compiler_manifest.json").read_text(encoding="utf-8"))
    cuda_max_abs = float(cf_report["orlm_cuda_parity"]["max_abs"])
    cf_flip = float(cf_report["unseen_cf_flip_rate"])
    drift_vals = [float(cf_report["abstain_general_drift"]["drift_rate"])] + [
        float(v["drift_rate"]) for v in cf_report["base_suite_preservation"].values()
    ]
    max_drift = max(drift_vals)
    iso_cos = float(comp_man.get("train_summary", {}).get("last_breakdown", {}).get("iso_max_cos", 0.0))

    checks = {
        "core_under_1b": int(core_man["param_counts"]["total_params"]) < 1_000_000_000,
        "core_sha256_immutable": bool(immut_pre["core_immutable"] and immut_post["core_immutable"]),
        "optimizer_steps_zero": int(live_reload["optimizer_steps"]) == 0,
        "orlm_cuda_parity_lt_1e3": bool(cf_report["orlm_cuda_parity"]["ran"] and cuda_max_abs < 1e-3),
        "trunk_cos_gt_0999": float(core_man["pytorch_vs_orlm_trunk_parity"]["cos_logits"]) > 0.999,
        "cf_flip_ge_94pct": cf_flip >= 0.94,
        "unmounted_flips_zero": int(cf_report["unmounted_baseline_cf_flips"]) == 0,
        "general_drift_le_05pct": max_drift <= 0.005,
        "fm1_isotropy_lt_075": iso_cos < 0.75,
        "vram_le_4gb": bool(live_reload["vram_under_4gb"]),
        "cow_reload_and_rollback_ok": (live_reload["cow_reuse_ratio"] >= 0.90) and (live_reload["reload_switch_ms"] < 5.0) and (live_reload["rollback_ms"] < 5.0),
        "xianmeng_untouched": bool(live_reload["xianmeng_untouched"]),
    }
    report = {
        "schema_version": "core_v2_onto_moe_parity_v1",
        "all_gates_passed": all(checks.values()),
        "checks": checks,
        "core_sha256": immut_post["actual_core_sha256"],
        "core_total_params": int(core_man["param_counts"]["total_params"]),
        "trunk_parity": core_man["pytorch_vs_orlm_trunk_parity"],
        "cf_and_drift_eval": cf_report,
        "live_xianmeng_orlm_reload": live_reload,
    }
    rp = Path(out_json)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify frozen <1B Core-v2 + Ontology-MoE on ORLM (06-4 gate).")
    ap.add_argument("--export-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "orlm_export"))
    ap.add_argument("--onto-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "onto_moe"))
    ap.add_argument("--orlm-bin", default="/root/orlm/zig-out/bin/orlm")
    ap.add_argument("--server", default=os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091"))
    ap.add_argument("--env", default="xianmeng-42")
    ap.add_argument("--out-json", default=str(REPO_ROOT / "reports" / "core_v2_onto_moe_parity.json"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=18095)
    args = ap.parse_args()
    rep = verify_core_v2_orlm_parity(
        export_dir=args.export_dir, onto_dir=args.onto_dir, orlm_bin=args.orlm_bin,
        opencoder_server=args.server, env_name=args.env, out_json=args.out_json, gpu_id=args.gpu, port=args.port,
    )
    print(json.dumps({"all_gates_passed": rep["all_gates_passed"], "checks": rep["checks"], "live_xianmeng_orlm_reload": rep["live_xianmeng_orlm_reload"]}, indent=2, ensure_ascii=False))
    if not rep["all_gates_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
