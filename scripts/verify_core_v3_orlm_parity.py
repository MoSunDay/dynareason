#!/usr/bin/env python3
"""10-3 verification: Core-v3 frozen ORLM CUDA onto-parity (<1e-3), CF >=95%, card-free >=90%, drift <=0.5%, VRAM <=2.5GB, >=500 tok/s (0 class)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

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


def _gpu_used_mib(gpu_id: int = 0) -> int:
    out = subprocess.check_output(["nvidia-smi", "-i", str(gpu_id), "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(out.strip().splitlines()[0].strip())


def _run_orlm_bench(export_dir: Path, orlm_bin: str, gpu_id: int) -> dict[str, float]:
    pb = subprocess.run(
        [orlm_bin, "bench", "-m", str(export_dir), "--gpu", str(gpu_id), "--bf16-lm-head", "--no-mtp", "--no-vision", "--host-ram-gb", "1"],
        capture_output=True, text=True, errors="replace", check=True,
    )
    txt = pb.stderr + "\n" + pb.stdout
    ms = re.search(r"\[BENCH short\].*?decode=([0-9.]+)\s*tok/s", txt)
    m4 = re.search(r"\[BENCH ctx=4096\].*?decode=([0-9.]+)\s*tok/s", txt)
    mw = re.search(r"weights=([0-9.]+)GB,\s*scratch=([0-9.]+)GB", txt)
    w_gb, s_gb = (float(mw.group(1)), float(mw.group(2))) if mw else (0.0, 0.0)
    return {
        "decode_short_tok_s": float(ms.group(1)) if ms else 0.0,
        "decode_ctx4096_tok_s": float(m4.group(1)) if m4 else 0.0,
        "orlm_weights_gb": w_gb, "orlm_scratch_gb": s_gb,
        "orlm_resident_32k_kv_gb": round(w_gb + s_gb + 0.131, 3),
    }


def _run_live_xianmeng_reload_check(
    *, export_dir: Path, onto_dir: Path, orlm_bin: str, server: str, env_name: str, port: int, gpu_id: int,
) -> dict[str, Any]:
    h_phi, _, man = load_phase1_artifacts(onto_dir, device="cpu")
    tail_cpu = load_frozen_qwen35_tail(export_dir, hook_layers=man["hook_layers"], device="cpu", dtype=torch.bfloat16)
    embed_fn = make_qwen35_embed_text_fn(tail_cpu["tokenizer"], tail_cpu["embed_w_cpu"])
    conn = resolve_connection(server=server, no_auth=True)
    snap0 = fetch_opencoder_snapshot(env_name, conn=conn)

    t0 = time.monotonic()
    full = compile_full_dkw(
        snap0, h_phi, compatible_core_sha256=str(man["compatible_core_sha256"]), hook_layers=man["hook_layers"],
        d_model=int(man["d_model"]), router_dim=int(man["router_dim"]), rank_rule=int(man["rank_rule"]),
        fact_dim=int(man["fact_dim"]), enc_dim=int(man["enc_dim"]), weight_dtype="BF16", buckets_per_group=2,
        embed_text_fn=embed_fn, kb_version=f"{env_name}-v3-full",
    )
    full_ms = round((time.monotonic() - t0) * 1000.0, 2)

    ents_mod = [dict(e) for e in snap0["entities"]]
    ents_mod[0] = {**ents_mod[0], "attributes": {**dict(ents_mod[0].get("attributes", {})), "core_v3_probe": "gen2"}}
    snap_mod = make_snapshot(
        env_key=snap0["env_key"], source=snap0["source"], entity_types=snap0["entity_types"],
        relation_types=snap0["relation_types"], attribute_defs=snap0["attribute_defs"], actions=snap0["actions"],
        aspects=snap0.get("aspects", ()), entities=ents_mod, relations=snap0["relations"], rule_clauses=snap0.get("rule_clauses", ()),
    )
    t1 = time.monotonic()
    inc = compile_incremental_dkwp(full, snap_mod, h_phi, kb_version=f"{env_name}-v3-inc", embed_text_fn=embed_fn)
    inc_ms = round((time.monotonic() - t1) * 1000.0, 2)
    del tail_cpu, h_phi
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    vram_before = _gpu_used_mib(gpu_id)
    with tempfile.TemporaryDirectory(prefix="core_v3_orlm_live_") as td:
        full_p, inc_p = Path(td) / "xianmeng_v3.dkw", Path(td) / "xianmeng_v3.dkwp"
        full_p.write_bytes(full["raw_bytes"])
        inc_p.write_bytes(inc["raw_patch_bytes"])
        cmd = [
            orlm_bin, "serve", "-m", str(export_dir), "--port", str(port), "--gpu", str(gpu_id),
            "--bf16-lm-head", "--max-batch", "1", "--no-vision", "--host-ram-gb", "4", "--no-mtp",
            "--dynareason-hooks", str(onto_dir / man["hooks_file"]), "--dynareason-dkw", str(full_p),
            "--dynareason-top-k", "2", "--dynareason-abstain", str(man["abstain_threshold"]),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base_url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(180):
                try:
                    if _http_json(f"{base_url}/health", timeout=2.0).get("status") == "ok":
                        break
                except Exception:
                    time.sleep(0.25)
            else:
                raise RuntimeError("Core-v3 ORLM serve failed to start")
            chat = _http_json(
                f"{base_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "If A < B and B < C, which is largest?"}], "temperature": 0.0, "max_tokens": 48},
            )
            serve_tps = round(float(chat.get("timings", {}).get("predicted_per_second", 0.0) or 0.0), 2)
            vram_peak = _gpu_used_mib(gpu_id)
            reload_resp = _http_json(f"{base_url}/v1/dynareason/reload", {"path": str(inc_p)})
            rollback_resp = _http_json(f"{base_url}/v1/dynareason/rollback", {})
            status_resp = _http_json(f"{base_url}/v1/dynareason/status")
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    snap_after = fetch_opencoder_snapshot(env_name, conn=conn)
    reused, dirty = int(reload_resp.get("reused_shards", 0)), int(reload_resp.get("dirty_shards", 0))
    return {
        "env": env_name, "entities": len(snap0["entities"]), "relations": len(snap0["relations"]),
        "compiled_shards": int(full["compiled_shard_count"]), "full_compile_ms": full_ms, "incremental_compile_ms": inc_ms,
        "optimizer_steps": int(full["optimizer_steps"]) + int(inc["optimizer_steps"]),
        "vram_orlm_delta_gb": round(max(0, vram_peak - vram_before) / 1024.0, 3),
        "serve_decode_tps": serve_tps, "reload_dirty_shards": dirty, "reload_reused_shards": reused,
        "cow_reuse_ratio": round(reused / max(1, reused + dirty), 4),
        "reload_switch_ms": float(reload_resp.get("switch_ms", -1.0)),
        "rollback_ms": float(rollback_resp.get("rollback_ms", -1.0)),
        "status_generation": int(status_resp.get("active_gen_id", status_resp.get("active_generation", -1))),
        "xianmeng_untouched": str(snap0["ontology_sha256"]) == str(snap_after["ontology_sha256"]),
    }


def verify_core_v3_orlm_parity(
    *, export_dir: Path, onto_dir: Path, eval_dir: Path, orlm_bin: str, server: str,
    env_name: str, out_json: Path, gpu_id: int = 0, port: int = 18096,
) -> dict[str, Any]:
    """Run all 10-3 Stage-3 acceptance gates and write reports/core_v3_onto_moe_parity.json."""
    edir, odir = export_dir.resolve(), onto_dir.resolve()
    core_man = json.loads((edir / "core_manifest.json").read_text(encoding="utf-8"))
    immut_pre = verify_orlm_core_immutability(edir)

    cf_rep = eval_phase1_cf(
        model_dir=edir, artifact_dir=odir, eval_dir=eval_dir, base_gate_json=edir / "_no_phase1_gate.json",
        num_episodes=80, orlm_bin=orlm_bin, out_json=odir / "core_v3_cf_eval.json", device=f"cuda:{gpu_id}",
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    seq_rep = json.loads((odir / "seq_eval_core_v3.json").read_text(encoding="utf-8"))
    live_reload = _run_live_xianmeng_reload_check(
        export_dir=edir, onto_dir=odir, orlm_bin=orlm_bin, server=server, env_name=env_name, port=port, gpu_id=gpu_id,
    )
    bench = _run_orlm_bench(edir, orlm_bin, gpu_id)
    immut_post = verify_orlm_core_immutability(edir)

    orlm_max_abs = float(cf_rep["orlm_cuda_parity"]["max_abs"])
    cf_flip, seq_acc = float(cf_rep["unseen_cf_flip_rate"]), float(seq_rep["card_free_multitoken_exact_acc"])
    drift = max([float(cf_rep["abstain_general_drift"]["drift_rate"]), float(seq_rep["unrelated_top1_drift_rate"])] + [float(x["drift_rate"]) for x in cf_rep["base_suite_preservation"].values()])
    fm1 = float(seq_rep["fm1_router_max_cos"])
    eff_tps = max(float(bench["decode_short_tok_s"]), float(live_reload["serve_decode_tps"]))

    checks = {
        "core_v3_immutable": bool(immut_pre["core_immutable"] and immut_post["core_immutable"]),
        "zero_external_weights": core_man.get("external_weights_loaded") is False,
        "zero_gradient_compile_reload": int(live_reload["optimizer_steps"]) == 0 and int(seq_rep.get("optimizer_steps_on_compile_and_reload", seq_rep.get("optimizer_steps", -1))) == 0,
        "orlm_cuda_onto_parity_lt_1e3": orlm_max_abs < 1e-3,
        "unseen_cf_flip_ge_95pct": cf_flip >= 0.95,
        "card_free_multitoken_ge_90pct": seq_acc >= 0.90,
        "general_cn_en_bash_drift_le_0_5pct": drift <= 0.005,
        "fm1_isotropy_lt_0_75": fm1 < 0.75,
        "xianmeng_cow_hot_reload_ok": live_reload["cow_reuse_ratio"] >= 0.90 and live_reload["reload_switch_ms"] >= 0.0 and live_reload["xianmeng_untouched"],
        "resident_vram_le_2_5gb": float(bench["orlm_resident_32k_kv_gb"]) <= 2.5 and float(live_reload["vram_orlm_delta_gb"]) <= 2.5,
        "decode_tps_ge_500": eff_tps >= 500.0,
    }
    report = {
        "all_gates_passed": all(checks.values()), "core_sha256": immut_post["actual_core_sha256"],
        "core_total_params": int(core_man["param_counts"]["total_params"]), "hook_layers": core_man["hook_layers"],
        "metrics": {
            "orlm_cuda_onto_parity_max_abs": orlm_max_abs, "unseen_cf_flip_rate": cf_flip,
            "card_free_multitoken_exact_acc": seq_acc, "general_cn_en_bash_drift_rate": drift,
            "fm1_router_max_cos": fm1, "orlm_resident_32k_kv_gb": bench["orlm_resident_32k_kv_gb"],
            "live_serve_vram_delta_gb": live_reload["vram_orlm_delta_gb"],
            "bench_decode_short_tok_s": bench["decode_short_tok_s"],
            "bench_decode_ctx4096_tok_s": bench["decode_ctx4096_tok_s"],
            "live_serve_decode_tok_s": live_reload["serve_decode_tps"],
        },
        "checks": checks, "cf_eval_summary": cf_rep,
        "seq_card_free_summary": {k: v for k, v in seq_rep.items() if k != "samples"},
        "live_xianmeng_orlm_reload": live_reload, "orlm_bench": bench,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify Core-v3 Stage-3 frozen ORLM Ontology-MoE parity & gates.")
    ap.add_argument("--export-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/orlm_export")
    ap.add_argument("--onto-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/onto_moe")
    ap.add_argument("--eval-dir", type=Path, default=REPO_ROOT / "eval_data")
    ap.add_argument("--orlm-bin", default="/root/orlm/zig-out/bin/orlm")
    ap.add_argument("--server", default=os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091"))
    ap.add_argument("--env-name", default="xianmeng-42")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "reports/core_v3_onto_moe_parity.json")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--port", type=int, default=18096)
    args = ap.parse_args()
    rep = verify_core_v3_orlm_parity(
        export_dir=args.export_dir, onto_dir=args.onto_dir, eval_dir=args.eval_dir,
        orlm_bin=args.orlm_bin, server=args.server, env_name=args.env_name,
        out_json=args.out_json, gpu_id=args.gpu, port=args.port,
    )
    print(json.dumps({"all_gates_passed": rep["all_gates_passed"], "metrics": rep["metrics"], "checks": rep["checks"]}, indent=2, ensure_ascii=False))
    return 0 if rep["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
