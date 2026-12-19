"""End-to-end Phase-1 OpenCoder Ontology -> .dkw/.dkwp v2 -> ORLM hot-reload/rollback tests (0 class)."""

from __future__ import annotations

import ast
import copy
import gc
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (SRC_DIR, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dynareason_v2.compiler.phase1_artifacts import load_phase1_artifacts  # noqa: E402
from dynareason_v2.compiler.qwen35_frozen_tail import (  # noqa: E402
    load_frozen_qwen35_tail,
    make_qwen35_embed_text_fn,
    verify_frozen_tail_untouched,
)
from dynareason_v2.eval.datasets import load_eval_suite  # noqa: E402
from dynareason_v2.eval.e2e_opencoder_cases import (  # noqa: E402
    build_30_real_opencoder_cases,
    evaluate_30_real_opencoder_cases,
    prepare_live_orlm_coexistence_context,
)
from dynareason_v2.ontology.apply_delta import cascade_entity_tombstones  # noqa: E402
from dynareason_v2.ontology.opencoder_source import fetch_opencoder_snapshot, resolve_connection  # noqa: E402
from dynareason_v2.ontology.schema import make_snapshot  # noqa: E402
from publish_ontology_dkw import (  # noqa: E402
    load_publish_compiler,
    orlm_rollback,
    orlm_status,
    publish_ontology_snapshot,
)

OPENCODER_URL = os.environ.get("OPENCODER_SERVER_URL", "http://127.0.0.1:8091")
OPENCODER_PROBE = f"{OPENCODER_URL}/api/ontology/envs/xianmeng-42/entity-types"
ORLM_BIN = os.environ.get("ORLM_BIN", "/root/orlm/zig-out/bin/orlm")
ARTIFACT_DIR = REPO_ROOT / "artifacts" / "phase1"


def _http_get_ok(url: str, timeout: float = 2.0) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def _http_post_chat(base_url: str, prompt: str) -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": 16, "enable_thinking": False,
    }).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    with opener.open(req, timeout=60.0) as resp:
        return str(json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"] or "").strip()


def _patch_one_entity(snap: dict[str, Any], *, value: int | None = None, soft_delete: bool = False) -> tuple[dict[str, Any], str]:
    ents = copy.deepcopy(snap["entities"])
    target_id = ""
    for e in ents:
        if not e.get("is_deleted") and e.get("name") != "根目录":
            target_id = str(e["id"])
            if soft_delete:
                e["is_deleted"] = True
                e["revision"] = int(e.get("revision", 1)) + 2
            else:
                e["attributes"] = dict(e.get("attributes") or {}, canary_quota={"kind": "number", "value": value, "revision": 99, "is_deleted": False})
                e["revision"] = int(e.get("revision", 1)) + 1
            break
    patched = make_snapshot(
        env_key=snap["env_key"], source=snap["source"],
        entity_types=snap["entity_types"], relation_types=snap["relation_types"],
        attribute_defs=snap["attribute_defs"], actions=snap["actions"],
        entities=ents, relations=snap["relations"], aspects=snap["aspects"], rule_clauses=snap["rule_clauses"],
    )
    if soft_delete:
        patched, _ = cascade_entity_tombstones(patched)
    return patched, target_id


def test_publish_cli_dry_run_xianmeng42_and_debug(tmp_path: Path) -> None:
    if not (ARTIFACT_DIR / "compiler_manifest.json").exists() or not _http_get_ok(OPENCODER_PROBE):
        pytest.skip("Requires node04 Phase-1 artifacts and live OpenCoder server")

    out_dir = tmp_path / "pkgs"
    cmd = [
        sys.executable, str(SCRIPTS_DIR / "publish_ontology_dkw.py"),
        "--env", "xianmeng-42", "--server", OPENCODER_URL, "--no-auth",
        "--artifact-dir", str(ARTIFACT_DIR), "--out-dir", str(out_dir),
        "--state-dir", str(tmp_path / "state"), "--device", "cpu", "--dry-run",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    rep = json.loads(proc.stdout)
    assert rep["env_key"] == "xianmeng-42" and rep["dry_run"] is True
    assert rep["fm1_passed"] is True and rep["router_collision_max_cos"] < 0.75
    assert rep["optimizer_steps"] == 0 and rep["total_shards"] >= 10 and Path(rep["package_path"]).exists()

    # Verify warm compile latency < 200ms on real debug + incremental xianmeng-42 (CPU avoids :8081 GPU contention)
    conn = resolve_connection(server=OPENCODER_URL, no_auth=True)
    snap_dbg = fetch_opencoder_snapshot("debug", conn=conn, transport="http", include_details=True, fetch_text_content=False)
    snap_xm = fetch_opencoder_snapshot("xianmeng-42", conn=conn, transport="http", include_details=True, fetch_text_content=False)
    ctx = load_publish_compiler(ARTIFACT_DIR, device="cpu")
    publish_ontology_snapshot(snap_dbg, compiler_ctx=ctx, out_dir=out_dir, dry_run=True)
    rep_dbg_a, _ = publish_ontology_snapshot(snap_dbg, compiler_ctx=ctx, out_dir=out_dir, dry_run=True)
    rep_dbg_b, _ = publish_ontology_snapshot(snap_dbg, compiler_ctx=ctx, out_dir=out_dir, dry_run=True)
    best_dbg_ms = min(rep_dbg_a["compile_ms"], rep_dbg_b["compile_ms"])
    assert best_dbg_ms < 200.0, f"debug warm compile took {best_dbg_ms}ms >= 200ms"

    _, st_xm1 = publish_ontology_snapshot(snap_xm, compiler_ctx=ctx, out_dir=out_dir, dry_run=True)
    snap_xm2, _ = _patch_one_entity(snap_xm, value=8842)
    rep_inc, _ = publish_ontology_snapshot(snap_xm2, compiler_ctx=ctx, out_dir=out_dir, prev_state=st_xm1, dry_run=True)
    assert rep_inc["mode"] == "delta_patch" and rep_inc["compiled_shard_count"] == 1
    assert rep_inc["compile_ms"] < 200.0, f"xianmeng-42 incremental compile took {rep_inc['compile_ms']}ms >= 200ms"


def test_live_orlm_hot_reload_incremental_tombstone_rollback(tmp_path: Path) -> None:
    if not (ARTIFACT_DIR / "compiler_manifest.json").exists() or not Path(ORLM_BIN).exists() or not _http_get_ok(OPENCODER_PROBE):
        pytest.skip("Requires node04 Phase-1 artifacts, ORLM binary, and live OpenCoder server")

    conn = resolve_connection(server=OPENCODER_URL, no_auth=True)
    snap_xm_before = fetch_opencoder_snapshot("xianmeng-42", conn=conn, transport="http", include_details=True, fetch_text_content=False)
    xm_sha_before = str(snap_xm_before["ontology_sha256"])

    plan = prepare_live_orlm_coexistence_context(ARTIFACT_DIR, tmp_path, gpu_id=0)
    ctx_4b = plan["ctx_4b"]
    mf_4b = ctx_4b["manifest"]

    # Always verify real Phase-1 Qwen3.5-4B hooks + xianmeng-42 .dkw + incremental .dkwp directly on ORLM GPU CUDA!
    p4_dir = tmp_path / "p4b"
    r4_full, st4_1 = publish_ontology_snapshot(snap_xm_before, compiler_ctx=ctx_4b, out_dir=p4_dir, dry_run=True, kb_version="xm42-4b-v1")
    snap_xm_v2, _ = _patch_one_entity(snap_xm_before, value=9421)
    r4_inc, _ = publish_ontology_snapshot(snap_xm_v2, compiler_ctx=ctx_4b, out_dir=p4_dir, prev_state=st4_1, dry_run=True, kb_version="xm42-4b-v2")
    h_in_p, out_p = p4_dir / "h_in.f32", p4_dir / "out.f32"
    torch.zeros((2, int(mf_4b["d_model"])), dtype=torch.float32).numpy().tofile(h_in_p)
    parity_proc = subprocess.run(
        [
            ORLM_BIN, "onto-parity", "--gpu", "0",
            "--dynareason-hooks", str(ARTIFACT_DIR / mf_4b["hooks_file"]),
            "--dynareason-dkw", r4_full["package_path"], "--dynareason-dkwp", r4_inc["package_path"],
            "--dynareason-h-in", str(h_in_p), "--dynareason-out", str(out_p),
            "--dynareason-layer", str(mf_4b["hook_layers"][-1]), "--dynareason-top-k", "2",
            "--dynareason-abstain", str(mf_4b["abstain_threshold"]),
        ],
        capture_output=True, text=True, check=True,
    )
    assert f"reused={r4_full['total_shards'] - 1}" in parity_proc.stderr or f"reused={r4_full['total_shards'] - 1}" in parity_proc.stdout

    # Launch live ORLM server coexisting cleanly with :8081 and exercise validate -> reload -> dkwp -> tombstone -> rollback
    port = 19053
    orlm_url = f"http://127.0.0.1:{port}"
    env = dict(os.environ)
    env["ORLM_PYTHON_BIN"] = sys.executable
    log_fh = (tmp_path / "orlm_e2e.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            ORLM_BIN, "serve", "-m", plan["model_path"], "--gpu", "0",
            "--host", "127.0.0.1", "--port", str(port), *plan["orlm_flags"],
            "--dynareason-hooks", plan["hooks_path"],
            "--dynareason-abstain", str(plan["abstain_threshold"]),
        ],
        stdout=log_fh, stderr=subprocess.STDOUT, env=env,
    )
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 90.0:
            if _http_get_ok(f"{orlm_url}/health", timeout=1.0):
                break
            time.sleep(0.3)
        assert _http_get_ok(f"{orlm_url}/health"), f"ORLM server failed to start ({plan['mode']})"

        gen_prompt = "What is 17 * 3? Output only the integer."
        ans_before = _http_post_chat(orlm_url, gen_prompt)
        assert "51" in ans_before

        out_dir = tmp_path / "live_pkgs"
        r1, st1 = publish_ontology_snapshot(snap_xm_before, compiler_ctx=plan["compiler_ctx"], out_dir=out_dir, orlm_url=orlm_url, dry_run=False, kb_version="xm42-e2e-v1")
        assert r1["orlm_validate"]["valid"] and r1["orlm_validate"]["probe_ok"]
        assert r1["orlm_reload"]["new_gen_id"] == 1 and r1["orlm_reload"]["switch_ms"] < 5.0
        assert _http_post_chat(orlm_url, gen_prompt) == ans_before

        r2, st2 = publish_ontology_snapshot(snap_xm_v2, compiler_ctx=plan["compiler_ctx"], out_dir=out_dir, prev_state=st1, orlm_url=orlm_url, dry_run=False, kb_version="xm42-e2e-v2")
        assert r2["mode"] == "delta_patch" and r2["orlm_reload"]["new_gen_id"] == 2
        assert r2["orlm_reload"]["dirty_shards"] == 1 and r2["orlm_reload"]["cow_reuse_ratio"] >= 0.90
        assert r2["orlm_reload"]["switch_ms"] < 5.0

        snap_xm_v3, _ = _patch_one_entity(snap_xm_v2, soft_delete=True)
        r3, _ = publish_ontology_snapshot(snap_xm_v3, compiler_ctx=plan["compiler_ctx"], out_dir=out_dir, prev_state=st2, orlm_url=orlm_url, dry_run=False, kb_version="xm42-e2e-v3")
        assert r3["mode"] == "delta_patch" and r3["orlm_reload"]["new_gen_id"] == 3 and r3["orlm_reload"]["switch_ms"] < 5.0

        rb = orlm_rollback(orlm_url, gen_id=1)
        assert rb["status"] == "rolled_back" and rb["new_gen_id"] == 1 and rb["kb_sha256"] == r1["kb_sha256"]
        assert rb["rollback_ms"] < 0.5
        st_now = orlm_status(orlm_url)
        assert st_now["active_gen_id"] == 1 and st_now["active_kb_sha256"] == r1["kb_sha256"]
        assert _http_post_chat(orlm_url, gen_prompt) == ans_before

        snap_xm_after = fetch_opencoder_snapshot("xianmeng-42", conn=conn, transport="http", include_details=True, fetch_text_content=False)
        assert str(snap_xm_after["ontology_sha256"]) == xm_sha_before
        live_rep_p = REPO_ROOT / "reports" / "phase1_e2e_orlm_live.json"
        live_rep_p.parent.mkdir(parents=True, exist_ok=True)
        live_rep_p.write_text(json.dumps({
            "live_server_mode": plan["mode"], "free_vram_before_mib": plan["free_vram_before_mib"],
            "phase1_4b_cuda_dkwp_parity": (parity_proc.stderr or parity_proc.stdout).strip(),
            "xianmeng42_ontology_sha256_immutable": True, "optimizer_steps": 0,
            "full_reload": r1["orlm_reload"], "inc_attr_reload": r2["orlm_reload"],
            "inc_tombstone_reload": r3["orlm_reload"], "rollback": rb, "zero_drift_chat_answer": ans_before,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fh.close()
        time.sleep(1.0)


def test_30_real_opencoder_counterfactual_tombstone_rollback_cases() -> None:
    if not (ARTIFACT_DIR / "compiler_manifest.json").exists() or not _http_get_ok(OPENCODER_PROBE):
        pytest.skip("Requires node04 Phase-1 artifacts and live OpenCoder server")

    conn = resolve_connection(server=OPENCODER_URL, no_auth=True)
    snap_xm = fetch_opencoder_snapshot("xianmeng-42", conn=conn, transport="http", include_details=True, fetch_text_content=False)
    snap_dbg = fetch_opencoder_snapshot("debug", conn=conn, transport="http", include_details=True, fetch_text_content=False)
    xm_sha_before = str(snap_xm["ontology_sha256"])

    h_phi, hooks, mf = load_phase1_artifacts(ARTIFACT_DIR, device="cuda:0")
    tail_ctx = load_frozen_qwen35_tail(mf["frozen_backbone_path"], hook_layers=mf["hook_layers"], device="cuda:0")
    core_sha_before = verify_frozen_tail_untouched(tail_ctx)
    assert core_sha_before == mf["compatible_core_sha256"]

    embed_fn = make_qwen35_embed_text_fn(tail_ctx["tokenizer"], tail_ctx["embed_w_cpu"])
    cases = build_30_real_opencoder_cases(snap_xm, snap_dbg, seed=20260503)
    assert len(cases) == 30

    xm_rep, xm_st = publish_ontology_snapshot(snap_xm, compiler_ctx={"manifest": mf, "h_phi": h_phi, "embed_fn": embed_fn}, out_dir="/tmp/dr_e2e_xm", dry_run=True)
    gen_prompts = [x["prompt"] for x in load_eval_suite(REPO_ROOT / "eval_data", "bilingual_logic_v1")[:5]] + [
        x["prompt"] for x in load_eval_suite(REPO_ROOT / "eval_data", "terminal_agentic_v1")[:5]
    ]
    res = evaluate_30_real_opencoder_cases(tail_ctx, h_phi, hooks, mf, embed_fn, cases, xm_st["bundle"], gen_prompts)
    core_sha_after = verify_frozen_tail_untouched(tail_ctx)
    assert core_sha_after == core_sha_before

    snap_xm_after = fetch_opencoder_snapshot("xianmeng-42", conn=conn, transport="http", include_details=True, fetch_text_content=False)
    assert str(snap_xm_after["ontology_sha256"]) == xm_sha_before

    out_p = REPO_ROOT / "reports" / "phase1_e2e_opencoder.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "schema_version": "dynareason-phase1-e2e-opencoder-v1", "core_sha256": core_sha_after,
        "core_sha256_immutable": True, "xianmeng42_ontology_sha256": xm_sha_before,
        "xianmeng42_untouched": True, "xianmeng42_fm1_max_cos": xm_rep["router_collision_max_cos"],
        "optimizer_steps": 0, "cases_30_eval": res,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    assert res["cf_flip_rate"] >= 0.90 and res["by_category"]["real_entity_soft_delete"]["flip_rate"] >= 0.90
    assert res["rollback_restore_rate"] == 1.0 and res["general_drift_rate"] == 0.0 and res["median_inc_compile_ms"] < 200.0
    del tail_ctx, h_phi, hooks
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def test_053_modules_pure_functional_and_line_budgets() -> None:
    for path, limit in ((SCRIPTS_DIR / "publish_ontology_dkw.py", 320), (SRC_DIR / "dynareason_v2" / "eval" / "e2e_opencoder_cases.py", 400), (Path(__file__), 300)):
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= limit, f"{path} has {len(text.splitlines())} lines > {limit}"
        assert not [n.name for n in ast.walk(ast.parse(text, filename=str(path))) if isinstance(n, ast.ClassDef)]
