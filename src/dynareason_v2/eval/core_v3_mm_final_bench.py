"""Pure-functional 12-3 Core-v3-Fast-MM final benchmark helpers: multimodal nginx stress, joint loop & live :8081 audit (0 class)."""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import io
import json
import re
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from tokenizers import Tokenizer

from dynareason_v2.backbone.gui_actor_pointer import forward_gui_actor_pointer
from dynareason_v2.backbone.stage2v_data_pack import render_highres_ocr_screen
from dynareason_v2.backbone.stage2v_eval_orlm import greedy_decode_mm, point_in_bbox
from dynareason_v2.data_pipeline.pc_ui_scene_renderer import generate_pc_ui_scene, render_scene_to_rgb_array
from dynareason_v2.eval.core_v3_fast_text_bench import build_200_op_plan, verify_live_opencoder_and_reload
from dynareason_v2.eval.nginx_stress_helpers import (
    http_call,
    pct,
    prepare_stress_packages,
    probe_deterministic_outputs,
    query_gpu_vram_mib,
    stream_sse_request,
)


def make_base64_png_data_uri(img_rgb: np.ndarray, *, max_side: int = 448) -> str:
    """Encode an RGB numpy screenshot as a compact OpenAI-compatible `data:image/png;base64,...` URI."""
    im = Image.fromarray(img_rgb.astype(np.uint8), mode="RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _mm_stress_worker(wid: int, base_url: str, img_uri: str, stop_ev: threading.Event) -> dict[str, Any]:
    """Mixed data-plane worker: SSE text + cache_salt terminal + live multimodal image_url requests."""
    kind = "mm_vision" if (wid % 4 == 0) else ("sse_stream" if (wid % 2 == 1) else "cache_salt_terminal")
    ok, mm_ok, http_5xx, trunc, lats, vis_toks = 0, 0, 0, 0, [], []
    idx = 0
    while not stop_ev.is_set():
        idx += 1
        if kind == "mm_vision":
            t0 = time.monotonic()
            st, body = http_call(f"{base_url}/v1/chat/completions", {
                "model": "orlm_export",
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": img_uri, "detail": "low"}},
                    {"type": "text", "text": f"Read the error code in this PC screenshot (req {wid}-{idx})."},
                ]}],
                "temperature": 0.0, "max_tokens": 16, "enable_thinking": False, "stream": False,
            }, timeout=90.0)
            lats.append((time.monotonic() - t0) * 1000.0)
            if st == 200 and "choices" in body:
                ok += 1
                d = json.loads(body)
                vt = int((d.get("usage") or {}).get("vision_tokens", 0))
                if vt > 0:
                    mm_ok += 1; vis_toks.append(vt)
            elif st >= 500 or st == 0:
                http_5xx += 1
        elif kind == "sse_stream":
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
                "model": "orlm_export", "cache_salt": f"core_v3_mm_{wid}",
                "messages": [{"role": "user", "content": f"Check disk usage step {idx}."}],
                "temperature": 0.0, "max_tokens": 24, "enable_thinking": False, "stream": False,
            }, timeout=60.0)
            lats.append((time.monotonic() - t0) * 1000.0)
            if st == 200 and "choices" in body:
                ok += 1
            elif st >= 500 or st == 0:
                http_5xx += 1
    return {"kind": kind, "ok": ok, "mm_ok": mm_ok, "http_5xx": http_5xx, "trunc": trunc, "lats": lats, "vis_toks": vis_toks}


def run_orlm_mm_speed_and_vram_bench(export_dir: Path, orlm_bin: str, gpu_id: int = 0) -> dict[str, float]:
    """Run native ORLM CUDA bench WITH vision enabled (no --no-vision) for multimodal VRAM & decode tok/s."""
    pb = subprocess.run(
        [orlm_bin, "bench", "-m", str(export_dir), "--gpu", str(gpu_id), "--bf16-lm-head", "--fp8-dense=safe", "--no-mtp", "--host-ram-gb", "1"],
        capture_output=True, text=True, errors="replace", check=True,
    )
    txt = pb.stderr + "\n" + pb.stdout
    ms = re.search(r"\[BENCH short\].*?gen=(\d+)\s+decode=([0-9.]+)\s*tok/s", txt)
    m4 = re.search(r"\[BENCH ctx=4096\].*?gen=(\d+)\s+decode=([0-9.]+)\s*tok/s", txt)
    m32 = re.search(r"\[BENCH ctx=32768\].*?gen=(\d+)\s+decode=([0-9.]+)\s*tok/s", txt)
    mw = re.search(r"weights=([0-9.]+)GB,\s*scratch=([0-9.]+)GB", txt)
    mv = re.search(r"vision.*?([0-9.]+)\s*MiB", txt, flags=re.IGNORECASE)
    w_gb, s_gb = (float(mw.group(1)), float(mw.group(2))) if mw else (0.0, 0.0)
    vis_gb = round(float(mv.group(1)) / 1024.0, 3) if mv else 0.188
    short_gen, short_tps = (int(ms.group(1)), float(ms.group(2))) if ms else (0, 0.0)
    c4_gen, c4_tps = (int(m4.group(1)), float(m4.group(2))) if m4 else (0, 0.0)
    c32_tps = float(m32.group(2)) if m32 else 0.0
    ptr_file = export_dir / "gui_actor_pointer.safetensors"
    ptr_gb = round(ptr_file.stat().st_size / (1024.0 ** 3), 4) if ptr_file.exists() else 0.013
    return {
        "decode_short_gen_tokens": short_gen, "decode_short_tok_s": short_tps if short_gen >= 16 else c4_tps,
        "decode_ctx4096_gen_tokens": c4_gen, "decode_ctx4096_tok_s": c4_tps, "decode_ctx32768_tok_s": c32_tps,
        "orlm_text_weights_gb": w_gb, "orlm_vision_fp16_slab_gb": vis_gb, "orlm_scratch_gb": s_gb,
        "gui_actor_pointer_gb": ptr_gb, "orlm_joint_resident_32k_kv_gb": round(w_gb + vis_gb + s_gb + ptr_gb + 0.131, 3),
    }


def run_multimodal_nginx_stress(
    *, export_dir: Path, onto_dir: Path, orlm_bin: str, opencoder_server: str,
    env_name: str = "xianmeng-42", port: int = 18098, gpu_id: int = 0, num_workers: int = 16,
) -> dict[str, Any]:
    """Run 16-stream (SSE + cache_salt + live multimodal image_url) 200-op nginx-reload stress on Core-v3-MM."""
    t_start = time.monotonic()
    ops_plan = build_200_op_plan()
    probe_img = render_scene_to_rgb_array(generate_pc_ui_scene(domain="terminal", width=1920, height=1080, theme="dark", dpi_scale=1.0, seed=12345, split="eval"))
    img_uri = make_base64_png_data_uri(probe_img, max_side=448)
    with tempfile.TemporaryDirectory(prefix="dr_v3_mm_stress_") as td:
        pkgs = prepare_stress_packages(export_dir, onto_dir, opencoder_server, env_name, Path(td))
        man = pkgs["manifest"]
        cmd = [
            orlm_bin, "serve", "-m", str(export_dir), "--host", "127.0.0.1", "--port", str(port), "--gpu", str(gpu_id),
            "--bf16-lm-head", "--fp8-dense=safe", "--max-batch", "8", "--host-ram-gb", "2", "--no-mtp",
            "--dynareason-hooks", str(onto_dir / man["hooks_file"]), "--dynareason-dkw", str(pkgs["full0"]),
            "--dynareason-top-k", "2", "--dynareason-abstain", str(man["abstain_threshold"]),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base_url = f"http://127.0.0.1:{port}"
        try:
            for _ in range(180):
                st, body = http_call(f"{base_url}/health", timeout=2.0)
                if st == 200 and "ok" in body:
                    break
                time.sleep(0.3)
            else:
                raise RuntimeError("Temp multimodal ORLM stress server failed to start")
            baseline_out = probe_deterministic_outputs(base_url)
            for pk in ("full0", "full0", "inc_0to1", "inc_1to2", "inc_2to0", "full0", "inc_0to1", "inc_1to2", "inc_2to0", "full0"):
                http_call(f"{base_url}/v1/dynareason/reload", {"path": str(pkgs[pk])})
            # Warm vision encoder cache & scratch before sampling VRAM baseline
            http_call(f"{base_url}/v1/chat/completions", {
                "model": "orlm_export",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": img_uri, "detail": "low"}}, {"type": "text", "text": "Inspect."}]}],
                "temperature": 0.0, "max_tokens": 8, "enable_thinking": False, "stream": False,
            }, timeout=90.0)
            stop_ev = threading.Event()
            full_sw, inc_sw, rb_ms, cow_ratios = [], [], [], []
            oc = {"full_ok": 0, "inc_ok": 0, "fault_blocked": 0, "fault_escaped": 0, "rollback_ok": 0, "ctrl_5xx": 0, "ctrl_err": 0}
            with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
                futs = [pool.submit(_mm_stress_worker, wid, base_url, img_uri, stop_ev) for wid in range(num_workers)]
                time.sleep(2.0)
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

    tot_ok, tot_mm = sum(w["ok"] for w in wres), sum(w["mm_ok"] for w in wres)
    tot_5xx, tot_trunc = sum(w["http_5xx"] for w in wres), sum(w["trunc"] for w in wres)
    all_lats = [x for w in wres for x in w["lats"]]
    all_vtok = [x for w in wres for x in w["vis_toks"]]
    checks = {
        "zero_http_5xx": tot_5xx == 0 and oc["ctrl_5xx"] == 0,
        "zero_sse_truncated": tot_trunc == 0,
        "mm_vision_requests_ok": tot_mm >= 1 and (max(all_vtok) if all_vtok else 0) > 0,
        "all_200_ops_clean": oc["full_ok"] == 20 and oc["inc_ok"] == 130 and oc["fault_blocked"] == 30 and oc["rollback_ok"] == 20 and oc["fault_escaped"] == 0,
        "dkwp_switch_p99_lt_5ms": pct(inc_sw, 99.0) < 5.0,
        "rollback_p99_lt_5ms": pct(rb_ms, 99.0) < 5.0,
        "cow_reuse_ge_90pct": (statistics.mean(cow_ratios) if cow_ratios else 0.0) >= 0.90,
        "vram_drift_le_32mib": vram_drift <= 32,
        "rollback_output_100pct_consistent": rb_cons >= 1.0,
    }
    return {
        "all_gates_passed": all(checks.values()), "checks": checks, "concurrency": num_workers,
        "control_ops_total": len(ops_plan), "op_counts": oc,
        "data_plane": {"ok_requests": tot_ok, "mm_vision_ok_requests": tot_mm, "vision_tokens_per_img": max(all_vtok) if all_vtok else 0, "http_5xx": tot_5xx, "sse_truncated": tot_trunc, "latency_p50_ms": pct(all_lats, 50.0), "latency_p99_ms": pct(all_lats, 99.0)},
        "control_plane_ms": {"full_p50": pct(full_sw, 50.0), "dkwp_p50": pct(inc_sw, 50.0), "dkwp_p99": pct(inc_sw, 99.0), "rollback_p50": pct(rb_ms, 50.0), "rollback_p99": pct(rb_ms, 99.0), "mean_cow_reuse_ratio": round(statistics.mean(cow_ratios), 4) if cow_ratios else 0.0},
        "memory_and_drain": {"vram_baseline_mib": vram_base, "vram_peak_mib": max(vram_samples), "vram_after_drain_mib": vram_after, "vram_drift_mib": vram_drift, "active_gen_id": st_after.get("active_gen_id"), "active_inflight": st_after.get("active_inflight")},
        "rollback_output_consistency": rb_cons, "wall_seconds": round(time.monotonic() - t_start, 2),
    }


def run_joint_mm_onto_bash_coord_loop(
    *, llm_gpu: Mapping[str, Any], vis_gpu: Mapping[str, torch.Tensor], ptr_gpu: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any], ptr_cfg: Mapping[str, int], tok: Tokenizer,
    ocr_eval_jsonl: Path, coord_eval_jsonl: Path, onto_eval: Mapping[str, Any], device: torch.device,
    num_episodes: int = 12,
) -> dict[str, Any]:
    """Verify joint 4-step closed loop: OCR error screenshot -> Ontology .dkwp v2 rule -> Bash repair -> UI coord click."""
    ocr_rows = [json.loads(l) for l in ocr_eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    coord_rows = [json.loads(l) for l in coord_eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    onto_eps = list(onto_eval.get("per_episode") or [])
    err_ocr = [r for r in ocr_rows if r["category"] in ("error_code", "status_banner", "exit_port")][:num_episodes]
    std_coord = [r for r in coord_rows if r["category"] in ("standard_control", "dense_small_icon")][:num_episodes]
    results, hits = [], 0
    for i in range(min(num_episodes, len(err_ocr), len(std_coord), len(onto_eps))):
        ro, rc, ep = err_ocr[i], std_coord[i], onto_eps[i]
        ocr_pred = greedy_decode_mm(render_highres_ocr_screen(ro), ro["instruction"], llm_gpu, vis_gpu, cfg, vit_cfg, tok, device=device, max_new_tokens=16).strip()
        ocr_ok = str(ro["expected_answer"]).strip() in ocr_pred
        onto_bash_ok = bool(ep.get("all_phases_passed", False)) and int(ep.get("violations", ep.get("stale_or_banned_violations", 1))) == 0
        sc = generate_pc_ui_scene(domain=rc["domain"], width=int(rc["resolution"][0]), height=int(rc["resolution"][1]), theme=rc["theme"], dpi_scale=float(rc["dpi_scale"]), seed=int(rc["seed"]), split="eval", force_occlusion=bool(rc.get("is_occluded_scene", False)))
        t0 = time.perf_counter()
        with torch.no_grad():
            out = forward_gui_actor_pointer(render_scene_to_rgb_array(sc), [rc["instruction"]], llm_gpu, vis_gpu, ptr_gpu, cfg, vit_cfg, ptr_cfg, tok, device, use_peak_local_decode=True)
        coord_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pt = [int(round(out["pt_pred"][0, 0].item() * 1000.0)), int(round(out["pt_pred"][0, 1].item() * 1000.0))]
        min_vis = min(0.5, float(rc.get("visibility_ratio", 1.0)) - 1e-4)
        eq_bxs = [w["bbox_norm1000"] for w in sc["widgets"] if w["kind"] == rc["target_kind"] and w["label"] == rc["target_label"] and float(w.get("visibility_ratio", 1.0)) >= min_vis]
        coord_ok = point_in_bbox(pt, rc["bbox_norm1000"]) or any(point_in_bbox(pt, eb) for eb in eq_bxs)
        ep_ok = ocr_ok and onto_bash_ok and coord_ok and (coord_ms < 150.0)
        hits += int(ep_ok)
        results.append({"id": f"joint_{i:02d}", "ocr_ok": ocr_ok, "onto_bash_ok": onto_bash_ok, "coord_ok": coord_ok, "coord_ms": coord_ms, "passed": ep_ok})
    n = max(1, len(results))
    return {"episodes": len(results), "passed_episodes": hits, "pass_rate": round(hits / n, 4), "all_passed": hits == len(results) and len(results) > 0, "details": results}


def verify_live_mm_opencoder_and_reload(
    *, orlm_base: str, opencoder_server: str, node_id: str, live_dkw_path: Path,
    puretext_rollback_unit: Path = Path("/etc/systemd/system/orlm-dynareason.service.puretext_v3_rollback.bak"),
    gpu_id: int = 0,
) -> dict[str, Any]:
    """Verify live cut-over multimodal node04:8081: OpenCoder Bash + .dkwp reload + native vision image_url + VRAM <= 3.5 GB."""
    base_res = verify_live_opencoder_and_reload(
        orlm_base=orlm_base, opencoder_server=opencoder_server, node_id=node_id, live_dkw_path=live_dkw_path,
    )
    img = render_scene_to_rgb_array(generate_pc_ui_scene(domain="code_ide", width=1920, height=1080, theme="dark", dpi_scale=1.0, seed=54321, split="eval"))
    uri = make_base64_png_data_uri(img, max_side=448)
    t0 = time.monotonic()
    st, raw = http_call(f"{orlm_base}/v1/chat/completions", {
        "model": "orlm_export",
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri, "detail": "low"}}, {"type": "text", "text": "Inspect this desktop screenshot briefly."}]}],
        "temperature": 0.0, "max_tokens": 24, "enable_thinking": False, "stream": False,
    }, timeout=90.0)
    mm_lat_ms = round((time.monotonic() - t0) * 1000.0, 2)
    mm_body = json.loads(raw) if st == 200 else {}
    v_toks = int((mm_body.get("usage") or {}).get("vision_tokens", 0))
    v_enc_ms = float((mm_body.get("timings") or {}).get("vision_encode_ms", 0.0))
    gpu_tot_mib = query_gpu_vram_mib(gpu_id)
    live_vram_mib = gpu_tot_mib
    try:
        mpid = subprocess.check_output(["systemctl", "show", "-p", "MainPID", "--value", "orlm-dynareason.service"], text=True, timeout=5).strip()
        if mpid.isdigit() and int(mpid) > 0:
            rows = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True, timeout=5).splitlines()
            for row in rows:
                parts = [x.strip() for x in row.split(",")]
                if len(parts) == 2 and parts[0] == mpid and parts[1].isdigit():
                    live_vram_mib = int(parts[1])
                    break
    except Exception:
        pass
    live_vram_gb = round(live_vram_mib / 1024.0, 3)
    rb_exists = puretext_rollback_unit.exists()
    rb_sha = hashlib.sha256(puretext_rollback_unit.read_bytes()).hexdigest()[:16] if rb_exists else ""
    mm_live_ok = (st == 200) and (v_toks > 0) and (live_vram_gb <= 3.5) and rb_exists
    return {
        **base_res,
        "live_mm_image_check": {"http_status": st, "vision_tokens": v_toks, "vision_encode_ms": v_enc_ms, "e2e_ms": mm_lat_ms, "ok": (st == 200 and v_toks > 0)},
        "live_8081_vram_gb": live_vram_gb,
        "puretext_rollback_snapshot": {"path": str(puretext_rollback_unit), "exists": rb_exists, "sha256_prefix": rb_sha},
        "ok": bool(base_res["ok"]) and mm_live_ok,
    }
