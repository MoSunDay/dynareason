#!/usr/bin/env python3
"""13-1 Builder: hardcase flywheel, 20B-25B 3-shard Main corpus, configs/core_v3_main_450m.json & ORLM parity (0 class)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from dynareason_v2.backbone.core_v3_config import (  # noqa: E402
    count_core_v3_params,
    estimate_core_v3_vram_gb,
    make_core_v3_config,
    validate_core_v3_config,
)
from dynareason_v2.backbone.core_v3_loop import forward_core_v3, init_core_v3_params  # noqa: E402
from dynareason_v2.backbone.core_v3_orlm import verify_core_v3_orlm_layer_parity_and_bench  # noqa: E402
from dynareason_v2.compiler.seq_hyper_compiler import compile_seq_shards_to_dkw_v2, init_seq_hyper_compiler_params  # noqa: E402
from dynareason_v2.data_pipeline.hardcase_flywheel import run_hardcase_flywheel  # noqa: E402
from dynareason_v2.data_pipeline.pretrain_shard_factory import EDITION_TOKEN_TARGETS, build_three_pretrain_shards  # noqa: E402
from dynareason_v2.moe.hook_layer import pack_bank_for_forward  # noqa: E402
from dynareason_v2.protocol.dkw_v2 import load_and_verify_dkw_v2  # noqa: E402


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    return obj


def _probe_live_8081(base_url: str = "http://127.0.0.1:8081") -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base_url}/health", timeout=5) as r1:
            h = json.loads(r1.read().decode("utf-8"))
        with opener.open(f"{base_url}/v1/dynareason/status", timeout=5) as r2:
            st = json.loads(r2.read().decode("utf-8"))
        return {"ok": h.get("status") == "ok" and bool(st.get("enabled")), "active_model": h.get("active_model"), "active_gen_id": st.get("active_gen_id"), "active_experts": st.get("active_experts")}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _build_main_450m_config_file(config_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = make_core_v3_config("main", vision_enabled=False)
    validate_core_v3_config(cfg)
    p_text = count_core_v3_params(cfg)
    p_mm = count_core_v3_params(make_core_v3_config("main", vision_enabled=True))
    vram_32k = estimate_core_v3_vram_gb(cfg, kv_tokens=32768)
    doc = {
        "schema_version": "dynareason-core-v3-main-450m-config-v1",
        "milestone": "13-1",
        "model_config": _json_safe(cfg),
        "param_counts": p_text,
        "reserved_multimodal_param_counts": p_mm,
        "vram_estimate_32k_gb": vram_32k,
        "corpus_schedule": {
            **EDITION_TOKEN_TARGETS["main"],
            "tokenizer_path": "artifacts/core_v3/open_qwen_shards/tokenizer.json",
            "vocab_size": 32768,
            "num_shards": 3,
            "zero_nccl_diloco_sync": True,
            "hardcase_flywheel_path": "artifacts/core_v3_main/hardcase_flywheel/hardcases_merged.jsonl",
            "open_qwen_corpus_manifest": "artifacts/core_v3/open_qwen_shards/manifest.json",
        },
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cfg, doc


def _verify_main_450m_loop_moe_and_orlm(cfg: dict[str, Any], *, tokenizer_dir: Path, orlm_bin: str) -> dict[str, Any]:
    params = init_core_v3_params(cfg, seed=1301, dtype=torch.bfloat16)
    ids = torch.tensor([[1, 17, 42, 128, 512, 1024]], dtype=torch.long)
    # 1. Verify K=1..3 latent recursive Loop in core_v3_loop.py (0 rewrite!)
    with torch.no_grad():
        o1 = forward_core_v3(ids, params, cfg, loop_steps=1)
        o2 = forward_core_v3(ids, params, cfg, loop_steps=2)
        o3 = forward_core_v3(ids, params, cfg, loop_steps=3)
    loop_ok = (
        o1["loop_steps"] == 1 and o2["loop_steps"] == 2 and o3["loop_steps"] == 3
        and bool(torch.isfinite(o1["logits"]).all())
        and bool(torch.isfinite(o2["logits"]).all())
        and bool(torch.isfinite(o3["logits"]).all())
        and (not torch.allclose(o1["logits"], o2["logits"]))
        and (not torch.allclose(o2["logits"], o3["logits"]))
    )
    # 2. Verify native 4-layer Ontology-MoE mount on hook_layers=[20,21,22,23] (zero drift at gamma=0)
    h_phi = init_seq_hyper_compiler_params(
        d_model=cfg["hidden_size"], router_dim=cfg["router_dim"], rank_rule=cfg["rank_rule"],
        fact_dim=cfg["fact_dim"], num_hook_layers=len(cfg["hook_layers"]), seed=13,
    )
    shard = {"shard_id": "dom_main_probe", "rule_summary": "main probe", "seq_facts": [{"subject": "gw", "relation": "port", "value_text": "8890"}]}
    dkw, _, _ = compile_seq_shards_to_dkw_v2(
        [shard], h_phi, tokenize_fn=lambda s: [10 + (ord(c) % 40) for c in s], embed_w=params["embed_tokens.weight"].float(),
        compatible_core_sha256="0" * 64, hook_layers=cfg["hook_layers"], d_model=cfg["hidden_size"],
        router_dim=cfg["router_dim"], rank_rule=cfg["rank_rule"], fact_dim=cfg["fact_dim"], ontology_sha256="f" * 64,
    )
    bank = pack_bank_for_forward(load_and_verify_dkw_v2(dkw, expected_core_sha256="0" * 64))
    with torch.no_grad():
        o_zero = forward_core_v3(ids, params, cfg, onto_bank=bank, loop_steps=1)
        zero_drift_max = float((o1["logits"].float() - o_zero["logits"].float()).abs().max().item())
        params["hooks"][cfg["hook_layers"][-1]]["gamma"].fill_(1.0)
        params["hooks"][cfg["hook_layers"][-1]]["fact_query"]["bias"].fill_(2.0)
        o_act = forward_core_v3(ids, params, cfg, onto_bank=bank, loop_steps=1)
        active_delta_max = float((o1["logits"].float() - o_act["logits"].float()).abs().max().item())
        params["hooks"][cfg["hook_layers"][-1]]["gamma"].zero_()
    moe_ok = (zero_drift_max <= 1e-4) and (active_delta_max > 1e-3)

    # 3. Real ORLM dump-hidden layer-by-layer parity across 24 layers + speed/VRAM bench on GPU 0
    orlm_res = verify_core_v3_orlm_layer_parity_and_bench(
        params, cfg, orlm_bin=orlm_bin, tokenizer_dir=tokenizer_dir,
        token_ids=(1, 17, 42, 128, 512), check_layers=(1, 4, 8, 12, 16, 20, 24),
        gpu_id=0, run_bench=True,
    )
    return {
        "loop_k1_k2_k3_verified": loop_ok,
        "native_4layer_onto_moe": {"hook_layers": list(cfg["hook_layers"]), "zero_drift_max_abs": round(zero_drift_max, 6), "active_delta_max_abs": round(active_delta_max, 6), "passed": moe_ok},
        "orlm_dump_hidden_parity": orlm_res,
    }


def main() -> int:
    t0 = time.monotonic()
    tok_dir = REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards"
    main_dir = REPO_ROOT / "artifacts" / "core_v3_main"
    config_path = REPO_ROOT / "configs" / "core_v3_main_450m.json"
    report_path = REPO_ROOT / "reports" / "core_v3_main_data_manifest.json"

    live_before = _probe_live_8081()
    flywheel = run_hardcase_flywheel(
        out_dir=main_dir / "hardcase_flywheel", eval_dir=REPO_ROOT / "eval_data",
        opencoder_server="http://127.0.0.1:8091", n_bash=48, n_onto=48, n_ui=48, seed=20261301,
    )
    shard_manifest = build_three_pretrain_shards(
        out_dir=main_dir / "pretrain_shards",
        tokenizer_json=tok_dir / "tokenizer.json",
        bash_synth_dir=REPO_ROOT / "artifacts" / "core_v3" / "bash_synth",
        seed_jsonl=Path(flywheel["merged_jsonl"]),
        eval_dir=REPO_ROOT / "eval_data",
        edition="main", num_shards=3, docs_per_shard=1200, val_docs=180, seed=20261310,
    )
    open_qwen_man = json.loads((tok_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg, cfg_doc = _build_main_450m_config_file(config_path)
    arch_ver = _verify_main_450m_loop_moe_and_orlm(cfg, tokenizer_dir=tok_dir, orlm_bin="/root/orlm/zig-out/bin/orlm")
    live_after = _probe_live_8081()

    orlm_p = arch_ver["orlm_dump_hidden_parity"]
    gates = {
        "hardcase_reverify_100pct": bool(flywheel["all_gates_passed"]) and float(flywheel["reverification"]["reverify_pass_rate"]) == 1.0,
        "hardcase_zero_13gram_and_hash_overlap": float(flywheel["decontamination"]["residual_eval_leakage_rate"]) == 0.0 and int(flywheel["decontamination"]["eval_image_scene_hash_collisions"]) == 0,
        "main_20b_25b_3shard_zero_leak_and_disjoint": (
            20.0 <= float(EDITION_TOKEN_TARGETS["main"]["target_total_tokens_b"]) <= 25.0
            and bool(shard_manifest["ok"])
            and float(shard_manifest["decontamination"]["overlap_13gram_rate"]) == 0.0
            and int(shard_manifest["exclusive_cross_shard_overlap"]) == 0
            and int(shard_manifest["sensitive_residual_count"]) == 0
            and float(open_qwen_man["residual_eval_leakage_rate"]) == 0.0
        ),
        "main_450m_config_loop_and_onto_moe_ok": bool(arch_ver["loop_k1_k2_k3_verified"]) and bool(arch_ver["native_4layer_onto_moe"]["passed"]) and (435_000_000 <= cfg_doc["param_counts"]["active_total_params"] <= 465_000_000),
        "main_450m_orlm_dump_hidden_cos_gt_0_9999": bool(orlm_p["ok"]) and float(orlm_p["min_layer_cos"]) > 0.9999 and float(orlm_p["final_logits_cos"]) > 0.9999,
        "live_8081_fast_mm_untouched": bool(live_before["ok"]) and bool(live_after["ok"]) and live_before.get("active_gen_id") == live_after.get("active_gen_id"),
    }
    report: dict[str, Any] = {
        "schema_version": "dynareason-core-v3-main-data-manifest-v1",
        "todo_id": "pt-01MA77CB55Q3AYP9XQVD2YWA6W",
        "milestone": "13-1",
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "hardcase_flywheel": flywheel,
        "main_three_shard_corpus": {
            "edition_target": EDITION_TOKEN_TARGETS["main"],
            "streaming_shards": shard_manifest,
            "cached_open_qwen_corpus": {
                "manifest_path": str((tok_dir / "manifest.json").resolve()),
                "total_train_tokens": open_qwen_man["total_train_tokens"],
                "total_val_tokens": open_qwen_man["total_val_tokens"],
                "residual_eval_leakage_rate": open_qwen_man["residual_eval_leakage_rate"],
                "vocab_size": open_qwen_man["vocab_size"],
            },
        },
        "core_v3_main_450m_verification": {
            "param_counts": cfg_doc["param_counts"],
            "reserved_multimodal_param_counts": cfg_doc["reserved_multimodal_param_counts"],
            "vram_estimate_32k_gb": cfg_doc["vram_estimate_32k_gb"],
            **arch_ver,
        },
        "live_8081_guard": {"before": live_before, "after": live_after},
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    report["report_sha256"] = hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"all_gates_passed": report["all_gates_passed"], "gates": gates, "min_layer_cos": orlm_p["min_layer_cos"], "final_logits_cos": orlm_p["final_logits_cos"], "report_sha256": report["report_sha256"][:16]}, indent=2, ensure_ascii=False))
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
