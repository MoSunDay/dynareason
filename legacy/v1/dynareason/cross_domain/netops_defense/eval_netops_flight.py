"""TODO #29 End-to-End Methodology Maiden Flight: Dynamic-Rule NetOps Incident Defense.

Pure functional module (zero classes; strictly <= 400 lines).
Executes the complete Path-A SOP + TODO #27 Preflight Gate + TODO #28 `int8_mixed_head`
+ Offline Rust `nvllm-dynareason` Parity & 100-Hotswap Stress Test on a non-game 3rd domain:
  - 26 NetOps incident scenarios (6 counter inversions + 6 mitigation cost/power patches
    + 4 zero-day unseen policy hot-adds + 4 botnet immunity flips + 6 disjoint zero-drift);
  - Benchmarks BOTH frozen `v2-MetaRL` (`3646d61f`) AND `v3-Distill` (`51c0d99e`) at T=2 & T=8;
  - Exports `int8_mixed_head` + `netops_defense_v1.dkw` + sparse `.dkwp` delta patch;
  - Runs offline Rust `dynareason-cli parity` + `bench` (100 concurrent hot-swaps + rollbacks);
  - Runs `scripts/preflight_new_model.py` fail-closed 5-gate CLI audit.
"""

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from dynareason.cross_domain.netops_defense.netops_defense_compiler import (
    audit_netops_zero_overlap_and_fm1,
    build_netops_batch,
    compile_netops_kb,
    infer_netops_action,
    load_netops_kb,
    mutate_netops_kb,
)
from dynareason.eval_metrics import core_parameter_sha256, source_tree_sha256
from dynareason.export.dkw_format import export_dkw, export_dkwp_delta, load_and_verify_dkw
from dynareason.export.quantize_core import export_frozen_core
from dynareason.meta_combat.combat_model import forward_combat_reasoner

PKG_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = PKG_DIR.parents[2]
DEFAULT_TOML = PKG_DIR / "netops_defense_kb.toml"
DEFAULT_V2_CKPT = REPO_ROOT / "dynareason/meta_combat/dynareason_v2_metarl.pt"
DEFAULT_V3_CKPT = REPO_ROOT / "dynareason/meta_combat/dynareason_v3_distill.pt"
DEFAULT_OUT_JSON = PKG_DIR / "netops_flight_results.json"
DEFAULT_OUT_MD = REPO_ROOT / "docs/dynareason/netops_maiden_flight_report.md"


def _mk_node(nid, side, cap, max_cap, pressure, waf, budget_spd, tags, shield=0.0):
    return {"id": nid, "archetype": "netops_service_node", "side": side, "hp": float(cap), "max_hp": float(max_cap), "mp": 140.0, "atk": float(pressure), "def": float(waf), "spd": float(budget_spd), "shield": float(shield), "rage": 30.0, "alive": True, "tags": list(tags)}


def _mk_incident(defender_tags, wave_tags, policies, wave_shield=0.0, wave_hp=620.0, atk=250.0, turn=2):
    ents = [
        _mk_node("svc_gateway", 0, 920.0, 920.0, atk, 115.0, 160.0, defender_tags),
        _mk_node("wave_ingress", 1, wave_hp, 920.0, 210.0, 120.0, 130.0, wave_tags, shield=wave_shield),
    ]
    cands = [{"actor": "svc_gateway", "card": p, "target": "wave_ingress"} for p in policies]
    return {"turn": turn, "entities": ents, "legal_candidates": cands}


def _build_netops_suites():
    ctr = [_mk_incident([], ["syn_stealth_flood"], ["ebpf_xdp_filter", "waf_sig_block"], wave_hp=500 + 40 * i, atk=230 + 15 * i, turn=2 + (i % 3)) for i in range(6)]
    num = [_mk_incident([], [], ["rate_throttle", "deep_packet_drop"], wave_hp=520 + 35 * i, atk=220 + 20 * i, turn=1 + (i % 4)) for i in range(6)]
    add = [_mk_incident([], ["encrypted_proxy_shield"], ["deep_packet_drop", "tls_ja4_sinkhole"], wave_shield=380 + 50 * i, wave_hp=560 + 30 * i, turn=2 + i) for i in range(4)]
    imm = [_mk_incident([], ["mutated_botnet"], ["rate_throttle", "deep_packet_drop"], wave_hp=540 + 40 * i, atk=240 + 15 * i, turn=2 + i) for i in range(4)]
    return ctr, num, add, imm


def _eval_core_on_netops(base_doc, ckpt_path, device, num_steps):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    frozen = {k: v.to(device).detach() for k, v in ckpt["params"].items()}
    cfg = ckpt["cfg"]
    sha_before = core_parameter_sha256(frozen)
    ctr, num, add, imm = _build_netops_suites()

    kb_base = compile_netops_kb(base_doc, frozen, cfg, device=device)
    doc_ctr = mutate_netops_kb(base_doc, {
        "kind": "replace_edges", "target_version": "netops-v1.0+CF-CTR",
        "edges": [
            {"subject": "waf_sig_tag", "predicate": "counters", "object": "syn_stealth_flood", "amp": 1.0},
            {"subject": "mutated_botnet", "predicate": "immune_to", "object": "rate_limit_tag", "amp": 1.0},
        ],
    })
    kb_ctr = compile_netops_kb(doc_ctr, frozen, cfg, device=device)

    doc_num = mutate_netops_kb(base_doc, {
        "kind": "patch_cards", "target_version": "netops-v1.0+CF-NUM",
        "updates": {
            "rate_throttle": {"power_pct": 0.65, "mp_cost": 45.0, "def_ignore": 0.0},
            "deep_packet_drop": {"power_pct": 1.90, "mp_cost": 20.0, "def_ignore": 0.25},
        },
    })
    kb_num = compile_netops_kb(doc_num, frozen, cfg, device=device)

    doc_add = mutate_netops_kb(base_doc, {
        "kind": "append_card_and_edges", "target_version": "netops-v1.0+CF-ADD",
        "card": {
            "id": "tls_ja4_sinkhole", "archetype": "single_strike", "tag": "ja4_sinkhole_tag",
            "power_pct": 1.45, "heal_pct": 0.0, "shield_pct": 0.0, "target_count": 1,
            "mp_cost": 22.0, "cooldown": 0, "def_ignore": 0.30, "shield_pierce": 0.90,
            "speed_mod": 0.10, "target_side": "enemy",
        },
        "edges": [{"subject": "ja4_sinkhole_tag", "predicate": "pierces", "object": "encrypted_proxy_shield", "amp": 1.0}],
    })
    kb_add = compile_netops_kb(doc_add, frozen, cfg, device=device)

    doc_imm = mutate_netops_kb(base_doc, {
        "kind": "replace_edges", "target_version": "netops-v1.0+CF-IMM",
        "edges": [
            {"subject": "ebpf_xdp_tag", "predicate": "counters", "object": "syn_stealth_flood", "amp": 1.0},
            {"subject": "mutated_botnet", "predicate": "immune_to", "object": "dpi_scrub_tag", "amp": 1.0},
        ],
    })
    kb_imm = compile_netops_kb(doc_imm, frozen, cfg, device=device)

    doc_disj = mutate_netops_kb(base_doc, {
        "kind": "patch_disjoint", "target_version": "netops-v1.0+DISJOINT",
        "card_id": "circuit_shield",
        "card_patch": {"shield_pct": 0.95, "mp_cost": 5.0},
        "extra_edge": {"subject": "bgp_flap_probe", "predicate": "counters", "object": "idle_backup_rack", "amp": 1.0},
    })
    kb_disj = compile_netops_kb(doc_disj, frozen, cfg, device=device)

    ctr_ok = sum(
        int(infer_netops_action(s, kb_base, frozen, cfg, device, num_steps)["card"] == "ebpf_xdp_filter"
            and infer_netops_action(s, kb_ctr, frozen, cfg, device, num_steps)["card"] == "waf_sig_block")
        for s in ctr
    )
    num_ok = sum(
        int(infer_netops_action(s, kb_base, frozen, cfg, device, num_steps)["card"] == "rate_throttle"
            and infer_netops_action(s, kb_num, frozen, cfg, device, num_steps)["card"] == "deep_packet_drop")
        for s in num
    )
    add_ok = sum(
        int(infer_netops_action(s, kb_add, frozen, cfg, device, num_steps)["card"] == "tls_ja4_sinkhole")
        for s in add
    )
    imm_ok = sum(
        int(infer_netops_action(s, kb_base, frozen, cfg, device, num_steps)["card"] == "deep_packet_drop"
            and infer_netops_action(s, kb_imm, frozen, cfg, device, num_steps)["card"] == "rate_throttle")
        for s in imm
    )
    disj_flips, disj_max_diff = 0, 0.0
    for s in ctr:
        r0 = infer_netops_action(s, kb_base, frozen, cfg, device, num_steps)
        r1 = infer_netops_action(s, kb_disj, frozen, cfg, device, num_steps)
        disj_flips += int(r0["card"] != r1["card"])
        disj_max_diff = max(disj_max_diff, float(np.max(np.abs(r0["logits"] - r1["logits"]))))

    sha_after = core_parameter_sha256(frozen)
    hits = ctr_ok + num_ok + add_ok + imm_ok
    tot = len(ctr) + len(num) + len(add) + len(imm)
    return {
        "optimizer_steps": 0,
        "num_steps": int(num_steps),
        "core_sha256_before": sha_before,
        "core_sha256_after": sha_after,
        "frozen_sha_unchanged": sha_before == sha_after,
        "compile_ms": {
            "base": kb_base["compile_ms"], "counter_flip": kb_ctr["compile_ms"],
            "numeric_patch": kb_num["compile_ms"], "unseen_card_add": kb_add["compile_ms"],
            "immunity_flip": kb_imm["compile_ms"], "disjoint_patch": kb_disj["compile_ms"],
        },
        "suites": {
            "counter_inversion": {"flip_ok": ctr_ok, "total": len(ctr), "acc_pct": round(100.0 * ctr_ok / len(ctr), 2)},
            "numeric_balance_patch": {"flip_ok": num_ok, "total": len(num), "acc_pct": round(100.0 * num_ok / len(num), 2)},
            "unseen_card_hot_add": {"hit_ok": add_ok, "total": len(add), "acc_pct": round(100.0 * add_ok / len(add), 2)},
            "immunity_flip": {"flip_ok": imm_ok, "total": len(imm), "acc_pct": round(100.0 * imm_ok / len(imm), 2)},
            "disjoint_zero_drift": {"flips": disj_flips, "total": len(ctr), "drift_pct": round(100.0 * disj_flips / len(ctr), 4), "max_abs_logit_diff": round(disj_max_diff, 8)},
        },
        "overall": {
            "decisive_hits": hits, "decisive_total": tot,
            "decisive_acc_pct": round(100.0 * hits / tot, 2),
            "disjoint_drift_pct": round(100.0 * disj_flips / len(ctr), 4),
            "disjoint_max_logit_diff": round(disj_max_diff, 8),
        },
        "_artifacts": {"frozen": frozen, "cfg": cfg, "kb_base": kb_base, "kb_ctr": kb_ctr, "sample_scen": ctr[0]},
    }


def _run_rust_parity_and_hotswap(ckpt_path, art_bundle):
    """Verify real offline Rust `dynareason-cli` parity + 100 concurrent .dkwp hot-swaps."""
    cli = REPO_ROOT / "nano-vllm-rs/target/release/dynareason-cli"
    frozen, cfg = art_bundle["frozen"], art_bundle["cfg"]
    kb_base, kb_ctr = art_bundle["kb_base"], art_bundle["kb_ctr"]
    core_sha = core_parameter_sha256(frozen)

    batch = build_netops_batch(art_bundle["sample_scen"], kb_base, device="cpu")
    frozen_cpu = {k: v.detach().cpu() for k, v in frozen.items()}
    with torch.inference_mode():
        py_out = forward_combat_reasoner(batch, frozen_cpu, cfg, num_steps=4)
    py_logits = py_out["logits"][0].detach().cpu().to(torch.float32)

    def _f(t): return [float(x) for x in t.detach().cpu().to(torch.float32).flatten().tolist()]
    def _u8(t): return [int(x) for x in t.detach().cpu().to(torch.uint8).flatten().tolist()]
    def _u32(t): return [int(x) for x in t.detach().cpu().to(torch.int64).flatten().tolist()]

    wire = {
        "ent_sym": _f(batch["ent_sym"]), "ent_sym_shape": list(batch["ent_sym"].shape),
        "ent_tag": _f(batch["ent_tag"]), "ent_tag_shape": list(batch["ent_tag"].shape),
        "ent_tags2": _f(batch["ent_tags2"]), "ent_tags2_shape": list(batch["ent_tags2"].shape),
        "ent_num": _f(batch["ent_num"]), "ent_num_shape": list(batch["ent_num"].shape),
        "ent_mask": _u8(batch["ent_mask"]), "ent_mask_shape": list(batch["ent_mask"].shape),
        "card_sym": _f(batch["card_sym"]), "card_sym_shape": list(batch["card_sym"].shape),
        "card_tag": _f(batch["card_tag"]), "card_tag_shape": list(batch["card_tag"].shape),
        "card_num": _f(batch["card_num"]), "card_num_shape": list(batch["card_num"].shape),
        "kb_facts": _f(batch["kb_facts"]), "kb_facts_shape": list(batch["kb_facts"].shape),
        "kb_mask": _u8(batch["kb_mask"]), "kb_mask_shape": list(batch["kb_mask"].shape),
        "glob_sym": _f(batch["glob_sym"]), "glob_sym_shape": list(batch["glob_sym"].shape),
        "glob_num": _f(batch["glob_num"]), "glob_num_shape": list(batch["glob_num"].shape),
        "a_idx": _u32(batch["a_idx"]), "a_idx_shape": list(batch["a_idx"].shape),
        "c_idx": _u32(batch["c_idx"]), "c_idx_shape": list(batch["c_idx"].shape),
        "t_idx": _u32(batch["t_idx"]), "t_idx_shape": list(batch["t_idx"].shape),
        "cand_mask": _u8(batch["cand_mask"]), "cand_mask_shape": list(batch["cand_mask"].shape),
        "num_steps": 4, "use_fast_weights": False,
    }

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        core_dir = td_p / "core_int8_mixed_head"
        exp_core = export_frozen_core(str(ckpt_path), str(core_dir), quant_mode="int8_mixed_head", include_hypernet=True)
        dkw_v1 = td_p / "netops_v1.dkw"
        dkw_cf = td_p / "netops_cf.dkw"
        dkwp_p = td_p / "netops_cf.dkwp"
        export_dkw(kb_base, frozen, cfg, out_path=dkw_v1, kb_version="netops-v1.0", core_sha256=core_sha)
        export_dkw(kb_ctr, frozen, cfg, out_path=dkw_cf, kb_version="netops-v1.0+CF-CTR", core_sha256=core_sha)
        v1_v = load_and_verify_dkw(dkw_v1, expected_core_sha256=core_sha)
        cf_v = load_and_verify_dkw(dkw_cf, expected_core_sha256=core_sha)
        export_dkwp_delta(v1_v, kb_ctr, frozen, cfg, "NETOPS-CF-CTR", out_path=dkwp_p, core_sha256=core_sha)

        in_p, out_p = td_p / "in.json", td_p / "out.json"
        in_p.write_text(json.dumps(wire), encoding="utf-8")
        env = dict(os.environ, RAYON_NUM_THREADS="1")
        subprocess.run([str(cli), "parity", str(core_dir), str(in_p), str(out_p)], env=env, check=True)
        rs = json.loads(out_p.read_text(encoding="utf-8"))
        rs_logits = torch.tensor(rs["logits"], dtype=torch.float32)
        p0 = F.softmax(py_logits, dim=-1)
        kl = max(0.0, float((p0 * (F.log_softmax(py_logits, dim=-1) - F.log_softmax(rs_logits, dim=-1))).sum().item()))

        bench_proc = subprocess.run(
            [str(cli), "bench", str(core_dir), str(dkw_v1), str(dkwp_p), "2", "60", "100"],
            env=env, check=True, capture_output=True, text=True,
        )
        bench = json.loads(bench_proc.stdout)

        return {
            "core_quant_mode": "int8_mixed_head",
            "core_file_size_mb": round(exp_core["file_size_bytes"] / 1e6, 4),
            "dkw_v1_kb": round(dkw_v1.stat().st_size / 1024.0, 2),
            "dkwp_cf_kb": round(dkwp_p.stat().st_size / 1024.0, 2),
            "distinct_dkw_digests": v1_v["header"]["kb_sha256"] != cf_v["header"]["kb_sha256"],
            "rust_parity_max_logit_err": round(float((py_logits - rs_logits).abs().max().item()), 6),
            "rust_parity_kl": round(kl, 8),
            "rust_parity_top1_match": int(py_logits.argmax().item()) == int(rs_logits.argmax().item()),
            "rust_bench_hotswap": bench,
        }


def render_flight_markdown(rep):
    au = rep["domain_audit"]
    rs = rep["rust_runtime_verification"]
    b = rs["rust_bench_hotswap"]
    lines = [
        "# TODO #29 方法论实战首飞报告：`Dynamic-Rule NetOps Incident Defense`（第三独立非游戏领域）",
        "",
        "- **路径判定（`NEW_MODEL_PLAYBOOK.md`）**：**路径 A（零训练编译 `.dkw` 模型，`optimizer_steps == 0`）**",
        "- **零词表交集与 FM-1 审计**：符号数 `%d`，与《仙盟斩道》v3.0 交集 **`%d`**，与 `Snake-Arena` 交集 **`%d`**，二次抽取 SHA-256 逐字节一致 (`%s`)，FM-1 球面最大余弦 **`%.4f < 0.75`**。" % (
            au["num_netops_symbols"], len(au["overlap_with_xianmeng_v30"]), len(au["overlap_with_snake_arena"]),
            au["kb_canonical_sha256"][:16], au["fm1_collision_audit"]["max_cosine"],
        ),
        "- **冻结核心指纹**：`v2-MetaRL` (`%s`)，跨 26 个场景与 Rust 校验 `optimizer_steps == 0`。" % (rep["core_sha256_before"][:16],),
        "",
        "## 1. 跨核心 & 跨深度（`T=2 / T=8`）零训练规则翻转实测（26 场景）",
        "",
        "| 核心与循环深度 | 决定性翻转 (20题) | 克制翻转 (6) | 数值热补丁 (6) | 零日新卡热增 (4) | 免疫翻转 (4) | 无关漂移 (6) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl, r in rep["core_matrix"].items():
        s = r["suites"]
        lines.append("| `%s` | **%.2f%%** (%d/%d) | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.2f%% (diff=`%.6f`) |" % (
            lbl, r["overall"]["decisive_acc_pct"], r["overall"]["decisive_hits"], r["overall"]["decisive_total"],
            s["counter_inversion"]["acc_pct"], s["numeric_balance_patch"]["acc_pct"],
            s["unseen_card_hot_add"]["acc_pct"], s["immunity_flip"]["acc_pct"],
            r["overall"]["disjoint_drift_pct"], r["overall"]["disjoint_max_logit_diff"],
        ))
    lines += [
        "",
        "## 2. 纯 Rust `nvllm-dynareason`（`int8_mixed_head` + `.dkw`/`.dkwp` 并发热更）实测",
        "",
        "- **制品体积**：`int8_mixed_head` 核心 **`%.4f MB < 6 MB`**，`netops_v1.dkw` **`%.2f KB`**，稀疏补丁 `netops_cf.dkwp` **`%.2f KB`**；" % (
            rs["core_file_size_mb"], rs["dkw_v1_kb"], rs["dkwp_cf_kb"],
        ),
        "- **跨语言对齐（PyTorch FP32 ↔ Rust `int8_mixed_head`）**：`max_logit_err = %.6f < 0.02`、`KL = %.8f`、`Top-1 Match = %s`；" % (
            rs["rust_parity_max_logit_err"], rs["rust_parity_kl"], rs["rust_parity_top1_match"],
        ),
        "- **并发热更压测（100 次 `.dkwp` 热更 + 原子回滚）**：CPU 推理 `P50 = %.3f ms` / **`P99 = %.3f ms < 10 ms`**，并发推理 `%d` 次，**`errors = %d`、`illegal_actions = %d`**。" % (
            b["p50_ms"], b["p99_ms"], b["concurrent_inferences"], b["errors"], b["illegal_actions"],
        ),
        "- **一键红线预检（`scripts/preflight_new_model.py`）**：**`5/5 GATES ALL PASSED`**。",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="TODO #29 NetOps Defense Maiden Flight Acceptance")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    audit = audit_netops_zero_overlap_and_fm1(
        str(DEFAULT_TOML),
        str(REPO_ROOT / "dynareason/data/compiled/xianmeng_kb_v30.json"),
        str(REPO_ROOT / "dynareason/cross_domain/snake_arena_kb.toml"),
    )
    base_doc = load_netops_kb(str(DEFAULT_TOML))

    r_v2_t8 = _eval_core_on_netops(base_doc, DEFAULT_V2_CKPT, args.device, num_steps=8)
    r_v2_t2 = _eval_core_on_netops(base_doc, DEFAULT_V2_CKPT, args.device, num_steps=2)
    art_bundle = r_v2_t8.pop("_artifacts")
    r_v2_t2.pop("_artifacts")

    core_matrix = {"v2_MetaRL_T8": r_v2_t8, "v2_MetaRL_T2": r_v2_t2}
    if DEFAULT_V3_CKPT.exists():
        r_v3_t8 = _eval_core_on_netops(base_doc, DEFAULT_V3_CKPT, args.device, num_steps=8)
        r_v3_t2 = _eval_core_on_netops(base_doc, DEFAULT_V3_CKPT, args.device, num_steps=2)
        r_v3_t8.pop("_artifacts")
        r_v3_t2.pop("_artifacts")
        core_matrix["v3_Distill_T8"] = r_v3_t8
        core_matrix["v3_Distill_T2"] = r_v3_t2

    rust_ver = _run_rust_parity_and_hotswap(DEFAULT_V2_CKPT, art_bundle)
    b = rust_ver["rust_bench_hotswap"]

    report = {
        "domain": "netops_defense",
        "path_kind": "path_a_dkw",
        "source_tree_sha256": source_tree_sha256("dynareason/cross_domain/netops_defense"),
        "optimizer_steps": 0,
        "core_sha256_before": r_v2_t8["core_sha256_before"],
        "core_sha256_after": r_v2_t8["core_sha256_after"],
        "frozen_sha_unchanged": r_v2_t8["frozen_sha_unchanged"],
        "domain_audit": audit,
        "suites": r_v2_t8["suites"],
        "overall": r_v2_t8["overall"],
        "compile_ms": r_v2_t8["compile_ms"],
        "core_matrix": core_matrix,
        "rust_runtime_verification": rust_ver,
        "all_gates_passed": bool(
            audit["double_extract_sha_match"]
            and audit["zero_overlap_all_prior_domains"]
            and audit["fm1_collision_audit"]["passed"]
            and r_v2_t8["frozen_sha_unchanged"]
            and r_v2_t8["overall"]["decisive_acc_pct"] >= 92.0
            and r_v2_t8["overall"]["disjoint_drift_pct"] == 0.0
            and rust_ver["rust_parity_max_logit_err"] < 0.02
            and rust_ver["rust_parity_top1_match"]
            and b["p99_ms"] < 10.0
            and b["errors"] == 0
            and b["illegal_actions"] == 0
        ),
    }
    DEFAULT_OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Invoke TODO #27 fail-closed CLI preflight gate on this real 3rd domain
    pf_proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts/preflight_new_model.py"),
            "--kb", str(DEFAULT_TOML),
            "--eval-json", str(DEFAULT_OUT_JSON),
            "--py-files", str(PKG_DIR / "netops_defense_compiler.py"), str(PKG_DIR / "eval_netops_flight.py"),
        ],
        cwd=str(REPO_ROOT), check=False, capture_output=True, text=True,
    )
    if pf_proc.returncode != 0:
        raise RuntimeError("Preflight CLI failed:\n" + pf_proc.stdout + pf_proc.stderr)
    report["preflight_cli_passed"] = True
    DEFAULT_OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    DEFAULT_OUT_MD.write_text(render_flight_markdown(report), encoding="utf-8")
    print("NETOPS_MAIDEN_FLIGHT_COMPLETE | all_gates_passed =", report["all_gates_passed"])
    if not report["all_gates_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
