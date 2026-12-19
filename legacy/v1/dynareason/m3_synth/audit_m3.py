"""M3 zero-optimizer frozen-SHA audit & markdown report renderer (TODO #11).

Pure functional module (zero classes; strictly <= 400 lines).
"""

import json
import time

import torch

from dynareason.eval_metrics import (
    core_parameter_sha256, kl_divergence, latency_percentiles,
)
from dynareason.m3_synth.m3_model import forward_m3
from dynareason.m3_synth.primitives import PRIMITIVE_NAMES

_HOPS_P0 = (2, 3, 4, 5, 6)
_HOPS_P3 = (4, 5, 6)


def _eval_split(data, frozen, cfg, num_steps, batch_size=256):
    n = int(data["label"].shape[0])
    preds_all, probs_all = [], []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            sl = {k: v[start:end] for k, v in data.items()}
            out = forward_m3(sl, frozen, cfg, num_steps=num_steps)
            preds_all.append(out["logits"].argmax(dim=-1))
            probs_all.append(out["probs"])
    return torch.cat(preds_all, dim=0), torch.cat(probs_all, dim=0)


def audit_frozen_m3(frozen, cfg, datasets, device="cpu"):
    """Full zero-optimizer frozen-SHA audit across primitives, hops, CF, disjoint, and T=2/4/8."""
    sha0 = core_parameter_sha256(frozen)
    te = datasets["test"]
    preds8, _ = _eval_split(te, frozen, cfg, num_steps=8)
    ok8 = (preds8 == te["label"]).float()
    overall_acc = float(ok8.mean().item())

    per_primitive = {}
    for pid, pname in enumerate(PRIMITIVE_NAMES):
        m = te["prim_id"] == pid
        per_primitive[pname] = round(float(ok8[m].mean().item()), 6)
    worst_prim = min(per_primitive, key=lambda k: per_primitive[k])
    worst_prim_acc = per_primitive[worst_prim]

    per_hop = {}
    for h in _HOPS_P0:
        m = (te["prim_id"] == 0) & (te["hop_count"] == h)
        if bool(m.any().item()):
            per_hop["multihop_H%d" % h] = round(float(ok8[m].mean().item()), 6)
    for h in _HOPS_P3:
        m = (te["prim_id"] == 3) & (te["hop_count"] == h)
        if bool(m.any().item()):
            per_hop["composite_H%d" % h] = round(float(ok8[m].mean().item()), 6)

    scaling = {}
    mask_comp46 = (te["prim_id"] == 3) & (te["hop_count"] >= 4)
    mask_mh46 = (te["prim_id"] == 0) & (te["hop_count"] >= 4)
    mask_all46 = mask_comp46 | mask_mh46
    for t_step in (2, 4, 8):
        pt, _ = _eval_split(te, frozen, cfg, num_steps=t_step)
        okt = (pt == te["label"]).float()
        scaling["T=%d" % t_step] = {
            "overall": round(float(okt.mean().item()), 6),
            "multihop_4to6": round(float(okt[mask_mh46].mean().item()), 6),
            "composite_4to6": round(float(okt[mask_comp46].mean().item()), 6),
            "combined_4to6": round(float(okt[mask_all46].mean().item()), 6),
        }

    bp, bpr = _eval_split(datasets["cf_test_base"], frozen, cfg, num_steps=8)
    cp, _ = _eval_split(datasets["cf_test_edit"], frozen, cfg, num_steps=8)
    dp, dpr = _eval_split(datasets["cf_test_dis"], frozen, cfg, num_steps=8)
    bg, cg = datasets["cf_test_base"]["label"], datasets["cf_test_edit"]["label"]
    flipped = bg != cg
    base_ok = (bp == bg) & flipped
    cf_uncond = float((cp[flipped] == cg[flipped]).float().mean().item())
    cf_cond = float((cp[base_ok] == cg[base_ok]).float().mean().item()) if bool(base_ok.any().item()) else 0.0
    dis_flip = float((dp != bp).float().mean().item())
    dis_kl = float(sum(kl_divergence(a, b) for a, b in zip(bpr.cpu().tolist(), dpr.cpu().tolist())) / max(int(bp.shape[0]), 1))

    one = {k: v[:1] for k, v in te.items()}
    with torch.no_grad():
        for _ in range(5):
            forward_m3(one, frozen, cfg, num_steps=8)
        times = []
        for _ in range(30):
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            forward_m3(one, frozen, cfg, num_steps=8)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)

    sha1 = core_parameter_sha256(frozen)
    assert sha0 == sha1, "frozen core SHA-256 mutated during M3 audit!"
    mono_comp = scaling["T=2"]["composite_4to6"] < scaling["T=4"]["composite_4to6"] < scaling["T=8"]["composite_4to6"]
    mono_comb = scaling["T=2"]["combined_4to6"] < scaling["T=4"]["combined_4to6"] < scaling["T=8"]["combined_4to6"]
    gates = {
        "overall_ge_98pct": overall_acc >= 0.98,
        "worst_primitive_ge_95pct": worst_prim_acc >= 0.95,
        "cf_flip_ge_97pct": cf_cond >= 0.97,
        "disjoint_drift_lt_0_5pct": dis_flip < 0.005,
        "strict_monotonic_T2_T4_T8_composite": mono_comp,
        "strict_monotonic_T2_T4_T8_combined46": mono_comb,
        "frozen_sha_unchanged": sha0 == sha1,
    }
    return {
        "parameter_sha256": sha0, "optimizer_steps_eval": 0,
        "overall_accuracy": round(overall_acc, 6),
        "per_primitive": per_primitive,
        "worst_primitive": worst_prim, "worst_primitive_accuracy": round(worst_prim_acc, 6),
        "per_hop": per_hop, "test_time_scaling": scaling,
        "cf_flip_uncond": round(cf_uncond, 6), "cf_flip_cond": round(cf_cond, 6),
        "disjoint_flip_rate": round(dis_flip, 6), "disjoint_kl_mean": round(dis_kl, 8),
        "infer_latency_T8": latency_percentiles(times),
        "gates": gates, "all_gates_passed": all(gates.values()),
    }


def render_m3_markdown(payload):
    """Render standardized docs/dynareason/m3_synth_report.md report."""
    a = payload["audit"]
    sc = a["test_time_scaling"]
    hw = payload["hardware"]
    lines = [
        "# DynaReason M3 Synthetic Multi-Step Rule Reasoning Report (TODO #11)",
        "",
        "- **Source SHA256**: `%s`" % payload["source_tree_sha256"],
        "- **Frozen Core**: `%d` params (`%.3fM`, `2M-8M` band), `parameter_sha256=%s`, `optimizer_steps == 0`" % (
            payload["param_summary"]["total_params"], payload["param_summary"]["millions"], a["parameter_sha256"][:16],
        ),
        "- **Environment**: host=`%s`, device=`%s`, torch=`%s`, train_time=`%.1fs`" % (
            hw["hostname"], payload["device"], hw["torch"], payload["train_seconds"],
        ),
        "",
        "## 1. Unseen Rule-World Accuracy & Worst-Tail Gates (`T = 8`)",
        "",
        "| Metric | Measured | Redline Gate | Status |",
        "|---|---:|---|---|",
        "| Overall Unseen Accuracy | **%.4f** | `>= 0.9800` | %s |" % (a["overall_accuracy"], "PASS" if a["gates"]["overall_ge_98pct"] else "FAIL"),
        "| Worst Primitive (`%s`) | **%.4f** | `>= 0.9500` | %s |" % (a["worst_primitive"], a["worst_primitive_accuracy"], "PASS" if a["gates"]["worst_primitive_ge_95pct"] else "FAIL"),
        "| Counterfactual Flip (Cond) | **%.4f** | `>= 0.9700` | %s |" % (a["cf_flip_cond"], "PASS" if a["gates"]["cf_flip_ge_97pct"] else "FAIL"),
        "| Support-Disjoint Drift | **%.4f** (KL=`%.6f`) | `< 0.0050` | %s |" % (a["disjoint_flip_rate"], a["disjoint_kl_mean"], "PASS" if a["gates"]["disjoint_drift_lt_0_5pct"] else "FAIL"),
        "| Frozen SHA-256 Lock | unchanged | exact match | %s |" % ("PASS" if a["gates"]["frozen_sha_unchanged"] else "FAIL"),
        "",
        "### Per-Primitive Breakdown (`T = 8`)",
        "",
        "| Primitive | Unseen Accuracy |",
        "|---|---:|",
    ]
    for pname, acc in a["per_primitive"].items():
        lines.append("| `%s` | %.4f |" % (pname, acc))
    lines += [
        "",
        "## 2. Test-Time Compute Scaling (`T = 2 -> 4 -> 8`, Identical Frozen Weights)",
        "",
        "| Loop Steps | Overall Unseen | Multi-Hop (4..6 hops) | Composite (4..6 hops) | Combined (4..6 hops) |",
        "|---|---:|---:|---:|---:|",
    ]
    for tk in ("T=2", "T=4", "T=8"):
        row = sc[tk]
        lines.append("| **%s** | %.4f | %.4f | %.4f | %.4f |" % (
            tk, row["overall"], row["multihop_4to6"], row["composite_4to6"], row["combined_4to6"],
        ))
    lines += [
        "",
        "- **Strict Monotonicity (`T=2 < T=4 < T=8`)**: composite=`%s`, combined_4to6=`%s`." % (
            a["gates"]["strict_monotonic_T2_T4_T8_composite"],
            a["gates"]["strict_monotonic_T2_T4_T8_combined46"],
        ),
        "- **Per-Hop Accuracy (`T=8`)**: `%s`" % json.dumps(a["per_hop"], sort_keys=True),
        "- **Inference Latency (`T=8`, batch=1)**: p50=`%.3fms`, p99=`%.3fms`" % (
            a["infer_latency_T8"]["p50_ms"], a["infer_latency_T8"]["p99_ms"],
        ),
    ]
    return "\n".join(lines) + "\n"
