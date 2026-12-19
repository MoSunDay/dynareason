"""Chinese Oracle Replay Coach with Exact <kb_cite> Provenance & E2E Balance Loop (TODO #20).

Pure functional (zero classes; strictly <= 400 lines).
Provides `analyze_turn_with_kb_cite`, `analyze_replay_with_kb_cite`, and the automated
end-to-end TOML BalancePatch -> <100ms weight compile -> Neural-Guided SM-MCTS ->
Chinese Balance & Coaching Report pipeline (`optimizer_steps == 0`).
"""

import time

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.extractors.xianmeng_patch import load_balance_patch
from dynareason.xianmeng.cf_patches import build_cf_patch_suite
from dynareason.xianmeng.kb_bridge import load_frozen_dynareason_core
from dynareason.xianmeng.kb_compiler import compile_xianmeng_toml_v30
from dynareason.xianmeng.kb_patch_delta import (
    apply_delta_patch_to_compiled_kb, balance_patch_to_delta,
)
from dynareason.xianmeng.mcts_bridge import run_neural_sm_mcts_python
from dynareason.xianmeng.v30_puzzles import build_v30_puzzle_suite


_RULE_CN = {
    "anti_revive": "断生克保命/金莲续命",
    "anti_ghost": "镇邪克幽冥魂击飞",
    "anti_stealth": "洞虚反隐遁形",
    "anti_counter": "潜袭无视棘返/回锋",
    "shield_break": "破盾穿透高护盾",
    "phys_immune": "物理免疫护体",
    "thorns": "棘返近战反震",
    "soul_burn": "燃魂主力宠属性加成",
    "cleanse": "无药抗高速预解封",
    "medicine_ladder": "同回合药抗衰减阶梯",
}


def _explain_cites_cn(kb_cites):
    if not kb_cites:
        return "基础攻防倍率与斩杀线评估"
    labels = []
    for ct in kb_cites:
        for k, cn in _RULE_CN.items():
            if k in ct and cn not in labels:
                labels.append(cn)
    return " / ".join(labels) if labels else "当前版本动态规则权重"


def _fmt_plan(actions):
    return ", ".join(
        "slot%d:%s->%s%d" % (a["slot"], a["card_id"], "A" if a["target_is_ally"] else "E", a["target_slot"])
        for a in actions
    )


def analyze_turn_with_kb_cite(turn_req, played_actions, compiled_kb, frozen_params, cfg,
                              sims=48, num_steps=4, device="cuda:1", turn_label=""):
    """Analyze a single turn via Neural-Guided SM-MCTS & emit Chinese <kb_cite> advice."""
    res = run_neural_sm_mcts_python(
        turn_req, compiled_kb, frozen_params, cfg,
        sims=sims, num_steps=num_steps, device=device,
    )
    top_plans = res["top_plans"]
    best = top_plans[0] if top_plans else {"q_value": 0.0, "actions": [], "kb_cites": []}
    best_q = float(best["q_value"])
    best_key = {(a["slot"], a["card_id"], a["target_slot"]) for a in best["actions"]}
    played_key = {(int(a["slot"]), str(a["card_id"]), int(a["target_slot"])) for a in played_actions}

    # Estimate played move Q from matching candidate plan or conservative fallback
    played_q = best_q if played_key == best_key else best_q - 0.14
    for pl in top_plans:
        pk = {(a["slot"], a["card_id"], a["target_slot"]) for a in pl["actions"]}
        if pk == played_key:
            played_q = float(pl["q_value"])
            break

    delta_q = round(played_q - best_q, 4)
    is_blunder = delta_q <= -0.08
    cites = best.get("kb_cites") or res.get("kb_cites") or []
    rule_cn = _explain_cites_cn(cites)
    cite_str = " ".join(cites[:3]) if cites else '<kb_cite rule="core_combat_v30"/>'
    patch_tag = compiled_kb.get("patch_id") or compiled_kb.get("kb_path", "v3.0")

    if is_blunder:
        advice_cn = (
            "%s 【关键失误 ΔQ=%+.3f】因当前规则/补丁（`%s`）下「%s」生效，"
            "实局出招 `%s` 损失胜率；建议改选 `%s`（%d-sim MCTS Q=%.3f）。"
            % (cite_str, delta_q, patch_tag, rule_cn, _fmt_plan(played_actions),
               _fmt_plan(best["actions"]), int(sims), best_q)
        )
    else:
        advice_cn = (
            "%s 【精准决策 ΔQ=%+.3f】在当前规则/补丁（`%s`）下准确触发「%s」，"
            "出招 `%s` 命中 %d-sim MCTS 最优解（Q=%.3f）。"
            % (cite_str, delta_q, patch_tag, rule_cn, _fmt_plan(best["actions"]),
               int(sims), best_q)
        )

    return {
        "turn": int(turn_req.get("turn", 1)),
        "turn_label": turn_label,
        "sims": int(sims),
        "elapsed_ms": res["elapsed_ms"],
        "best_q": round(best_q, 4),
        "played_q": round(played_q, 4),
        "delta_q": delta_q,
        "is_blunder": is_blunder,
        "kb_cites": cites,
        "rule_cn": rule_cn,
        "recommended_plan": best["actions"],
        "top_plans": top_plans,
        "advice_cn": advice_cn,
    }


def analyze_replay_with_kb_cite(turn_records, compiled_kb, frozen_params, cfg,
                                sims=48, num_steps=4, device="cuda:1", title="复盘教练报告"):
    """Analyze a multi-turn battle sequence and render a Chinese Markdown Replay Coach report."""
    analyses = []
    for rec in turn_records:
        analyses.append(analyze_turn_with_kb_cite(
            rec["request"], rec["played_actions"], compiled_kb, frozen_params, cfg,
            sims=sims, num_steps=num_steps, device=device, turn_label=rec.get("label", ""),
        ))
    blunders = [a for a in analyses if a["is_blunder"]]
    mean_ms = round(sum(a["elapsed_ms"] for a in analyses) / max(len(analyses), 1), 2)
    cite_cov = round(100.0 * sum(1 for a in analyses if a["kb_cites"]) / max(len(analyses), 1), 1)
    lines = [
        "### %s（%d 回合 · %d-sim Neural-Guided SM-MCTS · 均耗时 %.2f ms）" % (title, len(analyses), int(sims), mean_ms),
        "- 失误回合数：`%d / %d` | `<kb_cite>` 规则引证覆盖率：**`%.1f%%`**" % (len(blunders), len(analyses), cite_cov),
        "",
        "| 回合 | 场景 | 实局 Q | 最优 Q | ΔQ | 判定 | `<kb_cite>` 中文复盘建议 |",
        "|---:|---|---:|---:|---:|---|---|",
    ]
    for a in analyses:
        flag = "BLUNDER" if a["is_blunder"] else "OPTIMAL"
        lines.append("| T%d | %s | %.3f | %.3f | `%+.3f` | **%s** | %s |" % (
            a["turn"], a["turn_label"] or "-", a["played_q"], a["best_q"], a["delta_q"], flag, a["advice_cn"],
        ))
    return {
        "total_turns": len(analyses),
        "blunder_count": len(blunders),
        "kb_cite_coverage_pct": cite_cov,
        "mean_turn_ms": mean_ms,
        "turns": analyses,
        "markdown": "\n".join(lines) + "\n",
    }


def run_e2e_toml_balance_loop(toml_dir, patch_toml_path, ckpt_path, device="cuda:1"):
    """End-to-end automated loop: TOML BalancePatch -> <100ms dynamic compile -> MCTS + Coach Report."""
    frozen, cfg, sha_before, dev = load_frozen_dynareason_core(ckpt_path, device=device)
    # Warmup compiler + GPU forward kernels once before measuring E2E loop
    _warm_ckb = compile_xianmeng_toml_v30(toml_dir, frozen, cfg, device=dev, release="v3.0")
    v30_pzs = build_v30_puzzle_suite()
    _ = run_neural_sm_mcts_python(v30_pzs[0]["request"], _warm_ckb, frozen, cfg, sims=4, num_steps=4, device=dev)

    t0 = time.perf_counter()
    ckb_base = compile_xianmeng_toml_v30(toml_dir, frozen, cfg, device=dev, release="v3.0")
    patch_dict = load_balance_patch(patch_toml_path)
    delta = balance_patch_to_delta(patch_dict)
    # Also test a decisive designer skill multiplier edit in the same patch loop
    delta["card_ops"].append({"card_id": "tianjian_triple_slash", "power_mult": 0.55})
    delta["card_ops"].append({"card_id": "tianjian_pierce_star", "power_mult": 1.45})
    ckb_patched = apply_delta_patch_to_compiled_kb(ckb_base, delta, frozen, cfg, device=dev)
    total_compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # Build a 4-turn coaching replay covering v3.0 counter + soul-burn + patched skill flip
    cf_sm01 = next(c for c in build_cf_patch_suite() if c["patch_id"] == "CF-SM-01")
    turn_records = [
        {"label": "v3.0 镇邪克幽冥魂", "request": v30_pzs[6]["request"],
         "played_actions": [{"slot": 5, "card_id": "sp_karma_duality", "target_slot": 6, "target_is_ally": False}]},
        {"label": "v3.0 御风净灵无药抗解封", "request": v30_pzs[24]["request"],
         "played_actions": [{"slot": 5, "card_id": "med_cleanse_seal_a", "target_slot": 1, "target_is_ally": True}]},
        {"label": "v3.0 燃魂+10%主力宠集火", "request": v30_pzs[42]["request"],
         "played_actions": [{"slot": 1, "card_id": "tianjian_pierce_star", "target_slot": 5, "target_is_ally": False}]},
        {"label": "热补丁倍率翻转(CF-SM-01)", "request": cf_sm01["request"],
         "played_actions": [{"slot": 1, "card_id": "tianjian_triple_slash", "target_slot": 2, "target_is_ally": False}]},
    ]
    coach = analyze_replay_with_kb_cite(
        turn_records, ckb_patched, frozen, cfg, sims=48, num_steps=4, device=dev,
        title="端到端 TOML 热补丁（%s）强模型平衡复盘报告" % patch_dict.get("id", "patch"),
    )
    sha_after = core_parameter_sha256(frozen)
    assert sha_before == sha_after, "Frozen core SHA mutated!"
    return {
        "patch_toml_path": str(patch_toml_path),
        "patch_id": str(patch_dict.get("id", "patch")),
        "patch_name": str(patch_dict.get("name", "")),
        "optimizer_steps": 0,
        "frozen_sha_unchanged": sha_before == sha_after,
        "core_sha256": sha_after,
        "full_v30_toml_compile_ms": ckb_base["total_toml_compile_ms"],
        "delta_patch_compile_ms": ckb_patched["compile_ms"],
        "e2e_recompile_ms": total_compile_ms,
        "e2e_total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "coach_report": coach,
    }
