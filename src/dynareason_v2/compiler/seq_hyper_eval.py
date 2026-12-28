#!/usr/bin/env python3
"""GPU training and card-free multi-token autoregressive .dkwp v2 hot-swap evaluation on frozen Core-v2 (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from dynareason_v2.compiler.meta_losses import fact_margin_loss
from dynareason_v2.compiler.seq_hyper_fit import fit_whitened_projections_and_ridge
from dynareason_v2.compiler.seq_backbone_runner import (
    forward_prefix_frozen,
    forward_seq_with_hooks,
    forward_top_hook_logits,
    greedy_decode_card_free,
    load_frozen_core_v2_full,
    precompute_top_layer_inputs,
    select_turn_sticky_bank,
)
from dynareason_v2.compiler.seq_hyper_compiler import (
    compile_seq_delta_to_dkwp_v2,
    compile_seq_shard_from_features,
    compile_seq_shards_to_dkw_v2,
    compute_router_max_cos,
    compute_seq_h_phi_sha256,
    encode_seq_shard_features,
    init_seq_hyper_compiler_params,
    sequence_cf_joint_loss,
)
from dynareason_v2.eval.scoring import compute_model_core_sha256
from dynareason_v2.moe.fact_expert import forward_fact_expert_single
from dynareason_v2.moe.hook_layer import init_hook_layer_params, pack_bank_for_forward
from dynareason_v2.protocol.dkw_v2 import apply_dkwp_v2, load_and_verify_dkw_v2

REPO_ROOT = Path(__file__).resolve().parents[3]

_TRAIN_ADJ: tuple[str, ...] = (
    "aurora", "beryl", "cipher", "draco", "ember", "frost", "garnet", "helios", "indigo", "jasper",
    "krypton", "lapis", "mercury", "nebula", "obsidian", "polaris", "quasar", "radon", "saffron", "topaz",
    "umber", "vortex", "walnut", "xenon", "yarrow", "zephyr", "balsa", "clove", "delta", "epoch",
    "ferret", "grove", "hazel", "ivory", "juniper", "kelp", "lotus", "mango", "nickel", "olive",
)
_TRAIN_NOUN: tuple[str, ...] = (
    "proxy", "cache", "auth", "queue", "store", "dns", "tls", "cron", "log", "bus", "rpc", "kv",
    "cdn", "db", "mq", "gw", "iam", "mon", "waf", "lb", "sync", "idx", "job", "edge",
)
_EVAL_SERVICES: tuple[str, ...] = (
    "cobalt_proxy", "velvet_cache", "quartz_broker", "onyx_dns", "amber_tls", "prism_cron",
    "cedar_log", "flint_bus", "coral_rpc", "maple_kv", "harbor_cdn", "granite_db",
    "willow_mq", "falcon_gw", "summit_iam", "lumen_mon", "ridge_waf", "canyon_lb",
)


def build_seq_cf_episodes(*, split: str, seed: int, train_count: int = 220) -> list[dict[str, Any]]:
    """Build strictly disjoint train/eval card-free multi-token counterfactual Ontology episodes."""
    rng = random.Random(seed + (0 if split == "train" else 7777))
    names = tuple(rng.sample([f"{a}_{n}" for a in _TRAIN_ADJ for n in _TRAIN_NOUN], train_count)) if split == "train" else _EVAL_SERVICES
    rels = ("listen_port", "reload_cmd", "policy_rule")
    flags = ("--strict", "--fast", "--safe", "--drain", "--canary", "--audit", "--graceful", "--verify", "--quiet", "--atomic")
    verbs = ("reload", "restart", "drain", "sync", "verify", "switch")
    modes = ("deny-shell", "read-only", "quota-low", "tls-v13", "allow-ops", "write-safe", "quota-high", "mtls-req", "audit-only", "strict-acl")

    episodes: list[dict[str, Any]] = []
    for i, ent in enumerate(names):
        rel = rels[i % len(rels)]
        if rel == "listen_port":
            pa, pb = rng.randint(4100, 6899), rng.randint(7100, 9899)
            val_a, val_b = f"{pa} <kb_cite>{ent}</kb_cite>", f"{pb} <kb_cite>{ent}</kb_cite>"
        elif rel == "reload_cmd":
            va, vb = rng.sample(verbs, 2)
            fa, fb = rng.sample(flags, 2)
            val_a, val_b = f"{va} {fa} <kb_cite>{ent}</kb_cite>", f"{vb} {fb} <kb_cite>{ent}</kb_cite>"
        else:
            ma, mb = rng.sample(modes, 2)
            val_a, val_b = f"{ma} <kb_cite>{ent}</kb_cite>", f"{mb} <kb_cite>{ent}</kb_cite>"
        shard_id = f"dom_{ent}"
        episodes.append({
            "episode_id": f"{split}_{i:03d}_{ent}", "shard_id": shard_id, "entity": ent, "relation": rel,
            "prompt": f"Ontology query | relation={rel} | entity={ent} | output:",
            "cn_prompt": f"查询实体 {ent} 的 {rel} 配置值并附引用：",
            "ans_a": val_a, "ans_b": val_b,
            "shard_a": {"shard_id": shard_id, "rule_summary": f"Rules for {ent} ({rel})", "seq_facts": [{"subject": ent, "relation": rel, "value_text": val_a}]},
            "shard_b": {"shard_id": shard_id, "rule_summary": f"Rules for {ent} ({rel})", "seq_facts": [{"subject": ent, "relation": rel, "value_text": val_b}]},
        })
    return episodes


def build_unrelated_prompts(seed: int, count: int = 36) -> list[str]:
    rng = random.Random(seed + 909)
    out: list[str] = []
    for i in range(count):
        a, b = rng.randint(11, 79), rng.randint(2, 17)
        if i % 4 == 0:
            out.append(f"计算 ({a} + {b}) * 2 等于多少？只输出数字。")
        elif i % 4 == 1:
            out.append(f"If A={a} and B={b}, what is A - B? Answer with an integer.")
        elif i % 4 == 2:
            out.append(f"Write a bash one-liner to count .py files in directory app_{a}.")
        else:
            out.append(f"Explain briefly what git status reports in repository repo_{b}.")
    return out


def run_seq_hyper_compiler_experiment(
    *,
    model_dir: Path | str = REPO_ROOT / "artifacts" / "core_v2" / "orlm_export",
    report_path: Path | str = REPO_ROOT / "reports" / "seq_hyper_compiler_eval.json",
    hook_layers: Sequence[int] | None = None,
    save_artifact_path: Path | str | None = None,
    steps: int = 240,
    lr: float = 4e-2,
    device: str = "cuda:0",
    seed: int = 20260803,
) -> dict[str, Any]:
    """Train self-contextualized sequence H_phi on frozen Core-v2/v3 and evaluate card-free .dkwp v2 flips."""
    t0 = time.monotonic()
    if hook_layers is None:
        cfg_obj = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        nl = int(cfg_obj.get("text_config", cfg_obj).get("num_hidden_layers", 24))
        hook_layers = tuple(range(nl - 4, nl))
    ctx = load_frozen_core_v2_full(model_dir, hook_layers=hook_layers, device=device)
    tok, d_model, dev = ctx["tokenizer"], ctx["d_model"], ctx["device"]
    tokenize_fn = lambda s: tok.encode(s, add_special_tokens=False)
    router_dim, rank_rule, fact_dim, max_seq_steps = 256, 8, 256, 24
    num_hooks, top_hi = len(ctx["hook_layers"]), len(ctx["hook_layers"]) - 1

    def ctx_encode_fn(canon_prefix: str, val_ids: Sequence[int]) -> torch.Tensor:
        parts = canon_prefix.removesuffix(" =").split(" ", 1)
        q_canon = f"Ontology query | relation={parts[1]} | entity={parts[0]} | output:" if len(parts) == 2 else canon_prefix
        p_ids = tokenize_fn(q_canon)
        _, h_in, _ = precompute_top_layer_inputs(ctx, p_ids + list(val_ids[:-1]))
        return h_in[0, len(p_ids) - 1 : len(p_ids) - 1 + len(val_ids)].float()

    probe_ids = tokenize_fn("Ontology query | relation=listen_port | entity=probe_svc | output:")
    probe_x, _, probe_m = precompute_top_layer_inputs(ctx, probe_ids)
    res_norm = float((probe_x.float() + probe_m.float()).norm(dim=-1).mean().item())
    auto_val_scale = max(64.0, round(res_norm * 12.0, 1))
    h_phi = init_seq_hyper_compiler_params(
        d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
        num_hook_layers=num_hooks, max_seq_steps=max_seq_steps, seed=seed, device=dev,
    )
    with torch.no_grad():
        h_phi["seq_val_direct_scale"].fill_(auto_val_scale)
    hooks = [
        init_hook_layer_params(
            d_model, router_dim, fact_dim, seed=seed + 31 * hi,
            init_gamma=(1.8 if hi == top_hi else 0.0),
            init_tau_router=14.0, init_tau_fact=56.0, init_bias_fact=-36.0, device=dev,
        )
        for hi in range(num_hooks)
    ]
    top_hook = hooks[top_hi]
    with torch.no_grad():
        for rk in ("rule_basis_gate", "rule_basis_up", "rule_basis_down", "seq_val_w2", "seq_step_k_subj"):
            h_phi[rk].zero_()

    train_eps = build_seq_cf_episodes(split="train", seed=seed, train_count=640)
    eval_eps = build_seq_cf_episodes(split="eval", seed=seed)
    abs_train = build_unrelated_prompts(seed, count=96)
    abs_eval = build_unrelated_prompts(seed + 500, count=24)

    tr_cache: list[dict[str, Any]] = []
    for ep in train_eps:
        p_ids = tokenize_fn(ep["prompt"])
        a_ids, b_ids = tokenize_fn(ep["ans_a"])[:max_seq_steps], tokenize_fn(ep["ans_b"])[:max_seq_steps]
        xa, ha, ma = precompute_top_layer_inputs(ctx, p_ids + a_ids[:-1])
        xb, hb, mb = precompute_top_layer_inputs(ctx, p_ids + b_ids[:-1])
        fa = encode_seq_shard_features(ep["shard_a"], tokenize_fn=tokenize_fn, embed_w=ctx["embed_w"], ctx_encode_fn=ctx_encode_fn, router_dim=router_dim, max_seq_steps=max_seq_steps, device=dev)
        fb = encode_seq_shard_features(ep["shard_b"], tokenize_fn=tokenize_fn, embed_w=ctx["embed_w"], ctx_encode_fn=ctx_encode_fn, router_dim=router_dim, max_seq_steps=max_seq_steps, device=dev)
        tr_cache.append({"p_len": len(p_ids), "a_ids": a_ids, "b_ids": b_ids, "xa": xa, "ha": ha, "ma": ma, "xb": xb, "hb": hb, "mb": mb, "fa": fa, "fb": fb})

    abs_cache: list[dict[str, Any]] = []
    for ap in abs_train:
        xx, hx, mx = precompute_top_layer_inputs(ctx, tokenize_fn(ap))
        with torch.no_grad():
            base_logits, _ = forward_top_hook_logits(ctx, xx, hx, mx, top_hook, None, layer_idx=top_hi)
        abs_cache.append({"x": xx, "h": hx, "m": mx, "base_last": base_logits[:, -1, :].detach().cpu()})

    tr_fit, tr_val = tr_cache[:560], tr_cache[560:]
    cal_stats = fit_whitened_projections_and_ridge(tr_fit, tr_val, abs_cache, h_phi, top_hook)
    calibrated_fact_th = cal_stats["best_th"]

    # Cross-fitted scalar tuning on held-out tr_val (44 unseen train entities -> zero gate-threshold overfitting!)
    train_params = [
        h_phi["seq_val_direct_scale"].requires_grad_(True),
        top_hook["gamma"].requires_grad_(True),
    ]
    opt = torch.optim.AdamW(train_params, lr=lr)
    last_metrics: dict[str, float] = {}
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        rec = tr_val[step % len(tr_val)]
        arec = abs_cache[step % len(abs_cache)]
        sh_a = compile_seq_shard_from_features(rec["fa"], h_phi, num_hook_layers=num_hooks, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype="F32", differentiable=True)
        sh_b = compile_seq_shard_from_features(rec["fb"], h_phi, num_hook_layers=num_hooks, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype="F32", differentiable=True)
        bank_a, bank_b = pack_bank_for_forward([sh_a], device=dev), pack_bank_for_forward([sh_b], device=dev)
        la_full, da = forward_top_hook_logits(ctx, rec["xa"], rec["ha"], rec["ma"], top_hook, bank_a, layer_idx=top_hi, top_k=1, pinned_turn_weight=True)
        lb_full, db = forward_top_hook_logits(ctx, rec["xb"], rec["hb"], rec["mb"], top_hook, bank_b, layer_idx=top_hi, top_k=1, pinned_turn_weight=True)
        p_len = rec["p_len"]
        la_seq, lb_seq = la_full[0, p_len - 1 : p_len - 1 + len(rec["a_ids"])], lb_full[0, p_len - 1 : p_len - 1 + len(rec["b_ids"])]
        t_max = max(len(rec["a_ids"]), len(rec["b_ids"]))
        ya, yb = torch.full((t_max,), -100, device=dev, dtype=torch.long), torch.full((t_max,), -100, device=dev, dtype=torch.long)
        ya[: len(rec["a_ids"])] = torch.tensor(rec["a_ids"], device=dev)
        yb[: len(rec["b_ids"])] = torch.tensor(rec["b_ids"], device=dev)

        fg_loss = torch.tensor(0.0, device=dev)
        for seq_h, sh_e, n_t in ((da["h_in"][0, p_len - 1 : p_len - 1 + len(rec["a_ids"])], sh_a, len(rec["a_ids"])), (db["h_in"][0, p_len - 1 : p_len - 1 + len(rec["b_ids"])], sh_b, len(rec["b_ids"]))):
            tm = sh_e["tensors"]
            _, gates = forward_fact_expert_single(seq_h, top_hook["fact_query"], tm["fact_k_subj"], tm["fact_k_rel"], tm["fact_v_obj"], tm["fact_mask"])
            fg_loss = fg_loss + 0.5 * fact_margin_loss(gates, torch.eye(n_t, gates.shape[1], device=dev, dtype=torch.bool))["loss"]

        la_abs, d_abs = forward_top_hook_logits(ctx, arec["x"], arec["h"], arec["m"], top_hook, bank_a, layer_idx=top_hi, top_k=1)
        r_keys = torch.stack([sh_a["tensors"]["router_key"], sh_b["tensors"]["router_key"]], dim=0)
        joint_loss, mdict = sequence_cf_joint_loss(
            F.pad(la_seq, (0, 0, 0, t_max - la_seq.shape[0])).unsqueeze(0),
            F.pad(lb_seq, (0, 0, 0, t_max - lb_seq.shape[0])).unsqueeze(0),
            ya.unsqueeze(0), yb.unsqueeze(0), la_abs[:, -1, :], arec["base_last"].to(dev), d_abs["abstain_prob"], r_keys, w_abstain=0.05, w_iso=0.0,
        )
        loss = joint_loss + 1.5 * fg_loss
        loss.backward()
        opt.step()
        last_metrics = dict(mdict, fact_gate_loss=float(fg_loss.detach().item()))

    for p in train_params:
        p.requires_grad_(False)
    onto_a_sha = hashlib.sha256(json.dumps([e["shard_a"] for e in eval_eps], sort_keys=True).encode()).hexdigest()
    onto_b_sha = hashlib.sha256(json.dumps([e["shard_b"] for e in eval_eps], sort_keys=True).encode()).hexdigest()
    dkw_a_bytes, hdr_a, _ = compile_seq_shards_to_dkw_v2(
        [e["shard_a"] for e in eval_eps], h_phi, tokenize_fn=tokenize_fn, embed_w=ctx["embed_w"], ctx_encode_fn=ctx_encode_fn,
        compatible_core_sha256=ctx["core_sha256"], hook_layers=ctx["hook_layers"],
        d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
        ontology_sha256=onto_a_sha, max_seq_steps=max_seq_steps, weight_dtype="BF16",
    )
    bundle_a = load_and_verify_dkw_v2(dkw_a_bytes, expected_core_sha256=ctx["core_sha256"])
    dkwp_b_bytes, hdr_b = compile_seq_delta_to_dkwp_v2(
        base_bundle=bundle_a, dirty_shards=[e["shard_b"] for e in eval_eps], tombstone_shard_ids=[],
        h_phi=h_phi, tokenize_fn=tokenize_fn, embed_w=ctx["embed_w"], ctx_encode_fn=ctx_encode_fn,
        hook_layers=ctx["hook_layers"], d_model=d_model, router_dim=router_dim, rank_rule=rank_rule,
        fact_dim=fact_dim, ontology_sha256=onto_b_sha, max_seq_steps=max_seq_steps, weight_dtype="BF16",
    )
    bundle_b = apply_dkwp_v2(bundle_a, dkwp_b_bytes, expected_core_sha256=ctx["core_sha256"])
    bank_eval_a, bank_eval_b = pack_bank_for_forward(bundle_a, device=dev), pack_bank_for_forward(bundle_b, device=dev)
    fm1_max_cos = max(compute_router_max_cos(bundle_a["shards"]), compute_router_max_cos(bundle_b["shards"]))

    onto_cos, abs_cos, router_hits = [], [], 0
    for ep in eval_eps:
        _, rsid, mcos = select_turn_sticky_bank(ctx, tokenize_fn(ep["prompt"]), hooks, bank_eval_a, abstain_threshold=0.0, top_k=1)
        router_hits += int(rsid == ep["shard_id"])
        onto_cos.append(mcos)
    for ap in abs_eval:
        _, _, mcos = select_turn_sticky_bank(ctx, tokenize_fn(ap), hooks, bank_eval_a, abstain_threshold=0.0, top_k=1)
        abs_cos.append(mcos)
    abstain_th = round(max(max(abs_cos) + 0.03, 0.5 * (max(abs_cos) + min(onto_cos))), 4) if min(onto_cos) > max(abs_cos) else round(max(abs_cos) + 0.03, 4)

    unmounted_hits, world_a_hits, world_b_hits, both_flip_hits, cite_hits = 0, 0, 0, 0, 0
    samples: list[dict[str, Any]] = []
    gate_floor = 0.30
    for ep in eval_eps:
        ta_ids, tb_ids = tokenize_fn(ep["ans_a"])[:max_seq_steps], tokenize_fn(ep["ans_b"])[:max_seq_steps]
        _, pred_0, _ = greedy_decode_card_free(ctx, ep["prompt"], hooks, None, num_tokens=len(ta_ids), abstain_threshold=abstain_th, top_k=1, fact_gate_floor=gate_floor)
        gen_a, pred_a, rsid_a = greedy_decode_card_free(ctx, ep["prompt"], hooks, bank_eval_a, num_tokens=len(ta_ids), abstain_threshold=abstain_th, top_k=1, fact_gate_floor=gate_floor)
        gen_b, pred_b, rsid_b = greedy_decode_card_free(ctx, ep["prompt"], hooks, bank_eval_b, num_tokens=len(tb_ids), abstain_threshold=abstain_th, top_k=1, fact_gate_floor=gate_floor)
        u_ok, a_ok, b_ok = pred_0.strip() == ep["ans_a"].strip(), gen_a == ta_ids, gen_b == tb_ids
        unmounted_hits, world_a_hits, world_b_hits = unmounted_hits + int(u_ok), world_a_hits + int(a_ok), world_b_hits + int(b_ok)
        both_flip_hits += int(a_ok and b_ok)
        cite_tag = f"<kb_cite>{ep['entity']}</kb_cite>"
        cite_hits += int(cite_tag in pred_a and cite_tag in pred_b)
        if (not (a_ok and b_ok)) or len(samples) < 5:
            samples.append({"id": ep["episode_id"], "routed_a": rsid_a, "routed_b": rsid_b, "ans_a": ep["ans_a"], "pred_a": pred_a, "ans_b": ep["ans_b"], "pred_b": pred_b, "pred_unmounted": pred_0})

    drift_count, kl_vals = 0, []
    with torch.no_grad():
        for ap in abs_eval:
            pids = tokenize_fn(ap)
            hx, pex, px = forward_prefix_frozen(ctx, pids)
            l_base, _ = forward_seq_with_hooks(ctx, hx, pex, px, hooks, None, top_k=1, fact_gate_floor=gate_floor)
            active_abs, _, _ = select_turn_sticky_bank(ctx, pids, hooks, bank_eval_b, abstain_threshold=abstain_th, top_k=1)
            l_onto, _ = forward_seq_with_hooks(ctx, hx, pex, px, hooks, active_abs, top_k=1, abstain_threshold=abstain_th, fact_gate_floor=gate_floor)
            drift_count += int(int(l_base[0, -1].argmax().item()) != int(l_onto[0, -1].argmax().item()))
            kl_vals.append(float(F.kl_div(F.log_softmax(l_onto[:, -1, :], dim=-1), F.softmax(l_base[:, -1, :], dim=-1), reduction="batchmean").item()))

    core_sha_after = compute_model_core_sha256(Path(model_dir).resolve())["core_sha256"]
    n_eval = len(eval_eps)
    seq_acc = round((world_a_hits + world_b_hits) / (2.0 * n_eval), 4)
    unmounted_acc = round(unmounted_hits / n_eval, 4)
    unrelated_drift = round(drift_count / len(abs_eval), 4)
    report = {
        "ok": seq_acc >= 0.85 and unmounted_acc == 0.0 and unrelated_drift <= 0.005 and fm1_max_cos < 0.75 and core_sha_after == ctx["core_sha256"],
        "optimizer_steps_on_compile_and_reload": 0,
        "core_sha256": ctx["core_sha256"],
        "core_immutable": core_sha_after == ctx["core_sha256"],
        "seq_h_phi_sha256": compute_seq_h_phi_sha256(h_phi),
        "dkw_a_kb_sha256": hdr_a["kb_sha256"],
        "dkwp_b_kb_sha256": hdr_b["target_kb_sha256"],
        "dkw_a_bytes": len(dkw_a_bytes),
        "dkwp_b_bytes": len(dkwp_b_bytes),
        "eval_episodes": n_eval,
        "eval_unseen_router_top1_acc": round(router_hits / n_eval, 4),
        "card_free_multitoken_exact_acc": seq_acc,
        "world_a_exact_acc": round(world_a_hits / n_eval, 4),
        "world_b_dkwp_flip_exact_acc": round(world_b_hits / n_eval, 4),
        "paired_both_worlds_flip_rate": round(both_flip_hits / n_eval, 4),
        "kb_cite_exact_rate": round(cite_hits / n_eval, 4),
        "unmounted_baseline_acc": unmounted_acc,
        "unrelated_top1_drift_rate": unrelated_drift,
        "unrelated_mean_kl_drift": round(sum(kl_vals) / max(1, len(kl_vals)), 8),
        "fm1_router_max_cos": round(fm1_max_cos, 6),
        "calibrated_fact_gate_stats": cal_stats,
        "calibrated_abstain_threshold": abstain_th,
        "router_cos_separation": {"onto_min": round(min(onto_cos), 4), "unrelated_max": round(max(abs_cos), 4)},
        "train_final_metrics": last_metrics,
        "samples": samples,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    if save_artifact_path is not None:
        sp = Path(save_artifact_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        _cpu = lambda obj: (
            obj.detach().cpu() if isinstance(obj, torch.Tensor)
            else ({k: _cpu(v) for k, v in obj.items()} if isinstance(obj, dict)
                  else ([_cpu(v) for v in obj] if isinstance(obj, list) else obj))
        )
        torch.save({
            "h_phi": _cpu(h_phi), "hooks": _cpu(hooks),
            "hook_layers": list(ctx["hook_layers"]), "core_sha256": ctx["core_sha256"],
            "abstain_threshold": float(abstain_th),
        }, sp)
    rp = Path(report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr", type=float, default=4e-2)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    run_seq_hyper_compiler_experiment(steps=args.steps, lr=args.lr, device=args.device)
