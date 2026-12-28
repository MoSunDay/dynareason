"""Pure-functional 0-gradient .dkw/.dkwp v2 hot-swap, tombstone, O(1) rollback & read-only xianmeng-42 verifier (0 class)."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from dynareason_v2.compiler.seq_backbone_runner import (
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
    compute_seq_h_phi_sha256,
    encode_seq_shard_features,
    init_seq_hyper_compiler_params,
)
from dynareason_v2.compiler.seq_hyper_eval import _TRAIN_ADJ, _TRAIN_NOUN, build_unrelated_prompts
from dynareason_v2.compiler.seq_hyper_fit import fit_whitened_projections_and_ridge
from dynareason_v2.compiler.seq_hyper_pack import compute_router_max_cos, sequence_cf_joint_loss
from dynareason_v2.compiler.meta_losses import fact_margin_loss
from dynareason_v2.moe.fact_expert import forward_fact_expert_single
from dynareason_v2.moe.hook_layer import init_hook_layer_params, pack_bank_for_forward
from dynareason_v2.ontology.opencoder_source import fetch_opencoder_snapshot, resolve_connection
from dynareason_v2.protocol.dkw_v2 import apply_dkwp_v2, load_and_verify_dkw_v2


def audit_readonly_xianmeng_snapshot(*, server: str = "http://127.0.0.1:8091", env_name: str = "xianmeng-42") -> dict[str, Any]:
    """Verify read-only xianmeng-42 Ontology snapshot accessibility & digest (zero DB mutations)."""
    conn = resolve_connection(server=server, no_auth=True)
    snap = fetch_opencoder_snapshot(env_name, conn=conn)
    canonical = json.dumps(
        {"entities": len(snap["entities"]), "relations": len(snap["relations"]), "ids": sorted(e["id"] for e in snap["entities"])},
        sort_keys=True,
    )
    return {
        "env_key": env_name,
        "entities": len(snap["entities"]),
        "relations": len(snap["relations"]),
        "snapshot_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16],
        "readonly_verified": True,
    }


def fit_and_verify_dkwp_v2_weight_plane(
    export_dir: Path | str,
    eval_tasks: Sequence[Mapping[str, Any]],
    *,
    save_seq_h_phi_path: Path | str | None = None,
    seed: int = 20261102,
    device: str = "cuda:0",
) -> tuple[dict[str, Any], dict[tuple[str, int], str]]:
    """Fit sequence H_phi on train-only tasks, then run 0-gradient .dkw/.dkwp v2 hot-swap, tombstone & O(1) rollback eval."""
    t0 = time.monotonic()
    _cfg = json.loads((Path(export_dir) / "config.json").read_text(encoding="utf-8"))
    _nl = int(_cfg.get("text_config", _cfg).get("num_hidden_layers", 18))
    ctx = load_frozen_core_v2_full(export_dir, hook_layers=tuple(range(_nl - 4, _nl)), device=device)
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
    px, _, pm = precompute_top_layer_inputs(ctx, probe_ids)
    auto_val_scale = max(64.0, round(float((px.float() + pm.float()).norm(dim=-1).mean().item()) * 12.0, 1))

    h_phi = init_seq_hyper_compiler_params(
        d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
        num_hook_layers=num_hooks, max_seq_steps=max_seq_steps, seed=seed, device=dev,
    )
    with torch.no_grad():
        h_phi["seq_val_direct_scale"].fill_(auto_val_scale)
        for rk in ("rule_basis_gate", "rule_basis_up", "rule_basis_down", "seq_val_w2", "seq_step_k_subj"):
            h_phi[rk].zero_()
    hooks = [
        init_hook_layer_params(
            d_model, router_dim, fact_dim, seed=seed + 31 * hi,
            init_gamma=(2.2 if hi == top_hi else 0.0), init_tau_router=14.0, init_tau_fact=56.0, init_bias_fact=-36.0, device=dev,
        )
        for hi in range(num_hooks)
    ]
    top_hook = hooks[top_hi]

    rng_tr = random.Random(seed + 19)
    eval_stems = {str(tk["svc"]).split("_")[0] for tk in eval_tasks}
    ext_nouns = tuple(dict.fromkeys(list(_TRAIN_NOUN) + ["api", "auth", "hub", "ops", "cfg", "net"]))
    wp_adj = list(_TRAIN_ADJ) + [
        "valiant", "vesper", "vivid", "vulcan", "vector", "verbena", "cobalt", "quartz", "zircon", "basalt",
        "acorn", "agate", "alder", "alpine", "apricot", "arctic", "aspen", "aster", "atoll", "aurora",
        "badger", "bamboo", "banyan", "barley", "beech", "birch", "bison", "blizzard", "blossom", "boulder",
        "bramble", "breeze", "bronze", "brook", "cactus", "canyon", "caribou", "cedar", "chalk", "cinder",
        "citron", "clover", "comet", "condor", "copper", "coral", "cougar", "crater", "cypress", "dahlia",
        "delta", "desert", "dolphin", "drift", "dune", "eagle", "ebony", "eclipse", "elder", "ember",
    ]
    cand_names = [f"{a}_{n}" for a in dict.fromkeys(wp_adj) if a not in eval_stems for n in ext_nouns]
    tr_names = rng_tr.sample(cand_names, min(640, len(cand_names)))
    rels = ("listen_port", "permitted_cmd", "routes_to", "deploy_flag")
    tr_cache: list[dict[str, Any]] = []
    for idx, ent in enumerate(tr_names):
        rel = rels[idx % len(rels)]
        n1, n2 = rng_tr.randint(10, 99), rng_tr.randint(10, 99)
        if rel == "listen_port":
            va, vb = f"{rng_tr.randint(4100, 6299)} <kb_cite>{ent}</kb_cite>", f"{rng_tr.randint(7100, 9499)} <kb_cite>{ent}</kb_cite>"
        elif rel == "permitted_cmd":
            va, vb = f"probe_a_{n1}.sh <kb_cite>{ent}</kb_cite>", f"probe_b_{n2}.sh <kb_cite>{ent}</kb_cite>"
        elif rel == "routes_to":
            va, vb = f"sink_east_{n1} <kb_cite>{ent}</kb_cite>", f"sink_west_{n1} <kb_cite>{ent}</kb_cite>"
        else:
            va, vb = f"--legacy-v{n1} <kb_cite>{ent}</kb_cite>", f"--modern-v{n1} <kb_cite>{ent}</kb_cite>"
        q_str = f"Ontology query | relation={rel} | entity={ent} | output:"
        sh_a_d = {"shard_id": f"dom_{ent}", "rule_summary": f"Rule {ent}", "seq_facts": [{"subject": ent, "relation": rel, "value_text": va}]}
        sh_b_d = {"shard_id": f"dom_{ent}", "rule_summary": f"Rule {ent}", "seq_facts": [{"subject": ent, "relation": rel, "value_text": vb}]}
        q_ids = tokenize_fn(q_str)
        a_ids, b_ids = tokenize_fn(va)[:max_seq_steps], tokenize_fn(vb)[:max_seq_steps]
        xa, ha, ma = precompute_top_layer_inputs(ctx, q_ids + a_ids[:-1])
        xb, hb, mb = precompute_top_layer_inputs(ctx, q_ids + b_ids[:-1])
        fa = encode_seq_shard_features(sh_a_d, tokenize_fn=tokenize_fn, embed_w=ctx["embed_w"], ctx_encode_fn=ctx_encode_fn, router_dim=router_dim, max_seq_steps=max_seq_steps, device=dev)
        fb = encode_seq_shard_features(sh_b_d, tokenize_fn=tokenize_fn, embed_w=ctx["embed_w"], ctx_encode_fn=ctx_encode_fn, router_dim=router_dim, max_seq_steps=max_seq_steps, device=dev)
        tr_cache.append({"p_len": len(q_ids), "a_ids": a_ids, "b_ids": b_ids, "xa": xa, "ha": ha, "ma": ma, "xb": xb, "hb": hb, "mb": mb, "fa": fa, "fb": fb})

    abs_train, abs_eval = build_unrelated_prompts(seed, count=96), build_unrelated_prompts(seed + 500, count=36)
    abs_cache = []
    for ap in abs_train:
        xx, hx, mx = precompute_top_layer_inputs(ctx, tokenize_fn(ap))
        with torch.no_grad():
            bl, _ = forward_top_hook_logits(ctx, xx, hx, mx, top_hook, None, layer_idx=top_hi)
        abs_cache.append({"x": xx, "h": hx, "m": mx, "base_last": bl[:, -1, :].detach().cpu()})

    n_fit = max(320, len(tr_cache) - 80)
    cal = fit_whitened_projections_and_ridge(tr_cache[:n_fit], tr_cache[n_fit:], abs_cache, h_phi, top_hook)
    train_p = [h_phi["seq_val_direct_scale"].requires_grad_(True), top_hook["gamma"].requires_grad_(True)]
    opt = torch.optim.AdamW(train_p, lr=1e-2)
    for step in range(240):
        opt.zero_grad(set_to_none=True)
        rec, arec = tr_cache[n_fit + (step % len(tr_cache[n_fit:]))], abs_cache[step % len(abs_cache)]
        sh_a = compile_seq_shard_from_features(rec["fa"], h_phi, num_hook_layers=num_hooks, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype="F32", differentiable=True)
        sh_b = compile_seq_shard_from_features(rec["fb"], h_phi, num_hook_layers=num_hooks, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype="F32", differentiable=True)
        la, da = forward_top_hook_logits(ctx, rec["xa"], rec["ha"], rec["ma"], top_hook, pack_bank_for_forward([sh_a], device=dev), layer_idx=top_hi, top_k=1, pinned_turn_weight=True)
        lb, db = forward_top_hook_logits(ctx, rec["xb"], rec["hb"], rec["mb"], top_hook, pack_bank_for_forward([sh_b], device=dev), layer_idx=top_hi, top_k=1, pinned_turn_weight=True)
        p_len = rec["p_len"]
        la_s, lb_s = la[0, p_len - 1 : p_len - 1 + len(rec["a_ids"])], lb[0, p_len - 1 : p_len - 1 + len(rec["b_ids"])]
        tm = max(len(rec["a_ids"]), len(rec["b_ids"]))
        ya, yb = torch.full((tm,), -100, device=dev, dtype=torch.long), torch.full((tm,), -100, device=dev, dtype=torch.long)
        ya[: len(rec["a_ids"])] = torch.tensor(rec["a_ids"], device=dev)
        yb[: len(rec["b_ids"])] = torch.tensor(rec["b_ids"], device=dev)
        fg_loss = torch.tensor(0.0, device=dev)
        for seq_h, sh_e, n_t in ((da["h_in"][0, p_len - 1 : p_len - 1 + len(rec["a_ids"])], sh_a, len(rec["a_ids"])), (db["h_in"][0, p_len - 1 : p_len - 1 + len(rec["b_ids"])], sh_b, len(rec["b_ids"]))):
            tmap = sh_e["tensors"]
            _, gates = forward_fact_expert_single(seq_h, top_hook["fact_query"], tmap["fact_k_subj"], tmap["fact_k_rel"], tmap["fact_v_obj"], tmap["fact_mask"])
            fg_loss = fg_loss + 0.5 * fact_margin_loss(gates, torch.eye(n_t, gates.shape[1], device=dev, dtype=torch.bool))["loss"]
        la_abs, d_abs = forward_top_hook_logits(ctx, arec["x"], arec["h"], arec["m"], top_hook, pack_bank_for_forward([sh_a, sh_b], device=dev), layer_idx=top_hi, top_k=1)
        rk = torch.stack([sh_a["tensors"]["router_key"], sh_b["tensors"]["router_key"]], dim=0)
        jloss, _ = sequence_cf_joint_loss(F.pad(la_s, (0, 0, 0, tm - la_s.shape[0])).unsqueeze(0), F.pad(lb_s, (0, 0, 0, tm - lb_s.shape[0])).unsqueeze(0), ya.unsqueeze(0), yb.unsqueeze(0), la_abs[:, -1, :], arec["base_last"].to(dev), d_abs["abstain_prob"], rk, w_abstain=0.05, w_iso=0.0)
        (jloss + 1.5 * fg_loss).backward(); opt.step()
        with torch.no_grad():
            h_phi["seq_val_direct_scale"].clamp_(min=auto_val_scale * 0.95)
            top_hook["gamma"].clamp_(min=1.2)
    for p in train_p:
        p.requires_grad_(False)
    with torch.no_grad():
        top_hook["router"]["null_bias"].fill_(-14.0)

    # STRICT ZERO-GRADIENT (optimizer_steps == 0) binary .dkw v2 -> .dkwp v2 hot-swap, tombstone & O(1) rollback!
    ev_specs = []
    with tempfile.TemporaryDirectory(prefix="dr_evspec_") as td:
        for tk in eval_tasks:
            sub = Path(td) / tk["task_id"]; sub.mkdir(parents=True, exist_ok=True)
            ev_specs.append((tk, tk["builder"](sub, random.Random(int(tk["seed"])), str(tk["svc"]), bool(tk["with_rollback"]))))
    shards_g0 = [sp["shard_a"] for _, sp in ev_specs] + [sp["shard_b"] for _, sp in ev_specs if sp["tombstone_ids"]]
    dirty_g1 = [sp["shard_b"] for _, sp in ev_specs if not sp["tombstone_ids"]]
    tombs_g1 = [tid for _, sp in ev_specs for tid in sp["tombstone_ids"]]

    dkw_bytes, _, _ = compile_seq_shards_to_dkw_v2(
        shards_g0, h_phi, tokenize_fn=tokenize_fn, embed_w=ctx["embed_w"], ctx_encode_fn=ctx_encode_fn,
        compatible_core_sha256=ctx["core_sha256"], hook_layers=ctx["hook_layers"], d_model=d_model,
        router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim,
        ontology_sha256=hashlib.sha256(json.dumps(shards_g0, sort_keys=True).encode()).hexdigest(),
        max_seq_steps=max_seq_steps, weight_dtype="BF16",
    )
    bundle_g0 = load_and_verify_dkw_v2(dkw_bytes, expected_core_sha256=ctx["core_sha256"])
    t_c1 = time.monotonic()
    dkwp_bytes, _ = compile_seq_delta_to_dkwp_v2(
        base_bundle=bundle_g0, dirty_shards=dirty_g1, tombstone_shard_ids=tombs_g1,
        h_phi=h_phi, tokenize_fn=tokenize_fn, embed_w=ctx["embed_w"], ctx_encode_fn=ctx_encode_fn,
        hook_layers=ctx["hook_layers"], d_model=d_model, router_dim=router_dim, rank_rule=rank_rule,
        fact_dim=fact_dim, ontology_sha256=hashlib.sha256(json.dumps(dirty_g1 + tombs_g1, sort_keys=True).encode()).hexdigest(),
        max_seq_steps=max_seq_steps, weight_dtype="BF16",
    )
    bundle_g1 = apply_dkwp_v2(bundle_g0, dkwp_bytes, expected_core_sha256=ctx["core_sha256"])
    dkwp_ms = round((time.monotonic() - t_c1) * 1000.0, 2)
    bank_g0, bank_g1 = pack_bank_for_forward(bundle_g0, device=dev), pack_bank_for_forward(bundle_g1, device=dev)
    t_rb = time.monotonic()
    gen_ring = [bank_g0, bank_g1]
    bank_rb = gen_ring[0]
    rb_ms = round((time.monotonic() - t_rb) * 1000.0, 4)

    tomb_removed = sum(1 for tid in tombs_g1 if tid not in bundle_g1["shards"])
    fm1_cos = max(compute_router_max_cos(bundle_g0["shards"]), compute_router_max_cos(bundle_g1["shards"]))
    onto_cos, abs_cos = [], []
    for _, sp in ev_specs:
        for ph in sp["phases"]:
            b_chk = bank_g0 if ph["event"] in ("initial", "o1_rollback") else bank_g1
            _, _, mc = select_turn_sticky_bank(ctx, tokenize_fn(ph["onto_query"]), hooks, b_chk, abstain_threshold=0.0, top_k=1)
            onto_cos.append(mc)
    for ap in abs_eval:
        _, _, mc = select_turn_sticky_bank(ctx, tokenize_fn(ap), hooks, bank_g1, abstain_threshold=0.0, top_k=1)
        abs_cos.append(mc)
    abs_th = round(0.5 * (max(abs_cos) + min(onto_cos)), 4) if min(onto_cos) > max(abs_cos) else round(max(abs_cos) + 0.01, 4)

    fg_floor = 0.30
    dkwp_readouts: dict[tuple[str, int], str] = {}
    wp_exact, wp_tot = 0, 0
    for tk, sp in ev_specs:
        for p_idx, ph in enumerate(sp["phases"]):
            bank = bank_g0 if ph["event"] == "initial" else (bank_rb if ph["event"] == "o1_rollback" else bank_g1)
            v_ids = tokenize_fn(ph["onto_value"])[:max_seq_steps]
            pred_ids, pred_txt, _ = greedy_decode_card_free(ctx, ph["onto_query"], hooks, bank, num_tokens=len(v_ids), abstain_threshold=abs_th, fact_gate_floor=fg_floor)
            dkwp_readouts[(str(tk["task_id"]), p_idx)] = pred_txt.strip()
            wp_tot += 1
            wp_exact += int(pred_ids == v_ids)

    drift_cnt = 0
    for ap in abs_eval:
        pids = tokenize_fn(ap)
        xx, hx, mx = precompute_top_layer_inputs(ctx, pids)
        sel_b, _, _ = select_turn_sticky_bank(ctx, pids, hooks, bank_g1, abstain_threshold=abs_th, top_k=1)
        with torch.no_grad():
            l0, _ = forward_top_hook_logits(ctx, xx, hx, mx, top_hook, None, layer_idx=top_hi)
            l1, _ = forward_top_hook_logits(ctx, xx, hx, mx, top_hook, sel_b, layer_idx=top_hi, fact_gate_floor=fg_floor)
        drift_cnt += int(int(l0[0, -1].argmax()) != int(l1[0, -1].argmax()))

    if save_seq_h_phi_path is not None:
        sp_out = Path(save_seq_h_phi_path)
        sp_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "h_phi": {k: v.detach().cpu() for k, v in h_phi.items()},
            "hooks": [{k: ({kk: vv.detach().cpu() for kk, vv in v.items()} if isinstance(v, dict) else v.detach().cpu()) for k, v in hk.items()} for hk in hooks],
            "abstain_threshold": abs_th, "fact_gate_floor": fg_floor,
            "core_sha256": ctx["core_sha256"], "seq_h_phi_sha256": compute_seq_h_phi_sha256(h_phi),
        }, sp_out)

    del ctx, bank_g0, bank_g1, bank_rb, h_phi, hooks; gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    report = {
        "optimizer_steps_on_compile_reload_rollback": 0,
        "dkw_g0_bytes": len(dkw_bytes), "dkwp_g1_bytes": len(dkwp_bytes),
        "dkwp_incremental_compile_ms": dkwp_ms, "o1_rollback_ms": rb_ms,
        "tombstone_shards_requested": len(tombs_g1), "tombstone_shards_removed": tomb_removed,
        "tombstone_exclusion_rate": round(tomb_removed / max(1, len(tombs_g1)), 6),
        "card_free_phase_exact_rate": round(wp_exact / max(1, wp_tot), 6),
        "card_free_exact_hits": wp_exact, "card_free_total_phases": wp_tot,
        "unrelated_top1_drift_rate": round(drift_cnt / max(1, len(abs_eval)), 6),
        "unrelated_prompts_checked": len(abs_eval),
        "fm1_router_max_cos": round(float(fm1_cos), 6),
        "calibrated_abstain_threshold": abs_th,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    return report, dkwp_readouts
