#!/usr/bin/env python3
"""Pure-functional Stage-3 pre-freeze Core-v3 vocab isotropy + 3-shard DiLoCo Ontology alignment (0 class)."""

from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from dynareason_v2.backbone.blocks import (
    forward_full_attn_token_mixer,
    forward_gdn_token_mixer,
    rmsnorm_qwen35,
    swiglu_mlp,
)
from dynareason_v2.backbone.chunk_gdn import forward_gdn_token_mixer_chunked
from dynareason_v2.backbone.core_v3_loop import (
    _forward_core_v3_layer,
    build_core_v3_mrope_positions,
    forward_core_v3,
    init_core_v3_params,
    make_core_v3_config,
)
from dynareason_v2.backbone.diloco_sync import (
    apply_flat_state_to_core_v3,
    diloco_outer_merge,
    flatten_core_v3_state,
    state_sha256_fast,
)
from dynareason_v2.compiler.cf_world_gen import generate_cf_episodes, verify_zero_vocab_overlap
from dynareason_v2.compiler.qwen35_frozen_tail import format_qwen35_direct_prompt
from dynareason_v2.compiler.seq_hyper_eval import build_seq_cf_episodes, build_unrelated_prompts
from dynareason_v2.eval.datasets import FORBIDDEN_LEAK_TERMS, load_eval_suite

REPO_ROOT = Path(__file__).resolve().parents[3]


def _check_vocab_self_decode(embed_w: torch.Tensor, norm_w: torch.Tensor) -> torch.Tensor:
    ew, nw = embed_w.float(), norm_w.float()
    v_u = F.normalize(ew, dim=-1, eps=1e-8)
    hn = (v_u / v_u.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()) * (1.0 + nw.unsqueeze(0))
    ok = torch.zeros(ew.shape[0], dtype=torch.bool, device=ew.device)
    for s in range(0, ew.shape[0], 4096):
        e = min(ew.shape[0], s + 4096)
        ok[s:e] = (hn[s:e] @ ew.T).argmax(dim=-1) == torch.arange(s, e, device=ew.device)
    return ok


def repair_core_v3_vocab_isotropy(
    params: dict[str, Any],
    cfg: Mapping[str, Any],
    tokenizer: Any,
    val_texts: Sequence[str],
    *,
    seed: int = 20261003,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Repair collapsed rare-token embeddings strictly in orthogonal complement of active Stage-2 subspace."""
    dev = torch.device(device)
    val_ids = [
        torch.tensor([tokenizer.encode(t, add_special_tokens=False)[:192]], device=dev, dtype=torch.long)
        for t in val_texts[:24] if t.strip()
    ]
    base_logits, active_h = [], []
    nw = params["norm.weight"].float()
    with torch.no_grad():
        for ids in val_ids:
            out = forward_core_v3(ids, params, cfg, return_layer_hiddens=True)
            base_logits.append(out["logits"][0].float().cpu())
            hl = out["layer_hiddens"][int(cfg["num_hidden_layers"])][0].float()
            rms = hl.pow(2).mean(dim=-1, keepdim=True).add(float(cfg["rms_norm_eps"])).sqrt()
            active_h.append(((hl / rms) * (1.0 + nw)).cpu())

    h_act = torch.cat(active_h, dim=0).to(dev)
    _, _, vh = torch.linalg.svd(h_act - h_act.mean(dim=0, keepdim=True), full_matrices=False)
    u_raw = torch.cat([F.normalize(h_act.mean(dim=0, keepdim=True), dim=-1), vh[:127]], dim=0)
    u_act, _ = torch.linalg.qr(u_raw.T)

    ew = params["embed_tokens.weight"].float().clone()
    ok0 = _check_vocab_self_decode(ew, nw)
    bad_idx = (~ok0).nonzero(as_tuple=False).squeeze(-1)
    if bad_idx.numel() > 0:
        gen = torch.Generator(device=dev).manual_seed(seed)
        r_iso = torch.randn((bad_idx.numel(), ew.shape[1]), generator=gen, device=dev)
        r_perp = F.normalize(r_iso - (r_iso @ u_act) @ u_act.T, dim=-1, eps=1e-8)
        e_bad_act = (ew[bad_idx] @ u_act) @ u_act.T
        tgt_norm = float(ew[ok0].norm(dim=-1).median().item())
        rem_sq = (tgt_norm ** 2 - e_bad_act.pow(2).sum(dim=-1)).clamp(min=0.36)
        ew[bad_idx] = e_bad_act + r_perp * rem_sq.sqrt().unsqueeze(-1)
        with torch.no_grad():
            params["embed_tokens.weight"].copy_(ew.to(dtype=params["embed_tokens.weight"].dtype))

    ok1 = _check_vocab_self_decode(params["embed_tokens.weight"], nw)
    top1_ch, tot, kls = 0, 0, []
    with torch.no_grad():
        for ids, bl in zip(val_ids, base_logits):
            nl = forward_core_v3(ids, params, cfg)["logits"][0].float().cpu()
            top1_ch += int((nl.argmax(dim=-1) != bl.argmax(dim=-1)).sum().item())
            tot += int(bl.shape[0])
            kls.append(float(F.kl_div(F.log_softmax(nl, dim=-1), F.softmax(bl, dim=-1), reduction="batchmean").item()))
    return {
        "vocab_size": int(ew.shape[0]),
        "self_decodable_before": int(ok0.sum().item()),
        "self_decodable_after": int(ok1.sum().item()),
        "self_decodable_pct_after": round(100.0 * float(ok1.float().mean().item()), 3),
        "repaired_rare_tokens": int(bad_idx.numel()),
        "stage2_val_top1_drift_pct": round(100.0 * top1_ch / max(1, tot), 5),
        "stage2_val_mean_kl": round(sum(kls) / max(1, len(kls)), 7),
    }


def _forward_prefix_layers(
    ids: torch.Tensor, params: Mapping[str, Any], cfg: Mapping[str, Any], hook_start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = F.embedding(ids, params["embed_tokens.weight"].to(device=ids.device))
    pos_3d, _ = build_core_v3_mrope_positions(ids, cfg)
    with torch.no_grad():
        for il in range(hook_start):
            x, _ = _forward_core_v3_layer(
                x, params["layers"][il], cfg["layer_types"][il], cfg, pos_3d, False,
                None, 0, None, top_k=1, abstain_threshold=0.0, fact_gate_floor=0.0, simulate_orlm_fp8_kv=False,
            )
    return x.detach(), pos_3d


def _forward_tail_and_top_hin(
    x_pre: torch.Tensor, pos_3d: torch.Tensor, params: Mapping[str, Any], cfg: Mapping[str, Any], hook_start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass trainable top layers [hook_start..L-1] -> (top_layer_hook_h_in, final_logits)."""
    x = x_pre
    n_layers = int(cfg["num_hidden_layers"])
    eps = float(cfg["rms_norm_eps"])
    for il in range(hook_start, n_layers - 1):
        x, _ = _forward_core_v3_layer(
            x, params["layers"][il], cfg["layer_types"][il], cfg, pos_3d, False,
            None, 0, None, top_k=1, abstain_threshold=0.0, fact_gate_floor=0.0, simulate_orlm_fp8_kv=False,
        )
    lw = params["layers"][n_layers - 1]
    h_a = rmsnorm_qwen35(x, lw["input_layernorm.weight"], eps=eps)
    if cfg["layer_types"][n_layers - 1] == "linear_attention":
        a_o = forward_gdn_token_mixer_chunked(h_a, lw, cfg) if int(h_a.shape[1]) >= 16 else forward_gdn_token_mixer(h_a, lw, cfg)
    else:
        a_o = forward_full_attn_token_mixer(h_a, lw, cfg, pos_3d[0], simulate_orlm_fp8_kv=False)
    x_post = x + a_o
    h_in_top = rmsnorm_qwen35(x_post, lw["post_attention_layernorm.weight"], eps=eps)
    x_out = x_post + swiglu_mlp(h_in_top, lw["mlp.gate_proj.weight"], lw["mlp.up_proj.weight"], lw["mlp.down_proj.weight"])
    h_norm = rmsnorm_qwen35(x_out, params["norm.weight"], eps=eps)
    logits = F.linear(h_norm, params["embed_tokens.weight"].to(device=x.device, dtype=h_norm.dtype))
    return h_in_top, logits


def _train_single_domain_shard_worker(
    *,
    base_state_cpu: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    tokenizer: Any,
    shard_id: int,
    seq_eps: Sequence[Mapping[str, Any]],
    cf_eps: Sequence[Mapping[str, Any]],
    abs_prompts: Sequence[str],
    replay_texts: Sequence[str],
    hook_start: int,
    steps: int,
    lr: float,
    device: str,
    seed: int,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train Core-v3 layers [hook_start..L-1] on one disjoint domain subgraph + Stage-2 KL anchor."""
    dev = torch.device(device)
    rng = random.Random(seed)
    params = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(params, base_state_cpu)

    seq_cache: list[dict[str, Any]] = []
    for ep in seq_eps:
        p_ids = tokenizer.encode(ep["prompt"], add_special_tokens=False)
        sf = ep["shard_a"]["seq_facts"][0]
        c_ids = tokenizer.encode(f"{sf['subject']} {sf['relation']} =", add_special_tokens=False)
        for ans_key in ("ans_a", "ans_b"):
            a_ids = tokenizer.encode(ep[ans_key], add_special_tokens=False)[:14]
            run_ids = torch.tensor([p_ids + a_ids[:-1]], device=dev, dtype=torch.long)
            can_ids = torch.tensor([c_ids + a_ids[:-1]], device=dev, dtype=torch.long)
            x_run, p_run = _forward_prefix_layers(run_ids, params, cfg, hook_start)
            x_can, p_can = _forward_prefix_layers(can_ids, params, cfg, hook_start)
            seq_cache.append({
                "x_run": x_run.cpu(), "p_run": p_run.cpu(), "p_len": len(p_ids),
                "x_can": x_can.cpu(), "p_can": p_can.cpu(), "c_len": len(c_ids),
                "n_steps": len(a_ids),
            })

    cf_cache: list[dict[str, Any]] = []
    for ep in cf_eps:
        if ep.get("expected_abstain"):
            continue
        p_txt = format_qwen35_direct_prompt(ep["prompt"])
        p_ids = torch.tensor([tokenizer.encode(p_txt, add_special_tokens=False)[:96]], device=dev, dtype=torch.long)
        e_txt = ep.get("target_entity_id", ep["prompt"][:32])
        c_ids = torch.tensor([tokenizer.encode(f"{e_txt} =", add_special_tokens=False)[:32]], device=dev, dtype=torch.long)
        x_p, pp = _forward_prefix_layers(p_ids, params, cfg, hook_start)
        x_c, pc = _forward_prefix_layers(c_ids, params, cfg, hook_start)
        cf_cache.append({"x_p": x_p.cpu(), "pp": pp.cpu(), "x_c": x_c.cpu(), "pc": pc.cpu()})

    abs_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    for ap in abs_prompts:
        ids = torch.tensor([tokenizer.encode(ap, add_special_tokens=False)[:96]], device=dev, dtype=torch.long)
        x_a, pa = _forward_prefix_layers(ids, params, cfg, hook_start)
        abs_cache.append((x_a.cpu(), pa.cpu()))

    replay_cache: list[dict[str, Any]] = []
    with torch.no_grad():
        for rt in replay_texts:
            t_ids = tokenizer.encode(rt, add_special_tokens=False)[:160]
            if len(t_ids) < 12:
                continue
            ids = torch.tensor([t_ids], device=dev, dtype=torch.long)
            x_r, pr = _forward_prefix_layers(ids, params, cfg, hook_start)
            _, ref_logits = _forward_tail_and_top_hin(x_r, pr, params, cfg, hook_start)
            replay_cache.append({"x_r": x_r.cpu(), "pr": pr.cpu(), "ref_logits": ref_logits[0].half().cpu()})
            if len(replay_cache) >= 20:
                break

    trainable: list[torch.Tensor] = []
    for il in range(hook_start, int(cfg["num_hidden_layers"])):
        for v in params["layers"][il].values():
            v.requires_grad_(True)
            trainable.append(v)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    m_align, m_step, m_ent, m_abs, m_kl = 0.0, 0.0, 0.0, 0.0, 0.0
    for _ in range(steps):
        opt.zero_grad()
        b_seq = [seq_cache[rng.randrange(len(seq_cache))] for _ in range(4)]
        b_abs = [abs_cache[rng.randrange(len(abs_cache))] for _ in range(4)]
        b_rep = replay_cache[rng.randrange(len(replay_cache))]

        run_bos, can_bos, l_align_terms, l_step_terms = [], [], [], []
        for rec in b_seq:
            hr, _ = _forward_tail_and_top_hin(rec["x_run"].to(dev), rec["p_run"].to(dev), params, cfg, hook_start)
            hc, _ = _forward_tail_and_top_hin(rec["x_can"].to(dev), rec["p_can"].to(dev), params, cfg, hook_start)
            n_t = rec["n_steps"]
            h_r = F.normalize(hr[0, rec["p_len"] - 1 : rec["p_len"] - 1 + n_t].float(), dim=-1, eps=1e-8)
            h_c = F.normalize(hc[0, rec["c_len"] - 1 : rec["c_len"] - 1 + n_t].float(), dim=-1, eps=1e-8)
            run_bos.append(h_r[0])
            can_bos.append(h_c[0])
            sim_step = (h_r @ h_c.T) * 14.0
            targets_t = torch.arange(n_t, device=dev)
            l_align_terms.append((1.0 - (h_r * h_c).sum(dim=-1)).mean())
            l_step_terms.append(0.5 * (F.cross_entropy(sim_step, targets_t) + F.cross_entropy(sim_step.T, targets_t)))

        rb_t, cb_t = torch.stack(run_bos, dim=0), torch.stack(can_bos, dim=0)
        sim_ent = (rb_t @ cb_t.T) * 14.0
        l_ent = 0.5 * (
            F.cross_entropy(sim_ent, torch.arange(rb_t.shape[0], device=dev))
            + F.cross_entropy(sim_ent.T, torch.arange(rb_t.shape[0], device=dev))
        )
        off_mask = ~torch.eye(cb_t.shape[0], dtype=torch.bool, device=dev)
        l_fm1 = F.relu((cb_t @ cb_t.T)[off_mask] - 0.30).pow(2).mean()

        if cf_cache:
            cr = cf_cache[rng.randrange(len(cf_cache))]
            h_cp, _ = _forward_tail_and_top_hin(cr["x_p"].to(dev), cr["pp"].to(dev), params, cfg, hook_start)
            h_cc, _ = _forward_tail_and_top_hin(cr["x_c"].to(dev), cr["pc"].to(dev), params, cfg, hook_start)
            l_align_terms.append(1.0 - (F.normalize(h_cp[0, -1].float(), dim=-1) * F.normalize(h_cc[0, -1].float(), dim=-1)).sum())

        abs_vecs = []
        for xa, pa in b_abs:
            ha, _ = _forward_tail_and_top_hin(xa.to(dev), pa.to(dev), params, cfg, hook_start)
            abs_vecs.append(F.normalize(ha[0, -1].float(), dim=-1, eps=1e-8))
        va_t = torch.stack(abs_vecs, dim=0)
        l_abs = F.relu((va_t @ cb_t.T) - 0.05).pow(2).mean() + F.relu((va_t @ rb_t.T) - 0.05).pow(2).mean()

        _, rep_logits = _forward_tail_and_top_hin(b_rep["x_r"].to(dev), b_rep["pr"].to(dev), params, cfg, hook_start)
        ref_l = b_rep["ref_logits"].to(device=dev, dtype=torch.float32)
        l_kl = F.kl_div(F.log_softmax(rep_logits[0].float(), dim=-1), F.softmax(ref_l, dim=-1), reduction="batchmean")

        l_align, l_step = torch.stack(l_align_terms).mean(), torch.stack(l_step_terms).mean()
        loss = 2.0 * l_align + 1.2 * l_step + 1.0 * l_ent + 1.5 * l_fm1 + 2.5 * l_abs + 4.0 * l_kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        opt.step()
        sched.step()
        m_align, m_step, m_ent, m_abs, m_kl = (
            float(l_align.item()), float(l_step.item()), float(l_ent.item()), float(l_abs.item()), float(l_kl.item()),
        )

    worker_flat = flatten_core_v3_state(params)
    del params, trainable, opt, sched, seq_cache, cf_cache, abs_cache, replay_cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return worker_flat, {
        "shard_id": shard_id, "steps": steps,
        "final_align_loss": round(m_align, 5), "final_step_nce": round(m_step, 5),
        "final_ent_nce": round(m_ent, 5), "final_abstain_orth": round(m_abs, 5),
        "final_stage2_kl": round(m_kl, 6),
    }


def run_stage3_prefreeze_diloco_joint(
    *,
    stage2_ckpt: Path | str = REPO_ROOT / "artifacts/core_v3/stage2_sft_350m/latest.pt",
    tokenizer_dir: Path | str = REPO_ROOT / "artifacts/core_v3/open_qwen_shards",
    stage2_shards_dir: Path | str = REPO_ROOT / "artifacts/core_v3/stage2_sft_shards",
    eval_dir: Path | str = REPO_ROOT / "eval_data",
    out_ckpt: Path | str = REPO_ROOT / "artifacts/core_v3/stage3_aligned_350m/latest.pt",
    tier: str = "fast",
    hook_layers: Sequence[int] = (12, 13, 14, 15),
    num_shards: int = 3,
    worker_steps: int = 80,
    lr: float = 2e-4,
    device: str = "cuda:0",
    seed: int = 20261003,
) -> dict[str, Any]:
    """Run Stage-3 pre-freeze vocab isotropy + 3-shard zero-NCCL DiLoCo Ontology alignment before freezing Core-v3."""
    t0 = time.monotonic()
    cfg = make_core_v3_config(tier, vision_enabled=False)
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    ckpt = torch.load(Path(stage2_ckpt).resolve(), map_location="cpu", weights_only=False)
    base_raw = ckpt.get("model", ckpt.get("model_state"))
    sdir = Path(stage2_shards_dir).resolve()
    val_texts = [json.loads(ln)["text"] for ln in (sdir / "val.jsonl").read_text(encoding="utf-8").splitlines()[:24] if ln.strip()]

    params = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=device)
    apply_flat_state_to_core_v3(params, base_raw)
    vocab_rep = repair_core_v3_vocab_isotropy(params, cfg, tok, val_texts, seed=seed, device=device)
    anchor_state = flatten_core_v3_state(params)
    del params
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    eval_cf = load_eval_suite(Path(eval_dir), "ontology_cf_v1")
    eval_eids = [e["id"] for row in eval_cf for e in row.get("ontology_world", {}).get("entities", ())]
    all_seq_tr = build_seq_cf_episodes(split="train", seed=seed + 505, train_count=180)
    all_cf_tr = generate_cf_episodes(120, seed=seed + 606, buckets_per_group=2)
    leaks = verify_zero_vocab_overlap(all_cf_tr, list(FORBIDDEN_LEAK_TERMS) + eval_eids)
    if leaks:
        raise RuntimeError(f"Stage-3 training CF leaked forbidden terms: {leaks[:5]}")

    hook_start = int(min(hook_layers))
    worker_states: list[dict[str, torch.Tensor]] = []
    worker_logs: list[dict[str, Any]] = []
    for sid in range(num_shards):
        s_seq = all_seq_tr[sid::num_shards]
        s_cf = all_cf_tr[sid::num_shards]
        s_abs = build_unrelated_prompts(seed + 707 + sid * 31, count=36)
        rep_p = sdir / f"shard_{sid}.jsonl"
        rep_texts = [json.loads(ln)["text"] for ln in rep_p.read_text(encoding="utf-8").splitlines()[:32] if ln.strip()] if rep_p.exists() else val_texts
        w_state, w_log = _train_single_domain_shard_worker(
            base_state_cpu=anchor_state, cfg=cfg, tokenizer=tok, shard_id=sid,
            seq_eps=s_seq, cf_eps=s_cf, abs_prompts=s_abs, replay_texts=rep_texts,
            hook_start=hook_start, steps=worker_steps, lr=lr, device=device, seed=seed + sid * 1009,
        )
        worker_states.append(w_state)
        worker_logs.append(w_log)
        print(f"[stage3-prefreeze] shard={sid} {w_log}", flush=True)

    merged_state, _, merge_stats = diloco_outer_merge(
        anchor_state, worker_states, outer_lr=0.85, outer_momentum=None, nesterov_mu=0.0,
    )
    out_p = Path(out_ckpt).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "stage": "stage3_prefreeze_diloco_joint",
        "source_stage2_ckpt": str(Path(stage2_ckpt).resolve()),
        "diloco_workers": num_shards,
        "worker_steps": worker_steps,
        "hook_layers": [int(x) for x in hook_layers],
        "vocab_isotropy": vocab_rep,
        "worker_logs": worker_logs,
        "merge_stats": merge_stats,
        "merged_state_sha256": state_sha256_fast(merged_state)[:16],
        "external_weights_loaded": False,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    torch.save({"model": merged_state, "meta": meta}, out_p)
    del anchor_state, worker_states, merged_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return meta
