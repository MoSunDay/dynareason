#!/usr/bin/env python3
"""Train Phase-1 Ontology-MoE HyperCompiler H_phi + dynamic hooks on frozen Qwen3.5 (0 class)."""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.compiler.cf_world_gen import generate_cf_episodes, verify_zero_vocab_overlap  # noqa: E402
from dynareason_v2.compiler.meta_losses import (  # noqa: E402
    abstain_zero_drift_loss,
    combine_meta_losses,
    fact_margin_loss,
    paired_cf_flip_loss,
    router_isotropy_64way_loss,
)
from dynareason_v2.compiler.phase1_artifacts import (  # noqa: E402
    collect_trainable_params,
    compile_preencoded_bank,
    encode_episode_shards,
    estimate_backbone_params,
    find_target_fact_index,
    init_svd_aligned_h_phi,
    init_trainable_hooks,
    save_phase1_artifacts,
)
from dynareason_v2.compiler.qwen35_frozen_tail import (  # noqa: E402
    DEFAULT_HOOK_LAYERS,
    compute_diverging_token_pair,
    format_qwen35_direct_prompt,
    forward_hooked_tail,
    load_frozen_qwen35_tail,
    make_qwen35_embed_text_fn,
    stream_prefix_hidden_states,
    verify_frozen_tail_untouched,
)
from dynareason_v2.eval.datasets import FORBIDDEN_LEAK_TERMS, load_eval_suite  # noqa: E402
from dynareason_v2.moe.fact_expert import forward_fact_expert_single  # noqa: E402
from dynareason_v2.moe.router import route_ontology_experts  # noqa: E402


def _build_general_abstain_prompts(seed: int, count: int = 64) -> list[str]:
    """Generate diverse bilingual CN/EN logic, terminal, and vision prompts disjoint from eval_data."""
    rng = random.Random(seed + 404)
    prompts: list[str] = []
    for i in range(count):
        k = i % 8
        a, b = rng.randint(12, 89), rng.randint(3, 19)
        if k == 0:
            prompts.append(f"通用计算：求解 ({a} + {b}) * 2 的结果，只输出整数。")
        elif k == 1:
            prompts.append(f"已知 P{a} 比 Q{b} 快，Q{b} 比 R{a} 快，谁最慢？只答代号。")
        elif k == 2:
            prompts.append(f"General Python trace: x={a}; for i in range({b%4+2}): x+=i. Output integer x.")
        elif k == 3:
            prompts.append(f"Emit run_shell JSON tool call: inspect /var/log/app_{a}.log lines matching WARN with grep and wc.")
        elif k == 4:
            prompts.append(f"终端命令：检查端口 {8000+a} 监听进程或用 git status 查看工作区变更。")
        elif k == 5:
            prompts.append(f"Read the screenshot image of panel {a} and output the exact code or number for item #{b}.")
        elif k == 6:
            prompts.append(f"读取图片截图中的状态码、表格数值或柱状图指标（面板 {a} 第 {b} 项），只输出整数。")
        else:
            prompts.append(f"查看系统架构图与终端报错截图（图 {a}），提取对应的端口号或错误码并直接回复。")
    return prompts


def _calibrate_abstain_threshold(
    tail_ctx: Mapping[str, Any],
    cf_records: Sequence[Mapping[str, Any]],
    abs_records: Sequence[Mapping[str, Any]],
    h_phi: Mapping[str, torch.Tensor],
    hooks: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, int],
) -> tuple[float, dict[str, float]]:
    dev = tail_ctx["device"]
    onto_cos: list[float] = []
    abs_cos: list[float] = []
    with torch.no_grad():
        sample_bank = None
        for rec in cf_records[:48]:
            bank_a, _ = compile_preencoded_bank(
                rec["pre_a"], h_phi, num_hook_layers=cfg["num_hook_layers"], d_model=cfg["d_model"],
                router_dim=cfg["router_dim"], rank_rule=cfg["rank_rule"], fact_dim=cfg["fact_dim"],
                device=dev, differentiable=False,
            )
            if sample_bank is None:
                sample_bank = bank_a
            _, da = forward_hooked_tail(tail_ctx, rec["h_prefix"], hooks, bank_a, top_k=cfg["top_k"])
            onto_cos.append(float(da["min_layer_cos_last"].item()))
        for rec in abs_records[:48]:
            bank_d = sample_bank if rec.get("pre_a") is None else compile_preencoded_bank(
                rec["pre_a"], h_phi, num_hook_layers=cfg["num_hook_layers"], d_model=cfg["d_model"],
                router_dim=cfg["router_dim"], rank_rule=cfg["rank_rule"], fact_dim=cfg["fact_dim"],
                device=dev, differentiable=False,
            )[0]
            _, dd = forward_hooked_tail(tail_ctx, rec["h_prefix"], hooks, bank_d, top_k=cfg["top_k"])
            abs_cos.append(float(dd["max_cos"].item()))
    onto_sorted = sorted(onto_cos)
    abs_sorted = sorted(abs_cos)
    onto_p05 = onto_sorted[max(0, int(0.05 * len(onto_sorted)))] if onto_sorted else 0.5
    abs_max = abs_sorted[-1] if abs_sorted else 0.0
    mid = 0.35 * abs_max + 0.65 * onto_p05
    thresh = max(abs_max + 0.06, min(0.65, mid)) if onto_p05 > abs_max + 0.08 else 0.40
    return round(float(thresh), 4), {
        "onto_min_layer_cos_p05": round(onto_p05, 4),
        "onto_min_layer_cos_min": round(onto_sorted[0], 4) if onto_sorted else 0.0,
        "abs_all_tok_cos_max": round(abs_max, 4),
        "calibrated_abstain_threshold": round(float(thresh), 4),
    }


def _prepare_training_records(
    tail_ctx: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
    extra_abs_prompts: Sequence[str],
    *,
    enc_dim: int,
    router_dim: int,
    fact_dim: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tok = tail_ctx["tokenizer"]
    dev = tail_ctx["device"]
    embed_fn = make_qwen35_embed_text_fn(tok, tail_ctx["embed_w_cpu"])
    cf_eps = [ep for ep in episodes if not ep["expected_abstain"]]
    abs_eps = [ep for ep in episodes if ep["expected_abstain"]]

    all_formatted: list[str] = []
    cf_meta: list[dict[str, Any]] = []
    for ep in cf_eps:
        pref, ya, yb = compute_diverging_token_pair(tok, ep["ans_a"], ep["ans_b"])
        all_formatted.append(format_qwen35_direct_prompt(ep["prompt"], pref))
        cf_meta.append({"ep": ep, "y_a": ya, "y_b": yb})
    for ep in abs_eps:
        all_formatted.append(format_qwen35_direct_prompt(ep["prompt"]))
    for gp in extra_abs_prompts:
        all_formatted.append(format_qwen35_direct_prompt(gp))

    h_prefixes = stream_prefix_hidden_states(tail_ctx, all_formatted, max_tokens=128)
    cf_records: list[dict[str, Any]] = []
    for i, m in enumerate(cf_meta):
        ep = m["ep"]
        pre_a = encode_episode_shards(ep["shards_a"], enc_dim=enc_dim, router_dim=router_dim, fact_dim=fact_dim, embed_fn=embed_fn, device=dev)
        pre_b = encode_episode_shards(ep["shards_b"], enc_dim=enc_dim, router_dim=router_dim, fact_dim=fact_dim, embed_fn=embed_fn, device=dev)
        cf_records.append({
            "h_prefix": h_prefixes[i], "y_a": m["y_a"], "y_b": m["y_b"],
            "pre_a": pre_a, "pre_b": pre_b, "category": ep["category"],
            "target_fact_a": find_target_fact_index(ep["shards_a"], ep.get("target_entity_id")),
            "target_fact_b": find_target_fact_index(ep["shards_b"], ep.get("target_entity_id")),
        })

    abs_records: list[dict[str, Any]] = []
    off = len(cf_meta)
    for j, ep in enumerate(abs_eps):
        pre_d = encode_episode_shards(ep["shards_a"], enc_dim=enc_dim, router_dim=router_dim, fact_dim=fact_dim, embed_fn=embed_fn, device=dev)
        abs_records.append({"h_prefix": h_prefixes[off + j], "pre_a": pre_d})
    off2 = off + len(abs_eps)
    for k in range(len(extra_abs_prompts)):
        abs_records.append({"h_prefix": h_prefixes[off2 + k], "pre_a": None})
    return cf_records, abs_records


def train_phase1_compiler(
    *,
    model_dir: Path | str,
    out_dir: Path | str,
    eval_dir: Path | str = REPO_ROOT / "eval_data",
    hook_layers: Sequence[int] = DEFAULT_HOOK_LAYERS,
    num_episodes: int = 240,
    steps: int = 200,
    batch_cf: int = 8,
    batch_abs: int = 6,
    lr: float = 2e-3,
    router_dim: int = 64,
    rank_rule: int = 8,
    fact_dim: int = 32,
    hidden_dim: int = 1024,
    top_k: int = 2,
    seed: int = 20260502,
    mode: str = "hybrid_4term",
    init_gamma: float | None = 0.85,
    auto_scale_val: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Train H_phi + dynamic Ontology-MoE hooks with frozen Qwen3.5 backbone (core_sha256 immutable)."""
    t0 = time.monotonic()
    torch.manual_seed(seed)
    rng = random.Random(seed)

    tail_ctx = load_frozen_qwen35_tail(model_dir, hook_layers=hook_layers, device=device)
    d_model, dev = int(tail_ctx["d_model"]), tail_ctx["device"]
    num_hook_layers = len(tail_ctx["hook_layers"])
    core_sha_before = verify_frozen_tail_untouched(tail_ctx)

    episodes = generate_cf_episodes(num_episodes, seed=seed, buckets_per_group=2)
    eval_cf = load_eval_suite(Path(eval_dir), "ontology_cf_v1")
    eval_eids = [e["id"] for row in eval_cf for e in row.get("ontology_world", {}).get("entities", ())]
    leak_hits = verify_zero_vocab_overlap(episodes, list(FORBIDDEN_LEAK_TERMS) + eval_eids)
    if leak_hits:
        raise RuntimeError(f"Training CF episodes leaked forbidden terms: {leak_hits[:5]}")

    extra_abs = _build_general_abstain_prompts(seed, count=64)
    print(f"[phase1-train] Streaming frozen layers 0..{tail_ctx['hook_start']-1} for {len(episodes) + len(extra_abs)} prompts...", flush=True)
    cf_records, abs_records = _prepare_training_records(
        tail_ctx, episodes, extra_abs, enc_dim=d_model, router_dim=router_dim, fact_dim=fact_dim
    )
    print(f"[phase1-train] Prefix cache ready ({len(cf_records)} CF + {len(abs_records)} Abstain) in {time.monotonic() - t0:.1f}s", flush=True)

    eff_val_scale = 36.0
    if auto_scale_val and cf_records:
        with torch.no_grad():
            _h = cf_records[0]["h_prefix"].to(device=dev, dtype=tail_ctx["dtype"])
            _pos = torch.arange(_h.shape[1], device=dev).unsqueeze(0).unsqueeze(0).expand(3, -1, -1)
            _pe = tail_ctx["rotary_emb"](_h, _pos)
            for _il in range(tail_ctx["hook_start"], tail_ctx["num_layers"]):
                _h = tail_ctx["tmodel"].layers[_il](_h, position_embeddings=_pe)
                if isinstance(_h, tuple):
                    _h = _h[0]
            eff_val_scale = max(36.0, round(float(_h.float().norm(dim=-1).mean().item()) * 2.5, 1))
    eff_gamma = 0.85 if init_gamma is None else float(init_gamma)
    h_phi = init_svd_aligned_h_phi(
        tail_ctx["embed_w_cpu"], d_model=d_model, router_dim=router_dim, rank_rule=rank_rule,
        fact_dim=fact_dim, num_hook_layers=num_hook_layers, hidden_dim=hidden_dim,
        val_scale=eff_val_scale, seed=seed, device=dev,
    )
    hooks = init_trainable_hooks(
        tail_ctx["hook_layers"], d_model=d_model, router_dim=router_dim, fact_dim=fact_dim, init_gamma=eff_gamma, seed=seed, device=dev
    )
    val_keys = {"fact_val_w1", "fact_val_b1", "fact_val_w2"}
    val_params = [h_phi[k] for k in sorted(val_keys)]
    other_params = [v for k, v in h_phi.items() if k not in val_keys]
    for hp in hooks:
        other_params.extend(hp["router"].values())
        other_params.extend(hp["fact_query"].values())
        other_params.append(hp["gamma"])
    trainable = collect_trainable_params(h_phi, hooks)
    opt = torch.optim.AdamW([{"params": other_params, "lr": lr}, {"params": val_params, "lr": lr * 0.25}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    with torch.no_grad():
        for rec in abs_records:
            rec["base_logits"] = forward_hooked_tail(tail_ctx, rec["h_prefix"], hooks, None, top_k=top_k)[0].detach().cpu()

    cfg_map = {"num_hook_layers": num_hook_layers, "d_model": d_model, "router_dim": router_dim, "rank_rule": rank_rule, "fact_dim": fact_dim, "top_k": top_k}
    first_loss, last_loss, last_breakdown = 0.0, 0.0, {}

    for step in range(steps):
        opt.zero_grad()
        cf_batch = [cf_records[rng.randrange(len(cf_records))] for _ in range(batch_cf)]
        abs_batch = [abs_records[rng.randrange(len(abs_records))] for _ in range(batch_abs)]

        la_list, lb_list, ya_list, yb_list, all_rkeys, f_losses, r_losses = [], [], [], [], [], [], []
        cf_cos_min, cf_abs_last = [], []
        for rec in cf_batch:
            swap = (rec["category"] != "soft_delete_tombstone") and (rng.random() < 0.5)
            pre_a, pre_b = (rec["pre_b"], rec["pre_a"]) if swap else (rec["pre_a"], rec["pre_b"])
            ya, yb = (rec["y_b"], rec["y_a"]) if swap else (rec["y_a"], rec["y_b"])
            tf_a = rec["target_fact_b"] if swap else rec["target_fact_a"]

            bank_a, comp_a = compile_preencoded_bank(pre_a, h_phi, num_hook_layers=num_hook_layers, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, device=dev, differentiable=True)
            bank_b, _ = compile_preencoded_bank(pre_b, h_phi, num_hook_layers=num_hook_layers, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, device=dev, differentiable=True)
            if len(comp_a) >= 2:
                all_rkeys.append(router_isotropy_64way_loss(torch.stack([sh["tensors"]["router_key"] for sh in comp_a], dim=0), num_ways=64, max_off_diag=0.35))
            la, da = forward_hooked_tail(tail_ctx, rec["h_prefix"], hooks, bank_a, top_k=top_k)
            lb, _ = forward_hooked_tail(tail_ctx, rec["h_prefix"], hooks, bank_b, top_k=top_k)
            la_list.append(la); lb_list.append(lb); ya_list.append(ya); yb_list.append(yb)
            cf_cos_min.append(da["min_layer_cos_last"])
            cf_abs_last.append(da["abstain_last"])

            if tf_a is not None:
                si, ti = tf_a
                t_idx = torch.tensor([si], dtype=torch.long, device=dev)
                for hi, hl in enumerate(da["layer_h_last"]):
                    rt = route_ontology_experts(hl, hooks[hi]["router"], bank_a["dynamic_keys"], top_k=top_k)
                    r_losses.append(F.cross_entropy(rt["all_scores"], t_idx))
                tmap = comp_a[si]["tensors"]
                if int(tmap["fact_mask"].shape[0]) >= 2:
                    _, fg = forward_fact_expert_single(da["last_h_in"], hooks[-1]["fact_query"], tmap["fact_k_subj"], tmap["fact_k_rel"], tmap["fact_v_obj"], tmap["fact_mask"])
                    pm = torch.zeros_like(fg, dtype=torch.bool); pm[:, ti] = True
                    f_losses.append(fact_margin_loss(fg, pm, margin=0.75)["loss"])

        la_t, lb_t = torch.cat(la_list, dim=0), torch.cat(lb_list, dim=0)
        ya_t, yb_t = torch.tensor(ya_list, dtype=torch.long, device=dev), torch.tensor(yb_list, dtype=torch.long, device=dev)

        abs_onto_list, abs_base_list, abs_p_list, abs_cos_list = [], [], [], []
        for idx_a, rec in enumerate(abs_batch):
            pre_dist = rec["pre_a"] if rec["pre_a"] is not None else cf_batch[idx_a % len(cf_batch)]["pre_a"]
            bank_d, _ = compile_preencoded_bank(pre_dist, h_phi, num_hook_layers=num_hook_layers, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, device=dev, differentiable=True)
            lo, dd = forward_hooked_tail(tail_ctx, rec["h_prefix"], hooks, bank_d, top_k=top_k)
            abs_onto_list.append(lo); abs_base_list.append(rec["base_logits"].to(dev))
            abs_p_list.append(dd["abstain_prob"]); abs_cos_list.append(dd["max_cos"])

        if mode == "sft_only":
            total_loss = F.cross_entropy(la_t, ya_t)
            bd = {"total": float(total_loss.detach().item())}
        else:
            cf_out = paired_cf_flip_loss(la_t, lb_t, ya_t, yb_t, margin=8.0, contrast_weight=2.5)
            abs_out = abstain_zero_drift_loss(torch.cat(abs_onto_list, dim=0), torch.cat(abs_base_list, dim=0), torch.cat(abs_p_list, dim=0), gate_weight=4.0)
            f_out = {"loss": torch.stack(f_losses).mean() if f_losses else la_t.sum() * 0.0, "worst_margin": torch.tensor(0.0, device=dev)}
            iso_loss_t = torch.stack([x["loss"] for x in all_rkeys]).mean() if all_rkeys else la_t.sum() * 0.0
            iso_max_c = torch.stack([x["max_off_diag_cos"] for x in all_rkeys]).max() if all_rkeys else torch.tensor(0.0, device=dev)
            iso_out = {"loss": iso_loss_t, "max_off_diag_cos": iso_max_c}
            r_sup = torch.stack(r_losses).mean() if r_losses else la_t.sum() * 0.0
            cos_sep = (
                2.0 * F.relu(torch.cat(abs_cos_list, dim=0) - 0.0).pow(2).mean()
                + F.relu(0.75 - torch.cat(cf_cos_min, dim=0)).pow(2).mean()
                + F.relu(torch.cat(cf_abs_last, dim=0) - 0.05).pow(2).mean()
            )
            total_loss, bd = combine_meta_losses(cf_out, abs_out, f_out, iso_out, w_cf=2.5, w_abstain=4.0, w_fact=0.8, w_iso=4.0)
            total_loss = total_loss + 2.5 * cos_sep + 0.5 * r_sup
            bd["cos_sep"], bd["r_sup"] = float(cos_sep.detach().item()), float(r_sup.detach().item())

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=2.0)
        opt.step(); sched.step()

        lv = float(total_loss.detach().item())
        if step == 0:
            first_loss = lv
        last_loss, last_breakdown = lv, bd
        if (step + 1) % 25 == 0 or step == 0 or step + 1 == steps:
            with torch.no_grad():
                flip_acc = ((la_t.gather(1, ya_t.unsqueeze(1)) > la_t.gather(1, yb_t.unsqueeze(1))) & (lb_t.gather(1, yb_t.unsqueeze(1)) > lb_t.gather(1, ya_t.unsqueeze(1)))).float().mean().item()
            print(f"[phase1-train] step={step+1:3d}/{steps} loss={lv:.4f} batch_flip={flip_acc*100:5.1f}% abs_kl={bd.get('abstain_kl', 0.0):.5f} abs_p={bd.get('abstain_mean', 0.0):.3f} r_sup={bd.get('r_sup', 0.0):.3f}", flush=True)

    core_sha_after = verify_frozen_tail_untouched(tail_ctx)
    assert core_sha_after == core_sha_before
    abstain_thresh, calib_diag = _calibrate_abstain_threshold(tail_ctx, cf_records, abs_records, h_phi, hooks, cfg_map)
    peak_vram_mib = round(torch.cuda.max_memory_allocated(dev) / 1048576.0, 1) if dev.type == "cuda" else 0.0
    train_summary = {
        "mode": mode, "seed": seed, "steps": steps, "num_episodes": num_episodes,
        "first_loss": round(first_loss, 5), "last_loss": round(last_loss, 5),
        "last_breakdown": {k: round(v, 6) for k, v in last_breakdown.items()},
        "calibration": calib_diag, "peak_vram_mib": peak_vram_mib,
        "wall_seconds": round(time.monotonic() - t0, 2), "core_sha256_immutable": True,
    }
    manifest = save_phase1_artifacts(
        out_dir, h_phi, hooks, hook_layers=tail_ctx["hook_layers"], core_sha256=core_sha_after,
        model_path=str(tail_ctx["model_dir"]), d_model=d_model, enc_dim=d_model, router_dim=router_dim,
        rank_rule=rank_rule, fact_dim=fact_dim, hidden_dim=hidden_dim, abstain_threshold=abstain_thresh,
        backbone_param_estimate=estimate_backbone_params(tail_ctx["model_dir"]), train_summary=train_summary,
    )
    if manifest["trainable_param_ratio"] >= 0.08:
        raise RuntimeError(f"Trainable param ratio {manifest['trainable_param_ratio']} >= 0.08 budget!")
    print(f"=== PHASE-1 COMPILER SAVED -> {out_dir} (params={manifest['trainable_params']:,}, ratio={manifest['trainable_param_ratio']*100:.3f}%, peak_vram={peak_vram_mib} MiB, abstain_th={abstain_thresh}, calib={calib_diag}) ===", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Phase-1 H_phi + dynamic hooks on frozen Qwen3.5.")
    ap.add_argument("--model-dir", default=os.environ.get("DYNAREASON_PHASE1_MODEL", "/root/models/Qwen3.5-4B"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "phase1"))
    ap.add_argument("--eval-dir", default=str(REPO_ROOT / "eval_data"))
    ap.add_argument("--num-episodes", type=int, default=240)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=20260502)
    ap.add_argument("--mode", choices=("hybrid_4term", "sft_only"), default="hybrid_4term")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    train_phase1_compiler(
        model_dir=args.model_dir, out_dir=args.out_dir, eval_dir=args.eval_dir,
        num_episodes=args.num_episodes, steps=args.steps, lr=args.lr,
        seed=args.seed, mode=args.mode, device=args.device,
    )


if __name__ == "__main__":
    main()
