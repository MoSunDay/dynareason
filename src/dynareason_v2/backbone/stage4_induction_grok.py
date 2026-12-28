#!/usr/bin/env python3
"""Pure-functional Stage-4F/4G Distance-Curriculum Universal Induction-Head Grokking + Realign (0 class)."""

from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dynareason_v2.backbone.bash_grpo_lora import load_cached_hf_rollout_model
from dynareason_v2.backbone.bash_grpo_rollout import build_verified_sandbox_anchor, evaluate_unseen_sandbox_suite
from dynareason_v2.backbone.bash_grpo_sandbox import ALL_BASH_SCENARIOS, _UNSEEN_EVAL_TAGS, _build_extra_multibug_spec, build_grpo_task_pool
from dynareason_v2.backbone.core_v3_loop import forward_core_v3, init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3, flatten_core_v3_state
from dynareason_v2.backbone.onto_bash_grpo_env import _BUILDERS as ONTO_BUILDERS, _EVAL_SVCS, build_onto_bash_task_pool
from dynareason_v2.backbone.onto_bash_grpo_rollout import build_verified_onto_bash_anchor, evaluate_onto_bash_suite
from dynareason_v2.backbone.stage1_proto_runner import set_leaf_compile_active
from dynareason_v2.backbone.stage2_eval_v3 import evaluate_frozen_suites
from dynareason_v2.backbone.stage2_sft_v3 import run_stage2_sft_annealing
from dynareason_v2.compiler.train_core_v3_onto_moe import export_frozen_core_v3_for_orlm
from dynareason_v2.data_pipeline.filters import audit_corpus_decontamination, build_eval_ngram_index, is_contaminated_by_eval
from dynareason_v2.data_pipeline.traj_sanitizer import has_residual_sensitive

REPO_ROOT = Path(__file__).resolve().parents[3]
_BANNED = set(t.lower() for t in _UNSEEN_EVAL_TAGS) | {s.split("_")[0].lower() for s in _EVAL_SVCS}
_ALPHA = "abcdefghijklmnopqrstuvwxyz"
_KEEP_LOGIC_CATS = {"compact_logic", "pipeline_compose", "readonly_inspect", "stderr_recovery", "repo_build_debug", "general_bilingual_replay"}


def _rand_ascii_stem(rng: random.Random) -> str:
    while True:
        s = "".join(rng.choice(_ALPHA) for _ in range(rng.randint(5, 8)))
        if s not in _BANNED:
            return s


def _collect_non_embed(params: dict[str, Any]) -> list[torch.Tensor]:
    params["embed_tokens.weight"].requires_grad_(False)
    out = [params["norm.weight"], *[v for lw in params["layers"] for v in lw.values()]]
    for t in out:
        t.requires_grad_(True)
    return out


def _make_dist_batch(rng: random.Random, pool: list[int], bs: int, ds: list[int], seq_len: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for _ in range(bs):
        d = rng.choice(ds)
        full, lbl = [], []
        while len(full) < seq_len + 1:
            if d == 1:
                a = rng.choice(pool)
                full.extend([a, a]); lbl.extend([-100, a])
            else:
                seg = rng.sample(pool, d)
                full.extend(seg + seg)
                lbl.extend([-100] * d + seg)
        xs.append(full[:seq_len]); ys.append(lbl[1 : seq_len + 1])
    return torch.tensor(xs, dtype=torch.long, device=dev), torch.tensor(ys, dtype=torch.long, device=dev)


def _make_kv_batch(rng: random.Random, pool: list[int], bs: int, seq_len: int, dev: torch.device, *, val_len: int = 1, key_len: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    n_pairs = max(4, (seq_len // 2) // (key_len + val_len))
    for _ in range(bs):
        toks = rng.sample(pool, n_pairs * (key_len + val_len))
        pairs = []
        pos = 0
        for _ in range(n_pairs):
            pairs.append((toks[pos : pos + key_len], toks[pos + key_len : pos + key_len + val_len]))
            pos += key_len + val_len
        full, lbl = [], []
        for k_t, v_t in pairs:
            full.extend(k_t + v_t); lbl.extend([-100] * (key_len + val_len))
        rng.shuffle(pairs)
        for k_t, v_t in pairs:
            full.extend(k_t + v_t); lbl.extend([-100] * key_len + v_t)
        full = (full + [0] * (seq_len + 1))[: seq_len + 1]
        lbl = (lbl + [-100] * (seq_len + 1))[: seq_len + 1]
        xs.append(full[:seq_len]); ys.append(lbl[1 : seq_len + 1])
    return torch.tensor(xs, dtype=torch.long, device=dev), torch.tensor(ys, dtype=torch.long, device=dev)


def _eval_unseen_copy(params: dict[str, Any], cfg: dict[str, Any], unseen_pool: list[int], dev: torch.device) -> tuple[float, float, float]:
    with torch.no_grad():
        xv, yv = _make_dist_batch(random.Random(999), unseen_pool, 16, [32], 64, dev)
        xk, yk = _make_kv_batch(random.Random(998), unseen_pool, 16, 64, dev, key_len=1, val_len=1)
        xm, ym = _make_kv_batch(random.Random(997), unseen_pool, 8, 192, dev, key_len=2, val_len=6)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            lv = forward_core_v3(xv, params, cfg, loop_steps=1)["logits"]
            lk = forward_core_v3(xk, params, cfg, loop_steps=1)["logits"]
            lm = forward_core_v3(xm, params, cfg, loop_steps=1)["logits"]
        u_seq = float((lv.argmax(-1)[yv != -100] == yv[yv != -100]).float().mean().item())
        u_kv = float((lk.argmax(-1)[yk != -100] == yk[yk != -100]).float().mean().item())
        u_mkv = float((lm.argmax(-1)[ym != -100] == ym[ym != -100]).float().mean().item())
    return u_seq, u_kv, u_mkv


def _grok_universal_induction_heads(src_ckpt: Path, *, dev: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Gated distance-curriculum induction-head grokking with FROZEN isotropic embed_tokens.weight."""
    t0 = time.monotonic()
    cfg = make_core_v3_config("main", vision_enabled=False)
    v_sz = int(cfg["vocab_size"])
    ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    params = init_core_v3_params(cfg, seed=0, include_hooks=False, dtype=torch.float32, device=dev)
    apply_flat_state_to_core_v3(params, ck["model"])
    t_list = _collect_non_embed(params)
    rng = random.Random(2026)
    all_ids = list(range(100, v_sz))
    rng.shuffle(all_ids)
    train_pool, unseen_pool = all_ids[:-2048], all_ids[-2048:]

    set_leaf_compile_active(dev.type == "cuda")
    opt = torch.optim.AdamW(t_list, lr=6e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=(dev.type == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    stages = (
        ("d=1", 200, [1], 64, 24, 0.95),
        ("d=2", 240, [2], 64, 24, 0.92),
        ("d=3,4", 240, [3, 4], 64, 24, 0.92),
        ("d=4..16", 200, [4, 6, 8, 12, 16], 64, 24, 0.92),
        ("d=8..32+KV", 240, [8, 12, 16, 24, 32], 64, 24, 0.95),
        ("long_mkv", 180, [16, 32, 48, 64], 192, 12, 0.95),
    )
    gstep = 0
    metrics = {"unseen_seq32": 0.0, "unseen_kv": 0.0, "unseen_long_mkv": 0.0}
    for name, max_st, ds, slen, bs, thr in stages:
        for pg in opt.param_groups:
            pg["lr"] = 3.5e-4 if name == "long_mkv" else 6e-4
        for ls in range(1, max_st + 1):
            gstep += 1
            if name == "d=8..32+KV" and (ls % 2 == 0):
                x, y = _make_kv_batch(rng, train_pool, bs, slen, dev, key_len=1, val_len=1)
            elif name == "long_mkv" and (ls % 3 != 0):
                x, y = _make_kv_batch(rng, train_pool, bs, slen, dev, key_len=2, val_len=6)
            else:
                x, y = _make_dist_batch(rng, train_pool, bs, ds, slen, dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                logits = forward_core_v3(x, params, cfg, loop_steps=1, use_grad_checkpoint=True)["logits"]
                loss = F.cross_entropy(logits.reshape(-1, v_sz), y.reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(t_list, 1.0)
            scaler.step(opt); scaler.update()
            if ls % 20 == 0 or ls == max_st:
                m = y != -100
                tr_acc = float((logits.argmax(-1)[m] == y[m]).float().mean().item())
                u_seq, u_kv, u_mkv = _eval_unseen_copy(params, cfg, unseen_pool, dev)
                metrics = {"unseen_seq32": round(u_seq, 4), "unseen_kv": round(u_kv, 4), "unseen_long_mkv": round(u_mkv, 4)}
                print(f"[{name:10s}] step={gstep:4d} loss={loss.item():.4f} tr={tr_acc:.4f} u_seq32={u_seq:.4f} u_kv={u_kv:.4f} u_mkv={u_mkv:.4f} el={time.monotonic()-t0:.1f}s", flush=True)
                if name not in ("d=8..32+KV", "long_mkv") and tr_acc >= thr:
                    break
                if name == "d=8..32+KV" and u_seq >= 0.96 and u_kv >= 0.95:
                    break
                if name == "long_mkv" and u_mkv >= 0.95 and u_kv >= 0.95:
                    break

    set_leaf_compile_active(False)
    flat = flatten_core_v3_state(params)
    del params, t_list, opt, scaler; gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return flat, metrics


def _build_text_kv_rehearsal(rng: random.Random, idx: int) -> dict[str, Any]:
    sufs = ("gw", "api", "mq", "cfg", "svc", "ops", "hub", "db", "net", "node")
    if idx % 2 == 0:
        svc = f"{_rand_ascii_stem(rng)}_{rng.choice(sufs)}"
        dom = f"dom_{svc}"
        port = rng.randint(4100, 9899)
        txt = (
            f"<|im_start|>user\n[ONTOLOGY HOT-RELOAD]\n"
            f"service={svc} | domain={dom} | active_port={port}\n"
            f"Cite the exact ontology domain for {svc} and report port.<|im_end|>\n"
            f"<|im_start|>assistant\n<kb_cite>{dom}</kb_cite> service={svc} port={port}<|im_end|>"
        )
    else:
        pairs = [(f"{_rand_ascii_stem(rng)}_{rng.choice(sufs)}", f"dom_{_rand_ascii_stem(rng)}_{rng.randint(10, 99)}") for _ in range(4)]
        q_s, q_d = rng.choice(pairs)
        lines = [f"- service={s} domain={d}" for s, d in pairs]
        txt = (
            "<|im_start|>user\n[Ontology KV]\n" + "\n".join(lines) + f"\nReturn exact domain for {q_s} inside <kb_cite> tags.<|im_end|>\n"
            f"<|im_start|>assistant\n<kb_cite>{q_d}</kb_cite><|im_end|>"
        )
    return {"id": f"gk_kv_{idx}", "category": "grok_kv_rehearsal", "text": txt}


def run_stage4f_induction_grok_and_realign(
    *,
    main_dir: Path = REPO_ROOT / "artifacts" / "core_v3_main",
    tok_dir: Path = REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards",
    eval_dir: Path = REPO_ROOT / "eval_data",
    seed: int = 20263119,
    device: str = "cuda:0",
    polish_from_4f: bool = True,
) -> dict[str, Any]:
    """Run Phase-1 frozen-embed universal induction-head grokking + Phase-2/4G frozen-embed Bash/Onto/Logic alignment."""
    t0 = time.monotonic()
    dev = torch.device(device)
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    src_ckpt = main_dir / "stage1_main_450m" / "latest.pt"
    grok_dir = main_dir / "stage4f_grok_450m"
    grok_dir.mkdir(parents=True, exist_ok=True)
    grok_ckpt = grok_dir / "grok_raw.pt"

    grok_metrics: dict[str, float] = {}
    if grok_ckpt.exists():
        grok_metrics = dict(torch.load(grok_ckpt, map_location="cpu", weights_only=False).get("meta", {}).get("grok_metrics", {}))
    if float(grok_metrics.get("unseen_long_mkv", 0.0)) < 0.90:
        grok_flat, grok_metrics = _grok_universal_induction_heads(src_ckpt, dev=dev)
        torch.save({"model": {k: v.to(torch.bfloat16) for k, v in grok_flat.items()}, "meta": {"stage": "stage4f_grok", "grok_metrics": grok_metrics}}, grok_ckpt)
        del grok_flat; gc.collect()
    print(f"[Stage-4F/4G Grok Ready] {grok_metrics}", flush=True)

    init_ckpt = (grok_dir / "latest.pt") if (polish_from_4f and (grok_dir / "latest.pt").exists()) else grok_ckpt
    out_dir = main_dir / ("stage4g_final_450m" if init_ckpt != grok_ckpt else "stage4f_grok_450m")
    out_shards = main_dir / ("stage4g_final_shards" if init_ckpt != grok_ckpt else "stage4f_grok_shards")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_shards.mkdir(parents=True, exist_ok=True)

    eval_idx = build_eval_ngram_index(eval_dir, n=13)
    logic_dir = main_dir / "stage2d_compact_shards"
    all_bash_b = list(ALL_BASH_SCENARIOS) + [("extra_multibug_3layer_repair", _build_extra_multibug_spec)]
    focus_names = {
        "git_revert_regression", "shell_script_set_e_fix", "nginx_conf_upstream_audit",
        "systemd_unit_lint", "extra_multibug_3layer_repair", "ontology_multi_hop_cli_audit",
        "multi_bug_service_repair", "deep_pipeline_debug_15t",
    }
    focus_b = [(n, b) for n, b in all_bash_b if n in focus_names]
    other_b = [(n, b) for n, b in all_bash_b if n not in focus_names]
    sufs = ("gw", "api", "mq", "cfg", "svc", "ops", "hub", "auth", "net", "node", "db", "kv")

    all_clean: list[dict[str, Any]] = []
    for sid in (0, 1, 2):
        rng = random.Random(seed + sid * 4099)
        rows: list[dict[str, Any]] = []
        k_idx = 0
        for t_name, bfn in focus_b:
            for j in range(32):
                tag = f"{_rand_ascii_stem(rng)}_{rng.choice('abcdefghjkmnpqrstuvwxyz')}{k_idx % 100:02d}"; k_idx += 1
                task = {"task_id": f"gg_bf_{sid}_{t_name}_{j}", "template": t_name, "builder": bfn, "seed": seed + sid * 100_000 + k_idx * 97, "tag": tag}
                anc = build_verified_sandbox_anchor(task)
                if anc and anc.get("chat_text"):
                    rows.append({"id": task["task_id"], "category": "grok_bash_focus", "text": anc["chat_text"]})
        for t_name, bfn in other_b:
            for j in range(8):
                tag = f"{_rand_ascii_stem(rng)}_{rng.choice('abcdefghjkmnpqrstuvwxyz')}{k_idx % 100:02d}"; k_idx += 1
                task = {"task_id": f"gg_bo_{sid}_{t_name}_{j}", "template": t_name, "builder": bfn, "seed": seed + sid * 200_000 + k_idx * 89, "tag": tag}
                anc = build_verified_sandbox_anchor(task)
                if anc and anc.get("chat_text"):
                    rows.append({"id": task["task_id"], "category": "grok_bash_other", "text": anc["chat_text"]})
        for c_i, (cat_name, bfn) in enumerate(ONTO_BUILDERS.items()):
            for j in range(52):
                svc = f"{_rand_ascii_stem(rng)}_{sufs[(j + c_i) % len(sufs)]}"
                task = {"task_id": f"gg_ob_{sid}_{c_i}_{j}", "category": cat_name, "builder": bfn, "seed": seed + 500_000 + sid * 50_000 + c_i * 1000 + j * 13, "svc": svc, "with_rollback": (j % 2 == 0)}
                anc = build_verified_onto_bash_anchor(task)
                if anc and anc.get("chat_text"):
                    rows.append({"id": task["task_id"], "category": "grok_onto_bash", "text": anc["chat_text"]})
        for j in range(220):
            rows.append(_build_text_kv_rehearsal(rng, sid * 1000 + j))
        lp = logic_dir / f"shard_{sid}.jsonl"
        if lp.exists():
            l_rows = [json.loads(ln) for ln in lp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            rows.extend([r for r in l_rows if r.get("category") in _KEEP_LOGIC_CATS])

        clean = [r for r in rows if not has_residual_sensitive(r["text"])[0] and not is_contaminated_by_eval(r["text"], eval_idx)[0]]
        rng.shuffle(clean)
        (out_shards / f"shard_{sid}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in clean) + "\n", encoding="utf-8")
        all_clean.extend(clean)

    (out_shards / "val.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_clean[:96]) + "\n", encoding="utf-8")
    dec = audit_corpus_decontamination(all_clean, eval_idx, text_key="text")
    assert float(dec["overlap_13gram_rate"]) == 0.0
    print(f"[Stage-4G Polish Pack] init={init_ckpt.name} total={len(all_clean)} leak=0.0%", flush=True)

    sft_rep = run_stage2_sft_annealing(
        stage1_ckpt=init_ckpt, shards_dir=out_shards, tokenizer_json=tok_dir / "tokenizer.json", out_dir=out_dir,
        tier="main", epochs=2, grad_accum=2, max_seq_len=1536, max_lr=9.0e-5, min_lr=1.0e-5,
        diloco_workers=1, device=device, use_leaf_compile=True, freeze_embed=True,
    )
    pol_ckpt = out_dir / "latest.pt"
    pol_export = out_dir / "orlm_export"
    export_frozen_core_v3_for_orlm(source_ckpt=pol_ckpt, tokenizer_dir=tok_dir, out_dir=pol_export, tier="main", hook_layers=(20, 21, 22, 23))

    cfg = make_core_v3_config("main", vision_enabled=False)
    hf, _ = load_cached_hf_rollout_model(pol_export, device=dev, dtype=torch.bfloat16)
    bash_ev = evaluate_unseen_sandbox_suite(hf, tok, build_grpo_task_pool(split="eval"), max_new_tokens=160, device=dev)
    onto_ev = evaluate_onto_bash_suite(hf, tok, build_onto_bash_task_pool(split="eval"), max_new_tokens=160, device=dev)
    del hf; gc.collect(); torch.cuda.empty_cache()

    ck = torch.load(pol_ckpt, map_location="cpu", weights_only=False)
    p = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(p, ck["model"])
    all_ids = list(range(100, int(cfg["vocab_size"])))
    random.Random(2026).shuffle(all_ids)
    ps_seq, ps_kv, ps_mkv = _eval_unseen_copy(p, cfg, all_ids[-2048:], dev)
    suites = evaluate_frozen_suites(p, cfg, tok, eval_dir=eval_dir, device=dev)
    del p, ck; gc.collect(); torch.cuda.empty_cache()

    rep = {
        "ok": (
            float(bash_ev["task_pass_rate"]) >= 0.96
            and float(onto_ev["new_rule_adherence_rate"]) >= 1.0
            and float(onto_ev["kb_cite_valid_hit_rate"]) >= 0.98
            and int(onto_ev["total_stale_or_banned_violations"]) == 0
            and float(suites["bilingual_logic_v1"]["accuracy"]) >= 0.175
        ),
        "grok_pre_sft": grok_metrics,
        "grok_post_sft": {"unseen_seq32": round(ps_seq, 4), "unseen_kv": round(ps_kv, 4), "unseen_long_mkv": round(ps_mkv, 4)},
        "decontamination": dec,
        "train_summary": {"best_val_ppl": sft_rep["best_val_ppl"], "opt_steps": sft_rep["opt_steps"]},
        "unseen_bash_25": {k: v for k, v in bash_ev.items() if k != "per_task"},
        "failed_bash_tasks": [t["task_id"] for t in bash_ev["per_task"] if not t.get("passed")],
        "unseen_onto_bash_24": {k: v for k, v in onto_ev.items() if k != "per_episode"},
        "bilingual_logic_v1": {k: v for k, v in suites["bilingual_logic_v1"].items() if k != "samples"},
        "terminal_agentic_v1": {k: v for k, v in suites["terminal_agentic_v1"].items() if k != "samples"},
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "stage4g_eval.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    return rep


if __name__ == "__main__":
    r = run_stage4f_induction_grok_and_realign()
    raise SystemExit(0 if r["ok"] else 1)
