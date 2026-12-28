#!/usr/bin/env python3
"""Pure-functional Stage-2D compact-CoT (<=28 tok) bilingual logic, induction & CLI retention polish for 450M Main (0 class)."""

from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

from dynareason_v2.backbone.core_v3_loop import init_core_v3_params, make_core_v3_config
from dynareason_v2.backbone.diloco_sync import apply_flat_state_to_core_v3
from dynareason_v2.backbone.stage2_eval_v3 import evaluate_frozen_suites
from dynareason_v2.backbone.stage2_sft_v3 import run_stage2_sft_annealing
from dynareason_v2.compiler.train_core_v3_onto_moe import export_frozen_core_v3_for_orlm
from dynareason_v2.data_pipeline.filters import audit_corpus_decontamination, build_eval_ngram_index, is_contaminated_by_eval
from dynareason_v2.data_pipeline.stage2_logic_cli_synth import CORE_V3_LOGIC_SYS, gen_linux_cli_sft_samples
from dynareason_v2.data_pipeline.traj_sanitizer import has_residual_sensitive

REPO_ROOT = Path(__file__).resolve().parents[3]

_ZH_HEADS = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥东南西北中风云雷电山川湖海松竹梅兰星月日光青赤白黑金木水火土"
_ZH_SUFS = ("组", "号", "站", "仓", "核", "队", "机", "点", "端", "区")

_PROP_EN = (
    ("tests pass", "release runs"), ("cache warms", "latency stays low"), ("checksum matches", "package loads"),
    ("quorum forms", "leader elects"), ("disk fills", "alert fires"), ("token expires", "auth fails"),
    ("lock clears", "job resumes"), ("backup ends", "snapshot seals"), ("lint passes", "merge unlocks"),
    ("probe fails", "node drains"), ("mirror syncs", "index updates"), ("port binds", "proxy serves"),
    ("schema validates", "migration runs"), ("guard opens", "traffic flows"), ("config reloads", "worker restarts"),
    ("queue empties", "worker sleeps"), ("budget hits zero", "scaler pauses"), ("tls verifies", "handshake finishes"),
)
_PROP_ZH = (
    ("单测通过", "触发发布"), ("缓存命中", "延迟低于5ms"), ("校验一致", "镜像生效"),
    ("仲裁达成", "主节点切换"), ("磁盘写满", "触发告警"), ("令牌过期", "鉴权失败"),
    ("锁释放", "任务继续"), ("备份完成", "快照封存"), ("静态检查通过", "允许合入"),
    ("探针异常", "流量摘除"), ("副本追平", "索引刷新"), ("端口就绪", "网关转发"),
    ("配置生效", "服务重启"), ("编译成功", "产物上传"), ("签名合法", "允许加载"),
    ("队列清空", "进程休眠"), ("熔断开启", "请求降级"), ("心跳超时", "节点摘除"),
)


def _chat(sys_p: str, user_p: str, think_p: str, ans_p: str) -> str:
    return (
        f"<|im_start|>system\n{sys_p}<|im_end|>\n"
        f"<|im_start|>user\n{user_p}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>{think_p}</think>\n{ans_p}<|im_end|>"
    )


def _extract_open_en_words(tok: Tokenizer) -> list[str]:
    words: list[str] = []
    for w in tok.get_vocab():
        s = w.lstrip("Ġ▁")
        if 3 <= len(s) <= 8 and s.isalpha() and s[0].isupper() and s[1:].islower():
            words.append(s)
    words.sort()
    return words[:2000]


def _rand_entities(rng: random.Random, k: int, is_zh: bool, en_words: list[str]) -> list[str]:
    if is_zh:
        chars = rng.sample(list(_ZH_HEADS), k)
        suf = rng.choice(_ZH_SUFS)
        return [f"{c}{suf}" for c in chars]
    return rng.sample(en_words, k)


def _gen_compact_transitive(rng: random.Random, is_zh: bool, en_words: list[str]) -> str:
    k = rng.choice((3, 4))
    ents = _rand_entities(rng, k, is_zh, en_words)
    ask_hi = rng.random() < 0.5
    if is_zh:
        hi, lo, qh, ql = rng.choice((("快", "慢", "最快", "最慢"), ("高", "低", "最高", "最低"), ("重", "轻", "最重", "最轻")))
        rels = [f"{a}比{b}{hi}" if rng.random() < 0.65 else f"{b}比{a}{lo}" for a, b in zip(ents, ents[1:])]
        if rng.random() < 0.35:
            rng.shuffle(rels)
        qw, ans = (qh, ents[0]) if ask_hi else (ql, ents[-1])
        u = f"已知严格顺序：{'，'.join(rels)}。请问哪个{qw}？只输出名称。"
        return _chat(CORE_V3_LOGIC_SYS, u, f"{'>'.join(ents)} => {ans}", ans)
    hi, lo, qh, ql = rng.choice((("faster than", "slower than", "fastest", "slowest"), ("heavier than", "lighter than", "heaviest", "lightest"), ("higher than", "lower than", "highest", "lowest")))
    rels = [f"{a} is {hi} {b}" if rng.random() < 0.65 else f"{b} is {lo} {a}" for a, b in zip(ents, ents[1:])]
    if rng.random() < 0.35:
        rng.shuffle(rels)
    qw, ans = (qh, ents[0]) if ask_hi else (ql, ents[-1])
    u = f"Given strict ordering: {', '.join(rels)}. Which one is the {qw}? Answer with one name only."
    return _chat(CORE_V3_LOGIC_SYS, u, f"{'>'.join(ents)} => {ans}", ans)


def _gen_compact_arith(rng: random.Random, is_zh: bool, _extra: list[str]) -> str:
    mode = rng.randint(0, 4)
    a, b = rng.randint(2, 12), rng.randint(3, 20)
    prod = a * b
    if mode in (0, 1):
        c = rng.randint(1, min(25, prod - 1))
        ans = prod - c
        if is_zh:
            u = f"系统分 {a} 批，每批处理 {b} 条任务，其中 {c} 条失败丢弃。实际成功多少条？只回复整数。"
            return _chat(CORE_V3_LOGIC_SYS, u, f"{a}*{b}={prod}; {prod}-{c}={ans}", str(ans))
        u = f"A cluster has {a} workers, each processing {b} jobs/min. If {c} jobs/min are reserved, how many net jobs complete? Reply with an integer."
        return _chat(CORE_V3_LOGIC_SYS, u, f"{a}*{b}={prod}; {prod}-{c}={ans}", str(ans))
    if mode == 2:
        c = rng.randint(2, 25)
        ans = prod + c
        if is_zh:
            return _chat(CORE_V3_LOGIC_SYS, f"有 {a} 组节点，每组 {b} 份，新增 {c} 份。共多少份？只输出整数。", f"{a}*{b}={prod}; {prod}+{c}={ans}", str(ans))
        return _chat(CORE_V3_LOGIC_SYS, f"There are {a} pools with {b} shards each plus {c} spare shards. Total? Reply with an integer.", f"{a}*{b}={prod}; {prod}+{c}={ans}", str(ans))
    if mode == 3:
        d, ans = rng.randint(2, 8), rng.randint(3, 20)
        tot = ans * d
        if is_zh:
            return _chat(CORE_V3_LOGIC_SYS, f"将 {tot} 条记录均分给 {d} 个分片，每片多少条？只回复整数。", f"{tot}/{d}={ans}", str(ans))
        return _chat(CORE_V3_LOGIC_SYS, f"Split {tot} logs evenly across {d} shards. Logs per shard? Reply with an integer.", f"{tot}/{d}={ans}", str(ans))
    x, y = rng.randint(12, 120), rng.randint(2, 25)
    ans = x - y
    if is_zh:
        return _chat(CORE_V3_LOGIC_SYS, f"计算 {x} - {y}。只回复整数。", f"{x}-{y}={ans}", str(ans))
    return _chat(CORE_V3_LOGIC_SYS, f"Compute {x} - {y}. Reply with an integer.", f"{x}-{y}={ans}", str(ans))


def _gen_compact_prop(rng: random.Random, is_zh: bool, _extra: list[str]) -> str:
    form = rng.randint(0, 3)
    if is_zh:
        p, q = rng.choice(_PROP_ZH)
        if form == 0:
            u = rng.choice((f"若{p}则{q}。现已{p}。{q}了吗？只答 是/否/无法确定。", f"所有满足「{p}」的系统都会{q}。现已知某系统{p}。它会{q}吗？只答 是/否/无法确定。"))
            return _chat(CORE_V3_LOGIC_SYS, u, "P->Q且P(肯定前件)=>是", "是")
        if form == 1:
            u = rng.choice((f"若{p}则{q}。现未{q}。{p}了吗？只答 是/否/无法确定。", f"只有{p}才会{q}的反向：若{p}则必然{q}。目前没有{q}。{p}了吗？只答 是/否/无法确定。"))
            return _chat(CORE_V3_LOGIC_SYS, u, "P->Q且非Q(否定后件)=>否", "否")
        if form == 2:
            u = rng.choice((f"若{p}则{q}。现已观测到{q}。一定{p}了吗？只答 是/否/无法确定。", f"如果{p}，则{q}。现在确实{q}。能否断定一定{p}？只答 是/否/无法确定。"))
            return _chat(CORE_V3_LOGIC_SYS, u, "P->Q仅知Q(肯定后件)=>无法确定", "无法确定")
        u = rng.choice((f"若{p}则{q}。现未{p}。一定不会{q}吗？只答 是/否/无法确定。", f"如果{p}，则{q}。现未发生{p}。能断定不会{q}吗？只答 是/否/无法确定。"))
        return _chat(CORE_V3_LOGIC_SYS, u, "P->Q仅知非P(否定前件)=>无法确定", "无法确定")
    p, q = rng.choice(_PROP_EN)
    if form == 0:
        u = rng.choice((f"If {p}, {q}. Fact: {p}. Does {q}? Reply with one token.", f"Whenever {p}, {q}. Observed: {p}. Must {q}? Reply YES, NO, or UNKNOWN."))
        return _chat(CORE_V3_LOGIC_SYS, u, "P->Q & P (MP) => YES", "YES")
    if form == 1:
        u = rng.choice((f"If {p}, {q}. {q} did NOT happen. Did {p}? Reply with one token.", f"Whenever {p}, {q}. Observed: {q} failed. Did {p}? Reply YES, NO, or UNKNOWN."))
        return _chat(CORE_V3_LOGIC_SYS, u, "P->Q & not Q (MT) => NO", "NO")
    if form == 2:
        u = rng.choice((f"If {p}, {q}. Observed: {q}. Must {p}? Reply with one token.", f"Whenever {p}, {q}. Fact: {q}. Must {p} have happened? Reply YES, NO, or UNKNOWN."))
        return _chat(CORE_V3_LOGIC_SYS, u, "P->Q & Q only => UNKNOWN", "UNKNOWN")
    u = rng.choice((f"If {p}, {q}. Observed: {p} did NOT happen. Must {q} be false? Reply with one token.", f"Whenever {p}, {q}. Fact: not ({p}). Does {q} fail? Reply YES, NO, or UNKNOWN."))
    return _chat(CORE_V3_LOGIC_SYS, u, "P->Q & not P only => UNKNOWN", "UNKNOWN")


def _gen_compact_code(rng: random.Random, is_zh: bool, _extra: list[str]) -> str:
    lo = rng.randint(0, 4)
    hi = lo + rng.randint(3, 8)
    mod_k = rng.choice((2, 3, 4))
    eq_zero = rng.random() < 0.5
    mul = rng.choice((1, 2, 3))
    cond_s = f"x % {mod_k} == 0" if eq_zero else f"x % {mod_k} != 0"
    term_s = "x" if mul == 1 else f"x * {mul}"
    raw_seq = list(range(lo, hi))
    kept = [x for x in raw_seq if ((x % mod_k == 0) if eq_zero else (x % mod_k != 0))]
    vals = [x * mul for x in kept]
    agg = rng.choice(("sum", "len"))
    expr = f"{agg}({term_s} for x in range({lo}, {hi}) if {cond_s})" if agg == "sum" else f"len([{term_s} for x in range({lo}, {hi}) if {cond_s}])"
    ans = sum(vals) if agg == "sum" else len(vals)
    # Compact <=25 token think so it NEVER truncates under max_new_tokens=80!
    if is_zh:
        return _chat(CORE_V3_LOGIC_SYS, f"计算 Python 表达式 {expr} 的结果。只输出整数。", f"seq={raw_seq}, vals={vals}, {agg}={ans}", str(ans))
    return _chat(CORE_V3_LOGIC_SYS, f"Evaluate in Python: {expr}. Output the exact integer.", f"seq={raw_seq}, vals={vals}, {agg}={ans}", str(ans))


def run_stage2d_compact_polish(
    *,
    main_dir: Path = REPO_ROOT / "artifacts" / "core_v3_main",
    tok_dir: Path = REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards",
    eval_dir: Path = REPO_ROOT / "eval_data",
    per_shard_logic: int = 1200,
    per_shard_cli: int = 300,
    per_shard_retain: int = 350,
    epochs: int = 2,
    seed: int = 20261611,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run compact-CoT Stage-2D polish starting from stage2b_logic_450m/latest.pt (17.19% -> 30%+)."""
    t0 = time.monotonic()
    src_ckpt = main_dir / "stage2b_logic_450m" / "latest.pt"
    s2_ckpt = main_dir / "stage2_sft_450m" / "latest.pt"
    s2_shards = main_dir / "stage2_sft_shards"
    pol_shards = main_dir / "stage2d_compact_shards"
    pol_dir = main_dir / "stage2d_compact_450m"
    pol_shards.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    extra_en = _extract_open_en_words(tok)
    eval_idx = build_eval_ngram_index(eval_dir, n=13)

    # Oversample prop + code + arith + transitive (compact <=25 tok <think>!)
    gens = (_gen_compact_prop, _gen_compact_code, _gen_compact_prop, _gen_compact_code, _gen_compact_arith, _gen_compact_transitive)
    all_clean: list[dict[str, Any]] = []
    for sid in (0, 1, 2):
        rng = random.Random(seed + sid * 1337)
        rows: list[dict[str, Any]] = []
        for i in range(per_shard_logic):
            txt = gens[i % len(gens)](rng, (i % 12 >= 6), extra_en)
            rows.append({"id": f"pol4_l_{sid}_{i}", "category": "compact_logic", "text": txt})
        rows.extend(gen_linux_cli_sft_samples(rng, per_shard_cli, shard_id=sid + 70))
        base_lines = [json.loads(ln) for ln in (s2_shards / f"shard_{sid}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng.shuffle(base_lines)
        rows.extend(base_lines[:per_shard_retain])
        clean = [r for r in rows if not has_residual_sensitive(r["text"])[0] and not is_contaminated_by_eval(r["text"], eval_idx)[0]]
        rng.shuffle(clean)
        (pol_shards / f"shard_{sid}.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in clean) + "\n", encoding="utf-8")
        all_clean.extend(clean)

    val_rows: list[dict[str, Any]] = []
    rng_v = random.Random(seed + 8888)
    for i in range(144):
        txt = gens[i % len(gens)](rng_v, (i % 12 >= 6), extra_en)
        if not has_residual_sensitive(txt)[0] and not is_contaminated_by_eval(txt, eval_idx)[0]:
            val_rows.append({"id": f"pol4_v_{i}", "category": "compact_logic", "text": txt})
    (pol_shards / "val.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val_rows) + "\n", encoding="utf-8")
    decontam = audit_corpus_decontamination(all_clean, eval_idx, text_key="text")
    assert float(decontam["overlap_13gram_rate"]) == 0.0, f"Leak detected: {decontam}"
    print(f"[Stage-2D Compact Pack] total={len(all_clean)} val={len(val_rows)} leak=0.0%", flush=True)

    rep = run_stage2_sft_annealing(
        stage1_ckpt=src_ckpt, shards_dir=pol_shards, tokenizer_json=tok_dir / "tokenizer.json", out_dir=pol_dir,
        tier="main", epochs=epochs, grad_accum=2, max_seq_len=1024, max_lr=1.2e-4, min_lr=1.0e-5,
        diloco_workers=1, device=device, use_leaf_compile=True,
    )
    shutil.copy2(pol_dir / "latest.pt", s2_ckpt)
    export_frozen_core_v3_for_orlm(source_ckpt=s2_ckpt, tokenizer_dir=tok_dir, out_dir=main_dir / "stage2_orlm_export", tier="main", hook_layers=(20, 21, 22, 23))

    dev = torch.device(device)
    cfg = make_core_v3_config("main", vision_enabled=False)
    ck = torch.load(s2_ckpt, map_location="cpu", weights_only=False)
    p = init_core_v3_params(cfg, seed=0, dtype=torch.bfloat16, device=dev)
    apply_flat_state_to_core_v3(p, ck["model"])
    suites = evaluate_frozen_suites(p, cfg, tok, eval_dir=eval_dir, device=dev)
    out = {
        "ok": float(suites["bilingual_logic_v1"]["accuracy"]) >= 0.21875 and float(suites["terminal_agentic_v1"]["json_format_valid_rate"]) >= 0.98,
        "decontamination": decontam,
        "train_summary": {"best_val_ppl": rep["best_val_ppl"], "opt_steps": rep["opt_steps"]},
        "bilingual_logic_v1": {k: v for k, v in suites["bilingual_logic_v1"].items() if k != "samples"},
        "terminal_agentic_v1": {k: v for k, v in suites["terminal_agentic_v1"].items() if k != "samples"},
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (pol_dir / "stage2d_eval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    return out


if __name__ == "__main__":
    r = run_stage2d_compact_polish()
    raise SystemExit(0 if r["ok"] else 1)
