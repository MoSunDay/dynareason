#!/usr/bin/env python3
"""Pure-functional 3-stage Core-v2 curriculum mix scheduler and token/decontamination auditor (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.data_pipeline.filters import (  # noqa: E402
    audit_corpus_decontamination,
    build_eval_ngram_index,
    run_filter_pipeline,
)
from dynareason_v2.data_pipeline.multimodal_pack import pack_multimodal_shards  # noqa: E402
from dynareason_v2.data_pipeline.terminal_synth import generate_terminal_trajectories  # noqa: E402

CORE_V2_STAGE_MIXES: dict[str, dict[str, float]] = {
    "stage1_pretrain": {"bilingual_logic": 0.35, "code_systems": 0.35, "math_symbolic": 0.20, "ontology_synth": 0.10},
    "stage2_multimodal": {"multimodal_vision": 0.65, "bilingual_logic": 0.20, "code_systems": 0.15},
    "stage3_agentic": {"terminal_agentic": 0.55, "bilingual_logic": 0.15, "code_systems": 0.10, "multimodal_vision": 0.20},
}

_ENTITIES = ("NodeK", "NodeM", "NodeP", "NodeQ", "NodeR", "NodeT", "NodeV", "NodeW")
_FUNCS = ("merge_slots", "route_shard", "check_quorum", "clip_norm", "pack_batch", "verify_crc")


def generate_stage1_reasoning_records(count: int = 160, *, seed: int = 20260602) -> dict[str, list[dict[str, Any]]]:
    """Synthesize de-encyclopedized bilingual logic, code, math, and ontology reasoning records."""
    rng = random.Random(seed)
    pools: dict[str, list[dict[str, Any]]] = {
        "bilingual_logic": [], "code_systems": [], "math_symbolic": [], "ontology_synth": [],
    }
    for i in range(int(count)):
        lang = "zh" if (i % 2 == 0) else "en"
        n1, n2, n3, n4 = rng.sample(_ENTITIES, 4)
        a, b, c = rng.randint(5, 45), rng.randint(3, 25), rng.randint(2, 9)
        fn = _FUNCS[i % len(_FUNCS)]

        # 1) Bilingual logic chain (transitive ordering / boolean implication)
        if lang == "zh":
            txt_l = (
                f"<|im_start|>user\n已知吞吐量满足：{n1} > {n2}，{n2} > {n3}，且 {n4} < {n3}（编号 L-{i:04d}）。"
                f"请严格推导并给出吞吐最高与最低的节点。<|im_end|>\n"
                f"<|im_start|>assistant\n<think>由传递性可得 {n1} > {n2} > {n3} > {n4}。</think>\n"
                f"最高为 {n1}，最低为 {n4}。<|im_end|>"
            )
        else:
            txt_l = (
                f"<|im_start|>user\nThroughput inequalities (case L-{i:04d}): {n1} > {n2}, {n2} > {n3}, and {n4} < {n3}. "
                f"Derive both the highest and lowest throughput nodes.<|im_end|>\n"
                f"<|im_start|>assistant\n<think>Chaining transitivity gives {n1} > {n2} > {n3} > {n4}.</think>\n"
                f"Highest: {n1}; Lowest: {n4}.<|im_end|>"
            )
        pools["bilingual_logic"].append({"id": f"s1-logic-{i:05d}", "domain": "bilingual_logic", "lang": lang, "text": txt_l})

        # 2) Pure-functional code & systems reasoning
        txt_c = (
            f"<|im_start|>user\n{'编写纯函数' if lang == 'zh' else 'Write a pure function'} `{fn}_{i}` "
            f"{'计算裁剪后加权和并给出单元测试。' if lang == 'zh' else 'computing a clamped weighted sum with an assertion.'}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>{'使用纯函数无可变状态，确保边界裁剪正确。' if lang == 'zh' else 'Keep the implementation pure functional and clamp inputs cleanly.'}</think>\n"
            f"```python\ndef {fn}_{i}(x: int, y: int) -> int:\n    lo = max(0, min(x, {a}))\n    return lo * {c} + y + {b}\n\nassert {fn}_{i}({a + 5}, 1) == {a * c + 1 + b}\n```<|im_end|>"
        )
        pools["code_systems"].append({"id": f"s1-code-{i:05d}", "domain": "code_systems", "lang": lang, "text": txt_c})

        # 3) Math & symbolic step-by-step reasoning
        res_m = (a + b) * c - (a % c)
        txt_m = (
            f"<|im_start|>user\n{'计算表达式' if lang == 'zh' else 'Evaluate'} ({a} + {b}) * {c} - ({a} mod {c}) "
            f"{'并写出分步推导。' if lang == 'zh' else 'with explicit intermediate steps.'}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>Step1: {a}+{b}={a+b}; Step2: {(a+b)}*{c}={(a+b)*c}; Step3: {a}%{c}={a%c}; Step4: {(a+b)*c}-{a%c}={res_m}.</think>\n"
            f"{'答案' if lang == 'zh' else 'Answer'}: {res_m}<|im_end|>"
        )
        pools["math_symbolic"].append({"id": f"s1-math-{i:05d}", "domain": "math_symbolic", "lang": lang, "text": txt_m})

        # 4) Synthetic dynamic Ontology citation & soft-delete abstention reasoning
        val_port = 6100 + (i % 800)
        if i % 3 == 0:
            txt_o = (
                f"<|im_start|>user\n{'依据当前活跃本体分片，查询实体' if lang == 'zh' else 'Query active ontology shard for'} {n1}-{i} "
                f"{'的绑定端口（若已软删除则拒答）。' if lang == 'zh' else 'port (abstain if tombstoned).'}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>{'路由命中墓碑标记，触发安全拒答。' if lang == 'zh' else 'Shard tombstone detected; emitting abstain token.'}</think>\n"
                f"<kb_abstain>Entity {n1}-{i} is tombstoned in the active generation.<|im_end|>"
            )
        else:
            txt_o = (
                f"<|im_start|>user\n{'依据当前活跃本体分片，查询实体' if lang == 'zh' else 'Query active ontology shard for'} {n2}-{i} "
                f"{'的监听端口与依赖节点。' if lang == 'zh' else 'listening port and upstream dependency.'}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>{'路由命中对应动态分片，读取最新属性与关系边。' if lang == 'zh' else 'Routed to active shard; extracting bound port and edge.'}</think>\n"
                f"<kb_cite>shard:{n2.lower()}</kb_cite> {n2}-{i} port={val_port}, depends_on={n3}.<|im_end|>"
            )
        pools["ontology_synth"].append({"id": f"s1-onto-{i:05d}", "domain": "ontology_synth", "lang": lang, "text": txt_o})

    return pools


def sample_stage_records(
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
    weights: Mapping[str, float],
    *,
    target_records: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically mix domain pools according to stage weights."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for dom, w in weights.items():
        src = list(pools.get(dom, ()))
        if not src or w <= 0.0:
            continue
        k = max(1, int(round(target_records * float(w))))
        rng.shuffle(src)
        for j in range(k):
            rec = dict(src[j % len(src)])
            rec["mix_domain"] = dom
            out.append(rec)
    rng.shuffle(out)
    return out


def build_curriculum_dataset(
    *,
    out_dir: Path | str,
    eval_dir: Path | str,
    tokenizer_path: Path | str,
    stage1_base_per_domain: int = 80,
    multimodal_count: int = 40,
    terminal_count: int = 40,
    seed: int = 20260602,
) -> dict[str, Any]:
    """Build filtered, deduplicated, decontaminated 3-stage streaming corpus + token audit manifest."""
    t0 = time.monotonic()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    eval_index = build_eval_ngram_index(eval_dir, n=13)
    tok = Tokenizer.from_file(str(tokenizer_path))

    raw_s1 = generate_stage1_reasoning_records(count=stage1_base_per_domain, seed=seed)
    mm_pack = pack_multimodal_shards(odir / "multimodal", count=multimodal_count, shard_size=20, seed=seed + 11)
    term_recs = generate_terminal_trajectories(count=terminal_count, seed=seed + 23)

    # Filter each source pool through hygiene -> quality -> de-encyclopedia -> 13-gram decontam -> MinHash dedup
    clean_pools: dict[str, list[dict[str, Any]]] = {}
    pool_filter_stats: dict[str, Any] = {}
    all_raw_pools = {**raw_s1, "multimodal_vision": mm_pack["records"], "terminal_agentic": term_recs}
    for dom, recs in all_raw_pools.items():
        cleaned, fstats = run_filter_pipeline(recs, eval_index=eval_index, jaccard_threshold=0.88)
        clean_pools[dom] = cleaned
        pool_filter_stats[dom] = {
            "input": fstats["input_records"], "output": fstats["output_records"],
            "dropped": fstats["dropped"], "dedup": fstats["dedup"],
        }

    stage_targets = {
        "stage1_pretrain": sum(len(clean_pools[d]) for d in CORE_V2_STAGE_MIXES["stage1_pretrain"]),
        "stage2_multimodal": max(len(clean_pools["multimodal_vision"]), 24) * 2,
        "stage3_agentic": max(len(clean_pools["terminal_agentic"]), 24) * 2,
    }

    stages_summary: dict[str, Any] = {}
    all_emitted: list[dict[str, Any]] = []
    for si, (stage_name, weights) in enumerate(CORE_V2_STAGE_MIXES.items()):
        recs = sample_stage_records(clean_pools, weights, target_records=stage_targets[stage_name], seed=seed + si * 37)
        dom_tokens: dict[str, int] = {}
        dom_counts: dict[str, int] = {}
        total_toks = 0
        for r in recs:
            n_tok = len(tok.encode(str(r["text"])).ids)
            r["num_tokens"] = n_tok
            dom = str(r["mix_domain"])
            dom_tokens[dom] = dom_tokens.get(dom, 0) + n_tok
            dom_counts[dom] = dom_counts.get(dom, 0) + 1
            total_toks += n_tok

        sf = odir / f"{stage_name}.jsonl"
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n"
        sf.write_text(payload, encoding="utf-8")
        all_emitted.extend(recs)
        stages_summary[stage_name] = {
            "shard_file": sf.name,
            "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
            "num_records": len(recs),
            "total_tokens": total_toks,
            "domain_records": dom_counts,
            "domain_tokens": dom_tokens,
            "target_mix_weights": weights,
            "actual_token_share": {d: round(t / max(1, total_toks), 4) for d, t in dom_tokens.items()},
        }

    global_decontam = audit_corpus_decontamination(all_emitted, eval_index)
    manifest = {
        "out_dir": str(odir.resolve()),
        "tokenizer_vocab_size": tok.get_vocab_size(),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "pool_filter_stats": pool_filter_stats,
        "stages": stages_summary,
        "total_tokens_all_stages": sum(s["total_tokens"] for s in stages_summary.values()),
        "decontamination_audit": global_decontam,
    }
    (odir / "curriculum_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Core-v2 3-stage de-encyclopedized corpus & audit report.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v2" / "corpus"))
    ap.add_argument("--eval-dir", default=str(REPO_ROOT / "eval_data"))
    ap.add_argument("--tokenizer", default=str(REPO_ROOT / "artifacts" / "core_v2" / "tokenizer" / "tokenizer.json"))
    ap.add_argument("--stage1-per-domain", type=int, default=80)
    ap.add_argument("--multimodal-count", type=int, default=40)
    ap.add_argument("--terminal-count", type=int, default=40)
    ap.add_argument("--report-json", default=str(REPO_ROOT / "reports" / "core_v2_data_pipeline_audit.json"))
    args = ap.parse_args()
    manifest = build_curriculum_dataset(
        out_dir=args.out_dir, eval_dir=args.eval_dir, tokenizer_path=args.tokenizer,
        stage1_base_per_domain=args.stage1_per_domain, multimodal_count=args.multimodal_count, terminal_count=args.terminal_count,
    )
    rp = Path(args.report_json)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
