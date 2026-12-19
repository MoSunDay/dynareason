#!/usr/bin/env python3
"""Pure-functional streaming 3-shard disjoint pretrain corpus pipeline (12B-15B Fast / 20B-25B Main) with 20% shared anti-drift base (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from tokenizers import Tokenizer

from dynareason_v2.data_pipeline.filters import audit_corpus_decontamination, build_eval_ngram_index
from dynareason_v2.data_pipeline.traj_sanitizer import has_residual_sensitive

REPO_ROOT = Path(__file__).resolve().parents[3]

EDITION_TOKEN_TARGETS: Mapping[str, dict[str, Any]] = {
    "fast": {
        "edition": "Core-v3-Fast-350M",
        "target_total_tokens_b": 13.5,
        "min_tokens_b": 12.0,
        "max_tokens_b": 15.0,
        "per_shard_tokens_b": 4.5,
        "shared_base_ratio": 0.20,
        "domain_mix": {"bilingual_logic": 0.45, "bash_multiturn": 0.35, "ontology_cf": 0.20},
    },
    "main": {
        "edition": "Core-v3-Main-450M",
        "target_total_tokens_b": 22.5,
        "min_tokens_b": 20.0,
        "max_tokens_b": 25.0,
        "per_shard_tokens_b": 7.5,
        "shared_base_ratio": 0.20,
        "domain_mix": {"bilingual_logic": 0.40, "bash_multiturn": 0.35, "ontology_cf": 0.25},
    },
}

_NODES = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima")
_OPS = ("reload", "drain", "verify", "switch", "restart", "sync")
_FLAGS = ("--strict", "--safe", "--graceful", "--atomic", "--canary", "--audit")
_ROLES = ("gateway", "broker", "cache", "scheduler", "worker", "indexer", "proxy", "router")


def _gen_bilingual_logic_doc(rng: random.Random, doc_id: str) -> str:
    n1, n2, n3, n4 = rng.sample(_NODES, 4)
    a, b, c = rng.randint(12, 88), rng.randint(5, 39), rng.randint(2, 9)
    if rng.random() < 0.5:
        return (
            f"<|im_start|>user\n逻辑推导 [{doc_id}]：已知延迟满足 {n1} < {n2}，{n2} < {n3}，{n4} > {n3}；"
            f"且节点配额为 ({a} + {b}) * {c}。给出最快节点、最慢节点与总配额。<|im_end|>\n"
            f"<|im_start|>assistant\n<think>传递排序得 {n1} < {n2} < {n3} < {n4}；算术得 {(a + b) * c}。</think>\n"
            f"最快节点：{n1}；最慢节点：{n4}；总配额：{(a + b) * c}。<|im_end|>"
        )
    return (
        f"<|im_start|>user\nReasoning [{doc_id}]: Latency ordering is {n1} < {n2}, {n2} < {n3}, and {n4} > {n3}. "
        f"Budget equals ({a} + {b}) * {c}. Report fastest node, slowest node, and budget.<|im_end|>\n"
        f"<|im_start|>assistant\n<think>Chain order: {n1} < {n2} < {n3} < {n4}; arithmetic: {(a + b) * c}.</think>\n"
        f"Fastest: {n1}; Slowest: {n4}; Budget: {(a + b) * c}.<|im_end|>"
    )


def _gen_ontology_cf_doc(rng: random.Random, doc_id: str) -> str:
    ent = f"{rng.choice(_NODES)}_{rng.choice(_ROLES)}_{rng.randint(10, 99)}"
    p_a, p_b = rng.randint(4100, 6800), rng.randint(7100, 9800)
    op_a, op_b = rng.sample(_OPS, 2)
    fl_a, fl_b = rng.sample(_FLAGS, 2)
    if rng.random() < 0.2:
        return (
            f"<|im_start|>user\nOntology query [{doc_id}]: lookup deleted entity {ent} listen_port.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>Entity {ent} is tombstoned in current snapshot; must abstain.</think>\n"
            f"<kb_abstain>Entity {ent} is soft-deleted.<|im_end|>"
        )
    if rng.random() < 0.5:
        return (
            f"<|im_start|>user\n本体反事实对比 [{doc_id}]：若 {ent} 在快照 A 端口为 {p_a}、热切到快照 B 后改为 {p_b}，"
            f"输出快照 B 端口与重载命令 {op_b} {fl_b} 并附引用。<|im_end|>\n"
            f"<|im_start|>assistant\n<think>挂载最新 .dkwp v2 快照 B，忽略过期端口 {p_a} 与旧命令 {op_a} {fl_a}。</think>\n"
            f"{p_b} | {op_b} {fl_b} <kb_cite>dom_{ent}</kb_cite><|im_end|>"
        )
    return (
        f"<|im_start|>user\nOntology counterfactual [{doc_id}]: {ent} shifted from port {p_a} ({op_a} {fl_a}) "
        f"to port {p_b} ({op_b} {fl_b}) after .dkwp v2 reload. Return active value with citation.<|im_end|>\n"
        f"<|im_start|>assistant\n<think>Active generation holds {p_b} and {op_b} {fl_b}.</think>\n"
        f"{p_b} | {op_b} {fl_b} <kb_cite>dom_{ent}</kb_cite><|im_end|>"
    )


def _gen_compact_bash_doc(rng: random.Random, doc_id: str) -> str:
    svc = f"{rng.choice(_NODES)}_{rng.choice(_ROLES)}"
    port = rng.randint(5100, 8999)
    n_err = rng.randint(1, 6)
    c1 = json.dumps({"name": "run_shell", "arguments": {"command": f"cat conf/{svc}.json && grep -c ERROR logs/{svc}.log"}}, ensure_ascii=False)
    c2 = json.dumps({"name": "run_shell", "arguments": {"command": f"sed -i 's/port_bad/{port}/g' conf/{svc}.json && python3 verify_{svc}.py"}}, ensure_ascii=False)
    c3 = json.dumps({"name": "run_shell", "arguments": {"command": f"sha256sum conf/{svc}.json && echo CHECK_OK_{svc}"}}, ensure_ascii=False)
    return (
        f"<|im_start|>user\n终端排障 [{doc_id}]：检查 {svc} 配置与日志（预计 {n_err} 条错误），修正端口为 {port} 并校验。<|im_end|>\n"
        f"<|im_start|>assistant\n<think>先查看配置并统计日志报错。</think>\n{c1}<|im_end|>\n"
        f"<|im_start|>user\n<tool_response>\n{{\"exit_code\":1,\"stdout\":\"port_bad\\n{n_err}\",\"stderr\":\"port mismatch\"}}\n</tool_response><|im_end|>\n"
        f"<|im_start|>assistant\n<think>检测到端口错误，修正为 {port} 并重跑校验。</think>\n{c2}<|im_end|>\n"
        f"<|im_start|>user\n<tool_response>\n{{\"exit_code\":0,\"stdout\":\"VERIFY_OK {port}\",\"stderr\":\"\"}}\n</tool_response><|im_end|>\n"
        f"<|im_start|>assistant\n<think>最后计算配置摘要确认一致性。</think>\n{c3}<|im_end|>\n"
        f"<|im_start|>user\n<tool_response>\n{{\"exit_code\":0,\"stdout\":\"CHECK_OK_{svc}\",\"stderr\":\"\"}}\n</tool_response><|im_end|>\n"
        f"<|im_start|>assistant\n已完成 {svc} 端口修复至 {port}（原日志 {n_err} 条报错）。<kb_cite>dom_{svc}</kb_cite><|im_end|>"
    )


def _load_jsonl_texts(path: Path) -> list[str]:
    if not path.exists():
        return []
    out: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            txt = str(obj.get("text", "")).strip()
            if txt:
                out.append(txt)
        except json.JSONDecodeError:
            continue
    return out


def iter_shard_documents(
    *,
    shard_id: int,
    docs_per_shard: int,
    shared_base_ratio: float = 0.20,
    edition: str = "fast",
    bash_shard_jsonl: Path | None = None,
    seed_jsonl: Path | None = None,
    seed: int = 20260903,
) -> Iterator[dict[str, Any]]:
    """Stream deterministic documents for one shard: 20% shared anti-drift base + 80% strictly disjoint exclusive."""
    mix = EDITION_TOKEN_TARGETS[edition]["domain_mix"]
    p_logic = float(mix["bilingual_logic"])
    p_bash = p_logic + float(mix["bash_multiturn"])

    n_shared = int(round(docs_per_shard * shared_base_ratio))
    n_excl = max(1, docs_per_shard - n_shared)
    shared_seeds = _load_jsonl_texts(seed_jsonl) if seed_jsonl is not None else []
    bash_pool = _load_jsonl_texts(bash_shard_jsonl) if bash_shard_jsonl is not None else []

    # 1. 20% shared anti-drift anchor (identical seed across all 3 shards -> prevents DiLoCo branch drift)
    rng_shared = random.Random(seed + 17)
    for i in range(n_shared):
        doc_id = f"shared_{i:06d}"
        if shared_seeds and (i % 7 == 0):
            txt, dom = shared_seeds[i % len(shared_seeds)], "bash_multiturn"
        else:
            u = rng_shared.random()
            if u < p_logic:
                txt, dom = _gen_bilingual_logic_doc(rng_shared, doc_id), "bilingual_logic"
            elif u < p_bash:
                txt, dom = _gen_compact_bash_doc(rng_shared, doc_id), "bash_multiturn"
            else:
                txt, dom = _gen_ontology_cf_doc(rng_shared, doc_id), "ontology_cf"
        yield {"id": doc_id, "partition": "shared_base", "shard_id": shard_id, "domain": dom, "text": txt}

    # 2. 80% strictly shard-exclusive partition (disjoint seed & exclusive bash_synth shard file)
    rng_excl = random.Random(seed + 1_000_003 * (shard_id + 1))
    for i in range(n_excl):
        doc_id = f"s{shard_id}_excl_{i:06d}"
        u = rng_excl.random()
        if u < p_logic:
            txt, dom = _gen_bilingual_logic_doc(rng_excl, doc_id), "bilingual_logic"
        elif u < p_bash:
            if bash_pool and (i % 2 == 0):
                txt = bash_pool[(i // 2) % len(bash_pool)]
            else:
                txt = _gen_compact_bash_doc(rng_excl, doc_id)
            dom = "bash_multiturn"
        else:
            txt, dom = _gen_ontology_cf_doc(rng_excl, doc_id), "ontology_cf"
        yield {"id": doc_id, "partition": "exclusive", "shard_id": shard_id, "domain": dom, "text": txt}


def build_three_pretrain_shards(
    out_dir: Path | str,
    *,
    tokenizer_json: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "tokenizer" / "tokenizer.json",
    bash_synth_dir: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "bash_synth",
    seed_jsonl: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "opencoder_bash_seeds.jsonl",
    eval_dir: Path | str = REPO_ROOT / "eval_data",
    edition: str = "fast",
    num_shards: int = 3,
    docs_per_shard: int = 600,
    val_docs: int = 120,
    seed: int = 20260903,
) -> dict[str, Any]:
    """Stream-build 3 uint16 token shards + held-out val shard, audit 0% 13-gram leakage & exclusive disjointness."""
    t0 = time.monotonic()
    if edition not in EDITION_TOKEN_TARGETS:
        raise ValueError(f"Unknown edition {edition!r}")
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(tokenizer_json))
    eos_id = int(tok.token_to_id("<|endoftext|>") or 0)
    eval_idx = build_eval_ngram_index(eval_dir, n=13)

    shard_manifests: list[dict[str, Any]] = []
    excl_hash_sets: list[set[str]] = []
    all_audit_records: list[dict[str, Any]] = []
    sensitive_hits = 0

    for sid in range(int(num_shards)):
        bin_path = odir / f"shard_{sid}.bin"
        bash_p = Path(bash_synth_dir) / f"shard_{sid}.jsonl"
        tok_chunks: list[np.ndarray] = []
        excl_hashes: set[str] = set()
        dom_counts: dict[str, int] = {"bilingual_logic": 0, "bash_multiturn": 0, "ontology_cf": 0}
        part_counts = {"shared_base": 0, "exclusive": 0}

        for doc in iter_shard_documents(
            shard_id=sid, docs_per_shard=docs_per_shard, shared_base_ratio=0.20,
            edition=edition, bash_shard_jsonl=bash_p, seed_jsonl=Path(seed_jsonl), seed=seed,
        ):
            leaked, _ = has_residual_sensitive(doc["text"])
            if leaked:
                sensitive_hits += 1
                continue
            ids = tok.encode(doc["text"]).ids + [eos_id]
            tok_chunks.append(np.asarray(ids, dtype=np.uint16))
            dom_counts[doc["domain"]] = dom_counts.get(doc["domain"], 0) + 1
            part_counts[doc["partition"]] += 1
            if doc["partition"] == "exclusive":
                excl_hashes.add(hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()[:16])
            all_audit_records.append({"text": doc["text"]})

        arr = np.concatenate(tok_chunks) if tok_chunks else np.zeros((0,), dtype=np.uint16)
        arr.tofile(bin_path)
        excl_hash_sets.append(excl_hashes)
        shard_manifests.append({
            "shard_id": sid,
            "bin_path": str(bin_path.resolve()),
            "num_tokens": int(arr.size),
            "bytes": int(bin_path.stat().st_size),
            "sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest(),
            "partitions": part_counts,
            "shared_base_ratio_actual": round(part_counts["shared_base"] / max(1, sum(part_counts.values())), 4),
            "domain_counts": dom_counts,
        })

    # Held-out validation token shard (strictly disjoint seed from all 3 training shards)
    val_path = odir / "val.bin"
    val_chunks: list[np.ndarray] = []
    rng_val = random.Random(seed + 9_999_991)
    for i in range(int(val_docs)):
        doc_id = f"val_{i:05d}"
        if i % 3 == 0:
            vtxt = _gen_bilingual_logic_doc(rng_val, doc_id)
        elif i % 3 == 1:
            vtxt = _gen_compact_bash_doc(rng_val, doc_id)
        else:
            vtxt = _gen_ontology_cf_doc(rng_val, doc_id)
        val_chunks.append(np.asarray(tok.encode(vtxt).ids + [eos_id], dtype=np.uint16))
        all_audit_records.append({"text": vtxt})
    val_arr = np.concatenate(val_chunks) if val_chunks else np.zeros((0,), dtype=np.uint16)
    val_arr.tofile(val_path)

    # Cross-shard exclusive overlap audit (must be 0!)
    excl_overlap = 0
    for i in range(len(excl_hash_sets)):
        for j in range(i + 1, len(excl_hash_sets)):
            excl_overlap += len(excl_hash_sets[i] & excl_hash_sets[j])

    decontam = audit_corpus_decontamination(all_audit_records, eval_idx, text_key="text")
    spec = dict(EDITION_TOKEN_TARGETS[edition])
    manifest = {
        "ok": (excl_overlap == 0 and sensitive_hits == 0 and float(decontam["overlap_13gram_rate"]) == 0.0 and bool(decontam["zero_leakage"])),
        "edition_spec": spec,
        "num_shards": int(num_shards),
        "tokenizer_json": str(Path(tokenizer_json).resolve()),
        "vocab_size": int(tok.get_vocab_size()),
        "total_tokens_materialized": sum(s["num_tokens"] for s in shard_manifests),
        "val_bin_path": str(val_path.resolve()),
        "val_num_tokens": int(val_arr.size),
        "val_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
        "exclusive_cross_shard_overlap": excl_overlap,
        "sensitive_residual_count": sensitive_hits,
        "decontamination": decontam,
        "shards": shard_manifests,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (odir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 3-shard disjoint Core-v3 pretrain token pipeline.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v3" / "pretrain_shards"))
    ap.add_argument("--edition", choices=("fast", "main"), default="fast")
    ap.add_argument("--docs-per-shard", type=int, default=600)
    ap.add_argument("--val-docs", type=int, default=120)
    args = ap.parse_args()
    rep = build_three_pretrain_shards(args.out_dir, edition=args.edition, docs_per_shard=args.docs_per_shard, val_docs=args.val_docs)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
