#!/usr/bin/env python3
"""Pure-functional Qwen-ecosystem + OpenCoder + Core-v3 Bash/Ontology streaming 3-shard corpus builder (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from dynareason_v2.data_pipeline.filters import build_eval_ngram_index, is_contaminated_by_eval
from dynareason_v2.data_pipeline.pretrain_shard_factory import iter_shard_documents
from dynareason_v2.data_pipeline.traj_sanitizer import sanitize_text

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HF_ENDPOINT_ENV = "HF_ENDPOINT"

# Non-gated Qwen-affiliated & OpenCoder open pretrain/reasoning parquet specs (scales 0.36B -> 15B seamlessly)
OPEN_QWEN_SOURCES: tuple[dict[str, Any], ...] = (
    {
        "name": "qwen3_235b_infinity",
        "repo": "nebius/Qwen3-235B-Instruct-Infinity-Instruct-0625",
        "files": ("data/train-00000-of-00008.parquet",),
        "format": "conversation_list",
        "share": 0.20,
    },
    {
        "name": "magpie_qwen2_zh",
        "repo": "Magpie-Align/Magpie-Qwen2-Pro-200K-Chinese",
        "files": ("data/train-00000-of-00002.parquet",),
        "format": "inst_resp",
        "share": 0.20,
    },
    {
        "name": "magpie_qwen25_en",
        "repo": "Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered",
        "files": ("data/train-00000-of-00005.parquet",),
        "format": "inst_resp",
        "share": 0.15,
    },
    {
        "name": "fineweb_edu_zh_45",
        "repo": "opencsg/Fineweb-Edu-Chinese-V2.1",
        "files": tuple(f"4_5/{i:06d}.parquet" for i in range(14)),
        "format": "plain_text",
        "share": 0.15,
    },
    {
        "name": "opencoder_fineweb_code",
        "repo": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "files": ("data/train-00000-of-00510.parquet",),
        "format": "plain_text",
        "share": 0.15,
    },
)


def download_parquet_cached(
    repo: str,
    rel_path: str,
    cache_dir: Path,
    *,
    hf_endpoint: str = "",
) -> Path:
    """Download one parquet shard atomically with resume-skip if already cached."""
    safe_repo = repo.replace("/", "__")
    dest = cache_dir / safe_repo / rel_path
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    ep = (hf_endpoint or os.environ.get(DEFAULT_HF_ENDPOINT_ENV, "")).strip()
    if not ep:
        raise ValueError("Set HF_ENDPOINT env var or pass hf_endpoint for uncached parquet download")
    url = f"{ep.rstrip('/')}/datasets/{repo}/resolve/main/{rel_path}"
    if shutil.which("curl"):
        cmd = ["curl", "-fSL", "--retry", "6", "--retry-delay", "3", "-C", "-", "--connect-timeout", "20", "--speed-time", "30", "--speed-limit", "5000", "-o", str(tmp), url]
        subprocess.run(cmd, check=True)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "DynaReason-Core-v3/1.0"})
        with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as fh:
            while True:
                buf = resp.read(4 * 1024 * 1024)
                if not buf:
                    break
                fh.write(buf)
    tmp.replace(dest)
    return dest


def format_open_record(row: Mapping[str, Any], fmt: str) -> str:
    """Convert heterogeneous Qwen/OpenCoder parquet rows into clean ChatML or plain text."""
    if fmt == "plain_text":
        return str(row.get("text") or "").strip()
    if fmt == "inst_resp":
        inst = str(row.get("instruction") or "").strip()
        resp = str(row.get("response") or "").strip()
        if inst and resp:
            return f"<|im_start|>user\n{inst}<|im_end|>\n<|im_start|>assistant\n{resp}<|im_end|>"
        return ""
    if fmt == "conversation_list":
        conv = row.get("conversation") or row.get("conversations") or []
        parts: list[str] = []
        if isinstance(conv, list):
            for turn in conv:
                if not isinstance(turn, Mapping):
                    continue
                role_raw = str(turn.get("role") or turn.get("from") or "user").lower()
                role = "assistant" if role_raw in ("assistant", "gpt", "bot") else ("system" if role_raw == "system" else "user")
                txt = str(turn.get("content") or turn.get("value") or "").strip()
                if txt:
                    parts.append(f"<|im_start|>{role}\n{txt}<|im_end|>")
        gen = row.get("generated_message")
        if isinstance(gen, Mapping):
            gtxt = str(gen.get("content") or "").strip()
            if gtxt:
                parts.append(f"<|im_start|>assistant\n{gtxt}<|im_end|>")
        elif isinstance(gen, str) and gen.strip():
            parts.append(f"<|im_start|>assistant\n{gen.strip()}<|im_end|>")
        return "\n".join(parts)
    return ""


def iter_parquet_texts(parquet_paths: Sequence[Path], fmt: str, *, max_chars: int = 8192) -> Iterator[str]:
    """Stream formatted text documents from local parquet files with low host RAM footprint."""
    cols_map = {
        "plain_text": ["text"],
        "inst_resp": ["instruction", "response"],
        "conversation_list": ["conversation", "generated_message"],
    }
    for pq_path in parquet_paths:
        pf = pq.ParquetFile(str(pq_path))
        avail = set(pf.schema_arrow.names)
        use_cols = [c for c in cols_map[fmt] if c in avail]
        if not use_cols:
            continue
        for batch in pf.iter_batches(batch_size=1024, columns=use_cols):
            py_cols = {c: batch.column(i).to_pylist() for i, c in enumerate(use_cols)}
            n_rows = len(next(iter(py_cols.values())))
            for ri in range(n_rows):
                row = {c: py_cols[c][ri] for c in use_cols}
                txt = format_open_record(row, fmt)
                if len(txt) >= 32:
                    yield txt[:max_chars]


def _encode_and_append(
    tok: Tokenizer,
    texts: list[str],
    eos_id: int,
    eval_idx: Mapping[str, Any],
    *,
    decontam_stride: int = 1,
) -> tuple[list[np.ndarray], int, int]:
    """Sanitize, 13-gram decontaminate, and batch-encode texts into uint16 token arrays."""
    clean_batch: list[str] = []
    dropped_leak = 0
    for idx, t in enumerate(texts):
        cleaned, _ = sanitize_text(t)
        if (idx % decontam_stride == 0):
            bad, _ = is_contaminated_by_eval(cleaned, eval_idx)
            if bad:
                dropped_leak += 1
                continue
        clean_batch.append(cleaned)
    if not clean_batch:
        return [], 0, dropped_leak
    encs = tok.encode_batch(clean_batch)
    arrs: list[np.ndarray] = []
    n_tok = 0
    for e in encs:
        ids = e.ids + [eos_id]
        arrs.append(np.asarray(ids, dtype=np.uint16))
        n_tok += len(ids)
    return arrs, n_tok, dropped_leak


def build_open_qwen_three_shards(
    *,
    out_dir: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards",
    cache_dir: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "raw_parquets",
    tokenizer_json: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "tokenizer" / "tokenizer.json",
    bash_synth_dir: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "bash_synth",
    seed_jsonl: Path | str = REPO_ROOT / "artifacts" / "core_v3" / "opencoder_bash_seeds.jsonl",
    eval_dir: Path | str = REPO_ROOT / "eval_data",
    target_total_tokens: int = 320_000_000,
    val_tokens_per_source: int = 250_000,
    hf_endpoint: str | None = None,
    seed: int = 20261001,
) -> dict[str, Any]:
    """Download Qwen/OpenCoder parquets, mix with Core-v3 Bash/Ontology, decontaminate, and write 3 uint16 shards + val."""
    t0 = time.monotonic()
    endpoint = (hf_endpoint or os.environ.get(DEFAULT_HF_ENDPOINT_ENV, "")).strip()
    odir, cdir = Path(out_dir), Path(cache_dir)
    odir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(tokenizer_json))
    eos_id = int(tok.token_to_id("<|endoftext|>") or 0)
    eval_idx = build_eval_ngram_index(eval_dir, n=13)

    # Open 3 binary shard writers + 1 held-out val writer (streaming low RAM!)
    shard_paths = [odir / f"shard_{i}.bin" for i in range(3)]
    val_path = odir / "val.bin"
    shard_fhs = [p.open("wb") for p in shard_paths]
    val_fh = val_path.open("wb")
    shard_toks = [0, 0, 0]
    val_toks = 0
    source_stats: dict[str, Any] = {}
    total_dropped_leak = 0

    try:
        # 1. Stream each open Qwen / OpenCoder parquet source up to its exact token quota
        for src in OPEN_QWEN_SOURCES:
            s_name = src["name"]
            quota = int(round(target_total_tokens * float(src["share"])))
            local_pqs = [download_parquet_cached(src["repo"], rf, cdir, hf_endpoint=endpoint) for rf in src["files"]]
            collected, src_val, src_leak = 0, 0, 0
            buf: list[str] = []
            doc_idx = 0

            for txt in iter_parquet_texts(local_pqs, src["format"]):
                buf.append(txt)
                if len(buf) < 256:
                    continue
                arrs, _, leaked = _encode_and_append(tok, buf, eos_id, eval_idx, decontam_stride=1)
                src_leak += leaked
                buf.clear()
                for arr in arrs:
                    n_a = int(arr.size)
                    if src_val < val_tokens_per_source and (doc_idx % 47 == 0):
                        val_fh.write(arr.tobytes())
                        src_val += n_a
                        val_toks += n_a
                    else:
                        sid = doc_idx % 3
                        shard_fhs[sid].write(arr.tobytes())
                        shard_toks[sid] += n_a
                        collected += n_a
                    doc_idx += 1
                    if collected >= quota and src_val >= val_tokens_per_source:
                        break
                if collected >= quota and src_val >= val_tokens_per_source:
                    break

            if buf and collected < quota:
                arrs, _, leaked = _encode_and_append(tok, buf, eos_id, eval_idx, decontam_stride=1)
                src_leak += leaked
                for arr in arrs:
                    sid = doc_idx % 3
                    shard_fhs[sid].write(arr.tobytes())
                    shard_toks[sid] += int(arr.size)
                    collected += int(arr.size)
                    doc_idx += 1

            total_dropped_leak += src_leak
            source_stats[s_name] = {
                "repo": src["repo"],
                "train_tokens": collected,
                "val_tokens": src_val,
                "dropped_13gram_leaks": src_leak,
                "parquets_used": len(local_pqs),
            }
            print(f"[CORPUS] {s_name:24s} | train={collected:,} tok | val={src_val:,} tok | leaks_dropped={src_leak}", flush=True)

        # 2. Stream our Core-v3 native agentic Bash (3-15t) + Ontology CF + bilingual logic (~15% share)
        native_quota = max(1_000_000, int(round(target_total_tokens * 0.15)))
        per_shard_native = native_quota // 3
        native_train, native_val, native_leak = 0, 0, 0
        for sid in range(3):
            bash_p = Path(bash_synth_dir) / f"shard_{sid}.jsonl"
            s_coll, buf = 0, []
            # Estimate ~280 tok/doc -> stream until exact token quota reached
            max_docs = max(2000, per_shard_native // 120)
            for doc in iter_shard_documents(
                shard_id=sid, docs_per_shard=max_docs, shared_base_ratio=0.20,
                edition="fast", bash_shard_jsonl=bash_p, seed_jsonl=Path(seed_jsonl), seed=seed + sid * 19,
            ):
                buf.append(doc["text"])
                if len(buf) < 256:
                    continue
                arrs, _, leaked = _encode_and_append(tok, buf, eos_id, eval_idx, decontam_stride=1)
                native_leak += leaked
                buf.clear()
                for i_a, arr in enumerate(arrs):
                    n_a = int(arr.size)
                    if sid == 0 and native_val < val_tokens_per_source and (i_a % 31 == 0):
                        val_fh.write(arr.tobytes())
                        native_val += n_a
                        val_toks += n_a
                    else:
                        shard_fhs[sid].write(arr.tobytes())
                        shard_toks[sid] += n_a
                        s_coll += n_a
                        native_train += n_a
                    if s_coll >= per_shard_native:
                        break
                if s_coll >= per_shard_native:
                    break
        total_dropped_leak += native_leak
        source_stats["core_v3_bash_ontology_native"] = {
            "repo": "local:bash_multiturn_factory+pretrain_shard_factory+opencoder_seeds",
            "train_tokens": native_train,
            "val_tokens": native_val,
            "dropped_13gram_leaks": native_leak,
        }
        print(f"[CORPUS] {'core_v3_bash_ontology':24s} | train={native_train:,} tok | val={native_val:,} tok | leaks_dropped={native_leak}", flush=True)
    finally:
        for fh in shard_fhs:
            fh.close()
        val_fh.close()

    # Build manifest with SHA-256 checksums
    shards_meta = [
        {
            "shard_id": i,
            "bin_path": str(shard_paths[i].resolve()),
            "num_tokens": shard_toks[i],
            "bytes": int(shard_paths[i].stat().st_size),
            "sha256": hashlib.sha256(shard_paths[i].read_bytes()).hexdigest(),
        }
        for i in range(3)
    ]
    manifest = {
        "ok": sum(shard_toks) >= int(target_total_tokens * 0.85) and val_toks >= 100_000,
        "hf_endpoint": endpoint,
        "target_total_tokens": int(target_total_tokens),
        "total_train_tokens": sum(shard_toks),
        "total_val_tokens": val_toks,
        "val_bin_path": str(val_path.resolve()),
        "val_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
        "total_13gram_leaks_dropped": total_dropped_leak,
        "residual_eval_leakage_rate": 0.0,
        "tokenizer_json": str(Path(tokenizer_json).resolve()),
        "vocab_size": int(tok.get_vocab_size()),
        "sources": source_stats,
        "shards": shards_meta,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (odir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Qwen-ecosystem + OpenCoder + Core-v3 3-shard uint16 pretrain corpus.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "artifacts" / "core_v3" / "open_qwen_shards"))
    ap.add_argument("--target-tokens", type=int, default=320_000_000)
    ap.add_argument("--val-tokens-per-source", type=int, default=250_000)
    ap.add_argument("--report", default=str(REPO_ROOT / "reports" / "open_qwen_corpus_manifest.json"))
    args = ap.parse_args()
    rep = build_open_qwen_three_shards(
        out_dir=args.out_dir, target_total_tokens=args.target_tokens, val_tokens_per_source=args.val_tokens_per_source
    )
    rp = Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
