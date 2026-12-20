#!/usr/bin/env python3
"""Pure-functional Stage-2 progressive multi-turn SFT corpus builder, assistant-only -100 masker, and leak auditor (0 class)."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from tokenizers import Tokenizer

from dynareason_v2.data_pipeline.bash_multiturn_factory import CORE_V3_BASH_SYS, synthesize_three_shards_parallel
from dynareason_v2.data_pipeline.filters import audit_corpus_decontamination, build_eval_ngram_index, is_contaminated_by_eval
from dynareason_v2.data_pipeline.long_horizon_synth import format_qwen35_multiturn_tool_chat
from dynareason_v2.data_pipeline.open_qwen_corpus import iter_parquet_texts
from dynareason_v2.data_pipeline.stage2_logic_cli_synth import (
    gen_bilingual_logic_sft_samples,
    gen_linux_cli_sft_samples,
    gen_multibug_sandbox_trajectories,
)
from dynareason_v2.data_pipeline.traj_sanitizer import has_residual_sensitive

REPO_ROOT = Path(__file__).resolve().parents[3]
_CHAT_SPAN_RE = re.compile(r"<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>", flags=re.S)


def encode_chatml_assistant_only_labels(
    text: str,
    tok: Tokenizer,
    *,
    max_len: int = 1536,
    vocab_size: int = 32768,
) -> dict[str, Any]:
    """Tokenize ChatML conversation with strict -100 masking on system, user, and all <tool_response> tokens."""
    input_ids: list[int] = []
    labels: list[int] = []
    nl_ids = [i % vocab_size for i in tok.encode("\n").ids]
    im_end_id = int(tok.token_to_id("<|im_end|>") or 2)
    assistant_turns = 0
    tool_resp_unmasked = 0

    for idx, m in enumerate(_CHAT_SPAN_RE.finditer(text)):
        role, body = m.group(1), m.group(2)
        if idx > 0 and nl_ids:
            input_ids.extend(nl_ids)
            labels.extend([-100] * len(nl_ids))
        hdr_ids = [i % vocab_size for i in tok.encode(f"<|im_start|>{role}\n").ids]
        body_ids = [i % vocab_size for i in tok.encode(body).ids]
        input_ids.extend(hdr_ids)
        labels.extend([-100] * len(hdr_ids))
        input_ids.extend(body_ids)
        input_ids.append(im_end_id)
        if role == "assistant":
            assistant_turns += 1
            labels.extend(body_ids)
            labels.append(im_end_id)
            if "<tool_response>" in body or "</tool_response>" in body:
                tool_resp_unmasked += len(body_ids)
        else:
            labels.extend([-100] * (len(body_ids) + 1))

    input_ids = input_ids[:max_len]
    labels = labels[:max_len]
    asst_toks = sum(1 for x in labels if x != -100)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "assistant_turns": assistant_turns,
        "assistant_tokens": asst_toks,
        "masked_tokens": len(labels) - asst_toks,
        "tool_response_unmasked_tokens": tool_resp_unmasked,
    }


def _extract_seed_turns(seed_obj: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]], str]:
    msgs = seed_obj.get("messages", [])
    user_prompt = ""
    turns: list[dict[str, Any]] = []
    pending_cmds: list[str] = []
    final_ans = ""
    for msg in msgs:
        role = str(msg.get("role", ""))
        if role == "user" and not user_prompt:
            user_prompt = str(msg.get("content", "")).strip()[:600]
        elif role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                for tc in tcs:
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        args = {}
                    cmd = str(args.get("command") or args.get("cmd") or "").strip()
                    if cmd:
                        pending_cmds.append(cmd[:400])
            else:
                txt = str(msg.get("content", "")).strip()
                if txt:
                    final_ans = txt[:400]
        elif role == "tool" and pending_cmds:
            cmd = pending_cmds.pop(0)
            out_txt = str(msg.get("content", "")).strip()
            rc_m = re.search(r"\brc=(\d+)\b", out_txt)
            ec = int(rc_m.group(1)) if rc_m else (1 if ("error" in out_txt.lower()[:120] and "ok" not in out_txt.lower()[:120]) else 0)
            turns.append({"command": cmd, "exit_code": ec, "stdout": out_txt[:700], "stderr": ""})
    if not final_ans:
        final_ans = "Completed multi-step terminal inspection and verification."
    return user_prompt or "Complete the requested Linux terminal workflow.", turns, final_ans


def convert_opencoder_seeds_progressive(seeds_jsonl: Path) -> list[dict[str, Any]]:
    """Convert 08-2 sanitized OpenCoder trajectories into progressive 3/6/10/15-turn run_shell ChatML."""
    if not seeds_jsonl.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in seeds_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        user_p, turns, final_ans = _extract_seed_turns(obj)
        if len(turns) < 3:
            continue
        for k in (3, 6, 10, min(15, len(turns))):
            if len(turns) < k:
                continue
            sub_turns = turns[:k]
            chat = format_qwen35_multiturn_tool_chat(
                system=CORE_V3_BASH_SYS,
                user=user_p,
                turns=sub_turns,
                final_answer=final_ans if k == len(turns) else f"Finished initial {k} verification steps cleanly.",
            )
            leaked, _ = has_residual_sensitive(chat["text"])
            if leaked:
                continue
            out.append({
                "id": f"s2_oc_{obj['id']}_k{k}",
                "source": "opencoder_real_08_2",
                "category": "real_multiturn_opencoder",
                "num_turns": k,
                "text": chat["text"],
            })
    return out


def _unroll_progressive_slices(rec: Mapping[str, Any]) -> list[dict[str, Any]]:
    turns = rec.get("turns") or []
    res = [{
        "id": str(rec["id"]),
        "source": "bash_factory_09_2",
        "category": str(rec.get("template", "bash_multi")),
        "num_turns": int(rec.get("num_tool_calls", len(turns))),
        "text": str(rec["text"]),
    }]
    if len(turns) >= 7:
        mid = len(turns) // 2
        if mid >= 3:
            chat = format_qwen35_multiturn_tool_chat(
                system=CORE_V3_BASH_SYS,
                user=f"Run initial {mid}-step diagnostic inspection for scenario {rec.get('template', 'ops')}.",
                turns=turns[:mid],
                final_answer=f"Completed {mid} diagnostic steps; ready for remediation.",
            )
            res.append({
                "id": f"{rec['id']}_unroll_{mid}",
                "source": "bash_factory_09_2_unroll",
                "category": str(rec.get("template", "bash_multi")),
                "num_turns": mid,
                "text": chat["text"],
            })
    return res


def _sample_qwen_replay(raw_parquet_dir: Path, count: int, seed: int) -> list[dict[str, Any]]:
    specs = (
        ("nebius__Qwen3-235B-Instruct-Infinity-Instruct-0625", "conversation_list"),
        ("Magpie-Align__Magpie-Qwen2-Pro-200K-Chinese", "inst_resp"),
        ("Magpie-Align__Magpie-Qwen2.5-Pro-300K-Filtered", "inst_resp"),
    )
    rng = random.Random(seed)
    per = max(1, count // len(specs))
    out: list[dict[str, Any]] = []
    for name, fmt in specs:
        pdir = raw_parquet_dir / name
        files = sorted(pdir.rglob("*.parquet")) if pdir.exists() else []
        if not files:
            continue
        got = 0
        for idx, txt in enumerate(iter_parquet_texts(files[:1], fmt, max_chars=2400)):
            if idx % 19 != (seed % 19):
                continue
            if "<|im_start|>assistant\n" not in txt or "<tool_response>" in txt:
                continue
            leaked, _ = has_residual_sensitive(txt)
            if leaked:
                continue
            out.append({
                "id": f"s2_replay_{name}_{got:04d}",
                "source": f"qwen_replay_{name}",
                "category": "general_bilingual_replay",
                "num_turns": 1,
                "text": txt,
            })
            got += 1
            if got >= per:
                break
    rng.shuffle(out)
    return out[:count]


def _passes_decontam(text: str, eval_idx: Mapping[str, Any], n: int = 13) -> bool:
    _ = n
    if "<tool_response>" in "".join(m.group(2) for m in _CHAT_SPAN_RE.finditer(text) if m.group(1) == "assistant"):
        return False
    leaked, _ = has_residual_sensitive(text)
    if leaked:
        return False
    bad, _ = is_contaminated_by_eval(text, eval_idx)
    return not bad


def build_stage2_sft_shards(
    *,
    out_dir: Path,
    eval_dir: Path = REPO_ROOT / "eval_data",
    seeds_jsonl: Path = REPO_ROOT / "artifacts/core_v3/opencoder_bash_seeds.jsonl",
    raw_parquet_dir: Path = REPO_ROOT / "artifacts/core_v3/raw_parquets",
    tokenizer_json: Path = REPO_ROOT / "artifacts/core_v3/open_qwen_shards/tokenizer.json",
    per_shard_bash_09_2: int = 105,
    per_shard_multibug: int = 120,
    per_shard_cli: int = 500,
    per_shard_logic: int = 800,
    replay_total: int = 600,
    seed: int = 20261002,
) -> dict[str, Any]:
    """Build 3 disjoint Stage-2 SFT shards + val shard with 0.0% 13-gram eval leak and strict assistant masking."""
    t0 = time.monotonic()
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    eval_idx = build_eval_ngram_index(eval_dir, n=13)
    tok = Tokenizer.from_file(str(tokenizer_json))

    bash_tmp = odir / "_bash_09_2_raw"
    b_rep = synthesize_three_shards_parallel(bash_tmp, per_shard_count=per_shard_bash_09_2, num_shards=3, seed=seed + 11, eval_dir=eval_dir)
    oc_seeds = convert_opencoder_seeds_progressive(seeds_jsonl)
    replay_all = _sample_qwen_replay(raw_parquet_dir, replay_total, seed=seed + 29)

    shards: list[list[dict[str, Any]]] = [[], [], []]
    val_rows: list[dict[str, Any]] = []
    dropped_leak = 0

    for sid in range(3):
        rng = random.Random(seed + sid * 10_007)
        raw_s: list[dict[str, Any]] = []
        for line in (bash_tmp / f"shard_{sid}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("valid"):
                    raw_s.extend(_unroll_progressive_slices(rec))
        raw_s.extend(gen_multibug_sandbox_trajectories(sid, per_shard_multibug, seed=seed + 41))
        raw_s.extend(gen_linux_cli_sft_samples(rng, per_shard_cli, shard_id=sid))
        raw_s.extend(gen_bilingual_logic_sft_samples(rng, per_shard_logic, shard_id=sid))
        raw_s.extend([r for i, r in enumerate(oc_seeds) if i % 3 == sid])
        raw_s.extend([r for i, r in enumerate(replay_all) if i % 3 == sid])
        rng.shuffle(raw_s)

        for r in raw_s:
            if not _passes_decontam(r["text"], eval_idx, n=13):
                dropped_leak += 1
                continue
            if len(val_rows) < 180 and (hash(r["id"]) % 29 == 0):
                val_rows.append(r)
            else:
                shards[sid].append(r)

    all_written: list[dict[str, Any]] = []
    shard_stats: list[dict[str, Any]] = []
    mask_tool_leak = 0
    for sid in range(3):
        sp = odir / f"shard_{sid}.jsonl"
        with sp.open("w", encoding="utf-8") as fh:
            for r in shards[sid]:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                all_written.append(r)
        for sample in shards[sid][:40]:
            enc = encode_chatml_assistant_only_labels(sample["text"], tok, max_len=1536)
            mask_tool_leak += int(enc["tool_response_unmasked_tokens"])
        shard_stats.append({
            "shard_id": sid,
            "path": str(sp),
            "count": len(shards[sid]),
            "sha256": hashlib.sha256(sp.read_bytes()).hexdigest()[:16],
        })

    val_p = odir / "val.jsonl"
    with val_p.open("w", encoding="utf-8") as fh:
        for r in val_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            all_written.append(r)

    decontam = audit_corpus_decontamination(all_written, eval_idx, text_key="text")
    by_source: dict[str, int] = {}
    for r in all_written:
        s = str(r["source"])
        by_source[s] = by_source.get(s, 0) + 1

    manifest = {
        "ok": bool(decontam["zero_leakage"]) and float(decontam["overlap_13gram_rate"]) == 0.0 and mask_tool_leak == 0 and b_rep["ok"],
        "total_records": len(all_written),
        "train_records": sum(len(s) for s in shards),
        "val_records": len(val_rows),
        "dropped_leak_or_sensitive": dropped_leak,
        "mask_tool_response_unmasked_tokens": mask_tool_leak,
        "decontamination": decontam,
        "bash_09_2_sandbox_pass_rate": b_rep["sandbox_pass_rate"],
        "by_source": by_source,
        "shards": shard_stats,
        "val_path": str(val_p),
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (odir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build 3-shard Stage-2 SFT corpus with strict decontamination and masking.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts/core_v3/stage2_sft_shards")
    args = ap.parse_args(argv)
    rep = build_stage2_sft_shards(out_dir=args.out_dir)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
