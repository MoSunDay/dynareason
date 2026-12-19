"""Pure-functional quality filter, de-encyclopedizer, MinHash deduplicator, and eval 13-gram decontaminator (0 class)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----"),
    re.compile(r"\b(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{12,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9\-_\.=]{20,}"),
    re.compile(r"/root/llm-research-lab|/home/[a-z0-9_]+/\.ssh"),
)

_ENCYCLOPEDIA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(?:was born in|born on|died on|capital city of|population of|census of|is a municipality|is a village in|infobox|wikimedia|wikipedia)\b"),
    re.compile(r"(?:出生于|逝世于|的首都是|人口约为|行政区划|百科词条|维基百科|明星八卦|娱乐新闻|星座运势)"),
)

_HIGH_SIGNAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:<tool_call>|<tool_result>|<think>|<kb_cite>|exit_code|stderr|stdout|def |pub fn |pytest|git diff)"),
    re.compile(r"(?:如果|那么|否则|已知|推导|逻辑|排序|验证|排障|沙盒|命令|分片|路由|热重载|校验)"),
    re.compile(r"(?i)\b(?:therefore|hence|implies|assert|return|function|algorithm|verify|error|traceback|latency)\b"),
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")
_MINHASH_PRIME = (1 << 61) - 1
_MINHASH_COEFFS: tuple[tuple[int, int], ...] = tuple(
    (
        (int(hashlib.blake2b(f"a-{i}".encode(), digest_size=8).hexdigest(), 16) % (_MINHASH_PRIME - 1)) + 1,
        int(hashlib.blake2b(f"b-{i}".encode(), digest_size=8).hexdigest(), 16) % _MINHASH_PRIME,
    )
    for i in range(64)
)


def normalize_for_ngram(text: str) -> tuple[str, ...]:
    """Normalize text into lowercase alphanumeric words and single CJK characters."""
    return tuple(_TOKEN_RE.findall(text.lower()))


def extract_ngrams(tokens: Sequence[str], n: int = 13) -> set[tuple[str, ...]]:
    """Extract contiguous n-grams from normalized tokens."""
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def has_sensitive_leak(text: str) -> tuple[bool, str | None]:
    """Detect credentials, private keys, tokens, or restricted host paths."""
    for pat in _SECRET_PATTERNS:
        if pat.search(text):
            return True, pat.pattern[:48]
    return False, None


def score_text_quality(text: str, *, min_chars: int = 24) -> dict[str, Any]:
    """Compute structural quality diagnostics and pass/fail flag for a corpus text."""
    stripped = text.strip()
    n_chars = len(stripped)
    if n_chars < min_chars:
        return {"passed": False, "reason": "too_short", "chars": n_chars}

    printable = sum(1 for ch in stripped if ch.isprintable() or ch in "\n\t\r")
    printable_ratio = printable / max(1, n_chars)
    if printable_ratio < 0.96:
        return {"passed": False, "reason": "non_printable", "printable_ratio": round(printable_ratio, 4)}

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    uniq_line_ratio = len(set(lines)) / max(1, len(lines)) if len(lines) >= 6 else 1.0
    if len(lines) >= 6 and uniq_line_ratio < 0.45:
        return {"passed": False, "reason": "repetitive_lines", "uniq_line_ratio": round(uniq_line_ratio, 4)}

    toks = normalize_for_ngram(stripped)
    if len(toks) < 6:
        return {"passed": False, "reason": "low_token_count", "tokens": len(toks)}

    uniq_tok_ratio = len(set(toks)) / len(toks)
    if len(toks) >= 24 and uniq_tok_ratio < 0.15:
        return {"passed": False, "reason": "repetitive_tokens", "uniq_tok_ratio": round(uniq_tok_ratio, 4)}

    return {
        "passed": True,
        "reason": "ok",
        "chars": n_chars,
        "tokens": len(toks),
        "printable_ratio": round(printable_ratio, 4),
        "uniq_tok_ratio": round(uniq_tok_ratio, 4),
    }


def compute_encyclopedia_weight(text: str) -> float:
    """Downweight low-reasoning-density encyclopedia/trivia boilerplate; preserve logic/code/shell."""
    encyc_hits = sum(len(p.findall(text)) for p in _ENCYCLOPEDIA_PATTERNS)
    if encyc_hits == 0:
        return 1.0
    high_hits = sum(len(p.findall(text)) for p in _HIGH_SIGNAL_PATTERNS)
    if high_hits >= 3 and encyc_hits == 1:
        return 0.6
    if encyc_hits >= 2 and high_hits == 0:
        return 0.0
    return 0.1


def _shingle_hashes(text: str, k: int = 5) -> set[int]:
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    if len(compact) < k:
        return {int(hashlib.blake2b(compact.encode("utf-8"), digest_size=8).hexdigest(), 16) % _MINHASH_PRIME}
    return {
        int(hashlib.blake2b(compact[i : i + k].encode("utf-8"), digest_size=8).hexdigest(), 16) % _MINHASH_PRIME
        for i in range(len(compact) - k + 1)
    }


def compute_minhash_signature(text: str, *, k: int = 5) -> tuple[int, ...]:
    """Compute deterministic 64-hash MinHash signature over character k-shingles."""
    shingles = _shingle_hashes(text, k=k)
    sig: list[int] = []
    for a, b in _MINHASH_COEFFS:
        m = _MINHASH_PRIME
        for sh in shingles:
            v = (a * sh + b) % _MINHASH_PRIME
            if v < m:
                m = v
        sig.append(m)
    return tuple(sig)


def minhash_jaccard(sig_a: Sequence[int], sig_b: Sequence[int]) -> float:
    """Estimate Jaccard similarity from two equal-length MinHash signatures."""
    matches = sum(1 for x, y in zip(sig_a, sig_b) if x == y)
    return matches / max(1, len(sig_a))


def deduplicate_records_minhash(
    records: Sequence[Mapping[str, Any]],
    *,
    text_key: str = "text",
    jaccard_threshold: float = 0.80,
    num_bands: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pure-functional exact + MinHash LSH near-duplicate filter over record list."""
    rows_per_band = 64 // num_bands
    seen_exact: set[str] = set()
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    kept_sigs: list[tuple[int, ...]] = []
    kept: list[dict[str, Any]] = []
    exact_dups, near_dups = 0, 0

    for rec in records:
        txt = str(rec.get(text_key, ""))
        norm_key = hashlib.sha256(re.sub(r"\s+", " ", txt.strip().lower()).encode("utf-8")).hexdigest()
        if norm_key in seen_exact:
            exact_dups += 1
            continue

        sig = compute_minhash_signature(txt)
        candidates: set[int] = set()
        for bi in range(num_bands):
            bkey = (bi, sig[bi * rows_per_band : (bi + 1) * rows_per_band])
            if bkey in buckets:
                candidates.update(buckets[bkey])

        is_dup = any(minhash_jaccard(sig, kept_sigs[ci]) >= jaccard_threshold for ci in candidates)
        if is_dup:
            near_dups += 1
            continue

        seen_exact.add(norm_key)
        idx = len(kept_sigs)
        kept_sigs.append(sig)
        kept.append(dict(rec))
        for bi in range(num_bands):
            bkey = (bi, sig[bi * rows_per_band : (bi + 1) * rows_per_band])
            buckets.setdefault(bkey, []).append(idx)

    stats = {
        "input_count": len(records),
        "kept_count": len(kept),
        "exact_dups_removed": exact_dups,
        "near_dups_removed": near_dups,
    }
    return kept, stats


def build_eval_ngram_index(eval_dir: Path | str, *, n: int = 13) -> dict[str, Any]:
    """Index 13-grams and short normalized prompts across all frozen eval_data/*.jsonl suites."""
    edir = Path(eval_dir)
    ngrams: set[tuple[str, ...]] = set()
    short_prompts: set[str] = set()
    suite_counts: dict[str, int] = {}

    for jf in sorted(edir.glob("*.jsonl")):
        cnt = 0
        for line in jf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            cnt += 1
            fields = [str(item.get("prompt", "")), str(item.get("observed_stderr", ""))]
            for fld in fields:
                toks = normalize_for_ngram(fld)
                if len(toks) >= n:
                    ngrams.update(extract_ngrams(toks, n=n))
                elif len(toks) >= 6:
                    short_prompts.add(" ".join(toks))
        suite_counts[jf.stem] = cnt

    return {
        "n": int(n),
        "eval_dir": str(edir.resolve()),
        "suite_counts": suite_counts,
        "total_eval_items": sum(suite_counts.values()),
        "ngram_count": len(ngrams),
        "short_prompt_count": len(short_prompts),
        "ngrams": ngrams,
        "short_prompts": short_prompts,
    }


def is_contaminated_by_eval(text: str, eval_index: Mapping[str, Any]) -> tuple[bool, int]:
    """Check whether text shares any 13-gram or exact short eval prompt with eval_data/."""
    n = int(eval_index["n"])
    toks = normalize_for_ngram(text)
    eval_ngrams: set[tuple[str, ...]] = eval_index["ngrams"]
    hits = len(extract_ngrams(toks, n=n) & eval_ngrams)
    if hits > 0:
        return True, hits
    joined = " ".join(toks)
    for sp in eval_index["short_prompts"]:
        if sp in joined:
            return True, 1
    return False, 0


def audit_corpus_decontamination(
    records: Iterable[Mapping[str, Any]],
    eval_index: Mapping[str, Any],
    *,
    text_key: str = "text",
) -> dict[str, Any]:
    """Audit a record stream for 13-gram contamination against all frozen eval suites."""
    total, contaminated, total_hits = 0, 0, 0
    for rec in records:
        total += 1
        bad, hits = is_contaminated_by_eval(str(rec.get(text_key, "")), eval_index)
        if bad:
            contaminated += 1
            total_hits += hits
    rate = contaminated / max(1, total)
    return {
        "records_audited": total,
        "contaminated_records": contaminated,
        "overlap_13gram_hits": total_hits,
        "overlap_13gram_rate": round(rate, 8),
        "zero_leakage": contaminated == 0,
        "eval_suites": dict(eval_index["suite_counts"]),
    }


def run_filter_pipeline(
    records: Sequence[Mapping[str, Any]],
    *,
    eval_index: Mapping[str, Any],
    text_key: str = "text",
    min_encyc_weight: float = 0.25,
    jaccard_threshold: float = 0.80,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run full hygiene -> quality -> de-encyclopedization -> decontamination -> MinHash dedup pipeline."""
    stage1: list[dict[str, Any]] = []
    dropped = {"sensitive": 0, "quality": 0, "encyclopedia": 0, "contaminated": 0}

    for rec in records:
        txt = str(rec.get(text_key, ""))
        leaked, _ = has_sensitive_leak(txt)
        if leaked:
            dropped["sensitive"] += 1
            continue
        q = score_text_quality(txt)
        if not q["passed"]:
            dropped["quality"] += 1
            continue
        ew = compute_encyclopedia_weight(txt)
        if ew < min_encyc_weight:
            dropped["encyclopedia"] += 1
            continue
        contam, _ = is_contaminated_by_eval(txt, eval_index)
        if contam:
            dropped["contaminated"] += 1
            continue
        enriched = dict(rec)
        enriched["encyc_weight"] = ew
        stage1.append(enriched)

    deduped, dedup_stats = deduplicate_records_minhash(
        stage1, text_key=text_key, jaccard_threshold=jaccard_threshold
    )
    post_audit = audit_corpus_decontamination(deduped, eval_index, text_key=text_key)
    stats = {
        "input_records": len(records),
        "dropped": dropped,
        "dedup": dedup_stats,
        "output_records": len(deduped),
        "post_decontamination_audit": post_audit,
    }
    return deduped, stats
