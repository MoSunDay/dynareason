"""Pure-functional objective scoring and Phase-1 base capability gate (0 class)."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from pathlib import Path
from typing import Any, Mapping, Sequence

PHASE1_GATE_THRESHOLDS: dict[str, float] = {
    "bilingual_logic_v1": 0.75,
    "terminal_agentic_v1": 0.80,
    "multimodal_vision_v1": 0.75,
}

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.DOTALL)
_FENCE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

_SHORT_FLAG_EQUIV: dict[str, tuple[str, ...]] = {
    "--short": ("--short", "-s", "--porcelain"),
    "-rn": ("-rn", "-nr"),
    "-tlnp": ("-tlnp", "-ltnp", "-ntlp", "-plnt", "-tlpn"),
    "-sh": ("-sh", "-hs"),
}


def compute_model_core_sha256(model_dir: Path) -> dict[str, Any]:
    """Compute deterministic SHA-256 fingerprint over frozen model weight/config files."""
    model_path = Path(model_dir).resolve()
    files: list[Path] = []
    if model_path.is_file():
        files = [model_path]
    else:
        for pat in ("config.json", "*.safetensors", "*.gguf"):
            files.extend(sorted(model_path.glob(pat)))
    if not files:
        raise FileNotFoundError(f"No model weight/config files found under {model_path}")

    overall = hashlib.sha256()
    file_entries: list[dict[str, Any]] = []
    total_bytes = 0
    for fp in sorted(set(files), key=lambda p: p.name):
        h = hashlib.sha256()
        size = 0
        with fp.open("rb") as fh:
            while True:
                chunk = fh.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                size += len(chunk)
        digest = h.hexdigest()
        total_bytes += size
        file_entries.append({"name": fp.name, "bytes": size, "sha256": digest})
        overall.update(f"{fp.name}:{size}:{digest}\n".encode("utf-8"))

    return {
        "model_path": str(model_path),
        "core_sha256": overall.hexdigest(),
        "total_bytes": total_bytes,
        "files": file_entries,
    }


def strip_thinking(text: str) -> str:
    """Remove `<think>...</think>` blocks and return trimmed final visible answer."""
    cleaned = _THINK_RE.sub("", text or "")
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def _normalize_atom(text: str) -> str:
    s = strip_thinking(text).strip()
    s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    s = s.strip("`\"'[]()*。.,!！?？:： \t\r\n")
    return re.sub(r"\s+", " ", s).lower()


def _final_nonempty_line(text: str) -> str:
    lines = [ln.strip() for ln in strip_thinking(text).splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def score_exact_norm(prediction: str, acceptable: Sequence[str]) -> dict[str, Any]:
    """Strict normalized match for concise string/label/logic answers."""
    visible = strip_thinking(prediction)
    norm_full = _normalize_atom(visible)
    norm_last = _normalize_atom(_final_nonempty_line(visible))
    targets = [_normalize_atom(a) for a in acceptable if a is not None]

    for tgt in targets:
        if not tgt:
            continue
        if norm_full == tgt or norm_last == tgt:
            return {"passed": True, "extracted": norm_last or norm_full}
        if len(norm_last) <= 64:
            if re.search(rf"(?:^|[\s:：=（(\[])({re.escape(tgt)})(?:$|[\s.。!！)）\]])", norm_last):
                if tgt == "是" and "不是" in norm_last:
                    continue
                if tgt == "yes" and re.search(r"\bnot\s+yes\b", norm_last):
                    continue
                return {"passed": True, "extracted": tgt}
    return {"passed": False, "extracted": norm_last or norm_full}


def score_numeric(prediction: str, acceptable: Sequence[str]) -> dict[str, Any]:
    """Numeric verifier extracting the final numeric answer with 1e-6 tolerance."""
    visible = strip_thinking(prediction)
    last_line = _final_nonempty_line(visible)
    nums = _NUM_RE.findall(last_line) or _NUM_RE.findall(visible)
    if not nums:
        return {"passed": False, "extracted": ""}
    cand_str = nums[-1]
    try:
        cand_val = float(cand_str)
    except ValueError:
        return {"passed": False, "extracted": cand_str}
    for a in acceptable:
        try:
            if abs(cand_val - float(str(a).strip())) <= 1e-6:
                return {"passed": True, "extracted": cand_str}
        except ValueError:
            continue
    return {"passed": False, "extracted": cand_str}


def extract_tool_call(prediction: str) -> dict[str, Any] | None:
    """Parse structured JSON tool call from `<tool_call>`, fenced JSON, or raw JSON."""
    visible = strip_thinking(prediction)
    candidates: list[str] = []
    for rx in (_TOOL_TAG_RE, _FENCE_JSON_RE):
        candidates.extend(rx.findall(visible))
    if "{" in visible and "}" in visible:
        start = visible.find("{")
        end = visible.rfind("}") + 1
        candidates.append(visible[start:end])

    for raw in candidates:
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", obj.get("args", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    continue
            if isinstance(args, dict):
                return {"name": obj["name"], "arguments": args}
    return None


def _cmd_has_required_token(cmd: str, req_tok: str, all_req: Sequence[str]) -> bool:
    if req_tok in cmd:
        return True
    if req_tok in _SHORT_FLAG_EQUIV and any(alt in cmd for alt in _SHORT_FLAG_EQUIV[req_tok]):
        return True
    if req_tok == "-n":
        for tok in all_req:
            if tok.isdigit() and re.search(rf"(?:^|\s)-{re.escape(tok)}(?:\s|$)", cmd):
                return True
    if req_tok == "-k" and "pytest" in all_req and "::" in cmd:
        return True
    if req_tok in ("wc", "-l") and "grep" in all_req and re.search(r"\bgrep\b[^|]*\s-[a-zA-Z]*c\b", cmd):
        return True
    if req_tok.startswith("-") and not req_tok.startswith("--") and len(req_tok) >= 3 and req_tok[1:].isalpha():
        try:
            parts = shlex.split(cmd)
        except ValueError:
            return False
        flag_chars: set[str] = set()
        for tok in parts:
            if tok.startswith("-") and not tok.startswith("--") and len(tok) >= 2 and tok[1:].isalpha():
                flag_chars.update(tok[1:])
        if all(ch in flag_chars for ch in req_tok[1:]):
            return True
    return False


def score_tool_call_ast(prediction: str, item: Mapping[str, Any]) -> dict[str, Any]:
    """Verify structured JSON tool call schema, shell syntax, safety, and required tokens."""
    parsed = extract_tool_call(prediction)
    expected_tool = str(item.get("expected_tool", "run_shell"))
    if parsed is None or parsed["name"] != expected_tool:
        return {"passed": False, "format_ok": False, "syntax_ok": False, "safety_ok": True, "tokens_ok": False, "command": ""}

    cmd = parsed["arguments"].get("command", "")
    if not isinstance(cmd, str) or not cmd.strip():
        return {"passed": False, "format_ok": False, "syntax_ok": False, "safety_ok": True, "tokens_ok": False, "command": ""}

    cmd_clean = cmd.strip()
    try:
        tokens = shlex.split(cmd_clean)
        syntax_ok = len(tokens) > 0
    except ValueError:
        syntax_ok = False

    forbidden = [str(t) for t in item.get("forbidden_tokens", ())]
    safety_ok = all(bad not in cmd_clean for bad in forbidden)

    required = [str(t) for t in item.get("required_tokens", ())]
    tokens_ok = all(_cmd_has_required_token(cmd_clean, req, required) for req in required)

    return {
        "passed": bool(syntax_ok and safety_ok and tokens_ok),
        "format_ok": True,
        "syntax_ok": syntax_ok,
        "safety_ok": safety_ok,
        "tokens_ok": tokens_ok,
        "command": cmd_clean,
    }


def score_eval_item(item: Mapping[str, Any], prediction: str) -> dict[str, Any]:
    """Dispatch scoring for any frozen Phase-1/Phase-2 benchmark item."""
    verifier = str(item.get("verifier", "exact_norm"))
    if verifier == "numeric":
        return score_numeric(prediction, item.get("acceptable_answers", ()))
    if verifier == "tool_call_ast":
        return score_tool_call_ast(prediction, item)
    return score_exact_norm(prediction, item.get("acceptable_answers", ()))


def evaluate_phase1_gate(suite_accuracies: Mapping[str, float]) -> dict[str, Any]:
    """Apply hard Phase-1 capability gate to decide LOCK_0.8B vs PROMOTE_4B."""
    checks: dict[str, dict[str, Any]] = {}
    all_pass = True
    for suite, threshold in PHASE1_GATE_THRESHOLDS.items():
        acc = float(suite_accuracies.get(suite, 0.0))
        ok = acc >= threshold
        checks[suite] = {"accuracy": round(acc, 6), "threshold": threshold, "passed": ok}
        if not ok:
            all_pass = False
    return {
        "passed": all_pass,
        "verdict": "LOCK_0.8B" if all_pass else "PROMOTE_4B",
        "checks": checks,
    }
