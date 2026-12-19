"""Pure-functional PII, credential, private IP, and host-path scrubber with zero-residual audit (0 class)."""

from __future__ import annotations

import re

from dynareason_v2.data_pipeline.filters import has_sensitive_leak

_SCRUB_RULES: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]+PRIVATE KEY-----"), "<REDACTED_PRIVATE_KEY>"),
    ("ssh_pubkey", re.compile(r"\bssh-(?:rsa|ed25519|ecdsa)\s+[A-Za-z0-9+/=]{20,}(?:\s+\S+)?"), "<REDACTED_SSH_KEY>"),
    ("provider_key", re.compile(r"\b(?:(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"), "<REDACTED_KEY>"),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9\-_\.=]{16,}"), "Bearer <REDACTED_TOKEN>"),
    ("kv_secret", re.compile(r"(?i)(\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|refresh[_-]?token|password|passwd|auth[_-]?token)\s*[:=]\s*['\"]?)[A-Za-z0-9_\-\./+=]{8,}"), r"\1<REDACTED_SECRET>"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"), "<REDACTED_EMAIL>"),
    ("private_ipv4", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"), "<PRIVATE_IP>"),
    ("internal_host", re.compile(r"\bnode0[1-9]\b"), "<HOST>"),
    ("opencoder_data", re.compile(r"/root/\.local/share/opencoder/[A-Za-z0-9_\-/.]+"), "<OPENCODER_DATA>"),
    ("private_path", re.compile(r"/root/(?:llm-research-lab|\.opencoder|models|opencoder|dynareason)|/home/[A-Za-z0-9_.\-]+/\.ssh"), "<WORKSPACE>"),
    ("home_path", re.compile(r"/home/[A-Za-z0-9_.\-]+"), "<HOME>"),
)

_RESIDUAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key", re.compile(r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----")),
    ("ssh_pubkey", re.compile(r"\bssh-(?:rsa|ed25519|ecdsa)\s+[A-Za-z0-9+/=]{20,}")),
    ("provider_key", re.compile(r"\b(?:(?:sk|pk)_(?:live|test)_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+(?!<REDACTED_TOKEN>)[A-Za-z0-9\-_\.=]{16,}")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("private_ipv4", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
    ("private_path", re.compile(r"/root/(?:llm-research-lab|\.opencoder|\.local/share/opencoder)|/home/[A-Za-z0-9_.\-]+/\.ssh")),
)


def sanitize_text(text: str) -> tuple[str, dict[str, int]]:
    """Scrub PII, credentials, private IPs, and host paths deterministically."""
    cleaned = text
    counts: dict[str, int] = {}
    for name, pat, repl in _SCRUB_RULES:
        cleaned, n = pat.subn(repl, cleaned)
        if n > 0:
            counts[name] = counts.get(name, 0) + n
    return cleaned, counts


def has_residual_sensitive(text: str) -> tuple[bool, str | None]:
    """Return (True, rule_name) if any sensitive pattern remains after scrubbing."""
    leaked, pat = has_sensitive_leak(text)
    if leaked:
        return True, f"filters:{pat}"
    for name, regex in _RESIDUAL_PATTERNS:
        if regex.search(text):
            return True, name
    return False, None
