"""Zero-vocab dual-channel bilingual CN/EN + numeric + symbolic shard encoder (0 class)."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F

from dynareason_v2.ontology.collision_audit import project_symbol_unit_sphere

EmbedTextFn = Callable[[str], torch.Tensor]


def signed_log1p(val: float) -> float:
    return math.copysign(math.log1p(abs(float(val))), float(val))


_GRAM_HASH_CACHE: dict[str, tuple[int, float]] = {}


def _gram_bucket(gram: str) -> tuple[int, float]:
    hit = _GRAM_HASH_CACHE.get(gram)
    if hit is not None:
        return hit
    digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
    val = (int.from_bytes(digest[:4], "little"), 1.0 if (digest[4] & 1) == 0 else -1.0)
    if len(_GRAM_HASH_CACHE) < 65536:
        _GRAM_HASH_CACHE[gram] = val
    return val


@lru_cache(maxsize=8192)
def _hash_bilingual_cached(clean: str, dim: int) -> torch.Tensor:
    vec = [0.0] * dim
    if not clean:
        return torch.zeros(dim, dtype=torch.float32)
    c = clean[:256]
    padded = f"^{c}$"
    n = len(padded)
    count = 0
    for i in range(n):
        h, sgn = _gram_bucket(f"c1:{padded[i]}")
        vec[h % dim] += sgn
        count += 1
        if count >= 512:
            break
        if i + 3 <= n:
            h2, sgn2 = _gram_bucket(f"c3:{padded[i : i + 3]}")
            vec[h2 % dim] += sgn2
            count += 1
            if count >= 512:
                break
    if count < 512:
        for tok in c.split(" ")[:64]:
            if tok:
                h3, sgn3 = _gram_bucket(f"w:{tok}")
                vec[h3 % dim] += sgn3
                count += 1
                if count >= 512:
                    break
    t = torch.tensor(vec, dtype=torch.float32)
    norm = t.norm()
    return (t / norm) if norm > 1e-8 else t


def hash_bilingual_text(text: str, *, dim: int = 64) -> torch.Tensor:
    """Zero-vocab UTF-8 character/trigram + word feature hashing supporting CN/EN/code."""
    clean = " ".join(str(text)[:512].strip().lower().split())
    return _hash_bilingual_cached(clean, dim)


def _fold_vector(raw: torch.Tensor, dim: int) -> torch.Tensor:
    flat = raw.detach().cpu().float().reshape(-1)
    if flat.shape[0] == dim:
        return flat
    if flat.shape[0] < dim:
        return F.pad(flat, (0, dim - flat.shape[0]))
    rem = flat.shape[0] % dim
    if rem:
        flat = F.pad(flat, (0, dim - rem))
    return flat.reshape(-1, dim).mean(dim=0)


def _encode_text_dual_channel(
    text: str,
    *,
    enc_dim: int,
    embed_text_fn: EmbedTextFn | None = None,
) -> torch.Tensor:
    sym_vec = hash_bilingual_text(text, dim=enc_dim)
    if embed_text_fn is None or not text.strip():
        return sym_vec
    raw_sem = embed_text_fn(text)
    sem = raw_sem if (raw_sem.ndim == 1 and raw_sem.shape[0] == enc_dim) else F.normalize(_fold_vector(raw_sem, enc_dim), dim=0, eps=1e-8)
    out = 0.15 * sym_vec + 0.85 * sem
    nrm = out.norm()
    return (out / nrm) if nrm > 1e-8 else out


def _encode_key_dual_channel(
    sym_label: str,
    text: str,
    *,
    dim: int,
    embed_text_fn: EmbedTextFn | None = None,
    salt_map: Mapping[str, int] | None = None,
) -> torch.Tensor:
    sym = _symbol_tensor(sym_label, dim=dim, salt_map=salt_map)
    if embed_text_fn is None or not text.strip():
        return sym
    sem = F.normalize(_fold_vector(embed_text_fn(text), dim), dim=0, eps=1e-8)
    return F.normalize(0.25 * sym + 0.75 * sem, dim=0, eps=1e-8)


def _encode_numeric_summary(shard: Mapping[str, Any], *, slots: int = 8) -> torch.Tensor:
    vals: list[float] = []
    for ent in shard.get("entities_summary", ()):
        for aval in (ent.get("attributes") or {}).values():
            raw = aval.get("value") if isinstance(aval, Mapping) and "value" in aval else aval
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                vals.append(signed_log1p(float(raw)))
    for rc in shard.get("rule_texts", ()):
        for cval in (rc.get("constants") or {}).values():
            if isinstance(cval, (int, float)) and not isinstance(cval, bool):
                vals.append(signed_log1p(float(cval)))
    out = torch.zeros(slots, dtype=torch.float32)
    out[0] = signed_log1p(float(len(shard.get("entity_ids", ()))))
    out[1] = signed_log1p(float(len(shard.get("fact_triples", ()))))
    out[2] = signed_log1p(float(len(shard.get("rule_texts", ()))))
    if vals:
        out[3] = sum(vals) / len(vals)
        out[4] = max(vals)
        out[5] = min(vals)
        out[6] = signed_log1p(float(len(vals)))
        out[7] = math.sqrt(sum((v - out[3].item()) ** 2 for v in vals) / len(vals))
    return out


@lru_cache(maxsize=8192)
def _symbol_tensor_cached(label: str, dim: int, salt: int) -> torch.Tensor:
    return torch.tensor(project_symbol_unit_sphere(label, dim=dim, salt=salt), dtype=torch.float32)


def _symbol_tensor(label: str, *, dim: int, salt_map: Mapping[str, int] | None = None) -> torch.Tensor:
    salt = int((salt_map or {}).get(label, 0))
    return _symbol_tensor_cached(label, dim, salt)


def encode_shard_features(
    shard: Mapping[str, Any],
    *,
    enc_dim: int = 64,
    router_dim: int = 64,
    fact_dim: int = 32,
    embed_text_fn: EmbedTextFn | None = None,
    salt_map: Mapping[str, int] | None = None,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Encode an ExpertShardSpec into deterministic fixed-shape + variable-fact tensors."""
    sid = str(shard["shard_id"])
    router_sym = _symbol_tensor(sid, dim=router_dim, salt_map=salt_map)

    summary_parts = [str(shard.get("router_seed_text", sid)), str(shard.get("group_key", ""))]
    for ent in shard.get("entities_summary", ())[:16]:
        if ent.get("description"):
            summary_parts.append(str(ent["description"])[:120])
    triples_preview = list(shard.get("fact_triples", ()))
    for tr in triples_preview[:24]:
        summary_parts.append(f"{tr.get('subj', '')} {tr.get('pred', '')} {tr.get('obj', '')}")
    shard_summary_vec = _encode_text_dual_channel(" | ".join(summary_parts), enc_dim=enc_dim, embed_text_fn=embed_text_fn)

    rule_parts: list[str] = []
    for rc in shard.get("rule_texts", ())[:16]:
        rule_parts.append(str(rc.get("text", ""))[:240])
        if rc.get("constants"):
            rule_parts.append(str(sorted(rc["constants"].items()))[:160])
    if not rule_parts:
        for tr in triples_preview[:24]:
            rule_parts.append(f"{tr.get('pred', '')}={tr.get('obj', '')}")
    rule_text_vec = _encode_text_dual_channel(" ; ".join(rule_parts), enc_dim=enc_dim, embed_text_fn=embed_text_fn)
    num_vec = _encode_numeric_summary(shard, slots=8)

    triples = list(shard.get("fact_triples", ()))
    if not triples:
        subj_vecs = torch.zeros((1, fact_dim), dtype=torch.float32)
        rel_vecs = torch.zeros((1, fact_dim), dtype=torch.float32)
        obj_vecs = torch.zeros((1, enc_dim), dtype=torch.float32)
        fact_mask = torch.zeros((1,), dtype=torch.uint8)
    else:
        subj_list: list[torch.Tensor] = []
        rel_list: list[torch.Tensor] = []
        obj_list: list[torch.Tensor] = []
        for tr in triples:
            subj_list.append(
                _encode_key_dual_channel(f"ent:{tr['subj']}", str(tr["subj"]), dim=fact_dim, embed_text_fn=embed_text_fn, salt_map=salt_map)
            )
            rel_list.append(
                _encode_key_dual_channel(f"pred:{tr['pred']}", str(tr["pred"]), dim=fact_dim, embed_text_fn=embed_text_fn, salt_map=salt_map)
            )
            obj_text = f"{tr.get('obj', '')} {tr.get('description', '')}".strip()
            obj_vec = _encode_text_dual_channel(obj_text, enc_dim=enc_dim, embed_text_fn=embed_text_fn)
            # Blend scalar numeric encoding if obj parses as a number
            try:
                num_val = signed_log1p(float(tr["obj"]))
                obj_vec = obj_vec.clone()
                obj_vec[0] = math.tanh(num_val / 6.0)
            except (TypeError, ValueError):
                pass
            obj_list.append(obj_vec)
        subj_vecs = torch.stack(subj_list, dim=0)
        rel_vecs = torch.stack(rel_list, dim=0)
        obj_vecs = torch.stack(obj_list, dim=0)
        fact_mask = torch.ones((len(triples),), dtype=torch.uint8)

    out = {
        "router_sym": router_sym,
        "shard_summary_vec": shard_summary_vec,
        "rule_text_vec": rule_text_vec,
        "num_vec": num_vec,
        "fact_subj_vecs": subj_vecs,
        "fact_rel_vecs": rel_vecs,
        "fact_obj_vecs": obj_vecs,
        "fact_mask": fact_mask,
    }
    if device is not None:
        out = {k: v.to(device=device) for k, v in out.items()}
    return out
