"""Zero-vocabulary-leakage typed structural encoder for Typed Rule-KB v2 records.

Pure functional module (zero classes; strictly <= 400 lines).
Maps entity_attr, relation_edge, effect_card, and global_rule records to
deterministic fixed-width float32 tensors using UTF-8 Blake2b unit-sphere
symbol hashing, signed-log1p/Fourier numeric features, and recursive AST pooling.
Uses a NumPy batch accumulator to avoid per-record PyTorch dispatch overhead.
"""

import hashlib
import math

import numpy as np
import torch

from dynareason.kb_diff import extract_record_refs
from dynareason.kb_schema import RECORD_KINDS

_KIND_TO_IDX = {k: i for i, k in enumerate(RECORD_KINDS)}


def default_encoder_config(sym_dim=64, num_dim=16):
    """Return canonical encoder dimensions; enc_dim = 4 + 3*sym_dim + 2*num_dim."""
    if num_dim < 8 or num_dim % 2 != 0:
        raise ValueError("num_dim must be an even integer >= 8")
    return {
        "sym_dim": int(sym_dim),
        "num_dim": int(num_dim),
        "enc_dim": 4 + 3 * int(sym_dim) + 2 * int(num_dim),
    }


def _hash_symbol_np(name, dim, cache):
    key = ("np", str(name), int(dim))
    if cache is not None and key in cache:
        return cache[key]
    digest = hashlib.blake2b(str(name).encode("utf-8"), digest_size=16).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    vec = torch.randn(int(dim), generator=gen, dtype=torch.float32)
    vec = (vec / vec.norm().clamp_min(1e-12)).numpy()
    if cache is not None:
        cache[key] = vec
    return vec


def hash_symbol(name, dim=64, cache=None, device="cpu"):
    """Deterministic UTF-8 Blake2b unit vector on S^{dim-1} (no learned IDs)."""
    arr = _hash_symbol_np(name, dim, cache)
    t = torch.from_numpy(arr.copy())
    return t.to(device) if str(device) != "cpu" else t


def _pool_symbols_np(names, dim, cache):
    acc = None
    count = 0
    for n in names:
        if n is not None and str(n):
            v = _hash_symbol_np(n, dim, cache)
            acc = v.copy() if acc is None else (acc + v)
            count += 1
    if acc is None:
        return np.zeros(int(dim), dtype=np.float32)
    acc /= float(count)
    norm = float(np.linalg.norm(acc))
    if norm > 1e-12:
        acc /= norm
    return acc


def _encode_numeric_np(value, num_dim):
    x = float(value)
    slog = math.copysign(math.log1p(abs(x)), x)
    out = np.empty(int(num_dim), dtype=np.float32)
    out[0] = slog / 8.0
    out[1] = math.tanh(x / 10.0)
    out[2] = math.tanh(x / 100.0)
    out[3] = math.tanh(x / 1000.0)
    n_freq = (int(num_dim) - 4) // 2
    idx = 4
    scale = 0.5
    for _ in range(n_freq):
        angle = slog * scale
        out[idx] = math.sin(angle)
        out[idx + 1] = math.cos(angle)
        idx += 2
        scale *= 2.0
    return out


def encode_numeric(value, num_dim=16, device="cpu"):
    """Signed log1p + multi-scale tanh + multi-frequency Fourier numeric features."""
    t = torch.from_numpy(_encode_numeric_np(value, num_dim))
    return t.to(device) if str(device) != "cpu" else t


def _pool_numerics_np(values, num_dim):
    if not values:
        return np.zeros(int(num_dim), dtype=np.float32)
    if len(values) == 1:
        return _encode_numeric_np(values[0], num_dim)
    acc = np.zeros(int(num_dim), dtype=np.float32)
    for v in values:
        acc += _encode_numeric_np(v, num_dim)
    acc /= float(len(values))
    return acc


def _encode_ast_np(ast, sym_dim, cache):
    if ast is None:
        return None
    op = ast["op"]
    op_v = _hash_symbol_np("ast_op:" + op, sym_dim, cache)
    if op == "always":
        out = 0.5 * (op_v + _hash_symbol_np("bool:" + str(ast["value"]), sym_dim, cache))
    elif op in ("and", "or"):
        acc = np.zeros(int(sym_dim), dtype=np.float32)
        for a in ast["args"]:
            cv = _encode_ast_np(a, sym_dim, cache)
            if cv is not None:
                acc += cv
        out = 0.5 * op_v + 0.5 * (acc / float(len(ast["args"])))
    elif op == "not":
        cv = _encode_ast_np(ast["arg"], sym_dim, cache)
        out = 0.5 * op_v - (0.5 * cv if cv is not None else 0.0)
    elif op == "cmp":
        lhs_v = _hash_symbol_np("var:" + ast["lhs"], sym_dim, cache)
        cmp_v = _hash_symbol_np("cmp:" + ast["cmp"], sym_dim, cache)
        rhs = ast["rhs"]
        rhs_v = (
            _hash_symbol_np("var:" + rhs["ref"], sym_dim, cache)
            if isinstance(rhs, dict) and "ref" in rhs
            else _hash_symbol_np("lit:" + str(rhs), sym_dim, cache)
        )
        out = 0.25 * (op_v + lhs_v + cmp_v + rhs_v)
    else:
        t_v = _hash_symbol_np("target:" + ast["target"], sym_dim, cache)
        v_v = _hash_symbol_np("val:" + ast["value"], sym_dim, cache)
        out = (op_v + t_v + v_v) / 3.0
    norm = float(np.linalg.norm(out))
    return out / norm if norm > 1e-12 else out


def encode_predicate_ast(ast, sym_dim=64, cache=None, device="cpu"):
    """Pure-functional recursive structural encoding of a validated predicate AST."""
    arr = _encode_ast_np(ast, sym_dim, cache)
    if arr is None:
        return torch.zeros(int(sym_dim), dtype=torch.float32, device=device)
    t = torch.from_numpy(arr.copy())
    return t.to(device) if str(device) != "cpu" else t


def _extract_numeric_list(mapping):
    nums = []
    if isinstance(mapping, dict):
        for k in sorted(mapping):
            v = mapping[k]
            if type(v) in (int, float):
                nums.append(float(v))
            elif isinstance(v, bool):
                nums.append(1.0 if v else 0.0)
    return nums


def _fill_record_row(out_row, record, sym_dim, num_dim, cache):
    kind = record["kind"]
    payload = record["payload"]
    out_row[:4] = 0.0
    out_row[_KIND_TO_IDX[kind]] = 1.0
    i1 = 4
    i2 = i1 + sym_dim
    i3 = i2 + sym_dim
    i4 = i3 + sym_dim
    i5 = i4 + num_dim

    if kind == "entity_attr":
        s1 = _hash_symbol_np(payload["entity"], sym_dim, cache)
        s2 = _hash_symbol_np("attr:" + payload["attr"], sym_dim, cache)
        val = payload["value"]
        vtype = payload["value_type"]
        if vtype in ("float", "int"):
            n1 = _encode_numeric_np(float(val), num_dim)
            s3 = _pool_symbols_np((payload["unit"], vtype) + tuple(payload.get("tags", ())), sym_dim, cache)
        elif vtype == "bool":
            n1 = _encode_numeric_np(1.0 if val else 0.0, num_dim)
            s3 = _pool_symbols_np(("bool:" + str(val),) + tuple(payload.get("tags", ())), sym_dim, cache)
        else:
            n1 = np.zeros(num_dim, dtype=np.float32)
            s3 = _pool_symbols_np((str(val), vtype) + tuple(payload.get("tags", ())), sym_dim, cache)
        n2 = _pool_numerics_np((record["confidence"], float(record["valid_time"])), num_dim)
    elif kind == "relation_edge":
        s1 = _hash_symbol_np(payload["subject"], sym_dim, cache)
        s2 = _hash_symbol_np("rel:" + payload["relation"], sym_dim, cache)
        obj_v = _hash_symbol_np(payload["object"], sym_dim, cache)
        ast_v = _encode_ast_np(payload.get("condition"), sym_dim, cache)
        if ast_v is not None:
            s3 = obj_v + 0.35 * ast_v
            s3 = s3 / max(float(np.linalg.norm(s3)), 1e-12)
        else:
            s3 = obj_v
        n1 = _encode_numeric_np(payload["weight"], num_dim)
        mod_nums = _extract_numeric_list(payload.get("modifiers"))
        n2 = _pool_numerics_np(mod_nums or (record["confidence"],), num_dim)
    elif kind == "effect_card":
        s1 = _pool_symbols_np((payload["owner"], "card:" + payload["card_id"]), sym_dim, cache)
        tf = payload["target_filter"]
        s2 = _pool_symbols_np((
            "cat:" + payload["category"], "trig:" + payload["trigger"],
            "side:" + tf["side"], "scope:" + tf["scope"],
        ), sym_dim, cache)
        eff_syms = list(payload.get("tags", ()))
        eff_nums = [payload["primary_multiplier"], payload["secondary_multiplier"], float(tf["count"])]
        for eff in payload.get("effects", ()):
            eff_syms.append("eff:" + eff["kind"])
            for k, v in sorted(eff.get("params", {}).items()):
                if isinstance(v, str) and len(v) <= 64:
                    eff_syms.append("%s:%s" % (k, v))
                elif type(v) in (int, float):
                    eff_nums.append(float(v))
        s3 = _pool_symbols_np(eff_syms, sym_dim, cache)
        ast_v = _encode_ast_np(payload.get("condition"), sym_dim, cache)
        if ast_v is not None:
            s3 = s3 + 0.35 * ast_v
            s3 = s3 / max(float(np.linalg.norm(s3)), 1e-12)
        n1 = _pool_numerics_np(eff_nums, num_dim)
        cost_nums = _extract_numeric_list(payload.get("costs"))
        n2 = _pool_numerics_np(cost_nums or (record["confidence"],), num_dim)
    else:
        s1 = _pool_symbols_np(("scope:" + payload["scope"], "rule:" + payload["rule_id"]), sym_dim, cache)
        s2 = _hash_symbol_np("rule_type:" + payload["rule_type"], sym_dim, cache)
        tbl, rtype = payload["table"], payload["rule_type"]
        if rtype == "scalar":
            n1 = _encode_numeric_np(float(tbl), num_dim)
            n2 = _encode_numeric_np(record["confidence"], num_dim)
            s3 = _hash_symbol_np("scalar:" + payload["rule_id"], sym_dim, cache)
        elif rtype == "piecewise_table":
            vals = [float(y) for y in tbl["values"]]
            bps = [float(x) for x in tbl["breakpoints"]]
            n1 = _pool_numerics_np(vals, num_dim)
            n2 = _pool_numerics_np((vals[0], vals[-1], max(vals), min(vals), bps[-1]), num_dim)
            s3 = _hash_symbol_np("piecewise:" + payload["scope"], sym_dim, cache)
        elif rtype == "matrix":
            row_keys = sorted(tbl.keys())
            all_vals = [float(v) for r in row_keys for _, v in sorted(tbl[r].items())]
            n1 = _pool_numerics_np(all_vals, num_dim)
            n2 = _pool_numerics_np((min(all_vals), max(all_vals), float(len(row_keys))), num_dim)
            s3 = _pool_symbols_np(row_keys, sym_dim, cache)
        elif rtype == "formula":
            s3 = _hash_symbol_np("expr:" + tbl["expr"], sym_dim, cache)
            n1 = _pool_numerics_np(_extract_numeric_list(tbl.get("params")) or (0.0,), num_dim)
            n2 = _encode_numeric_np(record["confidence"], num_dim)
        else:
            n1 = _pool_numerics_np(_extract_numeric_list(tbl) or (0.0,), num_dim)
            n2 = _encode_numeric_np(float(len(tbl)), num_dim)
            s3 = _pool_symbols_np(sorted(tbl.keys()), sym_dim, cache)

    out_row[i1:i2] = s1
    out_row[i2:i3] = s2
    out_row[i3:i4] = s3
    out_row[i4:i5] = n1
    out_row[i5:] = n2


def encode_kb_record(record, enc_cfg=None, cache=None, device="cpu"):
    """Encode one Typed Rule-KB v2 record into a canonical tensor [enc_dim]."""
    cfg = default_encoder_config() if enc_cfg is None else enc_cfg
    buf = np.empty(cfg["enc_dim"], dtype=np.float32)
    _fill_record_row(buf, record, cfg["sym_dim"], cfg["num_dim"], cache)
    t = torch.from_numpy(buf)
    return t.to(device) if str(device) != "cpu" else t


def encode_kb_records_batch(records, enc_cfg=None, cache=None, device="cpu"):
    """Batch-encode KB v2 records into a contiguous NumPy buffer, then transfer once."""
    cfg = default_encoder_config() if enc_cfg is None else enc_cfg
    n = len(records)
    if n == 0:
        return torch.empty((0, cfg["enc_dim"]), dtype=torch.float32, device=device)
    mat = np.empty((n, cfg["enc_dim"]), dtype=np.float32)
    sym_dim, num_dim = cfg["sym_dim"], cfg["num_dim"]
    for i, rec in enumerate(records):
        _fill_record_row(mat[i], rec, sym_dim, num_dim, cache)
    t = torch.from_numpy(mat)
    return t.to(device) if str(device) != "cpu" else t


def record_routing_buckets(record):
    """Extract sparse inverted-index bucket keys for O(K) query routing."""
    refs = extract_record_refs(record)
    kind = record["kind"]
    payload = record["payload"]
    buckets = []
    for ent in refs["entities"]:
        buckets.append(("entity", ent))
    for rel in refs["relations"]:
        buckets.append(("relation", rel))
    for card in refs["cards"]:
        buckets.append(("card", card))
    for rule in refs["rules"]:
        buckets.append(("rule_scope", rule))
    if kind == "effect_card":
        buckets.append(("card_kind", payload["category"]))
        for tag in payload.get("tags", ()):
            buckets.append(("tag", tag))
    elif kind == "entity_attr":
        buckets.append(("attr", payload["attr"]))
        for tag in payload.get("tags", ()):
            buckets.append(("tag", tag))
    elif kind == "global_rule":
        buckets.append(("card_kind", "global_rule"))
    return tuple(sorted(set(buckets)))
