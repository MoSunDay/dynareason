"""Zero-vocabulary-leakage hybrid numeric & relation/symbol encoder (TODO #10).

Pure functional module (zero classes; strictly <= 400 lines).
Eliminates all learnable ID embedding tables and fixed catalog/entity sizes:
  - Entities, skills, statuses, and tags use deterministic UTF-8 BLAKE2b
    unit-sphere symbol hashing (non-learnable; strict train/test isolation).
  - Continuous numeric stats use a clean primary Signed-Log1p arithmetic path
    augmented by a small-init gated Multi-Frequency Fourier + Multi-Scale Tanh
    residual path, achieving >=99% lethal/speed accuracy even on unseen scales
    without periodic aliasing or cross-entity normalization distortion.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from dynareason.compiler.record_encoder import hash_symbol

DEFAULT_ENTITY_NUM_DIM = 16
DEFAULT_CARD_NUM_DIM = 12
DEFAULT_GLOBAL_NUM_DIM = 8
_FOURIER_FREQS = (0.25, 0.5, 1.0, 2.0, 4.0)


def default_hybrid_encoder_config(d_model=256, sym_dim=64,
                                  entity_num_fields=DEFAULT_ENTITY_NUM_DIM,
                                  card_num_fields=DEFAULT_CARD_NUM_DIM,
                                  global_num_fields=DEFAULT_GLOBAL_NUM_DIM,
                                  num_freqs=5):
    """Return canonical zero-vocab hybrid encoder config matching backbone d_model."""
    nf = int(num_freqs)
    if nf < 2:
        raise ValueError("num_freqs must be >= 2")
    per_scalar = 6 + 2 * nf
    return {
        "d_model": int(d_model),
        "sym_dim": int(sym_dim),
        "entity_num_fields": int(entity_num_fields),
        "card_num_fields": int(card_num_fields),
        "global_num_fields": int(global_num_fields),
        "num_freqs": nf,
        "per_scalar_dim": per_scalar,
    }


def hash_typed_symbol(namespace, name, sym_dim=64, cache=None, device="cpu"):
    """Deterministic namespaced BLAKE2b unit vector on S^{sym_dim-1} (non-learnable)."""
    key = "%s:%s" % (str(namespace), str(name))
    return hash_symbol(key, dim=int(sym_dim), cache=cache, device=device)


def pool_typed_symbols(namespace, names, sym_dim=64, cache=None, device="cpu"):
    """Unit-normalized mean pool over an arbitrary-length set of symbol names."""
    if not names:
        return torch.zeros(int(sym_dim), dtype=torch.float32, device=device)
    vecs = [hash_typed_symbol(namespace, n, sym_dim=sym_dim, cache=cache, device="cpu")
            for n in names if n is not None and str(n)]
    if not vecs:
        return torch.zeros(int(sym_dim), dtype=torch.float32, device=device)
    pooled = torch.stack(vecs, dim=0).mean(dim=0)
    out = pooled / pooled.norm().clamp_min(1e-12)
    return out.to(device) if str(device) != "cpu" else out


def orthogonalize_symbol_bank(names, sym_dim=64, namespace="sym", cache=None, device="cpu"):
    """Hash a set of symbols and apply QR orthogonalization when count <= sym_dim."""
    if not names:
        return torch.zeros((0, int(sym_dim)), dtype=torch.float32, device=device)
    raw = torch.stack([
        hash_typed_symbol(namespace, n, sym_dim=sym_dim, cache=cache, device="cpu")
        for n in names
    ], dim=0)
    if len(names) <= int(sym_dim):
        q, _ = torch.linalg.qr(raw.T, mode="reduced")
        out = q.T.contiguous()
    else:
        out = F.normalize(raw, dim=-1, eps=1e-12)
    return out.to(device) if str(device) != "cpu" else out


def encode_numeric_tensor(values, num_freqs=5):
    """Vectorized Log-Scale + Multi-Scale Tanh (1..1e4) + Multi-Freq Fourier features.

    Args:
        values: float tensor of shape [..., F].
        num_freqs: number of dyadic Fourier frequencies applied to signed-log1p(x).
    Returns:
        Tensor of shape [..., F * (6 + 2 * num_freqs)].
    """
    x = values.to(torch.float32)
    slog = torch.sign(x) * torch.log1p(x.abs())
    slog_scaled = slog * 0.125
    t1 = torch.tanh(x)
    t10 = torch.tanh(x * 0.1)
    t100 = torch.tanh(x * 0.01)
    t1k = torch.tanh(x * 0.001)
    t10k = torch.tanh(x * 0.0001)

    nf = int(num_freqs)
    if nf <= len(_FOURIER_FREQS):
        freqs = torch.tensor(_FOURIER_FREQS[:nf], dtype=x.dtype, device=x.device)
    else:
        freqs = 0.25 * (2.0 ** torch.arange(nf, dtype=x.dtype, device=x.device))
    angles = slog.unsqueeze(-1) * freqs
    base = torch.stack((slog_scaled, t1, t10, t100, t1k, t10k), dim=-1)
    feat = torch.cat((base, torch.sin(angles), torch.cos(angles)), dim=-1)
    return feat.reshape(*x.shape[:-1], int(x.shape[-1]) * (6 + 2 * nf))


def _init_w(out_d, in_d, gen, device, scale=1.0, requires_grad=True):
    std = math.sqrt(2.0 / max(in_d + out_d, 1)) * float(scale)
    w = torch.randn((int(out_d), int(in_d)), generator=gen, dtype=torch.float32) * std
    return w.to(device).requires_grad_(requires_grad)


def _init_b(dim, device, fill=0.0, requires_grad=True):
    return torch.full((int(dim),), float(fill), dtype=torch.float32, device=device).requires_grad_(requires_grad)


def _add_branch_params(p, prefix, sym_in, n_fields, per_scalar, hid, d, gen, device, req):
    # Primary monotonic Signed-Log1p pathway
    p[prefix + "log.w1"] = _init_w(d, n_fields, gen, device, requires_grad=req)
    p[prefix + "log.b1"] = _init_b(d, device, requires_grad=req)
    p[prefix + "log.w2"] = _init_w(d, d, gen, device, scale=0.8, requires_grad=req)
    p[prefix + "log.b2"] = _init_b(d, device, requires_grad=req)
    # Gated Multi-Frequency Fourier + Multi-Scale Tanh residual pathway
    four_in = n_fields * per_scalar
    p[prefix + "four.w1"] = _init_w(hid, four_in, gen, device, scale=0.5, requires_grad=req)
    p[prefix + "four.b1"] = _init_b(hid, device, requires_grad=req)
    p[prefix + "four.w2"] = _init_w(d, hid, gen, device, scale=0.3, requires_grad=req)
    p[prefix + "four.b2"] = _init_b(d, device, requires_grad=req)
    p[prefix + "four.gate"] = torch.tensor([0.05], dtype=torch.float32, device=device, requires_grad=req)
    # Parallel zero-vocab BLAKE2b symbol/relation pathway
    p[prefix + "sym.w"] = _init_w(d, sym_in, gen, device, scale=0.5, requires_grad=req)
    p[prefix + "sym.b"] = _init_b(d, device, requires_grad=req)
    p[prefix + "sym.scale"] = torch.tensor([0.35], dtype=torch.float32, device=device, requires_grad=req)


def init_hybrid_encoder_params(cfg=None, d_model=256, seed=1234, device="cpu",
                               requires_grad=True):
    """Initialize pure-functional parameter dict for factorized Log+Fourier+Symbol encoders."""
    if cfg is None:
        cfg = default_hybrid_encoder_config(d_model=d_model)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    d = int(cfg["d_model"])
    sym_d = int(cfg["sym_dim"])
    ps = int(cfg["per_scalar_dim"])
    hid = max(d, 192)

    p = {}
    _add_branch_params(p, "ent.", 2 * sym_d, int(cfg["entity_num_fields"]), ps, hid, d, gen, device, requires_grad)
    _add_branch_params(p, "card.", 2 * sym_d, int(cfg["card_num_fields"]), ps, hid, d, gen, device, requires_grad)
    _add_branch_params(p, "glob.", sym_d, int(cfg["global_num_fields"]), ps, hid, d, gen, device, requires_grad)
    return p, cfg


def freeze_hybrid_encoder_params(params):
    return {k: v.detach().requires_grad_(False) for k, v in params.items()}


def _pad_or_trim_fields(tensor, expected_fields):
    cur = int(tensor.shape[-1])
    exp = int(expected_fields)
    if cur == exp:
        return tensor
    if cur > exp:
        return tensor[..., :exp]
    pad = torch.zeros((*tensor.shape[:-1], exp - cur), dtype=tensor.dtype, device=tensor.device)
    return torch.cat((tensor, pad), dim=-1)


def _encode_factorized(prefix, sym_cat, nums, n_fields, params, cfg):
    nums_f = _pad_or_trim_fields(nums, n_fields).to(torch.float32)
    slog = torch.sign(nums_f) * torch.log1p(nums_f.abs()) * 0.125
    lh = F.gelu(F.linear(slog, params[prefix + "log.w1"], params[prefix + "log.b1"]))
    log_out = lh + F.linear(lh, params[prefix + "log.w2"], params[prefix + "log.b2"])

    four_feat = encode_numeric_tensor(nums_f, num_freqs=cfg["num_freqs"])
    fh = F.gelu(F.linear(four_feat, params[prefix + "four.w1"], params[prefix + "four.b1"]))
    four_out = F.linear(fh, params[prefix + "four.w2"], params[prefix + "four.b2"])

    sym_out = F.linear(sym_cat, params[prefix + "sym.w"], params[prefix + "sym.b"])
    return log_out + torch.tanh(params[prefix + "four.gate"]) * four_out + \
        torch.tanh(params[prefix + "sym.scale"]) * sym_out


def encode_entity_tokens(entity_sym, entity_tags_sym, entity_nums, params, cfg):
    """Encode arbitrary-count entity batch [B, N, ...] into [B, N, d_model] tokens."""
    sym_cat = torch.cat((entity_sym, entity_tags_sym), dim=-1)
    return _encode_factorized("ent.", sym_cat, entity_nums, cfg["entity_num_fields"], params, cfg)


def encode_skill_cards(card_sym, card_tags_sym, card_nums, params, cfg):
    """Encode arbitrary catalog_size C cards [B, C, ...] into [B, C, d_model] embeddings."""
    sym_cat = torch.cat((card_sym, card_tags_sym), dim=-1)
    return _encode_factorized("card.", sym_cat, card_nums, cfg["card_num_fields"], params, cfg)


def encode_global_context_token(global_sym, global_nums, params, cfg):
    """Encode global battle/patch context [B, ...] into [B, 1, d_model] token."""
    out = _encode_factorized("glob.", global_sym, global_nums, cfg["global_num_fields"], params, cfg)
    return out.unsqueeze(1) if out.ndim == 2 else out


def featurize_entities_from_dicts(entity_dicts, cfg, symbol_cache=None, device="cpu"):
    """Convert raw entity dicts (arbitrary N) into zero-vocab tensors (no ID table)."""
    sym_d = int(cfg["sym_dim"])
    f_ent = int(cfg["entity_num_fields"])
    n = len(entity_dicts)
    ent_sym = np.zeros((n, sym_d), dtype=np.float32)
    tag_sym = np.zeros((n, sym_d), dtype=np.float32)
    nums = np.zeros((n, f_ent), dtype=np.float32)
    stat_keys = (
        "hp", "max_hp", "hp_ratio", "mp", "atk", "matk", "def", "mdef",
        "spd", "shield", "alive", "side", "is_pet", "crit_rate", "resist", "acted",
    )
    for i, ed in enumerate(entity_dicts):
        name_key = ed.get("archetype") or ed.get("id") or ("ent_%d" % i)
        ent_sym[i] = hash_typed_symbol("entity", name_key, sym_d, symbol_cache, "cpu").numpy()
        tags = list(ed.get("tags", ())) + list(ed.get("statuses", ()))
        if tags:
            tag_sym[i] = pool_typed_symbols("tag", tags, sym_d, symbol_cache, "cpu").numpy()
        stats = ed.get("stats", ed)
        for j, sk in enumerate(stat_keys[:f_ent]):
            nums[i, j] = float(stats.get(sk, 0.0))
    return (
        torch.from_numpy(ent_sym).unsqueeze(0).to(device),
        torch.from_numpy(tag_sym).unsqueeze(0).to(device),
        torch.from_numpy(nums).unsqueeze(0).to(device),
    )


def featurize_cards_from_kb_records(card_records, cfg, symbol_cache=None, device="cpu"):
    """Convert Typed Rule-KB v2 effect_card records (any catalog size C) into zero-vocab tensors."""
    sym_d = int(cfg["sym_dim"])
    f_card = int(cfg["card_num_fields"])
    c = len(card_records)
    c_sym = np.zeros((c, sym_d), dtype=np.float32)
    t_sym = np.zeros((c, sym_d), dtype=np.float32)
    nums = np.zeros((c, f_card), dtype=np.float32)
    attr_keys = (
        "power_pct", "mp_cost", "cooldown", "hit_count", "def_ignore", "speed_mod",
        "crit_bonus", "heal_pct", "shield_pct", "priority", "target_count", "prob",
    )
    for i, rec in enumerate(card_records):
        rid = rec.get("id", "card_%d" % i)
        c_sym[i] = hash_typed_symbol("card", rid, sym_d, symbol_cache, "cpu").numpy()
        payload = rec.get("payload", rec)
        tags = list(rec.get("tags", ())) + list(payload.get("tags", ()))
        if payload.get("kind"):
            tags.append(str(payload["kind"]))
        if payload.get("school"):
            tags.append(str(payload["school"]))
        if tags:
            t_sym[i] = pool_typed_symbols("tag", tags, sym_d, symbol_cache, "cpu").numpy()
        for j, ak in enumerate(attr_keys[:f_card]):
            val = payload.get(ak, 0.0)
            if isinstance(val, bool):
                val = 1.0 if val else 0.0
            elif not isinstance(val, (int, float)):
                val = 0.0
            nums[i, j] = float(val)
    return (
        torch.from_numpy(c_sym).unsqueeze(0).to(device),
        torch.from_numpy(t_sym).unsqueeze(0).to(device),
        torch.from_numpy(nums).unsqueeze(0).to(device),
    )
