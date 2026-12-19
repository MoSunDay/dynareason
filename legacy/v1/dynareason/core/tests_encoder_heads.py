"""Verification & >=99% numeric comparison probe for Hybrid Encoder + Pointer Heads (TODO #10).

Pure functional test suite (zero classes; strictly <= 400 lines).
"""

import math
import os
import time

import torch
import torch.nn.functional as F

from dynareason.core import (
    autoregressive_team_decode,
    default_decision_head_config,
    default_hybrid_encoder_config,
    encode_entity_tokens,
    encode_global_context_token,
    encode_numeric_tensor,
    encode_skill_cards,
    featurize_cards_from_kb_records,
    featurize_entities_from_dicts,
    freeze_backbone_params,
    freeze_decision_head_params,
    freeze_hybrid_encoder_params,
    hash_typed_symbol,
    init_decision_head_params,
    init_hybrid_encoder_params,
    init_looped_backbone_params,
    looped_backbone_forward,
    orthogonalize_symbol_bank,
    predict_ctde_value,
    predict_mechanics_aux,
    score_legal_candidates,
)
from dynareason.eval_metrics import core_parameter_sha256
from dynareason.extractors import compile_xianmeng_kb
from dynareason.kb_replay import active_records

TOML_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "xianmeng_toml")


def test_zero_vocab_shape_invariance_catalog_and_entities():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    bb_p, bb_cfg = init_looped_backbone_params("micro", seed=11, device=device)
    d_model = bb_cfg["d_model"]
    enc_p, enc_cfg = init_hybrid_encoder_params(d_model=d_model, seed=12, device=device)
    head_p, head_cfg = init_decision_head_params(d_model=d_model, d_ptr=96, seed=13, device=device)

    bb_f = freeze_backbone_params(bb_p)
    enc_f = freeze_hybrid_encoder_params(enc_p)
    head_f = freeze_decision_head_params(head_p)
    bundle = {}
    bundle.update({"bb." + k: v for k, v in bb_f.items()})
    bundle.update({"enc." + k: v for k, v in enc_f.items()})
    bundle.update({"hd." + k: v for k, v in head_f.items()})
    sha0 = core_parameter_sha256(bundle)

    bsz = 2
    sym_d = enc_cfg["sym_dim"]
    g = torch.Generator(device="cpu").manual_seed(77)
    for n_ent in (6, 10, 20):
        for cat_sz in (16, 77, 180, 320):
            ent_sym = F.normalize(torch.randn((bsz, n_ent, sym_d), generator=g), dim=-1).to(device)
            tag_sym = F.normalize(torch.randn((bsz, n_ent, sym_d), generator=g), dim=-1).to(device)
            ent_num = (torch.rand((bsz, n_ent, 16), generator=g) * 5000.0).to(device)
            crd_sym = F.normalize(torch.randn((bsz, cat_sz, sym_d), generator=g), dim=-1).to(device)
            ctag_sym = F.normalize(torch.randn((bsz, cat_sz, sym_d), generator=g), dim=-1).to(device)
            crd_num = (torch.rand((bsz, cat_sz, 12), generator=g) * 200.0).to(device)
            glb_sym = F.normalize(torch.randn((bsz, sym_d), generator=g), dim=-1).to(device)
            glb_num = (torch.rand((bsz, 8), generator=g) * 30.0).to(device)

            k_cand = min(cat_sz * 2, 128)
            a_idx = torch.randint(0, n_ent, (bsz, k_cand), generator=g).to(device)
            c_idx = torch.randint(0, cat_sz, (bsz, k_cand), generator=g).to(device)
            t_idx = torch.randint(0, n_ent, (bsz, k_cand), generator=g).to(device)
            mask = torch.ones((bsz, k_cand), dtype=torch.bool, device=device)
            mask[:, -3:] = False

            with torch.no_grad():
                e_tok = encode_entity_tokens(ent_sym, tag_sym, ent_num, enc_f, enc_cfg)
                g_tok = encode_global_context_token(glb_sym, glb_num, enc_f, enc_cfg)
                c_emb = encode_skill_cards(crd_sym, ctag_sym, crd_num, enc_f, enc_cfg)
                bb_out = looped_backbone_forward(torch.cat((g_tok, e_tok), dim=1), bb_f, bb_cfg, num_steps=2)
                ent_h = bb_out["tokens"][:, 1:, :]
                dec = score_legal_candidates(
                    ent_h, bb_out["pooled"], c_emb, a_idx, c_idx, t_idx, mask,
                    head_f, head_cfg, return_pair_h=True,
                )
                val = predict_ctde_value(ent_h, bb_out["pooled"], head_f)
                aux = predict_mechanics_aux(ent_h, dec["pair_h"], head_f)

            assert dec["probs"].shape == (bsz, k_cand)
            assert torch.isfinite(dec["probs"]).all()
            assert float(dec["probs"][:, -3:].abs().max().item()) == 0.0
            assert torch.allclose(dec["probs"].sum(dim=-1), torch.ones(bsz, device=device), atol=1e-5)
            assert val["value"].shape == (bsz,) and float(val["value"].abs().max().item()) <= 1.0
            assert aux["speed_order_logits"].shape == (bsz, n_ent, n_ent)
            skew_err = float((aux["speed_order_logits"] + aux["speed_order_logits"].transpose(1, 2)).abs().max().item())
            assert skew_err < 1e-6, "speed logits not skew-symmetric: %g" % skew_err
            assert aux["damage_band_logits"].shape == (bsz, k_cand, 5)
            assert aux["lethal_logits"].shape == (bsz, k_cand)
            assert aux["counter_logits"].shape == (bsz, k_cand)

    assert core_parameter_sha256(bundle) == sha0
    print("[PASS] test_zero_vocab_shape_invariance_catalog_and_entities (12 grid configs, %s, SHA locked)" % device)


def test_10_unit_autoregressive_coordination_and_zero_vocab_hash():
    # Orthogonal symbol bank & BLAKE2b determinism
    v1 = hash_typed_symbol("skill", "lingxu_fengshen_seal", sym_dim=64)
    v2 = hash_typed_symbol("skill", "lingxu_fengshen_seal", sym_dim=64)
    v3 = hash_typed_symbol("entity", "lingxu_fengshen_seal", sym_dim=64)
    assert torch.allclose(v1, v2)
    assert abs(float((v1 * v3).sum().item())) < 0.45
    q = orthogonalize_symbol_bank(["s_%d" % i for i in range(16)], sym_dim=64)
    gram_err = float((q @ q.T - torch.eye(16)).abs().max().item())
    assert gram_err < 1e-5, "orthogonal bank error: %g" % gram_err

    # 10-unit autoregressive ally coordination (5 heroes + 5 pets vs 10 enemies)
    enc_p, enc_cfg = init_hybrid_encoder_params(d_model=128, seed=21, device="cpu")
    head_p, head_cfg = init_decision_head_params(d_model=128, d_ptr=64, seed=22, device="cpu")
    ent_h = torch.randn((2, 20, 128))
    slots_p = torch.randn((2, 128))
    card_h = torch.randn((2, 95, 128))
    unit_cands = []
    for u in range(10):
        k_u = 12 + (u % 5)
        unit_cands.append({
            "actor_idx": torch.full((2, k_u), u, dtype=torch.long),
            "card_idx": torch.randint(0, 95, (2, k_u)),
            "target_idx": torch.randint(10, 20, (2, k_u)),
            "mask": torch.ones((2, k_u), dtype=torch.bool),
        })
    with torch.no_grad():
        res = autoregressive_team_decode(ent_h, slots_p, card_h, unit_cands, head_p, head_cfg, greedy=True)
    assert len(res["chosen"]) == 10
    assert res["final_coord_ctx"].shape == (2, 128)
    assert float(res["final_coord_ctx"].norm().item()) > 1e-3
    print("[PASS] test_10_unit_autoregressive_coordination_and_zero_vocab_hash")


def test_real_xianmeng_v22_to_v30_hot_catalog_expansion():
    kb22 = compile_xianmeng_kb(TOML_DIR, release="v2.2")["state"]
    kb30 = compile_xianmeng_kb(TOML_DIR, release="v3.0")["state"]
    cards22 = active_records(kb22, kind="effect_card")
    cards30 = active_records(kb30, kind="effect_card")
    assert len(cards30) > len(cards22) + 80

    bb_p, bb_cfg = init_looped_backbone_params("micro", seed=31, device="cpu")
    enc_p, enc_cfg = init_hybrid_encoder_params(d_model=bb_cfg["d_model"], seed=32, device="cpu")
    head_p, head_cfg = init_decision_head_params(d_model=bb_cfg["d_model"], d_ptr=96, seed=33, device="cpu")
    bb_f = freeze_backbone_params(bb_p)
    enc_f = freeze_hybrid_encoder_params(enc_p)
    head_f = freeze_decision_head_params(head_p)
    sha0 = core_parameter_sha256({**bb_f, **enc_f, **head_f})

    entities = [
        {"id": "ally_%d" % i, "archetype": "hero_lingxu" if i < 5 else "pet_qinglong",
         "tags": ["zhenxie"] if i == 0 else [],
         "stats": {"hp": 4200, "max_hp": 5000, "hp_ratio": 0.84, "mp": 320,
                   "atk": 1450, "def": 620, "spd": 260 + i * 5, "alive": 1.0, "side": 0.0}}
        for i in range(10)
    ] + [
        {"id": "enemy_%d" % i, "archetype": "enemy_youming", "tags": ["youminghun"],
         "stats": {"hp": 3100, "max_hp": 4800, "hp_ratio": 0.65, "mp": 280,
                   "atk": 1320, "def": 540, "spd": 240 + i * 4, "alive": 1.0, "side": 1.0}}
        for i in range(10)
    ]
    sym_cache = {}
    e_sym, e_tag, e_num = featurize_entities_from_dicts(entities, enc_cfg, sym_cache)
    for rel_name, cards in (("v2.2", cards22), ("v3.0", cards30)):
        c_sym, c_tag, c_num = featurize_cards_from_kb_records(cards, enc_cfg, sym_cache)
        c_len = len(cards)
        with torch.no_grad():
            e_tok = encode_entity_tokens(e_sym, e_tag, e_num, enc_f, enc_cfg)
            c_emb = encode_skill_cards(c_sym, c_tag, c_num, enc_f, enc_cfg)
            bb_out = looped_backbone_forward(e_tok, bb_f, bb_cfg, num_steps=2)
            a_idx = torch.zeros((1, c_len), dtype=torch.long)
            c_idx = torch.arange(c_len, dtype=torch.long).unsqueeze(0)
            t_idx = torch.full((1, c_len), 10, dtype=torch.long)
            mask = torch.ones((1, c_len), dtype=torch.bool)
            out = score_legal_candidates(
                bb_out["tokens"], bb_out["pooled"], c_emb, a_idx, c_idx, t_idx, mask, head_f, head_cfg,
            )
            assert out["probs"].shape == (1, c_len) and torch.isfinite(out["probs"]).all()
    assert core_parameter_sha256({**bb_f, **enc_f, **head_f}) == sha0
    print("[PASS] test_real_xianmeng_v22_to_v30_hot_catalog_expansion (cards %d -> %d, 0 shape edits, SHA locked)" % (
        len(cards22), len(cards30),
    ))


def _sample_numeric_probe_data(n_samples, seed, device, unseen_scale=False):
    """Generate multi-scale lethal threshold & effective speed precedence problems."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    # Span 3+ orders of magnitude with log-uniform stats; unseen split shifts ranges slightly
    lo_log = 3.2 if not unseen_scale else 3.5
    hi_log = 9.5 if not unseen_scale else 10.0
    atk_a = torch.exp(lo_log + torch.rand(n_samples, generator=g) * (hi_log - lo_log))
    def_b = atk_a * (0.10 + torch.rand(n_samples, generator=g) * 0.70)
    power_pct = 0.55 + torch.rand(n_samples, generator=g) * 2.65
    dmg_bonus = -0.15 + torch.rand(n_samples, generator=g) * 0.65
    def_ignore = torch.rand(n_samples, generator=g) * 0.60

    net_dmg = (atk_a * power_pct * (1.0 + dmg_bonus) - def_b * (1.0 - def_ignore)).clamp_min(1.0)
    # Sample effective HP around net_dmg (both clear and tight +/-4..35% boundaries!)
    is_lethal = (torch.rand(n_samples, generator=g) > 0.5)
    margin = 0.04 + torch.rand(n_samples, generator=g) * 0.45
    eff_hp = torch.where(is_lethal, net_dmg / (1.0 + margin), net_dmg * (1.0 + margin))
    sh_frac = torch.rand(n_samples, generator=g) * 0.35
    hp_b = eff_hp * (1.0 - sh_frac)
    sh_b = eff_hp * sh_frac

    # Speed precedence with multiplicative modifiers (tight +/-3..35% speed margins)
    spd_a = torch.exp(3.0 + torch.rand(n_samples, generator=g) * 4.5)
    mod_a = -0.25 + torch.rand(n_samples, generator=g) * 0.75
    eff_a = spd_a * (1.0 + mod_a)
    a_faster = (torch.rand(n_samples, generator=g) > 0.5)
    s_margin = 0.03 + torch.rand(n_samples, generator=g) * 0.35
    mod_b = -0.25 + torch.rand(n_samples, generator=g) * 0.75
    eff_b = torch.where(a_faster, eff_a / (1.0 + s_margin), eff_a * (1.0 + s_margin))
    spd_b = (eff_b / (1.0 + mod_b)).clamp_min(1.0)

    # Pack into 2-entity [N, 2, 16] + 1-card [N, 1, 12] tensors (zero-vocab random unit symbols)
    ent_num = torch.zeros((n_samples, 2, 16), dtype=torch.float32)
    ent_num[:, 0, 4] = atk_a
    ent_num[:, 0, 8] = spd_a
    ent_num[:, 0, 13] = mod_a
    ent_num[:, 1, 0] = hp_b
    ent_num[:, 1, 6] = def_b
    ent_num[:, 1, 8] = spd_b
    ent_num[:, 1, 9] = sh_b
    ent_num[:, 1, 13] = mod_b

    crd_num = torch.zeros((n_samples, 1, 12), dtype=torch.float32)
    crd_num[:, 0, 0] = power_pct
    crd_num[:, 0, 4] = def_ignore
    crd_num[:, 0, 5] = dmg_bonus

    ent_sym = F.normalize(torch.randn((n_samples, 2, 16), generator=g), dim=-1)
    tag_sym = torch.zeros((n_samples, 2, 16), dtype=torch.float32)
    crd_sym = F.normalize(torch.randn((n_samples, 1, 16), generator=g), dim=-1)
    ctag_sym = torch.zeros((n_samples, 1, 16), dtype=torch.float32)

    return {
        "ent_sym": ent_sym.to(device), "tag_sym": tag_sym.to(device), "ent_num": ent_num.to(device),
        "crd_sym": crd_sym.to(device), "ctag_sym": ctag_sym.to(device), "crd_num": crd_num.to(device),
        "y_lethal": is_lethal.float().to(device),
        "y_speed": a_faster.float().to(device),
    }


def _train_numeric_probe(use_fourier, train_d, test_d, device, steps=1600, bsz=256):
    torch.manual_seed(42)
    d_model = 128
    enc_cfg = default_hybrid_encoder_config(d_model=d_model, sym_dim=16, num_freqs=5)
    head_cfg = default_decision_head_config(d_model=d_model, d_ptr=128)
    enc_p, _ = init_hybrid_encoder_params(cfg=enc_cfg, seed=42, device=device)
    head_p, _ = init_decision_head_params(cfg=head_cfg, seed=43, device=device)
    if not use_fourier:
        # Matched linear-only baseline on raw scaled numeric stats
        lin_e = torch.randn((d_model, 16), device=device) * (2.0 / 144.0) ** 0.5
        lin_c = torch.randn((d_model, 12), device=device) * (2.0 / 140.0) ** 0.5
        params = {"lin_e": lin_e.requires_grad_(True), "lin_c": lin_c.requires_grad_(True)}
        params.update(head_p)
    else:
        params = {**enc_p, **head_p}

    opt = torch.optim.AdamW(params.values(), lr=2e-3, weight_decay=1e-5)
    n_tr = int(train_d["y_lethal"].shape[0])
    a_idx = torch.zeros((bsz, 1), dtype=torch.long, device=device)
    c_idx = torch.zeros((bsz, 1), dtype=torch.long, device=device)
    t_idx = torch.ones((bsz, 1), dtype=torch.long, device=device)
    mask = torch.ones((bsz, 1), dtype=torch.bool, device=device)

    def _fwd(d_slice, b_n):
        ai = a_idx[:b_n] if b_n <= bsz else torch.zeros((b_n, 1), dtype=torch.long, device=device)
        ci = c_idx[:b_n] if b_n <= bsz else torch.zeros((b_n, 1), dtype=torch.long, device=device)
        ti = t_idx[:b_n] if b_n <= bsz else torch.ones((b_n, 1), dtype=torch.long, device=device)
        mk = mask[:b_n] if b_n <= bsz else torch.ones((b_n, 1), dtype=torch.bool, device=device)
        if use_fourier:
            eh = encode_entity_tokens(d_slice["ent_sym"], d_slice["tag_sym"], d_slice["ent_num"], params, enc_cfg)
            ch = encode_skill_cards(d_slice["crd_sym"], d_slice["ctag_sym"], d_slice["crd_num"], params, enc_cfg)
        else:
            eh = F.silu(F.linear(d_slice["ent_num"] / 5000.0, params["lin_e"]))
            ch = F.silu(F.linear(d_slice["crd_num"] / 5.0, params["lin_c"]))
        pooled = eh.mean(dim=1)
        dec = score_legal_candidates(eh, pooled, ch, ai, ci, ti, mk, params, head_cfg, return_pair_h=True)
        aux = predict_mechanics_aux(eh, dec["pair_h"], params)
        return aux["lethal_logits"].squeeze(-1), aux["speed_order_logits"][:, 0, 1]

    for step in range(steps):
        lr = 2e-4 + 0.5 * (2e-3 - 2e-4) * (1.0 + math.cos(math.pi * step / max(steps - 1, 1)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        idx = torch.randint(0, n_tr, (bsz,), device=device)
        sl = {k: v[idx] for k, v in train_d.items()}
        l_log, s_log = _fwd(sl, bsz)
        loss = F.binary_cross_entropy_with_logits(l_log, sl["y_lethal"]) + \
               F.binary_cross_entropy_with_logits(s_log, sl["y_speed"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step()

    frozen = {k: v.detach().requires_grad_(False) for k, v in params.items()}
    sha0 = core_parameter_sha256(frozen)
    with torch.no_grad():
        params.clear()
        params.update(frozen)
        l_log, s_log = _fwd(test_d, int(test_d["y_lethal"].shape[0]))
        l_acc = float(((l_log > 0.0).float() == test_d["y_lethal"]).float().mean().item())
        s_acc = float(((s_log > 0.0).float() == test_d["y_speed"]).float().mean().item())
    assert core_parameter_sha256(frozen) == sha0
    return l_acc, s_acc


def test_numeric_comparison_probe_ge_99pct():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    train_d = _sample_numeric_probe_data(40000, seed=1001, device=device, unseen_scale=False)
    test_d = _sample_numeric_probe_data(2048, seed=9009, device=device, unseen_scale=True)
    t0 = time.perf_counter()
    f_lethal, f_speed = _train_numeric_probe(True, train_d, test_d, device=device, steps=2600)
    l_lethal, l_speed = _train_numeric_probe(False, train_d, test_d, device=device, steps=2600)
    dt = time.perf_counter() - t0
    print(
        "  Numeric Probe (%s, 2048 unseen, %.1fs): Log+Fourier lethal=%.4f speed=%.4f | "
        "PlainLinear lethal=%.4f speed=%.4f" % (device, dt, f_lethal, f_speed, l_lethal, l_speed)
    )
    assert f_lethal >= 0.99, "Log+Fourier lethal accuracy < 99%%: %.4f" % f_lethal
    assert f_speed >= 0.99, "Log+Fourier speed accuracy < 99%%: %.4f" % f_speed
    assert (f_lethal + f_speed) * 0.5 > (l_lethal + l_speed) * 0.5 + 0.10
    print("[PASS] test_numeric_comparison_probe_ge_99pct")


def run_all():
    test_zero_vocab_shape_invariance_catalog_and_entities()
    test_10_unit_autoregressive_coordination_and_zero_vocab_hash()
    test_real_xianmeng_v22_to_v30_hot_catalog_expansion()
    test_numeric_comparison_probe_ge_99pct()
    print("ALL HYBRID ENCODER & DECISION HEADS TESTS PASSED (4/4)")


if __name__ == "__main__":
    run_all()
