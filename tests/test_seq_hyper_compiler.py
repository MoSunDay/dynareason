"""Unit and gate tests for sequence-level multi-token pure-weight HyperCompiler H_phi (0 class)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

from dynareason_v2.compiler.meta_losses import assert_frozen_core_invariants, compute_frozen_core_sha256
from dynareason_v2.compiler.seq_hyper_compiler import (
    compile_seq_delta_to_dkwp_v2,
    compile_seq_shard_from_features,
    compile_seq_shards_to_dkw_v2,
    compute_router_max_cos,
    compute_seq_h_phi_sha256,
    encode_seq_shard_features,
    init_seq_hyper_compiler_params,
    sequence_cf_joint_loss,
)
from dynareason_v2.moe.hook_layer import forward_ontology_moe_hook, init_hook_layer_params, pack_bank_for_forward
from dynareason_v2.protocol.dkw_v2 import apply_dkwp_v2, load_and_verify_dkw_v2

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mini_tokenize(text: str, vocab_size: int = 48) -> list[int]:
    toks = [t for t in text.replace("<", " <").replace(">", "> ").split() if t]
    return [4 + (int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16) % (vocab_size - 4)) for tok in toks]


def _make_mini_backbone(d_model: int = 64, vocab_size: int = 48, seed: int = 11) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d_model, d_model, generator=g, dtype=torch.float32))
    embed_w = q[:vocab_size].contiguous()
    embed_w.requires_grad_(False)
    core_params = {"embed_w": embed_w}
    return {"embed_w": embed_w, "core_params": core_params, "core_sha256": compute_frozen_core_sha256(core_params), "d_model": d_model, "vocab_size": vocab_size}


def _mini_ctx_seq(embed_w: torch.Tensor, prefix_ids: Sequence[int], val_ids: Sequence[int]) -> torch.Tensor:
    """Deterministic frozen sequential hidden states h_t = normalize(0.35*prefix_mean + 0.65*prev_tok + step_rot)."""
    pref_vec = F.normalize(embed_w[list(prefix_ids)].mean(dim=0), dim=0, eps=1e-8)
    states = []
    for step in range(len(val_ids)):
        cur_v = pref_vec if step == 0 else embed_w[int(val_ids[step - 1])]
        step_rot = torch.roll(pref_vec, shifts=step + 1, dims=0)
        h_t = F.normalize(0.30 * pref_vec + 0.55 * cur_v + 0.45 * step_rot, dim=0, eps=1e-8)
        states.append(h_t)
    return torch.stack(states, dim=0)


def _mini_decode_autoregressive(
    embed_w: torch.Tensor,
    prompt_ids: Sequence[int],
    hook_layer: Mapping[str, Any],
    bank: Mapping[str, Any] | None,
    *,
    num_tokens: int,
    abstain_threshold: float,
) -> list[int]:
    pref_vec = F.normalize(embed_w[list(prompt_ids)].mean(dim=0), dim=0, eps=1e-8)
    gen: list[int] = []
    for step in range(num_tokens):
        cur_v = pref_vec if step == 0 else embed_w[gen[-1]]
        step_rot = torch.roll(pref_vec, shifts=step + 1, dims=0)
        h_t = F.normalize(0.30 * pref_vec + 0.55 * cur_v + 0.45 * step_rot, dim=0, eps=1e-8).view(1, 1, -1)
        h_out, _ = forward_ontology_moe_hook(
            h_t, torch.zeros_like(h_t), hook_layer, bank, layer_idx=0, top_k=1, abstain_threshold=abstain_threshold
        )
        logits = F.linear(h_out[0, 0], embed_w)
        gen.append(int(logits.argmax(dim=-1).item()))
    return gen


def test_seq_dkw_dkwp_v2_roundtrip_zero_opt_and_fm1() -> None:
    bb = _make_mini_backbone(d_model=64, vocab_size=48, seed=101)
    h_phi = init_seq_hyper_compiler_params(d_model=64, router_dim=32, rank_rule=4, fact_dim=32, num_hook_layers=2, max_seq_steps=16, seed=7)
    assert len(compute_seq_h_phi_sha256(h_phi)) == 64

    shards_a = [
        {"shard_id": "dom_alpha_proxy", "rule_summary": "alpha port", "seq_facts": [{"subject": "alpha_proxy", "relation": "listen_port", "value_text": "5021 <kb_cite> alpha_proxy </kb_cite>"}]},
        {"shard_id": "dom_beta_cache", "rule_summary": "beta cmd", "seq_facts": [{"subject": "beta_cache", "relation": "reload_cmd", "value_text": "reload --strict <kb_cite> beta_cache </kb_cite>"}]},
        {"shard_id": "dom_gamma_waf", "rule_summary": "gamma acl", "seq_facts": [{"subject": "gamma_waf", "relation": "policy_rule", "value_text": "deny-shell <kb_cite> gamma_waf </kb_cite>"}]},
    ]
    dkw_bytes, hdr_a, compiled = compile_seq_shards_to_dkw_v2(
        shards_a, h_phi, tokenize_fn=_mini_tokenize, embed_w=bb["embed_w"],
        compatible_core_sha256=bb["core_sha256"], hook_layers=(0, 1),
        d_model=64, router_dim=32, rank_rule=4, fact_dim=32,
        ontology_sha256="a" * 64, max_seq_steps=16, weight_dtype="BF16",
    )
    assert all(c["optimizer_steps"] == 0 for c in compiled.values())
    bundle_a = load_and_verify_dkw_v2(dkw_bytes, expected_core_sha256=bb["core_sha256"])
    assert len(bundle_a["shards"]) == 3 and compute_router_max_cos(bundle_a["shards"]) < 0.75

    dirty_b = [{"shard_id": "dom_alpha_proxy", "rule_summary": "alpha port v2", "seq_facts": [{"subject": "alpha_proxy", "relation": "listen_port", "value_text": "9042 <kb_cite> alpha_proxy </kb_cite>"}]}]
    dkwp_bytes, hdr_b = compile_seq_delta_to_dkwp_v2(
        base_bundle=bundle_a, dirty_shards=dirty_b, tombstone_shard_ids=["dom_gamma_waf"],
        h_phi=h_phi, tokenize_fn=_mini_tokenize, embed_w=bb["embed_w"],
        hook_layers=(0, 1), d_model=64, router_dim=32, rank_rule=4, fact_dim=32,
        ontology_sha256="b" * 64, max_seq_steps=16, weight_dtype="BF16",
    )
    bundle_b = apply_dkwp_v2(bundle_a, dkwp_bytes, expected_core_sha256=bb["core_sha256"])
    assert hdr_b["target_kb_sha256"] != hdr_a["kb_sha256"] and set(bundle_b["shards"].keys()) == {"dom_alpha_proxy", "dom_beta_cache"}
    assert_frozen_core_invariants(bb["core_params"], bb["core_sha256"])


def test_card_free_multitoken_world_ab_flip_and_zero_unrelated_drift() -> None:
    d_model = 64
    bb = _make_mini_backbone(d_model=d_model, vocab_size=48, seed=202)
    ew = bb["embed_w"]
    h_phi = init_seq_hyper_compiler_params(d_model=d_model, router_dim=d_model, rank_rule=4, fact_dim=d_model, num_hook_layers=1, max_seq_steps=12, seed=9)
    hook = init_hook_layer_params(d_model, d_model, d_model, seed=17, init_gamma=1.5, init_tau_router=14.0, init_tau_fact=42.0, init_bias_fact=-34.0)
    eye = torch.eye(d_model, dtype=torch.float32)
    with torch.no_grad():
        for k in ("rule_basis_gate", "rule_basis_up", "rule_basis_down", "seq_val_w2", "seq_step_k_subj"):
            h_phi[k].zero_()
        h_phi["router_sem_w"].copy_(eye)
        h_phi["seq_ctx_proj"].copy_(eye)
        h_phi["seq_prev_proj"].copy_(eye)
        h_phi["seq_rel_proj"].zero_()
        h_phi["seq_val_direct_scale"].fill_(16.0)
        hook["fact_query"]["q_subj"].copy_(eye)
        hook["fact_query"]["q_rel"].copy_(eye)

    # Canonical compile-time context encoder matches frozen backbone prefix states (opt == 0)
    def ctx_fn(canon: str, val_ids: Sequence[int]) -> torch.Tensor:
        return _mini_ctx_seq(ew, _mini_tokenize(canon), val_ids)

    shard_a = {"shard_id": "dom_cobalt", "rule_summary": "cobalt", "seq_facts": [{"subject": "cobalt", "relation": "listen_port", "value_text": "p4260 cite_cobalt end_tag"}]}
    shard_b = {"shard_id": "dom_cobalt", "rule_summary": "cobalt", "seq_facts": [{"subject": "cobalt", "relation": "listen_port", "value_text": "p8514 cite_cobalt end_tag"}]}
    tok_a = _mini_tokenize("p4260 cite_cobalt end_tag")
    tok_b = _mini_tokenize("p8514 cite_cobalt end_tag")
    prompt_ids = _mini_tokenize("cobalt listen_port =")

    # Align router_q to match entity prompt while abstaining on unrelated orthogonal prompt
    feats_a = encode_seq_shard_features(shard_a, tokenize_fn=_mini_tokenize, embed_w=ew, ctx_encode_fn=ctx_fn, router_dim=d_model, max_seq_steps=12)
    with torch.no_grad():
        hook["router"]["q_proj"].copy_(torch.outer(feats_a["sem_anchor"], F.normalize(ew[prompt_ids].mean(dim=0), dim=0)))
        # Match k_rel to h_t for exact min-AND conjunction on miniature backbone
        h_phi["seq_prev_proj"].zero_()
        h_phi["seq_rel_proj"].copy_(eye)
        hook["fact_query"]["q_rel"].copy_(torch.outer(feats_a["rel_vecs"][0], F.normalize(ew[prompt_ids].mean(dim=0), dim=0)))
        hook["fact_query"]["bias"].fill_(-28.0)

    dkw_a, _, _ = compile_seq_shards_to_dkw_v2(
        [shard_a], h_phi, tokenize_fn=_mini_tokenize, embed_w=ew, ctx_encode_fn=ctx_fn,
        compatible_core_sha256=bb["core_sha256"], hook_layers=(0,), d_model=d_model,
        router_dim=d_model, rank_rule=4, fact_dim=d_model, ontology_sha256="1" * 64, max_seq_steps=12, weight_dtype="F32",
    )
    bundle_a = load_and_verify_dkw_v2(dkw_a, expected_core_sha256=bb["core_sha256"])
    dkwp_b, _ = compile_seq_delta_to_dkwp_v2(
        base_bundle=bundle_a, dirty_shards=[shard_b], tombstone_shard_ids=[], h_phi=h_phi,
        tokenize_fn=_mini_tokenize, embed_w=ew, ctx_encode_fn=ctx_fn, hook_layers=(0,),
        d_model=d_model, router_dim=d_model, rank_rule=4, fact_dim=d_model, ontology_sha256="2" * 64, max_seq_steps=12, weight_dtype="F32",
    )
    bundle_b = apply_dkwp_v2(bundle_a, dkwp_b, expected_core_sha256=bb["core_sha256"])

    # Unmounted baseline cannot guess counterfactual tokens
    gen_0 = _mini_decode_autoregressive(ew, prompt_ids, hook, None, num_tokens=len(tok_a), abstain_threshold=0.25)
    assert gen_0 != tok_a and gen_0 != tok_b

    # Card-free pure-weight World A -> World B hot-swap flip
    gen_a = _mini_decode_autoregressive(ew, prompt_ids, hook, pack_bank_for_forward(bundle_a), num_tokens=len(tok_a), abstain_threshold=0.25)
    gen_b = _mini_decode_autoregressive(ew, prompt_ids, hook, pack_bank_for_forward(bundle_b), num_tokens=len(tok_b), abstain_threshold=0.25)
    assert gen_a == tok_a and gen_b == tok_b

    # Unrelated orthogonal query abstains with exact 0.0 drift
    h_unrel = F.normalize(ew[40] + ew[41], dim=0).view(1, 1, -1)
    h_base, _ = forward_ontology_moe_hook(h_unrel, torch.zeros_like(h_unrel), hook, None, layer_idx=0, top_k=1, abstain_threshold=0.45)
    h_with, _ = forward_ontology_moe_hook(h_unrel, torch.zeros_like(h_unrel), hook, pack_bank_for_forward(bundle_b), layer_idx=0, top_k=1, abstain_threshold=0.45)
    assert torch.allclose(h_base, h_with, atol=1e-6)
    assert_frozen_core_invariants(bb["core_params"], bb["core_sha256"])


def test_sequence_cf_joint_loss_grads_stay_outside_frozen_core() -> None:
    bb = _make_mini_backbone(d_model=64, vocab_size=48, seed=303)
    ew = bb["embed_w"]
    h_phi = init_seq_hyper_compiler_params(d_model=64, router_dim=32, rank_rule=4, fact_dim=32, num_hook_layers=1, max_seq_steps=8, seed=3)
    h_phi["seq_val_direct_scale"].requires_grad_(True)
    hook = init_hook_layer_params(64, 32, 32, seed=5, init_gamma=1.0, init_tau_fact=16.0, init_bias_fact=-2.0)
    hook["gamma"].requires_grad_(True)

    sh_a = {"shard_id": "dom_x", "rule_summary": "x", "seq_facts": [{"subject": "x", "relation": "r", "value_text": "a1 b2"}]}
    sh_b = {"shard_id": "dom_x", "rule_summary": "x", "seq_facts": [{"subject": "x", "relation": "r", "value_text": "c3 d4"}]}
    fa = encode_seq_shard_features(sh_a, tokenize_fn=_mini_tokenize, embed_w=ew, router_dim=32, max_seq_steps=8)
    fb = encode_seq_shard_features(sh_b, tokenize_fn=_mini_tokenize, embed_w=ew, router_dim=32, max_seq_steps=8)
    ca = compile_seq_shard_from_features(fa, h_phi, num_hook_layers=1, d_model=64, router_dim=32, rank_rule=4, fact_dim=32, weight_dtype="F32", differentiable=True)
    cb = compile_seq_shard_from_features(fb, h_phi, num_hook_layers=1, d_model=64, router_dim=32, rank_rule=4, fact_dim=32, weight_dtype="F32", differentiable=True)
    h_seq = torch.randn(1, 2, 64)
    ha, da = forward_ontology_moe_hook(h_seq, torch.zeros_like(h_seq), hook, pack_bank_for_forward([ca]), layer_idx=0, top_k=1)
    hb, _ = forward_ontology_moe_hook(h_seq, torch.zeros_like(h_seq), hook, pack_bank_for_forward([cb]), layer_idx=0, top_k=1)
    la, lb = F.linear(ha, ew), F.linear(hb, ew)
    ya, yb = torch.tensor([_mini_tokenize("a1 b2")]), torch.tensor([_mini_tokenize("c3 d4")])
    loss, metrics = sequence_cf_joint_loss(la, lb, ya, yb, la[:, -1], la[:, -1].detach(), da["abstain_prob"].mean(dim=-1), torch.stack([ca["tensors"]["router_key"], cb["tensors"]["router_key"]]))
    loss.backward()
    assert math.isfinite(metrics["total"])
    assert hook["gamma"].grad is not None and h_phi["seq_val_direct_scale"].grad is not None
    assert_frozen_core_invariants(bb["core_params"], bb["core_sha256"])


def test_seq_hyper_compiler_eval_report_meets_08_3_gates() -> None:
    report_path = REPO_ROOT / "reports" / "seq_hyper_compiler_eval.json"
    assert report_path.exists(), f"Missing {report_path}"
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["ok"] is True and rep["optimizer_steps_on_compile_and_reload"] == 0 and rep["core_immutable"] is True
    assert float(rep["card_free_multitoken_exact_acc"]) >= 0.85 and float(rep["unmounted_baseline_acc"]) == 0.0
    assert float(rep["unrelated_top1_drift_rate"]) <= 0.005 and float(rep["fm1_router_max_cos"]) < 0.75
