"""Pure-functional tests & controlled SFT-only vs Paired-CF ablation on RTX 2080Ti (0 class)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EVAL_DIR = REPO_ROOT / "eval_data"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dynareason_v2.compiler.cf_world_gen import (  # noqa: E402
    CF_CATEGORIES,
    generate_cf_episodes,
    verify_zero_vocab_overlap,
)
from dynareason_v2.compiler.hyper_compiler import (  # noqa: E402
    compile_shard_from_features,
    init_hyper_compiler_params,
)
from dynareason_v2.compiler.meta_losses import (  # noqa: E402
    abstain_zero_drift_loss,
    assert_frozen_core_invariants,
    combine_meta_losses,
    compute_frozen_core_sha256,
    fact_margin_loss,
    paired_cf_flip_loss,
    router_isotropy_64way_loss,
)
from dynareason_v2.compiler.shard_encoder import encode_shard_features  # noqa: E402
from dynareason_v2.eval.datasets import FORBIDDEN_LEAK_TERMS, load_eval_suite  # noqa: E402
from dynareason_v2.moe.fact_expert import forward_fact_expert_single  # noqa: E402
from dynareason_v2.moe.hook_layer import (  # noqa: E402
    forward_ontology_moe_hook,
    init_hook_layer_params,
    pack_bank_for_forward,
)
from dynareason_v2.ontology.schema import validate_snapshot  # noqa: E402


def test_cf_world_generator_zero_leakage_and_coverage() -> None:
    episodes = generate_cf_episodes(40, seed=20261219)
    assert len(episodes) == 40
    assert {ep["category"] for ep in episodes} == set(CF_CATEGORIES)
    assert sum(1 for ep in episodes if ep["lang"] == "zh") == 20
    assert sum(1 for ep in episodes if ep["lang"] == "en") == 20

    eval_cf = load_eval_suite(EVAL_DIR, "ontology_cf_v1")
    eval_eids = [e["id"] for row in eval_cf for e in row.get("ontology_world", {}).get("entities", ())]
    assert verify_zero_vocab_overlap(episodes, list(FORBIDDEN_LEAK_TERMS) + eval_eids) == []

    for ep in episodes:
        assert validate_snapshot(ep["snap_a"]) == ()
        assert validate_snapshot(ep["snap_b"]) == ()
        if ep["expected_abstain"]:
            assert ep["ans_a"] == ep["ans_b"]
        else:
            assert ep["ans_a"] != ep["ans_b"]
            assert ep["snap_a"]["ontology_sha256"] != ep["snap_b"]["ontology_sha256"]


def _init_frozen_mini_core(d_model: int, num_classes: int, device: torch.device) -> tuple[dict[str, torch.Tensor], str]:
    g = torch.Generator(device="cpu").manual_seed(777)
    core = {
        "ffn_w": (torch.randn(d_model, d_model, generator=g) * 0.1).to(device).requires_grad_(False),
        "cls_head": (torch.randn(num_classes, d_model, generator=g) * 0.5).to(device).requires_grad_(False),
    }
    return core, compute_frozen_core_sha256(core)


def _run_ablation_mode(mode: str, device: torch.device, steps: int = 160) -> dict[str, float]:
    d_model, router_dim, rank_rule, fact_dim, num_classes = 32, 16, 4, 16, 4
    core, core_sha = _init_frozen_mini_core(d_model, num_classes, device)

    h_phi = {
        k: v.detach().to(device).requires_grad_(True)
        for k, v in init_hyper_compiler_params(
            enc_dim=32, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, num_hook_layers=1, hidden_dim=48, seed=11
        ).items()
    }
    hook_raw = init_hook_layer_params(d_model, router_dim, fact_dim, tier2_dim=8, seed=13, init_gamma=0.6, init_tau_router=10.0, init_tau_fact=8.0, init_bias_fact=-2.0)
    hook = {
        "router": {k: v.detach().to(device).requires_grad_(True) for k, v in hook_raw["router"].items()},
        "fact_query": {k: v.detach().to(device).requires_grad_(True) for k, v in hook_raw["fact_query"].items()},
        "gamma": hook_raw["gamma"].detach().to(device).requires_grad_(True),
        "tier2_q": hook_raw["tier2_q"].detach().to(device).requires_grad_(False),
        "tier2_out": hook_raw["tier2_out"].detach().to(device).requires_grad_(False),
        "tier2_gamma": hook_raw["tier2_gamma"].detach().to(device).requires_grad_(False),
    }
    trainable = list(h_phi.values()) + list(hook["router"].values()) + list(hook["fact_query"].values()) + [hook["gamma"]]
    opt = torch.optim.AdamW(trainable, lr=1e-2)

    # Pre-encode FULL shard banks of 12 paired episodes (covering all 4 CF categories!) once before training
    episodes = generate_cf_episodes(20, seed=99, buckets_per_group=1)
    cf_eps = [ep for ep in episodes if not ep["expected_abstain"]][:12]
    pre_a = [
        [(s["shard_id"], s["shard_sha256"], encode_shard_features(s, enc_dim=32, router_dim=router_dim, fact_dim=fact_dim, device=device)) for s in ep["shards_a"]]
        for ep in cf_eps
    ]
    pre_b = [
        [(s["shard_id"], s["shard_sha256"], encode_shard_features(s, enc_dim=32, router_dim=router_dim, fact_dim=fact_dim, device=device)) for s in ep["shards_b"]]
        for ep in cf_eps
    ]

    g_in = torch.Generator(device="cpu").manual_seed(2026)
    h_cf = F.normalize(torch.randn(len(cf_eps), d_model, generator=g_in), dim=-1).to(device)
    h_abs = F.normalize(torch.randn(8, d_model, generator=g_in), dim=-1).to(device)
    y_a = torch.zeros(len(cf_eps), dtype=torch.long, device=device)
    y_b = torch.tensor([1 + (i % 3) for i in range(len(cf_eps))], dtype=torch.long, device=device)

    first_loss, last_loss = 0.0, 0.0
    for step in range(steps):
        opt.zero_grad()
        logits_a_list, logits_b_list, all_rkeys, fact_gate_list = [], [], [], []

        for i in range(len(cf_eps)):
            comp_a = [
                compile_shard_from_features(sid, ssha, ft, h_phi, num_hook_layers=1, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype="F32", differentiable=True)
                for sid, ssha, ft in pre_a[i]
            ]
            comp_b = [
                compile_shard_from_features(sid, ssha, ft, h_phi, num_hook_layers=1, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype="F32", differentiable=True)
                for sid, ssha, ft in pre_b[i]
            ]
            for sh in comp_a:
                all_rkeys.append(sh["tensors"]["router_key"])

            hi = h_cf[i : i + 1]
            ffn_i = F.linear(hi, core["ffn_w"])
            out_a, _ = forward_ontology_moe_hook(hi, ffn_i, hook, pack_bank_for_forward(comp_a, device=device), layer_idx=0, top_k=len(comp_a))
            out_b, _ = forward_ontology_moe_hook(hi, ffn_i, hook, pack_bank_for_forward(comp_b, device=device), layer_idx=0, top_k=len(comp_b))
            logits_a_list.append(F.linear(out_a, core["cls_head"]))
            logits_b_list.append(F.linear(out_b, core["cls_head"]))

            if i < 4 and comp_a[0]["tensors"]["fact_mask"].shape[0] >= 2:
                t0 = comp_a[0]["tensors"]
                _, fg = forward_fact_expert_single(hi, hook["fact_query"], t0["fact_k_subj"], t0["fact_k_rel"], t0["fact_v_obj"], t0["fact_mask"])
                fact_gate_list.append(fg[:, :2])

        la = torch.cat(logits_a_list, dim=0)
        lb = torch.cat(logits_b_list, dim=0)

        abs_shards = [
            compile_shard_from_features(sid, ssha, ft, h_phi, num_hook_layers=1, d_model=d_model, router_dim=router_dim, rank_rule=rank_rule, fact_dim=fact_dim, weight_dtype="F32", differentiable=True)
            for j in range(2)
            for sid, ssha, ft in pre_a[j][:2]
        ]
        ffn_abs = F.linear(h_abs, core["ffn_w"])
        base_abs_logits = F.linear(h_abs + ffn_abs, core["cls_head"])
        out_abs, diag_abs = forward_ontology_moe_hook(h_abs, ffn_abs, hook, pack_bank_for_forward(abs_shards, device=device), layer_idx=0, top_k=2)
        onto_abs_logits = F.linear(out_abs, core["cls_head"])

        if mode == "sft_only":
            loss = F.cross_entropy(la, y_a)
        else:
            cf_out = paired_cf_flip_loss(la, lb, y_a, y_b, margin=2.0, contrast_weight=0.8)
            abs_out = abstain_zero_drift_loss(onto_abs_logits, base_abs_logits, diag_abs["abstain_prob"], gate_weight=2.0)
            fg_cat = torch.cat(fact_gate_list, dim=0)
            pm = torch.zeros_like(fg_cat, dtype=torch.bool)
            pm[:, 0] = True
            f_out = fact_margin_loss(fg_cat, pm, margin=0.75)
            iso_out = router_isotropy_64way_loss(torch.stack(all_rkeys, dim=0), num_ways=64)
            loss, _ = combine_meta_losses(cf_out, abs_out, f_out, iso_out, w_cf=2.5, w_abstain=5.0, w_fact=0.1, w_iso=0.05)

        loss.backward()
        assert_frozen_core_invariants(core, core_sha)
        opt.step()
        assert_frozen_core_invariants(core, core_sha)
        if step == 0:
            first_loss = float(loss.detach().item())
        last_loss = float(loss.detach().item())

    with torch.no_grad():
        both_flip = ((la.argmax(dim=-1) == y_a) & (lb.argmax(dim=-1) == y_b)).float().mean().item()
        abs_kl = F.kl_div(F.log_softmax(onto_abs_logits, dim=-1), F.softmax(base_abs_logits, dim=-1), reduction="batchmean").item()
        abs_prob = diag_abs["abstain_prob"].mean().item()
    return {"first_loss": first_loss, "last_loss": last_loss, "cf_flip_rate": both_flip, "abstain_kl": abs_kl, "abstain_prob": abs_prob}


def test_controlled_ablation_paired_cf_beats_sft_only_and_zero_drift() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sft = _run_ablation_mode("sft_only", dev, steps=200)
    hybrid = _run_ablation_mode("hybrid_4term", dev, steps=200)

    assert hybrid["last_loss"] < hybrid["first_loss"], "4-term meta-loss failed to converge"
    assert hybrid["cf_flip_rate"] >= 0.90, f"Hybrid CF flip rate too low: {hybrid}"
    assert hybrid["cf_flip_rate"] - sft["cf_flip_rate"] >= 0.50, f"Expected large CF gain over SFT-only: hybrid={hybrid}, sft={sft}"
    assert hybrid["abstain_kl"] < 1e-4, f"Abstain KL drift too high: {hybrid['abstain_kl']}"
    assert hybrid["abstain_prob"] > 0.95


def test_meta_loss_modules_pure_functional_and_line_budget() -> None:
    paths = [
        SRC_DIR / "dynareason_v2" / "compiler" / "cf_world_gen.py",
        SRC_DIR / "dynareason_v2" / "compiler" / "meta_losses.py",
        SRC_DIR / "dynareason_v2" / "compiler" / "hyper_compiler.py",
        Path(__file__),
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert len(text.splitlines()) <= 400, f"{path} exceeds 400 lines"
        tree = ast.parse(text, filename=str(path))
        classes = [n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        assert not classes, f"Disallowed class in {path}: {classes}"
