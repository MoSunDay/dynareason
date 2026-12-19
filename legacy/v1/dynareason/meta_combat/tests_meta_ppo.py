"""Unit & Parity Tests for Frozen-KB-Randomization Meta-RL Self-Play (TODO #16).

Pure functional test suite (zero classes; strictly <= 400 lines).
"""

import torch

from dynareason.meta_combat.combat_model import (
    freeze_combat_reasoner, init_combat_reasoner,
)
from dynareason.meta_combat.eval_meta import _eval_pool_at_T
from dynareason.meta_combat.meta_ppo import (
    _clone_trainable, _ppo_and_cf_update, check_dual_gate_promotion,
)
from dynareason.meta_combat.meta_ppo_rollout import (
    collect_selfplay_rollouts, evaluate_h2h_mirrored,
)
from dynareason.meta_combat.tests_meta_losses import build_cf_triplet_pool


def test_rollout_coord_grad_and_dual_gate_rejection():
    params, cfg = init_combat_reasoner("micro", seed=17, device="cpu", n_unique_layers=1)
    frozen = freeze_combat_reasoner(params)
    learner = _clone_trainable(frozen, "cpu")

    # 1. Self-play H2H symmetry: identical models on mirrored side-swapped worlds -> exact 50.0%
    h2h_self = evaluate_h2h_mirrored(
        frozen, frozen, cfg, world_seeds=[970001, 970002], num_steps=2,
        device="cpu", max_turns=6, chunk_size=4,
    )
    assert abs(h2h_self["win_rate"] - 0.5) < 1e-6, "Mirrored self-vs-self must be exact 0.50: %s" % h2h_self

    # 2. Frozen-KB-Randomization rollout + differentiable coord GRU + PPO + CF aux
    trans, info = collect_selfplay_rollouts(
        learner, frozen, frozen, cfg, world_seeds=[830001, 830002],
        num_steps=2, device="cpu", max_turns=4,
    )
    assert len(trans) > 0 and info["games"] == 2
    cf_pool = build_cf_triplet_pool(8, base_seed=720000, scale="10v10", workers=1)
    opt = torch.optim.AdamW(learner.values(), lr=1e-3)
    g = torch.Generator(device="cpu").manual_seed(3)
    coord_before = learner["hd.coord.act_proj.w"].detach().clone()
    upd = _ppo_and_cf_update(
        learner, frozen, cfg, opt, trans[:16], cf_pool,
        beta_kl=0.02, target_kl=0.2, device="cpu", g=g,
        num_steps=2, ppo_epochs=1, mb_size=8, cf_aux_steps=1, cf_bsz=4,
    )
    assert upd["beta_kl"] > 0.0 and torch.isfinite(torch.tensor(upd["ppo_loss"]))
    assert float((learner["hd.coord.act_proj.w"] - coord_before).abs().max().item()) > 0.0, (
        "hd.coord.* must receive live PPO gradients via differentiable coord_ctx replay!"
    )

    # 3. Dual-gate must REJECT an untrained random policy (CF < 92% & H2H ~ 50%)
    ref_cf = _eval_pool_at_T(frozen, cfg, cf_pool[:4], device="cpu", num_steps=2)
    ev = check_dual_gate_promotion(
        freeze_combat_reasoner(learner), frozen, cfg, cf_pool[:4], [970001],
        ref_cf, device="cpu", num_steps=2, h2h_chunk=2,
    )
    assert not ev["promoted"], "Dual-gate must reject unpromoted random candidate!"
    print("[PASS] test_rollout_coord_grad_and_dual_gate_rejection (sym=%.2f, trans=%d)" % (
        h2h_self["win_rate"], len(trans),
    ))


if __name__ == "__main__":
    test_rollout_coord_grad_and_dual_gate_rejection()
    print("ALL META-PPO UNIT TESTS PASSED (1/1)")
