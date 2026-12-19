"""Procedural Combat Ruleset Generator, Engine, Oracle, Models & Meta-Losses (Initiative 4)."""

from .cf_pairs import (
    MUTATION_TYPES, generate_cf_triplet_sample, mutate_ruleset_cf, mutate_ruleset_irrelevant,
)
from .combat_featurizer import (
    CARD_NUM_DIM, ENT_NUM_DIM, GLOBAL_NUM_DIM, KB_FACT_DIM, SYM_DIM,
    collate_combat_batch, featurize_combat_instance,
)
from .combat_model import (
    forward_combat_reasoner, freeze_combat_reasoner, init_combat_reasoner,
)
from .eval_meta import (
    full_audit_meta_v1, neural_team_actions_10v10,
    play_10v10_match_vs_heuristic, render_meta_v1_markdown,
    static_heuristic_team_actions,
)
from .meta_losses import (
    balanced_tactic_loss, compute_joint_meta_loss, disjoint_invariance_loss,
    distill_policy_value_loss, masked_log_softmax_probs, mechanics_dynamics_loss,
    paired_cf_flip_loss,
)
from .ruleset_gen import (
    CARD_ARCHETYPES, SCALE_CONFIGS, TACTIC_FAMILIES, extract_ruleset_symbols,
    generate_procedural_ruleset, kb_v2_to_ruleset, ruleset_to_kb_v2,
)
from .sim_engine import (
    battle_state_hash, clone_battle_state, estimate_action_mechanics,
    evaluate_state_value, init_battle_state, legal_actions_for_unit, resolve_turn,
)
from .train_meta import run_curriculum_meta_training
from .meta_ppo import check_dual_gate_promotion, run_meta_rl_selfplay
from .meta_ppo_rollout import collect_selfplay_rollouts, evaluate_h2h_mirrored
from .sim_oracle import (
    batch_generate_oracle_samples, compute_oracle_sample, greedy_team_actions,
    random_team_actions, score_action_1ply, sm_mcts_oracle,
)

__all__ = [
    "SCALE_CONFIGS", "CARD_ARCHETYPES", "TACTIC_FAMILIES", "MUTATION_TYPES",
    "SYM_DIM", "ENT_NUM_DIM", "CARD_NUM_DIM", "GLOBAL_NUM_DIM", "KB_FACT_DIM",
    "generate_procedural_ruleset", "ruleset_to_kb_v2", "kb_v2_to_ruleset", "extract_ruleset_symbols",
    "clone_battle_state", "init_battle_state", "legal_actions_for_unit",
    "estimate_action_mechanics", "resolve_turn", "evaluate_state_value", "battle_state_hash",
    "score_action_1ply", "greedy_team_actions", "random_team_actions",
    "compute_oracle_sample", "sm_mcts_oracle", "batch_generate_oracle_samples",
    "mutate_ruleset_cf", "mutate_ruleset_irrelevant", "generate_cf_triplet_sample",
    "featurize_combat_instance", "collate_combat_batch",
    "init_combat_reasoner", "freeze_combat_reasoner", "forward_combat_reasoner",
    "masked_log_softmax_probs", "balanced_tactic_loss", "distill_policy_value_loss",
    "paired_cf_flip_loss", "disjoint_invariance_loss", "mechanics_dynamics_loss",
    "compute_joint_meta_loss",
    "static_heuristic_team_actions", "neural_team_actions_10v10",
    "play_10v10_match_vs_heuristic", "full_audit_meta_v1", "render_meta_v1_markdown",
    "run_curriculum_meta_training",
    "collect_selfplay_rollouts", "evaluate_h2h_mirrored",
    "check_dual_gate_promotion", "run_meta_rl_selfplay",
]
