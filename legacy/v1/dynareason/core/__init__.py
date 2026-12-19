"""DynaReason Tier-0 ultra-small frozen reasoning core (pure functional, zero classes)."""

from .backbone_presets import (
    BACKBONE_PRESETS, backbone_param_summary, freeze_backbone_params,
    get_backbone_config, init_looped_backbone_params,
)
from .decision_heads import (
    autoregressive_team_decode, default_decision_head_config,
    freeze_decision_head_params, init_coordination_context,
    init_decision_head_params, predict_ctde_value, predict_mechanics_aux,
    score_legal_candidates, update_coordination_context,
)
from .hybrid_encoder import (
    default_hybrid_encoder_config, encode_entity_tokens,
    encode_global_context_token, encode_numeric_tensor, encode_skill_cards,
    featurize_cards_from_kb_records, featurize_entities_from_dicts,
    freeze_hybrid_encoder_params, hash_typed_symbol, init_hybrid_encoder_params,
    orthogonalize_symbol_bank, pool_typed_symbols,
)
from .looped_backbone import (
    compute_ponder_kl_loss, looped_backbone_forward, looped_backbone_step, rms_norm,
)
from .trace_head import (
    CHECK_TYPES, aggregate_kb_slot_attributions, audit_causal_faithfulness,
    decode_constrained_trace, freeze_trace_head_params, init_trace_head_params,
    parse_and_validate_trace, select_check_type,
)

__all__ = [
    "BACKBONE_PRESETS", "backbone_param_summary", "freeze_backbone_params",
    "get_backbone_config", "init_looped_backbone_params",
    "compute_ponder_kl_loss", "looped_backbone_forward", "looped_backbone_step", "rms_norm",
    "default_hybrid_encoder_config", "encode_entity_tokens", "encode_global_context_token",
    "encode_numeric_tensor", "encode_skill_cards", "featurize_cards_from_kb_records",
    "featurize_entities_from_dicts", "freeze_hybrid_encoder_params", "hash_typed_symbol",
    "init_hybrid_encoder_params", "orthogonalize_symbol_bank", "pool_typed_symbols",
    "autoregressive_team_decode", "default_decision_head_config", "freeze_decision_head_params",
    "init_coordination_context", "init_decision_head_params", "predict_ctde_value",
    "predict_mechanics_aux", "score_legal_candidates", "update_coordination_context",
    "CHECK_TYPES", "init_trace_head_params", "freeze_trace_head_params",
    "aggregate_kb_slot_attributions", "select_check_type",
    "decode_constrained_trace", "parse_and_validate_trace", "audit_causal_faithfulness",
]
