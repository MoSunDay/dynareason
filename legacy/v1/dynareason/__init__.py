"""DynaReason: frozen small reasoning core + external KB -> dynamic weights."""

from .kb_ast import evaluate_predicate_ast, extract_ast_refs, validate_predicate_ast
from .kb_diff import (
    diff_states, diff_subset, extract_record_refs,
    make_overlay_patch, validate_overlay_patch,
)
from .kb_replay import (
    active_records, decode_kb_log, encode_kb_log, export_kb_snapshot,
    get_record, load_kb_snapshot, query_by_entity, rebuild_kb_state,
    state_at_kb_snapshot,
)
from .kb_schema import (
    ACTIVE, CARD_CATEGORIES, DELETED, EFFECT_KINDS, INVALIDATED,
    RECORD_KINDS, RULE_TYPES, VALUE_TYPES, canonical_hash, canonical_json,
    kb_state_hash, leaf_entry_hash, make_effect_card, make_entity_attr,
    make_global_rule, make_relation_edge, records_hash_from_leaves,
    validate_record,
)
from .kb_store import (
    apply_kb_operation, apply_overlay_patch, bulk_insert_records,
    create_kb_snapshot, delete_record, insert_record, invalidate_record,
    new_kb_state, rollback_kb, update_record,
)

from .eval_harness import DEFAULT_THRESHOLDS, run_kb_eval_harness
from .eval_metrics import (
    core_parameter_hashes, core_parameter_sha256, diff_parameter_hashes,
    kl_divergence, latency_percentiles, source_tree_sha256, tensor_dict_footprint,
)
from .eval_report import render_eval_markdown, write_eval_artifacts

from .runtime_state import (
    audit_three_tier_isolation, make_three_tier_runtime, make_tier0_frozen_core,
    make_tier1_compiled_kb, make_tier2_episode_state, reset_tier2_episode,
    step_tier2_kv, step_tier2_observation, swap_tier1_kb_weights,
)

__all__ = [
    "ACTIVE", "DELETED", "INVALIDATED", "RECORD_KINDS", "VALUE_TYPES",
    "CARD_CATEGORIES", "RULE_TYPES", "EFFECT_KINDS",
    "validate_predicate_ast", "evaluate_predicate_ast", "extract_ast_refs",
    "validate_record", "make_entity_attr", "make_relation_edge",
    "make_effect_card", "make_global_rule", "canonical_json", "canonical_hash",
    "leaf_entry_hash", "records_hash_from_leaves", "kb_state_hash",
    "extract_record_refs", "diff_subset", "diff_states",
    "make_overlay_patch", "validate_overlay_patch",
    "new_kb_state", "apply_kb_operation", "insert_record", "bulk_insert_records",
    "update_record", "delete_record", "invalidate_record",
    "apply_overlay_patch", "create_kb_snapshot", "rollback_kb",
    "active_records", "get_record", "query_by_entity",
    "encode_kb_log", "decode_kb_log", "export_kb_snapshot", "load_kb_snapshot",
    "rebuild_kb_state", "state_at_kb_snapshot",
    "DEFAULT_THRESHOLDS", "run_kb_eval_harness",
    "core_parameter_hashes", "core_parameter_sha256", "diff_parameter_hashes",
    "kl_divergence", "latency_percentiles", "source_tree_sha256", "tensor_dict_footprint",
    "render_eval_markdown", "write_eval_artifacts",
    "make_tier0_frozen_core", "make_tier1_compiled_kb", "make_tier2_episode_state",
    "make_three_tier_runtime", "step_tier2_kv", "step_tier2_observation",
    "swap_tier1_kb_weights", "reset_tier2_episode", "audit_three_tier_isolation",
]
