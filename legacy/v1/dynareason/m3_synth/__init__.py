"""M3 Synthetic Multi-Step Rule Reasoning Pretraining package (pure functional, zero classes)."""

from .m3_model import forward_m3, freeze_m3_params, init_m3_system
from .primitives import (
    MAX_HOPS, N_FACTS, PRIMITIVE_NAMES, build_m3_sample, collate_m3,
    compute_effective_adj, generate_m3_cf_triplet, make_m3_world,
)
from .train_m3 import (
    audit_frozen_m3, balanced_stratum_ce_loss, build_m3_datasets,
    hop_trajectory_loss, render_m3_markdown, train_m3,
)

__all__ = [
    "MAX_HOPS", "N_FACTS", "PRIMITIVE_NAMES", "make_m3_world", "compute_effective_adj",
    "build_m3_sample", "generate_m3_cf_triplet", "collate_m3",
    "init_m3_system", "freeze_m3_params", "forward_m3",
    "build_m3_datasets", "balanced_stratum_ce_loss", "hop_trajectory_loss",
    "audit_frozen_m3", "train_m3", "render_m3_markdown",
]
