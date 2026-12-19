"""Pure-functional New-Model Templates & FM-1 Collision Guardrail package."""

from dynareason.templates.label_collision import (
    audit_kb_file_collisions,
    audit_symbol_cosine_collisions,
    extract_kb_symbols,
    load_kb_document,
    resolve_symbol_collisions_deterministic,
)
from dynareason.templates.scaffold import (
    scaffold_path_a_domain,
    scaffold_path_b_base,
)

__all__ = [
    "audit_kb_file_collisions",
    "audit_symbol_cosine_collisions",
    "extract_kb_symbols",
    "load_kb_document",
    "resolve_symbol_collisions_deterministic",
    "scaffold_path_a_domain",
    "scaffold_path_b_base",
]
