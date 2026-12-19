"""DynaReason v2: Frozen Reasoning Foundation + Hybrid Ontology-MoE Dynamic Weights."""

from __future__ import annotations

SCHEMA_VERSION = "dynareason-v2"
DKW_V2_MAGIC = b"DRDKW002"
DKWP_V2_MAGIC = b"DRDKWP02"
V2_SUBPACKAGES = (
    "ontology",
    "protocol",
    "moe",
    "compiler",
    "backbone",
    "runtime",
    "eval",
)


def describe_v2_contract() -> dict[str, object]:
    """Return immutable metadata describing the DynaReason v2 package contract."""
    return {
        "schema_version": SCHEMA_VERSION,
        "dkw_magic": DKW_V2_MAGIC.decode("ascii"),
        "dkwp_magic": DKWP_V2_MAGIC.decode("ascii"),
        "subpackages": V2_SUBPACKAGES,
    }
