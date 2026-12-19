"""Zero-shot binding of frozen DynaReason to 《仙盟问道》 Typed Rule-KB v2 (Initiative 5)."""

from .kb_bridge import (
    compile_xianmeng_kb_v2,
    decide_xianmeng_turn_zeroshot,
    load_frozen_dynareason_core,
)

__all__ = [
    "load_frozen_dynareason_core",
    "compile_xianmeng_kb_v2",
    "decide_xianmeng_turn_zeroshot",
]
