"""DynaReason v2 `runtime` subpackage (pure-functional, zero class declarations)."""

from __future__ import annotations

from dynareason_v2.runtime.agent_loop import (
    AGENT_SYSTEM_PROMPT_EN,
    AGENT_SYSTEM_PROMPT_ZH,
    build_active_ontology_grounding,
    build_multimodal_user_content,
    build_orlm_chat_headers,
    call_orlm_chat,
    encode_image_data_uri,
    execute_sandbox_tool,
    extract_kb_citations,
    is_strictly_sandboxed_command,
    query_orlm_generation,
    render_terminal_screenshot,
    run_agent_session,
    validate_kb_citations,
)

MODULE_NAME = "runtime"

__all__ = [
    "AGENT_SYSTEM_PROMPT_EN",
    "AGENT_SYSTEM_PROMPT_ZH",
    "MODULE_NAME",
    "build_active_ontology_grounding",
    "build_multimodal_user_content",
    "build_orlm_chat_headers",
    "call_orlm_chat",
    "encode_image_data_uri",
    "execute_sandbox_tool",
    "extract_kb_citations",
    "is_strictly_sandboxed_command",
    "query_orlm_generation",
    "render_terminal_screenshot",
    "run_agent_session",
    "validate_kb_citations",
]
