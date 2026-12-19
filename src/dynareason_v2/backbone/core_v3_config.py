"""Pure-functional parameterized dual-tier config (Fast 350M / Main 450M+Loop) & VRAM accounting for Core-v3 (0 class)."""

from __future__ import annotations

from typing import Any, Mapping

CORE_V3_CORE_TOKENS: tuple[str, ...] = (
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<think>", "</think>",
    "<tool_call>", "</tool_call>", "<tool_result>", "</tool_result>",
    "<vision_start>", "</vision_end>", "<image_pad>", "<video_pad>",
    "<kb_cite>", "</kb_cite>", "<kb_abstain>",
)
# 20 PC screen AnyRes & normalized [0..1000] coordinate/UI action tokens reserved from Day 1
CORE_V3_VISION_COORD_TOKENS: tuple[str, ...] = (
    "<screen_start>", "</screen_start>", "<tile_global>", "<tile_crop>",
    "<point>", "</point>", "<bbox>", "</bbox>",
    "<click>", "<double_click>", "<right_click>", "<drag>",
    "<scroll>", "<type_text>", "<hotkey>", "<wait>",
    "<coord_x>", "<coord_y>", "<coord_sep>", "<ui_target>",
)
CORE_V3_SPECIAL_TOKENS: tuple[str, ...] = CORE_V3_CORE_TOKENS + CORE_V3_VISION_COORD_TOKENS

_TIER_PRESETS: Mapping[str, Mapping[str, Any]] = {
    "fast": {
        "arch_name": "DynaReason-Core-v3-Fast",
        "vocab_size": 32768,
        "hidden_size": 1024,
        "intermediate_size": 4992,
        "num_hidden_layers": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "hook_layers": (12, 13, 14, 15),
        "loop_start": 6,
        "loop_end": 12,
        "default_loop_steps": 1,
        "max_loop_steps": 3,
    },
    "main": {
        "arch_name": "DynaReason-Core-v3-Main",
        "vocab_size": 32768,
        "hidden_size": 1024,
        "intermediate_size": 4224,
        "num_hidden_layers": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "hook_layers": (20, 21, 22, 23),
        "loop_start": 8,
        "loop_end": 16,
        "default_loop_steps": 2,
        "max_loop_steps": 3,
    },
    "tiny": {
        "arch_name": "DynaReason-Core-v3-Tiny",
        "vocab_size": 2048,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "hook_layers": (2, 3),
        "loop_start": 1,
        "loop_end": 3,
        "default_loop_steps": 1,
        "max_loop_steps": 3,
    },
}


def make_core_v3_config(
    tier: str = "fast",
    *,
    vision_enabled: bool = False,
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create parameterized Core-v3 config ('fast' 350M, 'main' 450M+Loop, or 'tiny' CI) aligned 1:1 with ORLM."""
    key = tier.strip().lower()
    if key not in _TIER_PRESETS:
        raise ValueError(f"Unknown Core-v3 tier {tier!r}; expected one of {tuple(_TIER_PRESETS.keys())}")
    p = dict(_TIER_PRESETS[key])
    if overrides:
        p.update(overrides)

    n_layers = int(p["num_hidden_layers"])
    f_int = int(p["full_attention_interval"])
    layer_types = tuple(
        "full_attention" if ((i + 1) % f_int == 0) else "linear_attention"
        for i in range(n_layers)
    )
    d_model = int(p["hidden_size"])
    is_tiny = key == "tiny"
    cfg: dict[str, Any] = {
        "tier": key,
        "arch_name": str(p["arch_name"]),
        "model_type": "qwen3_5",
        "vocab_size": int(p["vocab_size"]),
        "hidden_size": d_model,
        "intermediate_size": int(p["intermediate_size"]),
        "num_hidden_layers": n_layers,
        "num_attention_heads": int(p["num_attention_heads"]),
        "num_key_value_heads": int(p["num_key_value_heads"]),
        "head_dim": int(p["head_dim"]),
        "full_attention_interval": f_int,
        "layer_types": layer_types,
        "linear_num_key_heads": int(p["linear_num_key_heads"]),
        "linear_num_value_heads": int(p["linear_num_value_heads"]),
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "partial_rotary_factor": 0.25,
        "rotary_dim": int(round(int(p["head_dim"]) * 0.25)),
        "rope_theta": 10000000.0,
        "mrope_section": (11, 11, 10),
        "mrope_interleaved": True,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": True,
        "hook_layers": tuple(int(x) for x in p["hook_layers"]),
        "router_dim": 32 if is_tiny else 256,
        "rank_rule": 4 if is_tiny else 8,
        "fact_dim": 32 if is_tiny else 128,
        "loop_start": int(p["loop_start"]),
        "loop_end": int(p["loop_end"]),
        "default_loop_steps": int(p["default_loop_steps"]),
        "max_loop_steps": int(p["max_loop_steps"]),
        "vision_enabled": bool(vision_enabled),
        "special_tokens": {tok: idx for idx, tok in enumerate(CORE_V3_SPECIAL_TOKENS)},
        # Reserved ~81.7M AnyRes PC Screen ViT contract (48x48 grid, patch=16, merge=2 -> 1080p/4K native)
        "vision": {
            "depth": 2 if is_tiny else 10,
            "hidden_size": 128 if is_tiny else 768,
            "num_heads": 2 if is_tiny else 12,
            "intermediate_size": 256 if is_tiny else 2816,
            "out_hidden_size": d_model,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_position_embeddings": 64 if is_tiny else 2304,
            "min_pixels": 65536,
            "max_pixels": 8388608,
        },
    }
    validate_core_v3_config(cfg)
    return cfg


def validate_core_v3_config(cfg: Mapping[str, Any]) -> None:
    """Enforce ORLM CUDA alignment, Loop bounds, AnyRes ViT slot contract, and parameter caps."""
    d, ff = int(cfg["hidden_size"]), int(cfg["intermediate_size"])
    if d % 128 != 0 or ff % 128 != 0:
        raise ValueError(f"hidden_size ({d}) and intermediate_size ({ff}) must be multiples of 128")
    if int(cfg["head_dim"]) != 256 or int(cfg["rotary_dim"]) != 64 or sum(cfg["mrope_section"]) != 32:
        raise ValueError("ORLM mrope_3d/KV kernels require head_dim=256, rotary_dim=64, sum(mrope_section)=32")
    if int(cfg["linear_key_head_dim"]) != 128 or int(cfg["linear_value_head_dim"]) != 128:
        raise ValueError("ORLM GDN CUDA kernels require linear_key_head_dim == linear_value_head_dim == 128")
    if int(cfg["num_attention_heads"]) % int(cfg["num_key_value_heads"]) != 0:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    if int(cfg["linear_num_value_heads"]) % int(cfg["linear_num_key_heads"]) != 0:
        raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
    n_l = int(cfg["num_hidden_layers"])
    if not (0 <= int(cfg["loop_start"]) <= int(cfg["loop_end"]) <= n_l):
        raise ValueError("Invalid loop_start/loop_end bounds")
    if int(cfg["vision"]["out_hidden_size"]) != d or int(cfg["vision"]["hidden_size"]) % int(cfg["vision"]["num_heads"]) != 0:
        raise ValueError("Invalid reserved vision projector/head dimensions")
    if count_core_v3_params(cfg)["total_with_reserved_vision_params"] >= 650_000_000:
        raise ValueError("Core-v3 total multimodal budget must remain well below 650M")


def count_core_v3_params(cfg: Mapping[str, Any]) -> dict[str, int]:
    """Compute exact analytic parameter breakdown separating active pure-text vs reserved AnyRes ViT."""
    v_sz, d, ff = int(cfg["vocab_size"]), int(cfg["hidden_size"]), int(cfg["intermediate_size"])
    hk, hv = int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"])
    dk, dv, ks = int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"]), int(cfg["linear_conv_kernel_dim"])
    ha, hkv, hd = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])

    embed_n = v_sz * d
    mlp_n = 3 * d * ff
    qkv_d, v_d = 2 * hk * dk + hv * dv, hv * dv
    gdn_n = 2 * d + qkv_d * d + v_d * d + 2 * hv * d + qkv_d * ks + 2 * hv + dv + d * v_d + mlp_n
    attn_n = 2 * d + (ha * hd * 2 + 2 * hkv * hd + ha * hd) * d + 2 * hd + mlp_n

    n_gdn = sum(1 for t in cfg["layer_types"] if t == "linear_attention")
    n_attn = len(cfg["layer_types"]) - n_gdn
    text_n = embed_n + d + n_gdn * gdn_n + n_attn * attn_n

    vc = cfg["vision"]
    dv_h, dv_ff, dv_dep = int(vc["hidden_size"]), int(vc["intermediate_size"]), int(vc["depth"])
    p_sz, m_sz, t_sz, in_c, n_pos = int(vc["patch_size"]), int(vc["spatial_merge_size"]), int(vc["temporal_patch_size"]), int(vc["in_channels"]), int(vc["num_position_embeddings"])
    m_dim = dv_h * m_sz * m_sz
    reserved_vis_n = (
        dv_h * in_c * t_sz * p_sz * p_sz + dv_h + n_pos * dv_h
        + dv_dep * (4 * dv_h + 3 * dv_h * dv_h + 3 * dv_h + dv_h * dv_h + dv_h + 2 * dv_h * dv_ff + dv_ff + dv_h)
        + 2 * dv_h + m_dim * m_dim + m_dim + d * m_dim + d
    )
    active_vis_n = reserved_vis_n if bool(cfg.get("vision_enabled", False)) else 0

    r_dim, f_dim = int(cfg["router_dim"]), int(cfg["fact_dim"])
    per_hook = r_dim * d + r_dim + 2 + 2 * f_dim * d + 2 + 1 + 2 * 16 * d + 1
    hooks_n = len(cfg["hook_layers"]) * per_hook
    return {
        "text_backbone_params": text_n,
        "native_hooks_params": hooks_n,
        "active_vision_params": active_vis_n,
        "reserved_vision_params": reserved_vis_n,
        "active_total_params": text_n + hooks_n + active_vis_n,
        "total_with_reserved_vision_params": text_n + hooks_n + reserved_vis_n,
    }


def estimate_core_v3_vram_gb(cfg: Mapping[str, Any], *, kv_tokens: int = 32768) -> dict[str, float]:
    """Estimate ORLM resident VRAM in GB (BF16 weights + scratch + FP8 KV + recurrent GDN states)."""
    cnt = count_core_v3_params(cfg)
    weights_gb = (cnt["active_total_params"] * 2) / (1024**3)
    n_attn = sum(1 for t in cfg["layer_types"] if t == "full_attention")
    n_gdn = len(cfg["layer_types"]) - n_attn
    kv_gb = (n_attn * 2 * kv_tokens * int(cfg["num_key_value_heads"]) * int(cfg["head_dim"]) * 1) / (1024**3)
    gdn_state_gb = (n_gdn * int(cfg["linear_num_value_heads"]) * 128 * 128 * 4) / (1024**3)
    scratch_gb = 0.22 + (0.12 if bool(cfg.get("vision_enabled", False)) else 0.0)
    return {
        "weights_bf16_gb": round(weights_gb, 3),
        "fp8_kv_cache_gb": round(kv_gb, 3),
        "gdn_state_gb": round(gdn_state_gb, 4),
        "scratch_gb": round(scratch_gb, 3),
        "total_resident_gb": round(weights_gb + kv_gb + gdn_state_gb + scratch_gb, 3),
    }
