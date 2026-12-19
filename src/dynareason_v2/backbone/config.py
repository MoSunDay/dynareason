"""Pure-functional configuration, parameter budget accounting, and ORLM config export for DynaReason-Core-v2 (0 class)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

CORE_V2_SPECIAL_TOKENS: tuple[str, ...] = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_result>",
    "</tool_result>",
    "<vision_start>",
    "<vision_end>",
    "<image_pad>",
    "<video_pad>",
    "<kb_cite>",
    "</kb_cite>",
    "<kb_abstain>",
)


def make_core_v2_config(
    *,
    vocab_size: int = 40960,
    hidden_size: int = 1280,
    intermediate_size: int = 4608,
    num_hidden_layers: int = 24,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 2,
    head_dim: int = 256,
    full_attention_interval: int = 4,
    linear_num_key_heads: int = 8,
    linear_num_value_heads: int = 16,
    linear_key_head_dim: int = 128,
    linear_value_head_dim: int = 128,
    linear_conv_kernel_dim: int = 4,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 10000000.0,
    rms_norm_eps: float = 1e-6,
    max_position_embeddings: int = 32768,
    tie_word_embeddings: bool = True,
    hook_layers: tuple[int, ...] = (12, 15, 18, 20, 22, 23),
    router_dim: int = 64,
    rank_rule: int = 8,
    fact_dim: int = 32,
    loop_start: int = 16,
    loop_end: int = 24,
    max_loop_steps: int = 4,
    vis_depth: int = 10,
    vis_hidden_size: int = 576,
    vis_num_heads: int = 9,
    vis_intermediate_size: int = 2304,
    vis_patch_size: int = 16,
    vis_spatial_merge_size: int = 2,
    vis_temporal_patch_size: int = 2,
    vis_in_channels: int = 3,
    vis_num_position_embeddings: int = 1024,
) -> dict[str, Any]:
    """Build canonical DynaReason-Core-v2 (< 1B, ~772M) architecture config aligned 1:1 with ORLM."""
    layer_types = tuple(
        "full_attention" if ((i + 1) % full_attention_interval == 0) else "linear_attention"
        for i in range(num_hidden_layers)
    )
    cfg: dict[str, Any] = {
        "arch_name": "DynaReason-Core-v2",
        "model_type": "qwen3_5",
        "vocab_size": int(vocab_size),
        "hidden_size": int(hidden_size),
        "intermediate_size": int(intermediate_size),
        "num_hidden_layers": int(num_hidden_layers),
        "num_attention_heads": int(num_attention_heads),
        "num_key_value_heads": int(num_key_value_heads),
        "head_dim": int(head_dim),
        "full_attention_interval": int(full_attention_interval),
        "layer_types": layer_types,
        "linear_num_key_heads": int(linear_num_key_heads),
        "linear_num_value_heads": int(linear_num_value_heads),
        "linear_key_head_dim": int(linear_key_head_dim),
        "linear_value_head_dim": int(linear_value_head_dim),
        "linear_conv_kernel_dim": int(linear_conv_kernel_dim),
        "partial_rotary_factor": float(partial_rotary_factor),
        "rotary_dim": int(round(head_dim * partial_rotary_factor)),
        "rope_theta": float(rope_theta),
        "rms_norm_eps": float(rms_norm_eps),
        "max_position_embeddings": int(max_position_embeddings),
        "tie_word_embeddings": bool(tie_word_embeddings),
        "hook_layers": tuple(int(x) for x in hook_layers),
        "router_dim": int(router_dim),
        "rank_rule": int(rank_rule),
        "fact_dim": int(fact_dim),
        "loop_start": int(loop_start),
        "loop_end": int(loop_end),
        "max_loop_steps": int(max_loop_steps),
        "special_tokens": {tok: idx for idx, tok in enumerate(CORE_V2_SPECIAL_TOKENS)},
        "vision": {
            "depth": int(vis_depth),
            "hidden_size": int(vis_hidden_size),
            "num_heads": int(vis_num_heads),
            "intermediate_size": int(vis_intermediate_size),
            "out_hidden_size": int(hidden_size),
            "patch_size": int(vis_patch_size),
            "spatial_merge_size": int(vis_spatial_merge_size),
            "temporal_patch_size": int(vis_temporal_patch_size),
            "in_channels": int(vis_in_channels),
            "num_position_embeddings": int(vis_num_position_embeddings),
        },
    }
    validate_core_v2_config(cfg)
    return cfg


def make_core_v2_tiny_config() -> dict[str, Any]:
    """Create tiny ORLM-compatible Core-v2 config (~18M params) for fast unit & CUDA parity tests."""
    return make_core_v2_config(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=256,
        full_attention_interval=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        hook_layers=(1, 3),
        loop_start=2,
        loop_end=4,
        vis_depth=2,
        vis_hidden_size=128,
        vis_num_heads=2,
        vis_intermediate_size=256,
        vis_num_position_embeddings=64,
    )


def validate_core_v2_config(cfg: Mapping[str, Any]) -> None:
    """Enforce ORLM CUDA operator compatibility invariants and < 1B budget."""
    d = int(cfg["hidden_size"])
    if d % 128 != 0 or int(cfg["intermediate_size"]) % 128 != 0:
        raise ValueError(f"hidden_size ({d}) and intermediate_size must be multiples of 128 for ORLM CUDA")
    if int(cfg["head_dim"]) != 256:
        raise ValueError(f"ORLM mrope_3d/KV kernels require head_dim == 256, got {cfg['head_dim']}")
    if int(cfg["linear_key_head_dim"]) != 128 or int(cfg["linear_value_head_dim"]) != 128:
        raise ValueError("ORLM GDN CUDA kernels require linear_key_head_dim == linear_value_head_dim == 128")
    if int(cfg["linear_num_value_heads"]) % int(cfg["linear_num_key_heads"]) != 0:
        raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
    if int(cfg["num_attention_heads"]) % int(cfg["num_key_value_heads"]) != 0:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    v = cfg["vision"]
    if int(v["hidden_size"]) % int(v["num_heads"]) != 0:
        raise ValueError("vision hidden_size must be divisible by num_heads")
    if int(v["out_hidden_size"]) != d:
        raise ValueError("vision out_hidden_size must match text hidden_size")
    counts = count_core_v2_params(cfg)
    if counts["total_params"] >= 1_000_000_000:
        raise ValueError(f"Core-v2 parameter budget exceeded 1B: {counts['total_params']:,}")


def count_core_v2_params(cfg: Mapping[str, Any]) -> dict[str, int]:
    """Compute exact analytic parameter breakdown across embeddings, GDN, Full-Attn, ViT, and MoE hooks."""
    v_sz = int(cfg["vocab_size"])
    d = int(cfg["hidden_size"])
    ff = int(cfg["intermediate_size"])
    hk, hv = int(cfg["linear_num_key_heads"]), int(cfg["linear_num_value_heads"])
    dk, dv = int(cfg["linear_key_head_dim"]), int(cfg["linear_value_head_dim"])
    ks = int(cfg["linear_conv_kernel_dim"])
    ha, hkv, hd = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])

    embed_params = v_sz * d
    lm_head_params = 0 if cfg.get("tie_word_embeddings", True) else v_sz * d
    mlp_per_layer = 3 * ff * d

    qkv_dim = 2 * hk * dk + hv * dv
    v_dim = hv * dv
    gdn_attn_per_layer = qkv_dim * d + v_dim * d + 2 * hv * d + qkv_dim * ks + 2 * hv + dv + d * v_dim
    full_attn_per_layer = (ha * hd * 2) * d + 2 * (hkv * hd) * d + d * (ha * hd) + 2 * hd
    norms_per_layer = 2 * d

    n_gdn = sum(1 for lt in cfg["layer_types"] if lt == "linear_attention")
    n_attn = sum(1 for lt in cfg["layer_types"] if lt == "full_attention")
    gdn_layers_params = n_gdn * (gdn_attn_per_layer + mlp_per_layer + norms_per_layer)
    attn_layers_params = n_attn * (full_attn_per_layer + mlp_per_layer + norms_per_layer)
    final_norm_params = d

    vc = cfg["vision"]
    vd, vff, vdep = int(vc["hidden_size"]), int(vc["intermediate_size"]), int(vc["depth"])
    vp, vm, vt, vch = int(vc["patch_size"]), int(vc["spatial_merge_size"]), int(vc["temporal_patch_size"]), int(vc["in_channels"])
    vis_patch = vd * vch * vt * vp * vp + vd
    vis_pos = int(vc["num_position_embeddings"]) * vd
    vis_block = (4 * vd) + (3 * vd * vd + 3 * vd) + (vd * vd + vd) + (vd * vff + vff) + (vff * vd + vd)
    mdim = vd * vm * vm
    vis_merger = (2 * vd) + (mdim * mdim + mdim) + (d * mdim + d)
    vision_params = vis_patch + vis_pos + vdep * vis_block + vis_merger

    n_hooks = len(cfg.get("hook_layers", ()))
    rdim, fdim = int(cfg["router_dim"]), int(cfg["fact_dim"])
    hook_per_layer = rdim * d + rdim + 2 + 2 * fdim * d + 2 + 1
    hooks_params = n_hooks * hook_per_layer

    text_backbone_params = embed_params + lm_head_params + gdn_layers_params + attn_layers_params + final_norm_params
    total = text_backbone_params + vision_params + hooks_params
    return {
        "embed_params": embed_params,
        "lm_head_params": lm_head_params,
        "gdn_layers_params": gdn_layers_params,
        "attn_layers_params": attn_layers_params,
        "final_norm_params": final_norm_params,
        "text_backbone_params": text_backbone_params,
        "vision_params": vision_params,
        "native_hooks_params": hooks_params,
        "total_params": total,
    }


def export_orlm_config_json(cfg: Mapping[str, Any], out_path: Path | None = None) -> dict[str, Any]:
    """Build HuggingFace/ORLM-compatible Qwen3.5-format config.json for native ORLM loading."""
    sp = cfg["special_tokens"]
    vc = cfg["vision"]
    obj: dict[str, Any] = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "dynareason_arch": cfg["arch_name"],
        "tie_word_embeddings": bool(cfg["tie_word_embeddings"]),
        "vision_start_token_id": int(sp["<vision_start>"]),
        "vision_end_token_id": int(sp["<vision_end>"]),
        "image_token_id": int(sp["<image_pad>"]),
        "video_token_id": int(sp["<video_pad>"]),
        "text_config": {
            "model_type": "qwen3_5_text",
            "dtype": "bfloat16",
            "vocab_size": int(cfg["vocab_size"]),
            "hidden_size": int(cfg["hidden_size"]),
            "intermediate_size": int(cfg["intermediate_size"]),
            "num_hidden_layers": int(cfg["num_hidden_layers"]),
            "num_attention_heads": int(cfg["num_attention_heads"]),
            "num_key_value_heads": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg["head_dim"]),
            "hidden_act": "silu",
            "attention_bias": False,
            "attn_output_gate": True,
            "full_attention_interval": int(cfg["full_attention_interval"]),
            "layer_types": list(cfg["layer_types"]),
            "linear_conv_kernel_dim": int(cfg["linear_conv_kernel_dim"]),
            "linear_key_head_dim": int(cfg["linear_key_head_dim"]),
            "linear_value_head_dim": int(cfg["linear_value_head_dim"]),
            "linear_num_key_heads": int(cfg["linear_num_key_heads"]),
            "linear_num_value_heads": int(cfg["linear_num_value_heads"]),
            "rms_norm_eps": float(cfg["rms_norm_eps"]),
            "max_position_embeddings": int(cfg["max_position_embeddings"]),
            "tie_word_embeddings": bool(cfg["tie_word_embeddings"]),
            "bos_token_id": int(sp["<|im_start|>"]),
            "eos_token_id": int(sp["<|im_end|>"]),
            "mtp_num_hidden_layers": 0,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": float(cfg["rope_theta"]),
                "partial_rotary_factor": float(cfg["partial_rotary_factor"]),
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "depth": int(vc["depth"]),
            "hidden_size": int(vc["hidden_size"]),
            "num_heads": int(vc["num_heads"]),
            "intermediate_size": int(vc["intermediate_size"]),
            "out_hidden_size": int(vc["out_hidden_size"]),
            "patch_size": int(vc["patch_size"]),
            "spatial_merge_size": int(vc["spatial_merge_size"]),
            "temporal_patch_size": int(vc["temporal_patch_size"]),
            "in_channels": int(vc["in_channels"]),
            "num_position_embeddings": int(vc["num_position_embeddings"]),
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [],
        },
        "dynareason_hooks": {
            "hook_layers": list(cfg["hook_layers"]),
            "router_dim": int(cfg["router_dim"]),
            "rank_rule": int(cfg["rank_rule"]),
            "fact_dim": int(cfg["fact_dim"]),
            "loop_start": int(cfg["loop_start"]),
            "loop_end": int(cfg["loop_end"]),
            "max_loop_steps": int(cfg["max_loop_steps"]),
        },
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return obj
