"""Pure-functional Core-v3 forward with optional Loop (K=1..3), AnyRes visual slot, 3D M-RoPE, and Ontology-MoE (0 class)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from dynareason_v2.backbone.chunk_gdn import forward_gdn_token_mixer_chunked
from dynareason_v2.backbone.blocks import (
    forward_full_attn_token_mixer,
    forward_gdn_token_mixer,
    init_full_attn_layer_params,
    init_gdn_layer_params,
    quantize_fp8_e4m3_per_head,
    rmsnorm_qwen35,
    swiglu_mlp,
)
from dynareason_v2.backbone.core_v3_config import (
    CORE_V3_CORE_TOKENS,
    CORE_V3_SPECIAL_TOKENS,
    CORE_V3_VISION_COORD_TOKENS,
    count_core_v3_params,
    estimate_core_v3_vram_gb,
    make_core_v3_config,
    validate_core_v3_config,
)
from dynareason_v2.backbone.vision_frontend import forward_vision_frontend, init_vision_params
from dynareason_v2.moe.hook_layer import forward_ontology_moe_hook, init_hook_layer_params

def init_core_v3_params(
    cfg: Mapping[str, Any],
    *,
    seed: int = 20260901,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    include_hooks: bool = True,
) -> dict[str, Any]:
    """Initialize pure-functional Core-v3 parameter dict; ViT is strictly None when vision_enabled=False."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    v_sz, d = int(cfg["vocab_size"]), int(cfg["hidden_size"])
    embed_w = (torch.randn((v_sz, d), generator=g, dtype=torch.float32) * 0.02).to(device=device, dtype=dtype)
    layers = [
        init_gdn_layer_params(cfg, layer_idx=il, seed=seed, device=device, dtype=dtype)
        if ltype == "linear_attention"
        else init_full_attn_layer_params(cfg, layer_idx=il, seed=seed, device=device, dtype=dtype)
        for il, ltype in enumerate(cfg["layer_types"])
    ]
    hooks: dict[int, dict[str, Any]] = {}
    if include_hooks:
        for hi, lid in enumerate(cfg["hook_layers"]):
            hooks[int(lid)] = init_hook_layer_params(
                d, int(cfg["router_dim"]), int(cfg["fact_dim"]),
                tier2_dim=16, seed=seed + 500 + hi * 17, init_gamma=0.0, device=device, dtype=torch.float32,
            )
    vis = init_vision_params(cfg, seed=seed, device=device, dtype=dtype) if bool(cfg.get("vision_enabled", False)) else None
    return {
        "embed_tokens.weight": embed_w,
        "layers": layers,
        "norm.weight": torch.zeros(d, device=device, dtype=torch.float32),
        "vision": vis,
        "hooks": hooks,
    }


def count_core_v3_instantiated_params(params: Mapping[str, Any]) -> dict[str, int]:
    """Count exact live tensor elements across an instantiated Core-v3 parameter dict."""
    text_n = int(params["embed_tokens.weight"].numel()) + int(params["norm.weight"].numel())
    for lw in params["layers"]:
        text_n += sum(int(t.numel()) for t in lw.values())
    vis_n = sum(int(t.numel()) for t in params["vision"].values()) if params.get("vision") is not None else 0
    hook_n = sum(
        sum(int(t.numel()) for t in hp["router"].values())
        + sum(int(t.numel()) for t in hp["fact_query"].values())
        + int(hp["gamma"].numel())
        + int(hp["tier2_q"].numel()) + int(hp["tier2_out"].numel()) + int(hp["tier2_gamma"].numel())
        for hp in (params.get("hooks") or {}).values()
    )
    return {"text_backbone_params": text_n, "vision_params": vis_n, "native_hooks_params": hook_n, "total_params": text_n + vis_n + hook_n}


def build_core_v3_mrope_positions(
    input_ids: torch.Tensor,
    cfg: Mapping[str, Any],
    *,
    image_grid_thw: Sequence[tuple[int, int, int]] | None = None,
) -> tuple[torch.Tensor, int]:
    """Build 3D M-RoPE positions [3, B, T] matching ORLM src/vision/mrope.zig (pure text -> identical 1D, delta=0)."""
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    dev = input_ids.device
    base = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    if not image_grid_thw:
        return torch.stack([base, base, base], dim=0), 0

    img_pad_id = int(cfg["special_tokens"]["<image_pad>"])
    ms = int(cfg["vision"]["spatial_merge_size"])
    pos_3d = torch.zeros((3, bsz, seq_len), device=dev, dtype=torch.long)
    mrope_delta = 0
    for b in range(bsz):
        row = input_ids[b].tolist()
        cur_p, g_idx, i, max_p = 0, 0, 0, -1
        while i < seq_len:
            if row[i] == img_pad_id and g_idx < len(image_grid_thw):
                gt, gh, gw = image_grid_thw[g_idx]
                mh, mw = max(1, gh // ms), max(1, gw // ms)
                span = gt * mh * mw
                for k in range(span):
                    if i + k >= seq_len:
                        break
                    it = k // (mh * mw)
                    rem = k % (mh * mw)
                    ih, iw = rem // mw, rem % mw
                    pos_3d[0, b, i + k] = cur_p + it
                    pos_3d[1, b, i + k] = cur_p + ih
                    pos_3d[2, b, i + k] = cur_p + iw
                max_p = max(max_p, cur_p + max(gt, mh, mw) - 1)
                cur_p = max_p + 1
                i += span
                g_idx += 1
            else:
                pos_3d[:, b, i] = cur_p
                max_p = max(max_p, cur_p)
                cur_p += 1
                i += 1
        mrope_delta = max_p + 1 - seq_len
    return pos_3d, mrope_delta


def apply_mrope_3d_neox(
    x: torch.Tensor,
    pos_3d: torch.Tensor,
    *,
    rot_dim: int = 64,
    mrope_section: tuple[int, int, int] = (11, 11, 10),
    theta: float = 10000000.0,
) -> torch.Tensor:
    """Interleaved 3D M-RoPE over x[..., :rot_dim] matching ORLM mrope_3d.cu (identical to 1D RoPE when pos_t==pos_h==pos_w)."""
    half = rot_dim // 2
    x_f = x.float()
    x_rot, x_pass = x_f[..., :rot_dim], x_f[..., rot_dim:]
    j = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = float(theta) ** (-2.0 * j / float(rot_dim))
    # Map each rotary frequency slot to axis (0=T, 1=H, 2=W) matching interleaved mrope_section=(11,11,10)
    st, sh, sw = int(mrope_section[0]), int(mrope_section[1]), int(mrope_section[2])
    axis = torch.zeros(half, device=x.device, dtype=torch.long)
    for k in range(half):
        if k < 3 * sw and k % 3 == 1:
            axis[k] = 1
        elif k < 3 * sw and k % 3 == 2:
            axis[k] = 2
        elif k >= 3 * sw and (k - 3 * sw) < (sh - sw) * 2 and (k - 3 * sw) % 2 == 1:
            axis[k] = 1
    p_f = pos_3d.to(device=x.device, dtype=torch.float32)  # [3, B, T]
    sel_pos = p_f[axis].permute(1, 2, 0)  # [B, T, half]
    angles = sel_pos * inv_freq.view(1, 1, half)
    cos, sin = torch.cos(angles).unsqueeze(2), torch.sin(angles).unsqueeze(2)
    x0, x1 = x_rot[..., :half], x_rot[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos, x_pass], dim=-1).to(dtype=x.dtype)


def inject_vision_embeddings(
    x: torch.Tensor,
    input_ids: torch.Tensor,
    vision_embeds: torch.Tensor | None,
    *,
    image_pad_id: int,
) -> torch.Tensor:
    """Replace <image_pad> positions with projected AnyRes visual embeddings (exact no-op when vision_embeds is None)."""
    if vision_embeds is None:
        return x
    if int(vision_embeds.shape[-1]) != int(x.shape[-1]):
        raise ValueError(f"vision_embeds dim {vision_embeds.shape[-1]} != hidden_size {x.shape[-1]}")
    mask = input_ids == int(image_pad_id)
    n_slots = int(mask.sum().item())
    flat_v = vision_embeds.reshape(-1, x.shape[-1]).to(device=x.device, dtype=x.dtype)
    if n_slots != int(flat_v.shape[0]):
        raise ValueError(f"<image_pad> slots ({n_slots}) != vision_embeds count ({flat_v.shape[0]})")
    out = x.clone()
    out[mask] = flat_v
    return out


def _forward_core_v3_layer(
    x: torch.Tensor,
    lw: Mapping[str, torch.Tensor],
    ltype: str,
    cfg: Mapping[str, Any],
    pos_3d: torch.Tensor,
    use_mrope_3d: bool,
    hook_params: Mapping[str, Any] | None,
    hook_idx: int,
    onto_bank: Mapping[str, Any] | None,
    *,
    top_k: int,
    abstain_threshold: float,
    fact_gate_floor: float,
    simulate_orlm_fp8_kv: bool,
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    eps = float(cfg["rms_norm_eps"])
    h_in = rmsnorm_qwen35(x, lw["input_layernorm.weight"], eps=eps)
    if ltype == "linear_attention":
        attn_out = forward_gdn_token_mixer_chunked(h_in, lw, cfg) if int(h_in.shape[1]) >= 16 else forward_gdn_token_mixer(h_in, lw, cfg)
    elif not use_mrope_3d:
        attn_out = forward_full_attn_token_mixer(h_in, lw, cfg, pos_3d[0], simulate_orlm_fp8_kv=simulate_orlm_fp8_kv)
    else:
        bsz, slen, _ = h_in.shape
        dev, dt = h_in.device, h_in.dtype
        ha, hkv, hd = int(cfg["num_attention_heads"]), int(cfg["num_key_value_heads"]), int(cfg["head_dim"])
        qg = F.linear(h_in, lw["self_attn.q_proj.weight"].to(device=dev, dtype=dt)).reshape(bsz, slen, ha, 2 * hd)
        q_raw, gate = qg[..., :hd], qg[..., hd:]
        k_raw = F.linear(h_in, lw["self_attn.k_proj.weight"].to(device=dev, dtype=dt)).reshape(bsz, slen, hkv, hd)
        v = F.linear(h_in, lw["self_attn.v_proj.weight"].to(device=dev, dtype=dt)).reshape(bsz, slen, hkv, hd)
        q = apply_mrope_3d_neox(rmsnorm_qwen35(q_raw, lw["self_attn.q_norm.weight"], eps=eps), pos_3d, rot_dim=int(cfg["rotary_dim"]), mrope_section=tuple(cfg["mrope_section"]), theta=float(cfg["rope_theta"]))
        k = apply_mrope_3d_neox(rmsnorm_qwen35(k_raw, lw["self_attn.k_norm.weight"], eps=eps), pos_3d, rot_dim=int(cfg["rotary_dim"]), mrope_section=tuple(cfg["mrope_section"]), theta=float(cfg["rope_theta"]))
        if simulate_orlm_fp8_kv:
            k, v = quantize_fp8_e4m3_per_head(k), quantize_fp8_e4m3_per_head(v)
        if ha != hkv:
            k, v = k.repeat_interleave(ha // hkv, dim=2), v.repeat_interleave(ha // hkv, dim=2)
        a_out = F.scaled_dot_product_attention(q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2), is_causal=True).transpose(1, 2)
        attn_out = F.linear((a_out * torch.sigmoid(gate.float())).reshape(bsz, slen, ha * hd).to(dtype=dt), lw["self_attn.o_proj.weight"].to(device=dev, dtype=dt))

    x_post = x + attn_out
    h_mlp = rmsnorm_qwen35(x_post, lw["post_attention_layernorm.weight"], eps=eps)
    mlp_out = swiglu_mlp(h_mlp, lw["mlp.gate_proj.weight"], lw["mlp.up_proj.weight"], lw["mlp.down_proj.weight"])
    if hook_params is not None and onto_bank is not None:
        h_hooked, diag = forward_ontology_moe_hook(
            h_mlp, mlp_out, hook_params, onto_bank,
            layer_idx=hook_idx, top_k=top_k, abstain_threshold=abstain_threshold, fact_gate_floor=fact_gate_floor,
        )
        return x_post + mlp_out + (h_hooked - (h_mlp + mlp_out)).to(dtype=x_post.dtype), diag
    return x_post + mlp_out, None


def forward_core_v3(
    input_ids: torch.Tensor,
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    vision_embeds: torch.Tensor | None = None,
    pixel_values: torch.Tensor | None = None,
    grid_h: int = 0,
    grid_w: int = 0,
    image_grid_thw: Sequence[tuple[int, int, int]] | None = None,
    onto_bank: Mapping[str, Any] | None = None,
    loop_steps: int | None = None,
    top_k: int = 1,
    abstain_threshold: float = 0.0,
    fact_gate_floor: float = 0.0,
    simulate_orlm_fp8_kv: bool = False,
    use_grad_checkpoint: bool = False,
    return_layer_hiddens: bool = False,
) -> dict[str, Any]:
    """Pure-functional Core-v3 forward: pure-text fast path, optional AnyRes ViT slot, Loop K=1..3, and Ontology-MoE."""
    dev = input_ids.device
    embed_w = params["embed_tokens.weight"].to(device=dev)
    x = F.embedding(input_ids, embed_w)

    active_vis: torch.Tensor | None = vision_embeds
    if active_vis is None and pixel_values is not None:
        if params.get("vision") is None:
            raise ValueError("pixel_values provided while vision_enabled=False (params['vision'] is None)")
        active_vis = forward_vision_frontend(pixel_values.to(device=dev, dtype=x.dtype), params["vision"], cfg, grid_h=grid_h, grid_w=grid_w)
        if image_grid_thw is None:
            image_grid_thw = ((1, grid_h, grid_w),)
    x = inject_vision_embeddings(x, input_ids, active_vis, image_pad_id=int(cfg["special_tokens"]["<image_pad>"]))

    use_mrope_3d = bool(image_grid_thw)
    pos_3d, mrope_delta = build_core_v3_mrope_positions(input_ids, cfg, image_grid_thw=image_grid_thw)
    hook_order = {int(lid): hi for hi, lid in enumerate(cfg["hook_layers"])}
    hooks_map = params.get("hooks") or {}
    hook_diags: dict[int, dict[str, Any]] = {}
    layer_hiddens: dict[int, torch.Tensor] = {}

    n_layers = int(cfg["num_hidden_layers"])
    loop_start, loop_end = int(cfg["loop_start"]), int(cfg["loop_end"])
    req_k = int(cfg["default_loop_steps"]) if loop_steps is None else int(loop_steps)
    eff_k = max(1, min(req_k, int(cfg["max_loop_steps"])))

    for il in range(n_layers):
        if use_grad_checkpoint and x.requires_grad and onto_bank is None:
            def _ckpt_fn(t_in: torch.Tensor, _il: int = il) -> torch.Tensor:
                out_x, _ = _forward_core_v3_layer(
                    t_in, params["layers"][_il], cfg["layer_types"][_il], cfg, pos_3d, use_mrope_3d,
                    None, 0, None, top_k=top_k, abstain_threshold=abstain_threshold,
                    fact_gate_floor=fact_gate_floor, simulate_orlm_fp8_kv=simulate_orlm_fp8_kv,
                )
                return out_x
            x, diag = _grad_ckpt(_ckpt_fn, x, use_reentrant=False), None
        else:
            x, diag = _forward_core_v3_layer(
                x, params["layers"][il], cfg["layer_types"][il], cfg, pos_3d, use_mrope_3d,
                hooks_map.get(il), hook_order.get(il, 0), onto_bank,
                top_k=top_k, abstain_threshold=abstain_threshold,
                fact_gate_floor=fact_gate_floor, simulate_orlm_fp8_kv=simulate_orlm_fp8_kv,
            )
        if diag is not None:
            hook_diags[il] = diag
        if return_layer_hiddens:
            layer_hiddens[il + 1] = x
        if eff_k > 1 and (il + 1) == loop_end and loop_start < loop_end:
            for _ in range(eff_k - 1):
                for lil in range(loop_start, loop_end):
                    x, ldiag = _forward_core_v3_layer(
                        x, params["layers"][lil], cfg["layer_types"][lil], cfg, pos_3d, use_mrope_3d,
                        hooks_map.get(lil), hook_order.get(lil, 0), onto_bank,
                        top_k=top_k, abstain_threshold=abstain_threshold,
                        fact_gate_floor=fact_gate_floor, simulate_orlm_fp8_kv=simulate_orlm_fp8_kv,
                    )
                    if ldiag is not None:
                        hook_diags[lil] = ldiag

    h_fin = rmsnorm_qwen35(x, params["norm.weight"], eps=float(cfg["rms_norm_eps"]))
    logits = F.linear(h_fin.to(dtype=embed_w.dtype), embed_w).float()
    return {
        "logits": logits,
        "hidden": h_fin,
        "pre_norm_hidden": x,
        "layer_hiddens": layer_hiddens,
        "vision_tokens": active_vis,
        "mrope_delta": mrope_delta,
        "loop_steps": eff_k,
        "hook_diag": hook_diags,
    }

__all__ = [
    "CORE_V3_CORE_TOKENS", "CORE_V3_SPECIAL_TOKENS", "CORE_V3_VISION_COORD_TOKENS",
    "apply_mrope_3d_neox", "build_core_v3_mrope_positions", "count_core_v3_instantiated_params",
    "count_core_v3_params", "estimate_core_v3_vram_gb", "forward_core_v3",
    "init_core_v3_params", "inject_vision_embeddings", "make_core_v3_config", "validate_core_v3_config",
]
