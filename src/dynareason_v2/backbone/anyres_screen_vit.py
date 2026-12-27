"""Pure-functional ~82.5M AnyRes PC Screen ViT + 2x2 PatchMerger + 2D M-RoPE (0 class)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .core_v3_config import make_core_v3_config

MAX_ANYRES_VIT_PARAMS = 105_000_000
ORLM_MAX_VIT_BLOCKS = 32


def make_anyres_vit_config(
    core_cfg: Mapping[str, Any] | None = None,
    *,
    tier: str = "fast",
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract & validate the ~82.5M AnyRes ViT config directly from Core-v3 vision slot."""
    base = dict(core_cfg) if core_cfg is not None else make_core_v3_config(tier, vision_enabled=True)
    vis = dict(base["vision"])
    if overrides:
        vis.update(overrides)
    depth, dim, heads = int(vis["depth"]), int(vis["hidden_size"]), int(vis["num_heads"])
    ps, merge, t_patch, in_ch = int(vis["patch_size"]), int(vis["spatial_merge_size"]), int(vis["temporal_patch_size"]), int(vis["in_channels"])
    num_pos = int(vis["num_position_embeddings"])
    grid_side = int(round(math.sqrt(num_pos)))
    if grid_side * grid_side != num_pos or depth <= 0 or depth > ORLM_MAX_VIT_BLOCKS or dim % heads != 0 or (dim // heads) % 4 != 0:
        raise ValueError(f"Invalid AnyRes ViT dimensions: depth={depth}, dim={dim}, heads={heads}, pos={num_pos}")
    return {
        "depth": depth, "hidden_size": dim, "num_heads": heads, "head_dim": dim // heads,
        "intermediate_size": int(vis["intermediate_size"]), "out_hidden_size": int(vis["out_hidden_size"]),
        "patch_size": ps, "spatial_merge_size": merge, "temporal_patch_size": t_patch, "in_channels": in_ch,
        "patch_dim": in_ch * t_patch * ps * ps, "merge_dim": dim * merge * merge, "align_factor": ps * merge,
        "num_position_embeddings": num_pos, "num_grid_per_side": grid_side,
        "min_pixels": int(vis.get("min_pixels", 65536)), "max_pixels": int(vis.get("max_pixels", 8388608)),
        "rope_theta": float(vis.get("rope_theta", 10000.0)), "layer_norm_eps": float(vis.get("layer_norm_eps", 1e-6)),
        "mrope_section": tuple(int(x) for x in base.get("mrope_section", (11, 11, 10))),
        "global_max_side": int(vis.get("global_max_side", 512)),
        "crop_tile_w": int(vis.get("crop_tile_w", 640)), "crop_tile_h": int(vis.get("crop_tile_h", 352)),
        "max_crops": int(vis.get("max_crops", 4)),
    }


def expected_orlm_vision_tensor_count(depth: int) -> int:
    """Exact tensor count matching ORLM src/vision/loader.zig: 2 + 1 + 12*depth + 6."""
    return 2 + 1 + int(depth) * 12 + 6


def init_anyres_vit_params(
    vit_cfg: Mapping[str, Any], *, seed: int = 42, dtype: torch.dtype = torch.float16, device: str | torch.device = "cpu"
) -> dict[str, torch.Tensor]:
    """Initialize all ORLM-aligned `model.visual.*` pure-functional parameter tensors."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    dim, mlp, out_d, mg_d = int(vit_cfg["hidden_size"]), int(vit_cfg["intermediate_size"]), int(vit_cfg["out_hidden_size"]), int(vit_cfg["merge_dim"])
    ps, t_p, in_ch, n_pos = int(vit_cfg["patch_size"]), int(vit_cfg["temporal_patch_size"]), int(vit_cfg["in_channels"]), int(vit_cfg["num_position_embeddings"])
    mat = lambda sh, s=0.02: (torch.randn(sh, generator=gen, dtype=torch.float32) * s).to(device=device, dtype=dtype)
    ones = lambda n: torch.ones((n,), device=device, dtype=torch.float32)
    zeros = lambda n: torch.zeros((n,), device=device, dtype=torch.float32)
    p: dict[str, torch.Tensor] = {
        "model.visual.patch_embed.proj.weight": mat((dim, in_ch, t_p, ps, ps)),
        "model.visual.patch_embed.proj.bias": zeros(dim),
        "model.visual.pos_embed.weight": mat((n_pos, dim), 0.01),
    }
    for bi in range(int(vit_cfg["depth"])):
        b = f"model.visual.blocks.{bi}"
        p.update({
            f"{b}.norm1.weight": ones(dim), f"{b}.norm1.bias": zeros(dim),
            f"{b}.norm2.weight": ones(dim), f"{b}.norm2.bias": zeros(dim),
            f"{b}.attn.qkv.weight": mat((3 * dim, dim)), f"{b}.attn.qkv.bias": zeros(3 * dim),
            f"{b}.attn.proj.weight": mat((dim, dim)), f"{b}.attn.proj.bias": zeros(dim),
            f"{b}.mlp.linear_fc1.weight": mat((mlp, dim)), f"{b}.mlp.linear_fc1.bias": zeros(mlp),
            f"{b}.mlp.linear_fc2.weight": mat((dim, mlp)), f"{b}.mlp.linear_fc2.bias": zeros(dim),
        })
    p.update({
        "model.visual.merger.norm.weight": ones(dim), "model.visual.merger.norm.bias": zeros(dim),
        "model.visual.merger.linear_fc1.weight": mat((mg_d, mg_d)), "model.visual.merger.linear_fc1.bias": zeros(mg_d),
        "model.visual.merger.linear_fc2.weight": mat((out_d, mg_d)), "model.visual.merger.linear_fc2.bias": zeros(out_d),
    })
    return p


def count_anyres_vit_params(params: Mapping[str, torch.Tensor]) -> dict[str, int]:
    """Compute exact parameter breakdown across patch_embed, pos_embed, blocks, and merger."""
    patch_n = sum(t.numel() for k, t in params.items() if "patch_embed" in k)
    pos_n = sum(t.numel() for k, t in params.items() if "pos_embed" in k)
    blocks_n = sum(t.numel() for k, t in params.items() if ".blocks." in k)
    merger_n = sum(t.numel() for k, t in params.items() if ".merger." in k)
    return {
        "patch_embed_params": patch_n, "pos_embed_params": pos_n, "vit_blocks_params": blocks_n,
        "merger_projector_params": merger_n, "total_params": patch_n + pos_n + blocks_n + merger_n, "tensor_count": len(params),
    }


def _align_dim(val: int, factor: int) -> int:
    return max(factor, int(round(val / factor)) * factor)


def plan_anyres_tiles(width: int, height: int, vit_cfg: Mapping[str, Any], *, include_local_crops: bool = True) -> list[dict[str, Any]]:
    """Plan AnyRes tiles: 1 global overview + aspect-matched local crops preserving small-icon pixels."""
    align, ps = int(vit_cfg["align_factor"]), int(vit_cfg["patch_size"])
    g_max = int(vit_cfg.get("global_max_side", 512))
    sc = min(1.0, float(g_max) / float(max(width, height)))
    gw, gh = _align_dim(int(round(width * sc)), align), _align_dim(int(round(height * sc)), align)
    tiles: list[dict[str, Any]] = [{
        "tile_id": 0, "kind": "global", "px_bbox": (0, 0, int(width), int(height)), "norm_bbox": (0, 0, 1000, 1000),
        "target_w": gw, "target_h": gh, "grid_h": gh // ps, "grid_w": gw // ps,
        "merged_h": gh // align, "merged_w": gw // align, "num_tokens": (gh // align) * (gw // align),
    }]
    max_crops = int(vit_cfg.get("max_crops", 4))
    if not include_local_crops or max_crops <= 0 or max(width, height) <= g_max:
        return tiles
    cw = _align_dim(int(vit_cfg.get("crop_tile_w", 640)), align)
    ch = _align_dim(int(vit_cfg.get("crop_tile_h", 352)), align)
    tile_aspect = float(cw) / float(ch)
    cands = [(r, c) for r in range(1, max_crops + 1) for c in range(1, max_crops + 1) if 2 <= r * c <= max_crops]
    best_r, best_c = min(cands, key=lambda rc: (abs(((width / rc[1]) / max(1.0, height / rc[0])) - tile_aspect), -(rc[0] * rc[1])))
    tid = 1
    for ri in range(best_r):
        y1, y2 = int(round(ri * height / best_r)), int(round((ri + 1) * height / best_r))
        for ci in range(best_c):
            x1, x2 = int(round(ci * width / best_c)), int(round((ci + 1) * width / best_c))
            tiles.append({
                "tile_id": tid, "kind": "crop", "crop_rc": (ri, ci), "crop_grid": (best_r, best_c),
                "px_bbox": (x1, y1, x2, y2),
                "norm_bbox": (int(round(1000.0 * x1 / width)), int(round(1000.0 * y1 / height)),
                              int(round(1000.0 * x2 / width)), int(round(1000.0 * y2 / height))),
                "target_w": cw, "target_h": ch, "grid_h": ch // ps, "grid_w": cw // ps,
                "merged_h": ch // align, "merged_w": cw // align, "num_tokens": (ch // align) * (cw // align),
            })
            tid += 1
    return tiles


def extract_merged_patches_tensor(rgb_chw_batch: torch.Tensor, vit_cfg: Mapping[str, Any]) -> torch.Tensor:
    """Convert normalized `[B, 3, H, W]` into ORLM merged patch order `[B, N, patch_dim]`."""
    ps, ms, t_p = int(vit_cfg["patch_size"]), int(vit_cfg["spatial_merge_size"]), int(vit_cfg["temporal_patch_size"])
    bsz, ch, h, w = rgb_chw_batch.shape
    gh, gw = h // ps, w // ps
    x = rgb_chw_batch.reshape(bsz, ch, gh // ms, ms, ps, gw // ms, ms, ps).permute(0, 2, 5, 3, 6, 1, 4, 7).contiguous()
    x = x.reshape(bsz, gh * gw, ch, 1, ps, ps)
    if t_p > 1:
        x = x.expand(bsz, gh * gw, ch, t_p, ps, ps).contiguous()
    return x.reshape(bsz, gh * gw, int(vit_cfg["patch_dim"]))


def _decode_merged_patch_rc(grid_h: int, grid_w: int, merge_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    mh, mw = grid_h // merge_size, grid_w // merge_size
    br = torch.arange(mh, device=device).view(mh, 1, 1, 1)
    bc = torch.arange(mw, device=device).view(1, mw, 1, 1)
    ir = torch.arange(merge_size, device=device).view(1, 1, merge_size, 1)
    ic = torch.arange(merge_size, device=device).view(1, 1, 1, merge_size)
    return (br * merge_size + ir).expand(mh, mw, merge_size, merge_size).reshape(-1), (bc * merge_size + ic).expand(mh, mw, merge_size, merge_size).reshape(-1)


def interpolate_pos_embed_2d(pos_embed: torch.Tensor, grid_h: int, grid_w: int, merge_size: int, grid_side: int) -> torch.Tensor:
    """2D bilinear pos_embed interpolation matching ORLM k_vision_add_pos_embed_2d."""
    rows, cols = _decode_merged_patch_rc(grid_h, grid_w, merge_size, pos_embed.device)
    h_idx = rows.float() * float(grid_side - 1) / float(grid_h - 1) if grid_h > 1 else torch.zeros_like(rows, dtype=torch.float32)
    w_idx = cols.float() * float(grid_side - 1) / float(grid_w - 1) if grid_w > 1 else torch.zeros_like(cols, dtype=torch.float32)
    hf, wf = h_idx.floor().long(), w_idx.floor().long()
    hc, wc = (hf + 1).clamp(max=grid_side - 1), (wf + 1).clamp(max=grid_side - 1)
    dh, dw = (h_idx - hf.float()).unsqueeze(-1), (w_idx - wf.float()).unsqueeze(-1)
    pe = pos_embed.float()
    out = ((1 - dh) * (1 - dw)) * pe[hf * grid_side + wf] + ((1 - dh) * dw) * pe[hf * grid_side + wc] + (dh * (1 - dw)) * pe[hc * grid_side + wf] + (dh * dw) * pe[hc * grid_side + wc]
    return out.to(dtype=pos_embed.dtype)


def build_vit_rope_2d(grid_h: int, grid_w: int, merge_size: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """2D Vision RoPE tables `[N, head_dim]` matching ORLM k_vision_build_rope_2d."""
    rows, cols = _decode_merged_patch_rc(grid_h, grid_w, merge_size, device)
    half, quarter = head_dim // 2, head_dim // 4
    k = torch.arange(quarter, device=device, dtype=torch.float32)
    inv_freq = 1.0 / torch.pow(torch.tensor(theta, device=device, dtype=torch.float32), (2.0 * k) / float(half))
    ang = torch.cat([rows.float().unsqueeze(-1) * inv_freq, cols.float().unsqueeze(-1) * inv_freq], dim=-1)
    ang = torch.cat([ang, ang], dim=-1)
    return torch.cos(ang), torch.sin(ang)


def _apply_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    xf = x.float()
    return (xf * cos + torch.cat([-xf[..., half:], xf[..., :half]], dim=-1) * sin).to(dtype=x.dtype)


def forward_anyres_vit_blocks(
    patches_batch: torch.Tensor, grid_h: int, grid_w: int, params: Mapping[str, torch.Tensor], vit_cfg: Mapping[str, Any], *, freeze_upto: int = 0, num_blocks: int | None = None
) -> torch.Tensor:
    """Run AnyRes ViT patch_embed + 2D pos_embed + Transformer blocks -> `[B, N, hidden]` (supports frozen prefix)."""
    bsz, n_p, _ = patches_batch.shape
    dim, heads, dh, merge, eps = int(vit_cfg["hidden_size"]), int(vit_cfg["num_heads"]), int(vit_cfg["head_dim"]), int(vit_cfg["spatial_merge_size"]), float(vit_cfg["layer_norm_eps"])
    cos, sin = build_vit_rope_2d(grid_h, grid_w, merge, dh, float(vit_cfg["rope_theta"]), patches_batch.device)
    cos4, sin4 = cos.view(1, 1, n_p, dh), sin.view(1, 1, n_p, dh)
    outer_g = torch.is_grad_enabled()
    with torch.set_grad_enabled(outer_g and freeze_upto <= 0):
        wd = params["model.visual.patch_embed.proj.weight"].dtype
        hidden = F.linear(patches_batch.to(wd), params["model.visual.patch_embed.proj.weight"].reshape(dim, -1), params["model.visual.patch_embed.proj.bias"].to(wd))
        hidden = hidden + interpolate_pos_embed_2d(params["model.visual.pos_embed.weight"], grid_h, grid_w, merge, int(vit_cfg["num_grid_per_side"])).unsqueeze(0)
    for bi in range(int(vit_cfg["depth"]) if num_blocks is None else min(int(vit_cfg["depth"]), int(num_blocks))):
        b = f"model.visual.blocks.{bi}"
        w_dt = params[f"{b}.attn.qkv.weight"].dtype
        with torch.set_grad_enabled(outer_g and bi >= freeze_upto):
            h_in = hidden.to(w_dt)
            x = F.layer_norm(h_in.float(), (dim,), params[f"{b}.norm1.weight"].float(), params[f"{b}.norm1.bias"].float(), eps).to(w_dt)
            qkv = F.linear(x, params[f"{b}.attn.qkv.weight"], params[f"{b}.attn.qkv.bias"].to(w_dt)).view(bsz, n_p, 3, heads, dh).permute(2, 0, 3, 1, 4)
            attn = F.scaled_dot_product_attention(_apply_rope_half(qkv[0], cos4, sin4), _apply_rope_half(qkv[1], cos4, sin4), qkv[2], is_causal=False)
            h_in = h_in + F.linear(attn.transpose(1, 2).contiguous().view(bsz, n_p, dim), params[f"{b}.attn.proj.weight"], params[f"{b}.attn.proj.bias"].to(w_dt))
            x2 = F.layer_norm(h_in.float(), (dim,), params[f"{b}.norm2.weight"].float(), params[f"{b}.norm2.bias"].float(), eps).to(w_dt)
            m = F.gelu(F.linear(x2, params[f"{b}.mlp.linear_fc1.weight"], params[f"{b}.mlp.linear_fc1.bias"].to(w_dt)), approximate="tanh")
            hidden = h_in + F.linear(m, params[f"{b}.mlp.linear_fc2.weight"], params[f"{b}.mlp.linear_fc2.bias"].to(w_dt))
    return hidden


def forward_anyres_vit_merger(hidden: torch.Tensor, params: Mapping[str, torch.Tensor], vit_cfg: Mapping[str, Any]) -> torch.Tensor:
    """Run 2x2 Pixel-Shuffle PatchMerger (`norm -> linear_fc1 -> exact GELU -> linear_fc2`) -> `[B, N/4, out_hidden]`."""
    bsz, n_p, dim = hidden.shape
    merge, eps = int(vit_cfg["spatial_merge_size"]), float(vit_cfg["layer_norm_eps"])
    wd = params["model.visual.merger.linear_fc1.weight"].dtype
    normed = F.layer_norm(hidden.float(), (dim,), params["model.visual.merger.norm.weight"].float(), params["model.visual.merger.norm.bias"].float(), eps).to(wd)
    mg = F.gelu(F.linear(normed.reshape(bsz, n_p // (merge * merge), int(vit_cfg["merge_dim"])), params["model.visual.merger.linear_fc1.weight"], params["model.visual.merger.linear_fc1.bias"].to(wd)), approximate="none")
    return F.linear(mg, params["model.visual.merger.linear_fc2.weight"], params["model.visual.merger.linear_fc2.bias"].to(wd))


def forward_anyres_vit_batch(
    patches_batch: torch.Tensor, grid_h: int, grid_w: int, params: Mapping[str, torch.Tensor], vit_cfg: Mapping[str, Any], *, freeze_upto: int = 0
) -> torch.Tensor:
    """Run batched AnyRes ViT + 2x2 Pixel-Shuffle PatchMerger -> `[B, N/4, out_hidden]`."""
    return forward_anyres_vit_merger(forward_anyres_vit_blocks(patches_batch, grid_h, grid_w, params, vit_cfg, freeze_upto=freeze_upto), params, vit_cfg)


def encode_anyres_screen(
    image_rgb: np.ndarray | torch.Tensor, params: Mapping[str, torch.Tensor], vit_cfg: Mapping[str, Any], *, include_local_crops: bool = True
) -> dict[str, Any]:
    """Encode a 1080p/2K/4K RGB screen into Core-v3 `[T_vis, 1024]` visual tokens + tile spans."""
    w_ref = params["model.visual.patch_embed.proj.weight"]
    dev, dtype = w_ref.device, w_ref.dtype
    if isinstance(image_rgb, np.ndarray):
        buf = np.ascontiguousarray(image_rgb)
        if not buf.flags.writeable:
            buf = buf.copy()
        arr = torch.from_numpy(buf)
    else:
        arr = image_rgb
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image [H, W, 3], got {tuple(arr.shape)}")
    h, w, _ = arr.shape
    tiles = plan_anyres_tiles(w, h, vit_cfg, include_local_crops=include_local_crops)
    # Transfer uint8 compactly over PCIe first, then normalize directly on GPU (zero CPU-GPU sync stall)
    arr_dev = arr.to(device=dev)
    img_chw = arr_dev.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32)
    img_chw = img_chw.mul(1.0 / 127.5).sub(1.0) if arr.dtype == torch.uint8 else img_chw.sub(0.5).mul(2.0)
    groups: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for t in tiles:
        groups.setdefault((t["target_h"], t["target_w"]), []).append(t)
    per_tile: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for (th, tw), grp in groups.items():
            crops = []
            for t in grp:
                x1, y1, x2, y2 = t["px_bbox"]
                c = img_chw[:, :, y1:y2, x1:x2]
                c = c if (c.shape[2] == th and c.shape[3] == tw) else F.interpolate(c, size=(th, tw), mode="bilinear", align_corners=False, antialias=True)
                crops.append(c.to(dtype=dtype))
            emb = forward_anyres_vit_batch(extract_merged_patches_tensor(torch.cat(crops, dim=0), vit_cfg), th // int(vit_cfg["patch_size"]), tw // int(vit_cfg["patch_size"]), params, vit_cfg)
            for idx, t in enumerate(grp):
                per_tile[t["tile_id"]] = emb[idx]
    visual_embeds = torch.cat([per_tile[t["tile_id"]] for t in tiles], dim=0)
    return {"visual_embeds": visual_embeds, "tiles": tiles, "num_visual_tokens": int(visual_embeds.shape[0]), "out_hidden_size": int(visual_embeds.shape[1]), "dtype": str(dtype), "device": str(dev)}


def build_anyres_mrope_positions(total_len: int, vision_spans: Sequence[Mapping[str, int]], vit_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Exact 1:1 Python mirror of ORLM `mrope.zig:buildMropePlan` for multi-tile AnyRes screens."""
    ms = int(vit_cfg["spatial_merge_size"])
    pos_t, pos_h, pos_w = [0] * total_len, [0] * total_len, [0] * total_len
    cur, next_p, max_p = 0, 0, -1
    for sp in vision_spans:
        start, length = int(sp["start_pos"]), int(sp["len"])
        if start < cur or start + length > total_len:
            raise ValueError("Invalid vision span bounds")
        for k in range(start - cur):
            p = next_p + k
            pos_t[cur + k] = pos_h[cur + k] = pos_w[cur + k] = p
            max_p = max(max_p, p)
        base, lt, lh, lw = next_p + (start - cur), max(1, int(sp.get("grid_t", 1))), int(sp["grid_h"]) // ms, int(sp["grid_w"]) // ms
        if lt * lh * lw != length:
            raise ValueError(f"Vision span grid mismatch: {lt}*{lh}*{lw} != {length}")
        idx = start
        for it in range(lt):
            for ih in range(lh):
                for iw in range(lw):
                    pos_t[idx], pos_h[idx], pos_w[idx] = base + it, base + ih, base + iw
                    max_p = max(max_p, base + it, base + ih, base + iw)
                    idx += 1
        cur, next_p = start + length, max_p + 1
    for k in range(total_len - cur):
        p = next_p + k
        pos_t[cur + k] = pos_h[cur + k] = pos_w[cur + k] = p
        max_p = max(max_p, p)
    return {"pos_t": pos_t, "pos_h": pos_h, "pos_w": pos_w, "mrope_delta": (max_p + 1) - total_len if vision_spans else 0, "mrope_section": tuple(vit_cfg["mrope_section"])}


def verify_orlm_vision_contract(params: Mapping[str, torch.Tensor], vit_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Validate 1:1 tensor names, shapes, FP16 slab estimate, and <=90M budget against ORLM loader.zig."""
    depth, dim, mlp, out_d, mg_d, n_pos = int(vit_cfg["depth"]), int(vit_cfg["hidden_size"]), int(vit_cfg["intermediate_size"]), int(vit_cfg["out_hidden_size"]), int(vit_cfg["merge_dim"]), int(vit_cfg["num_position_embeddings"])
    exp: dict[str, int] = {
        "model.visual.patch_embed.proj.weight": dim * int(vit_cfg["patch_dim"]), "model.visual.patch_embed.proj.bias": dim,
        "model.visual.pos_embed.weight": n_pos * dim, "model.visual.merger.norm.weight": dim, "model.visual.merger.norm.bias": dim,
        "model.visual.merger.linear_fc1.weight": mg_d * mg_d, "model.visual.merger.linear_fc1.bias": mg_d,
        "model.visual.merger.linear_fc2.weight": out_d * mg_d, "model.visual.merger.linear_fc2.bias": out_d,
    }
    for bi in range(depth):
        b = f"model.visual.blocks.{bi}"
        exp.update({
            f"{b}.norm1.weight": dim, f"{b}.norm1.bias": dim, f"{b}.norm2.weight": dim, f"{b}.norm2.bias": dim,
            f"{b}.attn.qkv.weight": 3 * dim * dim, f"{b}.attn.qkv.bias": 3 * dim, f"{b}.attn.proj.weight": dim * dim, f"{b}.attn.proj.bias": dim,
            f"{b}.mlp.linear_fc1.weight": mlp * dim, f"{b}.mlp.linear_fc1.bias": mlp, f"{b}.mlp.linear_fc2.weight": dim * mlp, f"{b}.mlp.linear_fc2.bias": dim,
        })
    missing = [k for k in exp if k not in params]
    mismatched = [k for k, n in exp.items() if k in params and int(params[k].numel()) != n]
    counts = count_anyres_vit_params(params)
    slab = 0
    for k, t in params.items():
        is_vec = k.endswith(".bias") or k.endswith("norm1.weight") or k.endswith("norm2.weight") or k.endswith("merger.norm.weight")
        slab = ((slab + 255) // 256) * 256 + t.numel() * (4 if is_vec else 2)
    return {
        "passed": (not missing) and (not mismatched) and counts["total_params"] <= MAX_ANYRES_VIT_PARAMS,
        "expected_tensors": expected_orlm_vision_tensor_count(depth), "actual_tensors": len(params),
        "missing_tensors": missing, "mismatched_tensors": mismatched, "total_params": counts["total_params"],
        "param_cap": MAX_ANYRES_VIT_PARAMS, "orlm_fp16_slab_mib": round((slab + 4096) / (1024 * 1024), 2),
        "orlm_vision_config": {k: int(vit_cfg[k]) for k in ("depth", "hidden_size", "num_heads", "intermediate_size", "out_hidden_size", "patch_size", "spatial_merge_size", "temporal_patch_size", "in_channels", "num_position_embeddings")},
    }


def benchmark_anyres_screen_latency(
    vit_cfg: Mapping[str, Any], *, width: int = 1920, height: int = 1080, device: str = "cuda", warmup: int = 4, runs: int = 12
) -> dict[str, Any]:
    """Measure real GPU end-to-end 1080p AnyRes screen encoding latency (ms)."""
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dev, dtype = torch.device(device if use_cuda else "cpu"), (torch.float16 if use_cuda else torch.float32)
    params = init_anyres_vit_params(vit_cfg, seed=7, dtype=dtype, device=dev)
    img = np.random.default_rng(7).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    for _ in range(warmup):
        out = encode_anyres_screen(img, params, vit_cfg)
    if use_cuda:
        torch.cuda.synchronize(dev)
    ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = encode_anyres_screen(img, params, vit_cfg)
        if use_cuda:
            torch.cuda.synchronize(dev)
        ms.append((time.perf_counter() - t0) * 1000.0)
    s = sorted(ms)
    return {
        "device": str(dev), "gpu_name": torch.cuda.get_device_name(dev) if use_cuda else "cpu",
        "resolution": [width, height], "num_tiles": len(out["tiles"]),
        "tile_kinds": [t["kind"] for t in out["tiles"]], "num_visual_tokens": out["num_visual_tokens"],
        "median_ms": round(s[len(s) // 2], 3), "min_ms": round(s[0], 3), "p95_ms": round(s[int(0.95 * (len(s) - 1))], 3),
        "runs_ms": [round(x, 3) for x in ms], "params": count_anyres_vit_params(params)["total_params"],
    }


def export_anyres_vit_metadata(vit_cfg: Mapping[str, Any], params: Mapping[str, torch.Tensor], out_path: Path) -> Path:
    """Write ORLM-compatible vision_config + contract verification JSON report."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verify_orlm_vision_contract(params, vit_cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
