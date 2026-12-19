"""Pure-functional lightweight focused ViT frontend aligned 1:1 with ORLM model.visual.* (0 class)."""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F


def init_vision_params(
    cfg: Mapping[str, Any],
    *,
    seed: int = 0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Initialize all `model.visual.*` tensors matching ORLM src/vision/loader.zig exactly."""
    vc = cfg["vision"]
    d_vis = int(vc["hidden_size"])
    d_ff = int(vc["intermediate_size"])
    d_out = int(vc["out_hidden_size"])
    depth = int(vc["depth"])
    p_sz = int(vc["patch_size"])
    m_sz = int(vc["spatial_merge_size"])
    t_sz = int(vc["temporal_patch_size"])
    in_ch = int(vc["in_channels"])
    n_pos = int(vc["num_position_embeddings"])
    g = torch.Generator(device="cpu").manual_seed(seed + 701)

    def _mat(shape: tuple[int, ...], scale: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(device=device, dtype=dtype)

    def _zeros(size: int) -> torch.Tensor:
        return torch.zeros(size, device=device, dtype=torch.float32)

    def _ones(size: int) -> torch.Tensor:
        return torch.ones(size, device=device, dtype=torch.float32)

    params: dict[str, torch.Tensor] = {
        "patch_embed.proj.weight": _mat((d_vis, in_ch, t_sz, p_sz, p_sz)),
        "patch_embed.proj.bias": _zeros(d_vis),
        "pos_embed.weight": _mat((n_pos, d_vis)),
    }
    for bi in range(depth):
        p = f"blocks.{bi}"
        params[f"{p}.norm1.weight"] = _ones(d_vis)
        params[f"{p}.norm1.bias"] = _zeros(d_vis)
        params[f"{p}.norm2.weight"] = _ones(d_vis)
        params[f"{p}.norm2.bias"] = _zeros(d_vis)
        params[f"{p}.attn.qkv.weight"] = _mat((3 * d_vis, d_vis))
        params[f"{p}.attn.qkv.bias"] = _zeros(3 * d_vis)
        params[f"{p}.attn.proj.weight"] = _mat((d_vis, d_vis), scale=0.02 / math.sqrt(max(depth, 1)))
        params[f"{p}.attn.proj.bias"] = _zeros(d_vis)
        params[f"{p}.mlp.linear_fc1.weight"] = _mat((d_ff, d_vis))
        params[f"{p}.mlp.linear_fc1.bias"] = _zeros(d_ff)
        params[f"{p}.mlp.linear_fc2.weight"] = _mat((d_vis, d_ff), scale=0.02 / math.sqrt(max(depth, 1)))
        params[f"{p}.mlp.linear_fc2.bias"] = _zeros(d_vis)

    m_dim = d_vis * m_sz * m_sz
    params["merger.norm.weight"] = _ones(d_vis)
    params["merger.norm.bias"] = _zeros(d_vis)
    params["merger.linear_fc1.weight"] = _mat((m_dim, m_dim))
    params["merger.linear_fc1.bias"] = _zeros(m_dim)
    params["merger.linear_fc2.weight"] = _mat((d_out, m_dim))
    params["merger.linear_fc2.bias"] = _zeros(d_out)
    return params


def _bilinear_pos_embed(
    pos_embed: torch.Tensor,
    grid_h: int,
    grid_w: int,
    merge_size: int,
) -> torch.Tensor:
    """Interpolate learned 2D grid positional embeddings in spatial-merge order."""
    n_pos, d_vis = int(pos_embed.shape[0]), int(pos_embed.shape[1])
    side = int(round(math.sqrt(n_pos)))
    grid = pos_embed.float().reshape(1, side, side, d_vis).permute(0, 3, 1, 2)  # [1, D, S, S]
    interp = F.interpolate(grid, size=(grid_h, grid_w), mode="bilinear", align_corners=True)
    # Reorder into spatial_merge_size x spatial_merge_size blocks matching Qwen3.5/ORLM merger
    hm, wm = grid_h // merge_size, grid_w // merge_size
    blk = interp[0].permute(1, 2, 0).reshape(hm, merge_size, wm, merge_size, d_vis)
    return blk.permute(0, 2, 1, 3, 4).reshape(grid_h * grid_w, d_vis)


def _vision_2d_rope(x: torch.Tensor, grid_h: int, grid_w: int, merge_size: int, theta: float = 10000.0) -> torch.Tensor:
    """Apply 2D spatial RoPE over ViT head_dim [N, H, D] matching ORLM patch_embed.cu."""
    _, _, hd = x.shape
    half = hd // 2
    quarter = half // 2
    dev = x.device
    hm, wm = grid_h // merge_size, grid_w // merge_size
    h_idx = torch.arange(grid_h, device=dev, dtype=torch.float32).reshape(hm, merge_size)
    w_idx = torch.arange(grid_w, device=dev, dtype=torch.float32).reshape(wm, merge_size)
    hh = h_idx[:, None, :, None].expand(hm, wm, merge_size, merge_size).reshape(-1)
    ww = w_idx[None, :, None, :].expand(hm, wm, merge_size, merge_size).reshape(-1)
    inv_freq = float(theta) ** (-2.0 * torch.arange(quarter, device=dev, dtype=torch.float32) / float(half))
    ang_h = hh.unsqueeze(-1) * inv_freq  # [N, quarter]
    ang_w = ww.unsqueeze(-1) * inv_freq  # [N, quarter]
    ang = torch.cat([ang_h, ang_w], dim=-1)  # [N, half]
    cos = torch.cos(ang).unsqueeze(1)
    sin = torch.sin(ang).unsqueeze(1)
    xf = x.float()
    x0, x1 = xf[..., :half], xf[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).to(dtype=x.dtype)


def forward_vision_frontend(
    pixel_values: torch.Tensor,
    vis_params: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    *,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Run focused ViT frontend over patchified image [N_patches, C*T*P*P] -> [N_merged, d_model].

    Supports either raw image tensor [B, C, H, W] (auto-patchified into 2x2 merge order)
    or pre-patchified tensor [N_patches, C * T * P * P].
    """
    vc = cfg["vision"]
    d_vis = int(vc["hidden_size"])
    n_heads = int(vc["num_heads"])
    hd = d_vis // n_heads
    depth = int(vc["depth"])
    p_sz = int(vc["patch_size"])
    m_sz = int(vc["spatial_merge_size"])
    t_sz = int(vc["temporal_patch_size"])
    in_ch = int(vc["in_channels"])
    dev = pixel_values.device
    dt = pixel_values.dtype

    if pixel_values.ndim == 4:
        # [B, C, H, W] -> process first image in batch into spatial-merge patch sequence
        img = pixel_values[0]
        img_h, img_w = int(img.shape[1]), int(img.shape[2])
        grid_h, grid_w = img_h // p_sz, img_w // p_sz
        hm, wm = grid_h // m_sz, grid_w // m_sz
        patches = img.reshape(in_ch, hm, m_sz, p_sz, wm, m_sz, p_sz)
        patches = patches.permute(1, 4, 2, 5, 0, 3, 6).reshape(grid_h * grid_w, in_ch, 1, p_sz, p_sz)
        patches = patches.expand(-1, -1, t_sz, -1, -1).reshape(grid_h * grid_w, -1)
    else:
        patches = pixel_values

    n_patches = int(patches.shape[0])
    if grid_h * grid_w != n_patches or (grid_h % m_sz) != 0 or (grid_w % m_sz) != 0:
        raise ValueError(f"Vision grid ({grid_h}x{grid_w}) incompatible with {n_patches} patches & merge={m_sz}")

    proj_w = vis_params["patch_embed.proj.weight"].to(device=dev, dtype=dt).reshape(d_vis, -1)
    proj_b = vis_params["patch_embed.proj.bias"].to(device=dev, dtype=dt)
    x = F.linear(patches, proj_w, proj_b)
    pos = _bilinear_pos_embed(vis_params["pos_embed.weight"].to(device=dev), grid_h, grid_w, m_sz).to(dtype=dt)
    x = x + pos

    for bi in range(depth):
        p = f"blocks.{bi}"
        h1 = F.layer_norm(
            x.float(), (d_vis,),
            vis_params[f"{p}.norm1.weight"].to(device=dev, dtype=torch.float32),
            vis_params[f"{p}.norm1.bias"].to(device=dev, dtype=torch.float32),
            eps=1e-6,
        ).to(dtype=dt)
        qkv = F.linear(h1, vis_params[f"{p}.attn.qkv.weight"].to(device=dev, dtype=dt), vis_params[f"{p}.attn.qkv.bias"].to(device=dev, dtype=dt))
        q, k, v = qkv.reshape(n_patches, 3, n_heads, hd).unbind(dim=1)
        q = _vision_2d_rope(q, grid_h, grid_w, m_sz)
        k = _vision_2d_rope(k, grid_h, grid_w, m_sz)
        attn = F.scaled_dot_product_attention(
            q.float().transpose(0, 1).unsqueeze(0),
            k.float().transpose(0, 1).unsqueeze(0),
            v.float().transpose(0, 1).unsqueeze(0),
            is_causal=False,
        )[0].transpose(0, 1).reshape(n_patches, d_vis).to(dtype=dt)
        x = x + F.linear(attn, vis_params[f"{p}.attn.proj.weight"].to(device=dev, dtype=dt), vis_params[f"{p}.attn.proj.bias"].to(device=dev, dtype=dt))

        h2 = F.layer_norm(
            x.float(), (d_vis,),
            vis_params[f"{p}.norm2.weight"].to(device=dev, dtype=torch.float32),
            vis_params[f"{p}.norm2.bias"].to(device=dev, dtype=torch.float32),
            eps=1e-6,
        ).to(dtype=dt)
        fc1 = F.linear(h2, vis_params[f"{p}.mlp.linear_fc1.weight"].to(device=dev, dtype=dt), vis_params[f"{p}.mlp.linear_fc1.bias"].to(device=dev, dtype=dt))
        fc1 = F.gelu(fc1, approximate="tanh")
        x = x + F.linear(fc1, vis_params[f"{p}.mlp.linear_fc2.weight"].to(device=dev, dtype=dt), vis_params[f"{p}.mlp.linear_fc2.bias"].to(device=dev, dtype=dt))

    # 2x2 Spatial Patch Merger matching ORLM vision/loader.zig
    x_norm = F.layer_norm(
        x.float(), (d_vis,),
        vis_params["merger.norm.weight"].to(device=dev, dtype=torch.float32),
        vis_params["merger.norm.bias"].to(device=dev, dtype=torch.float32),
        eps=1e-6,
    ).to(dtype=dt)
    merged = x_norm.reshape(n_patches // (m_sz * m_sz), d_vis * m_sz * m_sz)
    m1 = F.gelu(F.linear(merged, vis_params["merger.linear_fc1.weight"].to(device=dev, dtype=dt), vis_params["merger.linear_fc1.bias"].to(device=dev, dtype=dt)))
    return F.linear(m1, vis_params["merger.linear_fc2.weight"].to(device=dev, dtype=dt), vis_params["merger.linear_fc2.bias"].to(device=dev, dtype=dt))
