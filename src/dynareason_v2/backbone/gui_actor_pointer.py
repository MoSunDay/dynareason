"""Pure-functional self-trained ~6M GUI-Actor v2 88x160 RGB-Fused + Learned Multi-Head Match + Per-Cell Offset Pointer Head (0 class)."""

from __future__ import annotations

import json, math, random, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from ..data_pipeline.pc_ui_coord_factory import format_coord_target, format_grounding_instruction
from ..data_pipeline.pc_ui_scene_renderer import render_scene_to_rgb_array
from .anyres_screen_vit import extract_merged_patches_tensor, forward_anyres_vit_blocks
from .core_v3_loop import forward_core_v3
from .diloco_sync import diloco_outer_merge, init_outer_nesterov_state
from .stage2v_data_pack import extract_anyres_tile_crops_chw, generate_universal_ui_scene

GUI_ACTOR_ACTIONS: tuple[str, ...] = ("click", "type_text", "double_click", "right_click")
_ACTION_TO_IDX: dict[str, int] = {a: i for i, a in enumerate(GUI_ACTOR_ACTIONS)}

def make_gui_actor_pointer_config(*, d_model: int = 256, num_heads: int = 8, vis_dim: int = 768, llm_dim: int = 1024) -> dict[str, int]:
    """Return canonical config for the ~6M pure-functional GUI-Actor v2 coordinate pointer head."""
    return {"d_model": int(d_model), "num_heads": int(num_heads), "head_dim": int(d_model) // int(num_heads), "vis_dim": int(vis_dim), "llm_dim": int(llm_dim), "num_actions": len(GUI_ACTOR_ACTIONS), "vit_blocks": 10}

def init_gui_actor_pointer_params(ptr_cfg: Mapping[str, int], *, seed: int = 42, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    """Initialize 100% self-trained pure-functional GUI-Actor v2 pointer parameter dict (0 external weights)."""
    d, nh, vd, ld, na = int(ptr_cfg["d_model"]), int(ptr_cfg["num_heads"]), int(ptr_cfg["vis_dim"]), int(ptr_cfg["llm_dim"]), int(ptr_cfg["num_actions"])
    hd = 128
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    w = lambda sh, s=0.02: (torch.randn(sh, generator=gen, dtype=torch.float32) * s).to(device)
    z = lambda sh: torch.zeros(sh, dtype=torch.float32, device=device)
    return {
        "rgb_c1_w": w((48, 3, 3, 3), 0.08), "rgb_c1_b": z((48,)), "rgb_c2_w": w((96, 48, 3, 3), 0.05), "rgb_c2_b": z((96,)),
        "rgb_c3_w": w((hd, 96, 3, 3), 0.04), "rgb_c3_b": z((hd,)), "rgb_down_w": w((d, hd, 3, 3), 0.03), "rgb_down_b": z((d,)),
        "lc_c1_w": w((32, 6, 5, 5), 0.04), "lc_c1_b": z((32,)), "lc_c2_w": w((64, 32, 3, 3), 0.04), "lc_c2_b": z((64,)), "lc_c3_w": w((hd, 64, 3, 3), 0.04), "lc_c3_b": z((hd,)), "lc_o_w": z((hd, hd, 3, 3)), "lc_o_b": z((hd,)),
        "v16_w": w((d, vd)), "v16_b": z((d,)), "r16_w": w((ld, vd), 0.01), "r16_b": z((ld,)), "pos_w": w((d, 12)), "pos_b": z((d,)),
        "conv1_w": w((d, d, 3, 5), 0.03), "conv1_b": z((d,)), "conv2_w": w((d, d, 3, 5), 0.03), "conv2_b": z((d,)), "conv3_w": w((d, d, 3, 3), 0.03), "conv3_b": z((d,)),
        "q_in_w": w((d, ld)), "q_in_b": z((d,)), "q_c_w": w((d, ld)), "q_c_b": z((d,)), "q_cpos_w": w((d, 8)), "q_cpos_b": z((d,)),
        "q_sa_qkv_w": w((3 * d, d)), "q_sa_qkv_b": z((3 * d,)), "q_sa_o_w": w((d, d)), "q_sa_o_b": z((d,)), "q_mlp1_w": w((d * 2, d)), "q_mlp1_b": z((d * 2,)), "q_mlp2_w": w((d, d * 2)), "q_mlp2_b": z((d,)),
        "qv_q_w": w((d, d)), "qv_k_w": w((d, d)), "qv_v_w": w((d, d)), "qv_o_w": w((d, d)), "qv_mlp1_w": w((d * 2, d)), "qv_mlp1_b": z((d * 2,)), "qv_mlp2_w": w((d, d * 2)), "qv_mlp2_b": z((d,)),
        "vx_q_w": w((d, d)), "vx_k_w": w((d, d)), "vx_v_w": w((d, d)), "vx_o_w": w((d, d)), "vx_mlp1_w": w((d * 2, d)), "vx_mlp1_b": z((d * 2,)), "vx_mlp2_w": w((d, d * 2)), "vx_mlp2_b": z((d,)),
        "hi_fuse_w": w((hd, d + hd + 12, 1, 1), 0.04), "hi_fuse_b": z((hd,)), "mk_w": w((hd, hd)), "mq_w": w((hd, d)), "mqp_w": w((hd, d)),
        "hm_c1_w": w((96, hd + 3 * nh + 5, 3, 5), 0.03), "hm_c1_b": z((96,)), "hm_c2_w": w((96, 96, 3, 5), 0.03), "hm_c2_b": z((96,)), "hm_c3_w": w((96, 96, 3, 3), 0.03), "hm_c3_b": z((96,)),
        "row_c_w": z((96, 192, 1, 1)), "row_c_b": z((96,)), "ct_pos_w": w((96, 4), 0.02), "ct_qkv_w": w((288, 96), 0.02), "ct_o_w": z((96, 96)), "ct_o_b": z((96,)), "hm_out_w": w((5, 96, 1, 1), 0.02), "hm_out_b": z((5,)),
        "act_w": w((na, d)), "act_b": z((na,)),
    }

def save_gui_actor_pointer(ptr_params: Mapping[str, torch.Tensor], ptr_cfg: Mapping[str, int], out_dir: Path) -> dict[str, Any]:
    """Export GUI-Actor v2 pointer head to FP16 safetensors alongside ORLM export dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_path = out_dir / "gui_actor_pointer.safetensors"
    tensors = {k: v.detach().cpu().to(torch.float16).contiguous() for k, v in ptr_params.items()}
    save_file(tensors, str(sf_path))
    n_params = sum(int(t.numel()) for t in tensors.values())
    meta = {"config": dict(ptr_cfg), "param_count": n_params, "file_mib": round(sf_path.stat().st_size / (1024 * 1024), 2), "actions": list(GUI_ACTOR_ACTIONS)}
    (out_dir / "gui_actor_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta

def load_gui_actor_pointer(model_dir: Path, device: str | torch.device = "cpu") -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Load exported GUI-Actor pointer safetensors & config."""
    meta = json.loads((model_dir / "gui_actor_config.json").read_text(encoding="utf-8"))
    out: dict[str, torch.Tensor] = {}
    with safe_open(str(model_dir / "gui_actor_pointer.safetensors"), framework="pt", device="cpu") as fh:
        for k in fh.keys():
            out[k] = fh.get_tensor(k).float().to(device)
    return out, {k: int(v) for k, v in meta["config"].items()}

def _unmerge_to_raster(h_merged: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    mh, mw = gh // 2, gw // 2
    return h_merged.view(h_merged.shape[0], mh, mw, 2, 2, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(h_merged.shape[0], gh, gw, -1)

def _raster_coords(gh: int, gw: int, norm_bbox: Sequence[int], device: torch.device) -> torch.Tensor:
    tx1, ty1, tx2, ty2 = (float(v) for v in norm_bbox)
    ys = (ty1 + (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) / float(gh) * (ty2 - ty1)) / 1000.0
    xs = (tx1 + (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) / float(gw) * (tx2 - tx1)) / 1000.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)

def _pos_features_2d(coords: torch.Tensor) -> torch.Tensor:
    x, y = coords[..., 0:1], coords[..., 1:2]
    return torch.cat([
        x * 2.0 - 1.0, y * 2.0 - 1.0,
        torch.sin(x * math.pi), torch.cos(x * math.pi), torch.sin(y * math.pi), torch.cos(y * math.pi),
        torch.sin(x * 2.0 * math.pi), torch.cos(x * 2.0 * math.pi), torch.sin(y * 2.0 * math.pi), torch.cos(y * 2.0 * math.pi),
        torch.sin(x * 4.0 * math.pi), torch.cos(y * 4.0 * math.pi),
    ], dim=-1)

def _char_pos_1d(length: int, device: torch.device) -> torch.Tensor:
    p = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(-1) / max(1.0, float(length))
    return torch.cat([p * 2.0 - 1.0, torch.sin(p * math.pi), torch.cos(p * math.pi), torch.sin(p * 2.0 * math.pi), torch.cos(p * 2.0 * math.pi), torch.sin(p * 4.0 * math.pi), torch.cos(p * 4.0 * math.pi), p * p], dim=-1)

def _extract_quoted_label(inst: str) -> str:
    if "「" in inst and "」" in inst:
        return inst.split("「", 1)[1].split("」", 1)[0]
    for qm in (chr(39), chr(34)):
        if qm in inst:
            ps = inst.split(qm)
            if len(ps) >= 3:
                return ps[1]
    return inst[-32:]

def _mha(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, n_heads: int, key_mask: torch.Tensor | None = None) -> torch.Tensor:
    bsz, tq, d = q.shape
    tk, dh = k.shape[1], d // n_heads
    qh, kh, vh = q.view(bsz, tq, n_heads, dh).transpose(1, 2), k.view(bsz, tk, n_heads, dh).transpose(1, 2), v.view(bsz, tk, n_heads, dh).transpose(1, 2)
    am = None if key_mask is None else torch.zeros((bsz, 1, 1, tk), device=q.device, dtype=qh.dtype).masked_fill(key_mask[:, None, None, :] == 0, -1e9)
    return F.scaled_dot_product_attention(qh, kh, vh, attn_mask=am).transpose(1, 2).contiguous().view(bsz, tq, d)

def _encode_queries_frozen_core(
    instructions: Sequence[str], llm_params: Mapping[str, Any], cfg: Mapping[str, Any], tok: Tokenizer, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    eos = int(cfg["special_tokens"]["<|im_end|>"])
    bpe_rows = [tok.encode(f"<|im_start|>user\n{inst}<|im_end|>").ids for inst in instructions]
    mt = max(len(r) for r in bpe_rows)
    xb = torch.tensor([r + [eos] * (mt - len(r)) for r in bpe_rows], dtype=torch.long, device=device)
    mb = torch.tensor([[1.0] * len(r) + [0.0] * (mt - len(r)) for r in bpe_rows], dtype=torch.float32, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        h_bpe = forward_core_v3(xb, llm_params, cfg, loop_steps=1)["hidden"].float()
    char_rows = [[tok.encode(ch).ids[0] for ch in _extract_quoted_label(inst)[:32] if tok.encode(ch).ids] or [eos] for inst in instructions]
    mc = max(len(r) for r in char_rows)
    xc = torch.tensor([r + [eos] * (mc - len(r)) for r in char_rows], dtype=torch.long, device=device)
    mc_m = torch.tensor([[1.0] * len(r) + [0.0] * (mc - len(r)) for r in char_rows], dtype=torch.float32, device=device)
    h_chr = F.embedding(xc, llm_params["embed_tokens.weight"].to(device)).float()
    return h_bpe, mb, h_chr, mc_m

def _peak_local_decode(logits_4hw: torch.Tensor, pts_4hw: torch.Tensor, wh_4hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute distractor-free 3x5 local soft-argmax of per-cell (x, y) & (w, h) centered at peak cell."""
    qn, n_t, hh, hw = logits_4hw.shape
    peak = logits_4hw.reshape(qn, -1).argmax(dim=-1)
    pt_l, wh_l = [], []
    for qi in range(qn):
        idx = int(peak[qi].item())
        ti, rem = idx // (hh * hw), idx % (hh * hw)
        pr, pc = rem // hw, rem % hw
        r1, r2, c1, c2 = max(0, pr - 1), min(hh, pr + 2), max(0, pc - 2), min(hw, pc + 3)
        w_loc = F.softmax(logits_4hw[qi, ti, r1:r2, c1:c2].reshape(-1), dim=0)
        pt_l.append(w_loc @ pts_4hw[qi, ti, r1:r2, c1:c2].reshape(-1, 2))
        wh_l.append(w_loc @ wh_4hw[qi, ti, r1:r2, c1:c2].reshape(-1, 2))
    return torch.stack(pt_l, dim=0), torch.stack(wh_l, dim=0)

def forward_gui_actor_pointer(
    image_rgb: np.ndarray, instructions: Sequence[str], llm_params: Mapping[str, Any], vis_params: Mapping[str, torch.Tensor],
    ptr_params: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any], ptr_cfg: Mapping[str, int],
    tok: Tokenizer, device: torch.device, *, use_peak_local_decode: bool = False,
) -> dict[str, torch.Tensor]:
    """Run frozen pristine ViT blocks.0..9 + frozen Core-v3-Fast + 88x160 RGB-fused & multi-head match GUI-Actor v2 head."""
    d, nh, ps = int(ptr_cfg["d_model"]), int(ptr_cfg["num_heads"]), int(vit_cfg["patch_size"])
    v_blks = int(ptr_cfg.get("vit_blocks", 10))
    tiles, grp = extract_anyres_tile_crops_chw(image_rgb, vit_cfg, device)
    crop_tiles = {t["tile_id"]: t for t in tiles if t["kind"] == "crop"}
    if crop_tiles:
        (th, tw), (tids_g, b_chw) = next((k, v) for k, v in grp.items() if any(tid in crop_tiles for tid in v[0]))
        k_idx = [i for i, tid in enumerate(tids_g) if tid in crop_tiles]; b_chw, sel_meta = b_chw[k_idx], [crop_tiles[tids_g[i]] for i in k_idx]
    else:
        (th, tw), (tids_g, b_chw) = next(iter(grp.items())); sel_meta = [next(t for t in tiles if t["tile_id"] == tid) for tid in tids_g]
    gh, gw, n_t = th // ps, tw // ps, len(sel_meta)
    hh, hw = gh * 2, gw * 2  # 44x80 per crop tile -> 88x160 full-screen resolution!
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        h_m = forward_anyres_vit_blocks(extract_merged_patches_tensor(b_chw, vit_cfg), gh, gw, vis_params, vit_cfg, num_blocks=v_blks)
        h_2d = _unmerge_to_raster(h_m.float(), gh, gw)
    # 3-layer RGB Pixel CNN stem (640x352 -> 44x80 stride-8) captures 16px icons, checkboxes & button edges crisply
    rgb_f = F.gelu(F.conv2d(b_chw.float(), ptr_params["rgb_c1_w"], ptr_params["rgb_c1_b"], stride=2, padding=1))
    rgb_f = F.gelu(F.conv2d(rgb_f, ptr_params["rgb_c2_w"], ptr_params["rgb_c2_b"], stride=2, padding=1))
    rgb_hi = F.gelu(F.conv2d(rgb_f, ptr_params["rgb_c3_w"], ptr_params["rgb_c3_b"], stride=2, padding=1))
    if rgb_hi.shape[2:] != (hh, hw): rgb_hi = F.interpolate(rgb_hi, size=(hh, hw), mode="bilinear", align_corners=False)
    if "lc_c1_w" in ptr_params:
        xf = b_chw.float(); lf = F.max_pool2d(F.gelu(F.conv2d(F.gelu(F.conv2d(F.gelu(F.conv2d(torch.cat([xf, (xf - F.avg_pool2d(xf, 15, stride=1, padding=7)).abs()], dim=1), ptr_params["lc_c1_w"], ptr_params["lc_c1_b"], stride=2, padding=2)), ptr_params["lc_c2_w"], ptr_params["lc_c2_b"], stride=2, padding=1)), ptr_params["lc_c3_w"], ptr_params["lc_c3_b"], padding=1)), 2)
        rgb_hi = rgb_hi + F.conv2d(lf if lf.shape[2:] == (hh, hw) else F.interpolate(lf, size=(hh, hw), mode="bilinear", align_corners=False), ptr_params["lc_o_w"], ptr_params["lc_o_b"], padding=1)
    rgb_lo = F.gelu(F.conv2d(rgb_hi, ptr_params["rgb_down_w"], ptr_params["rgb_down_b"], stride=2, padding=1)).permute(0, 2, 3, 1)
    coords_lo = torch.stack([_raster_coords(gh, gw, tm["norm_bbox"], device) for tm in sel_meta], dim=0)
    coords_hi = torch.stack([_raster_coords(hh, hw, tm["norm_bbox"], device) for tm in sel_meta], dim=0)
    v0 = F.layer_norm(F.linear(h_2d, ptr_params["v16_w"], ptr_params["v16_b"]) + rgb_lo + F.linear(_pos_features_2d(coords_lo), ptr_params["pos_w"], ptr_params["pos_b"]), (d,))
    vc = v0.permute(0, 3, 1, 2)
    vc = vc + F.gelu(F.conv2d(vc, ptr_params["conv1_w"], ptr_params["conv1_b"], padding=(1, 2)))
    vc = vc + F.gelu(F.conv2d(vc, ptr_params["conv2_w"], ptr_params["conv2_b"], padding=(1, 2)))
    vc = vc + F.gelu(F.conv2d(vc, ptr_params["conv3_w"], ptr_params["conv3_b"], padding=(1, 1)))
    v_flat = F.layer_norm(vc.permute(0, 2, 3, 1).reshape(-1, d), (d,))
    h_bpe, mb, h_chr, mc_m = _encode_queries_frozen_core(instructions, llm_params, cfg, tok, device)
    qn = h_bpe.shape[0]
    qb = F.layer_norm(F.linear(h_bpe, ptr_params["q_in_w"], ptr_params["q_in_b"]), (d,))
    qc = F.layer_norm(F.linear(h_chr, ptr_params["q_c_w"], ptr_params["q_c_b"]) + F.linear(_char_pos_1d(h_chr.shape[1], device), ptr_params["q_cpos_w"], ptr_params["q_cpos_b"]).unsqueeze(0), (d,))
    q, qm = torch.cat([qb, qc], dim=1), torch.cat([mb, mc_m], dim=1)
    qkv = F.linear(q, ptr_params["q_sa_qkv_w"], ptr_params["q_sa_qkv_b"]).chunk(3, dim=-1)
    q = F.layer_norm(q + F.linear(_mha(qkv[0], qkv[1], qkv[2], nh, qm), ptr_params["q_sa_o_w"], ptr_params["q_sa_o_b"]), (d,))
    q = F.layer_norm(q + F.linear(F.gelu(F.linear(q, ptr_params["q_mlp1_w"], ptr_params["q_mlp1_b"])), ptr_params["q_mlp2_w"], ptr_params["q_mlp2_b"]), (d,))
    v_exp = v_flat.unsqueeze(0).expand(qn, -1, -1)
    q = F.layer_norm(q + F.linear(_mha(F.linear(q, ptr_params["qv_q_w"]), F.linear(v_exp, ptr_params["qv_k_w"]), F.linear(v_exp, ptr_params["qv_v_w"]), nh), ptr_params["qv_o_w"]), (d,))
    q = F.layer_norm(q + F.linear(F.gelu(F.linear(q, ptr_params["qv_mlp1_w"], ptr_params["qv_mlp1_b"])), ptr_params["qv_mlp2_w"], ptr_params["qv_mlp2_b"]), (d,))
    v_q = F.layer_norm(v_exp + F.linear(_mha(F.linear(v_exp, ptr_params["vx_q_w"]), F.linear(q, ptr_params["vx_k_w"]), F.linear(q, ptr_params["vx_v_w"]), nh, qm), ptr_params["vx_o_w"]), (d,))
    v_q = F.layer_norm(v_q + F.linear(F.gelu(F.linear(v_q, ptr_params["vx_mlp1_w"], ptr_params["vx_mlp1_b"])), ptr_params["vx_mlp2_w"], ptr_params["vx_mlp2_b"]), (d,))
    # Upsample coarse v_q (22x40 -> 44x80) and fuse with high-res 44x80 RGB stem + 2D pos
    vq_up = F.interpolate(v_q.view(qn * n_t, gh, gw, d).permute(0, 3, 1, 2), size=(hh, hw), mode="bilinear", align_corners=False)
    rgb_rep = rgb_hi.unsqueeze(0).expand(qn, -1, -1, -1, -1).reshape(qn * n_t, -1, hh, hw)
    pos_hi = _pos_features_2d(coords_hi).permute(0, 3, 1, 2).unsqueeze(0).expand(qn, -1, -1, -1, -1).reshape(qn * n_t, 12, hh, hw)
    v_hi = F.gelu(F.conv2d(torch.cat([vq_up, rgb_rep, pos_hi], dim=1), ptr_params["hi_fuse_w"], ptr_params["hi_fuse_b"]))  # [qn*n_t, 128, hh, hw]
    # Learned 8-head explicit query-token & holistic-query bilinear match maps directly at 44x80!
    hd_m = v_hi.shape[1]; dh_m = hd_m // nh
    k_m = F.linear(v_hi.permute(0, 2, 3, 1), ptr_params["mk_w"]).view(qn, n_t * hh * hw, nh, dh_m)
    q_m = F.linear(q, ptr_params["mq_w"]).view(qn, q.shape[1], nh, dh_m)
    q_mean = (q * qm.unsqueeze(-1)).sum(1) / qm.sum(1, keepdim=True).clamp(min=1.0)
    qp_m = F.linear(q_mean, ptr_params["mqp_w"]).view(qn, nh, dh_m)
    scale_m = 1.0 / math.sqrt(float(dh_m))
    sim_t = torch.einsum("qthd,qnhd->qtnh", q_m, k_m) * scale_m
    sim_mask = qm[:, :, None, None]
    s_max = sim_t.masked_fill(sim_mask == 0, -1e4).max(dim=1).values
    s_avg = (sim_t * sim_mask).sum(dim=1) / sim_mask.sum(dim=1).clamp(min=1.0)
    s_pool = torch.einsum("qhd,qnhd->qnh", qp_m, k_m) * scale_m
    sim_24 = torch.cat([s_max, s_avg, s_pool], dim=-1).view(qn * n_t, hh, hw, 3 * nh).permute(0, 3, 1, 2).contiguous()
    v_r16 = F.normalize(F.linear(h_2d, ptr_params["r16_w"], ptr_params["r16_b"]), dim=-1).reshape(-1, h_chr.shape[-1])
    cs_r = torch.einsum("qcd,nd->qcn", F.normalize(h_chr, dim=-1), v_r16).view(qn, h_chr.shape[1], n_t, gh, gw)
    cm_5 = mc_m[:, :, None, None, None]
    r_max = cs_r.masked_fill(cm_5 == 0, -1.0).max(dim=1).values
    c_den = mc_m.sum(dim=1).clamp(min=1.0)[:, None, None, None]
    cs_f = cs_r.reshape(qn * h_chr.shape[1], n_t, gh, gw)
    r_w3 = (F.max_pool2d(cs_f, (1, 3), 1, (0, 1)).view(qn, -1, n_t, gh, gw) * cm_5).sum(1) / c_den
    r_w7 = (F.max_pool2d(cs_f, (1, 7), 1, (0, 3)).view(qn, -1, n_t, gh, gw) * cm_5).sum(1) / c_den
    r_w15 = (F.max_pool2d(cs_f, (1, 15), 1, (0, 7)).view(qn, -1, n_t, gh, gw) * cm_5).sum(1) / c_den
    r_z = (r_w7 - r_w7.mean(dim=(1, 2, 3), keepdim=True)) / r_w7.std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-4)
    r5_hi = F.interpolate(torch.stack([r_max, r_w3, r_w7, r_w15, r_z], dim=2).reshape(qn * n_t, 5, gh, gw), size=(hh, hw), mode="bilinear", align_corners=False)
    hm = F.gelu(F.conv2d(torch.cat([v_hi, sim_24, r5_hi], dim=1), ptr_params["hm_c1_w"], ptr_params["hm_c1_b"], padding=(1, 2)))
    hm = hm + F.gelu(F.conv2d(hm, ptr_params["hm_c2_w"], ptr_params["hm_c2_b"], padding=(1, 2)))
    hm = hm + F.gelu(F.conv2d(hm, ptr_params["hm_c3_w"], ptr_params["hm_c3_b"], padding=(1, 1)))
    if "row_c_w" in ptr_params:
        hm = hm + F.conv2d(torch.cat([hm.amax(dim=3, keepdim=True), hm.mean(dim=3, keepdim=True)], dim=1), ptr_params["row_c_w"], ptr_params["row_c_b"])
    if "ct_qkv_w" in ptr_params:
        tc = coords_hi.mean(dim=(1, 2))
        tp = F.linear(torch.cat([tc, tc * 2.0 - 1.0], dim=-1), ptr_params["ct_pos_w"]).unsqueeze(0)
        tm_qkv = F.linear(hm.amax(dim=(2, 3)).view(qn, n_t, 96) + tp, ptr_params["ct_qkv_w"]).chunk(3, dim=-1)
        hm = hm + F.linear(_mha(tm_qkv[0], tm_qkv[1], tm_qkv[2], 4), ptr_params["ct_o_w"], ptr_params["ct_o_b"]).view(qn * n_t, 96, 1, 1)
    hm_5 = F.conv2d(hm, ptr_params["hm_out_w"], ptr_params["hm_out_b"]).view(qn, n_t, 5, hh, hw)
    logits_4hw, off_4hw = hm_5[:, :, 0], 0.025 * torch.tanh(hm_5[:, :, 1:3].permute(0, 1, 3, 4, 2))
    wh_4hw, pts_4hw = torch.sigmoid(hm_5[:, :, 3:5].permute(0, 1, 3, 4, 2)), (coords_hi.unsqueeze(0) + off_4hw).clamp(0.0, 1.0)
    logits = logits_4hw.reshape(qn, -1); probs = F.softmax(logits, dim=-1)
    pt_pred, wh_pred = _peak_local_decode(logits_4hw, pts_4hw, wh_4hw) if use_peak_local_decode else (torch.einsum("qn,qnd->qd", probs, pts_4hw.reshape(qn, -1, 2)), torch.einsum("qn,qnd->qd", probs, wh_4hw.reshape(qn, -1, 2)))
    res = {"logits": logits, "logits_4hw": logits_4hw, "pts_4hw": pts_4hw, "wh_4hw": wh_4hw, "coords": coords_hi.reshape(-1, 2), "pt_pred": pt_pred, "wh_pred": wh_pred, "act_logits": F.linear(q_mean, ptr_params["act_w"], ptr_params["act_b"]), "h_bpe": h_bpe, "mb": mb, "h_chr": h_chr, "mc_m": mc_m, "q_mean": q_mean}
    if use_peak_local_decode and "gl_ic1_w" in ptr_params:
        from .gui_actor_glimpse import forward_foveated_glimpse
        gl = forward_foveated_glimpse(image_rgb, res, ptr_params, vis_params, vit_cfg, device)
        res["pt_pred"], res["wh_pred"], res["glimpse"] = gl["pt_pred"], gl["wh_pred"], gl
    return res

def predict_pc_screen_coord_pointer(
    image_rgb: np.ndarray, instruction: str, llm_params: Mapping[str, Any], vis_params: Mapping[str, torch.Tensor],
    ptr_params: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any], ptr_cfg: Mapping[str, int],
    tok: Tokenizer, device: torch.device,
) -> str:
    """Predict canonical Core-v3 `<action><point>cx,cy</point><bbox>x1,y1,x2,y2</bbox>` via GUI-Actor v2 pointer head."""
    with torch.no_grad():
        out = forward_gui_actor_pointer(image_rgb, [instruction], llm_params, vis_params, ptr_params, cfg, vit_cfg, ptr_cfg, tok, device, use_peak_local_decode=True)
    cx, cy = int(round(out["pt_pred"][0, 0].item() * 1000.0)), int(round(out["pt_pred"][0, 1].item() * 1000.0))
    bw, bh = max(4, int(round(out["wh_pred"][0, 0].item() * 1000.0))), max(4, int(round(out["wh_pred"][0, 1].item() * 1000.0)))
    bx = [max(0, cx - bw // 2), max(0, cy - bh // 2), min(1000, cx + bw // 2), min(1000, cy + bh // 2)]
    act = GUI_ACTOR_ACTIONS[int(out["act_logits"][0].argmax().item())]
    return format_coord_target(act, bx, [cx, cy])

def _sample_ptr_scene(shard_id: int, idx: int, n_queries: int) -> tuple[np.ndarray, list[str], list[list[float]], list[list[float]], list[int]]:
    sc = generate_universal_ui_scene(shard_id=shard_id, index=idx, use_universal_labels=(idx % 2 == 0), all_resolutions=True)
    rng = random.Random(int(sc["seed"]) ^ 0x517CC1B727220A95)
    if rng.random() < 0.50:
        tb_b = next((w for w in sc["widgets"] if w["id"] == "tb_primary_btn"), None)
        ft_b = [w for w in sc["widgets"] if str(w["id"]).startswith("foot_btn_")]
        if tb_b is not None and ft_b: rng.choice(ft_b)["label"] = tb_b["label"]
    seen_kl: dict[tuple[str, str], dict[str, Any]] = {}
    for w in sc["widgets"]:
        if w["kind"] not in ("button", "input", "tab", "checkbox", "menu_item", "icon_16", "text_line"): continue
        key = (str(w["kind"]), str(w.get("label", "")))
        if key not in seen_kl or w["point_norm1000"][1] < seen_kl[key]["point_norm1000"][1]: seen_kl[key] = w
    ws = list(seen_kl.values())
    hard = [w for w in ws if w["kind"] in ("icon_16", "text_line") or w["id"] == "tb_primary_btn"]
    rest = [w for w in ws if w not in hard]
    chosen = rng.sample(hard, k=min(len(hard), max(4, n_queries // 2)))
    chosen.extend(rng.sample(rest, k=min(len(rest), max(0, n_queries - len(chosen)))))
    insts, pts, bxs, acts = [], [], [], []
    for w in chosen:
        inst, act = format_grounding_instruction(w, sc["domain"], rng)
        insts.append(inst)
        pts.append([w["point_norm1000"][0] / 1000.0, w["point_norm1000"][1] / 1000.0])
        bxs.append([v / 1000.0 for v in w["bbox_norm1000"]])
        acts.append(_ACTION_TO_IDX.get(act, 0))
    return render_scene_to_rgb_array(sc), insts, pts, bxs, acts

def run_gui_actor_diloco_shard(
    base_ptr_cpu: Mapping[str, torch.Tensor], llm_gpu: Mapping[str, Any], vis_gpu: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any], ptr_cfg: Mapping[str, int], tok: Tokenizer,
    *, shard_id: int, step_offset: int, steps: int, lr: float, n_queries: int, device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Train one zero-NCCL DiLoCo shard of the GUI-Actor v2 pointer head with 100% frozen Core-v3 + ViT (0.0% drift)."""
    ptr = {k: v.detach().float().to(device).clone().requires_grad_(True) for k, v in base_ptr_cpu.items()}
    opt = torch.optim.AdamW([{"params": [v for k, v in ptr.items() if not k.startswith("r16_")], "lr": lr}, {"params": [ptr["r16_w"], ptr["r16_b"]], "lr": lr * 0.25}], betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(10, min(40, steps // 10))
    ls, t0 = [], time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_sample_ptr_scene, shard_id, step_offset + i, n_queries) for i in range(min(4, steps))]
        nxt = min(4, steps)
        for s in range(steps):
            sc_lr = float(s + 1) / float(warmup) if s < warmup else 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup)))
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = lr * sc_lr, lr * 0.25 * sc_lr
            img, insts, pts_l, bxs_l, acts_l = futs.pop(0).result()
            if nxt < steps:
                futs.append(pool.submit(_sample_ptr_scene, shard_id, step_offset + nxt, n_queries))
                nxt += 1
            opt.zero_grad(set_to_none=True)
            out = forward_gui_actor_pointer(img, insts, llm_gpu, vis_gpu, ptr, cfg, vit_cfg, ptr_cfg, tok, device)
            tgt_pts, tgt_bxs = torch.tensor(pts_l, device=device), torch.tensor(bxs_l, device=device)
            tgt_wh = torch.stack([tgt_bxs[:, 2] - tgt_bxs[:, 0], tgt_bxs[:, 3] - tgt_bxs[:, 1]], dim=-1)
            coords = out["coords"]
            in_bx = (coords.unsqueeze(0)[:, :, 0] >= tgt_bxs[:, 0:1]) & (coords.unsqueeze(0)[:, :, 0] <= tgt_bxs[:, 2:3]) & (coords.unsqueeze(0)[:, :, 1] >= tgt_bxs[:, 1:2]) & (coords.unsqueeze(0)[:, :, 1] <= tgt_bxs[:, 3:4])
            g_t = torch.exp(-((coords.unsqueeze(0) - tgt_pts.unsqueeze(1)) ** 2).sum(-1) / (2.0 * (0.015 ** 2)))
            p_t = torch.where(in_bx.any(dim=-1, keepdim=True), in_bx.float() * g_t, g_t)
            p_t = p_t / p_t.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            loss = (
                F.kl_div(F.log_softmax(out["logits"], dim=-1), p_t, reduction="batchmean")
                + 40.0 * F.smooth_l1_loss(out["pt_pred"], tgt_pts, beta=0.005)
                + 15.0 * F.smooth_l1_loss(out["wh_pred"], tgt_wh, beta=0.01)
                + 0.3 * F.cross_entropy(out["act_logits"], torch.tensor(acts_l, dtype=torch.long, device=device))
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(ptr.values()), 1.0)
            opt.step()
            ls.append(float(loss.item()))
    return {k: v.detach().cpu() for k, v in ptr.items()}, {
        "shard_id": shard_id, "steps": steps, "queries_seen": steps * n_queries,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "loss_mean": round(sum(ls) / max(1, len(ls)), 4), "loss_final": round(ls[-1] if ls else 0.0, 4),
    }

def train_gui_actor_pointer_diloco(
    llm_gpu: Mapping[str, Any], vis_gpu: Mapping[str, torch.Tensor], cfg: Mapping[str, Any], vit_cfg: Mapping[str, Any],
    tok: Tokenizer, *, out_dir: Path, eval_coord_jsonl: Path, rounds: int = 12, steps_per_shard: int = 600,
    n_queries: int = 12, device: torch.device, resume: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, int], list[dict[str, Any]]]:
    """Resumable 3-shard zero-NCCL DiLoCo training for GUI-Actor v2 pointer head with live unseen 5-cat tracking."""
    from .stage2v_eval_orlm import evaluate_pc_screen_coord_suite
    ptr_cfg = make_gui_actor_pointer_config(vis_dim=int(vit_cfg["hidden_size"]), llm_dim=int(cfg["hidden_size"]))
    res_pt = out_dir / "gui_actor_resume.pt"
    from .stage2v_vision_ridge import solve_desktop_ridge16
    init_ref = init_gui_actor_pointer_params(ptr_cfg, seed=42, device="cpu")
    if resume and res_pt.exists():
        ck = torch.load(res_pt, map_location="cpu", weights_only=False)
        old_st = ck.get("ptr_state", {})
        if set(old_st.keys()).issubset(set(init_ref.keys())) and "r16_w" in old_st:
            ptr_state = {k: (old_st[k] if k in old_st else init_ref[k]) for k in init_ref}
            ptr_mom = ck["ptr_mom"] if set(old_st.keys()) == set(init_ref.keys()) else init_outer_nesterov_state(ptr_state)
            done_r, hist = int(ck["done_r"]), ck["hist"]
        else:
            ptr_state, ptr_mom, done_r, hist = init_ref, init_outer_nesterov_state(init_ref), 0, []
    else:
        ptr_state, ptr_mom, done_r, hist = init_ref, init_outer_nesterov_state(init_ref), 0, []
    if done_r == 0:
        r16_w, r16_b, r16_m = solve_desktop_ridge16(llm_gpu, vis_gpu, vit_cfg, tok, device, n_scenes=180, num_blocks=int(ptr_cfg.get("vit_blocks", 10)))
        ptr_state["r16_w"], ptr_state["r16_b"] = r16_w, r16_b
        ptr_mom = init_outer_nesterov_state(ptr_state)
        print(f"[StageB DesktopRidge16] {r16_m}", flush=True)
    for rd in range(done_r, rounds):
        decay = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * rd / max(1, rounds)))
        ws, rlg = [], []
        for sid in (0, 1, 2):
            w_s, lg = run_gui_actor_diloco_shard(ptr_state, llm_gpu, vis_gpu, cfg, vit_cfg, ptr_cfg, tok, shard_id=sid, step_offset=(rd + 1) * 50000, steps=steps_per_shard, lr=1.1e-3 * decay, n_queries=n_queries, device=device)
            ws.append(w_s); rlg.append(lg)
        ptr_state, ptr_mom, mg = diloco_outer_merge(ptr_state, ws, ptr_mom, outer_lr=0.80, nesterov_mu=0.25)
        done_r = rd + 1
        ptr_gpu = {k: v.to(device) for k, v in ptr_state.items()}
        ev = evaluate_pc_screen_coord_suite(llm_gpu, vis_gpu, cfg, vit_cfg, tok, eval_jsonl=eval_coord_jsonl, device=device, max_per_category=25, ptr_params=ptr_gpu, ptr_cfg=ptr_cfg)
        rec = {"round": rd, "workers": rlg, "merge": mg, "val_std_ctrl": ev["standard_control_point_in_bbox_rate"], "val_overall_coord": ev["overall_point_in_bbox_rate"], "by_cat": {k: v["point_in_bbox_rate"] for k, v in ev["by_category"].items()}}
        hist.append(rec)
        tmp = res_pt.with_suffix(".tmp")
        torch.save({"ptr_state": ptr_state, "ptr_mom": ptr_mom, "done_r": done_r, "hist": hist, "ptr_cfg": ptr_cfg}, tmp)
        tmp.replace(res_pt)
        lm, vs, va, bc = rlg[-1]["loss_mean"], rec["val_std_ctrl"], rec["val_overall_coord"], rec["by_cat"]
        print(f"[StageB Pointer v2 rd={done_r}/{rounds}] loss={lm:.4f} val_std={vs:.4f} val_all={va:.4f} cats={bc}", flush=True)
        if (done_r >= 3 and rec["val_std_ctrl"] >= 0.99 and rec["val_overall_coord"] >= 0.94) or (done_r >= 25 and rec["val_std_ctrl"] >= 0.99):
            break
    return ptr_state, ptr_cfg, hist
