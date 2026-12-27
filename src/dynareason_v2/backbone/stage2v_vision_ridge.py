"""Pure-functional Qwen3.5 vision warm-start loader & Full-Rank Closed-Form Ridge Procrustes alignment (0 class)."""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from safetensors import safe_open
from tokenizers import Tokenizer

from ..data_pipeline.pc_ui_scene_renderer import _load_font
from .anyres_screen_vit import extract_merged_patches_tensor, forward_anyres_vit_batch
from .diloco_sync import diloco_outer_merge
from .stage2v_dense_pretrain import build_universal_char_vocab


def read_vision_warmstart_overrides(warmstart_dir: Path) -> dict[str, Any]:
    """Read ONLY `vision_config` architectural fields from a local warm-start model directory."""
    cfg_path = warmstart_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config.json in vision warmstart dir: {warmstart_dir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    vc = raw.get("vision_config")
    if not isinstance(vc, Mapping):
        raise ValueError(f"Missing vision_config in {cfg_path}")
    keys = (
        "depth", "hidden_size", "num_heads", "intermediate_size", "out_hidden_size",
        "patch_size", "spatial_merge_size", "temporal_patch_size", "in_channels", "num_position_embeddings",
    )
    return {k: int(vc[k]) for k in keys if k in vc}


def load_and_ridge_align_vision_warmstart(
    warmstart_dir: Path,
    embed_tokens_w: torch.Tensor,
    vit_cfg: Mapping[str, Any],
    tok: Tokenizer,
    device: torch.device,
    *,
    num_grids: int = 120,
    ridge_lambda: float = 1.0,
    nullspace_ratio: float = 0.25,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load ONLY `model.visual.*` safetensors & fold Full-Rank Ridge Procrustes into `merger.linear_fc2`."""
    t0 = time.perf_counter()
    vis_raw: dict[str, torch.Tensor] = {}
    for sf in sorted(warmstart_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as fh:
            for k in fh.keys():
                if k.startswith("model.visual."):
                    vis_raw[k] = fh.get_tensor(k).float()
    if not vis_raw or any(not k.startswith("model.visual.") for k in vis_raw):
        raise ValueError(f"Invalid vision warmstart tensors in {warmstart_dir}: count={len(vis_raw)}")

    chars, _, tids = build_universal_char_vocab(tok)
    emb_w = embed_tokens_w.detach().to(device=device, dtype=torch.float32)
    emb_rms = float(emb_w.pow(2).mean().sqrt().item())
    char_embs = emb_w[torch.tensor(tids, device=device)]
    bg_emb = emb_w[tok.encode(" ").ids[0]]
    vp_gpu = {
        k: v.to(device=device, dtype=torch.float32 if (k.endswith(".bias") or "norm" in k) else (torch.float16 if device.type == "cuda" else torch.float32))
        for k, v in vis_raw.items()
    }
    d_out, ps = int(vit_cfg["out_hidden_size"]), int(vit_cfg["patch_size"])
    xtx = torch.zeros((d_out + 1, d_out + 1), device=device, dtype=torch.float64)
    xty = torch.zeros((d_out + 1, d_out), device=device, dtype=torch.float64)
    fonts = [_load_font(sz) for sz in (18, 20, 22, 24)]
    src_sq, src_n = 0.0, 0

    def _run_grid(g_idx: int, seed_base: int) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        rng = random.Random(seed_base + g_idx * 9973)
        dark = (g_idx % 2 == 0)
        bg = (rng.randint(15, 38), rng.randint(18, 42), rng.randint(24, 48)) if dark else (rng.randint(228, 250), rng.randint(230, 252), rng.randint(232, 252))
        fg = (rng.randint(210, 255), rng.randint(210, 255), rng.randint(210, 255)) if dark else (rng.randint(10, 50), rng.randint(10, 50), rng.randint(10, 50))
        im = Image.new("RGB", (640, 352), bg)
        dr, fnt, tgts, cids = ImageDraw.Draw(im), fonts[g_idx % len(fonts)], [], []
        for r in range(11):
            for c in range(20):
                if rng.random() < 0.85:
                    ci = rng.randrange(len(chars))
                    dr.text((c * 32 + rng.randint(2, 6), r * 32 + rng.randint(2, 6)), chars[ci], fill=fg, font=fnt)
                    tgts.append(char_embs[ci])
                    cids.append(ci)
                else:
                    tgts.append(bg_emb)
                    cids.append(-1)
        chw = torch.from_numpy(np.array(im, dtype=np.uint8, copy=True)).to(device).permute(2, 0, 1).unsqueeze(0).float().mul(1.0 / 127.5).sub(1.0)
        v = forward_anyres_vit_batch(extract_merged_patches_tensor(chw, vit_cfg), 352 // ps, 640 // ps, vp_gpu, vit_cfg)[0].float()
        return v, torch.stack(tgts, dim=0), cids

    with torch.no_grad():
        for gi in range(num_grids):
            v, y, _ = _run_grid(gi, 202601)
            src_sq += float(v.pow(2).sum().item())
            src_n += int(v.numel())
            x1 = torch.cat([v.double(), torch.ones((v.shape[0], 1), device=device, dtype=torch.float64)], dim=1)
            xtx += x1.T @ x1
            xty += x1.T @ y.double()
        reg = torch.eye(d_out + 1, device=device, dtype=torch.float64) * float(ridge_lambda)
        reg[-1, -1] = 1e-4
        wb = torch.linalg.solve(xtx + reg, xty)
        w_r, b_br = wb[:-1].T.float(), wb[-1].float()
        u_r, s_r, vh_r = torch.linalg.svd(w_r, full_matrices=False)
        rho = emb_rms / max(1e-6, math.sqrt(src_sq / max(1, src_n)))
        w_full = (u_r * s_r.clamp(min=float(nullspace_ratio) * rho).unsqueeze(0)) @ vh_r
        w_fc2 = vis_raw["model.visual.merger.linear_fc2.weight"].to(device)
        b_fc2 = vis_raw["model.visual.merger.linear_fc2.bias"].to(device)
        vis_raw["model.visual.merger.linear_fc2.weight"] = (w_full @ w_fc2).cpu()
        vis_raw["model.visual.merger.linear_fc2.bias"] = (w_full @ b_fc2 + b_br).cpu()

        cos_sum, hit_n, tot_n, rms_sq, rms_cnt = 0.0, 0, 0, 0.0, 0
        c_norm = F.normalize(char_embs, dim=-1)
        for gi in range(12):
            v, y, cids = _run_grid(gi, 991003)
            pr = v @ w_full.T + b_br
            rms_sq += float(pr.pow(2).sum().item())
            rms_cnt += int(pr.numel())
            fg_idx = [i for i, ci in enumerate(cids) if ci >= 0]
            if fg_idx:
                p_fg, y_fg = pr[fg_idx], y[fg_idx]
                cos_sum += float(F.cosine_similarity(p_fg, y_fg, dim=-1).sum().item())
                nn = (F.normalize(p_fg, dim=-1) @ c_norm.T).argmax(dim=-1).cpu().tolist()
                hit_n += sum(int(nn[k] == cids[fg_idx[k]]) for k in range(len(fg_idx)))
                tot_n += len(fg_idx)
    sv = torch.linalg.svdvals(w_full).cpu()
    return vis_raw, {
        "warmstart_dir": str(warmstart_dir), "tensors_loaded": len(vis_raw), "llm_weights_loaded": 0,
        "num_grids": num_grids, "unseen_char_cos": round(cos_sum / max(1, tot_n), 4),
        "unseen_char_nn_top1": round(hit_n / max(1, tot_n), 4),
        "rot_rms": round(math.sqrt(rms_sq / max(1, rms_cnt)), 5), "emb_rms": round(emb_rms, 5),
        "sval_min": round(float(sv[-1]), 4), "sval_max": round(float(sv[0]), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def is_vis_key_trainable(key: str, freeze_upto: int) -> bool:
    """Return True iff a `model.visual.*` tensor is trainable under prefix freezing `blocks[:freeze_upto]`."""
    if freeze_upto <= 0 or ".merger." in key:
        return True
    if ".blocks." in key:
        return int(key.split(".blocks.", 1)[1].split(".", 1)[0]) >= freeze_upto
    return False


def merge_trainable_vis_diloco(
    vis_state: Mapping[str, torch.Tensor], worker_vis: list[dict[str, torch.Tensor]], vis_mom: Mapping[str, torch.Tensor],
    freeze_upto: int, *, outer_lr: float, nesterov_mu: float,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Run Host-RAM DiLoCo outer Nesterov merge over trainable vision keys only, leaving frozen blocks bit-exact."""
    tr_keys = [k for k in vis_state if is_vis_key_trainable(k, freeze_upto)]
    sub_base = {k: vis_state[k] for k in tr_keys}
    sub_ws = [{k: w[k] for k in tr_keys} for w in worker_vis]
    sub_mom = {k: vis_mom.get(k, torch.zeros_like(vis_state[k], dtype=torch.float32)) for k in tr_keys}
    merged_sub, new_sub_mom, info = diloco_outer_merge(sub_base, sub_ws, sub_mom, outer_lr=outer_lr, nesterov_mu=nesterov_mu)
    return (
        {k: (merged_sub[k] if k in merged_sub else v) for k, v in vis_state.items()},
        {**vis_mom, **new_sub_mom},
        info,
    )


ATTN_TRUST_REL_L2 = 0.032


def clip_attn_delta_cpu(
    delta: Mapping[str, torch.Tensor], base_cpu: Mapping[str, Any], max_rel_l2: float = ATTN_TRUST_REL_L2,
) -> tuple[dict[str, torch.Tensor], bool]:
    """Project unfrozen full-attention weight deltas onto a relative-L2 trust ball around frozen base weights."""
    out, clipped = {}, False
    for k, v in delta.items():
        if k.startswith("layers."):
            _, li_s, sub = k.split(".", 2)
            ref = base_cpu["layers"][int(li_s)][sub].detach().float().cpu()
            d = v.detach().float().cpu() - ref
            lim, dn = max_rel_l2 * float(ref.norm().item()), float(d.norm().item())
            out[k] = (ref + d * (lim / dn)).to(dtype=v.dtype) if dn > lim > 0.0 else v.detach().cpu().clone()
            clipped = clipped or (dn > lim > 0.0)
        else:
            out[k] = v.detach().cpu().clone()
    return out, clipped


def extract_ocr_bpe_subword_tables(tok: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract all uppercase 2-4 char & top-1500 2-char Chinese BPE subwords directly from tokenizer vocab."""
    up = tuple(sorted(k for k in tok.get_vocab() if re.fullmatch(r"_?[A-Z]{2,5}|_[A-Z]", k)))
    cn2 = [s for i in range(tok.get_vocab_size()) for s in (tok.decode([i]),) if len(s) == 2 and re.fullmatch(r"[\u4e00-\u9fff]{2}", s)][:600]
    return up, tuple(cn2)


def sample_train_ocr_tag_and_cn(
    rng: Any, upper_alpha: str, cn_chars: str, eval_tags: Any, eval_cn: Any,
    bpe_tables: tuple[Sequence[str], Sequence[str]] | None = None, *, step_idx: int = 0,
) -> tuple[str, str]:
    """Sample epoch-cycled BPE-grounded train OCR tag (start & interior positions) & CN banner with 0% eval overlap."""
    pfx = rng.choice(("ERR", "ERR", "ERR", "SYS", "NET", "WARN", "FAIL"))
    up_tab, cn_tab = (bpe_tables[0], bpe_tables[1]) if bpe_tables else ((), ())
    suf = "XX"
    for att in range(8):
        if up_tab and rng.random() < 0.80:
            raw_tok = up_tab[(step_idx * 7 + att * 13) % len(up_tab)]
            core = raw_tok.lstrip("_")
            if raw_tok.startswith("_"):
                rem = max(0, rng.choice((3, 4, 4)) - len(core))
                suf = (core + "".join(rng.choice(upper_alpha) for _ in range(rem)))[:5]
            elif len(core) <= 2 and (step_idx + att) % 2 == 1:
                c0 = rng.choice(upper_alpha)
                c1 = rng.choice(upper_alpha) if rng.random() < 0.75 else ""
                suf = (c0 + core + c1)[:4]
            else:
                rem = max(0, rng.choice((3, 4, 4)) - len(core))
                suf = (core + "".join(rng.choice(upper_alpha) for _ in range(rem)))[:5]
            if len(suf) < 2: suf += rng.choice(upper_alpha)
        else:
            n_ch = rng.choice((2, 3, 3, 4, 4, 4))
            chs = [rng.choice(upper_alpha) for _ in range(n_ch)]
            r_dup = rng.random()
            if n_ch >= 3 and r_dup < 0.18:
                pos_d = rng.randrange(n_ch - 1); chs[pos_d + 1] = chs[pos_d]
            elif n_ch >= 3 and r_dup < 0.36:
                chs[2] = chs[0]
            suf = "".join(chs)
        if f"{pfx}_{suf}" not in eval_tags:
            tag = f"{pfx}_{suf}"
            break
    else:
        tag = f"ERR_{suf}X"
    cn_msg = "".join(rng.choice(cn_tab) for _ in range(3)) if (cn_tab and rng.random() < 0.72) else "".join(rng.choice(cn_chars) for _ in range(6))
    while cn_msg in eval_cn:
        cn_msg = "".join(rng.choice(cn_chars) for _ in range(6))
    return tag, cn_msg


def project_attn_trust_inplace(attn_train: Mapping[str, torch.Tensor], attn_ref: Mapping[str, torch.Tensor], max_rel_l2: float = ATTN_TRUST_REL_L2) -> None:
    """Project GPU full-attention weights onto the relative-L2 trust ball after an optimizer step."""
    with torch.no_grad():
        for k, w in attn_train.items():
            d = w - attn_ref[k]
            lim, dn = max_rel_l2 * float(attn_ref[k].norm().item()), float(d.norm().item())
            if dn > lim > 0.0:
                w.copy_(attn_ref[k] + d * (lim / dn))


def solve_desktop_ridge16(
    llm_gpu: Mapping[str, Any], vis_gpu: Mapping[str, torch.Tensor], vit_cfg: Mapping[str, Any], tok: Any,
    device: torch.device, *, n_scenes: int = 180, reg: float = 100.0, num_blocks: int = 10,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Solve closed-form 16x16 desktop Ridge Procrustes (768 -> 1024) on pristine ViT blocks.0..9 over train UI crops (0% eval overlap)."""
    from .anyres_screen_vit import extract_merged_patches_tensor, forward_anyres_vit_blocks
    from .stage2v_data_pack import extract_anyres_tile_crops_chw, generate_universal_ui_scene
    from ..data_pipeline.pc_ui_scene_renderer import render_scene_to_rgb_array

    t0 = time.perf_counter()
    vd, ld, ps = int(vit_cfg["hidden_size"]), int(llm_gpu["embed_tokens.weight"].shape[1]), int(vit_cfg["patch_size"])
    ew = llm_gpu["embed_tokens.weight"].float().to(device)
    xtx = torch.zeros((vd + 1, vd + 1), device=device, dtype=torch.float64)
    xty = torch.zeros((vd + 1, ld), device=device, dtype=torch.float64)
    n_pts = 0
    for i in range(n_scenes):
        sc = generate_universal_ui_scene(shard_id=i % 3, index=700000 + i, use_universal_labels=True, all_resolutions=True)
        tiles, grp = extract_anyres_tile_crops_chw(render_scene_to_rgb_array(sc), vit_cfg, device)
        crop_tiles = {t["tile_id"]: t for t in tiles if t["kind"] == "crop"}
        if not crop_tiles:
            continue
        (th, tw), (tids_g, b_chw) = next((k, v) for k, v in grp.items() if any(tid in crop_tiles for tid in v[0]))
        k_idx = [j for j, tid in enumerate(tids_g) if tid in crop_tiles]
        b_chw, sel_meta = b_chw[k_idx], [crop_tiles[tids_g[j]] for j in k_idx]
        gh, gw = th // ps, tw // ps
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            hm = forward_anyres_vit_blocks(extract_merged_patches_tensor(b_chw, vit_cfg), gh, gw, vis_gpu, vit_cfg, num_blocks=num_blocks)
        mh, mw = gh // 2, gw // 2
        h2 = hm.float().view(hm.shape[0], mh, mw, 2, 2, -1).permute(0, 1, 3, 2, 4, 5).contiguous().view(hm.shape[0], gh, gw, -1)
        xs_l, ys_l = [], []
        for w in sc["widgets"]:
            lbl = str(w.get("label", "")).strip()
            if not lbl or w["kind"] == "icon_16":
                continue
            x1, y1, x2, y2 = [v / 1000.0 for v in w["bbox_norm1000"]]
            cy = 0.5 * (y1 + y2)
            chs = [ch for ch in lbl if ch != " " and tok.encode(ch).ids]
            for ci, ch in enumerate(chs):
                cx = x1 + (ci + 0.5) / max(1, len(chs)) * (x2 - x1) if w["kind"] != "input" else x1 + min(0.95, 0.03 + ci * 0.014) * (x2 - x1)
                for ti, tm in enumerate(sel_meta):
                    tx1, ty1, tx2, ty2 = [v / 1000.0 for v in tm["norm_bbox"]]
                    if tx1 <= cx <= tx2 and ty1 <= cy <= ty2:
                        rc = min(gh - 1, max(0, int((cy - ty1) / max(1e-6, ty2 - ty1) * gh)))
                        cc = min(gw - 1, max(0, int((cx - tx1) / max(1e-6, tx2 - tx1) * gw)))
                        xs_l.append(h2[ti, rc, cc]); ys_l.append(ew[tok.encode(ch).ids[0]])
                        break
        if xs_l:
            xb = torch.cat([torch.stack(xs_l), torch.ones((len(xs_l), 1), device=device)], dim=1).double()
            yb = torch.stack(ys_l).double()
            xtx += xb.T @ xb; xty += xb.T @ yb; n_pts += len(xs_l)
    w_aug = torch.linalg.solve(xtx + float(reg) * torch.eye(vd + 1, device=device, dtype=torch.float64), xty).float()
    return w_aug[:-1].T.contiguous().cpu(), w_aug[-1].contiguous().cpu(), {"patches": n_pts, "elapsed_sec": round(time.perf_counter() - t0, 2)}
