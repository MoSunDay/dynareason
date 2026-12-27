"""Pure-functional Phase 1A online-streaming dense spatial character-map + crop-local bbox ViT pretraining (0 class)."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from ..data_pipeline.pc_ui_scene_renderer import _load_font, generate_pc_ui_scene, render_scene_to_rgb_array
from .anyres_screen_vit import (
    extract_merged_patches_tensor,
    forward_anyres_vit_batch,
    init_anyres_vit_params,
    plan_anyres_tiles,
)
from .blocks import rmsnorm_qwen35
from .stage2v_data_pack import (
    _GENERAL_CN_UI_CHARS,
    generate_universal_ui_scene,
    make_highres_ocr_spec,
    render_highres_ocr_screen,
)

WIDGET_KINDS: tuple[str, ...] = ("bg", "button", "icon_16", "input", "tab", "menu_item", "checkbox", "text_line")
KIND_TO_ID: Mapping[str, int] = {k: i for i, k in enumerate(WIDGET_KINDS)}


def build_universal_char_vocab(tok: Tokenizer) -> tuple[tuple[str, ...], dict[str, int], list[int]]:
    """Build universal ASCII + general Chinese UI character alphabet mapped to frozen Core-v3 BPE IDs."""
    chars: list[str] = [chr(c) for c in range(33, 127)]
    seen = set(chars)
    for ch in _GENERAL_CN_UI_CHARS:
        if ch not in seen and not ch.isspace():
            seen.add(ch)
            chars.append(ch)
    char_to_idx = {ch: i for i, ch in enumerate(chars)}
    tok_ids = [tok.encode(ch).ids[0] if tok.encode(ch).ids else 1 for ch in chars]
    return tuple(chars), char_to_idx, tok_ids


def init_zero_residual_anyres_vit(vit_cfg: Mapping[str, Any], *, seed: int = 42) -> dict[str, torch.Tensor]:
    """DiT/ControlNet zero-init residual AnyRes ViT: preserves local 32x32 patch identity from step 0."""
    raw = init_anyres_vit_params(vit_cfg, seed=seed, dtype=torch.float32, device="cpu")
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        t = v.clone()
        if ".attn.proj.weight" in k or ".mlp.linear_fc2.weight" in k:
            t.zero_()
        elif "merger.linear_fc1.weight" in k or "merger.linear_fc2.weight" in k:
            t.mul_(0.5)
        out[k] = t
    return out


def _map_text_chars_to_crop(
    text: str, x0: float, y0: float, font: Any, crop: Mapping[str, Any],
    char_to_idx: Mapping[str, int], y_char: np.ndarray,
) -> None:
    tx1, ty1, tx2, ty2 = crop["px_bbox"]
    mw, mh = int(crop["merged_w"]), int(crop["merged_h"])
    if not (ty1 <= y0 <= ty2):
        return
    ry = max(0, min(mh - 1, int((y0 - ty1) / max(1.0, ty2 - ty1) * mh)))
    cur_x = float(x0)
    for ch in text:
        adv = float(font.getlength(ch)) if hasattr(font, "getlength") else 8.0
        cx = cur_x + 0.5 * adv
        cur_x += adv
        cid = char_to_idx.get(ch)
        if cid is None or not (tx1 <= cx <= tx2):
            continue
        rx = max(0, min(mw - 1, int((cx - tx1) / max(1.0, tx2 - tx1) * mw)))
        y_char[ry * mw + rx, cid] = 1.0


def build_ui_crop_dense_sample(
    scene: Mapping[str, Any], vit_cfg: Mapping[str, Any], char_to_idx: Mapping[str, int]
) -> dict[str, Any]:
    """Render one PC UI scene into 4 HD local crops (`640x352`) + exact per-token char/kind/crop-local bbox maps."""
    img = render_scene_to_rgb_array(scene)
    h, w, _ = img.shape
    crops = [t for t in plan_anyres_tiles(w, h, vit_cfg, include_local_crops=True) if t["kind"] == "crop"]
    n_c, n_tok, v_ch = len(crops), int(crops[0]["num_tokens"]), len(char_to_idx)
    th, tw = int(crops[0]["target_h"]), int(crops[0]["target_w"])

    t_img = torch.from_numpy(img.copy()).permute(2, 0, 1).unsqueeze(0).float()
    crop_u8 = torch.empty((n_c, 3, th, tw), dtype=torch.uint8)
    y_char = np.zeros((n_c, n_tok, v_ch), dtype=np.float32)
    y_kind = np.zeros((n_c, n_tok), dtype=np.int64)
    y_box = np.zeros((n_c, n_tok, 4), dtype=np.float32)
    box_mask = np.zeros((n_c, n_tok), dtype=np.float32)

    dpi = float(scene["dpi_scale"])
    f_ui = _load_font(int(round(13 * dpi)), mono=False)
    f_mono = _load_font(int(round(13 * dpi)), mono=True)
    for ci, t in enumerate(crops):
        tx1, ty1, tx2, ty2 = t["px_bbox"]
        cw_px, ch_px = max(1.0, float(tx2 - tx1)), max(1.0, float(ty2 - ty1))
        mw, mh = int(t["merged_w"]), int(t["merged_h"])
        r = F.interpolate(t_img[:, :, ty1:ty2, tx1:tx2], size=(th, tw), mode="bilinear", align_corners=False, antialias=True)[0]
        crop_u8[ci] = r.clamp(0, 255).to(torch.uint8)
        for wg in scene["widgets"]:
            bx = wg["visible_bbox_px"]
            ix1, iy1, ix2, iy2 = max(bx[0], tx1), max(bx[1], ty1), min(bx[2], tx2), min(bx[3], ty2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            kid = KIND_TO_ID.get(str(wg["kind"]), 1)
            # Crop-local normalized [0..1] bbox (100% deterministic from crop pixels + 2D pos_embed!)
            lb = [(ix1 - tx1) / cw_px, (iy1 - ty1) / ch_px, (ix2 - tx1) / cw_px, (iy2 - ty1) / ch_px]
            c0 = max(0, min(mw - 1, int((ix1 - tx1) / cw_px * mw)))
            c1 = max(c0, min(mw - 1, int((ix2 - 1 - tx1) / cw_px * mw)))
            r0 = max(0, min(mh - 1, int((iy1 - ty1) / ch_px * mh)))
            r1 = max(r0, min(mh - 1, int((iy2 - 1 - ty1) / ch_px * mh)))
            for rr in range(r0, r1 + 1):
                for cc in range(c0, c1 + 1):
                    idx = rr * mw + cc
                    y_kind[ci, idx] = kid
                    y_box[ci, idx] = lb
                    box_mask[ci, idx] = 1.0
            if wg["kind"] != "icon_16":
                lbl = ("[x] " if wg["kind"] == "checkbox" else "") + str(wg["label"])[:54]
                font = f_mono if wg["kind"] == "text_line" else f_ui
                _map_text_chars_to_crop(lbl, bx[0] + 6, 0.5 * (bx[1] + bx[3]), font, t, char_to_idx, y_char[ci])
    return {"crops_u8": crop_u8, "y_char": y_char, "y_kind": y_kind, "y_box": y_box, "box_mask": box_mask, "is_ocr": False}


def build_ocr_crop_dense_sample(
    spec: Mapping[str, Any], vit_cfg: Mapping[str, Any], char_to_idx: Mapping[str, int]
) -> dict[str, Any]:
    """Render one high-res 1080p/2K OCR screen into 4 HD crops + exact per-character spatial maps."""
    img = render_highres_ocr_screen(spec)
    h, w, _ = img.shape
    crops = [t for t in plan_anyres_tiles(w, h, vit_cfg, include_local_crops=True) if t["kind"] == "crop"]
    n_c, n_tok, v_ch = len(crops), int(crops[0]["num_tokens"]), len(char_to_idx)
    th, tw = int(crops[0]["target_h"]), int(crops[0]["target_w"])

    t_img = torch.from_numpy(img.copy()).permute(2, 0, 1).unsqueeze(0).float()
    crop_u8 = torch.empty((n_c, 3, th, tw), dtype=torch.uint8)
    y_char = np.zeros((n_c, n_tok, v_ch), dtype=np.float32)
    y_kind = np.zeros((n_c, n_tok), dtype=np.int64)
    y_box = np.zeros((n_c, n_tok, 4), dtype=np.float32)
    box_mask = np.zeros((n_c, n_tok), dtype=np.float32)

    dpi = float(spec.get("dpi_scale", 1.0))
    wx1, wy1 = int(w * 0.08), int(h * 0.10)
    th_win = max(36, int(round(38 * dpi)))
    f_body = _load_font(int(round(30 * dpi)), mono=True)
    f_zh = _load_font(int(round(30 * dpi)), mono=False)

    for ci, t in enumerate(crops):
        tx1, ty1, tx2, ty2 = t["px_bbox"]
        r = F.interpolate(t_img[:, :, ty1:ty2, tx1:tx2], size=(th, tw), mode="bilinear", align_corners=False, antialias=True)[0]
        crop_u8[ci] = r.clamp(0, 255).to(torch.uint8)
        y_cur = wy1 + th_win + int(38 * dpi)
        for ln in spec["lines"]:
            font = f_zh if ln.get("zh", False) else f_body
            _map_text_chars_to_crop(str(ln["text"]), wx1 + 28, y_cur + 14 * dpi, font, t, char_to_idx, y_char[ci])
            y_cur += int(round(56 * dpi))
        active = y_char[ci].sum(axis=-1) > 0
        y_kind[ci, active] = KIND_TO_ID["text_line"]
    return {"crops_u8": crop_u8, "y_char": y_char, "y_kind": y_kind, "y_box": y_box, "box_mask": box_mask, "is_ocr": True}


def evaluate_phase1a_unseen(
    vis: Mapping[str, torch.Tensor], probes: Mapping[str, torch.Tensor], embed_w_cpu: torch.Tensor, norm_w_cpu: torch.Tensor,
    vit_cfg: Mapping[str, Any], tok: Tokenizer, eval_samples: Sequence[Mapping[str, Any]], device: torch.device,
) -> dict[str, float]:
    """Evaluate unseen UI char F1, unseen OCR char F1, and unseen crop-local bbox MAE (0..1000 scale)."""
    use_fp16 = device.type == "cuda"
    _, _, tok_ids = build_universal_char_vocab(tok)
    e_char = embed_w_cpu[torch.tensor(tok_ids, dtype=torch.long)].float().to(device)
    norm_w = norm_w_cpu.float().to(device)
    pr_dev = {k: v.detach().float().to(device) for k, v in probes.items()}
    vv = {k: (v.detach().to(device) if (k.endswith(".bias") or "norm" in k) else v.detach().to(device=device, dtype=torch.float16 if use_fp16 else torch.float32)) for k, v in vis.items()}
    ps = int(vit_cfg["patch_size"])
    tp_u, fp_u, fn_u, tp_o, fp_o, fn_o, box_errs = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
        for s in eval_samples:
            xb = s["crops_u8"].to(device=device, dtype=torch.float32).mul_(1.0 / 127.5).sub_(1.0)
            th, tw = int(xb.shape[2]), int(xb.shape[3])
            ve = forward_anyres_vit_batch(extract_merged_patches_tensor(xb.to(dtype=torch.float16 if use_fp16 else torch.float32), vit_cfg), th // ps, tw // ps, vv, vit_cfg).float()
            h = rmsnorm_qwen35(ve, norm_w, eps=1e-6)
            pred_c = (pr_dev["tau"] * F.linear(h, e_char) + pr_dev["b_char"] > 0.0).float()
            yt = torch.from_numpy(s["y_char"]).to(device)
            tp = float((pred_c * yt).sum().item())
            fp = float((pred_c * (1.0 - yt)).sum().item())
            fn = float(((1.0 - pred_c) * yt).sum().item())
            if s["is_ocr"]:
                tp_o += tp; fp_o += fp; fn_o += fn
            else:
                tp_u += tp; fp_u += fp; fn_u += fn
                bm = torch.from_numpy(s["box_mask"]).to(device)
                if bm.sum().item() > 0:
                    pb = torch.sigmoid(F.linear(ve, pr_dev["w_box"], pr_dev["b_box"]))
                    yb = torch.from_numpy(s["y_box"]).to(device)
                    box_errs.append(float(((pb - yb).abs().mean(-1) * bm).sum().item() / bm.sum().item() * 1000.0))
    return {
        "unseen_ui_char_f1": round(2 * tp_u / max(1.0, 2 * tp_u + fp_u + fn_u), 4),
        "unseen_ocr_char_f1": round(2 * tp_o / max(1.0, 2 * tp_o + fp_o + fn_o), 4),
        "unseen_box_mae_1000": round(sum(box_errs) / max(1, len(box_errs)), 2),
    }


def run_phase1a_dense_shard(
    base_vis_cpu: Mapping[str, torch.Tensor], embed_w_cpu: torch.Tensor, norm_w_cpu: torch.Tensor,
    vit_cfg: Mapping[str, Any], tok: Tokenizer, *, shard_id: int, step_offset: int, steps: int,
    screens_per_step: int = 2, lr_stem: float = 3.0e-4, lr_blocks: float = 2.5e-4,
    probe_state: Mapping[str, torch.Tensor] | None = None, device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Run one zero-NCCL DiLoCo Phase 1A shard with online multi-threaded streaming dense char+kind+bbox training."""
    use_fp16 = device.type == "cuda"
    _, char_to_idx, tok_ids = build_universal_char_vocab(tok)
    e_char = embed_w_cpu[torch.tensor(tok_ids, dtype=torch.long)].float().to(device)
    norm_w = norm_w_cpu.float().to(device)
    d_out, v_ch, n_k = int(vit_cfg["out_hidden_size"]), len(tok_ids), len(WIDGET_KINDS)

    vis = {k: v.detach().float().to(device).requires_grad_(True) for k, v in base_vis_cpu.items()}
    if probe_state is not None:
        probes = {}
        for k, v in probe_state.items():
            t = v.detach().float().to(device)
            if k == "b_char" and t.numel() < v_ch:
                t = torch.cat([t, torch.full((v_ch - t.numel(),), -4.0, device=device, dtype=torch.float32)], dim=0)
            probes[k] = t.clone().requires_grad_(True)
    else:
        probes = {
            "tau": torch.tensor(16.0, device=device, dtype=torch.float32, requires_grad=True),
            "b_char": torch.full((v_ch,), -4.0, device=device, dtype=torch.float32, requires_grad=True),
            "w_kind": (torch.randn((n_k, d_out), device=device) * 0.02).requires_grad_(True),
            "b_kind": torch.zeros((n_k,), device=device, requires_grad=True),
            "w_box": (torch.randn((4, d_out), device=device) * 0.02).requires_grad_(True),
            "b_box": torch.zeros((4,), device=device, requires_grad=True),
        }

    stem_p = [v for k, v in vis.items() if ".blocks." not in k]
    blk_p = [v for k, v in vis.items() if ".blocks." in k]
    opt = torch.optim.AdamW([
        {"params": stem_p, "lr": lr_stem},
        {"params": blk_p, "lr": lr_blocks},
        {"params": list(probes.values()), "lr": 5e-4},
    ], betas=(0.9, 0.95), weight_decay=0.01)
    base_lrs = [lr_stem, lr_blocks, 5e-4]
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=use_fp16)
    pos_w = torch.tensor(8.0, device=device)
    ps = int(vit_cfg["patch_size"])
    warmup = max(20, min(60, steps // 8))
    losses, t0 = [], time.perf_counter()

    def _gen_one(g_i: int) -> dict[str, Any]:
        # 40% high-res OCR + 60% multi-domain universal PC UI screens (0% eval overlap)
        if g_i % 5 in (0, 1):
            return build_ocr_crop_dense_sample(make_highres_ocr_spec(split="train", shard_id=shard_id, index=g_i), vit_cfg, char_to_idx)
        return build_ui_crop_dense_sample(generate_universal_ui_scene(shard_id=shard_id, index=g_i, use_universal_labels=True), vit_cfg, char_to_idx)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_gen_one, step_offset + j) for j in range(screens_per_step * min(steps, 4))]
        next_sub = screens_per_step * min(steps, 4)
        for st in range(steps):
            batch = [futs.pop(0).result() for _ in range(screens_per_step)]
            while len(futs) < screens_per_step * 4 and next_sub < steps * screens_per_step:
                futs.append(pool.submit(_gen_one, step_offset + next_sub))
                next_sub += 1

            sc_lr = float(st + 1) / float(warmup) if st < warmup else 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, steps - warmup)))
            for pg, bl in zip(opt.param_groups, base_lrs):
                pg["lr"] = bl * sc_lr
            xb = torch.cat([b["crops_u8"] for b in batch], dim=0).to(device=device, dtype=torch.float32).mul_(1.0 / 127.5).sub_(1.0)
            yc = torch.from_numpy(np.concatenate([b["y_char"] for b in batch], axis=0)).to(device)
            yk = torch.from_numpy(np.concatenate([b["y_kind"] for b in batch], axis=0)).to(device)
            yb = torch.from_numpy(np.concatenate([b["y_box"] for b in batch], axis=0)).to(device)
            bm = torch.from_numpy(np.concatenate([b["box_mask"] for b in batch], axis=0)).to(device)
            th, tw = int(xb.shape[2]), int(xb.shape[3])

            opt.zero_grad(set_to_none=True)
            vv = {k: (v if (k.endswith(".bias") or "norm" in k) else (v.half() if use_fp16 else v)) for k, v in vis.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                patches = extract_merged_patches_tensor(xb.to(dtype=torch.float16 if use_fp16 else torch.float32), vit_cfg)
                ve = forward_anyres_vit_batch(patches, th // ps, tw // ps, vv, vit_cfg).float()
                h = rmsnorm_qwen35(ve, norm_w, eps=1e-6)
                lc_raw = F.binary_cross_entropy_with_logits(probes["tau"] * F.linear(h, e_char) + probes["b_char"], yc, pos_weight=pos_w, reduction="none").mean(-1)
                tok_w = torch.where(yc.sum(-1) > 0, 1.0, 0.25)
                loss_c = (lc_raw * tok_w).sum() / tok_w.sum().clamp(min=1.0)
                loss_k = F.cross_entropy(F.linear(ve, probes["w_kind"], probes["b_kind"]).reshape(-1, n_k), yk.reshape(-1))
                pb = torch.sigmoid(F.linear(ve, probes["w_box"], probes["b_box"]))
                loss_b = (F.smooth_l1_loss(pb, yb, reduction="none").mean(-1) * bm).sum() / bm.sum().clamp(min=1.0)
                loss = 6.0 * loss_c + 0.5 * loss_k + 6.0 * loss_b
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(vis.values()) + list(probes.values()), 1.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.item()))

    return (
        {k: v.detach().cpu() for k, v in vis.items()},
        {k: v.detach().cpu() for k, v in probes.items()},
        {
            "shard_id": shard_id, "steps": steps, "screens_seen": steps * screens_per_step,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "screens_per_sec": round((steps * screens_per_step) / max(1e-6, time.perf_counter() - t0), 2),
            "mean_loss": round(sum(losses) / max(1, len(losses)), 4),
            "final_loss": round(losses[-1] if losses else 0.0, 4),
        },
    )


def build_phase1a_unseen_eval_pack(vit_cfg: Mapping[str, Any], tok: Tokenizer, *, n_ui: int = 12, n_ocr: int = 12) -> list[dict[str, Any]]:
    """Build small held-out split='eval' pack to monitor Phase 1A unseen char F1 & crop-local bbox MAE live."""
    _, char_to_idx, _ = build_universal_char_vocab(tok)
    doms = ("web_app", "electron_app", "gtk_desktop", "terminal", "code_ide", "browser", "system_dialog")
    out: list[dict[str, Any]] = []
    for i in range(n_ui):
        sc = generate_pc_ui_scene(domain=doms[i % 7], width=1920 if i % 2 == 0 else 2560, height=1080 if i % 2 == 0 else 1440, theme="dark" if i % 2 == 0 else "light", dpi_scale=1.0 if i % 2 == 0 else 1.25, seed=77000 + i, split="eval", force_occlusion=(i % 3 == 0))
        out.append(build_ui_crop_dense_sample(sc, vit_cfg, char_to_idx))
    for i in range(n_ocr):
        out.append(build_ocr_crop_dense_sample(make_highres_ocr_spec(split="eval", shard_id=0, index=i), vit_cfg, char_to_idx))
    return out
