"""Pure-functional DynaReason-Core-v2 (< 1B) multimodal + Ontology-MoE backbone & ORLM exporter (0 class)."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt
from safetensors.torch import save_file

from dynareason_v2.backbone.blocks import (
    forward_full_attn_token_mixer,
    forward_gdn_token_mixer,
    init_full_attn_layer_params,
    init_gdn_layer_params,
    rmsnorm_qwen35,
    swiglu_mlp,
)
from dynareason_v2.backbone.config import count_core_v2_params, export_orlm_config_json
from dynareason_v2.backbone.vision_frontend import forward_vision_frontend, init_vision_params
from dynareason_v2.eval.scoring import compute_model_core_sha256
from dynareason_v2.moe.hook_layer import forward_ontology_moe_hook, init_hook_layer_params


def init_core_v2_params(
    cfg: Mapping[str, Any],
    *,
    seed: int = 2026,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
    include_vision: bool = True,
    include_hooks: bool = True,
) -> dict[str, Any]:
    """Initialize explicit pure parameter tree for DynaReason-Core-v2 (text + vision + MoE hooks)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    v_sz = int(cfg["vocab_size"])
    d = int(cfg["hidden_size"])
    embed_w = (torch.randn((v_sz, d), generator=g, dtype=torch.float32) * 0.02).to(device=device, dtype=dtype)

    layers: list[dict[str, torch.Tensor]] = []
    for il, ltype in enumerate(cfg["layer_types"]):
        if ltype == "linear_attention":
            layers.append(init_gdn_layer_params(cfg, layer_idx=il, seed=seed, device=device, dtype=dtype))
        else:
            layers.append(init_full_attn_layer_params(cfg, layer_idx=il, seed=seed, device=device, dtype=dtype))

    hooks: dict[int, dict[str, Any]] = {}
    if include_hooks:
        for hi, lid in enumerate(cfg.get("hook_layers", ())):
            hooks[int(lid)] = init_hook_layer_params(
                d, int(cfg["router_dim"]), int(cfg["fact_dim"]),
                tier2_dim=16, seed=seed + 500 + hi * 17, init_gamma=0.0, device=device, dtype=torch.float32,
            )

    out: dict[str, Any] = {
        "embed_tokens.weight": embed_w,
        "layers": layers,
        "norm.weight": torch.zeros(d, device=device, dtype=torch.float32),
        "vision": init_vision_params(cfg, seed=seed, device=device, dtype=dtype) if include_vision else None,
        "hooks": hooks,
    }
    if not cfg.get("tie_word_embeddings", True):
        out["lm_head.weight"] = (torch.randn((v_sz, d), generator=g, dtype=torch.float32) * 0.02).to(device=device, dtype=dtype)
    return out


def count_instantiated_params(params: Mapping[str, Any]) -> dict[str, int]:
    """Count exact live tensor elements across every submodule of an instantiated Core-v2 param dict."""
    text_n = int(params["embed_tokens.weight"].numel()) + int(params["norm.weight"].numel())
    if "lm_head.weight" in params:
        text_n += int(params["lm_head.weight"].numel())
    for lw in params["layers"]:
        text_n += sum(int(t.numel()) for t in lw.values())
    vis_n = sum(int(t.numel()) for t in params["vision"].values()) if params.get("vision") else 0
    hook_n = 0
    for hp in (params.get("hooks") or {}).values():
        hook_n += sum(int(t.numel()) for t in hp["router"].values())
        hook_n += sum(int(t.numel()) for t in hp["fact_query"].values())
        hook_n += int(hp["gamma"].numel())
    return {
        "text_backbone_params": text_n,
        "vision_params": vis_n,
        "native_hooks_params": hook_n,
        "total_params": text_n + vis_n + hook_n,
    }


def _run_single_layer(
    x: torch.Tensor,
    il: int,
    lw: Mapping[str, torch.Tensor],
    ltype: str,
    cfg: Mapping[str, Any],
    pos_ids: torch.Tensor,
    hook_params: Mapping[str, Any] | None,
    hook_idx: int,
    onto_bank: Mapping[str, Any] | None,
    *,
    top_k: int,
    abstain_threshold: float,
    fact_gate_floor: float,
    simulate_orlm_fp8_kv: bool = False,
) -> tuple[torch.Tensor, dict[str, Any] | None]:
    eps = float(cfg["rms_norm_eps"])
    h_attn_in = rmsnorm_qwen35(x, lw["input_layernorm.weight"], eps=eps)
    if ltype == "linear_attention":
        attn_out = forward_gdn_token_mixer(h_attn_in, lw, cfg)
    else:
        attn_out = forward_full_attn_token_mixer(h_attn_in, lw, cfg, pos_ids, simulate_orlm_fp8_kv=simulate_orlm_fp8_kv)
    x_post = x + attn_out
    h_mlp_in = rmsnorm_qwen35(x_post, lw["post_attention_layernorm.weight"], eps=eps)
    mlp_out = swiglu_mlp(h_mlp_in, lw["mlp.gate_proj.weight"], lw["mlp.up_proj.weight"], lw["mlp.down_proj.weight"])

    diag = None
    if hook_params is not None and onto_bank is not None:
        h_hooked, diag = forward_ontology_moe_hook(
            h_mlp_in, mlp_out, hook_params, onto_bank,
            layer_idx=hook_idx, top_k=top_k, abstain_threshold=abstain_threshold, fact_gate_floor=fact_gate_floor,
        )
        onto_delta = (h_hooked - (h_mlp_in + mlp_out)).to(dtype=x_post.dtype)
        return x_post + mlp_out + onto_delta, diag
    return x_post + mlp_out, diag


def forward_core_v2(
    input_ids: torch.Tensor,
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    pixel_values: torch.Tensor | None = None,
    grid_h: int = 0,
    grid_w: int = 0,
    onto_bank: Mapping[str, Any] | None = None,
    loop_steps: int = 1,
    top_k: int = 2,
    abstain_threshold: float = 0.0,
    fact_gate_floor: float = 0.0,
    simulate_orlm_fp8_kv: bool = False,
    use_grad_checkpoint: bool = False,
) -> dict[str, Any]:
    """Forward DynaReason-Core-v2 supporting pure text, multimodal ViT injection, loop T=1..4, and Ontology-MoE."""
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    dev = input_ids.device
    embed_w = params["embed_tokens.weight"].to(device=dev)
    x = F.embedding(input_ids, embed_w)

    vis_embeds: torch.Tensor | None = None
    if pixel_values is not None and params.get("vision") is not None:
        vis_embeds = forward_vision_frontend(pixel_values.to(device=dev, dtype=x.dtype), params["vision"], cfg, grid_h=grid_h, grid_w=grid_w)
        img_tok_id = int(cfg["special_tokens"]["<image_pad>"])
        img_mask = (input_ids == img_tok_id)
        n_slots = int(img_mask.sum().item())
        if n_slots != int(vis_embeds.shape[0]):
            raise ValueError(f"<image_pad> slots ({n_slots}) != vision merged tokens ({vis_embeds.shape[0]})")
        x = x.clone()
        x[img_mask] = vis_embeds.to(dtype=x.dtype)

    pos_ids = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    hook_order = {int(lid): hi for hi, lid in enumerate(cfg.get("hook_layers", ()))}
    hooks_map = params.get("hooks") or {}
    hook_diags: dict[int, dict[str, Any]] = {}

    n_layers = int(cfg["num_hidden_layers"])
    loop_start = int(cfg.get("loop_start", n_layers))
    loop_end = int(cfg.get("loop_end", n_layers))
    eff_loops = max(1, min(int(loop_steps), int(cfg.get("max_loop_steps", 4))))

    for il in range(n_layers):
        if use_grad_checkpoint and x.requires_grad and onto_bank is None:
            def _layer_fn(t_in: torch.Tensor, _il: int = il) -> torch.Tensor:
                out_x, _ = _run_single_layer(
                    t_in, _il, params["layers"][_il], cfg["layer_types"][_il], cfg, pos_ids,
                    None, 0, None, top_k=top_k, abstain_threshold=abstain_threshold,
                    fact_gate_floor=fact_gate_floor, simulate_orlm_fp8_kv=simulate_orlm_fp8_kv,
                )
                return out_x
            x = _grad_ckpt(_layer_fn, x, use_reentrant=False)
            diag = None
        else:
            x, diag = _run_single_layer(
                x, il, params["layers"][il], cfg["layer_types"][il], cfg, pos_ids,
                hooks_map.get(il), hook_order.get(il, 0), onto_bank,
                top_k=top_k, abstain_threshold=abstain_threshold, fact_gate_floor=fact_gate_floor, simulate_orlm_fp8_kv=simulate_orlm_fp8_kv,
            )
        if diag is not None:
            hook_diags[il] = diag
        if eff_loops > 1 and (il + 1) == loop_end and loop_start < loop_end:
            for _ in range(eff_loops - 1):
                for lil in range(loop_start, loop_end):
                    x, ldiag = _run_single_layer(
                        x, lil, params["layers"][lil], cfg["layer_types"][lil], cfg, pos_ids,
                        hooks_map.get(lil), hook_order.get(lil, 0), onto_bank,
                        top_k=top_k, abstain_threshold=abstain_threshold, fact_gate_floor=fact_gate_floor, simulate_orlm_fp8_kv=simulate_orlm_fp8_kv,
                    )
                    if ldiag is not None:
                        hook_diags[lil] = ldiag

    pre_norm_hidden = x
    h_fin = rmsnorm_qwen35(x, params["norm.weight"], eps=float(cfg["rms_norm_eps"]))
    lm_w = embed_w if cfg.get("tie_word_embeddings", True) else params["lm_head.weight"].to(device=dev)
    logits = F.linear(h_fin.to(dtype=lm_w.dtype), lm_w).float()
    return {
        "logits": logits,
        "hidden": h_fin,
        "pre_norm_hidden": pre_norm_hidden,
        "vision_tokens": vis_embeds,
        "loop_steps": eff_loops,
        "hook_diag": hook_diags,
    }


def export_core_v2_safetensors_dict(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Flatten Core-v2 params into exact ORLM `model.language_model.*` + `model.visual.*` safetensors keys."""
    f32_suffixes = ("layernorm.weight", "q_norm.weight", "k_norm.weight", "conv1d.weight", "dt_bias", "A_log", "linear_attn.norm.weight", ".bias", "norm1.weight", "norm2.weight", "merger.norm.weight")

    def _cast(name: str, t: torch.Tensor) -> torch.Tensor:
        target_dt = torch.float32 if any(name.endswith(s) for s in f32_suffixes) else dtype
        return t.detach().cpu().to(dtype=target_dt).contiguous()

    out: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": _cast("embed_tokens.weight", params["embed_tokens.weight"]),
        "model.language_model.norm.weight": params["norm.weight"].detach().cpu().to(dtype=torch.float32).contiguous(),
    }
    if not cfg.get("tie_word_embeddings", True) and "lm_head.weight" in params:
        out["lm_head.weight"] = _cast("lm_head.weight", params["lm_head.weight"])
    for il, lw in enumerate(params["layers"]):
        for k, v in lw.items():
            full_k = f"model.language_model.layers.{il}.{k}"
            out[full_k] = _cast(full_k, v)
    if params.get("vision") is not None:
        for k, v in params["vision"].items():
            full_k = f"model.visual.{k}"
            out[full_k] = _cast(full_k, v)
    return out


def export_core_v2_to_orlm_dir(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    out_dir: Path | str,
    *,
    tokenizer_dir: Path | str | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Export Core-v2 weights, config.json, and tokenizer into an ORLM-loadable directory."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    export_orlm_config_json(cfg, odir / "config.json")
    tensors = export_core_v2_safetensors_dict(params, cfg, dtype=dtype)
    save_file(tensors, str(odir / "model.safetensors"))
    if tokenizer_dir is not None:
        tdir = Path(tokenizer_dir)
        for fn in ("tokenizer.json", "tokenizer_config.json"):
            src = tdir / fn
            if src.exists():
                shutil.copy2(src, odir / fn)
    core_fp = compute_model_core_sha256(odir)
    meta = {
        "arch_name": cfg["arch_name"],
        "core_sha256": core_fp["core_sha256"],
        "total_bytes": core_fp["total_bytes"],
        "num_tensors": len(tensors),
        "param_breakdown": count_core_v2_params(cfg),
    }
    (odir / "core_v2_export_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def verify_core_v2_orlm_parity(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    orlm_bin: str,
    tokenizer_dir: Path | str,
    token_ids: Sequence[int],
    gpu_id: int = 0,
    include_vision: bool = False,
) -> dict[str, Any]:
    """Export Core-v2 weights to ORLM, run orlm dump-hidden on GPU, and compare vs PyTorch."""
    with tempfile.TemporaryDirectory(prefix="core_v2_orlm_parity_") as td:
        tdir = Path(td)
        mdir = tdir / "model"
        export_core_v2_to_orlm_dir(params, cfg, mdir, tokenizer_dir=tokenizer_dir, dtype=torch.bfloat16)
        in_p, out_p, log_p = tdir / "toks.bin", tdir / "hidden.bin", tdir / "logits.f32"
        in_p.write_bytes(struct.pack("<II", 1, len(token_ids)) + struct.pack(f"<{len(token_ids)}i", *[int(x) for x in token_ids]))

        cmd = [
            orlm_bin, "dump-hidden", "-m", str(mdir), "--gpu", str(gpu_id),
            "--bf16-lm-head", "--no-mtp", "--host-ram-gb", "1",
            "--dump-layer", str(int(cfg["num_hidden_layers"])),
            "--dump-in", str(in_p), "--dump-out", str(out_p), "--dump-ref-logits", str(log_p),
        ]
        if not include_vision:
            cmd.append("--no-vision")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)

        raw_h = out_p.read_bytes()
        n_s, d_out, seq_l = struct.unpack("<III", raw_h[:12])
        assert n_s == 1 and d_out == int(cfg["hidden_size"]) and seq_l == len(token_ids)
        orlm_h = torch.from_numpy(np.frombuffer(raw_h[12 : 12 + seq_l * d_out * 2], dtype=np.float16).copy()).float().reshape(1, seq_l, d_out)
        orlm_logits = torch.from_numpy(np.fromfile(log_p, dtype=np.float32))

    # Mirror ORLM: BF16-quantized dense weights evaluated with FP32 activations (+ FP8 E4M3 KV cache on full_attention).
    f32_keys = ("layernorm.weight", "q_norm.weight", "k_norm.weight", "conv1d.weight", "dt_bias", "A_log", "linear_attn.norm.weight")
    ref_params = {
        "embed_tokens.weight": params["embed_tokens.weight"].detach().cpu().to(torch.bfloat16).float(),
        "norm.weight": params["norm.weight"].detach().cpu().float(),
        "layers": [
            {k: (v.detach().cpu().float() if any(k.endswith(s) for s in f32_keys) else v.detach().cpu().to(torch.bfloat16).float()) for k, v in lw.items()}
            for lw in params["layers"]
        ],
        "vision": None,
        "hooks": {},
    }
    has_full_attn = any(t == "full_attention" for t in cfg["layer_types"])
    with torch.no_grad():
        pt_out = forward_core_v2(
            torch.tensor([list(token_ids)], dtype=torch.long),
            ref_params,
            cfg,
            onto_bank=None,
            loop_steps=1,
            simulate_orlm_fp8_kv=has_full_attn,
        )
    pt_h = pt_out["pre_norm_hidden"].float()
    pt_logits = pt_out["logits"][0, -1].float()
    diff_h = (orlm_h - pt_h).abs()
    diff_l = (orlm_logits - pt_logits).abs()
    max_abs_h = float(diff_h.max().item())
    mean_abs_h = float(diff_h.mean().item())
    cos_h = float(F.cosine_similarity(orlm_h.flatten(), pt_h.flatten(), dim=0).item())
    max_abs_l = float(diff_l.max().item())
    cos_l = float(F.cosine_similarity(orlm_logits.flatten(), pt_logits.flatten(), dim=0).item())
    h_peak = float(pt_h.abs().max().item())
    l_peak = float(pt_logits.abs().max().item())
    h_limit = max(3e-4 if has_full_attn else 1e-4, 5e-3 * h_peak)
    l_limit = max(1.5e-3, 2e-2 * l_peak)
    passed = (max_abs_h < h_limit) and (mean_abs_h < max(1e-4, 1e-3 * h_peak)) and (cos_h > 0.99995) and (max_abs_l < l_limit) and (cos_l > 0.9999)
    return {
        "passed": passed,
        "has_full_attention": has_full_attn,
        "vision_loaded": bool(include_vision and params.get("vision") is not None),
        "max_abs_hidden": round(max_abs_h, 7),
        "mean_abs_hidden": round(mean_abs_h, 7),
        "cos_hidden": round(cos_h, 7),
        "max_abs_logits": round(max_abs_l, 7),
        "cos_logits": round(cos_l, 7),
        "orlm_stderr_tail": proc.stderr.strip()[-240:],
    }
