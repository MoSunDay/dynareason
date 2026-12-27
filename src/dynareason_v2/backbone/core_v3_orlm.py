"""Pure-functional Core-v3 ORLM exporter, multi-layer dump-hidden parity verifier, and live bench runner (0 class)."""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from dynareason_v2.backbone.core_v3_loop import count_core_v3_params, estimate_core_v3_vram_gb, forward_core_v3
from dynareason_v2.eval.scoring import compute_model_core_sha256

_F32_SUFFIXES = (
    "layernorm.weight", "q_norm.weight", "k_norm.weight",
    "conv1d.weight", "dt_bias", "A_log", "linear_attn.norm.weight",
)


def export_core_v3_config_json(cfg: Mapping[str, Any], out_path: Path | None = None) -> dict[str, Any]:
    """Emit ORLM-native config.json for Core-v3 (Fast 350M / Main 450M+Loop) with reserved vision_config."""
    sp = cfg["special_tokens"]
    vc = cfg["vision"]
    obj: dict[str, Any] = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": bool(cfg["tie_word_embeddings"]),
        "image_token_id": int(sp["<image_pad>"]),
        "video_token_id": int(sp["<video_pad>"]),
        "vision_start_token_id": int(sp["<vision_start>"]),
        "vision_end_token_id": int(sp["</vision_end>"]),
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": int(cfg["vocab_size"]),
            "hidden_size": int(cfg["hidden_size"]),
            "intermediate_size": int(cfg["intermediate_size"]),
            "num_hidden_layers": int(cfg["num_hidden_layers"]),
            "num_attention_heads": int(cfg["num_attention_heads"]),
            "num_key_value_heads": int(cfg["num_key_value_heads"]),
            "head_dim": int(cfg["head_dim"]),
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
                "mrope_interleaved": bool(cfg["mrope_interleaved"]),
                "mrope_section": list(cfg["mrope_section"]),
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
        "dynareason_core_v3": {
            "tier": cfg["tier"],
            "arch_name": cfg["arch_name"],
            "vision_enabled": bool(cfg["vision_enabled"]),
            "hook_layers": list(cfg["hook_layers"]),
            "router_dim": int(cfg["router_dim"]),
            "rank_rule": int(cfg["rank_rule"]),
            "fact_dim": int(cfg["fact_dim"]),
            "loop_start": int(cfg["loop_start"]),
            "loop_end": int(cfg["loop_end"]),
            "default_loop_steps": int(cfg["default_loop_steps"]),
            "max_loop_steps": int(cfg["max_loop_steps"]),
        },
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return obj


def export_core_v3_safetensors_dict(
    params: Mapping[str, Any],
    *,
    num_layers_override: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Flatten Core-v3 params into exact ORLM `model.language_model.*` (+ optional `model.visual.*`) keys."""
    out: dict[str, torch.Tensor] = {
        "model.language_model.embed_tokens.weight": params["embed_tokens.weight"].detach().cpu().to(dtype=dtype).contiguous(),
        "model.language_model.norm.weight": params["norm.weight"].detach().cpu().to(dtype=torch.float32).contiguous(),
    }
    layers = params["layers"][:num_layers_override] if num_layers_override is not None else params["layers"]
    for il, lw in enumerate(layers):
        for k, v in lw.items():
            t_dt = torch.float32 if any(k.endswith(s) for s in _F32_SUFFIXES) else dtype
            out[f"model.language_model.layers.{il}.{k}"] = v.detach().cpu().to(dtype=t_dt).contiguous()
    if params.get("vision") is not None:
        for vk, vv in params["vision"].items():
            v_dt = torch.float32 if (vk.endswith(".bias") or "norm" in vk) else dtype
            out[f"model.visual.{vk}"] = vv.detach().cpu().to(dtype=v_dt).contiguous()
    return out


def export_core_v3_to_orlm_dir(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    out_dir: Path | str,
    *,
    tokenizer_dir: Path | str,
    num_layers_override: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Export Core-v3 (or an L-layer prefix for layer-by-layer parity) into a runnable ORLM directory."""
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)
    eff_cfg = dict(cfg)
    if num_layers_override is not None:
        eff_cfg["num_hidden_layers"] = int(num_layers_override)
        eff_cfg["layer_types"] = tuple(cfg["layer_types"][:num_layers_override])
    export_core_v3_config_json(eff_cfg, odir / "config.json")
    tensors = export_core_v3_safetensors_dict(params, num_layers_override=num_layers_override, dtype=dtype)
    save_file(tensors, str(odir / "model.safetensors"))
    tdir = Path(tokenizer_dir)
    for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if (tdir / fn).exists():
            shutil.copy2(tdir / fn, odir / fn)
    core_sha = compute_model_core_sha256(odir)["core_sha256"]
    return {"export_dir": str(odir), "core_sha256": core_sha, "num_tensors": len(tensors)}


def _to_orlm_bf16_ref_params(params: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "embed_tokens.weight": params["embed_tokens.weight"].detach().cpu().to(torch.bfloat16).float(),
        "norm.weight": params["norm.weight"].detach().cpu().float(),
        "layers": [
            {k: (v.detach().cpu().float() if any(k.endswith(s) for s in _F32_SUFFIXES) else v.detach().cpu().to(torch.bfloat16).float()) for k, v in lw.items()}
            for lw in params["layers"]
        ],
        "vision": None,
        "hooks": {},
    }


def verify_core_v3_orlm_layer_parity_and_bench(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    orlm_bin: str = "/root/orlm/zig-out/bin/orlm",
    tokenizer_dir: Path | str = Path("artifacts/core_v2/orlm_export"),
    token_ids: Sequence[int] = (1, 42, 128, 777, 1024, 2048),
    check_layers: Sequence[int] | None = None,
    gpu_id: int = 0,
    run_bench: bool = True,
) -> dict[str, Any]:
    """Run live ORLM dump-hidden layer-by-layer parity (cos > 0.9999) and optional 1-pass decode/VRAM bench."""
    n_layers = int(cfg["num_hidden_layers"])
    layers_to_check = tuple(int(x) for x in (check_layers or (1, 4, n_layers)))
    ref_params = _to_orlm_bf16_ref_params(params)
    with torch.no_grad():
        pt_out = forward_core_v3(
            torch.tensor([list(token_ids)], dtype=torch.long), ref_params, cfg,
            onto_bank=None, loop_steps=1, simulate_orlm_fp8_kv=True, return_layer_hiddens=True,
        )

    layer_results: dict[str, dict[str, float]] = {}
    logits_cos = 0.0
    bench_metrics: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="core_v3_orlm_") as td:
        tdir = Path(td)
        in_p = tdir / "toks.bin"
        in_p.write_bytes(struct.pack("<II", 1, len(token_ids)) + struct.pack(f"<{len(token_ids)}i", *[int(x) for x in token_ids]))
        full_mdir = tdir / f"model_L{n_layers}"
        for lid in layers_to_check:
            mdir = full_mdir if lid == n_layers else (tdir / f"model_L{lid}")
            export_core_v3_to_orlm_dir(params, cfg, mdir, tokenizer_dir=tokenizer_dir, num_layers_override=lid, dtype=torch.bfloat16)
            out_p, log_p = tdir / f"h_{lid}.bin", tdir / f"l_{lid}.f32"
            cmd = [
                orlm_bin, "dump-hidden", "-m", str(mdir), "--gpu", str(gpu_id),
                "--bf16-lm-head", "--no-mtp", "--no-vision", "--host-ram-gb", "1",
                "--dump-layer", str(lid), "--dump-in", str(in_p), "--dump-out", str(out_p), "--dump-ref-logits", str(log_p),
            ]
            subprocess.run(cmd, capture_output=True, text=True, errors="replace", check=True)
            raw_h = out_p.read_bytes()
            n_s, d_out, seq_l = struct.unpack("<III", raw_h[:12])
            assert n_s == 1 and d_out == int(cfg["hidden_size"]) and seq_l == len(token_ids)
            orlm_h = torch.from_numpy(np.frombuffer(raw_h[12 : 12 + seq_l * d_out * 2], dtype=np.float16).copy()).float().reshape(1, seq_l, d_out)
            pt_h = pt_out["layer_hiddens"][lid].float()
            cos_h = float(F.cosine_similarity(orlm_h.flatten(), pt_h.flatten(), dim=0).item())
            max_abs = float((orlm_h - pt_h).abs().max().item())
            layer_results[f"L{lid}"] = {"cos_hidden": round(cos_h, 7), "max_abs_hidden": round(max_abs, 6)}
            if lid == n_layers:
                orlm_l = torch.from_numpy(np.fromfile(log_p, dtype=np.float32))
                logits_cos = float(F.cosine_similarity(orlm_l.flatten(), pt_out["logits"][0, -1].float().flatten(), dim=0).item())

        if run_bench:
            if not full_mdir.exists():
                export_core_v3_to_orlm_dir(params, cfg, full_mdir, tokenizer_dir=tokenizer_dir, dtype=torch.bfloat16)
            pb = subprocess.run(
                [orlm_bin, "bench", "-m", str(full_mdir), "--gpu", str(gpu_id), "--bf16-lm-head", "--no-mtp", "--no-vision", "--host-ram-gb", "1"],
                capture_output=True, text=True, errors="replace", check=True,
            )
            txt = pb.stderr + "\n" + pb.stdout
            m_short = re.search(r"\[BENCH short\].*?decode=([0-9.]+)\s*tok/s", txt)
            m_4k = re.search(r"\[BENCH ctx=4096\].*?decode=([0-9.]+)\s*tok/s", txt)
            m_w = re.search(r"weights=([0-9.]+)GB,\s*scratch=([0-9.]+)GB", txt)
            w_gb = float(m_w.group(1)) if m_w else 0.0
            s_gb = float(m_w.group(2)) if m_w else 0.0
            vram_est = estimate_core_v3_vram_gb(cfg, kv_tokens=32768)
            bench_metrics = {
                "decode_short_tok_s": float(m_short.group(1)) if m_short else 0.0,
                "decode_ctx4096_tok_s": float(m_4k.group(1)) if m_4k else 0.0,
                "orlm_weights_gb": w_gb,
                "orlm_scratch_gb": s_gb,
                "orlm_resident_with_32k_kv_gb": round(w_gb + s_gb + vram_est["fp8_kv_cache_gb"] + vram_est["gdn_state_gb"], 3),
                "vision_mm_cache_mb": 0,
            }

    min_layer_cos = min(v["cos_hidden"] for v in layer_results.values())
    passed = (
        min_layer_cos > 0.9999
        and logits_cos > 0.9999
        and (not run_bench or (bench_metrics["orlm_resident_with_32k_kv_gb"] <= 1.8 and bench_metrics["decode_short_tok_s"] >= (550.0 if cfg["tier"] == "fast" else 380.0)))
    )
    return {
        "ok": passed,
        "tier": cfg["tier"],
        "param_breakdown": count_core_v3_params(cfg),
        "vram_estimate": estimate_core_v3_vram_gb(cfg, kv_tokens=32768),
        "layer_parity": layer_results,
        "min_layer_cos": round(min_layer_cos, 7),
        "final_logits_cos": round(logits_cos, 7),
        "bench": bench_metrics,
    }
