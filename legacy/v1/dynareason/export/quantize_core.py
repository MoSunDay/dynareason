"""Frozen Core Quantization & `core.safetensors` + `core_manifest.json` Contract (TODO #21).

Pure functional (zero classes; strictly <= 400 lines).
Supports `fp16` (~10.35 MB) and `int8_per_channel` (~5.28 MB) quantization of frozen
`DynaReason-v2-MetaRL` (`5,157,132` params) with canonical `core_sha256` identity lock,
file-level `artifact_sha256` tamper verification, and deterministic reference logit checks
for Python <-> Rust (`candle`) bit-aligned parity.
"""

import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

from dynareason.eval_metrics import core_parameter_sha256
from dynareason.meta_combat.combat_model import forward_combat_reasoner, freeze_combat_reasoner

CORE_FORMAT_VERSION = "dynareason-core-v1"
ARCH_VERSION = "dynareason-v2-metarl-small-v1"
MIXED_HEAD_FP16_PREFIXES = ("t1.op.w1", "t1.op.uv.w", "hd.cref.", "hd.val.")


def sha256_bytes(data):
    """Return lowercase hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    """Return lowercase hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _filter_core_params(params, include_hypernet=True):
    """Select θ_core (`bb.`, `enc.`, `hd.`) and optionally H_φ (`t1.`)."""
    out = {}
    for k in sorted(params.keys()):
        if (not include_hypernet) and k.startswith("t1."):
            continue
        out[k] = params[k].detach().cpu().contiguous()
    return out


def quantize_core_params(params, quant_mode="fp16", include_hypernet=True):
    """Quantize frozen FP32 parameter dict into safetensors-ready tensors + metadata."""
    selected = _filter_core_params(params, include_hypernet=include_hypernet)
    q_tensors = {}
    q_entries = {}
    for k, v in selected.items():
        v32 = v.to(torch.float32)
        if quant_mode == "fp32":
            q_tensors[k] = v32.contiguous()
            q_entries[k] = {"scheme": "fp32", "shape": list(v32.shape)}
        elif quant_mode == "fp16":
            if v32.ndim >= 2:
                q_tensors[k] = v32.to(torch.float16).contiguous()
                q_entries[k] = {"scheme": "fp16", "shape": list(v32.shape)}
            else:
                q_tensors[k] = v32.contiguous()
                q_entries[k] = {"scheme": "fp32", "shape": list(v32.shape)}
        elif quant_mode == "int8_mixed_head":
            keep_fp16 = any(k == pref or k.startswith(pref) for pref in MIXED_HEAD_FP16_PREFIXES)
            if keep_fp16 and v32.ndim >= 2:
                q_tensors[k] = v32.to(torch.float16).contiguous()
                q_entries[k] = {"scheme": "fp16", "shape": list(v32.shape)}
            elif v32.ndim >= 2 and v32.numel() >= 256:
                v2 = v32.reshape(v32.shape[0], -1)
                sc = v2.abs().amax(dim=1).clamp_min(1e-8) / 127.0
                q = torch.clamp(torch.round(v2 / sc[:, None]), -127, 127).to(torch.int8).reshape(v32.shape)
                q_tensors[k + ".qweight"] = q.contiguous()
                q_tensors[k + ".scale"] = sc.to(torch.float32).contiguous()
                q_entries[k] = {"scheme": "int8_per_channel", "shape": list(v32.shape)}
            else:
                q_tensors[k] = v32.contiguous()
                q_entries[k] = {"scheme": "fp32", "shape": list(v32.shape)}
        elif quant_mode == "int8_per_channel":
            if v32.ndim >= 2 and v32.numel() >= 256:
                v2 = v32.reshape(v32.shape[0], -1)
                sc = v2.abs().amax(dim=1).clamp_min(1e-8) / 127.0
                q = torch.clamp(torch.round(v2 / sc[:, None]), -127, 127).to(torch.int8).reshape(v32.shape)
                q_tensors[k + ".qweight"] = q.contiguous()
                q_tensors[k + ".scale"] = sc.to(torch.float32).contiguous()
                q_entries[k] = {"scheme": "int8_per_channel", "shape": list(v32.shape)}
            else:
                q_tensors[k] = v32.contiguous()
                q_entries[k] = {"scheme": "fp32", "shape": list(v32.shape)}
        else:
            raise ValueError("Unsupported quant_mode: %s" % quant_mode)
    return q_tensors, q_entries


def dequantize_core_tensors(q_tensors, q_entries, device="cpu"):
    """Reconstruct FP32 computation tensors from quantized `core.safetensors` dict."""
    params = {}
    for k, meta in q_entries.items():
        scheme = meta["scheme"]
        if scheme == "int8_per_channel":
            qw = q_tensors[k + ".qweight"].to(device=device, dtype=torch.float32)
            sc = q_tensors[k + ".scale"].to(device=device, dtype=torch.float32)
            view_shape = [qw.shape[0]] + [1] * (qw.ndim - 1)
            params[k] = (qw * sc.view(*view_shape)).contiguous()
        elif scheme == "fp16":
            params[k] = q_tensors[k].to(device=device, dtype=torch.float32).contiguous()
        elif scheme == "fp32":
            params[k] = q_tensors[k].to(device=device, dtype=torch.float32).contiguous()
        else:
            raise ValueError("Unknown tensor quantization scheme: %s" % scheme)
    return freeze_combat_reasoner(params)


def build_deterministic_reference_batch(cfg, device="cpu"):
    """Deterministic fixed synthetic combat batch used for cross-runtime parity checks."""
    rng = np.random.default_rng(20260621)
    sym_dim = int(cfg["enc"]["sym_dim"])
    e_nf = int(cfg["enc"]["entity_num_fields"])
    c_nf = int(cfg["enc"]["card_num_fields"])
    g_nf = int(cfg["enc"]["global_num_fields"])
    E, C, R, K = 6, 8, 4, 6

    def _u(shape):
        x = rng.standard_normal(shape).astype(np.float32)
        n = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(n, 1e-6)

    ent_sym = _u((1, E, sym_dim))
    ent_tag = _u((1, E, sym_dim))
    ent_tags2 = _u((1, E, 3, sym_dim))
    ent_num = np.abs(rng.normal(0.6, 0.25, size=(1, E, e_nf))).astype(np.float32)
    ent_num[0, :, 9] = 1.0  # alive
    card_sym = _u((1, C, sym_dim))
    card_tag = _u((1, C, sym_dim))
    card_num = np.abs(rng.normal(0.4, 0.2, size=(1, C, c_nf))).astype(np.float32)
    kb_facts = np.concatenate([
        _u((1, R, sym_dim)),
        _u((1, R, sym_dim)),
        np.array([[[1,0,0,0,0.45,1.0], [0,1,0,0,0.30,1.0], [0,0,1,0,1.0,1.0], [0,0,0,1,0.25,1.0]]], dtype=np.float32),
    ], axis=-1)
    glob_sym = _u((1, sym_dim))
    glob_num = np.array([[1.0, 0.5, 1.0, 0.1, 0.0, 0.0, 10.0, 1.0, 1.0, 0.75, 0.5, 2.0, 3.0, 8.0]], dtype=np.float32)
    if g_nf != glob_num.shape[-1]:
        glob_num = np.zeros((1, g_nf), dtype=np.float32)
    return {
        "ent_sym": torch.from_numpy(ent_sym).to(device),
        "ent_tag": torch.from_numpy(ent_tag).to(device),
        "ent_tags2": torch.from_numpy(ent_tags2).to(device),
        "ent_num": torch.from_numpy(ent_num).to(device),
        "ent_mask": torch.ones((1, E), dtype=torch.bool, device=device),
        "card_sym": torch.from_numpy(card_sym).to(device),
        "card_tag": torch.from_numpy(card_tag).to(device),
        "card_num": torch.from_numpy(card_num).to(device),
        "kb_facts": torch.from_numpy(kb_facts).to(device),
        "kb_mask": torch.ones((1, R), dtype=torch.bool, device=device),
        "glob_sym": torch.from_numpy(glob_sym).to(device),
        "glob_num": torch.from_numpy(glob_num).to(device),
        "a_idx": torch.tensor([[0, 0, 0, 1, 1, 2]], dtype=torch.long, device=device),
        "c_idx": torch.tensor([[0, 1, 2, 3, 4, 5]], dtype=torch.long, device=device),
        "t_idx": torch.tensor([[3, 4, 5, 3, 4, 5]], dtype=torch.long, device=device),
        "cand_mask": torch.ones((1, K), dtype=torch.bool, device=device),
    }


def _policy_kl(logits_ref, logits_q):
    """Compute discrete KL(P_ref || P_q) on 1D logit tensors."""
    p_ref = F.softmax(logits_ref, dim=-1)
    kl = (p_ref * (F.log_softmax(logits_ref, dim=-1) - F.log_softmax(logits_q, dim=-1))).sum()
    return max(0.0, float(kl.item()))


def export_frozen_core(ckpt_path, out_dir, quant_mode="fp16", include_hypernet=True, ref_steps=4):
    """Export frozen DynaReason checkpoint to `core.safetensors` + `core_manifest.json`."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    fp32_params = freeze_combat_reasoner({k: v.to(torch.float32) for k, v in ck["params"].items()})
    core_sha = core_parameter_sha256(fp32_params)

    q_tensors, q_entries = quantize_core_params(fp32_params, quant_mode=quant_mode, include_hypernet=include_hypernet)
    os.makedirs(out_dir, exist_ok=True)
    st_path = os.path.join(out_dir, "core.safetensors")
    mf_path = os.path.join(out_dir, "core_manifest.json")

    st_meta = {
        "format_version": CORE_FORMAT_VERSION,
        "arch_version": ARCH_VERSION,
        "quant_mode": quant_mode,
        "include_hypernet": "true" if include_hypernet else "false",
        "core_sha256": core_sha,
    }
    st_save_file(q_tensors, st_path, metadata=st_meta)
    artifact_sha = sha256_file(st_path)
    file_size = os.path.getsize(st_path)

    # Compute deterministic reference check vector (requires H_phi / full params)
    ref_check = None
    if include_hypernet:
        ref_batch = build_deterministic_reference_batch(cfg, device="cpu")
        dq_params = dequantize_core_tensors(q_tensors, q_entries, device="cpu")
        with torch.inference_mode():
            out_fp32 = forward_combat_reasoner(ref_batch, fp32_params, cfg, num_steps=ref_steps)
            out_q = forward_combat_reasoner(ref_batch, dq_params, cfg, num_steps=ref_steps)
        l_ref = out_fp32["logits"][0].detach().cpu()
        l_q = out_q["logits"][0].detach().cpu()
        ref_check = {
            "seed": 20260621, "num_steps": int(ref_steps),
            "fp32_logits": [round(float(x), 6) for x in l_ref.tolist()],
            "quant_logits": [round(float(x), 6) for x in l_q.tolist()],
            "fp32_value": round(float(out_fp32["value"][0].item()), 6),
            "quant_value": round(float(out_q["value"][0].item()), 6),
            "max_abs_logit_err": round(float((l_ref - l_q).abs().max().item()), 6),
            "kl_divergence": round(_policy_kl(l_ref, l_q), 8),
            "kl_tolerance": 0.01,
            "logit_err_tolerance": 0.02 if quant_mode != "int8_per_channel" else 0.35,
        }

    manifest = {
        "format_version": CORE_FORMAT_VERSION,
        "arch_version": ARCH_VERSION,
        "quant_mode": quant_mode,
        "include_hypernet": bool(include_hypernet),
        "core_sha256": core_sha,
        "artifact_file": "core.safetensors",
        "artifact_sha256": artifact_sha,
        "file_size_bytes": int(file_size),
        "file_size_mb": round(file_size / 1e6, 4),
        "total_params": int(sum(v.numel() for v in _filter_core_params(fp32_params, include_hypernet).values())),
        "tensor_count": len(q_tensors),
        "cfg": cfg,
        "tensors": q_entries,
        "reference_check": ref_check,
    }
    with open(mf_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
    return manifest


def load_and_verify_core(out_dir, device="cpu", expected_core_sha256=None, verify_ref=True):
    """Load `core.safetensors` + `core_manifest.json` with strict integrity & parity checks."""
    mf_path = os.path.join(out_dir, "core_manifest.json")
    with open(mf_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("format_version") != CORE_FORMAT_VERSION:
        raise ValueError("Unsupported core format_version: %s" % manifest.get("format_version"))
    if manifest.get("arch_version") != ARCH_VERSION:
        raise ValueError("Incompatible arch_version: %s" % manifest.get("arch_version"))
    if expected_core_sha256 and manifest.get("core_sha256") != expected_core_sha256:
        raise ValueError("core_sha256 mismatch: expected %s got %s" % (expected_core_sha256, manifest.get("core_sha256")))

    st_path = os.path.join(out_dir, manifest.get("artifact_file", "core.safetensors"))
    actual_sha = sha256_file(st_path)
    if actual_sha != manifest["artifact_sha256"]:
        raise ValueError("Corrupted core.safetensors: artifact_sha256 mismatch (%s != %s)" % (actual_sha, manifest["artifact_sha256"]))

    q_tensors = st_load_file(st_path, device="cpu")
    params = dequantize_core_tensors(q_tensors, manifest["tensors"], device=device)

    ref = manifest.get("reference_check")
    if verify_ref and ref and manifest.get("include_hypernet"):
        ref_batch = build_deterministic_reference_batch(manifest["cfg"], device=device)
        with torch.inference_mode():
            out = forward_combat_reasoner(ref_batch, params, manifest["cfg"], num_steps=int(ref["num_steps"]))
        got = out["logits"][0].detach().cpu()
        exp_fp32 = torch.tensor(ref["fp32_logits"], dtype=torch.float32)
        kl = _policy_kl(exp_fp32, got)
        err = float((exp_fp32 - got).abs().max().item())
        if kl > float(ref["kl_tolerance"]):
            raise ValueError("Reference check KL exceeded tolerance: %.6f > %.6f" % (kl, ref["kl_tolerance"]))
        if err > float(ref["logit_err_tolerance"]):
            raise ValueError("Reference check max_abs_logit_err exceeded tolerance: %.6f" % err)
    return params, manifest["cfg"], manifest
