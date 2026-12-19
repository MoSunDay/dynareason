"""Pure-functional configuration presets and parameter initializers for Tier-0 Looped Backbone.

Zero classes; strictly <= 400 lines.
Provides three standardized parameter-budget presets:
  - micro (~1.2M): ultra-fast edge/CPU reasoning core (d=192, L=2, slots=8)
  - small (~3.5M): primary balanced flagship core     (d=256, L=3, slots=12)
  - base  (~7.5M): high-capacity flagship core        (d=384, L=3, slots=16)
All parameters live in a flat dict[str, torch.Tensor] compatible with
core_parameter_sha256() and pure-functional autograd.
"""

import math

import torch

BACKBONE_PRESETS = {
    "micro": {
        "preset": "micro",
        "d_model": 192,
        "n_heads": 6,
        "n_unique_layers": 2,
        "d_ff": 448,
        "n_slots": 8,
        "d_kb": 192,
        "fw_heads": 4,
        "fw_dk": 16,
        "fw_dv": 16,
        "default_steps": 4,
        "max_steps": 12,
        "kb_top_k": 8,
        "halt_prior": 0.25,
        "halt_threshold": 0.90,
        "min_steps": 2,
    },
    "small": {
        "preset": "small",
        "d_model": 256,
        "n_heads": 8,
        "n_unique_layers": 3,
        "d_ff": 832,
        "n_slots": 12,
        "d_kb": 256,
        "fw_heads": 4,
        "fw_dk": 16,
        "fw_dv": 16,
        "default_steps": 6,
        "max_steps": 12,
        "kb_top_k": 8,
        "halt_prior": 0.20,
        "halt_threshold": 0.90,
        "min_steps": 2,
    },
    "base": {
        "preset": "base",
        "d_model": 384,
        "n_heads": 8,
        "n_unique_layers": 3,
        "d_ff": 1120,
        "n_slots": 16,
        "d_kb": 384,
        "fw_heads": 4,
        "fw_dk": 16,
        "fw_dv": 16,
        "default_steps": 6,
        "max_steps": 12,
        "kb_top_k": 8,
        "halt_prior": 0.20,
        "halt_threshold": 0.90,
        "min_steps": 2,
    },
}


def get_backbone_config(preset="small", overrides=None):
    """Return a validated copy of a preset configuration dict."""
    if preset not in BACKBONE_PRESETS:
        raise ValueError("unknown backbone preset %r (expected %s)" % (
            preset, tuple(BACKBONE_PRESETS.keys()),
        ))
    cfg = dict(BACKBONE_PRESETS[preset])
    if overrides:
        for k, v in overrides.items():
            cfg[k] = v
    if cfg["d_model"] % cfg["n_heads"] != 0:
        raise ValueError("d_model (%d) must be divisible by n_heads (%d)" % (
            cfg["d_model"], cfg["n_heads"],
        ))
    if cfg["n_unique_layers"] < 1 or cfg["n_slots"] < 1:
        raise ValueError("n_unique_layers and n_slots must be >= 1")
    return cfg


def _init_weight(out_dim, in_dim, gen, device, scale=1.0, requires_grad=True):
    std = math.sqrt(2.0 / max(in_dim + out_dim, 1)) * float(scale)
    w = torch.randn((int(out_dim), int(in_dim)), generator=gen, dtype=torch.float32) * std
    return w.to(device).requires_grad_(requires_grad)


def _init_bias(dim, device, fill=0.0, requires_grad=True):
    b = torch.full((int(dim),), float(fill), dtype=torch.float32, device=device)
    return b.requires_grad_(requires_grad)


def init_looped_backbone_params(preset="small", seed=1234, device="cpu",
                                overrides=None, requires_grad=True):
    """Initialize pure-functional parameter dict for the Tier-0 Looped Backbone."""
    cfg = get_backbone_config(preset, overrides=overrides)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    d = int(cfg["d_model"])
    h = int(cfg["n_heads"])
    d_head = d // h
    d_ff = int(cfg["d_ff"])
    d_kb = int(cfg["d_kb"])
    n_layers = int(cfg["n_unique_layers"])
    n_slots = int(cfg["n_slots"])
    max_steps = int(cfg["max_steps"])
    fw_k_dim = int(cfg["fw_heads"]) * int(cfg["fw_dk"])
    fw_v_dim = int(cfg["fw_heads"]) * int(cfg["fw_dv"])

    p = {}
    # Input injection & working-memory scratchpad initialization
    p["inj.proj.w"] = _init_weight(d, d, gen, device, scale=0.5, requires_grad=requires_grad)
    p["inj.gate.w"] = _init_weight(d, 2 * d, gen, device, scale=0.5, requires_grad=requires_grad)
    p["inj.gate.b"] = _init_bias(d, device, fill=-1.2, requires_grad=requires_grad)
    p["step_emb"] = (torch.randn((max_steps, d), generator=gen, dtype=torch.float32) * 0.02).to(
        device
    ).requires_grad_(requires_grad)

    # Distinct orthogonal-like working-memory slot seeds
    raw_slots = torch.randn((n_slots, d), generator=gen, dtype=torch.float32)
    q_orth, _ = torch.linalg.qr(raw_slots.T)
    p["slot_init"] = (q_orth.T[:n_slots].contiguous() * 0.15).to(device).requires_grad_(requires_grad)
    p["slot_upd.gate.w"] = _init_weight(d, 2 * d, gen, device, scale=0.5, requires_grad=requires_grad)
    p["slot_upd.gate.b"] = _init_bias(d, device, fill=0.0, requires_grad=requires_grad)
    p["slot_upd.val.w"] = _init_weight(d, d, gen, device, scale=0.7, requires_grad=requires_grad)

    # Tier-2 Episode Fast Weights read bridge (applied to working-memory slots)
    p["fw.norm.w"] = _init_bias(d, device, fill=1.0, requires_grad=requires_grad)
    p["fw.q.w"] = _init_weight(fw_k_dim, d, gen, device, scale=0.7, requires_grad=requires_grad)
    p["fw.out.w"] = _init_weight(d, fw_v_dim, gen, device, scale=0.5, requires_grad=requires_grad)
    p["fw.ls"] = _init_bias(d, device, fill=0.15, requires_grad=requires_grad)

    # Unique shared Transformer blocks (looped across T=1..max_steps)
    ls_init = 0.25 / math.sqrt(max(n_layers, 1))
    for l in range(n_layers):
        pre = "layer%d." % l
        p[pre + "norm_attn.w"] = _init_bias(d, device, fill=1.0, requires_grad=requires_grad)
        p[pre + "q_norm.w"] = _init_bias(d_head, device, fill=1.0, requires_grad=requires_grad)
        p[pre + "k_norm.w"] = _init_bias(d_head, device, fill=1.0, requires_grad=requires_grad)
        p[pre + "qkv.w"] = _init_weight(3 * d, d, gen, device, scale=0.8, requires_grad=requires_grad)
        p[pre + "o.w"] = _init_weight(d, d, gen, device, scale=0.5, requires_grad=requires_grad)
        p[pre + "ls_attn"] = _init_bias(d, device, fill=ls_init, requires_grad=requires_grad)

        # Tier-1 Dynamic FFN (KB slot retrieval) bridge inside each unique block
        p[pre + "norm_kb.w"] = _init_bias(d, device, fill=1.0, requires_grad=requires_grad)
        p[pre + "kb_q.w"] = _init_weight(d_kb, d, gen, device, scale=0.7, requires_grad=requires_grad)
        p[pre + "kb_out.w"] = _init_weight(d, d_kb, gen, device, scale=0.5, requires_grad=requires_grad)
        p[pre + "kb_log_tau"] = torch.tensor([1.4], dtype=torch.float32, device=device,
                                             requires_grad=requires_grad)
        p[pre + "ls_kb"] = _init_bias(d, device, fill=ls_init, requires_grad=requires_grad)

        # Pre-RMSNorm SwiGLU FFN (+ optional Tier-1 HyperLoRA Delta W_l)
        p[pre + "norm_ffn.w"] = _init_bias(d, device, fill=1.0, requires_grad=requires_grad)
        p[pre + "ffn_gate_up.w"] = _init_weight(2 * d_ff, d, gen, device, scale=0.8, requires_grad=requires_grad)
        p[pre + "ffn_down.w"] = _init_weight(d, d_ff, gen, device, scale=0.5, requires_grad=requires_grad)
        p[pre + "ls_ffn"] = _init_bias(d, device, fill=ls_init, requires_grad=requires_grad)

    # PonderNet / ACT Adaptive Halting head + final RMSNorm
    halt_h = max(d // 2, 32)
    p["halt.norm.w"] = _init_bias(d, device, fill=1.0, requires_grad=requires_grad)
    p["halt.w1"] = _init_weight(halt_h, d, gen, device, scale=0.7, requires_grad=requires_grad)
    p["halt.b1"] = _init_bias(halt_h, device, fill=0.0, requires_grad=requires_grad)
    p["halt.w2"] = _init_weight(1, halt_h, gen, device, scale=0.3, requires_grad=requires_grad)
    p["halt.b2"] = _init_bias(1, device, fill=-1.1, requires_grad=requires_grad)
    p["out_norm.w"] = _init_bias(d, device, fill=1.0, requires_grad=requires_grad)
    return p, cfg


def freeze_backbone_params(params):
    """Return a detached, frozen parameter dict (requires_grad=False)."""
    return {k: v.detach().requires_grad_(False) for k, v in params.items()}


def backbone_param_summary(params):
    """Count parameters and memory footprint broken down by major component."""
    total = 0
    by_group = {}
    for k, v in params.items():
        n = int(v.numel())
        total += n
        grp = k.split(".")[0]
        by_group[grp] = by_group.get(grp, 0) + n
    return {
        "total_params": total,
        "millions": round(total / 1_000_000.0, 4),
        "fp32_mb": round(total * 4 / (1024.0 * 1024.0), 3),
        "fp16_mb": round(total * 2 / (1024.0 * 1024.0), 3),
        "int8_mb": round(total * 1 / (1024.0 * 1024.0), 3),
        "by_group": by_group,
    }
