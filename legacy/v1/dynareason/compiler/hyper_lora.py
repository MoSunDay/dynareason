"""Pure-functional Global-Rule -> Layerwise HyperLoRA generator (Delta W_l).

Zero classes; strictly <= 400 lines.
Aggregates Typed Rule-KB v2 global_rule records via permutation-invariant
DeepSets + attention pooling, then compiles per-layer low-rank adapters:
    Delta W_l = U_l @ diag(g_l(KB)) @ V_l^T   (rank r = 8..16)
injected via a zero-initialized residual gate alpha_l so base reasoning is
unperturbed at initialization and modulated smoothly once meta-trained.
"""

import math

import torch
import torch.nn.functional as F

from dynareason.compiler.record_encoder import (
    default_encoder_config, encode_kb_records_batch,
)
from dynareason.eval_metrics import core_parameter_sha256
from dynareason.kb_replay import active_records


def _init_linear(out_dim, in_dim, gen, device, scale=1.0):
    w = torch.randn((out_dim, in_dim), generator=gen, dtype=torch.float32)
    w = w * (math.sqrt(2.0 / max(in_dim, 1)) * scale)
    b = torch.zeros(out_dim, dtype=torch.float32)
    return w.to(device), b.to(device)


def init_hyperlora_params(enc_dim=228, d_model=128, num_layers=4, rank=12,
                          hidden_dim=192, seed=1234, device="cpu"):
    """Initialize pure-functional parameter dict for H_lora."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    params = {}
    # Permutation-invariant rule set encoder + attention scorer
    w1, b1 = _init_linear(hidden_dim, enc_dim, gen, device)
    w2, b2 = _init_linear(hidden_dim, hidden_dim, gen, device)
    aw, ab = _init_linear(1, hidden_dim, gen, device, scale=0.5)
    params["rule_enc.w1"], params["rule_enc.b1"] = w1, b1
    params["rule_enc.w2"], params["rule_enc.b2"] = w2, b2
    params["pool_attn.w"], params["pool_attn.b"] = aw, ab

    # Pooled KB context -> per-layer low-rank gating vector g_l(KB) in R^rank
    gw, gb = _init_linear(int(num_layers) * int(rank), 2 * hidden_dim, gen, device, scale=0.5)
    params["gate_proj.w"], params["gate_proj.b"] = gw, gb

    # Shared frozen layer bases U_l [L, d_model, rank], V_l [L, d_model, rank]
    # plus zero-initialized residual gate alpha_l [L]
    u_base = torch.randn((int(num_layers), int(d_model), int(rank)), generator=gen, dtype=torch.float32)
    v_base = torch.randn((int(num_layers), int(d_model), int(rank)), generator=gen, dtype=torch.float32)
    u_base = u_base * (1.0 / math.sqrt(max(d_model, 1)))
    v_base = v_base * (1.0 / math.sqrt(max(d_model, 1)))
    params["lora.U"] = u_base.to(device)
    params["lora.V"] = v_base.to(device)
    params["lora.alpha"] = torch.zeros(int(num_layers), dtype=torch.float32, device=device)
    return params


def freeze_hyperlora_params(params):
    return {k: v.detach().requires_grad_(False) for k, v in params.items()}


def pool_global_rules(rule_records, params, enc_cfg=None, symbol_cache=None):
    """Permutation-invariant DeepSets (mean + attention) pooling over global rules."""
    device = params["rule_enc.w1"].device
    hidden_dim = int(params["rule_enc.w2"].shape[0])
    if not rule_records:
        return torch.zeros(2 * hidden_dim, dtype=torch.float32, device=device)
    feats = encode_kb_records_batch(rule_records, enc_cfg, symbol_cache, device)
    h = F.gelu(F.linear(feats, params["rule_enc.w1"], params["rule_enc.b1"]))
    h = F.gelu(F.linear(h, params["rule_enc.w2"], params["rule_enc.b2"]))
    mean_pool = h.mean(dim=0)
    attn_logits = F.linear(h, params["pool_attn.w"], params["pool_attn.b"]).squeeze(-1)
    attn_w = F.softmax(attn_logits, dim=0)
    attn_pool = (attn_w.unsqueeze(-1) * h).sum(dim=0)
    return torch.cat((mean_pool, attn_pool), dim=0)


def compile_hyperlora_from_records(rule_records, params, enc_cfg=None, symbol_cache=None):
    """Differentiable compilation of global rule records -> layerwise g_l, U_l, V_l."""
    num_layers, _, rank = params["lora.U"].shape
    pooled = pool_global_rules(rule_records, params, enc_cfg, symbol_cache)
    raw_gates = F.linear(pooled, params["gate_proj.w"], params["gate_proj.b"])
    gates = torch.tanh(raw_gates).view(int(num_layers), int(rank))
    return {
        "U": params["lora.U"],
        "V": params["lora.V"],
        "gates": gates,
        "alpha": params["lora.alpha"],
        "pooled_kb": pooled,
        "rule_count": len(rule_records),
    }


def compile_kb_hyperlora(kb_state, params, enc_cfg=None, symbol_cache=None,
                         optimizer_steps=0):
    """Cold-compile all active global_rule records in kb_state into HyperLoRA adapters."""
    if type(optimizer_steps) is not int or optimizer_steps != 0:
        raise AssertionError("HyperLoRA compilation requires optimizer_steps == 0")
    cfg = default_encoder_config() if enc_cfg is None else dict(enc_cfg)
    cache = {} if symbol_cache is None else symbol_cache
    rules = active_records(kb_state, kind="global_rule")
    param_sha = core_parameter_sha256(params)
    with torch.no_grad():
        compiled = compile_hyperlora_from_records(rules, params, cfg, cache)
    return {
        "U": compiled["U"],
        "V": compiled["V"],
        "gates": compiled["gates"],
        "alpha": compiled["alpha"],
        "pooled_kb": compiled["pooled_kb"],
        "rule_count": compiled["rule_count"],
        "enc_cfg": cfg,
        "symbol_cache": cache,
        "kb_records_hash": kb_state["records_hash"],
        "kb_revision": kb_state["revision"],
        "compiler_param_sha256": param_sha,
        "optimizer_steps": 0,
        "dynamic_weights": {"lora_gates": compiled["gates"], "pooled_kb": compiled["pooled_kb"]},
    }


def patch_kb_hyperlora(compiled, new_kb_state, diff, params,
                       verify_sha=False, optimizer_steps=0):
    """Recompile HyperLoRA only if global_rule records were touched by diff."""
    if type(optimizer_steps) is not int or optimizer_steps != 0:
        raise AssertionError("HyperLoRA patch requires optimizer_steps == 0")
    if verify_sha:
        if core_parameter_sha256(params) != compiled["compiler_param_sha256"]:
            raise AssertionError("HyperLoRA frozen parameter_sha256 changed during patch")
    touched_rules = bool(diff.get("affected_rules"))
    if not touched_rules:
        return dict(
            compiled, kb_records_hash=new_kb_state["records_hash"],
            kb_revision=new_kb_state["revision"], optimizer_steps=0,
        )
    rules = active_records(new_kb_state, kind="global_rule")
    with torch.no_grad():
        rebuilt = compile_hyperlora_from_records(rules, params, compiled["enc_cfg"], compiled["symbol_cache"])
    return dict(
        compiled,
        U=rebuilt["U"], V=rebuilt["V"], gates=rebuilt["gates"],
        alpha=rebuilt["alpha"], pooled_kb=rebuilt["pooled_kb"],
        rule_count=rebuilt["rule_count"],
        kb_records_hash=new_kb_state["records_hash"],
        kb_revision=new_kb_state["revision"],
        optimizer_steps=0,
        dynamic_weights={"lora_gates": rebuilt["gates"], "pooled_kb": rebuilt["pooled_kb"]},
    )


def materialize_delta_w(compiled_lora, layer_idx):
    """Materialize explicit Delta W_l = U_l @ diag(g_l) @ V_l^T [d_model, d_model]."""
    u = compiled_lora["U"][layer_idx]
    v = compiled_lora["V"][layer_idx]
    g = compiled_lora["gates"][layer_idx]
    return torch.matmul(u * g.unsqueeze(0), v.transpose(0, 1))


def apply_hyperlora_layer(x, compiled_lora, layer_idx, base_out=None, gate_override=None):
    """Apply zero-init residual HyperLoRA in O(rank * d_model) without dense d x d matmul."""
    u = compiled_lora["U"][layer_idx]       # [d, r]
    v = compiled_lora["V"][layer_idx]       # [d, r]
    g = compiled_lora["gates"][layer_idx]   # [r]
    alpha = compiled_lora["alpha"][layer_idx] if gate_override is None else gate_override
    scale = torch.tanh(alpha) if isinstance(alpha, torch.Tensor) else math.tanh(float(alpha))
    proj = torch.matmul(x, v) * g           # [..., r]
    delta = torch.matmul(proj, u.transpose(0, 1)) * scale
    return delta if base_out is None else (base_out + delta)
