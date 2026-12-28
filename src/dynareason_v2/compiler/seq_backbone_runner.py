"""Pure-functional frozen Core-v2 sequence runner and card-free greedy decoder (0 class)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from dynareason_v2.eval.scoring import compute_model_core_sha256
from dynareason_v2.moe.hook_layer import forward_ontology_moe_hook, pack_bank_for_forward
from dynareason_v2.moe.router import route_ontology_experts


def load_frozen_core_v2_full(
    model_dir: Path | str,
    *,
    hook_layers: Sequence[int] = (20, 21, 22, 23),
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Load frozen <1B Core-v2 text backbone on GPU (~1.6 GB BF16) with core_sha256 verification."""
    mpath = Path(model_dir).resolve()
    core_fp = compute_model_core_sha256(mpath)
    cfg = AutoConfig.from_pretrained(mpath).text_config
    tok = AutoTokenizer.from_pretrained(mpath)
    idx_p = mpath / "model.safetensors.index.json"
    if idx_p.exists():
        wm = json.loads(idx_p.read_text(encoding="utf-8"))["weight_map"]
        handles = {fn: safe_open(str(mpath / fn), framework="pt", device="cpu") for fn in sorted(set(wm.values()))}
    else:
        single = mpath / "model.safetensors"
        h = safe_open(str(single), framework="pt", device="cpu")
        wm = {k: "model.safetensors" for k in h.keys()}
        handles = {"model.safetensors": h}

    with torch.device("meta"):
        tmodel = Qwen3_5TextModel(cfg)
    rotary_emb = type(tmodel.rotary_emb)(cfg).to(device=device)
    for p in rotary_emb.parameters():
        p.requires_grad_(False)

    pref = "model.language_model." if any(k.startswith("model.language_model.") for k in wm) else "model."
    embed_w = handles[wm[f"{pref}embed_tokens.weight"]].get_tensor(f"{pref}embed_tokens.weight").to(device=device, dtype=dtype).contiguous()
    embed_w.requires_grad_(False)

    for il in range(int(cfg.num_hidden_layers)):
        lp = f"{pref}layers.{il}."
        sd = {}
        for k, fn in wm.items():
            if k.startswith(lp):
                t = handles[fn].get_tensor(k)
                sd[k[len(lp):]] = t.to(device=device, dtype=torch.float32 if t.dtype == torch.float32 else dtype)
        tmodel.layers[il].load_state_dict(sd, strict=True, assign=True)
        for p in tmodel.layers[il].parameters():
            p.requires_grad_(False)
        tmodel.layers[il].eval()

    npref = f"{pref}norm."
    nsd = {k[len(npref):]: handles[fn].get_tensor(k).to(device=device, dtype=dtype) for k, fn in wm.items() if k.startswith(npref)}
    tmodel.norm.load_state_dict(nsd, strict=True, assign=True)
    for p in tmodel.norm.parameters():
        p.requires_grad_(False)
    tmodel.norm.eval()

    return {
        "model_dir": mpath,
        "core_sha256": core_fp["core_sha256"],
        "d_model": int(cfg.hidden_size),
        "num_layers": int(cfg.num_hidden_layers),
        "hook_layers": tuple(int(x) for x in hook_layers),
        "hook_start": int(min(hook_layers)),
        "tokenizer": tok,
        "tmodel": tmodel,
        "rotary_emb": rotary_emb,
        "embed_w": embed_w,
        "device": torch.device(device),
        "dtype": dtype,
    }


def forward_prefix_frozen(
    ctx: Mapping[str, Any], token_ids: Sequence[int]
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Run frozen lower layers [0..hook_start-1] with torch.no_grad()."""
    dev = ctx["device"]
    ids_t = torch.tensor([list(token_ids)], device=dev, dtype=torch.long)
    x = F.embedding(ids_t, ctx["embed_w"])
    pos = torch.arange(len(token_ids), device=dev).unsqueeze(0).unsqueeze(0).expand(3, -1, -1)
    pos_emb = ctx["rotary_emb"](x, pos)
    with torch.no_grad():
        for il in range(ctx["hook_start"]):
            x = ctx["tmodel"].layers[il](x, position_embeddings=pos_emb)
    return x.detach(), pos_emb, pos


def precompute_top_layer_inputs(
    ctx: Mapping[str, Any], token_ids: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen layers 0..L-2 + top layer attn/mlp once under no_grad -> (x_post, h_in, mlp_out)."""
    dev = ctx["device"]
    ids_t = torch.tensor([list(token_ids)], device=dev, dtype=torch.long)
    x = F.embedding(ids_t, ctx["embed_w"])
    pos = torch.arange(len(token_ids), device=dev).unsqueeze(0).unsqueeze(0).expand(3, -1, -1)
    pos_emb = ctx["rotary_emb"](x, pos)
    with torch.no_grad():
        for il in range(ctx["num_layers"] - 1):
            x = ctx["tmodel"].layers[il](x, position_embeddings=pos_emb)
        last_layer = ctx["tmodel"].layers[-1]
        h_attn = last_layer.input_layernorm(x)
        if last_layer.block_type == "linear_attention":
            attn_out = last_layer.linear_attn(hidden_states=h_attn, cache=None, attention_mask=None)
        else:
            attn_out, _ = last_layer.self_attn(hidden_states=h_attn, attention_mask=None, position_ids=pos, cache=None, position_embeddings=pos_emb)
        x_post = x + attn_out
        h_in = last_layer.post_attention_layernorm(x_post)
        mlp_out = last_layer.mlp(h_in)
    return x_post.detach().cpu(), h_in.detach().cpu(), mlp_out.detach().cpu()


def forward_top_hook_logits(
    ctx: Mapping[str, Any],
    x_post_cpu: torch.Tensor,
    h_in_cpu: torch.Tensor,
    mlp_out_cpu: torch.Tensor,
    top_hook: Mapping[str, Any],
    bank: Mapping[str, Any] | None,
    *,
    layer_idx: int,
    top_k: int = 1,
    abstain_threshold: float = 0.0,
    fact_gate_floor: float = 0.0,
    pinned_turn_weight: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Fast exact top-layer hook forward (100% equivalent to 4-layer hooks when gamma[0..2]==0)."""
    dev, dt = ctx["device"], ctx["dtype"]
    x_post, h_in, mlp_out = x_post_cpu.to(dev, dt), h_in_cpu.to(dev, dt), mlp_out_cpu.to(dev, dt)
    h_hooked, diag = forward_ontology_moe_hook(
        h_in, mlp_out, top_hook, bank, layer_idx=layer_idx, top_k=top_k, abstain_threshold=abstain_threshold, fact_gate_floor=fact_gate_floor, pinned_turn_weight=pinned_turn_weight
    )
    x_out = x_post + mlp_out + (h_hooked - (h_in + mlp_out)).to(dtype=dt)
    logits = F.linear(ctx["tmodel"].norm(x_out).to(dtype=ctx["embed_w"].dtype), ctx["embed_w"]).float()
    return logits, {"abstain_prob": diag["abstain_prob"].mean(dim=-1), "max_cos": diag["max_cos"].max(dim=-1).values, "h_in": h_in}


def forward_seq_with_hooks(
    ctx: Mapping[str, Any],
    h_prefix: torch.Tensor,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    pos: torch.Tensor,
    hooks: Sequence[Mapping[str, Any]],
    bank: Mapping[str, Any] | None,
    *,
    top_k: int = 1,
    abstain_threshold: float = 0.0,
    fact_gate_floor: float = 0.0,
    pinned_turn_weight: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run frozen top layers with Ontology-MoE hooks and return full-sequence logits [1, S, V]."""
    x = h_prefix.to(device=ctx["device"], dtype=ctx["dtype"])
    abstain_all, max_cos_all, layer_h = [], [], []
    for hi, il in enumerate(ctx["hook_layers"]):
        layer = ctx["tmodel"].layers[il]
        res = x
        h_attn = layer.input_layernorm(x)
        if layer.block_type == "linear_attention":
            attn_out = layer.linear_attn(hidden_states=h_attn, cache=None, attention_mask=None)
        else:
            attn_out, _ = layer.self_attn(hidden_states=h_attn, attention_mask=None, position_ids=pos, cache=None, position_embeddings=pos_emb)
        x_post = res + attn_out
        h_in = layer.post_attention_layernorm(x_post)
        mlp_out = layer.mlp(h_in)
        h_hooked, diag = forward_ontology_moe_hook(
            h_in, mlp_out, hooks[hi], bank, layer_idx=hi, top_k=top_k, abstain_threshold=abstain_threshold, fact_gate_floor=fact_gate_floor, pinned_turn_weight=pinned_turn_weight
        )
        x = x_post + mlp_out + (h_hooked - (h_in + mlp_out)).to(dtype=x_post.dtype)
        abstain_all.append(diag["abstain_prob"].mean(dim=-1))
        max_cos_all.append(diag["max_cos"].max(dim=-1).values)
        layer_h.append(h_in)

    h_fin = ctx["tmodel"].norm(x)
    logits = F.linear(h_fin.to(dtype=ctx["embed_w"].dtype), ctx["embed_w"]).float()
    return logits, {
        "abstain_prob": torch.stack(abstain_all, dim=0).mean(dim=0),
        "max_cos": torch.stack(max_cos_all, dim=0).max(dim=0).values,
        "layer_h": layer_h,
    }


def select_turn_sticky_bank(
    ctx: Mapping[str, Any],
    prompt_ids: Sequence[int],
    hooks: Sequence[Mapping[str, Any]],
    bank: Mapping[str, Any] | None,
    *,
    abstain_threshold: float,
    top_k: int = 1,
) -> tuple[dict[str, Any] | None, str | None, float]:
    """Route at prompt boundary once; pin active shard(s) across answer tokens or abstain cleanly (None)."""
    if bank is None or not bank.get("shard_list"):
        return None, None, 0.0
    top_hi = len(hooks) - 1
    with torch.no_grad():
        _, h_in_cpu, _ = precompute_top_layer_inputs(ctx, prompt_ids)
        h_last = F.normalize(h_in_cpu.float().mean(dim=1, keepdim=True), dim=-1, eps=1e-8).to(device=ctx["device"], dtype=torch.float32)
        rt = route_ontology_experts(
            h_last, hooks[top_hi]["router"], bank["dynamic_keys"],
            top_k=top_k, abstain_threshold=abstain_threshold,
        )
        max_cos = float(rt["max_cos"][0, 0].item())
        w_sum = float(rt["topk_weights"][0, 0].sum().item())
        if w_sum <= 0.0:
            return None, None, max_cos
        chosen_idx = int(rt["topk_indices"][0, 0, 0].item())
        chosen_shard = bank["shard_list"][chosen_idx]
        return pack_bank_for_forward([chosen_shard], device=ctx["device"]), str(chosen_shard["shard_id"]), max_cos


def greedy_decode_card_free(
    ctx: Mapping[str, Any],
    prompt: str,
    hooks: Sequence[Mapping[str, Any]],
    bank: Mapping[str, Any] | None,
    *,
    num_tokens: int,
    abstain_threshold: float,
    top_k: int = 1,
    fact_gate_floor: float = 0.0,
) -> tuple[list[int], str, str | None]:
    """True card-free autoregressive greedy decoding with turn-sticky dynamic shard routing."""
    tok = ctx["tokenizer"]
    ids = list(tok.encode(prompt, add_special_tokens=False))
    active_bank, routed_sid, _ = select_turn_sticky_bank(
        ctx, ids, hooks, bank, abstain_threshold=abstain_threshold, top_k=top_k
    )
    gen: list[int] = []
    with torch.no_grad():
        for _ in range(num_tokens):
            h_pref, pos_emb, pos = forward_prefix_frozen(ctx, ids)
            # Active shard is already verified above abstain_threshold at prompt boundary; abstain if active_bank is None
            logits, _ = forward_seq_with_hooks(
                ctx, h_pref, pos_emb, pos, hooks, active_bank, top_k=1, abstain_threshold=0.0, fact_gate_floor=fact_gate_floor, pinned_turn_weight=(active_bank is not None)
            )
            nxt = int(logits[0, -1].argmax(dim=-1).item())
            gen.append(nxt)
            ids.append(nxt)
    return gen, tok.decode(gen, skip_special_tokens=False), routed_sid
