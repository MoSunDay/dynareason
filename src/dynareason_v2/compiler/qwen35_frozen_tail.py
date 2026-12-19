"""Pure-functional frozen Qwen3.5 tail runner and embedder matching ORLM hooks (0 class)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from dynareason_v2.compiler.shard_encoder import EmbedTextFn
from dynareason_v2.eval.scoring import compute_model_core_sha256
from dynareason_v2.moe.hook_layer import forward_ontology_moe_hook

DEFAULT_HOOK_LAYERS: tuple[int, ...] = (28, 29, 30, 31)


def _open_weight_index(model_dir: Path) -> tuple[dict[str, str], dict[str, Any]]:
    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wm = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        handles = {fn: safe_open(str(model_dir / fn), framework="pt", device="cpu") for fn in sorted(set(wm.values()))}
        return wm, handles
    single = model_dir / "model.safetensors"
    h = safe_open(str(single), framework="pt", device="cpu")
    wm = {k: "model.safetensors" for k in h.keys()}
    return wm, {"model.safetensors": h}


def _load_submod_frozen(
    mod: torch.nn.Module,
    prefix: str,
    wm: Mapping[str, str],
    handles: Mapping[str, Any],
    device: torch.device | str,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    sd: dict[str, torch.Tensor] = {}
    plen = len(prefix)
    for k, fn in wm.items():
        if k.startswith(prefix):
            t = handles[fn].get_tensor(k)
            sd[k[plen:]] = t.to(device=device, dtype=t.dtype if t.dtype == torch.float32 else dtype)
    mod.load_state_dict(sd, strict=True, assign=True)
    for p in mod.parameters():
        p.requires_grad_(False)
    mod.eval()


def load_frozen_qwen35_tail(
    model_dir: Path | str,
    *,
    hook_layers: Sequence[int] = DEFAULT_HOOK_LAYERS,
    device: torch.device | str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Load frozen Qwen3.5 tail (hook_start..L-1 + norm + tied embed/lm_head) on GPU (< 2.2 GB)."""
    mpath = Path(model_dir).resolve()
    core_fp = compute_model_core_sha256(mpath)
    cfg = AutoConfig.from_pretrained(mpath).text_config
    tokenizer = AutoTokenizer.from_pretrained(mpath)
    wm, handles = _open_weight_index(mpath)

    hook_tuple = tuple(sorted(int(x) for x in hook_layers))
    hook_start = hook_tuple[0]
    if hook_tuple != tuple(range(hook_start, cfg.num_hidden_layers)):
        raise ValueError(f"Expected contiguous top tail hook layers ending at {cfg.num_hidden_layers - 1}, got {hook_tuple}")

    with torch.device("meta"):
        tmodel = Qwen3_5TextModel(cfg)
    rotary_emb = type(tmodel.rotary_emb)(cfg).to(device=device)
    for p in rotary_emb.parameters():
        p.requires_grad_(False)

    embed_key = "model.language_model.embed_tokens.weight"
    if embed_key not in wm:
        embed_key = "model.embed_tokens.weight"
    norm_prefix = "model.language_model.norm." if any(k.startswith("model.language_model.") for k in wm) else "model.norm."
    layer_prefix = "model.language_model.layers." if norm_prefix.startswith("model.language_model.") else "model.layers."

    embed_w_cpu = handles[wm[embed_key]].get_tensor(embed_key).to(dtype=dtype).contiguous()
    embed_w_dev = embed_w_cpu.to(device=device).requires_grad_(False)

    for il in range(hook_start, cfg.num_hidden_layers):
        _load_submod_frozen(tmodel.layers[il], f"{layer_prefix}{il}.", wm, handles, device, dtype=dtype)
    _load_submod_frozen(tmodel.norm, norm_prefix, wm, handles, device, dtype=dtype)

    return {
        "model_dir": mpath,
        "core_fingerprint": core_fp,
        "core_sha256": core_fp["core_sha256"],
        "cfg": cfg,
        "d_model": int(cfg.hidden_size),
        "num_layers": int(cfg.num_hidden_layers),
        "hook_layers": hook_tuple,
        "hook_start": hook_start,
        "tokenizer": tokenizer,
        "tmodel": tmodel,
        "rotary_emb": rotary_emb,
        "embed_w_cpu": embed_w_cpu,
        "embed_w_dev": embed_w_dev,
        "layer_prefix": layer_prefix,
        "wm": wm,
        "handles": handles,
        "device": torch.device(device),
        "dtype": dtype,
    }


def format_qwen35_direct_prompt(prompt: str, assistant_prefix: str = "") -> str:
    """Format Qwen3.5 non-thinking direct-answer chat prompt matching ORLM chat template."""
    return (
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n{assistant_prefix}"
    )


def compute_diverging_token_pair(tokenizer: Any, ans_a: str, ans_b: str) -> tuple[str, int, int]:
    """Return (shared_prefix_text, tok_a_id, tok_b_id) at the first diverging Qwen3.5 token."""
    ta = tokenizer.encode(str(ans_a), add_special_tokens=False)
    tb = tokenizer.encode(str(ans_b), add_special_tokens=False)
    k = 0
    while k < min(len(ta), len(tb)) and ta[k] == tb[k]:
        k += 1
    if k >= len(ta) or k >= len(tb):
        eos_id = int(tokenizer.eos_token_id or 0)
        ya = int(ta[k]) if k < len(ta) else eos_id
        yb = int(tb[k]) if k < len(tb) else eos_id
    else:
        ya, yb = int(ta[k]), int(tb[k])
    return tokenizer.decode(ta[:k]), ya, yb


def stream_prefix_hidden_states(
    tail_ctx: Mapping[str, Any],
    formatted_prompts: Sequence[str],
    *,
    max_tokens: int = 128,
) -> list[torch.Tensor]:
    """Stream frozen layers [0..hook_start) one layer at a time on GPU to extract exact h_prefix."""
    tok = tail_ctx["tokenizer"]
    embed_w_cpu = tail_ctx["embed_w_cpu"]
    dev = tail_ctx["device"]
    dtype = tail_ctx["dtype"]
    tmodel = tail_ctx["tmodel"]
    rotary_emb = tail_ctx["rotary_emb"]
    hook_start = int(tail_ctx["hook_start"])
    layer_prefix = str(tail_ctx["layer_prefix"])
    wm, handles = tail_ctx["wm"], tail_ctx["handles"]

    states: list[torch.Tensor] = []
    pos_embs: list[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for text in formatted_prompts:
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) > max_tokens:
                ids = ids[-max_tokens:]
            ids_t = torch.tensor([ids], dtype=torch.long)
            states.append(F.embedding(ids_t, embed_w_cpu).contiguous())
            pos = torch.arange(len(ids), device=dev).unsqueeze(0).unsqueeze(0).expand(3, -1, -1)
            dummy = torch.empty((1, len(ids), tail_ctx["d_model"]), device=dev, dtype=dtype)
            c, s = rotary_emb(dummy, pos)
            pos_embs.append((c.cpu(), s.cpu()))

        for il in range(hook_start):
            layer = tmodel.layers[il]
            _load_submod_frozen(layer, f"{layer_prefix}{il}.", wm, handles, dev, dtype=dtype)
            for idx in range(len(states)):
                x_dev = states[idx].to(device=dev, dtype=dtype)
                c, s = pos_embs[idx]
                out = layer(x_dev, position_embeddings=(c.to(dev), s.to(dev)))
                states[idx] = out.detach().cpu()
            layer.to("meta")
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return states


def forward_hooked_tail(
    tail_ctx: Mapping[str, Any],
    h_prefix_cpu: torch.Tensor,
    hook_layers_params: Sequence[Mapping[str, Any]],
    bank: Mapping[str, Any] | None,
    *,
    top_k: int = 2,
    abstain_threshold: float = 0.0,
    fact_gate_floor: float = 0.0,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Run frozen Qwen3.5 layers [hook_start..L-1] with exact ORLM-equivalent Ontology-MoE hooks."""
    dev = tail_ctx["device"]
    dtype = tail_ctx["dtype"]
    tmodel = tail_ctx["tmodel"]
    rotary_emb = tail_ctx["rotary_emb"]
    hook_layers = tail_ctx["hook_layers"]

    x = h_prefix_cpu.to(device=dev, dtype=dtype)
    seq_len = int(x.shape[1])
    pos = torch.arange(seq_len, device=dev).unsqueeze(0).unsqueeze(0).expand(3, -1, -1)
    pos_emb = rotary_emb(x, pos)

    abstain_all: list[torch.Tensor] = []
    abstain_last: list[torch.Tensor] = []
    max_cos_all: list[torch.Tensor] = []
    max_cos_last: list[torch.Tensor] = []
    layer_h_last: list[torch.Tensor] = []

    for hi, il in enumerate(hook_layers):
        layer = tmodel.layers[il]
        residual = x
        h_attn = layer.input_layernorm(x)
        if layer.block_type == "linear_attention":
            attn_out = layer.linear_attn(hidden_states=h_attn, cache=None, attention_mask=None)
        else:
            attn_out, _ = layer.self_attn(
                hidden_states=h_attn, attention_mask=None, position_ids=pos, cache=None, position_embeddings=pos_emb
            )
        x_post_attn = residual + attn_out
        h_in = layer.post_attention_layernorm(x_post_attn)
        mlp_out = layer.mlp(h_in)

        h_hooked, diag = forward_ontology_moe_hook(
            h_in, mlp_out, hook_layers_params[hi], bank,
            layer_idx=hi, top_k=top_k, abstain_threshold=abstain_threshold, fact_gate_floor=fact_gate_floor,
        )
        onto_delta = h_hooked - (h_in + mlp_out)
        x = x_post_attn + mlp_out + onto_delta.to(dtype=x_post_attn.dtype)
        abstain_all.append(diag["abstain_prob"].mean(dim=-1))
        abstain_last.append(diag["abstain_prob"][:, -1])
        max_cos_all.append(diag["max_cos"].max(dim=-1).values)
        max_cos_last.append(diag["max_cos"][:, -1])
        layer_h_last.append(h_in[:, -1, :])

    h_fin = tmodel.norm(x)[:, -1, :]
    logits = F.linear(h_fin.to(dtype=tail_ctx["embed_w_dev"].dtype), tail_ctx["embed_w_dev"]).float()
    return logits, {
        "abstain_prob": torch.stack(abstain_all, dim=0).mean(dim=0),
        "abstain_last": torch.stack(abstain_last, dim=0).mean(dim=0),
        "max_cos": torch.stack(max_cos_all, dim=0).max(dim=0).values,
        "min_layer_cos_last": torch.stack(max_cos_last, dim=0).min(dim=0).values,
        "last_h_in": layer_h_last[-1],
        "layer_h_last": layer_h_last,
    }


def make_qwen35_embed_text_fn(tokenizer: Any, embed_w_cpu: torch.Tensor) -> EmbedTextFn:
    """Create cached deterministic EmbedTextFn over frozen Qwen3.5 embed_tokens (mean pooled)."""
    cache: dict[str, torch.Tensor] = {}

    def _embed(text: str) -> torch.Tensor:
        key = str(text)
        hit = cache.get(key)
        if hit is not None:
            return hit
        def _decay_vec(txt: str) -> torch.Tensor:
            tids = tokenizer.encode(txt[:256], add_special_tokens=False)[:32]
            if not tids:
                return torch.zeros(embed_w_cpu.shape[1], dtype=torch.float32)
            w = torch.tensor([0.5 ** idx for idx in range(len(tids))], dtype=torch.float32)
            w = w / w.sum().clamp(min=1e-8)
            return F.normalize((embed_w_cpu[tids].float() * w.unsqueeze(-1)).sum(dim=0), dim=0, eps=1e-8)

        clean_k = key.strip()
        if not clean_k:
            out = torch.zeros(embed_w_cpu.shape[1], dtype=torch.float32)
        elif (" " not in clean_k) and ("_" in clean_k) and len(clean_k.rsplit("_", 1)[-1]) >= 2:
            tail_seg = clean_k.rsplit("_", 1)[-1]
            out = F.normalize(0.2 * _decay_vec(clean_k) + 0.8 * _decay_vec(tail_seg), dim=0, eps=1e-8)
        else:
            out = _decay_vec(clean_k)
        cache[key] = out
        return out

    return _embed


def verify_frozen_tail_untouched(tail_ctx: Mapping[str, Any]) -> str:
    """Re-hash frozen backbone files on disk and assert all loaded tail params have requires_grad=False."""
    for il in tail_ctx["hook_layers"]:
        for name, p in tail_ctx["tmodel"].layers[il].named_parameters():
            if p.requires_grad:
                raise RuntimeError(f"Frozen backbone layer {il} param {name} has requires_grad=True!")
    for name, p in tail_ctx["tmodel"].norm.named_parameters():
        if p.requires_grad:
            raise RuntimeError(f"Frozen backbone norm param {name} has requires_grad=True!")
    if tail_ctx["embed_w_dev"].requires_grad:
        raise RuntimeError("Frozen embed_tokens/lm_head has requires_grad=True!")
    sha_now = compute_model_core_sha256(tail_ctx["model_dir"])["core_sha256"]
    if sha_now != tail_ctx["core_sha256"]:
        raise RuntimeError(f"Frozen core_sha256 mutated: {tail_ctx['core_sha256']} -> {sha_now}")
    return sha_now
