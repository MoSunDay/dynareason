"""Pure-functional Core-v3 LoRA-FA overlay, cached rollout, turn-level mask, and Schulman k3-KL GRPO loss (0 class)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from dynareason_v2.backbone.blocks import rmsnorm_qwen35
from dynareason_v2.backbone.core_v3_loop import _forward_core_v3_layer, build_core_v3_mrope_positions

LORA_TARGET_SUBKEYS: tuple[str, ...] = (
    "linear_attn.in_proj_qkv.weight",
    "linear_attn.out_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


def init_core_v3_lora(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    rank: int = 32,
    start_layer: int = 8,
    freeze_a: bool = True,
    seed: int = 20261101,
    device: torch.device | str = "cuda:0",
) -> dict[str, torch.Tensor]:
    """Initialize pure-functional LoRA-FA dict (A shared/frozen, B=0 -> lossless linear DiLoCo merge)."""
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lora: dict[str, torch.Tensor] = {}
    for il in range(int(start_layer), int(cfg["num_hidden_layers"])):
        lp = params["layers"][il]
        for sub in LORA_TARGET_SUBKEYS:
            if sub not in lp:
                continue
            out_f, in_f = int(lp[sub].shape[0]), int(lp[sub].shape[1])
            a_w = torch.empty((rank, in_f), dtype=torch.float32)
            a_w.normal_(mean=0.0, std=1.0 / math.sqrt(in_f), generator=gen)
            b_w = torch.zeros((out_f, rank), dtype=torch.float32)
            lora[f"layers.{il}.{sub}.lora_A"] = a_w.to(dev).detach().requires_grad_(not freeze_a)
            lora[f"layers.{il}.{sub}.lora_B"] = b_w.to(dev).detach().requires_grad_(True)
    return lora


def clone_lora_to_cpu(lora: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().float().clone() for k, v in lora.items()}


def apply_lora_to_params_view(
    base_params: Mapping[str, Any],
    lora: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    *,
    alpha: float = 64.0,
    rank: int = 32,
) -> dict[str, Any]:
    """Build differentiable pure-functional Core-v3 parameter view with W_eff = W_base + scale*(B@A)."""
    scale = float(alpha) / float(rank)
    new_layers: list[dict[str, torch.Tensor]] = []
    for il in range(int(cfg["num_hidden_layers"])):
        lp = base_params["layers"][il]
        new_lp: dict[str, torch.Tensor] = {}
        for sub, w in lp.items():
            ak = f"layers.{il}.{sub}.lora_A"
            if ak in lora:
                bk = f"layers.{il}.{sub}.lora_B"
                new_lp[sub] = w + ((lora[bk] @ lora[ak]) * scale).to(dtype=w.dtype)
            else:
                new_lp[sub] = w
        new_layers.append(new_lp)
    out = dict(base_params)
    out["layers"] = new_layers
    return out


def merge_lora_into_flat_state(
    base_flat_cpu: Mapping[str, torch.Tensor],
    merged_lora_cpu: Mapping[str, torch.Tensor],
    *,
    alpha: float = 64.0,
    rank: int = 32,
) -> dict[str, torch.Tensor]:
    """Losslessly fold Host-RAM merged LoRA-FA delta into flat Core-v3 state dict in FP32."""
    scale = float(alpha) / float(rank)
    out: dict[str, torch.Tensor] = {}
    merged_keys = 0
    for k, w in base_flat_cpu.items():
        ak = f"{k}.lora_A"
        if ak in merged_lora_cpu:
            bk = f"{k}.lora_B"
            w32 = w.detach().cpu().float() + (merged_lora_cpu[bk].float() @ merged_lora_cpu[ak].float()) * scale
            out[k] = w32.to(dtype=w.dtype).contiguous()
            merged_keys += 1
        else:
            out[k] = w.detach().cpu().clone()
    if merged_keys == 0:
        raise RuntimeError("No LoRA keys matched base flat state during merge!")
    return out


def load_cached_hf_rollout_model(
    export_dir: Path | str,
    *,
    device: torch.device | str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Any, dict[str, torch.Tensor]]:
    """Load Core-v3 HF CausalLM (cached GDN+KV rollout @ ~435 tok/s) and return its parameter dict."""
    model = AutoModelForCausalLM.from_pretrained(str(export_dir), dtype=dtype, trust_remote_code=True).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dict(model.named_parameters())


def sync_flat_state_to_hf_model(
    flat_state_cpu: Mapping[str, torch.Tensor],
    hf_pmap: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
) -> None:
    """Copy unfolded Core-v3 flat weights directly into cached HF rollout model (zero disk I/O)."""
    with torch.no_grad():
        for il in range(int(cfg["num_hidden_layers"])):
            for sub in LORA_TARGET_SUBKEYS:
                fk, hk = f"layers.{il}.{sub}", f"model.layers.{il}.{sub}"
                if fk in flat_state_cpu and hk in hf_pmap:
                    hf_pmap[hk].copy_(flat_state_cpu[fk].to(device=hf_pmap[hk].device, dtype=hf_pmap[hk].dtype))


def sync_lora_to_hf_model(
    base_params: Mapping[str, Any],
    lora: Mapping[str, torch.Tensor],
    hf_pmap: Mapping[str, torch.Tensor],
    cfg: Mapping[str, Any],
    *,
    alpha: float = 64.0,
    rank: int = 32,
) -> None:
    """In-place 3ms sync of base + LoRA weights into cached HF rollout model (zero disk I/O)."""
    scale = float(alpha) / float(rank)
    with torch.no_grad():
        for il in range(int(cfg["num_hidden_layers"])):
            lp = base_params["layers"][il]
            for sub in LORA_TARGET_SUBKEYS:
                ak = f"layers.{il}.{sub}.lora_A"
                if ak not in lora or sub not in lp:
                    continue
                bk = f"layers.{il}.{sub}.lora_B"
                hf_key = f"model.layers.{il}.{sub}"
                if hf_key in hf_pmap:
                    w_eff = lp[sub].float() + (lora[bk].float() @ lora[ak].float()) * scale
                    hf_pmap[hf_key].copy_(w_eff.to(device=hf_pmap[hf_key].device, dtype=hf_pmap[hf_key].dtype))


def generate_group_completions_cached(
    hf_model: Any,
    tok: Any,
    prompt_text: str,
    *,
    group_size: int = 1,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    top_p: float = 0.95,
    device: torch.device | str = "cuda:0",
) -> list[str]:
    """Generate group_size completions from identical prompt prefix using cached GDN+KV (bit-exact, 0 padding)."""
    dev = torch.device(device)
    enc = tok.encode(prompt_text)
    ids_1d = enc.ids if hasattr(enc, "ids") else list(enc)
    if len(ids_1d) > 3072:
        ids_1d = ids_1d[-3072:]
    eos_id = int(tok.token_to_id("<|im_end|>") or 2)
    inp = torch.tensor([ids_1d], dtype=torch.long, device=dev).repeat(int(group_size), 1)
    p_len = inp.shape[1]
    do_sample = float(temperature) > 1e-4
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens), "do_sample": do_sample,
        "use_cache": True, "eos_token_id": eos_id, "pad_token_id": eos_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)
    with torch.no_grad():
        out_ids = hf_model.generate(inp, **gen_kwargs)
    texts: list[str] = []
    for g in range(int(group_size)):
        gen_toks = out_ids[g, p_len:].tolist()
        if eos_id in gen_toks:
            gen_toks = gen_toks[: gen_toks.index(eos_id)]
        texts.append(tok.decode(gen_toks, skip_special_tokens=False).strip())
    return texts


def build_assistant_masked_tokens(
    tok: Any,
    chat_text: str,
    *,
    selected_turns: set[int] | None = None,
    focus_from_turn: int = 0,
    max_seq_len: int = 2304,
) -> tuple[list[int], list[float]]:
    """Tokenize multi-turn trajectory -> (token_ids, assistant_only_weights); boost late/post-divergence turns."""
    im_start = int(tok.token_to_id("<|im_start|>") or 0)
    im_end = int(tok.token_to_id("<|im_end|>") or 2)
    asst_hdr = tok.encode("assistant\n").ids
    ids = list(tok.encode(chat_text).ids)
    mask = [0.0] * len(ids)
    i, n, hlen, turn_idx = 0, len(ids), len(asst_hdr), 0
    while i < n:
        if ids[i] == im_start and i + 1 + hlen <= n and ids[i + 1 : i + 1 + hlen] == asst_hdr:
            j = i + 1 + hlen
            keep = (selected_turns is None) or (turn_idx in selected_turns)
            w = (2.5 if (focus_from_turn > 0 and turn_idx >= focus_from_turn) else 1.0) if keep else 0.0
            while j < n and ids[j] != im_end:
                mask[j] = w
                j += 1
            if j < n and ids[j] == im_end:
                mask[j] = w
                j += 1
            turn_idx += 1
            i = j
        else:
            i += 1
    if len(ids) > max_seq_len:
        ids, mask = ids[-max_seq_len:], mask[-max_seq_len:]
    return ids, mask


def forward_frozen_lower_prefix(
    base_params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    token_ids: Sequence[int],
    *,
    start_layer: int = 8,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen layers [0..start_layer-1] once under no_grad -> (x_mid, pos_3d) for 2.5x faster GRPO."""
    ids_t = torch.tensor([list(token_ids)], dtype=torch.long, device=device)
    with torch.no_grad():
        x = F.embedding(ids_t, base_params["embed_tokens.weight"].to(device=device))
        pos_3d, _ = build_core_v3_mrope_positions(ids_t, cfg)
        for il in range(int(start_layer)):
            x, _ = _forward_core_v3_layer(
                x, base_params["layers"][il], cfg["layer_types"][il], cfg, pos_3d, False,
                None, 0, None, top_k=1, abstain_threshold=0.0, fact_gate_floor=0.0, simulate_orlm_fp8_kv=False,
            )
    return x.detach(), pos_3d.detach()


def compute_tail_assistant_logps(
    params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    x_mid: torch.Tensor,
    pos_3d: torch.Tensor,
    token_ids: Sequence[int],
    asst_mask: Sequence[float],
    *,
    start_layer: int = 8,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run layers [start_layer..L-1] + norm + tied lm_head -> per-token logps on assistant positions."""
    x = x_mid
    for il in range(int(start_layer), int(cfg["num_hidden_layers"])):
        if torch.is_grad_enabled() and x.requires_grad:
            def _ck(t_in: torch.Tensor, _il: int = il) -> torch.Tensor:
                return _forward_core_v3_layer(
                    t_in, params["layers"][_il], cfg["layer_types"][_il], cfg, pos_3d, False,
                    None, 0, None, top_k=1, abstain_threshold=0.0, fact_gate_floor=0.0, simulate_orlm_fp8_kv=False,
                )[0]
            x = torch.utils.checkpoint.checkpoint(_ck, x, use_reentrant=False)
        else:
            x, _ = _forward_core_v3_layer(
                x, params["layers"][il], cfg["layer_types"][il], cfg, pos_3d, False,
                None, 0, None, top_k=1, abstain_threshold=0.0, fact_gate_floor=0.0, simulate_orlm_fp8_kv=False,
            )
    h_norm = rmsnorm_qwen35(x, params["norm.weight"], eps=float(cfg["rms_norm_eps"]))
    logits = F.linear(h_norm, params["embed_tokens.weight"].to(device=device, dtype=h_norm.dtype))[0, :-1, :].float()
    targets = torch.tensor(list(token_ids)[1:], dtype=torch.long, device=device)
    mask_t = torch.tensor(list(asst_mask)[1:], dtype=torch.float32, device=device)
    log_probs = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
    return log_probs, mask_t


def compute_grpo_k3_trajectory_loss(
    policy_params: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    x_mid: torch.Tensor,
    pos_3d: torch.Tensor,
    token_ids: Sequence[int],
    asst_mask: Sequence[float],
    ref_logps: torch.Tensor,
    old_logps: torch.Tensor,
    advantage: float,
    start_layer: int = 8,
    kl_beta: float = 0.05,
    clip_eps: float = 0.20,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped GRPO surrogate + non-negative Schulman k3 KL anchor on selected assistant tokens."""
    pol_lp, mask = compute_tail_assistant_logps(
        policy_params, cfg, x_mid, pos_3d, token_ids, asst_mask, start_layer=start_layer, device=device,
    )
    n_tok = mask.sum().clamp(min=1.0)
    log_imp = (pol_lp - old_logps.detach()).clamp(-8.0, 8.0)
    ratio = torch.exp(log_imp)
    adv_t = float(advantage)
    pg_loss = -(torch.minimum(ratio * adv_t, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t) * mask).sum() / n_tok
    log_r = (ref_logps.detach() - pol_lp).clamp(-2.5, 2.5)
    kl_k3 = ((torch.exp(log_r) - 1.0 - log_r) * mask).sum() / n_tok
    total = pg_loss + float(kl_beta) * kl_k3
    return total, {
        "loss": float(total.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_k3": float(kl_k3.detach().item()),
        "asst_tokens": float(n_tok.detach().item()),
    }
