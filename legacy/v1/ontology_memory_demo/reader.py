"""Teacher-forced training and strict predicted-address inference."""

import torch
import torch.nn.functional as F

from m1_losses import balanced_group_mean, relation_auxiliary_losses, relation_isotropy_loss
from memory import read_hop


def query_tensors(queries, device):
    return {
        "start": torch.tensor([q["start"] for q in queries], dtype=torch.long, device=device),
        "r1": torch.tensor([q["r1"] for q in queries], dtype=torch.long, device=device),
        "r2": torch.tensor([q["r2"] for q in queries], dtype=torch.long, device=device),
        "middle": torch.tensor([q["middle"] for q in queries], dtype=torch.long, device=device),
        "answer": torch.tensor([q["answer"] for q in queries], dtype=torch.long, device=device),
        "candidates": torch.tensor([q["candidates"] for q in queries], dtype=torch.long, device=device),
        "correct_slot": torch.tensor([q["correct_slot"] for q in queries], dtype=torch.long, device=device),
    }


def candidate_logits(hop2_output, memory, candidates):
    vectors = memory["entity_vectors"][candidates]
    return (hop2_output.unsqueeze(1) * vectors).sum(dim=-1) / (vectors.shape[-1] ** 0.5)


def forward_batch(memory, params, batch, teacher_forcing):
    """Only teacher forcing uses gold middle; inference never reads that field."""
    hop1 = read_hop(memory, params, batch["start"], batch["r1"])
    hop2_current = batch["middle"] if teacher_forcing else hop1["object"]
    hop2 = read_hop(memory, params, hop2_current, batch["r2"])
    logits = candidate_logits(hop2["output"], memory, batch["candidates"])
    prediction = batch["candidates"].gather(1, logits.argmax(dim=-1, keepdim=True)).squeeze(1)
    return {
        "hop1": hop1,
        "hop2": hop2,
        "logits": logits,
        "prediction": prediction,
        "reads": hop1["reads"] + hop2["reads"],
    }


def training_losses(memory, params, batch, config=None):
    """Balance every objective by world x relation and expose M1 components."""
    config = {} if config is None else dict(config)
    output = forward_batch(memory, params, batch, teacher_forcing=True)
    common = {
        "minimum_margin": float(config.get("min_logit_margin", 1.0)),
        "world_ids": batch.get("world_ids"),
    }
    hop1 = relation_auxiliary_losses(
        output["hop1"], memory, params, batch["start"], batch["r1"],
        dict(common, prefix="hop1"),
    )
    hop2 = relation_auxiliary_losses(
        output["hop2"], memory, params, batch["middle"], batch["r2"],
        dict(common, prefix="hop2"),
    )
    answer_per_row = F.cross_entropy(
        output["logits"], batch["correct_slot"], reduction="none"
    )
    answer_loss = balanced_group_mean(answer_per_row, batch["r2"], batch.get("world_ids"))
    slot_weight = float(config.get("slot_loss_weight", 1.0))
    object_weight = float(config.get("object_loss_weight", 1.0))
    margin_weight = float(config.get("hard_negative_loss_weight", 1.0))
    answer_weight = float(config.get("answer_loss_weight", 1.0))
    isotropy_weight = float(config.get("relation_isotropy_loss_weight", 0.0))
    total = answer_weight * answer_loss
    total = total + slot_weight * (hop1["hop1_slot"] + hop2["hop2_slot"])
    total = total + object_weight * (hop1["hop1_object"] + hop2["hop2_object"])
    total = total + margin_weight * (
        hop1["hop1_hard_negative"] + hop2["hop2_hard_negative"]
    )
    if isotropy_weight > 0.0:
        iso_loss = relation_isotropy_loss(
            memory["entity_vectors"], params,
            probe_count=int(config.get("isotropy_probe_count", 64)),
            seed=config.get("isotropy_seed"),
        )
        total = total + isotropy_weight * iso_loss
    else:
        iso_loss = torch.zeros((), dtype=total.dtype, device=total.device)
    result = dict(hop1)
    result.update(hop2)
    result.update({"answer": answer_loss, "relation_isotropy": iso_loss, "total": total})
    return result


def activation_shapes(output, candidates):
    return {
        "hop1_query": list(output["hop1"]["query"].shape),
        "hop_keys": list(output["hop1"]["keys_shape"]),
        "hop_values": list(output["hop1"]["values_shape"]),
        "attention": list(output["hop1"]["logits"].shape),
        "candidate_logits": list(output["logits"].shape),
        "candidates": list(candidates.shape),
    }
